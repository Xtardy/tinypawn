"""ChessBench action-value .bag shards -> npz (boards, aux, mv, q) for the action-value head.

Bag file: records back to back, then an index of little-endian int64 record END offsets; the last
8 bytes (= last index entry) give where the index starts. Record (Beam TupleCoder str, str, float):
varint len + fen, varint len + uci move, big-endian float64 win prob of that move for the side to move.
Underpromotions are dropped (the engine only plays queen promotions); puzzle positions are excluded.
"""

import argparse
import mmap
import os
import struct
from multiprocessing import Pool

import numpy as np

from board import encode_fen, fen_key, uci_to_idx
from prep import puzzle_keys

EXCLUDE: set = set()
DATA = None


def init_worker(path, keys):
    global DATA, EXCLUDE
    EXCLUDE = keys
    f = open(path, "rb")  # noqa: SIM115 (kept open for the worker's lifetime)
    DATA = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)


def read_index(data) -> tuple[np.ndarray, np.ndarray]:
    (index_start,) = struct.unpack("<q", data[-8:])
    ends = np.frombuffer(data[index_start:], "<i8")
    if ends[-1] != index_start:  # index without the trailing copy of its own start
        ends = ends[:-1]
    starts = np.concatenate([[0], ends[:-1]])
    return starts, ends


def varint(buf, i):
    n = shift = 0
    while True:
        b = buf[i]
        i += 1
        n |= (b & 0x7F) << shift
        if b < 0x80:
            return n, i
        shift += 7


def parse(span):
    a, b = span
    raw = DATA[a:b]
    starts, ends = SPANS
    lo, hi = np.searchsorted(starts, a), np.searchsorted(ends, b, side="right")
    n = hi - lo
    boards = np.zeros((n, 64), np.uint8)
    aux = np.zeros((n, 2), np.uint8)
    mv = np.zeros(n, np.uint16)
    q = np.zeros(n, np.float32)
    j = 0
    for s, e in zip(starts[lo:hi] - a, ends[lo:hi] - a):
        ln, i = varint(raw, s)
        fen = raw[i : i + ln].decode()
        lm, i = varint(raw, i + ln)
        uci = raw[i : i + lm].decode()
        if (len(uci) == 5 and uci[4] != "q") or fen_key(fen) in EXCLUDE:
            continue
        pieces, c, ep, flip = encode_fen(fen)
        boards[j] = pieces
        aux[j] = (c, ep)
        mv[j] = uci_to_idx(uci, flip)
        (q[j],) = struct.unpack(">d", raw[e - 8 : e])
        j += 1
    return boards[:j], aux[:j], mv[:j], q[:j]


SPANS = None


def init_all(path, keys):
    global SPANS
    init_worker(path, keys)
    SPANS = read_index(DATA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bags", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max", type=int, default=0, help="records per bag (0 = all), for tests")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    keys = puzzle_keys(args.puzzles) if os.path.exists(args.puzzles) else set()
    print(f"excluding {len(keys)} puzzle positions", flush=True)
    for bag in args.bags:
        name = "train_" + os.path.basename(bag).split("-")[1]
        dst = os.path.join(args.out, name + ".npz")
        if os.path.exists(dst):
            continue
        try:
            with open(bag, "rb") as f:
                starts, ends = read_index(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
            assert len(ends) > 0 and np.all(np.diff(ends) > 0), "index not increasing"
        except (AssertionError, ValueError, struct.error) as e:
            print(f"SKIP {bag}: {e}", flush=True)
            continue
        n = len(ends) if not args.max else min(args.max, len(ends))
        cuts = np.linspace(0, n, 4 * args.workers + 1).astype(int)
        spans = [(int(starts[x]), int(ends[y - 1])) for x, y in zip(cuts[:-1], cuts[1:]) if y > x]
        with Pool(args.workers, initializer=init_all, initargs=(bag, keys)) as pool:
            parts = pool.map(parse, spans)
        cat = [np.concatenate(x) for x in zip(*parts)]
        np.savez(dst, boards=cat[0], aux=cat[1], mv=cat[2], q=cat[3])
        print(f"{dst}: {len(cat[3]):,} of {n:,} records, mean q {cat[3].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
