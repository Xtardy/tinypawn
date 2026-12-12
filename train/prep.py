"""Stream Lichess evaluation dump from stdin and write training shards (d3xvn/pawn compatible)."""

import argparse
import csv
import json
import math
import os
import sys
from multiprocessing import Pool

import chess
import numpy as np

from board import encode_fen, fen_key, pv_wp_white, uci_to_idx

K = 5
CASTLE_KING_TAKES_ROOK = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}
POLICY_TAU = 0.02
EXCLUDE: set = set()


def puzzle_keys(path: str) -> set:
    keys = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            board = chess.Board(row["FEN"])
            keys.add(fen_key(board.fen()))
            for mv in row["Moves"].split():
                board.push_uci(mv)
                keys.add(fen_key(board.fen()))
    return keys


def init_worker(keys):
    global EXCLUDE
    EXCLUDE = keys


def parse(lines):
    n = len(lines)
    boards = np.zeros((n, 64), np.uint8)
    aux = np.zeros((n, 2), np.uint8)
    pol_idx = np.full((n, K), 65535, np.uint16)
    pol_p = np.zeros((n, K), np.float16)
    value = np.zeros(n, np.float16)
    j = 0
    for line in lines:
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        fen = d["fen"]
        if fen_key(fen) in EXCLUDE or not d["evals"]:
            continue
        ev = max(d["evals"], key=lambda e: (e["depth"], len(e["pvs"])))
        b, c, e, flip = encode_fen(fen)
        wps, moves = [], []
        for pv in ev["pvs"][:K]:
            if not pv.get("line"):
                continue
            wp = pv_wp_white(pv)
            mv = pv["line"].split()[0]
            if mv in CASTLE_KING_TAKES_ROOK and b[uci_to_idx(mv, flip) // 64] == 6:
                mv = CASTLE_KING_TAKES_ROOK[mv]
            wps.append(1.0 - wp if flip else wp)
            moves.append(uci_to_idx(mv, flip))
        if not moves:
            continue
        best = max(wps)
        w = [math.exp((x - best) / POLICY_TAU) for x in wps]
        s = sum(w)
        boards[j] = b
        aux[j] = (c, e)
        for k, (m, x) in enumerate(zip(moves, w)):
            pol_idx[j, k] = m
            pol_p[j, k] = x / s
        value[j] = wps[0]
        j += 1
    return boards[:j], aux[:j], pol_idx[:j], pol_p[:j], value[:j]


def chunks(stream, size):
    buf = []
    for line in stream:
        buf.append(line)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def save_shard(out, name, parts):
    cat = [np.concatenate(x) for x in zip(*parts)]
    np.savez(os.path.join(out, name), boards=cat[0], aux=cat[1], pol_idx=cat[2], pol_p=cat[3], value=cat[4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/evals")
    ap.add_argument("--max", type=int, default=10_000_000)
    ap.add_argument("--shard", type=int, default=2_000_000)
    ap.add_argument("--val", type=int, default=100_000)
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    keys = puzzle_keys(args.puzzles)
    print(f"excluding {len(keys)} puzzle positions", flush=True)

    n_workers = args.workers if args.workers > 0 else max(1, (os.cpu_count() or 2) - 1)
    total, shard_i, buf, buf_n = 0, 0, [], 0
    val_done = False
    with Pool(n_workers, initializer=init_worker, initargs=(keys,)) as pool:
        for res in pool.imap(parse, chunks(sys.stdin, 20_000)):
            buf.append(res)
            buf_n += len(res[0])
            target = args.val if not val_done else args.shard
            if buf_n >= target:
                name = "val.npz" if not val_done else f"train_{shard_i:03d}.npz"
                save_shard(args.out, name, buf)
                if val_done:
                    shard_i += 1
                    total += buf_n
                val_done = True
                print(f"wrote {name} ({buf_n}) total train {total}", flush=True)
                buf, buf_n = [], 0
                if total >= args.max:
                    break
        if buf and total < args.max:
            save_shard(args.out, f"train_{shard_i:03d}.npz", buf)
            total += buf_n
    print(f"done: {total} train positions", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
