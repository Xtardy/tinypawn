"""DeepMind 10k puzzles, exact protocol of engine.py puzzle_accuracy (TinyPawn / d3xvn/pawn),
for the float model (numpy reference) and the INT8 C kernel (build/eval_pc), + puzzle performance Elo.

  python -I tools/puzzles.py MODEL BLOB puzzles.csv [limit]  # puzzles.csv: DeepMind searchless_chess, columns FEN, Moves, Rating
"""
import csv
import os
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pawn_ref import encode_fen, legal_idx  # noqa: E402

NPROC = os.cpu_count() or 4
_M = None


def _init(model):
    global _M
    from tinypawn_ref import load_model
    _M = load_model(model)


def _float_best(fen):
    from tinypawn_ref import forward
    b = chess.Board(fen)
    board, cs, ep, flip = encode_fen(fen)
    leg = legal_idx(b, flip)
    pol, _ = forward(*_M, board.astype(np.int64), cs, ep)
    return leg[int(np.argmax([pol[i] for i, _ in leg]))][1].uci()


def _int8_chunk(args):
    exe, blob, fens = args
    recs, legs = [], []
    for f in fens:
        board, cs, ep, flip = encode_fen(f)
        leg = legal_idx(chess.Board(f), flip)
        legs.append(leg)
        recs.append(bytes(board.astype(np.uint8)) + bytes([cs, ep]) + struct.pack("<H", len(leg)) +
                    struct.pack(f"<{len(leg)}H", *[i for i, _ in leg]))
    with tempfile.TemporaryDirectory() as d:
        pin, pout = os.path.join(d, "pos.bin"), os.path.join(d, "out.bin")
        open(pin, "wb").write(b"".join(recs))
        subprocess.run([exe, blob, pin, pout], check=True, stdout=subprocess.DEVNULL)
        out = np.fromfile(pout, dtype="<f4")
    o, res = 0, []
    for leg in legs:
        k = len(leg)
        res.append(leg[int(np.argmax(out[o:o + k]))][1].uci())
        o += k + 1
    return res


class Backend:
    def __init__(self, kind, model, blob=None, exe="build/eval_pc"):
        self.kind, self.blob, self.exe = kind, blob, os.path.abspath(exe)
        self.pool = ProcessPoolExecutor(NPROC, initializer=_init if kind == "float" else None,
                                        initargs=(model,) if kind == "float" else ())

    def best(self, fens):
        if self.kind == "float":
            return list(self.pool.map(_float_best, fens, chunksize=16))
        n = max(1, -(-len(fens) // NPROC))
        chunks = [(self.exe, self.blob, fens[i:i + n]) for i in range(0, len(fens), n)]
        return [m for r in self.pool.map(_int8_chunk, chunks) for m in r]


def run(backend, rows):
    boards = [chess.Board(r["FEN"]) for r in rows]
    moves = [r["Moves"].split() for r in rows]
    solved = [None] * len(rows)
    ply = 0
    while True:
        active = [i for i in range(len(rows)) if solved[i] is None]
        if not active:
            break
        need = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        if need:
            for i, mv in zip(need, backend.best([boards[i].fen() for i in need])):
                boards[i].push_uci(mv)
                if mv != moves[i][ply]:
                    solved[i] = boards[i].is_checkmate()
        ply += 1
    return np.array(solved, dtype=bool)


def perf_rating(ratings, solved):
    """Puzzle performance Elo: R such that the sum of expected scores = solved puzzles (bisection)."""
    lo, hi = -1000.0, 5000.0
    for _ in range(60):
        R = (lo + hi) / 2
        if (1 / (1 + 10 ** ((ratings - R) / 400))).sum() < solved.sum():
            lo = R
        else:
            hi = R
    return (lo + hi) / 2


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    model, blob, path = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    rows = list(csv.DictReader(open(path)))[:limit]
    ratings = np.array([int(r["Rating"]) for r in rows], float)
    res = {}
    for kind in ("int8", "float"):
        res[kind] = s = run(Backend(kind, model, blob), rows)
        print(f"{kind:5s}: {100 * s.mean():.2f} % solved out of {len(rows)}, puzzle Elo ~ {perf_rating(ratings, s):.0f}",
              flush=True)
    a, b = res["int8"], res["float"]
    print(f"solved by float only {int((b & ~a).sum())}, by int8 only {int((a & ~b).sum())} ; "
          f"difference {100 * (a.mean() - b.mean()):+.2f} pt")
    for lo in range(0, 3200, 400):
        m = (ratings >= lo) & (ratings < lo + 400)
        if m.any():
            print(f"  {lo}-{lo + 399} ({int(m.sum())}) : float {100 * b[m].mean():.1f} %, int8 {100 * a[m].mean():.1f} %")
    np.savez(os.path.join(os.path.dirname(os.path.abspath(blob)), "puzzles_res.npz"), int8=a, float=b, rating=ratings)
