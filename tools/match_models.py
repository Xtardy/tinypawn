"""Match between two engines without search (policy argmax), openings played twice with colors reversed.

Engines:   pawn:FILE.safetensors     (PAWN d3xvn, numpy float reference)
           tp:DIR                      (TinyPawn float, numpy reference)
           int8:EXE:BLOB              (INT8 C kernel, e.g. int8:build/eval_pc:build/david.bin)

  python -I tools/match_models.py A B FEN_FILE [n_openings] [max_plies]
The score and Elo difference are given for A.
"""
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import elo, openings  # noqa: E402
from pawn_ref import encode_fen, legal_idx  # noqa: E402
from puzzles import NPROC, _int8_chunk  # noqa: E402

_M = None


def _init(spec):
    global _M
    kind, path = spec.split(":", 1)
    if kind == "pawn":
        import pawn_ref
        c = json.load(open(path.replace(".safetensors", ".json")))
        _M = (pawn_ref.forward, pawn_ref.load_safetensors(path), c)
    else:
        import tinypawn_ref
        P, c = tinypawn_ref.load_model(path)
        _M = (tinypawn_ref.forward, P, c)


def _float_best(fen):
    fwd, P, c = _M
    b = chess.Board(fen)
    board, cs, ep, flip = encode_fen(fen)
    leg = legal_idx(b, flip)
    pol, _ = fwd(P, c, board.astype(np.int64), cs, ep)
    return leg[int(np.argmax([pol[i] for i, _ in leg]))][1].uci()


class Engine:
    def __init__(self, spec):
        self.spec = spec
        self.int8 = spec.startswith("int8:")
        if self.int8:
            _, exe, self.blob = spec.split(":")
            self.exe = os.path.abspath(exe)
            self.pool = ProcessPoolExecutor(NPROC)
        else:
            self.pool = ProcessPoolExecutor(NPROC, initializer=_init, initargs=(spec,))

    def best(self, fens):
        if not self.int8:
            return list(self.pool.map(_float_best, fens, chunksize=8))
        n = max(1, -(-len(fens) // NPROC))
        chunks = [(self.exe, self.blob, fens[i:i + n]) for i in range(0, len(fens), n)]
        return [m for r in self.pool.map(_int8_chunk, chunks) for m in r]


def play(eng, games, max_plies):
    boards = [chess.Board(f) for f, _, _ in games]
    result = [None] * len(boards)
    for _ in range(max_plies):
        todo = {"A": [], "B": []}
        for i, b in enumerate(boards):
            if result[i] is not None:
                continue
            if b.is_game_over(claim_draw=True):
                result[i] = b.result(claim_draw=True)
                continue
            todo[games[i][1] if b.turn == chess.WHITE else games[i][2]].append(i)
        if not any(todo.values()):
            break
        for k, ids in todo.items():
            if ids:
                for i, mv in zip(ids, eng[k].best([boards[i].fen() for i in ids])):
                    boards[i].push_uci(mv)
    result = [r or "1/2-1/2" for r in result]
    sc = [{"1-0": 1.0, "0-1": 0.0}.get(r, 0.5) for r in result]
    return np.array([s if g[1] == "A" else 1 - s for s, g in zip(sc, games)])


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    a, b, path = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 480
    max_plies = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    ops = openings(path, n)
    games = [(f, "A", "B") for f in ops] + [(f, "B", "A") for f in ops]
    sc = play({"A": Engine(a), "B": Engine(b)}, games, max_plies)
    N = len(ops)
    pair = sc[:N] + sc[N:]
    m = pair.mean() / 2
    se = pair.std(ddof=1) / 2 / math.sqrt(N)
    print(f"A = {a}\nB = {b}")
    print(f"{2 * N} games ({N} openings x 2 colors) : A {sc.sum():.1f} / {2 * N} = {100 * m:.1f} %")
    print(f"  A wins {int((sc == 1).sum())}, draws {int((sc == 0.5).sum())}, A losses {int((sc == 0).sum())} ; "
          f"2-0 pairs: {int((pair == 2).sum())}, 0-2 : {int((pair == 0).sum())}")
    print(f"  Elo difference A - B: {elo(m):+.0f} (95 % interval: {elo(m - 1.96 * se):+.0f} to {elo(m + 1.96 * se):+.0f})")
