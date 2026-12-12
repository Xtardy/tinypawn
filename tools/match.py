"""Match int8 (C engine) vs float (numpy reference), no search (policy argmax).
Each opening is played twice with colors swapped. Elo difference with a paired error.

  python -I tools/match.py MODEL BLOB FEN_FILE [n_openings] [max_plies]
"""
import math
import os
import sys

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from puzzles import Backend  # noqa: E402


def openings(path, n):
    out = []
    for l in open(path):
        l = l.strip()
        if not l:
            continue
        b = chess.Board(l)
        if 4 <= b.fullmove_number <= 12 and not b.is_game_over() and abs(material(b)) <= 1:
            out.append(l)
    idx = np.linspace(0, len(out) - 1, min(n, len(out))).astype(int)
    return [out[i] for i in idx]


def material(b):
    v = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    return sum(len(b.pieces(p, chess.WHITE)) * x - len(b.pieces(p, chess.BLACK)) * x for p, x in v.items())


def play(engines, fens, max_plies):
    """engines: dict name -> Backend; fens: list of (fen, white_name, black_name). Score of the 'int8' side."""
    boards = [chess.Board(f) for f, _, _ in fens]
    sides = [(w, b) for _, w, b in fens]
    result = [None] * len(boards)
    for ply in range(max_plies):
        todo = {k: [] for k in engines}
        for i, b in enumerate(boards):
            if result[i] is not None:
                continue
            if b.is_game_over(claim_draw=True):
                result[i] = b.result(claim_draw=True)
                continue
            todo[sides[i][0] if b.turn == chess.WHITE else sides[i][1]].append(i)
        if not any(todo.values()):
            break
        for k, ids in todo.items():
            if ids:
                for i, mv in zip(ids, engines[k].best([boards[i].fen() for i in ids])):
                    boards[i].push_uci(mv)
    for i, b in enumerate(boards):
        if result[i] is None:
            result[i] = "1/2-1/2"  # move limit reached
    score = []
    for r, (w, _) in zip(result, sides):
        s = {"1-0": 1.0, "0-1": 0.0}.get(r, 0.5)
        score.append(s if w == "int8" else 1 - s)
    return np.array(score), result


def elo(s):
    s = min(max(s, 1e-3), 1 - 1e-3)
    return -400 * math.log10(1 / s - 1)


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    model, blob, path = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    max_plies = int(sys.argv[5]) if len(sys.argv) > 5 else 300
    ops = openings(path, n)
    games = [(f, "int8", "float") for f in ops] + [(f, "float", "int8") for f in ops]
    eng = {"int8": Backend("int8", model, blob), "float": Backend("float", model)}
    sc, res = play(eng, games, max_plies)
    N = len(ops)
    pair = sc[:N] + sc[N:]  # int8 score over the pair (0..2)
    m = pair.mean() / 2
    se = pair.std(ddof=1) / 2 / math.sqrt(N)
    same = int((pair == 1).sum())
    print(f"{2 * N} games ({N} openings x 2 colors): int8 {sc.sum():.1f} / {2 * N} = {100 * m:.1f} %")
    print(f"  int8 wins {int((sc == 1).sum())}, draws {int((sc == 0.5).sum())}, losses {int((sc == 0).sum())}; "
          f"pairs at 1-1: {same}")
    print(f"  Elo int8 - float: {elo(m):+.0f} (95% CI: {elo(m - 1.96 * se):+.0f} to {elo(m + 1.96 * se):+.0f})")
