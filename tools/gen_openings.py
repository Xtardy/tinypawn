"""Neutral openings: 8 to 16 plies, each move sampled (temperature T) from the policy of an engine
picked at random among those given (pawn:/tp:, see match_models.py). Keeps positions with equal material (+/-1),
no duplicates, game not finished.

  python -I tools/gen_openings.py N SEED OUTPUT ENGINE [ENGINE...]
"""
import sys
import os
from concurrent.futures import ProcessPoolExecutor

import chess
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from match import material  # noqa: E402
from pawn_ref import encode_fen, legal_idx  # noqa: E402

T = 1.0
_E = []


def _init(specs):
    import match_models as mm
    for s in specs:
        mm._init(s)
        _E.append(mm._M)


def _one(seed):
    rng = np.random.default_rng(seed)
    b = chess.Board()
    for _ in range(int(rng.integers(8, 17))):
        if b.is_game_over():
            return None
        fwd, P, c = _E[int(rng.integers(len(_E)))]
        board, cs, ep, flip = encode_fen(b.fen())
        pol, _ = fwd(P, c, board.astype(np.int64), cs, ep)
        leg = legal_idx(b, flip)
        sc = np.array([pol[i] for i, _ in leg]) / T
        p = np.exp(sc - sc.max())
        b.push(leg[rng.choice(len(leg), p=p / p.sum())][1])
    if b.is_game_over() or abs(material(b)) > 1:
        return None
    return b.fen()


if __name__ == "__main__":
    if len(sys.argv) < 5 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    n, seed, out, specs = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4:]
    seen, fens = set(), []
    with ProcessPoolExecutor(os.cpu_count(), initializer=_init, initargs=(specs,)) as pool:
        k = 0
        while len(fens) < n:
            for f in pool.map(_one, range(seed * 10**6 + k, seed * 10**6 + k + 2 * n), chunksize=8):
                key = " ".join(f.split()[:4]) if f else None
                if f and key not in seen and len(fens) < n:
                    seen.add(key)
                    fens.append(f)
            k += 2 * n
    open(out, "w").write("\n".join(fens) + "\n")
    print(f"{len(fens)} openings -> {out}")
