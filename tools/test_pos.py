"""Compares engine/chess_pos.c (build/test_pos) against python-chess on random games + puzzles.

  gcc -O2 -Iengine -o build/test_pos pc/test_pos.c engine/chess_pos.c
  python -I tools/test_pos.py [puzzles.csv]      (run from the repo root; without a csv: random games only)
"""
import csv, random, subprocess, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chess
from pawn_ref import encode_fen, legal_idx

PUZZLES = sys.argv[1] if len(sys.argv) > 1 else "puzzles.csv"

def expect(b):
    fen = b.fen()
    bd, c, e, flip = encode_fen(fen)
    ix = sorted(i for i, _ in legal_idx(b, flip))
    return "|".join([fen, " ".join(sorted(m.uci() for m in b.legal_moves)), ",".join(map(str, bd)), str(c), str(e),
                     " ".join(map(str, ix)), str(int(b.is_check()))])

rng = random.Random(0)
starts = [chess.STARTING_FEN] * 3000
if os.path.exists(PUZZLES):
    starts += [r["FEN"] for r in csv.DictReader(open(PUZZLES))][:3000]
lines, exp = [], []
for f in starts:
    b = chess.Board(f); mv = []; exp.append(expect(b))
    for _ in range(rng.randint(0, 250)):
        ms = list(b.legal_moves)
        if not ms: break
        # favor castling, en passant captures and promotions
        sp = [m for m in ms if b.is_castling(m) or b.is_en_passant(m) or m.promotion]
        m = rng.choice(sp) if sp and rng.random() < 0.5 else rng.choice(ms)
        b.push(m); mv.append(m.uci()); exp.append(expect(b))
    lines.append(f + "|" + " ".join(mv))
out = subprocess.run(["build/test_pos"], input="\n".join(lines) + "\n", capture_output=True, text=True).stdout.splitlines()
bad = [(o, e) for o, e in zip(out, exp) if o != e]
print(f"{len(exp)} positions, {len(out)} outputs, {len(bad)} differences")
for o, e in bad[:3]:
    print("C :", o[:300]); print("py:", e[:300])
