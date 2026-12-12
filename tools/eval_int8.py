"""Compares the INT8 TinyPawn kernel (build/eval_pc) against the float reference on test positions.

  python -I tools/eval_int8.py MODEL BLOB FEN_FILE [n_positions]   (run from the repo root, needs build/)
"""
import os, struct, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import chess
from pawn_ref import encode_fen, legal_idx
from tinypawn_ref import forward, load_model

def main(model, blob, fens_path, n=300, exe="build/eval_pc"):
    """model: TinyPawn folder (config.json, manifest.json, weights.bin)."""
    fens = [l.strip() for l in open(fens_path) if l.strip()]
    fens = [fens[i] for i in np.linspace(0, len(fens) - 1, min(n, len(fens))).astype(int)]
    cache = fens_path + f".{os.path.basename(os.path.normpath(model))}.ref{len(fens)}.npz"
    recs, legs = [], []
    for f in fens:
        b = chess.Board(f); board, cs, ep, flip = encode_fen(f)
        leg = legal_idx(b, flip); legs.append(leg)
        recs.append(bytes(board.astype(np.uint8)) + bytes([cs, ep]) + struct.pack("<H", len(leg)) +
                    struct.pack(f"<{len(leg)}H", *[i for i, _ in leg]))
    if os.path.exists(cache):
        ref = np.load(cache, allow_pickle=True)["ref"]
    else:
        P, c = load_model(model)
        ref = []
        for f, leg in zip(fens, legs):
            board, cs, ep, _ = encode_fen(f)
            pol, v = forward(P, c, board.astype(np.int64), cs, ep)
            ref.append((np.array([pol[i] for i, _ in leg], np.float32), v))
        np.savez(cache, ref=np.array(ref, dtype=object))
    open("build/pos.bin", "wb").write(b"".join(recs))
    subprocess.run([exe, blob, "build/pos.bin", "build/out.bin"], check=True)
    out = np.fromfile("build/out.bin", dtype="<f4")
    o, agree, top3, err, verr = 0, 0, 0, [], []
    for (rl, rv), leg in zip(ref, legs):
        k = len(leg); ql = out[o:o + k]; qv = out[o + k]; o += k + 1
        agree += int(np.argmax(ql) == np.argmax(rl))
        top3 += int(np.argmax(rl) in np.argsort(-ql)[:3])
        err.append(np.abs(ql - rl).mean())
        verr.append(abs(1 / (1 + np.exp(-qv)) - 1 / (1 + np.exp(-rv))))
    N = len(ref)
    print(f"{N} positions: identical best move {100*agree/N:.1f} %, in INT8 top-3 {100*top3/N:.1f} %, "
          f"mean logit error {np.mean(err):.3f}, value error (prob) {np.mean(verr):.3f}")

if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    main(*sys.argv[1:4], *(int(x) for x in sys.argv[4:5]))
