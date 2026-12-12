"""Writes the INT8 TinyPawn blob read by engine/pawn_int8.c (same order as layout()).

  python -I tools/tinypawn_blob.py --model MODEL_DIR --calib ref/calib.fen -o build/david.bin
  python -I tools/tinypawn_blob.py --model MODEL_DIR --random -o build/rand.bin   (speed only)
"""
import argparse
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pawn_blob import Blob  # noqa: E402
from tinypawn_ref import forward, load_model  # noqa: E402

MAGIC = 0x31575054  # "TPW1"
NF = 4


def build(P, S, c):
    D, L, H = c["dim"], c["layers"], c["heads"]
    HID = int(c["mlp_mult"] * D)
    assert c["rel_gab"] and c["los_masks"] and c["xray"] and c["unique_blocks"] == L and c["pos"] == "square"
    B = Blob()
    B.vec([0, S["s_fin"], 0, 0])
    B.vec(P["piece.weight"]); B.vec(P["square"]); B.vec(P["castle.weight"]); B.vec(P["ep.weight"])
    B.lin(P["templates.weight"], P["templates.bias"])
    for l in range(L):
        p = f"blocks.{l}."
        B.vec(list(S["blocks"][l]) + [0] * (16 - len(S["blocks"][l])))
        B.vec(P[p + "n1.weight"])
        B.lin(P[p + "qkv.weight"])
        B.vec(P[p + "qn.weight"]); B.vec(P[p + "kn.weight"])
        g = p + "gab."
        B.lin(P[g + "compress.weight"], P[g + "compress.bias"])
        B.vec(P[g + "norm1.weight"]); B.vec(P[g + "norm1.bias"])
        B.lin(P[g + "mix.weight"], P[g + "mix.bias"])
        B.vec(P[g + "norm2.weight"]); B.vec(P[g + "norm2.bias"])
        B.lin(P[p + "proj.weight"])
        B.vec(P[p + "n2.weight"])
        B.lin(P[p + "up.weight"])
        B.lin(P[p + "down.weight"])
    B.vec(P["norm.weight"])
    for n in ("pq", "pk", "v1", "v2", "v3"):
        B.lin(P[n + ".weight"], P[n + ".bias"])
    total = len(B.buf)
    hdr = [MAGIC, D, L, H, HID, NF, c["gab_pool"], c["gab_hidden"], c["gab_templates"],
           c["policy_dim"], c["value_dim"], 0, 0, 0, 0, total]
    B.buf[:64] = struct.pack("<16I", *hdr)
    return bytes(B.buf)


def smooth(P, c, stats, alpha, which=("h", "v", "y2")):
    """Per-channel smoothing (SmoothQuant): activation_j / c_j, consumer weights * c_j. Exact in float.
    c_j = (m_j / max m)^alpha ; alpha = 0 changes nothing."""
    P = dict(P)
    D, L = c["dim"], c["layers"]
    HID = int(c["mlp_mult"] * D)
    for l in range(L):
        p = f"blocks.{l}."
        for w in which:
            m = np.maximum(stats[f"{l}.{w}_ch"], 1e-6)
            cj = ((m / m.max()) ** alpha).astype(np.float32)
            if w == "h":    # h = silu(g) * u : u / c, columns of down * c
                up = P[p + "up.weight"].copy(); up[HID:] /= cj[:, None]; P[p + "up.weight"] = up
                P[p + "down.weight"] = P[p + "down.weight"] * cj[None, :]
            elif w == "v":  # v / c (rows 2D..3D of qkv), columns of proj * c
                qkv = P[p + "qkv.weight"].copy(); qkv[2 * D:] /= cj[:, None]; P[p + "qkv.weight"] = qkv
                P[p + "proj.weight"] = P[p + "proj.weight"] * cj[None, :]
            elif w == "y2":  # n2 weights / c, columns of up * c
                P[p + "n2.weight"] = P[p + "n2.weight"] / cj
                P[p + "up.weight"] = P[p + "up.weight"] * cj[None, :]
    return P


def calibrate(P, c, fens, margin=1.0, h_margin=1.3):
    from pawn_ref import encode_fen
    stats = {}
    for f in fens:
        board, cs, ep, _ = encode_fen(f)
        forward(P, c, board.astype(np.int64), cs, ep, stats)
    # h (MLP hidden) gets 30 % headroom: its max on 400 calibration positions is exceeded in play
    # (David v1 int8 puzzles 74.99 -> 77.24 %, float 77.52 %)
    S = {"s_fin": stats["fin"] * margin / 127, "blocks": [], "stats": stats}
    for l in range(c["layers"]):
        S["blocks"].append([stats[f"{l}.{k}"] * margin * (h_margin if k == "h" else 1.0) / 127
                            for k in ("y1", "q", "k", "v", "a", "y2", "h")] +
                           [stats[f"{l}.ga"], stats[f"{l}.gm"]])
    return S


def random_scales(c):
    return {"s_fin": 4 / 127, "blocks": [[4 / 127] * 7 + [4.0, 4.0]] * c["layers"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder with config.json, manifest.json, weights.bin")
    ap.add_argument("--calib", help="FEN file for calibration")
    ap.add_argument("--ncalib", type=int, default=400)
    ap.add_argument("--random", action="store_true", help="arbitrary scales (speed benchmark)")
    ap.add_argument("--alpha", type=float, default=0.5, help="per-channel smoothing (0 = none)")
    ap.add_argument("--smooth", default="h,v,y2")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    P, c = load_model(a.model)
    if a.random:
        S = random_scales(c)
    else:
        fens = [l.strip() for l in open(a.calib) if l.strip()]
        fens = [fens[i] for i in np.linspace(0, len(fens) - 1, min(a.ncalib, len(fens))).astype(int)]
        S = calibrate(P, c, fens)
        if a.alpha > 0:
            P = smooth(P, c, S["stats"], a.alpha, a.smooth.split(","))
            S = calibrate(P, c, fens)
        st = S["stats"]
        print(f"max |res| {st['res']:.0f}, max |GAB bias| {max(st[f'{l}.bias'] for l in range(c['layers'])):.1f}, "
              f"max attn/mlp growth {max(b[7] for b in S['blocks']):.1f}/{max(b[8] for b in S['blocks']):.1f}")
    blob = build(P, S, c)
    open(a.out, "wb").write(blob)
    print(f"{a.out}: {len(blob)} bytes")
