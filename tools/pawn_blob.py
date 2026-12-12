"""Blob writer shared by the converters: `Blob` appends int8 rows with per-row scales and float vectors.

tinypawn_blob.py uses `Blob` to write the TinyPawn blob. The `build` / `calibrate` / CLI below are the
converter for the original pawn weights (d3xvn/pawn); they are not needed for TinyPawn.
"""
import argparse
import struct

import numpy as np

MAGIC = 0x314E5750


def cfg_default():
    return dict(dim=96, layers=8, heads=4, mlp_mult=2.0, gab=True, gab_pool=4, gab_hidden=32,
                gab_templates=16, policy_dim=32, value_dim=8)


class Blob:
    def __init__(self):
        self.buf = bytearray(64)  # header filled in at the end

    def pad(self):
        self.buf += b"\0" * (-len(self.buf) % 4)

    def vec(self, a):
        self.buf += np.asarray(a, dtype="<f4").ravel().tobytes()

    def lin(self, w, b=None, group=1):
        """w (out, in) float -> int8 per row (or per group of rows) + scales (+ bias)."""
        w = np.asarray(w, dtype=np.float32)
        s = np.maximum(np.abs(w).max(axis=1), 1e-12) / 127.0
        if group > 1:
            s = np.repeat(s.reshape(-1, group).max(1), group)
        q = np.clip(np.rint(w / s[:, None]), -127, 127).astype(np.int8)
        self.buf += q.tobytes()
        self.pad()
        self.vec(s)
        if b is not None:
            self.vec(b)


def build(P, S, c):
    """P: float parameters, S: activation scales ('s_res', 's_fin', 'blocks': [[7 floats]...])."""
    D, L, H = c["dim"], c["layers"], c["heads"]
    HID = int(c["mlp_mult"] * D)
    B = Blob()
    B.vec([S["s_res"], S["s_fin"], 0, 0])
    B.vec(P["piece.weight"])
    B.vec(P["square"])
    B.vec(P["castle.weight"])
    B.vec(P["ep.weight"])
    if c["gab"]:
        B.lin(P["templates.weight"], P["templates.bias"], group=64)
    for l in range(L):
        p = f"blocks.{l}."
        B.vec(list(S["blocks"][l]) + [0] * (16 - len(S["blocks"][l])))
        B.vec(P[p + "n1.weight"])
        B.lin(P[p + "qkv.weight"])
        B.vec(P[p + "qn.weight"])
        B.vec(P[p + "kn.weight"])
        if c["gab"]:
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
    hdr = [MAGIC, D, L, H, HID, int(c["gab"]), c["gab_pool"], c["gab_hidden"], c["gab_templates"],
           c["policy_dim"], c["value_dim"], 0, 0, 0, 0, total]
    B.buf[:64] = struct.pack("<16I", *hdr)
    return bytes(B.buf)


def random_params(c, seed=0):
    r = np.random.default_rng(seed)
    D, L, H = c["dim"], c["layers"], c["heads"]
    HID, GT, GH, GP = int(c["mlp_mult"] * D), c["gab_templates"], c["gab_hidden"], c["gab_pool"]
    PD, VD = c["policy_dim"], c["value_dim"]
    n = lambda *s: r.standard_normal(s).astype(np.float32) / np.sqrt(s[-1])
    one = lambda k: np.ones(k, np.float32)
    zero = lambda k: np.zeros(k, np.float32)
    P = {"piece.weight": n(13, D), "square": n(64, D), "castle.weight": n(16, D), "ep.weight": n(9, D),
         "templates.weight": n(4096, GT), "templates.bias": zero(4096), "norm.weight": one(D)}
    for l in range(L):
        p = f"blocks.{l}."
        P.update({p + "n1.weight": one(D), p + "qkv.weight": n(3 * D, D), p + "qn.weight": one(D // H),
                  p + "kn.weight": one(D // H), p + "proj.weight": n(D, D), p + "n2.weight": one(D),
                  p + "up.weight": n(2 * HID, D), p + "down.weight": n(D, HID),
                  p + "gab.compress.weight": n(GH, 64 * GP), p + "gab.compress.bias": zero(GH),
                  p + "gab.norm1.weight": one(GH), p + "gab.norm1.bias": zero(GH),
                  p + "gab.mix.weight": n(H * GT, GH), p + "gab.mix.bias": zero(H * GT),
                  p + "gab.norm2.weight": one(GT), p + "gab.norm2.bias": zero(GT)})
    for name, (o, i) in {"pq": (PD, D), "pk": (PD, D), "v1": (VD, D), "v2": (64, 64 * VD), "v3": (1, 64)}.items():
        P[name + ".weight"], P[name + ".bias"] = n(o, i), zero(o)
    S = {"s_res": 4 / 32767, "s_fin": 4 / 127, "blocks": [[4 / 127] * 7 + [4.0, 4.0]] * L}
    return P, S


def calibrate(P, c, fens, margin=1.0):
    """Static scales = max |activation| over the calibration positions."""
    from pawn_ref import encode_fen, forward
    stats = {}
    for f in fens:
        board, cs, ep, _ = encode_fen(f)
        forward(P, c, board.astype(np.int64), cs, ep, stats)
    S = {"s_res": stats["res"] * margin / 32767, "s_fin": stats["fin"] * margin / 127, "blocks": []}
    for l in range(c["layers"]):
        S["blocks"].append([stats[f"{l}.{k}"] * margin / 127 for k in ("y1", "q", "k", "v", "a", "y2", "h")] +
                           [stats[f"{l}.ga"], stats[f"{l}.gm"]])
    return S


if __name__ == "__main__":
    import json
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    ap = argparse.ArgumentParser()
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--weights", help="pawn safetensors (config .json next to it)")
    ap.add_argument("--calib", help="FEN file for calibration")
    ap.add_argument("--ncalib", type=int, default=400)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    if a.random:
        c = cfg_default()
        blob = build(*random_params(c), c)
    else:
        from pawn_ref import load_safetensors
        c = json.load(open(a.weights.replace(".safetensors", ".json")))
        P = load_safetensors(a.weights)
        fens = [l.strip() for l in open(a.calib) if l.strip()]
        fens = [fens[i] for i in np.linspace(0, len(fens) - 1, min(a.ncalib, len(fens))).astype(int)]
        S = calibrate(P, c, fens)
        print("s_res", S["s_res"] * 32767, "s_fin", S["s_fin"] * 127)
        blob = build(P, S, c)
    open(a.out, "wb").write(blob)
    print(f"{a.out}: {len(blob)} bytes")
