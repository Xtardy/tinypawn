"""TinyPawn v1 float32 numpy reference (bundle model.py, inference, loop-free) + weights.bin loading.

Differences from PAWN: 2D relative GAB (225 x 16 shared templates), line-of-sight masks + X-rays
(4 fixed channels, coefficients = last 4 mix outputs per head), RMSNorm eps = fp32 machine eps.
"""
import json
import os

import numpy as np

EPS_RMS = float(np.finfo(np.float32).eps)
EPS_LN = 1e-5
DIRS = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]  # 0-3 orthogonal, 4-7 diagonal


def load_model(folder):
    c = json.load(open(os.path.join(folder, "config.json")))
    m = json.load(open(os.path.join(folder, "manifest.json")))
    raw = np.fromfile(os.path.join(folder, "weights.bin"), dtype="<f4")
    P = {}
    for t in m["tensors"]:
        n = int(np.prod(t["shape"]))
        P[t["name"]] = raw[t["offset"] : t["offset"] + n].reshape(t["shape"])
    return P, c


def rel_idx():
    sq = np.arange(64)
    r, f = sq // 8, sq % 8
    return (r[:, None] - r[None, :] + 7) * 15 + (f[:, None] - f[None, :] + 7)


REL = rel_idx()


def los_codes(board):
    """(64, 64) int8 : mask channel (0..3) where j is seen from i, -1 otherwise.
    0 direct orthogonal, 1 direct diagonal, 2 orthogonal through a piece, 3 diagonal through a piece."""
    code = np.full((64, 64), -1, np.int8)
    for i in range(64):
        r, f = divmod(i, 8)
        for d, (dr, df) in enumerate(DIRS):
            n = 0
            for k in range(1, 8):
                rr, ff = r + dr * k, f + df * k
                if not (0 <= rr < 8 and 0 <= ff < 8):
                    break
                j = rr * 8 + ff
                if n <= 1:
                    code[i, j] = (0 if d < 4 else 1) + 2 * n
                n += board[j] != 0
                if n > 1:
                    break
    return code


def los_masks(board):
    code = los_codes(board)
    return np.stack([(code == m).astype(np.float32) for m in range(4)])


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS_RMS) * w


def ln(x, w, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + EPS_LN) * w + b


def gelu(x):
    from math import erf
    return (0.5 * x * (1 + np.vectorize(erf)(x / np.sqrt(2)))).astype(np.float32)


def silu(x):
    with np.errstate(over="ignore"):
        return x / (1 + np.exp(-x))


def lin(P, n, x):
    y = x @ P[n + ".weight"].T
    return y + P[n + ".bias"] if n + ".bias" in P else y


def forward(P, c, board, castle, ep, stats=None, trace=None):
    """board (64,) int, castle, ep -> logits (4096,), value_logit. stats: max |x| (calibration).
    trace : dict filled with x_emb, los, gab_bias0, block_out (comparison with the golden)."""
    D, H = c["dim"], c["heads"]
    hd = D // H
    GT = c["gab_templates"]

    def st(k, a):
        if stats is not None:
            stats[k] = max(stats.get(k, 0.0), float(np.abs(a).max()))

    def ch(k, a):  # max |a| per channel (last axis), for per-channel smoothing at export
        if stats is not None:
            m = np.abs(a).reshape(-1, a.shape[-1]).max(0)
            stats[k] = np.maximum(stats.get(k, 0.0), m)

    def grow(k, before, after):
        if stats is not None:
            r = float((np.abs(after).max(1) / np.maximum(np.abs(before).max(1), 1e-30)).max())
            stats[k] = max(stats.get(k, 0.0), r)

    x = P["piece.weight"][board] + P["square"] + P["castle.weight"][castle] + P["ep.weight"][ep]
    los = los_masks(board)
    if trace is not None:
        trace["x_emb"], trace["los"], trace["block_out"] = x.copy(), los, []
    st("res", x)
    for l in range(c["layers"]):
        p = f"blocks.{l}."
        y = rms(x, P[p + "n1.weight"])
        st(f"{l}.y1", y)
        qkv = (y @ P[p + "qkv.weight"].T).reshape(64, 3, H, hd).transpose(1, 2, 0, 3)
        q, k, v = rms(qkv[0], P[p + "qn.weight"]), rms(qkv[1], P[p + "kn.weight"]), qkv[2]
        st(f"{l}.q", q); st(f"{l}.k", k); st(f"{l}.v", v)
        ch(f"{l}.v_ch", v.transpose(1, 0, 2).reshape(64, D))
        g = p + "gab."
        z = y.reshape(64, c["gab_pool"], -1).mean(-1).reshape(-1)
        z = ln(gelu(lin(P, g + "compress", z)), P[g + "norm1.weight"], P[g + "norm1.bias"])
        z = gelu(lin(P, g + "mix", z)).reshape(H, -1)
        z = ln(z, P[g + "norm2.weight"], P[g + "norm2.bias"])
        T = z[:, :GT] @ P["templates.weight"].T + P["templates.bias"]  # (H, 225)
        bias = T[:, REL] + np.einsum("hm,mij->hij", z[:, GT:], los)
        st(f"{l}.bias", bias)
        if trace is not None and l == 0:
            trace["gab_bias0"] = bias
        s = q @ k.transpose(0, 2, 1) * hd ** -0.5 + bias
        s = s - s.max(-1, keepdims=True)
        a = np.exp(s)
        a = a / a.sum(-1, keepdims=True)
        o = (a @ v).transpose(1, 0, 2).reshape(64, D)
        st(f"{l}.a", o)
        xn = x + o @ P[p + "proj.weight"].T
        grow(f"{l}.ga", x, xn)
        x = xn
        st("res", x)
        y2 = rms(x, P[p + "n2.weight"])
        st(f"{l}.y2", y2)
        ch(f"{l}.y2_ch", y2)
        gu = y2 @ P[p + "up.weight"].T
        hid = gu.shape[-1] // 2
        h = silu(gu[:, :hid]) * gu[:, hid:]
        st(f"{l}.h", h)
        ch(f"{l}.h_ch", h)
        xn = x + h @ P[p + "down.weight"].T
        grow(f"{l}.gm", x, xn)
        x = xn
        st("res", x)
        if trace is not None:
            trace["block_out"].append(x.copy())
    x = rms(x, P["norm.weight"])
    st("fin", x)
    if trace is not None:
        trace["x_norm"] = x
    pol = lin(P, "pq", x) @ lin(P, "pk", x).T * c["policy_dim"] ** -0.5
    v = gelu(lin(P, "v2", gelu(lin(P, "v1", x)).reshape(-1)))
    return pol.reshape(-1), float(lin(P, "v3", v)[0])


def check_golden(folder):
    P, c = load_model(folder)
    g = np.load(os.path.join(folder, "golden.npz"))
    worst = 0.0
    for b in range(g["boards"].shape[0]):
        tr = {} if b == 0 else None
        pol, v = forward(P, c, g["boards"][b].astype(np.int64), int(g["aux"][b, 0]), int(g["aux"][b, 1]), trace=tr)
        e = np.abs(pol - g["policy"][b]).max() / (np.abs(g["policy"][b]).max() + 1e-9)
        worst = max(worst, e)
        if tr is not None:
            def rel(a, r):
                return float(np.abs(np.asarray(a) - r).max() / (np.abs(r).max() + 1e-9))
            print(f"  FEN0 : x_emb {rel(tr['x_emb'], g['x_emb']):.1e}, los {rel(tr['los'], g['los']):.1e}, "
                  f"gab_bias0 {rel(tr['gab_bias0'], g['gab_bias0']):.1e}, "
                  f"blocs {max(rel(a, r) for a, r in zip(tr['block_out'], g['block_out'])):.1e}, "
                  f"x_norm {rel(tr['x_norm'], g['x_norm']):.1e}")
        print(f"  FEN{b} : relative logit error {e:.1e}, value {v:.4f} vs {float(g['value_logit'][b]):.4f}")
    return worst


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]:
        print(f)
        print(f"worst relative error on logits: {check_golden(f):.1e}")
