"""float32 numpy reference of the original pawn model (d3xvn/pawn) + test-position generator.

Used for the pawn baseline in match_models.py and for the helpers shared by the tools
(encode_fen, legal_idx). The TinyPawn model itself is in tinypawn_ref.py.
"""
import importlib.util
import json
import os
import struct

import numpy as np

# Board encoding lives in train/board.py (identical to d3xvn/pawn); load it by path.
_spec = importlib.util.spec_from_file_location(
    "tp_board", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "train", "board.py"))
_board = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_board)
encode_fen, uci_to_idx = _board.encode_fen, _board.uci_to_idx

EPS = 1e-5


def load_safetensors(path):
    b = open(path, "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    h = json.loads(b[8 : 8 + n])
    base = 8 + n
    P = {}
    for k, v in h.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        raw = b[base + s : base + e]
        if v["dtype"] == "BF16":
            a = (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        elif v["dtype"] == "F32":
            a = np.frombuffer(raw, dtype="<f4")
        else:
            raise ValueError(v["dtype"])
        P[k] = a.reshape(v["shape"]).astype(np.float32)
    return P


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def ln(x, w, b):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + EPS) * w + b


def gelu(x):
    from math import erf
    return 0.5 * x * (1 + np.vectorize(erf)(x / np.sqrt(2)).astype(np.float32))


def silu(x):
    with np.errstate(over="ignore"):
        return x / (1 + np.exp(-x))


def lin(P, n, x):
    y = x @ P[n + ".weight"].T
    return y + P[n + ".bias"] if n + ".bias" in P else y


def forward(P, c, board, castle, ep, stats=None):
    """One position. stats: dict name -> max |x|, updated in place (calibration)."""
    D, H = c["dim"], c["heads"]
    hd = D // H

    def st(k, a):
        if stats is not None:
            stats[k] = max(stats.get(k, 0.0), float(np.abs(a).max()))

    def grow(k, before, after):
        if stats is not None:
            r = float((np.abs(after).max(1) / np.maximum(np.abs(before).max(1), 1e-30)).max())
            stats[k] = max(stats.get(k, 0.0), r)

    x = P["piece.weight"][board] + P["square"] + P["castle.weight"][castle] + P["ep.weight"][ep]
    st("res", x)
    for l in range(c["layers"]):
        p = f"blocks.{l}."
        y = rms(x, P[p + "n1.weight"])
        st(f"{l}.y1", y)
        qkv = (y @ P[p + "qkv.weight"].T).reshape(64, 3, H, hd).transpose(1, 2, 0, 3)  # 3,H,64,hd
        q, k, v = rms(qkv[0], P[p + "qn.weight"]), rms(qkv[1], P[p + "kn.weight"]), qkv[2]
        st(f"{l}.q", q); st(f"{l}.k", k); st(f"{l}.v", v)
        s = q @ k.transpose(0, 2, 1) * hd ** -0.5
        if c["gab"]:
            g = p + "gab."
            z = y.reshape(64, c["gab_pool"], -1).mean(-1).reshape(-1)
            z = ln(gelu(lin(P, g + "compress", z)), P[g + "norm1.weight"], P[g + "norm1.bias"])
            z = gelu(lin(P, g + "mix", z)).reshape(H, c["gab_templates"])
            z = ln(z, P[g + "norm2.weight"], P[g + "norm2.bias"])
            s = s + lin(P, "templates", z).reshape(H, 64, 64)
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
        gu = y2 @ P[p + "up.weight"].T
        hid = gu.shape[-1] // 2
        h = silu(gu[:, :hid]) * gu[:, hid:]
        st(f"{l}.h", h)
        xn = x + h @ P[p + "down.weight"].T
        grow(f"{l}.gm", x, xn)
        x = xn
        st("res", x)
    x = rms(x, P["norm.weight"])
    st("fin", x)
    pol = lin(P, "pq", x) @ lin(P, "pk", x).T * c["policy_dim"] ** -0.5
    v = gelu(lin(P, "v2", gelu(lin(P, "v1", x)).reshape(-1)))
    return pol.reshape(-1), float(lin(P, "v3", v)[0])


def legal_idx(b, flip):
    out = []
    for mv in b.legal_moves:
        if mv.promotion and mv.promotion != 5:  # chess.QUEEN
            continue
        out.append((uci_to_idx(mv.uci(), flip), mv))
    return out


def gen_positions(P, c, n_games, seed, max_ply=120, temp=1.0):
    import chess
    rng = np.random.default_rng(seed)
    fens = []
    for _ in range(n_games):
        b = chess.Board()
        while not b.is_game_over() and b.ply() < max_ply:
            fens.append(b.fen())
            board, cs, ep, flip = encode_fen(b.fen())
            pol, _ = forward(P, c, board.astype(np.int64), cs, ep)
            leg = legal_idx(b, flip)
            sc = np.array([pol[i] for i, _ in leg]) / temp
            p = np.exp(sc - sc.max()); p /= p.sum()
            b.push(leg[rng.choice(len(leg), p=p)][1])
    return fens


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="ref/pawn-1m.safetensors")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args()
    c = json.load(open(a.weights.replace(".safetensors", ".json")))
    c = {"dim": c["dim"], "layers": c["layers"], "heads": c["heads"], "mlp_mult": c["mlp_mult"], "gab": c["gab"],
         "gab_pool": c["gab_pool"], "gab_hidden": c["gab_hidden"], "gab_templates": c["gab_templates"],
         "policy_dim": c["policy_dim"], "value_dim": c["value_dim"]}
    P = load_safetensors(a.weights)
    fens = gen_positions(P, c, a.games, a.seed)
    open(a.out, "w").write("\n".join(fens) + "\n")
    print(f"{len(fens)} positions -> {a.out}")
