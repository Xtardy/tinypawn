"""Export final checkpoints for the C engine port: flat fp32 weights + manifest, config, golden vectors.

Per model NAME (checkpoints/NAME.pt/.json) writes export/NAME/:
  weights.bin     all state_dict tensors, fp32 little-endian, concatenated in manifest order
  manifest.json   [{name, shape, offset (in floats), numel}], plus config and param count
  config.json     model Config (as trained)
  golden.npz      reference outputs (fp32 CPU, PyTorch) for the FENs of golden.json:
                  boards (N,64) u8, aux (N,2) i64, policy (N,4096) f32 (from*64+to, side-to-move frame),
                  value_logit (N,), and for FEN 0 the intermediates: x_emb (64,d), los (4,64,64),
                  gab_bias0 (H,64,64) of block 0, block_out (L,64,d), x_norm (64,d)
  golden.json     per FEN: fen, flip, top-5 legal moves (uci, logit), best move, value = sigmoid(value_logit)
"""

import json
import os
import sys

import chess
import numpy as np
import torch

from board import encode_fen
from engine import legal_moves
from model import load_ckpt, los_masks

FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "r3k2r/pppq1ppp/2npbn2/4p3/4P3/2NPBN2/PPPQ1PPP/R3K2R b KQkq - 3 8",
    "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
    "8/P7/8/8/8/8/6k1/4K3 w - - 0 1",
    "r1b1k2r/ppppnppp/2n2q2/2b5/3NP3/2P1B3/PP3PPP/RN1QKB1R w KQkq - 1 7",
]


def export(name: str, out_root: str = "export") -> None:
    m = load_ckpt(f"checkpoints/{name}")
    cfg = m.cfg
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)

    sd = m.state_dict()
    manifest, off = [], 0
    with open(os.path.join(out, "weights.bin"), "wb") as f:
        for k, t in sd.items():
            a = t.detach().to(torch.float32).contiguous().numpy().astype("<f4")
            f.write(a.tobytes())
            manifest.append({"name": k, "shape": list(a.shape), "offset": off, "numel": int(a.size)})
            off += int(a.size)
    cfgd = {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({"dtype": "float32-le", "total_floats": off, "config": cfgd, "tensors": manifest}, f, indent=1)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfgd, f, indent=2)

    enc = [encode_fen(fen) for fen in FENS]
    boards = torch.from_numpy(np.stack([e[0] for e in enc]).astype(np.int64))
    aux = torch.tensor([(e[1], e[2]) for e in enc], dtype=torch.long)

    caught = {}
    hooks = [m.blocks[0].gab.register_forward_hook(lambda mod, i, o: caught.__setitem__("gab0", o.detach()))]
    blk_out = []
    for b in m.blocks:
        hooks.append(b.register_forward_hook(lambda mod, i, o: blk_out.append(o.detach())))
    hooks.append(m.norm.register_forward_hook(lambda mod, i, o: caught.__setitem__("norm", o.detach())))
    with torch.inference_mode():
        pol, val = m(boards, aux)
    for h in hooks:
        h.remove()
    x_emb = m.piece(boards) + m.square_emb() + (m.castle(aux[:, 0]) + m.ep(aux[:, 1]))[:, None, :]
    los = los_masks(boards, m.rays, cfg.xray) if cfg.los_masks else torch.zeros(len(FENS), 0, 64, 64)

    np.savez(
        os.path.join(out, "golden.npz"),
        boards=boards.numpy().astype(np.uint8),
        aux=aux.numpy(),
        policy=pol.numpy().astype(np.float32),
        value_logit=val.numpy().astype(np.float32),
        x_emb=x_emb[0].detach().numpy(),
        los=los[0].numpy().astype(np.uint8),
        gab_bias0=caught["gab0"][0].numpy(),
        block_out=torch.stack([o[0] for o in blk_out]).numpy(),
        x_norm=caught["norm"][0].numpy(),
    )
    gold = []
    for i, fen in enumerate(FENS):
        b = chess.Board(fen)
        lm = legal_moves(b, enc[i][3])
        sc = sorted(((float(pol[i, j]), mv.uci()) for j, mv in lm), reverse=True)
        gold.append(
            {
                "fen": fen,
                "flip": bool(enc[i][3]),
                "castle": int(enc[i][1]),
                "ep": int(enc[i][2]),
                "best": sc[0][1],
                "top5": [[u, round(s, 5)] for s, u in sc[:5]],
                "value": float(torch.sigmoid(val[i])),
            }
        )
    with open(os.path.join(out, "golden.json"), "w") as f:
        json.dump(gold, f, indent=1)
    n = sum(t.numel() for t in sd.values())
    print(f"{name}: {n:,} floats, {len(manifest)} tensors, best moves {[g['best'] for g in gold]}")


if __name__ == "__main__":
    torch.set_num_threads(2)
    for name in sys.argv[1:]:
        export(name)
