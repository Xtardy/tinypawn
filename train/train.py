"""Train TinyPawn (PyTorch) matching d3xvn/pawn's exact loss, schedule, and Muon+AdamW setup."""

import argparse
import glob
import json
import os
import time
import zipfile
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from engine import Engine, puzzle_accuracy
from model import Config, Pawn, count_params, load_ckpt, save_ckpt
from prep import POLICY_TAU

PAD = 65535


def has_native_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability()[0] >= 8


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Newton-Schulz orthogonalization matching Keller Jordan / MLX Muon."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if (G.is_cuda and has_native_bf16()) else G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class Muon(torch.optim.Optimizer):
    """Minimal exact Muon optimizer for 2D block weights (matches MLX optim.Muon)."""

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
    ):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "buf" not in st:
                    st["buf"] = torch.zeros_like(g)
                buf = st["buf"]
                buf.mul_(beta).add_(g)
                u = g.add(buf, alpha=beta) if nesterov else buf
                u = zeropower_via_newtonschulz5(u, steps=ns_steps)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(u, alpha=-lr * scale)


def npz_len(path: str) -> int:
    """Rows of the first array of an (uncompressed) npz, read from its header only."""
    with zipfile.ZipFile(path) as zf, zf.open(zf.namelist()[0]) as f:
        version = np.lib.format.read_magic(f)
        hdr = (
            np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        )
        return hdr(f)[0][0]


def load_split(paths: list[str]) -> dict[str, np.ndarray]:
    sizes = [npz_len(p) for p in paths]
    with np.load(paths[0]) as z:
        out = {k: np.empty((sum(sizes),) + z[k].shape[1:], z[k].dtype) for k in z.files}
    pos = 0
    for p, n in zip(paths, sizes):
        with np.load(p) as z:
            for k in out:
                out[k][pos : pos + n] = z[k]
        pos += n
    if "pol_idx" in out:
        out["pol_idx"][out["pol_idx"] == PAD] = 0
    return out


def lr_mult(step: int, total_steps: int, warmup: int, decay_start: int) -> float:
    if step <= warmup:
        return step / max(1, warmup)
    if step <= decay_start:
        return 1.0
    rem = max(1, total_steps - decay_start)
    return max(0.0, (total_steps - step) / rem)


def compute_losses(
    model,
    boards,
    aux,
    pol_idx,
    pol_p,
    value,
    body_dtype,
    num_layers=None,
    supervise_from=None,
    t_pol=None,
    kd_w=0.0,
):
    pol, v = model(boards, aux, num_layers=num_layers, body_dtype=body_dtype, supervise_from=supervise_from)
    S = pol.shape[0] // boards.shape[0]  # > 1 with deep supervision: targets repeated per supervised step
    if S > 1:
        pol_idx, pol_p, value = pol_idx.repeat(S, 1), pol_p.repeat(S, 1), value.repeat(S)
    logp = F.log_softmax(pol, dim=-1)
    pl = -(logp.gather(-1, pol_idx) * pol_p).sum(dim=-1).mean()
    if (
        t_pol is not None
    ):  # distillation: teacher's full move distribution mixed with the Stockfish top-5 target
        pl = (1.0 - kd_w) * pl - kd_w * (F.softmax(t_pol.float(), dim=-1) * logp).sum(dim=-1).mean()
    vl = F.binary_cross_entropy_with_logits(v, value)
    B = boards.shape[0]
    acc = (pol[-B:].argmax(dim=-1) == pol_idx[-B:, 0]).float().mean()  # last step
    return pl, vl, acc


def lichess_q_targets(pol_idx, pol_p, value, tau=POLICY_TAU):
    """Per-move win prob of the (up to K) Stockfish lines, recovered from the soft policy:
    p_k / p_0 = exp((q_k - q_0) / tau) and q_0 = value (first line). Mask = line present."""
    lp = torch.log(pol_p.clamp_min(1e-12))
    q = (value[:, None] + tau * (lp - lp[:, :1])).clamp(0.0, 1.0)
    return q, (pol_p > 0).float()


def av_losses(model, boards, aux, body_dtype, lichess=None, cb=None):
    """Action-value training. lichess = (pol_idx, pol_p, value) for the first rows (policy/value losses
    + q of their top lines); cb = (mv, q) ChessBench records for the remaining rows (one move each)."""
    pol, v, q = model(boards, aux, body_dtype=body_dtype, return_q=True)
    out = {}
    n_l = 0 if lichess is None else lichess[0].shape[0]
    if lichess is not None:
        pol_idx, pol_p, value = lichess
        logp = F.log_softmax(pol[:n_l], dim=-1)
        out["pol"] = -(logp.gather(-1, pol_idx) * pol_p).sum(dim=-1).mean()
        out["val"] = F.binary_cross_entropy_with_logits(v[:n_l], value)
        out["acc"] = (pol[:n_l].argmax(dim=-1) == pol_idx[:, 0]).float().mean()
        qt, qm = lichess_q_targets(pol_idx, pol_p, value)
        ql = F.binary_cross_entropy_with_logits(q[:n_l].gather(-1, pol_idx), qt, reduction="none")
        out["q_l"] = (ql * qm).sum() / qm.sum().clamp_min(1.0)
    if cb is not None:
        mv, qv = cb
        out["q_cb"] = F.binary_cross_entropy_with_logits(q[n_l:].gather(-1, mv[:, None]).squeeze(-1), qv)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="tinypawn")
    ap.add_argument("--data", default="data/evals")
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--positions", type=int, default=2_000_000)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--value-weight", type=float, default=0.5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--decay-frac", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--puzzles-limit", type=int, default=2000)
    ap.add_argument("--final-puzzles-limit", type=int, default=10000)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--unique-blocks", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--no-gab", action="store_true")
    ap.add_argument("--rel-gab", action="store_true")
    ap.add_argument("--chess-masks", action="store_true")
    ap.add_argument("--los-masks", action="store_true")
    ap.add_argument("--xray", action="store_true", help="with --los-masks: + masks through exactly one piece")
    ap.add_argument(
        "--attack-masks", action="store_true", help="+ 2 masks: what each piece attacks (and transpose)"
    )
    ap.add_argument("--attack-counts", action="store_true", help="input: own / opponent attackers per square")
    ap.add_argument("--ternary", action="store_true")
    ap.add_argument("--pieces-only", action="store_true")
    ap.add_argument("--no-step-emb", action="store_true")
    ap.add_argument("--mlp-mult", type=float, default=2.0)
    ap.add_argument("--gab-hidden", type=int, default=32)
    ap.add_argument("--gab-pool", type=int, default=4)
    ap.add_argument("--value-head", choices=["full", "slim"], default="full")
    ap.add_argument("--pos", choices=["square", "rankfile"], default="square")
    ap.add_argument(
        "--depth-min",
        type=int,
        default=0,
        help="random training depth in [min,max] (0 = fixed)",
    )
    ap.add_argument("--depth-max", type=int, default=0)
    ap.add_argument("--deep-sup", type=int, default=0, help="TRM-style loss at every loop t >= N (0 = off)")
    ap.add_argument("--eval-extra-depths", type=str, default="")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--av-head", action="store_true", help="action-value head (win prob of every move)")
    ap.add_argument("--av-data", default="", help="ChessBench npz dir (boards, aux, mv, q): AV records")
    ap.add_argument("--av-frac", type=float, default=0.0, help="fraction of each batch from --av-data")
    ap.add_argument("--av-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--resume", action="store_true", help="continue from checkpoints/<name>.state.pt if present"
    )
    ap.add_argument(
        "--teacher", default="", help="checkpoint path (no extension) of a teacher Pawn: policy distillation"
    )
    ap.add_argument(
        "--distill-w", type=float, default=0.5, help="weight of the teacher target in the policy loss"
    )
    ap.add_argument(
        "--stop-after", type=int, default=0, help="exit after the first state save at step >= this"
    )
    args = ap.parse_args()
    if (
        args.resume
        and not os.path.exists(f"checkpoints/{args.name}.state.pt")
        and os.path.exists(f"checkpoints/{args.name}.pt")
    ):
        print(f"{args.name}: already finished (final checkpoint, no state): nothing to do", flush=True)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        body_dtype = torch.bfloat16 if has_native_bf16() else torch.float16
    else:
        body_dtype = None
    use_scaler = device == "cuda" and body_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    cfg = Config(
        dim=args.dim,
        layers=args.layers,
        unique_blocks=args.unique_blocks,
        heads=args.heads,
        gab=not args.no_gab,
        rel_gab=args.rel_gab,
        chess_masks=args.chess_masks,
        los_masks=args.los_masks,
        xray=args.xray,
        ternary=args.ternary,
        pieces_only=args.pieces_only,
        av_head=args.av_head,
        attack_masks=args.attack_masks,
        attack_counts=args.attack_counts,
        step_emb=not args.no_step_emb,
        mlp_mult=args.mlp_mult,
        gab_hidden=args.gab_hidden,
        gab_pool=args.gab_pool,
        value_head=args.value_head,
        pos=args.pos,
    )
    if args.depth_max:
        assert args.unique_blocks < args.layers, "depth sampling needs a looped model"
        assert 1 <= args.depth_min <= args.depth_max
    model = Pawn(cfg).to(device)
    n_params = count_params(model)
    print(
        f"{args.name}: {n_params:,} params | device={device} body_dtype={body_dtype} | {asdict(cfg)}",
        flush=True,
    )

    train_model = torch.compile(model) if (args.compile and device == "cuda") else model
    teacher = None
    if args.teacher:
        assert not (args.av_head or args.deep_sup), "distillation: plain policy/value training only"
        teacher = load_ckpt(args.teacher, device)
        teacher.requires_grad_(False)
        print(
            f"teacher {args.teacher}: {count_params(teacher):,} params, distill_w {args.distill_w}",
            flush=True,
        )

    shards = sorted(glob.glob(os.path.join(args.data, "train_*.npz")))
    train = load_split(shards)
    val = load_split([os.path.join(args.data, "val.npz")])
    av = None
    if args.av_data and args.av_frac > 0:
        assert args.av_head, "--av-data needs --av-head"
        av_shards = sorted(glob.glob(os.path.join(args.av_data, "train_*.npz")))
        av = load_split(av_shards)
        print(f"action-value records {len(av['q']):,} from {len(av_shards)} shards", flush=True)
    n_cb = int(round(args.batch * args.av_frac)) if av is not None else 0
    n_lb = args.batch - n_cb
    n_train = len(train["value"])
    n_val = len(val["value"])
    print(
        f"train {n_train:,} positions from {len(shards)} shards, val {n_val:,}",
        flush=True,
    )

    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if name.startswith("blocks.") and p.ndim == 2:
            muon_params.append(p)
        else:
            adam_params.append(p)
    opt_muon = Muon(muon_params, lr=args.muon_lr)
    opt_adam = torch.optim.AdamW(adam_params, lr=args.adam_lr, weight_decay=0.0)

    steps = args.positions // args.batch
    decay_start = int(steps * (1.0 - args.decay_frac))

    def get_av_batch(data, idx):
        return (
            torch.from_numpy(data["boards"][idx].astype(np.int64)).to(device, non_blocking=True),
            torch.from_numpy(data["aux"][idx].astype(np.int64)).to(device, non_blocking=True),
            torch.from_numpy(data["mv"][idx].astype(np.int64)).to(device, non_blocking=True),
            torch.from_numpy(data["q"][idx].astype(np.float32)).to(device, non_blocking=True),
        )

    def get_batch(data, idx):
        return (
            torch.from_numpy(data["boards"][idx].astype(np.int64)).to(device, non_blocking=True),
            torch.from_numpy(data["aux"][idx].astype(np.int64)).to(device, non_blocking=True),
            torch.from_numpy(data["pol_idx"][idx].astype(np.int64)).to(device, non_blocking=True),
            torch.from_numpy(data["pol_p"][idx].astype(np.float32)).to(device, non_blocking=True),
            torch.from_numpy(data["value"][idx].astype(np.float32)).to(device, non_blocking=True),
        )

    @torch.inference_mode()
    def evaluate():
        model.eval()
        tot = np.zeros(3, dtype=np.float64)
        n = 0
        for i in range(0, n_val, 2048):
            idx = np.arange(i, min(i + 2048, n_val))
            pl, vl, acc = compute_losses(model, *get_batch(val, idx), body_dtype=body_dtype)
            k = len(idx)
            tot += np.array([pl.item(), vl.item(), acc.item()]) * k
            n += k
        model.train()
        return tot / n

    os.makedirs("checkpoints", exist_ok=True)
    log_path = f"checkpoints/{args.name}.log.jsonl"
    meta = {
        "args": vars(args),
        "config": asdict(cfg),
        "params": n_params,
        "train_positions": n_train,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "code_commit": os.environ.get("TP_COMMIT", ""),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    with open(f"checkpoints/{args.name}.run.json", "w") as f:
        json.dump(meta, f, indent=1)
    rng = np.random.default_rng(args.seed)  # depth sampling only

    def epoch_perm(
        n: int, tag: int, e: int
    ) -> np.ndarray:  # data order is a function of (seed, epoch): resumable
        return np.random.default_rng([args.seed, tag, e]).permutation(n)

    ep, pos, cep, cpos = 0, 0, 0, 0
    it0, el0 = 0, 0.0
    best_val = float("inf")
    state_path = f"checkpoints/{args.name}.state.pt"
    if args.resume and os.path.exists(state_path):
        st = torch.load(state_path, map_location=device, weights_only=False)
        assert st["steps"] == steps and st["batch"] == args.batch, "resume: different schedule"
        model.load_state_dict(st["model"])
        opt_muon.load_state_dict(st["muon"])
        opt_adam.load_state_dict(st["adam"])
        scaler.load_state_dict(st["scaler"])
        rng.bit_generator.state = st["rng"]
        it0, el0, ep, pos, cep, cpos, best_val = (
            st[k] for k in ("it", "elapsed", "ep", "pos", "cep", "cpos", "best_val")
        )
        print(f"RESUME {args.name} at step {it0}/{steps} (epoch {ep}, pos {pos:,})", flush=True)
    perm = epoch_perm(n_train, 0, ep)
    cperm = epoch_perm(len(av["q"]), 1, cep) if av is not None else None

    def save_state(it: int) -> None:
        st = {
            "model": model.state_dict(),
            "muon": opt_muon.state_dict(),
            "adam": opt_adam.state_dict(),
            "scaler": scaler.state_dict(),
            "rng": rng.bit_generator.state,
            "it": it,
            "steps": steps,
            "batch": args.batch,
            "elapsed": el0 + time.time() - t0,
            "ep": ep,
            "pos": pos,
            "cep": cep,
            "cpos": cpos,
            "best_val": best_val,
        }
        torch.save(st, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)

    t0 = time.time()
    run = np.zeros(3, dtype=np.float64)
    run_q, last_q = np.zeros(2), np.zeros(2)
    last_r = run.copy()

    model.train()
    with open(log_path, "a") as log:
        for it in range(it0 + 1, steps + 1):
            mult = lr_mult(it, steps, args.warmup, decay_start)
            for g in opt_muon.param_groups:
                g["lr"] = args.muon_lr * mult
            for g in opt_adam.param_groups:
                g["lr"] = args.adam_lr * mult

            if pos + n_lb > n_train:
                ep += 1
                perm, pos = epoch_perm(n_train, 0, ep), 0
            idx = np.sort(perm[pos : pos + n_lb])
            pos += n_lb

            opt_muon.zero_grad(set_to_none=True)
            opt_adam.zero_grad(set_to_none=True)

            depth = int(rng.integers(args.depth_min, args.depth_max + 1)) if args.depth_max else None
            if args.av_head:
                bl = get_batch(train, idx)
                boards, aux, cb = bl[0], bl[1], None
                if n_cb:
                    if cpos + n_cb > len(av["q"]):
                        cep += 1
                        cperm, cpos = epoch_perm(len(av["q"]), 1, cep), 0
                    cidx = np.sort(cperm[cpos : cpos + n_cb])
                    cpos += n_cb
                    cb_b, cb_a, cb_mv, cb_q = get_av_batch(av, cidx)
                    boards, aux, cb = torch.cat([boards, cb_b]), torch.cat([aux, cb_a]), (cb_mv, cb_q)
                o = av_losses(train_model, boards, aux, body_dtype, lichess=bl[2:], cb=cb)
                pl, vl, acc = o["pol"], o["val"], o["acc"]
                q_loss = o["q_l"] + (o["q_cb"] if cb is not None else 0.0)
                loss = pl + args.value_weight * vl + args.av_weight * q_loss
                run_q += np.array([o["q_l"].item(), o["q_cb"].item() if cb is not None else 0.0])
            else:
                bt = get_batch(train, idx)
                t_pol = None
                if teacher is not None:
                    with torch.no_grad():
                        t_pol, _ = teacher(bt[0], bt[1], body_dtype=body_dtype)
                pl, vl, acc = compute_losses(
                    train_model,
                    *bt,
                    body_dtype=body_dtype,
                    num_layers=depth,
                    supervise_from=args.deep_sup or None,
                    t_pol=t_pol,
                    kd_w=args.distill_w,
                )
                loss = pl + args.value_weight * vl
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.step(opt_muon)
                scaler.step(opt_adam)
                scaler.update()
            else:
                loss.backward()
                opt_muon.step()
                opt_adam.step()

            run += np.array([pl.item(), vl.item(), acc.item()])
            if it % 200 == 0:
                el = time.time() - t0
                last_r = run / 200.0
                run[:] = 0
                last_q = run_q / 200.0
                run_q[:] = 0
                print(
                    f"step {it}/{steps} pol {last_r[0]:.3f} val {last_r[1]:.4f} acc {last_r[2]:.3f} "
                    + (f"q_l {last_q[0]:.4f} q_cb {last_q[1]:.4f} " if args.av_head else "")
                    + f"{(it - it0) * args.batch / el:.0f} pos/s eta {(steps - it) * el / (it - it0) / 60:.1f}m",
                    flush=True,
                )

            if it % args.eval_every == 0 or it == steps:
                v_pl, v_vl, v_acc = evaluate()
                rec = {
                    "step": it,
                    "seen": it * args.batch,
                    "params": n_params,
                    "val_pol": float(v_pl),
                    "val_value": float(v_vl),
                    "val_acc": float(v_acc),
                    "train": [float(x) for x in last_r],
                    "train_q": [float(x) for x in last_q] if args.av_head else None,
                    "elapsed_s": round(el0 + time.time() - t0, 1),
                }
                if v_pl < best_val:
                    best_val = v_pl
                    save_ckpt(model, f"checkpoints/{args.name}_best")
                if it == steps or (args.puzzles_limit > 0 and it % (args.eval_every * 2) == 0):
                    lim = args.final_puzzles_limit if it == steps else args.puzzles_limit
                    if os.path.exists(args.puzzles) and lim > 0:
                        eng = Engine(model, device=device, body_dtype=body_dtype)
                        rec["puzzles"], rec["puzzle_bands"] = puzzle_accuracy(
                            eng, path=args.puzzles, limit=lim
                        )
                        if args.av_head:
                            eng_q = Engine(model, device=device, body_dtype=body_dtype, select="q")
                            rec["puzzles_q"], rec["puzzle_bands_q"] = puzzle_accuracy(
                                eng_q, path=args.puzzles, limit=lim
                            )
                        if it == steps and args.eval_extra_depths:
                            extra = {}
                            for d_str in args.eval_extra_depths.split(","):
                                d_val = int(d_str.strip())
                                eng_d = Engine(
                                    model,
                                    device=device,
                                    num_layers=d_val,
                                    body_dtype=body_dtype,
                                )
                                extra[str(d_val)] = puzzle_accuracy(eng_d, path=args.puzzles, limit=lim)[0]
                            rec["puzzles_extra_depths"] = extra
                print("EVAL", json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if it < steps:
                    save_state(it)
                    if args.stop_after and it >= args.stop_after:
                        print(
                            f"STOP {args.name} at step {it}: state saved, continue with --resume", flush=True
                        )
                        return

    save_ckpt(model, f"checkpoints/{args.name}")
    if os.path.exists(state_path):
        os.remove(state_path)  # finished: a chained --resume job exits at once
    print(f"DONE {args.name} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
