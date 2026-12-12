"""TinyPawn: PyTorch port of d3xvn/pawn with optional weight sharing (Looped Transformer)
and 2D relative Geometric Attention Bias (2D-Rel-GAB).
"""

import json
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

N_PIECE = 13
N_CASTLE = 16
N_EP = 9


@dataclass
class Config:
    dim: int = 96
    layers: int = 8  # effective depth (number of block applications)
    unique_blocks: int = 8  # distinct Block weights (< layers => looped)
    heads: int = 4
    mlp_mult: float = 2.0
    gab: bool = True
    rel_gab: bool = False  # 2D relative (15x15=225) templates instead of 64x64=4096
    chess_masks: bool = False  # concatenate 8 fixed chess-geometry masks to templates
    gab_pool: int = 4
    gab_hidden: int = 32
    gab_templates: int = 16
    policy_dim: int = 32
    value_dim: int = 8
    step_emb: bool = True  # learned step embedding + input injection when looped
    value_head: str = "full"  # "full" (pawn: per-square 8 -> 64 -> 1) or "slim" (mean-pool -> 1)
    pos: str = "square"  # "square" (64 x d) or "rankfile" (8 x d + 8 x d)
    los_masks: bool = False  # board-dependent line-of-sight masks (orthogonal, diagonal), 0 params
    ternary: bool = False  # BitNet b1.58 weights (-1, 0, +1) x scale + int8 activations in blocks
    pieces_only: bool = False  # only occupied squares are tokens; + 1 readout pass for all 64
    av_head: bool = False  # action-value head: win prob of EVERY move (bilinear from-to), one forward pass
    xray: bool = False
    attack_masks: bool = False  # + 2 masks: piece on i attacks j (its own move rules, blockers stop sliders), and transpose
    attack_counts: bool = False  # input: number of own / opponent attackers of each square (embedded, clamped at 7)  # + x-ray masks: j seen from i through exactly one piece (pins, skewers, batteries)


def build_rel_idx() -> torch.Tensor:
    """(64, 64) long tensor mapping (sq_i, sq_j) -> (dr + 7) * 15 + (dc + 7) in 0..224."""
    sq = torch.arange(64)
    r, c = sq // 8, sq % 8
    dr = r[:, None] - r[None, :] + 7
    dc = c[:, None] - c[None, :] + 7
    return (dr * 15 + dc).long()


def build_rays() -> torch.Tensor:
    """(64, 8, 7) long: square reached after k+1 steps in direction d from s, 64 if off-board.
    Directions 0-3 orthogonal, 4-7 diagonal."""
    dirs = [(0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    rays = torch.full((64, 8, 7), 64, dtype=torch.long)
    for s in range(64):
        r, c = divmod(s, 8)
        for d, (dr, dc) in enumerate(dirs):
            for k in range(7):
                rr, cc = r + dr * (k + 1), c + dc * (k + 1)
                if 0 <= rr < 8 and 0 <= cc < 8:
                    rays[s, d, k] = rr * 8 + cc
    return rays


def los_masks(boards: torch.Tensor, rays: torch.Tensor, xray: bool = False) -> torch.Tensor:
    """(B, 2 or 4, 64, 64) float: j visible from i along an orthogonal / diagonal ray, stopping at
    (and including) the first occupied square; with xray, two more channels where exactly one piece
    stands strictly between i and j (pins, skewers, discovered attacks, batteries). Symmetric. 0 params.
    A target square lies on at most one ray from i, so plain indexed assignment builds each channel."""
    B = boards.shape[0]
    occ = torch.cat([boards != 0, torch.ones(B, 1, dtype=torch.bool, device=boards.device)], 1)
    o = occ[:, rays].to(torch.int8)  # (B, 64, 8, 7): target square occupied? (off-board -> 1)
    before = torch.cumsum(o, -1, dtype=torch.int8) - o  # pieces strictly between i and the k-th ray square
    valid = rays < 64
    flat = torch.arange(64, device=rays.device)[:, None, None] * 65 + rays  # (64, 8, 7) into (64, 65)
    levels = (0, 1) if xray else (0,)
    out = torch.zeros(B, 2 * len(levels), 64 * 65, device=boards.device)
    for li, n in enumerate(levels):
        vis = ((before == n) & valid).float()
        for g, sl in enumerate((slice(0, 4), slice(4, 8))):
            out[:, 2 * li + g, flat[:, sl].reshape(-1)] = vis[:, :, sl].reshape(B, -1)
    return out.view(B, -1, 64, 65)[..., :64]


def build_leaper_masks() -> torch.Tensor:
    """(4, 64, 64): knight, king, own pawn capture (up the board), opponent pawn capture (down)."""
    m = torch.zeros(4, 64, 64)
    for s in range(64):
        r, c = divmod(s, 8)
        for k, steps in enumerate(
            (
                [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)],
                [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc],
                [(1, -1), (1, 1)],
                [(-1, -1), (-1, 1)],
            )
        ):
            for dr, dc in steps:
                if 0 <= r + dr < 8 and 0 <= c + dc < 8:
                    m[k, s, (r + dr) * 8 + c + dc] = 1.0
    return m


def attack_matrix(boards: torch.Tensor, los: torch.Tensor, leapers: torch.Tensor) -> torch.Tensor:
    """(B, 64, 64): 1 where the piece on i attacks square j (sliders stop at the first piece, included).
    los = los_masks(...) channels 0/1 (orthogonal / diagonal line of sight). Piece codes: own 1-6, opp 7-12, PNBRQK."""
    typ = (boards - 1) % 6
    has = boards > 0

    def sel(*types):
        out = torch.zeros_like(has)
        for t in types:
            out |= typ == t
        return (out & has).to(los.dtype)[:, :, None]

    return (
        los[:, 0] * sel(3, 4)
        + los[:, 1] * sel(2, 4)
        + leapers[0] * sel(1)
        + leapers[1] * sel(5)
        + leapers[2] * (boards == 1).to(los.dtype)[:, :, None]
        + leapers[3] * (boards == 7).to(los.dtype)[:, :, None]
    )


def los_masks_ref(boards: torch.Tensor, rays: torch.Tensor, xray: bool = False) -> torch.Tensor:
    """Slow reference (scatter amax) kept for tests."""
    B = boards.shape[0]
    occ = torch.cat([boards != 0, torch.ones(B, 1, dtype=torch.bool, device=boards.device)], 1)
    o = occ[:, rays].float()
    before = torch.cumsum(o, -1) - o
    valid = (rays < 64).float()
    levels = (0, 1) if xray else (0,)
    out = torch.zeros(B, 2 * len(levels), 64, 65, device=boards.device)
    for li, n in enumerate(levels):
        vis = (before == n).float() * valid
        for g, sl in enumerate((slice(0, 4), slice(4, 8))):
            idx = rays[:, sl].reshape(1, 64, -1).expand(B, -1, -1)
            out[:, 2 * li + g].scatter_reduce_(2, idx, vis[:, :, sl].reshape(B, 64, -1), reduce="amax")
    return out[..., :64]


def build_chess_masks() -> torch.Tensor:
    """(8, 64, 64) fixed binary chess-geometry masks (0 params)."""
    sq = torch.arange(64)
    r, c = sq // 8, sq % 8
    dr = r[:, None] - r[None, :]
    dc = c[:, None] - c[None, :]
    adr, adc = dr.abs(), dc.abs()
    neq = (dr != 0) | (dc != 0)
    masks = torch.stack(
        [
            (dr == 0) & neq,  # same rank
            (dc == 0) & neq,  # same file
            (dr == dc) & neq,  # main diagonal
            (dr == -dc) & neq,  # anti-diagonal
            ((adr == 2) & (adc == 1)) | ((adr == 1) & (adc == 2)),  # knight
            (adr <= 1) & (adc <= 1) & neq,  # king
            (dr == -1) & (adc == 1),  # own pawn attacks (from i to j = i + 8 +/- 1)
            (dr == 1) & (adc == 1),  # opp pawn attacks
        ],
        dim=0,
    ).float()
    return masks


class BitLinear(nn.Linear):
    """BitNet b1.58: ternary weights (absmean scale) and per-token absmax int8 activations,
    straight-through estimator on both. Latent fp weights are what the optimizer updates."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.float()
        s = w.abs().mean().clamp(min=1e-5)
        wq = w + ((w / s).round().clamp(-1, 1) * s - w).detach()
        xf = x.float()
        a = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
        xq = xf + ((xf / a).round().clamp(-128, 127) * a - xf).detach()
        return F.linear(xq, wq, None if self.bias is None else self.bias.float()).to(x.dtype)


class GAB(nn.Module):
    """Board-conditioned attention bias over shared learned (and optional fixed) templates."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        n_fixed = (8 if cfg.chess_masks else 0) + ((4 if cfg.xray else 2) if cfg.los_masks else 0)
        n_fixed += 2 if cfg.attack_masks else 0
        self.n_templates = cfg.gab_templates + n_fixed
        self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * self.n_templates)
        self.norm2 = nn.LayerNorm(self.n_templates)

    def forward(
        self,
        x: torch.Tensor,
        templates: nn.Linear,
        rel_idx: torch.Tensor | None = None,
        fixed_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B = x.shape[0]
        c = self.cfg
        z = x.reshape(B, 64, c.gab_pool, -1).mean(dim=-1).reshape(B, -1)
        z = self.norm1(F.gelu(self.compress(z)))
        z = self.norm2(F.gelu(self.mix(z)).reshape(B, c.heads, self.n_templates))
        if fixed_masks is not None:
            z_learned, z_fixed = z[..., : c.gab_templates], z[..., c.gab_templates :]
        else:
            z_learned, z_fixed = z, None

        if rel_idx is not None:
            # templates(z_learned): (B, H, 225) -> gather via (64, 64) rel_idx -> (B, H, 64, 64)
            bias = templates(z_learned)[..., rel_idx]
        else:
            bias = templates(z_learned).reshape(B, c.heads, 64, 64)

        if z_fixed is not None and fixed_masks is not None:
            eq = "bhm,mij->bhij" if fixed_masks.ndim == 3 else "bhm,bmij->bhij"
            bias = bias + torch.einsum(eq, z_fixed, fixed_masks.to(z_fixed.dtype))
        return bias.to(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.d_head = d // h
        self.n1 = nn.RMSNorm(d)
        Lin = BitLinear if cfg.ternary else nn.Linear
        self.qkv = Lin(d, 3 * d, bias=False)
        self.qn = nn.RMSNorm(self.d_head)
        self.kn = nn.RMSNorm(self.d_head)
        self.proj = Lin(d, d, bias=False)
        self.gab = GAB(cfg) if cfg.gab else None
        self.n2 = nn.RMSNorm(d)
        hid = int(cfg.mlp_mult * d)
        self.up = Lin(d, 2 * hid, bias=False)
        self.down = Lin(hid, d, bias=False)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.down.weight)

    def forward(
        self,
        x: torch.Tensor,
        templates: nn.Linear | None,
        rel_idx: torch.Tensor | None = None,
        fixed_masks: torch.Tensor | None = None,
        key_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        y = self.n1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = self.qn(qkv[0]).to(qkv.dtype), self.kn(qkv[1]).to(qkv.dtype), qkv[2]
        bias = self.gab(y, templates, rel_idx, fixed_masks) if self.gab is not None else None
        if key_bias is not None:
            bias = key_bias if bias is None else bias + key_bias
        if bias is not None:
            bias = bias.to(v.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        g, u = self.up(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class Pawn(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.piece = nn.Embedding(N_PIECE, d)
        if cfg.pos == "rankfile":
            self.rank_emb = nn.Parameter(torch.randn(8, d) * 0.02)
            self.file_emb = nn.Parameter(torch.randn(8, d) * 0.02)
        else:
            self.square = nn.Parameter(torch.randn(64, d) * 0.02)
        self.castle = nn.Embedding(N_CASTLE, d)
        self.ep = nn.Embedding(N_EP, d)

        if cfg.gab:
            out_dim = 225 if cfg.rel_gab else 64 * 64
            self.templates = nn.Linear(cfg.gab_templates, out_dim)
            nn.init.normal_(self.templates.weight, std=0.02)
            nn.init.zeros_(self.templates.bias)
            if cfg.rel_gab:
                self.register_buffer("rel_idx", build_rel_idx(), persistent=False)
            else:
                self.rel_idx = None
            if cfg.chess_masks:
                self.register_buffer("fixed_masks", build_chess_masks(), persistent=False)
            else:
                self.fixed_masks = None
            if cfg.los_masks:
                self.register_buffer("rays", build_rays(), persistent=False)
        else:
            assert not (cfg.chess_masks or cfg.los_masks), "fixed/line-of-sight masks need gab"
            self.templates = None
            self.rel_idx = None
            self.fixed_masks = None

        if (cfg.attack_masks or cfg.attack_counts) and not hasattr(self, "rays"):
            self.register_buffer("rays", build_rays(), persistent=False)
        if cfg.attack_masks or cfg.attack_counts:
            self.register_buffer("leapers", build_leaper_masks(), persistent=False)
        if cfg.attack_counts:
            self.att_own = nn.Embedding(8, d)
            self.att_opp = nn.Embedding(8, d)
            nn.init.normal_(self.att_own.weight, std=0.02)
            nn.init.normal_(self.att_opp.weight, std=0.02)
        assert not cfg.attack_masks or cfg.gab, "attack masks need gab"

        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.unique_blocks)])

        self.looped = cfg.unique_blocks < cfg.layers
        if self.looped and cfg.step_emb:
            self.step_emb = nn.Embedding(cfg.layers, d)
            nn.init.normal_(self.step_emb.weight, std=0.02)
            # Per-step residual input injection gate (initialized to 0 for clean identity start)
            self.inj_scale = nn.Parameter(torch.zeros(cfg.layers, d))
        else:
            self.step_emb = None
            self.inj_scale = None

        self.norm = nn.RMSNorm(d)
        if cfg.av_head:
            self.aq = nn.Linear(d, cfg.policy_dim)
            self.ak = nn.Linear(d, cfg.policy_dim)
            self.ab = nn.Parameter(torch.zeros(1))
        self.pq = nn.Linear(d, cfg.policy_dim)
        self.pk = nn.Linear(d, cfg.policy_dim)
        if cfg.value_head == "slim":
            self.v = nn.Linear(d, 1)
        else:
            self.v1 = nn.Linear(d, cfg.value_dim)
            self.v2 = nn.Linear(64 * cfg.value_dim, 64)
            self.v3 = nn.Linear(64, 1)

    def square_emb(self) -> torch.Tensor:
        if self.cfg.pos == "rankfile":
            return (self.rank_emb[:, None, :] + self.file_emb[None, :, :]).reshape(64, -1)
        return self.square

    def forward(
        self,
        boards: torch.Tensor,
        aux: torch.Tensor,
        num_layers: int | None = None,
        body_dtype: torch.dtype | None = None,
        supervise_from: int | None = None,
        return_q: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """boards: (B,64) long, aux: (B,2) long -> policy logits (B,4096) fp32, value logit (B,) fp32.
        supervise_from=s (deep supervision, TRM-style): heads are applied after every loop t >= s and the
        outputs of all those steps are stacked along the batch: (S*B, 4096), (S*B,), last step last."""
        x = self.piece(boards) + self.square_emb()
        x = x + (self.castle(aux[:, 0]) + self.ep(aux[:, 1]))[:, None, :]
        c = self.cfg
        los = los_masks(boards, self.rays, c.xray) if (c.los_masks or c.attack_masks or c.attack_counts) else None
        att = attack_matrix(boards, los, self.leapers) if (c.attack_masks or c.attack_counts) else None
        if c.attack_counts:
            own = ((boards >= 1) & (boards <= 6)).to(att.dtype)
            opp = (boards >= 7).to(att.dtype)
            n_own = torch.einsum("bi,bij->bj", own, att).long().clamp(max=7)
            n_opp = torch.einsum("bi,bij->bj", opp, att).long().clamp(max=7)
            x = x + self.att_own(n_own) + self.att_opp(n_opp)
        x0 = x
        masks = self.fixed_masks
        extra = []
        if c.los_masks:
            extra.append(los)
        if c.attack_masks:
            extra.append(torch.stack([att, att.transpose(1, 2)], 1))
        if extra:
            extra = torch.cat(extra, 1)
            masks = extra if masks is None else torch.cat([masks.expand(boards.shape[0], -1, -1, -1), extra], 1)

        key_bias, occ = None, None
        if self.cfg.pieces_only:
            occ = (boards > 0)[..., None]
            key_bias = torch.zeros(boards.shape, device=x.device).masked_fill(boards == 0, -1e4)
            key_bias = key_bias[:, None, None, :]

        depth = self.cfg.layers if num_layers is None else num_layers
        use_amp = body_dtype is not None and x.is_cuda

        assert supervise_from is None or not self.cfg.pieces_only, "deep supervision: not with pieces_only"
        states = []
        with torch.amp.autocast(device_type="cuda", dtype=body_dtype, enabled=use_amp):
            for t in range(depth):
                if self.step_emb is not None:
                    t_clamped = min(t, self.cfg.layers - 1)
                    s_emb = self.step_emb.weight[t_clamped]
                    if t > 0:
                        x = x + self.inj_scale[t_clamped] * x0 + s_emb
                    else:
                        x = x + s_emb
                blk = self.blocks[t % self.cfg.unique_blocks]
                x = blk(x, self.templates, self.rel_idx, masks, key_bias)
                if occ is not None:  # empty squares are not tokens: keep their input embedding
                    x = torch.where(occ, x, x0.to(x.dtype))
                if supervise_from is not None and t + 1 >= supervise_from and t + 1 < depth:
                    states.append(x)
            if occ is not None:  # readout: all 64 squares query the piece tokens (last block)
                x = self.blocks[(depth - 1) % self.cfg.unique_blocks](
                    x, self.templates, self.rel_idx, masks, key_bias
                )

        # Heads MUST stay in float32 (policy logits exceed 100, where bf16/fp16 lose precision)
        if states:
            x = torch.cat([*states, x])
        x = self.norm(x.float())
        pol = (self.pq(x) @ self.pk(x).transpose(1, 2)) * (self.cfg.policy_dim**-0.5)
        B = x.shape[0]
        if self.cfg.value_head == "slim":
            v = self.v(x.mean(dim=1)).squeeze(-1)
        else:
            v = self.v3(F.gelu(self.v2(F.gelu(self.v1(x)).reshape(B, -1)))).squeeze(-1)
        if not return_q:
            return pol.reshape(B, -1), v
        q = (self.aq(x) @ self.ak(x).transpose(1, 2)) * (self.cfg.policy_dim**-0.5) + self.ab
        return pol.reshape(B, -1), v, q.reshape(B, -1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def save_ckpt(m: Pawn, path: str) -> None:
    torch.save(m.state_dict(), path + ".pt")
    with open(path + ".json", "w") as f:
        json.dump(asdict(m.cfg), f, indent=2)


def load_ckpt(path: str, device: str = "cpu") -> Pawn:
    with open(path + ".json") as f:
        m = Pawn(Config(**json.load(f)))
    m.load_state_dict(torch.load(path + ".pt", map_location=device, weights_only=True))
    m.to(device).eval()
    return m
