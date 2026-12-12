# TinyPawn: architecture and inference reference

Searchless: one forward pass, play the argmax of the policy over legal moves.

| model | dim | layers | heads | params | MAC/move | training | puzzles (10k) |
|---|---|---|---|---|---|---|---|
| **David** (ESP8266) | 96 | 8 | 4 | 880,538 | ~55M | 418M positions, distilled from Goliath | 77.5 % |
| **Goliath** (ESP32-S3) | 192 | 16 | 6 | 6,172,410 | ~404M | 418M positions | 83.7 % |

pawn reference: 74.6 %. Puzzles = DeepMind 10k Lichess puzzles, pawn protocol (`train/engine.py` `puzzle_accuracy`), 1 seed, about ±0.4 pt.

## Model files
- `weights.bin`: every tensor, fp32 little-endian, concatenated; `manifest.json` gives name, shape, offset (in floats).
  PyTorch `nn.Linear` weight = shape (out, in): y = W x + b.
- `config.json`: model `Config` (`train/model.py`). Both models: rel_gab, los_masks + xray, mlp_mult 2, gab_pool 4,
  gab_hidden 32, gab_templates 16, policy_dim 32, value_dim 8, no looping (unique_blocks = layers), square pos emb.
- `golden.npz` / `golden.json`: PyTorch fp32 reference on 8 FENs (policy logits 4096, value, top-5 legal moves)
  + intermediates of FEN 0 (start position). Used to check the C port layer by layer.
- `train/load_bin.py` rebuilds the PyTorch model from weights.bin.

## Forward pass (exactly model.py `Pawn.forward`, inference)

**Input encoding (board.py `encode_fen`), side-to-move frame.** Square s = rank*8 + file (a1 = 0).
If black to move, flip ranks: s ^= 56 (files unchanged). board[s]: 0 empty, own P N B R Q K = 1..6, opponent = 7..12.
castle (0..15): bit0 own K-side, bit1 own Q-side, bit2 opp K-side, bit3 opp Q-side. ep (0..8): 0 none, else file + 1.

**Embedding.** x[s] = piece[board[s]] + square[s] + castle[c] + ep[e]  → x: 64 × d.

**Line-of-sight masks (0 params, recomputed per position)** `los_masks`, 4 binary 64×64 maps:
for each square i and each of the 8 ray directions, walk k = 1..7; n = pieces strictly between i and the k-th square.
ch0 orthogonal rays with n = 0, ch1 diagonal with n = 0 (first blocker included), ch2 orthogonal with n = 1 (x-ray),
ch3 diagonal with n = 1. Occupancy only (colour/type ignored). Symmetric; diagonal i = j is 0.

**Block (×layers, distinct weights)**, pre-norm, residual:
```
y = RMSNorm_n1(x)                                   # weight only, eps = fp32 machine eps (1.19e-7)
q,k,v = split(y @ qkv^T) per head (d_head = d/H)    # qkv: (3d, d), no bias; order [q | k | v], each head contiguous
q = RMSNorm_qn(q), k = RMSNorm_kn(k)                # over d_head, own weights
bias = GAB(y)                                       # (H, 64, 64), below
a = softmax(q k^T / sqrt(d_head) + bias) v          # per head
x = x + proj(concat_heads(a))                       # proj: (d, d), no bias
g, u = split(up(RMSNorm_n2(x)))                     # up: (4d, d), first 2d = g, last 2d = u
x = x + down(silu(g) * u)                           # down: (d, 2d)
```
**GAB (geometric attention bias, per block, input y = n1(x)):**
```
z  = mean over groups: y (64, d) -> (64, 4, d/4) -> mean last axis -> (64, 4) -> flatten 256 (square-major)
z  = LayerNorm_norm1(gelu(compress(z)))             # compress: 256 -> 32, LayerNorm eps 1e-5, affine
z  = gelu(mix(z)) reshaped (H, 20)                  # mix: 32 -> H*20, then LayerNorm_norm2 over the 20 per head
learned = z[:, :16], fixed = z[:, 16:20]
T  = templates(learned) = learned @ W_t^T + b_t     # templates SHARED by all blocks: W_t (225, 16)
bias[h,i,j] = T[h, (ri - rj + 7)*15 + (ci - cj + 7)] + sum_m fixed[h,m] * los[m,i,j]
```
gelu = exact (erf) GELU. Per block the GAB costs ~1% of the MACs; the gather is free (index table 64×64).

**Heads (fp32 in training; keep logits in ≥16-bit, they exceed 100):**
```
x = RMSNorm_norm(x)
policy[from*64 + to] = (pq(x)[from] · pk(x)[to]) / sqrt(32)        # pq, pk: d -> 32 with bias
value_logit = v3(gelu(v2(flatten(gelu(v1(x))))))                    # v1: d->8 per square, v2: 512->64, v3: 64->1
value = sigmoid(value_logit) = win prob of the side to move
```
**Move choice:** argmax policy over legal moves, move index in the flipped frame (from^56, to^56 if black).
Promotions: only queen promotions are scored (under-promotions ignored, as in pawn). Value head: the bots only use it to avoid repeating a position when it is above 0.6 (firmware).

## Notes for the int8 port
- Only the block matmuls matter for speed (qkv, proj, up, down = 10 d² MAC per square per block); attention 64×64 per head is ~1/8 more.
- The LOS/x-ray masks are computed from the board with ray walks (8 dirs × 7 steps × 64 squares), no table needed beyond the rays.
- Softmax, norms, GAB and heads: keep in fp32/fixed-point wide accumulators; quantize the 4 block matmuls first (per-channel int8 weights).
- Validate against golden.npz after each step (embedding, block 0, all blocks, heads), then compare the int8 best move on many positions
  (or rerun puzzles with a Python mirror of the int8 arithmetic).

## On the chip (ESP8266)

**Workspace (36.6 KB).** Weights are read from flash in small tiles while computing (a tile is one
24-row QKV head, 2.3 KB). Only activations live in RAM: the residual stream (12.3 KB), three int8
activation buffers (18.4 KB, reused for the attention output, the MLP and the output heads), the weight
tile and 3.6 KB of scales and row sums.

**The network and the model take turns.** A TLS connection to Lichess needs about 25 KB, which does not
fit next to the workspace. On its turn the chip closes the connection, thinks, frees the workspace,
reconnects (0.8 s with a pinned root certificate) and posts its move.

**Integer arithmetic.** The chip has no FPU. The matrix products, the attention softmax (exp from two
64-entry tables) and SiLU (a 257-entry sigmoid table) run in integer arithmetic, with integer
requantization between layers. Floats remain only in small places (norm factors, GAB bias, QK-norm,
output heads), computed with a deterministic `exp` and `erf` so the result does not depend on libm.

**Int8 scheme.** Per-channel int8 weights, static-scale int8 activations, with SmoothQuant-style channel
smoothing (α = 0.5) before the activations that have outliers. The residual stream is int16 with one
exponent per square (block floating point). Everything is deterministic, so the PC build (`pc/`)
produces bit-identical logits to the chip.

**Kernel.** A hand-written Xtensa kernel computes a 2×2 tile of outputs at once (3.48 cycles per
multiply-add) on offset unsigned bytes: each int8 value is stored as `v + 128`, and an exact correction
from precomputed row sums removes the offset afterwards. The flash runs in quad mode at 80 MHz. On the
ESP32-S3, Goliath uses the chip's SIMD instructions.

## Int8 overflow guards (final weights)
A straightforward int8 port first lost 9 puzzle points (David) and 42 (Goliath).
The block-0 attention grows the residual about 5000× on every square. Guards, all in the C engine and the converter:
- `rqa_res` (`engine/pawn_int8.c`): requantization of the residual update and the per-square exponent shift in one step, so the intermediate (in `RES_BASE` units) stays within int32 until the final clamp.
- `rqa64` (`engine/pawn_int8.c`): the MLP hidden product `silu(g) * u` is requantized from an int64 input, clamped to int32.
- `h_margin` (`calibrate` in `tools/tinypawn_blob.py`): the calibrated scale of the MLP hidden activation (`h`) gets a 1.3× margin, because it went past its calibrated range.
- The residual stream is int16 with one exponent per square (it spans several orders of magnitude: block-0 attention alone grows it about 5000×).
The int64 products cost 3 % on the ESP8266 (2.74 → 2.82 s per move). Puzzle accuracy float → int8: David 77.52 → 77.07 %, Goliath 83.67 → 83.57 %.
