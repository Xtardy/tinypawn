"""Draws the README figures as plain SVG (no dependencies). Run: python docs/img/make_figures.py"""
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = "Inter, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', Menlo, Consolas, monospace"
INK, MUTED, CARD, EDGE = "#1E1E1E", "#6B6457", "#FBF7EE", "#E4DCCB"
YEL, PINK, BLUE, GREEN, LIGHT = "#FFD23F", "#FF6B9A", "#3FA9FF", "#8DAF8A", "#F3ECDC"

PIECES = json.load(open(os.path.join(HERE, "pieces.json")))


def piece(sym, x, y, size):
    inner = re.sub(r"^<svg[^>]*>|</svg>$", "", PIECES[sym].strip())
    inner = re.sub(r'\s(id|class)="[^"]*"', "", inner)
    return f'<g transform="translate({x:.1f},{y:.1f}) scale({size / 45:.4f})">{inner}</g>'


def text(x, y, s, size=16, weight=400, color=INK, anchor="start", font=FONT, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}" {extra}>{s}</text>')


def rect(x, y, w, h, fill, r=0, stroke="none", sw=0, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" {extra}/>'


def arrow(x1, y1, x2, y2, color=INK, w=2.5):
    a = math.atan2(y2 - y1, x2 - x1)
    hx, hy = x2 - 10 * math.cos(a), y2 - 10 * math.sin(a)
    p1 = (hx + 5.5 * math.sin(a), hy - 5.5 * math.cos(a))
    p2 = (hx - 5.5 * math.sin(a), hy + 5.5 * math.cos(a))
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{hx:.1f}" y2="{hy:.1f}" stroke="{color}" stroke-width="{w}" stroke-linecap="round"/>'
            f'<polygon points="{x2:.1f},{y2:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="{color}"/>')


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{title}">'
            f'<title>{title}</title>{rect(1, 1, w - 2, h - 2, CARD, 18, EDGE, 2)}{body}</svg>\n')


def fen_board(fen):
    rows = fen.split()[0].split("/")
    out = {}
    for r, row in enumerate(rows):
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
            else:
                out[(7 - r, f)] = ch
                f += 1
    return out


def board(x, y, sq, pos, marks=None, coords=True):
    """pos: {(rank, file): symbol}; marks: {(rank, file): color}"""
    b = [rect(x - 3, y - 3, 8 * sq + 6, 8 * sq + 6, INK, 6)]
    for r in range(8):
        for f in range(8):
            c = LIGHT if (r + f) % 2 else GREEN
            b.append(rect(x + f * sq, y + (7 - r) * sq, sq, sq, c))
            if marks and (r, f) in marks:
                b.append(rect(x + f * sq + 2, y + (7 - r) * sq + 2, sq - 4, sq - 4, marks[(r, f)], 3, extra='opacity="0.85"'))
    for (r, f), s in pos.items():
        b.append(piece(s, x + f * sq, y + (7 - r) * sq, sq))
    if coords:
        for i in range(8):
            b.append(text(x + i * sq + sq / 2, y + 8 * sq + 17, "abcdefgh"[i], 12, 500, MUTED, "middle"))
            b.append(text(x - 10, y + (7 - i) * sq + sq / 2 + 4, str(i + 1), 12, 500, MUTED, "middle"))
    return "".join(b)


# ---------------------------------------------------------------- 1. architecture
def fig_architecture():
    W, H = 1000, 410
    b = [text(32, 46, "One forward pass per move, no search", 24, 800)]
    pos = fen_board("r5k1/ppp2p2/5Qpp/3P4/2b5/5N2/P4PPP/4R1K1 w - - 0 23")
    b.append(board(42, 92, 25, pos))
    b.append(text(142, 334, "the position", 15, 700, INK, "middle"))
    b.append(text(142, 352, "(seen from the side to move)", 13, 400, MUTED, "middle"))
    b.append(arrow(258, 192, 296, 192))
    # tokens: one per square, empty squares included
    tx, ty = 306, 100
    for r in range(8):
        for f in range(8):
            b.append(rect(tx + f * 21, ty + r * 21, 17, 17, BLUE if (7 - r, f) in pos else "#CFE6FA", 4))
    b.append(text(tx + 82, 334, "64 tokens, one per square", 15, 700, INK, "middle"))
    b.append(text(tx + 82, 352, "pale = empty square (piece = 0)", 13, 400, MUTED, "middle"))
    b.append(arrow(486, 192, 522, 192))
    # block
    bx, by, bw, bh = 532, 84, 236, 236
    b.append(rect(bx, by, bw, bh, "#FFFFFF", 14, INK, 2.5))
    b.append(text(bx + bw / 2, by - 12, "transformer block  ×8 / ×16", 15, 800, INK, "middle"))
    yy = by + 16
    for name, fill, col, hh in [("RMSNorm", "#EFEAE0", INK, 30), ("attention", BLUE, "#FFFFFF", 78),
                                ("RMSNorm", "#EFEAE0", INK, 30), ("SwiGLU MLP", PINK, "#FFFFFF", 36)]:
        b.append(rect(bx + 18, yy, bw - 36, hh, fill, 8))
        if name == "attention":
            b.append(text(bx + bw / 2, yy + 27, name, 16, 700, col, "middle"))
            b.append(rect(bx + 30, yy + 40, bw - 60, 28, YEL, 7))
            b.append(text(bx + bw / 2, yy + 59, "+ line-of-sight masks", 13, 800, INK, "middle"))
        else:
            b.append(text(bx + bw / 2, yy + hh / 2 + 6, name, 15, 700, col, "middle"))
        yy += hh + 10
    b.append(text(bx + bw / 2, by + bh + 22, "×8 for David, ×16 for Goliath", 13, 500, MUTED, "middle"))
    # heads
    hx = 846
    b.append(arrow(bx + bw + 6, by + bh / 2 - 8, hx - 6, 150))
    b.append(arrow(bx + bw + 6, by + bh / 2 + 8, hx - 6, 252))
    b.append(rect(hx, 92, 128, 104, "#FFFFFF", 12, INK, 2))
    for r in range(6):
        for f in range(6):
            v = (math.sin(r * 1.7 + f * 2.3) + 1) / 2
            b.append(rect(hx + 16 + f * 16, 104 + r * 10, 14, 8, PINK, 2, extra=f'opacity="{0.15 + 0.85 * v ** 3:.2f}"'))
    b.append(text(hx + 64, 184, "policy: from→to", 13, 700, INK, "middle"))
    b.append(rect(hx, 216, 128, 72, "#FFFFFF", 12, INK, 2))
    b.append(rect(hx + 16, 234, 96, 14, "#EFEAE0", 7))
    b.append(rect(hx + 16, 234, 68, 14, YEL, 7))
    b.append(text(hx + 64, 274, "value: win %", 13, 700, INK, "middle"))
    b.append(text(hx + 64, 322, "play the best", 14, 800, INK, "middle"))
    b.append(text(hx + 64, 340, "legal move", 14, 800, INK, "middle"))
    b.append(text(32, 392, "David: d = 96, 4 heads, 0.88M parameters, ~55M multiply-adds per move.   "
                  "Goliath: d = 192, 6 heads, 6.2M parameters, ~400M.", 14, 500, MUTED))
    return svg(W, H, "".join(b), "TinyPawn architecture")


# ---------------------------------------------------------------- 2. line of sight
def vec(x, y, seed, color, n=12, cell=14):
    """A learned vector drawn as n cells of varying intensity."""
    b = []
    for k in range(n):
        v = (math.sin(seed * 12.9898 + k * 78.233) * 43758.5453) % 1.0
        b.append(rect(x + k * cell, y, cell - 2, 22, color, 3, extra=f'opacity="{0.2 + 0.8 * v:.2f}"'))
    return "".join(b)


def fig_tokens():
    W, H = 1000, 350
    b = [text(32, 46, "How one token is built", 24, 800),
         text(32, 72, "Each square's token is the sum of four learned vectors of size d. "
              "Same recipe for all 64 squares, empty ones included.", 15, 400, MUTED)]
    pos = fen_board("rnbqkbnr/pp3ppp/2p1p3/3pP3/8/5N2/PPPP1PPP/RNBQKB1R w KQkq d6 0 4")
    b.append(board(46, 100, 20, pos, {(2, 5): YEL}))
    b.append(text(126, 298, "the square f3", 14, 700, INK, "middle"))
    rows = [("piece", "my knight", "13 rows: empty, my 6, their 6", BLUE),
            ("square", "f3", "64 rows", GREEN),
            ("castling", "KQkq (all four)", "16 rows", PINK),
            ("en passant", "file d", "9 rows: none or a file", YEL)]
    rx, vx = 262, 556
    for i, (name, val, sub, col) in enumerate(rows):
        y = 104 + i * 40
        b.append(text(rx, y + 16, name, 15, 800))
        b.append(text(rx + 112, y + 16, val, 14, 700, INK, font=MONO))
        b.append(vec(vx, y, i + 1, col, n=14))
        b.append(text(vx + 14 * 14 + 14, y + 16, sub, 12, 400, MUTED))
        if i:
            b.append(text(vx - 18, y + 17, "+", 18, 800, INK, "middle"))
    ty = 104 + 4 * 40 + 8
    b.append(rect(vx - 2, ty - 8, 14 * 14, 2.5, INK, 1))
    b.append(text(vx - 20, ty + 16, "=", 18, 800, INK, "middle"))
    for k in range(14):
        v = sum((math.sin((i + 1) * 12.9898 + k * 78.233) * 43758.5453) % 1.0 for i in range(4)) / 4
        b.append(rect(vx + k * 14, ty, 12, 22, INK, 3, extra=f'opacity="{0.25 + 0.75 * v:.2f}"'))
    b.append(text(vx + 14 * 14 + 14, ty + 16, "the token of f3", 14, 800))
    b.append(text(rx, ty + 16, "each vector = one row of a table", 12, 400, MUTED))
    b.append(text(32, 334, "With Black to move the board is mirrored, so the model always plays up the board. "
                  "There is no move history: it only sees the current position.", 13, 400, MUTED))
    return svg(W, H, "".join(b), "How one token is built")


def rays(pos, i):
    """Squares seen from i: (orthogonal, diagonal) x (direct, x-ray)."""
    out = {("o", 0): set(), ("o", 1): set(), ("d", 0): set(), ("d", 1): set()}
    r0, f0 = i
    for dr, df in [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
        kind = "o" if dr == 0 or df == 0 else "d"
        n = 0
        for k in range(1, 8):
            r, f = r0 + dr * k, f0 + df * k
            if not (0 <= r < 8 and 0 <= f < 8):
                break
            if n <= 1:
                out[(kind, n)].add((r, f))
            if (r, f) in pos:
                n += 1
    return out


def fig_line_of_sight():
    W, H = 1000, 470
    pos = fen_board("6k1/1p3pp1/2n1r3/8/1P1Q1p2/2N5/5PPP/3R2K1 w - - 0 1")
    origin = (3, 3)
    m = rays(pos, origin)
    sq = 36
    b = [text(32, 46, "Attention masks that know how pieces move", 24, 800),
         text(32, 72, "Four 0/1 masks over the 64×64 square pairs, rebuilt from the board each move. No parameters.", 15, 400, MUTED)]
    panels = [("line of sight", 0, "up to and including the first piece in each direction"),
              ("x-ray", 1, "behind that piece, up to the second one (pins, batteries)")]
    for p, (title, n, sub) in enumerate(panels):
        x0 = 52 + p * 360
        marks = {s: BLUE for s in m[("o", n)]}
        marks.update({s: PINK for s in m[("d", n)]})
        marks[origin] = YEL
        b.append(board(x0, 112, sq, pos, marks))
        b.append(text(x0, 104, title, 18, 800))
        b.append(text(x0, 112 + 8 * sq + 44, sub, 13, 400, MUTED))
    x = 776
    b.append(rect(x - 14, 110, 2, 290, EDGE))
    b.append(rect(x + 6, 124, 22, 22, BLUE, 4))
    b.append(text(x + 38, 141, "rank / file rays", 15, 600))
    b.append(rect(x + 6, 158, 22, 22, PINK, 4))
    b.append(text(x + 38, 175, "diagonal rays", 15, 600))
    b.append(rect(x + 6, 192, 22, 22, YEL, 4))
    b.append(text(x + 38, 209, "the query square", 15, 600))
    lines = ["Each attention head learns", "how much to trust each of", "the 4 masks.", "", "Colour and piece type are", "ignored: only the geometry", "is given for free."]
    for k, s in enumerate(lines):
        b.append(text(x + 6, 254 + 21 * k, s, 14, 400, MUTED))
    return svg(W, H, "".join(b), "Line-of-sight and x-ray masks")


# ---------------------------------------------------------------- 3a. fit
# ---------------------------------------------------------------- 3b. ram
def fig_ram():
    W, H = 1000, 650
    b = [text(32, 46, "ESP8266: the network and the model take turns in RAM", 24, 800),
         text(32, 72, "About 45 KB of heap is free with Wi-Fi up. A TLS connection and the model's workspace don't fit together.", 15, 400, MUTED)]
    x0, x1, y0, y1 = 110, 960, 110, 330  # plot area, y: 0..50 KB
    kb = lambda v: y1 - (y1 - y0) * v / 50
    b.append(rect(x0, y0, x1 - x0, y1 - y0, "#FFFFFF", 6, EDGE, 1.5))
    for v in (0, 10, 20, 30, 40, 50):
        b.append(f'<line x1="{x0}" x2="{x1}" y1="{kb(v):.1f}" y2="{kb(v):.1f}" stroke="{EDGE}" stroke-width="1"/>')
        b.append(text(x0 - 10, kb(v) + 5, f"{v} KB", 13, 500, MUTED, "end"))
    segs = [  # (t0, t1, label, kb, color)
        (0.0, 1.75, "game stream open", 25, BLUE),
        (1.75, 4.57, "thinking: 2.82 s", 36.6, YEL),
        (4.57, 5.37, "TLS 0.8 s", 25, BLUE),
        (5.37, 7.08, "stream open", 25, BLUE),
    ]
    T = 7.08
    tx = lambda t: x0 + (x1 - x0) * t / T
    for t0, t1, lab, v, col in segs:
        if col:
            b.append(rect(tx(t0), kb(v), tx(t1) - tx(t0), y1 - kb(v), col, 0, extra='opacity="0.9"'))
            if lab:
                b.append(text((tx(t0) + tx(t1)) / 2, kb(v) - 10, lab, 15, 700, INK, "middle"))
    b.append(f'<line x1="{x0}" x2="{x1}" y1="{kb(45):.1f}" y2="{kb(45):.1f}" stroke="{PINK}" stroke-width="2.5" stroke-dasharray="8 6"/>')
    b.append(text(x1 - 8, kb(45) - 8, "free heap ≈ 45 KB", 14, 700, PINK, "end"))
    b.append(text((tx(1.75) + tx(4.57)) / 2, kb(18), "workspace 36.6 KB", 14, 600, INK, "middle"))
    b.append(text((tx(1.75) + tx(4.57)) / 2, kb(18) + 20, "LED blinks", 13, 500, INK, "middle"))
    marks = [(1.75, "our turn: close TLS"), (5.37, "post the move")]
    for t, lab in marks:
        b.append(f'<line x1="{tx(t):.1f}" x2="{tx(t):.1f}" y1="{y1}" y2="{y1 + 14}" stroke="{INK}" stroke-width="2"/>')
        b.append(text(tx(t) - 8 if t < 2 else tx(t), y1 + 32, lab, 14, 700, INK, "end" if t < 2 else "middle"))
    b.append(text(x1, y1 + 32, "time →", 14, 500, MUTED, "end"))
    # zoom on the workspace
    zx, full, zy = 32, 936, 430
    a0, a1 = tx(1.75), tx(4.57)
    b.append(f'<path d="M {a0:.1f} {y1} L {a0:.1f} 380 L {zx} {zy} M {a1:.1f} {y1} L {a1:.1f} 380 L {zx + full} {zy}" '
             f'stroke="{MUTED}" stroke-width="1.5" fill="none" stroke-dasharray="4 4"/>')
    b.append(text((a0 + a1) / 2, 396, "inside the workspace", 14, 700, MUTED, "middle"))
    segs = [(12.288, ["residual stream  12.3 KB", "64 x 96 int16"], YEL),
            (18.432, ["activations q, k, v  18.4 KB", "3 x 6.1 KB int8, reused for attention output, MLP, heads"], BLUE),
            (2.304, ["tile", "2.3 KB"], PINK),
            (3.608, ["scales,", "row sums", "3.6 KB"], "#CFC6B4")]
    tot = sum(sg[0] for sg in segs)
    x = zx
    for kb, lines, col in segs:
        w = full * kb / tot
        b.append(rect(x, zy, w - 2, 62, col, 4))
        big = w > 200
        for k, ln in enumerate(lines):
            yy = zy + (27 + 20 * k if big else 20 + 16 * k - (8 if len(lines) == 3 else 0) + 8)
            b.append(text(x + w / 2 - 1, yy, ln, (15 if k == 0 else 12) if big else 12, 700 if (big and k == 0) or not big else 500,
                          INK, "middle"))
        if kb == 2.304:
            tile_x = x + w / 2 - 1
        x += w
    # flash: the weights never enter RAM
    fy = 560
    b.append(rect(zx, fy, full, 36, "#CFC6B4", 6))
    b.append(text(zx + full / 2, fy + 24, "int8 weights: 955 KB, 26x the workspace. They stay in flash.", 16, 700, INK, "middle"))
    b.append(arrow(tile_x, fy - 2, tile_x, zy + 66, INK, 2.5))
    b.append(text(tile_x - 12, fy - 24, "read 2.3 KB at a time while computing", 14, 600, INK, "end"))
    b.append(text(zx, 628, "David (ESP8266), sizes from the engine code.", 13, 500, MUTED))
    return svg(W, H, "".join(b), "RAM use during one move, and what is inside the workspace")


# ---------------------------------------------------------------- 4. speed
def fig_speed():
    W, H = 1000, 550
    b = [text(32, 46, "Time per move on the ESP8266 (160 MHz, no FPU)", 24, 800)]
    steps = [(11.6, "First port: int8 matmuls in C, float softmax / SiLU / norms (software float)", "#CFC6B4"),
             (3.75, "Everything in fixed point: lookup tables for exp and SiLU, integer requantization", BLUE),
             (2.74, "Hand-written Xtensa kernels (3.48 cycles per multiply-add) + flash read at 80 MHz quad", YEL),
             (2.82, "Final: 64-bit products where int32 could overflow (+3 %)", GREEN)]
    x0, xs = 110, 64  # px per second
    for k, (v, lab, col) in enumerate(steps):
        y = 86 + k * 72
        b.append(rect(x0, y, v * xs, 34, col, 6))
        b.append(text(x0 - 12, y + 24, f"{v:g} s", 18, 800, INK, "end", MONO))
        b.append(text(x0 + 4, y + 56, lab, 14, 500, MUTED))
    b.append(text(32, 400, "Where the time goes (before the 64-bit guards, ms)", 17, 800))
    parts = [("QKV", 923, BLUE), ("MLP up", 663, PINK), ("attention", 301, "#7CC4FF"), ("MLP down", 287, "#FF9DBC"),
             ("bias", 186, "#9FC79B"), ("proj", 153, "#B9D2B7"), ("rest", 226, "#CFC6B4")]
    x, y, sc = 32, 416, (W - 64) / 2739
    for name, ms, col in parts:
        w = ms * sc
        b.append(rect(x, y, w - 2, 40, col, 4))
        b.append(text(x + w / 2, y + 26, str(ms), 14, 800, INK, "middle", MONO))
        b.append(text(x + w / 2, y + 62, name, 13, 600, MUTED, "middle"))
        x += w
    b.append(text(32, 530, "The ESP32-S3 runs Goliath (7× the compute) in about 3.0 s per move with its SIMD instructions.",
                  14, 500, MUTED))
    return svg(W, H, "".join(b), "Speed-ups on the ESP8266")


if __name__ == "__main__":
    for name, f in [("architecture", fig_architecture), ("tokens", fig_tokens), ("line_of_sight", fig_line_of_sight), ("ram", fig_ram),
                    ("speed", fig_speed)]:
        open(os.path.join(HERE, name + ".svg"), "w").write(f())
        print(name)
