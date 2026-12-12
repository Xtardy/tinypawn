#include "pawn_int8.h"
#include <math.h>
#include <string.h>
#include <limits.h>
#include <stdlib.h>

#define D PAWN_D
#define L PAWN_L
#define H PAWN_H
#define HD PAWN_HD
#define HID PAWN_HID
#define GP PAWN_GP
#define GH PAWN_GH
#define GT PAWN_GT
#define PD PAWN_PD
#define VD PAWN_VD
#define NF PAWN_NF
#define GZ (GT + NF)   // mix outputs per head: 16 learned templates + 4 fixed masks
#define NREL 225       // relative templates 15 x 15
#define EPS 1e-5f                   // GAB LayerNorm
#define EPS_RMS 1.1920929e-7f       // RMSNorm (fp32 machine eps, like torch)
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
// Weight tile buffer: must hold one QKV head (HD*D) and the small GAB/head blocks.
#define WB_BYTES al4c(MAX2(HD * D, 2304))  // the heads go through x (free at the end)
#define al4c(n) (((n) + 3) & ~3)
// max rows of a tile: QKV (HD), proj (24), MLP up (WB/2/D), MLP down (WB/HID)
#define WSN MAX2(MAX2(HD, 24), MAX2(WB_BYTES / 2 / D, WB_BYTES / HID))
#define FSN MAX2(MAX2(64, H * GZ), MAX2(HD, PD))   // scales/biases of a tile
// Tokens processed together in the MLP: h[MLP_GROUP][HID] must fit in the q buffer (64*D).
#define MLP_GROUP (HID <= D ? 64 : HID <= 2 * D ? 32 : HID <= 4 * D ? 16 : 8)

#if defined(ARDUINO_ARCH_ESP8266)
#include <c_types.h>
#define HOT ICACHE_RAM_ATTR
#else
#define HOT
#endif

#ifdef PAWN_PROF
uint32_t pawn_prof[10];
extern uint32_t pawn_cycles(void);
#define PT(i) do { uint32_t _n = pawn_cycles(); pawn_prof[_pi] += _n - _pt; _pt = _n; _pi = (i); } while (0)
#define PSTART uint32_t _pt = pawn_cycles(); int _pi = 0
#else
#define PT(i)
#define PSTART
#endif

// ---------------------------------------------------------------- blob layout
static inline uint32_t al4(uint32_t n) { return (n + 3u) & ~3u; }
typedef struct { uint32_t w, s, b; } lin_t;
typedef struct {
    uint32_t sc, n1, qn, kn, gn1w, gn1b, gn2w, gn2b, n2;
    lin_t qkv, gc, gm, proj, up, down;
} blk_t;
static struct {
    uint32_t gsc, piece, square, castle, ep, norm, total;
    lin_t tmpl, pq, pk, v1, v2, v3;
    blk_t b[L];
    int ready;
} LY;
static uint32_t cur;
static lin_t mklin(int out, int in, int bias) {
    lin_t l;
    l.w = cur; cur += al4((uint32_t)(out * in));
    l.s = cur; cur += 4u * out;
    l.b = 0;
    if (bias) { l.b = cur; cur += 4u * out; }
    return l;
}
static uint32_t mkvec(int n) { uint32_t o = cur; cur += 4u * n; return o; }

// Same order as tools/pawn_blob.py.
static void layout(void) {
    if (LY.ready) return;
    cur = 64;  // header
    LY.gsc = mkvec(4);  // s_res, s_fin, -, -
    LY.piece = mkvec(PAWN_NPIECE * D);
    LY.square = mkvec(64 * D);
    LY.castle = mkvec(PAWN_NCASTLE * D);
    LY.ep = mkvec(PAWN_NEP * D);
    LY.tmpl = mklin(NREL, GT, 1);
    for (int l = 0; l < L; l++) {
        blk_t *b = &LY.b[l];
        b->sc = mkvec(16);  // s_y1 s_q s_k s_v s_a s_y2 s_h, attn growth, mlp growth, -
        b->n1 = mkvec(D);
        b->qkv = mklin(3 * D, D, 0);
        b->qn = mkvec(HD);
        b->kn = mkvec(HD);
        b->gc = mklin(GH, 64 * GP, 1);
        b->gn1w = mkvec(GH); b->gn1b = mkvec(GH);
        b->gm = mklin(H * GZ, GH, 1);
        b->gn2w = mkvec(GZ); b->gn2b = mkvec(GZ);
        b->proj = mklin(D, D, 0);
        b->n2 = mkvec(D);
        b->up = mklin(2 * HID, D, 0);
        b->down = mklin(D, HID, 0);
    }
    LY.norm = mkvec(D);
    LY.pq = mklin(PD, D, 1);
    LY.pk = mklin(PD, D, 1);
    LY.v1 = mklin(VD, D, 1);
    LY.v2 = mklin(64, 64 * VD, 1);
    LY.v3 = mklin(1, 64, 1);
    LY.total = cur;
    LY.ready = 1;
}
uint32_t pawn_blob_size(void) { layout(); return LY.total; }

// ---------------------------------------------------------------- workspace
typedef struct { int32_t m; int8_t pre, post; } rq_t;  // integer rescaling
typedef struct {
    int16_t (*x)[D];                  // [64][D] residual stream: value = x * 2^ex[t] * RES_BASE
    int8_t ex[64];
    int8_t (*q)[D];                   // [64][D] q, then attention output, MLP h, policy heads
    int8_t (*k)[D], (*v)[D];          // [64][D] each; k also serves as y for the MLP
    union { int8_t *i8; float *f; } wb;  // weight tile (WB_BYTES), allocated separately
    rq_t yr[64];                      // norm 1 factor per square: y recomputed on the fly
    float nw[D];                      // norm weights
    int16_t nq[D];
    float nmul;
    float fs[FSN], fb[FSN];             // scales / biases of a tile
    int16_t fx[H][NF + 1];            // fixed mask coefficients in Q8 (index 0 = outside mask)
    uint8_t board[64];
    float sc[16];
    float s_fin;
    int32_t ysum[64];                 // row sums of y
    int32_t hsum[MLP_GROUP];          // row sums of h (MLP)
    int32_t wsum[2 * WSN];            // row sums of the current weight tile (g then u)
    int16_t qsum[64][H], ksum[64][H]; // per-head sums of q and k
#if defined(PAWN_S3_SIMD)
    int8_t (*yc)[D];                  // norm 1 y computed once per block (shifted), for QKV
#endif
} ws_t;
_Static_assert(HD % 8 == 0 && D % 8 == 0 && HID % 8 == 0 && MLP_GROUP % 2 == 0 && (D % 24) % 2 == 0 &&
               (WB_BYTES / HID) % 2 == 0 &&
               HID % (WB_BYTES / 2 / D) == 0 && (WB_BYTES / 2 / D) % 2 == 0, "2 x 2 blocks: sizes must be even");
_Static_assert(HD % 4 == 0, "attention: 4 channels per pass");
#define TQB al4c(H * (NREL + 1) * 2)  // block GAB templates (int16 Q8), at the head of the tile
_Static_assert(TQB + 16 * GT <= WB_BYTES, "GAB templates: tile too small");
_Static_assert(PD * D <= 64 * D && VD * D <= WB_BYTES && 64 * VD <= WB_BYTES && 64 * GP + (64 * GP + GH + H * GZ) * 4 <= WB_BYTES, "head / GAB buffers");
_Static_assert((64 * VD + 128) * 4 <= 64 * D, "value head: v too small");
// Workspace in 6 chunks (largest: x, 64*D*2 bytes): tolerates a fragmented heap.
uint32_t pawn_ws_size(void) { return sizeof(ws_t) + WB_BYTES + 64 * D * 2 + 3 * 64 * D; }
#if defined(PAWN_S3_SIMD)  // buffers aligned on 16 (PIE 128-bit loads)
static void *amalloc(size_t n) {
    uint8_t *p = (uint8_t *)malloc(n + 16 + sizeof(void *));
    if (!p) return 0;
    uintptr_t a = ((uintptr_t)p + sizeof(void *) + 15) & ~(uintptr_t)15;
    ((void **)a)[-1] = p;
    return (void *)a;
}
static void afree(void *q) { if (q) free(((void **)q)[-1]); }
#define AL16 __attribute__((aligned(16)))
#else
#define amalloc malloc
#define afree free
#define AL16 __attribute__((aligned(4)))
#endif
void *pawn_ws_new(void) {
    ws_t *W = (ws_t *)malloc(sizeof(ws_t));
    if (!W) return 0;
    W->x = (int16_t(*)[D])amalloc(64 * D * 2);
    W->wb.i8 = (int8_t *)amalloc(WB_BYTES);
    W->q = (int8_t(*)[D])amalloc(64 * D);
    W->k = (int8_t(*)[D])amalloc(64 * D);
    W->v = (int8_t(*)[D])amalloc(64 * D);
#if defined(PAWN_S3_SIMD)
    W->yc = (int8_t(*)[D])amalloc(64 * D);
    if (!W->yc) { pawn_ws_free(W); return 0; }
#endif
    if (!W->x || !W->wb.i8 || !W->q || !W->k || !W->v) { pawn_ws_free(W); return 0; }
    return W;
}
void pawn_ws_free(void *p) {
    ws_t *W = (ws_t *)p;
    if (!W) return;
    afree(W->x); afree(W->wb.i8); afree(W->q); afree(W->k); afree(W->v);
#if defined(PAWN_S3_SIMD)
    afree(W->yc);
#endif
    free(W);
}

// ---------------------------------------------------------------- utilities
static HOT int32_t dot8(const int8_t *a, const int8_t *b, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; i++) s += (int32_t)a[i] * b[i];
    return s;
}
// Fast int8 dot product: each signed byte v becomes v^0x80 = v+128 (unsigned), read in
// 32-bit words and extracted with extui. Exact correction: sum(a*b) = sum(a'b') - 128(Sa+Sb) - 16384 n.
// a, b 4-byte aligned, n multiple of 4.
typedef uint32_t __attribute__((may_alias)) u32a;
static HOT uint32_t dotu(const int8_t *a, const int8_t *b, int n) {
    const u32a *pa = (const u32a *)a, *pb = (const u32a *)b;
    uint32_t s = 0;
    for (int i = 0; i < n / 4; i++) {
        uint32_t x = pa[i] ^ 0x80808080u, y = pb[i] ^ 0x80808080u;
        s += (x & 0xff) * (y & 0xff) + ((x >> 8) & 0xff) * ((y >> 8) & 0xff) +
             ((x >> 16) & 0xff) * ((y >> 16) & 0xff) + (x >> 24) * (y >> 24);
    }
    return s;
}
static inline int32_t dotc(const int8_t *a, const int8_t *b, int n, int32_t sa, int32_t sb) {
    return (int32_t)dotu(a, b, n) - 128 * (sa + sb) - 16384 * n;
}
// ---- 2 x 2 block on SHIFTED bytes (v ^ 0x80, see flip): rows a, a+SA and b, b+SB, n multiple of 4.
// r = {a0.b0, a0.b1, a1.b0, a1.b1} unsigned; corrected by DCOR. On ESP8266: asm, 12 registers,
// direct byte reads and mul16u (no stack spill). Elsewhere: same computation in C.
static HOT void flip(int8_t *p, int n) {  // n multiple of 4, p aligned
    u32a *w = (u32a *)p;
    for (int i = 0; i < n / 4; i++) w[i] ^= 0x80808080u;
}
#if defined(ARDUINO_ARCH_ESP8266)  // asm: engine/dot22_lx106.S (14 registers, byte reads, mul16u)
void pawn_dot22_d(const int8_t *a, const int8_t *b, int n, uint32_t *r);
void pawn_dot22_h(const int8_t *a, const int8_t *b, int n, uint32_t *r);
void pawn_dot12_d(const int8_t *a, const int8_t *b, int n, uint32_t *r);
void pawn_attn4(const uint16_t *p, const int8_t *v, uint32_t *r);
#define dot22_d pawn_dot22_d
#define dot22_h pawn_dot22_h
#define dot12_d pawn_dot12_d
#define attn4 pawn_attn4
#else
#if defined(PAWN_S3_SIMD)  // asm: engine/dot22_s3.S (ESP32-S3, PIE 128-bit, addresses aligned on 16)
void pawn_dot22_d(const int8_t *a, const int8_t *b, int n, uint32_t *r);
void pawn_dot22_h(const int8_t *a, const int8_t *b, int n, uint32_t *r);
#define dot22_d pawn_dot22_d
#define dot22_h pawn_dot22_h
_Static_assert(D % 16 == 0 && HID % 16 == 0 && (WB_BYTES / 2) % 16 == 0, "PIE: rows must be multiples of 16 bytes");
#else
#define DEF_DOT22(NAME, SA, SB)                                                                      \
static HOT void NAME(const int8_t *a_, const int8_t *b_, int n, uint32_t *r) {                       \
    const uint8_t *a = (const uint8_t *)a_, *b = (const uint8_t *)b_;                                \
    uint32_t s00 = 0, s01 = 0, s10 = 0, s11 = 0;                                                     \
    for (int i = 0; i < n; i++) {                                                                    \
        uint32_t x0 = a[i], x1 = a[SA + i], y0 = b[i], y1 = b[SB + i];                               \
        s00 += x0 * y0; s01 += x0 * y1; s10 += x1 * y0; s11 += x1 * y1;                             \
    }                                                                                                \
    r[0] = s00; r[1] = s01; r[2] = s10; r[3] = s11;                                                  \
}
DEF_DOT22(dot22_d, D, D)        // weight rows of length D x activation rows of length D
DEF_DOT22(dot22_h, HID, HID)    // MLP down: length HID
#endif
// 1 x 2: a . b and a . (b + D), shifted bytes
static HOT void dot12_d(const int8_t *a_, const int8_t *b_, int n, uint32_t *r) {
    const uint8_t *a = (const uint8_t *)a_, *b = (const uint8_t *)b_;
    uint32_t s0 = 0, s1 = 0;
    for (int i = 0; i < n; i++) { s0 += (uint32_t)a[i] * b[i]; s1 += (uint32_t)a[i] * b[D + i]; }
    r[0] = s0; r[1] = s1;
}
// Attention output, 4 channels (v transposed: rows of 64 shifted bytes) : r[c] = sum_j p[j] * v[c][j]
static HOT void attn4(const uint16_t *p, const int8_t *v_, uint32_t *r) {
    const uint8_t *v = (const uint8_t *)v_;
    uint32_t s[4] = {0, 0, 0, 0};
    for (int j = 0; j < 64; j++)
        for (int c = 0; c < 4; c++) s[c] += (uint32_t)p[j] * v[64 * c + j];
    for (int c = 0; c < 4; c++) r[c] = s[c];
}
#endif
#if defined(ARDUINO_ARCH_ESP8266)
_Static_assert(D + 3 <= 255 && HID + 3 <= 255, "l8ui offsets (0..255)");
#endif
#define DCOR(u, sa, sb, n) ((int32_t)(u) - 128 * ((sa) + (sb)) - 16384 * (n))
static inline int32_t sum8(const int8_t *a, int n) {
    int32_t s = 0;
    for (int i = 0; i < n; i++) s += a[i];
    return s;
}
#ifdef PAWN_SATCOUNT
long pawn_sat8, pawn_sat16;
#define SAT8 pawn_sat8++
#define SAT16 pawn_sat16++
#else
#define SAT8
#define SAT16
#endif
static inline int8_t q8(float v) {
    int r = (int)(v >= 0 ? v + 0.5f : v - 0.5f);
    if (r > 127 || r < -127) SAT8;
    return (int8_t)(r > 127 ? 127 : r < -127 ? -127 : r);
}
// Block floating-point residual stream (one exponent per square): PAWN grows the
// residual by about x2 per block (median 5 -> 1e5), a fixed int16 scale does not fit.
#define RES_BASE (1.f / 256.f)
// Before an addition, the max of each square is brought under 32767 / (calibrated growth x 1.5):
// the lost precision only affects the part of the residual that the addition will make minor.
static int res_hi(float growth) {
    float g = growth * 1.5f;
    int hi = g > 1.f ? (int)(32767.f / g) : 21844;
    return hi < 1 ? 1 : hi;  // floor 4: block 0 attention can grow the residual ~5000x
}
static void res_renorm(ws_t *W, int RES_HI) {
    const int RES_LO = RES_HI / 4;
    for (int t = 0; t < 64; t++) {
        int16_t *x = W->x[t];
        int m = 0;
        for (int d = 0; d < D; d++) { int a = x[d] < 0 ? -x[d] : x[d]; if (a > m) m = a; }
        int sh = 0;
        while ((m >> sh) > RES_HI) sh++;
        if (sh) {
            for (int d = 0; d < D; d++) x[d] = (int16_t)((x[d] + (1 << (sh - 1))) >> sh);
            W->ex[t] += sh;
        } else {
            while (m && m < RES_LO && W->ex[t] > -24) {
                for (int d = 0; d < D; d++) x[d] = (int16_t)(x[d] * 2);
                m *= 2; W->ex[t]--;
            }
        }
    }
}
static inline float res_scale(const ws_t *W, int t) { return ldexpf(RES_BASE, W->ex[t]); }
static inline int16_t q16(float v) {
    int r = (int)(v >= 0 ? v + 0.5f : v - 0.5f);
    if (r > 32767 || r < -32767) SAT16;
    return (int16_t)(r > 32767 ? 32767 : r < -32767 ? -32767 : r);
}
// Integer rescaling: y ~= x * f, with |x| < 2^xbits.  m in [2^14, 2^15).
static rq_t mkrq(float f, int xbits) {
    rq_t r = {0, 0, 0};
    if (!(f > 0)) return r;
    int e;
    float fr = frexpf(f, &e);
    int32_t m = (int32_t)(fr * 32768.f + 0.5f);
    if (m == 32768) { m = 16384; e++; }
    int pre = xbits > 16 ? xbits - 16 : 0;
    r.m = m; r.pre = (int8_t)pre; r.post = (int8_t)(15 - e - pre);
    return r;
}
static inline int32_t rqa(int32_t x, rq_t r) {
    if (r.pre) x = (x + (1 << (r.pre - 1))) >> r.pre;
    int32_t v = x * r.m;
    return r.post > 0 ? (v + (1 << (r.post - 1))) >> r.post : (int32_t)((uint32_t)v << -r.post);
}
// rqa then shift by the square's exponent, in one step: the intermediate value (RES_BASE units)
// overflows int32 once the residual exceeds ~8e6 (Goliath v1 reaches 1.3e7)
static inline int32_t rqa_res(int32_t x, rq_t r, int ex) {
    if (r.pre) x = (x + (1 << (r.pre - 1))) >> r.pre;
    int32_t v = x * r.m;
    int s = r.post + ex;
    if (s > 0) return s > 30 ? 0 : (v + (1 << (s - 1))) >> s;
    int64_t w = (int64_t)v << -s;
    return w > 65535 ? 65535 : w < -65535 ? -65535 : (int32_t)w;
}
// x * f for a 64-bit x (r from mkrq(f, 0)), clamped to int32
static inline int32_t rqa64(int64_t x, rq_t r) {
    int64_t v = x * r.m;
    if (r.post > 0) v = (v + ((int64_t)1 << (r.post - 1))) >> r.post;
    else v = v << -r.post;
    return v > 2147483647 ? 2147483647 : v < -2147483647 ? -2147483647 : (int32_t)v;
}
static inline int32_t shr_round(int32_t v, int sh) { return sh > 0 ? (v + (1 << (sh - 1))) >> sh : (int32_t)((uint32_t)v << -sh); }
static inline int8_t sat8(int32_t v) { if (v > 127 || v < -127) SAT8; return (int8_t)(v > 127 ? 127 : v < -127 ? -127 : v); }
static inline int16_t sat16(int32_t v) { if (v > 32767 || v < -32767) SAT16; return (int16_t)(v > 32767 ? 32767 : v < -32767 ? -32767 : v); }

// exp(-x/256) in Q15 for x = 0..4095 : EXH[x>>6] * EXL[x&63] >> 15 ; Q15 sigmoid on [-8, 8) step 1/16.
// Frozen tables (computed once with glibc expf): identical on all targets, whatever their libm.
static const uint16_t EXH[64] = {32767,25520,19875,15479,12055,9388,7312,5694,4435,3454,2690,2095,1631,1271,990,771,600,467,364,283,221,172,134,104,81,63,49,38,30,23,18,14,11,9,7,5,4,3,2,2,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
static const uint16_t EXL[64] = {32767,32640,32513,32386,32260,32134,32009,31884,31760,31636,31513,31390,31267,31146,31024,30903,30783,30663,30543,30424,30305,30187,30070,29952,29836,29719,29603,29488,29373,29259,29144,29031,28918,28805,28693,28581,28469,28358,28248,28138,28028,27919,27810,27701,27593,27486,27379,27272,27166,27060,26954,26849,26744,26640,26536,26433,26330,26227,26125,26023,25922,25821,25720,25620};
static const uint16_t SIG[257] = {11,12,12,13,14,15,16,17,18,19,21,22,23,25,26,28,30,32,34,36,38,41,43,46,49,52,56,59,63,67,72,76,81,86,92,98,104,111,118,125,133,142,151,161,171,182,194,206,219,233,248,264,281,299,318,338,360,383,407,433,461,490,521,554,589,627,666,708,753,800,851,904,960,1020,1084,1152,1223,1299,1379,1464,1554,1649,1750,1856,1969,2088,2213,2346,2486,2633,2788,2952,3124,3305,3496,3696,3906,4126,4357,4598,4851,5115,5391,5678,5978,6289,6613,6949,7297,7658,8031,8416,8812,9221,9641,10071,10512,10963,11424,11893,12371,12856,13347,13844,14346,14852,15361,15872,16384,16895,17406,17915,18421,18923,19420,19911,20396,20874,21343,21804,22255,22696,23126,23546,23955,24351,24736,25109,25470,25818,26154,26478,26789,27089,27376,27652,27916,28169,28410,28641,28861,29071,29271,29462,29643,29815,29979,30134,30281,30421,30554,30679,30798,30911,31017,31118,31213,31303,31388,31468,31544,31615,31683,31747,31807,31863,31916,31967,32014,32059,32101,32140,32178,32213,32246,32277,32306,32334,32360,32384,32407,32429,32449,32468,32486,32503,32519,32534,32548,32561,32573,32585,32596,32606,32616,32625,32634,32642,32649,32656,32663,32669,32675,32681,32686,32691,32695,32700,32704,32708,32711,32715,32718,32721,32724,32726,32729,32731,32733,32735,32737,32739,32741,32742,32744,32745,32746,32748,32749,32750,32751,32752,32753,32754,32755,32755,32756};
static void tables_init(void) {}
static inline uint32_t exp_q15(int32_t x) {  // x = -logit in Q8, >= 0
    if (x > 4095) return 0;
    return ((uint32_t)EXH[x >> 6] * EXL[x & 63]) >> 15;
}
static inline int32_t silu_q8(int32_t g) {  // g in Q8 -> silu(g) in Q8
    int32_t k = g >> 4;
    int32_t sg;
    if (k >= 128) sg = 32767;
    else if (k < -128) sg = 0;
    else { int32_t a = SIG[k + 128], b = SIG[k + 129]; sg = a + (((b - a) * (g & 15)) >> 4); }
    return (g * (sg >> 3)) >> 12;
}

// Deterministic exp and erf: only + - * /, floorf and ldexpf (exact in IEEE), for bit-identical results
// on PC, ESP8266 and ESP32-S3 (libms differ by one ulp). Relative error ~1e-7.
static inline float det_expf(float x) {
    if (x < -87.f) x = -87.f;
    if (x > 88.f) x = 88.f;
    float n = floorf(x * 1.44269504f + 0.5f);
    float r = (x - n * 0.693145751953125f) - n * 1.428606765330187e-06f;
    float p = 1.f + r * (1.f + r * (0.5f + r * (1.f / 6 + r * (1.f / 24 + r * (1.f / 120 + r * (1.f / 720 + r * (1.f / 5040)))))));
    return ldexpf(p, (int)n);
}
static inline float det_erff(float x) {  // erfc from Numerical Recipes (relative error < 1.2e-7)
    float z = x < 0 ? -x : x, t = 1.f / (1.f + 0.5f * z);
    float c = t * det_expf(-z * z - 1.26551223f +
                           t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f +
                           t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0 ? 1.f - c : c - 1.f;
}
static inline float gelu(float x) { return 0.5f * x * (1.f + det_erff(x * 0.70710678f)); }

static void layernorm(float *z, int n, const float *w, const float *b) {
    float m = 0, v = 0;
    for (int i = 0; i < n; i++) m += z[i];
    m /= n;
    for (int i = 0; i < n; i++) { float d = z[i] - m; v += d * d; }
    float r = 1.f / sqrtf(v / n + EPS);
    for (int i = 0; i < n; i++) z[i] = (z[i] - m) * r * w[i] + b[i];
}

// RMSNorm of an int16 row -> int8 (scale s_out), weights in W->nw.
static void tile_sums(ws_t *W, const int8_t *w, int rows, int in, int32_t *dst) {
    for (int i = 0; i < rows; i++) dst[i] = sum8(w + i * in, in);
}
static void tile_prep(ws_t *W, int8_t *w, int rows, int in, int32_t *dst) {  // sums then shifted bytes
    tile_sums(W, w, rows, in, dst);
    flip(w, rows * in);
}
static void rms_prep(ws_t *W, float s_out) {  // norm weights (W->nw) -> relative Q15
    float mx = 1e-30f;
    for (int d = 0; d < D; d++) mx = fmaxf(mx, fabsf(W->nw[d]));
    for (int d = 0; d < D; d++) W->nq[d] = (int16_t)(W->nw[d] / mx * 32767.f + (W->nw[d] >= 0 ? 0.5f : -0.5f));
    W->nmul = mx / s_out / 32767.f;
}
static rq_t rms_rq(ws_t *W, const int16_t *x) {  // row factor ({0} if zero: y = 0)
    int64_t ss = 0;
    for (int d = 0; d < D; d++) ss += (int32_t)x[d] * x[d];
    if (!ss) { rq_t z = {0, 0, 0}; return z; }
    return mkrq(W->nmul / sqrtf((float)ss / D), 30);
}
static void rms_apply(ws_t *W, const int16_t *x, rq_t q, int8_t *y) {
    for (int d = 0; d < D; d++) y[d] = sat8(rqa((int32_t)x[d] * W->nq[d], q));
}
static void rms_row(ws_t *W, const int16_t *x, int8_t *y) { rms_apply(W, x, rms_rq(W, x), y); }

// Line-of-sight masks of square i: code[j] = 1 + channel (0 direct orth, 1 direct diag,
// 2 orth through a piece, 3 diag through a piece), 0 otherwise. Occupancy only.
static void los_row(const uint8_t *board, int i, int8_t *code) {
    static const int8_t DR[8] = {0, 0, 1, -1, 1, 1, -1, -1}, DF[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    memset(code, 0, 64);
    const int r = i >> 3, f = i & 7;
    for (int d = 0; d < 8; d++) {
        int n = 0, rr = r, ff = f;
        for (;;) {
            rr += DR[d]; ff += DF[d];
            if ((unsigned)rr > 7 || (unsigned)ff > 7) break;
            const int j = rr * 8 + ff;
            code[j] = (int8_t)(1 + (d >= 4) + 2 * n);
            if (board[j] && ++n > 1) break;
        }
    }
}

// ---------------------------------------------------------------- block
static void block(pawn_read_fn rd, ws_t *W, const blk_t *b) {
    PSTART;
    float *sc = W->sc;
    rd(b->sc, sc, 64);
    const float s_y1 = sc[0], s_q = sc[1], s_k = sc[2], s_v = sc[3], s_a = sc[4], s_y2 = sc[5], s_h = sc[6];

    rd(b->n1, W->nw, 4 * D);
    rms_prep(W, s_y1);
    for (int t = 0; t < 64; t++) {  // y is not stored: factor and sum only
        int8_t yt[D];
        W->yr[t] = rms_rq(W, W->x[t]);
        rms_apply(W, W->x[t], W->yr[t], yt);
        W->ysum[t] = sum8(yt, D);
    }

    PT(2);
    // QKV in tiles of HD rows. v: integer; q, k: float QK-norm (no division).
    {
        float qkn[HD], fsi[HD];
#if defined(PAWN_S3_SIMD)
        for (int t = 0; t < 64; t++) rms_apply(W, W->x[t], W->yr[t], W->yc[t]);
        flip(W->yc[0], 64 * D);
#endif
        for (int part = 0; part < 3; part++) {
            int8_t(*dst)[D] = part == 0 ? W->q : part == 1 ? W->k : W->v;
            float s_out = part == 0 ? s_q : part == 1 ? s_k : s_v;
            if (part < 2) {
                rd(part == 0 ? b->qn : b->kn, qkn, 4 * HD);
                for (int i = 0; i < HD; i++) qkn[i] /= s_out;
            }
            for (int h = 0; h < H; h++) {
                uint32_t r0 = (uint32_t)(part * D + h * HD);
                rd(b->qkv.w + r0 * D, W->wb.i8, HD * D);
                rd(b->qkv.s + r0 * 4, W->fs, 4 * HD);
                tile_prep(W, W->wb.i8, HD, D, W->wsum);
                rq_t rv[HD];
                for (int i = 0; i < HD; i++) {
                    fsi[i] = W->fs[i] * s_y1;
                    if (part == 2) rv[i] = mkrq(fsi[i] / s_v, 21);
                }
                int8_t(*vt)[64] = (int8_t(*)[64])W->v;  // v transposed: vt[channel][square]
                for (int t = 0; t < 64; t += 2) {
#if defined(PAWN_S3_SIMD)
                    int8_t(*yt)[D] = W->yc + t;
#else
                    int8_t yt[2][D] AL16;
                    rms_apply(W, W->x[t], W->yr[t], yt[0]);
                    rms_apply(W, W->x[t + 1], W->yr[t + 1], yt[1]);
                    flip(yt[0], 2 * D);
#endif
                    int32_t dv[2][HD];
                    for (int i = 0; i < HD; i += 2) {
                        uint32_t r4[4];
                        dot22_d(W->wb.i8 + i * D, yt[0], D, r4);
                        dv[0][i] = DCOR(r4[0], W->wsum[i], W->ysum[t], D);
                        dv[1][i] = DCOR(r4[1], W->wsum[i], W->ysum[t + 1], D);
                        dv[0][i + 1] = DCOR(r4[2], W->wsum[i + 1], W->ysum[t], D);
                        dv[1][i + 1] = DCOR(r4[3], W->wsum[i + 1], W->ysum[t + 1], D);
                    }
                    for (int e = 0; e < 2; e++) {
                        const int tt = t + e;
                        if (part == 2) {
                            for (int i = 0; i < HD; i++) vt[h * HD + i][tt] = sat8(rqa(dv[e][i], rv[i]));
                            continue;
                        }
                        int8_t *o = dst[tt] + h * HD;
                        float f[HD], ss = 0;
                        for (int i = 0; i < HD; i++) {
                            f[i] = (float)dv[e][i] * fsi[i];
                            ss += f[i] * f[i];
                        }
                        float r = 1.f / sqrtf(ss / HD + EPS_RMS);
                        for (int i = 0; i < HD; i++) o[i] = q8(f[i] * r * qkn[i]);
                        if (part == 0) W->qsum[tt][h] = (int16_t)sum8(o, HD);
                        else W->ksum[tt][h] = (int16_t)sum8(o, HD);
                    }
                }
            }
        }
    }
    flip(W->q[0], 64 * D);  // q, k, v (transposed) are only used for the attention products from here on
    flip(W->k[0], 64 * D);
    flip(W->v[0], 64 * D);
    PT(1);
    {   // GAB (after QKV; block templates at the head of the tile, kept during attention)
        // group mean -> compress -> gelu -> LN -> mix -> gelu -> per-head LN (GZ outputs)
        float *z = W->wb.f;               // 64*GP floats at the head of the buffer
        float *g = W->wb.f + 64 * GP;     // GH
        float *m = g + GH;                // H*GZ
        const int cw = D / GP;
        for (int t = 0; t < 64; t++) {
            int8_t yt[D];
            rms_apply(W, W->x[t], W->yr[t], yt);
            for (int p = 0; p < GP; p++) {
                int32_t s = 0;
                for (int i = 0; i < cw; i++) s += yt[p * cw + i];
                z[t * GP + p] = (float)s * s_y1 / cw;
            }
        }
        // compress: GH rows of 64*GP, read one by one into the last quarter of the buffer
        int8_t *row = W->wb.i8 + WB_BYTES - 64 * GP;
        rd(b->gc.s, W->fs, 4 * GH);
        rd(b->gc.b, W->fb, 4 * GH);
        for (int o = 0; o < GH; o++) {
            rd(b->gc.w + (uint32_t)o * 64 * GP, row, 64 * GP);
            float s = 0;
            for (int i = 0; i < 64 * GP; i++) s += row[i] * z[i];
            g[o] = gelu(s * W->fs[o] + W->fb[o]);
        }
        rd(b->gn1w, W->fs, 4 * GH); rd(b->gn1b, W->fb, 4 * GH);
        layernorm(g, GH, W->fs, W->fb);
        rd(b->gm.s, W->fs, 4 * H * GZ);
        rd(b->gm.b, W->fb, 4 * H * GZ);
        for (int o = 0; o < H * GZ; o++) {
            rd(b->gm.w + (uint32_t)o * GH, row, GH);
            float s = 0;
            for (int i = 0; i < GH; i++) s += row[i] * g[i];
            m[o] = gelu(s * W->fs[o] + W->fb[o]);
        }
        rd(b->gn2w, W->fs, 4 * GZ); rd(b->gn2b, W->fb, 4 * GZ);
        int8_t coef[H][GT];
        float cs[H];
        for (int h = 0; h < H; h++) {
            float *c = m + h * GZ, mx = 1e-12f;
            layernorm(c, GZ, W->fs, W->fb);
            for (int i = 0; i < GT; i++) mx = fmaxf(mx, fabsf(c[i]));
            cs[h] = mx / 127.f;
            for (int i = 0; i < GT; i++) coef[h][i] = q8(c[i] / cs[h]);
            W->fx[h][0] = 0;
            for (int i = 0; i < NF; i++) W->fx[h][1 + i] = q16(c[GT + i] * 256.f);
        }
        int16_t(*TQ)[NREL + 1] = (int16_t(*)[NREL + 1])W->wb.i8;  // z, g, m already consumed
        int8_t *tw = W->wb.i8 + TQB;
        // Block relative templates: T[h][r] = coef[h] . Wt[r] + bt[r], in Q8 (NREL x H, in batches)
        const int RC = FSN < (WB_BYTES - TQB) / GT ? FSN : (WB_BYTES - TQB) / GT;
        for (int r0 = 0; r0 < NREL; r0 += RC) {
            int n = NREL - r0 < RC ? NREL - r0 : RC;
            rd(LY.tmpl.w + (uint32_t)r0 * GT, tw, al4((uint32_t)n * GT));
            rd(LY.tmpl.s + (uint32_t)r0 * 4, W->fs, 4u * n);
            rd(LY.tmpl.b + (uint32_t)r0 * 4, W->fb, 4u * n);
            for (int r = 0; r < n; r++)
                for (int h = 0; h < H; h++)
                    TQ[h][r0 + r] = q16(((float)dot8(tw + r * GT, coef[h], GT) * W->fs[r] * cs[h] +
                                               W->fb[r]) * 256.f);
        }
    }

    pawn_yield();
    PT(3);

    // Integer attention: Q8 scores, table exp, integer normalization; output in q (in place)
    {
        const rq_t rqk = mkrq(s_q * s_k / sqrtf((float)HD) * 256.f, 19);
        const rq_t ro = mkrq(s_v / 32767.f / s_a, 22);
        int32_t sc8[64];
        uint32_t p[64];
        uint16_t pq[64] __attribute__((aligned(4)));
        uint8_t rj[64];
        int8_t code[64];
        for (int j = 0; j < 64; j++) rj[j] = (uint8_t)((j >> 3) * 15 + (j & 7));
        for (int i = 0; i < 64; i++) {
            los_row(W->board, i, code);
            const int bi = rj[i] + 7 * 15 + 7;  // REL[i][j] = bi - rj[j]
            PT(4);
            for (int h = 0; h < H; h++) {
                const int8_t *qi = W->q[i] + h * HD;
                const int32_t qs = W->qsum[i][h];
                const int16_t *tq = ((const int16_t(*)[NREL + 1])W->wb.i8)[h] + bi, *fx = W->fx[h];
                int32_t mx = INT32_MIN;
                for (int j = 0; j < 64; j += 2) {
                    uint32_t r2[2];
                    dot12_d(qi, W->k[j] + h * HD, HD, r2);
                    for (int e = 0; e < 2; e++) {
                        int32_t v = rqa(DCOR(r2[e], qs, W->ksum[j + e][h], HD), rqk);
                        v += tq[-(int)rj[j + e]] + fx[code[j + e]];
                        sc8[j + e] = v;
                        if (v > mx) mx = v;
                    }
                }
                uint32_t sum = 0;
                for (int j = 0; j < 64; j++) { p[j] = exp_q15(mx - sc8[j]); sum += p[j]; }
                const uint32_t R = 2147418112u / sum;  // 32767 * 65536 / sum
                uint32_t ps = 0;
                for (int j = 0; j < 64; j++) { pq[j] = (uint16_t)((p[j] * R + 32768u) >> 16); ps += pq[j]; }
                const int8_t(*vt)[64] = (const int8_t(*)[64])W->v;
                for (int d = 0; d < HD; d += 4) {
                    uint32_t a4[4];
                    attn4(pq, vt[h * HD + d], a4);
                    for (int c = 0; c < 4; c++)  // q[i] of head h already consumed
                        W->q[i][h * HD + d + c] = sat8(rqa((int32_t)(a4[c] - 128 * ps), ro));
                }
            }
            W->ysum[i] = sum8(W->q[i], D);
            PT(3);
            if ((i & 15) == 15) pawn_yield();
        }
    }

    PT(5);
    res_renorm(W, res_hi(sc[7]));
    flip(W->q[0], 64 * D);  // attention output (sums already in ysum) -> shifted bytes
    // Projection, added to the residual (RES_BASE units then the square's exponent)
    for (int o0 = 0; o0 < D; o0 += 24) {
        int n = D - o0 < 24 ? D - o0 : 24;
        rq_t rp[24];
        rd(b->proj.w + (uint32_t)o0 * D, W->wb.i8, (uint32_t)n * D);
        rd(b->proj.s + (uint32_t)o0 * 4, W->fs, 4u * n);
        for (int i = 0; i < n; i++) rp[i] = mkrq(W->fs[i] * s_a / RES_BASE, 21);
        tile_prep(W, W->wb.i8, n, D, W->wsum);
        for (int t = 0; t < 64; t += 2)
            for (int i = 0; i < n; i += 2) {
                uint32_t r4[4];
                dot22_d(W->wb.i8 + i * D, W->q[t], D, r4);
                for (int e = 0; e < 4; e++) {
                    const int ii = i + (e >> 1), tt = t + (e & 1);
                    int32_t dlt = rqa_res(DCOR(r4[e], W->wsum[ii], W->ysum[tt], D), rp[ii], W->ex[tt]);
                    W->x[tt][o0 + ii] = sat16(W->x[tt][o0 + ii] + dlt);
                }
            }
    }

    // SwiGLU MLP, in token groups (h in the q buffer)
    PT(0);
    res_renorm(W, res_hi(sc[8]));
    rd(b->n2, W->nw, 4 * D);
    rms_prep(W, s_y2);
    int8_t(*Y)[D] = W->k;  // k and v are free after attention
    for (int t = 0; t < 64; t++) { rms_row(W, W->x[t], Y[t]); W->ysum[t] = sum8(Y[t], D); }
    flip(Y[0], 64 * D);
    PT(6);
    int8_t(*hb)[HID] = (int8_t(*)[HID])W->q;
    const rq_t rh = mkrq(1.f / (s_h * 65536.f), 0);  // silu(g) * u is Q16: 64 bits (overflowed int32 on Goliath v1)
    for (int t0 = 0; t0 < 64; t0 += MLP_GROUP) {
        const int TU = WB_BYTES / 2 / D;  // g (and u) rows per tile
        for (int j0 = 0; j0 < HID; j0 += TU) {
            int n = HID - j0 < TU ? HID - j0 : TU;
            int8_t *gw = W->wb.i8, *uw = W->wb.i8 + WB_BYTES / 2;
            rq_t rg[WB_BYTES / 2 / D], ru[WB_BYTES / 2 / D];
            rd(b->up.w + (uint32_t)j0 * D, gw, (uint32_t)n * D);
            rd(b->up.w + (uint32_t)(HID + j0) * D, uw, (uint32_t)n * D);
            rd(b->up.s + (uint32_t)j0 * 4, W->fs, 4u * n);
            rd(b->up.s + (uint32_t)(HID + j0) * 4, W->fb, 4u * n);
            for (int i = 0; i < n; i++) {
                rg[i] = mkrq(W->fs[i] * s_y2 * 256.f, 21);
                ru[i] = mkrq(W->fb[i] * s_y2 * 256.f, 21);
            }
            tile_prep(W, gw, n, D, W->wsum);
            tile_prep(W, uw, n, D, W->wsum + WSN);
            for (int t = t0; t < t0 + MLP_GROUP; t += 2)
                for (int i = 0; i < n; i += 2) {
                    uint32_t rg4[4], ru4[4];  // {i.t, i.t+1, i+1.t, i+1.t+1}
                    dot22_d(gw + i * D, Y[t], D, rg4);
                    dot22_d(uw + i * D, Y[t], D, ru4);
                    for (int e = 0; e < 4; e++) {
                        const int ii = i + (e >> 1), tt = t + (e & 1);
                        int32_t g = rqa(DCOR(rg4[e], W->wsum[ii], W->ysum[tt], D), rg[ii]);
                        int32_t u = rqa(DCOR(ru4[e], W->wsum[WSN + ii], W->ysum[tt], D), ru[ii]);
                        hb[tt - t0][j0 + ii] = sat8(rqa64((int64_t)silu_q8(g) * u, rh));
                    }
                }
        }
        for (int t = 0; t < MLP_GROUP; t++) W->hsum[t] = sum8(hb[t], HID);
        flip(hb[0], MLP_GROUP * HID);
        PT(7);
        const int TD = WB_BYTES / HID;
        for (int o0 = 0; o0 < D; o0 += TD) {
            int n = D - o0 < TD ? D - o0 : TD;
            rq_t rp[WB_BYTES / HID];
            rd(b->down.w + (uint32_t)o0 * HID, W->wb.i8, (uint32_t)n * HID);
            rd(b->down.s + (uint32_t)o0 * 4, W->fs, 4u * n);
            for (int i = 0; i < n; i++) rp[i] = mkrq(W->fs[i] * s_h / RES_BASE, 22);
            tile_prep(W, W->wb.i8, n, HID, W->wsum);
            for (int t = t0; t < t0 + MLP_GROUP; t += 2)
                for (int i = 0; i < n; i += 2) {
                    uint32_t r4[4];
                    dot22_h(W->wb.i8 + i * HID, hb[t - t0], HID, r4);
                    for (int e = 0; e < 4; e++) {
                        const int ii = i + (e >> 1), tt = t + (e & 1);
                        int32_t dlt = rqa_res(DCOR(r4[e], W->wsum[ii], W->hsum[tt - t0], HID), rp[ii], W->ex[tt]);
                        W->x[tt][o0 + ii] = sat16(W->x[tt][o0 + ii] + dlt);
                    }
                }
        }
        pawn_yield();
        PT(6);
    }
    PT(0);
}

// ---------------------------------------------------------------- full pass
int pawn_forward(pawn_read_fn rd, void *wsp, const uint8_t board[64], int castle, int ep,
                 const uint16_t *idx, int n, float *logits, float *value) {
    ws_t *W = (ws_t *)wsp;
    layout();
    tables_init();
    uint32_t hdr[16];
    rd(0, hdr, 64);
    if (hdr[0] != PAWN_MAGIC || hdr[1] != D || hdr[2] != L || hdr[3] != H || hdr[4] != HID ||
        hdr[5] != NF || hdr[15] != LY.total)
        return -1;
    float g[4];
    rd(LY.gsc, g, 16);
    (void)g[0];
    W->s_fin = g[1];

    // Embeddings: piece + square + castling + en passant
    {
        float *e = W->wb.f, *ce = e + D, *pe = e + 2 * D;
        rd(LY.castle + (uint32_t)castle * D * 4, W->nw, 4 * D);
        rd(LY.ep + (uint32_t)ep * D * 4, ce, 4 * D);
        for (int d = 0; d < D; d++) W->nw[d] += ce[d];
        for (int t = 0; t < 64; t++) {
            rd(LY.piece + (uint32_t)board[t] * D * 4, e, 4 * D);
            rd(LY.square + (uint32_t)t * D * 4, pe, 4 * D);
            float m = 0;
            for (int d = 0; d < D; d++) m = fmaxf(m, fabsf(e[d] + pe[d] + W->nw[d]));
            int ex = 0;
            while (m / ldexpf(RES_BASE, ex) > 4096) ex++;
            while (m > 0 && m / ldexpf(RES_BASE, ex) < 1024 && ex > -24) ex--;
            W->ex[t] = (int8_t)ex;
            for (int d = 0; d < D; d++) W->x[t][d] = q16((e[d] + pe[d] + W->nw[d]) / ldexpf(RES_BASE, ex));
        }
    }
    memcpy(W->board, board, 64);
    for (int l = 0; l < L; l++) block(rd, W, &LY.b[l]);

    // Final norm -> y (scale s_fin)
    rd(LY.norm, W->nw, 4 * D);
    rms_prep(W, W->s_fin);
    // y stored in the 1st half of x: row t (bytes 96t..) only overwrites rows already read
    int8_t(*Y)[D] = (int8_t(*)[D])W->x;
    for (int t = 0; t < 64; t++) { int8_t yt[D]; rms_row(W, W->x[t], yt); memcpy(Y[t], yt, D); }

    // Policy: pq/pk for the 64 squares, quantized per square; logits only for the requested moves
    int8_t(*PQ)[PD] = (int8_t(*)[PD])W->q;
    int8_t(*PK)[PD] = (int8_t(*)[PD])W->k;
    float *qs = (float *)W->v + 64 * VD, *ks = qs + 64;  // after vf (value head)
    for (int part = 0; part < 2; part++) {
        const lin_t *l = part ? &LY.pk : &LY.pq;
        int8_t(*dst)[PD] = part ? PK : PQ;
        float *ds = part ? ks : qs;
        int8_t *hw = (int8_t *)W->x + 64 * D;  // 2nd half of x
        rd(l->w, hw, PD * D);
        rd(l->s, W->fs, 4 * PD);
        rd(l->b, W->fb, 4 * PD);
        for (int t = 0; t < 64; t++) {
            float f[PD], mx = 1e-12f;
            for (int o = 0; o < PD; o++) {
                f[o] = dot8(hw + o * D, Y[t], D) * W->fs[o] * W->s_fin + W->fb[o];
                mx = fmaxf(mx, fabsf(f[o]));
            }
            ds[t] = mx / 127.f;
            for (int o = 0; o < PD; o++) dst[t][o] = q8(f[o] / ds[t]);
        }
    }
    const float ps = 1.f / sqrtf((float)PD);
    for (int m = 0; m < n; m++) {
        int f = idx[m] >> 6, t = idx[m] & 63;
        logits[m] = dot8(PQ[f], PK[t], PD) * qs[f] * ks[t] * ps;
    }

    // Value: v1 per square (gelu) -> v2 (gelu) -> v3
    if (value) {
        float *vf = (float *)W->v;  // 64*VD floats
        rd(LY.v1.w, W->wb.i8, VD * D);
        rd(LY.v1.s, W->fs, 4 * VD);
        rd(LY.v1.b, W->fb, 4 * VD);
        for (int t = 0; t < 64; t++)
            for (int o = 0; o < VD; o++)
                vf[t * VD + o] = gelu(dot8(W->wb.i8 + o * D, Y[t], D) * W->fs[o] * W->s_fin + W->fb[o]);
        float h2[64];
        int8_t *row = W->wb.i8;
        rd(LY.v2.s, W->fs, 256);
        rd(LY.v2.b, W->fb, 256);
        for (int o = 0; o < 64; o++) {
            rd(LY.v2.w + (uint32_t)o * 64 * VD, row, 64 * VD);
            float s = 0;
            for (int i = 0; i < 64 * VD; i++) s += row[i] * vf[i];
            h2[o] = gelu(s * W->fs[o] + W->fb[o]);
        }
        rd(LY.v3.w, row, 64);
        float s3, b3, s = 0;
        rd(LY.v3.s, &s3, 4);
        rd(LY.v3.b, &b3, 4);
        for (int i = 0; i < 64; i++) s += row[i] * h2[i];
        *value = s * s3 + b3;
    }
    return 0;
}
