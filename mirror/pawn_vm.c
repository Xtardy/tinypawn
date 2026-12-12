// VM replica engine: same INT8 kernel and same move choice as bot8266/src/main.cpp (think/replay/seen).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "pawn_int8.h"
#include "chess_pos.h"

void pawn_yield(void) {}
static uint8_t *blob;
static void *ws;
static void rd(uint32_t off, void *dst, uint32_t n) { memcpy(dst, blob + off, n); }

static pos_t g_init, g_pos;
static uint16_t g_hist[128];
static int g_nh;

// 0 if OK
int vm_init(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t sz = pawn_blob_size();
    blob = aligned_alloc(4, (sz + 3) & ~3u);
    size_t got = fread(blob, 1, sz, f);
    fclose(f);
    if (got != sz) return -2;
    ws = pawn_ws_new();
    return ws ? 0 : -3;
}

static int replay(const char *fen, const char *moves) {
    if (fen && *fen && strcmp(fen, "startpos")) { if (pos_set_fen(&g_init, fen)) return -1; }
    else pos_start(&g_init);
    g_pos = g_init;
    g_nh = 0;
    g_hist[g_nh++] = (uint16_t)pos_hash(&g_pos);
    const char *p = moves;
    while (p && *p) {
        while (*p == ' ') p++;
        if (!*p) break;
        char u[6] = {0};
        int i = 0;
        while (*p && *p != ' ' && i < 5) u[i++] = *p++;
        move_t m;
        if (pos_parse_uci(&g_pos, u, &m)) return -1;
        pos_make(&g_pos, m);
        if (g_pos.half == 0) g_nh = 0;
        if (g_nh < 128) g_hist[g_nh++] = (uint16_t)pos_hash(&g_pos);
    }
    return 0;
}

static int seen(uint16_t h) {
    for (int i = 0; i < g_nh; i++)
        if (g_hist[i] == h) return 1;
    return 0;
}

// Move to play after fen + moves. Returns the number of legal moves (1 = forced move, no network),
// 0 if none, -1 if illegal move / unreadable FEN, -2 if the blob is rejected. stm: side to move (0 white).
int vm_think(const char *fen, const char *moves, char uci[6], float *value, int *stm) {
    if (replay(fen, moves)) return -1;
    *stm = g_pos.stm;
    uint8_t board[64];
    uint16_t idx[256];
    move_t mv[256];
    float lg[256];
    int c, e, n = pos_encode(&g_pos, board, &c, &e, idx, mv);
    if (n <= 0) return 0;
    *value = 0;
    if (n == 1) { pos_uci(mv[0], uci); return 1; }
    float v = 0;
    if (pawn_forward(rd, ws, board, c, e, idx, n, lg, &v)) return -2;
    *value = v;
    const float pw = 1.f / (1.f + expf(-v));
    int best = -1;
    for (int pass = 0; pass < 2 && best < 0; pass++)
        for (int i = 0; i < n; i++) {
            if (best >= 0 && lg[i] <= lg[best]) continue;
            if (pass == 0 && pw > 0.6f) {
                pos_t q = g_pos;
                pos_make(&q, mv[i]);
                if (seen((uint16_t)pos_hash(&q))) continue;
            }
            best = i;
        }
    pos_uci(mv[best], uci);
    return n;
}
