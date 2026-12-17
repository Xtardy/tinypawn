// Minimal UCI front end for TinyPawn (see uci.h).
#include "uci.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include "chess_pos.h"

static pos_t g_pos;
static uint16_t g_hist[128];  // hashes (16 bits) of the positions since the last irreversible move
static int g_nh;

static void out(uci_t *u, const char *fmt, ...) {
    char buf[160];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    u->out(buf);
}

static void hist_reset(void) {
    g_nh = 0;
    g_hist[g_nh++] = (uint16_t)pos_hash(&g_pos);
}
static void hist_push(void) {
    if (g_pos.half == 0) g_nh = 0;
    if (g_nh < 128) g_hist[g_nh++] = (uint16_t)pos_hash(&g_pos);
}
static int seen(uint16_t h) {
    for (int i = 0; i < g_nh; i++)
        if (g_hist[i] == h) return 1;
    return 0;
}

static char *next_tok(char **s) {  // splits on blanks, NULL at the end
    while (**s == ' ' || **s == '\t') (*s)++;
    if (!**s) return NULL;
    char *t = *s;
    while (**s && **s != ' ' && **s != '\t') (*s)++;
    if (**s) *(*s)++ = 0;
    return t;
}

int uci_blob_ok(pawn_read_fn rd) {
    uint32_t h[5];
    rd(0, h, sizeof h);
    return h[0] == PAWN_MAGIC && h[1] == PAWN_D && h[2] == PAWN_L && h[3] == PAWN_H && h[4] == PAWN_HID;
}

void uci_init(uci_t *u) {
    (void)u;
    pos_start(&g_pos);
    hist_reset();
}

static void emit_err(uci_t *u) {
    if (u->err) out(u, "info string error: %s", u->err);
    else if (!u->ws) out(u, "info string error: not enough RAM for the workspace (%u bytes)", (unsigned)pawn_ws_size());
    else out(u, "info string error: no TinyPawn weights at %s, flash them first", u->weights_where);
}

void uci_hello(uci_t *u) {
    if (u->ok) out(u, "info string %s ready", u->name);
    else emit_err(u);
}

// "position startpos moves e2e4 ..." or "position fen <fields> moves ...". On an illegal move the position
// stays at the last legal one and an info string says why.
static void cmd_position(uci_t *u, char *s) {
    char *t = next_tok(&s);
    if (t && !strcmp(t, "startpos")) {
        pos_start(&g_pos);
        t = next_tok(&s);
    } else if (t && !strcmp(t, "fen")) {
        char fen[100] = "";
        int nf = 0;
        while ((t = next_tok(&s)) && strcmp(t, "moves")) {
            if (strlen(fen) + strlen(t) + 2 > sizeof fen) break;
            if (nf++) strcat(fen, " ");
            strcat(fen, t);
        }
        if (pos_set_fen(&g_pos, fen)) {
            out(u, "info string error: bad FEN %s", fen);
            pos_start(&g_pos);
            hist_reset();
            return;
        }
    } else {
        out(u, "info string error: position needs startpos or fen");
        return;
    }
    hist_reset();
    if (!t || strcmp(t, "moves")) return;
    while ((t = next_tok(&s))) {
        move_t m;
        if (pos_parse_uci(&g_pos, t, &m)) {
            out(u, "info string error: illegal move %s", t);
            return;
        }
        pos_make(&g_pos, m);
        hist_push();
    }
}

static void cmd_go(uci_t *u) {
    static uint16_t idx[256];
    static move_t mv[256];
    static float lg[256];
    uint8_t board[64];
    int c, e;
    char m[6];
    int n = pos_encode(&g_pos, board, &c, &e, idx, mv);
    if (n <= 0) { out(u, "bestmove 0000"); return; }  // mate or stalemate
    if (!u->ok) {
        emit_err(u);
        out(u, "bestmove 0000");
        return;
    }
    if (n == 1) {
        pos_uci(mv[0], m);
        out(u, "info string forced move");
        out(u, "bestmove %s", m);
        return;
    }
    uint32_t t0 = u->ms();
    float v = 0;
    if (u->think) u->think(1);
    int r = pawn_forward(u->rd, u->ws, board, c, e, idx, n, lg, &v);
    if (u->think) u->think(0);
    uint32_t dt = u->ms() - t0;
    if (r) {
        out(u, "info string error: pawn_forward = %d", r);
        out(u, "bestmove 0000");
        return;
    }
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
    pos_uci(mv[best], m);
    // Value head = logit of the win probability of the side to move; cp on the logistic Elo scale.
    int cp = (int)lroundf(400.f * v / logf(10.f));
    out(u, "info depth 1 score cp %d nodes 1 time %lu pv %s", cp, (unsigned long)dt, m);
    out(u, "info string winprob %d legal %d", (int)lroundf(1000.f * pw), n);  // per mille
    out(u, "bestmove %s", m);
}

void uci_command(uci_t *u, char *s) {
    char *t = next_tok(&s);
    if (!t) return;
    if (!strcmp(t, "uci")) {
        out(u, "id name %s", u->name);
        out(u, "id author Xavier Tardy");
        out(u, "uciok");
    } else if (!strcmp(t, "isready")) {
        if (!u->ok) emit_err(u);
        out(u, "readyok");
    } else if (!strcmp(t, "ucinewgame")) {
        pos_start(&g_pos);
        hist_reset();
    } else if (!strcmp(t, "position")) {
        cmd_position(u, s);
    } else if (!strcmp(t, "go")) {
        cmd_go(u);
    } else if (!strcmp(t, "d")) {
        char fen[100];
        pos_get_fen(&g_pos, fen);
        out(u, "info string fen %s", fen);
    } else if (strcmp(t, "stop") && strcmp(t, "quit") && strcmp(t, "setoption") && strcmp(t, "debug") &&
               strcmp(t, "ponderhit")) {
        out(u, "info string unknown command %s", t);
    }
}
