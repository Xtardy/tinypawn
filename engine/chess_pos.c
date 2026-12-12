#include "chess_pos.h"
#include <string.h>

#define COLOR(pc) ((pc) >> 3)
#define TYPE(pc) ((pc) & 7)
#define RK(s) ((s) >> 3)
#define FL(s) ((s) & 7)

static const int8_t KN_D[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
static const int8_t KG_D[8][2] = {{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}};
static const int8_t RO_D[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
static const int8_t BI_D[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

static inline int at(int r, int f) { return (unsigned)r < 8 && (unsigned)f < 8 ? r * 8 + f : -1; }

void pos_start(pos_t *p) { pos_set_fen(p, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"); }

int pos_set_fen(pos_t *p, const char *s) {
    memset(p, 0, sizeof *p);
    p->ep = -1;
    p->full = 1;
    int r = 7, f = 0;
    for (; *s && *s != ' '; s++) {
        char c = *s;
        if (c == '/') { r--; f = 0; continue; }
        if (c >= '1' && c <= '8') { f += c - '0'; continue; }
        const char *t = "pnbrqk", *u = "PNBRQK";
        int ty = 0, col = 0;
        for (int i = 0; i < 6; i++) {
            if (c == t[i]) { ty = i + 1; col = 1; }
            if (c == u[i]) { ty = i + 1; col = 0; }
        }
        if (!ty || r < 0 || f > 7) return -1;
        p->sq[r * 8 + f++] = (uint8_t)(ty | (col ? PC_BLACK : 0));
    }
    if (*s++ != ' ') return -1;
    p->stm = *s == 'b';
    s++;
    if (*s++ != ' ') return -1;
    for (; *s && *s != ' '; s++) {
        if (*s == 'K') p->castle |= 1;
        if (*s == 'Q') p->castle |= 2;
        if (*s == 'k') p->castle |= 4;
        if (*s == 'q') p->castle |= 8;
    }
    if (*s == ' ') s++;
    if (*s >= 'a' && *s <= 'h' && s[1] >= '1' && s[1] <= '8') { p->ep = (int8_t)((s[1] - '1') * 8 + (s[0] - 'a')); s += 2; }
    else if (*s == '-') s++;
    int h = 0, n = 0;
    if (*s == ' ') { s++; while (*s >= '0' && *s <= '9') h = h * 10 + *s++ - '0'; }
    if (*s == ' ') { s++; while (*s >= '0' && *s <= '9') n = n * 10 + *s++ - '0'; }
    p->half = (uint8_t)(h > 255 ? 255 : h);
    if (n) p->full = (uint16_t)n;
    // "clean" castling rights: king and rook on their squares
    if (p->sq[4] != KING) p->castle &= ~3;
    if (p->sq[7] != ROOK) p->castle &= ~1;
    if (p->sq[0] != ROOK) p->castle &= ~2;
    if (p->sq[60] != (KING | PC_BLACK)) p->castle &= ~12;
    if (p->sq[63] != (ROOK | PC_BLACK)) p->castle &= ~4;
    if (p->sq[56] != (ROOK | PC_BLACK)) p->castle &= ~8;
    return 0;
}

// Square s attacked by side col?
static int attacked(const pos_t *p, int s, int col) {
    const int r = RK(s), f = FL(s), cb = col ? PC_BLACK : 0;
    const int pr = col ? r + 1 : r - 1;  // a pawn of col attacks s from rank pr
    for (int df = -1; df <= 1; df += 2) {
        int t = at(pr, f + df);
        if (t >= 0 && p->sq[t] == (PAWN | cb)) return 1;
    }
    for (int i = 0; i < 8; i++) {
        int t = at(r + KN_D[i][0], f + KN_D[i][1]);
        if (t >= 0 && p->sq[t] == (KNIGHT | cb)) return 1;
        t = at(r + KG_D[i][0], f + KG_D[i][1]);
        if (t >= 0 && p->sq[t] == (KING | cb)) return 1;
    }
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 2; k++) {
            const int8_t *d = k ? BI_D[i] : RO_D[i];
            int rr = r + d[0], ff = f + d[1], t;
            while ((t = at(rr, ff)) >= 0) {
                int pc = p->sq[t];
                if (pc) {
                    if (COLOR(pc) == col && (TYPE(pc) == QUEEN || TYPE(pc) == (k ? BISHOP : ROOK))) return 1;
                    break;
                }
                rr += d[0]; ff += d[1];
            }
        }
    return 0;
}

static int king_sq(const pos_t *p, int col) {
    for (int s = 0; s < 64; s++)
        if (p->sq[s] == (KING | (col ? PC_BLACK : 0))) return s;
    return -1;
}

int pos_in_check(const pos_t *p) {
    int k = king_sq(p, p->stm);
    return k >= 0 && attacked(p, k, !p->stm);
}

void pos_make(pos_t *p, move_t m) {
    const int fr = MV_FROM(m), to = MV_TO(m), pr = MV_PROMO(m);
    const int pc = p->sq[fr], cb = p->stm ? PC_BLACK : 0;
    const int cap = p->sq[to] != 0;
    int ep = -1;
    if (TYPE(pc) == PAWN) {
        if (to == p->ep && !cap) p->sq[to + (p->stm ? 8 : -8)] = 0;  // en passant capture
        if (to - fr == 16 || fr - to == 16) ep = (fr + to) / 2;
    }
    p->sq[to] = (uint8_t)(pr ? (pr | cb) : pc);
    p->sq[fr] = 0;
    if (TYPE(pc) == KING && (to - fr == 2 || fr - to == 2)) {  // castling: move the rook
        int rf = to > fr ? fr + 3 : fr - 4, rt = to > fr ? fr + 1 : fr - 1;
        p->sq[rt] = p->sq[rf];
        p->sq[rf] = 0;
    }
    static const uint8_t keep[64] = {
        [0] = 0xF ^ 2, [4] = 0xF ^ 3, [7] = 0xF ^ 1, [56] = 0xF ^ 8, [60] = 0xF ^ 12, [63] = 0xF ^ 4};
    if (keep[fr]) p->castle &= keep[fr];
    if (keep[to]) p->castle &= keep[to];
    p->half = (TYPE(pc) == PAWN || cap) ? 0 : (uint8_t)(p->half < 255 ? p->half + 1 : 255);
    if (p->stm) p->full++;
    p->ep = (int8_t)ep;
    p->stm ^= 1;
}

// Pseudo-legal moves
static int gen_pseudo(const pos_t *p, move_t *o) {
    int n = 0;
    const int me = p->stm, cb = me ? PC_BLACK : 0;
    const int up = me ? -1 : 1, start = me ? 6 : 1, last = me ? 0 : 7;
    for (int s = 0; s < 64; s++) {
        const int pc = p->sq[s];
        if (!pc || COLOR(pc) != me) continue;
        const int r = RK(s), f = FL(s), ty = TYPE(pc);
        if (ty == PAWN) {
            int t = at(r + up, f);
            if (t >= 0 && !p->sq[t]) {
                if (RK(t) == last) for (int q = QUEEN; q >= KNIGHT; q--) o[n++] = (move_t)(s | t << 6 | q << 12);
                else {
                    o[n++] = (move_t)(s | t << 6);
                    int t2 = at(r + 2 * up, f);
                    if (r == start && !p->sq[t2]) o[n++] = (move_t)(s | t2 << 6);
                }
            }
            for (int df = -1; df <= 1; df += 2) {
                t = at(r + up, f + df);
                if (t < 0) continue;
                if ((p->sq[t] && COLOR(p->sq[t]) != me) || t == p->ep) {
                    if (RK(t) == last) for (int q = QUEEN; q >= KNIGHT; q--) o[n++] = (move_t)(s | t << 6 | q << 12);
                    else o[n++] = (move_t)(s | t << 6);
                }
            }
        } else if (ty == KNIGHT || ty == KING) {
            const int8_t(*d)[2] = ty == KNIGHT ? KN_D : KG_D;
            for (int i = 0; i < 8; i++) {
                int t = at(r + d[i][0], f + d[i][1]);
                if (t >= 0 && (!p->sq[t] || COLOR(p->sq[t]) != me)) o[n++] = (move_t)(s | t << 6);
            }
        } else {
            for (int k = 0; k < 2; k++) {
                if ((k == 0 && ty == BISHOP) || (k == 1 && ty == ROOK)) continue;
                for (int i = 0; i < 4; i++) {
                    const int8_t *d = k ? BI_D[i] : RO_D[i];
                    int rr = r + d[0], ff = f + d[1], t;
                    while ((t = at(rr, ff)) >= 0) {
                        if (p->sq[t]) {
                            if (COLOR(p->sq[t]) != me) o[n++] = (move_t)(s | t << 6);
                            break;
                        }
                        o[n++] = (move_t)(s | t << 6);
                        rr += d[0]; ff += d[1];
                    }
                }
            }
        }
    }
    // Castling (empty squares, king not in check, crossed squares not attacked)
    const int ks = me ? 60 : 4;
    if (p->sq[ks] == (KING | cb) && !attacked(p, ks, !me)) {
        if ((p->castle & (me ? 4 : 1)) && !p->sq[ks + 1] && !p->sq[ks + 2] && !attacked(p, ks + 1, !me))
            o[n++] = (move_t)(ks | (ks + 2) << 6);
        if ((p->castle & (me ? 8 : 2)) && !p->sq[ks - 1] && !p->sq[ks - 2] && !p->sq[ks - 3] &&
            !attacked(p, ks - 1, !me))
            o[n++] = (move_t)(ks | (ks - 2) << 6);
    }
    return n;
}

int pos_legal(const pos_t *p, move_t *out) {
    move_t ps[256];
    int n = gen_pseudo(p, ps), k = 0;
    for (int i = 0; i < n; i++) {
        pos_t q = *p;
        pos_make(&q, ps[i]);
        int kq = king_sq(&q, p->stm);
        if (kq >= 0 && !attacked(&q, kq, q.stm)) out[k++] = ps[i];
    }
    return k;
}

static int ep_legal(const pos_t *p) {  // does a legal en passant capture exist?
    if (p->ep < 0) return 0;
    move_t mv[256];
    int n = pos_legal(p, mv);
    for (int i = 0; i < n; i++)
        if (MV_TO(mv[i]) == p->ep && TYPE(p->sq[MV_FROM(mv[i])]) == PAWN) return 1;
    return 0;
}

static int put_uint(char *s, unsigned v) {
    char t[6];
    int n = 0, k = 0;
    do { t[n++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (n) s[k++] = t[--n];
    return k;
}

int pos_get_fen(const pos_t *p, char *o) {
    char *s = o;
    for (int r = 7; r >= 0; r--) {
        int e = 0;
        for (int f = 0; f < 8; f++) {
            int pc = p->sq[r * 8 + f];
            if (!pc) { e++; continue; }
            if (e) { *s++ = (char)('0' + e); e = 0; }
            *s++ = (COLOR(pc) ? "?pnbrqk" : "?PNBRQK")[TYPE(pc)];
        }
        if (e) *s++ = (char)('0' + e);
        if (r) *s++ = '/';
    }
    *s++ = ' '; *s++ = p->stm ? 'b' : 'w'; *s++ = ' ';
    if (!p->castle) *s++ = '-';
    if (p->castle & 1) *s++ = 'K';
    if (p->castle & 2) *s++ = 'Q';
    if (p->castle & 4) *s++ = 'k';
    if (p->castle & 8) *s++ = 'q';
    *s++ = ' ';
    if (ep_legal(p)) { *s++ = (char)('a' + FL(p->ep)); *s++ = (char)('1' + RK(p->ep)); }
    else *s++ = '-';
    *s++ = ' ';
    s += put_uint(s, p->half);
    *s++ = ' ';
    s += put_uint(s, p->full);
    *s = 0;
    return (int)(s - o);
}

void pos_uci(move_t m, char o[6]) {
    int fr = MV_FROM(m), to = MV_TO(m), pr = MV_PROMO(m);
    o[0] = (char)('a' + FL(fr)); o[1] = (char)('1' + RK(fr));
    o[2] = (char)('a' + FL(to)); o[3] = (char)('1' + RK(to));
    o[4] = pr ? " pnbrq"[pr] : 0;
    o[5] = 0;
}

int pos_parse_uci(const pos_t *p, const char *u, move_t *m) {
    move_t mv[256];
    int n = pos_legal(p, mv);
    for (int i = 0; i < n; i++) {
        char b[6];
        pos_uci(mv[i], b);
        if (!strncmp(b, u, 4) && (b[4] ? u[4] == b[4] : (u[4] == 0 || u[4] == ' ' || u[4] == '"'))) {
            *m = mv[i];
            return 0;
        }
    }
    return -1;
}

uint32_t pos_hash(const pos_t *p) {  // FNV-1a
    uint32_t h = 2166136261u;
    for (int s = 0; s < 64; s++) h = (h ^ p->sq[s]) * 16777619u;
    h = (h ^ p->stm) * 16777619u;
    h = (h ^ p->castle) * 16777619u;
    h = (h ^ (uint32_t)(ep_legal(p) ? p->ep : 255)) * 16777619u;
    return h;
}

int pos_encode(const pos_t *p, uint8_t board[64], int *castle, int *ep, uint16_t *idx, move_t *out) {
    const int fl = p->stm ? 56 : 0;
    for (int s = 0; s < 64; s++) {
        int pc = p->sq[s];
        board[s ^ fl] = pc ? (uint8_t)(TYPE(pc) + (COLOR(pc) == p->stm ? 0 : 6)) : 0;
    }
    int c = p->castle;
    *castle = p->stm ? ((c >> 2) & 3) | ((c & 3) << 2) : c;
    *ep = ep_legal(p) ? FL(p->ep) + 1 : 0;
    move_t mv[256];
    int n = pos_legal(p, mv), k = 0;
    for (int i = 0; i < n; i++) {
        if (MV_PROMO(mv[i]) && MV_PROMO(mv[i]) != QUEEN) continue;
        idx[k] = (uint16_t)((MV_FROM(mv[i]) ^ fl) * 64 + (MV_TO(mv[i]) ^ fl));
        out[k++] = mv[i];
    }
    return k;
}
