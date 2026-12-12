// Generator test: for each line "FEN|move1 move2 ...", plays the moves and writes after each
// position: FEN, sorted legal moves, encoding (board, castle, ep, idx). Compared against python-chess.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "chess_pos.h"
static int cmp(const void *a, const void *b) { return strcmp((const char *)a, (const char *)b); }
static void dump(const pos_t *p) {
    char fen[100], u[256][6];
    move_t mv[256], em[256];
    uint16_t idx[256];
    uint8_t b[64];
    int c, e;
    pos_get_fen(p, fen);
    int n = pos_legal(p, mv);
    for (int i = 0; i < n; i++) pos_uci(mv[i], u[i]);
    qsort(u, n, 6, cmp);
    printf("%s|", fen);
    for (int i = 0; i < n; i++) printf("%s%s", i ? " " : "", u[i]);
    int k = pos_encode(p, b, &c, &e, idx, em);
    printf("|");
    for (int i = 0; i < 64; i++) printf("%d%s", b[i], i < 63 ? "," : "");
    printf("|%d|%d|", c, e);
    int ix[256];
    for (int i = 0; i < k; i++) ix[i] = idx[i];
    for (int i = 0; i < k; i++) for (int j = i + 1; j < k; j++) if (ix[j] < ix[i]) { int t = ix[i]; ix[i] = ix[j]; ix[j] = t; }
    for (int i = 0; i < k; i++) printf("%s%d", i ? " " : "", ix[i]);
    printf("|%d\n", pos_in_check(p));
}
int main(void) {
    static char line[20000];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\n")] = 0;
        char *bar = strchr(line, '|');
        if (!bar) continue;
        *bar = 0;
        pos_t p;
        if (pos_set_fen(&p, line)) { printf("ERROR FEN\n"); continue; }
        dump(&p);
        for (char *t = strtok(bar + 1, " "); t; t = strtok(NULL, " ")) {
            move_t m;
            if (pos_parse_uci(&p, t, &m)) { printf("ERROR MOVE %s\n", t); break; }
            pos_make(&p, m);
            dump(&p);
        }
    }
    return 0;
}
