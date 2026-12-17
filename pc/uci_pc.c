// TinyPawn as a UCI engine on the PC (stdin/stdout), same protocol and move choice as the USB firmware.
// Build: gcc -O2 -Iengine pc/uci_pc.c engine/uci.c engine/pawn_int8.c engine/chess_pos.c -lm -o build/uci_pc
//        (add -DPAWN_D=192 -DPAWN_L=16 -DPAWN_H=6 -DPAWN_HID=384 for goliath.bin)
// Run:   build/uci_pc david.bin     (works in any UCI GUI: Cute Chess, Arena, En Croissant...)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "pawn_int8.h"
#include "uci.h"

static unsigned char *blob;
static long blob_sz;
static void rd(uint32_t off, void *dst, uint32_t n) {
    if (blob && off <= (unsigned long)blob_sz && n <= (unsigned long)blob_sz - off) memcpy(dst, blob + off, n);
    else memset(dst, 0, n);
}
void pawn_yield(void) {}
static void out_line(const char *s) { printf("%s\n", s); fflush(stdout); }
static uint32_t ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint32_t)(t.tv_sec * 1000 + t.tv_nsec / 1000000);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: uci_pc BLOB\n"); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (f) {
        if (!fseek(f, 0, SEEK_END)) {
            long sz = ftell(f);
            if (sz > 0) {
                rewind(f);
                blob = malloc((size_t)sz);
                if (blob && fread(blob, 1, (size_t)sz, f) == (size_t)sz) blob_sz = sz;
                else { free(blob); blob = NULL; }
            }
        }
        fclose(f);
    }
    uci_t u = {0};
    u.name = "TinyPawn (PC)";
    u.weights_where = argv[1];
    u.rd = rd;
    u.ws = pawn_ws_new();
    u.ok = u.ws && blob_sz >= (long)pawn_blob_size() && uci_blob_ok(rd);
    u.out = out_line;
    u.ms = ms;
    uci_init(&u);
    uci_hello(&u);
    static char line[65536];
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\r\n")] = 0;
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (!strncmp(p, "quit", 4) && (!p[4] || p[4] == ' ' || p[4] == '\t')) break;
        uci_command(&u, line);
    }
    return 0;
}
