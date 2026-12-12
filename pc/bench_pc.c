// PC benchmark: loads the blob, runs one pass on the initial position, times it.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "pawn_int8.h"

static unsigned char *blob;
static void rd(uint32_t off, void *dst, uint32_t n) { memcpy(dst, blob + off, n); }
void pawn_yield(void) {}

int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("blob"); return 1; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f);
    blob = malloc(sz); fread(blob, 1, sz, f); fclose(f);
    printf("blob %ld bytes, expected %u, workspace %u bytes\n", sz, pawn_blob_size(), pawn_ws_size());
    // Initial position, PAWN encoding (side to move = 1..6, opponent = 7..12)
    const char *back = "RNBQKBNR"; const char *P = "PNBRQK";
    uint8_t b[64] = {0};
    for (int i = 0; i < 8; i++) {
        int p = strchr(P, back[i]) - P + 1;
        b[i] = p; b[8 + i] = 1; b[48 + i] = 7; b[56 + i] = p + 6;
    }
    uint16_t idx[20]; int n = 0;
    for (int i = 0; i < 8; i++) { idx[n++] = (8 + i) * 64 + 16 + i; idx[n++] = (8 + i) * 64 + 24 + i; }
    idx[n++] = 1 * 64 + 16; idx[n++] = 1 * 64 + 18; idx[n++] = 6 * 64 + 21; idx[n++] = 6 * 64 + 23;
    void *ws = pawn_ws_new();
    float lg[20], v;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int r = pawn_forward(rd, ws, b, 15, 0, idx, n, lg, &v);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("return %d, %.2f ms, value %.4f\n", r, (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6, v);
    for (int i = 0; i < n; i++) printf("%.3f ", lg[i]);
    printf("\n");
    return r;
}
