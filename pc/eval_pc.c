// Evaluates the INT8 kernel on a batch of positions: input positions.bin, output logits.bin.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pawn_int8.h"
static unsigned char *blob;
static void rd(uint32_t off, void *dst, uint32_t n) { memcpy(dst, blob + off, n); }
void pawn_yield(void) {}
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: eval_pc blob positions.bin out.bin\n"); return 2; }
    FILE *f = fopen(argv[1], "rb"); fseek(f, 0, SEEK_END); long sz = ftell(f); rewind(f);
    blob = malloc(sz); if (fread(blob, 1, sz, f) != (size_t)sz) return 1; fclose(f);
    FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb");
    void *ws = pawn_ws_new();
    uint8_t hdr[68]; uint16_t idx[256]; float lg[256], v;
    while (fread(hdr, 1, 68, in) == 68) {
        uint16_t n; memcpy(&n, hdr + 66, 2);
        if (fread(idx, 2, n, in) != n) return 1;
        if (pawn_forward(rd, ws, hdr, hdr[64], hdr[65], idx, n, lg, &v)) { fprintf(stderr, "invalid blob\n"); return 1; }
        fwrite(lg, 4, n, out); fwrite(&v, 4, 1, out);
    }
    fclose(out);
#ifdef PAWN_SATCOUNT
    extern long pawn_sat8, pawn_sat16;
    fprintf(stderr, "int8 saturations %ld, int16 %ld\n", pawn_sat8, pawn_sat16);
#endif
    return 0;
}
