// Minimal UCI front end for TinyPawn, shared by the USB firmware (firmware/usb) and the PC engine (pc/uci_pc.c).
// Commands: uci, isready, ucinewgame, position [startpos | fen F] [moves ...], go [ignored], d.
// The move is chosen like the Lichess bots: policy argmax, and when the estimated win is above 60 %
// a move that repeats a position of the game is avoided.
#pragma once
#include <stdint.h>
#include "pawn_int8.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char *name;          // "id name" answer
    const char *weights_where; // where the weights are expected, for the error message
    const char *err;           // optional platform error (e.g. missing PSRAM), overrides weights_where
    pawn_read_fn rd;
    void *ws;                  // workspace from pawn_ws_new()
    int ok;                    // weights present and matching the compiled model (see uci_blob_ok)
    void (*out)(const char *line);  // writes one line (without the newline)
    uint32_t (*ms)(void);           // milliseconds clock
    void (*think)(int on);          // optional: LED on during inference
} uci_t;

int uci_blob_ok(pawn_read_fn rd);  // 1 if the blob header matches the compiled config
void uci_init(uci_t *u);           // start position
void uci_hello(uci_t *u);          // one line at boot: ready, or the missing-weights error
void uci_command(uci_t *u, char *line);  // modifies line

#ifdef __cplusplus
}
#endif
