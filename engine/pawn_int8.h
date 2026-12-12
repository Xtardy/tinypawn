// TinyPawn inference kernel (derived from PAWN) in INT8 (per-channel int8 weights, static-scale int8 activations,
// int16 residual stream). Portable C: PC, ESP8266, ESP32-S3.
// Dimensions are set at compile time (-DPAWN_D=... etc.) to target both models.
#pragma once
#ifndef __ASSEMBLER__
#include <stdint.h>
#endif

#ifndef PAWN_D
#define PAWN_D 96
#endif
#ifndef PAWN_L
#define PAWN_L 8
#endif
#ifndef PAWN_H
#define PAWN_H 4
#endif
#ifndef PAWN_HID          // int(mlp_mult * D)
#define PAWN_HID 192
#endif
#ifndef PAWN_GP
#define PAWN_GP 4
#endif
#ifndef PAWN_GH
#define PAWN_GH 32
#endif
#ifndef PAWN_GT
#define PAWN_GT 16
#endif
#ifndef PAWN_NF           // fixed GAB masks: line of sight orth/diag + X-rays orth/diag
#define PAWN_NF 4
#endif
#ifndef PAWN_PD
#define PAWN_PD 32
#endif
#ifndef PAWN_VD
#define PAWN_VD 8
#endif
#define PAWN_HD (PAWN_D / PAWN_H)
#define PAWN_NPIECE 13
#define PAWN_NCASTLE 16
#define PAWN_NEP 9
#define PAWN_MAGIC 0x31575054u  // "TPW1" (TinyPawn v1: relative 15x15 GAB + line-of-sight masks)

#ifndef __ASSEMBLER__
#ifdef __cplusplus
extern "C" {
#endif

// Reads n bytes at offset off of the weight blob. off and n multiples of 4, dst 4-byte aligned.
typedef void (*pawn_read_fn)(uint32_t off, void *dst, uint32_t n);

uint32_t pawn_blob_size(void);   // expected blob size for the compiled config
uint32_t pawn_ws_size(void);     // total workspace size (RAM)
void *pawn_ws_new(void);         // allocates the workspace (6 chunks, the largest 64*D*2 bytes); NULL on failure
void pawn_ws_free(void *ws);

// board[64] / castle / ep : PAWN encoding (encode_fen, side to move at the bottom).
// idx[n] : legal moves as from*64+to. Output: logits[n], value (logit, before sigmoid).
// Returns 0 if OK, <0 if the blob does not match the config.
int pawn_forward(pawn_read_fn rd, void *ws, const uint8_t board[64], int castle, int ep,
                 const uint16_t *idx, int n, float *logits, float *value);

// Provided by the platform (yield() on ESP8266 for the watchdog, empty on PC).
void pawn_yield(void);

#ifdef __cplusplus
}
#endif
#endif  // __ASSEMBLER__
