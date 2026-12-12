// Minimal chess position for the bot: FEN, UCI moves, legal move generation, TinyPawn encoding.
// Standard chess only (no Chess960). No allocation, ~80 bytes per position.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { EMPTY = 0, PAWN = 1, KNIGHT, BISHOP, ROOK, QUEEN, KING };
#define PC_BLACK 8  // black piece = type | 8

typedef struct {
    uint8_t sq[64];   // a1 = 0 ; type 1..6, | 8 if black
    uint8_t stm;      // 0 white, 1 black
    uint8_t castle;   // 1 K, 2 Q, 4 k, 8 q
    int8_t ep;        // en passant square (target) or -1
    uint8_t half;     // 50-move rule counter
    uint16_t full;    // move number
} pos_t;

// Move: from | to << 6 | promo << 12 (promo = 0 or KNIGHT..QUEEN)
typedef uint16_t move_t;
#define MV_FROM(m) ((m) & 63)
#define MV_TO(m) (((m) >> 6) & 63)
#define MV_PROMO(m) ((m) >> 12)

void pos_start(pos_t *p);
int pos_set_fen(pos_t *p, const char *fen);          // 0 if OK
int pos_get_fen(const pos_t *p, char *out);           // ep only if a legal capture exists (like python-chess)
int pos_legal(const pos_t *p, move_t *out);           // all legal moves (<= 256), returns the count
int pos_in_check(const pos_t *p);
void pos_make(pos_t *p, move_t m);                    // move assumed legal
int pos_parse_uci(const pos_t *p, const char *uci, move_t *m);  // 0 if legal move
void pos_uci(move_t m, char out[6]);
uint32_t pos_hash(const pos_t *p);                    // pieces + side to move + castling + legal ep

// Encodage TinyPawn (board.py encode_fen) : seen from the side to move, idx = from*64+to (flipped if black),
// queen promotions only. Returns the number of moves, mv[] = corresponding moves.
int pos_encode(const pos_t *p, uint8_t board[64], int *castle, int *ep, uint16_t *idx, move_t *mv);

#ifdef __cplusplus
}
#endif
