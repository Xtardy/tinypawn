// 2 x 2 block of the TinyPawn kernel for the ESP8266 (Xtensa LX106, call0 ABI).
// void pawn_dot22_x(const int8_t *a, const int8_t *b, int n, uint32_t r[4])
//   a: 2 rows (a, a+S), b: 2 rows (b, b+S), SHIFTED bytes (v ^ 0x80), n multiple of 4.
//   r = {a0.b0, a0.b1, a1.b0, a1.b1} unsigned (the correction is done in C, see DCOR).
// Registers: a2 a, a3 b, a4 end, a5 r, a6-a9 sums, a10-a13 bytes, a14-a15 products.
#include "pawn_int8.h"
#if defined(ARDUINO_ARCH_ESP8266)

    .macro DOT22 name, s
    .section .iram.text.\name, "ax", @progbits
    .global \name
    .type \name, @function
    .align 4
\name:
    addi    a1, a1, -16
    s32i    a12, a1, 0
    s32i    a13, a1, 4
    s32i    a14, a1, 8
    s32i    a15, a1, 12
    add     a4, a2, a4
    movi    a6, 0
    movi    a7, 0
    movi    a8, 0
    movi    a9, 0
1:
    .irp k, 0, 1, 2, 3
    l8ui    a10, a2, \k
    l8ui    a11, a2, \s + \k
    l8ui    a12, a3, \k
    l8ui    a13, a3, \s + \k
    mul16u  a14, a10, a12
    mul16u  a15, a10, a13
    add     a6, a6, a14
    add     a7, a7, a15
    mul16u  a14, a11, a12
    mul16u  a15, a11, a13
    add     a8, a8, a14
    add     a9, a9, a15
    .endr
    addi    a2, a2, 4
    addi    a3, a3, 4
    bne     a2, a4, 1b
    s32i    a6, a5, 0
    s32i    a7, a5, 4
    s32i    a8, a5, 8
    s32i    a9, a5, 12
    l32i    a12, a1, 0
    l32i    a13, a1, 4
    l32i    a14, a1, 8
    l32i    a15, a1, 12
    addi    a1, a1, 16
    ret
    .size \name, . - \name
    .endm

    DOT22 pawn_dot22_d, PAWN_D
    DOT22 pawn_dot22_h, PAWN_HID

// void pawn_dot12_d(const int8_t *a, const int8_t *b, int n, uint32_t r[2]) : a.b and a.(b+D), shifted.
    .section .iram.text.pawn_dot12_d, "ax", @progbits
    .global pawn_dot12_d
    .type pawn_dot12_d, @function
    .align 4
pawn_dot12_d:
    add     a4, a2, a4
    movi    a6, 0
    movi    a7, 0
1:
    .irp k, 0, 1, 2, 3
    l8ui    a8, a2, \k
    l8ui    a9, a3, \k
    l8ui    a10, a3, PAWN_D + \k
    mul16u  a11, a8, a9
    mul16u  a9, a8, a10
    add     a6, a6, a11
    add     a7, a7, a9
    .endr
    addi    a2, a2, 4
    addi    a3, a3, 4
    bne     a2, a4, 1b
    s32i    a6, a5, 0
    s32i    a7, a5, 4
    ret
    .size pawn_dot12_d, . - pawn_dot12_d

// void pawn_attn4(const uint16_t p[64], const int8_t *v, uint32_t r[4]) :
//   r[c] = sum_j p[j] * v[64c + j], v shifted (v transposed: 4 rows of 64 bytes).
// a2 p, a3 v, a4 r, a5 end, a6-a9 sums, a10 p[j], a11-a14 bytes, a15 product.
    .section .iram.text.pawn_attn4, "ax", @progbits
    .global pawn_attn4
    .type pawn_attn4, @function
    .align 4
pawn_attn4:
    addi    a1, a1, -16
    s32i    a12, a1, 0
    s32i    a13, a1, 4
    s32i    a14, a1, 8
    s32i    a15, a1, 12
    addi    a5, a3, 64
    movi    a6, 0
    movi    a7, 0
    movi    a8, 0
    movi    a9, 0
1:
    .irp k, 0, 1, 2, 3
    l16ui   a10, a2, 2 * \k
    l8ui    a11, a3, \k
    l8ui    a12, a3, 64 + \k
    l8ui    a13, a3, 128 + \k
    l8ui    a14, a3, 192 + \k
    mul16u  a15, a10, a11
    add     a6, a6, a15
    mul16u  a15, a10, a12
    add     a7, a7, a15
    mul16u  a15, a10, a13
    add     a8, a8, a15
    mul16u  a15, a10, a14
    add     a9, a9, a15
    .endr
    addi    a2, a2, 8
    addi    a3, a3, 4
    bne     a3, a5, 1b
    s32i    a6, a4, 0
    s32i    a7, a4, 4
    s32i    a8, a4, 8
    s32i    a9, a4, 12
    l32i    a12, a1, 0
    l32i    a13, a1, 4
    l32i    a14, a1, 8
    l32i    a15, a1, 12
    addi    a1, a1, 16
    ret
    .size pawn_attn4, . - pawn_attn4

#endif
