// 2 x 2 block of the TinyPawn kernel for the ESP32-S3 (Xtensa LX7 + PIE extension, windowed ABI).
// void pawn_dot22_x(const int8_t *a, const int8_t *b, int n, uint32_t r[4])
//   a: 2 rows (a, a+S), b: 2 rows (b, b+S), SHIFTED bytes (v ^ 0x80), n multiple of 16,
//   addresses aligned on 16. r = {a0.b0, a0.b1, a1.b0, a1.b1} unsigned (DCOR correction done in C),
//   exactly like the C / LX106 version: bit-identical result.
//   ee.vmulas.u8.accx : 16 u8 x u8 products accumulated into ACCX (40 bits) per instruction.
#include "pawn_int8.h"
#if defined(PAWN_S3_SIMD)

// DOT1 pa, pb, dst : ACCX = pa . pb over n bytes (a4 = n/16), result (low 32 bits) in dst.
    .macro DOT1 pa, pb, dst
    mov     a8, \pa
    mov     a9, \pb
    ee.zero.accx
    loopnez a4, 1f
    ee.vld.128.ip   q0, a8, 16
    ee.vld.128.ip   q1, a9, 16
    ee.vmulas.u8.accx q0, q1
1:
    rur.accx_0 \dst
    .endm

    .macro DOT22 name, s
    .section .iram1.text.\name, "ax", @progbits
    .global \name
    .type \name, @function
    .align 4
\name:
    entry   a1, 32
    srli    a4, a4, 4           // n / 16
    addi    a6, a2, \s          // a + S
    movi    a7, \s
    add     a7, a3, a7          // b + S (S may exceed the addi immediate)
    DOT1    a2, a3, a10
    DOT1    a2, a7, a11
    DOT1    a6, a3, a12
    DOT1    a6, a7, a13
    s32i    a10, a5, 0
    s32i    a11, a5, 4
    s32i    a12, a5, 8
    s32i    a13, a5, 12
    retw
    .size \name, . - \name
    .endm

    DOT22 pawn_dot22_d, PAWN_D
    DOT22 pawn_dot22_h, PAWN_HID

#endif
