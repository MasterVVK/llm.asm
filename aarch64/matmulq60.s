// ============================================================================
// matmulq60.s — "Q6_0" and "Q5_0" rows on the 4-row layout: Q8_0 rows (blocks of
// 32, one fp16 scale) whose int8 codes all lie in [-32, 31] or in [-16, 15],
// kept as 6 or 5 bits, AArch64
//
// The file has them as Q8_0 rows; only the repacked copy is 6-bit: 208 bytes
// per 4 rows and 64 weights instead of 272, a stream 24% shorter for the same
// values. Every output is that of the Q8_0 kernels on the same rows, bit for
// bit (the same int32 sums and float steps).
//
// repack_q6_0_4x4, per group of 4 rows and per pair of blocks (64 weights):
//   [16 B: fp16 scales of rows 0..3 of the first block, then of the second]
//   [4 quads x 48 B: k-groups 4q .. 4q + 3 (4 weights each) of rows 0..3]
// The four code vectors c0..c3 of a quad (each rows 0..3 x 4 codes, as a
// k-group of repack_q8_0_4x4) are three vectors: c0, c1, c2 in bits 2-7 of p0,
// p1, p2, and c3's bits 4-5, 2-3, 0-1 in their bits 0-1. A group is K / 64
// pairs, 13 K / 4 bytes, the groups one after the other.
//
// repack_q5_0_4x4, 176 bytes per 4 rows and 64 weights (11 K / 4 a group):
//   [16 B: the 8 scales, as above] [2 blocks x 80 B]
// The eight code vectors c0..c7 of a block (32 weights) are five vectors:
// c0..c4 in bits 3-7 of p0..p4; in their bits 0-2 c5's bits 2-4 (p0) and 0-1
// (p1, bits 0-1), c6's 2-4 (p2) and 0-1 (p3, bits 0-1), c7's 2-4 (p4), 1 (p1,
// bit 2) and 0 (p3, bit 2).
//
// The A76 shifts vectors on one of its two pipes (V1) and converts int32 to
// float on the other alone, 4 lanes in 2 cycles (Arm's guide for the Neoverse
// N1, the same core), while AND, ADD, FSUB and SDOT run on both. So the codes
// sit at the top of the bytes: an AND leaves 4 c (6 bits) or 8 c (5 bits),
// signed, and only the codes in the low bits take shifts (3 for 64 codes, 5
// for 128). And no SCVTF: the int32 sums start at MAGIC, the bits of the float
// 1.5 x 2^23, so with a sum n added (|n| < 2^22: at most 32 x 128 x 127) they
// are the bits of the float 1.5 x 2^23 + n, and an FSUB leaves n, exactly. The
// accumulators are 4 (6 bits) or 8 times those of the Q8_0 kernels, every
// rounding with them, until a last FMUL by the power of two.
// ============================================================================
        .include "constants.s"
        .equ MAGIC,             0x4B400000      // 1.5 x 2^23

        .text
        .global repack_q6_0_4x4, fits_q6_0, repack_q5_0_4x4, fits_q5_0
        .global matmul_q5_0_4x4_a55, matmul_q5_0_4x4_pf1, matmul_q5_0_4x4_pf2
        .global matmul_q5_0_4x4_pf3, matmul_q5_0_4x4_pf
        .global matmul_q5_0_4x4b_a55, matmul_q5_0_4x4b_pf1, matmul_q5_0_4x4b_pf2
        .global matmul_q5_0_4x4b_pf3, matmul_q5_0_4x4b_pf
        .global matmul_q6_0_4x4_a55, matmul_q6_0_4x4_pf1, matmul_q6_0_4x4_pf2
        .global matmul_q6_0_4x4_pf3, matmul_q6_0_4x4_pf
        .global matmul_q6_0_4x4b_a55, matmul_q6_0_4x4b_pf1, matmul_q6_0_4x4b_pf2
        .global matmul_q6_0_4x4b_pf3, matmul_q6_0_4x4b_pf
        .global matmul_q8_0_4x4n_pf1, matmul_q8_0_4x4n_pf2, matmul_q8_0_4x4n_pf3
        .global matmul_q8_0_4x4n_pf

// void repack_q6_0_4x4(const void *src x0, void *dst x1, uint64 M x2, uint64 K x3)
// src: Q8_0 rows with codes in [-32, 31]; M % 4 == 0, K % 64 == 0. In place
// (src == dst) is not supported.
repack_q6_0_4x4:
        add     x5, x3, x3, lsr #4      // row_stride of the Q8_0 rows
        lsr     x6, x3, #4              // quads per row
        lsr     x2, x2, #2              // groups
1:      cbz     x2, 4f
        add     x7, x0, x5              // row 1
        add     x9, x7, x5              // row 2
        add     x10, x9, x5             // row 3
        mov     x13, #0                 // quad
        add     x14, x3, #0             // the scales' offset in a row
2:      cmp     x13, x6
        b.hs    3f
        tst     x13, #3                 // a pair's first quad: the 8 scales
        b.ne    21f
        ldr     s0, [x0, x14]           // rows 0..3 x blocks b, b + 1
        ldr     s1, [x7, x14]
        ldr     s2, [x9, x14]
        ldr     s3, [x10, x14]
        zip1    v0.4h, v0.4h, v1.4h     // b: r0 r1, b + 1: r0 r1
        zip1    v2.4h, v2.4h, v3.4h
        zip1    v4.2s, v0.2s, v2.2s     // block b, rows 0..3
        zip2    v5.2s, v0.2s, v2.2s
        stp     d4, d5, [x1], #16
        add     x14, x14, #4
21:     lsl     x15, x13, #4
        ldr     q0, [x0, x15]           // 16 weights of rows 0..3
        ldr     q1, [x7, x15]
        ldr     q2, [x9, x15]
        ldr     q3, [x10, x15]
        trn1    v16.4s, v0.4s, v1.4s
        trn2    v17.4s, v0.4s, v1.4s
        trn1    v18.4s, v2.4s, v3.4s
        trn2    v19.4s, v2.4s, v3.4s
        trn1    v20.2d, v16.2d, v18.2d  // c0 .. c3
        trn1    v21.2d, v17.2d, v19.2d
        trn2    v22.2d, v16.2d, v18.2d
        trn2    v23.2d, v17.2d, v19.2d
        shl     v20.16b, v20.16b, #2
        shl     v21.16b, v21.16b, #2
        shl     v22.16b, v22.16b, #2
        shl     v24.16b, v23.16b, #2    // c3's bits 4-5 on top
        shl     v25.16b, v23.16b, #4    // 2-3
        shl     v26.16b, v23.16b, #6    // 0-1
        sri     v20.16b, v24.16b, #6    // into bits 0-1 of the others
        sri     v21.16b, v25.16b, #6
        sri     v22.16b, v26.16b, #6
        stp     q20, q21, [x1], #32
        str     q22, [x1], #16
        add     x13, x13, #1
        b       2b
3:      add     x0, x0, x5, lsl #2
        sub     x2, x2, #1
        b       1b
4:      ret

// void repack_q5_0_4x4(const void *src x0, void *dst x1, uint64 M x2, uint64 K x3)
// The same for codes in [-16, 15], in 5 bits.
repack_q5_0_4x4:
        add     x5, x3, x3, lsr #4      // row_stride of the Q8_0 rows
        lsr     x6, x3, #5              // blocks per row
        lsr     x2, x2, #2              // groups
1:      cbz     x2, 4f
        add     x7, x0, x5              // rows 1 .. 3
        add     x9, x7, x5
        add     x10, x9, x5
        mov     x13, #0                 // block
        add     x14, x3, #0             // the scales' offset in a row
2:      cmp     x13, x6
        b.hs    3f
        tbnz    x13, #0, 21f            // a pair's first block: the 8 scales
        ldr     s0, [x0, x14]
        ldr     s1, [x7, x14]
        ldr     s2, [x9, x14]
        ldr     s3, [x10, x14]
        zip1    v0.4h, v0.4h, v1.4h
        zip1    v2.4h, v2.4h, v3.4h
        zip1    v4.2s, v0.2s, v2.2s
        zip2    v5.2s, v0.2s, v2.2s
        stp     d4, d5, [x1], #16
        add     x14, x14, #4
21:     lsl     x15, x13, #5
        .irp    o, 0, 16
        add     x16, x15, #\o
        ldr     q0, [x0, x16]           // 16 weights of rows 0..3
        ldr     q1, [x7, x16]
        ldr     q2, [x9, x16]
        ldr     q3, [x10, x16]
        trn1    v4.4s, v0.4s, v1.4s
        trn2    v5.4s, v0.4s, v1.4s
        trn1    v6.4s, v2.4s, v3.4s
        trn2    v7.4s, v2.4s, v3.4s
        .if     \o == 0
        trn1    v20.2d, v4.2d, v6.2d    // c0 .. c3
        trn1    v21.2d, v5.2d, v7.2d
        trn2    v22.2d, v4.2d, v6.2d
        trn2    v23.2d, v5.2d, v7.2d
        .else
        trn1    v24.2d, v4.2d, v6.2d    // c4 .. c7
        trn1    v25.2d, v5.2d, v7.2d
        trn2    v26.2d, v4.2d, v6.2d
        trn2    v27.2d, v5.2d, v7.2d
        .endif
        .endr
        shl     v20.16b, v20.16b, #3    // c0 .. c4 on top
        shl     v21.16b, v21.16b, #3
        shl     v22.16b, v22.16b, #3
        shl     v23.16b, v23.16b, #3
        shl     v24.16b, v24.16b, #3
        shl     v0.16b, v25.16b, #3     // c5's bits 2-4 on top: into bits 0-2
        sri     v20.16b, v0.16b, #5
        shl     v1.16b, v25.16b, #5     // c7's bit 1 above c5's 0-1
        ushr    v2.16b, v27.16b, #1
        sli     v1.16b, v2.16b, #7
        sri     v21.16b, v1.16b, #5
        shl     v0.16b, v26.16b, #3     // c6's 2-4
        sri     v22.16b, v0.16b, #5
        shl     v1.16b, v26.16b, #5     // c7's bit 0 above c6's 0-1
        sli     v1.16b, v27.16b, #7
        sri     v23.16b, v1.16b, #5
        shl     v0.16b, v27.16b, #3     // c7's 2-4
        sri     v24.16b, v0.16b, #5
        stp     q20, q21, [x1], #32
        stp     q22, q23, [x1], #32
        str     q24, [x1], #16
        add     x13, x13, #1
        b       2b
3:      add     x0, x0, x5, lsl #2
        sub     x2, x2, #1
        b       1b
4:      ret

// uint64 fits_q6_0(const void *src x0, uint64 M x1, uint64 K x2) -> 1 when
// every code of the M Q8_0 rows is in [-32, 31]; fits_q5_0: in [-16, 15]
fits_q5_0:
        movi    v4.16b, #16
        mov     w4, #32
        b       0f
fits_q6_0:
        movi    v4.16b, #32
        mov     w4, #64
0:      movi    v3.16b, #0
1:      cbz     x1, 3f
        mov     x3, x2
2:      ldp     q0, q1, [x0], #32
        add     v0.16b, v0.16b, v4.16b  // 0 .. 63 (31) when it fits
        add     v1.16b, v1.16b, v4.16b
        orr     v3.16b, v3.16b, v0.16b
        orr     v3.16b, v3.16b, v1.16b
        subs    x3, x3, #32
        b.ne    2b
        add     x0, x0, x2, lsr #4      // past the row's scales
        sub     x1, x1, #1
        b       1b
3:      umaxv   b0, v3.16b
        umov    w0, v0.b[0]
        cmp     w0, w4
        cset    x0, lo
        ret

// Q60Q off, nx, q8: one quad (its packed vectors at x11 + off) times 16 values of
// nx x: v3, v4, v5, v2 = 4 c0 .. 4 c3 (v0-v2 the packed ones, v31 = 0xFC),
// x in v8-v11, the sums v16-v19; with one x two chains, v16 and v17. With q8
// the quad is 64 bytes of a Q8_0 pair (repack_q8_0_4x4), the codes themselves.
        .macro  Q60Q off, nx, q8=0
        ldr     q8, [x13], #16
        .if \q8
        ldp     q3, q4, [x11, #\off]    // Q8_0: the codes themselves
        .else
        ldp     q0, q1, [x11, #\off]
        .endif
        .if \nx > 1
        ldr     q9, [x23], #16
        .endif
        .if \q8
        ldp     q5, q2, [x11, #(\off + 32)]
        .else
        ldr     q2, [x11, #(\off + 32)]
        .endif
        .if \nx > 2
        ldr     q10, [x24], #16
        .endif
        .ifeq \q8
        and     v3.16b, v0.16b, v31.16b
        .endif
        .if \nx > 3
        ldr     q11, [x25], #16
        .endif
        .ifeq \q8
        and     v4.16b, v1.16b, v31.16b
        and     v5.16b, v2.16b, v31.16b
        shl     v2.16b, v2.16b, #2      // 4 c3: its bits 0-1, 2-3 and 4-5
        sli     v2.16b, v1.16b, #4
        .endif
        sdot    v16.4s, v3.16b, v8.4b[0]
        .if \nx > 1
        sdot    v17.4s, v3.16b, v9.4b[0]
        .endif
        .if \nx > 2
        sdot    v18.4s, v3.16b, v10.4b[0]
        .endif
        .if \nx > 3
        sdot    v19.4s, v3.16b, v11.4b[0]
        .endif
        .ifeq \q8
        sli     v2.16b, v0.16b, #6
        .endif
        .if \nx == 1
        sdot    v17.4s, v4.16b, v8.4b[1]
        sdot    v16.4s, v5.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v8.4b[3]
        .else
        sdot    v16.4s, v4.16b, v8.4b[1]
        sdot    v17.4s, v4.16b, v9.4b[1]
        .if \nx > 2
        sdot    v18.4s, v4.16b, v10.4b[1]
        .endif
        .if \nx > 3
        sdot    v19.4s, v4.16b, v11.4b[1]
        .endif
        sdot    v16.4s, v5.16b, v8.4b[2]
        sdot    v17.4s, v5.16b, v9.4b[2]
        .if \nx > 2
        sdot    v18.4s, v5.16b, v10.4b[2]
        .endif
        .if \nx > 3
        sdot    v19.4s, v5.16b, v11.4b[2]
        .endif
        sdot    v16.4s, v2.16b, v8.4b[3]
        sdot    v17.4s, v2.16b, v9.4b[3]
        .if \nx > 2
        sdot    v18.4s, v2.16b, v10.4b[3]
        .endif
        .if \nx > 3
        sdot    v19.4s, v2.16b, v11.4b[3]
        .endif
        .endif
        .endm

// Q50D c, i, nx: code vector c (8 times the codes) with x's bytes 4 i .. of
// the tokens' 16 values in v8-v11
        .macro  Q50D c, i, nx
        .if     \nx == 1
        .if     \i & 1                  // two chains
        sdot    v17.4s, \c\().16b, v8.4b[\i]
        .else
        sdot    v16.4s, \c\().16b, v8.4b[\i]
        .endif
        .else
        sdot    v16.4s, \c\().16b, v8.4b[\i]
        sdot    v17.4s, \c\().16b, v9.4b[\i]
        .endif
        .if     \nx > 2
        sdot    v18.4s, \c\().16b, v10.4b[\i]
        .endif
        .if     \nx > 3
        sdot    v19.4s, \c\().16b, v11.4b[\i]
        .endif
        .endm

        .macro  Q50X nx                 // the next 16 values of each x
        ldr     q8, [x13], #16
        .if     \nx > 1
        ldr     q9, [x23], #16
        .endif
        .if     \nx > 2
        ldr     q10, [x24], #16
        .endif
        .if     \nx > 3
        ldr     q11, [x25], #16
        .endif
        .endm

// Q50O off, nx: a block of 32 in 5 bits at x11 + off (v0-v3, v13 packed,
// v31 = 0xF8, v15 = 4), into v16-v19 as Q60Q
        .macro  Q50O off, nx
        ldp     q0, q1, [x11, #\off]
        Q50X    \nx
        ldp     q2, q3, [x11, #(\off + 32)]
        and     v4.16b, v0.16b, v31.16b // c0, c1
        and     v5.16b, v1.16b, v31.16b
        Q50D    v4, 0, \nx
        Q50D    v5, 1, \nx
        and     v4.16b, v2.16b, v31.16b // c2, c3
        and     v5.16b, v3.16b, v31.16b
        Q50D    v4, 2, \nx
        ldr     q13, [x11, #(\off + 64)]
        Q50D    v5, 3, \nx
        Q50X    \nx
        and     v4.16b, v13.16b, v31.16b // c4
        shl     v5.16b, v1.16b, #3      // c5: p1's bits 0-1, p0's 0-2
        add     v1.16b, v1.16b, v1.16b  // (p1's bit 2, c7's bit 1, at 3)
        Q50D    v4, 0, \nx
        sli     v5.16b, v0.16b, #5
        shl     v4.16b, v3.16b, #3      // c6: p3's bits 0-1, p2's 0-2
        bit     v1.16b, v3.16b, v15.16b // (p3's bit 2, c7's bit 0, at 2)
        Q50D    v5, 1, \nx
        sli     v4.16b, v2.16b, #5
        add     v1.16b, v1.16b, v1.16b  // c7's bits 0-1 at 3-4
        and     v1.16b, v1.16b, v31.16b
        Q50D    v4, 2, \nx
        sli     v1.16b, v13.16b, #5     // and 2-4
        Q50D    v1, 3, \nx
        .endm

// Q60B off, nx, a0..a3, half, q8: a block of 32 (two quads at x11 + off, or
// Q50O's with q8 = 2), its w scales the lower or upper half of v29 (fp16), into
// the accumulators (v14 = MAGIC as floats)
        .macro  Q60B off, nx, a0, a1, a2, a3, half, q8=0
        .if \nx == 1                    // the sums from MAGIC (x12: two vectors)
        ldr     q16, [x12]
        movi    v17.4s, #0
        .else
        ldp     q16, q17, [x12]
        .endif
        .if \nx == 3
        ldr     q18, [x12]
        .elseif \nx > 3
        ldp     q18, q19, [x12]
        .endif
        .if \q8 == 2
        Q50O    \off, \nx
        .else
        Q60Q    \off, \nx, \q8
        Q60Q    (\off + 48 + 16 * \q8), \nx, \q8
        .endif
        .if \half
        fcvtl2  v28.4s, v29.8h
        .else
        fcvtl   v28.4s, v29.4h
        .endif
        .if \nx == 1
        add     v16.4s, v16.4s, v17.4s
        .endif
        ldr     s30, [x16], #4
        .if \nx > 1
        ldr     s6, [x26], #4
        .endif
        fsub    v16.4s, v16.4s, v14.4s
        fmul    v30.4s, v28.4s, v30.s[0]
        .if \nx > 1
        fsub    v17.4s, v17.4s, v14.4s
        fmul    v6.4s, v28.4s, v6.s[0]
        .endif
        .if \nx > 2
        ldr     s7, [x27], #4
        .endif
        fmla    \a0\().4s, v16.4s, v30.4s
        .if \nx > 1
        fmla    \a1\().4s, v17.4s, v6.4s
        .endif
        .if \nx > 3
        ldr     s12, [x28], #4
        .endif
        .if \nx > 2
        fsub    v18.4s, v18.4s, v14.4s
        fmul    v7.4s, v28.4s, v7.s[0]
        fmla    \a2\().4s, v18.4s, v7.4s
        .endif
        .if \nx > 3
        fsub    v19.4s, v19.4s, v14.4s
        fmul    v12.4s, v28.4s, v12.s[0]
        fmla    \a3\().4s, v19.4s, v12.4s
        .endif
        .endm

// Q60P nx, pfop, pfdist: a group of 4 rows (at x11, x9 block pairs) times nx
// x (x13, x23, x24, x25, their scales x16, x26, x27, x28) -> v20 .. v23
        .macro  Q60P nx, pfop, pfdist, q8=0
        .if \q8 == 2
        .set    Q_BLK, 80               // bytes of 4 rows of 32 codes
        .elseif \q8 == 1
        .set    Q_BLK, 128
        .else
        .set    Q_BLK, 96
        .endif
        movi    v20.4s, #0
        movi    v24.4s, #0
        .if \nx > 1
        movi    v21.4s, #0
        movi    v25.4s, #0
        .endif
        .if \nx > 2
        movi    v22.4s, #0
        movi    v26.4s, #0
        .endif
        .if \nx > 3
        movi    v23.4s, #0
        movi    v27.4s, #0
        .endif
        mov     x17, x9
31:     ldr     q29, [x11]              // fp16 scales of the pair
        prfm    \pfop, [x11, #\pfdist]
        prfm    \pfop, [x11, #(\pfdist + 64)]
        Q60B    16, \nx, v20, v21, v22, v23, 0, \q8
        prfm    \pfop, [x11, #(\pfdist + 128)]
        .if \q8 < 2                     // (176 bytes a pair in 5 bits)
        prfm    \pfop, [x11, #(\pfdist + 192)]
        .endif
        Q60B    (16 + Q_BLK), \nx, v24, v25, v26, v27, 1, \q8
        add     x11, x11, #(16 + 2 * Q_BLK)
        subs    x17, x17, #1
        b.ne    31b
        fadd    v20.4s, v20.4s, v24.4s
        .if \q8 == 2                    // the codes' factor out
        fmov    v29.4s, #0.125
        .elseif \q8 == 0
        fmov    v29.4s, #0.25
        .endif
        .if \q8 != 1
        fmul    v20.4s, v20.4s, v29.4s
        .endif
        .if \nx > 1
        fadd    v21.4s, v21.4s, v25.4s
        .if \q8 != 1
        fmul    v21.4s, v21.4s, v29.4s
        .endif
        .endif
        .if \nx > 2
        fadd    v22.4s, v22.4s, v26.4s
        .if \q8 != 1
        fmul    v22.4s, v22.4s, v29.4s
        .endif
        .endif
        .if \nx > 3
        fadd    v23.4s, v23.4s, v27.4s
        .if \q8 != 1
        fmul    v23.4s, v23.4s, v29.4s
        .endif
        .endif
        .endm

// void matmul_q6_0_4x4_{a55,pf1,pf2,pf3,pf}(const void *Wr x0, float *out x1,
//                            uint64 K x2, uint64 r0 x3, uint64 r1 x4)
// The GEMV (x: q8_xq, q8_xs), rows r0 .. r1 - 1, multiples of 4: MM4X4's
        .macro  MM4X4Q60 name, pfop, pfdist, q8=0
\name:
        cmp     x4, x3
        b.ls    9f
        .if \q8 == 2
        add     x6, x2, x2, lsl #1      // group stride 11 K / 4
        sub     x6, x6, x2, lsr #2
        .else
        add     x6, x2, x2, lsl #1      // group stride 13 K / 4
        add     x6, x6, x2, lsr #2
        .endif
        lsr     x7, x3, #2
        madd    x11, x7, x6, x0         // first group (the groups follow one
        add     x1, x1, x3, lsl #2      // another: x11 runs through)
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x9, x2, #6              // block pairs
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
        .if \q8 == 2
        movi    v31.16b, #0xF8
        movi    v15.16b, #4
        .else
        movi    v31.16b, #0xFC
        .endif
        ADR_L   x12, q60_magic
        ldr     q14, [x12]
1:      mov     x13, x14
        mov     x16, x15
        Q60P    1, \pfop, \pfdist, \q8
        str     q20, [x1], #16          // rows 4g .. 4g + 3
        subs    x4, x4, #1
        b.ne    1b
9:      ret
        .endm

// void matmul_q6_0_4x4b_{a55,pf1,pf2,pf3,pf}(same arguments): the batched one,
// g_mm_b tokens from the q8b slots, token t's outputs at out + t * g_mm_m4:
// passes of 4 tokens over a group, the last with the tokens left (each of the
// four codes its own), so passes of --mtp-spec cost what they compute. On the
// A76 more than 4 tokens go to matmulgn.s (many), whose kernels take a group
// apart once for all of them
        .macro  MM4X4BQ60 name, pfop, pfdist, q8=0, many
\name:
        .ifnb \many
        ADR_L   x6, g_mm_b
        ldr     x6, [x6]
        cmp     x6, #4
        b.hi    \many
        .endif
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-80]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        stp     x27, x28, [sp, #64]
        .if \q8 == 2
        add     x6, x2, x2, lsl #1      // group stride 11 K / 4
        sub     x6, x6, x2, lsr #2
        .elseif \q8 == 1
        lsl     x6, x2, #2              // group stride 17 K / 4
        add     x6, x6, x2, lsr #2
        .else
        add     x6, x2, x2, lsl #1      // group stride 13 K / 4
        add     x6, x6, x2, lsr #2
        .endif
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2      // out of token 0, first row
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x9, x2, #6              // block pairs
        ADR_L   x19, g_mm_b
        ldr     x19, [x19]
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
        .if \q8 == 2
        movi    v31.16b, #0xF8
        movi    v15.16b, #4
        .else
        movi    v31.16b, #0xFC
        .endif
        ADR_L   x12, q60_magic
        ldr     q14, [x12]
1:      ADR_L   x14, q8b_xq             // token A's slots
        ADR_L   x15, q8b_xs
        mov     x21, x1                 // out of token A
        mov     x22, x19                // tokens left
2:      mov     x7, #XQ_STRIDE          // the slots of tokens A .. D
        mov     x8, #XS_STRIDE
        mov     x13, x14
        add     x23, x14, x7
        add     x24, x23, x7
        add     x25, x24, x7
        mov     x16, x15
        add     x26, x15, x8
        add     x27, x26, x8
        add     x28, x27, x8
        mov     x11, x10
        cmp     x22, #2
        b.lo    51f
        b.eq    52f
        cmp     x22, #4
        b.lo    53f
        Q60P    4, \pfop, \pfdist, \q8
        add     x7, x21, x20, lsl #1
        str     q20, [x21]
        str     q21, [x21, x20]
        str     q22, [x7]
        str     q23, [x7, x20]
        add     x21, x21, x20, lsl #2   // the next four tokens
        mov     x7, #XQ_STRIDE
        add     x14, x14, x7, lsl #2
        mov     x8, #XS_STRIDE
        add     x15, x15, x8, lsl #2
        subs    x22, x22, #4
        b.ne    2b
        b       6f
53:     Q60P    3, \pfop, \pfdist, \q8
        str     q20, [x21]
        str     q21, [x21, x20]
        add     x7, x21, x20, lsl #1
        str     q22, [x7]
        b       6f
52:     Q60P    2, \pfop, \pfdist, \q8
        str     q20, [x21]
        str     q21, [x21, x20]
        b       6f
51:     Q60P    1, \pfop, \pfdist, \q8
        str     q20, [x21]
6:      add     x1, x1, #16
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
        ldp     x27, x28, [sp, #64]
        ldp     x25, x26, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #80
9:      ret
        .endm

        .section .rodata
        .balign 32
q60_magic: .rept 8
        .word   MAGIC
        .endr
        .text

        MM4X4Q60 matmul_q6_0_4x4_a55, PLDL2KEEP, 6144
        MM4X4Q60 matmul_q6_0_4x4_pf1, PLDL2KEEP, 6144
        MM4X4Q60 matmul_q6_0_4x4_pf2, PLDL2KEEP, 3072
        MM4X4Q60 matmul_q6_0_4x4_pf3, PLDL1STRM, 1536
        MM4X4Q60 matmul_q6_0_4x4_pf, PLDL1STRM, PF4
        MM4X4BQ60 matmul_q6_0_4x4b_a55, PLDL2KEEP, 6144
        MM4X4BQ60 matmul_q6_0_4x4b_pf1, PLDL2KEEP, 6144, 0, matmul_q6_0_4x4m_pf1
        MM4X4BQ60 matmul_q6_0_4x4b_pf2, PLDL2KEEP, 3072, 0, matmul_q6_0_4x4m_pf2
        MM4X4BQ60 matmul_q6_0_4x4b_pf3, PLDL1STRM, 1536, 0, matmul_q6_0_4x4m_pf3
        MM4X4BQ60 matmul_q6_0_4x4b_pf, PLDL1STRM, PF4, 0, matmul_q6_0_4x4m_pf
        MM4X4Q60 matmul_q5_0_4x4_a55, PLDL2KEEP, 6144, 2
        MM4X4Q60 matmul_q5_0_4x4_pf1, PLDL2KEEP, 6144, 2
        MM4X4Q60 matmul_q5_0_4x4_pf2, PLDL2KEEP, 3072, 2
        MM4X4Q60 matmul_q5_0_4x4_pf3, PLDL1STRM, 1536, 2
        MM4X4Q60 matmul_q5_0_4x4_pf, PLDL1STRM, PF4, 2
        MM4X4BQ60 matmul_q5_0_4x4b_a55, PLDL2KEEP, 6144, 2
        MM4X4BQ60 matmul_q5_0_4x4b_pf1, PLDL2KEEP, 6144, 2, matmul_q5_0_4x4m_pf1
        MM4X4BQ60 matmul_q5_0_4x4b_pf2, PLDL2KEEP, 3072, 2, matmul_q5_0_4x4m_pf2
        MM4X4BQ60 matmul_q5_0_4x4b_pf3, PLDL1STRM, 1536, 2, matmul_q5_0_4x4m_pf3
        MM4X4BQ60 matmul_q5_0_4x4b_pf, PLDL1STRM, PF4, 2, matmul_q5_0_4x4m_pf
        // the same passes over Q8_0 rows (batch_kernels), for the few tokens of
        // a --mtp-spec pass: the outputs of MM4X4B, but one pass over a group's
        // weights for up to 4 tokens and the GEMV's prefetch. Measured on four
        // A76: 12288 x 2048 with 2 / 3 / 4 tokens 1100 / 1112 / 1142 -> 1040 /
        // 1056 / 1077-1109 us, 8192 x 256 102-123 -> 90-100
        MM4X4BQ60 matmul_q8_0_4x4n_pf1, PLDL2KEEP, 6144, 1, matmul_q8_0_4x4b_pf1
        MM4X4BQ60 matmul_q8_0_4x4n_pf2, PLDL2KEEP, 3072, 1, matmul_q8_0_4x4b_pf2
        MM4X4BQ60 matmul_q8_0_4x4n_pf3, PLDL1STRM, 1536, 1, matmul_q8_0_4x4b_pf3
        MM4X4BQ60 matmul_q8_0_4x4n_pf, PLDL1STRM, PF4, 1, matmul_q8_0_4x4b_pf
        .ifdef DKBENCH                  // other prefetches, for dkbench6
        .global dk_q50_s1k, dk_q50_k3k, dk_q50b_s1k, dk_q50b_k3k, dk_q50b_k1k
        MM4X4Q60 dk_q50_s1k, PLDL1STRM, 1024, 2
        MM4X4Q60 dk_q50_k3k, PLDL2KEEP, 3072, 2
        MM4X4BQ60 dk_q50b_s1k, PLDL1STRM, 1024, 2
        MM4X4BQ60 dk_q50b_k3k, PLDL2KEEP, 3072, 2
        MM4X4BQ60 dk_q50b_k1k, PLDL2KEEP, 1024, 2
        .global dk_q60_k3k, dk_q60_s1k, dk_q60b_k3k, dk_q60b_s1k, dk_q60b_k1k
        .global dk_q8n_k3k, dk_q8n_s1k, dk_q8n_k1k
        MM4X4Q60 dk_q60_k3k, PLDL2KEEP, 3072
        MM4X4Q60 dk_q60_s1k, PLDL1STRM, 1024
        MM4X4BQ60 dk_q60b_k3k, PLDL2KEEP, 3072
        MM4X4BQ60 dk_q60b_s1k, PLDL1STRM, 1024
        MM4X4BQ60 dk_q60b_k1k, PLDL2KEEP, 1024
        MM4X4BQ60 dk_q8n_k3k, PLDL2KEEP, 3072, 1
        MM4X4BQ60 dk_q8n_s1k, PLDL1STRM, 1024, 1
        MM4X4BQ60 dk_q8n_k1k, PLDL2KEEP, 1024, 1
        .endif
