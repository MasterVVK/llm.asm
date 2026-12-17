// ============================================================================
// matmulq6.s — Q6_K rows (Qwen4's LM head in unsloth's files) on the 4-row
// layout of the other weight types, AArch64
//
// asm Q6_K rows (scripts/export_gguf_q4.py, q6k_to_asm): 210 bytes per 256
// weights as in ggml, w = d * sc[w / 16] * (code - 32), codes of 6 bits: the
// K/2 bytes of the codes' low 4 bits in the order of the asm Q4_K rows (per 64
// weights 32 bytes, byte j = weight j | weight 32 + j << 4), then per 64
// weights 16 bytes of their high 2 bits (byte 4P + b holds those of k-groups
// 2P and 2P + 1 of the repack: weight 4 kg + b of the first half at bits 0-1
// and 4-5, of the second half at 2-3 and 6-7), then per 256 weights the 16
// int8 sub-block scales and the fp16 d.
//
// repack_q6k_4x4: per group of 4 rows, first the K/256 headers of 72 bytes
// (the scales as bytes [j][r]: 4 vectors of 4 sub-blocks x 4 rows; then the
// fp16 d of rows 0..3), then per 64 weights 192 bytes (8 k-groups of the low
// bits as in the Q4_K repack, rows 0..3 x 4 bytes each, then the 4 vectors of
// the high bits the same way): the 4 rows' bytes, so a group keeps its size
// and offset (4 * row stride).
//
// The GEMV, per 64 weights and pair of k-groups: the codes of both halves
// (AND #15 / USHR #4 of the low bits, the high bits shifted to bits 4..5),
// minus 32, SDOT with x (q8_xq) into an int32 sum per sub-block of 16; the two
// sums of a block of 32 times their scales add up in int32 (each at most
// 16 * 32 * 127 * 128 in size), then times d * the block's x scale into the f32
// accumulator. The int32 sums are exact; x is quantized in blocks of 32 as
// for the other kernels (llama.cpp's q6_K dot product: one scale per 256).
// ============================================================================
        .include "constants.s"

        .text
        .global repack_q6k_4x4
        .global matmul_q6k_4x4_a55, matmul_q6k_4x4_pf1, matmul_q6k_4x4_pf2
        .global matmul_q6k_4x4_pf3, matmul_q6k_4x4_pf, matmul_q6k_4x4b_none
        .global matmul_q6k_4x4_2x_a55, matmul_q6k_4x4_2x_pf1, matmul_q6k_4x4_2x_pf2
        .global matmul_q6k_4x4_2x_pf3, matmul_q6k_4x4_2x_pf, q6h2
        .global matmul_q6k_hA_a55, matmul_q6k_hA_pf1, matmul_q6k_hA_pf2, matmul_q6k_hA_pf3
        .global matmul_q6k_hA_pf, matmul_q6k_hB_a55, matmul_q6k_hB_pf1, matmul_q6k_hB_pf2
        .global matmul_q6k_hB_pf3, matmul_q6k_hB_pf, matmul_q6k_hC_a55, matmul_q6k_hC_pf1
        .global matmul_q6k_hC_pf2, matmul_q6k_hC_pf3, matmul_q6k_hC_pf, q6hA, q6hB

// TRN6 a, b, c, d: the 16-byte vectors of rows 0..3 -> 4 k-groups of 16 bytes
// (rows 0..3 x 4 bytes each), stored at x11
        .macro  TRN6 a, b, c, d
        trn1    v16.4s, \a\().4s, \b\().4s
        trn2    v17.4s, \a\().4s, \b\().4s
        trn1    v18.4s, \c\().4s, \d\().4s
        trn2    v19.4s, \c\().4s, \d\().4s
        trn1    v20.2d, v16.2d, v18.2d
        trn1    v21.2d, v17.2d, v19.2d
        trn2    v22.2d, v16.2d, v18.2d
        trn2    v23.2d, v17.2d, v19.2d
        stp     q20, q21, [x11], #32
        stp     q22, q23, [x11], #32
        .endm

// void repack_q6k_4x4(const void *src x0, void *dst x1, uint64 M x2, uint64 K x3)
// K % 256 == 0, M % 4 == 0.
repack_q6k_4x4:
        lsr     x5, x3, #8              // super-blocks per row
        mov     x4, #18
        mul     x4, x4, x5
        lsr     x6, x3, #1
        add     x6, x6, x3, lsr #2      // bytes of the codes per row
        add     x5, x6, x4              // row stride
        lsr     x2, x2, #2              // 4-row groups
1:      cbz     x2, 4f
        add     x7, x0, x5              // row 1
        add     x9, x7, x5              // row 2
        add     x10, x9, x5             // row 3
        mov     x11, x1
        mov     x13, x6                 // the headers: scales [j][r], d [r]
2:      sub     x14, x5, x13
        cbz     x14, 3f
        ldr     q0, [x0, x13]
        ldr     q1, [x7, x13]
        ldr     q2, [x9, x13]
        ldr     q3, [x10, x13]
        zip1    v4.16b, v0.16b, v1.16b
        zip2    v5.16b, v0.16b, v1.16b
        zip1    v6.16b, v2.16b, v3.16b
        zip2    v7.16b, v2.16b, v3.16b
        zip1    v16.8h, v4.8h, v6.8h    // sub-blocks 0..3 x rows 0..3
        zip2    v17.8h, v4.8h, v6.8h
        zip1    v18.8h, v5.8h, v7.8h
        zip2    v19.8h, v5.8h, v7.8h
        stp     q16, q17, [x11], #32
        stp     q18, q19, [x11], #32
        add     x14, x13, #16
        ldrh    w15, [x0, x14]
        strh    w15, [x11]
        ldrh    w15, [x7, x14]
        strh    w15, [x11, #2]
        ldrh    w15, [x9, x14]
        strh    w15, [x11, #4]
        ldrh    w15, [x10, x14]
        strh    w15, [x11, #6]
        add     x11, x11, #8
        add     x13, x13, #18
        b       2b
3:      mov     x13, #0                 // per 64 weights: low bits, high bits
        lsr     x16, x3, #1             // where the high bits start
5:      cmp     x13, x3, lsr #6
        b.hs    6f
        lsl     x14, x13, #5
        add     x15, x0, x14
        ldp     q0, q1, [x15]
        add     x15, x7, x14
        ldp     q2, q3, [x15]
        add     x15, x9, x14
        ldp     q4, q5, [x15]
        add     x15, x10, x14
        ldp     q6, q7, [x15]
        TRN6    v0, v2, v4, v6
        TRN6    v1, v3, v5, v7
        add     x14, x16, x13, lsl #4
        ldr     q0, [x0, x14]
        ldr     q1, [x7, x14]
        ldr     q2, [x9, x14]
        ldr     q3, [x10, x14]
        TRN6    v0, v1, v2, v3
        add     x13, x13, #1
        b       5b
6:      add     x0, x0, x5, lsl #2
        add     x1, x1, x5, lsl #2
        sub     x2, x2, #1
        b       1b
4:      ret

// Q6PAIR lo, h, xa, xb, la, lb, acca, accb: the codes of k-groups 2P (low bits
// \lo, lanes \la of x) and 2P + 1 (\lo + 1, lanes \lb) from the high bits \h,
// minus 32, into the sums \acca (first halves, x \xa) and \accb (second
// halves, x \xb). v25 = 0x0F, v26 = 0x30, v29 = 32; clobbers v3-v7.
        .macro  Q6PAIR lo0, lo1, h, xa, xb, la, lb, acca, accb
        and     v3.16b, \lo0\().16b, v25.16b
        shl     v7.16b, \h\().16b, #4
        and     v7.16b, v7.16b, v26.16b
        orr     v3.16b, v3.16b, v7.16b
        sub     v3.16b, v3.16b, v29.16b
        ushr    v4.16b, \lo0\().16b, #4
        shl     v7.16b, \h\().16b, #2
        and     v7.16b, v7.16b, v26.16b
        orr     v4.16b, v4.16b, v7.16b
        sub     v4.16b, v4.16b, v29.16b
        sdot    \acca\().4s, v3.16b, \xa\().4b[\la]
        sdot    \accb\().4s, v4.16b, \xb\().4b[\la]
        and     v5.16b, \lo1\().16b, v25.16b
        and     v7.16b, \h\().16b, v26.16b
        orr     v5.16b, v5.16b, v7.16b
        sub     v5.16b, v5.16b, v29.16b
        ushr    v6.16b, \lo1\().16b, #4
        ushr    v7.16b, \h\().16b, #2
        and     v7.16b, v7.16b, v26.16b
        orr     v6.16b, v6.16b, v7.16b
        sub     v6.16b, v6.16b, v29.16b
        sdot    \acca\().4s, v5.16b, \xa\().4b[\lb]
        sdot    \accb\().4s, v6.16b, \xb\().4b[\lb]
        .endm

// ----------------------------------------------------------------------------
// void matmul_q6k_4x4_{a55,pf1,pf2,pf3,pf}(const void *Wr x0, float *out x1,
//                            uint64 K x2, uint64 r0 x3, uint64 r1 x4)
// GEMV on the Q6_K repack (x: q8_xq, q8_xs; matmul_q6k_hC_*: the third x of
// mtp_trunk_nextn), rows r0 .. r1 - 1 (multiples of 4). Registers: v0-v2 low bits / high bits of a pair, v3-v7 codes, v8-v11
// the scales of the 4 sub-blocks of 64 weights (int32), v12 their bytes,
// v14 d (f32), v16-v19 x of the 64 weights, v20-v23 the sub-blocks' sums,
// v24 the accumulator, v27 the x scales of the two blocks, v28/v30/v31 f32.
// ----------------------------------------------------------------------------
        .macro  MM4X4Q6K name, pfop, pfdist, xq=q8_xq, xs=q8_xs
\name:
        cmp     x4, x3
        b.ls    9f
        lsr     x5, x2, #8              // super-blocks
        mov     x6, #18
        mul     x6, x6, x5
        lsr     x7, x2, #1
        add     x7, x7, x2, lsr #2
        add     x6, x6, x7              // row stride
        lsl     x6, x6, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        mov     x9, #72
        mul     x9, x9, x5              // the headers' bytes in a group
        ADR_L   x14, \xq
        ADR_L   x15, \xs
        movi    v25.16b, #0x0F
        movi    v26.16b, #0x30
        movi    v29.16b, #32
1:      mov     x12, x10                // headers
        add     x11, x10, x9            // codes
        mov     x13, x14
        mov     x16, x15
        movi    v24.4s, #0
        mov     x17, x5
2:      ld1     {v8.16b, v9.16b, v10.16b, v11.16b}, [x12], #64
        ldr     d14, [x12], #8
        fcvtl   v14.4s, v14.4h          // d of rows 0..3
        stp     q8, q9, [sp, #-64]!     // the 4 vectors of scales of this
        stp     q10, q11, [sp, #32]     // super-block, one per 64 weights
        mov     x8, #0
3:      ldr     q12, [sp, x8, lsl #4]
        sxtl    v9.8h, v12.8b           // sub-blocks 4g, 4g + 1
        sxtl2   v11.8h, v12.16b         // 4g + 2, 4g + 3
        sxtl    v8.4s, v9.4h
        sxtl2   v9.4s, v9.8h
        sxtl    v10.4s, v11.4h
        sxtl2   v11.4s, v11.8h
        ldp     q16, q17, [x13], #32    // x of the first half (block 2g)
        ldp     q18, q19, [x13], #32    // of the second (2g + 1)
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        prfm    \pfop, [x11, #\pfdist]
        prfm    \pfop, [x11, #(\pfdist + 64)]
        prfm    \pfop, [x11, #(\pfdist + 128)]
        ldp     q0, q1, [x11], #32      // low bits, k-groups 0, 1
        ldr     q2, [x11, #96]          // high bits of the pair
        Q6PAIR  v0, v1, v2, v16, v18, 0, 1, v20, v22
        ldp     q0, q1, [x11], #32      // k-groups 2, 3
        ldr     q2, [x11, #80]
        Q6PAIR  v0, v1, v2, v16, v18, 2, 3, v20, v22
        ldp     q0, q1, [x11], #32      // k-groups 4, 5
        ldr     q2, [x11, #64]
        Q6PAIR  v0, v1, v2, v17, v19, 0, 1, v21, v23
        ldp     q0, q1, [x11], #32      // k-groups 6, 7
        ldr     q2, [x11, #48]
        Q6PAIR  v0, v1, v2, v17, v19, 2, 3, v21, v23
        add     x11, x11, #64           // past the high bits
        mul     v20.4s, v20.4s, v8.4s   // the sums of a block times their
        mla     v20.4s, v21.4s, v9.4s   // scales, in int32
        mul     v22.4s, v22.4s, v10.4s
        mla     v22.4s, v23.4s, v11.4s
        ldr     d27, [x16], #8          // x scales of blocks 2g, 2g + 1
        scvtf   v20.4s, v20.4s
        scvtf   v22.4s, v22.4s
        fmul    v28.4s, v14.4s, v27.s[0]
        fmul    v30.4s, v14.4s, v27.s[1]
        fmla    v24.4s, v20.4s, v28.4s
        fmla    v24.4s, v22.4s, v30.4s
        add     x8, x8, #1
        cmp     x8, #4
        b.lo    3b
        add     sp, sp, #64
        subs    x17, x17, #1
        b.ne    2b
        str     q24, [x1], #16          // rows 4g .. 4g + 3
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      ret
        .endm

        MM4X4Q6K matmul_q6k_4x4_a55, PLDL1KEEP, 512
        MM4X4Q6K matmul_q6k_4x4_pf1, PLDL2KEEP, 6144
        MM4X4Q6K matmul_q6k_4x4_pf2, PLDL2KEEP, 3072
        MM4X4Q6K matmul_q6k_4x4_pf3, PLDL1STRM, 1536
        MM4X4Q6K matmul_q6k_4x4_pf, PLDL1STRM, 1024

// Q6PAIR2: Q6PAIR with a second x (\ya, \yb, its sums \accc, \accd): each code
// unpacked once, the SDOTs of both x in the same order. v25 = 0x0F, v26 = 0x30,
// v29 = 32; clobbers v3-v7.
        .macro  Q6PAIR2 lo0, lo1, h, xa, xb, ya, yb, la, lb, acca, accb, accc, accd
        and     v3.16b, \lo0\().16b, v25.16b
        shl     v7.16b, \h\().16b, #4
        and     v7.16b, v7.16b, v26.16b
        orr     v3.16b, v3.16b, v7.16b
        sub     v3.16b, v3.16b, v29.16b
        ushr    v4.16b, \lo0\().16b, #4
        shl     v7.16b, \h\().16b, #2
        and     v7.16b, v7.16b, v26.16b
        orr     v4.16b, v4.16b, v7.16b
        sub     v4.16b, v4.16b, v29.16b
        sdot    \acca\().4s, v3.16b, \xa\().4b[\la]
        sdot    \accb\().4s, v4.16b, \xb\().4b[\la]
        sdot    \accc\().4s, v3.16b, \ya\().4b[\la]
        sdot    \accd\().4s, v4.16b, \yb\().4b[\la]
        and     v5.16b, \lo1\().16b, v25.16b
        and     v7.16b, \h\().16b, v26.16b
        orr     v5.16b, v5.16b, v7.16b
        sub     v5.16b, v5.16b, v29.16b
        ushr    v6.16b, \lo1\().16b, #4
        ushr    v7.16b, \h\().16b, #2
        and     v7.16b, v7.16b, v26.16b
        orr     v6.16b, v6.16b, v7.16b
        sub     v6.16b, v6.16b, v29.16b
        sdot    \acca\().4s, v5.16b, \xa\().4b[\lb]
        sdot    \accb\().4s, v6.16b, \xb\().4b[\lb]
        sdot    \accc\().4s, v5.16b, \ya\().4b[\lb]
        sdot    \accd\().4s, v6.16b, \yb\().4b[\lb]
        .endm

// ----------------------------------------------------------------------------
// void matmul_q6k_4x4_2x_{a55,pf1,pf2,pf3,pf}(const void *Wr x0, float *out x1,
//                            uint64 K x2, uint64 r0 x3, uint64 r1 x4)
// MM4X4Q6K for two x at once, the weights read once: x as there (q8_xq,
// q8_xs) into out, and a second x at q8_xq + q6h2[1], q8_xs + q6h2[2] into
// out + q6h2[0] (byte deltas). Per x every sum and every float step is that
// of MM4X4Q6K, so both outputs are its own bit for bit (mtp_trunk_next2: the
// trunk's two heads of a --mtp-spec pass). matmul_q6k_hA_* / hB_*: x 0 and 1 /
// 2 and 3 of mtp_trunk_nextn (hn_xq, hn_xs), their deltas at q6hA / q6hB. Registers: v8-v11 the second x of
// the 64 weights, v13 / v15 / v27 / v28 its sums, v30 its accumulator; the
// scales of the 4 sub-blocks go into v3-v6 after the SDOTs, the x scales
// into v7 / v31; x2 the second output, x3 / x7 the deltas, x18 temporary.
// ----------------------------------------------------------------------------
        .macro  MM4X4Q6K2 name, pfop, pfdist, xq=q8_xq, xs=q8_xs, dt=q6h2
\name:
        cmp     x4, x3
        b.ls    9f
        lsr     x5, x2, #8              // super-blocks
        mov     x6, #18
        mul     x6, x6, x5
        lsr     x7, x2, #1
        add     x7, x7, x2, lsr #2
        add     x6, x6, x7              // row stride
        lsl     x6, x6, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        mov     x9, #72
        mul     x9, x9, x5              // the headers' bytes in a group
        ADR_L   x14, \xq
        ADR_L   x15, \xs
        ADR_L   x18, \dt               // the second x and output
        ldp     x2, x3, [x18]
        ldr     x7, [x18, #16]
        add     x2, x2, x1              // its output
        movi    v25.16b, #0x0F
        movi    v26.16b, #0x30
        movi    v29.16b, #32
1:      mov     x12, x10                // headers
        add     x11, x10, x9            // codes
        mov     x13, x14
        mov     x16, x15
        movi    v24.4s, #0
        movi    v30.4s, #0
        mov     x17, x5
2:      ld1     {v8.16b, v9.16b, v10.16b, v11.16b}, [x12], #64
        ldr     d14, [x12], #8
        fcvtl   v14.4s, v14.4h          // d of rows 0..3
        stp     q8, q9, [sp, #-64]!     // the 4 vectors of scales of this
        stp     q10, q11, [sp, #32]     // super-block, one per 64 weights
        mov     x8, #0
3:      ldr     q12, [sp, x8, lsl #4]
        add     x18, x13, x3            // the second x of the 64 weights
        ldp     q8, q9, [x18]
        ldp     q10, q11, [x18, #32]
        ldp     q16, q17, [x13], #32    // x of the first half (block 2g)
        ldp     q18, q19, [x13], #32    // of the second (2g + 1)
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v13.4s, #0
        movi    v15.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        prfm    \pfop, [x11, #\pfdist]
        prfm    \pfop, [x11, #(\pfdist + 64)]
        prfm    \pfop, [x11, #(\pfdist + 128)]
        ldp     q0, q1, [x11], #32      // low bits, k-groups 0, 1
        ldr     q2, [x11, #96]          // high bits of the pair
        Q6PAIR2 v0, v1, v2, v16, v18, v8, v10, 0, 1, v20, v22, v13, v27
        ldp     q0, q1, [x11], #32      // k-groups 2, 3
        ldr     q2, [x11, #80]
        Q6PAIR2 v0, v1, v2, v16, v18, v8, v10, 2, 3, v20, v22, v13, v27
        ldp     q0, q1, [x11], #32      // k-groups 4, 5
        ldr     q2, [x11, #64]
        Q6PAIR2 v0, v1, v2, v17, v19, v9, v11, 0, 1, v21, v23, v15, v28
        ldp     q0, q1, [x11], #32      // k-groups 6, 7
        ldr     q2, [x11, #48]
        Q6PAIR2 v0, v1, v2, v17, v19, v9, v11, 2, 3, v21, v23, v15, v28
        add     x11, x11, #64           // past the high bits
        sxtl    v4.8h, v12.8b           // the sub-blocks' scales: 4g, 4g + 1
        sxtl2   v6.8h, v12.16b          // 4g + 2, 4g + 3
        sxtl    v3.4s, v4.4h
        sxtl2   v4.4s, v4.8h
        sxtl    v5.4s, v6.4h
        sxtl2   v6.4s, v6.8h
        mul     v20.4s, v20.4s, v3.4s   // the sums of a block times their
        mla     v20.4s, v21.4s, v4.4s   // scales, in int32
        mul     v22.4s, v22.4s, v5.4s
        mla     v22.4s, v23.4s, v6.4s
        mul     v13.4s, v13.4s, v3.4s
        mla     v13.4s, v15.4s, v4.4s
        mul     v27.4s, v27.4s, v5.4s
        mla     v27.4s, v28.4s, v6.4s
        ldr     d31, [x16, x7]          // the second x's scales of blocks 2g, 2g + 1
        ldr     d7, [x16], #8           // x scales of blocks 2g, 2g + 1
        scvtf   v20.4s, v20.4s
        scvtf   v22.4s, v22.4s
        scvtf   v13.4s, v13.4s
        scvtf   v27.4s, v27.4s
        fmul    v3.4s, v14.4s, v7.s[0]
        fmul    v4.4s, v14.4s, v7.s[1]
        fmla    v24.4s, v20.4s, v3.4s
        fmla    v24.4s, v22.4s, v4.4s
        fmul    v5.4s, v14.4s, v31.s[0]
        fmul    v6.4s, v14.4s, v31.s[1]
        fmla    v30.4s, v13.4s, v5.4s
        fmla    v30.4s, v27.4s, v6.4s
        add     x8, x8, #1
        cmp     x8, #4
        b.lo    3b
        add     sp, sp, #64
        subs    x17, x17, #1
        b.ne    2b
        str     q24, [x1], #16          // rows 4g .. 4g + 3
        str     q30, [x2], #16
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      ret
        .endm

        MM4X4Q6K2 matmul_q6k_4x4_2x_a55, PLDL1KEEP, 512
        MM4X4Q6K2 matmul_q6k_4x4_2x_pf1, PLDL2KEEP, 6144
        MM4X4Q6K2 matmul_q6k_4x4_2x_pf2, PLDL2KEEP, 3072
        MM4X4Q6K2 matmul_q6k_4x4_2x_pf3, PLDL1STRM, 1536
        MM4X4Q6K2 matmul_q6k_4x4_2x_pf, PLDL1STRM, 1024

        MM4X4Q6K2 matmul_q6k_hA_a55, PLDL1KEEP, 512, hn_xq, hn_xs, q6hA
        MM4X4Q6K2 matmul_q6k_hA_pf1, PLDL2KEEP, 6144, hn_xq, hn_xs, q6hA
        MM4X4Q6K2 matmul_q6k_hA_pf2, PLDL2KEEP, 3072, hn_xq, hn_xs, q6hA
        MM4X4Q6K2 matmul_q6k_hA_pf3, PLDL1STRM, 1536, hn_xq, hn_xs, q6hA
        MM4X4Q6K2 matmul_q6k_hA_pf, PLDL1STRM, 1024, hn_xq, hn_xs, q6hA
        MM4X4Q6K2 matmul_q6k_hB_a55, PLDL1KEEP, 512, hn_xq+(2*HN_XQ), hn_xs+(2*HN_XS), q6hB
        MM4X4Q6K2 matmul_q6k_hB_pf1, PLDL2KEEP, 6144, hn_xq+(2*HN_XQ), hn_xs+(2*HN_XS), q6hB
        MM4X4Q6K2 matmul_q6k_hB_pf2, PLDL2KEEP, 3072, hn_xq+(2*HN_XQ), hn_xs+(2*HN_XS), q6hB
        MM4X4Q6K2 matmul_q6k_hB_pf3, PLDL1STRM, 1536, hn_xq+(2*HN_XQ), hn_xs+(2*HN_XS), q6hB
        MM4X4Q6K2 matmul_q6k_hB_pf, PLDL1STRM, 1024, hn_xq+(2*HN_XQ), hn_xs+(2*HN_XS), q6hB
        MM4X4Q6K matmul_q6k_hC_a55, PLDL1KEEP, 512, hn_xq+(2*HN_XQ), hn_xs+(2*HN_XS)
        MM4X4Q6K matmul_q6k_hC_pf1, PLDL2KEEP, 6144, hn_xq+(2*HN_XQ), hn_xs+(2*HN_XS)
        MM4X4Q6K matmul_q6k_hC_pf2, PLDL2KEEP, 3072, hn_xq+(2*HN_XQ), hn_xs+(2*HN_XS)
        MM4X4Q6K matmul_q6k_hC_pf3, PLDL1STRM, 1536, hn_xq+(2*HN_XQ), hn_xs+(2*HN_XS)
        MM4X4Q6K matmul_q6k_hC_pf, PLDL1STRM, 1024, hn_xq+(2*HN_XQ), hn_xs+(2*HN_XS)

        .bss
        .balign 8
q6h2:   .skip   24                      // MM4X4Q6K2: the second output's, x's
q6hA:   .skip   24                      // and x scales' byte deltas (q6hA /
q6hB:   .skip   24                      // q6hB: mtp_trunk_nextn's pairs)
        .text

// matmul_q6k_4x4b_none: the batched prefill GEMM's place for Q6_K, which only
// the LM head has (computed by the GEMV): a trap, should anything call it
matmul_q6k_4x4b_none:
        brk     #0
