// ============================================================================
// matmuliq.s — IQ4_XS weights (the experts of Qwen4's unsloth GGUFs), on the
// 4-row layout of the Q4_K kernels (matmulq4.s), AArch64.
//
// asm IQ4_XS rows (scripts/export_gguf_q4.py): the K/2 code bytes in the
// order of the asm Q4_K rows (per pair of sub-blocks of 32, byte j = code j
// of the first | code j of the second << 4), then per 256 weights a 16-byte
// header: fp16 d, the 8 sub-blocks' signed scales sc_j (ls - 32, int8), 6
// zero bytes; w = d * sc_j * kv[code], kv the 16 int8 values of the IQ4_NL
// grid. repack_iq4xs_4x4: per group of 4 rows and super-block [64 B: sc_j of
// rows 0..3 as bytes [j][r] (j < 4, then j >= 4), fp16 d of rows 0..3,
// zeros][the 4 rows' codes as in repack_q4k_4x4] = 576 B, the 4 rows' bytes.
// The kernels are those of Q4_K with the codes looked up in kv (TBL) instead
// of taken as they are, and without the minimum: S_j = d_r * sc_j,r (rows in
// lanes) times the int32 sums of a sub-block times the x scale.
// ============================================================================
        .include "constants.s"
        .equ    PLDL1STRM, 1                    // prfm operations (as matmulq4.s)
        .equ    PLDL2KEEP, 2

        .text
        .global repack_iq4xs_4x4
        .global matmul_iq4xs_4x4_a55_x, matmul_iq4xs_4x4_pf1_x, matmul_iq4xs_4x4_pf2_x
        .global matmul_iq4xs_4x4_pf3_x, matmul_iq4xs_4x4_pf_x
        .global matmul_iq4xs_4x4_pf1_x2, matmul_iq4xs_4x4_pf2_x2, matmul_iq4xs_4x4_pf3_x2
        .global matmul_iq4xs_4x4_pf_x2
        .global matmul_iq4xs_4x4_a55, matmul_iq4xs_4x4_pf1, matmul_iq4xs_4x4_pf2
        .global matmul_iq4xs_4x4_pf3, matmul_iq4xs_4x4_pf
        .global matmul_iq4xs_4x4b_a55, matmul_iq4xs_4x4b_pf1, matmul_iq4xs_4x4b_pf2
        .global matmul_iq4xs_4x4b_pf3, matmul_iq4xs_4x4b_pf
        .global iq4_kv                  // the grid, also for gxtile.s's G8 tiles

        .macro  TRN4ST a, b, c, d       // as matmulq4.s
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

// void repack_iq4xs_4x4(const void *src x0, void *dst x1, uint64 M x2, uint64 K x3)
// K % 256 == 0, M % 4 == 0.
repack_iq4xs_4x4:
        lsr     x5, x3, #1
        add     x5, x5, x3, lsr #4      // row stride
        lsr     x6, x3, #8              // super-blocks per row
        lsr     x2, x2, #2              // 4-row groups
        lsr     x12, x3, #1             // offset of the headers in a row
        ADR_L   x17, iq4x_hdr_tbl
        ldp     q28, q29, [x17]
        ldr     q30, [x17, #32]
1:      cbz     x2, 4f
        add     x7, x0, x5
        add     x9, x7, x5
        add     x10, x9, x5
        mov     x11, x1
        mov     x13, #0                 // super-block
2:      cmp     x13, x6
        b.hs    3f
        add     x14, x12, x13, lsl #4
        ldr     q0, [x0, x14]
        ldr     q1, [x7, x14]
        ldr     q2, [x9, x14]
        ldr     q3, [x10, x14]
        tbl     v10.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v28.16b     // sc, j < 4
        tbl     v11.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v29.16b     // j >= 4
        tbl     v12.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v30.16b     // d of rows 0..3
        movi    v13.16b, #0
        stp     q10, q11, [x11], #32
        stp     q12, q13, [x11], #32
        lsl     x14, x13, #7            // its 4 packed groups of 32 bytes per row
        mov     x16, #4
5:      add     x15, x0, x14
        ldp     q0, q1, [x15]
        add     x15, x7, x14
        ldp     q2, q3, [x15]
        add     x15, x9, x14
        ldp     q4, q5, [x15]
        add     x15, x10, x14
        ldp     q6, q7, [x15]
        TRN4ST  v0, v2, v4, v6
        TRN4ST  v1, v3, v5, v7
        add     x14, x14, #32
        subs    x16, x16, #1
        b.ne    5b
        add     x13, x13, #1
        b       2b
3:      add     x0, x0, x5, lsl #2
        add     x1, x1, x5, lsl #2
        sub     x2, x2, #1
        b       1b
4:      ret

// IQ4X_S2 sc, lo: S_j = d * sc_j (f32, rows in lanes) of the two sub-blocks
// of a pair, whose 8 bytes [j][r] are the low (lo = 1) or high half of sc
// (v10 for j < 4, v11 for j >= 4) -> v20 / v21 for the low / high
// sub-block; d of rows 0..3 in v14.
        .macro  IQ4X_S2 sc, lo
        .if \lo
        sxtl    v21.8h, \sc\().8b
        .else
        sxtl2   v21.8h, \sc\().16b
        .endif
        sxtl    v20.4s, v21.4h
        sxtl2   v21.4s, v21.8h
        scvtf   v20.4s, v20.4s
        scvtf   v21.4s, v21.4s
        fmul    v20.4s, v20.4s, v14.4s
        fmul    v21.4s, v21.4s, v14.4s
        .endm

// ----------------------------------------------------------------------------
// void matmul_iq4xs_4x4_{a55,pf1,pf2,pf3,pf}(const void *Wr x0, float *out x1, uint64 K x2,
//                            uint64 r0 x3, uint64 r1 x4)
// GEMV on the IQ4_XS repack (x: q8_xq, q8_xs).
//   v0-7 k-groups   v8-9 values   v10-11 sc bytes   v14 d   v16-19 x of a pair
//   v20-21 S of the pair's sub-blocks   v24 acc   v25 0x0F   v27 x scales
//   v28 / v30 int sums of the low / high sub-block   v29 kv
// ----------------------------------------------------------------------------
        .macro  IQ4X_LO a, b, xr, l0, l1, acc
        and     v8.16b, \a\().16b, v25.16b
        and     v9.16b, \b\().16b, v25.16b
        tbl     v8.16b, {v29.16b}, v8.16b
        tbl     v9.16b, {v29.16b}, v9.16b
        sdot    \acc\().4s, v8.16b, \xr\().4b[\l0]
        sdot    \acc\().4s, v9.16b, \xr\().4b[\l1]
        .endm
        .macro  IQ4X_HI a, b, xr, l0, l1, acc
        ushr    v8.16b, \a\().16b, #4
        ushr    v9.16b, \b\().16b, #4
        tbl     v8.16b, {v29.16b}, v8.16b
        tbl     v9.16b, {v29.16b}, v9.16b
        sdot    \acc\().4s, v8.16b, \xr\().4b[\l0]
        sdot    \acc\().4s, v9.16b, \xr\().4b[\l1]
        .endm

        .macro  IQ4X_PAIR sc, lo, pfn, pfop, pfdist
        IQ4X_S2 \sc, \lo
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
        ldp     q16, q17, [x13], #32    // x of the low sub-block
        ldp     q18, q19, [x13], #32    // x of the high one
        movi    v28.4s, #0
        movi    v30.4s, #0
        IQ4X_LO v0, v1, v16, 0, 1, v28
        IQ4X_LO v2, v3, v16, 2, 3, v28
        IQ4X_LO v4, v5, v17, 0, 1, v28
        IQ4X_LO v6, v7, v17, 2, 3, v28
        IQ4X_HI v0, v1, v18, 0, 1, v30
        IQ4X_HI v2, v3, v18, 2, 3, v30
        IQ4X_HI v4, v5, v19, 0, 1, v30
        IQ4X_HI v6, v7, v19, 2, 3, v30
        ldr     d27, [x16], #8          // x scales of the two sub-blocks
        scvtf   v28.4s, v28.4s
        scvtf   v30.4s, v30.4s
        fmul    v20.4s, v20.4s, v27.s[0]
        fmul    v21.4s, v21.4s, v27.s[1]
        .if \pfn
        prfm    #\pfop, [x11, #\pfdist]
        .if \pfn > 1
        prfm    #\pfop, [x11, #(\pfdist + 64)]
        .endif
        .endif
        fmla    v24.4s, v28.4s, v20.4s
        fmla    v24.4s, v30.4s, v21.4s
        .endm

        .macro MM4X4IQ4 name, pfn, pfop, pfdist
\name:
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
\name\()_x:                    // x14, x15: x's int8 values and scales
        cmp     x4, x3                  // (moe_few: a token's own x)
        b.ls    9f
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4      // row stride
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x7, x2, #8              // super-blocks
        movi    v25.16b, #0x0F
        ADR_L   x9, iq4_kv
        ldr     q29, [x9]
1:      mov     x11, x10
        mov     x13, x14
        mov     x16, x15
        movi    v24.4s, #0
        mov     x17, x7
2:      ld1     {v10.16b, v11.16b, v12.16b, v13.16b}, [x11], #64
        fcvtl   v14.4s, v12.4h          // d of rows 0..3
        IQ4X_PAIR v10, 1, \pfn, \pfop, \pfdist  // sub-blocks 0, 1
        IQ4X_PAIR v10, 0, \pfn, \pfop, \pfdist  // 2, 3
        IQ4X_PAIR v11, 1, \pfn, \pfop, \pfdist  // 4, 5
        IQ4X_PAIR v11, 0, \pfn, \pfop, \pfdist  // 6, 7
        subs    x17, x17, #1
        b.ne    2b
        str     q24, [x1], #16          // rows 4g .. 4g+3
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      ret
        .endm

        MM4X4IQ4 matmul_iq4xs_4x4_a55, 2, PLDL2KEEP, 3072
        MM4X4IQ4 matmul_iq4xs_4x4_pf1, 2, PLDL2KEEP, 6144
        MM4X4IQ4 matmul_iq4xs_4x4_pf2, 2, PLDL2KEEP, 3072
        MM4X4IQ4 matmul_iq4xs_4x4_pf3, 2, PLDL1STRM, 1536
        MM4X4IQ4 matmul_iq4xs_4x4_pf, 2, PLDL1STRM, PF4

// ----------------------------------------------------------------------------
// matmul_iq4xs_4x4_{pf1,pf2,pf3,pf}_x2: MM4X4IQ4's _x entry for two x at once
// (moe_few's gate/up of an expert two tokens chose; the arguments as for
// matmul_q4k_4x4_*_x2 but no sums: x9, x18, x5 the second x's, its scales'
// and its output's deltas). The low halves of the codes first, then the high
// ones, for both x (integer sums); per x every float step is MM4X4IQ4's in its
// order, so both outputs are its own bit for bit. v16, v17 / v18, v19 the x
// halves, v22 / v23 the second x's sums, v26 its accumulator, v31 its scales,
// v12 / v13 S times the x scales; x19, x20 saved.
// ----------------------------------------------------------------------------
        .macro  IQ4X_LO2 a, b, xa, xb, l0, l1
        and     v8.16b, \a\().16b, v25.16b
        and     v9.16b, \b\().16b, v25.16b
        tbl     v8.16b, {v29.16b}, v8.16b
        tbl     v9.16b, {v29.16b}, v9.16b
        sdot    v28.4s, v8.16b, \xa\().4b[\l0]
        sdot    v28.4s, v9.16b, \xa\().4b[\l1]
        sdot    v22.4s, v8.16b, \xb\().4b[\l0]
        sdot    v22.4s, v9.16b, \xb\().4b[\l1]
        .endm
        .macro  IQ4X_HI2 a, b, xa, xb, l0, l1
        ushr    v8.16b, \a\().16b, #4
        ushr    v9.16b, \b\().16b, #4
        tbl     v8.16b, {v29.16b}, v8.16b
        tbl     v9.16b, {v29.16b}, v9.16b
        sdot    v30.4s, v8.16b, \xa\().4b[\l0]
        sdot    v30.4s, v9.16b, \xa\().4b[\l1]
        sdot    v23.4s, v8.16b, \xb\().4b[\l0]
        sdot    v23.4s, v9.16b, \xb\().4b[\l1]
        .endm

        .macro  IQ4X_PAIR2 sc, lo, pfn, pfop, pfdist
        IQ4X_S2 \sc, \lo
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
        add     x20, x13, x9
        ldp     q16, q17, [x13], #32    // the first x of the low sub-block
        ldp     q18, q19, [x20]         // the second's
        movi    v28.4s, #0
        movi    v30.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        IQ4X_LO2 v0, v1, v16, v18, 0, 1
        IQ4X_LO2 v2, v3, v16, v18, 2, 3
        IQ4X_LO2 v4, v5, v17, v19, 0, 1
        IQ4X_LO2 v6, v7, v17, v19, 2, 3
        add     x20, x13, x9
        ldp     q16, q17, [x13], #32    // the first x of the high sub-block
        ldp     q18, q19, [x20]         // the second's
        IQ4X_HI2 v0, v1, v16, v18, 0, 1
        IQ4X_HI2 v2, v3, v16, v18, 2, 3
        IQ4X_HI2 v4, v5, v17, v19, 0, 1
        IQ4X_HI2 v6, v7, v17, v19, 2, 3
        ldr     d31, [x16, x18]         // the second x's scales
        ldr     d27, [x16], #8          // the first's
        scvtf   v28.4s, v28.4s
        scvtf   v30.4s, v30.4s
        scvtf   v22.4s, v22.4s
        scvtf   v23.4s, v23.4s
        fmul    v12.4s, v20.4s, v27.s[0]
        fmul    v13.4s, v21.4s, v27.s[1]
        .if \pfn
        prfm    #\pfop, [x11, #\pfdist]
        .if \pfn > 1
        prfm    #\pfop, [x11, #(\pfdist + 64)]
        .endif
        .endif
        fmla    v24.4s, v28.4s, v12.4s
        fmla    v24.4s, v30.4s, v13.4s
        fmul    v12.4s, v20.4s, v31.s[0]
        fmul    v13.4s, v21.4s, v31.s[1]
        fmla    v26.4s, v22.4s, v12.4s
        fmla    v26.4s, v23.4s, v13.4s
        .endm

        .macro MM4X4IQ42 name, pfn, pfop, pfdist
\name\()_x2:
        stp     x19, x20, [sp, #-16]!
        cmp     x4, x3
        b.ls    9f
        lsr     x19, x2, #1
        add     x19, x19, x2, lsr #4    // row stride
        lsl     x6, x19, #2             // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        add     x19, x1, x5             // the second output
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x7, x2, #8              // super-blocks
        movi    v25.16b, #0x0F
        ADR_L   x20, iq4_kv
        ldr     q29, [x20]
1:      mov     x11, x10
        mov     x13, x14
        mov     x16, x15
        movi    v24.4s, #0
        movi    v26.4s, #0
        mov     x17, x7
2:      ld1     {v10.16b, v11.16b, v12.16b, v13.16b}, [x11], #64
        fcvtl   v14.4s, v12.4h          // d of rows 0..3
        IQ4X_PAIR2 v10, 1, \pfn, \pfop, \pfdist   // sub-blocks 0, 1
        IQ4X_PAIR2 v10, 0, \pfn, \pfop, \pfdist   // 2, 3
        IQ4X_PAIR2 v11, 1, \pfn, \pfop, \pfdist   // 4, 5
        IQ4X_PAIR2 v11, 0, \pfn, \pfop, \pfdist   // 6, 7
        subs    x17, x17, #1
        b.ne    2b
        str     q24, [x1], #16          // rows 4g .. 4g+3
        str     q26, [x19], #16
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      ldp     x19, x20, [sp], #16
        ret
        .endm

        MM4X4IQ42 matmul_iq4xs_4x4_pf1, 2, PLDL2KEEP, 6144
        MM4X4IQ42 matmul_iq4xs_4x4_pf2, 2, PLDL2KEEP, 3072
        MM4X4IQ42 matmul_iq4xs_4x4_pf3, 2, PLDL1STRM, 1536
        MM4X4IQ42 matmul_iq4xs_4x4_pf, 2, PLDL1STRM, 1024

// ----------------------------------------------------------------------------
// Batched prefill GEMM on the IQ4_XS repack, 4 rows x 4 tokens, as
// MM4X4BQ4K: per sub-block the k-group vectors are read and looked up once
// for four tokens; the headers of a 4-row group are decoded once for all
// token passes into a stack table of S_j (128 bytes per super-block, the
// products of the GEMV, so the outputs keep its bits).
//   v0-1 k-group vector and values   v2-9 x of tokens A-D   v10-14 header
//   v16-19 int sums   v20-23 acc of tokens A-D   v24 S of the sub-block
//   v26 0x0F   v28 x scale   v29 temporary   v31 kv
// ----------------------------------------------------------------------------
        .macro  IQ4XBKG off, lane, xa, xb, xc, xd, hi
        ldr     q0, [x11, #\off]
        .if \hi
        ushr    v1.16b, v0.16b, #4
        .else
        and     v1.16b, v0.16b, v26.16b
        .endif
        tbl     v1.16b, {v31.16b}, v1.16b
        sdot    v16.4s, v1.16b, \xa\().4b[\lane]
        sdot    v17.4s, v1.16b, \xb\().4b[\lane]
        sdot    v18.4s, v1.16b, \xc\().4b[\lane]
        sdot    v19.4s, v1.16b, \xd\().4b[\lane]
        .endm

        .macro  IQ4XB_TOK xs, sum, acc
        ldr     s28, [\xs], #4          // the token's x scale of the block
        fmul    v29.4s, v24.4s, v28.s[0]
        fmla    \acc\().4s, \sum\().4s, v29.4s
        .endm

        .macro  IQ4XBSUB hi
        ldr     q24, [x0], #16
        ldp     q2, q3, [x13], #32
        ldp     q4, q5, [x23], #32
        ldp     q6, q7, [x24], #32
        ldp     q8, q9, [x25], #32
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        IQ4XBKG 0,   0, v2, v4, v6, v8, \hi
        IQ4XBKG 16,  1, v2, v4, v6, v8, \hi
        IQ4XBKG 32,  2, v2, v4, v6, v8, \hi
        IQ4XBKG 48,  3, v2, v4, v6, v8, \hi
        IQ4XBKG 64,  0, v3, v5, v7, v9, \hi
        IQ4XBKG 80,  1, v3, v5, v7, v9, \hi
        IQ4XBKG 96,  2, v3, v5, v7, v9, \hi
        IQ4XBKG 112, 3, v3, v5, v7, v9, \hi
        scvtf   v16.4s, v16.4s
        scvtf   v17.4s, v17.4s
        scvtf   v18.4s, v18.4s
        scvtf   v19.4s, v19.4s
        IQ4XB_TOK x16, v16, v20
        IQ4XB_TOK x26, v17, v21
        IQ4XB_TOK x27, v18, v22
        IQ4XB_TOK x28, v19, v23
        .endm

        .macro MM4X4BIQ4 name, pfn, pfop, pfdist
\name:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        sub     sp, sp, #(Q8_MAX_K / 256 * 128)    // table of S_j
        cmp     x4, x3
        b.ls    9f
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4      // row stride
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2      // out of token 0, first row
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x12, x2, #8             // super-blocks
        ADR_L   x19, g_mm_b
        ldr     x19, [x19]
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
        ADR_L   x9, iq4_kv
        ldr     q31, [x9]
        movi    v26.16b, #0x0F
1:      mov     x11, x10                // the group's headers -> table
        mov     x3, sp
        mov     x17, x12
4:      ld1     {v10.16b, v11.16b, v12.16b, v13.16b}, [x11], #64
        fcvtl   v14.4s, v12.4h
        add     x11, x11, #512          // past the super-block's codes
        IQ4X_S2 v10, 1
        stp     q20, q21, [x3], #32     // S_j of sub-blocks 0, 1
        IQ4X_S2 v10, 0
        stp     q20, q21, [x3], #32
        IQ4X_S2 v11, 1
        stp     q20, q21, [x3], #32
        IQ4X_S2 v11, 0
        stp     q20, q21, [x3], #32
        subs    x17, x17, #1
        b.ne    4b
        ADR_L   x14, q8b_xq             // token A slots
        ADR_L   x15, q8b_xs
        mov     x21, x1                 // out of token A
        mov     x22, x19                // tokens left
2:      mov     x7, #XQ_STRIDE          // slots of tokens B, C, D: A + 1, 2, 3,
        mov     x8, #XS_STRIDE          // or A itself past the last token
        cmp     x22, #2
        csel    x23, x7, xzr, hs
        csel    x26, x8, xzr, hs
        cmp     x22, #3
        lsl     x24, x7, #1
        lsl     x27, x8, #1
        csel    x24, x24, xzr, hs
        csel    x27, x27, xzr, hs
        cmp     x22, #4
        add     x25, x7, x7, lsl #1
        add     x28, x8, x8, lsl #1
        csel    x25, x25, xzr, hs
        csel    x28, x28, xzr, hs
        add     x23, x14, x23
        add     x24, x14, x24
        add     x25, x14, x25
        add     x26, x15, x26
        add     x27, x15, x27
        add     x28, x15, x28
        mov     x13, x14
        mov     x16, x15
        mov     x11, x10                // weights
        mov     x0, sp                  // S_j of the group
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        mov     x17, x12
3:      add     x11, x11, #64           // past the headers
        IQ4XBSUB 0                      // sub-block 0: low codes of pair 0
        IQ4XBSUB 1                      // 1: high codes of pair 0
        add     x11, x11, #128
        IQ4XBSUB 0                      // 2, 3: pair 1
        IQ4XBSUB 1
        add     x11, x11, #128
        IQ4XBSUB 0                      // 4, 5
        IQ4XBSUB 1
        add     x11, x11, #128
        IQ4XBSUB 0                      // 6, 7
        IQ4XBSUB 1
        add     x11, x11, #128
        .if \pfn
        prfm    #\pfop, [x11, #\pfdist]
        .if \pfn > 1
        prfm    #\pfop, [x11, #(\pfdist + 64)]
        .endif
        .endif
        subs    x17, x17, #1
        b.ne    3b
        str     q20, [x21]              // rows 4g .. 4g+3 of tokens A-D
        cmp     x22, #2
        b.lo    5f
        str     q21, [x21, x20]
        cmp     x22, #3
        b.lo    5f
        add     x7, x21, x20, lsl #1
        str     q22, [x7]
        cmp     x22, #4
        b.lo    5f
        add     x7, x7, x20
        str     q23, [x7]
        add     x21, x7, x20            // out of the next token A
        mov     x7, #XQ_STRIDE
        add     x14, x14, x7, lsl #2
        mov     x8, #XS_STRIDE
        add     x15, x15, x8, lsl #2
        subs    x22, x22, #4
        b.ne    2b
5:      add     x1, x1, #16
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      add     sp, sp, #(Q8_MAX_K / 256 * 128)
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .endm

        MM4X4BIQ4 matmul_iq4xs_4x4b_a55, 2, PLDL2KEEP, 6144
        MM4X4BIQ4 matmul_iq4xs_4x4b_pf1, 2, PLDL2KEEP, 12288
        MM4X4BIQ4 matmul_iq4xs_4x4b_pf2, 2, PLDL2KEEP, 6144
        MM4X4BIQ4 matmul_iq4xs_4x4b_pf3, 2, PLDL2KEEP, 4096
        MM4X4BIQ4 matmul_iq4xs_4x4b_pf, 2, PLDL2KEEP, 3072

// matmul_iq4xs_4x4b_u*, the A76's for more than 4 tokens: matmulgn.s

        .section .rodata
        .p2align 4
iq4_kv: .byte   -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
// repack_iq4xs_4x4's header: sc bytes [j][r] (j < 4, then j >= 4) from byte
// 2 + j of row r's header, then d of rows 0..3 (bytes 0, 1 of each), zeros
iq4x_hdr_tbl:
        .byte   2, 18, 34, 50, 3, 19, 35, 51, 4, 20, 36, 52, 5, 21, 37, 53
        .byte   6, 22, 38, 54, 7, 23, 39, 55, 8, 24, 40, 56, 9, 25, 41, 57
        .byte   0, 1, 16, 17, 32, 33, 48, 49, 255, 255, 255, 255, 255, 255, 255, 255
