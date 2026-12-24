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
        .global matmul_q6k_4x4_pf3, matmul_q6k_4x4_pf, matmul_q6k_4x4b_none, matmul_q6k_4x4_x
        .global lmh_call, matmul_q6k_file, lf_order
        .global matmul_q6k_4x4_2x_a55, matmul_q6k_4x4_2x_pf1, matmul_q6k_4x4_2x_pf2
        .global matmul_q6k_4x4_2x_pf3, matmul_q6k_4x4_2x_pf, q6h2
        .global matmul_q6k_h3_a55, matmul_q6k_h3_pf1, matmul_q6k_h3_pf2, matmul_q6k_h3_pf3
        .global matmul_q6k_h3_pf, matmul_q6k_h4_a55, matmul_q6k_h4_pf1, matmul_q6k_h4_pf2
        .global matmul_q6k_h4_pf3, matmul_q6k_h4_pf
        .global matmul_q6k_h1_a55, matmul_q6k_h1_pf1, matmul_q6k_h1_pf2, matmul_q6k_h1_pf3
        .global matmul_q6k_h1_pf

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
// halves, x \xb). Q6C4 makes the codes. v25 = 0x0F, v26 = 0x30, v29 = 32;
// clobbers v3-v6.
        .macro  Q6PAIR lo0, lo1, h, xa, xb, la, lb, acca, accb
        Q6C4    \lo0, \lo1, \h
        sdot    \acca\().4s, v3.16b, \xa\().4b[\la]
        sdot    \accb\().4s, v4.16b, \xb\().4b[\la]
        sdot    \acca\().4s, v5.16b, \xa\().4b[\lb]
        sdot    \accb\().4s, v6.16b, \xb\().4b[\lb]
        .endm

// Q6C4 lo0, lo1, h: the 4 code vectors of a pair of k-groups, minus 32: v3 =
// 2P's first halves (\lo0's low bits, \h's bits 0-1 above them), v4 its second
// halves (\lo0's high bits, bits 2-3), v5 2P + 1's first halves (\lo1's low
// bits, bits 4-5), v6 its second halves (\lo1's high bits, bits 6-7): the high
// bits masked into place, the low ones inserted (BIT) or added (USRA) under
// them. v25 = 0x0F, v26 = 0x30, v29 = 32.
        .macro  Q6C4 lo0, lo1, h
        shl     v3.16b, \h\().16b, #4
        and     v3.16b, v3.16b, v26.16b
        bit     v3.16b, \lo0\().16b, v25.16b
        shl     v4.16b, \h\().16b, #2
        and     v4.16b, v4.16b, v26.16b
        usra    v4.16b, \lo0\().16b, #4
        and     v5.16b, \h\().16b, v26.16b
        bit     v5.16b, \lo1\().16b, v25.16b
        ushr    v6.16b, \h\().16b, #2
        and     v6.16b, v6.16b, v26.16b
        usra    v6.16b, \lo1\().16b, #4
        sub     v3.16b, v3.16b, v29.16b
        sub     v4.16b, v4.16b, v29.16b
        sub     v5.16b, v5.16b, v29.16b
        sub     v6.16b, v6.16b, v29.16b
        .endm

// ----------------------------------------------------------------------------
// void matmul_q6k_4x4_{a55,pf1,pf2,pf3,pf}(const void *Wr x0, float *out x1,
//                            uint64 K x2, uint64 r0 x3, uint64 r1 x4)
// GEMV on the Q6_K repack (x: q8_xq, q8_xs), rows r0 .. r1 - 1 (multiples of
// 4). Registers: v0-v2 low bits / high bits of a pair, v3-v6 codes, v8-v11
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
        .ifnc   \xq, x14               // (or given there)
        ADR_L   x14, \xq
        ADR_L   x15, \xs
        .endif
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
        MM4X4Q6K matmul_q6k_4x4_pf, PLDL1STRM, PF4
        MM4X4Q6K matmul_q6k_4x4_x, PLDL1KEEP, 512, x14, x15    // heads.s

// LF_ORDER src, dst, n: n (a multiple of 64) bytes of an x at x\src to x\dst in
// lf_rows's order (of 64: 0-3, 8-11, 16-19, 24-27, then 4-7, 12-15, 20-23, 28-31,
// the same of the second 32); in place too. Both go on; clobbers x\n, v0-v7.
        .macro  LF_ORDER src, dst, n
77:     ldp     q0, q1, [x\src], #32
        ldp     q2, q3, [x\src], #32
        uzp1    v4.4s, v0.4s, v1.4s
        uzp2    v5.4s, v0.4s, v1.4s
        uzp1    v6.4s, v2.4s, v3.4s
        uzp2    v7.4s, v2.4s, v3.4s
        stp     q4, q5, [x\dst], #32
        stp     q6, q7, [x\dst], #32
        subs    x\n, x\n, #64
        b.hi    77b
        .endm

// ----------------------------------------------------------------------------
// The LM head without a repacked copy (g_lmh_late: lmh_settle in transformer.s):
// its logits straight from the asm Q6_K rows of the file, 4 rows (a group) at a
// time: their codes unpacked into bytes once (LF_UNP), then each x over them.
// Every int32 sum and every float step of a row is that of MM4X4Q6K: the same
// logits bit for bit.
//
// The unpacked codes of 64 weights keep the order in which UZP and three shifts
// bring their two parts together, 4 vectors: weights 0-3, 8-11, 16-19, 24-27;
// 4-7, 12-15, 20-23, 28-31; the same of the second 32. An x is put into this
// order first (lf_order). So the SDOTs of the first two vectors add into one
// sum with sub-block 0 in lanes 0, 1 and sub-block 1 in lanes 2, 3, those of the
// last two into one with 2 and 3, and an ADDP makes the four sums.
//
// lmh_call: the head's rows r0 x3 .. r1 x4 - 1 (multiples of 4) by the kernel
// x16 of this file on the copy, its other arguments as it takes them; without a
// copy the same logits by lf_rows. x17: whose x the kernel takes (LMX_*, constants.s).
// matmul_q6k_file: the pool's GEMV of the whole head without a copy (KT_LMH_FILE)
// ----------------------------------------------------------------------------
        .equ    LF_A, 24                // an x of lf_rows: { int8 *x, f32 *its scales, f32 *out }
        .equ    LC_SZ, (16 + 4 * LF_A)
lmh_call:
        ADR_L   x9, g_lmh_late
        ldr     x9, [x9]
        cbnz    x9, lmh_file
        ADR_L   x9, g_lmh_ptr
        ldr     x0, [x9]
        ADR_L   x9, g_mm_delta
        ldr     x9, [x9]
        add     x0, x0, x9
        br      x16
matmul_q6k_file:
        mov     x17, #LMX_Q8
lmh_file:
        stp     x29, x30, [sp, #-LC_SZ]!
        mov     x29, sp
        lsl     x9, x3, #2              // out[r0] of each x
        add     x1, x1, x9
        add     x5, x5, x9
        add     x6, x6, x9
        add     x7, x7, x9
        cbz     x17, 1f
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
        cmp     x17, #LMX_Q8B
        b.hi    2f
        b.lo    1f
        ADR_L   x9, q6h2                // the deltas of the second output, x
        ldp     x10, x11, [x9]
        ldr     x12, [x9, #16]
        add     x5, x1, x10
        add     x11, x14, x11
        add     x12, x15, x12
        stp     x11, x12, [sp, #(16 + LF_A)]
        str     x5, [sp, #(16 + LF_A + 16)]
1:      stp     x14, x15, [sp, #16]
        str     x1, [sp, #32]
        mov     x2, #1
        cmp     x17, #LMX_Q8B
        cinc    x2, x2, eq
        b       4f
2:      ADR_L   x14, hn_xq
        ADR_L   x15, hn_xs
        cmp     x17, #LMX_HN5
        b.eq    3f
        add     x10, x14, #HN_XQ
        add     x11, x15, #HN_XS
        stp     x14, x15, [sp, #16]
        str     x1, [sp, #32]
        stp     x10, x11, [sp, #(16 + LF_A)]
        str     x5, [sp, #(16 + LF_A + 16)]
        add     x10, x10, #HN_XQ
        add     x11, x11, #HN_XS
        stp     x10, x11, [sp, #(16 + 2 * LF_A)]
        str     x6, [sp, #(16 + 2 * LF_A + 16)]
        add     x10, x10, #HN_XQ
        add     x11, x11, #HN_XS
        stp     x10, x11, [sp, #(16 + 3 * LF_A)]
        str     x7, [sp, #(16 + 3 * LF_A + 16)]
        mov     x2, x17
        b       4f
3:      mov     x9, #(4 * HN_XQ)
        add     x14, x14, x9
        add     x15, x15, #(4 * HN_XS)
        mov     x17, #LMX_Q8
        b       1b
4:      mov     x0, x3
        mov     x1, x4
        add     x3, sp, #16
        cbz     x17, 6f
        ADR_L   x9, g_ctx               // the x in lf_order's order, on the stack
        ldr     x10, [x9, #CTX_DIM]
        mul     x9, x2, x10
        sub     sp, sp, x9
        mov     x11, sp
        mov     x12, x3
        mov     x13, x2
5:      ldr     x14, [x12]
        str     x11, [x12], #LF_A
        mov     x15, x10
        LF_ORDER 14, 11, 15
        subs    x13, x13, #1
        b.ne    5b
6:      bl      lf_rows
        mov     sp, x29
        ldp     x29, x30, [sp], #LC_SZ
        ret

// void lf_order(int8 *x x0, uint64 K x1): x put in lf_rows's order. Leaf.
lf_order:
        mov     x2, x0
        LF_ORDER 0, 2, 1
        ret

// LF_UNP lo, hi: 64 codes of a row (32 bytes of low bits at x\lo, 16 of high
// ones at x\hi, both go on), minus 32, to x13. v25 = 0x0F, v26 = 0x30, v27 = 32;
// clobbers v0-v7, v16.
        .macro  LF_UNP lo, hi
        ldp     q0, q1, [x\lo], #32
        ldr     q2, [x\hi], #16
        uzp1    v3.4s, v0.4s, v1.4s     // weights 0-3, 8-11, .. | 32 + them << 4
        uzp2    v4.4s, v0.4s, v1.4s     // 4-7, 12-15, .. | 32 + them << 4
        shl     v5.16b, v2.16b, #4      // the high bits into place
        shl     v6.16b, v2.16b, #2
        ushr    v16.16b, v2.16b, #2
        and     v5.16b, v5.16b, v26.16b
        and     v6.16b, v6.16b, v26.16b
        and     v7.16b, v2.16b, v26.16b
        and     v16.16b, v16.16b, v26.16b
        bit     v5.16b, v3.16b, v25.16b // the low ones under them
        usra    v6.16b, v3.16b, #4
        bit     v7.16b, v4.16b, v25.16b
        usra    v16.16b, v4.16b, #4
        sub     v5.16b, v5.16b, v27.16b
        sub     v7.16b, v7.16b, v27.16b
        sub     v6.16b, v6.16b, v27.16b
        sub     v16.16b, v16.16b, v27.16b
        stp     q5, q7, [x13], #32
        stp     q6, q16, [x13], #32
        .endm

// LF_SC hp, r: the header of row r at x\hp (goes on): its 16 scales as int32 to
// x13, 4 a line of 64 bytes, and d into v7. Clobbers v0-v6.
        .macro  LF_SC hp, r
        ldr     q0, [x\hp], #16
        ld1     {v7.h}[\r], [x\hp], #2
        sxtl    v1.8h, v0.8b
        sxtl2   v2.8h, v0.16b
        sxtl    v3.4s, v1.4h
        sxtl2   v4.4s, v1.8h
        sxtl    v5.4s, v2.4h
        sxtl2   v6.4s, v2.8h
        str     q3, [x13, #(16 * \r)]
        str     q4, [x13, #(16 * \r + 64)]
        str     q5, [x13, #(16 * \r + 128)]
        str     q6, [x13, #(16 * \r + 192)]
        .endm

// LF_DOT acc: the 64 codes at x5 (goes on) with x in v16-v19: the four
// sub-blocks' sums times their scales (at x6, goes on) into v\acc. Clobbers
// v0-v4, v28.
        .macro  LF_DOT acc
        ldp     q0, q1, [x5], #32
        ldp     q2, q3, [x5], #32
        movi    v\acc\().4s, #0
        movi    v28.4s, #0
        ldr     q4, [x6], #16
        sdot    v\acc\().4s, v0.16b, v16.16b
        sdot    v28.4s, v2.16b, v18.16b
        sdot    v\acc\().4s, v1.16b, v17.16b
        sdot    v28.4s, v3.16b, v19.16b
        addp    v\acc\().4s, v\acc\().4s, v28.4s
        mul     v\acc\().4s, v\acc\().4s, v4.4s
        .endm

// void lf_rows(uint64 r0 x0, uint64 r1 x1, uint64 m x2, const void *a x3): the
// logits of the head's rows r0 .. r1 - 1 for m x, each { x in lf_order's order,
// its scales, out[r0] } at a. On the stack 5 K + K / 16 bytes: the group's
// codes, scales and d. While a group is unpacked, the lines of the one after the
// next are asked for (on the RK3588's four A76, half of Qwen4's head: one x
// 18.3 ms, with the next one's into L1 17.7; 4 x 18.8 against 22.3; the copy 8.8
// and 13.5; 648 groups here and there 0.66 against 0.31). v8-v15 stay as they are.
lf_rows:
        cmp     x0, x1
        b.hs    9f
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_DIM]     // K
        lsr     x21, x19, #8            // super-blocks a row
        mov     x9, #210
        mul     x22, x21, x9            // bytes a row
        ADR_L   x9, g_lmh_ptr
        ldr     x9, [x9]
        madd    x20, x0, x22, x9        // the group
        sub     x23, x1, x0
        lsr     x23, x23, #2            // groups
        mov     x24, x2
        mov     x25, x3
        mov     x26, #0                 // bytes of each output
        sub     x9, sp, x19, lsl #2
        sub     x9, x9, x19
        sub     x9, x9, x19, lsr #4
        and     sp, x9, #~63
        movi    v25.16b, #0x0F
        movi    v26.16b, #0x30
        movi    v27.16b, #32
        mov     x9, x20                 // the first group's lines
        add     x10, x20, x22, lsl #2
0:      prfm    pldl1keep, [x9]
        add     x9, x9, #64
        cmp     x9, x10
        b.lo    0b
1:      mov     x5, x20                 // the rows' low bits
        add     x6, x5, x22
        add     x7, x6, x22
        add     x8, x7, x22
        add     x9, x5, x19, lsr #1     // their high bits
        add     x10, x6, x19, lsr #1
        add     x11, x7, x19, lsr #1
        add     x12, x8, x19, lsr #1
        mov     x13, sp
        add     x14, x20, x22, lsl #3   // the group after the next (none: this
        cmp     x23, #2                 // one again)
        csel    x14, x14, x20, hi
        lsr     x15, x19, #6
2:      prfm    pldl2keep, [x14]        // 4 rows of 64 weights: 210 bytes
        prfm    pldl2keep, [x14, #64]
        prfm    pldl2keep, [x14, #128]
        prfm    pldl2keep, [x14, #192]
        add     x14, x14, #210
        LF_UNP  5, 9
        LF_UNP  6, 10
        LF_UNP  7, 11
        LF_UNP  8, 12
        subs    x15, x15, #1
        b.ne    2b
        add     x14, x13, x19           // d, after the scales; the headers follow
        mov     x15, x21                // the high bits
3:      LF_SC   9, 0
        LF_SC   10, 1
        LF_SC   11, 2
        LF_SC   12, 3
        fcvtl   v7.4s, v7.4h
        str     q7, [x14], #16
        add     x13, x13, #256
        subs    x15, x15, #1
        b.ne    3b
        mov     x15, x24                // each x
        mov     x16, x25
4:      ldp     x8, x9, [x16], #16
        ldr     x12, [x16], #8
        mov     x5, sp
        add     x6, sp, x19, lsl #2
        add     x7, x6, x19
        movi    v24.4s, #0
        mov     x10, x21
5:      ldr     q31, [x7], #16          // d of rows 0..3
        mov     x11, #4
6:      ldp     q16, q17, [x8], #32
        ldp     q18, q19, [x8], #32
        LF_DOT  20
        LF_DOT  21
        LF_DOT  22
        LF_DOT  23
        addp    v20.4s, v20.4s, v21.4s  // the two blocks of 32, rows 0, 1
        addp    v22.4s, v22.4s, v23.4s  // rows 2, 3
        ldr     d30, [x9], #8           // the blocks' x scales
        uzp1    v21.4s, v20.4s, v22.4s
        uzp2    v23.4s, v20.4s, v22.4s
        scvtf   v21.4s, v21.4s
        scvtf   v23.4s, v23.4s
        fmul    v28.4s, v31.4s, v30.s[0]
        fmul    v29.4s, v31.4s, v30.s[1]
        fmla    v24.4s, v21.4s, v28.4s
        fmla    v24.4s, v23.4s, v29.4s
        subs    x11, x11, #1
        b.ne    6b
        subs    x10, x10, #1
        b.ne    5b
        str     q24, [x12, x26]
        subs    x15, x15, #1
        b.ne    4b
        add     x26, x26, #16
        add     x20, x20, x22, lsl #2
        subs    x23, x23, #1
        b.ne    1b
        mov     sp, x29
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
9:      ret

// Q6PAIR2: Q6PAIR with a second x (\ya, \yb, its sums \accc, \accd): each code
// unpacked once (Q6C4). v25 = 0x0F, v26 = 0x30, v29 = 32; clobbers v3-v6.
        .macro  Q6PAIR2 lo0, lo1, h, xa, xb, ya, yb, la, lb, acca, accb, accc, accd
        Q6C4    \lo0, \lo1, \h
        sdot    \acca\().4s, v3.16b, \xa\().4b[\la]
        sdot    \accb\().4s, v4.16b, \xb\().4b[\la]
        sdot    \accc\().4s, v3.16b, \ya\().4b[\la]
        sdot    \accd\().4s, v4.16b, \yb\().4b[\la]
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
// trunk's two heads of a --mtp-spec pass). Registers: v8-v11 the second x of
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


// Q6UNP: the codes of k-groups 2P (low bits v0) and 2P + 1 (v1) from their high
// bits v2, minus 32: v3 = 2P's first halves, v4 its second halves, v5 2P + 1's
// first halves, v2 its second halves (the values of Q6PAIR's v3 / v4 / v5 / v6).
// v29 = 0x0F, v30 = 0x30, v31 = 32.
        .macro  Q6UNP
        and     v5.16b, v2.16b, v30.16b         // 2P + 1, first halves: bits 4-5
        bit     v5.16b, v1.16b, v29.16b         // and the low bits
        shl     v3.16b, v2.16b, #4              // 2P, first halves: bits 0-1
        and     v3.16b, v3.16b, v30.16b
        bit     v3.16b, v0.16b, v29.16b
        shl     v4.16b, v2.16b, #2              // 2P, second halves: bits 2-3
        and     v4.16b, v4.16b, v30.16b
        usra    v4.16b, v0.16b, #4
        ushr    v2.16b, v2.16b, #2              // 2P + 1, second halves: bits 6-7
        and     v2.16b, v2.16b, v30.16b
        usra    v2.16b, v1.16b, #4
        sub     v3.16b, v3.16b, v31.16b
        sub     v4.16b, v4.16b, v31.16b
        sub     v5.16b, v5.16b, v31.16b
        sub     v2.16b, v2.16b, v31.16b
        .endm

// Q6XD sa, sb, i, la, lb, off: the SDOTs of x i (hn_xq + i HN_XQ, x13 its 64
// weights) with the codes of Q6UNP: its 16 bytes at off (first halves, lanes
// la / lb) and off + 32 (second halves) into the sums \sa / \sb
        .macro  Q6XD sa, sb, i, la, lb, off
        ldr     q6, [x13, #(\i * HN_XQ + \off)]
        ldr     q7, [x13, #(\i * HN_XQ + \off + 32)]
        sdot    \sa\().4s, v3.16b, v6.4b[\la]
        sdot    \sb\().4s, v4.16b, v7.4b[\la]
        sdot    \sa\().4s, v5.16b, v6.4b[\lb]
        sdot    \sb\().4s, v2.16b, v7.4b[\lb]
        .endm

// Q6PN p, la, lb, off, nx: pair p of k-groups (low bits at 32 p, high bits at
// 128 + 16 p of the step's 192 bytes at x11) for the nx x
        .macro  Q6PN p, la, lb, off, nx
        ldp     q0, q1, [x11, #(32 * \p)]
        ldr     q2, [x11, #(128 + 16 * \p)]
        Q6UNP
        Q6XD    v16, v20, 0, \la, \lb, \off
        Q6XD    v17, v21, 1, \la, \lb, \off
        Q6XD    v18, v22, 2, \la, \lb, \off
        .if \nx == 4
        Q6XD    v19, v23, 3, \la, \lb, \off
        .endif
        .endm

// Q6FX acc, ba, bb, i: x i's float step of a step (MM4X4Q6K's): its two block
// sums in f32, times d times its scales of blocks 2g / 2g + 1, into \acc
        .macro  Q6FX acc, ba, bb, i
        ldr     d0, [x16, #(\i * HN_XS)]
        scvtf   \ba\().4s, \ba\().4s
        scvtf   \bb\().4s, \bb\().4s
        fmul    v1.4s, v28.4s, v0.s[0]
        fmul    v2.4s, v28.4s, v0.s[1]
        fmla    \acc\().4s, \ba\().4s, v1.4s
        fmla    \acc\().4s, \bb\().4s, v2.4s
        .endm

// ----------------------------------------------------------------------------
// void matmul_q6k_h{3,4}_{a55,pf1,pf2,pf3,pf}(const void *Wr x0, float *out0 x1,
//      uint64 K x2, uint64 r0 x3, uint64 r1 x4, float *out1 x5, float *out2 x6,
//      float *out3 x7)
// MM4X4Q6K for 3 or 4 x at once (x i of mtp_trunk_nextn: hn_xq + i HN_XQ,
// hn_xs + i HN_XS) into out0 .. out3: the weights read once and each code
// unpacked once for all of them. Per x every sum and every float step is that
// of MM4X4Q6K, so each output is its own bit for bit. A step of 64 weights in
// two halves (k-groups 0-3 and 4-7): the SDOT sums of a half in v16-v19 (first
// block of the step, x 0..3) and v20-v23 (second block); after the first half
// they times the scales of sub-blocks 4g / 4g + 2 into v8-v11 / v12-v15, after
// the second those of 4g + 1 / 4g + 3 added (the same int32 values as
// MM4X4Q6K's). The x of a half are reloaded for each pair of k-groups (v6 /
// v7: 32 registers hold the rest). Registers: v0-v2 the low / high bits, v3-v5
// and v2 the codes, v24-v27 the accumulators, v28 d, v29 0x0F, v30 0x30, v31 32.
// ----------------------------------------------------------------------------
        .macro  MM4X4Q6KN name, pfop, pfdist, nx
\name:
        cmp     x4, x3
        b.ls    9f
        lsr     x9, x2, #8              // super-blocks
        mov     x10, #18
        mul     x10, x10, x9
        lsr     x11, x2, #1
        add     x11, x11, x2, lsr #2
        add     x10, x10, x11           // row stride
        lsl     x2, x10, #2             // group stride
        lsr     x10, x3, #2
        madd    x10, x10, x2, x0        // first group
        add     x1, x1, x3, lsl #2
        add     x5, x5, x3, lsl #2
        add     x6, x6, x3, lsl #2
        add     x7, x7, x3, lsl #2
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        mov     x3, #72
        mul     x3, x3, x9              // the headers' bytes in a group
        ADR_L   x14, hn_xq
        ADR_L   x15, hn_xs
        movi    v29.16b, #0x0F
        movi    v30.16b, #0x30
        movi    v31.16b, #32
1:      mov     x12, x10                // headers
        add     x11, x10, x3            // codes
        mov     x13, x14
        mov     x16, x15
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        mov     x17, x9
2:      ldr     d28, [x12, #64]
        fcvtl   v28.4s, v28.4h          // d of rows 0..3
        mov     x8, #0
3:      movi    v16.4s, #0              // the first half: k-groups 0-3
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        .if \nx == 4
        movi    v19.4s, #0
        movi    v23.4s, #0
        .endif
        prfm    \pfop, [x11, #\pfdist]
        prfm    \pfop, [x11, #(\pfdist + 64)]
        prfm    \pfop, [x11, #(\pfdist + 128)]
        Q6PN    0, 0, 1, 0, \nx
        Q6PN    1, 2, 3, 0, \nx
        ldr     q0, [x12, x8, lsl #4]   // the scales of the 4 sub-blocks x 4 rows
        sxtl    v1.8h, v0.8b            // 4g, 4g + 1
        sxtl2   v2.8h, v0.16b           // 4g + 2, 4g + 3
        sxtl    v3.4s, v1.4h            // 4g
        sxtl    v4.4s, v2.4h            // 4g + 2
        mul     v8.4s, v16.4s, v3.4s
        mul     v12.4s, v20.4s, v4.4s
        mul     v9.4s, v17.4s, v3.4s
        mul     v13.4s, v21.4s, v4.4s
        mul     v10.4s, v18.4s, v3.4s
        mul     v14.4s, v22.4s, v4.4s
        .if \nx == 4
        mul     v11.4s, v19.4s, v3.4s
        mul     v15.4s, v23.4s, v4.4s
        .endif
        movi    v16.4s, #0              // the second half: k-groups 4-7
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        .if \nx == 4
        movi    v19.4s, #0
        movi    v23.4s, #0
        .endif
        Q6PN    2, 0, 1, 16, \nx
        Q6PN    3, 2, 3, 16, \nx
        ldr     q0, [x12, x8, lsl #4]
        sxtl    v1.8h, v0.8b
        sxtl2   v2.8h, v0.16b
        sxtl2   v3.4s, v1.8h            // 4g + 1
        sxtl2   v4.4s, v2.8h            // 4g + 3
        mla     v8.4s, v16.4s, v3.4s
        mla     v12.4s, v20.4s, v4.4s
        mla     v9.4s, v17.4s, v3.4s
        mla     v13.4s, v21.4s, v4.4s
        mla     v10.4s, v18.4s, v3.4s
        mla     v14.4s, v22.4s, v4.4s
        .if \nx == 4
        mla     v11.4s, v19.4s, v3.4s
        mla     v15.4s, v23.4s, v4.4s
        .endif
        Q6FX    v24, v8, v12, 0
        Q6FX    v25, v9, v13, 1
        Q6FX    v26, v10, v14, 2
        .if \nx == 4
        Q6FX    v27, v11, v15, 3
        .endif
        add     x11, x11, #192
        add     x13, x13, #64
        add     x16, x16, #8
        add     x8, x8, #1
        cmp     x8, #4
        b.lo    3b
        add     x12, x12, #72
        subs    x17, x17, #1
        b.ne    2b
        str     q24, [x1], #16          // rows 4g .. 4g + 3 of each x
        str     q25, [x5], #16
        str     q26, [x6], #16
        .if \nx == 4
        str     q27, [x7], #16
        .endif
        add     x10, x10, x2
        subs    x4, x4, #1
        b.ne    1b
9:      ret
        .endm

        MM4X4Q6KN matmul_q6k_h3_a55, PLDL1KEEP, 512, 3
        MM4X4Q6KN matmul_q6k_h3_pf1, PLDL2KEEP, 6144, 3
        MM4X4Q6KN matmul_q6k_h3_pf2, PLDL2KEEP, 3072, 3
        MM4X4Q6KN matmul_q6k_h3_pf3, PLDL1STRM, 1536, 3
        MM4X4Q6KN matmul_q6k_h3_pf, PLDL1STRM, 1024, 3
        MM4X4Q6KN matmul_q6k_h4_a55, PLDL1KEEP, 512, 4
        MM4X4Q6KN matmul_q6k_h4_pf1, PLDL2KEEP, 6144, 4
        MM4X4Q6KN matmul_q6k_h4_pf2, PLDL2KEEP, 3072, 4
        MM4X4Q6KN matmul_q6k_h4_pf3, PLDL1STRM, 1536, 4
        MM4X4Q6KN matmul_q6k_h4_pf, PLDL1STRM, 1024, 4
        // x 4 of mtp_trunk_nextn (5 x: after h4 on the same rows, from the cache)
        MM4X4Q6K matmul_q6k_h1_a55, PLDL1KEEP, 512, hn_xq+(4*HN_XQ), hn_xs+(4*HN_XS)
        MM4X4Q6K matmul_q6k_h1_pf1, PLDL2KEEP, 6144, hn_xq+(4*HN_XQ), hn_xs+(4*HN_XS)
        MM4X4Q6K matmul_q6k_h1_pf2, PLDL2KEEP, 3072, hn_xq+(4*HN_XQ), hn_xs+(4*HN_XS)
        MM4X4Q6K matmul_q6k_h1_pf3, PLDL1STRM, 1536, hn_xq+(4*HN_XQ), hn_xs+(4*HN_XS)
        MM4X4Q6K matmul_q6k_h1_pf, PLDL1STRM, 1024, hn_xq+(4*HN_XQ), hn_xs+(4*HN_XS)

        .bss
        .balign 8
q6h2:   .skip   24                      // MM4X4Q6K2: the second output's, x's
                                        // and x scales' byte deltas
        .text

// matmul_q6k_4x4b_none: the batched prefill GEMM's place for Q6_K, which only
// the LM head has (computed by the GEMV): a trap, should anything call it
matmul_q6k_4x4b_none:
        brk     #0
