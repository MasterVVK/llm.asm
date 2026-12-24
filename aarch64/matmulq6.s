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
        .global lmh_call, matmul_q6k_file, lf_order, lf_list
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
        MM4X4Q6K matmul_q6k_4x4_pf, PLDL1STRM, PF4

// ----------------------------------------------------------------------------
// The LM head without a repacked copy (g_lmh_late: lmh_settle in transformer.s):
// its logits straight from the asm Q6_K rows of the file, 4 rows (a group) at a
// time. Every int32 sum and every float step of a row is that of MM4X4Q6K: the
// same logits bit for bit.
//
// A group is read as it lies in the file, row after row. The codes of 64 weights
// come in the order in which UZP and shifts with insert bring their two parts
// together, 4 vectors: weights 0-3, 8-11, 16-19, 24-27; 4-7, 12-15, 20-23,
// 28-31; the same of the second 32. An x is put into this order first (lf_order).
// So the SDOTs of the first two vectors add into one sum with sub-block 0 in
// lanes 0, 1 and sub-block 1 in lanes 2, 3, those of the last two into one with 2
// and 3, and an ADDP makes the four sums. The codes stay 0 .. 63: the sums start
// at -32 times those of x, which lie behind each 64 of its bytes. The int32 sums
// of the blocks of 32 wait on the stack; the floats of the 4 rows are done together.
//
// lf_rows takes rows one after another, of the whole head, lf_list any rows (of
// heads.s) by their addresses.
//
// lmh_call: the head's rows r0 x3 .. r1 x4 - 1 (multiples of 4) by the kernel
// x16 of this file on the copy, its other arguments as it takes them; without a
// copy the same logits by lf_rows. x17: whose x the kernel takes (LMX_*, constants.s).
// matmul_q6k_file: the pool's GEMV of the whole head without a copy (KT_LMH_FILE)
// ----------------------------------------------------------------------------
        .equ    LF_X, 96                // 64 weights of an x in lf_order's order and their start values
        .equ    LF_A, 24                // an x of lf_rows: { int8 *x (lmh_file's), f32 *its scales, f32 *out }
        .equ    LC_SZ, (16 + 4 * LF_A)

// LF_ORDER src, dst, skip, n: n (a multiple of 64) bytes of an x at x\src, 64 at
// a time in lf_rows's order (of 64: 0-3, 8-11, 16-19, 24-27, then 4-7, 12-15,
// 20-23, 28-31, the same of the second 32) with the start values of the two sums
// of 64 weights, to x\dst, x\skip bytes left out after each. Clobbers x\src,
// x\dst, x\n, v0-v7, v16.
        .macro  LF_ORDER src, dst, skip, n
        movi    v16.16b, #0xE0          // -32
77:     ldp     q0, q1, [x\src], #32
        ldp     q2, q3, [x\src], #32
        uzp1    v4.4s, v0.4s, v1.4s
        uzp2    v5.4s, v0.4s, v1.4s
        uzp1    v6.4s, v2.4s, v3.4s
        uzp2    v7.4s, v2.4s, v3.4s
        movi    v0.4s, #0
        movi    v1.4s, #0
        sdot    v0.4s, v4.16b, v16.16b
        sdot    v0.4s, v5.16b, v16.16b
        sdot    v1.4s, v6.16b, v16.16b
        sdot    v1.4s, v7.16b, v16.16b
        stp     q4, q5, [x\dst], #32
        stp     q6, q7, [x\dst], #32
        stp     q0, q1, [x\dst], #32
        add     x\dst, x\dst, x\skip
        subs    x\n, x\n, #64
        b.hi    77b
        .endm

// LF_STEP m, pf: 64 weights of a row (its low bits x5, high bits x6, headers x7,
// all go on) with each of m x (x8 goes on): the sums of the two blocks of 32,
// each sub-block's times its scale, as 2 int32 to x9, 32 bytes further each time.
// The line x10 bytes ahead of x\pf is asked for. v25 = 0x33, v26 = 0x0F; clobbers
// v0-v7, v16-v21.
        .macro  LF_STEP m, pf
        prfm    pldl1keep, [x\pf, x10]
        ldp     q0, q1, [x5], #32
        ldr     q2, [x6], #16
        uzp1    v3.4s, v0.4s, v1.4s     // low 4 bits: v3's below, v7's above
        uzp2    v4.4s, v0.4s, v1.4s     // v6's below, v5's above
        ushr    v5.16b, v2.16b, #2
        and     v6.16b, v2.16b, v25.16b // the high 2: v3's in bits 0-1, v6's in 4-5
        and     v5.16b, v5.16b, v25.16b // v7's in 0-1, v5's in 4-5
        shl     v7.16b, v5.16b, #4
        sri     v5.16b, v4.16b, #4      // the codes: v5 weights 36-39, 44-47, ..
        sri     v7.16b, v3.16b, #4      // v7 32-35, 40-43, ..
        sli     v3.16b, v6.16b, #4      // v3 0-3, 8-11, ..
        bit     v6.16b, v4.16b, v26.16b // v6 4-7, 12-15, ..
        ldr     s4, [x7], #4            // the scales of the 4 sub-blocks
        sxtl    v4.8h, v4.8b
        sxtl    v4.4s, v4.4h
        .rept   \m
        ldp     q16, q17, [x8], #32
        ldp     q18, q19, [x8], #32
        ldp     q20, q21, [x8], #32
        sdot    v20.4s, v3.16b, v16.16b
        sdot    v21.4s, v7.16b, v18.16b
        sdot    v20.4s, v6.16b, v17.16b
        sdot    v21.4s, v5.16b, v19.16b
        addp    v20.4s, v20.4s, v21.4s
        mul     v20.4s, v20.4s, v4.4s
        addp    v20.4s, v20.4s, v20.4s
        str     d20, [x9], #32
        .endr
        .endm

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
        ADR_L   x9, g_ctx               // the x in order, 64 weights of each in
        ldr     x10, [x9, #CTX_DIM]     // turn: 3/2 K bytes each, on the stack
        add     x9, x10, x10, lsr #1
        mul     x9, x9, x2
        sub     sp, sp, x9
        mov     x4, sp
        mov     x9, #LF_X
        msub    x9, x9, x2, xzr         // what the other x take
        neg     x9, x9
        sub     x9, x9, #LF_X
        mov     x11, #0
        mov     x12, x3
5:      ldr     x14, [x12], #LF_A
        mov     x16, #LF_X
        madd    x16, x16, x11, x4
        mov     x15, x10
        LF_ORDER 14, 16, 9, 15
        add     x11, x11, #1
        cmp     x11, x2
        b.lo    5b
        bl      lf_rows
        mov     sp, x29
        ldp     x29, x30, [sp], #LC_SZ
        ret

// void lf_order(const int8 *x x0, uint64 K x1, void *dst x2): x in lf_rows's
// order with its start values, 3/2 K bytes. Leaf.
lf_order:
        mov     x3, #0
        LF_ORDER 0, 2, 3, 1
        ret

// LF_FLOATS: the logits of 4 rows for one x into v24: the sums of their blocks at
// x11, for each 64 weights 2 int32 of every row, x16 bytes on to the next ones; d of
// the rows at x5, the x's scales at x9, x12 super-blocks. Clobbers these but x16,
// v20-v23, v28-v31.
        .macro  LF_FLOATS
        movi    v24.4s, #0
66:     ldr     q31, [x5], #16
        .rept   4
        ldp     q20, q22, [x11]         // rows 0, 1 and 2, 3: the two blocks' sums
        add     x11, x11, x16
        ldr     d30, [x9], #8           // the blocks' x scales
        uzp1    v21.4s, v20.4s, v22.4s
        uzp2    v23.4s, v20.4s, v22.4s
        scvtf   v21.4s, v21.4s
        scvtf   v23.4s, v23.4s
        fmul    v28.4s, v31.4s, v30.s[0]
        fmul    v29.4s, v31.4s, v30.s[1]
        fmla    v24.4s, v21.4s, v28.4s
        fmla    v24.4s, v23.4s, v29.4s
        .endr
        subs    x12, x12, #1
        b.ne    66b
        .endm

// void lf_rows(uint64 r0 x0, uint64 r1 x1, uint64 m x2, const void *a x3,
//              const void *x x4): the logits of the head's rows r0 .. r1 - 1 for
// m x (1 .. 4), in order at x (64 weights of each in turn), their scales and
// out[r0] at a. On the stack the sums of a group's blocks of 32 (m K / 2 bytes)
// and its d. The lines LF_AHEAD rows on are asked for all along: with four A76 of
// the RK3588 648 groups of this head take 0.37 ms so (0.39 without it, 0.32 by
// the copy), all rows with one x 20 (24, 18), with four 34 (43, 27). v8-v15 stay
// as they are.
        .equ    LF_AHEAD, 2
lf_rows:
        cmp     x0, x1
        b.hs    9f
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_DIM]     // K
        lsr     x21, x19, #8            // super-blocks a row
        mov     x9, #210
        mul     x22, x21, x9            // bytes a row
        ADR_L   x9, g_lmh_ptr
        ldr     x9, [x9]
        madd    x20, x0, x22, x9        // the row
        sub     x23, x1, x0             // rows
        mov     x24, x2
        mov     x25, x3
        mov     x26, #0                 // bytes of each output
        mov     x27, x4
        mul     x9, x2, x19             // the sums, above them d
        lsr     x9, x9, #1
        sub     x10, sp, #128
        sub     x10, x10, x21, lsl #4
        and     x28, x10, #~63
        sub     sp, x28, x9
        movi    v25.16b, #0x33
        movi    v26.16b, #0x0F
        mov     x9, x20                 // the first rows' lines
        mov     x10, #LF_AHEAD
        madd    x10, x10, x22, x20
0:      prfm    pldl1keep, [x9]
        add     x9, x9, #64
        cmp     x9, x10
        b.lo    0b
1:      mov     x11, #0                 // a group's rows
2:      mov     x5, x20                 // low bits
        add     x6, x5, x19, lsr #1     // high bits
        add     x7, x6, x19, lsr #2     // headers
        mov     x8, x27
        mov     x9, sp
        add     x9, x9, x11, lsl #3
        mov     x10, #LF_AHEAD
        cmp     x23, x10                // (none left: this one's again)
        csel    x10, x10, xzr, hi
        mul     x10, x10, x22
        mov     x12, x21
        cmp     x24, #2
        b.lo    21f
        b.eq    22f
        cmp     x24, #4
        b.eq    24f
        .irp    m, 3, 4, 2, 1
2\m:    LF_STEP \m, 5
        LF_STEP \m, 6
        LF_STEP \m, 5
        LF_STEP \m, 7
        add     x7, x7, #2              // past d
        subs    x12, x12, #1
        b.ne    2\m\()b
        .if     \m != 1
        b       3f
        .endif
        .endr
3:      add     x20, x20, x22
        sub     x23, x23, #1
        add     x11, x11, #1
        cmp     x11, #4
        b.lo    2b
        sub     x9, x20, x22, lsl #2    // d of the 4 rows
        add     x9, x9, x19, lsr #1
        add     x9, x9, x19, lsr #2
        add     x9, x9, #16
        mov     x10, x28
        mov     x12, x21
4:      mov     x11, x9
        ld1     {v0.h}[0], [x11], x22
        ld1     {v0.h}[1], [x11], x22
        ld1     {v0.h}[2], [x11], x22
        ld1     {v0.h}[3], [x11]
        fcvtl   v0.4s, v0.4h
        str     q0, [x10], #16
        add     x9, x9, #18
        subs    x12, x12, #1
        b.ne    4b
        mov     x13, sp                 // each x's floats
        mov     x14, x25
        mov     x15, x24
        lsl     x16, x24, #5
5:      ldp     x9, x10, [x14, #8]      // its scales, its output
        add     x14, x14, #LF_A
        mov     x11, x13
        mov     x5, x28
        mov     x12, x21
        LF_FLOATS
        str     q24, [x10, x26]
        add     x13, x13, #32
        subs    x15, x15, #1
        b.ne    5b
        add     x26, x26, #16
        cbnz    x23, 1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
9:      ret

// void lf_list(const void *const *rows x0, uint64 n x1, const void *x x2,
//              const float *scales x3, float *out x4): the logits of the n rows of
// the head that lie at rows[0 .. n - 1], anywhere and in any order, for one x: in
// lf_order's order at x2, its scales at x3. The sums and the floats of lf_rows. out
// is written in whole fours: up to 3 numbers after the last row's mean nothing.
        .equ    LL_P, 96                // its frame: where a group's 4 rows lie
        .equ    LL_SZ, 128
lf_list:
        cbz     x1, 9f
        stp     x29, x30, [sp, #-LL_SZ]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x20, x0                 // the next row
        mov     x23, x1                 // rows left
        mov     x27, x2
        mov     x25, x3
        mov     x26, x4
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_DIM]     // K
        lsr     x21, x19, #8            // super-blocks a row
        sub     x22, x19, x19, lsr #2   // a row's codes, its headers after them
        sub     x10, sp, x21, lsl #4    // d of 4 rows, below it their sums
        and     x28, x10, #~63
        sub     x9, x28, x19, lsr #1
        mov     sp, x9
        movi    v25.16b, #0x33
        movi    v26.16b, #0x0F
        mov     x11, #0                 // the first rows' lines
1:      ldr     x9, [x20, x11, lsl #3]
        add     x10, x9, x22
        add     x10, x10, x21, lsl #4
        add     x10, x10, x21, lsl #1
0:      prfm    pldl1keep, [x9]
        add     x9, x9, #64
        cmp     x9, x10
        b.lo    0b
        add     x11, x11, #1
        cmp     x11, #LF_AHEAD
        ccmp    x11, x23, #2, lo
        b.lo    1b
2:      ldr     x9, [x20]               // a group: (rows that are not there: any d)
        stp     x9, x9, [x29, #LL_P]
        stp     x9, x9, [x29, #(LL_P + 16)]
        mov     x24, #0
3:      ldr     x5, [x20]               // low bits
        add     x9, x29, #LL_P
        str     x5, [x9, x24, lsl #3]
        add     x6, x5, x19, lsr #1     // high bits
        add     x7, x5, x22             // headers
        mov     x8, x27
        mov     x9, sp
        add     x9, x9, x24, lsl #3
        mov     x10, #0                 // the row LF_AHEAD on (none: this one again)
        cmp     x23, #LF_AHEAD
        b.ls    4f
        ldr     x10, [x20, #(8 * LF_AHEAD)]
        sub     x10, x10, x5
4:      add     x20, x20, #8
        mov     x12, x21
5:      LF_STEP 1, 5
        LF_STEP 1, 6
        LF_STEP 1, 5
        LF_STEP 1, 7
        add     x7, x7, #2              // past d
        subs    x12, x12, #1
        b.ne    5b
        sub     x23, x23, #1
        add     x24, x24, #1
        cmp     x24, #4
        ccmp    x23, #0, #4, lo
        b.ne    3b
        ldp     x5, x6, [x29, #LL_P]    // d of the 4 rows
        ldp     x7, x8, [x29, #(LL_P + 16)]
        add     x9, x22, #16
        add     x5, x5, x9
        add     x6, x6, x9
        add     x7, x7, x9
        add     x8, x8, x9
        mov     x9, #18
        mov     x10, x28
        mov     x12, x21
6:      ld1     {v0.h}[0], [x5], x9
        ld1     {v0.h}[1], [x6], x9
        ld1     {v0.h}[2], [x7], x9
        ld1     {v0.h}[3], [x8], x9
        fcvtl   v0.4s, v0.4h
        str     q0, [x10], #16
        subs    x12, x12, #1
        b.ne    6b
        mov     x5, x28
        mov     x9, x25
        mov     x11, sp
        mov     x12, x21
        mov     x16, #32
        LF_FLOATS
        str     q24, [x26], #16
        cbnz    x23, 2b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #LL_SZ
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
