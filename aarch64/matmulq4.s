// ============================================================================
// matmulq4.s — Q4_0 and Q4_K weights (.asmbin v4, upstream's format) on the
// 4-row layout of the Q8_0 kernels, AArch64 (Q4_K: second half of the file)
//
// File rows (scripts/export_weights.py): K/2 packed bytes, then K/32 fp16
// block scales. Packed group g (32 bytes) holds weights 64g .. 64g+63: byte j
// has weight 64g+j (block A = 2g) in its low and 64g+32+j (block B = 2g+1)
// in its high nibble; w = (c - 8) * d.
//
// repack_q4_0_4x4 interleaves every 4 rows like repack_q8_0_4x4: per group
// of 4 rows and block pair, [16 B: fp16 scales of rows 0..3 of A, then of B]
// [8 k-groups x 16 B: rows 0..3 x 4 bytes, the bytes 4kg .. 4kg+3 of the
// row's packed group]. 144 bytes per block pair are the 4 rows' bytes, so a
// group keeps its size and offset (4 * row stride). The bytes are XORed with
// 0x88 there, which turns each code c into c - 8 as a 4-bit two's complement:
// SSHR #4 gives c - 8 of block B and SHL #4 gives 16 * (c - 8) of block A as
// signed bytes, one operation per 16 bytes (llama.cpp's q4_0_4x4 kernels use
// SHL and AND #0xF0). A's SDOT sums are 16 times the exact ones (at most
// 16 * 32 * 8 * 127, exact in float) and SCVTF #4 converts them divided by
// 16, exactly; so each block gets the float of the Q8_0 kernels' int32 sum
// for the int8 weights c - 8, the float steps after it are theirs, and a
// Q4_0 file gives the bits of its Q8_0 copy (scripts/q4_to_q8.py), as on x86.
// ============================================================================
        .include "constants.s"

        .text
        .global repack_q4_0_4x4, dequant_row_q4_0
        .global matmul_q4_0_4x4_a55, matmul_q4_0_4x4_pf1, matmul_q4_0_4x4_pf2
        .global matmul_q4_0_4x4_pf3, matmul_q4_0_4x4_pf
        .global matmul_q4_0_4x4b_a55, matmul_q4_0_4x4b_pf1, matmul_q4_0_4x4b_pf2
        .global matmul_q4_0_4x4b_pf3, matmul_q4_0_4x4b_pf
        .global matmul_q4_0_4x4b_u1, matmul_q4_0_4x4b_u2, matmul_q4_0_4x4b_u3
        .global matmul_q4_0_4x4b_u

// TRN4ST a, b, c, d: the 16-byte vectors of rows 0..3 -> 4 k-groups of
// 16 bytes (rows 0..3 x 4 bytes each), stored at x11 (as repack_q8_0_4x4)
        .macro  TRN4ST a, b, c, d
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

// void repack_q4_0_4x4(const void *src x0, void *dst x1, uint64 M x2, uint64 K x3)
// K % 64 == 0, M % 4 == 0.
repack_q4_0_4x4:
        lsr     x5, x3, #1
        add     x5, x5, x3, lsr #4      // row stride K/2 + K/16
        lsr     x6, x3, #6              // block pairs per row
        lsr     x2, x2, #2              // 4-row groups
        lsr     x12, x3, #1             // offset of the scales in a row
        movi    v31.16b, #0x88
1:      cbz     x2, 4f
        add     x7, x0, x5              // row 1
        add     x9, x7, x5              // row 2
        add     x10, x9, x5             // row 3
        mov     x11, x1
        mov     x13, #0                 // block pair g
2:      cmp     x13, x6
        b.hs    3f
        add     x14, x12, x13, lsl #2   // fp16 scales of blocks 2g, 2g + 1
        ldr     w15, [x0, x14]
        ldr     w16, [x7, x14]
        ldr     w17, [x9, x14]
        ldr     w4, [x10, x14]
        strh    w15, [x11]
        strh    w16, [x11, #2]
        strh    w17, [x11, #4]
        strh    w4, [x11, #6]
        lsr     w15, w15, #16
        lsr     w16, w16, #16
        lsr     w17, w17, #16
        lsr     w4, w4, #16
        strh    w15, [x11, #8]
        strh    w16, [x11, #10]
        strh    w17, [x11, #12]
        strh    w4, [x11, #14]
        add     x11, x11, #16
        lsl     x14, x13, #5            // packed group g of each row
        add     x15, x0, x14
        ldp     q0, q1, [x15]
        add     x15, x7, x14
        ldp     q2, q3, [x15]
        add     x15, x9, x14
        ldp     q4, q5, [x15]
        add     x15, x10, x14
        ldp     q6, q7, [x15]
        .irp r, 0, 1, 2, 3, 4, 5, 6, 7
        eor     v\r\().16b, v\r\().16b, v31.16b
        .endr
        TRN4ST  v0, v2, v4, v6          // k-groups 0..3
        TRN4ST  v1, v3, v5, v7          // k-groups 4..7
        add     x13, x13, #1
        b       2b
3:      add     x0, x0, x5, lsl #2
        add     x1, x1, x5, lsl #2
        sub     x2, x2, #1
        b       1b
4:      ret

// DQ32 lo, hi: 32 int8 (two vectors) * s16 -> 32 floats at x1 (as
// dequant_row_q8_0)
        .macro  DQ32 lo, hi
        sxtl    v2.8h, \lo\().8b
        sxtl2   v3.8h, \lo\().16b
        sxtl    v4.8h, \hi\().8b
        sxtl2   v5.8h, \hi\().16b
        sxtl    v20.4s, v2.4h
        sxtl2   v21.4s, v2.8h
        sxtl    v22.4s, v3.4h
        sxtl2   v23.4s, v3.8h
        sxtl    v24.4s, v4.4h
        sxtl2   v25.4s, v4.8h
        sxtl    v26.4s, v5.4h
        sxtl2   v27.4s, v5.8h
        scvtf   v20.4s, v20.4s
        fmul    v20.4s, v20.4s, v16.s[0]
        scvtf   v21.4s, v21.4s
        fmul    v21.4s, v21.4s, v16.s[0]
        scvtf   v22.4s, v22.4s
        fmul    v22.4s, v22.4s, v16.s[0]
        scvtf   v23.4s, v23.4s
        fmul    v23.4s, v23.4s, v16.s[0]
        scvtf   v24.4s, v24.4s
        fmul    v24.4s, v24.4s, v16.s[0]
        scvtf   v25.4s, v25.4s
        fmul    v25.4s, v25.4s, v16.s[0]
        scvtf   v26.4s, v26.4s
        fmul    v26.4s, v26.4s, v16.s[0]
        scvtf   v27.4s, v27.4s
        fmul    v27.4s, v27.4s, v16.s[0]
        stp     q20, q21, [x1], #32
        stp     q22, q23, [x1], #32
        stp     q24, q25, [x1], #32
        stp     q26, q27, [x1], #32
        .endm

// void dequant_row_q4_0(const void *row x0, float *out x1, uint64 K x2)
// Embedding lookup of a Q4_0 embedding (file layout, K % 64 == 0).
dequant_row_q4_0:
        lsr     x3, x2, #1
        add     x3, x0, x3              // fp16 scales
        lsr     x2, x2, #6              // 64-weight groups
        movi    v30.16b, #0x0F
        movi    v31.16b, #8
1:      cbz     x2, 2f
        ldp     q0, q1, [x0], #32
        ushr    v6.16b, v0.16b, #4      // block B
        ushr    v7.16b, v1.16b, #4
        and     v0.16b, v0.16b, v30.16b // block A
        and     v1.16b, v1.16b, v30.16b
        sub     v0.16b, v0.16b, v31.16b
        sub     v1.16b, v1.16b, v31.16b
        sub     v6.16b, v6.16b, v31.16b
        sub     v7.16b, v7.16b, v31.16b
        ldr     h16, [x3], #2
        fcvt    s16, h16
        DQ32    v0, v1
        ldr     h16, [x3], #2
        fcvt    s16, h16
        DQ32    v6, v7
        sub     x2, x2, #1
        b       1b
2:      ret

// ----------------------------------------------------------------------------
// void matmul_q4_0_4x4_{a55,pf1,pf2,pf3,pf}(const void *Wr x0, float *out x1, uint64 K x2,
//                            uint64 r0 x3, uint64 r1 x4)   r0, r1 multiples of 4
// MM4X4 on the Q4_0 repack: per block pair the 8 k-group vectors serve block
// A (SHL #4) and block B (AND #0xF0: on the A76 a shift runs on one of the two
// SIMD pipes, AND on both; 16 * (c - 8) again, so SCVTF #4 for both blocks);
// the float steps are MM4X4's. The copies
// differ in prefetch only, chosen per core like the Q8_0 ones (pfn PRFM per
// block pair of 144 bytes, pfdist bytes ahead).
//   v0-7 k-groups (then B's codes)   v8-15 A's codes   v16-19 x of A, B
//   v20-21 scales   v23 0xF0   v24-25 acc   v26 fp16 w scales   v27 x scales
//   v28-31 int sums
// ----------------------------------------------------------------------------
        .macro MM4X4Q4 name, pfn, pfop, pfdist
\name:
        cmp     x4, x3
        b.ls    9f
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4      // row stride
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x9, x2, #6              // block pairs
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
        movi    v23.16b, #0xF0
1:      mov     x11, x10
        mov     x13, x14
        mov     x16, x15
        movi    v24.4s, #0
        movi    v25.4s, #0
        mov     x17, x9
2:      ldr     q26, [x11], #16         // fp16 scales: rows 0..3 of A, of B
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64   // k-groups 0..3
        ldp     q16, q17, [x13], #32    // x of A
        shl     v8.16b, v0.16b, #4
        shl     v9.16b, v1.16b, #4
        movi    v28.4s, #0
        movi    v29.4s, #0
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64   // k-groups 4..7
        sdot    v28.4s, v8.16b, v16.4b[0]
        sdot    v29.4s, v9.16b, v16.4b[1]
        shl     v10.16b, v2.16b, #4
        shl     v11.16b, v3.16b, #4
        ldp     q18, q19, [x13], #32    // x of B
        sdot    v28.4s, v10.16b, v16.4b[2]
        sdot    v29.4s, v11.16b, v16.4b[3]
        shl     v12.16b, v4.16b, #4
        shl     v13.16b, v5.16b, #4
        sdot    v28.4s, v12.16b, v17.4b[0]
        sdot    v29.4s, v13.16b, v17.4b[1]
        shl     v14.16b, v6.16b, #4
        shl     v15.16b, v7.16b, #4
        sdot    v28.4s, v14.16b, v17.4b[2]
        sdot    v29.4s, v15.16b, v17.4b[3]
        and     v0.16b, v0.16b, v23.16b
        and     v1.16b, v1.16b, v23.16b
        movi    v30.4s, #0
        movi    v31.4s, #0
        sdot    v30.4s, v0.16b, v18.4b[0]
        sdot    v31.4s, v1.16b, v18.4b[1]
        and     v2.16b, v2.16b, v23.16b
        and     v3.16b, v3.16b, v23.16b
        sdot    v30.4s, v2.16b, v18.4b[2]
        sdot    v31.4s, v3.16b, v18.4b[3]
        and     v4.16b, v4.16b, v23.16b
        and     v5.16b, v5.16b, v23.16b
        sdot    v30.4s, v4.16b, v19.4b[0]
        sdot    v31.4s, v5.16b, v19.4b[1]
        and     v6.16b, v6.16b, v23.16b
        and     v7.16b, v7.16b, v23.16b
        sdot    v30.4s, v6.16b, v19.4b[2]
        sdot    v31.4s, v7.16b, v19.4b[3]
        ldr     d27, [x16], #8          // x scales of A, B
        fcvtl   v20.4s, v26.4h
        fcvtl2  v21.4s, v26.8h
        add     v28.4s, v28.4s, v29.4s
        add     v30.4s, v30.4s, v31.4s
        fmul    v20.4s, v20.4s, v27.s[0]
        fmul    v21.4s, v21.4s, v27.s[1]
        scvtf   v28.4s, v28.4s, #4      // the codes were 16 * (c - 8)
        scvtf   v30.4s, v30.4s, #4
        .if \pfn
        prfm    #\pfop, [x11, #\pfdist]
        .if \pfn > 1
        prfm    #\pfop, [x11, #(\pfdist + 64)]
        .endif
        .endif
        fmla    v24.4s, v28.4s, v20.4s
        fmla    v25.4s, v30.4s, v21.4s
        subs    x17, x17, #1
        b.ne    2b
        fadd    v24.4s, v24.4s, v25.4s
        str     q24, [x1], #16          // rows 4g .. 4g+3
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      ret
        .endm

        .equ    PLDL1STRM, 1
        .equ    PLDL2KEEP, 2
        // matmul_q4_0_4x4_a55, the copy for the in-order A55, is generated by
        // scripts/gen_a55_kernels.py into kernels_a55.s (included with the Q4_K
        // kernels)
        MM4X4Q4 matmul_q4_0_4x4_pf1, 2, PLDL2KEEP, 6144
        MM4X4Q4 matmul_q4_0_4x4_pf2, 2, PLDL2KEEP, 3072
        MM4X4Q4 matmul_q4_0_4x4_pf3, 2, PLDL1STRM, 1536
        MM4X4Q4 matmul_q4_0_4x4_pf, 2, PLDL1STRM, 1024

// ----------------------------------------------------------------------------
// Batched prefill GEMM on the Q4_0 repack, 4 rows x 4 tokens (the tile and the
// float steps of MM4X4B, so the outputs are bit-identical to MM4X4Q4 and to
// the Q8_0 kernels on the Q8_0 copy). Per block the 8 k-group vectors are
// loaded and unpacked once for the four tokens (A: SHL #4, B: SSHR #4; the
// vectors are read again for B; AND #0xF0 for B measured no faster here).
//   v0-3 k-group vectors and codes   v8-15 x of tokens A-D
//   v16-19 int sums   v20-23 / v24-27 acc of blocks A / B   v28 w scales
//   v29 fp16 w scales   v30-31 x scales
// ----------------------------------------------------------------------------
        .macro  Q4KG off, lane, xa, xb, xc, xd, hi, raw, cod
        ldr     q\raw, [x11, #\off]
        .if \hi
        sshr    v\cod\().16b, v\raw\().16b, #4
        .else
        shl     v\cod\().16b, v\raw\().16b, #4
        .endif
        sdot    v16.4s, v\cod\().16b, \xa\().4b[\lane]
        sdot    v17.4s, v\cod\().16b, \xb\().4b[\lane]
        sdot    v18.4s, v\cod\().16b, \xc\().4b[\lane]
        sdot    v19.4s, v\cod\().16b, \xd\().4b[\lane]
        .endm

// Q4CVT sum, hi: SCVTF of the int32 sums, divided by 16 for block A
        .macro  Q4CVT r, hi
        .if \hi
        scvtf   \r\().4s, \r\().4s
        .else
        scvtf   \r\().4s, \r\().4s, #4
        .endif
        .endm

// Q4UP hi, r: the codes of k-group vector r for block A (SHL #4) or B (SSHR #4)
        .macro  Q4UP hi, r
        .if \hi
        sshr    \r\().16b, \r\().16b, #4
        .else
        shl     \r\().16b, \r\().16b, #4
        .endif
        .endm

// Q4BLKD: BLKD of matmul.s (one block of the 4 x 4 tile for the in-order
// A55, every load 64 bits wide, scheduled one SIMD operation per cycle) on the
// Q4_0 repack: 8 Q4UP more per block, SCVTF #4 for block A. Both blocks of a
// pair read the same 128 bytes (cur = 0: A, 1: B); nq of A is its own q.
        .macro  Q4BLKD a0, a1, a2, a3, q, s, nq, cur, last=0
        Q4UP    \cur, v0                // W0-W3 of this block, loaded during the last one
        movi    v16.4s, #0
        ldr     d4, [x11, #(\q + 64)]
        Q4UP    \cur, v1
        movi    v17.4s, #0
        ldr     x0, [x11, #(\q + 72)]
        Q4UP    \cur, v2
        movi    v18.4s, #0
        ldr     d5, [x11, #(\q + 80)]
        Q4UP    \cur, v3
        movi    v19.4s, #0
        ldr     x2, [x11, #(\q + 88)]
        sdot    v16.4s, v0.16b, v8.4b[0]
        ldr     d6, [x11, #(\q + 96)]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ldr     x3, [x11, #(\q + 104)]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ldr     d7, [x11, #(\q + 112)]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ldr     x5, [x11, #(\q + 120)]
        sdot    v16.4s, v1.16b, v8.4b[1]
        ldr     d29, [x11, #\s]         // fp16 w scales of this block
        sdot    v17.4s, v1.16b, v10.4b[1]
        ins     v4.d[1], x0
        sdot    v18.4s, v1.16b, v12.4b[1]
        ins     v5.d[1], x2
        sdot    v19.4s, v1.16b, v14.4b[1]
        ins     v6.d[1], x3
        Q4UP    \cur, v4
        sdot    v16.4s, v2.16b, v9.4b[0]
        ldr     d8, [x13], #8           // x: k-groups 4-5
        sdot    v17.4s, v2.16b, v11.4b[0]
        ldr     d10, [x23], #8
        Q4UP    \cur, v5
        sdot    v18.4s, v2.16b, v13.4b[0]
        ldr     d12, [x24], #8
        sdot    v19.4s, v2.16b, v15.4b[0]
        ldr     d14, [x25], #8
        Q4UP    \cur, v6
        sdot    v16.4s, v3.16b, v9.4b[1]
        ins     v7.d[1], x5
        sdot    v17.4s, v3.16b, v11.4b[1]
        ldr     s30, [x16], #4          // x scales of A and B
        sdot    v18.4s, v3.16b, v13.4b[1]
        ldr     s31, [x26], #4
        Q4UP    \cur, v7
        sdot    v19.4s, v3.16b, v15.4b[1]
        fcvtl   v28.4s, v29.4h
        ldr     d9, [x13], #8           // x: k-groups 6-7
        sdot    v16.4s, v4.16b, v8.4b[0]
        ldr     d11, [x23], #8
        sdot    v17.4s, v4.16b, v10.4b[0]
        ldr     d13, [x24], #8
        sdot    v18.4s, v4.16b, v12.4b[0]
        ldr     d15, [x25], #8
        sdot    v19.4s, v4.16b, v14.4b[0]
        ldr     d0, [x11, #\nq]         // W0-W3 of the next block
        sdot    v16.4s, v5.16b, v8.4b[1]
        ldr     x0, [x11, #(\nq + 8)]
        sdot    v17.4s, v5.16b, v10.4b[1]
        ldr     d1, [x11, #(\nq + 16)]
        sdot    v18.4s, v5.16b, v12.4b[1]
        ldr     x2, [x11, #(\nq + 24)]
        sdot    v19.4s, v5.16b, v14.4b[1]
        ldr     d2, [x11, #(\nq + 32)]
        fmul    v4.4s, v28.4s, v30.s[0] // scale = fp32(w scale) * x scale, A
        ldr     x3, [x11, #(\nq + 40)]
        sdot    v16.4s, v6.16b, v9.4b[0]
        ldr     d3, [x11, #(\nq + 48)]
        sdot    v17.4s, v6.16b, v11.4b[0]
        ldr     x5, [x11, #(\nq + 56)]
        sdot    v18.4s, v6.16b, v13.4b[0]
        ldr     s30, [x27], #4          // x scale of C
        sdot    v19.4s, v6.16b, v15.4b[0]
        ldr     d8, [x13], #8           // x of the next block: k-groups 0-1
        fmul    v5.4s, v28.4s, v31.s[0] // B
        ldr     d10, [x23], #8
        sdot    v16.4s, v7.16b, v9.4b[1]
        ldr     d12, [x24], #8
        sdot    v17.4s, v7.16b, v11.4b[1]
        ldr     d14, [x25], #8
        sdot    v18.4s, v7.16b, v13.4b[1]
        ldr     s31, [x28], #4          // x scale of D
        sdot    v19.4s, v7.16b, v15.4b[1]
        ldr     d9, [x13], #8           // k-groups 2-3
        fmul    v6.4s, v28.4s, v30.s[0] // C
        ldr     d11, [x23], #8
        Q4CVT   v16, \cur
        ldr     d13, [x24], #8
        Q4CVT   v17, \cur
        ldr     d15, [x25], #8
        fmul    v7.4s, v28.4s, v31.s[0] // D
        ins     v0.d[1], x0
        Q4CVT   v18, \cur
        ins     v1.d[1], x2
        fmla    \a0\().4s, v16.4s, v4.4s
        ins     v2.d[1], x3
        Q4CVT   v19, \cur
        ins     v3.d[1], x5
        fmla    \a1\().4s, v17.4s, v5.4s
        .if \last
        add     x11, x11, #144          // next block pair
        .endif
        fmla    \a2\().4s, v18.4s, v6.4s
        .if \last
        subs    x17, x17, #1
        .endif
        fmla    \a3\().4s, v19.4s, v7.4s
        .endm

        .macro  Q4BLK a0, a1, a2, a3, hi
        ldp     q8, q9, [x13], #32      // x of this block, tokens A-D
        ldp     q10, q11, [x23], #32
        ldp     q12, q13, [x24], #32
        ldp     q14, q15, [x25], #32
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        Q4KG    16,  0, v8, v10, v12, v14, \hi, 0, 1
        Q4KG    32,  1, v8, v10, v12, v14, \hi, 2, 3
        Q4KG    48,  2, v8, v10, v12, v14, \hi, 0, 1
        Q4KG    64,  3, v8, v10, v12, v14, \hi, 2, 3
        Q4KG    80,  0, v9, v11, v13, v15, \hi, 0, 1
        Q4KG    96,  1, v9, v11, v13, v15, \hi, 2, 3
        Q4KG    112, 2, v9, v11, v13, v15, \hi, 0, 1
        Q4KG    128, 3, v9, v11, v13, v15, \hi, 2, 3
        ldr     s30, [x16], #4          // x scales
        ldr     s31, [x26], #4
        Q4CVT   v16, \hi
        Q4CVT   v17, \hi
        fmul    v30.4s, v28.4s, v30.s[0]
        fmul    v31.4s, v28.4s, v31.s[0]
        Q4CVT   v18, \hi
        Q4CVT   v19, \hi
        fmla    \a0\().4s, v16.4s, v30.4s
        fmla    \a1\().4s, v17.4s, v31.4s
        ldr     s30, [x27], #4
        ldr     s31, [x28], #4
        fmul    v30.4s, v28.4s, v30.s[0]
        fmul    v31.4s, v28.4s, v31.s[0]
        fmla    \a2\().4s, v18.4s, v30.4s
        fmla    \a3\().4s, v19.4s, v31.4s
        .endm

        .macro MM4X4BQ4 name, pfn, pfop, pfdist, d64=0
\name:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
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
        lsr     x9, x2, #6              // block pairs
        ADR_L   x19, g_mm_b
        ldr     x19, [x19]
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
1:      ADR_L   x14, q8b_xq             // token A slots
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
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        mov     x17, x9
        .if \d64
        ldr     d0, [x11, #16]          // k-group vectors 0-3 in 64-bit halves
        ldr     x0, [x11, #24]
        ldr     d1, [x11, #32]
        ldr     x2, [x11, #40]
        ldr     d2, [x11, #48]
        ldr     x3, [x11, #56]
        ldr     d3, [x11, #64]
        ldr     x5, [x11, #72]
        ldr     d8, [x13], #8           // x of tokens A-D: k-groups 0-1, 2-3
        ldr     d9, [x13], #8
        ldr     d10, [x23], #8
        ldr     d11, [x23], #8
        ldr     d12, [x24], #8
        ldr     d13, [x24], #8
        ldr     d14, [x25], #8
        ldr     d15, [x25], #8
        ins     v0.d[1], x0
        ins     v1.d[1], x2
        ins     v2.d[1], x3
        ins     v3.d[1], x5
3:      Q4BLKD  v20, v21, v22, v23, 16, 0, 16, 0
        Q4BLKD  v24, v25, v26, v27, 16, 8, 160, 1, 1
        b.ne    3b
        .else
3:      ldr     q29, [x11]              // fp16 scales of the pair
        fcvtl   v28.4s, v29.4h
        Q4BLK   v20, v21, v22, v23, 0
        fcvtl2  v28.4s, v29.8h
        Q4BLK   v24, v25, v26, v27, 1
        .if \pfn
        prfm    #\pfop, [x11, #\pfdist]
        .if \pfn > 1
        prfm    #\pfop, [x11, #(\pfdist + 64)]
        .endif
        .endif
        add     x11, x11, #144
        subs    x17, x17, #1
        b.ne    3b
        .endif
        fadd    v20.4s, v20.4s, v24.4s  // rows 4g .. 4g+3 of tokens A-D
        str     q20, [x21]
        cmp     x22, #2
        b.lo    5f
        fadd    v21.4s, v21.4s, v25.4s
        str     q21, [x21, x20]
        cmp     x22, #3
        b.lo    5f
        fadd    v22.4s, v22.4s, v26.4s
        add     x7, x21, x20, lsl #1
        str     q22, [x7]
        cmp     x22, #4
        b.lo    5f
        fadd    v23.4s, v23.4s, v27.4s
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
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .endm

        MM4X4BQ4 matmul_q4_0_4x4b_a55, 0, 0, 0, 1
        MM4X4BQ4 matmul_q4_0_4x4b_pf1, 2, PLDL2KEEP, 12288
        MM4X4BQ4 matmul_q4_0_4x4b_pf2, 2, PLDL2KEEP, 6144
        MM4X4BQ4 matmul_q4_0_4x4b_pf3, 2, PLDL2KEEP, 4096
        MM4X4BQ4 matmul_q4_0_4x4b_pf, 2, PLDL2KEEP, 3072

// ----------------------------------------------------------------------------
// A76 batched prefill on the Q4_0 repack for passes of more than 8 tokens.
// Each 4-row group is unpacked once into the Q8_0 repack of its Q8_0 copy on
// the stack: per block pair the 16 bytes of fp16 scales as they are, then the
// 8 k-group vectors of block A as 16 * (c - 8) (SHL #4, as in the in-place
// kernel), then those of block B as c - 8 (SSHR #4). matmul_q8_0_4x4b_pfx
// computes the group for all tokens of the pass from that copy, with SCVTF #4
// for block A, so the outputs keep their bits (the in-place kernels above and
// the Q8_0 kernels on the Q8_0 copy give the same ones), and the unpacking is
// paid once per pass instead of once per 4 tokens: in L1 the Q8_0 kernel
// takes 1.6-1.8 cycles per row, token and block on an A76 against 2.1-2.2 for
// the in-place one (passes of 24 tokens). With up to 8 tokens (two tiles) the
// unpacking does not pay: such a pass goes to the in-place kernel \direct.
// While the kernel computes a group it prefetches the next group of the
// tensor into L2, one line per block pair (all of it within the first 2.25
// tiles), so the unpacking of that group reads L2 instead of DRAM; the next
// group of the last one of a call is the first of the next chunk, the next
// call's on one A76.
//   x0 W, x1 out, x2 K, x3 r0, x4 r1: the contract of matmul_q4_0_4x4b_pf.
// The source is prefetched \pfdist ahead as well, as in the in-place kernel.
// ----------------------------------------------------------------------------
        .equ    Q4U_BUF, 4 * (Q8_MAX_K + Q8_MAX_K / 16)    // one group as Q8_0
        .if     Q4U_BUF % 4096
        .error  "Q4U_BUF must be a multiple of 4096 (sub sp, #n, lsl #12)"
        .endif
        .macro MM4X4BQ4U name, direct, pfdist
\name:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        cmp     x9, #8
        b.ls    \direct                 // same arguments
        cmp     x4, x3
        b.ls    9f
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x29, sp
        sub     x9, sp, #(Q4U_BUF / 4096 + 1), lsl #12
        and     x9, x9, #~4095          // the buffer at a page start
        mov     sp, x9
        mov     x19, x1                 // out of token 0, row 0
        mov     x20, x2                 // K
        mov     x21, x3                 // first row of the group
        mov     x22, x4                 // r1
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4      // Q4_0 row stride K/2 + K/16
        lsl     x23, x5, #2             // Q4_0 group stride
        add     x5, x2, x2, lsr #4      // Q8_0 row stride K + K/16
        lsl     x24, x5, #2             // Q8_0 group stride
        lsr     x7, x3, #2
        madd    x25, x7, x23, x0        // Q4_0 group of row r0
        lsr     x26, x2, #6             // block pairs (K % 64 == 0)
1:      mov     x10, x25
        mov     x11, sp
        mov     x12, x26
2:      prfm    PLDL2KEEP, [x10, #\pfdist]
        prfm    PLDL2KEEP, [x10, #(\pfdist + 64)]
        ldr     q16, [x10], #16         // fp16 scales of the pair
        ldp     q0, q1, [x10], #32      // k-group vectors 0-7 of both blocks
        ldp     q2, q3, [x10], #32
        ldp     q4, q5, [x10], #32
        ldp     q6, q7, [x10], #32
        str     q16, [x11], #16
        shl     v16.16b, v0.16b, #4     // block A: the low nibbles, times 16
        shl     v17.16b, v1.16b, #4
        shl     v18.16b, v2.16b, #4
        shl     v19.16b, v3.16b, #4
        shl     v20.16b, v4.16b, #4
        shl     v21.16b, v5.16b, #4
        shl     v22.16b, v6.16b, #4
        shl     v23.16b, v7.16b, #4
        sshr    v24.16b, v0.16b, #4     // block B: the high nibbles
        sshr    v25.16b, v1.16b, #4
        sshr    v26.16b, v2.16b, #4
        sshr    v27.16b, v3.16b, #4
        sshr    v28.16b, v4.16b, #4
        sshr    v29.16b, v5.16b, #4
        sshr    v30.16b, v6.16b, #4
        sshr    v31.16b, v7.16b, #4
        stp     q16, q17, [x11], #32
        stp     q18, q19, [x11], #32
        stp     q20, q21, [x11], #32
        stp     q22, q23, [x11], #32
        stp     q24, q25, [x11], #32
        stp     q26, q27, [x11], #32
        stp     q28, q29, [x11], #32
        stp     q30, q31, [x11], #32
        subs    x12, x12, #1
        b.ne    2b
        lsr     x7, x21, #2
        mul     x7, x7, x24
        mov     x0, sp
        sub     x0, x0, x7              // the kernel adds (r / 4) * stride back
        mov     x1, x19
        mov     x2, x20
        mov     x3, x21
        add     x4, x21, #4
        add     x12, x25, x23           // the next group, into L2 meanwhile
        add     x5, x12, x23
        sub     x5, x5, #64
        bl      matmul_q8_0_4x4b_pfx
        add     x21, x21, #4
        add     x25, x25, x23
        cmp     x21, x22
        b.lo    1b
        mov     sp, x29
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
9:      ret
        .endm

        MM4X4BQ4U matmul_q4_0_4x4b_u1, matmul_q4_0_4x4b_pf1, 12288
        MM4X4BQ4U matmul_q4_0_4x4b_u2, matmul_q4_0_4x4b_pf2, 6144
        MM4X4BQ4U matmul_q4_0_4x4b_u3, matmul_q4_0_4x4b_pf3, 4096
        MM4X4BQ4U matmul_q4_0_4x4b_u, matmul_q4_0_4x4b_pf, 3072

// ============================================================================
// Q4_K (asm layout of upstream's exporter): per row and 256 weights a 16-byte
// header (fp16 d, fp16 dmin, 8 bytes (sc_j & 15) | (m_j & 15) << 4, u32 with
// the two high bits of sc_j at 2j and of m_j at 16 + 2j) after the K/2 packed
// bytes; code q of sub-block j (32 weights): w = d * sc_j * q - dmin * m_j.
// repack_q4k_4x4: per group of 4 rows and super-block, [64 B: the headers of
// rows 0..3, rearranged][4 block pairs x 128 B: k-groups as in the Q4_0
// repack, codes unsigned (no XOR)] = 576 B, the 4 rows' bytes (size and
// offset kept). The 64 header bytes hold the same values with byte p of each
// 16-byte vector at sub-block j = p / 4 (+ 4) and row r = p % 4:
//   [sc_j | (m_j >> 4) << 6, j < 4][the same for j >= 4]
//   [(m_j & 15) | (m_j+4 & 15) << 4, j < 4][fp16 d of rows 0..3, dmin of 0..3]
// so the kernels get bytes [j][r] of sc and m with 6 operations once per
// super-block (AND #0x3F; USHR #2 and BIT / SRI #4) instead of seven 4-register
// TBL over the raw headers. Per pair of sub-blocks they form S_j = d_r * sc_j,r
// and M_j = dmin_r * m_j,r (rows in lanes); the int32 sums of a sub-block
// (AND #15 / USHR #4 codes) times S_j * x scale go into the accumulator and
// M_j * scale * sum(x) (q8_xf / q8b_xf) out of it.
// ============================================================================
        .global repack_q4k_4x4
        .global matmul_q4k_4x4_a55_x, matmul_q4k_4x4_pf1_x, matmul_q4k_4x4_pf2_x
        .global matmul_q4k_4x4_pf3_x, matmul_q4k_4x4_pf_x
        .global matmul_q4k_4x4_pf1_x2, matmul_q4k_4x4_pf2_x2, matmul_q4k_4x4_pf3_x2
        .global matmul_q4k_4x4_pf_x2
        .global matmul_q4k_4x4_a55, matmul_q4k_4x4_pf1, matmul_q4k_4x4_pf2
        .global matmul_q4k_4x4_pf3, matmul_q4k_4x4_pf
        .global matmul_q4k_4x4b_a55, matmul_q4k_4x4b_pf1, matmul_q4k_4x4b_pf2
        .global matmul_q4k_4x4b_pf3, matmul_q4k_4x4b_pf
        .global matmul_q4k_4x4b_u1, matmul_q4k_4x4b_u2, matmul_q4k_4x4b_u3
        .global matmul_q4k_4x4b_u

// Q4K_HDR_SRC t: the file headers of rows 0..3 in v0..v3 ->
//   v10 / v11: sc of sub-blocks 0..3 / 4..7, v12 / v13: m, bytes [j][r]
//   v15: fp16 d of rows 0..3, then dmin of rows 0..3. Clobbers v0-v9, v14, t.
        .macro  Q4K_HDR_SRC t
        ADR_L   \t, q4k_tbl
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [\t], #64
        tbl     v8.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v4.16b   // sc|m low bits, j 0..3
        tbl     v9.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v5.16b   // j 4..7
        tbl     v6.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v6.16b   // byte of the sc high bits, j 0..3
        tbl     v7.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v7.16b   // j 4..7
        ld1     {v4.16b, v5.16b}, [\t], #32
        tbl     v4.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v4.16b   // byte of the m high bits, j 0..3
        tbl     v5.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v5.16b   // j 4..7
        ld1     {v14.16b, v15.16b}, [\t], #32
        tbl     v15.16b, {v0.16b, v1.16b, v2.16b, v3.16b}, v15.16b // d, dmin of rows 0..3
        movi    v0.16b, #0x0F
        movi    v1.16b, #0x30
        // v14: per position (j % 4 = 0, 1, 2, 3) the shift that brings the
        // value's two bits (at 2 * (j % 4)) to bits 4..5
        and     v10.16b, v8.16b, v0.16b
        ushl    v6.16b, v6.16b, v14.16b
        and     v6.16b, v6.16b, v1.16b
        orr     v10.16b, v10.16b, v6.16b
        and     v11.16b, v9.16b, v0.16b
        ushl    v7.16b, v7.16b, v14.16b
        and     v7.16b, v7.16b, v1.16b
        orr     v11.16b, v11.16b, v7.16b
        ushr    v12.16b, v8.16b, #4
        ushl    v4.16b, v4.16b, v14.16b
        and     v4.16b, v4.16b, v1.16b
        orr     v12.16b, v12.16b, v4.16b
        ushr    v13.16b, v9.16b, #4
        ushl    v5.16b, v5.16b, v14.16b
        and     v5.16b, v5.16b, v1.16b
        orr     v13.16b, v13.16b, v5.16b
        .endm

// void repack_q4k_4x4(const void *src x0, void *dst x1, uint64 M x2, uint64 K x3)
// K % 256 == 0, M % 4 == 0.
repack_q4k_4x4:
        lsr     x5, x3, #1
        add     x5, x5, x3, lsr #4      // row stride
        lsr     x6, x3, #8              // super-blocks per row
        lsr     x2, x2, #2              // 4-row groups
        lsr     x12, x3, #1             // offset of the headers in a row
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
        Q4K_HDR_SRC x17
        ushr    v4.16b, v12.16b, #4     // high bits of m, j < 4
        ushr    v5.16b, v13.16b, #4     // j >= 4
        sli     v10.16b, v4.16b, #6     // sc | (m >> 4) << 6
        sli     v11.16b, v5.16b, #6
        sli     v12.16b, v13.16b, #4    // low bits of m: j < 4 | j + 4 << 4
        stp     q10, q11, [x11], #32
        stp     q12, q15, [x11], #32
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

// Q4K_DECODE: the rearranged headers of a group's super-block at [x11]
// (x11 += 64) -> v10 / v11: sc of sub-blocks 0..3 / 4..7, v12 / v13: m,
// bytes [j][r]; v14 / v15: d / dmin of rows 0..3 (f32). Needs v25 = 0x0F;
// clobbers v0-v4.
        .macro  Q4K_DECODE
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        movi    v4.16b, #0x3F
        and     v10.16b, v0.16b, v4.16b
        and     v11.16b, v1.16b, v4.16b
        ushr    v12.16b, v0.16b, #2     // high bits of m at 4..5, 6..7 clear
        ushr    v13.16b, v1.16b, #2
        bit     v12.16b, v2.16b, v25.16b        // low bits of m, j < 4
        sri     v13.16b, v2.16b, #4             // j >= 4
        fcvtl   v14.4s, v3.4h
        fcvtl2  v15.4s, v3.8h
        .endm

// Q4K_SM2 sc, mn, lo: S_j = d * sc_j and M_j = dmin * m_j (f32, rows in
// lanes) of the two sub-blocks of a pair, whose 8 bytes [j][r] are the low
// (lo = 1: j % 4 = 0, 1) or high half of sc / mn (v10 / v12 for j < 4,
// v11 / v13 for j >= 4) -> v20 / v21: S of the low / high sub-block,
// v22 / v23: M. d / dmin: v14 / v15 from Q4K_DECODE.
        .macro  Q4K_SM2 sc, mn, lo
        .if \lo
        uxtl    v21.8h, \sc\().8b
        uxtl    v23.8h, \mn\().8b
        .else
        uxtl2   v21.8h, \sc\().16b
        uxtl2   v23.8h, \mn\().16b
        .endif
        uxtl    v20.4s, v21.4h
        uxtl2   v21.4s, v21.8h
        uxtl    v22.4s, v23.4h
        uxtl2   v23.4s, v23.8h
        ucvtf   v20.4s, v20.4s
        ucvtf   v21.4s, v21.4s
        ucvtf   v22.4s, v22.4s
        ucvtf   v23.4s, v23.4s
        fmul    v20.4s, v20.4s, v14.4s
        fmul    v21.4s, v21.4s, v14.4s
        fmul    v22.4s, v22.4s, v15.4s
        fmul    v23.4s, v23.4s, v15.4s
        .endm

// ----------------------------------------------------------------------------
// void matmul_q4k_4x4_{a55,pf1,pf2,pf3,pf}(const void *Wr x0, float *out x1, uint64 K x2,
//                            uint64 r0 x3, uint64 r1 x4)
// GEMV on the Q4_K repack (x: q8_xq, q8_xs, q8_xf).
//   v0-7 k-groups   v8-9 codes   v10-15 decoded header   v16-19 x of a pair
//   v20-23 S, M of the pair's sub-blocks   v24 acc   v25 0x0F   v26 x sums
//   v27 x scales   v28 / v30 int sums of the low / high sub-block
// ----------------------------------------------------------------------------
        .macro  Q4K_PAIR sc, mn, lo, pfn, pfop, pfdist
        Q4K_SM2 \sc, \mn, \lo
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
        ldp     q16, q17, [x13], #32    // x of the low sub-block
        ldp     q18, q19, [x13], #32    // x of the high one
        movi    v28.4s, #0
        movi    v30.4s, #0
        and     v8.16b, v0.16b, v25.16b
        and     v9.16b, v1.16b, v25.16b
        sdot    v28.4s, v8.16b, v16.4b[0]
        sdot    v28.4s, v9.16b, v16.4b[1]
        and     v8.16b, v2.16b, v25.16b
        and     v9.16b, v3.16b, v25.16b
        sdot    v28.4s, v8.16b, v16.4b[2]
        sdot    v28.4s, v9.16b, v16.4b[3]
        and     v8.16b, v4.16b, v25.16b
        and     v9.16b, v5.16b, v25.16b
        sdot    v28.4s, v8.16b, v17.4b[0]
        sdot    v28.4s, v9.16b, v17.4b[1]
        and     v8.16b, v6.16b, v25.16b
        and     v9.16b, v7.16b, v25.16b
        sdot    v28.4s, v8.16b, v17.4b[2]
        sdot    v28.4s, v9.16b, v17.4b[3]
        ushr    v0.16b, v0.16b, #4
        ushr    v1.16b, v1.16b, #4
        sdot    v30.4s, v0.16b, v18.4b[0]
        sdot    v30.4s, v1.16b, v18.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v3.16b, v3.16b, #4
        sdot    v30.4s, v2.16b, v18.4b[2]
        sdot    v30.4s, v3.16b, v18.4b[3]
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        sdot    v30.4s, v4.16b, v19.4b[0]
        sdot    v30.4s, v5.16b, v19.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v7.16b, v7.16b, #4
        sdot    v30.4s, v6.16b, v19.4b[2]
        sdot    v30.4s, v7.16b, v19.4b[3]
        ldr     d27, [x16], #8          // x scales of the two sub-blocks
        ldr     d26, [x12], #8          // and their scale * sum(x)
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
        fmls    v24.4s, v22.4s, v26.s[0]
        fmla    v24.4s, v30.4s, v21.4s
        fmls    v24.4s, v23.4s, v26.s[1]
        .endm

        .macro MM4X4Q4K name, pfn, pfop, pfdist
\name:
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
        ADR_L   x8, q8_xf
\name\()_x:                    // x14, x15, x8: x's int8 values, scales and sums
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
1:      mov     x11, x10
        mov     x13, x14
        mov     x16, x15
        mov     x12, x8
        movi    v24.4s, #0
        mov     x17, x7
2:      Q4K_DECODE
        Q4K_PAIR v10, v12, 1, \pfn, \pfop, \pfdist    // sub-blocks 0, 1
        Q4K_PAIR v10, v12, 0, \pfn, \pfop, \pfdist    // 2, 3
        Q4K_PAIR v11, v13, 1, \pfn, \pfop, \pfdist    // 4, 5
        Q4K_PAIR v11, v13, 0, \pfn, \pfop, \pfdist    // 6, 7
        subs    x17, x17, #1
        b.ne    2b
        str     q24, [x1], #16          // rows 4g .. 4g+3
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      ret
        .endm

        // matmul_q4k_4x4_a55, the copy for the in-order A55: kernels_a55.s,
        // generated by scripts/gen_a55_kernels.py and included below
        MM4X4Q4K matmul_q4k_4x4_pf1, 2, PLDL2KEEP, 6144
        MM4X4Q4K matmul_q4k_4x4_pf2, 2, PLDL2KEEP, 3072
        MM4X4Q4K matmul_q4k_4x4_pf3, 2, PLDL1STRM, 1536
        MM4X4Q4K matmul_q4k_4x4_pf, 2, PLDL1STRM, 1024

// ----------------------------------------------------------------------------
// matmul_q4k_4x4_{pf1,pf2,pf3,pf}_x2: MM4X4Q4K's _x entry for two x at once,
// the weights read and their codes taken apart once (moe_few: an expert that
// two tokens of a --mtp-spec pass chose). x14, x15, x8: the first x's int8
// values, scales and sums, its output x1; the second's at x14 + x9, x15 + x18,
// x8 + x18, its output x1 + x5. Per x every sum and every float step is that
// of MM4X4Q4K in the same order, so both outputs are its own bit for bit.
// The super-block's decoded sc / m bytes go to the stack (v10-v13 then hold
// the pair's x halves of both x); v14 / v15: d / dmin, v16-v19: the sums and
// scales of the two x, v20-v23: S, M, v24 / v26: the accumulators, v27 / v28
// and v29 / v30: the low / high sums of the two x, v8 / v9: the codes, then S
// times the x scales. x19: the second output, x20 temporary (both saved).
// ----------------------------------------------------------------------------
        .macro  Q4K_PAIR2 sc, mn, lo, pfn, pfop, pfdist
        ldr     q20, [sp, #\sc]                // Q4K_SM2 from the stack
        ldr     q22, [sp, #\mn]
        .if \lo
        uxtl    v21.8h, v20.8b
        uxtl    v23.8h, v22.8b
        .else
        uxtl2   v21.8h, v20.16b
        uxtl2   v23.8h, v22.16b
        .endif
        uxtl    v20.4s, v21.4h
        uxtl2   v21.4s, v21.8h
        uxtl    v22.4s, v23.4h
        uxtl2   v23.4s, v23.8h
        ucvtf   v20.4s, v20.4s
        ucvtf   v21.4s, v21.4s
        ucvtf   v22.4s, v22.4s
        ucvtf   v23.4s, v23.4s
        fmul    v20.4s, v20.4s, v14.4s
        fmul    v21.4s, v21.4s, v14.4s
        fmul    v22.4s, v22.4s, v15.4s
        fmul    v23.4s, v23.4s, v15.4s
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
        add     x20, x13, x9
        ldp     q10, q11, [x13], #32    // the first x of the low sub-block
        ldp     q12, q13, [x20]         // the second's
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        and     v8.16b, v0.16b, v25.16b
        and     v9.16b, v1.16b, v25.16b
        sdot    v27.4s, v8.16b, v10.4b[0]
        sdot    v27.4s, v9.16b, v10.4b[1]
        sdot    v29.4s, v8.16b, v12.4b[0]
        sdot    v29.4s, v9.16b, v12.4b[1]
        and     v8.16b, v2.16b, v25.16b
        and     v9.16b, v3.16b, v25.16b
        sdot    v27.4s, v8.16b, v10.4b[2]
        sdot    v27.4s, v9.16b, v10.4b[3]
        sdot    v29.4s, v8.16b, v12.4b[2]
        sdot    v29.4s, v9.16b, v12.4b[3]
        and     v8.16b, v4.16b, v25.16b
        and     v9.16b, v5.16b, v25.16b
        sdot    v27.4s, v8.16b, v11.4b[0]
        sdot    v27.4s, v9.16b, v11.4b[1]
        sdot    v29.4s, v8.16b, v13.4b[0]
        sdot    v29.4s, v9.16b, v13.4b[1]
        and     v8.16b, v6.16b, v25.16b
        and     v9.16b, v7.16b, v25.16b
        sdot    v27.4s, v8.16b, v11.4b[2]
        sdot    v27.4s, v9.16b, v11.4b[3]
        sdot    v29.4s, v8.16b, v13.4b[2]
        sdot    v29.4s, v9.16b, v13.4b[3]
        add     x20, x13, x9
        ldp     q10, q11, [x13], #32    // the first x of the high sub-block
        ldp     q12, q13, [x20]         // the second's
        ushr    v0.16b, v0.16b, #4
        ushr    v1.16b, v1.16b, #4
        sdot    v28.4s, v0.16b, v10.4b[0]
        sdot    v28.4s, v1.16b, v10.4b[1]
        sdot    v30.4s, v0.16b, v12.4b[0]
        sdot    v30.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v3.16b, v3.16b, #4
        sdot    v28.4s, v2.16b, v10.4b[2]
        sdot    v28.4s, v3.16b, v10.4b[3]
        sdot    v30.4s, v2.16b, v12.4b[2]
        sdot    v30.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        sdot    v28.4s, v4.16b, v11.4b[0]
        sdot    v28.4s, v5.16b, v11.4b[1]
        sdot    v30.4s, v4.16b, v13.4b[0]
        sdot    v30.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v7.16b, v7.16b, #4
        sdot    v28.4s, v6.16b, v11.4b[2]
        sdot    v28.4s, v7.16b, v11.4b[3]
        sdot    v30.4s, v6.16b, v13.4b[2]
        sdot    v30.4s, v7.16b, v13.4b[3]
        ldr     d17, [x16, x18]         // the second x's scales and sums
        ldr     d16, [x12, x18]
        ldr     d19, [x16], #8          // the first's
        ldr     d18, [x12], #8
        scvtf   v27.4s, v27.4s
        scvtf   v28.4s, v28.4s
        scvtf   v29.4s, v29.4s
        scvtf   v30.4s, v30.4s
        fmul    v8.4s, v20.4s, v19.s[0]
        fmul    v9.4s, v21.4s, v19.s[1]
        .if \pfn
        prfm    #\pfop, [x11, #\pfdist]
        .if \pfn > 1
        prfm    #\pfop, [x11, #(\pfdist + 64)]
        .endif
        .endif
        fmla    v24.4s, v27.4s, v8.4s
        fmls    v24.4s, v22.4s, v18.s[0]
        fmla    v24.4s, v28.4s, v9.4s
        fmls    v24.4s, v23.4s, v18.s[1]
        fmul    v8.4s, v20.4s, v17.s[0]
        fmul    v9.4s, v21.4s, v17.s[1]
        fmla    v26.4s, v29.4s, v8.4s
        fmls    v26.4s, v22.4s, v16.s[0]
        fmla    v26.4s, v30.4s, v9.4s
        fmls    v26.4s, v23.4s, v16.s[1]
        .endm

        .macro MM4X4Q4K2 name, pfn, pfop, pfdist
\name\()_x2:
        stp     x19, x20, [sp, #-80]!   // and 64 bytes: the sc / m bytes
        cmp     x4, x3
        b.ls    9f
        lsr     x19, x2, #1             // (x5: the second output's delta)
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
1:      mov     x11, x10
        mov     x13, x14
        mov     x16, x15
        mov     x12, x8
        movi    v24.4s, #0
        movi    v26.4s, #0
        mov     x17, x7
2:      Q4K_DECODE
        stp     q10, q11, [sp, #16]
        stp     q12, q13, [sp, #48]
        Q4K_PAIR2 16, 48, 1, \pfn, \pfop, \pfdist   // sub-blocks 0, 1
        Q4K_PAIR2 16, 48, 0, \pfn, \pfop, \pfdist   // 2, 3
        Q4K_PAIR2 32, 64, 1, \pfn, \pfop, \pfdist   // 4, 5
        Q4K_PAIR2 32, 64, 0, \pfn, \pfop, \pfdist   // 6, 7
        subs    x17, x17, #1
        b.ne    2b
        str     q24, [x1], #16          // rows 4g .. 4g+3
        str     q26, [x19], #16
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      ldp     x19, x20, [sp], #80
        ret
        .endm

        MM4X4Q4K2 matmul_q4k_4x4_pf1, 2, PLDL2KEEP, 6144
        MM4X4Q4K2 matmul_q4k_4x4_pf2, 2, PLDL2KEEP, 3072
        MM4X4Q4K2 matmul_q4k_4x4_pf3, 2, PLDL1STRM, 1536
        MM4X4Q4K2 matmul_q4k_4x4_pf, 2, PLDL1STRM, 1024

// ----------------------------------------------------------------------------
// Batched prefill GEMM on the Q4_K repack, 4 rows x 4 tokens: per sub-block
// the k-group vectors are read and unpacked once for four tokens (AND #15 for
// the low, USHR #4 for the high sub-block of a pair), as in MM4X4BQ4. The
// headers of a 4-row group are decoded once for all token passes into a stack
// table of S_j, M_j (256 bytes per super-block, the products of the GEMV, so
// the outputs keep its bits; Qwen3-0.6B prefill +12% on four A76, +6% on
// one, results/q4-arm.txt).
//   v0-1 k-group vector and codes   v2-9 x of tokens A-D   v10-15 header
//   v16-19 int sums   v20-23 acc of tokens A-D   v24/v25 S/M of the sub-block
//   v26 0x0F   v27-28 x scale, x sums   v29-31 temporaries
// ----------------------------------------------------------------------------
        .macro  Q4KBKG off, lane, xa, xb, xc, xd, hi
        ldr     q0, [x11, #\off]
        .if \hi
        ushr    v1.16b, v0.16b, #4
        .else
        and     v1.16b, v0.16b, v26.16b
        .endif
        sdot    v16.4s, v1.16b, \xa\().4b[\lane]
        sdot    v17.4s, v1.16b, \xb\().4b[\lane]
        sdot    v18.4s, v1.16b, \xc\().4b[\lane]
        sdot    v19.4s, v1.16b, \xd\().4b[\lane]
        .endm

// One sub-block: S_j, M_j from the table at x0 (Q4K_SM of the group, once
// for all token passes); x (32 bytes per token) at x13, x23, x24, x25; x
// scales at x16, x26, x27, x28, x sums at those + x8; k-group vectors at
// x11 + 0 .. 112.
        .macro  Q4KBSUB hi
        ldp     q24, q25, [x0], #32
        ldp     q2, q3, [x13], #32
        ldp     q4, q5, [x23], #32
        ldp     q6, q7, [x24], #32
        ldp     q8, q9, [x25], #32
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        Q4KBKG  0,   0, v2, v4, v6, v8, \hi
        Q4KBKG  16,  1, v2, v4, v6, v8, \hi
        Q4KBKG  32,  2, v2, v4, v6, v8, \hi
        Q4KBKG  48,  3, v2, v4, v6, v8, \hi
        Q4KBKG  64,  0, v3, v5, v7, v9, \hi
        Q4KBKG  80,  1, v3, v5, v7, v9, \hi
        Q4KBKG  96,  2, v3, v5, v7, v9, \hi
        Q4KBKG  112, 3, v3, v5, v7, v9, \hi
        scvtf   v16.4s, v16.4s
        scvtf   v17.4s, v17.4s
        scvtf   v18.4s, v18.4s
        scvtf   v19.4s, v19.4s
        Q4KB_TOK x16, v16, v20
        Q4KB_TOK x26, v17, v21
        Q4KB_TOK x27, v18, v22
        Q4KB_TOK x28, v19, v23
        .endm

        .macro  Q4KB_TOK xs, sum, acc
        ldr     s27, [\xs, x8]          // scale * sum(x) of the token's block (q8b_xf)
        ldr     s28, [\xs], #4          // its scale
        fmul    v29.4s, v24.4s, v28.s[0]
        fmla    \acc\().4s, \sum\().4s, v29.4s
        fmls    \acc\().4s, v25.4s, v27.s[0]
        .endm

        .macro MM4X4BQ4K name, pfn, pfop, pfdist
\name:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        sub     sp, sp, #(Q8_MAX_K / 256 * 256)    // table of S_j, M_j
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
1:      mov     x11, x10                // the group's headers -> table
        mov     x3, sp
        mov     x17, x12
        movi    v25.16b, #0x0F
4:      Q4K_DECODE
        add     x11, x11, #512          // past the super-block's codes
        Q4K_SM2 v10, v12, 1
        stp     q20, q22, [x3], #32     // S_j, M_j of sub-block 0
        stp     q21, q23, [x3], #32     // 1
        Q4K_SM2 v10, v12, 0
        stp     q20, q22, [x3], #32
        stp     q21, q23, [x3], #32
        Q4K_SM2 v11, v13, 1
        stp     q20, q22, [x3], #32
        stp     q21, q23, [x3], #32
        Q4K_SM2 v11, v13, 0
        stp     q20, q22, [x3], #32
        stp     q21, q23, [x3], #32
        subs    x17, x17, #1
        b.ne    4b
        movi    v26.16b, #0x0F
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
        ldr     x8, =Q8B_XF_OFF         // q8b_xf - q8b_xs
        mov     x0, sp                  // S_j, M_j of the group
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        mov     x17, x12
3:      add     x11, x11, #64           // past the headers
        Q4KBSUB 0                       // sub-block 0: low codes of pair 0
        Q4KBSUB 1                       // 1: high codes of pair 0
        add     x11, x11, #128
        Q4KBSUB 0                       // 2, 3: pair 1
        Q4KBSUB 1
        add     x11, x11, #128
        Q4KBSUB 0                       // 4, 5
        Q4KBSUB 1
        add     x11, x11, #128
        Q4KBSUB 0                       // 6, 7
        Q4KBSUB 1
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
9:      add     sp, sp, #(Q8_MAX_K / 256 * 256)
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .endm

        // matmul_q4k_4x4b_a55, the copy for the in-order A55: kernels_a55.s
        MM4X4BQ4K matmul_q4k_4x4b_pf1, 2, PLDL2KEEP, 12288
        MM4X4BQ4K matmul_q4k_4x4b_pf2, 2, PLDL2KEEP, 6144
        MM4X4BQ4K matmul_q4k_4x4b_pf3, 2, PLDL2KEEP, 4096
        MM4X4BQ4K matmul_q4k_4x4b_pf, 2, PLDL2KEEP, 3072

// ----------------------------------------------------------------------------
// A76 batched prefill on the Q4_K repack for passes of more than 4 tokens,
// as matmul_q4_0_4x4b_u* for Q4_0: each 4-row group is unpacked once per pass
// into a copy on the stack, 160 bytes per sub-block of 32 weights: the 8
// k-group vectors of its codes as bytes 0..15 (AND #15 for the low, USHR #4
// for the high sub-block of a pair), then S_j and M_j of the 4 rows (Q4K_SM2,
// the products of the in-place kernels). BLK4K computes 4 tokens at a time
// from the copy: 32 SDOT on the codes as they are, SCVTF, and per token
// S_j * x scale, FMLA, FMLS of M_j * x sum, the steps and order of
// matmul_q4k_4x4b_pf*, so the outputs keep their bits; per sub-block and 4
// tokens 52 SIMD operations instead of 60, and the unpacking is paid once per
// pass instead of once per 4 tokens. That pays from 5 tokens (two tiles) on:
// one A76 with 5-8 tokens takes 2.21-2.23 cycles per row, token and block
// against 2.47-2.54 in place (Q4_0 gains only from 9). With up to 4 tokens
// both are level, and such a pass goes to the in-place kernel \direct.
// While it computes a group it prefetches the next group of the tensor into
// L2, one line per sub-block (8 of the 9 lines of a source super-block per 4
// tokens), so the next unpacking reads L2 instead of DRAM; the unpacking
// itself prefetches \pfdist ahead, as the in-place kernel does.
//   x0 W, x1 out, x2 K, x3 r0, x4 r1: the contract of matmul_q4k_4x4b_pf.
//   v0-7 codes   v8-15 x of tokens A-D   v16-19 int sums   v20-23 acc of
//   tokens A-D   v24/v25 S_j/M_j   v26-27 S_j * x scale   v28-31 x scales, sums
// ----------------------------------------------------------------------------
        .equ    Q4KU_SUB, 160                   // bytes of a sub-block in the copy
        .equ    Q4KU_BUF, Q8_MAX_K / 32 * Q4KU_SUB      // one group: 80 KiB
        .if     Q4KU_BUF % 4096
        .error  "Q4KU_BUF must be a multiple of 4096 (sub sp, #n, lsl #12)"
        .endif

// Q4KU_PAIR sc, mn, lo, pfdist: block pair p of a source super-block (x11)
// into sub-blocks 2p, 2p+1 of the copy (x9): [k-groups 0-3][4-7][S_j][M_j],
// S_j, M_j from Q4K_SM2 sc, mn, lo. Needs v25 = 0x0F.
        .macro  Q4KU_PAIR sc, mn, lo, pfdist
        prfm    PLDL2KEEP, [x11, #\pfdist]
        prfm    PLDL2KEEP, [x11, #(\pfdist + 64)]
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
        Q4K_SM2 \sc, \mn, \lo
        and     v16.16b, v0.16b, v25.16b
        and     v17.16b, v1.16b, v25.16b
        and     v18.16b, v2.16b, v25.16b
        and     v19.16b, v3.16b, v25.16b
        ushr    v26.16b, v0.16b, #4
        ushr    v27.16b, v1.16b, #4
        ushr    v28.16b, v2.16b, #4
        ushr    v29.16b, v3.16b, #4
        stp     q16, q17, [x9]
        stp     q18, q19, [x9, #32]
        stp     q26, q27, [x9, #160]
        stp     q28, q29, [x9, #192]
        and     v16.16b, v4.16b, v25.16b
        and     v17.16b, v5.16b, v25.16b
        and     v18.16b, v6.16b, v25.16b
        and     v19.16b, v7.16b, v25.16b
        ushr    v26.16b, v4.16b, #4
        ushr    v27.16b, v5.16b, #4
        ushr    v28.16b, v6.16b, #4
        ushr    v29.16b, v7.16b, #4
        stp     q16, q17, [x9, #64]
        stp     q18, q19, [x9, #96]
        stp     q20, q22, [x9, #128]    // S_j, M_j of the low sub-block
        stp     q26, q27, [x9, #224]
        stp     q28, q29, [x9, #256]
        stp     q21, q23, [x9, #288]    // of the high one
        add     x9, x9, #(2 * Q4KU_SUB)
        .endm

// BLK4K: one sub-block of the copy (x11) for tokens A-D, software-pipelined
// as BLK4: its k-groups 0-3 (v0-v3) and their x (v8, v10, v12, v14) are
// loaded; while their SDOTs run, k-groups 4-7 and their x load, then S_j, M_j
// and k-groups 0-3 of the next sub-block and their x (the last ones read 64
// bytes past the copy and 16 past the x of each token, not used).
        .macro  BLK4K
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ldr     q9, [x13], #16
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ldr     q11, [x23], #16
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ldr     q13, [x24], #16
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ldr     q15, [x25], #16
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ldp     q24, q25, [x11], #32    // S_j, M_j
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ldr     q8, [x13], #16
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ldr     q10, [x23], #16
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldr     q12, [x24], #16
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldr     q14, [x25], #16
        ldr     s30, [x16, x8]          // x sum (q8b_xf) and scale of A, B
        ldr     s28, [x16], #4
        ldr     s31, [x26, x8]
        ldr     s29, [x26], #4
        scvtf   v16.4s, v16.4s
        scvtf   v17.4s, v17.4s
        fmul    v26.4s, v24.4s, v28.s[0]
        fmul    v27.4s, v24.4s, v29.s[0]
        scvtf   v18.4s, v18.4s
        scvtf   v19.4s, v19.4s
        fmla    v20.4s, v16.4s, v26.4s
        fmla    v21.4s, v17.4s, v27.4s
        fmls    v20.4s, v25.4s, v30.s[0]
        fmls    v21.4s, v25.4s, v31.s[0]
        ldr     s30, [x27, x8]          // C, D
        ldr     s28, [x27], #4
        ldr     s31, [x28, x8]
        ldr     s29, [x28], #4
        fmul    v26.4s, v24.4s, v28.s[0]
        fmul    v27.4s, v24.4s, v29.s[0]
        fmla    v22.4s, v18.4s, v26.4s
        fmla    v23.4s, v19.4s, v27.4s
        fmls    v22.4s, v25.4s, v30.s[0]
        fmls    v23.4s, v25.4s, v31.s[0]
        .endm

        .macro  NEXTGRP                 // a line of the next group into L2
        prfm    PLDL2KEEP, [x9]
        add     x9, x9, #64
        cmp     x9, x5
        csel    x9, x9, x5, lo          // then its last line again
        .endm

        .macro MM4X4BQ4KU name, direct, pfdist
\name:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        cmp     x9, #4
        b.ls    \direct                 // same arguments
        cmp     x4, x3
        b.ls    9f
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        sub     x9, sp, #(Q4KU_BUF / 4096 + 1), lsl #12
        and     x9, x9, #~4095          // the copy at a page start
        mov     sp, x9
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4      // row stride K/2 + K/16
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // group of row r0
        add     x1, x1, x3, lsl #2      // out of token 0, row r0
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x12, x2, #8             // super-blocks
        ADR_L   x19, g_mm_b
        ldr     x19, [x19]
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
        ldr     x8, =Q8B_XF_OFF         // q8b_xf - q8b_xs
1:      mov     x11, x10                // unpack the group into the copy
        mov     x9, sp
        mov     x17, x12
        movi    v25.16b, #0x0F
4:      prfm    PLDL2KEEP, [x11, #\pfdist]
        Q4K_DECODE                      // x11: codes of pair 0
        Q4KU_PAIR v10, v12, 1, \pfdist  // sub-blocks 0, 1
        Q4KU_PAIR v10, v12, 0, \pfdist  // 2, 3
        Q4KU_PAIR v11, v13, 1, \pfdist  // 4, 5
        Q4KU_PAIR v11, v13, 0, \pfdist  // 6, 7
        subs    x17, x17, #1
        b.ne    4b
        add     x9, x10, x6             // the next group, into L2 meanwhile
        add     x5, x9, x6
        sub     x5, x5, #64             // its last line
        ADR_L   x14, q8b_xq             // token A slots
        ADR_L   x15, q8b_xs
        mov     x21, x1                 // out of token A
        mov     x22, x19                // tokens left
2:      mov     x7, #XQ_STRIDE          // slots of tokens B, C, D: A + 1, 2, 3,
        mov     x3, #XS_STRIDE          // or A itself past the last token
        cmp     x22, #2
        csel    x23, x7, xzr, hs
        csel    x26, x3, xzr, hs
        cmp     x22, #3
        lsl     x24, x7, #1
        lsl     x27, x3, #1
        csel    x24, x24, xzr, hs
        csel    x27, x27, xzr, hs
        cmp     x22, #4
        add     x25, x7, x7, lsl #1
        add     x28, x3, x3, lsl #1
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
        mov     x11, sp                 // the copy
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64   // k-groups 0-3
        ldr     q8, [x13], #16          // of sub-block 0 and their x
        ldr     q10, [x23], #16
        ldr     q12, [x24], #16
        ldr     q14, [x25], #16
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        lsl     x17, x12, #2            // sub-block pairs
3:      BLK4K
        NEXTGRP
        BLK4K
        NEXTGRP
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
        mov     x3, #XS_STRIDE
        add     x15, x15, x3, lsl #2
        subs    x22, x22, #4
        b.ne    2b
5:      add     x1, x1, #16
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
9:      ret
        .ltorg
        .endm

        MM4X4BQ4KU matmul_q4k_4x4b_u1, matmul_q4k_4x4b_pf1, 12288
        MM4X4BQ4KU matmul_q4k_4x4b_u2, matmul_q4k_4x4b_pf2, 6144
        MM4X4BQ4KU matmul_q4k_4x4b_u3, matmul_q4k_4x4b_pf3, 4096
        MM4X4BQ4KU matmul_q4k_4x4b_u, matmul_q4k_4x4b_pf, 3072


// ============================================================================
// Q5_K (the experts' down rows of Qwen4's UD-Q4_K_S), on the Q4_K layout:
// asm Q5_K rows (scripts/export_gguf_q4.py) are the asm Q4_K rows of the low
// 4 bits, then per super-block 32 bytes of the fifth bits, 8 per pair of
// sub-blocks: byte b of part P (k-groups 4P .. 4P + 3 of the repack) holds,
// for k-group kg = 4P + k and code byte j = 4 kg + b of the pair, the fifth
// bit of the first sub-block's value j at bit 2k and of the second's at bit
// 2k + 1. repack_q5k_4x4: per group of 4 rows and super-block [64 B: the
// Q4_K headers][per pair: its 128 B of k-groups as Q4_K, then H0, H1: the
// rows' parts 0 and 1, rows 0..3 x 4 bytes] = 704 B, the 4 rows' bytes. So
// the byte of H at the position of a code byte in its k-group vector has
// that code's fifth bits at 2k (first sub-block) and 2k + 1: a shift brings
// one of them to bit 4 and BIT with 0x10 inserts it above the nibble; the
// kernels are those of Q4_K with that on the codes.
// ============================================================================
        .global repack_q5k_4x4
        .global matmul_q5k_4x4_a55, matmul_q5k_4x4_pf1, matmul_q5k_4x4_pf2
        .global matmul_q5k_4x4_pf3, matmul_q5k_4x4_pf
        .global matmul_q5k_4x4_a55_x, matmul_q5k_4x4_pf1_x, matmul_q5k_4x4_pf2_x
        .global matmul_q5k_4x4_pf3_x, matmul_q5k_4x4_pf_x
        .global matmul_q5k_4x4_pf1_x2, matmul_q5k_4x4_pf2_x2, matmul_q5k_4x4_pf3_x2
        .global matmul_q5k_4x4_pf_x2
        .global matmul_q5k_4x4b_a55, matmul_q5k_4x4b_pf1, matmul_q5k_4x4b_pf2
        .global matmul_q5k_4x4b_pf3, matmul_q5k_4x4b_pf
        .global matmul_q5k_4x4b_u1, matmul_q5k_4x4b_u2, matmul_q5k_4x4b_u3
        .global matmul_q5k_4x4b_u

// void repack_q5k_4x4(const void *src x0, void *dst x1, uint64 M x2, uint64 K x3)
// K % 256 == 0, M % 4 == 0.
repack_q5k_4x4:
        lsr     x5, x3, #1
        add     x5, x5, x3, lsr #4
        add     x5, x5, x3, lsr #3      // row stride K/2 + K/16 + K/8
        lsr     x6, x3, #8              // super-blocks per row
        lsr     x2, x2, #2              // 4-row groups
        lsr     x12, x3, #1             // offset of the headers in a row
        add     x8, x12, x3, lsr #4     // of the fifth bits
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
        Q4K_HDR_SRC x17
        ushr    v4.16b, v12.16b, #4     // as repack_q4k_4x4
        ushr    v5.16b, v13.16b, #4
        sli     v10.16b, v4.16b, #6
        sli     v11.16b, v5.16b, #6
        sli     v12.16b, v13.16b, #4
        stp     q10, q11, [x11], #32
        stp     q12, q15, [x11], #32
        lsl     x14, x13, #7            // the super-block's codes in a row
        add     x15, x8, x13, lsl #5    // its fifth bits
        mov     x16, #4
5:      add     x17, x0, x14
        ldp     q0, q1, [x17]
        add     x17, x7, x14
        ldp     q2, q3, [x17]
        add     x17, x9, x14
        ldp     q4, q5, [x17]
        add     x17, x10, x14
        ldp     q6, q7, [x17]
        TRN4ST  v0, v2, v4, v6
        TRN4ST  v1, v3, v5, v7
        ldr     d0, [x0, x15]           // the pair's 8 bytes of each row
        ldr     d1, [x7, x15]
        ldr     d2, [x9, x15]
        ldr     d3, [x10, x15]
        zip1    v4.4s, v0.4s, v1.4s     // r0 P0, r1 P0, r0 P1, r1 P1
        zip1    v5.4s, v2.4s, v3.4s
        zip1    v6.2d, v4.2d, v5.2d     // H0: part 0 of rows 0..3
        zip2    v7.2d, v4.2d, v5.2d     // H1
        stp     q6, q7, [x11], #32
        add     x14, x14, #32
        add     x15, x15, #8
        subs    x16, x16, #1
        b.ne    5b
        add     x13, x13, #1
        b       2b
3:      add     x0, x0, x5, lsl #2
        add     x1, x1, x5, lsl #2
        sub     x2, x2, #1
        b       1b
4:      ret

// Q5HB dst, h, sh, mask, tmp: bit 4 of dst = bit (4 - sh) of h (sh > 0: a
// left shift, sh < 0: a right shift)
        .macro  Q5HB dst, h, sh, mask, tmp
        .if \sh > 0
        shl     \tmp\().16b, \h\().16b, #\sh
        bit     \dst\().16b, \tmp\().16b, \mask\().16b
        .elseif \sh == 0
        bit     \dst\().16b, \h\().16b, \mask\().16b
        .else
        ushr    \tmp\().16b, \h\().16b, #(-(\sh))
        bit     \dst\().16b, \tmp\().16b, \mask\().16b
        .endif
        .endm

// ----------------------------------------------------------------------------
// void matmul_q5k_4x4_{a55,pf1,pf2,pf3,pf}(const void *Wr x0, float *out x1, uint64 K x2,
//                            uint64 r0 x3, uint64 r1 x4)
// GEMV on the Q5_K repack (x: q8_xq, q8_xs, q8_xf): MM4X4Q4K's registers,
// the pair's H0 / H1 in v29 / v31, 0x10 in v26 and a temporary v27 until
// they get the x sums and scales.
// ----------------------------------------------------------------------------
        .macro  Q5K_KG code, kg, h, xl, xh, lane
        and     v8.16b, \code\().16b, v25.16b
        Q5HB    v8, \h, (4 - 2 * \kg), v26, v27
        sdot    v28.4s, v8.16b, \xl\().4b[\lane]
        ushr    \code\().16b, \code\().16b, #4
        Q5HB    \code, \h, (3 - 2 * \kg), v26, v27
        sdot    v30.4s, \code\().16b, \xh\().4b[\lane]
        .endm

        .macro  Q5K_PAIR sc, mn, lo, pfn, pfop, pfdist
        Q4K_SM2 \sc, \mn, \lo
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
        ldp     q29, q31, [x11], #32    // H0, H1
        ldp     q16, q17, [x13], #32    // x of the low sub-block
        ldp     q18, q19, [x13], #32    // x of the high one
        movi    v28.4s, #0
        movi    v30.4s, #0
        movi    v26.16b, #0x10
        Q5K_KG  v0, 0, v29, v16, v18, 0
        Q5K_KG  v1, 1, v29, v16, v18, 1
        Q5K_KG  v2, 2, v29, v16, v18, 2
        Q5K_KG  v3, 3, v29, v16, v18, 3
        Q5K_KG  v4, 0, v31, v17, v19, 0
        Q5K_KG  v5, 1, v31, v17, v19, 1
        Q5K_KG  v6, 2, v31, v17, v19, 2
        Q5K_KG  v7, 3, v31, v17, v19, 3
        ldr     d27, [x16], #8          // x scales of the two sub-blocks
        ldr     d26, [x12], #8          // and their scale * sum(x)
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
        fmls    v24.4s, v22.4s, v26.s[0]
        fmla    v24.4s, v30.4s, v21.4s
        fmls    v24.4s, v23.4s, v26.s[1]
        .endm

        .macro MM4X4Q5K name, pfn, pfop, pfdist
\name:
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
        ADR_L   x8, q8_xf
\name\()_x:                    // x14, x15, x8: x's int8 values, scales and sums
        cmp     x4, x3                  // (moe_down_item: an expert's own x)
        b.ls    9f
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        add     x5, x5, x2, lsr #3      // row stride
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x7, x2, #8              // super-blocks
        movi    v25.16b, #0x0F
1:      mov     x11, x10
        mov     x13, x14
        mov     x16, x15
        mov     x12, x8
        movi    v24.4s, #0
        mov     x17, x7
2:      Q4K_DECODE
        Q5K_PAIR v10, v12, 1, \pfn, \pfop, \pfdist    // sub-blocks 0, 1
        Q5K_PAIR v10, v12, 0, \pfn, \pfop, \pfdist    // 2, 3
        Q5K_PAIR v11, v13, 1, \pfn, \pfop, \pfdist    // 4, 5
        Q5K_PAIR v11, v13, 0, \pfn, \pfop, \pfdist    // 6, 7
        subs    x17, x17, #1
        b.ne    2b
        str     q24, [x1], #16          // rows 4g .. 4g+3
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      ret
        .endm

        MM4X4Q5K matmul_q5k_4x4_a55, 2, PLDL2KEEP, 3072
        MM4X4Q5K matmul_q5k_4x4_pf1, 2, PLDL2KEEP, 6144
        MM4X4Q5K matmul_q5k_4x4_pf2, 2, PLDL2KEEP, 3072
        MM4X4Q5K matmul_q5k_4x4_pf3, 2, PLDL1STRM, 1536
        MM4X4Q5K matmul_q5k_4x4_pf, 2, PLDL1STRM, 1024  // a third prefetch for the 176 B of
                                                        // a pair: down +1 ms a token (window 25)

// ----------------------------------------------------------------------------
// matmul_q5k_4x4_{pf1,pf2,pf3,pf}_x2: MM4X4Q5K's _x entry for two x at once
// (moe_few's down of an expert two tokens chose), the arguments as for
// matmul_q4k_4x4_*_x2 (x9, x18, x5: the second x's and output's deltas). The
// low halves of all 8 code vectors with their fifth bits first, then the high
// ones, for both x in turn (integer sums: the order is free); per x every
// float step is MM4X4Q5K's in its order, so both outputs are its own bit for
// bit. v0-v7 the codes, v8 a value, v9 / v10 H0 / H1, v11-v14 the x halves
// (v11, v12 the first x, v13, v14 the second), v16-v19 S, M, v20 / v21 the
// accumulators, v22 0x0F, v23 0x10, v24 Q5HB's temporary, v25 / v26 and v27 /
// v28 the low / high sums, v29 / v30 d / dmin; the sc / m bytes on the stack.
// ----------------------------------------------------------------------------
        .macro  Q5K_LO2 code, kg, h, xa, xb
        and     v8.16b, \code\().16b, v22.16b
        Q5HB    v8, \h, (4 - 2 * \kg), v23, v24
        sdot    v25.4s, v8.16b, \xa\().4b[\kg]
        sdot    v27.4s, v8.16b, \xb\().4b[\kg]
        .endm
        .macro  Q5K_HI2 code, kg, h, xa, xb
        ushr    \code\().16b, \code\().16b, #4
        Q5HB    \code, \h, (3 - 2 * \kg), v23, v24
        sdot    v26.4s, \code\().16b, \xa\().4b[\kg]
        sdot    v28.4s, \code\().16b, \xb\().4b[\kg]
        .endm

        .macro  Q5K_PAIR2 sc, mn, lo, pfn, pfop, pfdist
        ldr     q16, [sp, #\sc]                // Q4K_SM2 from the stack
        ldr     q18, [sp, #\mn]
        .if \lo
        uxtl    v17.8h, v16.8b
        uxtl    v19.8h, v18.8b
        .else
        uxtl2   v17.8h, v16.16b
        uxtl2   v19.8h, v18.16b
        .endif
        uxtl    v16.4s, v17.4h
        uxtl2   v17.4s, v17.8h
        uxtl    v18.4s, v19.4h
        uxtl2   v19.4s, v19.8h
        ucvtf   v16.4s, v16.4s
        ucvtf   v17.4s, v17.4s
        ucvtf   v18.4s, v18.4s
        ucvtf   v19.4s, v19.4s
        fmul    v16.4s, v16.4s, v29.4s
        fmul    v17.4s, v17.4s, v29.4s
        fmul    v18.4s, v18.4s, v30.4s
        fmul    v19.4s, v19.4s, v30.4s
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
        ldp     q9, q10, [x11], #32     // H0, H1
        add     x20, x13, x9
        ldp     q11, q12, [x13], #32    // the first x of the low sub-block
        ldp     q13, q14, [x20]         // the second's
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        Q5K_LO2 v0, 0, v9, v11, v13
        Q5K_LO2 v1, 1, v9, v11, v13
        Q5K_LO2 v2, 2, v9, v11, v13
        Q5K_LO2 v3, 3, v9, v11, v13
        Q5K_LO2 v4, 0, v10, v12, v14
        Q5K_LO2 v5, 1, v10, v12, v14
        Q5K_LO2 v6, 2, v10, v12, v14
        Q5K_LO2 v7, 3, v10, v12, v14
        add     x20, x13, x9
        ldp     q11, q12, [x13], #32    // the first x of the high sub-block
        ldp     q13, q14, [x20]         // the second's
        Q5K_HI2 v0, 0, v9, v11, v13
        Q5K_HI2 v1, 1, v9, v11, v13
        Q5K_HI2 v2, 2, v9, v11, v13
        Q5K_HI2 v3, 3, v9, v11, v13
        Q5K_HI2 v4, 0, v10, v12, v14
        Q5K_HI2 v5, 1, v10, v12, v14
        Q5K_HI2 v6, 2, v10, v12, v14
        Q5K_HI2 v7, 3, v10, v12, v14
        ldr     d1, [x16, x18]          // the second x's scales and sums
        ldr     d0, [x12, x18]
        ldr     d3, [x16], #8           // the first's
        ldr     d2, [x12], #8
        scvtf   v25.4s, v25.4s
        scvtf   v26.4s, v26.4s
        scvtf   v27.4s, v27.4s
        scvtf   v28.4s, v28.4s
        fmul    v4.4s, v16.4s, v3.s[0]
        fmul    v5.4s, v17.4s, v3.s[1]
        .if \pfn
        prfm    #\pfop, [x11, #\pfdist]
        .if \pfn > 1
        prfm    #\pfop, [x11, #(\pfdist + 64)]
        .endif
        .endif
        fmla    v20.4s, v25.4s, v4.4s
        fmls    v20.4s, v18.4s, v2.s[0]
        fmla    v20.4s, v26.4s, v5.4s
        fmls    v20.4s, v19.4s, v2.s[1]
        fmul    v4.4s, v16.4s, v1.s[0]
        fmul    v5.4s, v17.4s, v1.s[1]
        fmla    v21.4s, v27.4s, v4.4s
        fmls    v21.4s, v18.4s, v0.s[0]
        fmla    v21.4s, v28.4s, v5.4s
        fmls    v21.4s, v19.4s, v0.s[1]
        .endm

        .macro MM4X4Q5K2 name, pfn, pfop, pfdist
\name\()_x2:
        stp     x19, x20, [sp, #-80]!   // and 64 bytes: the sc / m bytes
        cmp     x4, x3
        b.ls    9f
        lsr     x19, x2, #1
        add     x19, x19, x2, lsr #4
        add     x19, x19, x2, lsr #3    // row stride
        lsl     x6, x19, #2             // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        add     x19, x1, x5             // the second output
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x7, x2, #8              // super-blocks
        movi    v22.16b, #0x0F
        movi    v23.16b, #0x10
1:      mov     x11, x10
        mov     x13, x14
        mov     x16, x15
        mov     x12, x8
        movi    v20.4s, #0
        movi    v21.4s, #0
        mov     x17, x7
2:      movi    v25.16b, #0x0F          // (Q4K_DECODE's mask)
        Q4K_DECODE
        stp     q10, q11, [sp, #16]
        stp     q12, q13, [sp, #48]
        mov     v29.16b, v14.16b
        mov     v30.16b, v15.16b
        Q5K_PAIR2 16, 48, 1, \pfn, \pfop, \pfdist   // sub-blocks 0, 1
        Q5K_PAIR2 16, 48, 0, \pfn, \pfop, \pfdist   // 2, 3
        Q5K_PAIR2 32, 64, 1, \pfn, \pfop, \pfdist   // 4, 5
        Q5K_PAIR2 32, 64, 0, \pfn, \pfop, \pfdist   // 6, 7
        subs    x17, x17, #1
        b.ne    2b
        str     q20, [x1], #16          // rows 4g .. 4g+3
        str     q21, [x19], #16
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      ldp     x19, x20, [sp], #80
        ret
        .endm

        MM4X4Q5K2 matmul_q5k_4x4_pf1, 2, PLDL2KEEP, 6144
        MM4X4Q5K2 matmul_q5k_4x4_pf2, 2, PLDL2KEEP, 3072
        MM4X4Q5K2 matmul_q5k_4x4_pf3, 2, PLDL1STRM, 1536
        MM4X4Q5K2 matmul_q5k_4x4_pf, 2, PLDL1STRM, 1024

// ----------------------------------------------------------------------------
// Batched prefill GEMM on the Q5_K repack, 4 rows x 4 tokens: MM4X4BQ4K with
// the fifth bits inserted into the codes (the pair's H0 / H1 in v10 / v11,
// 0x10 in v12, a temporary v13: free after the header table).
// ----------------------------------------------------------------------------
        .macro  Q5KBKG off, kg, lane, xa, xb, xc, xd, hi
        ldr     q0, [x11, #\off]
        .if \hi
        ushr    v1.16b, v0.16b, #4
        .if \kg < 4
        Q5HB    v1, v10, (3 - 2 * \kg), v12, v13
        .else
        Q5HB    v1, v11, (3 - 2 * (\kg - 4)), v12, v13
        .endif
        .else
        and     v1.16b, v0.16b, v26.16b
        .if \kg < 4
        Q5HB    v1, v10, (4 - 2 * \kg), v12, v13
        .else
        Q5HB    v1, v11, (4 - 2 * (\kg - 4)), v12, v13
        .endif
        .endif
        sdot    v16.4s, v1.16b, \xa\().4b[\lane]
        sdot    v17.4s, v1.16b, \xb\().4b[\lane]
        sdot    v18.4s, v1.16b, \xc\().4b[\lane]
        sdot    v19.4s, v1.16b, \xd\().4b[\lane]
        .endm

        .macro  Q5KBSUB hi
        ldp     q24, q25, [x0], #32
        ldp     q2, q3, [x13], #32
        ldp     q4, q5, [x23], #32
        ldp     q6, q7, [x24], #32
        ldp     q8, q9, [x25], #32
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        Q5KBKG  0,   0, 0, v2, v4, v6, v8, \hi
        Q5KBKG  16,  1, 1, v2, v4, v6, v8, \hi
        Q5KBKG  32,  2, 2, v2, v4, v6, v8, \hi
        Q5KBKG  48,  3, 3, v2, v4, v6, v8, \hi
        Q5KBKG  64,  4, 0, v3, v5, v7, v9, \hi
        Q5KBKG  80,  5, 1, v3, v5, v7, v9, \hi
        Q5KBKG  96,  6, 2, v3, v5, v7, v9, \hi
        Q5KBKG  112, 7, 3, v3, v5, v7, v9, \hi
        scvtf   v16.4s, v16.4s
        scvtf   v17.4s, v17.4s
        scvtf   v18.4s, v18.4s
        scvtf   v19.4s, v19.4s
        Q4KB_TOK x16, v16, v20
        Q4KB_TOK x26, v17, v21
        Q4KB_TOK x27, v18, v22
        Q4KB_TOK x28, v19, v23
        .endm

        .macro MM4X4BQ5K name, pfn, pfop, pfdist
\name:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        sub     sp, sp, #(Q8_MAX_K / 256 * 256)    // table of S_j, M_j
        cmp     x4, x3
        b.ls    9f
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        add     x5, x5, x2, lsr #3      // row stride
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
1:      mov     x11, x10                // the group's headers -> table
        mov     x3, sp
        mov     x17, x12
        movi    v25.16b, #0x0F
4:      Q4K_DECODE
        add     x11, x11, #640          // past the super-block's 4 pairs
        Q4K_SM2 v10, v12, 1
        stp     q20, q22, [x3], #32     // S_j, M_j of sub-block 0
        stp     q21, q23, [x3], #32     // 1
        Q4K_SM2 v10, v12, 0
        stp     q20, q22, [x3], #32
        stp     q21, q23, [x3], #32
        Q4K_SM2 v11, v13, 1
        stp     q20, q22, [x3], #32
        stp     q21, q23, [x3], #32
        Q4K_SM2 v11, v13, 0
        stp     q20, q22, [x3], #32
        stp     q21, q23, [x3], #32
        subs    x17, x17, #1
        b.ne    4b
        movi    v26.16b, #0x0F
        movi    v12.16b, #0x10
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
        ldr     x8, =Q8B_XF_OFF         // q8b_xf - q8b_xs
        mov     x0, sp                  // S_j, M_j of the group
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        mov     x17, x12
3:      add     x11, x11, #64           // past the headers
        .rept   4
        ldp     q10, q11, [x11, #128]   // the pair's H0, H1
        Q5KBSUB 0                       // its low sub-block
        Q5KBSUB 1                       // its high one
        add     x11, x11, #160
        .endr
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
9:      add     sp, sp, #(Q8_MAX_K / 256 * 256)
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .ltorg
        .endm

        MM4X4BQ5K matmul_q5k_4x4b_a55, 2, PLDL2KEEP, 6144
        MM4X4BQ5K matmul_q5k_4x4b_pf1, 2, PLDL2KEEP, 12288
        MM4X4BQ5K matmul_q5k_4x4b_pf2, 2, PLDL2KEEP, 6144
        MM4X4BQ5K matmul_q5k_4x4b_pf3, 2, PLDL2KEEP, 4096
        MM4X4BQ5K matmul_q5k_4x4b_pf, 2, PLDL2KEEP, 3072

// ----------------------------------------------------------------------------
// A76 batched prefill on the Q5_K repack for passes of more than 4 tokens:
// matmul_q4k_4x4b_u* with the fifth bits inserted while each 4-row group is
// unpacked into the copy (Q5U_PAIR: AND #15 / USHR #4 and Q5HB, the codes
// 0..31 of the in-place kernel), the copy's layout that of Q4_K (160 bytes
// per sub-block: [k-groups 0-3][4-7][S_j][M_j]), so BLK4K computes 4 tokens
// at a time with the steps and order of matmul_q5k_4x4b_pf* and the outputs
// keep their bits; per sub-block and 4 tokens 52 SIMD operations instead of
// 74, the unpacking paid once per pass. With up to 4 tokens a pass goes to
// the in-place kernel \direct.
//   x0 W, x1 out, x2 K, x3 r0, x4 r1: the contract of matmul_q5k_4x4b_pf.
// ----------------------------------------------------------------------------

// Q5U_PAIR sc, mn, lo, pfdist: block pair p of a source super-block (x11: its
// 128 code bytes, then H0, H1) into sub-blocks 2p, 2p+1 of the copy (x9),
// S_j, M_j from Q4K_SM2 sc, mn, lo. Needs v25 = 0x0F, v24 = 0x10; H0 / H1 in
// v30 / v31, Q5HB's temporaries v8 / v9.
        .macro  Q5U_PAIR sc, mn, lo, pfdist
        prfm    PLDL2KEEP, [x11, #\pfdist]
        prfm    PLDL2KEEP, [x11, #(\pfdist + 64)]
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
        ldp     q30, q31, [x11], #32    // H0, H1
        Q4K_SM2 \sc, \mn, \lo
        and     v16.16b, v0.16b, v25.16b
        and     v17.16b, v1.16b, v25.16b
        and     v18.16b, v2.16b, v25.16b
        and     v19.16b, v3.16b, v25.16b
        ushr    v26.16b, v0.16b, #4
        ushr    v27.16b, v1.16b, #4
        ushr    v28.16b, v2.16b, #4
        ushr    v29.16b, v3.16b, #4
        Q5HB    v16, v30, 4, v24, v8    // k-group kg < 4: bits 2 kg, 2 kg + 1 of H0
        Q5HB    v17, v30, 2, v24, v9
        Q5HB    v18, v30, 0, v24, v8
        Q5HB    v19, v30, -2, v24, v9
        Q5HB    v26, v30, 3, v24, v8
        Q5HB    v27, v30, 1, v24, v9
        Q5HB    v28, v30, -1, v24, v8
        Q5HB    v29, v30, -3, v24, v9
        stp     q16, q17, [x9]
        stp     q18, q19, [x9, #32]
        stp     q26, q27, [x9, #160]
        stp     q28, q29, [x9, #192]
        and     v16.16b, v4.16b, v25.16b
        and     v17.16b, v5.16b, v25.16b
        and     v18.16b, v6.16b, v25.16b
        and     v19.16b, v7.16b, v25.16b
        ushr    v26.16b, v4.16b, #4
        ushr    v27.16b, v5.16b, #4
        ushr    v28.16b, v6.16b, #4
        ushr    v29.16b, v7.16b, #4
        Q5HB    v16, v31, 4, v24, v8    // k-group kg >= 4: bits 2 (kg - 4), ... of H1
        Q5HB    v17, v31, 2, v24, v9
        Q5HB    v18, v31, 0, v24, v8
        Q5HB    v19, v31, -2, v24, v9
        Q5HB    v26, v31, 3, v24, v8
        Q5HB    v27, v31, 1, v24, v9
        Q5HB    v28, v31, -1, v24, v8
        Q5HB    v29, v31, -3, v24, v9
        stp     q16, q17, [x9, #64]
        stp     q18, q19, [x9, #96]
        stp     q20, q22, [x9, #128]    // S_j, M_j of the low sub-block
        stp     q26, q27, [x9, #224]
        stp     q28, q29, [x9, #256]
        stp     q21, q23, [x9, #288]    // of the high one
        add     x9, x9, #(2 * Q4KU_SUB)
        .endm

        .macro MM4X4BQ5KU name, direct, pfdist
\name:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        cmp     x9, #4
        b.ls    \direct                 // same arguments
        cmp     x4, x3
        b.ls    9f
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        sub     x9, sp, #(Q4KU_BUF / 4096 + 1), lsl #12
        and     x9, x9, #~4095          // the copy at a page start
        mov     sp, x9
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        add     x5, x5, x2, lsr #3      // row stride K/2 + K/16 + K/8
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // group of row r0
        add     x1, x1, x3, lsl #2      // out of token 0, row r0
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x12, x2, #8             // super-blocks
        ADR_L   x19, g_mm_b
        ldr     x19, [x19]
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
        ldr     x8, =Q8B_XF_OFF         // q8b_xf - q8b_xs
1:      mov     x11, x10                // unpack the group into the copy
        mov     x9, sp
        mov     x17, x12
        movi    v25.16b, #0x0F
        movi    v24.16b, #0x10
4:      prfm    PLDL2KEEP, [x11, #\pfdist]
        Q4K_DECODE                      // x11: the super-block's pairs
        Q5U_PAIR v10, v12, 1, \pfdist   // sub-blocks 0, 1
        Q5U_PAIR v10, v12, 0, \pfdist   // 2, 3
        Q5U_PAIR v11, v13, 1, \pfdist   // 4, 5
        Q5U_PAIR v11, v13, 0, \pfdist   // 6, 7
        subs    x17, x17, #1
        b.ne    4b
        add     x9, x10, x6             // the next group, into L2 meanwhile
        add     x5, x9, x6
        sub     x5, x5, #64             // its last line
        ADR_L   x14, q8b_xq             // token A slots
        ADR_L   x15, q8b_xs
        mov     x21, x1                 // out of token A
        mov     x22, x19                // tokens left
2:      mov     x7, #XQ_STRIDE          // slots of tokens B, C, D: A + 1, 2, 3,
        mov     x3, #XS_STRIDE          // or A itself past the last token
        cmp     x22, #2
        csel    x23, x7, xzr, hs
        csel    x26, x3, xzr, hs
        cmp     x22, #3
        lsl     x24, x7, #1
        lsl     x27, x3, #1
        csel    x24, x24, xzr, hs
        csel    x27, x27, xzr, hs
        cmp     x22, #4
        add     x25, x7, x7, lsl #1
        add     x28, x3, x3, lsl #1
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
        mov     x11, sp                 // the copy
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64   // k-groups 0-3
        ldr     q8, [x13], #16          // of sub-block 0 and their x
        ldr     q10, [x23], #16
        ldr     q12, [x24], #16
        ldr     q14, [x25], #16
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        lsl     x17, x12, #2            // sub-block pairs
3:      BLK4K
        NEXTGRP
        BLK4K
        NEXTGRP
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
        mov     x3, #XS_STRIDE
        add     x15, x15, x3, lsl #2
        subs    x22, x22, #4
        b.ne    2b
5:      add     x1, x1, #16
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
9:      ret
        .ltorg
        .endm

        MM4X4BQ5KU matmul_q5k_4x4b_u1, matmul_q5k_4x4b_pf1, 12288
        MM4X4BQ5KU matmul_q5k_4x4b_u2, matmul_q5k_4x4b_pf2, 6144
        MM4X4BQ5KU matmul_q5k_4x4b_u3, matmul_q5k_4x4b_pf3, 4096
        MM4X4BQ5KU matmul_q5k_4x4b_u, matmul_q5k_4x4b_pf, 3072

        .include "kernels_a55.s"        // matmul_q4k_4x4_a55, matmul_q4_0_4x4_a55,
                                        // matmul_q4k_4x4b_a55

        .section .rodata
        .balign 16
// TBL indices into the 4 file headers (row r at 16r; Q4K_HDR_SRC, used by
// repack_q4k_4x4): sc|m low bits of sub-block j at 16r + 4 + j; bytes of the
// high bits: sc at 16r + 12 (j < 4) / 13, m at 16r + 14 / 15; positions
// p = 4 (j % 4) + r. Then the per-position shift (4, 2, 0, -2 for
// j % 4 = 0..3) and d / dmin of rows 0..3.
q4k_tbl:
        .byte   4, 20, 36, 52, 5, 21, 37, 53, 6, 22, 38, 54, 7, 23, 39, 55
        .byte   8, 24, 40, 56, 9, 25, 41, 57, 10, 26, 42, 58, 11, 27, 43, 59
        .byte   12, 28, 44, 60, 12, 28, 44, 60, 12, 28, 44, 60, 12, 28, 44, 60
        .byte   13, 29, 45, 61, 13, 29, 45, 61, 13, 29, 45, 61, 13, 29, 45, 61
        .byte   14, 30, 46, 62, 14, 30, 46, 62, 14, 30, 46, 62, 14, 30, 46, 62
        .byte   15, 31, 47, 63, 15, 31, 47, 63, 15, 31, 47, 63, 15, 31, 47, 63
        .byte   4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0, 0xFE, 0xFE, 0xFE, 0xFE
        .byte   0, 1, 16, 17, 32, 33, 48, 49, 2, 3, 18, 19, 34, 35, 50, 51
