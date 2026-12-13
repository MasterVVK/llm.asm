// ============================================================================
// matmul.s — Q8_0 x Q8_0 matmul with SDOT (ARMv8.2 dotprod), AArch64 port
//
// Weight layout (.asmbin v2, per-row split Q8_0, block = 32):
//   row = [K int8 weights][K/32 fp16 block scales], row_stride = K + K/16
// Activations are quantized once per matmul into q8_xq (int8) + q8_xs (f32),
// exactly like the x86 FAST_Q8=1 path. SDOT multiplies signed bytes directly,
// so the x86 abs/sign trick is not needed.
// ============================================================================
        .include "constants.s"

        .text
        .global quantize_x_q8_0, matmul_q8_0_range, dequant_row_q8_0
        .global dot_f32, dot_f16, saxpy_f32, q8_xq, q8_xs
        .global repack_q8_0_4x4, matmul_q8_0_4x4_a55, matmul_q8_0_4x4_pf1
        .global matmul_q8_0_4x4_pf2, matmul_q8_0_4x4_pf3, matmul_q8_0_4x4_pf
        .global quantize_x_batch, quantize_x_slot, matmul_q8_0_4x4b_a55, matmul_q8_0_4x4b_pf1
        .global matmul_q8_0_4x4b_pf2, matmul_q8_0_4x4b_pf3, matmul_q8_0_4x4b_pf
        .global matmul_q8_0_4x4b_pfx
        .global g_mm_b, g_mm_m4, q8b_xq, q8b_xs, q8_xf, g_q4k_on, quantize_core

// void quantize_x_q8_0(const float *x x0, uint64 K x1)
// q8_xs[b] = max|x| / 127, q8_xq = round-half-even(x * 127 / max|x|) in [-127, 127]
quantize_x_q8_0:
        ADR_L   x2, q8_xq
        ADR_L   x3, q8_xs
        ADR_L   x5, q8_xf
// quantize_core: x0 = x, x1 = K, x2 = xq, x3 = xs, x5 = xf (written while
// g_q4k_on: scale * sum of the block's int8 x, for the minima of Q4_K).
// Clobbers x0-x5, SIMD.
quantize_core:
        ADR_L   x4, g_q4k_on
        ldr     w4, [x4]
        cbnz    w4, 3f
        mov     x5, #0
3:
        ADR_L   x4, q8_consts
        ldp     s29, s30, [x4]          // 1/127, 127.0
        movi    v28.16b, #0x81          // -127 as int8
        movi    v31.4s, #0
        lsr     x1, x1, #5              // blocks
1:      cbz     x1, 2f
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64
        fabs    v16.4s, v0.4s
        fabs    v17.4s, v1.4s
        fabs    v18.4s, v2.4s
        fabs    v19.4s, v3.4s
        fabs    v20.4s, v4.4s
        fabs    v21.4s, v5.4s
        fabs    v22.4s, v6.4s
        fabs    v23.4s, v7.4s
        fmax    v16.4s, v16.4s, v17.4s
        fmax    v18.4s, v18.4s, v19.4s
        fmax    v20.4s, v20.4s, v21.4s
        fmax    v22.4s, v22.4s, v23.4s
        fmax    v16.4s, v16.4s, v18.4s
        fmax    v20.4s, v20.4s, v22.4s
        fmax    v16.4s, v16.4s, v20.4s
        fmaxv   s16, v16.4s             // max |x|
        fmul    s27, s16, s29
        str     s27, [x3], #4           // scale
        fdiv    s18, s30, s16           // 127 / max (inf if max == 0)
        fcmp    s16, #0.0
        fcsel   s18, s18, s31, gt       // 0 if max == 0
        fmul    v0.4s, v0.4s, v18.s[0]
        fmul    v1.4s, v1.4s, v18.s[0]
        fmul    v2.4s, v2.4s, v18.s[0]
        fmul    v3.4s, v3.4s, v18.s[0]
        fmul    v4.4s, v4.4s, v18.s[0]
        fmul    v5.4s, v5.4s, v18.s[0]
        fmul    v6.4s, v6.4s, v18.s[0]
        fmul    v7.4s, v7.4s, v18.s[0]
        fcvtns  v0.4s, v0.4s
        fcvtns  v1.4s, v1.4s
        fcvtns  v2.4s, v2.4s
        fcvtns  v3.4s, v3.4s
        fcvtns  v4.4s, v4.4s
        fcvtns  v5.4s, v5.4s
        fcvtns  v6.4s, v6.4s
        fcvtns  v7.4s, v7.4s
        sqxtn   v16.4h, v0.4s
        sqxtn2  v16.8h, v1.4s
        sqxtn   v17.4h, v2.4s
        sqxtn2  v17.8h, v3.4s
        sqxtn   v18.4h, v4.4s
        sqxtn2  v18.8h, v5.4s
        sqxtn   v19.4h, v6.4s
        sqxtn2  v19.8h, v7.4s
        sqxtn   v20.8b, v16.8h
        sqxtn2  v20.16b, v17.8h
        sqxtn   v21.8b, v18.8h
        sqxtn2  v21.16b, v19.8h
        smax    v20.16b, v20.16b, v28.16b
        smax    v21.16b, v21.16b, v28.16b
        stp     q20, q21, [x2], #32
        cbz     x5, 4f
        saddlp  v22.8h, v20.16b         // scale * sum(x) for Q4_K
        sadalp  v22.8h, v21.16b
        saddlv  s22, v22.8h
        scvtf   s22, s22
        fmul    s22, s22, s27
        str     s22, [x5], #4
4:      sub     x1, x1, #1
        b       1b
2:      ret

// void matmul_q8_0_range(const void *W x0, float *out x1, uint64 K x2,
//                        uint64 r0 x3, uint64 r1 x4)
// out[r] = sum_b sdot(w[r,b], xq[b]) * scale_w[r,b] * xs[b] for r in [r0, r1).
// Each row is computed by one thread in a fixed order: results do not depend
// on the thread count or on which thread took the row.
matmul_q8_0_range:
        cmp     x4, x3
        b.ls    9f
        add     x5, x2, x2, lsr #4      // row_stride = K + K/16
        madd    x10, x3, x5, x0         // w row ptr
        add     x1, x1, x3, lsl #2      // out ptr
        sub     x4, x4, x3              // rows
        lsr     x6, x2, #7              // groups of 4 blocks (128 B)
        lsr     x7, x2, #5
        and     x7, x7, #3              // tail blocks
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
1:      mov     x11, x10                // weights
        add     x12, x10, x2            // fp16 scales of this row
        mov     x13, x14                // xq
        mov     x16, x15                // xs
        movi    v24.4s, #0
        movi    v25.4s, #0
        mov     x9, x6
        cbz     x9, 3f
2:      ldr     d26, [x12], #8          // 4 fp16 weight scales
        ldr     q27, [x16], #16         // 4 activation scales
        ldp     q0, q1, [x11], #32
        ldp     q16, q17, [x13], #32
        ldp     q2, q3, [x11], #32
        ldp     q18, q19, [x13], #32
        fcvtl   v26.4s, v26.4h
        movi    v28.4s, #0
        movi    v29.4s, #0
        ldp     q4, q5, [x11], #32
        ldp     q20, q21, [x13], #32
        sdot    v28.4s, v0.16b, v16.16b
        sdot    v29.4s, v2.16b, v18.16b
        ldp     q6, q7, [x11], #32
        ldp     q22, q23, [x13], #32
        sdot    v28.4s, v1.16b, v17.16b
        sdot    v29.4s, v3.16b, v19.16b
        movi    v30.4s, #0
        movi    v31.4s, #0
        fmul    v26.4s, v26.4s, v27.4s  // combined scales
        sdot    v30.4s, v4.16b, v20.16b
        sdot    v31.4s, v6.16b, v22.16b
        .ifndef NOPF
        prfm    pldl1keep, [x11, #512]
        .endif
        sdot    v30.4s, v5.16b, v21.16b
        sdot    v31.4s, v7.16b, v23.16b
        scvtf   v28.4s, v28.4s
        scvtf   v29.4s, v29.4s
        scvtf   v30.4s, v30.4s
        scvtf   v31.4s, v31.4s
        fmla    v24.4s, v28.4s, v26.s[0]
        fmla    v25.4s, v29.4s, v26.s[1]
        fmla    v24.4s, v30.4s, v26.s[2]
        fmla    v25.4s, v31.4s, v26.s[3]
        subs    x9, x9, #1
        b.ne    2b
3:      mov     x9, x7                  // tail: single 32-byte blocks
4:      cbz     x9, 5f
        ldr     h26, [x12], #2
        fcvt    s26, h26
        ldr     s27, [x16], #4
        fmul    s26, s26, s27
        ldp     q0, q1, [x11], #32
        ldp     q16, q17, [x13], #32
        movi    v28.4s, #0
        sdot    v28.4s, v0.16b, v16.16b
        sdot    v28.4s, v1.16b, v17.16b
        scvtf   v28.4s, v28.4s
        fmla    v24.4s, v28.4s, v26.s[0]
        sub     x9, x9, #1
        b       4b
5:      fadd    v24.4s, v24.4s, v25.4s
        faddp   v24.4s, v24.4s, v24.4s
        faddp   s24, v24.2s
        str     s24, [x1], #4
        add     x10, x10, x5
        subs    x4, x4, #1
        b.ne    1b
9:      ret

// void repack_q8_0_4x4(const void *src x0, void *dst x1, uint64 M x2, uint64 K x3)
// Interleaves every 4 rows the way SDOT-by-element wants them (llama.cpp's
// q8_0_4x4 idea). A 4-row group keeps its size and offset (4 * row_stride),
// as K/64 block pairs of 272 bytes, which the kernels read in address order:
//   [16 B: fp16 scales of rows 0..3 of the first block, then of the second]
//   [2 blocks x 128 B: for k-group g (4 bytes) -> rows 0..3, 4 B each]
// The scales used to follow all quants of the group; as a separate stream
// they cost the in-order A55 10-14% in decode, and the A55 prefetcher only
// follows misses at a fixed stride (results/inline-scales.txt). K % 64 == 0.
repack_q8_0_4x4:
        add     x5, x3, x3, lsr #4      // row_stride
        lsr     x6, x3, #5              // blocks per row
        lsr     x2, x2, #2              // groups
1:      cbz     x2, 4f
        add     x7, x0, x5              // row 1
        add     x9, x7, x5              // row 2
        add     x10, x9, x5             // row 3
        mov     x11, x1                 // dst
        mov     x13, #0                 // block
2:      cmp     x13, x6
        b.hs    3f
        tst     x13, #1                 // a pair's first block: its scales at the
        b.ne    21f                     // pair start, quants after the 16 B
        mov     x12, x11
        add     x11, x11, #16
        b       22f
21:     sub     x12, x11, #136          // second block: scales 8 B into the pair
22:
        lsl     x14, x13, #5
        add     x15, x0, x14
        ldp     q0, q1, [x15]
        add     x15, x7, x14
        ldp     q2, q3, [x15]
        add     x15, x9, x14
        ldp     q4, q5, [x15]
        add     x15, x10, x14
        ldp     q6, q7, [x15]
        trn1    v16.4s, v0.4s, v2.4s    // first 16 bytes of rows 0..3
        trn2    v17.4s, v0.4s, v2.4s
        trn1    v18.4s, v4.4s, v6.4s
        trn2    v19.4s, v4.4s, v6.4s
        trn1    v20.2d, v16.2d, v18.2d
        trn1    v21.2d, v17.2d, v19.2d
        trn2    v22.2d, v16.2d, v18.2d
        trn2    v23.2d, v17.2d, v19.2d
        stp     q20, q21, [x11], #32
        stp     q22, q23, [x11], #32
        trn1    v16.4s, v1.4s, v3.4s    // last 16 bytes of rows 0..3
        trn2    v17.4s, v1.4s, v3.4s
        trn1    v18.4s, v5.4s, v7.4s
        trn2    v19.4s, v5.4s, v7.4s
        trn1    v20.2d, v16.2d, v18.2d
        trn1    v21.2d, v17.2d, v19.2d
        trn2    v22.2d, v16.2d, v18.2d
        trn2    v23.2d, v17.2d, v19.2d
        stp     q20, q21, [x11], #32
        stp     q22, q23, [x11], #32
        add     x14, x3, x13, lsl #1    // scale offset inside a row
        ldrh    w15, [x0, x14]
        strh    w15, [x12], #2
        ldrh    w15, [x7, x14]
        strh    w15, [x12], #2
        ldrh    w15, [x9, x14]
        strh    w15, [x12], #2
        ldrh    w15, [x10, x14]
        strh    w15, [x12], #2
        add     x13, x13, #1
        b       2b
3:      add     x0, x0, x5, lsl #2
        add     x1, x1, x5, lsl #2
        sub     x2, x2, #1
        b       1b
4:      ret

// void matmul_q8_0_4x4_{a55,pf1,pf2,pf3,pf}(const void *Wr x0, float *out x1, uint64 K x2,
//                            uint64 r0 x3, uint64 r1 x4)   r0, r1 multiples of 4
// Repacked layout: one SDOT-by-element multiplies 4 bytes of x with 4 bytes of
// each of 4 rows, so x is loaded once per 4 rows and lanes are rows (no
// horizontal reduction per row). Two blocks per iteration, loads interleaved
// with independent SDOT chains for the in-order Cortex-A55.
// The variants differ only in software prefetch (pfn PRFM of type pfop,
// pfdist bytes ahead, per block pair of 272 bytes); the results are the same.
// The best prefetch depends on how many A76 cores stream weights at once, so
// tp_init gives the A76 threads the variant of their number: alone, two L2
// prefetches 6 KB ahead (pf1; decode +33-37% against one L1 prefetch per line
// 1 KB ahead); two, four 3 KB ahead into L2 (pf2; two 2 KB ahead before the
// weights became one stream, results/inline-scales.txt); three, two L1 streaming
// prefetches 1.5 KB ahead (pf3); four or more, which saturate memory, four
// 1 KB ahead (pf). A55 threads take one L2 prefetch 8 KB ahead (a55): more
// PRFM costs the in-order core more than it gains (results/decode-prefetch.txt).
// The fp16 scales of a block pair precede its quants in the same stream (see
// repack_q8_0_4x4); as a separate stream after the group's quants they cost
// the in-order A55 10-14% in decode (results/inline-scales.txt).
        .macro MM4X4 name, pfn, pfop, pfdist
\name:
        cmp     x4, x3
        b.ls    9f
        add     x5, x2, x2, lsr #4      // row_stride
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x9, x2, #6              // block pairs (K % 64 == 0)
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
1:      mov     x11, x10                // weights (scales inline, see the repack)
        mov     x13, x14
        mov     x16, x15
        movi    v24.4s, #0
        movi    v25.4s, #0
        mov     x17, x9
2:      ldr     q26, [x11], #16         // fp16 scales: 4 rows x 2 blocks
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64   // block b, k-groups 0..3
        ldp     q16, q17, [x13], #32    // x block b
        movi    v28.4s, #0
        movi    v29.4s, #0
        sdot    v28.4s, v0.16b, v16.4b[0]
        sdot    v29.4s, v1.16b, v16.4b[1]
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64   // k-groups 4..7
        sdot    v28.4s, v2.16b, v16.4b[2]
        sdot    v29.4s, v3.16b, v16.4b[3]
        ldp     q18, q19, [x13], #32    // x block b+1
        sdot    v28.4s, v4.16b, v17.4b[0]
        sdot    v29.4s, v5.16b, v17.4b[1]
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64   // block b+1
        movi    v30.4s, #0
        movi    v31.4s, #0
        sdot    v28.4s, v6.16b, v17.4b[2]
        sdot    v29.4s, v7.16b, v17.4b[3]
        sdot    v30.4s, v0.16b, v18.4b[0]
        sdot    v31.4s, v1.16b, v18.4b[1]
        ld1     {v4.16b, v5.16b, v6.16b, v7.16b}, [x11], #64
        sdot    v30.4s, v2.16b, v18.4b[2]
        sdot    v31.4s, v3.16b, v18.4b[3]
        ldr     d27, [x16], #8          // x scales of both blocks
        sdot    v30.4s, v4.16b, v19.4b[0]
        sdot    v31.4s, v5.16b, v19.4b[1]
        fcvtl   v20.4s, v26.4h
        fcvtl2  v21.4s, v26.8h
        sdot    v30.4s, v6.16b, v19.4b[2]
        sdot    v31.4s, v7.16b, v19.4b[3]
        add     v28.4s, v28.4s, v29.4s
        fmul    v20.4s, v20.4s, v27.s[0]
        fmul    v21.4s, v21.4s, v27.s[1]
        add     v30.4s, v30.4s, v31.4s
        scvtf   v28.4s, v28.4s
        scvtf   v30.4s, v30.4s
        .if \pfn
        prfm    #\pfop, [x11, #\pfdist]
        .if \pfn > 1
        prfm    #\pfop, [x11, #(\pfdist + 128)]
        .endif
        .if \pfn > 2
        prfm    #\pfop, [x11, #(\pfdist + 64)]
        prfm    #\pfop, [x11, #(\pfdist + 192)]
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


// MM4X4D: the GEMV for the A55, with 64-bit loads where they pay. The in-order
// A55 issues one 128-bit SIMD operation per cycle and, in the same cycle, a
// 64-bit load (LDR D / LDR X) or an INS from a general register, while a
// 128-bit load takes two cycles of its own. Per block pair 26 SIMD operations
// (16 SDOT, one chain per block, the two chains interleaved; 2 MOVI, 2 FCVTL,
// 2 FMUL, 2 SCVTF, 2 FMLA) carry the x loads, the x scales, the prefetch and 5
// of the 16 weight registers as LDR D + LDR X + INS (W4, W12 within the pair;
// W5, W13, W6 inserted at the top of the next one); the other 11 weight
// registers and the fp16 scales load as LDR Q between the SDOTs. All data of
// the next pair loads during this one, never in the same issue pair as an
// operation that reads the register: a first version did that for two weight
// loads per pair and decoded at half the speed, and so did one prefetch per
// cache line instead of one per pair (results/a55-loads.txt). The last pair
// reads 272 bytes past the group (in the next group, the next tensor or the
// tail of the 2 MB-aligned repacked buffer) and 64 + 8 past the x row and its
// scales. The float steps are those of MM4X4: bit-identical. Kernel alone,
// data in L1: 7.9 cycles per row and block against 10.7 for MM4X4.
//   v0-7 / v8-15 weights of blocks b / b+1   v16-19 / v22, v23, v26, v31 x of
//   blocks b / b+1, k-groups 0-1 .. 6-7   v28 / v30 int sums   v29 fp16 scales
//   v20 / v21 scales   v27 x scales   v24 / v25 acc of even / odd blocks
        .macro MM4X4D name, pfdist
\name:
        cmp     x4, x3
        b.ls    9f
        add     x5, x2, x2, lsr #4      // row_stride
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x9, x2, #6              // block pairs (K % 64 == 0)
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
1:      mov     x11, x10                // pair 0 of the group, all but the
        mov     x13, x14                // upper halves of W5, W13, W6
        mov     x16, x15
        movi    v24.4s, #0
        movi    v25.4s, #0
        mov     x17, x9
        ldr     q29, [x11]
        ldr     q0, [x11, #16]
        ldr     q1, [x11, #32]
        ldr     q2, [x11, #48]
        ldr     q3, [x11, #64]
        ldr     q4, [x11, #80]
        ldr     d5, [x11, #96]
        ldr     x3, [x11, #104]
        ldr     d6, [x11, #112]
        ldr     x7, [x11, #120]
        ldr     q7, [x11, #128]
        ldr     q8, [x11, #144]
        ldr     q9, [x11, #160]
        ldr     q10, [x11, #176]
        ldr     q11, [x11, #192]
        ldr     q12, [x11, #208]
        ldr     d13, [x11, #224]
        ldr     x5, [x11, #232]
        ldr     q14, [x11, #240]
        ldr     q15, [x11, #256]
        ldr     d16, [x13]
        ldr     d17, [x13, #8]
        ldr     d18, [x13, #16]
        ldr     d19, [x13, #24]
        ldr     d22, [x13, #32]
        ldr     d23, [x13, #40]
        ldr     d26, [x13, #48]
        ldr     d31, [x13, #56]
        ldr     d27, [x16]
2:      movi    v28.4s, #0
        ins     v5.d[1], x3
        movi    v30.4s, #0
        ldr     x7, [x11, #120]         // upper half of W6
        fcvtl   v20.4s, v29.4h
        ins     v13.d[1], x5
        fcvtl2  v21.4s, v29.8h
        prfm    PLDL2KEEP, [x11, #\pfdist]
        sdot    v28.4s, v0.16b, v16.4b[0]
        subs    x17, x17, #1
        sdot    v30.4s, v8.16b, v22.4b[0]
        ins     v6.d[1], x7
        ldr     q0, [x11, #288]         // from here on: the next pair
        sdot    v28.4s, v1.16b, v16.4b[1]
        ldr     x0, [x11, #360]
        sdot    v30.4s, v9.16b, v22.4b[1]
        ldr     d16, [x13, #64]
        ldr     q8, [x11, #416]
        sdot    v28.4s, v2.16b, v17.4b[0]
        ldr     d22, [x13, #96]
        sdot    v30.4s, v10.16b, v23.4b[0]
        ldr     x2, [x11, #488]
        ldr     q1, [x11, #304]
        sdot    v28.4s, v3.16b, v17.4b[1]
        ldr     x3, [x11, #376]
        sdot    v30.4s, v11.16b, v23.4b[1]
        ldr     d17, [x13, #72]
        ldr     q9, [x11, #432]
        sdot    v28.4s, v4.16b, v18.4b[0]
        ldr     d23, [x13, #104]
        sdot    v30.4s, v12.16b, v26.4b[0]
        ldr     d4, [x11, #352]
        ldr     q2, [x11, #320]
        sdot    v28.4s, v5.16b, v18.4b[1]
        ldr     d12, [x11, #480]
        sdot    v30.4s, v13.16b, v26.4b[1]
        ldr     d18, [x13, #80]
        ldr     q10, [x11, #448]
        sdot    v28.4s, v6.16b, v19.4b[0]
        ldr     d26, [x13, #112]
        sdot    v30.4s, v14.16b, v31.4b[0]
        ins     v4.d[1], x0
        ldr     q3, [x11, #336]
        sdot    v28.4s, v7.16b, v19.4b[1]
        ins     v12.d[1], x2
        sdot    v30.4s, v15.16b, v31.4b[1]
        ldr     d19, [x13, #88]
        ldr     q11, [x11, #464]
        fmul    v20.4s, v20.4s, v27.s[0]
        ldr     d31, [x13, #120]
        fmul    v21.4s, v21.4s, v27.s[1]
        ldr     d5, [x11, #368]
        scvtf   v28.4s, v28.4s
        ldr     d6, [x11, #384]
        scvtf   v30.4s, v30.4s
        ldr     d27, [x16, #8]
        ldr     q29, [x11, #272]
        fmla    v24.4s, v28.4s, v20.4s
        ldr     d13, [x11, #496]
        fmla    v25.4s, v30.4s, v21.4s
        ldr     x5, [x11, #504]
        ldr     q14, [x11, #512]
        ldr     q7, [x11, #400]
        ldr     q15, [x11, #528]
        add     x11, x11, #272
        add     x13, x13, #64
        add     x16, x16, #8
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
        MM4X4D matmul_q8_0_4x4_a55, 8192
        MM4X4 matmul_q8_0_4x4_pf1, 2, PLDL2KEEP, 6144
        MM4X4 matmul_q8_0_4x4_pf2, 4, PLDL2KEEP, 3072
        MM4X4 matmul_q8_0_4x4_pf3, 2, PLDL1STRM, 1536
        MM4X4 matmul_q8_0_4x4_pf, 4, PLDL1STRM, 1024


// Batched prefill GEMM, 4 rows x 4 tokens register tile on the repacked
// weights: one load of a block's weights serves four tokens, and each token
// keeps one SDOT chain per block, so four independent chains cover the SDOT
// latency of the in-order Cortex-A55. Per token the int32 SDOT sums are exact
// (the split into chains does not matter) and the float steps are those of
// the GEMV (scvtf, scale = fp32(w scale) * x scale, FMLA into the accumulator
// of even or odd blocks, out = even + odd), so results are bit-identical to
// MM4X4. g_mm_b tokens, out[t] at out + t * g_mm_m4; missing tokens of the
// last group of four are computed on token A's slots and not stored.
// Kernel alone, data in L1, cycles per row, token and block: A76 1.73 (1.86
// with LD1R for the x scales, 1.92 for the previous 4 x 2 tile); the A55 copy
// loads in 64-bit halves (BLKD, d64): 3.6-3.9 against 6.0 for BLK4 (8.1 for
// the 4 x 2 tile). As for the GEMV, the A76 copies differ only in prefetch
// (two L2 prefetches per block, pfdist bytes ahead), by the number of A76
// threads: the first pass over a row group waits for its weights from DRAM
// otherwise (prefill +19% on one A76 with 12 KB against L1 prefetch 1 KB
// ahead, +2-4% on four with 3 KB); no prefetch on the A55
// (results/prefill-prefetch.txt). The fp16 scales of a block pair
// precede its quants: the loop prologue loads those of pair 0, the second
// block those of the next pair just before its first k-groups. With tbl the
// kernel converts the scales of a 4-row group to fp32 once per call into an
// 8 KiB table on the stack, for all its passes of 4 tokens, and loads a
// pair's from there (LDP) instead of an FCVTL per block and pass: 1.62-1.74
// cycles instead of 1.66-1.77 with 16 tokens, 1.75-1.93 instead of 1.80-1.96
// on the Q4_0 copy. Only the copy of matmul_q4_0_4x4b_u* (pfx), which is in
// L1 or L2, takes it: in place, Qwen3-1.7B Q8_0 and LFM2-700M prefilled 2%
// slower with it on four A76, probably as the walk that builds the table
// waits for a group still in DRAM (results/q8-scale-table.txt).
//   v0-7 weights   v8-15 x of tokens A-D   v16-19 int sums   v20-23 / v24-27
//   acc of even / odd blocks   v28 w scales   v29 fp16 w scales (tbl: v28 / v29
//   the fp32 w scales of blocks A / B)   v30-31 x scales
// BLK4 (the A76 copies): one block of the 4 x 4 tile, software-pipelined as
// first written for the in-order A55: while the SDOTs of k-groups 0-3 run,
// the k-groups 4-7 of this block load; while those of 4-7 run, k-groups 0-3
// of the next block load (the loop prologue loads the first ones; the last
// loads read 16 + 64 bytes past the group, inside the next group, the next
// tensor or the padding of the repacked buffer and of the slots, and are not
// used; BLKD reads as far).
// CVTI r, fb: SCVTF of the int32 sums r, divided by 2^fb when fb > 0 (codes
// that were 2^fb times the int8 values: exact, the sums stay below 2^24)
        .macro  CVTI r, fb
        .if \fb
        scvtf   \r\().4s, \r\().4s, #\fb
        .else
        scvtf   \r\().4s, \r\().4s
        .endif
        .endm
        .macro  BLK4 a0, a1, a2, a3, cvt, skip=0, fb=0, ws=v28, tbl=0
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
        .if \skip
        .if \tbl
        add     x11, x11, #16           // past the next pair's fp16 scales
        .else
        ldr     q29, [x11], #16         // scales of the next pair
        .endif
        .endif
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
        \cvt
        ldr     s30, [x16], #4          // x scales: plain loads (LD1R also
        ldr     s31, [x26], #4          // takes a SIMD slot on the A76)
        CVTI    v16, \fb
        CVTI    v17, \fb
        fmul    v30.4s, \ws\().4s, v30.s[0]
        fmul    v31.4s, \ws\().4s, v31.s[0]
        CVTI    v18, \fb
        CVTI    v19, \fb
        fmla    \a0\().4s, v16.4s, v30.4s
        fmla    \a1\().4s, v17.4s, v31.4s
        ldr     s30, [x27], #4
        ldr     s31, [x28], #4
        fmul    v30.4s, \ws\().4s, v30.s[0]
        fmul    v31.4s, \ws\().4s, v31.s[0]
        fmla    \a2\().4s, v18.4s, v30.4s
        fmla    \a3\().4s, v19.4s, v31.4s
        .endm


// BLKD: one block of the 4 x 4 tile for the A55, with every load 64 bits wide.
// The A55 issues one 128-bit SIMD operation per cycle; a 64-bit LDR D / LDR X /
// LDR S, or an INS from a general register, issues in the same cycle as one,
// while a 128-bit load takes two cycles of its own (LDR Q, LD1 of 4 registers:
// 8). So the 16 weight bytes of a k-group come as LDR D + LDR X and an INS
// into the upper half, and x as 8-byte pairs of k-groups read through lanes 0
// and 1 of the element operand. Per block 49 SIMD operations (32 SDOT, 4 MOVI,
// FCVTL, 4 SCVTF, 4 FMUL, 4 FMLA) carry 37 loads and 8 INS, each placed after
// the last read of its register and at least 3 operations before the first
// use. W4-W7 hold the products of scales after their last SDOT.
//   v0-7 weights W0-W7 (W0-W3 of the next block load during this one)
//   v8/9, v10/11, v12/13, v14/15 x of tokens A-D: k-groups 0-1 / 2-3, then 4-5 / 6-7
//   v16-19 int sums   v28 w scales   v29 fp16 w scales   v30-31 x scales
//   x0, x2, x3, x5 upper halves of weights
// q, s, nq: offsets from x11 of the quants and the fp16 scales of this block
// and of the quants of the next one.
        .macro  BLKD a0, a1, a2, a3, q, s, nq, last=0
        movi    v16.4s, #0
        ldr     d4, [x11, #(\q + 64)]
        movi    v17.4s, #0
        ldr     x0, [x11, #(\q + 72)]
        movi    v18.4s, #0
        ldr     d5, [x11, #(\q + 80)]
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
        sdot    v16.4s, v2.16b, v9.4b[0]
        ldr     d8, [x13], #8           // x: k-groups 4-5
        sdot    v17.4s, v2.16b, v11.4b[0]
        ldr     d10, [x23], #8
        sdot    v18.4s, v2.16b, v13.4b[0]
        ldr     d12, [x24], #8
        sdot    v19.4s, v2.16b, v15.4b[0]
        ldr     d14, [x25], #8
        sdot    v16.4s, v3.16b, v9.4b[1]
        ins     v7.d[1], x5
        sdot    v17.4s, v3.16b, v11.4b[1]
        ldr     s30, [x16], #4          // x scales of A and B
        sdot    v18.4s, v3.16b, v13.4b[1]
        ldr     s31, [x26], #4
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
        scvtf   v16.4s, v16.4s
        ldr     d13, [x24], #8
        scvtf   v17.4s, v17.4s
        ldr     d15, [x25], #8
        fmul    v7.4s, v28.4s, v31.s[0] // D
        ins     v0.d[1], x0
        scvtf   v18.4s, v18.4s
        ins     v1.d[1], x2
        fmla    \a0\().4s, v16.4s, v4.4s
        ins     v2.d[1], x3
        scvtf   v19.4s, v19.4s
        ins     v3.d[1], x5
        fmla    \a1\().4s, v17.4s, v5.4s
        .if \last
        add     x11, x11, #272          // next block pair
        .endif
        fmla    \a2\().4s, v18.4s, v6.4s
        .if \last
        subs    x17, x17, #1
        .endif
        fmla    \a3\().4s, v19.4s, v7.4s
        .endm

        .macro MM4X4B name, pfn, pfop, pfdist, d64=0, pfx=0, fba=0, tbl=0
\name:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        .if \tbl
        sub     sp, sp, #(Q8_MAX_K / 64 * 32)   // fp32 w scales of a group
        .endif
        cmp     x4, x3
        b.ls    9f
        add     x6, x2, x2, lsr #4      // row_stride
        lsl     x6, x6, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2      // out of token 0, first row
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x9, x2, #6              // block pairs (K % 64 == 0)
        ADR_L   x19, g_mm_b
        ldr     x19, [x19]
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
1:      ADR_L   x14, q8b_xq             // token A slots
        ADR_L   x15, q8b_xs
        mov     x21, x1                 // out of token A
        mov     x22, x19                // tokens left
        .if \tbl                        // the group's w scales to fp32 once,
        mov     x2, x10                 // for all its passes of 4 tokens
        mov     x3, sp
        mov     x0, x9
70:     ldr     q28, [x2]               // fp16 scales: rows 0-3 of A, of B
        add     x2, x2, #272
        fcvtl   v29.4s, v28.4h
        fcvtl2  v28.4s, v28.8h
        stp     q29, q28, [x3], #32
        subs    x0, x0, #1
        b.ne    70b
        .endif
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
        mov     x11, x10                // weights (scales inline)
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
        ldr     d0, [x11, #16]          // W0-W3 of block 0 in 64-bit halves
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
3:      BLKD    v20, v21, v22, v23, 16, 0, 144
        BLKD    v24, v25, v26, v27, 144, 8, 288, 1
        b.ne    3b
        .else
        .if \tbl
        add     x11, x11, #16           // past the fp16 scales of pair 0
        mov     x0, sp                  // their fp32 table
        .else
        ldr     q29, [x11], #16         // fp16 scales of pair 0
        .endif
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64   // k-groups 0-3 of block 0
        ldr     q8, [x13], #16
        ldr     q10, [x23], #16
        ldr     q12, [x24], #16
        ldr     q14, [x25], #16
3:
        .if \tbl
        ldp     q28, q29, [x0], #32     // fp32 w scales of the pair: A, B
        BLK4    v20, v21, v22, v23, "", 0, \fba
        .else
        BLK4    v20, v21, v22, v23, "fcvtl v28.4s, v29.4h", 0, \fba
        .endif
        .if \pfn
        prfm    #\pfop, [x11, #\pfdist]
        prfm    #\pfop, [x11, #(\pfdist + 64)]
        .endif
        .if \pfx
        prfm    PLDL2KEEP, [x12]        // a line of the caller's next group
        add     x12, x12, #64
        cmp     x12, x5
        csel    x12, x12, x5, lo        // then its last line again
        .endif
        .if \tbl
        BLK4    v24, v25, v26, v27, "", 1, 0, v29, 1
        .else
        fcvtl2  v28.4s, v29.8h          // before v29 takes the next pair's scales
        BLK4    v24, v25, v26, v27, "", 1
        .endif
        .if \pfn
        prfm    #\pfop, [x11, #\pfdist]
        prfm    #\pfop, [x11, #(\pfdist + 64)]
        .endif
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
9:
        .if \tbl
        add     sp, sp, #(Q8_MAX_K / 64 * 32)
        .endif
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .endm

        MM4X4B matmul_q8_0_4x4b_a55, 0, 0, 0, 1
        .ifdef KBCAND                   // for kbench (NEWK): BLK4 on the A55 and
        .global matmul_q8_0_4x4t_nopf, matmul_q8_0_4x4t_pf  // BLKD on the A76
        MM4X4B matmul_q8_0_4x4t_nopf, 0, 0, 0
        MM4X4B matmul_q8_0_4x4t_pf, 2, PLDL2KEEP, 3072, 1
        .endif
        MM4X4B matmul_q8_0_4x4b_pf1, 2, PLDL2KEEP, 12288
        MM4X4B matmul_q8_0_4x4b_pf2, 2, PLDL2KEEP, 6144
        MM4X4B matmul_q8_0_4x4b_pf3, 2, PLDL2KEEP, 4096
        MM4X4B matmul_q8_0_4x4b_pf, 2, PLDL2KEEP, 3072
        // for matmul_q4_0_4x4b_u*, which run it on a group unpacked into
        // their stack frame (already in L1/L2): no prefetch along the copy,
        // as prefetches past its end walked the page tables for stack pages
        // nobody had touched yet; instead one L2 prefetch per block pair
        // along the caller's next Q4_0 group (pfx: from x12 up to its last
        // line x5); block A codes 16 times the int8 values (fba: SCVTF #4);
        // the fp32 scale table (tbl), built from the copy
        MM4X4B matmul_q8_0_4x4b_pfx, 0, 0, 0, 0, 1, 4, 1

// void quantize_x_batch(const float *X x0, uint64 K x1, uint64 B x2, uint64 stride x3)
quantize_x_batch:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, #0
1:      cmp     x23, x21
        b.hs    2f
        mov     x0, x19
        mov     x1, x20
        mov     x4, #XQ_STRIDE
        ADR_L   x2, q8b_xq
        madd    x2, x23, x4, x2
        mov     x4, #XS_STRIDE
        ADR_L   x3, q8b_xs
        madd    x3, x23, x4, x3
        ldr     x5, =Q8B_XF_OFF
        add     x5, x3, x5              // its x sums (q8b_xf)
        bl      quantize_core
        add     x19, x19, x22
        add     x23, x23, #1
        b       1b
2:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void quantize_x_slot(const float *x x0, uint64 n x1, uint64 t x2, uint64 k0 x3)
// Quantizes x[0..n) into elements k0 .. k0 + n - 1 of the q8b slot of token t
// (k0 and n multiples of 32). Blocks are independent, so a token quantized in
// parts gets the same bytes as quantize_x_batch. Clobbers x0-x6, SIMD.
quantize_x_slot:
        mov     x4, #XQ_STRIDE
        ADR_L   x5, q8b_xq
        madd    x5, x2, x4, x5
        add     x5, x5, x3              // int8 of element k0
        mov     x4, #XS_STRIDE
        ADR_L   x6, q8b_xs
        madd    x6, x2, x4, x6
        add     x3, x6, x3, lsr #3      // scale of block k0 / 32
        mov     x2, x5
        ldr     x5, =Q8B_XF_OFF
        add     x5, x3, x5              // its x sum (q8b_xf)
        b       quantize_core

// void dequant_row_q8_0(const void *row x0, float *out x1, uint64 K x2)
dequant_row_q8_0:
        add     x3, x0, x2              // fp16 scales
        lsr     x2, x2, #5
1:      cbz     x2, 2f
        ldr     h16, [x3], #2
        fcvt    s16, h16
        ldp     q0, q1, [x0], #32
        sxtl    v2.8h, v0.8b
        sxtl2   v3.8h, v0.16b
        sxtl    v4.8h, v1.8b
        sxtl2   v5.8h, v1.16b
        sxtl    v20.4s, v2.4h
        sxtl2   v21.4s, v2.8h
        sxtl    v22.4s, v3.4h
        sxtl2   v23.4s, v3.8h
        sxtl    v24.4s, v4.4h
        sxtl2   v25.4s, v4.8h
        sxtl    v26.4s, v5.4h
        sxtl2   v27.4s, v5.8h
        .irp r, 20, 21, 22, 23, 24, 25, 26, 27
        scvtf   v\r\().4s, v\r\().4s
        fmul    v\r\().4s, v\r\().4s, v16.s[0]
        .endr
        stp     q20, q21, [x1], #32
        stp     q22, q23, [x1], #32
        stp     q24, q25, [x1], #32
        stp     q26, q27, [x1], #32
        sub     x2, x2, #1
        b       1b
2:      ret

// float dot_f32(const float *a x0, const float *b x1, uint64 n x2) -> s0  (n % 16 == 0)
dot_f32:
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
1:      ldp     q4, q5, [x0], #32
        ldp     q6, q7, [x0], #32
        ldp     q16, q17, [x1], #32
        ldp     q18, q19, [x1], #32
        fmla    v0.4s, v4.4s, v16.4s
        fmla    v1.4s, v5.4s, v17.4s
        fmla    v2.4s, v6.4s, v18.4s
        fmla    v3.4s, v7.4s, v19.4s
        subs    x2, x2, #16
        b.gt    1b
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v0.4s, v0.4s, v2.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
        ret

// float dot_f16(const float *a x0, const f16 *b x1, uint64 n x2) -> s0  (n % 16 == 0)
// dot_f32 of a and the exact f32 widening of b: the same products and sums.
dot_f16:
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
1:      ldp     q4, q5, [x0], #32
        ldp     q6, q7, [x0], #32
        ldp     q16, q18, [x1], #32
        fcvtl2  v17.4s, v16.8h
        fcvtl   v16.4s, v16.4h
        fcvtl2  v19.4s, v18.8h
        fcvtl   v18.4s, v18.4h
        fmla    v0.4s, v4.4s, v16.4s
        fmla    v1.4s, v5.4s, v17.4s
        fmla    v2.4s, v6.4s, v18.4s
        fmla    v3.4s, v7.4s, v19.4s
        subs    x2, x2, #16
        b.gt    1b
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v0.4s, v0.4s, v2.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
        ret

// void saxpy_f32(float *dst x0, const float *src x1, uint64 n x2, float alpha s0)
saxpy_f32:
1:      ldp     q4, q5, [x0]
        ldp     q6, q7, [x0, #32]
        ldp     q16, q17, [x1], #32
        ldp     q18, q19, [x1], #32
        fmla    v4.4s, v16.4s, v0.s[0]
        fmla    v5.4s, v17.4s, v0.s[0]
        fmla    v6.4s, v18.4s, v0.s[0]
        fmla    v7.4s, v19.4s, v0.s[0]
        stp     q4, q5, [x0], #32
        stp     q6, q7, [x0], #32
        subs    x2, x2, #16
        b.gt    1b
        ret

        .section .rodata
        .balign 8
q8_consts:
        .float  0.007874015748031496, 127.0     // 1/127, 127

        .bss
        // The GEMV reads x from q8_xq and its block scales from q8_xs. On the
        // Cortex-A55, decode lost 12-18% per core whenever the two lay on both
        // sides of a 64 KB boundary of the address space (as after 20 KB more
        // .rodata moved the .bss); 64 KB alignment keeps them in one 64 KB
        // region whatever the size of the sections before
        // (results/a55-alignment.txt).
        .balign 65536
q8_xq:  .skip   Q8_MAX_K
        .balign 64
q8_xs:  .skip   (Q8_MAX_K / 32) * 4
        .balign 64
q8_xf:  .skip   (Q8_MAX_K / 32) * 4     // Q4_K: scale * sum(x) per block
        .balign 65536                   // the same for the slots of the batched
q8b_xq: .skip   MAX_BATCH * XQ_STRIDE   // prefill: 4x A55 prefill lost 1-7% at
        .balign 64                      // other offsets of q8b_xq in its 64 KB
q8b_xs: .skip   MAX_BATCH * XS_STRIDE   // region
q8b_xf: .skip   MAX_BATCH * XS_STRIDE   // Q4_K x sums, at q8b_xs + Q8B_XF_OFF
g_q4k_on: .skip 4                       // the model has Q4_K weights
        .balign 8
g_mm_b: .skip   8
g_mm_m4: .skip  8
