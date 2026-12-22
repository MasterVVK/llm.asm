// ============================================================================
// bf16.s — products of BF16 rows with the F32 vectors of up to 4 tokens at
// once, AArch64 (the router, the n-gram step's projections: moe.s, q4.s)
//
// moe_dot4_bf16 takes 4 rows for one token: 4 streams a core, and a pass of
// B tokens goes over the rows B times. Here a row is one stream, read once
// for all the tokens; each dot is moe_dot's: 16 values into 4 accumulators,
// their sums in the same order, bit for bit.
// ============================================================================
        .include "constants.s"

        .text
        .global bf16_rows

// BFSTEP n: 16 values of the row into the accumulators of the first n tokens
        .macro  BFACC p, a0, a1, a2, a3
        ldp     q4, q5, [\p], #32
        ldp     q6, q7, [\p], #32
        fmla    \a0\().4s, v4.4s, v28.4s
        fmla    \a1\().4s, v5.4s, v29.4s
        fmla    \a2\().4s, v6.4s, v30.4s
        fmla    \a3\().4s, v7.4s, v31.4s
        .endm
        .macro  BFSTEP n
        ldp     q28, q30, [x8], #32             // values 0-7, 8-15
        shll2   v29.4s, v28.8h, #16
        shll    v28.4s, v28.4h, #16
        shll2   v31.4s, v30.8h, #16
        shll    v30.4s, v30.4h, #16
        BFACC   x9, v0, v1, v2, v3
        .if     \n > 1
        BFACC   x10, v16, v17, v18, v19
        .endif
        .if     \n > 2
        BFACC   x11, v20, v21, v22, v23
        .endif
        .if     \n > 3
        BFACC   x12, v24, v25, v26, v27
        .endif
        .endm
        .macro  BFZERO a0, a1, a2, a3
        movi    \a0\().4s, #0
        movi    \a1\().4s, #0
        movi    \a2\().4s, #0
        movi    \a3\().4s, #0
        .endm
        .macro  BFSUM a0, a1, a2, a3            // moe_dot's sums, one token's out
        fadd    \a0\().4s, \a0\().4s, \a1\().4s
        fadd    \a2\().4s, \a2\().4s, \a3\().4s
        fadd    \a0\().4s, \a0\().4s, \a2\().4s
        faddp   \a0\().4s, \a0\().4s, \a0\().4s
        faddp   s4, \a0\().2s
        str     s4, [x16]
        add     x16, x16, x7
        .endm

// BFROWS n: the x4 rows from x0 for n tokens
        .macro  BFROWS n, pfop, pfdist
        mov     x8, x0
        mov     x14, x4
        mov     x15, x2
71:     mov     x9, x1
        add     x10, x9, x6
        add     x11, x10, x6
        add     x12, x11, x6
        BFZERO  v0, v1, v2, v3
        .if     \n > 1
        BFZERO  v16, v17, v18, v19
        .endif
        .if     \n > 2
        BFZERO  v20, v21, v22, v23
        .endif
        .if     \n > 3
        BFZERO  v24, v25, v26, v27
        .endif
        mov     x13, x3
72:     prfm    \pfop, [x8, #\pfdist]
        BFSTEP  \n
        BFSTEP  \n
        subs    x13, x13, #32
        b.ne    72b
        mov     x16, x15
        BFSUM   v0, v1, v2, v3
        .if     \n > 1
        BFSUM   v16, v17, v18, v19
        .endif
        .if     \n > 2
        BFSUM   v20, v21, v22, v23
        .endif
        .if     \n > 3
        BFSUM   v24, v25, v26, v27
        .endif
        add     x15, x15, #4
        subs    x14, x14, #1
        b.ne    71b
        .endm

// void bf16_rows(const uint16 *W x0, const float *x x1, float *out x2,
// uint64 K x3 (a multiple of 32), uint64 rows x4, uint64 B x5, uint64 xs x6,
// uint64 os x7): out[t][r] = W[r] . x[t] for the rows from W and B tokens,
// xs and os bytes from a token to the next in x and out. Leaf, x8-x16.
        .macro  BF16ROWS name, pfop, pfdist
\name:
1:      cmp     x5, #2
        b.lo    2f
        b.eq    3f
        cmp     x5, #4
        b.lo    4f
        BFROWS  4, \pfop, \pfdist
        add     x1, x1, x6, lsl #2
        add     x2, x2, x7, lsl #2
        subs    x5, x5, #4
        b.ne    1b
        ret
2:      BFROWS  1, \pfop, \pfdist
        ret
3:      BFROWS  2, \pfop, \pfdist
        ret
4:      BFROWS  3, \pfop, \pfdist
        ret
        .endm
        BF16ROWS bf16_rows, PLDL1STRM, 512
        .ifdef DKBENCH                          // other prefetch distances
        .global bf16_rows_s1k, bf16_rows_s2k, bf16_rows_k3k
        BF16ROWS bf16_rows_s1k, PLDL1STRM, 1024
        BF16ROWS bf16_rows_s2k, PLDL1STRM, 2048
        BF16ROWS bf16_rows_k3k, PLDL2KEEP, 3072
        .endif
