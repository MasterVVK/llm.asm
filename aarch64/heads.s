// ============================================================================
// heads.s - the next tokens without the whole LM head (--head-pq with an
// "APQ3" file of scripts/export_head_fast.py)
//
// A token is the largest of vocab logits, and nearly every row of the head is
// nowhere near it. The file holds the rows as 4-bit codes (mtp.s: a row's
// score is the sum of the table entries that its codes name, about its logit)
// in an order of their own: first the H rows that are the largest most often,
// then the others. The others also have short codes, over the dimensions that
// move the logits most: a score from a third of the bytes or less. For the x
// of a call (hq_heads):
//
//   hq_tables   the tables of x for the rows' codes and for the short ones
//   hq_scan     the scores of the H frequent rows by all their codes
//   hq_bound    the exact logits of the few best of them: L, the largest. The
//               thresholds, linear in L and in s, the spread of the frequent
//               rows' scores
//   hq_first    the other rows' short scores: those at the threshold or above
//               are listed (none are looked at for an x whose L is so large
//               that a frequent row must be the token),
//   hq_pick     get their scores by all their codes,
//   hq_rows     and at the next threshold or above their exact logits, as the
//               frequent rows at theirs
//
// The token is the first of the largest exact logits: the whole head's argmax
// whenever that row passes its thresholds. The file holds their factors,
// fitted on hundreds of thousands of recorded x so that it does but for about
// one x in fifty thousand (one in a hundred and fifty for the drafts, where a
// miss costs no more than a draft). This rests on data, it is no proof: hence
// an option.
//
// With a temperature (sample.s) the trunk's token is not the largest logit's but
// one drawn from those near it. The thresholds then are those for L - smp_span
// instead of L, so that a row with that logit passes as the best one does
// otherwise, and the rows that have one so large go into the x's list, from
// which pick_list draws. Here too the codes can miss a row, and a token further
// below is left out: how often another one is drawn than from the whole head
// is in results/qwen4.txt.
//
// With --keep-script (script.s) some tokens count less at some positions, with a
// penalty (0 or more) those that the answer has. The next token may be that much
// further down then. What counts in the end is above the largest logit as it
// counts, less smp_span: where the list does not reach there, the x is looked at
// once more, with one that does (hq_again).
//
// The exact logits are those of the rows found and no others (lf_list), bit for
// bit those of the whole head. The H frequent rows, nine tenths of these, are read
// from a copy side by side in memory (hq_fill), the others as they lie in the
// model's file. The pages of those that no text has needed for a while are on the
// disk: hq_pick asks for all of a call's together, before hq_rows reads them, as
// a disk brings many in the time of a few. The rest is integer sums and fixed
// orders: the same x gives the same token whatever thread takes which item.
//
// The file (little-endian; its parts in turn, each whole lines of 64 bytes):
//    0  u32 "APQ3", vocab, dim, H, NA, NT (short codes a row: the drafts take
//       the first NA of the NT), 0, 0
//   32  f32 [2][3][2]: for the trunk's tokens, then for the drafts, the
//       factors a, b of the thresholds of the frequent rows, of the short
//       scores, of the others' scores: the mean of those scores + a L + b s
//   80  f32 [2][2]: for each of the two, c, d: with L at c + d s or above no
//       other row is looked at
//  128  f32 [dim / 4][4][16]: the 16 centroids of each 4 dimensions
//       f32 [dim]: the mean of the rows that are not frequent
//       u16 [NT][8], f32 [NT][8][16]: the short codes' dimensions, centroids
//       u32 [vocab]: the head's row at each place of the order
//       f16 [vocab]: what to add to its score
//       the codes of the first H rows: per block of 16 rows, per pair of
//       subspaces 16 bytes, row r's codes in byte r (the first in bits 0-3)
//       the short codes of the others, the same for the first NA, then for
//       the other NT - NA
//       the codes of the others, row by row: per pair of subspaces a byte
// ============================================================================
        .include "constants.s"

        .equ    HQ_DMAX, 4096                   // dim at most
        .equ    HQ_NMAX, 512                    // short codes at most
        .equ    HQ_HDR, 128                     // the header
        .equ    HQ_AB, 16                       // blocks an item of hq_scan
        .equ    HQ_SB, 8                        // blocks a scan before the next x
        .equ    HQ_FB, 32                       // blocks an item of hq_first
        .equ    HQ_CR, 32                       // rows an item of hq_rows
        .equ    HQ_CGS, 4
        .equ    HQ_CG, 1 << HQ_CGS              // or frequent ones
        .equ    HQ_Q, 8                         // frequent rows tried first
        .equ    HQ_CSH, 13                      // fours of rows in an x's list at most
        .equ    HQ_CMAX, 1 << HQ_CSH

        .equ    HQ_DIM, 0                       // hq: the file's sizes and parts
        .equ    HQ_V, 8
        .equ    HQ_H, 16
        .equ    HQ_NA, 24
        .equ    HQ_NT, 32
        .equ    HQ_CENT, 40
        .equ    HQ_MEAN, 48
        .equ    HQ_DIMS, 56
        .equ    HQ_CENT0, 64
        .equ    HQ_ORDER, 72
        .equ    HQ_OFF, 80
        .equ    HQ_FCODES, 88
        .equ    HQ_ACODES, 96
        .equ    HQ_BCODES, 104
        .equ    HQ_RCODES, 112
        .equ    HQ_NF, 120                      // items of hq_scan
        .equ    HQ_NB, 128                      // blocks of the other rows
        .equ    HQ_M, 136                       // the x of this call
        .equ    HQ_USE, 144                     // 0 the trunk's, 1 a draft's
        .equ    HQ_XF, 152                      // the x, f32 [m][dim]
        .equ    HQ_QF, 160                      // the scores, u16 [m][H]
        .equ    HQ_ST, 168                      // hq_scan's sums [m][NF][ST_SZ]
        .equ    HQ_RL, 176                      // the rows listed, u32 [m][V - H]
        .equ    HQ_RN, 184                      // hq_first's counts, u32
        .equ    HQ_NI, 192                      // [m][NI] (its items)
        .equ    HQ_GL, 200                      // the frequent ones, u32 [m][H]
        .equ    HQ_RES, 208                     // hq_rows' results [items][RS_SZ]
        .equ    HQ_DRAW, 216                    // 1: the tokens are drawn, and the
        .equ    HQ_CL, 224                      // rows for it [m][HQ_CMAX][32],
        .equ    HQ_SPAN, 232                    // f32: how far below L they reach
        .equ    HQ_COPY, 240                    // the H frequent rows' copy, a
        .equ    HQ_ROWB, 248                    // row's bytes, the head's rows in
        .equ    HQ_HEAD, 256                    // the model's file
        .equ    HQ_AT, 264                      // u32 [vocab]: each row's place
        .equ    HQ_SZ, 272                      // among the H (-1: none)

        .equ    HX_UR, 0                        // per x: what 1 in a row's score
        .equ    HX_BR, 4                        // stands for (f32), and 0
        .equ    HX_U0, 8                        // a short score's
        .equ    HX_B0, 12
        .equ    HX_M0, 16                       // the mean logit of the others
        .equ    HX_L, 20                        // L
        .equ    HX_BEST, 24                     // the largest logit (f32) and its
        .equ    HX_ROW, 28                      // row (u32, -1: none)
        .equ    HX_T0, 32                       // the thresholds (u32) of the
        .equ    HX_TR, 36                       // short scores, of the scores
        .equ    HX_NR, 40                       // rows and frequent rows listed
        .equ    HX_NG, 44
        .equ    HX_DR, 48                       // a row to try too (-1: none)
        .equ    HX_SUM, 56                      // drafts: sum of exp(logit - L)
        .equ    HX_LOW, 60                      // drawn: the least logit that counts
        .equ    HX_SZ, 64

        .equ    RL_MAX, HQ_CR                   // a list of rows for hq_run:
        .equ    RL_N, 0                         // u64: how many
        .equ    RL_OUT, 16                      // f32 [RL_MAX]: their logits
        .equ    RL_ID, RL_OUT + 4 * RL_MAX      // u32 [RL_MAX]: the rows
        .equ    RL_P, RL_ID + 4 * RL_MAX        // u64 [RL_MAX]: where they lie
        .equ    RL_SZ, RL_P + 8 * RL_MAX

        .equ    ST_SUM, 0                       // the scores' sum, their squares'
        .equ    ST_SQ, 8                        // sum, the largest
        .equ    ST_MAX, 16
        .equ    ST_SZ, 24

        .equ    RS_BEST, 0                      // as HX_BEST, HX_ROW, HX_SUM; the
        .equ    RS_ROW, 4                       // rows that got exact logits
        .equ    RS_SUM, 8
        .equ    RS_N, 12
        .equ    RS_SZ, 16

        .text
        .global hq_open, hq_fill, hq_draft, hq_trunk
        .global hq_map, hq_nx, hq_nr, hq_ng, hq_nw

// HQ_OFFS a, b: the scores \a, \b (u16) of 16 rows plus their offsets (f16 in
// v2, v3) times v31. Clobbers v2-v7.
        .macro  HQ_OFFS a, b
        fcvtl   v4.4s, v2.4h
        fcvtl2  v5.4s, v2.8h
        fcvtl   v6.4s, v3.4h
        fcvtl2  v7.4s, v3.8h
        fmul    v4.4s, v4.4s, v31.4s
        fmul    v5.4s, v5.4s, v31.4s
        fmul    v6.4s, v6.4s, v31.4s
        fmul    v7.4s, v7.4s, v31.4s
        fcvtns  v4.4s, v4.4s
        fcvtns  v5.4s, v5.4s
        fcvtns  v6.4s, v6.4s
        fcvtns  v7.4s, v7.4s
        sqxtn   v4.4h, v4.4s
        sqxtn2  v4.8h, v5.4s
        sqxtn   v6.4h, v6.4s
        sqxtn2  v6.8h, v7.4s
        usqadd  \a\().8h, v4.8h
        usqadd  \b\().8h, v6.8h
        .endm

// HQ_PART off, bytes: the file's next part, \bytes (a register) long: its
// address (x9) into hq at \off, x9 past it
        .macro  HQ_PART off, bytes
        str     x9, [x19, #\off]
        add     x9, x9, \bytes
        .endm

// HQ_MEM off, bytes: the same for the memory (x0), \bytes for each x
        .macro  HQ_MEM off, bytes
        str     x0, [x19, #\off]
        mov     x9, #SPEC_BMAX
        madd    x0, \bytes, x9, x0
        .endm

// int64 hq_open(const uint8 *file x0, uint64 size x1) -> 0, or -1 (not a file
// of this model, or no memory): the file mapped at x0 checked and taken
hq_open:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, hq
        mov     x20, x0
        cmp     x1, #HQ_HDR
        b.lo    9f
        ADR_L   x9, g_ctx                       // vocab, dim: the model's
        ldr     x21, [x9, #CTX_VOCAB_SIZE]
        ldr     x22, [x9, #CTX_DIM]
        ldp     w9, w10, [x20, #4]
        cmp     x9, x21
        ccmp    x10, x22, #0, eq
        b.ne    9f
        ldp     w23, w24, [x20, #12]            // H, NA
        ldr     w25, [x20, #20]                 // NT
        tst     x21, #31                        // whole pairs of blocks, whole
        b.ne    9f                              // super-blocks of the head
        tst     x22, #255
        b.ne    9f
        cmp     x22, #HQ_DMAX
        b.hi    9f
        tst     x23, #(16 * HQ_AB - 1)          // whole items
        b.ne    9f
        cbz     x23, 9f
        cmp     x23, x21
        b.hs    9f
        orr     x9, x24, x25                    // whole groups of 4 pairs
        tst     x9, #7
        b.ne    9f
        cbz     x24, 9f
        cmp     x24, x25
        b.hi    9f
        cmp     x25, #HQ_NMAX
        b.hi    9f
        stp     x22, x21, [x19, #HQ_DIM]
        stp     x23, x24, [x19, #HQ_H]
        str     x25, [x19, #HQ_NT]
        lsr     x9, x23, #8                     // 16 HQ_AB = 256
        str     x9, [x19, #HQ_NF]
        sub     x26, x21, x23                   // the other rows
        lsr     x9, x26, #4
        str     x9, [x19, #HQ_NB]
        add     x9, x9, #(HQ_FB - 1)
        lsr     x9, x9, #5
        str     x9, [x19, #HQ_NI]
        add     x9, x20, #HQ_HDR                // the parts in turn
        HQ_PART HQ_CENT, "x22, lsl #6"
        HQ_PART HQ_MEAN, "x22, lsl #2"
        HQ_PART HQ_DIMS, "x25, lsl #4"
        HQ_PART HQ_CENT0, "x25, lsl #9"
        HQ_PART HQ_ORDER, "x21, lsl #2"
        HQ_PART HQ_OFF, "x21, lsl #1"
        lsr     x10, x22, #3                    // a row's codes, bytes
        mul     x11, x10, x23
        HQ_PART HQ_FCODES, x11
        mul     x11, x26, x24
        lsr     x11, x11, #1
        HQ_PART HQ_ACODES, x11
        sub     x11, x25, x24
        mul     x11, x11, x26
        lsr     x11, x11, #1
        HQ_PART HQ_BCODES, x11
        mul     x11, x10, x26
        HQ_PART HQ_RCODES, x11
        sub     x9, x9, x20
        cmp     x9, x1
        b.ne    9f
        ldr     x9, [x19, #HQ_DIMS]             // the short codes' dimensions
        lsl     x10, x25, #3
1:      ldrh    w11, [x9], #2
        cmp     x11, x22
        b.hs    9f
        subs    x10, x10, #1
        b.ne    1b
        ADR_L   x10, hq_thr                     // the factors
        ldp     q0, q1, [x20, #32]
        ldp     q2, q3, [x20, #64]
        stp     q0, q1, [x10]
        stp     q2, q3, [x10, #32]
        ldr     x9, [x19, #HQ_NI]               // the memory, for SPEC_BMAX x:
        add     x24, x9, #15                    // the counts (whole lines)
        and     x24, x24, #~15
        lsl     x24, x24, #2
        lsr     x25, x26, #5                    // the results: V - H / HQ_CR + 1
        add     x25, x25, x23, lsr #HQ_CGS      // items, H / HQ_CG + 1
        add     x25, x25, #2
        lsl     x25, x25, #4                    // RS_SZ = 16
        lsl     x9, x22, #2                     // the x, the scores, the sums,
        add     x9, x9, x23, lsl #1             // the rows listed, the frequent
        add     x9, x9, x23, lsr #3             // ones (H / 256 ST_SZ < H / 8)
        add     x9, x9, x26, lsl #2
        add     x9, x9, x23, lsl #2
        add     x9, x9, x24                     // the rows to draw from
        add     x9, x9, x25
        add     x9, x9, #(32 * HQ_CMAX)
        mov     x10, #SPEC_BMAX
        mul     x0, x9, x10
        lsr     x9, x22, #8                     // once: the places, the copy of
        mov     x10, #210                       // the frequent rows
        mul     x9, x9, x10
        str     x9, [x19, #HQ_ROWB]
        madd    x0, x9, x23, x0
        add     x0, x0, x21, lsl #2
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    9f
        lsl     x10, x22, #2
        HQ_MEM  HQ_XF, x10
        lsl     x10, x23, #1
        HQ_MEM  HQ_QF, x10
        lsr     x10, x23, #3
        HQ_MEM  HQ_ST, x10
        lsl     x10, x26, #2
        HQ_MEM  HQ_RL, x10
        HQ_MEM  HQ_RN, x24
        lsl     x10, x23, #2
        HQ_MEM  HQ_GL, x10
        HQ_MEM  HQ_RES, x25
        mov     x10, #(32 * HQ_CMAX)
        HQ_MEM  HQ_CL, x10
        str     x0, [x19, #HQ_AT]
        ldr     x9, [x19, #HQ_ORDER]            // the order: each row of the
        mov     x10, x21                        // head once (marked in HQ_AT,
        mov     w12, #1                         // all 0 so far)
2:      ldr     w11, [x9], #4
        cmp     x11, x21
        b.hs    9f
        ldr     w13, [x0, x11, lsl #2]
        cbnz    w13, 9f
        str     w12, [x0, x11, lsl #2]
        subs    x10, x10, #1
        b.ne    2b
        add     x0, x0, x21, lsl #2
        str     x0, [x19, #HQ_COPY]
        ADR_L   x9, g_lmh_ptr
        ldr     x9, [x9]
        str     x9, [x19, #HQ_HEAD]
        ADR_L   x9, hq_map
        str     x20, [x9]
        mov     x0, #0
        b       10f
9:      mov     x0, #-1
10:     ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void hq_fill(void): the places of the frequent rows in the order of their codes,
// and their copy in that order, read from the model's file from its start to its
// end. Leaf.
hq_fill:
        ADR_L   x8, hq
        ldr     x0, [x8, #HQ_AT]
        ldr     x1, [x8, #HQ_V]                 // (a multiple of 32)
        mov     x9, x0
        mov     x10, x1
        movi    v0.16b, #0xff
1:      stp     q0, q0, [x9], #32
        subs    x10, x10, #8
        b.ne    1b
        ldr     x2, [x8, #HQ_ORDER]
        ldr     x6, [x8, #HQ_H]
        mov     x7, #0
2:      ldr     w9, [x2, x7, lsl #2]
        str     w7, [x0, x9, lsl #2]
        add     x7, x7, #1
        cmp     x7, x6
        b.lo    2b
        ldp     x3, x4, [x8, #HQ_COPY]          // (and HQ_ROWB)
        ldr     x5, [x8, #HQ_HEAD]
3:      ldr     w9, [x0], #4
        cmn     w9, #1
        b.eq    5f
        madd    x9, x9, x4, x3
        mov     x10, x5
        mov     x11, x4
4:      ldrh    w12, [x10], #2
        strh    w12, [x9], #2
        subs    x11, x11, #2
        b.ne    4b
5:      add     x5, x5, x4
        subs    x1, x1, #1
        b.ne    3b
        ret

// hq_lut(const float *x x0, const float *cent x1, uint8 *lut x2, float *tmp
// x3, uint64 subspaces x4) -> s0 what 1 in a score stands for (0: no scores,
// x is 0 or not finite), s1 what a score of 0 does: pq_lut's tables
hq_lut:
        stp     x29, x30, [sp, #-16]!
        bl      pq_range                        // s26 the largest range, s25 the
        ldp     x29, x30, [sp], #16             // sum of the least entries
        ADR_L   x9, hq_qmax
        ldr     s27, [x9]
hq_unit:
        fmov    s1, s25
        movi    v0.4s, #0
        fcmp    s26, #0.0
        b.le    1f                              // (or NaN)
        fdiv    s0, s26, s27
        fdiv    s27, s27, s26
        b       pq_fill
1:      ret

// hq_lut0(const float *x x0, const uint16 *dims x5, const float *cent x1,
// uint8 *lut x2, float *tmp x3, uint64 subspaces x4): the same for the short
// codes: 8 dimensions of x a subspace, given by their numbers. Leaf.
hq_lut0:
        mov     x6, x3
        mov     x7, x4
        movi    v26.4s, #0                      // the largest range
        movi    v25.4s, #0                      // the least entries
1:      movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        mov     x8, #8
2:      ldrh    w9, [x5], #2
        add     x9, x0, x9, lsl #2
        ld1r    {v0.4s}, [x9]
        ld1     {v4.4s-v7.4s}, [x1], #64
        fmla    v20.4s, v4.4s, v0.4s
        fmla    v21.4s, v5.4s, v0.4s
        fmla    v22.4s, v6.4s, v0.4s
        fmla    v23.4s, v7.4s, v0.4s
        subs    x8, x8, #1
        b.ne    2b
        fmin    v16.4s, v20.4s, v21.4s
        fmin    v17.4s, v22.4s, v23.4s
        fmin    v16.4s, v16.4s, v17.4s
        fminv   s16, v16.4s
        fmax    v17.4s, v20.4s, v21.4s
        fmax    v18.4s, v22.4s, v23.4s
        fmax    v17.4s, v17.4s, v18.4s
        fmaxv   s17, v17.4s
        fsub    s17, s17, s16
        fmax    s26, s26, s17
        fadd    s25, s25, s16
        dup     v16.4s, v16.s[0]
        fsub    v20.4s, v20.4s, v16.4s
        fsub    v21.4s, v21.4s, v16.4s
        fsub    v22.4s, v22.4s, v16.4s
        fsub    v23.4s, v23.4s, v16.4s
        st1     {v20.4s-v23.4s}, [x6], #64
        subs    x7, x7, #1
        b.ne    1b
        ADR_L   x9, hq_qmax
        ldr     s27, [x9, #4]
        b       hq_unit

// void hq_tables(uint64 i x0): x i / 2's tables: for all codes (i even), or
// for the short ones, with the rest that x needs: the mean logit of the rows
// that are not frequent, x as the head's GEMV takes it
hq_tables:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, hq
        lsr     x20, x0, #1                     // x
        ADR_L   x22, hq_x
        add     x22, x22, x20, lsl #6           // HX_SZ = 64
        ldr     x10, [x19, #HQ_DIM]
        ldr     x21, [x19, #HQ_XF]
        mul     x9, x20, x10
        add     x21, x21, x9, lsl #2
        ADR_L   x3, hq_tmp
        mov     x9, #(16 * HQ_DMAX)
        madd    x3, x0, x9, x3
        tbnz    x0, #0, 1f
        mov     x0, x21
        ldr     x1, [x19, #HQ_CENT]
        ADR_L   x2, hq_rlut
        mov     x9, #(4 * HQ_DMAX)
        madd    x2, x20, x9, x2
        lsr     x4, x10, #2
        bl      hq_lut
        stp     s0, s1, [x22, #HX_UR]
        b       9f
1:      mov     x0, x21
        ldr     x1, [x19, #HQ_CENT0]
        ADR_L   x2, hq_slut
        mov     x9, #(16 * HQ_NMAX)
        madd    x2, x20, x9, x2
        ldp     x4, x9, [x19, #HQ_NA]           // the drafts take the first NA
        ldr     x10, [x19, #HQ_USE]
        cmp     x10, #0
        csel    x4, x4, x9, ne
        ldr     x5, [x19, #HQ_DIMS]
        bl      hq_lut0
        stp     s0, s1, [x22, #HX_U0]
        ldr     x10, [x19, #HQ_DIM]
        ldr     x1, [x19, #HQ_MEAN]
        mov     x9, x21
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
2:      ld1     {v4.4s-v7.4s}, [x9], #64
        ld1     {v16.4s-v19.4s}, [x1], #64
        fmla    v0.4s, v4.4s, v16.4s
        fmla    v1.4s, v5.4s, v17.4s
        fmla    v2.4s, v6.4s, v18.4s
        fmla    v3.4s, v7.4s, v19.4s
        subs    x10, x10, #16
        b.ne    2b
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v0.4s, v0.4s, v2.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
        str     s0, [x22, #HX_M0]
        mov     x0, x21
        ldr     x1, [x19, #HQ_DIM]
        ADR_L   x2, hq_xq
        mov     x9, #HQ_DMAX
        madd    x2, x20, x9, x2
        ADR_L   x3, hq_xs
        add     x3, x3, x20, lsl #9             // HQ_DMAX / 32 f32
        ADR_L   x5, hq_xsum
        add     x5, x5, x20, lsl #9
        bl      quantize_core
        ADR_L   x0, hq_xq                       // (in the order of lf_list)
        mov     x9, #HQ_DMAX
        madd    x0, x20, x9, x0
        ldr     x1, [x19, #HQ_DIM]
        ADR_L   x2, hq_xo
        mov     x9, #(HQ_DMAX * 3 / 2)
        madd    x2, x20, x9, x2
        bl      lf_order
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void hq_scan(uint64 i x0): the scores of HQ_AB blocks of frequent rows for
// each x, HQ_SB of them for each x in turn (the codes from the core's cache
// after the first), and hq_fin's sums
hq_scan:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        ADR_L   x19, hq
        mov     x20, x0
        ldr     x9, [x19, #HQ_DIM]              // a block: 2 dim bytes
        lsl     x9, x9, #5                      // HQ_AB = 16
        ldr     x21, [x19, #HQ_FCODES]
        madd    x21, x20, x9, x21
        ldr     x22, [x19, #HQ_QF]
        add     x22, x22, x20, lsl #9           // 16 HQ_AB u16
        ldr     x23, [x19, #HQ_H]
        mov     x24, #0                         // the first HQ_SB blocks, then
1:      mov     x25, #0                         // the rest; x
2:      mov     x0, x21
        ADR_L   x1, hq_rlut
        mov     x9, #(4 * HQ_DMAX)
        madd    x1, x25, x9, x1
        mul     x9, x25, x23
        add     x2, x22, x9, lsl #1
        ldr     x3, [x19, #HQ_DIM]
        lsr     x3, x3, #3                      // pairs of subspaces
        mov     x4, #HQ_SB
        bl      pq_scan
        add     x25, x25, #1
        ldr     x9, [x19, #HQ_M]
        cmp     x25, x9
        b.lo    2b
        ldr     x9, [x19, #HQ_DIM]
        add     x21, x21, x9, lsl #4            // HQ_SB 2 dim
        add     x22, x22, #(32 * HQ_SB)
        add     x24, x24, #1
        cmp     x24, #(HQ_AB / HQ_SB)
        b.lo    1b
        sub     x22, x22, #(32 * HQ_AB)
        mov     x25, #0
3:      mul     x9, x25, x23
        add     x0, x22, x9, lsl #1
        ldr     x1, [x19, #HQ_OFF]
        add     x1, x1, x20, lsl #9
        ADR_L   x9, hq_x
        add     x9, x9, x25, lsl #6
        ldr     s0, [x9, #HX_UR]
        bl      hq_fin
        ldr     x9, [x19, #HQ_NF]
        madd    x9, x25, x9, x20
        add     x9, x9, x9, lsl #1              // ST_SZ = 24
        ldr     x10, [x19, #HQ_ST]
        add     x9, x10, x9, lsl #3
        stp     x3, x4, [x9]
        str     x5, [x9, #ST_MAX]
        add     x25, x25, #1
        ldr     x9, [x19, #HQ_M]
        cmp     x25, x9
        b.lo    3b
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// hq_fin(uint16 *q x0, const f16 *off x1, float unit s0) -> x3 the sum of the
// HQ_AB blocks' scores with their offsets added, x4 of their squares, x5 the
// largest. Leaf.
hq_fin:
        fmov    s31, #1.0
        fdiv    s31, s31, s0
        dup     v31.4s, v31.s[0]
        movi    v16.4s, #0
        movi    v17.2d, #0
        movi    v18.2d, #0
        movi    v19.8h, #0
        mov     x2, #HQ_AB
1:      ldp     q0, q1, [x0]
        ldp     q2, q3, [x1], #32
        HQ_OFFS v0, v1
        stp     q0, q1, [x0], #32
        umax    v19.8h, v19.8h, v0.8h
        umax    v19.8h, v19.8h, v1.8h
        uadalp  v16.4s, v0.8h
        uadalp  v16.4s, v1.8h
        umull   v20.4s, v0.4h, v0.4h
        umull2  v21.4s, v0.8h, v0.8h
        umull   v22.4s, v1.4h, v1.4h
        umull2  v23.4s, v1.8h, v1.8h
        uadalp  v17.2d, v20.4s
        uadalp  v18.2d, v21.4s
        uadalp  v17.2d, v22.4s
        uadalp  v18.2d, v23.4s
        subs    x2, x2, #1
        b.ne    1b
        uaddlv  d16, v16.4s
        fmov    x3, d16
        add     v17.2d, v17.2d, v18.2d
        addp    d17, v17.2d
        fmov    x4, d17
        umaxv   h19, v19.8h
        umov    w5, v19.h[0]
        ret

// hq_over(const uint16 *q x0, uint64 n x1 (a multiple of 32), uint32 t w2,
// uint32 *out x3, uint64 first x4) -> x0 how many scores are t or more, first
// + their places in out, ascending. Leaf.
hq_over:
        mov     x10, #0                         // found
        lsr     w11, w2, #16                    // t above every u16: none
        cbnz    w11, 9f
        dup     v31.8h, w2
        add     x1, x1, x4                      // the end
1:      ldp     q0, q1, [x0], #32
        ldp     q2, q3, [x0], #32
        cmhs    v0.8h, v0.8h, v31.8h
        cmhs    v1.8h, v1.8h, v31.8h
        cmhs    v2.8h, v2.8h, v31.8h
        cmhs    v3.8h, v3.8h, v31.8h
        uzp1    v0.16b, v0.16b, v1.16b
        uzp1    v2.16b, v2.16b, v3.16b
        shrn    v0.8b, v0.8h, #4                // 4 bits a row
        shrn    v2.8b, v2.8h, #4
        fmov    x12, d0
        fmov    x13, d2
        orr     x14, x12, x13
        cbz     x14, 4f
        mov     x15, x4
2:      cbz     x12, 3f
        rbit    x14, x12
        clz     x14, x14
        mov     x16, #15
        lsl     x16, x16, x14
        bic     x12, x12, x16
        add     x14, x15, x14, lsr #2
        str     w14, [x3, x10, lsl #2]
        add     x10, x10, #1
        b       2b
3:      cbz     x13, 4f                         // the second 16
        mov     x12, x13
        mov     x13, #0
        add     x15, x15, #16
        b       2b
4:      add     x4, x4, #32
        cmp     x4, x1
        b.lo    1b
9:      mov     x0, x10
        ret

// hq_add: the row at place x9 of the order to the list at x12. x19: hq. Leaf,
// x9-x11, x13, x14.
hq_add:
        ldr     x10, [x19, #HQ_ORDER]
        ldr     w10, [x10, x9, lsl #2]          // the row
        ldp     x13, x14, [x19, #HQ_COPY]       // (and HQ_ROWB)
        ldr     x11, [x19, #HQ_H]
        cmp     x9, x11
        b.lo    hq_add2
        mov     x9, x10                         // not copied: in the file
        ldr     x13, [x19, #HQ_HEAD]
hq_add2:
        madd    x13, x9, x14, x13
        ldr     x9, [x12]                       // RL_N
        add     x14, x12, x9, lsl #3
        str     x13, [x14, #RL_P]
        add     x14, x12, x9, lsl #2
        str     w10, [x14, #RL_ID]
        add     x9, x9, #1
        str     x9, [x12]
        ret

// hq_add_id: the row w10 of the head to the list at x12. The same registers.
hq_add_id:
        ldr     x9, [x19, #HQ_AT]
        ldr     w9, [x9, w10, uxtw #2]          // its place among the copied ones
        ldp     x13, x14, [x19, #HQ_COPY]
        cmn     w9, #1
        b.ne    hq_add2
        mov     x9, x10
        ldr     x13, [x19, #HQ_HEAD]
        b       hq_add2

// hq_run: the logits of the rows in the list at x0, against the largest so far of
// x x20 (the bits of its logit in w25, its row in w26; of equal ones the first row
// stays). When tokens are drawn, those that count into the x's list, by fours: a
// four with one that does. The list is empty then (its logits stay). x19: hq, x21:
// the x's record. Clobbers x0-x17, v0-v7, v16-v31.
hq_run:
        ldr     x1, [x0]
        cbz     x1, 9f
        stp     x29, x30, [sp, #-32]!
        str     x22, [sp, #16]
        mov     x22, x0
        ADR_L   x2, hq_xo
        mov     x9, #(HQ_DMAX * 3 / 2)
        madd    x2, x20, x9, x2
        ADR_L   x3, hq_xs
        add     x3, x3, x20, lsl #9
        add     x4, x0, #RL_OUT
        add     x0, x0, #RL_P
        bl      lf_list
        ldr     x10, [x22]
        str     xzr, [x22]
        add     x11, x22, #RL_OUT
        add     x12, x22, #RL_ID
        mov     x9, #0
        fmov    s0, w25
1:      ldr     s1, [x11, x9, lsl #2]
        ldr     w13, [x12, x9, lsl #2]
        fcmp    s1, s0
        b.gt    2f
        b.ne    3f
        cmp     w13, w26
        b.hs    3f
2:      fmov    s0, s1
        mov     w26, w13
3:      add     x9, x9, #1
        cmp     x9, x10
        b.lo    1b
        fmov    w25, s0
        ldr     x14, [x19, #HQ_DRAW]
        cbz     x14, 8f
4:      tst     x9, #3                          // whole fours: the last row again
        b.eq    5f
        str     s1, [x11, x9, lsl #2]
        str     w13, [x12, x9, lsl #2]
        add     x9, x9, #1
        b       4b
5:      ldr     s2, [x21, #HX_LOW]
        ADR_L   x15, hq_nc
        add     x15, x15, x20, lsl #6
6:      ldr     q0, [x11], #16
        ldr     q3, [x12], #16
        fmaxnmv s1, v0.4s
        fcmp    s1, s2
        b.lt    7f                              // (or no number)
        mov     x13, #1
        ldadd   x13, x13, [x15]
        cmp     x13, #HQ_CMAX                   // no room: hq_drawn sees it
        b.hs    7f
        ldr     x14, [x19, #HQ_CL]
        add     x13, x13, x20, lsl #HQ_CSH
        add     x14, x14, x13, lsl #5
        stp     q0, q3, [x14]
7:      subs    x9, x9, #4
        b.ne    6b
8:      ldr     x22, [sp, #16]
        ldp     x29, x30, [sp], #32
9:      ret

// void hq_bound(uint64 i x0): x i's bound L, thresholds and frequent rows (the
// head of this file)
        .equ    HB_L, 112                       // its frame: mean, s; the rows
        .equ    HB_SZ, HB_L + RL_SZ
hq_bound:
        sub     sp, sp, #HB_SZ
        stp     x29, x30, [sp]
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     xzr, [sp, #HB_L]
        ADR_L   x19, hq
        mov     x20, x0
        ADR_L   x21, hq_x
        add     x21, x21, x20, lsl #6
        ldr     x22, [x19, #HQ_NF]
        ldr     x23, [x19, #HQ_ST]              // its sums
        mul     x9, x20, x22
        add     x9, x9, x9, lsl #1
        add     x23, x23, x9, lsl #3
        ldr     x24, [x19, #HQ_QF]              // its scores
        ldr     x9, [x19, #HQ_H]
        mul     x9, x9, x20
        add     x24, x24, x9, lsl #1
        movz    w25, #0xff80, lsl #16           // the largest logit: -inf
        mov     w26, #-1                        // no row
        mov     x9, #-1                         // no thresholds, no lists
        stp     x9, xzr, [x21, #HX_T0]          // (HX_TR, HX_NR, HX_NG)
        str     w25, [x21, #HX_LOW]             // (every row until L is known)
        ADR_L   x9, hq_nc
        add     x9, x9, x20, lsl #6
        str     xzr, [x9]
        ldr     s0, [x21, #HX_UR]
        ldr     s1, [x21, #HX_U0]
        fcmp    s0, #0.0
        b.le    9f                              // (or NaN: no scores, no row)
        fcmp    s1, #0.0
        b.le    9f
        mov     x9, x22                         // the frequent rows' mean and
        mov     x10, #0                         // spread, in units
        mov     x11, #0
        mov     x12, x23
1:      ldp     x13, x14, [x12], #ST_SZ
        add     x10, x10, x13
        add     x11, x11, x14
        subs    x9, x9, #1
        b.ne    1b
        ldr     x9, [x19, #HQ_H]
        ucvtf   d0, x10
        ucvtf   d1, x11
        ucvtf   d2, x9
        fdiv    d0, d0, d2
        fdiv    d1, d1, d2
        fmsub   d1, d0, d0, d1
        fsqrt   d1, d1
        fcvt    s0, d0
        fcvt    s1, d1
        stp     s0, s1, [sp, #96]
        mov     x27, #HQ_Q                      // the best row of each of the
2:      mov     x9, #0                          // HQ_Q best items
        mov     x10, #0                         // the item, its score
        mov     x11, #0
        add     x12, x23, #ST_MAX
3:      ldr     x13, [x12], #ST_SZ
        cmp     x13, x11
        csel    x10, x9, x10, hi
        csel    x11, x13, x11, hi
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    3b
        cbz     x11, 5f
        add     x12, x10, x10, lsl #1
        add     x12, x23, x12, lsl #3
        str     xzr, [x12, #ST_MAX]             // not again
        lsl     x10, x10, #8                    // the first place with it
4:      ldrh    w13, [x24, x10, lsl #1]
        cmp     w13, w11
        b.eq    45f
        add     x10, x10, #1
        b       4b
45:     mov     x9, x10
        add     x12, sp, #HB_L
        bl      hq_add
        subs    x27, x27, #1
        b.ne    2b
5:      add     x0, sp, #HB_L
        bl      hq_run
        str     w25, [x21, #HX_L]               // L (the factors are fitted on it)
        ldr     x10, [x21, #HX_DR]              // the row given
        tbnz    x10, #63, 6f
        add     x12, sp, #HB_L
        bl      hq_add_id
        add     x0, sp, #HB_L
        bl      hq_run
6:      ADR_L   x9, hq_thr                      // the thresholds in units, up to
        ldr     x10, [x19, #HQ_USE]             // the next whole one
        mov     x11, #24
        madd    x9, x10, x11, x9
        ldp     s16, s17, [x9]
        ldp     s18, s19, [x9, #8]
        ldp     s20, s21, [x9, #16]
        ldp     s0, s1, [sp, #96]
        ldp     s2, s3, [x21, #HX_UR]
        ldp     s4, s5, [x21, #HX_U0]
        ldr     s6, [x21, #HX_M0]
        ldr     s7, [x21, #HX_L]
        ldr     x12, [x19, #HQ_DRAW]            // drawn: as if L were the least
        cbz     x12, 7f                         // logit that counts
        ldr     s24, [x19, #HQ_SPAN]
        fsub    s7, s7, s24
        str     s7, [x21, #HX_LOW]
7:
        fmul    s1, s1, s2                      // s
        fmul    s16, s16, s7                    // frequent rows: their mean +
        fmadd   s16, s17, s1, s16               // (a L + b s) / unit
        fdiv    s16, s16, s2
        fadd    s16, s16, s0
        fcvtpu  w2, s16
        fmul    s18, s18, s7                    // short scores (their mean is
        fmadd   s18, s19, s1, s18               // 0): (a L + b s - zero) / unit
        fsub    s18, s18, s5
        fdiv    s18, s18, s4
        fcvtpu  w9, s18
        ADR_L   x12, hq_thr                     // L at c + d s or above: no short
        add     x12, x12, x10, lsl #3           // score is enough
        ldp     s22, s23, [x12, #48]
        fmadd   s22, s23, s1, s22
        fcmp    s7, s22
        csinv   w9, w9, wzr, lt
        fmadd   s20, s20, s7, s6                // scores: (mean + a L + b s -
        fmadd   s20, s21, s1, s20               // zero) / unit
        fsub    s20, s20, s3
        fdiv    s20, s20, s2
        fcvtpu  w10, s20
        stp     w9, w10, [x21, #HX_T0]
        mov     x0, x24                         // the frequent rows' places
        ldr     x1, [x19, #HQ_H]
        ldr     x3, [x19, #HQ_GL]
        mul     x9, x1, x20
        add     x3, x3, x9, lsl #2
        mov     x4, #0
        bl      hq_over
        str     w0, [x21, #HX_NG]
9:      stp     w25, w26, [x21, #HX_BEST]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #HB_SZ
        ret

// HQ_SUM2 c0, c1, t0, t1, t2, t3: 32 bytes of codes (2 pairs of subspaces of 16
// rows) by their 4 tables into v24-v27 (pq_scan's sums). v31 = 0x0F, clobbers
// v20-v23.
        .macro  HQ_SUM2 c0, c1, t0, t1, t2, t3
        and     v20.16b, \c0\().16b, v31.16b
        ushr    v21.16b, \c0\().16b, #4
        and     v22.16b, \c1\().16b, v31.16b
        ushr    v23.16b, \c1\().16b, #4
        tbl     v20.16b, {\t0\().16b}, v20.16b
        tbl     v21.16b, {\t1\().16b}, v21.16b
        tbl     v22.16b, {\t2\().16b}, v22.16b
        tbl     v23.16b, {\t3\().16b}, v23.16b
        add     v20.16b, v20.16b, v21.16b
        add     v22.16b, v22.16b, v23.16b
        uaddw   v24.8h, v24.8h, v20.8b
        uaddw2  v25.8h, v25.8h, v20.16b
        uaddw   v26.8h, v26.8h, v22.8b
        uaddw2  v27.8h, v27.8h, v22.16b
        .endm

// HQ_NIB: 64 bytes of codes (v0-v3: 4 pairs of subspaces of 16 rows) into their
// low halves (v0-v3) and high ones (v4-v7). v31 = 0x0F.
        .macro  HQ_NIB
        ushr    v4.16b, v0.16b, #4
        and     v0.16b, v0.16b, v31.16b
        ushr    v5.16b, v1.16b, #4
        and     v1.16b, v1.16b, v31.16b
        ushr    v6.16b, v2.16b, #4
        and     v2.16b, v2.16b, v31.16b
        ushr    v7.16b, v3.16b, #4
        and     v3.16b, v3.16b, v31.16b
        .endm

// HQ_X8 lut, a, b: the 8 entries that they name in an x's tables (at \lut, which
// goes on; 63 at most each) added up in bytes by fours, then to its 16 sums in
// \a, \b. Clobbers v16-v23.
        .macro  HQ_X8 lut, a, b
        ld1     {v16.16b-v19.16b}, [\lut], #64
        ld1     {v20.16b-v23.16b}, [\lut], #64
        tbl     v16.16b, {v16.16b}, v0.16b
        tbl     v17.16b, {v17.16b}, v4.16b
        tbl     v18.16b, {v18.16b}, v1.16b
        tbl     v19.16b, {v19.16b}, v5.16b
        tbl     v20.16b, {v20.16b}, v2.16b
        tbl     v21.16b, {v21.16b}, v6.16b
        tbl     v22.16b, {v22.16b}, v3.16b
        tbl     v23.16b, {v23.16b}, v7.16b
        add     v16.16b, v16.16b, v17.16b
        add     v18.16b, v18.16b, v19.16b
        add     v20.16b, v20.16b, v21.16b
        add     v22.16b, v22.16b, v23.16b
        add     v16.16b, v16.16b, v18.16b
        add     v20.16b, v20.16b, v22.16b
        uaddw   \a\().8h, \a\().8h, v16.8b
        uaddw2  \b\().8h, \b\().8h, v16.16b
        uaddw   \a\().8h, \a\().8h, v20.8b
        uaddw2  \b\().8h, \b\().8h, v20.16b
        .endm

// void hq_sum(const uint8 *codes x0, const uint8 *lut x1, const uint8 *lut2 x2,
// uint16 *out x3, uint64 n x4, uint64 blocks x5): per block of 16 rows, 64 n
// bytes of short codes, their sums of an x's entries added to those in out,
// and of a second x's (lut2 not 0) to those HQ_FB blocks on: both for 1.5
// times the work of one. Leaf.
hq_sum:
        movi    v31.16b, #0x0f
        cbz     x2, 4f
        add     x6, x3, #(32 * HQ_FB)
1:      ldp     q24, q25, [x3]
        ldp     q26, q27, [x6]
        mov     x9, x1
        mov     x10, x2
        mov     x11, x4
2:      prfm    pldl1strm, [x0, #1024]
        ld1     {v0.16b-v3.16b}, [x0], #64
        HQ_NIB
        HQ_X8   x9, v24, v25
        HQ_X8   x10, v26, v27
        subs    x11, x11, #1
        b.ne    2b
        stp     q24, q25, [x3], #32
        stp     q26, q27, [x6], #32
        subs    x5, x5, #1
        b.ne    1b
        ret
4:      ldp     q24, q25, [x3]
        mov     x9, x1
        mov     x11, x4
5:      prfm    pldl1strm, [x0, #1024]
        ld1     {v0.16b-v3.16b}, [x0], #64
        HQ_NIB
        HQ_X8   x9, v24, v25
        subs    x11, x11, #1
        b.ne    5b
        stp     q24, q25, [x3], #32
        subs    x5, x5, #1
        b.ne    4b
        ret

// void hq_first(uint64 i x0): the short scores of HQ_FB blocks for the x of
// hq_act, two at once, and the places of those at an x's threshold or above
// (from 0 after the frequent rows) into its list, from the item's first place
// on; how many
hq_first:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        sub     sp, sp, #(2 * 32 * HQ_FB)       // the scores of two x
        ADR_L   x19, hq
        mov     x20, x0
        lsl     x21, x0, #5                     // its first block
        ldr     x9, [x19, #HQ_NB]
        sub     x22, x9, x21                    // its blocks
        mov     x9, #HQ_FB
        cmp     x22, x9
        csel    x22, x22, x9, lo
        mov     x23, #0                         // place in hq_act
1:      mov     x9, sp
        movi    v0.16b, #0
        mov     x10, #(2 * HQ_FB)
2:      stp     q0, q0, [x9], #32
        subs    x10, x10, #1
        b.ne    2b
        ADR_L   x9, hq_act
        add     x9, x9, x23, lsl #3
        ldp     x25, x26, [x9]                  // two x (the second -1: none)
        ADR_L   x24, hq_slut                    // their tables
        mov     x10, #(16 * HQ_NMAX)
        madd    x1, x25, x10, x24
        madd    x2, x26, x10, x24
        cmn     x26, #1
        csel    x2, x2, xzr, ne
        mov     x24, x1
        ldr     x9, [x19, #HQ_NA]
        ldr     x0, [x19, #HQ_ACODES]
        mul     x10, x21, x9
        add     x0, x0, x10, lsl #3             // 8 bytes a subspace
        mov     x3, sp
        lsr     x4, x9, #3
        mov     x5, x22
        mov     x7, x2
        bl      hq_sum
        ldp     x9, x10, [x19, #HQ_NA]          // the trunk's: the others too
        subs    x4, x10, x9
        ldr     x11, [x19, #HQ_USE]
        ccmp    x11, #0, #0, ne
        b.ne    3f
        ldr     x0, [x19, #HQ_BCODES]
        mul     x10, x21, x4
        add     x0, x0, x10, lsl #3
        add     x1, x24, x9, lsl #4
        add     x2, x7, x9, lsl #4
        cmp     x7, #0
        csel    x2, x2, xzr, ne
        mov     x3, sp
        lsr     x4, x4, #3
        mov     x5, x22
        bl      hq_sum
3:      mov     x24, sp                         // each one's scores
4:      ADR_L   x9, hq_x
        add     x9, x9, x25, lsl #6
        ldr     w2, [x9, #HX_T0]
        mov     x0, x24
        lsl     x1, x22, #4
        ldr     x3, [x19, #HQ_NB]
        mul     x3, x3, x25
        add     x3, x3, x21
        ldr     x9, [x19, #HQ_RL]
        add     x3, x9, x3, lsl #6              // 16 u32 a block
        lsl     x4, x21, #4
        bl      hq_over
        ldr     x9, [x19, #HQ_NI]
        add     x9, x9, #15
        and     x9, x9, #~15
        madd    x9, x9, x25, x20
        ldr     x10, [x19, #HQ_RN]
        str     w0, [x10, x9, lsl #2]
        add     x24, x24, #(32 * HQ_FB)
        mov     x25, x26
        mov     x26, #-1
        cmn     x25, #1
        b.ne    4b
        add     x23, x23, #2
        ADR_L   x9, hq_nact
        ldr     x9, [x9]
        cmp     x23, x9
        b.lo    1b
        add     sp, sp, #(2 * 32 * HQ_FB)
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// hq_list(uint64 i x0): x i's rows from hq_first's items together, in order,
// and how many (HX_NR). Leaf.
hq_list:
        ADR_L   x9, hq
        ADR_L   x10, hq_x
        add     x10, x10, x0, lsl #6
        ldr     x11, [x9, #HQ_RL]
        ldr     x12, [x9, #HQ_NB]
        mul     x12, x12, x0
        add     x11, x11, x12, lsl #6           // an item's part
        mov     x12, x11                        // the end of the list
        ldr     x13, [x9, #HQ_NI]
        add     x14, x13, #15
        and     x14, x14, #~15
        mul     x14, x14, x0
        ldr     x15, [x9, #HQ_RN]
        add     x14, x15, x14, lsl #2           // the counts
        mov     x15, #0
1:      ldr     w16, [x14], #4
        cbz     x16, 3f
        add     x15, x15, x16
        mov     x17, x11
        mov     x0, x12
        add     x12, x12, x16, lsl #2
2:      ldr     q0, [x17], #16
        str     q0, [x0], #16
        subs    x16, x16, #4
        b.hi    2b
3:      add     x11, x11, #(64 * HQ_FB)
        subs    x13, x13, #1
        b.ne    1b
        str     w15, [x10, #HX_NR]
        ret

// HQ_ITEM: item x0 of hq_rows: its x into x20 and that one's record into x21, its
// number among the x's into x0. Clobbers x9-x11
        .macro  HQ_ITEM
        ADR_L   x9, hq_cum
        mov     x20, #0
1:      add     x10, x20, #1
        ldr     x11, [x9, x10, lsl #3]
        cmp     x0, x11
        b.lo    2f
        mov     x20, x10
        b       1b
2:      ldr     x11, [x9, x20, lsl #3]
        sub     x0, x0, x11
        ADR_L   x21, hq_x
        add     x21, x21, x20, lsl #6
        .endm

// void hq_pick(uint64 j x0): before hq_rows: of its item j, if it is one of HQ_CR
// listed rows, those whose scores by all their codes are at the threshold or above:
// to the front of the item's place in the list, how many into its RS_N. Their pages
// of the model's file are asked for (MADV_WILLNEED).
        .equ    PK_J, 96                        // its frame: the item's result, a
        .equ    PK_OFF, 112                     // batch's offsets, where its rows'
        .equ    PK_P, 144                       // codes are
        .equ    PK_SZ, 272
hq_pick:
        sub     sp, sp, #PK_SZ
        stp     x29, x30, [sp]
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, hq
        ldr     x9, [x19, #HQ_RES]
        add     x9, x9, x0, lsl #4              // RS_SZ = 16
        str     x9, [sp, #PK_J]
        HQ_ITEM
        ldr     w9, [x21, #HX_NR]
        lsl     x22, x0, #5                     // its rows: [x22, x23)
        cmp     x22, x9                         // (HQ_CR = 32)
        b.hs    9f
        add     x23, x22, #HQ_CR
        cmp     x23, x9
        csel    x23, x23, x9, lo
        ldr     x24, [x19, #HQ_RL]
        ldr     x9, [x19, #HQ_NB]
        mul     x9, x9, x20
        add     x24, x24, x9, lsl #6
        add     x25, x24, x22, lsl #2           // where those that pass go
        mov     x26, x25
3:      ldr     x9, [x19, #HQ_DIM]              // 16 rows: where their codes
        lsr     x9, x9, #3                      // are, their offsets (the last
        ldr     x10, [x19, #HQ_RCODES]          // row again after the end)
        ldr     x11, [x19, #HQ_OFF]
        ldr     x12, [x19, #HQ_H]
        add     x11, x11, x12, lsl #1
        add     x12, sp, #PK_P
        add     x13, sp, #PK_OFF
        ldr     w17, [x21, #HX_NR]
        mov     x14, #0
4:      add     x15, x22, x14
        add     x16, x15, #16                   // (the lines of the row 16 on
        cmp     x16, x17                        // asked for now)
        b.hs    5f
        ldr     w16, [x24, x16, lsl #2]
        madd    x16, x16, x9, x10
        prfm    pldl1keep, [x16]
        prfm    pldl1keep, [x16, #64]
        prfm    pldl1keep, [x16, #128]
        prfm    pldl1keep, [x16, #192]
5:      sub     x16, x23, #1
        cmp     x15, x16
        csel    x15, x15, x16, lo
        ldr     w15, [x24, x15, lsl #2]
        ldrh    w16, [x11, x15, lsl #1]
        strh    w16, [x13, x14, lsl #1]
        madd    x15, x15, x9, x10
        str     x15, [x12, x14, lsl #3]
        add     x14, x14, #1
        cmp     x14, #16
        b.lo    4b
        add     x0, sp, #PK_P
        ADR_L   x1, hq_rlut
        mov     x10, #(4 * HQ_DMAX)
        madd    x1, x20, x10, x1
        lsr     x2, x9, #4
        bl      hq_score
        ldr     s31, [x21, #HX_UR]
        fmov    s0, #1.0
        fdiv    s31, s0, s31
        dup     v31.4s, v31.s[0]
        ldp     q2, q3, [sp, #PK_OFF]
        HQ_OFFS v24, v25
        ldr     w9, [x21, #HX_TR]
        dup     v0.4s, w9                       // (one above every u16: none)
        uqxtn   v0.4h, v0.4s
        dup     v0.8h, v0.h[0]
        cmhs    v1.8h, v24.8h, v0.8h
        cmhs    v2.8h, v25.8h, v0.8h
        uzp1    v1.16b, v1.16b, v2.16b
        shrn    v1.8b, v1.8h, #4                // 4 bits a row
        fmov    x27, d1
        sub     x9, x23, x22                    // the rows there are
        cmp     x9, #16
        b.hs    6f
        lsl     x9, x9, #2
        mov     x10, #-1
        lsl     x10, x10, x9
        bic     x27, x27, x10
6:      cbz     x27, 8f
7:      rbit    x9, x27
        clz     x9, x9
        mov     x10, #15
        lsl     x10, x10, x9
        bic     x27, x27, x10
        add     x9, x22, x9, lsr #2
        ldr     w9, [x24, x9, lsl #2]
        str     w9, [x26], #4                   // (never past the one read)
        ldp     x10, x11, [x19, #HQ_ROWB]       // (and HQ_HEAD)
        ldr     x12, [x19, #HQ_ORDER]
        ldr     x13, [x19, #HQ_H]
        add     x9, x9, x13
        ldr     w9, [x12, x9, lsl #2]           // the row
        madd    x0, x9, x10, x11
        add     x1, x0, x10
        and     x0, x0, #~4095
        sub     x1, x1, x0
        mov     x2, #MADV_WILLNEED
        bl      sys_madvise
        cbnz    x27, 7b
8:      add     x22, x22, #16
        cmp     x22, x23
        b.lo    3b
        sub     x9, x26, x25
        lsr     x9, x9, #2
        ldr     x10, [sp, #PK_J]
        str     w9, [x10, #RS_N]
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #PK_SZ
        ret

// void hq_rows(uint64 j x0): item j: the exact logits of what hq_pick left of HQ_CR
// of an x's listed rows, or of HQ_CG of its frequent rows; the result into hq's RES
        .equ    RW_J, 96                        // its frame: the item, the sum
        .equ    RW_SUM, 104                     // and the rows of its result,
        .equ    RW_N, 108                       // the rows
        .equ    RW_L, 112
        .equ    RW_SZ, RW_L + RL_SZ
hq_rows:
        sub     sp, sp, #RW_SZ
        stp     x29, x30, [sp]
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, hq
        stp     x0, xzr, [sp, #RW_J]            // (RW_SUM, RW_N)
        str     xzr, [sp, #RW_L]
        HQ_ITEM
        movz    w25, #0xff80, lsl #16           // the largest logit: -inf
        mov     w26, #-1
        ldr     x9, [x19, #HQ_DRAW]             // drawn, and no room left in the
        cbz     x9, 9f                          // x's list: hq_drawn takes the
        ADR_L   x9, hq_nc                       // whole head, no row is needed
        add     x9, x9, x20, lsl #6
        ldr     x9, [x9]
        cmp     x9, #HQ_CMAX
        b.hi    30f
9:      ldr     w9, [x21, #HX_NR]
        add     x10, x9, #(HQ_CR - 1)
        lsr     x10, x10, #5                    // HQ_CR = 32
        subs    x11, x0, x10
        b.hs    20f
        ldr     x24, [x19, #HQ_RL]
        ldr     x9, [x19, #HQ_NB]
        mul     x9, x9, x20
        add     x24, x24, x9, lsl #6
        add     x24, x24, x0, lsl #7            // the item's place in the list
        ldr     x9, [sp, #RW_J]
        ldr     x10, [x19, #HQ_RES]
        add     x9, x10, x9, lsl #4             // RS_SZ = 16
        ldr     w23, [x9, #RS_N]
        cbz     w23, 22f
3:      ldr     w9, [x24], #4
        ldr     x10, [x19, #HQ_H]
        add     x9, x9, x10
        add     x12, sp, #RW_L
        bl      hq_add
        subs    w23, w23, #1
        b.ne    3b
        b       22f
20:     lsl     x22, x11, #HQ_CGS               // its frequent rows: [x22, x23)
        add     x23, x22, #HQ_CG
        ldr     w9, [x21, #HX_NG]
        cmp     x23, x9
        csel    x23, x23, x9, lo
        ldr     x24, [x19, #HQ_GL]
        ldr     x9, [x19, #HQ_H]
        mul     x9, x9, x20
        add     x24, x24, x9, lsl #2
21:     ldr     w9, [x24, x22, lsl #2]
        add     x12, sp, #RW_L
        bl      hq_add
        add     x22, x22, #1
        cmp     x22, x23
        b.lo    21b
22:     add     x0, sp, #RW_L                   // their exact logits
        ldr     x22, [x0]
        str     w22, [sp, #RW_N]
        bl      hq_run
        ldr     x9, [x19, #HQ_USE]              // a draft: exp(logit - L) of
        cbz     x9, 30f                         // each to the sum
        cbz     x22, 30f
        EXP_CONSTS
        add     x9, sp, #(RW_L + RL_OUT)
        ldr     s6, [x21, #HX_L]
        movi    v7.4s, #0
23:     ldr     s0, [x9], #4
        fsub    s0, s0, s6
        EXP1    v0, v1, v2, v3, v4, v5
        fadd    s7, s0, s7
        subs    x22, x22, #1
        b.ne    23b
        str     s7, [sp, #RW_SUM]
30:     ldr     x9, [sp, #RW_J]
        ldr     x10, [x19, #HQ_RES]
        add     x9, x10, x9, lsl #4             // RS_SZ = 16
        stp     w25, w26, [x9]
        ldr     x10, [sp, #RW_SUM]              // (and RW_N)
        str     x10, [x9, #RS_SUM]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #RW_SZ
        ret

// HQ_ZIP p, q, r, s: a pair of one of the 4 steps that turn 16 rows of 16 bytes
// into 16 columns: rows i, i + 8 zipped into 2 i, 2 i + 1
        .macro  HQ_ZIP p, q, r, s
        zip1    v\r\().16b, v\p\().16b, v\q\().16b
        zip2    v\s\().16b, v\p\().16b, v\q\().16b
        .endm
        .macro  HQ_TURN
        .rept   2
        HQ_ZIP  0, 8, 16, 17
        HQ_ZIP  1, 9, 18, 19
        HQ_ZIP  2, 10, 20, 21
        HQ_ZIP  3, 11, 22, 23
        HQ_ZIP  4, 12, 24, 25
        HQ_ZIP  5, 13, 26, 27
        HQ_ZIP  6, 14, 28, 29
        HQ_ZIP  7, 15, 30, 31
        HQ_ZIP  16, 24, 0, 1
        HQ_ZIP  17, 25, 2, 3
        HQ_ZIP  18, 26, 4, 5
        HQ_ZIP  19, 27, 6, 7
        HQ_ZIP  20, 28, 8, 9
        HQ_ZIP  21, 29, 10, 11
        HQ_ZIP  22, 30, 12, 13
        HQ_ZIP  23, 31, 14, 15
        .endr
        .endm

// hq_score(const uint8 *const p[16] x0, const uint8 *lut x1, uint64 n x2) ->
// v24, v25: the scores (u16) of 16 rows whose codes, 16 n bytes row by row,
// are at p: 16 bytes of each at a time turned into the columns that pq_scan
// reads, then its sums. Leaf.
hq_score:
        stp     x29, x30, [sp, #-80]!
        mov     x30, x0
        mov     x0, x2
        movi    v24.8h, #0
        stp     q24, q24, [sp, #16]             // the 4 sums, while the turn
        stp     q24, q24, [sp, #48]             // takes every register
        ldp     x2, x3, [x30]
        ldp     x4, x5, [x30, #16]
        ldp     x6, x7, [x30, #32]
        ldp     x8, x9, [x30, #48]
        ldp     x10, x11, [x30, #64]
        ldp     x12, x13, [x30, #80]
        ldp     x14, x15, [x30, #96]
        ldp     x16, x17, [x30, #112]
1:      ldr     q0, [x2], #16
        ldr     q1, [x3], #16
        ldr     q2, [x4], #16
        ldr     q3, [x5], #16
        ldr     q4, [x6], #16
        ldr     q5, [x7], #16
        ldr     q6, [x8], #16
        ldr     q7, [x9], #16
        ldr     q8, [x10], #16
        ldr     q9, [x11], #16
        ldr     q10, [x12], #16
        ldr     q11, [x13], #16
        ldr     q12, [x14], #16
        ldr     q13, [x15], #16
        ldr     q14, [x16], #16
        ldr     q15, [x17], #16
        HQ_TURN
        ldp     q24, q25, [sp, #16]
        ldp     q26, q27, [sp, #48]
        movi    v31.16b, #0x0f
        ld1     {v16.16b-v19.16b}, [x1], #64
        HQ_SUM2 v0, v1, v16, v17, v18, v19
        ld1     {v16.16b-v19.16b}, [x1], #64
        HQ_SUM2 v2, v3, v16, v17, v18, v19
        ld1     {v16.16b-v19.16b}, [x1], #64
        HQ_SUM2 v4, v5, v16, v17, v18, v19
        ld1     {v16.16b-v19.16b}, [x1], #64
        HQ_SUM2 v6, v7, v16, v17, v18, v19
        ld1     {v16.16b-v19.16b}, [x1], #64
        HQ_SUM2 v8, v9, v16, v17, v18, v19
        ld1     {v16.16b-v19.16b}, [x1], #64
        HQ_SUM2 v10, v11, v16, v17, v18, v19
        ld1     {v16.16b-v19.16b}, [x1], #64
        HQ_SUM2 v12, v13, v16, v17, v18, v19
        ld1     {v16.16b-v19.16b}, [x1], #64
        HQ_SUM2 v14, v15, v16, v17, v18, v19
        stp     q24, q25, [sp, #16]
        stp     q26, q27, [sp, #48]
        subs    x0, x0, #1
        b.ne    1b
        add     v24.8h, v24.8h, v26.8h
        add     v25.8h, v25.8h, v27.8h
        ldp     x29, x30, [sp], #80
        ret

// uint64 hq_heads(uint64 m x0, uint64 use x1): the token of each of the m x in
// HQ_XF (1 <= m <= SPEC_BMAX; use 0: the trunk's, 1: a draft's) into HX_ROW,
// its logit into HX_BEST (HX_DR: a row to try too, or -1)
hq_heads:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, hq
        ADR_L   x21, hq_x
        mov     x20, x0
        stp     x0, x1, [x19, #HQ_M]
        ADR_L   x9, smp_on
        ldr     x9, [x9]
        ADR_L   x10, smp_span
        ldp     s0, s1, [x10]                   // (and smp_more)
        fadd    s0, s0, s1
        ADR_L   x10, hq_wide
        ldr     w10, [x10]
        cbz     w10, 1f
        mov     x9, #1
        fmov    s0, w10
1:      str     s0, [x19, #HQ_SPAN]
        cmp     x1, #0
        csel    x9, x9, xzr, eq
        str     x9, [x19, #HQ_DRAW]
        ADR_L   x9, hq_nx
        ldr     x10, [x9]
        add     x10, x10, x0
        str     x10, [x9]
        ADR_L   x0, hq_tables
        lsl     x1, x20, #1
        bl      tp_for
        ADR_L   x0, hq_scan
        ldr     x1, [x19, #HQ_NF]
        bl      tp_for
        ADR_L   x0, hq_bound
        mov     x1, x20
        bl      tp_for
        ADR_L   x9, hq_act                      // the x that need the others'
        mov     x10, #0                         // short scores
        mov     x11, #0
        mov     x12, x21
1:      ldr     w13, [x12, #HX_T0]
        str     x10, [x9, x11, lsl #3]
        cmp     x13, #0x10000
        cinc    x11, x11, lo
        add     x12, x12, #HX_SZ
        add     x10, x10, #1
        cmp     x10, x20
        b.lo    1b
        mov     x10, #-1
        str     x10, [x9, x11, lsl #3]
        ADR_L   x9, hq_nact
        str     x11, [x9]
        cbz     x11, 13f
        ADR_L   x0, hq_first
        ldr     x1, [x19, #HQ_NI]
        bl      tp_for
        mov     x22, #0                         // the lists, and the items: for
12:     ADR_L   x9, hq_act                      // each x its rows, then its
        ldr     x0, [x9, x22, lsl #3]           // frequent ones
        bl      hq_list
        add     x22, x22, #1
        ADR_L   x9, hq_nact
        ldr     x9, [x9]
        cmp     x22, x9
        b.lo    12b
13:
        ADR_L   x10, hq_cum
        mov     x11, #0
        mov     x12, x21
        mov     x13, x20
        ADR_L   x17, hq_nr
2:      str     x11, [x10], #8
        ldp     w9, w14, [x12, #HX_NR]
        ldr     x16, [x17]
        add     x16, x16, x9
        str     x16, [x17]
        add     x9, x9, #(HQ_CR - 1)
        add     x11, x11, x9, lsr #5
        add     x14, x14, #(HQ_CG - 1)
        add     x11, x11, x14, lsr #HQ_CGS
        str     wzr, [x12, #HX_SUM]
        add     x12, x12, #HX_SZ
        subs    x13, x13, #1
        b.ne    2b
        str     x11, [x10]
        cbz     x11, 7f
        mov     x22, x11
        ADR_L   x9, hq_nact                     // (no x has listed rows)
        ldr     x9, [x9]
        cbz     x9, 3f
        ADR_L   x0, hq_pick
        mov     x1, x22
        bl      tp_for
3:      ADR_L   x0, hq_rows
        mov     x1, x22
        bl      tp_for
        ADR_L   x10, hq_cum                     // the items' results, in turn
        ldr     x9, [x19, #HQ_RES]
        mov     x11, #0                         // x
        ldr     x12, [x10], #8                  // item
        mov     x17, #0                         // rows
4:      ldr     x13, [x10], #8
        add     x14, x21, x11, lsl #6
        ldp     s0, s2, [x14, #HX_BEST]
        fmov    w15, s2
        movi    v3.4s, #0
5:      cmp     x12, x13
        b.hs    6f
        ldr     s1, [x9]
        ldr     w16, [x9, #RS_ROW]
        ldr     s4, [x9, #RS_SUM]
        ldr     w0, [x9, #RS_N]
        add     x9, x9, #RS_SZ
        add     x12, x12, #1
        add     x17, x17, x0
        fadd    s3, s3, s4
        fcmp    s1, s0
        b.lt    5b                              // (-inf, -1 when there is none)
        b.gt    55f
        cmp     w16, w15
        b.hs    5b
55:     fmov    s0, s1
        mov     w15, w16
        b       5b
6:      str     s0, [x14, #HX_BEST]
        str     w15, [x14, #HX_ROW]
        str     s3, [x14, #HX_SUM]
        add     x11, x11, #1
        cmp     x11, x20
        b.lo    4b
        ADR_L   x9, hq_ng
        ldr     x10, [x9]
        add     x10, x10, x17
        str     x10, [x9]
7:      mov     x22, #0                         // an x without scores (not
8:      ldr     w9, [x21, #HX_ROW]              // finite): the whole head
        cmn     w9, #1
        b.ne    85f
        ldr     x9, [x19, #HQ_DRAW]             // (its token is drawn: that is
        cbz     x9, 84f                         // hq_drawn's to do, as for a
        ADR_L   x9, hq_nc                       // list without room)
        mov     x10, #(HQ_CMAX + 1)
        lsl     x11, x22, #6
        str     x10, [x9, x11]
        b       85f
84:     ldr     x1, [x19, #HQ_XF]
        ldr     x9, [x19, #HQ_DIM]
        mul     x9, x9, x22
        add     x1, x1, x9, lsl #2
        bl      mtp_full_head
        str     w0, [x21, #HX_ROW]
        str     wzr, [x21, #HX_SUM]
        ADR_L   x9, hq_nw
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
85:     add     x21, x21, #HX_SZ
        add     x22, x22, #1
        cmp     x22, x20
        b.lo    8b
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint32 hq_draft(void) -> x0: the draft for buf_x (mtp_pq_head's place);
// mtp_prob: its share of the softmax over the rows that got exact logits
hq_draft:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, hq
        ADR_L   x20, hq_x
        ADR_L   x9, g_ctx
        ldr     x0, [x19, #HQ_XF]
        ldr     x1, [x9, #CTX_BUF_X]
        ldr     x2, [x9, #CTX_DIM]
        lsl     x2, x2, #2
        bl      mtp_copy
        mov     x9, #-1
        str     x9, [x20, #HX_DR]
        mov     x0, #1
        mov     x1, #1
        bl      hq_heads
        ldp     s0, s1, [x20, #HX_L]            // L, the largest
        ldr     s16, [x20, #HX_SUM]
        fsub    s0, s1, s0
        EXP_CONSTS
        EXP1    v0, v1, v2, v3, v4, v5
        fcmp    s16, #0.0
        b.gt    1f                              // (none: unsure, no more drafts
        movi    v0.4s, #0                       // after it)
        fmov    s16, #1.0
1:      fmax    s16, s16, s0
        fdiv    s0, s0, s16
        ADR_L   x9, mtp_prob
        str     s0, [x9]
        ldr     w0, [x20, #HX_ROW]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void hq_trunk(uint64 n x0, uint64 m x1, const uint64 *dr x2): the trunk's
// next tokens after positions n - 1 .. n + m - 2 of the last q35_prefill (1 <=
// m <= SPEC_BMAX) into hn_tok (mtp_sure_heads' place); dr: the drafts of the
// first m - 1, their rows tried too (but not when the tokens are drawn: a seed
// has one text, whatever the drafts are)
hq_trunk:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, hq
        mov     x20, x0
        mov     x21, x1
        mov     x23, x2
        ADR_L   x24, hq_x
        mov     x22, #0                         // each row's final mixer
1:      add     x0, x20, x22
        bl      q4_pf_final
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_BUF_X]
        ldr     x2, [x9, #CTX_DIM]
        ldr     x0, [x19, #HQ_XF]
        mul     x10, x2, x22
        add     x0, x0, x10, lsl #2
        lsl     x2, x2, #2
        bl      mtp_copy
        add     x10, x24, x22, lsl #6
        ldr     x9, [x23, x22, lsl #3]
        ADR_L   x11, smp_on
        ldr     x11, [x11]
        cmp     x11, #0
        csinv   x9, x9, xzr, eq
        add     x22, x22, #1
        cmp     x22, x21
        csinv   x9, x9, xzr, lo                 // the last has none: -1
        str     x9, [x10, #HX_DR]
        b.lo    1b
        mov     x0, x21
        mov     x1, #0
        bl      hq_heads
        mov     x22, #0
1:      add     x0, x20, x22
        bl      scr_on
        ADR_L   x9, smp_on
        ldr     x9, [x9]
        cbz     x9, 12f
        mov     x0, x22
        add     x1, x20, x22
        bl      hq_drawn
        b       2f
12:     ldr     w0, [x24, #HX_ROW]              // does the largest logit's token
        tbnz    w0, #31, 2f                     // count less here?
        bl      scr_pen
        mov     x9, x0
        ldr     w0, [x24, #HX_ROW]
        cbz     x9, 2f
        mov     x0, x22
        add     x1, x20, x22
        ADR_L   x9, scr_b
        ldr     s0, [x9]
        bl      hq_again
2:      ADR_L   x9, hn_tok
        str     x0, [x9, x22, lsl #3]
        add     x24, x24, #HX_SZ
        add     x22, x22, #1
        cmp     x22, x21
        b.lo    1b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint32 hq_again(uint64 i x0, uint64 pos x1, float span s0) -> x0: the token at
// position pos after scr_on, from x i looked at once more, its list reaching
// span (above 0) below L. In the place of x 0, whose token is known by now
hq_again:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x1
        ADR_L   x9, hq_wide
        str     s0, [x9]
        ADR_L   x10, hq
        cbz     x0, 1f
        ldr     x2, [x10, #HQ_DIM]
        lsl     x2, x2, #2
        mul     x1, x0, x2
        ldr     x0, [x10, #HQ_XF]
        add     x1, x1, x0
        bl      mtp_copy
1:      ADR_L   x9, hq_x
        mov     x10, #-1
        str     x10, [x9, #HX_DR]
        mov     x0, #1
        mov     x1, #0
        bl      hq_heads
        mov     x0, #0
        mov     x1, x19
        bl      hq_drawn
        ADR_L   x9, hq_wide
        str     wzr, [x9]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint32 hq_drawn(uint64 i x0, uint64 pos x1) -> x0: the token at position pos
// from x i's list, or from the whole head's logits if the list has none or has
// no room for all. Where the logits that count may go on below the list
// (penalties, --keep-script): from a longer one, once
hq_drawn:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        ADR_L   x9, hq_nc
        add     x9, x9, x0, lsl #6
        ldr     x1, [x9]
        cmp     x1, #HQ_CMAX
        b.hi    1f
        ADR_L   x9, hq
        ldr     x9, [x9, #HQ_CL]
        add     x0, x9, x0, lsl #(HQ_CSH + 5)
        mov     x2, x20
        bl      pick_list
        tbnz    x0, #63, 1f
        ADR_L   x9, hq_wide
        ldr     w9, [x9]
        cbnz    w9, 2f
        ADR_L   x9, smp_val                     // the least that counts
        ldr     s0, [x9]
        ADR_L   x9, smp_span
        ldr     s1, [x9]
        fsub    s0, s0, s1
        ADR_L   x9, hq_x
        add     x9, x9, x19, lsl #6
        ldr     s1, [x9, #HX_LOW]               // the list's least
        fcmp    s0, s1
        b.ge    2f
        ldr     s1, [x9, #HX_L]                 // (and a little more: the
        fsub    s0, s1, s0                      // differences are rounded)
        mov     w9, #0x3a800000
        fmov    s1, w9
        fadd    s0, s0, s1
        mov     x0, x19
        mov     x1, x20
        bl      hq_again
        b       2f
1:      ADR_L   x9, hq
        ldr     x1, [x9, #HQ_XF]
        ldr     x9, [x9, #HQ_DIM]
        mul     x9, x9, x19
        add     x1, x1, x9, lsl #2
        bl      mtp_full_head
        ADR_L   x9, hq_nw
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_LOGITS]
        mov     x1, x20
        bl      pick_token
2:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .section .rodata
        .balign 4
hq_qmax:    .single 127.0, 63.0         // a table entry at most: two in a byte
                                        // (all codes), four (the short ones); a
                                        // row's sum (HQ_DMAX / 4) in 16 bits
        .bss
        .balign 64
hq:         .skip HQ_SZ
hq_map:     .skip 8                     // the file (0: none)
hq_nx:      .skip 8                     // --mtp-stats: x, rows scored by all
hq_nr:      .skip 8                     // their codes, rows with
hq_ng:      .skip 8                     // exact logits, x by the whole head
hq_nw:      .skip 8
hq_wide:    .skip 8                     // hq_again's call: its span (f32), else 0
        .balign 64
hq_x:       .skip HX_SZ * SPEC_BMAX
hq_nc:      .skip 64 * SPEC_BMAX        // u64 a line: the fours in each x's list
hq_cum:     .skip 8 * (SPEC_BMAX + 1)   // hq_rows' items before each x
hq_act:     .skip 8 * (SPEC_BMAX + 1)   // hq_first's x, then -1
hq_nact:    .skip 8
hq_thr:     .skip 4 * 16                // the factors
        .balign 64
hq_xq:      .skip HQ_DMAX * SPEC_BMAX   // the x as int8, their scales, sums
hq_xs:      .skip HQ_DMAX / 8 * SPEC_BMAX
hq_xsum:    .skip HQ_DMAX / 8 * SPEC_BMAX
hq_xo:      .skip HQ_DMAX * 3 / 2 * SPEC_BMAX   // the x in lf_order's order
hq_rlut:    .skip 4 * HQ_DMAX * SPEC_BMAX       // the tables, their f32 values
hq_slut:    .skip 16 * HQ_NMAX * SPEC_BMAX
hq_tmp:     .skip 16 * HQ_DMAX * 2 * SPEC_BMAX
