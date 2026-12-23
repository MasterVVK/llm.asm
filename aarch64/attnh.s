// ============================================================================
// attnh.s - Qwen4's attention over an f16 cache, in half precision
//
// Past QSA's budget (qsa.s) a token attends to the 512 blocks of 4 rows that
// its query picks and to its own last block, before that to all rows up to its
// own. The rows of one token lie apart and the tokens of a pass pick other
// ones, so attn_h_pass takes a group of up to AH_G tokens over the union of
// their blocks, by kv head and chunk of the union, and each token over its own
// blocks of it alone: a row of K or V comes from the memory once a group, and
// no token pays for the rows of another.
//
//  1. ah_q_item, a token: its queries (the attention's, the indexer's) as f16;
//  2. ah_key_item, 64 blocks: their scores for every token past the budget,
//     tiles of the indexer's 4 heads x 4 keys; qsa_pass takes the best of them
//     and lists the union;
//  3. ah_sc_item, kv head x 16 blocks of the union: tiles of 4 query heads x 4
//     rows, 16 sums of 8 lanes; a token's scores of 4 heads one row after the
//     other, whatever lies between its rows in the union;
//  4. ah_sm_item, 4 query heads of a token: the softmax of each, a head a lane,
//     in f32, then the weights as f16;
//  5. ah_vl_item, kv head x 64 outputs: AH_VW x 16 blocks of V rows staged on
//     the stack, per token 4 heads x 32 outputs in registers over its own
//     blocks. The f16 sums go into the f32 outputs every AH_FL blocks of its own.
//
// Every sum is over a token's own rows in their order, so an output does not
// depend on the group: the prompt's passes, decode (attn_h_dec) and the passes
// of --mtp-spec give the same bits. The f16 sums of products round it: against
// float64 over the same rows (q, K and V of a layer of Qwen4, 130 tokens) a
// token's largest error is 3.1e-3 of its largest output in the middle and
// 7.8e-3 at most, where attn_kv_dec's is some 3e-6; 3e-2 with values made up
// for it (a sum that one heavy row fills takes nothing from the light ones
// after it, up to the next flush). The indexer's scores are such sums too, so
// of a token's 512 blocks the last ones can be others (random keys, 8,188
// rows: 21 of 30,720 picks).
// ============================================================================
        .include "constants.s"

        .equ AH_FL,     32              // a token's blocks whose values are summed in f16
        .equ AH_VW,     2               // words of 16 blocks in a staged chunk of V
        .equ AH_KC,     64              // keys of an ah_key_item: a mask's bits
        .if     AH_KC != 64
        .error  "ah_key_item: 64 keys"
        .endif

        .text
        .global attn_h_pass, attn_h_dec, ah_on, ah_q16, ah_k16, ah_sc, ah_qs, ah_ss, qsa_scd

// uint64 attn_h_dec(uint64 layer x0, uint64 pos x1) -> x0 as attn_h_pass: the
// attention of decode's token at pos, q in buf_q, the output into buf_att_out
attn_h_dec:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x19, g_ctx
        ldr     x9, [x19, #CTX_BUF_BATT]
        str     x9, [sp, #24]
        ldr     x9, [x19, #CTX_BUF_ATT_OUT]
        str     x9, [x19, #CTX_BUF_BATT]
        ADR_L   x9, ap_qsrc
        ldr     x10, [x19, #CTX_BUF_Q]
        stp     x10, xzr, [x9]
        mov     x2, x1
        mov     x1, #1
        mov     x3, #0
        bl      attn_h_pass
        ADR_L   x9, ap_qsrc
        str     xzr, [x9]
        ldr     x9, [sp, #24]
        str     x9, [x19, #CTX_BUF_BATT]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 attn_h_pass(uint64 layer x0, uint64 n x1, uint64 pos0 x2, uint64 b0
// x3) -> x0 = 1, or 0 for a layer without an indexer (nothing done). With ah_on
// (qsa_init): the attention of tokens b0 .. b0 + n - 1 of a pass, the first at
// pos0, n <= AH_G: their K and V in the cache, their q at ap_qsrc (rows ap_qrow
// bytes apart), those of the indexer in the rows of qsa_q when one of them is
// past the budget (qsa_pf, qsa_dec), the outputs into the rows of buf_batt.
attn_h_pass:
        ADR_L   x9, qsa_pk
        ldr     x9, [x9, x0, lsl #3]
        cbz     x9, 8f
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        ADR_L   x19, g_ctx
        ADR_L   x20, aq_st
        mov     x21, x1
        mov     x22, x0
        str     x1, [x20, #AQ_M]
        str     x2, [x20, #AQ_POS]
        str     x3, [x20, #AQ_B0]
        str     x0, [x20, #AQ_LAYER]
        add     x9, x2, x1              // the last token's visible blocks, 0
        lsr     x9, x9, #2              // within the budget: no scores
        ADR_L   x10, qsa_keep
        ldr     x10, [x10]
        cmp     x9, x10
        csel    x23, x9, xzr, hi
        ADR_L   x10, ah_nv
        str     x23, [x10]
        cmp     x1, #1                  // the queries as f16
        b.ne    2f
        mov     x0, #0
        bl      ah_q_item
        b       3f
2:      ADR_L   x0, ah_q_item
        bl      tp_for
3:      cbz     x23, 1f
        add     x1, x23, #(AH_KC - 1)
        lsr     x1, x1, #6
        ADR_L   x0, ah_key_item
        bl      tp_for
1:      ADR_L   x23, qsa_scd            // the blocks they pick
        mov     x9, #1
        str     x9, [x23]
        mov     x0, x22
        mov     x1, x21
        ldr     x2, [x20, #AQ_POS]
        ldr     x3, [x20, #AQ_B0]
        bl      qsa_pass
        str     xzr, [x23]
        MPROF   36
        ldr     x9, [x20, #AQ_NB]
        add     x9, x9, #15
        lsr     x22, x9, #4
        str     x22, [x20, #AQ_NW]
        ADR_L   x0, ah_sc_item
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        mul     x1, x1, x22
        bl      tp_for
        ADR_L   x0, ah_sm_item
        ldr     x1, [x19, #CTX_N_HEADS]
        lsr     x1, x1, #2
        mul     x1, x1, x21
        bl      tp_for
        ADR_L   x0, ah_vl_item
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        lsl     x1, x1, #2              // (slices of 64 of a head's 256)
        bl      tp_for
        MPROF   37
        mov     x0, #1
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
8:      mov     x0, #0
        ret

// ah_narrow: x2 f32 at x1 as f16 at x0, x2 a multiple of 16. Touches x0-x2,
// v0-v3 only.
ah_narrow:
1:      ldp     q0, q1, [x1]
        ldp     q2, q3, [x1, #32]
        add     x1, x1, #64
        fcvtn   v0.4h, v0.4s
        fcvtn   v2.4h, v2.4s
        fcvtn2  v0.8h, v1.4s
        fcvtn2  v2.8h, v3.4s
        stp     q0, q2, [x0], #32
        subs    x2, x2, #16
        b.ne    1b
        ret

// ah_q_item(token k x0 of the group): its q and, past the budget, its query of
// the indexer as f16, at ah_q16 + k heads 512 and ah_k16 + k QSA_H QSA_D 2
ah_q_item:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        ADR_L   x9, aq_st
        ldr     x9, [x9, #AQ_B0]
        add     x9, x9, x0              // its row of the pass
        ADR_L   x10, ap_qsrc
        ldp     x1, x10, [x10]
        madd    x1, x9, x10, x1
        ADR_L   x10, g_ctx
        ldr     x2, [x10, #CTX_N_HEADS]
        lsl     x2, x2, #8
        lsl     x10, x2, #1
        ADR_L   x0, ah_q16
        ldr     x0, [x0]
        madd    x0, x19, x10, x0
        bl      ah_narrow
        ADR_L   x9, ah_nv
        ldr     x9, [x9]
        cbz     x9, 1f
        ADR_L   x9, aq_st
        ldr     x9, [x9, #AQ_B0]
        add     x9, x9, x19
        ADR_L   x1, qsa_q
        ldr     x1, [x1]
        add     x1, x1, x9, lsl #11
        ADR_L   x0, ah_k16
        ldr     x0, [x0]
        add     x0, x0, x19, lsl #10
        mov     x2, #(QSA_H * QSA_D)
        bl      ah_narrow
1:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// AH_TILE d: the 16 sums of a tile over d values, d / 8 products a lane: v16 +
// 4 r + h that of row r (x0, x9, x10, x11) with head h (x1, x12, x13, x14).
// Touches v0-v31.
        .macro  AH_MUL op, i, a, b, c, e
        \op     v16.8h, v\i\().8h, v\a\().8h
        \op     v17.8h, v\i\().8h, v\b\().8h
        \op     v18.8h, v\i\().8h, v\c\().8h
        \op     v19.8h, v\i\().8h, v\e\().8h
        .endm
        .macro  AH_ROWS op, r0, r1, r2, r3, a, b, c, e
        \op     v16.8h, v\r0\().8h, v\a\().8h
        \op     v17.8h, v\r0\().8h, v\b\().8h
        \op     v18.8h, v\r0\().8h, v\c\().8h
        \op     v19.8h, v\r0\().8h, v\e\().8h
        \op     v20.8h, v\r1\().8h, v\a\().8h
        \op     v21.8h, v\r1\().8h, v\b\().8h
        \op     v22.8h, v\r1\().8h, v\c\().8h
        \op     v23.8h, v\r1\().8h, v\e\().8h
        \op     v24.8h, v\r2\().8h, v\a\().8h
        \op     v25.8h, v\r2\().8h, v\b\().8h
        \op     v26.8h, v\r2\().8h, v\c\().8h
        \op     v27.8h, v\r2\().8h, v\e\().8h
        \op     v28.8h, v\r3\().8h, v\a\().8h
        \op     v29.8h, v\r3\().8h, v\b\().8h
        \op     v30.8h, v\r3\().8h, v\c\().8h
        \op     v31.8h, v\r3\().8h, v\e\().8h
        .endm
        .macro  AH_TILE d
        .set    ah_o, 0
        .rept   \d / 16
        ldp     q0, q1, [x0, #ah_o]
        ldp     q8, q9, [x1, #ah_o]
        ldp     q2, q3, [x9, #ah_o]
        ldp     q10, q11, [x12, #ah_o]
        ldp     q4, q5, [x10, #ah_o]
        ldp     q12, q13, [x13, #ah_o]
        ldp     q6, q7, [x11, #ah_o]
        ldp     q14, q15, [x14, #ah_o]
        .if     ah_o == 0
        AH_ROWS fmul, 0, 2, 4, 6, 8, 10, 12, 14
        .else
        AH_ROWS fmla, 0, 2, 4, 6, 8, 10, 12, 14
        .endif
        AH_ROWS fmla, 1, 3, 5, 7, 9, 11, 13, 15
        .set    ah_o, ah_o + 32
        .endr
        .endm
// AH_ROW4 a, b, c, e, t: v\a = the sums of the lanes of v\a, v\b, v\c, v\e in
// f32, two levels of the additions in f16; v\t touched
        .macro  AH_ROW4 a, b, c, e, t
        faddp   v\a\().8h, v\a\().8h, v\b\().8h
        faddp   v\c\().8h, v\c\().8h, v\e\().8h
        faddp   v\a\().8h, v\a\().8h, v\c\().8h
        fcvtl2  v\t\().4s, v\a\().8h
        fcvtl   v\a\().4s, v\a\().4h
        faddp   v\a\().4s, v\a\().4s, v\t\().4s
        .endm

// ah_key_item(chunk c x0): the scores s = (relu(d0) + relu(d1)) + (relu(d2) +
// relu(d3)) of blocks 64 c .. for every token of the group past the budget, d_h
// the dot of head h of its query with the block's key, into its row of qsa_sc.
// Up to 3 blocks past the last visible one of the group come along.
        .equ AHK_K,     48              // the chunk's keys as f16, above the frame
ah_key_item:
        sub     sp, sp, #(AH_KC * QSA_D * 2)
        stp     x29, x30, [sp, #-AHK_K]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        lsl     x19, x0, #6             // its first block
        ADR_L   x9, ah_nv
        ldr     x9, [x9]
        sub     x9, x9, x19
        mov     x10, #AH_KC
        cmp     x9, x10
        csel    x20, x9, x10, lo        // its blocks
        ADR_L   x9, aq_st
        ldr     x10, [x9, #AQ_LAYER]
        ldr     x22, [x9, #AQ_M]
        ADR_L   x9, qsa_pk
        ldr     x1, [x9, x10, lsl #3]
        add     x1, x1, x19, lsl #9
        add     x0, sp, #AHK_K
        lsl     x2, x20, #7
        bl      ah_narrow
        mov     x21, #0                 // token k
1:      ADR_L   x9, aq_st
        ldr     x9, [x9, #AQ_POS]
        add     x9, x9, x21
        add     x9, x9, #1
        lsr     x9, x9, #2              // its visible blocks
        ADR_L   x10, qsa_keep
        ldr     x10, [x10]
        cmp     x9, x10
        b.ls    3f                      // within the budget
        ADR_L   x1, ah_k16
        ldr     x1, [x1]
        add     x1, x1, x21, lsl #10
        add     x12, x1, #(QSA_D * 2)
        add     x13, x1, #(QSA_D * 4)
        add     x14, x1, #(QSA_D * 6)
        ADR_L   x3, qsa_sc
        ldr     x3, [x3]
        ADR_L   x9, qsa_scs
        ldr     x9, [x9]
        madd    x3, x21, x9, x3
        add     x3, x3, x19, lsl #2
        add     x0, sp, #AHK_K
        mov     x4, x20
2:      add     x9, x0, #(QSA_D * 2)
        add     x10, x0, #(QSA_D * 4)
        add     x11, x0, #(QSA_D * 6)
        AH_TILE QSA_D
        AH_ROW4 16, 17, 18, 19, 0
        AH_ROW4 20, 21, 22, 23, 1
        AH_ROW4 24, 25, 26, 27, 2
        AH_ROW4 28, 29, 30, 31, 3
        movi    v4.16b, #0
        fmax    v16.4s, v16.4s, v4.4s
        fmax    v20.4s, v20.4s, v4.4s
        fmax    v24.4s, v24.4s, v4.4s
        fmax    v28.4s, v28.4s, v4.4s
        faddp   v16.4s, v16.4s, v20.4s
        faddp   v24.4s, v24.4s, v28.4s
        faddp   v16.4s, v16.4s, v24.4s
        str     q16, [x3], #16
        add     x0, x0, #(QSA_D * 8)
        subs    x4, x4, #4
        b.hi    2b
3:      add     x21, x21, #1
        cmp     x21, x22
        b.lo    1b
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #AHK_K
        add     sp, sp, #(AH_KC * QSA_D * 2)
        ret

// ah_tiles(q x1, float *out x2, uint64 mask x3, const f16 *const *rows x4): the
// scores of 4 query heads (their f16 values at x1, 512 bytes a head) on the
// rows of every block of 4 bits of the mask that has one set, block i's first
// row at rows[i]: 4 rows of 4 heads each, one block after the other. Leaf,
// touches x0, x2, x3, x9-x15, v0-v31.
ah_tiles:
        add     x12, x1, #512
        add     x13, x1, #1024
        add     x14, x1, #1536
1:      rbit    x9, x3
        clz     x9, x9
        and     x9, x9, #~3             // the block's first bit
        mov     x10, #15
        lsl     x10, x10, x9
        bic     x3, x3, x10
        add     x0, x4, x9, lsl #1
        ldr     x0, [x0]
        add     x9, x0, #512
        add     x10, x0, #1024
        add     x11, x0, #1536
        AH_TILE 256
        AH_ROW4 16, 17, 18, 19, 0
        AH_ROW4 20, 21, 22, 23, 1
        AH_ROW4 24, 25, 26, 27, 2
        AH_ROW4 28, 29, 30, 31, 3
        ADR_L   x15, tp_scale
        ld1r    {v4.4s}, [x15]
        fmul    v16.4s, v16.4s, v4.4s
        fmul    v20.4s, v20.4s, v4.4s
        fmul    v24.4s, v24.4s, v4.4s
        fmul    v28.4s, v28.4s, v4.4s
        stp     q16, q20, [x2]
        stp     q24, q28, [x2, #32]
        add     x2, x2, #64
        cbnz    x3, 1b
        ret

// ah_sc_item(item x0): kv head g = item / words, the scores of its query heads
// on the 16 blocks of word w = item mod words of the union, token by token
        .equ AHS_P,     96              // where the word's blocks lie
        .equ AHS_SZ,    (AHS_P + 16 * 8)
ah_sc_item:
        stp     x29, x30, [sp, #-AHS_SZ]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        ADR_L   x28, aq_st
        ldr     x9, [x28, #AQ_NW]
        udiv    x20, x0, x9             // g
        msub    x21, x20, x9, x0        // w
        ldr     x9, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x20
        ADR_L   x10, tp_kv_base
        ldr     x10, [x10]
        add     x10, x10, x9, lsl #9
        ldr     x9, [x19, #CTX_BUF_K_CACHE]
        add     x10, x10, x9            // its K rows
        ldr     x11, [x28, #AQ_BL]
        add     x11, x11, x21, lsl #6
        ldr     x12, [x28, #AQ_NB]
        sub     x12, x12, x21, lsl #4
        mov     x13, #16
        cmp     x12, x13
        csel    x12, x12, x13, lo
        add     x13, sp, #AHS_P
1:      ldr     w14, [x11], #4          // the blocks' rows, on their way from
        add     x14, x10, x14, lsl #9   // here on
        str     x14, [x13], #8
        .set    ah_o, 0
        .rept   32
        prfm    pldl1keep, [x14, #ah_o]
        .set    ah_o, ah_o + 64
        .endr
        subs    x12, x12, #1
        b.ne    1b
        ADR_L   x9, tp_gqa
        ldr     w9, [x9]
        lsr     x22, x9, #2             // quads of query heads of g
        mul     x23, x20, x22           // the first
        mov     x24, #0                 // token
2:      ldp     x9, x10, [x28, #AQ_BM]
        ldr     x11, [x28, #AQ_WS]
        madd    x11, x24, x11, x21
        ldr     x25, [x9, x11, lsl #3]  // its rows of the word
        cbz     x25, 4f
        ldr     w26, [x10, x11, lsl #2] // and before it
        ADR_L   x9, ah_sc
        ldr     x9, [x9]
        ADR_L   x10, ah_ss
        ldr     x10, [x10]
        madd    x9, x24, x10, x9
        ADR_L   x10, ah_qs
        ldr     x27, [x10]
        madd    x9, x23, x27, x9
        add     x26, x9, x26, lsl #4    // its scores of the first quad
        ldr     x10, [x19, #CTX_N_HEADS]
        ADR_L   x9, ah_q16
        ldr     x9, [x9]
        mul     x10, x10, x24
        add     x9, x9, x10, lsl #9
        add     x1, x9, x23, lsl #11    // its q of it
        mov     x5, x22
3:      mov     x2, x26
        mov     x3, x25
        add     x4, sp, #AHS_P
        bl      ah_tiles
        add     x26, x26, x27
        add     x1, x1, #2048
        subs    x5, x5, #1
        b.ne    3b
4:      add     x24, x24, #1
        ldr     x9, [x28, #AQ_M]
        cmp     x24, x9
        b.lo    2b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #AHS_SZ
        ret

// ah_sm_item(item x0): token k = item / quads, quad j of the query heads: the
// softmax of each head's scores (n rows of 4 heads, the rows of its last block
// that are not its own get none), the weights as f16 from the same place on.
// Leaf.
ah_sm_item:
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_N_HEADS]
        lsr     x9, x9, #2
        udiv    x10, x0, x9             // k
        msub    x11, x10, x9, x0        // j
        ADR_L   x0, ah_sc
        ldr     x0, [x0]
        ADR_L   x9, ah_ss
        ldr     x9, [x9]
        madd    x0, x10, x9, x0
        ADR_L   x9, ah_qs
        ldr     x9, [x9]
        madd    x0, x11, x9, x0
        ADR_L   x9, aq_st
        add     x9, x9, #AQ_N
        ldr     x1, [x9, x10, lsl #3]   // n
        add     x9, x0, x1, lsl #4
        mvni    v0.4s, #0x80, lsl #16   // -FLT_MAX
1:      tst     x1, #3
        b.eq    2f
        str     q0, [x9], #16
        add     x1, x1, #1
        b       1b
2:      ldr     q16, [x0]               // the heads' largest scores
        mov     x9, x0
        mov     x10, x1
3:      ldp     q0, q1, [x9]
        ldp     q2, q3, [x9, #32]
        add     x9, x9, #64
        fmax    v0.4s, v0.4s, v1.4s
        fmax    v2.4s, v2.4s, v3.4s
        fmax    v16.4s, v16.4s, v0.4s
        subs    x10, x10, #4
        fmax    v16.4s, v16.4s, v2.4s
        b.ne    3b
        EXP_CONSTS
        movi    v17.16b, #0             // the sums of the even rows, the odd
        movi    v18.16b, #0
        mov     x9, x0
        mov     x10, x1
4:      ldp     q0, q6, [x9]
        fsub    v0.4s, v0.4s, v16.4s
        fsub    v6.4s, v6.4s, v16.4s
        EXP2    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11
        stp     q0, q6, [x9], #32
        fadd    v17.4s, v17.4s, v0.4s
        fadd    v18.4s, v18.4s, v6.4s
        subs    x10, x10, #2
        b.ne    4b
        fadd    v17.4s, v17.4s, v18.4s
        fmov    v18.4s, #1.0
        fdiv    v17.4s, v18.4s, v17.4s
        mov     x9, x0
5:      ldp     q0, q1, [x9]
        ldp     q2, q3, [x9, #32]
        add     x9, x9, #64
        fmul    v0.4s, v0.4s, v17.4s
        fmul    v1.4s, v1.4s, v17.4s
        fmul    v2.4s, v2.4s, v17.4s
        fmul    v3.4s, v3.4s, v17.4s
        fcvtn   v0.4h, v0.4s
        fcvtn   v2.4h, v2.4s
        fcvtn2  v0.8h, v1.4s
        fcvtn2  v2.8h, v3.4s
        stp     q0, q2, [x0], #32
        subs    x1, x1, #4
        b.ne    5b
        ret

// ah_vals(float *out x0, f16 *acc x1, const f16 *weights x2, const uint64
// *masks x3, uint64 words x4, const f16 *rows x5, uint64 count x6): 32 outputs
// of 4 query heads (1024 bytes apart), += the rows of the blocks whose 4 bits
// are set, row r of the staged chunk at x5 + 128 r (words of 64), times their
// weights (4 heads a row, one block after the other from x2 on). The sums run in
// f16 at acc, x6 blocks of the token before these; after every AH_FL of its
// blocks they go into the f32 outputs and start again. Leaf, touches x2-x15,
// v0-v31.
        .macro  AH_VROW o, w, l0, l1, l2, l3
        ldp     q2, q3, [x11, #\o]
        ldp     q4, q5, [x11, #(\o + 32)]
        fmla    v16.8h, v2.8h, v\w\().h[\l0]
        fmla    v17.8h, v3.8h, v\w\().h[\l0]
        fmla    v18.8h, v4.8h, v\w\().h[\l0]
        fmla    v19.8h, v5.8h, v\w\().h[\l0]
        fmla    v20.8h, v2.8h, v\w\().h[\l1]
        fmla    v21.8h, v3.8h, v\w\().h[\l1]
        fmla    v22.8h, v4.8h, v\w\().h[\l1]
        fmla    v23.8h, v5.8h, v\w\().h[\l1]
        fmla    v24.8h, v2.8h, v\w\().h[\l2]
        fmla    v25.8h, v3.8h, v\w\().h[\l2]
        fmla    v26.8h, v4.8h, v\w\().h[\l2]
        fmla    v27.8h, v5.8h, v\w\().h[\l2]
        fmla    v28.8h, v2.8h, v\w\().h[\l3]
        fmla    v29.8h, v3.8h, v\w\().h[\l3]
        fmla    v30.8h, v4.8h, v\w\().h[\l3]
        fmla    v31.8h, v5.8h, v\w\().h[\l3]
        .endm
        .macro  AH_OUT o, a, b, c, e    // a head's 32 outputs += its sums
        ldp     q8, q9, [x13]
        ldp     q10, q11, [x13, #32]
        ldp     q12, q13, [x13, #64]
        ldp     q14, q15, [x13, #96]
        fcvtl   v0.4s, v\a\().4h
        fcvtl2  v1.4s, v\a\().8h
        fcvtl   v2.4s, v\b\().4h
        fcvtl2  v3.4s, v\b\().8h
        fcvtl   v4.4s, v\c\().4h
        fcvtl2  v5.4s, v\c\().8h
        fcvtl   v6.4s, v\e\().4h
        fcvtl2  v7.4s, v\e\().8h
        fadd    v8.4s, v8.4s, v0.4s
        fadd    v9.4s, v9.4s, v1.4s
        fadd    v10.4s, v10.4s, v2.4s
        fadd    v11.4s, v11.4s, v3.4s
        fadd    v12.4s, v12.4s, v4.4s
        fadd    v13.4s, v13.4s, v5.4s
        fadd    v14.4s, v14.4s, v6.4s
        fadd    v15.4s, v15.4s, v7.4s
        stp     q8, q9, [x13]
        stp     q10, q11, [x13, #32]
        stp     q12, q13, [x13, #64]
        stp     q14, q15, [x13, #96]
        movi    v\a\().16b, #0
        movi    v\b\().16b, #0
        movi    v\c\().16b, #0
        movi    v\e\().16b, #0
        add     x13, x13, #1024
        .endm
        .macro  AH_FLUSH                // all four heads'
        mov     x13, x0
        AH_OUT  0, 16, 17, 18, 19
        AH_OUT  1, 20, 21, 22, 23
        AH_OUT  2, 24, 25, 26, 27
        AH_OUT  3, 28, 29, 30, 31
        .endm
        .macro  AH_ACC op
        \op     q16, q17, [x1]
        \op     q18, q19, [x1, #32]
        \op     q20, q21, [x1, #64]
        \op     q22, q23, [x1, #96]
        \op     q24, q25, [x1, #128]
        \op     q26, q27, [x1, #160]
        \op     q28, q29, [x1, #192]
        \op     q30, q31, [x1, #224]
        .endm
ah_vals:
        AH_ACC  ldp
1:      ldr     x9, [x3], #8
        cbz     x9, 4f
2:      rbit    x10, x9
        clz     x10, x10                // the block's first row
        and     x10, x10, #~3
        add     x11, x5, x10, lsl #7
        mov     x12, #15
        lsl     x12, x12, x10
        ldp     q0, q1, [x2], #32       // the weights of its rows
        bic     x9, x9, x12
        AH_VROW 0, 0, 0, 1, 2, 3
        AH_VROW 128, 0, 4, 5, 6, 7
        AH_VROW 256, 1, 0, 1, 2, 3
        AH_VROW 384, 1, 4, 5, 6, 7
        add     x6, x6, #1
        tst     x6, #(AH_FL - 1)
        b.eq    5f
3:      cbnz    x9, 2b
4:      add     x5, x5, #(64 * 128)     // the next word's
        subs    x4, x4, #1
        b.ne    1b
        AH_ACC  stp
        ret
5:      AH_FLUSH
        b       3b

// ah_last(float *out x0, const f16 *acc x1): the sums since the last flush into
// the outputs. Leaf.
ah_last:
        AH_ACC  ldp
        AH_FLUSH
        ret

// ah_vl_item(item x0): kv head g = item / 4, its query heads' outputs d0 .. d0
// + 63, d0 = (item mod 4) 64: per AH_VW x 16 blocks of the union their values
// staged in order (the rows 16 blocks ahead on their way), then per token, 4
// heads and 32 outputs ah_vals over its own ones
        .equ AHV_VB,    96              // the slice's values in g's row 0
        .equ AHV_W,     104             // the chunk's first word
        .equ AHV_NC,    112             // its words
        .equ AHV_OUT,   120             // the slice's outputs of g's first head
        .equ AHV_NQ,    128             // quads of query heads of g
        .equ AHV_Q0,    136             // the first
        .equ AHV_OS,    144             // bytes of a token's outputs
        .equ AHV_J,     152
        .equ AHV_SZ,    160
        .equ AHV_ROWS,  (AH_VW * 64 * 128)      // above the frame: the rows,
        .equ AHV_ACC,   (AH_G * 1024)           // the f16 sums [G][quads 2][2][16][8]
ah_vl_item:
        sub     sp, sp, #(AHV_ROWS + AHV_ACC)
        stp     x29, x30, [sp, #-AHV_SZ]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        ADR_L   x28, aq_st
        lsr     x20, x0, #2             // g
        and     x21, x0, #3             // the slice
        ldr     x9, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x20
        ADR_L   x10, tp_kv_base
        ldr     x10, [x10]
        add     x10, x10, x9, lsl #9
        ldr     x9, [x19, #CTX_BUF_V_CACHE]
        add     x10, x10, x9
        add     x10, x10, x21, lsl #7
        str     x10, [sp, #AHV_VB]
        ADR_L   x9, tp_gqa
        ldr     w9, [x9]
        lsr     x10, x9, #2
        mul     x11, x10, x20
        stp     x10, x11, [sp, #AHV_NQ]
        ldr     x12, [x19, #CTX_Q_DIM]
        lsl     x12, x12, #2
        str     x12, [sp, #AHV_OS]
        ldr     x13, [x28, #AQ_B0]
        ldr     x14, [x19, #CTX_BUF_BATT]
        madd    x14, x13, x12, x14      // the first token's row
        add     x14, x14, x11, lsl #12
        add     x14, x14, x21, lsl #8
        str     x14, [sp, #AHV_OUT]
        ldr     x22, [x28, #AQ_M]       // the outputs from zero
        movi    v0.16b, #0
        mov     x13, x22
1:      mov     x15, x14
        mov     x16, x9
2:      .set    ah_o, 0
        .rept   8
        stp     q0, q0, [x15, #ah_o]
        .set    ah_o, ah_o + 32
        .endr
        add     x15, x15, #1024
        subs    x16, x16, #1
        b.ne    2b
        add     x14, x14, x12
        subs    x13, x13, #1
        b.ne    1b
        add     x9, sp, #((AHV_SZ + AHV_ROWS) & ~4095)    // and the sums
        add     x9, x9, #((AHV_SZ + AHV_ROWS) & 4095)
        lsl     x13, x22, #10
3:      stp     q0, q0, [x9]
        stp     q0, q0, [x9, #32]
        add     x9, x9, #64
        subs    x13, x13, #64
        b.ne    3b
        mov     x23, #0                 // the chunk's first word
4:      str     x23, [sp, #AHV_W]
        lsl     x9, x23, #4             // its blocks
        ldr     x15, [x28, #AQ_NB]
        add     x10, x9, #(AH_VW * 16)
        cmp     x10, x15
        csel    x10, x10, x15, lo
        sub     x11, x10, x9
        add     x11, x11, #15
        lsr     x11, x11, #4
        str     x11, [sp, #AHV_NC]
        ldr     x12, [x28, #AQ_BL]
        ldr     x13, [sp, #AHV_VB]
        add     x14, sp, #AHV_SZ
5:      add     x16, x9, #16            // the block 16 blocks ahead
        cmp     x16, x15
        b.hs    6f
        ldr     w17, [x12, x16, lsl #2]
        add     x17, x13, x17, lsl #9
        prfm    pldl1keep, [x17]
        prfm    pldl1keep, [x17, #64]
        prfm    pldl1keep, [x17, #512]
        prfm    pldl1keep, [x17, #576]
        prfm    pldl1keep, [x17, #1024]
        prfm    pldl1keep, [x17, #1088]
        prfm    pldl1keep, [x17, #1536]
        prfm    pldl1keep, [x17, #1600]
6:      ldr     w17, [x12, x9, lsl #2]  // the block's rows
        add     x17, x13, x17, lsl #9
        mov     x16, #4
7:      ldp     q0, q1, [x17]
        ldp     q2, q3, [x17, #32]
        ldp     q4, q5, [x17, #64]
        ldp     q6, q7, [x17, #96]
        add     x17, x17, #512
        stp     q0, q1, [x14]
        stp     q2, q3, [x14, #32]
        stp     q4, q5, [x14, #64]
        stp     q6, q7, [x14, #96]
        add     x14, x14, #128
        subs    x16, x16, #1
        b.ne    7b
        add     x9, x9, #1
        cmp     x9, x10
        b.lo    5b
        mov     x24, #0                 // token k
8:      ldp     x9, x10, [x28, #AQ_BM]
        ldr     x11, [x28, #AQ_WS]
        madd    x11, x24, x11, x23
        add     x25, x9, x11, lsl #3    // its bits of the chunk
        ldr     w26, [x10, x11, lsl #2] // its rows before it
        ldr     x12, [sp, #AHV_NC]
        mov     x13, #0
        mov     x14, x25
81:     ldr     x15, [x14], #8
        orr     x13, x13, x15
        subs    x12, x12, #1
        b.ne    81b
        cbz     x13, 11f                // none
        ADR_L   x9, ah_sc
        ldr     x9, [x9]
        ADR_L   x10, ah_ss
        ldr     x10, [x10]
        madd    x9, x24, x10, x9
        ADR_L   x10, ah_qs
        ldr     x10, [x10]
        ldp     x21, x11, [sp, #AHV_NQ] // quads left, the first
        madd    x9, x11, x10, x9
        add     x27, x9, x26, lsl #3    // its weights there of quad j
        ldr     x9, [sp, #AHV_OS]
        ldr     x20, [sp, #AHV_OUT]
        madd    x20, x24, x9, x20       // its outputs
        add     x22, sp, #((AHV_SZ + AHV_ROWS) & ~4095)
        add     x22, x22, #((AHV_SZ + AHV_ROWS) & 4095)
        add     x22, x22, x24, lsl #10  // its sums
9:      mov     x0, x20
        mov     x1, x22
        mov     x2, x27
        mov     x3, x25
        ldr     x4, [sp, #AHV_NC]
        add     x5, sp, #AHV_SZ
        lsr     x6, x26, #2
        bl      ah_vals
        add     x0, x20, #128
        add     x1, x22, #256
        mov     x2, x27
        mov     x3, x25
        ldr     x4, [sp, #AHV_NC]
        add     x5, sp, #(AHV_SZ + 64)
        lsr     x6, x26, #2
        bl      ah_vals
        ADR_L   x9, ah_qs
        ldr     x9, [x9]
        add     x27, x27, x9
        add     x20, x20, #4096
        add     x22, x22, #512
        subs    x21, x21, #1
        b.ne    9b
11:     add     x24, x24, #1
        ldr     x9, [x28, #AQ_M]
        cmp     x24, x9
        b.lo    8b
        ldp     x23, x9, [sp, #AHV_W]
        add     x23, x23, x9
        ldr     x9, [x28, #AQ_NW]
        cmp     x23, x9
        b.lo    4b
        mov     x24, #0                 // what is left in the sums
12:     ldr     x9, [sp, #AHV_OS]
        ldr     x20, [sp, #AHV_OUT]
        madd    x20, x24, x9, x20
        add     x22, sp, #((AHV_SZ + AHV_ROWS) & ~4095)
        add     x22, x22, #((AHV_SZ + AHV_ROWS) & 4095)
        add     x22, x22, x24, lsl #10
        ldr     x21, [sp, #AHV_NQ]
13:     mov     x0, x20
        mov     x1, x22
        bl      ah_last
        add     x0, x20, #128
        add     x1, x22, #256
        bl      ah_last
        add     x20, x20, #4096
        add     x22, x22, #512
        subs    x21, x21, #1
        b.ne    13b
        add     x24, x24, #1
        ldr     x9, [x28, #AQ_M]
        cmp     x24, x9
        b.lo    12b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #AHV_SZ
        add     sp, sp, #(AHV_ROWS + AHV_ACC)
        ret

        .bss
        .p2align 3
ah_on:    .skip 8               // 1: this file has the attention (qsa_init)
ah_q16:   .skip 8               // [AH_G][heads][256] a group's q as f16
ah_k16:   .skip 8               // [AH_G][QSA_H][QSA_D] its queries of the indexer
ah_sc:    .skip 8               // [AH_G][quads][rows][4] scores, then weights
ah_qs:    .skip 8               // bytes of a quad's
ah_ss:    .skip 8               // of a token's
ah_nv:    .skip 8               // the visible blocks of its last token
qsa_scd:  .skip 8               // 1: qsa_pick_item finds the scores in qsa_sc
