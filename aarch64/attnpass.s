// ============================================================================
// attnpass.s - Qwen4's attention for up to QSA_G tokens of a pass at once
//
// The tokens of a pass of --mtp-spec, a token and its drafts, attend to nearly
// the same rows of the K/V cache: all rows up to their own, or past the budget
// of QSA (qsa.s) the blocks of 4 rows that their queries pick. A prompt's
// tokens past the budget, taken here in groups as well, have fewer blocks in
// common. attn_kv_pass walks the union of their rows
// once for all of them, by kv head as attn_kv_dec (transformer.s) does for
// one token, so a row comes from the memory once a pass:
//
//  1. aq_sc_item, kv head g x 16 blocks of the union: the scores of g's query
//     heads of every token that owns a block, tiles of 4 heads x 4 rows by
//     ap_scores4. A token's scores go one after the other into its score rows,
//     in the order of its own rows, whatever lies between them in the union;
//  2. aq_sm_item, a query head of a token: the softmax of its scores;
//  3. aq_vl_item, kv head g x slice of AQ_VS outputs: 16 blocks of V rows
//     staged as f32 on the stack, then per token its outputs over the rows of
//     them that it owns (ap_values4, or ap_values4m with a bit per row).
//
// A token's scores, the lanes of its softmax and the chain of multiply-adds of
// each of its outputs are those of attn_kv_dec for that token alone: the bits
// of decode.
// ============================================================================
        .include "constants.s"

        .equ AQ_VS,     64              // outputs of a values item (ap_values4's AK_VS)
        .equ AQ_VSH,    6               // its log2
        .equ AQ_BW,     16              // blocks of an item: a mask word, 4 bits a block

        .text
        .global attn_kv_pass, aq_st

// uint64 attn_kv_pass(uint64 layer x0, uint64 n x1, uint64 pos0 x2, uint64
// past x3, uint64 b0 x4) -> x0 = 1, or 0 when it does not take them (nothing
// done): more than QSA_G tokens, heads of other sizes, query heads of a kv
// head no multiple of 4, a last block that ends past the cache. The attention
// of tokens b0 .. b0 + n - 1 of the pass, the first at pos0, their K and V in
// the cache, their q at ap_qsrc (rows ap_qrow bytes apart), the outputs into
// the rows of buf_batt; past: a token is past QSA's budget (qsa_pf made the
// queries)
        .equ KP_SZ,     64
attn_kv_pass:
        ADR_L   x9, g_ctx
        cmp     x1, #QSA_G
        b.hi    8f
        ldr     x10, [x9, #CTX_HEAD_DIM]
        mov     x11, #256
        cmp     x10, #128
        ccmp    x10, x11, #4, ne
        b.ne    8f
        ADR_L   x11, tp_gqa
        ldr     w11, [x11]
        tst     x11, #3
        b.ne    8f
        add     x11, x2, x1             // the end of the last token's block
        add     x11, x11, #(QSA_B - 1)
        and     x11, x11, #~(QSA_B - 1)
        ldr     x12, [x9, #CTX_MAX_SEQ]
        cmp     x11, x12
        b.hi    8f
        stp     x29, x30, [sp, #-KP_SZ]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x9
        ADR_L   x20, aq_st
        mov     x21, x1
        mov     x23, x3
        str     x1, [x20, #AQ_M]
        str     x2, [x20, #AQ_POS]
        str     x4, [x20, #AQ_B0]
        str     xzr, [x20, #AQ_BL]      // the cache in order: whole blocks up
        lsr     x11, x11, #2            // to the last token's
        str     x11, [x20, #AQ_NB]
        lsl     x12, x12, #2
        str     x12, [x20, #AQ_RS]      // bytes of a head's scores
        ldr     x13, [x19, #CTX_N_HEADS]
        mul     x12, x12, x13
        str     x12, [x20, #AQ_SS]      // of a token's
        add     x14, x20, #AQ_N         // rows of each token: up to its own
        add     x15, x2, #1
1:      str     x15, [x14], #8
        add     x15, x15, #1
        subs    x1, x1, #1
        b.ne    1b
        cbz     x23, 2f
        mov     x1, x21                 // past the budget: those of the blocks
        ldr     x2, [x20, #AQ_POS]      // the tokens' queries pick
        ldr     x3, [x20, #AQ_B0]
        bl      qsa_pass
        MPROF   36
2:      ldr     x9, [x20, #AQ_NB]
        add     x9, x9, #(AQ_BW - 1)
        lsr     x22, x9, #4
        str     x22, [x20, #AQ_NW]
        ADR_L   x0, aq_sc_item
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        mul     x1, x1, x22
        bl      tp_for
        ADR_L   x0, aq_sm_item
        ldr     x1, [x19, #CTX_N_HEADS]
        mul     x1, x1, x21
        bl      tp_for
        ADR_L   x0, aq_vl_item
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        ldr     x2, [x19, #CTX_HEAD_DIM]
        lsr     x2, x2, #AQ_VSH
        mul     x1, x1, x2
        bl      tp_for
        cbz     x23, 3f
        MPROF   37
3:      mov     x0, #1
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #KP_SZ
        ret
8:      mov     x0, #0
        ret

// aq_word: token x0's rows among the 64 of word x1 of the union -> x0 = a bit
// per row, x1 = how many of its rows come before them. Leaf, x9-x12.
aq_word:
        ADR_L   x9, aq_st
        ldr     x10, [x9, #AQ_BL]
        cbz     x10, 1f
        ldp     x10, x11, [x9, #AQ_BM]  // QSA: its masks (qsa_pass)
        ldr     x12, [x9, #AQ_WS]
        madd    x12, x0, x12, x1
        ldr     x0, [x10, x12, lsl #3]
        ldr     w1, [x11, x12, lsl #2]
        ret
1:      add     x9, x9, #AQ_N           // the cache in order: its rows are the
        ldr     x10, [x9, x0, lsl #3]   // first ones
        lsl     x1, x1, #6
        mov     x0, #0
        subs    x11, x10, x1
        b.ls    2f
        mov     x0, #-1
        cmp     x11, #64
        b.hs    2f
        lsl     x0, x0, x11
        mvn     x0, x0
2:      ret

// aq_sm_item(item x0 = token x heads + head): the softmax of its scores
aq_sm_item:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_N_HEADS]
        udiv    x11, x0, x10
        msub    x12, x11, x10, x0
        ldr     x0, [x9, #CTX_BUF_BSCR]
        ADR_L   x9, aq_st
        ldr     x10, [x9, #AQ_SS]
        madd    x0, x11, x10, x0
        ldr     x10, [x9, #AQ_RS]
        madd    x0, x12, x10, x0
        add     x9, x9, #AQ_N
        ldr     x1, [x9, x11, lsl #3]
        b       softmax

// aq_sc_item(item x0): kv head g = item / words, the scores of its query
// heads on the blocks of word w = item mod words. Every block's 4 rows (f16
// ones widened onto the stack first) for each token that owns one of them
        .equ AQS_KB,    96              // K rows of the kv head in the cache
        .equ AQS_BL,    104             // the union's blocks (0: in order)
        .equ AQS_RS,    112             // bytes of a head's scores
        .equ AQS_HB,    120             // bytes of a head's q (f32)
        .equ AQS_NQ,    128             // quads of query heads of the kv head
        .equ AQS_SC4,   136             // ap_scores4(_256)
        .equ AQS_SH,    144             // log2 of the bytes of a cache row
        .equ AQS_K16,   152             // 1: f16 cache
        .equ AQS_Q,     160             // q of the kv head's first head, token 0
        .equ AQS_QS,    168             //   bytes from token to token
        .equ AQS_M,     176
        .equ AQS_T,     192             // per token: the bits of the blocks to come,
        .equ AQS_SZ,    (AQS_T + 16 * QSA_G)    // where its next scores go
        .equ AQS_STG,   4096            // above the frame: 4 rows widened (heads of 256)
aq_sc_item:
        sub     sp, sp, #AQS_STG
        stp     x29, x30, [sp, #-AQS_SZ]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        ADR_L   x28, aq_st
        ldr     x12, [x28, #AQ_NW]
        udiv    x20, x0, x12            // g
        msub    x21, x20, x12, x0       // w
        ldr     x9, [x28, #AQ_BL]
        str     x9, [sp, #AQS_BL]
        ldr     x9, [x28, #AQ_RS]
        str     x9, [sp, #AQS_RS]
        ldr     x9, [x28, #AQ_M]
        str     x9, [sp, #AQS_M]
        ldr     x14, [x19, #CTX_HEAD_DIM]
        lsl     x9, x14, #2
        str     x9, [sp, #AQS_HB]
        cmp     x14, #256
        ADR_L   x10, ap_scores4
        ADR_L   x9, ap_scores4_256
        csel    x9, x9, x10, eq
        str     x9, [sp, #AQS_SC4]
        ADR_L   x9, g_kv16
        ldr     x10, [x9]
        str     x10, [sp, #AQS_K16]
        clz     x11, x14                // log2 of a cache row's bytes: 10 for
        mov     x9, #65                 // f32 heads of 256, 9 for 128, one
        sub     x11, x9, x11            // less in f16
        sub     x11, x11, x10
        str     x11, [sp, #AQS_SH]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        mul     x6, x20, x3
        lsl     x6, x6, x11
        ADR_L   x9, tp_kv_base
        ldr     x7, [x9]
        add     x6, x6, x7
        ldr     x7, [x19, #CTX_BUF_K_CACHE]
        add     x6, x7, x6
        str     x6, [sp, #AQS_KB]
        ADR_L   x9, tp_gqa
        ldr     w9, [x9]
        lsr     x10, x9, #2
        str     x10, [sp, #AQS_NQ]
        mul     x24, x20, x9            // h0 = g gqa
        ADR_L   x9, ap_qsrc
        ldp     x10, x11, [x9]
        ldr     x9, [sp, #AQS_HB]
        madd    x10, x24, x9, x10
        ldr     x9, [x28, #AQ_B0]
        madd    x10, x9, x11, x10
        stp     x10, x11, [sp, #AQS_Q]
        ldr     x25, [x19, #CTX_BUF_BSCR]
        ldr     x9, [sp, #AQS_RS]
        madd    x25, x24, x9, x25       // h0's scores, token 0
        ldr     x26, [x28, #AQ_SS]
        add     x23, sp, #AQS_T         // each token's bits and place
        mov     x22, #0
1:      mov     x0, x22
        mov     x1, x21
        bl      aq_word
        add     x1, x25, x1, lsl #2
        stp     x0, x1, [x23], #16
        add     x25, x25, x26
        add     x22, x22, #1
        ldr     x9, [sp, #AQS_M]
        cmp     x22, x9
        b.lo    1b
        lsl     x21, x21, #4            // block j of the union
        add     x22, x21, #AQ_BW
        ldr     x9, [x28, #AQ_NB]
        cmp     x22, x9
        csel    x22, x22, x9, lo
2:      ldr     x10, [sp, #AQS_BL]
        lsl     x11, x21, #2            // its first row in the cache
        add     x14, x11, #4            // and the next block's
        add     x9, x21, #1
        cbz     x10, 3f
        ldr     w11, [x10, x21, lsl #2]
        cmp     x9, x22
        b.hs    3f
        ldr     w14, [x10, x9, lsl #2]
3:      ldr     x12, [sp, #AQS_SH]
        ldr     x13, [sp, #AQS_KB]
        lsl     x11, x11, x12
        add     x0, x13, x11
        cmp     x9, x22                 // the next block's rows into L2 (QSA's
        b.hs    5f                      // blocks are apart: no stream for the
        lsl     x14, x14, x12           // hardware's prefetch)
        add     x14, x13, x14
        mov     x15, #4
        lsl     x15, x15, x12
        add     x15, x14, x15
4:      prfm    pldl2keep, [x14]
        add     x14, x14, #64
        cmp     x14, x15
        b.lo    4b
5:      ldr     x9, [sp, #AQS_K16]
        cbz     x9, 6f
        ldr     x1, [sp, #AQS_HB]       // f16: widened above the frame
        lsl     x1, x1, #1
        add     x2, sp, #AQS_SZ
        bl      kv_f16_f32
        add     x0, sp, #AQS_SZ
6:      mov     x26, x0
        mov     x20, #0                 // token
7:      add     x9, sp, #AQS_T
        add     x9, x9, x20, lsl #4
        ldp     x10, x24, [x9]
        and     x11, x10, #15
        lsr     x10, x10, #4
        str     x10, [x9]
        cbz     x11, 9f                 // none of the 4 rows is its own
        add     x10, x24, #16           // (some are not: the last block of its
        str     x10, [x9, #8]           // rows, nothing comes after them)
        ldp     x23, x9, [sp, #AQS_Q]
        madd    x23, x20, x9, x23
        ldr     x27, [sp, #AQS_NQ]
8:      ldr     x9, [sp, #AQS_RS]       // 4 heads: ap_scores4's second token is
        add     x25, x24, x9            // the second pair of them
        lsl     x4, x9, #1
        ldr     x3, [sp, #AQS_HB]
        lsl     x3, x3, #1
        mov     x0, #0
        mov     x1, #4
        ldr     x9, [sp, #AQS_SC4]
        blr     x9                      // (clobbers x9-x12)
        ldr     x9, [sp, #AQS_RS]
        add     x24, x24, x9, lsl #2
        ldr     x9, [sp, #AQS_HB]
        add     x23, x23, x9, lsl #2
        subs    x27, x27, #1
        b.ne    8b
9:      add     x20, x20, #1
        ldr     x9, [sp, #AQS_M]
        cmp     x20, x9
        b.lo    7b
        add     x21, x21, #1
        cmp     x21, x22
        b.lo    2b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #AQS_SZ
        add     sp, sp, #AQS_STG
        ret

// aq_vl_item(item x0): kv head g = item / (head_dim / AQ_VS), the outputs
// d0 .. d0 + AQ_VS - 1 of its query heads, d0 = (item mod that) AQ_VS: per
// word of the union the AQ_VS values of its rows staged as f32 (the rows 16
// blocks ahead prefetched meanwhile), then for every token, quad of heads and
// 16 outputs on from their sums
        .equ AQV_VB,    96              // the slice's values in the kv head's row 0
        .equ AQV_BL,    104             // the union's blocks (0: in order)
        .equ AQV_NB,    112
        .equ AQV_SH,    120             // log2 of the bytes of a cache row
        .equ AQV_K16,   128             // 1: f16 cache
        .equ AQV_RS,    136             // bytes of a head's weights
        .equ AQV_HB,    144             // bytes of a head's outputs
        .equ AQV_NQ,    152             // quads of query heads of the kv head
        .equ AQV_M,     160
        .equ AQV_W,     168             // the token's bits of the word
        .equ AQV_FN,    176             // the kernel for them, 1: its first rows
        .equ AQV_S,     192             // its weights from there on, its outputs
        .equ AQV_S0,    208             // the same of token 0, from its first row
        .equ AQV_SS,    224             //   bytes from token to token of each
        .equ AQV_KN,    240             // ap_values4 and ap_values4m of the head size
        .equ AQV_SZ,    256
        .equ AQV_STG,   (AQ_BW * 4 * AQ_VS * 4) // above the frame: the rows as f32
aq_vl_item:
        sub     sp, sp, #AQV_STG
        stp     x29, x30, [sp, #-AQV_SZ]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        ADR_L   x28, aq_st
        ldr     x14, [x19, #CTX_HEAD_DIM]
        lsr     x12, x14, #AQ_VSH       // slices of a kv head
        udiv    x20, x0, x12            // g
        msub    x21, x20, x12, x0
        lsl     x21, x21, #AQ_VSH       // d0
        ldr     x9, [x28, #AQ_BL]
        str     x9, [sp, #AQV_BL]
        ldr     x9, [x28, #AQ_NB]
        str     x9, [sp, #AQV_NB]
        ldr     x9, [x28, #AQ_M]
        str     x9, [sp, #AQV_M]
        ldr     x9, [x28, #AQ_RS]
        str     x9, [sp, #AQV_RS]
        lsl     x9, x14, #2
        str     x9, [sp, #AQV_HB]
        ADR_L   x12, ap_vl4k
        cmp     x14, #256
        cset    x9, eq
        add     x12, x12, x9, lsl #4
        ldp     x9, x10, [x12]
        stp     x9, x10, [sp, #AQV_KN]
        ADR_L   x9, g_kv16
        ldr     x10, [x9]
        str     x10, [sp, #AQV_K16]
        clz     x11, x14
        mov     x9, #65
        sub     x11, x9, x11
        sub     x11, x11, x10
        str     x11, [sp, #AQV_SH]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        mul     x6, x20, x3
        lsl     x6, x6, x11
        ADR_L   x9, tp_kv_base
        ldr     x7, [x9]
        add     x6, x6, x7
        ldr     x7, [x19, #CTX_BUF_V_CACHE]
        add     x6, x7, x6
        mov     x9, #2
        sub     x9, x9, x10             // log2 of a value's bytes
        lsl     x9, x21, x9
        add     x6, x6, x9
        str     x6, [sp, #AQV_VB]
        ADR_L   x9, tp_gqa
        ldr     w9, [x9]
        lsr     x10, x9, #2
        str     x10, [sp, #AQV_NQ]
        mul     x10, x20, x9            // h0 = g gqa
        ldr     x9, [sp, #AQV_RS]
        ldr     x12, [x19, #CTX_BUF_BSCR]
        madd    x12, x10, x9, x12       // h0's weights, token 0
        ldr     x9, [sp, #AQV_HB]
        ldr     x13, [x19, #CTX_BUF_BATT]
        madd    x13, x10, x9, x13
        add     x13, x13, x21, lsl #2   // its outputs in the slice
        stp     x12, x13, [sp, #AQV_S0]
        ldr     x12, [x28, #AQ_SS]
        ldr     x13, [x19, #CTX_Q_DIM]
        lsl     x13, x13, #2
        stp     x12, x13, [sp, #AQV_SS]
        ldp     x9, x10, [sp, #AQV_S0]
        ldr     x11, [x28, #AQ_B0]
        madd    x10, x11, x13, x10
        str     x10, [sp, #(AQV_S0 + 8)]
        mov     x22, #0                 // word w
1:      lsl     x9, x22, #4             // its blocks
        ldr     x15, [sp, #AQV_NB]
        add     x3, x9, #AQ_BW
        cmp     x3, x15
        csel    x3, x3, x15, lo
        ldr     x10, [sp, #AQV_BL]
        ldr     x11, [sp, #AQV_SH]
        ldr     x12, [sp, #AQV_VB]
        ldr     x13, [sp, #AQV_K16]
        mov     x4, #1
        lsl     x4, x4, x11             // bytes of a cache row
        add     x2, sp, #AQV_SZ
2:      add     x14, x9, #AQ_BW         // the block 16 blocks ahead into L1
        cmp     x14, x15
        b.hs    23f
        lsl     x0, x14, #2
        cbz     x10, 21f
        ldr     w0, [x10, x14, lsl #2]
21:     lsl     x0, x0, x11
        add     x0, x12, x0
        mov     x5, #4
22:     .set    aq_o, 0
        .rept   AQ_VS / 32              // f16: the slice's lines of a row
        prfm    pldl1keep, [x0, #aq_o]
        .set    aq_o, aq_o + 64
        .endr
        add     x6, x0, x4
        cbnz    x13, 222f
        .rept   AQ_VS / 32              // f32: twice as many
        prfm    pldl1keep, [x0, #aq_o]
        .set    aq_o, aq_o + 64
        .endr
222:    mov     x0, x6
        subs    x5, x5, #1
        b.ne    22b
23:     lsl     x0, x9, #2              // the block's rows
        cbz     x10, 24f
        ldr     w0, [x10, x9, lsl #2]
24:     lsl     x0, x0, x11
        add     x0, x12, x0
        mov     x5, #4
        cbnz    x13, 26f
25:     .set    aq_o, 0
        .rept   AQ_VS / 16              // f32: copied
        ldp     q0, q1, [x0, #aq_o]
        ldp     q2, q3, [x0, #(aq_o + 32)]
        stp     q0, q1, [x2, #aq_o]
        stp     q2, q3, [x2, #(aq_o + 32)]
        .set    aq_o, aq_o + 64
        .endr
        add     x0, x0, x4
        add     x2, x2, #(AQ_VS * 4)
        subs    x5, x5, #1
        b.ne    25b
        b       27f
26:     .set    aq_o, 0
        .rept   AQ_VS / 32              // f16: widened (exact)
        ldp     q0, q2, [x0, #aq_o]
        ldp     q4, q6, [x0, #(aq_o + 32)]
        fcvtl2  v1.4s, v0.8h
        fcvtl   v0.4s, v0.4h
        fcvtl2  v3.4s, v2.8h
        fcvtl   v2.4s, v2.4h
        fcvtl2  v5.4s, v4.8h
        fcvtl   v4.4s, v4.4h
        fcvtl2  v7.4s, v6.8h
        fcvtl   v6.4s, v6.4h
        stp     q0, q1, [x2, #(2 * aq_o)]
        stp     q2, q3, [x2, #(2 * aq_o + 32)]
        stp     q4, q5, [x2, #(2 * aq_o + 64)]
        stp     q6, q7, [x2, #(2 * aq_o + 96)]
        .set    aq_o, aq_o + 64
        .endr
        add     x0, x0, x4
        add     x2, x2, #(AQ_VS * 4)
        subs    x5, x5, #1
        b.ne    26b
27:     add     x9, x9, #1
        cmp     x9, x3
        b.lo    2b
        mov     x20, #0                 // token
3:      mov     x0, x20
        mov     x1, x22
        bl      aq_word
        cbz     x0, 7f                  // none of the rows is its own
        str     x0, [sp, #AQV_W]
        ldp     x9, x10, [sp, #AQV_KN]
        cmn     x0, #1                  // all 64, or those of the bits
        csel    x9, x9, x10, eq
        cmp     x1, #0
        cset    x10, eq                 // its first rows: sums from zero
        stp     x9, x10, [sp, #AQV_FN]
        ldp     x9, x10, [sp, #AQV_S0]
        ldp     x11, x12, [sp, #AQV_SS]
        madd    x9, x20, x11, x9
        add     x9, x9, x1, lsl #2
        madd    x10, x20, x12, x10
        stp     x9, x10, [sp, #AQV_S]
        mov     x21, #0                 // quad
4:      mov     x23, #0                 // 16 outputs s
5:      ldp     x5, x3, [sp, #AQV_S]
        ldr     x9, [sp, #AQV_HB]
        lsl     x9, x9, #2
        madd    x3, x21, x9, x3
        add     x3, x3, x23, lsl #6     // outputs of head h0 + 4 quad, s
        ldr     x4, [sp, #AQV_RS]
        lsl     x9, x4, #2
        madd    x5, x21, x9, x5         // its weights
        add     x6, sp, #AQV_SZ
        add     x6, x6, x23, lsl #6     // the rows' values of s
        mov     x0, #0
        mov     x1, #(AQ_BW * 4)
        ldr     x7, [sp, #AQV_W]
        ldp     x9, x2, [sp, #AQV_FN]
        blr     x9
        add     x23, x23, #1
        cmp     x23, #(AQ_VS / 16)
        b.lo    5b
        add     x21, x21, #1
        ldr     x9, [sp, #AQV_NQ]
        cmp     x21, x9
        b.lo    4b
7:      add     x20, x20, #1
        ldr     x9, [sp, #AQV_M]
        cmp     x20, x9
        b.lo    3b
        add     x22, x22, #1
        ldr     x9, [x28, #AQ_NW]
        cmp     x22, x9
        b.lo    1b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #AQV_SZ
        add     sp, sp, #AQV_STG
        ret

        .bss
        .p2align 6
aq_st:    .skip AQ_ST                   // the pass (AQ_*, constants.s)
