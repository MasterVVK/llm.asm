// ============================================================================
// qsa.s — QSA, the sparse attention of Qwen4 (.asmbin v7 with Q4F_QSA): the
// indexer of the attention layers picks the positions a token attends to,
// as Hugging Face's Qwen4MoeTextQSAIndexer and llama.cpp's qwen4exp run it
// (scripts/ref_q4.py is the reference).
//
// Per token of a layer with an indexer: a query of QSA_H heads of QSA_D
// values (the q rows times the layer's input, each head RMS-normalized by
// q_norm and rotated like the attention's q on its first rot dims) and a raw
// key (the k rows times the input). Once the QSA_B positions of a block are
// in, the block's key is the mean of their raw keys, RMS-normalized by k_norm
// and rotated at the block's first position. A token at position t sees the
// blocks complete up to it, b < (t + 1) / QSA_B, and scores each by the sum
// over the heads of relu(q_h . key_b) (the reference's scale 1 / sqrt(QSA_D)
// orders nothing). While they are at most keep = budget / QSA_B, the token
// attends to every position up to itself: the full attention. Past that, to
// the positions of the keep blocks of the highest scores (of equal scores the
// earlier block) and to the positions of its incomplete block up to itself.
// Their positions are listed in order (qsa_rl), and the attention reads those
// rows of K and V from the cache by their positions, in decode by kv head
// (attn_kv_dec: a block's 4 rows a tile of scores, chunks of V staged). The
// tokens of a pass, a prompt's or one of --mtp-spec, go in groups of up to
// QSA_G over the union of their blocks (qsa_pass), each over its own rows of
// it alone: attn_kv_pass (attnpass.s) gives each the sums of decode, bit for
// bit. With an f16 cache decode, prompts and passes of --mtp-spec, within the
// budget too, run in attnh.s instead (groups of AH_G).
//
// A group that attn_kv_pass does not take (heads of other sizes, a last block
// that ends past the cache) goes through the prompt's code for the full
// attention instead, the union's rows chunk by chunk onto its stack (.Lap_kv,
// ap_cvt): qsa_pf_grp lists them the same way, and per token a mask of its own
// rows over the union turns the others' scores to -inf before the softmax
// (qsa_mask_rows), which then weighs them by 0 (the attention skips the
// blocks that a token, or for the scores a pair of tokens, does not own). The
// softmax's sums then take the token's own rows in other lanes, so the logits
// differ from decode's in the last bits: on an 8-layer Qwen4 copy after 4181
// tokens a cosine of 0.99991 between the two, each 0.99914-0.99919 from the
// float64 reference. A pass of --mtp-spec goes there one token at a time.
// ============================================================================
        .include "constants.s"

        .text
        .global qsa_bl, qsa_init, qsa_dec, qsa_pf, qsa_pf_grp, qsa_mask_rows, qsa_st, qsa_ring, qsa_rl
        .global qsa_pf_pre, qsa_pass, qsa_keep, qsa_pk, qsa_sc, qsa_scs, qsa_q
        .global qsa_k0, qsa_kn

// int64 qsa_init(void) -> x0 = 0, or -1: the buffers of QSA (model_init,
// after the arena, when Q4F_QSA), as offsets first and then one mapping: the
// raw keys of each layer's current block, a pass's queries and raw keys, the
// scores, histograms and selections of a group's tokens (decode: the first
// of each), the bitmap of a group's rows, its
// union (or decode's rows), its tokens' block bitmaps and masks, and the
// blocks' keys of each layer with an indexer (max_seq / QSA_B + 1 blocks).
        .macro  QALLOC sym, bytes       // bytes: a register, not x15
        ADR_L   x15, \sym
        str     x24, [x15]
        add     x24, x24, \bytes
        add     x24, x24, #63
        and     x24, x24, #~63
        .endm
        .macro  QRELOC sym
        ADR_L   x9, \sym
        ldr     x10, [x9]
        add     x10, x10, x25
        str     x10, [x9]
        .endm
qsa_init:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, g_ctx
        ldr     x20, [x19, #CTX_MMAP_BASE]
        ldr     w0, [x20, #(HDR7_QSA + 8)]      // budget (q4_validate: a multiple
        lsr     x0, x0, #2                      // of QSA_B)
        ADR_L   x9, qsa_keep
        str     x0, [x9]
        lsl     x1, x0, #2
        add     x1, x1, #(QSA_B - 1)            // rows a token attends to, at most
        ADR_L   x9, qsa_rows
        str     x1, [x9]
        ldr     x26, [x19, #CTX_MAX_SEQ]
        lsr     x21, x26, #2
        add     x21, x21, #1                    // blocks
        mov     x9, #QSA_G                      // rows of a copy: a group's union
        mul     x9, x9, x1
        cmp     x9, x26
        csel    x9, x9, x26, ls
        ADR_L   x10, qsa_cap
        str     x9, [x10]
        lsr     x10, x21, #6                    // words of a block bitmap
        add     x10, x10, #1
        ADR_L   x11, qsa_bw
        str     x10, [x11]
        ldr     x22, [x19, #CTX_N_ALL]          // (with --mtp its block too)
        ldr     x23, [x19, #CTX_DESC7]
        mov     x24, #0                         // the next offset
        lsl     x9, x22, #12
        QALLOC  qsa_ring, x9                    // [layers][QSA_R][QSA_D]
        ADR_L   x10, g_batch_cap
        ldr     x10, [x10]
        lsl     x9, x10, #11
        QALLOC  qsa_q, x9                       // [cap][QSA_H x QSA_D]
        lsl     x9, x10, #9
        QALLOC  qsa_kb, x9                      // [cap][QSA_D]
        lsl     x9, x21, #2                     // a token's scores (64-byte rows)
        add     x9, x9, #63
        and     x9, x9, #~63
        ADR_L   x10, qsa_scs
        str     x9, [x10]
        mov     x10, #AH_G
        mul     x9, x9, x10
        QALLOC  qsa_sc, x9                      // [AH_G][blocks]
        mov     x9, #(8192 * AH_G)
        QALLOC  qsa_hist, x9                    // [AH_G][2048]
        ADR_L   x10, qsa_keep
        ldr     x10, [x10]
        lsl     x9, x10, #2                     // a token's keep blocks
        add     x9, x9, #63
        and     x9, x9, #~63
        ADR_L   x10, qsa_sls
        str     x9, [x10]
        mov     x10, #AH_G
        mul     x9, x9, x10
        QALLOC  qsa_sel, x9                     // [AH_G][keep]
        lsr     x9, x26, #6
        add     x9, x9, #1
        lsl     x9, x9, #3
        QALLOC  qsa_rbm, x9                     // a bit per position
        ADR_L   x10, qsa_cap
        ldr     x10, [x10]
        lsl     x9, x10, #2
        QALLOC  qsa_rl, x9                      // [cap] the union's rows
        ADR_L   x10, qsa_bw
        ldr     x10, [x10]
        mov     x9, #(AH_G * 8)
        mul     x9, x9, x10
        QALLOC  qsa_gbm, x9                     // [AH_G][block words]
        ADR_L   x10, qsa_cap
        ldr     x10, [x10]
        lsr     x10, x10, #6
        add     x10, x10, #1
        mov     x9, #(QSA_G * 8)
        mul     x9, x9, x10
        QALLOC  qsa_mask, x9                    // [QSA_G][row words]
        lsl     x9, x21, #2
        QALLOC  qsa_bl, x9                      // [blocks] a pass's union
        lsr     x10, x21, #4
        add     x10, x10, #1
        ADR_L   x11, aq_st
        str     x10, [x11, #AQ_WS]
        mov     x9, #(AH_G * 8)
        mul     x9, x9, x10
        QALLOC  aq_st + AQ_BM, x9               // [AH_G][AQ_WS] its tokens' rows
        ADR_L   x10, aq_st
        ldr     x10, [x10, #AQ_WS]
        mov     x9, #(AH_G * 4)
        mul     x9, x9, x10
        QALLOC  aq_st + AQ_BR, x9               // [AH_G][AQ_WS]
        ldr     x9, [x19, #CTX_N_HEADS]         // attnh.s takes the attention: an
        ldr     x10, [x19, #CTX_N_KV_HEADS]     // f16 cache, heads of 256 values,
        udiv    x9, x9, x10                     // 4 or 8 of them a kv head
        cmp     x9, #4
        ccmp    x9, #8, #4, ne
        ldr     x9, [x19, #CTX_HEAD_DIM]
        mov     x10, #256
        ccmp    x9, x10, #0, eq
        ADR_L   x9, g_kv16
        ldr     x9, [x9]
        ccmp    x9, #0, #4, eq
        cset    x9, ne
        ADR_L   x10, ah_on
        str     x9, [x10]
        cbz     x9, 7f
        ldr     x10, [x19, #CTX_N_HEADS]        // a group's queries as f16
        lsl     x9, x10, #9
        mov     x11, #AH_G
        mul     x9, x9, x11
        QALLOC  ah_q16, x9                      // [AH_G][heads][256]
        mov     x9, #(AH_G * QSA_H * QSA_D * 2)
        QALLOC  ah_k16, x9                      // [AH_G][QSA_H][QSA_D]
        ADR_L   x9, qsa_rows                    // and its scores, 4 heads a row
        ldr     x9, [x9]
        add     x9, x9, #3
        and     x9, x9, #~3
        lsl     x9, x9, #4
        ADR_L   x11, ah_qs
        str     x9, [x11]
        lsr     x10, x10, #2
        mul     x9, x9, x10
        ADR_L   x11, ah_ss
        str     x9, [x11]
        mov     x11, #AH_G
        mul     x9, x9, x11
        QALLOC  ah_sc, x9                       // [AH_G][quads][rows][4]
        lsr     x9, x9, #6
        QALLOC  ah_fl, x9                       // [AH_G][quads][blocks]
        ldr     x9, [x19, #CTX_N_HEADS]
        lsl     x9, x9, #2
        mov     x11, #AH_G
        mul     x9, x9, x11
        QALLOC  ah_nm, x9                       // [AH_G][quads][4]
7:      ADR_L   x9, qsa_k0                      // the blocks' keys of each layer
        str     x24, [x9]                       // with an indexer (0 without)
        ADR_L   x26, qsa_pk
        mov     x12, #0
1:      cmp     x12, x22
        b.hs    2f
        add     x13, x23, x12, lsl #7
        ldr     x13, [x13, #D7_IQ]
        mov     x14, #0
        cbz     x13, 11f
        mov     x14, x24
        add     x24, x24, x21, lsl #9
11:     str     x14, [x26, x12, lsl #3]
        add     x12, x12, #1
        b       1b
2:      ADR_L   x9, qsa_k0
        ldr     x10, [x9]
        sub     x10, x24, x10
        ADR_L   x9, qsa_kn
        str     x10, [x9]
        mov     x0, x24
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    9f
        mov     x25, x0
        .irp    sym, qsa_k0, qsa_ring, qsa_q, qsa_kb, qsa_sc, qsa_hist, qsa_sel, qsa_rbm, qsa_rl, qsa_gbm, qsa_mask, qsa_bl, "aq_st + AQ_BM", "aq_st + AQ_BR", ah_q16, ah_k16, ah_sc, ah_fl, ah_nm
        QRELOC  \sym
        .endr
        bl      ga_place                        // (the weights where the scores are)
        ADR_L   x9, qsa_st
        str     xzr, [x9]
        str     xzr, [x9, #32]
        mov     x12, #0
3:      cmp     x12, x22
        b.hs    4f
        ldr     x13, [x26, x12, lsl #3]
        cbz     x13, 31f
        add     x13, x13, x25
        str     x13, [x26, x12, lsl #3]
31:     add     x12, x12, #1
        b       3b
4:      mov     x0, #0
        b       8f
9:      mov     x0, #-1
8:      ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void qsa_dec(uint64 layer x0, uint64 pos x1): the indexer of the layer for
// the token at pos (decode: buf_xb its input, buf_cos / buf_sin its
// rotation): its raw key into the layer's ring, the block's key when pos
// ends a block; past the budget the token's query and qsa_pick (the copies
// of its rows, qsa_st[0] their count), else qsa_st[0] = 0: the cache. With
// tf_kvonly (an entry of the MTP block that runs no attention) the key only.
qsa_dec:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        ADR_L   x9, qsa_st
        str     xzr, [x9]
        ADR_L   x9, qsa_pk
        ldr     x22, [x9, x20, lsl #3]
        cbz     x22, 9f                         // no indexer
        ldr     x23, [x19, #CTX_DESC7]
        add     x23, x23, x20, lsl #7
        ldr     x24, [x19, #CTX_MMAP_BASE]
        ldr     x0, [x23, #D7_IK]               // the raw key into the ring
        add     x0, x0, x24
        ldr     x1, [x19, #CTX_BUF_XB]
        ADR_L   x2, qsa_ring
        ldr     x2, [x2]
        add     x2, x2, x20, lsl #12
        and     x9, x21, #(QSA_R - 1)
        add     x2, x2, x9, lsl #9
        mov     x3, #QSA_D
        ldr     x4, [x19, #CTX_DIM]
        bl      q4_mv
        and     x9, x21, #(QSA_B - 1)
        cmp     x9, #(QSA_B - 1)
        b.ne    1f
        mov     x0, x20
        lsr     x1, x21, #2
        bl      qsa_pool
1:      add     x9, x21, #1
        lsr     x9, x9, #2                      // visible blocks
        ADR_L   x10, qsa_keep
        ldr     x10, [x10]
        cmp     x9, x10
        b.ls    9f                              // all: the cache
        ADR_L   x10, tf_kvonly                  // the MTP block's entry alone
        ldr     x10, [x10]                      // (mtp_prefill): no attention,
        cbnz    x10, 9f                         // no query or picks
        ldr     x0, [x23, #D7_IQ]               // the query
        add     x0, x0, x24
        ldr     x1, [x19, #CTX_BUF_XB]
        ADR_L   x2, qsa_q
        ldr     x2, [x2]
        mov     x3, #(QSA_H * QSA_D)
        ldr     x4, [x19, #CTX_DIM]
        bl      q4_mv
        ADR_L   x0, qsa_q
        ldr     x0, [x0]
        mov     x1, x20
        ldr     x2, [x19, #CTX_BUF_COS]
        ldr     x3, [x19, #CTX_BUF_SIN]
        bl      qsa_qprep
        ADR_L   x9, ah_on                       // (attn_h_pass picks the rows)
        ldr     x9, [x9]
        cbnz    x9, 9f
        mov     x0, x20
        mov     x1, x21
        ADR_L   x2, qsa_q
        ldr     x2, [x2]
        bl      qsa_pick
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 qsa_pf(uint64 layer x0, uint64 B x1, uint64 pos0 x2) -> x0 = 1 when
// a token of the pass is past the budget: the indexer of the layer for the
// B tokens of a pass of the prompt at pos0 .. (their inputs in the rows of
// buf_bxb, their rotations in buf_bcos / buf_bsin): the raw keys into the
// layer's ring in order, each block's key when a token ends it; with a token
// past the budget, the queries of all B tokens (the rows of qsa_q, for
// qsa_pf_grp). qsa_st[0] = 0. The raw keys and the queries' matmuls as
// qsa_pf_pre made them for this pass, if it did (qsa_pre).
qsa_pf:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        ADR_L   x9, qsa_st
        str     xzr, [x9]
        mov     x26, #0                         // the result
        ADR_L   x9, qsa_pk
        ldr     x9, [x9, x20, lsl #3]
        cbz     x9, 9f                          // no indexer
        ldr     x23, [x19, #CTX_DESC7]
        add     x23, x23, x20, lsl #7
        ADR_L   x9, qsa_pre                     // the raw keys
        ldr     x9, [x9]
        tbnz    x9, #0, 5f
        mov     x0, x23
        mov     x1, x21
        mov     x2, #0
        bl      qsa_bmm
5:      mov     x25, #0                         // token of the pass
1:      cmp     x25, x21
        b.hs    3f
        add     x9, x22, x25                    // its position
        ADR_L   x0, qsa_ring
        ldr     x0, [x0]
        add     x0, x0, x20, lsl #12
        and     x10, x9, #(QSA_R - 1)
        add     x0, x0, x10, lsl #9
        ADR_L   x1, qsa_kb
        ldr     x1, [x1]
        add     x1, x1, x25, lsl #9
        mov     x2, #(QSA_D * 4)
        bl      qsa_copy
        add     x9, x22, x25
        and     x10, x9, #(QSA_B - 1)
        cmp     x10, #(QSA_B - 1)
        b.ne    2f
        mov     x0, x20
        lsr     x1, x9, #2
        bl      qsa_pool
2:      add     x25, x25, #1
        b       1b
3:      add     x9, x22, x21                    // the last token's visible
        lsr     x9, x9, #2                      // blocks
        ADR_L   x10, qsa_keep
        ldr     x10, [x10]
        cmp     x9, x10
        b.ls    9f
        ADR_L   x10, tf_kvonly                  // the MTP block's entries alone
        ldr     x10, [x10]                      // (mtp_kv_batch): no queries
        cbnz    x10, 9f
        mov     x26, #1
        ADR_L   x9, qsa_pre                     // the queries
        ldr     x9, [x9]
        tbnz    x9, #1, 6f
        mov     x0, x23
        mov     x1, x21
        mov     x2, #1
        bl      qsa_bmm
6:      mov     x25, #0
4:      cmp     x25, x21
        b.hs    9f
        ADR_L   x0, qsa_q
        ldr     x0, [x0]
        add     x0, x0, x25, lsl #11
        mov     x1, x20
        ldr     x9, [x19, #CTX_HEAD_DIM]        // a token's rotation: head_dim / 2
        lsl     x9, x9, #1                      // floats
        mul     x9, x9, x25
        ldr     x2, [x19, #CTX_BUF_BCOS]
        add     x2, x2, x9
        ldr     x3, [x19, #CTX_BUF_BSIN]
        add     x3, x3, x9
        bl      qsa_qprep
        add     x25, x25, #1
        b       4b
9:      ADR_L   x9, qsa_pre
        str     xzr, [x9]
        mov     x0, x26
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void qsa_pf_pre(uint64 layer x0, uint64 B x1, uint64 pos0 x2): qsa_pf's
// matmuls of the pass ahead of it (q35_prefill: while the NPU runs the fused
// projection, as they read only the rows of buf_bxb): the raw keys, and the
// queries when qsa_pf will need them (a token past the budget); qsa_pre says
// which it made, and qsa_pf takes those as they are
qsa_pf_pre:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        ADR_L   x9, qsa_pk
        ldr     x9, [x9, x20, lsl #3]
        cbz     x9, 9f                          // no indexer
        ADR_L   x19, g_ctx
        ldr     x0, [x19, #CTX_DESC7]
        add     x0, x0, x20, lsl #7
        mov     x1, x21
        mov     x2, #0
        bl      qsa_bmm
        mov     x9, #1                          // the keys
        add     x10, x22, x21                   // qsa_pf's test: the last token's
        lsr     x10, x10, #2                    // visible blocks past keep, and
        ADR_L   x11, qsa_keep                   // not the MTP block's entries
        ldr     x11, [x11]
        cmp     x10, x11
        b.ls    8f
        ADR_L   x10, tf_kvonly
        ldr     x10, [x10]
        cbnz    x10, 8f
        ldr     x0, [x19, #CTX_DESC7]
        add     x0, x0, x20, lsl #7
        mov     x1, x21
        mov     x2, #1
        bl      qsa_bmm
        mov     x9, #3                          // and the queries
8:      ADR_L   x10, qsa_pre
        str     x9, [x10]
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void qsa_bmm(const uint64 *desc x0, uint64 B x1, uint64 q x2): the raw
// keys (q = 0: the layer's k rows, into qsa_kb) or the queries (q = 1: its
// q rows, into qsa_q) of the pass's B tokens, from their rows of buf_bxb
qsa_bmm:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_MMAP_BASE]
        mov     x5, x1
        ldr     x4, [x9, #CTX_DIM]
        ldr     x1, [x9, #CTX_BUF_BXB]
        cbnz    x2, 1f
        ldr     x0, [x0, #D7_IK]
        ADR_L   x2, qsa_kb
        mov     x3, #QSA_D
        b       2f
1:      ldr     x0, [x0, #D7_IQ]
        ADR_L   x2, qsa_q
        mov     x3, #(QSA_H * QSA_D)
2:      add     x0, x0, x10
        ldr     x2, [x2]
        bl      q4_bmm
        ldp     x29, x30, [sp], #16
        ret

// void qsa_pf_grp(uint64 layer x0, uint64 b0 x1, uint64 n x2, uint64 pos0
// x3): for tokens b0 .. b0 + n - 1 of the pass at pos0 (n <= QSA_G, their
// queries from qsa_pf) the rows each attends to: past the budget its keep
// blocks of the highest scores and its incomplete block, else every position
// up to it. Their union in position order (qsa_rl), which the attention reads
// from the cache by these positions, and each token's mask of its own rows
// over the union: qsa_st[0] the rows, [4] the masks, [5] the bytes of one,
// [6] b0. The picks and the masks of the tokens run on the pool.
// With every token within the budget, qsa_st[0] = 0: the cache.
qsa_pf_grp:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        add     x23, x3, x1                     // position of token b0
        ADR_L   x9, qsa_st
        str     xzr, [x9]
        str     xzr, [x9, #32]
        ADR_L   x9, qsa_keep
        ldr     x24, [x9]
        ADR_L   x9, qsa_pk
        ldr     x9, [x9, x20, lsl #3]
        cbz     x9, 99f                         // no indexer: the cache
        add     x9, x23, x22                    // the last token's visible blocks
        lsr     x9, x9, #2
        cmp     x9, x24
        b.ls    99f                             // all within the budget
        add     x9, x23, x22                    // the row bitmap, words up to the
        sub     x9, x9, #1                      // last token's position
        lsr     x9, x9, #6
        add     x9, x9, #1
        ADR_L   x10, qsa_rbm
        ldr     x10, [x10]
1:      str     xzr, [x10], #8
        subs    x9, x9, #1
        b.ne    1b
        mov     x25, #0                         // token k of the group: its
2:      cmp     x25, x22                        // position and visible blocks
        b.hs    10f
        add     x26, x23, x25                   // t
        add     x27, x26, #1
        lsr     x27, x27, #2
        ADR_L   x9, qsa_ginfo
        add     x9, x9, x25, lsl #4
        stp     x26, x27, [x9]
        add     x25, x25, #1
        b       2b
10:     ADR_L   x9, qsa_gp                      // their keep blocks, by the pool
        stp     x20, x21, [x9]                  // (qsa_pick_item)
        ADR_L   x0, qsa_pick_item
        mov     x1, x22
        bl      tp_for
        ADR_L   x9, qsa_bw                      // the rows of the blocks any of
        ldr     x9, [x9]                        // them keeps: the bitmaps' OR,
        ADR_L   x10, qsa_gbm                    // word by word, four rows a bit
        ldr     x10, [x10]
        ADR_L   x13, qsa_rbm
        ldr     x13, [x13]
        mov     x11, #0                         // word w
11:     cmp     x11, x9
        b.hs    15f
        mov     x12, #0
        mov     x14, #0                         // token
12:     madd    x15, x14, x9, x11
        ldr     x15, [x10, x15, lsl #3]
        orr     x12, x12, x15
        add     x14, x14, #1
        cmp     x14, x22
        b.lo    12b
13:     cbz     x12, 14f
        rbit    x15, x12
        clz     x15, x15
        add     x16, x15, x11, lsl #6           // block s
        lsl     x16, x16, #2                    // its first row, in one word
        lsr     x17, x16, #6                    // with the other three
        ldr     x14, [x13, x17, lsl #3]
        mov     x7, #15
        lsl     x7, x7, x16                     // (shifts are mod 64)
        orr     x14, x14, x7
        str     x14, [x13, x17, lsl #3]
        sub     x15, x12, #1
        and     x12, x12, x15
        b       13b
14:     add     x11, x11, #1
        b       11b
15:     mov     x25, #0                         // and per token its incomplete
16:     cmp     x25, x22                        // block, or within the budget
        b.hs    20f                             // every position up to it
        ADR_L   x9, qsa_ginfo
        add     x9, x9, x25, lsl #4
        ldp     x26, x27, [x9]                  // t, its visible blocks
        mov     x0, #0
        mov     x1, x26
        cmp     x27, x24
        b.ls    17f                             // within the budget: 0 .. t
        lsl     x0, x27, #2                     // QSA_B nvis .. t
        cmp     x0, x1
        b.hi    18f
17:     bl      qsa_rbm_set
18:     add     x25, x25, #1
        b       16b
20:     ADR_L   x9, qsa_rbm                     // the union in position order
        ldr     x9, [x9]
        ADR_L   x10, qsa_rl
        ldr     x10, [x10]
        add     x11, x23, x22
        sub     x11, x11, #1
        lsr     x11, x11, #6
        add     x11, x11, #1                    // words
        mov     x12, #0
        mov     x13, #0                         // rows
21:     cmp     x12, x11
        b.hs    24f
        ldr     x14, [x9, x12, lsl #3]
22:     cbz     x14, 23f
        rbit    x15, x14
        clz     x15, x15
        add     x16, x15, x12, lsl #6
        str     w16, [x10, x13, lsl #2]
        add     x13, x13, #1
        sub     x15, x14, #1
        and     x14, x14, x15
        b       22b
23:     add     x12, x12, #1
        b       21b
24:     ADR_L   x9, qsa_nr
        str     x13, [x9]
        mov     x26, x13                        // rows of the union
        add     x27, x26, #63
        lsr     x27, x27, #6                    // words of a mask
        ADR_L   x0, qsa_mask_item               // the masks, by the pool
        mov     x1, x22
        bl      tp_for
        ADR_L   x9, qsa_st                      // the attention stages the rows
        str     x26, [x9]                       // from the cache (ap_cvt)
        ADR_L   x10, qsa_mask
        ldr     x10, [x10]
        lsl     x11, x27, #3
        stp     x10, x11, [x9, #32]
        str     x21, [x9, #48]
99:     ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void qsa_pass(uint64 layer x0, uint64 n x1, uint64 pos0 x2, uint64 b0 x3):
// for tokens b0 .. b0 + n - 1 (n <= AH_G) of a pass, the first at pos0, their
// queries from qsa_pf (of those past the budget), the rows each attends to as
// decode picks them: past the budget its keep blocks of the highest
// scores and its incomplete block, else every row up to it. In aq_st for
// attn_kv_pass and attn_h_pass: the blocks any of them needs in position order
// (AQ_BL, AQ_NB),
// each token's rows of them as bits (AQ_BM, AQ_BR; of its incomplete block
// those up to it) and their number (AQ_N). The picks and the bits of the
// tokens run on the pool. A layer without an indexer: nothing (all rows)
qsa_pass:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        ADR_L   x9, qsa_pk
        ldr     x9, [x9, x0, lsl #3]
        cbz     x9, 9f
        mov     x20, x1
        ADR_L   x9, qsa_gp
        stp     x0, x3, [x9]
        ADR_L   x9, qsa_ginfo                   // t and its visible blocks
        mov     x10, x1
1:      add     x11, x2, #1
        lsr     x11, x11, #2
        stp     x2, x11, [x9], #16
        add     x2, x2, #1
        subs    x10, x10, #1
        b.ne    1b
        sub     x21, x2, #1                     // the last token's position
        ADR_L   x0, qsa_pick_item               // their keep blocks
        bl      tp_for
        ADR_L   x9, qsa_keep
        ldr     x13, [x9]
        ADR_L   x9, qsa_bw
        ldr     x14, [x9]
        ADR_L   x9, qsa_gbm
        ldr     x9, [x9]
        ADR_L   x10, qsa_ginfo
        mov     x15, x20
2:      ldp     x11, x12, [x10], #16
        cmp     x12, x13                        // within the budget: every
        b.hi    4f                              // visible block
        mov     x16, x9
        mov     x17, x12
        mov     x0, #-1
3:      subs    x17, x17, #64
        b.lo    31f
        str     x0, [x16], #8
        b       3b
31:     lsl     x0, x0, x12                     // (shifts are mod 64)
        mvn     x0, x0
        str     x0, [x16]
4:      and     x11, x11, #(QSA_B - 1)          // its incomplete block
        cmp     x11, #(QSA_B - 1)
        b.eq    5f
        lsr     x16, x12, #6
        ldr     x0, [x9, x16, lsl #3]
        mov     x17, #1
        lsl     x17, x17, x12
        orr     x0, x0, x17
        str     x0, [x9, x16, lsl #3]
5:      add     x9, x9, x14, lsl #3
        subs    x15, x15, #1
        b.ne    2b
        ADR_L   x9, qsa_gbm                     // the blocks of any of them
        ldr     x9, [x9]
        ADR_L   x10, qsa_bl
        ldr     x10, [x10]
        mov     x22, x10
        lsr     x21, x21, #8                    // the last word of a bitmap
        mov     x11, #0
6:      mov     x12, #0
        mov     x15, x20
        add     x16, x9, x11, lsl #3
7:      ldr     x0, [x16]
        orr     x12, x12, x0
        add     x16, x16, x14, lsl #3
        subs    x15, x15, #1
        b.ne    7b
        lsl     x17, x11, #6
8:      cbz     x12, 81f
        rbit    x15, x12
        clz     x15, x15
        add     x15, x15, x17
        lsl     w15, w15, #2                    // its first row
        str     w15, [x10], #4
        sub     x15, x12, #1
        and     x12, x12, x15
        b       8b
81:     add     x11, x11, #1
        cmp     x11, x21
        b.ls    6b
        sub     x10, x10, x22
        lsr     x10, x10, #2
        ADR_L   x9, aq_st
        str     x10, [x9, #AQ_NB]
        str     x22, [x9, #AQ_BL]
        ADR_L   x0, qsa_pass_item
        mov     x1, x20
        bl      tp_for
9:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void qsa_pass_item(uint64 k x0): token k's rows of qsa_pass's union, a bit
// each, 4 a block, and before each word of them their count so far. Leaf.
qsa_pass_item:
        ADR_L   x9, qsa_ginfo
        add     x9, x9, x0, lsl #4
        ldp     x1, x2, [x9]                    // t, its visible blocks
        and     x1, x1, #(QSA_B - 1)
        mov     x3, #2                          // the bits of its incomplete
        lsl     x3, x3, x1                      // block: rows up to t
        sub     x3, x3, #1
        ADR_L   x9, qsa_gbm
        ldr     x4, [x9]
        ADR_L   x9, qsa_bw
        ldr     x9, [x9]
        mul     x9, x9, x0
        add     x4, x4, x9, lsl #3              // its block bitmap
        ADR_L   x5, aq_st
        ldp     x6, x7, [x5, #AQ_BM]
        ldr     x9, [x5, #AQ_WS]
        mul     x9, x9, x0
        add     x6, x6, x9, lsl #3              // its words
        add     x7, x7, x9, lsl #2
        ldr     x8, [x5, #AQ_NB]
        ldr     x9, [x5, #AQ_BL]
        mov     x10, #0                         // its rows so far
1:      mov     x11, #0                         // a word: 16 blocks
        mov     x12, #0
2:      ldr     w13, [x9], #4
        lsr     w13, w13, #2                    // block s
        lsr     x14, x13, #6
        ldr     x14, [x4, x14, lsl #3]
        lsr     x14, x14, x13
        tbz     x14, #0, 3f
        mov     x15, #15
        cmp     x13, x2
        csel    x15, x3, x15, eq
        lsl     x15, x15, x12
        orr     x11, x11, x15
3:      add     x12, x12, #4
        subs    x8, x8, #1
        b.eq    4f
        cmp     x12, #64
        b.ne    2b
4:      str     x11, [x6], #8
        str     w10, [x7], #4
        fmov    d0, x11
        cnt     v0.8b, v0.8b
        addv    b0, v0.8b
        umov    w13, v0.b[0]
        add     x10, x10, x13
        cbnz    x8, 1b
        add     x5, x5, #AQ_N
        str     x10, [x5, x0, lsl #3]
        ret

// void qsa_rbm_set(uint64 lo x0, uint64 hi x1): bits lo .. hi of the row
// bitmap set, whole words at once. Leaf, x0, x9-x13.
qsa_rbm_set:
        ADR_L   x9, qsa_rbm
        ldr     x9, [x9]
1:      cmp     x0, x1
        b.hi    9f
        lsr     x10, x0, #6
        tst     x0, #63
        b.ne    2f
        add     x12, x0, #63
        cmp     x12, x1
        b.hi    2f
        mov     x12, #-1
        str     x12, [x9, x10, lsl #3]
        add     x0, x0, #64
        b       1b
2:      ldr     x12, [x9, x10, lsl #3]
        mov     x13, #1
        lsl     x13, x13, x0
        orr     x12, x12, x13
        str     x12, [x9, x10, lsl #3]
        add     x0, x0, #1
        b       1b
9:      ret

// void qsa_pick_item(uint64 k x0): token k of qsa_pf_grp's group (qsa_ginfo:
// t, its visible blocks; qsa_gp: the layer, the group's first token), its
// block bitmap (qsa_gbm row k) from zero; past the budget its scores of the
// visible blocks, its keep blocks (qsa_select) and their bits in the bitmap.
// Each token has its own rows of qsa_sc, qsa_hist and qsa_sel, so the pool
// runs the tokens of a group at once.
qsa_pick_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0                         // k
        ADR_L   x9, qsa_ginfo
        add     x9, x9, x19, lsl #4
        ldr     x20, [x9, #8]                   // its visible blocks
        ADR_L   x21, qsa_gbm
        ldr     x21, [x21]
        ADR_L   x9, qsa_bw
        ldr     x9, [x9]
        mul     x10, x9, x19
        add     x21, x21, x10, lsl #3           // its bitmap
        mov     x10, x21
1:      str     xzr, [x10], #8
        subs    x9, x9, #1
        b.ne    1b
        ADR_L   x9, qsa_keep
        ldr     x9, [x9]
        cmp     x20, x9
        b.ls    9f                              // within the budget
        ADR_L   x9, qsa_gp
        ldp     x9, x10, [x9]                   // the layer, b0
        ADR_L   x0, qsa_q
        ldr     x0, [x0]
        add     x10, x10, x19
        add     x0, x0, x10, lsl #11            // its query
        ADR_L   x1, qsa_pk
        ldr     x1, [x1, x9, lsl #3]
        mov     x2, x20
        ADR_L   x3, qsa_sc
        ldr     x3, [x3]
        ADR_L   x9, qsa_scs
        ldr     x9, [x9]
        madd    x22, x19, x9, x3                // its scores (attnh.s: there
        ADR_L   x9, qsa_scd                     // already)
        ldr     x9, [x9]
        cbnz    x9, 3f
        mov     x3, x22
        bl      qsa_score
3:
        mov     x0, x20
        mov     x1, x22
        ADR_L   x2, qsa_hist
        ldr     x2, [x2]
        add     x2, x2, x19, lsl #13            // its 2048 counters
        ADR_L   x3, qsa_sel
        ldr     x3, [x3]
        ADR_L   x9, qsa_sls
        ldr     x9, [x9]
        madd    x22, x19, x9, x3                // its selection
        mov     x3, x22
        bl      qsa_select
        ADR_L   x9, qsa_keep
        ldr     x9, [x9]
2:      ldr     w10, [x22], #4                  // block s: bit s of its bitmap
        lsr     x11, x10, #6
        ldr     x12, [x21, x11, lsl #3]
        mov     x13, #1
        lsl     x13, x13, x10                   // (shifts are mod 64)
        orr     x12, x12, x13
        str     x12, [x21, x11, lsl #3]
        subs    x9, x9, #1
        b.ne    2b
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void qsa_mask_item(uint64 k x0): the mask of token k of qsa_pf_grp's group
// over the union (qsa_rl, qsa_nr rows), bit j set when row j is its own: a
// row up to t of one of its blocks or of its incomplete block, or within the
// budget every row up to t. Leaf.
qsa_mask_item:
        mov     x16, x0                         // k
        ADR_L   x9, qsa_ginfo
        add     x9, x9, x16, lsl #4
        ldp     x0, x1, [x9]                    // t, its visible blocks
        ADR_L   x9, qsa_nr
        ldr     x17, [x9]                       // rows of the union
        add     x15, x17, #63
        lsr     x15, x15, #6                    // words of a mask
        ADR_L   x2, qsa_mask
        ldr     x2, [x2]
        mul     x3, x16, x15
        add     x2, x2, x3, lsl #3              // its mask
        ADR_L   x3, qsa_gbm
        ldr     x3, [x3]
        ADR_L   x4, qsa_bw
        ldr     x4, [x4]
        mul     x4, x4, x16
        add     x3, x3, x4, lsl #3              // its block bitmap
        ADR_L   x4, qsa_rl
        ldr     x4, [x4]
        ADR_L   x9, qsa_keep
        ldr     x9, [x9]
        cmp     x1, x9
        cset    x5, ls                          // within the budget: rows 0 .. t
        lsl     x6, x1, #2                      // its incomplete block from here
        mov     x7, #0                          // row j
        mov     x8, #0                          // its word of the mask
1:      cmp     x7, x17
        b.hs    5f
        ldr     w9, [x4, x7, lsl #2]
        cmp     x9, x0
        b.hi    4f                              // after the token
        cbnz    x5, 3f
        cmp     x9, x6
        b.hs    3f
        lsr     x10, x9, #2                     // one of its blocks?
        lsr     x11, x10, #6
        ldr     x11, [x3, x11, lsl #3]
        lsr     x11, x11, x10
        tbz     x11, #0, 4f
3:      mov     x10, #1
        lsl     x10, x10, x7
        orr     x8, x8, x10
4:      add     x7, x7, #1
        tst     x7, #63
        b.ne    1b
        str     x8, [x2], #8
        mov     x8, #0
        b       1b
5:      tst     x7, #63
        b.eq    6f
        str     x8, [x2]
6:      ret

// void qsa_mask_rows(float *s0 x0, float *s1 x1, uint64 n x2, uint64 t x3):
// with masks (qsa_st[4], qsa_pf_grp), -inf into the scores s0 and s1 (both
// heads of attn_pair_item) at the rows of the union that are not token t's
// own; without, nothing. Leaf, x0-x13.
qsa_mask_rows:
        ADR_L   x9, qsa_st
        ldr     x10, [x9, #32]
        cbz     x10, 9f
        ldp     x11, x12, [x9, #40]             // bytes of a mask, b0
        sub     x3, x3, x12
        madd    x10, x3, x11, x10
        movz    w13, #0xff80, lsl #16           // -inf
        mov     x4, #0                          // first row of the word
1:      cmp     x4, x2
        b.hs    9f
        ldr     x5, [x10], #8
        mvn     x5, x5                          // the rows not its own,
        sub     x6, x2, x4                      // within n
        cmp     x6, #64
        b.hs    2f
        mov     x7, #1
        lsl     x7, x7, x6
        sub     x7, x7, #1
        and     x5, x5, x7
2:      cbz     x5, 3f
        rbit    x6, x5
        clz     x6, x6
        add     x7, x4, x6
        str     w13, [x0, x7, lsl #2]
        str     w13, [x1, x7, lsl #2]
        sub     x6, x5, #1
        and     x5, x5, x6
        b       2b
3:      add     x4, x4, #64
        b       1b
9:      ret

// void qsa_pick(uint64 layer x0, uint64 pos x1, const float *q x2): the rows
// the token at pos attends to. Up to keep visible blocks qsa_st[0] = 0 (the
// cache); past that the scores of the visible blocks, the selection and the
// list of the rows' positions (qsa_list).
qsa_pick:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        add     x21, x20, #1
        lsr     x21, x21, #2                    // visible blocks
        ADR_L   x9, qsa_st
        str     xzr, [x9]
        str     xzr, [x9, #32]
        ADR_L   x9, qsa_keep
        ldr     x9, [x9]
        cmp     x21, x9
        b.ls    9f
        MPROF   32                              // decode: the indexer's key and query
        mov     x0, x2
        ADR_L   x1, qsa_pk
        ldr     x1, [x1, x19, lsl #3]
        mov     x2, x21
        ADR_L   x3, qsa_sc
        ldr     x3, [x3]
        bl      qsa_score
        MPROF   33                              // decode: the scores of the blocks
        mov     x0, x21
        ADR_L   x1, qsa_sc
        ldr     x1, [x1]
        ADR_L   x2, qsa_hist
        ldr     x2, [x2]
        ADR_L   x3, qsa_sel
        ldr     x3, [x3]
        bl      qsa_select
        MPROF   34                              // decode: the selection
        mov     x0, x20
        mov     x1, x21
        bl      qsa_list
        MPROF   35                              // decode: the list of the rows
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void qsa_pool(uint64 layer x0, uint64 b x1): the key of block b of the
// layer from the raw keys in its ring: their mean ((r0 + r1) + r2) + r3
// times 1/4, RMS-normalized by k_norm, rotated at position QSA_B b.
qsa_pool:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        ADR_L   x9, qsa_ring
        ldr     x9, [x9]
        add     x9, x9, x20, lsl #12
        and     x10, x21, #1                    // the block's half of the ring
        add     x9, x9, x10, lsl #11
        ADR_L   x10, qsa_tmp
        fmov    v7.4s, #0.25
        mov     x11, #(QSA_D / 4)
1:      ldr     q0, [x9]
        ldr     q1, [x9, #(QSA_D * 4)]
        ldr     q2, [x9, #(QSA_D * 8)]
        ldr     q3, [x9, #(QSA_D * 12)]
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v0.4s, v0.4s, v2.4s
        fadd    v0.4s, v0.4s, v3.4s
        fmul    v0.4s, v0.4s, v7.4s
        str     q0, [x10], #16
        add     x9, x9, #16
        subs    x11, x11, #1
        b.ne    1b
        ADR_L   x9, qsa_pk
        ldr     x22, [x9, x20, lsl #3]
        add     x22, x22, x21, lsl #9           // the block's key
        mov     x0, x22
        ADR_L   x1, qsa_tmp
        ldr     x2, [x19, #CTX_DESC7]
        add     x2, x2, x20, lsl #7
        ldr     x2, [x2, #D7_IKN]
        ldr     x9, [x19, #CTX_MMAP_BASE]
        add     x2, x2, x9
        mov     x3, #QSA_D
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ADR_L   x0, qsa_cs                      // cos, sin of position QSA_B b
        add     x1, x0, #256
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        ldr     x3, [x19, #CTX_ROT]
        lsr     x3, x3, #1
        lsl     x4, x21, #2
        bl      compute_rope_cs
        mov     x0, x22
        ADR_L   x1, qsa_cs
        add     x2, x1, #256
        mov     x3, #1
        ldr     x4, [x19, #CTX_ROT]
        bl      rope_apply
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void qsa_qprep(float *q x0, uint64 layer x1, const float *cos x2, const
// float *sin x3): each of the QSA_H heads of q RMS-normalized by the layer's
// q_norm, then rotated on its first rot dims.
qsa_qprep:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        mov     x20, x0
        ldr     x21, [x19, #CTX_DESC7]
        add     x21, x21, x1, lsl #7
        ldr     x21, [x21, #D7_IQN]
        ldr     x9, [x19, #CTX_MMAP_BASE]
        add     x21, x21, x9
        mov     x22, x2
        mov     x23, x3
        mov     x24, #QSA_H
1:      mov     x0, x20
        mov     x1, x20
        mov     x2, x21
        mov     x3, #QSA_D
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        mov     x0, x20
        mov     x1, x22
        mov     x2, x23
        mov     x3, #1
        ldr     x4, [x19, #CTX_ROT]
        bl      rope_apply
        add     x20, x20, #(QSA_D * 4)
        subs    x24, x24, #1
        b.ne    1b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void qsa_score(const float *q x0, const float *keys x1, uint64 n x2, float
// *s x3): s[b] = (relu(d0) + relu(d1)) + (relu(d2) + relu(d3)) for b < n, d_h
// the dot of head h of q with key b. Leaf.
qsa_score:
        cbz     x2, 9f
1:      movi    v16.16b, #0
        movi    v17.16b, #0
        movi    v18.16b, #0
        movi    v19.16b, #0
        mov     x4, x0
        mov     x5, #(QSA_D / 16)
2:      ld1     {v0.4s - v3.4s}, [x1], #64      // 16 values of the key
        ld1     {v4.4s - v7.4s}, [x4]
        fmla    v16.4s, v0.4s, v4.4s
        fmla    v16.4s, v1.4s, v5.4s
        fmla    v16.4s, v2.4s, v6.4s
        fmla    v16.4s, v3.4s, v7.4s
        add     x6, x4, #(QSA_D * 4)
        ld1     {v4.4s - v7.4s}, [x6]
        fmla    v17.4s, v0.4s, v4.4s
        fmla    v17.4s, v1.4s, v5.4s
        fmla    v17.4s, v2.4s, v6.4s
        fmla    v17.4s, v3.4s, v7.4s
        add     x6, x6, #(QSA_D * 4)
        ld1     {v4.4s - v7.4s}, [x6]
        fmla    v18.4s, v0.4s, v4.4s
        fmla    v18.4s, v1.4s, v5.4s
        fmla    v18.4s, v2.4s, v6.4s
        fmla    v18.4s, v3.4s, v7.4s
        add     x6, x6, #(QSA_D * 4)
        ld1     {v4.4s - v7.4s}, [x6]
        fmla    v19.4s, v0.4s, v4.4s
        fmla    v19.4s, v1.4s, v5.4s
        fmla    v19.4s, v2.4s, v6.4s
        fmla    v19.4s, v3.4s, v7.4s
        add     x4, x4, #64
        subs    x5, x5, #1
        b.ne    2b
        faddp   v16.4s, v16.4s, v17.4s
        faddp   v18.4s, v18.4s, v19.4s
        faddp   v16.4s, v16.4s, v18.4s          // d0, d1, d2, d3
        movi    v20.16b, #0
        fmax    v16.4s, v16.4s, v20.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        str     s16, [x3], #4
        subs    x2, x2, #1
        b.ne    1b
9:      ret

// void qsa_select(uint64 n x0, const float *s x1, uint32 *hist x2, uint32
// *sel x3): the keep (qsa_keep < n) blocks of the highest scores among
// s[0 .. n) into sel in increasing order (hist: 2048 counters); of
// equal scores the earlier blocks. The scores are sums of non-negative
// floats, so their bits order as integers: a radix select over bits 31..21,
// 20..10 and 9..0 finds the keep-th largest value v and how many of its
// copies to take, then one pass takes the blocks above v and those copies.
// Leaf.
qsa_select:
        mov     x9, x1                          // the scores
        mov     x10, x2                         // the counters
        mov     x13, x3                         // the selection
        ADR_L   x11, qsa_keep
        ldr     x11, [x11]                      // still to take
        mov     x12, #0                         // the digits found
        mov     x14, #21                        // the digit's shift
        mov     x15, #11                        // its bits
1:      mov     x2, #1
        lsl     x2, x2, x15                     // counters
        mov     x3, x10
        mov     x4, x2
2:      stp     xzr, xzr, [x3], #16
        subs    x4, x4, #4
        b.hi    2b
        add     x5, x14, x15                    // the shift of the digits found
        sub     x6, x2, #1
        mov     x7, #0
3:      cmp     x7, x0                          // count the digits of the scores
        b.hs    4f                              // that have the digits found
        ldr     w8, [x9, x7, lsl #2]
        lsr     x16, x8, x5
        cmp     x16, x12
        b.ne    31f
        lsr     x16, x8, x14
        and     x16, x16, x6
        ldr     w17, [x10, x16, lsl #2]
        add     w17, w17, #1
        str     w17, [x10, x16, lsl #2]
31:     add     x7, x7, #1
        b       3b
4:      mov     x16, x6                         // from the top digit down to the
5:      ldr     w17, [x10, x16, lsl #2]         // one that holds the last to take
        cmp     x17, x11
        b.hs    6f
        sub     x11, x11, x17
        sub     x16, x16, #1
        b       5b
6:      lsl     x12, x12, x15
        orr     x12, x12, x16
        cbz     x14, 7f
        cmp     x14, #21
        mov     x16, #10
        csel    x15, x15, x16, eq               // 20..10: 11 bits; 9..0: 10
        csel    x14, x16, xzr, eq
        b       1b
7:      mov     x3, x13                         // x12 = v, x11 copies of it
        mov     x7, #0
8:      cmp     x7, x0
        b.hs    9f
        ldr     w8, [x9, x7, lsl #2]
        cmp     x8, x12
        b.hi    81f
        b.lo    82f
        cbz     x11, 82f
        sub     x11, x11, #1
81:     str     w7, [x3], #4
82:     add     x7, x7, #1
        b       8b
9:      ret

// void qsa_list(uint64 pos x0, uint64 nvis x1): decode's rows of the token at
// pos (nvis > keep visible blocks) in position order, into qsa_rl: the four
// of each keep block of qsa_sel, then the positions QSA_B nvis .. pos;
// qsa_st[0] = their count (no masks). The attention reads them from the
// cache by these positions (attn_kv_dec). Leaf.
qsa_list:
        ADR_L   x9, qsa_sel
        ldr     x9, [x9]
        ADR_L   x10, qsa_keep
        ldr     x10, [x10]
        ADR_L   x11, qsa_rl
        ldr     x11, [x11]
        mov     x12, x11
1:      ldr     w13, [x9], #4                   // block s: rows 4 s .. 4 s + 3
        lsl     w13, w13, #2
        add     w14, w13, #1
        stp     w13, w14, [x12], #8
        add     w13, w13, #2
        add     w14, w13, #1
        stp     w13, w14, [x12], #8
        subs    x10, x10, #1
        b.ne    1b
        lsl     x13, x1, #2                     // its incomplete block
2:      cmp     x13, x0
        b.hi    3f
        str     w13, [x12], #4
        add     x13, x13, #1
        b       2b
3:      sub     x12, x12, x11
        lsr     x12, x12, #2
        ADR_L   x9, qsa_st
        str     x12, [x9]
        ret

// void qsa_copy(void *dst x0, const void *src x1, uint64 bytes x2): bytes a
// multiple of 64; x0 and x1 end past their bytes. Touches x0-x2, v0-v3 only.
qsa_copy:
        cbz     x2, 2f
1:      ldp     q0, q1, [x1]
        ldp     q2, q3, [x1, #32]
        add     x1, x1, #64
        stp     q0, q1, [x0]
        stp     q2, q3, [x0, #32]
        add     x0, x0, #64
        subs    x2, x2, #64
        b.ne    1b
2:      ret

        .bss
        .p2align 6
qsa_st:   .skip 64              // rows listed in qsa_rl (0: the cache), three
                                // unused, the masks (0: none: decode), the
                                // bytes of a mask, the group's first token
qsa_keep: .skip 8               // budget / QSA_B
qsa_rows: .skip 8               // keep QSA_B + QSA_B - 1
qsa_ring: .skip 8               // [layers][QSA_R][QSA_D] raw keys of the last positions
qsa_q:    .skip 8               // [cap][QSA_H x QSA_D] queries (decode: row 0)
qsa_kb:   .skip 8               // [cap][QSA_D] raw keys of a pass
qsa_sc:   .skip 8               // [AH_G][blocks] scores (decode: row 0)
qsa_hist: .skip 8               // [AH_G][2048] counters
qsa_sel:  .skip 8               // [AH_G][keep] blocks
qsa_scs:  .skip 8               // bytes of a row of qsa_sc
qsa_sls:  .skip 8               // of qsa_sel
qsa_gp:   .skip 16              // qsa_pf_grp: the layer, the group's first token
qsa_pre:  .skip 8               // qsa_pf_pre: 1 the raw keys of the pass made, 3 and the queries
        .p2align 6
qsa_tmp:  .skip (QSA_D * 4)     // a block's mean
qsa_cs:   .skip 512             // cos, sin of a block's first position
qsa_pk:   .skip (8 * MAX_LAYERS)        // per layer: its blocks' keys [blocks][QSA_D]
qsa_k0:   .skip 8               // the first layer's, and the bytes of all
qsa_kn:   .skip 8
qsa_cap:  .skip 8               // rows of a group's union, at most
qsa_bw:   .skip 8               // words of a token's block bitmap
qsa_rbm:  .skip 8               // the group's rows, a bit per position
qsa_rl:   .skip 8               // [cap] its union (decode: the token's rows), in position order
qsa_nr:   .skip 8               // rows of the union
qsa_gbm:  .skip 8               // [AH_G][qsa_bw] the tokens' blocks
qsa_mask: .skip 8               // [QSA_G][row words] the tokens' rows of the union
qsa_ginfo: .skip (16 * AH_G)    // t and the visible blocks of each token
qsa_bl:   .skip 8               // [blocks] first rows of the blocks of a pass's union (qsa_pass)
