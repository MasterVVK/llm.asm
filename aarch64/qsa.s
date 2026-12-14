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
// Those rows of K and V are copied in position order to a scratch that the
// attention kernels read instead of the cache (qsa_st, in attn_pair_dec,
// attn_pair_item and their .Lap_kv), so the attention over them is the full
// attention's code, bit for bit. In a pass of the prompt with a token past
// the budget, every token gets its own attention job (q35_prefill): with its
// own copy past the budget, else on the cache.
// ============================================================================
        .include "constants.s"

        .text
        .global qsa_init, qsa_dec, qsa_pf, qsa_pf_tok, qsa_st

// int64 qsa_init(void) -> x0 = 0, or -1: the buffers of QSA (model_init,
// after the arena, when Q4F_QSA): the blocks' keys of each layer with an
// indexer (max_seq / QSA_B + 1 of them), the raw keys of each layer's
// current block, a pass's queries and raw keys, the scores, the histogram,
// the selection, and the copies of the selected K and V rows (qsa_st).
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
        ldr     x2, [x19, #CTX_HEAD_DIM]
        ADR_L   x9, g_kv16
        ldr     x9, [x9]
        mov     x10, #2
        sub     x10, x10, x9
        lsl     x2, x2, x10                     // bytes of a cache row
        ADR_L   x9, qsa_rb
        str     x2, [x9]
        ldr     x21, [x19, #CTX_MAX_SEQ]
        lsr     x21, x21, #2
        add     x21, x21, #1                    // blocks
        ldr     x22, [x19, #CTX_N_LAYERS]
        ldr     x23, [x19, #CTX_DESC7]
        lsl     x24, x22, #11                   // the rings [layers][QSA_B][QSA_D]
        ADR_L   x9, g_batch_cap
        ldr     x9, [x9]
        add     x24, x24, x9, lsl #11           // queries [cap][QSA_H x QSA_D]
        add     x24, x24, x9, lsl #9            // raw keys [cap][QSA_D]
        lsl     x10, x21, #2
        add     x10, x10, #63
        and     x10, x10, #~63
        add     x24, x24, x10                   // scores
        add     x24, x24, #8192                 // histogram
        lsl     x10, x0, #2
        add     x10, x10, #63
        and     x10, x10, #~63
        add     x24, x24, x10                   // selection
        ldr     x10, [x19, #CTX_N_KV_HEADS]
        mul     x10, x10, x1
        mul     x10, x10, x2                    // a copy of the K (or V) rows
        add     x24, x24, x10, lsl #1
        mov     x11, #0                         // layers with an indexer
        mov     x12, #0
1:      cmp     x12, x22
        b.hs    2f
        add     x13, x23, x12, lsl #7
        ldr     x13, [x13, #D7_IQ]
        cmp     x13, #0
        cinc    x11, x11, ne
        add     x12, x12, #1
        b       1b
2:      lsl     x12, x21, #9                    // a layer's keys
        madd    x24, x11, x12, x24
        mov     x0, x24
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    9f
        mov     x25, x0                         // the next buffer
        ADR_L   x9, qsa_ring
        str     x25, [x9]
        add     x25, x25, x22, lsl #11
        ADR_L   x9, g_batch_cap
        ldr     x10, [x9]
        ADR_L   x9, qsa_q
        str     x25, [x9]
        add     x25, x25, x10, lsl #11
        ADR_L   x9, qsa_kb
        str     x25, [x9]
        add     x25, x25, x10, lsl #9
        ADR_L   x9, qsa_sc
        str     x25, [x9]
        lsl     x10, x21, #2
        add     x10, x10, #63
        and     x10, x10, #~63
        add     x25, x25, x10
        ADR_L   x9, qsa_hist
        str     x25, [x9]
        add     x25, x25, #8192
        ADR_L   x9, qsa_sel
        str     x25, [x9]
        ADR_L   x9, qsa_keep
        ldr     x10, [x9]
        lsl     x10, x10, #2
        add     x10, x10, #63
        and     x10, x10, #~63
        add     x25, x25, x10
        ADR_L   x9, qsa_rows                    // the copies: qsa_st [8] K, [16] V,
        ldr     x1, [x9]                        // [24] rows of a kv head
        ADR_L   x9, qsa_rb
        ldr     x2, [x9]
        ldr     x10, [x19, #CTX_N_KV_HEADS]
        mul     x10, x10, x1
        mul     x10, x10, x2
        ADR_L   x9, qsa_st
        str     xzr, [x9]
        str     x25, [x9, #8]
        add     x25, x25, x10
        str     x25, [x9, #16]
        add     x25, x25, x10
        str     x1, [x9, #24]
        ADR_L   x26, qsa_pk                     // the blocks' keys of each layer
        mov     x12, #0                         // with an indexer
3:      cmp     x12, x22
        b.hs    4f
        add     x13, x23, x12, lsl #7
        ldr     x13, [x13, #D7_IQ]
        mov     x14, #0
        cbz     x13, 31f
        mov     x14, x25
        add     x25, x25, x21, lsl #9
31:     str     x14, [x26, x12, lsl #3]
        add     x12, x12, #1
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
// of its rows, qsa_st[0] their count), else qsa_st[0] = 0: the cache.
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
        add     x2, x2, x20, lsl #11
        and     x9, x21, #(QSA_B - 1)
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
// qsa_pf_tok). qsa_st[0] = 0.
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
        ldr     x24, [x19, #CTX_MMAP_BASE]
        ldr     x0, [x23, #D7_IK]               // the raw keys
        add     x0, x0, x24
        ldr     x1, [x19, #CTX_BUF_BXB]
        ADR_L   x2, qsa_kb
        ldr     x2, [x2]
        mov     x3, #QSA_D
        ldr     x4, [x19, #CTX_DIM]
        mov     x5, x21
        bl      q4_bmm
        mov     x25, #0                         // token of the pass
1:      cmp     x25, x21
        b.hs    3f
        add     x9, x22, x25                    // its position
        ADR_L   x0, qsa_ring
        ldr     x0, [x0]
        add     x0, x0, x20, lsl #11
        and     x10, x9, #(QSA_B - 1)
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
        mov     x26, #1
        ldr     x0, [x23, #D7_IQ]               // the queries
        add     x0, x0, x24
        ldr     x1, [x19, #CTX_BUF_BXB]
        ADR_L   x2, qsa_q
        ldr     x2, [x2]
        mov     x3, #(QSA_H * QSA_D)
        ldr     x4, [x19, #CTX_DIM]
        mov     x5, x21
        bl      q4_bmm
        mov     x25, #0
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
9:      mov     x0, x26
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void qsa_pf_tok(uint64 layer x0, uint64 b x1, uint64 pos x2): qsa_pick for
// token b of the pass (after qsa_pf), at pos.
qsa_pf_tok:
        ADR_L   x9, qsa_q
        ldr     x9, [x9]
        add     x9, x9, x1, lsl #11
        mov     x1, x2
        mov     x2, x9
        b       qsa_pick

// void qsa_pick(uint64 layer x0, uint64 pos x1, const float *q x2): the rows
// the token at pos attends to. Up to keep visible blocks qsa_st[0] = 0 (the
// cache); past that the scores of the visible blocks, the selection and the
// copies of the rows (qsa_gather).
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
        ADR_L   x9, qsa_keep
        ldr     x9, [x9]
        cmp     x21, x9
        b.ls    9f
        mov     x0, x2
        ADR_L   x1, qsa_pk
        ldr     x1, [x1, x19, lsl #3]
        mov     x2, x21
        ADR_L   x3, qsa_sc
        ldr     x3, [x3]
        bl      qsa_score
        mov     x0, x21
        bl      qsa_select
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        bl      qsa_gather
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
        add     x9, x9, x20, lsl #11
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

// void qsa_select(uint64 n x0): the keep (qsa_keep < n) blocks of the
// highest scores among qsa_sc[0 .. n) into qsa_sel in increasing order; of
// equal scores the earlier blocks. The scores are sums of non-negative
// floats, so their bits order as integers: a radix select over bits 31..21,
// 20..10 and 9..0 finds the keep-th largest value v and how many of its
// copies to take, then one pass takes the blocks above v and those copies.
// Leaf.
qsa_select:
        ADR_L   x9, qsa_sc
        ldr     x9, [x9]
        ADR_L   x10, qsa_hist
        ldr     x10, [x10]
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
7:      ADR_L   x3, qsa_sel                     // x12 = v, x11 copies of it
        ldr     x3, [x3]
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

// void qsa_gather(uint64 layer x0, uint64 pos x1, uint64 nvis x2): the K and
// V rows of the layer that the token at pos attends to (nvis > keep visible
// blocks), in position order: the keep blocks of qsa_sel, then the positions
// QSA_B nvis .. pos. Into the copies of qsa_st, each kv head at qsa_st[3]
// rows from the last, by the pool: one item per kv head and K or V
// (qsa_gather_item); qsa_st[0] = their count.
qsa_gather:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_kv_off
        ldr     x10, [x9, x0, lsl #3]           // the layer's slot in the cache
        ADR_L   x9, qsa_g
        stp     x10, x1, [x9]
        str     x2, [x9, #16]
        ADR_L   x0, qsa_gather_item
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_N_KV_HEADS]
        lsl     x1, x1, #1
        bl      tp_for
        ADR_L   x9, qsa_g                       // rows: keep blocks and the tail
        ldp     x1, x2, [x9, #8]
        lsl     x2, x2, #2
        sub     x1, x1, x2
        add     x1, x1, #1
        ADR_L   x9, qsa_keep
        ldr     x9, [x9]
        add     x1, x1, x9, lsl #2
        ADR_L   x9, qsa_st
        str     x1, [x9]
        ldp     x29, x30, [sp], #16
        ret

// void qsa_gather_item(uint64 i x0): qsa_gather's rows of kv head i / 2, of K
// (i even) or V.
qsa_gather_item:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, g_ctx
        lsr     x20, x0, #1                     // kv head
        and     x21, x0, #1                     // 0: K, 1: V
        ADR_L   x9, qsa_g
        ldp     x22, x23, [x9]                  // the layer's slot, pos
        ldr     x24, [x9, #16]                  // nvis
        ADR_L   x9, qsa_rb
        ldr     x25, [x9]                       // bytes of a row
        ldr     x9, [x19, #CTX_MAX_SEQ]
        mul     x9, x9, x20
        madd    x9, x9, x25, x22
        ldr     x10, [x19, #CTX_BUF_K_CACHE]
        cbz     x21, 1f
        ldr     x10, [x19, #CTX_BUF_V_CACHE]
1:      add     x26, x10, x9                    // the kv head's rows
        ADR_L   x9, qsa_st
        add     x9, x9, #8
        ldr     x10, [x9, x21, lsl #3]          // the K or V copy
        ADR_L   x9, qsa_rows
        ldr     x9, [x9]
        mul     x9, x9, x20
        madd    x0, x9, x25, x10                // its rows (qsa_copy advances x0)
        ADR_L   x12, qsa_sel
        ldr     x12, [x12]
        ADR_L   x13, qsa_keep
        ldr     x13, [x13]
2:      ldr     w9, [x12], #4                   // a block: QSA_B rows
        lsl     x9, x9, #2
        madd    x1, x9, x25, x26
        lsl     x2, x25, #2
        bl      qsa_copy
        subs    x13, x13, #1
        b.ne    2b
        lsl     x9, x24, #2                     // the tail: QSA_B nvis .. pos
        madd    x1, x9, x25, x26
        sub     x2, x23, x9
        add     x2, x2, #1
        mul     x2, x2, x25
        bl      qsa_copy
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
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
qsa_st:   .skip 32              // rows copied for the token (0: the cache), the
                                // K copy, the V copy, rows of a kv head
qsa_keep: .skip 8               // budget / QSA_B
qsa_rows: .skip 8               // keep QSA_B + QSA_B - 1
qsa_rb:   .skip 8               // bytes of a cache row
qsa_ring: .skip 8               // [layers][QSA_B][QSA_D] raw keys of the block
qsa_q:    .skip 8               // [cap][QSA_H x QSA_D] queries (decode: row 0)
qsa_kb:   .skip 8               // [cap][QSA_D] raw keys of a pass
qsa_sc:   .skip 8               // [blocks] scores
qsa_hist: .skip 8               // [2048] counters
qsa_sel:  .skip 8               // [keep] blocks
        .p2align 6
qsa_tmp:  .skip (QSA_D * 4)     // a block's mean
qsa_cs:   .skip 512             // cos, sin of a block's first position
qsa_pk:   .skip (8 * MAX_LAYERS)        // per layer: its blocks' keys [blocks][QSA_D]
qsa_g:    .skip 24              // qsa_gather: the layer's slot, pos, nvis
