// ============================================================================
// q4.s — Qwen4 with experts (.asmbin v7, scripts/export_gguf_q4.py): the
// hyper-connections that take the place of the layer norms, and PLE, the
// hashed n-gram rows added on one layer (as Hugging Face's Qwen4Moe and
// llama.cpp's qwen4exp run them; scripts/ref_q4.py is the reference).
//
// The residual is HC = 4 streams of dim (H), each the token's embedding at
// first. Before each mixer and each MLP a gated residual makes the block's
// input: Hn = each stream RMS-normalized (weights 1 + w), r = down . Hn / 4
// (low rank lr rows, then HC inject rows), input = the mean over the streams
// of sigmoid(up . silu(r[0 .. lr))) Hn; after the block, stream s gains the
// block's output times 2 sigmoid(r[lr + s]). The last such mixer, without
// the inject rows, is the final norm.
//
// PLE at the start of its layer: the token, the token before it and the one
// before that (cut at the PLE's eos and at the sequence start, which read as
// eos from there on) hash into 16 rows of 128 of the n-gram table (IQ4_NL,
// its own file, mapped by q4_ple_open): per n of 2 and 3 the XOR of token *
// multiplier over the first n, and per head (8 for each n) the row (that mod
// the head's size) + its offset. The 2048 values e give a key per stream
// (F32 key rows, normalized per stream) and one value (F32 value rows); per
// stream g = sigmoid(sign(d) sqrt(max(|d|, 1e-6))) with d the key's dot with
// the normalized stream / sqrt(dim); the streams gain g v + silu(conv) where
// conv is depthwise over the HC x dim channels of the normalized g v with 4
// taps at t - 9, t - 6, t - 3 and t (a ring of the last PLE_RING tokens).
// ============================================================================
        .include "constants.s"

        .equ    MV_W, 0                         // q4_mv's matrix, x, out, K
        .equ    MV_X, 8
        .equ    MV_O, 16
        .equ    MV_K, 24
        .equ    MV_W16, 32                      // the matrix's BF16 rows (q4_bf16), or 0

        .text
        .global q4_validate, q4_ple_open, q4_streams, q4_pre, q4_pre_mlp, q4_add, q4_final, q4_ple_prefetch
        .global q4_pf_ple_prefetch, emb_warm
        .global q4_repack_layer, q4_repack_final, q4_mv, q4_bmm, q4_ple_bf16
        .global q4_rows_bf16, q4_r16, q4_mix, q4_ple_ctx, q4_ple_ask
        .global q4_e, q4_e_rows, q4_ctx_at, q4_pkv16

        .equ    Q4BF_MAX, 2 + 2 * Q4R16_MAX     // q4_bf16's pairs at most: PLE's,
                                                // the indexer's of every layer
        .macro  Q4BF16 w, r             // \r = the BF16 copy of the F32 rows at \w
        ADR_L   x10, q4_bf16            // (q4_ple_bf16, q4_rows_bf16), else 0;
        mov     \r, #0                  // x10-x12
.Lq4bf_a\@:
        ldp     x11, x12, [x10], #16
        cbz     x11, .Lq4bf_b\@
        cmp     \w, x11
        b.ne    .Lq4bf_a\@
        mov     \r, x12
.Lq4bf_b\@:
        .endm

        .macro  Q4CHK off, bytes        // offset nonzero, 64-byte aligned, off + bytes
        cbz     \off, 9f                // inside the file (size x1)
        tst     \off, #63
        b.ne    9f
        adds    x16, \off, \bytes
        b.cs    9f
        cmp     x16, x1
        b.hi    9f
        .endm

        .macro  SET_KTAB0Q4             // the mixers' kernels
        ADR_L   x9, g_wt
        ldr     w10, [x9, #(4 * WTI_MIX)]
        mov     x9, #40
        mul     x10, x10, x9
        ADR_L   x9, g_ktab
        str     x10, [x9]
        .endm

        .macro  SIGMOID x, out          // out = sigmoid(x) (v1-v6, EXP_CONSTS in v20-v31)
        fabs    v1.4s, \x\().4s
        fneg    v1.4s, v1.4s
        EXP1    v1, v2, v3, v4, v5, v6          // e = exp(-|x|)
        cmlt    \out\().4s, \x\().4s, #0
        bsl     \out\().16b, v1.16b, v30.16b    // x < 0 ? e : 1
        fadd    v1.4s, v1.4s, v30.4s
        fdiv    \out\().4s, \out\().4s, v1.4s
        .endm

// uint32 q4_validate(const void *hdr x0, uint64 size x1) -> w0 = 0, or 1:
// the fields of an .asmbin v7 after q35_validate: HC streams, the low rank a
// multiple of 32 up to 256, every layer's two mixers and the final one (and
// the PLE layer's tensors, the indexers' with QSA) 64-byte aligned inside the
// file; the PLE shapes the code below assumes (3-grams, 8 rows each of 128
// IQ4_NL values, 2 x 8 x 128 = dim, 4 taps, each head inside the table) and
// QSA's (qsa.s: 4 heads of 128, blocks of 4, a budget of whole blocks up to
// 65536). Into g_ctx. Leaf.
q4_validate:
        ldr     w2, [x0, #(HDR7_LR - 4)]        // streams
        cmp     w2, #HC
        b.ne    9f
        ldr     w15, [x0, #HDR7_LR]
        cbz     w15, 9f
        tst     w15, #31
        b.ne    9f
        cmp     w15, #256
        b.hi    9f
        ldr     w3, [x0, #HDR_DIM]
        lsl     x4, x3, #2                      // HC x dim
        add     x5, x4, x4, lsr #4              // its Q8_0 row bytes
        add     x6, x15, x15, lsr #4            // the low rank's
        add     x7, x15, #HC
        mul     x7, x7, x5                      // down + inject
        mul     x8, x4, x6                      // up
        lsl     x10, x4, #2                     // a norm (F32 [HC x dim])
        ldr     w11, [x0, #HDR7_FLAGS]
        ldr     w12, [x0, #HDR7_PLE]            // PLE layer
        ldr     w13, [x0, #HDR_N_LAYERS]
        tbz     w11, #1, 1f                     // Q4F_PLE
        cmp     w12, w13
        b.hs    9f
1:      ldr     x2, [x0, #HDR7_DESC]
        tst     x2, #63
        b.ne    9f
        add     x14, x2, x13, lsl #7
        cmp     x14, x1
        b.hi    9f
        add     x2, x2, x0
        mov     x14, #0                         // layer
2:      cmp     x14, x13
        b.hs    5f
        .irp    slot, D7_ANORM, D7_FNORM
        ldr     x9, [x2, #\slot]
        Q4CHK   x9, x10
        ldr     x9, [x2, #(\slot + 8)]
        Q4CHK   x9, x7
        ldr     x9, [x2, #(\slot + 16)]
        Q4CHK   x9, x8
        .endr
        tbz     w11, #1, 4f
        cmp     x14, x12
        b.ne    4f
        mul     x17, x4, x3                     // key rows: HC dim x dim F32
        lsl     x17, x17, #2
        ldr     x9, [x2, #D7_PK]
        Q4CHK   x9, x17
        mul     x17, x3, x3
        lsl     x17, x17, #2
        ldr     x9, [x2, #D7_PV]
        Q4CHK   x9, x17
        .irp    slot, D7_PNK, D7_PNQ, D7_PNC
        ldr     x9, [x2, #\slot]
        Q4CHK   x9, x10
        .endr
        lsl     x17, x10, #2                    // 4 taps
        ldr     x9, [x2, #D7_PTAPS]
        Q4CHK   x9, x17
4:      tbz     w11, #2, 44f                    // QSA: the indexer's tensors of
        ldr     x9, [x2, #D7_IQ]                // the layers that have one
        cbz     x9, 44f
        lsl     x17, x3, #11                    // q rows: QSA_H x QSA_D x dim F32
        Q4CHK   x9, x17
        lsl     x17, x3, #9                     // k rows: QSA_D x dim
        ldr     x9, [x2, #D7_IK]
        Q4CHK   x9, x17
        mov     x17, #(QSA_D * 4)
        ldr     x9, [x2, #D7_IQN]
        Q4CHK   x9, x17
        ldr     x9, [x2, #D7_IKN]
        Q4CHK   x9, x17
44:     add     x2, x2, #128
        add     x14, x14, #1
        b       2b
5:      ldr     x9, [x0, #HDR7_FIN]             // the final mixer: norm, down, up
        Q4CHK   x9, x10
        mul     x17, x15, x5
        ldr     x9, [x0, #(HDR7_FIN + 8)]
        Q4CHK   x9, x17
        ldr     x9, [x0, #(HDR7_FIN + 16)]
        Q4CHK   x9, x8
        tbz     w11, #1, 8f                     // PLE: its fixed shapes
        add     x9, x0, #HDR7_PLE
        ldp     w12, w13, [x9, #4]              // n-gram size, rows per n
        cmp     w12, #3
        b.ne    9f
        cmp     w13, #8
        b.ne    9f
        ldp     w12, w13, [x9, #12]             // taps, eos
        cmp     w12, #4
        b.ne    9f
        ldr     w12, [x9, #20]                  // row dim
        cmp     w12, #128
        b.ne    9f
        cmp     w3, #2048                       // 2 x 8 rows of 128
        b.ne    9f
        ldr     w12, [x0, #HDR7_TTYPE]
        cmp     w12, #20                        // IQ4_NL
        b.ne    9f
        ldr     x12, [x0, #HDR7_TROWS]
        mov     x13, #0
6:      add     x9, x0, #HDR7_HOFF
        ldr     w14, [x9, x13, lsl #2]
        add     x9, x0, #HDR7_HSIZE
        ldr     w16, [x9, x13, lsl #2]
        cbz     w16, 9f
        add     x14, x14, x16
        cmp     x14, x12
        b.hi    9f
        add     x13, x13, #1
        cmp     x13, #16
        b.lo    6b
8:      tbz     w11, #2, 81f                    // QSA: the shapes the code assumes,
        add     x9, x0, #HDR7_QSA               // a budget of whole blocks
        ldp     w12, w13, [x9]
        cmp     w12, #QSA_H
        b.ne    9f
        cmp     w13, #QSA_D
        b.ne    9f
        ldp     w12, w13, [x9, #8]
        cmp     w13, #QSA_B
        b.ne    9f
        cbz     w12, 9f
        tst     w12, #(QSA_B - 1)
        b.ne    9f
        cmp     w12, #(1 << 16)
        b.hi    9f
81:     ADR_L   x9, g_ctx
        mov     x10, #1
        str     x10, [x9, #CTX_IS_Q4]
        str     x15, [x9, #CTX_HC_LR]
        str     x11, [x9, #CTX_Q4F]
        mov     w10, #WT_Q6_0                   // the dense rows' types: Q8_0, or with
        tst     w11, #Q4F_D6                    // 6-bit codes in the repacked copy,
        csel    w10, w10, wzr, ne               // or 5-bit ones, kind by kind
        mov     w12, #WT_Q5_0
        ADR_L   x9, g_dense_wt
        tst     w11, #Q4F_D5P
        csel    w13, w12, w10, ne
        str     w13, [x9, #(4 * WTI_PROJ)]
        tst     w11, #Q4F_D5M
        csel    w13, w12, w10, ne
        str     w13, [x9, #(4 * WTI_MIX)]
        tst     w11, #Q4F_D5S
        csel    w13, w12, w10, ne
        str     w13, [x9, #(4 * WTI_SH)]
        tst     w11, #Q4F_D5O
        csel    w13, w12, w10, ne
        str     w13, [x9, #(4 * WTI_O)]
        ldr     q0, [x9]
        ADR_L   x9, g_wt
        str     q0, [x9]
        ADR_L   x9, g_ctx
        ldr     x10, [x0, #HDR7_DESC]
        add     x10, x10, x0
        str     x10, [x9, #CTX_DESC7]
        ADR_L   x9, g_tok_flags
        ldr     w10, [x0, #HDR6_TOKF]
        str     w10, [x9]
        mov     w0, #0
        ret
9:      mov     w0, #1
        ret

// int64 q4_ple_open(const char *path x0) -> x0 = 0, or -1: maps the n-gram
// table (the file of the size the model was converted with), CTX_PLE_TAB =
// its rows; the reads are random (MADV_RANDOM: no read-ahead).
q4_ple_open:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        bl      sys_open_ro
        cmp     x0, #0
        b.lt    9f
        mov     x20, x0
        bl      sys_fstat_size
        mov     x21, x0
        ldr     x22, [x19, #CTX_MMAP_BASE]
        ldr     x9, [x22, #HDR7_TSIZE]
        cmp     x21, x9
        b.ne    8f
        ldr     x9, [x22, #HDR7_TROWS]          // the rows inside it
        mov     x10, #72
        ldr     x11, [x22, #HDR7_TOFF]
        madd    x9, x9, x10, x11
        cmp     x9, x21
        b.hi    8f
        mov     x0, x21
        mov     x1, x20
        bl      sys_mmap_file
        cmn     x0, #4096
        b.hi    8f
        ldr     x9, [x22, #HDR7_TOFF]
        add     x9, x0, x9
        str     x9, [x19, #CTX_PLE_TAB]
        mov     x1, x21
        mov     x2, #MADV_RANDOM
        bl      sys_madvise
        mov     x0, x20
        bl      sys_close
        mov     x0, #0
        b       10f
8:      mov     x0, x20
        bl      sys_close
9:      mov     x0, #-1
10:     ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q4_streams(uint64 pos x0): every stream = buf_x (the embedding row);
// at position 0 the PLE context is the eos and its ring is zero. Leaf.
q4_streams:
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_BUF_X]
        ldr     x2, [x9, #CTX_BUF_H]
        ldr     x3, [x9, #CTX_DIM]
        lsl     x4, x3, #2                      // stream bytes
        mov     x5, #0
1:      add     x6, x1, x5
        ldp     q0, q1, [x6]
        add     x6, x2, x5
        stp     q0, q1, [x6]
        add     x6, x6, x4
        stp     q0, q1, [x6]
        add     x6, x6, x4
        stp     q0, q1, [x6]
        add     x6, x6, x4
        stp     q0, q1, [x6]
        add     x5, x5, #32
        cmp     x5, x4
        b.lo    1b
        cbnz    x0, 3f
        ldr     x10, [x9, #CTX_MMAP_BASE]
        ldr     w10, [x10, #(HDR7_PLE + 16)]    // eos
        add     x11, x9, #CTX_PLE_CTX
        stp     w10, w10, [x11]
        ldr     x1, [x9, #CTX_BUF_RING]
        mov     x2, #(PLE_RING * HC * 4)
        mul     x2, x2, x3
        cbz     x1, 3f
2:      stp     xzr, xzr, [x1], #16
        subs    x2, x2, #16
        b.ne    2b
3:      ret

// void q4_mix(const uint64 *slots x0, float *out x1, uint64 inject x2):
// the gated residual of the norm, down and up file offsets at slots: out =
// the block's input from buf_h; with inject, the streams' weights 2 sigmoid
// (r[lr + s] / 4) at buf_hr + 4 lr (q4_add). buf_hn = the normalized
// streams, buf_hg = the gate's logits.
q4_mix:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        ldr     x23, [x19, #CTX_MMAP_BASE]
        ldr     x24, [x19, #CTX_DIM]
        MPROF   40                              // decode: up to the mixer (the adds)
        ldr     x9, [x20]                       // the streams' RMSNorm, a stream
        add     x9, x9, x23                     // an item of the pool
        ADR_L   x10, q4_mxp
        stp     x9, x21, [x10]
        ADR_L   x0, q4_norm_item
        mov     x1, #HC
        bl      tp_for
        MPROF   41                              // decode: the mixer's norms
        ldr     x0, [x20, #8]                   // r = down . Hn
        add     x0, x0, x23
        ldr     x1, [x19, #CTX_BUF_HN]
        ldr     x2, [x19, #CTX_BUF_HR]
        ldr     x3, [x19, #CTX_HC_LR]
        add     x3, x3, x22, lsl #2             // + HC inject rows
        lsl     x4, x24, #2
        SET_KTAB0Q4
        bl      tp_matmul
        MPROF   42                              // decode: the mixer's down
        ldr     x0, [x19, #CTX_BUF_HR]
        ldr     x1, [x19, #CTX_HC_LR]
        mov     x2, x22
        bl      q4_lo
        MPROF   43                              // decode: its SiLU and sigmoids
        ldr     x0, [x20, #16]                  // the gate's logits = up . silu(r)
        add     x0, x0, x23
        ldr     x1, [x19, #CTX_BUF_HR]
        ldr     x2, [x19, #CTX_BUF_HG]
        lsl     x3, x24, #2
        ldr     x4, [x19, #CTX_HC_LR]
        SET_KTAB0Q4
        bl      tp_matmul
        MPROF   44                              // decode: the mixer's up
        ADR_L   x0, q4_mmean_item               // the gated mean, 256 values an
        add     x1, x24, #255                   // item of the pool
        lsr     x1, x1, #8
        bl      tp_for
        MPROF   45                              // decode: its gated mean
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret


// void q4_lo(float *r x0, uint64 lr x1, uint64 inject x2): r[i] = silu(r[i] /
// HC) for i < lr; then with inject r[lr + s] = 2 sigmoid(r[lr + s] / HC).
// Leaf, clobbers x0-x2, x9, v0-v31.
q4_lo:
        EXP_CONSTS
        fmov    v8.4s, #0.25
1:      ldr     q16, [x0]
        fmul    v16.4s, v16.4s, v8.4s
        SIGMOID v16, v7
        fmul    v7.4s, v7.4s, v16.4s
        str     q7, [x0], #16
        subs    x1, x1, #4
        b.ne    1b
        cbz     x2, 2f
        ldr     q16, [x0]
        fmul    v16.4s, v16.4s, v8.4s
        SIGMOID v16, v7
        fadd    v7.4s, v7.4s, v7.4s
        str     q7, [x0]
2:      ret

// void q4_mean(float *out x0, const float *g x1, const float *hn x2, uint64
// dim x3): out[i] = the mean over the streams s of sigmoid(g[s][i]) hn[s][i].
// q4_mean_n: the same for i < n x4 (a multiple of 4), the streams dim apart.
// Leaf, clobbers x0-x14, v0-v31.
q4_mean:
        mov     x4, x3
q4_mean_n:
        EXP_CONSTS
        fmov    v8.4s, #0.25
        lsl     x9, x4, #2                      // bytes of the n values
        lsl     x4, x3, #2
        add     x5, x1, x4
        add     x6, x5, x4
        add     x7, x6, x4
        add     x10, x2, x4
        add     x11, x10, x4
        add     x12, x11, x4
        mov     x13, #0
1:      add     x14, x13, #256                  // eight rows in pieces of n values:
        .irp    p, 1, 5, 6, 7, 2, 10, 11, 12    // too short for the core's own
        prfm    pldl1keep, [x\p, x14]           // prefetches
        .endr
        ldr     q16, [x1, x13]
        SIGMOID v16, v7
        ldr     q17, [x2, x13]
        fmul    v9.4s, v7.4s, v17.4s
        .irp    p, 5, 6, 7
        ldr     q16, [x\p, x13]
        SIGMOID v16, v7
        .if \p == 5
        ldr     q17, [x10, x13]
        .elseif \p == 6
        ldr     q17, [x11, x13]
        .else
        ldr     q17, [x12, x13]
        .endif
        fmla    v9.4s, v7.4s, v17.4s
        .endr
        fmul    v9.4s, v9.4s, v8.4s
        str     q9, [x0, x13]
        add     x13, x13, #16
        cmp     x13, x9
        b.lo    1b
        ret

// void q4_norm_item(uint64 s x0): q4_mix's RMSNorm of stream s of buf_h into
// buf_hn, by its norm's weights (q4_mxp)
q4_norm_item:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x12, g_ctx
        ldr     x3, [x12, #CTX_DIM]
        mul     x10, x0, x3
        lsl     x10, x10, #2
        ldr     x0, [x12, #CTX_BUF_HN]
        add     x0, x0, x10
        ldr     x1, [x12, #CTX_BUF_H]
        add     x1, x1, x10
        ADR_L   x9, q4_mxp
        ldr     x2, [x9]
        add     x2, x2, x10
        ldr     s0, [x12, #CTX_RMS_EPS]
        bl      rmsnorm
        ldp     x29, x30, [sp], #16
        ret

// void q4_mmean_item(uint64 i x0): q4_mix's gated mean of values 256 i ..
// 256 i + 255 (q4_mxp: its output). Leaf (tail call).
q4_mmean_item:
        ADR_L   x12, g_ctx
        ldr     x3, [x12, #CTX_DIM]
        lsl     x10, x0, #8                     // the first value
        sub     x4, x3, x10
        mov     x9, #256
        cmp     x4, x9
        csel    x4, x4, x9, lo                  // values
        ADR_L   x9, q4_mxp
        ldr     x0, [x9, #8]
        add     x0, x0, x10, lsl #2
        ldr     x1, [x12, #CTX_BUF_HG]
        add     x1, x1, x10, lsl #2
        ldr     x2, [x12, #CTX_BUF_HN]
        add     x2, x2, x10, lsl #2
        b       q4_mean_n

// void q4_add_item(uint64 s x0): stream s of buf_h += w_s y (q4_add). Leaf
// (tail call).
q4_add_item:
        ADR_L   x12, g_ctx
        ldr     x2, [x12, #CTX_DIM]
        mul     x9, x0, x2
        ldr     x10, [x12, #CTX_BUF_HR]
        ldr     x11, [x12, #CTX_HC_LR]
        add     x10, x10, x11, lsl #2
        ldr     s0, [x10, x0, lsl #2]
        ldr     x0, [x12, #CTX_BUF_H]
        add     x0, x0, x9, lsl #2
        ADR_L   x1, q4_mxp
        ldr     x1, [x1, #16]
        b       moe_axpy

// void q4_add(const float *y x0): stream s of buf_h += w_s y, the weights of
// the last q4_mix with inject (buf_hr + 4 lr); a stream an item of the pool.
q4_add:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, q4_mxp
        str     x0, [x9, #16]
        ADR_L   x0, q4_add_item
        mov     x1, #HC
        bl      tp_for
        ldp     x29, x30, [sp], #16
        ret

// void q4_pre(uint64 layer x0, uint32 token w1, uint64 pos x2): PLE when
// it is the PLE layer, then the attention mixer's input into buf_xb.
q4_pre:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, g_ctx
        mov     x20, x0
        ldr     x9, [x19, #CTX_Q4F]
        tbz     x9, #1, 1f                      // Q4F_PLE
        ldr     x9, [x19, #CTX_MMAP_BASE]
        ldr     w9, [x9, #HDR7_PLE]
        cmp     x20, x9
        b.ne    1f
        mov     w0, w1
        mov     x1, x2
        bl      q4_ple
        MPROF   31                              // decode: PLE
1:      ldr     x0, [x19, #CTX_DESC7]
        add     x0, x0, x20, lsl #7
        ldr     x1, [x19, #CTX_BUF_XB]
        mov     x2, #1
        bl      q4_mix
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void q4_pre_mlp(uint64 layer x0): the MLP mixer's input into buf_xb, and
// buf_x = 0 for the experts' sum (q35_shared, moe_ffn add into it).
q4_pre_mlp:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_DESC7]
        add     x0, x9, x0, lsl #7
        add     x0, x0, #D7_FNORM
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_BUF_XB]
        mov     x2, #1
        bl      q4_mix
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_X]
        ldr     x1, [x9, #CTX_DIM]
1:      stp     xzr, xzr, [x0], #16
        subs    x1, x1, #4
        b.ne    1b
        ldp     x29, x30, [sp], #16
        ret

// void q4_final(void): the final mixer's output into buf_x (for the LM head)
q4_final:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_MMAP_BASE]
        add     x0, x0, #HDR7_FIN
        ldr     x1, [x9, #CTX_BUF_X]
        mov     x2, #0
        bl      q4_mix
        ldp     x29, x30, [sp], #16
        ret

// void q4_ple(uint32 token w0, uint64 pos x1): PLE on buf_h for the token at
// pos (see the top of the file); the context of the next token after it.
        .equ    PF_G, 96                        // the 4 streams' gates (f32)
        .equ    PF_SIZE, 112
q4_ple:
        stp     x29, x30, [sp, #-PF_SIZE]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     w20, w0                         // token
        mov     x21, x1                         // pos
        ldr     x22, [x19, #CTX_MMAP_BASE]      // the header
        ldr     x23, [x19, #CTX_DIM]
        ldr     x9, [x19, #CTX_DESC7]
        ldr     w10, [x22, #HDR7_PLE]
        add     x24, x9, x10, lsl #7            // the PLE layer's v7 descriptor
        // the n-gram context: the token, E1, E2 (q4_streams set them at pos 0)
        add     x9, x19, #CTX_PLE_CTX
        ldp     w10, w11, [x9]
        ldr     w12, [x22, #(HDR7_PLE + 16)]    // eos
        cmp     w20, w12                        // the next token's: the token,
        csel    w13, w12, w10, eq               // then E1 unless the token is eos
        stp     w20, w13, [x9]
        mov     w0, w20
        mov     w1, w10
        mov     w2, w11
        ldr     x3, [x19, #CTX_BUF_PE]
        bl      q4_e                            // e = the 16 rows' values
        ldr     x0, [x24, #D7_PK]               // key = Wk e into buf_hg
        add     x0, x0, x22
        ldr     x1, [x19, #CTX_BUF_PE]
        ldr     x2, [x19, #CTX_BUF_HG]
        lsl     x3, x23, #2
        mov     x4, x23
        bl      q4_mv
        ldr     x0, [x24, #D7_PV]               // value = Wv e after e
        add     x0, x0, x22
        ldr     x1, [x19, #CTX_BUF_PE]
        add     x2, x1, x23, lsl #2
        mov     x3, x23
        mov     x4, x23
        bl      q4_mv
        mov     x25, #0                         // the norms of the key and the
3:      mul     x26, x25, x23                   // streams, per stream
        lsl     x26, x26, #2
        ldr     x0, [x19, #CTX_BUF_HG]
        add     x0, x0, x26
        mov     x1, x0
        ldr     x2, [x24, #D7_PNK]
        add     x2, x2, x22
        add     x2, x2, x26
        mov     x3, x23
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x0, [x19, #CTX_BUF_HN]
        add     x0, x0, x26
        ldr     x1, [x19, #CTX_BUF_H]
        add     x1, x1, x26
        ldr     x2, [x24, #D7_PNQ]
        add     x2, x2, x22
        add     x2, x2, x26
        mov     x3, x23
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x25, x25, #1
        cmp     x25, #HC
        b.lo    3b
        ldr     x0, [x19, #CTX_BUF_HG]
        ldr     x1, [x19, #CTX_BUF_HN]
        add     x2, sp, #PF_G
        bl      q4_gates
        // g v per stream after e and v, normalized into the ring's slot pos
        ldr     x27, [x19, #CTX_BUF_PE]
        add     x27, x27, x23, lsl #3           // g v [HC][dim]
        mov     x9, #PLE_RING
        udiv    x10, x21, x9
        msub    x28, x10, x9, x21               // slot of pos
        mov     x25, #0
4:      mul     x26, x25, x23
        lsl     x26, x26, #2
        add     x0, x27, x26
        ldr     x1, [x19, #CTX_BUF_PE]
        add     x1, x1, x23, lsl #2             // v
        add     x9, sp, #PF_G
        ldr     s0, [x9, x25, lsl #2]
        mov     x2, x23
        bl      q4_scale
        ldr     x0, [x19, #CTX_BUF_RING]
        mul     x9, x28, x23
        add     x0, x0, x9, lsl #4              // slot x HC x dim floats
        add     x0, x0, x26
        add     x1, x27, x26
        ldr     x2, [x24, #D7_PNC]
        add     x2, x2, x22
        add     x2, x2, x26
        mov     x3, x23
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x25, x25, #1
        cmp     x25, #HC
        b.lo    4b
        // buf_h += g v + silu(the taps over the ring's slots pos - 9, - 6, - 3, 0)
        mov     x9, #PLE_RING
        add     x10, x21, #1
        udiv    x11, x10, x9
        msub    x0, x11, x9, x10                // (pos - 9) mod 10
        add     x10, x21, #4
        udiv    x11, x10, x9
        msub    x1, x11, x9, x10                // (pos - 6) mod 10
        add     x10, x21, #7
        udiv    x11, x10, x9
        msub    x2, x11, x9, x10                // (pos - 3) mod 10
        mov     x3, x28
        ldr     x4, [x19, #CTX_BUF_RING]
        lsl     x5, x23, #4                     // a slot's bytes (HC x dim floats)
        madd    x0, x0, x5, x4
        madd    x1, x1, x5, x4
        madd    x2, x2, x5, x4
        madd    x3, x3, x5, x4
        ldr     x4, [x24, #D7_PTAPS]
        add     x4, x4, x22
        mov     x5, x27
        ldr     x6, [x19, #CTX_BUF_H]
        lsl     x7, x23, #2                     // HC x dim channels
        bl      q4_conv
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #PF_SIZE
        ret

// void q4_gates(const float *key x0, const float *q x1, float *g x2): per
// stream s of the normalized key and streams g[s] = sigmoid(sign(d)
// sqrt(max(|d|, 1e-6))), d = key_s . q_s / sqrt(dim).
q4_gates:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADR_L   x9, g_ctx
        ldr     x22, [x9, #CTX_DIM]
        mov     x23, #0
1:      mul     x9, x23, x22
        add     x0, x19, x9, lsl #2
        add     x1, x20, x9, lsl #2
        mov     x2, x22
        bl      moe_dot
        fcvt    d0, s0
        ucvtf   d1, x22
        fsqrt   d1, d1
        fdiv    d0, d0, d1
        fabs    d1, d0
        ADR_L   x9, q4_consts
        ldr     d2, [x9]                        // 1e-6
        fmax    d1, d1, d2
        fsqrt   d1, d1
        fneg    d2, d1
        fcmp    d0, #0.0
        fcsel   d0, d2, d1, lt
        fneg    d0, d0                          // 1 / (1 + exp(-x))
        ldr     d1, [x9, #8]                    // 700
        fmin    d0, d0, d1
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fdiv    d0, d1, d0
        fcvt    s0, d0
        str     s0, [x21, x23, lsl #2]
        add     x23, x23, #1
        cmp     x23, #HC
        b.lo    1b
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void q4_e(uint32 token w0, uint32 e1 w1, uint32 e2 w2, float *e x3): the
// 16 table rows of the n-gram context (the token, the one before, the one
// before that, eos where cut) as the token's 2048 values e.
q4_e:
        stp     x29, x30, [sp, #-176]!
        stp     x19, x20, [sp, #16]
        mov     x20, x3
        add     x3, sp, #32
        bl      q4_e_rows
        mov     x19, #0
2:      add     x12, sp, #32
        ldr     x0, [x12, x19, lsl #3]
        add     x1, x20, x19, lsl #9
        bl      q4_row
        add     x19, x19, #1
        cmp     x19, #16
        b.lo    2b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #176
        ret

// void q4_e_rows(uint32 token w0, uint32 E1 w1, uint32 E2 w2, uint64 *rows x3):
// the 16 table rows of q4_e (8 heads of the bigram's hash, 8 of the trigram's).
// Leaf.
q4_e_rows:
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_MMAP_BASE]
        ldr     x13, [x9, #HDR7_MULT]
        ldr     x14, [x9, #(HDR7_MULT + 8)]
        ldr     x15, [x9, #(HDR7_MULT + 16)]
        mov     w0, w0
        mul     x16, x0, x13
        mov     w1, w1
        mul     x17, x1, x14
        eor     x16, x16, x17                   // bigrams
        mov     w2, w2
        mul     x17, x2, x15
        eor     x17, x17, x16                   // trigrams
        mov     x10, #0                         // head
1:      cmp     x10, #8
        csel    x11, x16, x17, lo
        add     x12, x9, #HDR7_HSIZE
        ldr     w12, [x12, x10, lsl #2]
        udiv    x13, x11, x12
        msub    x13, x13, x12, x11
        add     x12, x9, #HDR7_HOFF
        ldr     w12, [x12, x10, lsl #2]
        add     x13, x13, x12
        str     x13, [x3, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #16
        b.lo    1b
        ret

// ---- the asker -------------------------------------------------------------
// A token's 16 rows lie on as many pages of the n-gram table, and those of a
// new text are on the disk. MADV_WILLNEED starts a page's read and returns, but
// each call costs its thread 13 us on an A76, and 58 while the eMMC's queue is
// full. So the main thread only writes down the token, and a thread on a CPU
// that the pool leaves (the A55 of a mask like 0-7) makes the calls: one keeps
// the eMMC at its 17,000 pages a second. Without such a CPU it runs where the
// kernel puts it and asks for the prompts' rows alone; decode's are asked for
// by the thread that calls. In an idle server it also reads the embedding.
        .equ    Q4ASK_LOG,   6                  // tokens the ring holds (log2)
        .equ    Q4ASK_PIECE, 131072             // of the embedding at a time
        .equ    Q4ASK_STACK, 4096

// void q4_ple_prefetch(uint32 token w0): decode, before the first layer: the
// pages of the 16 table rows that this token's PLE (q4_ple, on its layer)
// will read are asked for at once, so the random reads of the n-gram table run
// while the first layers do instead of one after the other inside q4_row.
q4_ple_prefetch:
        ADR_L   x9, g_ctx
        add     x9, x9, #CTX_PLE_CTX            // the context of this token
        ldp     w1, w2, [x9]

// void q4_ple_ask(uint32 token w0, uint32 before w1, uint32 before2 w2): the
// same for a token after those two (before2 is cut when the token before is
// eos): --mtp-spec asks for the rows of a pass's tokens as each is known,
// while the MTP block makes the drafts after it (the PLE layer is the second:
// asked for at the pass's start, reads from the eMMC are waited for there).
// The token's row of the embedding comes first: the MTP block reads it next,
// and if it is on the disk as well, it would wait there behind the 16.
q4_ple_ask:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_Q4F]
        tbz     x10, #1, 9f                     // Q4F_PLE
        ldr     x10, [x9, #CTX_PLE_TAB]
        cbz     x10, 9f
        ldr     x9, [x9, #CTX_MMAP_BASE]
        ldr     w9, [x9, #(HDR7_PLE + 16)]      // eos
        cmp     w1, w9
        csel    w21, w9, w2, eq
        mov     w19, w0
        mov     w20, w1
        str     w0, [sp, #40]
        add     x0, sp, #40
        mov     x1, #0
        mov     x2, #1
        bl      emb_ask
        bl      q4_ask_start
        cmp     x0, #2
        b.ne    5f
        ADR_L   x9, q4ask_post
        ldr     w10, [x9]                       // (written here alone)
        ADR_L   x11, q4ask_took
        ldar    w11, [x11]
        sub     w11, w10, w11
        cmp     w11, #(1 << (Q4ASK_LOG - 1))
        b.hs    5f                              // half full: the disk is behind
        ubfiz   x11, x10, #4, #Q4ASK_LOG
        ADR_L   x12, q4ask_ring
        add     x12, x12, x11
        stp     w19, w20, [x12]
        str     w21, [x12, #8]
        add     w10, w10, #1
        stlr    w10, [x9]
        bl      q4_ask_wake
        b       9f
5:      mov     w0, w19
        mov     w1, w20
        mov     w2, w21
        bl      q4_ask_rows
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q4_pf_ple_prefetch(const uint32 *toks x0, uint64 n x1, uint64 start
// x2): before a prompt's first layer, the asker gets the tokens start .. n - 1
// whose PLE will read the n-gram table. Their random reads from the eMMC then
// queue up together and run behind the layers before the PLE layer, where
// q4_pf_ple finds them in the page cache; a full queue blocks the asker, not
// the prompt. What it had left of the last prompt is dropped.
q4_pf_ple_prefetch:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_Q4F]
        tbz     x10, #1, 9f                     // Q4F_PLE
        ldr     x10, [x9, #CTX_PLE_TAB]
        cbz     x10, 9f
        cbz     x0, 9f
        cmp     x2, x1
        b.hs    9f
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        bl      q4_ask_start
        cbz     x0, 9f                          // no thread: not asked for
        ADR_L   x9, q4ask_job
        stlr    xzr, [x9]
        str     x19, [x9, #8]
        orr     x10, x21, x20, lsl #32          // the end << 32 | the next one
        stlr    x10, [x9]
        bl      q4_ask_wake
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void emb_warm(void): --serve, v6 and v7: the asker reads the embedding (540
// MB) into the page cache while it has nothing else to do, if that leaves
// EMB_SPARE bytes available. A word that is used for the first time then does
// not wait for the disk.
        .equ EMB_SPARE, 1 << 30
emb_warm:
        stp     x19, x30, [sp, #-16]!
        bl      q4_ask_start
        cbz     x0, 9f
        bl      npu_mem_avail
        mov     x19, x0
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_EMB_PTR]
        ldr     x1, [x9, #CTX_VOCAB_SIZE]
        ADR_L   x9, g_emb_rs
        ldr     x9, [x9]
        madd    x1, x1, x9, x0
        and     x0, x0, #~4095
        sub     x9, x1, x0
        mov     x10, #EMB_SPARE
        add     x9, x9, x10
        cmp     x19, x9                         // (0: MemAvailable is not known)
        b.lo    9f
        ADR_L   x9, q4ask_emb
        str     x0, [x9], #8
        stlr    x1, [x9]                        // its end: the asker may start
        bl      q4_ask_wake
9:      ldp     x19, x30, [sp], #16
        ret

// void q4_ask_wake(void): there is work for the asker. x0-x3, x8.
q4_ask_wake:
        ADR_L   x0, q4ask_gen
        mov     w1, #1
        ldaddal w1, w2, [x0]
        dmb     ish                             // before the read of q4ask_idle
        ADR_L   x1, q4ask_idle
        ldr     w1, [x1]
        cbz     w1, 1f
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        SYSCALL SYS_futex
1:      ret

// uint64 q4_ask_start(void) -> x0: 2 the asker runs, on CPUs without a thread
// of the pool, 1 it runs where the kernel puts it, 0 there is none. The first
// call starts it (after tp_init; the main thread's calls only).
q4_ask_start:
        ADR_L   x9, q4ask_up
        ldr     x0, [x9]
        cbz     x0, 1f
        sub     x0, x0, #1
        ret
1:      ADR_L   x9, tp_cpu_list                 // the CPUs without a thread of
        ADR_L   x10, tp_cpu_count               // the pool, else all of the mask
        ldr     x10, [x10]
        ADR_L   x11, tp_n_threads
        ldr     x11, [x11]
        mov     x12, #0
        mov     x13, #0
        mov     x14, #0
2:      cmp     x14, x10
        b.hs    3f
        ldrb    w15, [x9, x14]
        mov     x16, #1
        lsl     x16, x16, x15
        orr     x13, x13, x16
        cmp     x14, x11
        csel    x16, x16, xzr, hs
        orr     x12, x12, x16
        add     x14, x14, #1
        b       2b
3:      cmp     x12, #0
        csel    x13, x12, x13, ne
        cset    x12, ne
        add     x12, x12, #1                    // 2, or 1
        ADR_L   x9, q4ask_mask
        str     x13, [x9]
        ADR_L   x1, q4ask_stack
        add     x1, x1, #Q4ASK_STACK            // the top of its stack
        mov     x0, #(CLONE_THREAD_FLAGS & 0xffff)
        movk    x0, #(CLONE_THREAD_FLAGS >> 16), lsl #16
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        SYSCALL SYS_clone
        cbz     x0, q4_asker                    // the child, on its stack
        cmp     x0, #0
        csel    x0, xzr, x12, lt
        add     x9, x0, #1
        ADR_L   x10, q4ask_up
        str     x9, [x10]
        ret

// The asker: a token of decode's ring, else one of the prompt, else a piece of
// the embedding, else asleep on q4ask_gen. It never returns.
q4_asker:
        mov     x0, #0                          // off the CPU it was born on
        mov     x1, #8
        ADR_L   x2, q4ask_mask
        SYSCALL SYS_sched_setaffinity
        ADR_L   x19, q4ask_gen
1:      ldar    w20, [x19]                      // before the looks below
2:      ADR_L   x21, q4ask_took
        ldr     w22, [x21]                      // (written here alone)
        ADR_L   x9, q4ask_post
        ldar    w9, [x9]
        cmp     w22, w9
        b.eq    3f
        ubfiz   x9, x22, #4, #Q4ASK_LOG
        ADR_L   x10, q4ask_ring
        add     x10, x10, x9
        ldp     w0, w1, [x10]
        ldr     w2, [x10, #8]
        bl      q4_ask_rows
        add     w22, w22, #1
        stlr    w22, [x21]
        b       2b
3:      ADR_L   x9, q4ask_job
        ldar    x10, [x9]
        lsr     x11, x10, #32
        cmp     w10, w11
        b.hs    4f
        ldr     x0, [x9, #8]
        add     x11, x10, #1
        mov     x12, x10
        casal   x12, x11, [x9]
        cmp     x12, x10
        b.ne    3b                              // another prompt came
        mov     w1, w10
        bl      q4_ctx_at
        bl      q4_ask_rows
        b       2b
4:      ADR_L   x21, q4ask_emb
        add     x9, x21, #8
        ldar    x9, [x9]                        // the end, before the next byte
        ldr     x0, [x21]
        cmp     x0, x9
        b.hs    5f
        add     x22, x0, #Q4ASK_PIECE
        cmp     x22, x9
        csel    x22, x22, x9, lo
        sub     x1, x22, x0
        mov     x2, #MADV_WILLNEED
        bl      sys_madvise
        ldurb   w9, [x22, #-1]                  // here once it has been read
        str     x22, [x21]
        b       2b
5:      ADR_L   x21, q4ask_idle
        mov     w9, #1
        str     w9, [x21]
        dmb     ish                             // before the read of q4ask_gen
        ldr     w9, [x19]
        cmp     w9, w20
        b.ne    6f
        mov     x0, x19
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w20
        mov     x3, #0
        SYSCALL SYS_futex
6:      str     wzr, [x21]
        b       1b

// void q4_ask_rows(uint32 token w0, uint32 E1 w1, uint32 E2 w2): the pages of
// q4_e's 16 rows asked for
q4_ask_rows:
        stp     x29, x30, [sp, #-160]!
        stp     x19, x20, [sp, #16]
        add     x3, sp, #32
        bl      q4_e_rows
        ADR_L   x9, g_ctx
        ldr     x20, [x9, #CTX_PLE_TAB]
        mov     x19, #0
1:      add     x9, sp, #32
        ldr     x0, [x9, x19, lsl #3]
        mov     x10, #72
        madd    x0, x0, x10, x20                // the row's bytes
        add     x1, x0, #72
        and     x0, x0, #~4095
        sub     x1, x1, x0
        mov     x2, #MADV_WILLNEED
        bl      sys_madvise
        add     x19, x19, #1
        cmp     x19, #16
        b.lo    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #160
        ret

// void q4_ple_bf16(void): the PLE layer's key and value projections (F32 in
// the file, BF16 in the GGUF they came from) as BF16 rows in memory of their
// own, if every value is exactly a BF16 (its low 16 bits 0): q4_mv and q4_bmm
// then read those rows (q4_bf16), half the bytes, widened back exactly, and
// the F32 pages leave the page cache (MADV_PAGEOUT). Else nothing changes.
q4_ple_bf16:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        ldr     x9, [x19, #CTX_Q4F]
        tbz     x9, #1, 9f                      // Q4F_PLE
        ldr     x20, [x19, #CTX_MMAP_BASE]
        ldr     x9, [x19, #CTX_DESC7]
        ldr     w10, [x20, #HDR7_PLE]
        add     x21, x9, x10, lsl #7            // the PLE layer's descriptor
        ldr     x22, [x19, #CTX_DIM]
        mul     x22, x22, x22                   // the value's values (dim x dim)
        lsl     x23, x22, #2                    // the key's (HC dim x dim)
        add     x0, x22, x23
        lsl     x0, x0, #1                      // their BF16 bytes
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    9f
        mov     x24, x0
        ldr     x0, [x21, #D7_PK]
        add     x0, x0, x20
        mov     x1, x24
        mov     x2, x23
        bl      f32_bf16_exact
        cbnz    x0, 8f
        ldr     x0, [x21, #D7_PV]
        add     x0, x0, x20
        add     x1, x24, x23, lsl #1
        mov     x2, x22
        bl      f32_bf16_exact
        cbnz    x0, 8f
        ADR_L   x9, q4_bf16
        ldr     x10, [x21, #D7_PK]
        add     x10, x10, x20
        stp     x10, x24, [x9]
        ldr     x10, [x21, #D7_PV]
        add     x10, x10, x20
        add     x11, x24, x23, lsl #1
        stp     x10, x11, [x9, #16]
        ldr     x0, [x21, #D7_PK]               // the F32 pages out of memory
        add     x0, x0, x20
        lsl     x1, x23, #2
        bl      q4_pageout
        ldr     x0, [x21, #D7_PV]
        add     x0, x0, x20
        lsl     x1, x22, #2
        bl      q4_pageout
        mov     x0, #2
        ADR_L   x1, q4bf_msg1
        bl      write_cstr
        add     x1, x22, x23                    // MiB
        lsr     x1, x1, #19
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, q4bf_msg2
        bl      write_cstr
        b       9f
8:      mov     x0, x24                         // not all exact: F32 as before
        add     x1, x22, x23
        lsl     x1, x1, #1
        bl      sys_munmap
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void q4_rows_bf16(void): F32 rows read for every token that are BF16 in
// the GGUF they came from, as BF16 rows in memory of their own, each kind
// only if every value of it is exactly a BF16: the layers' routers (F32
// [experts][dim]; q4_r16, R16: moe_ffn, moe_layer_batch), the DeltaNet
// layers' b and a rows (F32 [2 nvh][dim]; R16: dn_step, q35_prefill) and the
// indexer's query and key rows (F32 [QSA_H x QSA_D][dim], [QSA_D][dim]; pairs
// of q4_bf16 after PLE's: q4_mv, q4_bmm). Half the bytes, widened back
// exactly; the F32 pages of a converted kind leave the page cache.
        .equ    RB_PAIRS, 96                    // q4_bf16's pairs so far
        .equ    RB_PAIRS0, 104                  // before this call (PLE's)
        .equ    RB_KIND, 112                    // the kind of the pass (rb_pass)
        .equ    RB_DONE, 120                    // kinds converted: bit 0 routers,
                                                // 1 b and a, 2 the indexer
q4_rows_bf16:
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp                         // rb_index reads RB_PAIRS
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        ldr     x20, [x19, #CTX_MMAP_BASE]
        ldr     x21, [x19, #CTX_N_LAYERS]
        cmp     x21, #Q4R16_MAX
        b.hi    9f
        ldr     x22, [x19, #CTX_DIM]
        tst     x22, #31                        // moe_dot4_bf16: 32 values a step
        b.ne    9f
        ldr     x9, [x19, #CTX_N_EXP]
        tst     x9, #3                          // moe_rdot_item: four experts a
        b.ne    9f                              // step
        mul     x23, x9, x22                    // a router's values
        ldr     x9, [x19, #CTX_NVH]
        lsl     x9, x9, #1
        tst     x9, #3                          // dn_ba_item: four rows an item
        b.ne    9f
        mul     x24, x9, x22                    // b and a's values
        ADR_L   x9, q4_bf16                     // q4_bf16's pairs so far
        mov     x10, #0
0:      add     x11, x9, x10, lsl #4
        ldr     x11, [x11]
        cbz     x11, 1f
        add     x10, x10, #1
        b       0b
1:      stp     x10, x10, [sp, #RB_PAIRS]
        str     xzr, [sp, #RB_DONE]
        mov     x0, #(QSA_H * QSA_D + QSA_D)    // the indexer's values
        mul     x0, x0, x22
        add     x0, x0, x23
        add     x0, x0, x24
        mul     x0, x0, x21
        lsl     x28, x0, #1                     // BF16 bytes, at most
        mov     x0, x28
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    9f
        mov     x25, x0                         // the buffer
        mov     x26, x0                         // its next row
        mov     x0, #0                          // the routers, b and a, the
        bl      rb_pass                         // indexer's rows
        mov     x0, #1
        bl      rb_pass
        mov     x0, #2
        bl      rb_pass
        ldr     x9, [sp, #RB_DONE]
        cbnz    x9, 2f
        mov     x0, x25                         // none: the buffer back
        mov     x1, x28
        bl      sys_munmap
        b       9f
2:      mov     x0, #2
        ADR_L   x1, q4r16_msg1
        bl      write_cstr
        ldr     x9, [sp, #RB_DONE]
        and     x1, x9, #1
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, q4r16_msg2
        bl      write_cstr
        ldr     x9, [sp, #RB_DONE]
        ubfx    x1, x9, #1, #1
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, q4r16_msg3
        bl      write_cstr
        ldr     x9, [sp, #RB_DONE]
        ubfx    x1, x9, #2, #1
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, q4r16_msg4
        bl      write_cstr
        sub     x1, x26, x25                    // MiB
        lsr     x1, x1, #20
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, q4bf_msg2
        bl      write_cstr
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret

// rb_pass(kind x0: 0 the routers, 1 b and a, 2 the indexer's rows): q4_rows_
// bf16's pass over the layers for one kind (its registers and frame, x29):
// every layer's rows of the kind into x26 on; all exact: the kind's bit in
// RB_DONE and its F32 pages out, else its entries back to 0 and x26 back.
rb_pass:
        stp     x29, x30, [sp, #-32]!
        str     x26, [sp, #16]                  // x26 at the start
        str     x0, [x29, #RB_KIND]
        mov     x27, #0                         // layer
1:      mov     x0, #0                          // convert
        bl      rb_layer
        cbnz    x0, 7f
        add     x27, x27, #1
        cmp     x27, x21
        b.lo    1b
        mov     x27, #0                         // all exact: the pages out
2:      mov     x0, #1
        bl      rb_layer
        add     x27, x27, #1
        cmp     x27, x21
        b.lo    2b
        ldr     x9, [x29, #RB_KIND]
        mov     x10, #1
        lsl     x10, x10, x9
        ldr     x11, [x29, #RB_DONE]
        orr     x11, x11, x10
        str     x11, [x29, #RB_DONE]
        b       9f
7:      ldr     x26, [sp, #16]                  // not all exact: F32 as before
        ldr     x9, [x29, #RB_KIND]
        cmp     x9, #2
        b.eq    8f
        ADR_L   x10, q4_r16                     // the kind's entries of q4_r16
        add     x10, x10, x9, lsl #3            // (R16_ROUTER 0, R16_BA 8)
        mov     x11, #Q4R16_MAX
71:     str     xzr, [x10], #16
        subs    x11, x11, #1
        b.ne    71b
        b       9f
8:      ldr     x10, [x29, #RB_PAIRS0]          // q4_bf16 back to PLE's pairs
        ldr     x11, [x29, #RB_PAIRS]
        str     x10, [x29, #RB_PAIRS]
        ADR_L   x9, q4_bf16
        add     x9, x9, x10, lsl #4
81:     cmp     x10, x11
        b.hs    9f
        stp     xzr, xzr, [x9], #16
        add     x10, x10, #1
        b       81b
9:      ldp     x29, x30, [sp], #32
        ret

// rb_layer(out x0: 0 convert, 1 page out) -> x0 = 0, or 1 if a value is not
// exactly a BF16: rb_pass's step for layer x27 and the kind RB_KIND.
rb_layer:
        stp     x29, x30, [sp, #-48]!
        str     x0, [sp, #16]                   // out; [24] the entry, [32] values
        ldr     x9, [x29, #RB_KIND]
        cmp     x9, #1
        b.eq    2f
        b.hi    4f
        ldr     x9, [x19, #CTX_LAYER_STRIDE]    // the router
        ldr     x10, [x19, #CTX_LAYERS_PTR]
        madd    x10, x27, x9, x10
        ldr     x0, [x10, #D_ROUTER]
        add     x0, x0, x20
        mov     x2, x23
        mov     x3, #R16_ROUTER
        b       3f
2:      ldr     x9, [x19, #CTX_LAYER_STRIDE]    // b and a: DeltaNet layers
        ldr     x10, [x19, #CTX_LAYERS_PTR]
        madd    x10, x27, x9, x10
        ldr     x9, [x10, #D_KIND]
        cbnz    x9, 8f
        ldr     x0, [x10, #D_BA]
        add     x0, x0, x20
        mov     x2, x24
        mov     x3, #R16_BA
3:      ldr     x9, [sp, #16]
        cbz     x9, 31f
        lsl     x1, x2, #2                      // page out
        bl      q4_pageout
        b       8f
31:     stp     x3, x2, [sp, #24]
        mov     x1, x26
        bl      f32_bf16_exact
        cbnz    x0, 9f
        ldp     x3, x2, [sp, #24]
        ADR_L   x9, q4_r16
        add     x9, x9, x27, lsl #4
        str     x26, [x9, x3]
        add     x26, x26, x2, lsl #1
        b       8f
4:      ldr     x9, [sp, #16]                   // the indexer's
        cbz     x9, 5f
        ldr     x9, [x19, #CTX_DESC7]           // page out
        add     x9, x9, x27, lsl #7
        ldr     x10, [x9, #D7_IQ]
        ldr     x11, [x9, #D7_IK]
        cbz     x10, 8f
        cbz     x11, 8f
        add     x0, x10, x20
        mov     x1, #(QSA_H * QSA_D * 4)
        mul     x1, x1, x22
        bl      q4_pageout
        ldr     x9, [x19, #CTX_DESC7]
        add     x9, x9, x27, lsl #7
        ldr     x0, [x9, #D7_IK]
        add     x0, x0, x20
        mov     x1, #(QSA_D * 4)
        mul     x1, x1, x22
        bl      q4_pageout
        b       8f
5:      mov     x0, #D7_IQ
        bl      rb_index
        cbnz    x0, 9f
        mov     x0, #D7_IK
        bl      rb_index
        b       9f
8:      mov     x0, #0
9:      ldp     x29, x30, [sp], #48
        ret

// rb_index(descriptor offset x0: D7_IQ or D7_IK) -> x0 = 0, or 1 if a value
// is not exactly a BF16: rb_layer's step for layer x27's indexer rows at that
// offset of its v7 descriptor (none: nothing), into x26 on, as a pair of
// q4_bf16 (RB_PAIRS in q4_rows_bf16's frame, x29).
rb_index:
        stp     x29, x30, [sp, #-32]!
        ldr     x9, [x19, #CTX_DESC7]
        add     x9, x9, x27, lsl #7
        ldr     x10, [x9, #D7_IQ]
        ldr     x11, [x9, #D7_IK]
        cbz     x10, 8f                         // no indexer
        cbz     x11, 8f
        ldr     x12, [x9, x0]
        add     x12, x12, x20                   // the F32 rows
        cmp     x0, #D7_IQ
        mov     x2, #(QSA_H * QSA_D)
        mov     x9, #QSA_D
        csel    x2, x2, x9, eq
        mul     x2, x2, x22                     // their values
        stp     x12, x2, [sp, #16]
        mov     x0, x12
        mov     x1, x26
        bl      f32_bf16_exact
        cbnz    x0, 9f
        ldp     x12, x2, [sp, #16]
        ldr     x9, [x29, #RB_PAIRS]
        ADR_L   x10, q4_bf16
        add     x10, x10, x9, lsl #4
        stp     x12, x26, [x10]
        add     x9, x9, #1
        str     x9, [x29, #RB_PAIRS]
        add     x26, x26, x2, lsl #1
8:      mov     x0, #0
9:      ldp     x29, x30, [sp], #32
        ret

// void q4_pageout(void *p x0, uint64 bytes x1): MADV_PAGEOUT on the whole
// pages inside. Leaf (tail call).
q4_pageout:
        add     x1, x0, x1
        add     x0, x0, #4095
        and     x0, x0, #~4095
        and     x1, x1, #~4095
        cmp     x1, x0
        b.ls    9f
        sub     x1, x1, x0
        mov     x2, #MADV_PAGEOUT
        b       sys_madvise
9:      ret

// uint64 f32_bf16_exact(const float *src x0, uint16 *dst x1, uint64 n x2):
// the n values (a multiple of 16) as BF16, their high halves; x0 = 0 if
// every low half is 0 (each value exactly a BF16), else 1. Leaf.
f32_bf16_exact:
        movi    v7.16b, #0
1:      ld1     {v0.4s - v3.4s}, [x0], #64
        uzp1    v4.8h, v0.8h, v1.8h             // the low halves
        uzp1    v5.8h, v2.8h, v3.8h
        orr     v7.16b, v7.16b, v4.16b
        orr     v7.16b, v7.16b, v5.16b
        uzp2    v4.8h, v0.8h, v1.8h             // the high halves
        uzp2    v5.8h, v2.8h, v3.8h
        stp     q4, q5, [x1], #32
        subs    x2, x2, #16
        b.ne    1b
        umaxv   h7, v7.8h
        fmov    w0, s7
        cmp     w0, #0
        cset    x0, ne
        ret

// void q4_scale(float *out x0, const float *v x1, float w s0, uint64 n x2):
// out = w v (n a multiple of 4). Leaf.
q4_scale:
1:      ldr     q1, [x1], #16
        fmul    v1.4s, v1.4s, v0.s[0]
        str     q1, [x0], #16
        subs    x2, x2, #4
        b.ne    1b
        ret

// void q4_conv(const float *r0 x0, *r1 x1, *r2 x2, *r3 x3 (the ring's slots
// of the taps, oldest first), const float *taps x4 [4][n], const float *gv
// x5, float *h x6, uint64 n x7): h[c] += gv[c] + silu(sum_k taps[k][c]
// rk[c]). Leaf, clobbers x0-x10, v0-v31.
q4_conv:
        EXP_CONSTS
        lsl     x8, x7, #2                      // a tap row's bytes
        add     x9, x4, x8
        add     x10, x9, x8
        add     x8, x10, x8
1:      ldr     q16, [x0], #16
        ldr     q17, [x4], #16
        fmul    v16.4s, v16.4s, v17.4s
        ldr     q18, [x1], #16
        ldr     q17, [x9], #16
        fmla    v16.4s, v18.4s, v17.4s
        ldr     q18, [x2], #16
        ldr     q17, [x10], #16
        fmla    v16.4s, v18.4s, v17.4s
        ldr     q18, [x3], #16
        ldr     q17, [x8], #16
        fmla    v16.4s, v18.4s, v17.4s
        SIGMOID v16, v7
        fmul    v7.4s, v7.4s, v16.4s            // silu
        ldr     q17, [x5], #16
        fadd    v7.4s, v7.4s, v17.4s
        ldr     q18, [x6]
        fadd    v18.4s, v18.4s, v7.4s
        str     q18, [x6], #16
        subs    x7, x7, #4
        b.ne    1b
        ret

// void q4_row(uint64 row x0, float *out x1): the 128 values of a row of the
// n-gram table (IQ4_NL: per 32 values an fp16 scale and 16 bytes of codes,
// low nibbles the first 16 values). Leaf, clobbers x9-x11, v0-v31.
q4_row:
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_PLE_TAB]
        mov     x10, #72
        madd    x9, x0, x10, x9
        ADR_L   x10, iq4nl_kv
        ldr     q31, [x10]
        movi    v30.16b, #15
        mov     x11, #4
1:      ldr     h0, [x9]
        fcvt    s0, h0
        ldur    q1, [x9, #2]
        and     v2.16b, v1.16b, v30.16b
        ushr    v3.16b, v1.16b, #4
        tbl     v2.16b, {v31.16b}, v2.16b
        tbl     v3.16b, {v31.16b}, v3.16b
        sxtl    v4.8h, v2.8b
        sxtl2   v5.8h, v2.16b
        sxtl    v6.8h, v3.8b
        sxtl2   v7.8h, v3.16b
        sxtl    v16.4s, v4.4h
        sxtl2   v17.4s, v4.8h
        sxtl    v18.4s, v5.4h
        sxtl2   v19.4s, v5.8h
        sxtl    v20.4s, v6.4h
        sxtl2   v21.4s, v6.8h
        sxtl    v22.4s, v7.4h
        sxtl2   v23.4s, v7.8h
        .irp    r, 16, 17, 18, 19, 20, 21, 22, 23
        scvtf   v\r\().4s, v\r\().4s
        fmul    v\r\().4s, v\r\().4s, v0.s[0]
        .endr
        stp     q16, q17, [x1], #32
        stp     q18, q19, [x1], #32
        stp     q20, q21, [x1], #32
        stp     q22, q23, [x1], #32
        add     x9, x9, #18
        subs    x11, x11, #1
        b.ne    1b
        ret

// void q4_mv(const float *W x0, const float *x x1, float *out x2, uint64 M
// x3, uint64 K x4): out = W x for F32 rows (M a multiple of 64, K of 16), by
// the pool in items of 64 rows (moe_dot4).
q4_mv:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, q4_mvp
        stp     x0, x1, [x9, #MV_W]
        stp     x2, x4, [x9, #MV_O]
        Q4BF16  x0, x13                         // its BF16 rows, if any
        str     x13, [x9, #MV_W16]
        ADR_L   x0, q4_mv_item
        lsr     x1, x3, #6
        bl      tp_for
        ldp     x29, x30, [sp], #16
        ret

// void q4_mv_item(uint64 i x0): rows 64 i .. 64 i + 63 of q4_mv's matrix
q4_mv_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        ADR_L   x9, q4_mvp
        ldr     x19, [x9, #MV_K]
        ldr     x21, [x9, #MV_W16]
        cbnz    x21, 5f                         // BF16 rows
        lsl     x20, x19, #2                    // a row's bytes
        lsl     x10, x0, #6                     // first row
        ldr     x21, [x9, #MV_W]
        madd    x21, x10, x20, x21
        ldr     x22, [x9, #MV_O]
        add     x22, x22, x10, lsl #2
        mov     x23, #16
1:      ADR_L   x0, q4_mvp
        ldr     x0, [x0, #MV_X]
        mov     x1, x21
        add     x2, x1, x20
        add     x3, x2, x20
        add     x4, x3, x20
        mov     x5, x19
        mov     x6, x22
        mov     x7, #4
        bl      moe_dot4
        add     x21, x21, x20, lsl #2
        add     x22, x22, #16
        subs    x23, x23, #1
        b.ne    1b
9:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
5:      lsl     x20, x19, #1                    // BF16: a row's bytes
        lsl     x10, x0, #6
        madd    x0, x10, x20, x21
        ldp     x1, x2, [x9, #MV_X]
        add     x2, x2, x10, lsl #2
        mov     x3, x19
        mov     x4, #64
        mov     x5, #1
        mov     x6, #0
        mov     x7, #0
        bl      bf16_rows                       // moe_dot4's bits
        b       9b

// void q4_repack_layer(uint64 layer x0, int64 delta x1): the Q8_0 rows of
// the layer's two mixers into the repacked copy (moe_repack, as the v6
// matrices of the descriptor; in 6 or 5 bits by the header's flags: g_wt)
q4_repack_layer:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        ldr     x9, [x19, #CTX_DESC7]
        add     x20, x9, x0, lsl #7
        mov     x21, x1
        mov     x22, #0
1:      add     x9, x20, x22
        ldr     x0, [x9, #(D7_ANORM + 8)]       // down + inject: lr + HC rows of HC dim
        ldr     x9, [x19, #CTX_MMAP_BASE]
        add     x0, x0, x9
        add     x1, x0, x21
        ldr     x2, [x19, #CTX_HC_LR]
        add     x2, x2, #HC
        ldr     x3, [x19, #CTX_DIM]
        lsl     x3, x3, #2
        ADR_L   x9, g_wt
        ldr     w4, [x9, #(4 * WTI_MIX)]
        bl      moe_repack
        add     x9, x20, x22
        ldr     x0, [x9, #(D7_ANORM + 16)]      // up: HC dim rows of lr
        ldr     x9, [x19, #CTX_MMAP_BASE]
        add     x0, x0, x9
        add     x1, x0, x21
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        ldr     x3, [x19, #CTX_HC_LR]
        ADR_L   x9, g_wt
        ldr     w4, [x9, #(4 * WTI_MIX)]
        bl      moe_repack
        add     x22, x22, #(D7_FNORM - D7_ANORM)
        cmp     x22, #(2 * (D7_FNORM - D7_ANORM))
        b.lo    1b
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q4_repack_final(int64 delta x0): the final mixer's down and up rows
q4_repack_final:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, g_ctx
        mov     x20, x0
        ldr     x9, [x19, #CTX_MMAP_BASE]
        ldr     x0, [x9, #(HDR7_FIN + 8)]
        add     x0, x0, x9
        add     x1, x0, x20
        ldr     x2, [x19, #CTX_HC_LR]
        ldr     x3, [x19, #CTX_DIM]
        lsl     x3, x3, #2
        ADR_L   x9, g_wt
        ldr     w4, [x9, #(4 * WTI_MIX)]
        bl      moe_repack
        ldr     x9, [x19, #CTX_MMAP_BASE]
        ldr     x0, [x9, #(HDR7_FIN + 16)]
        add     x0, x0, x9
        add     x1, x0, x20
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        ldr     x3, [x19, #CTX_HC_LR]
        ADR_L   x9, g_wt
        ldr     w4, [x9, #(4 * WTI_MIX)]
        bl      moe_repack
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret


// ---------------------------------------------------------------------------
// The prompt (q35_prefill with an .asmbin v7): the streams of every token in
// buf_mh ([max_seq][HC][dim]); per pass the gated residuals as items of the
// pool and the batch kernels (the normalized streams and r, the low-rank
// values and the block's input into the q8b slots of the tokens), PLE in
// two steps (the normalized g v of every token of the pass, then the
// convolution of each token over them and the ring). The items make the same
// calls on the same data as the per-token path (q4_mix, q4_ple), so the
// prompt ends as after n transformer_forward calls.
// ---------------------------------------------------------------------------
        .equ    PP_NORM, 0                      // q4pp: the mixer's norm (pointer)
        .equ    PP_INJ, 8                       // its weights' rows, token 0 of the pass
        .equ    PP_ZBX, 16                      // 1: buf_bx rows = 0 (the MLP's sum)
        .equ    PP_HROW, 24                     // the streams of token 0 of the pass
        .equ    PP_B, 32                        // tokens of the pass
        .equ    PP_TOKS, 40                     // the prompt's IDs
        .equ    PP_POS0, 48                     // position of token 0 of the pass
        .equ    PP_W, 56                        // q4_bmm: matrix, x rows, out rows,
        .equ    PP_X, 64                        // K, M
        .equ    PP_O, 72
        .equ    PP_K, 80
        .equ    PP_M, 88
        .equ    PP_D7, 96                       // the PLE layer's v7 descriptor
        .equ    PP_NOQ, 104                     // 1: the mixer's items fill no q8b slots
        .equ    PP_RS, 112                      // bytes between the rows of r (buf_bhr)
        .equ    QM_FINE, 4                      // passes of fewer tokens: the mixer's
                                                // norms and mean in finer items
        .equ    QM_VALS, 512                    // values of a token in a mean item
        .equ    PP_W16, 120                     // q4_bmm: the matrix's BF16 rows, or 0
        .equ    PP_HW, 128                      // q4_hadd_item: the weights' rows, its token 0
        .equ    PP_G, 136                       // q4_pf_ple: the pass's first token of the
                                                // CPU's keys and values (q4_pe_item)
        .equ    PP_GN, 144                      // its tokens whose keys and values are
        .equ    PP_GROW, 152                    // the GPU's (q4_pg_item), their rows
        .global q4_pf_streams, q4_pf_mix, q4_pf_hadd, q4_pf_hy, q4_pf_ple, q4_pf_final
        .global q4_pf_mix_set, q4_hn_item, q4_lo_item, q4_mean_item
        .global q4_hn4, q4_meang, q4_pf_hy_pass
        .equ    PP_NPU, 176                     // q4_pf_ple: 1: the pass on the NPU
        .equ    PP_AX, 160                      // the adds to the streams the next
        .equ    PP_AW, 168                      // mixer's norms make first (q4_pf_hadd_lz):
                                                // the rows of x (0: none), the weights'
        .global q4_hadd_item, q4_pf_hadd_set, q4_pf_hadd_lz, q4_pf_hy_lz

// void q4_pf_streams(uint64 n x0): the streams of tokens 0 .. n - 1 = their
// rows of buf_mbx (the embeddings)
q4_pf_streams:
        stp     x29, x30, [sp, #-16]!
        mov     x1, x0
        ADR_L   x0, q4_st_item
        bl      tp_for
        ldp     x29, x30, [sp], #16
        ret

q4_st_item:
        ADR_L   x9, g_ctx
        ldr     x3, [x9, #CTX_DIM]
        mul     x10, x0, x3
        ldr     x1, [x9, #CTX_BUF_MBX]
        add     x1, x1, x10, lsl #2
        ldr     x2, [x9, #CTX_BUF_MH]
        add     x2, x2, x10, lsl #4
        lsl     x4, x3, #2
        mov     x5, #0
1:      add     x6, x1, x5
        ldp     q0, q1, [x6]
        add     x6, x2, x5
        stp     q0, q1, [x6]
        add     x6, x6, x4
        stp     q0, q1, [x6]
        add     x6, x6, x4
        stp     q0, q1, [x6]
        add     x6, x6, x4
        stp     q0, q1, [x6]
        add     x5, x5, #32
        cmp     x5, x4
        b.lo    1b
        ret

// void q4_pf_mix(const uint64 *slots x0, uint64 B x1, uint64 pos0 x2, float
// *inj x3, uint64 zbx x4): q4_mix for the B tokens of the pass from pos0: the
// block's inputs into their rows of buf_bxb and their q8b slots, the weights
// of the streams into inj [B][HC]; with zbx their rows of buf_bx = 0.
q4_pf_mix:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        ldr     x22, [x19, #CTX_MMAP_BASE]
        ldr     x23, [x19, #CTX_DIM]
        ADR_L   x24, q4pp
        ldr     x9, [x20]
        add     x9, x9, x22
        str     x9, [x24, #PP_NORM]
        str     x3, [x24, #PP_INJ]
        str     x4, [x24, #PP_ZBX]
        str     x1, [x24, #PP_B]
        str     xzr, [x24, #PP_NOQ]
        ldr     x9, [x19, #CTX_HC_LR]
        add     x9, x9, #HC
        lsl     x9, x9, #2
        str     x9, [x24, #PP_RS]
        ldr     x9, [x19, #CTX_BUF_MH]
        mul     x10, x2, x23
        add     x9, x9, x10, lsl #4
        str     x9, [x24, #PP_HROW]
        ADR_L   x0, q4_hn_item                  // the normalized streams: a
        mov     x1, x21                         // token an item, a stream an
        cmp     x21, #QM_FINE                   // item in passes of fewer
        b.hs    1f                              // tokens (--mtp-spec), so every
        ADR_L   x0, q4_hns_item                 // core has one
        lsl     x1, x21, #2
1:      bl      tp_for
        str     xzr, [x24, #PP_AX]              // (the adds are made)
        ldr     x0, [x20, #8]                   // r = down . Hn
        add     x0, x0, x22
        ldr     x1, [x19, #CTX_BUF_BHR]
        ldr     x2, [x19, #CTX_HC_LR]
        add     x2, x2, #HC
        lsl     x3, x23, #2
        mov     x4, #WTI_MIX
        bl      q4_rmm
        ADR_L   x0, q4_lo_item
        mov     x1, x21
        bl      tp_for
        ldr     x0, [x20, #16]                  // the gate's logits = up . silu(r)
        add     x0, x0, x22
        ldr     x1, [x19, #CTX_BUF_BHG]
        lsl     x2, x23, #2
        ldr     x3, [x19, #CTX_HC_LR]
        mov     x4, #WTI_MIX
        bl      q4_rmm
        ADR_L   x0, q4_mean_item                // the gated mean: a token an
        mov     x1, x21                         // item, QM_VALS values of a
        cmp     x21, #QM_FINE                   // token an item in passes of
        b.hs    2f                              // fewer tokens
        ADR_L   x0, q4_means_item
        mov     x9, #QM_VALS
        udiv    x9, x23, x9
        mul     x1, x21, x9
2:      bl      tp_for
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void q4_pf_mix_set(const uint64 *slots x0, uint64 B x1, uint64 pos0 x2,
// float *inj x3, uint64 zbx x4, uint64 rs x5): q4pp for q4_pf_mix's items in
// a pass whose matmuls run on the NPU (q35_mixn): the normalized streams of
// the B tokens into their rows of buf_bhn (q4_hn_item), no q8b slots; r in
// rows of buf_bhr rs bytes apart (q4_lo_item); the means (q4_mean_item,
// q4_meang). Leaf.
q4_pf_mix_set:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_MMAP_BASE]
        ldr     x11, [x0]
        add     x11, x11, x10
        ADR_L   x12, q4pp
        str     x11, [x12, #PP_NORM]
        str     x3, [x12, #PP_INJ]
        str     x4, [x12, #PP_ZBX]
        str     x1, [x12, #PP_B]
        mov     x10, #1
        str     x10, [x12, #PP_NOQ]
        str     x5, [x12, #PP_RS]
        ldr     x10, [x9, #CTX_BUF_MH]
        ldr     x11, [x9, #CTX_DIM]
        mul     x11, x11, x2
        add     x10, x10, x11, lsl #4
        str     x10, [x12, #PP_HROW]
        ret

// q4_rmm(W x0, out x1, M x2, K x3, projection x4): fb_mm and its mm_item
// chunks over the q8b slots of the pass (g_mm_b tokens)
q4_rmm:
        stp     x29, x30, [sp, #-16]!
        bl      fb_mm
        ADR_L   x9, q4pp                        // few tokens and at most 512
        ldr     x9, [x9, #PP_B]                 // rows (the mixer's down of
        cmp     x9, #QM_FINE                    // --mtp-spec's passes): chunks
        b.hs    1f                              // of 4 rows as in decode, so
        ADR_L   x9, fb_m                        // the cores finish together
        ldr     x10, [x9]
        cmp     x10, #512
        b.hi    1f
        mov     x11, #4
        ADR_L   x9, fb_rows
        str     x11, [x9]
        add     x0, x10, #3
        lsr     x0, x0, #2
1:      mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        ldp     x29, x30, [sp], #16
        ret

// void q4_hn_item(uint64 t x0): token t's normalized streams into its row of
// buf_bhn and its q8b slot (none with PP_NOQ); with PP_AX the streams += their
// weights times x's row first (q4_hadd_lz)
q4_hn_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        mov     x20, x0
        ldr     x21, [x19, #CTX_DIM]
        mul     x22, x20, x21
        lsl     x22, x22, #4                    // the token's [HC][dim] offset
        mov     x23, #0
1:      mov     x0, x20
        mov     x1, x23
        bl      q4_hadd_lz
        mul     x24, x23, x21
        lsl     x24, x24, #2
        ldr     x0, [x19, #CTX_BUF_BHN]
        add     x0, x0, x22
        add     x0, x0, x24
        ADR_L   x9, q4pp
        ldr     x1, [x9, #PP_HROW]
        add     x1, x1, x22
        add     x1, x1, x24
        ldr     x2, [x9, #PP_NORM]
        add     x2, x2, x24
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x23, x23, #1
        cmp     x23, #HC
        b.lo    1b
        ADR_L   x9, q4pp
        ldr     x9, [x9, #PP_NOQ]
        cbnz    x9, 2f
        ldr     x0, [x19, #CTX_BUF_BHN]
        add     x0, x0, x22
        lsl     x1, x21, #2
        mov     x2, x20
        mov     x3, #0
        bl      quantize_x_slot
2:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void q4_lo_item(uint64 t x0): token t's r (q4_lo; rows PP_RS bytes apart),
// its HC weights into the pass's rows, silu(r) into its q8b slot (none with
// PP_NOQ)
q4_lo_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        mov     x20, x0
        ldr     x22, [x19, #CTX_HC_LR]
        ldr     x21, [x19, #CTX_BUF_BHR]        // rows of lr + HC (fb_mm's M,
        ADR_L   x9, q4pp                        // or the NPU's padded rows)
        ldr     x9, [x9, #PP_RS]
        madd    x21, x20, x9, x21
        mov     x0, x21
        mov     x1, x22
        mov     x2, #1
        bl      q4_lo
        add     x9, x21, x22, lsl #2
        ldr     q0, [x9]
        ADR_L   x9, q4pp
        ldr     x10, [x9, #PP_INJ]
        str     q0, [x10, x20, lsl #4]
        ldr     x9, [x9, #PP_NOQ]
        cbnz    x9, 1f
        mov     x0, x21
        mov     x1, x22
        mov     x2, x20
        mov     x3, #0
        bl      quantize_x_slot
1:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q4_mean_item(uint64 t x0): token t's input of the block (q4_mean)
// into its row of buf_bxb and its q8b slot (none with PP_NOQ); with PP_ZBX
// its row of buf_bx = 0, and when the GPU computes the router's logits from
// that row (the MLP mixer's, gpux.s: gx_ract) the row out of the core's
// caches (DC CVAC)
q4_mean_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        mov     x20, x0
        ldr     x21, [x19, #CTX_DIM]
        mul     x22, x20, x21
        ldr     x0, [x19, #CTX_BUF_BXB]
        add     x0, x0, x22, lsl #2
        ldr     x1, [x19, #CTX_BUF_BHG]
        add     x1, x1, x22, lsl #4
        ldr     x2, [x19, #CTX_BUF_BHN]
        add     x2, x2, x22, lsl #4
        mov     x3, x21
        bl      q4_mean
        ADR_L   x9, q4pp
        ldr     x9, [x9, #PP_NOQ]
        cbnz    x9, 3f
        ldr     x0, [x19, #CTX_BUF_BXB]
        add     x0, x0, x22, lsl #2
        mov     x1, x21
        mov     x2, x20
        mov     x3, #0
        bl      quantize_x_slot
3:      ADR_L   x9, q4pp
        ldr     x9, [x9, #PP_ZBX]
        cbz     x9, 2f
        ldr     x0, [x19, #CTX_BUF_BX]
        add     x0, x0, x22, lsl #2
        mov     x1, x21
1:      stp     xzr, xzr, [x0], #16
        subs    x1, x1, #4
        b.ne    1b
        ADR_L   x9, gx_ract                     // the GPU's router reads the row
        ldr     x9, [x9]
        cbz     x9, 2f
        ldr     x0, [x19, #CTX_BUF_BXB]
        add     x0, x0, x22, lsl #2
        lsl     x1, x21, #2
        bl      gpu_cache_clean
2:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q4_hns_item(uint64 i x0): q4_hn_item for stream s = i mod HC of token
// t = i / HC alone: its normalized row and its part of the token's q8b slot
// (none with PP_NOQ); the blocks are independent: the same bytes. With PP_AX
// the add to the stream first (q4_hadd_lz).
        .if     HC != 4
        .error  "q4_hns_item: 4 streams a token"
        .endif
q4_hns_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        lsr     x20, x0, #2                     // t
        ldr     x21, [x19, #CTX_DIM]
        and     x1, x0, #3
        mul     x22, x1, x21                    // the stream's first element
        mov     x0, x20
        bl      q4_hadd_lz
        mul     x9, x20, x21
        lsl     x9, x9, #2                      // t's [HC][dim]: element 4 t dim
        add     x9, x9, x22
        lsl     x9, x9, #2                      // the stream's bytes
        ldr     x0, [x19, #CTX_BUF_BHN]
        add     x0, x0, x9
        ADR_L   x10, q4pp
        ldr     x1, [x10, #PP_HROW]
        add     x1, x1, x9
        ldr     x2, [x10, #PP_NORM]
        add     x2, x2, x22, lsl #2
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ADR_L   x9, q4pp
        ldr     x9, [x9, #PP_NOQ]
        cbnz    x9, 1f
        mul     x9, x20, x21
        lsl     x9, x9, #2
        add     x9, x9, x22
        ldr     x0, [x19, #CTX_BUF_BHN]
        add     x0, x0, x9, lsl #2
        mov     x1, x21
        mov     x2, x20
        mov     x3, x22
        bl      quantize_x_slot
1:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q4_means_item(uint64 i x0): q4_mean_item for the QM_VALS values from
// v = c QM_VALS of token t (i = t (dim / QM_VALS) + c): their gated mean
// into its row of buf_bxb and their part of its q8b slot (none with
// PP_NOQ); with PP_ZBX those of its row of buf_bx = 0, and those of buf_bxb
// out of the caches for the GPU's router as q4_mean_item. The same
// operations on each value: the same bits.
q4_means_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        ldr     x21, [x19, #CTX_DIM]
        mov     x9, #QM_VALS
        udiv    x10, x21, x9                    // chunks of a token
        udiv    x20, x0, x10                    // t
        msub    x22, x20, x10, x0
        mul     x22, x22, x9                    // v
        mul     x9, x20, x21                    // t dim
        add     x10, x9, x22
        ldr     x0, [x19, #CTX_BUF_BXB]
        add     x0, x0, x10, lsl #2
        lsl     x11, x9, #2                     // t's [HC][dim] from 4 t dim
        add     x11, x11, x22
        ldr     x1, [x19, #CTX_BUF_BHG]
        add     x1, x1, x11, lsl #2
        ldr     x2, [x19, #CTX_BUF_BHN]
        add     x2, x2, x11, lsl #2
        mov     x3, x21
        mov     x4, #QM_VALS
        bl      q4_mean_n
        ADR_L   x9, q4pp
        ldr     x9, [x9, #PP_NOQ]
        cbnz    x9, 1f
        mul     x9, x20, x21
        add     x9, x9, x22
        ldr     x0, [x19, #CTX_BUF_BXB]
        add     x0, x0, x9, lsl #2
        mov     x1, #QM_VALS
        mov     x2, x20
        mov     x3, x22
        bl      quantize_x_slot
1:      ADR_L   x9, q4pp
        ldr     x9, [x9, #PP_ZBX]
        cbz     x9, 3f
        mul     x9, x20, x21
        add     x9, x9, x22
        ldr     x0, [x19, #CTX_BUF_BX]
        add     x0, x0, x9, lsl #2
        mov     x1, #QM_VALS
2:      stp     xzr, xzr, [x0], #16
        subs    x1, x1, #4
        b.ne    2b
        ADR_L   x9, gx_ract                     // the GPU's router reads them
        ldr     x9, [x9]
        cbz     x9, 3f
        mul     x9, x20, x21
        add     x9, x9, x22
        ldr     x0, [x19, #CTX_BUF_BXB]
        add     x0, x0, x9, lsl #2
        mov     x1, #(4 * QM_VALS)
        bl      gpu_cache_clean
3:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q4_hn4(uint64 t0 x0, const float *x x1, const float *w x2): the first
// step of a mixer on the NPU for tokens t0 .. t0 + 3 of the pass (t0 a
// multiple of 4), the operations of q4_hadd_item, q4_hn_item and npu_scatter4
// on the same values in their order, so the same bits, but the streams are
// read from memory once and no row of normalized values is written: per
// stream, for each token, stream += its weight w[i][s] times the token's row
// of x (dim values, the four rows one after the other; x 0: no adds) and the
// sum of squares; 1 / rms into q4_inv, from which q4_meang makes the
// normalized values again; then the four tokens' normalized values in fp16
// into one 64-byte line of each plane of the next matmul's input (npk).
// Leaf, clobbers x3-x16, v0-v31.
q4_hn4:
        stp     x19, x20, [sp, #-64]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        stp     x25, x26, [sp, #48]
        ADR_L   x9, npk
        ldp     x10, x11, [x9, #16]             // K, Mt
        ldr     x23, [x9, #32]                  // the input buffer
        udiv    x12, x0, x11                    // tile
        msub    x13, x12, x11, x0               // row in the tile
        mul     x10, x10, x11
        mul     x10, x10, x12
        add     x23, x23, x10, lsl #1
        add     x23, x23, x13, lsl #4           // the tokens' line in plane 0
        lsl     x24, x11, #4                    // from plane to plane
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_DIM]
        ldr     s31, [x9, #CTX_RMS_EPS]
        ADR_L   x9, q4pp
        ldr     x20, [x9, #PP_HROW]
        mul     x10, x0, x19
        add     x20, x20, x10, lsl #4           // t0's streams
        ldr     x21, [x9, #PP_NORM]             // the norm's weights
        ADR_L   x22, q4_inv
        add     x22, x22, x0, lsl #4            // 1 / rms [4][HC]
        lsl     x15, x19, #2                    // a stream's bytes
        lsl     x14, x19, #4                    // a token's
        ucvtf   s30, x19
        fmov    s29, #1.0
        mov     x25, #0                         // stream s
1:      mov     x26, #0                         // token i
        mov     x5, x20                         // its stream s
        mov     x6, x1                          // its row of x
2:      movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        mov     x7, x5
        mov     x8, x19
        cbz     x1, 4f
        add     x10, x2, x26, lsl #4
        ldr     s28, [x10, x25, lsl #2]         // w[i][s]
        mov     x11, x6
3:      ldp     q0, q1, [x7]
        ldp     q2, q3, [x7, #32]
        prfm    pstl1keep, [x7, #768]
        prfm    pldl1keep, [x11, #768]
        ldp     q4, q5, [x11], #32
        ldp     q6, q7, [x11], #32
        fmla    v0.4s, v4.4s, v28.s[0]
        fmla    v1.4s, v5.4s, v28.s[0]
        fmla    v2.4s, v6.4s, v28.s[0]
        fmla    v3.4s, v7.4s, v28.s[0]
        stp     q0, q1, [x7], #32
        stp     q2, q3, [x7], #32
        fmla    v16.4s, v0.4s, v0.4s
        fmla    v17.4s, v1.4s, v1.4s
        fmla    v18.4s, v2.4s, v2.4s
        fmla    v19.4s, v3.4s, v3.4s
        subs    x8, x8, #16
        b.ne    3b
        add     x6, x6, x15
        b       5f
4:      ldp     q0, q1, [x7], #32
        ldp     q2, q3, [x7], #32
        prfm    pldl1keep, [x7, #704]
        fmla    v16.4s, v0.4s, v0.4s
        fmla    v17.4s, v1.4s, v1.4s
        fmla    v18.4s, v2.4s, v2.4s
        fmla    v19.4s, v3.4s, v3.4s
        subs    x8, x8, #16
        b.ne    4b
5:      fadd    v16.4s, v16.4s, v17.4s          // rmsnorm's 1 / rms
        fadd    v18.4s, v18.4s, v19.4s
        fadd    v16.4s, v16.4s, v18.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        fdiv    s16, s16, s30
        fadd    s16, s16, s31
        fsqrt   s16, s16
        fdiv    s16, s29, s16
        add     x10, x22, x26, lsl #4
        str     s16, [x10, x25, lsl #2]
        add     x5, x5, x14
        add     x26, x26, #1
        cmp     x26, #4
        b.lo    2b
        add     x10, x22, x25, lsl #2           // the four tokens' stream s
        ldr     s20, [x10]
        ldr     s21, [x10, #16]
        ldr     s22, [x10, #32]
        ldr     s23, [x10, #48]
        mov     x5, x20
        add     x6, x5, x14
        add     x7, x6, x14
        add     x8, x7, x14
        lsr     x10, x19, #3                    // its planes
6:      ldp     q16, q17, [x21], #32
        ldp     q0, q1, [x5], #32
        ldp     q2, q3, [x6], #32
        ldp     q4, q5, [x7], #32
        ldp     q6, q7, [x8], #32
        fmul    v0.4s, v0.4s, v20.s[0]
        fmul    v1.4s, v1.4s, v20.s[0]
        fmul    v2.4s, v2.4s, v21.s[0]
        fmul    v3.4s, v3.4s, v21.s[0]
        fmul    v4.4s, v4.4s, v22.s[0]
        fmul    v5.4s, v5.4s, v22.s[0]
        fmul    v6.4s, v6.4s, v23.s[0]
        fmul    v7.4s, v7.4s, v23.s[0]
        fmul    v0.4s, v0.4s, v16.4s
        fmul    v1.4s, v1.4s, v17.4s
        fmul    v2.4s, v2.4s, v16.4s
        fmul    v3.4s, v3.4s, v17.4s
        fmul    v4.4s, v4.4s, v16.4s
        fmul    v5.4s, v5.4s, v17.4s
        fmul    v6.4s, v6.4s, v16.4s
        fmul    v7.4s, v7.4s, v17.4s
        fcvtn   v24.4h, v0.4s
        fcvtn   v25.4h, v2.4s
        fcvtn   v26.4h, v4.4s
        fcvtn   v27.4h, v6.4s
        fcvtn2  v24.8h, v1.4s
        fcvtn2  v25.8h, v3.4s
        fcvtn2  v26.8h, v5.4s
        fcvtn2  v27.8h, v7.4s
        st1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x23], x24
        subs    x10, x10, #1
        b.ne    6b
        add     x20, x20, x15
        add     x25, x25, #1
        cmp     x25, #HC
        b.lo    1b
        ldp     x25, x26, [sp, #48]
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #64
        ret

// void q4_meang(const uint16 *up x0, uint64 ups x1, uint16 *in x2, uint64
// ins x3, uint64 t0 x4, uint64 g x5): q4_mean_item for tokens t0 .. t0 + 4 g
// - 1 (g = 1 .. 4) of a pass on the NPU (PP_NOQ) whose first step was q4_hn4,
// straight from the NPU's outputs of up: the gates' logits in fp16 planes of
// 8 channels ups bytes apart (channel s dim + v for value v of stream s), the
// 16 bytes of each four tokens in one 64-byte line, those lines one after the
// other from up (npu_gather4's layout, npu_lines4). Per 8 values, for each
// token and each stream in turn sigmoid(logit) times the normalized value, the
// first a product and the next three by FMA, then times 1/4: q4_mean's
// operations in its order on the same values (fp16 to f32 is exact; the
// normalized values from the streams, times 1 / rms (q4_inv) and the norm's
// weight as rmsnorm makes them), so the same bits. The means go into the
// tokens' rows of buf_bxb and in fp16 (fcvtn, as npu_scatter4 rounds them)
// into those lines of each plane of the next matmul's input, from in, ins
// bytes apart; with PP_ZBX the tokens' rows of buf_bx = 0, and when the GPU
// computes the router's logits from those means (the MLP mixer's, gpux.s:
// gx_ract) the rows of buf_bxb out of the core's caches (DC CVAC), as
// q4_mean_item does for the last group's.
// The step waits for the memory's latency: the planes of up lie ups bytes
// apart, 4 KiB in a pass of 256 tokens, and a line there holds the values of
// four tokens. So the values go in blocks of QM_B: for a block and stream the
// tokens' gates are gathered first, onto the stack, the lines of a plane one
// after the other, and then each token's row of the stream is read by itself,
// its products added to the token's sums on the stack. 16 tokens at a time
// take 24% less time than 4 (results/qwen4.txt).
// Clobbers x0-x17, v0-v31.
        .equ    QM_B,   256                     // values of a block (dim is a
        .equ    QM_GT,  (16 * QM_B * 2)         // multiple); 16 tokens' gates in
                                                // fp16
        .equ    QM_UP,  96                      // the frame: up's line of the block,
        .equ    QM_IN,  104                     // the next input's,
        .equ    QM_LEFT, 112                    // the values left,
        .equ    QM_BXB, 120                     // t0's row of buf_bxb at the block
        .equ    QM_BX,  128                     // and its row of buf_bx,
        .equ    QM_G,   136                     // g
        .equ    QM_SZ,  144
        .macro  QM4L x, d, t1, t2, t3           // d = the sigmoids (q4_sigt, x9)
        ubfx    x11, \x, #0, #16                // of the four fp16 patterns in x
        ubfx    x12, \x, #16, #16
        ubfx    x13, \x, #32, #16
        lsr     \x, \x, #48
        ldr     s\d, [x9, x11, lsl #2]
        ldr     s\t1, [x9, x12, lsl #2]
        ldr     s\t2, [x9, x13, lsl #2]
        ldr     s\t3, [x9, \x, lsl #2]
        zip1    v\d\().4s, v\d\().4s, v\t1\().4s
        zip1    v\t2\().4s, v\t2\().4s, v\t3\().4s
        zip1    v\d\().2d, v\d\().2d, v\t2\().2d
        .endm
        .macro  QM4R first                      // a token's values of a stream, 16
1:      ldp     x17, x5, [x14], #16             // at a time: their gates,
        ldp     x30, x0, [x14], #16
        ldp     q0, q1, [x10]                   // themselves
        ldp     q2, q3, [x10, #32]
        add     x10, x10, #64
        ldp     q20, q21, [x8], #32             // and the norm's weights
        ldp     q22, q23, [x8], #32
        QM4L    x17, 4, 16, 17, 18
        QM4L    x5, 5, 16, 17, 18
        QM4L    x30, 6, 16, 17, 18
        QM4L    x0, 7, 16, 17, 18
        fmul    v0.4s, v0.4s, v26.s[0]
        fmul    v1.4s, v1.4s, v26.s[0]
        fmul    v2.4s, v2.4s, v26.s[0]
        fmul    v3.4s, v3.4s, v26.s[0]
        fmul    v0.4s, v0.4s, v20.4s
        fmul    v1.4s, v1.4s, v21.4s
        fmul    v2.4s, v2.4s, v22.4s
        fmul    v3.4s, v3.4s, v23.4s
        .if     \first
        fmul    v8.4s, v4.4s, v0.4s
        fmul    v9.4s, v5.4s, v1.4s
        fmul    v10.4s, v6.4s, v2.4s
        fmul    v11.4s, v7.4s, v3.4s
        .else
        ldp     q8, q9, [x15]
        ldp     q10, q11, [x15, #32]
        fmla    v8.4s, v4.4s, v0.4s
        fmla    v9.4s, v5.4s, v1.4s
        fmla    v10.4s, v6.4s, v2.4s
        fmla    v11.4s, v7.4s, v3.4s
        .endif
        stp     q8, q9, [x15], #32
        stp     q10, q11, [x15], #32
        subs    x4, x4, #1
        b.ne    1b
        .endm
        .macro  QM4O a, b                       // 16 of a token's means: a line of
        ldp     q0, q1, [x10]                   // its row of buf_bxb, and in fp16
        ldp     q2, q3, [x10, #32]              // to a and b
        add     x10, x10, #(QM_B * 4)
        fmul    v0.4s, v0.4s, v26.4s
        fmul    v1.4s, v1.4s, v26.4s
        fmul    v2.4s, v2.4s, v26.4s
        fmul    v3.4s, v3.4s, v26.4s
        stp     q0, q1, [x6]
        stp     q2, q3, [x6, #32]
        add     x6, x6, x7
        fcvtn   \a\().4h, v0.4s
        fcvtn2  \a\().8h, v1.4s
        fcvtn   \b\().4h, v2.4s
        fcvtn2  \b\().8h, v3.4s
        .endm
q4_meang:
        stp     x29, x30, [sp, #-QM_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        stp     x0, x2, [x29, #QM_UP]
        mov     x21, x3                         // ins
        mov     x22, x1                         // ups
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_DIM]
        lsr     x10, x19, #3
        mul     x24, x10, x1                    // from a stream's lines of up to
        mul     x10, x4, x19                    // the next one's
        ldr     x11, [x9, #CTX_BUF_BXB]
        ldr     x12, [x9, #CTX_BUF_BX]
        add     x11, x11, x10, lsl #2
        add     x12, x12, x10, lsl #2
        str     x19, [x29, #QM_LEFT]
        stp     x11, x12, [x29, #QM_BXB]
        str     x5, [x29, #QM_G]
        ADR_L   x9, q4pp
        ldr     x20, [x9, #PP_HROW]
        add     x20, x20, x10, lsl #4           // t0's streams at the block
        ldr     x23, [x9, #PP_NORM]             // the norm's weights at it
        ADR_L   x9, q4_inv
        add     x28, x9, x4, lsl #4             // 1 / rms [4 g][HC]
        sub     x10, sp, #(3 * QM_GT)           // the gates [16][QM_B] in fp16,
        and     sp, x10, #~63                   // the sums [16][QM_B]
        ADR_L   x9, q4_sigt
.Lqm_block:
        ldr     x25, [x29, #QM_LEFT]            // the block's values
        mov     x10, #QM_B
        cmp     x25, x10
        csel    x25, x25, x10, lo
        mov     x27, #0                         // stream s
.Lqm_stream:
        ldr     x10, [x29, #QM_UP]
        madd    x5, x27, x24, x10               // its lines of up, one plane after
        mov     x6, sp                          // the other: 8 values of each
        lsr     x7, x25, #3                     // token
        ldr     x16, [x29, #QM_G]
1:      mov     x10, x5
        mov     x11, x6
        mov     x12, x16
2:      ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        add     x10, x10, #64
        str     q0, [x11]
        str     q1, [x11, #(QM_B * 2)]
        str     q2, [x11, #(QM_B * 4)]
        str     q3, [x11, #(QM_B * 6)]
        add     x11, x11, #(QM_B * 8)
        subs    x12, x12, #1
        b.ne    2b
        add     x5, x5, x22
        add     x6, x6, #16
        subs    x7, x7, #1
        b.ne    1b
        lsl     x16, x16, #2                    // tokens
        mul     x7, x27, x19
        add     x7, x20, x7, lsl #2             // token 0's row of the stream
        mov     x26, #0                         // token t
.Lqm_token:
        mov     x10, #(QM_B * 2)
        mov     x15, sp
        madd    x14, x26, x10, x15              // its gates
        add     x15, x15, #QM_GT
        lsl     x10, x10, #1
        madd    x15, x26, x10, x15              // its sums
        mul     x8, x27, x19
        add     x8, x23, x8, lsl #2             // the norm's weights
        add     x10, x28, x26, lsl #4
        ldr     s26, [x10, x27, lsl #2]         // 1 / rms
        mov     x10, x7
        lsr     x4, x25, #4
        cbz     x27, 3f
        QM4R    0
        b       4f
3:      QM4R    1
4:      add     x7, x7, x19, lsl #4             // the next token
        add     x26, x26, #1
        cmp     x26, x16
        b.lo    .Lqm_token
        add     x27, x27, #1
        cmp     x27, #HC
        b.lo    .Lqm_stream
        ldr     x2, [x29, #QM_IN]               // the block's means, 16 values of
        ldr     x5, [x29, #QM_BXB]              // each token at a time
        add     x15, sp, #QM_GT
        fmov    v26.4s, #0.25
        lsl     x7, x19, #2
        lsr     x4, x25, #4
5:      mov     x10, x15
        mov     x6, x5
        mov     x8, x2                          // lines of two planes of the
        add     x12, x2, x21                    // next input
        ldr     x13, [x29, #QM_G]
51:     QM4O    v16, v20
        QM4O    v17, v21
        QM4O    v18, v22
        QM4O    v19, v23
        stp     q16, q17, [x8]
        stp     q18, q19, [x8, #32]
        add     x8, x8, #64
        stp     q20, q21, [x12]
        stp     q22, q23, [x12, #32]
        add     x12, x12, #64
        subs    x13, x13, #1
        b.ne    51b
        add     x2, x2, x21, lsl #1
        add     x15, x15, #64
        add     x5, x5, #64
        subs    x4, x4, #1
        b.ne    5b
        str     x2, [x29, #QM_IN]               // the next block
        str     x5, [x29, #QM_BXB]
        ldr     x6, [x29, #QM_UP]
        lsr     x10, x25, #3
        madd    x6, x10, x22, x6
        str     x6, [x29, #QM_UP]
        add     x20, x20, x25, lsl #2
        add     x23, x23, x25, lsl #2
        ldr     x4, [x29, #QM_LEFT]
        subs    x4, x4, x25
        str     x4, [x29, #QM_LEFT]
        b.ne    .Lqm_block
        mov     sp, x29
        ADR_L   x9, q4pp
        ldr     x9, [x9, #PP_ZBX]
        cbz     x9, 9f
        ldr     x6, [x29, #QM_BX]               // the tokens' rows of buf_bx = 0
        ldr     x8, [x29, #QM_G]
        mul     x8, x8, x19                     // 16 bytes each
        movi    v0.4s, #0
        mov     x10, x8
6:      stp     q0, q0, [x6], #32
        subs    x10, x10, #2
        b.ne    6b
        ADR_L   x9, gx_ract                     // the GPU's router reads their
        ldr     x9, [x9]                        // rows of buf_bxb (x5 is past the
        cbz     x9, 9f                          // first one now)
        sub     x10, x5, x19, lsl #2
        add     x11, x10, x8, lsl #4
        mrs     x12, ctr_el0                    // DC CVAC, as gpu_cache_clean
        ubfx    x12, x12, #16, #4
        mov     x13, #4
        lsl     x13, x13, x12                   // a line's bytes
8:      dc      cvac, x10
        add     x10, x10, x13
        cmp     x10, x11
        b.lo    8b
        dsb     sy
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #QM_SZ
        ret

// void q4_hn4_g(uint64 t0 x0, uint64 o x1): q4_hn4 with its adds to the
// streams: o = 1 (the MLP's mixer): the outputs of O, the NPU's last matmul
// (npu_gather4, into rows on the stack), by the attention mixer's weights
// (PP_HW); 0: what q4_pf_hy_pass left (PP_AX), if anything
q4_hn4_g:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x29, sp
        mov     x19, x0
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        cbnz    x1, 1f
        ADR_L   x9, q4pp
        ldp     x1, x2, [x9, #PP_AX]
        cbz     x1, 2f
        mul     x11, x0, x10
        add     x1, x1, x11, lsl #2
        add     x2, x2, x0, lsl #4
        b       2f
1:      sub     x12, sp, x10, lsl #4            // four rows of dim values
        and     sp, x12, #~63
        mov     x1, #0
        lsr     x2, x10, #2
        mov     x3, sp
        lsl     x4, x10, #2
        mov     x5, #0
        bl      npu_gather4
        mov     x0, x19
        mov     x1, sp
        ADR_L   x9, q4pp
        ldr     x2, [x9, #PP_HW]
        add     x2, x2, x0, lsl #4
2:
        bl      q4_hn4
        mov     sp, x29
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void q4_pf_hy_pass(uint64 pos0 x0): before the attention mixer of the pass
// from pos0: the outputs of the last layer's MLP (the pass's rows of buf_mbx,
// buf_bx) into the streams with that mixer's norms (PP_AX: q4_hadd_lz,
// q4_hn4), when q35_prefill left them (q4_hy_pend). Leaf, x9-x12.
q4_pf_hy_pass:
        ADR_L   x9, q4_hy_pend
        ldr     x9, [x9]
        cbz     x9, 1f
        ADR_L   x9, q4pp
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_BUF_BX]
        ldr     x12, [x10, #CTX_BUF_INJF]
        add     x12, x12, x0, lsl #4
        stp     x11, x12, [x9, #PP_AX]
1:      ret

// void q4_pf_hy_done(void): the adds of PP_AX are made (q35_mixn). Leaf, x9.
q4_pf_hy_done:
        ADR_L   x9, q4pp
        str     xzr, [x9, #PP_AX]
        ret
        .bss
        .balign 8
        .global q4_hy_pend, q4_pf_hy_done, q4_hn4_g
q4_hy_pend: .skip 8                             // the MLP's outputs wait for the next mixer
        .balign 64
q4_inv: .skip   (NPU_BATCH * HC * 4)            // 1 / rms of the pass's streams (q4_hn4)
        .text

// void q4_sigt_fill(void): q4_sigt[h] = sigmoid of the fp16 value with the bits h, for all 65536 patterns, by
// the steps the gates took before the table (fcvtl, SIGMOID), so its lookups are those steps' bits: fp16 to f32 is
// exact, and every gate's logit on the NPU's path is an fp16 value of up's output planes. Once (q4_sigt_ok),
// before a pass's first mixer on the NPU (q35_mixn). Leaf, clobbers x9-x12, v1-v7, v16, v18-v31.
        .global q4_sigt_fill
q4_sigt_fill:
        ADR_L   x9, q4_sigt_ok
        ldr     x10, [x9]
        cbnz    x10, 9f
        EXP_CONSTS
        ADR_L   x10, q4_sigt
        ADR_L   x11, q4_sigt_lanes
        ldr     q19, [x11]
        mov     w12, #0
1:      dup     v18.4s, w12                     // 4 patterns: h .. h + 3
        add     v18.4s, v18.4s, v19.4s
        xtn     v18.4h, v18.4s
        fcvtl   v16.4s, v18.4h
        SIGMOID v16, v7
        str     q7, [x10], #16
        add     w12, w12, #4
        cmp     w12, #65536
        b.lo    1b
        ADR_L   x9, q4_sigt_ok
        mov     x10, #1
        str     x10, [x9]
9:      ret

// void q4_pf_hadd(uint64 B x0, uint64 pos0 x1, const float *inj x2): the
// streams of the pass's tokens += their weights times their rows of buf_bxb
// (the attention's output). q4_pf_hadd_set: its q4pp alone (q35_mixn runs
// q4_hadd_item in its own items); leaf, keeps x0-x8.
q4_pf_hadd:
        stp     x29, x30, [sp, #-16]!
        bl      q4_pf_hadd_set
        mov     x1, x0
        ADR_L   x0, q4_hadd_item
        bl      tp_for
        ldp     x29, x30, [sp], #16
        ret
q4_pf_hadd_set:
        ADR_L   x9, q4pp
        str     x2, [x9, #PP_HW]
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_DIM]
        mul     x11, x11, x1
        ldr     x12, [x10, #CTX_BUF_MH]
        add     x12, x12, x11, lsl #4
        str     x12, [x9, #PP_HROW]
        ldr     x12, [x10, #CTX_BUF_BXB]
        str     x12, [x9, #PP_X]
        ret

// void q4_pf_hadd_lz(uint64 B x0, uint64 pos0 x1, const float *inj x2):
// q4_pf_hadd left to the norms of the MLP's mixer, the next to run (q4_pf_mix
// for the same tokens): O and the experts sweep the streams out of the
// caches, so the add and the norm in turn read them from memory once and not
// twice, a stream an item. Each value's operations are q4_pf_hadd's. Leaf.
q4_pf_hadd_lz:
        ADR_L   x9, q4pp
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_BUF_BXB]
        stp     x11, x2, [x9, #PP_AX]
        ret

// void q4_hadd_lz(uint64 t x0, uint64 s x1): with PP_AX, stream s of token t
// (PP_HROW) += its weight PP_AW[t][s] times its row of PP_AX (dim, a multiple
// of 16). Leaf, clobbers x9-x15, v0-v7, v16.
q4_hadd_lz:
        ADR_L   x9, q4pp
        ldp     x10, x11, [x9, #PP_AX]
        cbz     x10, 2f
        ldr     x9, [x9, #PP_HROW]
        ADR_L   x12, g_ctx
        ldr     x12, [x12, #CTX_DIM]
        mul     x13, x0, x12
        add     x10, x10, x13, lsl #2
        add     x9, x9, x13, lsl #4
        mul     x13, x1, x12
        add     x9, x9, x13, lsl #2
        add     x11, x11, x0, lsl #4
        ldr     s0, [x11, x1, lsl #2]
1:      ldp     q1, q2, [x9]
        ldp     q3, q4, [x9, #32]
        prfm    pstl1keep, [x9, #768]
        prfm    pldl1keep, [x10, #768]
        ldp     q5, q6, [x10], #32
        ldp     q7, q16, [x10], #32
        fmla    v1.4s, v5.4s, v0.s[0]
        fmla    v2.4s, v6.4s, v0.s[0]
        fmla    v3.4s, v7.4s, v0.s[0]
        fmla    v4.4s, v16.4s, v0.s[0]
        stp     q1, q2, [x9], #32
        stp     q3, q4, [x9], #32
        subs    x12, x12, #16
        b.ne    1b
2:      ret

// void q4_pf_hy_lz(uint64 n x0): q4_pf_hy left to the norms of the next
// layer's attention mixer, as q4_pf_hadd_lz: for the CPU's passes with one
// more layer to run and no PLE before its mixer
q4_pf_hy_lz:
        ADR_L   x9, q4pp
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_BUF_MBX]
        ldr     x12, [x10, #CTX_BUF_INJF]
        stp     x11, x12, [x9, #PP_AX]
        ret

// void q4_pf_hy(uint64 n x0): the streams of tokens 0 .. n - 1 += their MLP
// mixer's weights (buf_injf) times their rows of buf_mbx (the MLP's output)
q4_pf_hy:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, q4pp
        ADR_L   x10, g_ctx
        ldr     x12, [x10, #CTX_BUF_INJF]
        str     x12, [x9, #PP_HW]
        ldr     x12, [x10, #CTX_BUF_MH]
        str     x12, [x9, #PP_HROW]
        ldr     x12, [x10, #CTX_BUF_MBX]
        str     x12, [x9, #PP_X]
        mov     x1, x0
        ADR_L   x0, q4_hadd_item
        bl      tp_for
        ldp     x29, x30, [sp], #16
        ret

// void q4_hadd_item(uint64 t x0): stream s of token t (PP_HROW) += its weight
// PP_HW[t][s] times its row of PP_X (dim)
q4_hadd_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        ADR_L   x9, g_ctx
        ldr     x20, [x9, #CTX_DIM]
        mov     x21, #0
1:      ADR_L   x9, q4pp
        mul     x10, x19, x20
        ldr     x0, [x9, #PP_HROW]
        add     x0, x0, x10, lsl #4
        mul     x11, x21, x20
        add     x0, x0, x11, lsl #2
        ldr     x1, [x9, #PP_X]
        add     x1, x1, x10, lsl #2
        ldr     x12, [x9, #PP_HW]
        add     x12, x12, x19, lsl #4
        ldr     s0, [x12, x21, lsl #2]
        mov     x2, x20
        bl      moe_axpy
        add     x21, x21, #1
        cmp     x21, #HC
        b.lo    1b
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q4_pf_final(uint64 n x0): the final mixer of token n - 1's streams
// into buf_x (q4_final): the head's input (mtp_log)
q4_pf_final:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        sub     x0, x0, #1
        mul     x11, x0, x10
        ldr     x1, [x9, #CTX_BUF_MH]
        add     x1, x1, x11, lsl #4
        ldr     x2, [x9, #CTX_BUF_H]
        lsl     x3, x10, #4
1:      ldp     q0, q1, [x1], #32
        stp     q0, q1, [x2], #32
        subs    x3, x3, #32
        b.ne    1b
        bl      q4_final
        mov     x0, #0
        bl      mtp_log
        ldp     x29, x30, [sp], #16
        ret

// int q4_pf_ple(const uint32 *toks x0, uint64 n x1, uint64 start x2, uint64
// npu x3) -> 0, or the NPU's error (npu_mm_run): PLE on
// the streams of tokens start .. n - 1 (start > 0: the ring and the context
// as a snapshot at start left them, q35_snap, or a call for the tokens
// before: q35_prefill calls it for each pass of its layer) in passes of up
// to MAX_BATCH tokens, also with the NPU's larger pass buffers (q4_bmm reads
// each row of its weights once for all the pass's tokens, whose inputs then
// stay in a core's L2): e of each token (its n-gram context from the IDs),
// keys and values (q4_bmm), the gates and the normalized g v (q4_pg_item),
// the convolution over them and the ring (q4_pc_item); then the ring holds
// the last PLE_RING positions and the context is the next token's, as after
// n q4_ple calls. With PLE's projections on the GPU (gpux.s: gpux_pple, the
// bits of moe_dot4_bf16) a pass's first tokens take their keys and values
// from there and only the others compute e, keys and values; with
// --gpu-check all of them do, and the GPU's are compared (gpux_pcheck). With
// npu = 1 the tokens, a pass on the NPU, take their keys and values from one
// matmul there (npu.s: npu_ple), in fp16 from e in fp16; its items run by four
// tokens (q4_pes_item, q4_pgs_item).
q4_pf_ple:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x25, x2                         // pos0
        ldr     x22, [x19, #CTX_MMAP_BASE]
        ldr     x23, [x19, #CTX_DIM]
        ADR_L   x24, q4pp
        str     x20, [x24, #PP_TOKS]
        str     x3, [x24, #PP_NPU]
        ldr     x9, [x19, #CTX_DESC7]
        ldr     w10, [x22, #HDR7_PLE]
        add     x9, x9, x10, lsl #7
        str     x9, [x24, #PP_D7]
        cbnz    x25, 2f
        ldr     x0, [x19, #CTX_BUF_RING]        // the ring from zero
        mov     x1, #(PLE_RING * HC * 4)
        mul     x1, x1, x23
1:      stp     xzr, xzr, [x0], #16
        subs    x1, x1, #16
        b.ne    1b
2:      cmp     x25, x21
        b.hs    6f
        sub     x26, x21, x25
        ldr     x10, [x24, #PP_NPU]
        cmp     x26, #MAX_BATCH
        ccmp    x10, #0, #0, hi
        mov     x9, #MAX_BATCH
        csel    x26, x26, x9, ne                // B
        str     x25, [x24, #PP_POS0]
        str     x26, [x24, #PP_B]
        ldr     x9, [x19, #CTX_BUF_MH]
        mul     x11, x25, x23
        add     x9, x9, x11, lsl #4
        str     x9, [x24, #PP_HROW]
        cbz     x10, 20f
        str     xzr, [x24, #PP_G]               // on the NPU
        stp     xzr, xzr, [x24, #PP_GN]
        mov     x0, #NPU_M_PLE
        mov     x1, x26
        mov     x2, #NPU_L_PLE
        mov     x3, #0
        bl      npu_mm_in
        ADR_L   x0, q4_pes_item                 // e of each token, into its input
        add     x1, x26, #3
        lsr     x1, x1, #2
        bl      tp_for
        mov     x0, #NPU_L_PLE
        bl      npu_mm_run
        cbnz    x0, 7f                          // the NPU's error
        ADR_L   x0, q4_pgs_item
        add     x1, x26, #3
        lsr     x1, x1, #2
        bl      tp_for
        b       22f
20:
        mov     x0, x25                         // the first g tokens' keys and
        mov     x1, x26                         // values on the GPU (x1: their
        bl      gpux_pple                       // rows); with --gpu-check the
        mov     x27, x0                         // CPU's for all, the GPU's
        str     x1, [x24, #PP_GROW]             // compared
        ADR_L   x9, gx_check
        ldr     x9, [x9]
        cmp     x9, #0
        csel    x28, x27, xzr, eq               // the CPU's from token x28
        str     x28, [x24, #PP_G]
        str     x28, [x24, #PP_GN]
        cmp     x28, x26
        b.hs    21f
        ADR_L   x0, q4_pe_item                  // e of each token
        sub     x1, x26, x28
        bl      tp_for
        mul     x10, x28, x23
        ldr     x9, [x24, #PP_D7]
        ldr     x0, [x9, #D7_PK]                // keys
        add     x0, x0, x22
        ldr     x1, [x19, #CTX_BUF_BPE]
        add     x1, x1, x10, lsl #2
        ldr     x2, [x19, #CTX_BUF_BHG]
        add     x2, x2, x10, lsl #4
        lsl     x3, x23, #2
        mov     x4, x23
        sub     x5, x26, x28
        bl      q4_bmm
        mul     x10, x28, x23
        ldr     x9, [x24, #PP_D7]
        ldr     x0, [x9, #D7_PV]                // values
        add     x0, x0, x22
        ldr     x1, [x19, #CTX_BUF_BPE]
        add     x1, x1, x10, lsl #2
        ldr     x2, [x19, #CTX_BUF_BPV]
        add     x2, x2, x10, lsl #2
        mov     x3, x23
        mov     x4, x23
        sub     x5, x26, x28
        bl      q4_bmm
        cmp     x28, x27                        // --gpu-check: the GPU's against
        b.eq    21f                             // them
        mov     x0, x25
        mov     x1, x27
        ldr     x2, [x19, #CTX_BUF_BHG]
        ldr     x3, [x19, #CTX_BUF_BPV]
        bl      gpux_pcheck
21:     ADR_L   x0, q4_pg_item
        mov     x1, x26
        bl      tp_for
22:     ADR_L   x0, q4_pc_item
        mov     x1, x26
        bl      tp_for
        cmp     x26, #PLE_RING                  // the last PLE_RING rows into
        mov     x9, #PLE_RING                   // the ring
        csel    x9, x26, x9, lo
        sub     x9, x26, x9                     // first row to keep
3:      cmp     x9, x26
        b.hs    5f
        add     x10, x25, x9                    // its position
        mov     x11, #PLE_RING
        udiv    x12, x10, x11
        msub    x12, x12, x11, x10              // its slot
        lsl     x13, x23, #4                    // HC x dim floats
        ldr     x0, [x19, #CTX_BUF_RING]
        madd    x0, x12, x13, x0
        ldr     x1, [x19, #CTX_BUF_BGN]
        madd    x1, x9, x13, x1
        mov     x2, x13
4:      ldp     q0, q1, [x1], #32
        stp     q0, q1, [x0], #32
        subs    x2, x2, #32
        b.ne    4b
        add     x9, x9, #1
        b       3b
5:      add     x25, x25, x26
        b       2b
6:      mov     x0, x20                         // the next token's context
        mov     x1, x21
        bl      q4_ple_ctx
        mov     x0, #0
7:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void q4_ple_ctx(const uint32 *toks x0, uint64 n x1): PLE's context as
// after tokens 0 .. n - 1 (n >= 1): E1 the last token, E2 the one before
// unless the sequence is cut at the PLE's eos (also --mtp-spec's passes that
// keep their first tokens only). Leaf, x9-x12.
q4_ple_ctx:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_MMAP_BASE]
        ldr     w12, [x10, #(HDR7_PLE + 16)]
        sub     x10, x1, #1
        ldr     w10, [x0, x10, lsl #2]          // E1: the last token
        mov     w11, w12
        cmp     x1, #2
        b.lo    1f
        cmp     w10, w12
        b.eq    1f
        sub     x11, x1, #2
        ldr     w11, [x0, x11, lsl #2]          // E2: the one before, unless cut
1:      add     x9, x9, #CTX_PLE_CTX
        stp     w10, w11, [x9]
        ret

// void q4_pe_item(uint64 i x0): e of token t = PP_G + i of the pass into its
// row of buf_bpe, its context from the prompt's IDs
q4_pe_item:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, q4pp
        ldr     x10, [x9, #PP_G]
        add     x13, x0, x10                    // t
        ldr     x1, [x9, #PP_POS0]
        add     x1, x1, x13                     // p
        ldr     x0, [x9, #PP_TOKS]
        ADR_L   x12, g_ctx
        ldr     w14, [x12, #CTX_DIM]
        mul     x14, x14, x13
        ldr     x3, [x12, #CTX_BUF_BPE]
        add     x3, x3, x14, lsl #2
        bl      q4_ctx_at
        bl      q4_e
        ldp     x29, x30, [sp], #16
        ret

// void q4_pes_item(uint64 g x0): q4_pe_item of tokens 4 g .. 4 g + 3 of a pass
// on the NPU (fewer in the last group), and their e into the matmul's input
q4_pes_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        lsl     x19, x0, #2                     // t0
        ADR_L   x9, q4pp
        ldr     x20, [x9, #PP_B]
        add     x10, x19, #4
        cmp     x20, x10
        csel    x20, x20, x10, lo               // the group's end
        mov     x21, x19
1:      mov     x0, x21
        bl      q4_pe_item
        add     x21, x21, #1
        cmp     x21, x20
        b.lo    1b
        ADR_L   x9, g_ctx
        ldr     x22, [x9, #CTX_DIM]
        ldr     x21, [x9, #CTX_BUF_BPE]
        mul     x10, x19, x22
        add     x21, x21, x10, lsl #2           // their rows
        sub     x10, x20, x19
        cmp     x10, #4
        b.lo    2f
        mov     x0, x19
        mov     x1, x21
        lsl     x2, x22, #2
        mov     x3, #0
        lsr     x4, x22, #3
        bl      npu_scatter4
        b       9f
2:      mov     x0, x19
        mov     x1, x21
        mov     x2, #0
        lsr     x3, x22, #3
        bl      npu_scatter
        add     x21, x21, x22, lsl #2
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    2b
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q4_pgs_item(uint64 g x0): the keys and values of tokens 4 g .. 4 g + 3
// (fewer in the last group) from the NPU's outputs into their rows of buf_bhg
// and buf_bpv, then q4_pg_item of each
q4_pgs_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        lsl     x19, x0, #2                     // t0
        ADR_L   x9, q4pp
        ldr     x20, [x9, #PP_B]
        add     x10, x19, #4
        cmp     x20, x10
        csel    x20, x20, x10, lo               // the group's end
        ADR_L   x9, g_ctx
        ldr     x22, [x9, #CTX_DIM]
        mul     x10, x19, x22
        ldr     x23, [x9, #CTX_BUF_BHG]
        add     x23, x23, x10, lsl #4           // their keys (HC dim)
        ldr     x24, [x9, #CTX_BUF_BPV]
        add     x24, x24, x10, lsl #2           // their values (dim)
        sub     x10, x20, x19
        cmp     x10, #4
        b.lo    2f
        mov     x0, x19
        mov     x1, #0
        mov     x2, x22                         // (planes of 4)
        mov     x3, x23
        lsl     x4, x22, #4
        mov     x5, #0
        bl      npu_gather4
        mov     x0, x19
        mov     x1, x22
        lsr     x2, x22, #2
        mov     x3, x24
        lsl     x4, x22, #2
        mov     x5, #0
        bl      npu_gather4
        b       4f
2:      mov     x21, x19
3:      mov     x0, x21
        mov     x1, #0
        mov     x2, x22
        mov     x3, x23
        mov     x4, #0
        bl      npu_gather
        mov     x0, x21
        mov     x1, x22
        lsr     x2, x22, #2
        mov     x3, x24
        mov     x4, #0
        bl      npu_gather
        add     x23, x23, x22, lsl #4
        add     x24, x24, x22, lsl #2
        add     x21, x21, #1
        cmp     x21, x20
        b.lo    3b
4:      mov     x0, x19
        bl      q4_pg_item
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    4b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// (w0, w1, w2) q4_ctx_at(const uint32 *toks x0, uint64 p x1): q4_e's context
// of position p: w0 its token, w1 E1 = the token before (eos at 0), w2 E2 =
// the one before that, unless the token before is eos or p < 2 (then eos).
// Leaf, x9-x11.
q4_ctx_at:
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_MMAP_BASE]
        ldr     w9, [x9, #(HDR7_PLE + 16)]      // eos
        mov     x10, x0
        mov     x11, x1
        ldr     w0, [x10, x11, lsl #2]
        mov     w1, w9
        mov     w2, w9
        cbz     x11, 1f
        sub     x11, x11, #1
        ldr     w1, [x10, x11, lsl #2]
        cbz     x11, 1f
        cmp     w1, w9
        b.eq    1f
        sub     x11, x11, #1
        ldr     w2, [x10, x11, lsl #2]
1:      ret

// (x0, x1) q4_pkv16(void): the BF16 rows of the PLE layer's key and value
// projections (q4_ple_bf16), else 0, 0 (no PLE, or its rows stay F32). Leaf,
// x9-x15.
q4_pkv16:
        ADR_L   x9, g_ctx
        mov     x0, #0
        mov     x1, #0
        ldr     x10, [x9, #CTX_Q4F]
        tbz     x10, #1, 9f                     // Q4F_PLE
        ldr     x13, [x9, #CTX_MMAP_BASE]
        ldr     x10, [x9, #CTX_DESC7]
        ldr     w11, [x13, #HDR7_PLE]
        add     x10, x10, x11, lsl #7           // its descriptor
        ldr     x14, [x10, #D7_PK]
        add     x14, x14, x13
        ldr     x15, [x10, #D7_PV]
        add     x15, x15, x13
        Q4BF16  x14, x0
        Q4BF16  x15, x1
        cmp     x0, #0
        ccmp    x1, #0, #4, ne
        csel    x0, x0, xzr, ne
        csel    x1, x1, xzr, ne
9:      ret

// void q4_pg_item(uint64 t x0): token t of the pass: its key normalized into
// buf_bhg, its streams into buf_bhn, the gates (buf_bpg), g v (buf_bgv) and
// its normalized copy (buf_bgn), as q4_ple. The key and the value: the CPU's
// (buf_bhg, buf_bpv), or for the pass's first PP_GN tokens the GPU's (a row
// of PP_GROW's: the HC keys, then the value; out of the CPUs' caches first,
// gpux.s), which no CPU writes.
q4_pg_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x20, x0
        ldr     x21, [x19, #CTX_DIM]
        mul     x22, x20, x21
        lsl     x22, x22, #4                    // the token's [HC][dim] offset
        ldr     x23, [x19, #CTX_MMAP_BASE]
        ADR_L   x24, q4pp
        ldr     x9, [x24, #PP_GN]
        ldr     x27, [x24, #PP_GROW]
        ldr     x24, [x24, #PP_D7]
        cmp     x20, x9
        b.hs    11f
        add     x10, x21, x21, lsl #2           // the GPU's: (HC + 1) dim floats
        lsl     x1, x10, #2                     // a row
        mul     x10, x1, x20
        add     x27, x27, x10                   // its keys
        add     x28, x27, x21, lsl #4           // its value
        mov     x0, x27
        bl      gpu_cache_inval
        b       12f
11:     ldr     x27, [x19, #CTX_BUF_BHG]        // the CPU's (the keys in place)
        add     x27, x27, x22
        ldr     x28, [x19, #CTX_BUF_BPV]
        mul     x9, x20, x21
        add     x28, x28, x9, lsl #2
12:     mov     x25, #0
1:      mul     x26, x25, x21
        lsl     x26, x26, #2
        ldr     x0, [x19, #CTX_BUF_BHG]
        add     x0, x0, x22
        add     x0, x0, x26
        add     x1, x27, x26
        ldr     x2, [x24, #D7_PNK]
        add     x2, x2, x23
        add     x2, x2, x26
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x0, [x19, #CTX_BUF_BHN]
        add     x0, x0, x22
        add     x0, x0, x26
        ADR_L   x9, q4pp
        ldr     x1, [x9, #PP_HROW]
        add     x1, x1, x22
        add     x1, x1, x26
        ldr     x2, [x24, #D7_PNQ]
        add     x2, x2, x23
        add     x2, x2, x26
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x25, x25, #1
        cmp     x25, #HC
        b.lo    1b
        ldr     x0, [x19, #CTX_BUF_BHG]
        add     x0, x0, x22
        ldr     x1, [x19, #CTX_BUF_BHN]
        add     x1, x1, x22
        ldr     x2, [x19, #CTX_BUF_BPG]
        add     x2, x2, x20, lsl #4
        bl      q4_gates
        mov     x25, #0
2:      mul     x26, x25, x21
        lsl     x26, x26, #2
        ldr     x0, [x19, #CTX_BUF_BGV]
        add     x0, x0, x22
        add     x0, x0, x26
        mov     x1, x28
        ldr     x9, [x19, #CTX_BUF_BPG]
        add     x9, x9, x20, lsl #4
        ldr     s0, [x9, x25, lsl #2]
        mov     x2, x21
        bl      q4_scale
        ldr     x0, [x19, #CTX_BUF_BGN]
        add     x0, x0, x22
        add     x0, x0, x26
        ldr     x1, [x19, #CTX_BUF_BGV]
        add     x1, x1, x22
        add     x1, x1, x26
        ldr     x2, [x24, #D7_PNC]
        add     x2, x2, x23
        add     x2, x2, x26
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x25, x25, #1
        cmp     x25, #HC
        b.lo    2b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void q4_pc_item(uint64 t x0): token t of the pass: its streams += g v +
// silu(the taps over the normalized g v of positions p - 9, p - 6, p - 3, p:
// rows of the pass, else the ring)
q4_pc_item:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        ADR_L   x19, g_ctx
        mov     x20, x0                         // t
        ldr     x21, [x19, #CTX_DIM]
        lsl     x22, x21, #4                    // a row's bytes
        ADR_L   x9, q4pp
        ldr     x23, [x9, #PP_POS0]
        add     x23, x23, x20                   // p
        mov     x24, #9                         // d = 9, 6, 3, 0: the 4 sources
        sub     sp, sp, #32                     // (their rows on the stack)
1:      subs    x10, x23, x24                   // q = p - d
        b.mi    2f                              // before the prompt: a zero slot
        ADR_L   x9, q4pp
        ldr     x11, [x9, #PP_POS0]
        cmp     x10, x11
        b.lo    2f
        sub     x10, x10, x11                   // a row of the pass
        ldr     x12, [x19, #CTX_BUF_BGN]
        madd    x12, x10, x22, x12
        b       3f
2:      add     x10, x10, #(4 * PLE_RING)       // the ring's slot (q mod 10)
        mov     x11, #PLE_RING
        udiv    x13, x10, x11
        msub    x10, x13, x11, x10
        ldr     x12, [x19, #CTX_BUF_RING]
        madd    x12, x10, x22, x12
3:      mov     x13, #3
        mov     x14, #9
        sub     x14, x14, x24
        udiv    x14, x14, x13                   // k = (9 - d) / 3
        str     x12, [sp, x14, lsl #3]
        subs    x24, x24, #3
        b.pl    1b
        ldp     x0, x1, [sp]
        ldp     x2, x3, [sp, #16]
        add     sp, sp, #32
        ADR_L   x9, q4pp
        ldr     x4, [x9, #PP_D7]
        ldr     x4, [x4, #D7_PTAPS]
        ldr     x10, [x19, #CTX_MMAP_BASE]
        add     x4, x4, x10
        mul     x10, x20, x22
        ldr     x5, [x19, #CTX_BUF_BGV]
        add     x5, x5, x10
        ldr     x6, [x9, #PP_HROW]
        add     x6, x6, x10
        lsl     x7, x21, #2
        bl      q4_conv
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void q4_bmm(const float *W x0, const float *x x1, float *out x2, uint64 M
// x3, uint64 K x4, uint64 B x5): out[t] = W x[t] for the B rows of x (K
// floats each) and of out (M), F32 rows, by the pool in items of 32 rows
// (each row read once for all B tokens)
q4_bmm:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, q4pp
        Q4BF16  x0, x13                         // its BF16 rows, if any
        str     x13, [x9, #PP_W16]
        str     x0, [x9, #PP_W]
        str     x1, [x9, #PP_X]
        str     x2, [x9, #PP_O]
        str     x4, [x9, #PP_K]
        str     x3, [x9, #PP_M]
        str     x5, [x9, #PP_B]
        ADR_L   x0, q4_bmm_item
        lsr     x1, x3, #5
        bl      tp_for
        ldp     x29, x30, [sp], #16
        ret

q4_bmm_item:
        ADR_L   x9, q4pp
        ldr     x5, [x9, #PP_B]                 // BF16 rows: each row widened
        ldr     x10, [x9, #PP_W16]              // once for four tokens
        cbz     x10, 1f                         // (bf16_rows, the same bits)
        ldr     x3, [x9, #PP_K]
        lsl     x11, x0, #5                     // first row
        mul     x12, x11, x3
        add     x0, x10, x12, lsl #1
        ldr     x1, [x9, #PP_X]
        ldr     x2, [x9, #PP_O]
        add     x2, x2, x11, lsl #2
        mov     x4, #32
        lsl     x6, x3, #2
        ldr     x7, [x9, #PP_M]
        lsl     x7, x7, #2
        b       bf16_rows
1:      stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x9, q4pp
        ldr     x19, [x9, #PP_K]
        ldr     x10, [x9, #PP_W16]
        cmp     x10, #0
        mov     x11, #4
        mov     x12, #2
        csel    x11, x12, x11, ne
        mul     x20, x19, x11                   // a W row's bytes (F32 or BF16)
        lsl     x21, x0, #5                     // first row
        ldr     x22, [x9, #PP_M]
        ldr     x23, [x9, #PP_B]
        mov     x24, #0                         // token
1:      cmp     x24, x23
        b.hs    9f
        mov     x25, #0                         // group of 4 rows
2:      ADR_L   x9, q4pp
        ldr     x0, [x9, #PP_X]
        mul     x10, x24, x19
        add     x0, x0, x10, lsl #2
        add     x26, x21, x25, lsl #2           // row
        ldr     x1, [x9, #PP_W16]
        cbnz    x1, 3f
        ldr     x1, [x9, #PP_W]
3:      madd    x1, x26, x20, x1
        add     x2, x1, x20
        add     x3, x2, x20
        add     x4, x3, x20
        mov     x5, x19
        ldr     x6, [x9, #PP_O]
        madd    x10, x24, x22, x26
        add     x6, x6, x10, lsl #2
        mov     x7, #4
        ldr     x9, [x9, #PP_W16]
        cbnz    x9, 4f
        bl      moe_dot4
        b       5f
4:      bl      moe_dot4_bf16
5:      add     x25, x25, #1
        cmp     x25, #8
        b.lo    2b
        add     x24, x24, #1
        b       1b
9:      ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

        .section .rodata
        .p2align 4
iq4nl_kv:  .byte -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        .p2align 3
q4_consts: .double 1e-6, 700.0
q4bf_msg1: .asciz "[asm-llm] ple    : key and value rows in BF16 (exactly the F32 values), "
q4bf_msg2: .asciz " MiB\n"
q4r16_msg1: .asciz "[asm-llm] rows   : in BF16 (exactly the F32 values): routers "
q4r16_msg2: .asciz ", DeltaNet b and a "
q4r16_msg3: .asciz ", the indexer "
q4r16_msg4: .asciz "; "

        .section .rodata
        .balign 16
q4_sigt_lanes: .word 0, 1, 2, 3
        .bss
        .balign 8
        .global g_dense_wt
g_dense_wt: .skip 16                    // v7: g_wt's first four numbers for the trunk's
                                        // dense rows (WTI_*)
        .balign 64
q4_sigt:        .skip   65536 * 4               // sigmoid of every fp16 pattern (q4_sigt_fill)
q4_sigt_ok:     .skip   8
        .bss
        .p2align 3
q4_mvp: .skip   48
q4_mxp: .skip   24                              // q4_mix's items: the norm's weights, out; q4_add's y
q4pp:   .skip   184
q4_bf16: .skip  16 * (Q4BF_MAX + 1)             // pairs of F32 rows, their BF16 copy (PLE's key and
                                                // value, the indexer's); a zero pair ends them
q4_r16: .skip   16 * Q4R16_MAX                  // per layer: the router's BF16 rows, b and a's (R16)
q4ask_up:   .skip 8                             // the asker: 0 not started, 1 none, else
                                                // q4_ask_start's answer + 1
q4ask_mask: .skip 8                             // its CPUs
        .p2align 6
q4ask_gen:  .skip 4                             // a futex word: more work each time
q4ask_idle: .skip 4                             // 1: asleep on it
q4ask_post: .skip 4                             // the ring: tokens written
q4ask_took: .skip 4                             // and taken
        .p2align 4
q4ask_job:  .skip 16                            // a prompt: end << 32 | the next token; its IDs
q4ask_emb:  .skip 16                            // the embedding: the next byte to read, its end
q4ask_ring: .skip 16 << Q4ASK_LOG               // a token, the one before, the one before that
q4ask_stack: .skip Q4ASK_STACK
