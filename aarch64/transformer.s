// ============================================================================
// transformer.s — model loader + Qwen3 / LFM2-700M forward pass (AArch64 port)
// Same structure as shared/transformer.asm: fused QKV and gate+up matmuls,
// per-head QK-norm, split-half RoPE, head-major KV cache, parallel GQA.
// Supported: .asmbin v2 (fp16 block scales), v4 (v2 with Q4_0 / Q4_K
// projections and a Q4_0 embedding, matmulq4.s) and the fixed ALF2 layout of LiquidAI/LFM2-700M,
// whose short-convolution layers take the place of attention in 10 of 16
// layers (lfm2.s); only attention layers get KV slots.
// ============================================================================
        .include "constants.s"

        .text
        .global g_ctx, model_init, transformer_forward, gqa_attn_head, transformer_forward_batch
        .global g_wt, g_kv16, g_proj_off, g_q4_on, g_batch_cap
        .global moe_prefill, fb_mm, mm_item, fb_rows, fb_m
        .global fb_t0
        .global norm_item, fb_norm, fb_res, g_kv_off, g_lmh_ptr, g_lmh_wt, emb_row, g_emb_rs
        .global g_lmh_kt, g_lmh_late, g_lmh_lazy, lmh_settle
        .global emb_ask
        .global attn_pair_item, ap_qsrc, npu_norm_item, npu_silu_item, fb_post
        .global msg_npu_err, g_ovl_path, g_ovl_sum
        .global ap_scores4, ap_scores4_256, ap_vl4k, kv_f16_f32

        .macro ALIGN64 reg
        add     \reg, \reg, #63
        and     \reg, \reg, #~63
        .endm

// g_ktab = 40 * g_wt[idx]: the kernels of the weight type of projection idx
// (0 q .. 6 down) for the next matmul job (SET_KTAB_LMH, constants.s: the LM
// head's); the main thread sets it before it publishes the job. Clobbers x9, x10.
        .macro  SET_KTAB idx
        ADR_L   x9, g_wt
        ldr     w10, [x9, #(4 * \idx)]
        mov     x9, #40
        mul     x10, x10, x9
        ADR_L   x9, g_ktab
        str     x10, [x9]
        .endm

// int64 model_init(const char *path x0, uint64 max_seq x1, int hugepages x2, int repack x3)
// (repack 2: none at all, for --tokenize)
// Returns 0 or a negative error code.
model_init:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        ADR_L   x19, g_ctx
        mov     x22, x1                 // max_seq override
        mov     x25, x2                 // hugepages
        str     x3, [sp, #72]           // repack
        bl      sys_open_ro
        cmp     x0, #0
        b.lt    .Lerr_open
        mov     x20, x0                 // fd
        bl      sys_fstat_size
        cmp     x0, #0
        b.le    .Lerr_close
        mov     x21, x0                 // file size
        ldr     x0, [sp, #72]           // repacking? then THP goes to the repacked copy
        cbnz    x0, 4f
        cbz     x25, 4f
        // --norepack with huge pages: a v4 file with Q4 tensors is repacked all
        // the same (the Q4 kernels need it), so map it instead of copying it
        sub     sp, sp, #128
        mov     x0, x20
        mov     x1, sp
        mov     x2, #128
        mov     x3, #0
        mov     x8, #SYS_pread64
        svc     #0
        cmp     x0, #128
        b.ne    41f
        ldr     w0, [sp, #HDR_MAGIC]
        ldr     w1, =ASMBIN_MAGIC
        cmp     w0, w1
        b.ne    41f
        ldr     w0, [sp, #HDR_VERSION]
        cmp     w0, #ASMBIN_VERSION_V6  // v6 and v7: repacked all the same too,
        b.hs    43f                     // and the source's pages dropped: they
        cmp     w0, #ASMBIN_VERSION_V4  // have to come back from the file
        ccmp    w0, #ASMBIN_VERSION_V5, #4, ne
        b.ne    41f
        ldr     w0, [sp, #HDR_FLAGS]
        tst     w0, #(HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4_EMBED)
        b.eq    41f
43:     add     sp, sp, #128
        mov     x0, #1
        str     x0, [sp, #72]
        b       4f
41:     add     sp, sp, #128
        b       .Lhuge
4:
        mov     x0, x21
        mov     x1, x20
        bl      sys_mmap_file
        mov     x23, x0
        b       .Lmapped
.Lhuge: // anonymous copy on 2 MiB transparent huge pages
        mov     x24, #(2 << 20)
        add     x0, x21, x24
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    .Lmapped_err
        add     x23, x0, x24
        sub     x23, x23, #1
        and     x23, x23, #~((2 << 20) - 1)   // 2 MiB aligned base
        add     x1, x21, x24
        sub     x1, x1, #1
        and     x1, x1, #~((2 << 20) - 1)
        mov     x0, x23
        mov     x2, #MADV_HUGEPAGE
        bl      sys_madvise
        mov     x0, x20
        mov     x1, x23
        mov     x2, x21
        bl      sys_read_all
        cmp     x0, x21
        b.ne    .Lmapped_err
.Lmapped:
        mov     x0, x20
        bl      sys_close
        cmn     x23, #4096
        b.hi    .Lerr_mmap
        ADR_L   x9, g_ovl_path          // --overlay: its pages over the file's
        ldr     x0, [x9]
        cbz     x0, 42f
        mov     x1, x23
        mov     x2, x21
        bl      ovl_map
        cbnz    x0, .Lerr_ovl
42:
        // header checks: ALF2 (LFM2-700M, fixed layout, fp16 scales) or
        // .asmbin version 2 with fp16 scales
        cmp     x21, #128
        b.lo    .Lerr_hdr
        str     xzr, [x19, #CTX_IS_LFM2]
        ldr     w0, [x23, #HDR_MAGIC]
        ldr     w1, =ALF2_MAGIC
        cmp     w0, w1
        b.ne    5f
        mov     x0, x23
        mov     x1, x21
        bl      lfm2_validate
        cbnz    w0, .Lerr_hdr
        mov     x0, #1
        str     x0, [x19, #CTX_IS_LFM2]
        b       6f
5:      ldr     w1, =ASMBIN_MAGIC
        cmp     w0, w1
        b.ne    .Lerr_hdr
        str     xzr, [x19, #CTX_IS_MOE]
        str     xzr, [x19, #CTX_IS_HYB]
        str     xzr, [x19, #CTX_IS_Q4]
        str     xzr, [x19, #CTX_Q4F]
        ldr     w0, [x23, #HDR_VERSION]
        cmp     w0, #ASMBIN_VERSION_V5  // v5: experts in place of the MLP; v6:
        ccmp    w0, #ASMBIN_VERSION_V6, #4, ne  // and layers of DeltaNet (q35.s);
        ccmp    w0, #ASMBIN_VERSION_V7, #4, ne  // v7: and hyper-connections (q4.s)
        b.ne    55f
        cmp     x21, #HEADER_V7
        b.lo    .Lerr_hdr
        mov     x0, x23
        mov     x1, x21
        bl      moe_validate
        cbnz    w0, .Lerr_hdr
        ldr     w0, [x23, #HDR_VERSION]
        cmp     w0, #ASMBIN_VERSION_V5
        b.eq    6f
        ldr     w0, [x23, #HDR_FLAGS]
        tbz     w0, #7, .Lerr_hdr       // HDR_FLAG_HYBRID
        mov     x0, x23
        mov     x1, x21
        bl      q35_validate
        cbnz    w0, .Lerr_hdr
        ldr     w0, [x23, #HDR_VERSION]
        cmp     w0, #ASMBIN_VERSION_V7
        b.ne    6f
        mov     x0, x23
        mov     x1, x21
        bl      q4_validate
        cbnz    w0, .Lerr_hdr
        b       6f
55:     cmp     w0, #2                  // v2, or v4 with Q4_0 tensors
        ccmp    w0, #ASMBIN_VERSION_V4, #4, ne
        b.ne    .Lerr_hdr
6:      str     x23, [x19, #CTX_MMAP_BASE]
        str     x21, [x19, #CTX_MMAP_SIZE]
        .irp f, DIM, HIDDEN_DIM, N_LAYERS, N_HEADS, N_KV_HEADS, HEAD_DIM, VOCAB_SIZE, HT_MASK, EOS_1, EOS_2
        ldr     w0, [x23, #HDR_\f]
        str     x0, [x19, #CTX_\f]
        .endr
        ldr     w0, [x23, #HDR_RMS_EPS]
        str     w0, [x19, #CTX_RMS_EPS]
        ldr     w0, [x23, #HDR_ROPE_THETA]
        str     w0, [x19, #CTX_ROPE_THETA]
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x0, #MAX_LAYERS
        b.hi    .Lerr_hdr
        ldr     x0, [x23, #HDR_LAYER_STRIDE]
        str     x0, [x19, #CTX_LAYER_STRIDE]
        ldr     w0, [x23, #HDR_MAX_SEQ_LEN]
        cbz     x22, 1f
        cmp     x22, x0
        csel    x0, x22, x0, ls
1:      ldr     x1, [x19, #CTX_Q4F]     // with QSA whole blocks of rows
        tbz     x1, #2, 11f
        add     x0, x0, #(QSA_B - 1)
        and     x0, x0, #~(QSA_B - 1)
11:     str     x0, [x19, #CTX_MAX_SEQ]
        ldr     x0, [x19, #CTX_N_HEADS]
        ldr     x1, [x19, #CTX_HEAD_DIM]
        mul     x0, x0, x1
        str     x0, [x19, #CTX_Q_DIM]
        ldr     x0, [x19, #CTX_N_KV_HEADS]
        mul     x0, x0, x1
        str     x0, [x19, #CTX_KV_DIM]
        mov     x0, x23
        bl      layer_layout            // projection offsets and weight types
        cbnz    w0, .Lerr_hdr
        // tokenizer / weight pointers
        ldr     x0, [x23, #HDR_OFF_TOKENIZER]
        add     x0, x0, x23
        ldr     x1, [x0, #TOKH_OFF_B2T]
        add     x1, x1, x0
        str     x1, [x19, #CTX_B2T_PTR]
        ldr     x1, [x0, #TOKH_OFF_OFFSETS]
        add     x1, x1, x0
        str     x1, [x19, #CTX_TOK_OFFS_PTR]
        ldr     x1, [x0, #TOKH_OFF_BYTES]
        add     x1, x1, x0
        str     x1, [x19, #CTX_TOK_BYTES_PTR]
        ldr     x1, [x0, #TOKH_OFF_HT]
        add     x1, x1, x0
        str     x1, [x19, #CTX_HT_PTR]
        ldr     x0, [x23, #HDR_OFF_EMBED]
        add     x0, x0, x23
        str     x0, [x19, #CTX_EMB_PTR]
        ADR_L   x2, g_emb_wt            // LM head: the embedding when tied,
        ldr     w2, [x2]                // else the Q8_0 matrix at offset 112
        ADR_L   x1, g_lmh_off           // (v7 with Q4F_LMH6: asm Q6_K rows)
        ldr     x1, [x1]
        cbz     x1, 77f
        add     x0, x23, x1
        mov     w2, #0
        ldr     x9, [x19, #CTX_Q4F]
        mov     w10, #5
        tst     x9, #Q4F_LMH6
        csel    w2, w10, w2, ne
77:     ADR_L   x1, g_lmh_ptr
        str     x0, [x1]
        ADR_L   x1, g_lmh_wt
        str     w2, [x1]
        mov     w1, #40
        mul     w2, w2, w1
        ADR_L   x1, g_lmh_kt
        str     x2, [x1]
        ldr     x0, [x23, #HDR_OFF_LAYERS]
        add     x0, x0, x23
        str     x0, [x19, #CTX_LAYERS_PTR]
        ldr     x0, [x23, #HDR_OFF_FINAL_NORM]
        add     x0, x0, x23
        str     x0, [x19, #CTX_FINAL_NORM_PTR]
        ldr     x0, [x19, #CTX_N_LAYERS]        // the layers with state of their
        str     x0, [x19, #CTX_N_ALL]           // own (KV, QSA): with --mtp (v7)
        ADR_L   x9, g_mtp_path                  // the MTP block too, as layer
        ldr     x9, [x9]                        // n_layers (mtp_open)
        cbz     x9, 1f
        ldr     x9, [x19, #CTX_IS_Q4]
        cbz     x9, .Lerr_hdr
        bl      mtp_open
        cmp     x0, #0
        b.lt    .Lerr_hdr
1:
        // arena layout (relative offsets first)
        mov     x20, #0
        .macro ALLOC field, bytes
        ALIGN64 x20
        str     x20, [x19, #\field]
        add     x20, x20, \bytes
        .endm
        ldr     x1, [x19, #CTX_DIM]
        lsl     x1, x1, #2
        ALLOC   CTX_BUF_X, x1
        ALLOC   CTX_BUF_XB, x1
        ldr     x1, [x19, #CTX_Q_DIM]   // q, k, v contiguous for the fused matmul
        lsl     x1, x1, #2
        ALLOC   CTX_BUF_Q, x1
        ldr     x2, [x19, #CTX_KV_DIM]
        lsl     x2, x2, #2
        str     x20, [x19, #CTX_BUF_K]
        add     x20, x20, x2
        str     x20, [x19, #CTX_BUF_V]
        add     x20, x20, x2
        ldr     x3, [x19, #CTX_IS_HYB]  // v6: the gate rows after v, or the q,
        cbz     x3, 58f                 // k, v, z of DeltaNet, from buf_q on
        add     x3, x1, x2
        lsl     x3, x3, #1
        ldr     x4, [x19, #CTX_NKH]
        ldr     x5, [x19, #CTX_NVH]
        add     x4, x4, x5
        lsl     x4, x4, #10
        cmp     x3, x4
        csel    x3, x3, x4, hs
        sub     x3, x3, x1
        sub     x3, x3, x2, lsl #1
        add     x20, x20, x3
58:     ALLOC   CTX_BUF_ATT_OUT, x1
        ldr     x1, [x19, #CTX_N_HEADS]
        ldr     x2, [x19, #CTX_MAX_SEQ]
        mul     x1, x1, x2
        lsl     x1, x1, #2
        ALLOC   CTX_BUF_ATT_SCR, x1
        ldr     x1, [x19, #CTX_HIDDEN_DIM]   // gate, up contiguous
        lsl     x1, x1, #2
        ALLOC   CTX_BUF_GATE, x1
        str     x20, [x19, #CTX_BUF_UP]
        add     x20, x20, x1
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        lsl     x1, x1, #2
        ALLOC   CTX_BUF_LOGITS, x1
        ldr     x1, [x19, #CTX_HEAD_DIM]
        lsl     x1, x1, #2              // (head_dim/2) doubles
        ALLOC   CTX_BUF_INV_FREQ, x1
        lsr     x1, x1, #1
        ALLOC   CTX_BUF_COS, x1
        ALLOC   CTX_BUF_SIN, x1
        // KV cache slots: every layer of Qwen3, only the attention layers of
        // LFM2 (descriptor field 0); g_kv_off[l] = byte offset of layer l;
        // f32 elements, or f16 with --kv f16 (g_kv16)
        ldr     x1, [x19, #CTX_MAX_SEQ]
        ldr     x2, [x19, #CTX_KV_DIM]
        mul     x1, x1, x2
        ADR_L   x9, g_kv16
        ldr     x9, [x9]
        mov     x10, #2
        sub     x10, x10, x9
        lsl     x1, x1, x10             // bytes of one layer slot
        ADR_L   x3, g_kv_off
        mov     x4, #0                  // layer
        mov     x5, #0                  // offset of the next slot
        ldr     x6, [x19, #CTX_LAYERS_PTR]
        ldr     x7, [x19, #CTX_IS_LFM2]
        ldr     x8, [x19, #CTX_IS_HYB]
        orr     x7, x7, x8
50:     ldr     x8, [x19, #CTX_N_ALL]
        cmp     x4, x8
        b.hs    52f
        str     x5, [x3, x4, lsl #3]
        cbz     x7, 51f
        ldr     x8, [x19, #CTX_LAYER_STRIDE]
        mul     x8, x4, x8
        ldr     x8, [x6, x8]
        cbz     x8, 53f                 // short convolution: no slot
51:     add     x5, x5, x1
53:     add     x4, x4, #1
        b       50b
52:     ALLOC   CTX_BUF_K_CACHE, x5
        ALLOC   CTX_BUF_V_CACHE, x5
        ldr     x7, [x19, #CTX_IS_LFM2]
        mov     x1, #0                  // LFM2 convolution history
        cbz     x7, 54f
        ldr     x1, [x19, #CTX_N_LAYERS]
        ldr     x2, [x19, #CTX_DIM]
        mul     x1, x1, x2
        lsl     x1, x1, #3              // two f32 planes of dim per layer
54:     ALLOC   CTX_BUF_CONV, x1
        ldr     x0, [x19, #CTX_IS_HYB]  // v6: the DeltaNet slots (states and
        cbz     x0, 59f                 // the convolution's history)
        ALIGN64 x20
        str     x20, [x19, #CTX_BUF_DN]
        mov     x0, x20
        bl      dn_alloc
        mov     x20, x0
        ldr     x1, [x19, #CTX_Q_DIM]   // the prompt's fused projections
        ldr     x2, [x19, #CTX_KV_DIM]  // (q35_prefill): [batch][rows]
        add     x1, x1, x2
        lsl     x1, x1, #1
        ldr     x2, [x19, #CTX_NKH]
        ldr     x3, [x19, #CTX_NVH]
        add     x2, x2, x3
        lsl     x2, x2, #8
        cmp     x1, x2
        csel    x1, x1, x2, hs
        lsl     x1, x1, #2
        ADR_L   x2, g_batch_cap
        ldr     x2, [x2]
        mul     x1, x1, x2
        ALLOC   CTX_BUF_DNB, x1
59:
        mov     x1, #(MAX_PROMPT_TOKENS * 4)
        ALLOC   CTX_BUF_PROMPT, x1
        mov     x1, #(MAX_GEN_TOKENS * 4)
        ALLOC   CTX_BUF_GEN, x1
        // batched prefill buffers (g_batch_cap tokens: MAX_BATCH, NPU_BATCH
        // with --npu)
        ADR_L   x2, g_batch_cap
        ldr     x2, [x2]
        ldr     x1, [x19, #CTX_DIM]
        lsl     x1, x1, #2
        mul     x1, x1, x2
        ALLOC   CTX_BUF_BX, x1
        ALLOC   CTX_BUF_BXB, x1
        ldr     x1, [x19, #CTX_KV_DIM]
        lsl     x1, x1, #1
        ldr     x3, [x19, #CTX_Q_DIM]
        add     x1, x1, x3
        lsl     x1, x1, #2
        mul     x1, x1, x2
        ALLOC   CTX_BUF_BQKV, x1
        ldr     x1, [x19, #CTX_Q_DIM]
        lsl     x1, x1, #2
        mul     x1, x1, x2
        ALLOC   CTX_BUF_BATT, x1
        ldr     x1, [x19, #CTX_HIDDEN_DIM]
        lsl     x1, x1, #3              // [gate | up]
        mul     x1, x1, x2
        ALLOC   CTX_BUF_BGU, x1
        ldr     x1, [x19, #CTX_HEAD_DIM]
        lsl     x1, x1, #1              // (head_dim / 2) floats
        mul     x1, x1, x2
        ALLOC   CTX_BUF_BCOS, x1
        ALLOC   CTX_BUF_BSIN, x1
        ldr     x1, [x19, #CTX_N_HEADS]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        mul     x1, x1, x3
        lsl     x1, x1, #2              // scores of every head of every token
        mul     x1, x1, x2
        ALLOC   CTX_BUF_BSCR, x1
        mov     x1, #0                  // experts (moe.s): router logits, the
        ldr     x2, [x19, #CTX_IS_MOE]  // choices and their weights, the
        cbz     x2, 57f                 // aligned outputs of the used ones
        ldr     x1, [x19, #CTX_N_USED]
        ldr     x2, [x19, #CTX_DIM]
        mul     x1, x1, x2
        ldr     x2, [x19, #CTX_N_EXP]
        add     x1, x1, x2
        lsl     x1, x1, #2
        add     x1, x1, #(8 * MOE_MAX_USED + 64)
57:     ALLOC   CTX_BUF_MOE, x1
        // the prompt of a model with experts (moe_prefill): max_seq rows of
        // the residual, of the experts' input and of their n_used outputs,
        // the choices and weights, the experts' lists (none without experts)
        ldr     x2, [x19, #CTX_IS_MOE]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        ldr     x4, [x19, #CTX_DIM]
        mul     x1, x3, x4
        lsl     x1, x1, #2
        cmp     x2, #0
        csel    x1, x1, xzr, ne
        ALLOC   CTX_BUF_MBX, x1
        ALLOC   CTX_BUF_MBXB, x1
        ldr     x5, [x19, #CTX_N_USED]
        mul     x1, x1, x5
        cmp     x2, #0
        csel    x1, x1, xzr, ne
        ALLOC   CTX_BUF_MY, x1
        mov     x1, #(8 * MOE_MAX_USED)
        mul     x1, x1, x3
        cmp     x2, #0
        csel    x1, x1, xzr, ne
        ALLOC   CTX_BUF_MSEL, x1
        ldr     x5, [x19, #CTX_N_USED]
        mul     x1, x3, x5
        ldr     x5, [x19, #CTX_N_EXP]
        mov     x9, #ME_MIN             // (groups of ME_MIN pairs or more, 8
        udiv    x9, x1, x9              // bytes each: early.s)
        add     x1, x1, x9, lsl #1
        add     x1, x1, x5, lsl #2
        add     x1, x1, #26
        lsl     x1, x1, #2
        cmp     x2, #0
        csel    x1, x1, xzr, ne
        ALLOC   CTX_BUF_MGRP, x1
        ldr     x1, [x19, #CTX_DIM]     // the experts' input rows quantized
        add     x1, x1, x1, lsr #2      // once a layer
        mul     x1, x1, x3
        cmp     x2, #0
        csel    x1, x1, xzr, ne
        ALLOC   CTX_BUF_MQ8, x1
        // v7 (q4.s): the streams, the normalized streams, the gate's logits,
        // r, PLE's e, value and g v, PLE's ring (none before v7)
        ldr     x2, [x19, #CTX_IS_Q4]
        ldr     x1, [x19, #CTX_DIM]
        lsl     x1, x1, #4              // HC x dim floats
        cmp     x2, #0
        csel    x1, x1, xzr, ne
        ALLOC   CTX_BUF_H, x1
        ALLOC   CTX_BUF_HN, x1
        ALLOC   CTX_BUF_HG, x1
        mov     x3, #4096
        csel    x3, x3, xzr, ne
        ALLOC   CTX_BUF_HR, x3
        add     x3, x1, x1, lsr #1      // e, value: 2 dim; g v: HC dim
        ALLOC   CTX_BUF_PE, x3
        ldr     x3, [x19, #CTX_Q4F]
        tst     x3, #Q4F_PLE
        mov     x3, #PLE_RING
        mul     x3, x3, x1
        csel    x3, x3, xzr, ne
        ALLOC   CTX_BUF_RING, x3
        // v7 prompt (q35_prefill): the streams and the MLP mixer's weights of
        // every token, the rows of a pass (g_batch_cap tokens)
        ldr     x2, [x19, #CTX_IS_Q4]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        mul     x4, x1, x3
        ALLOC   CTX_BUF_MH, x4
        lsl     x4, x3, #4
        cmp     x2, #0
        csel    x4, x4, xzr, ne
        ALLOC   CTX_BUF_INJF, x4
        ADR_L   x3, g_batch_cap
        ldr     x3, [x3]
        mul     x4, x1, x3
        ALLOC   CTX_BUF_BHN, x4
        ALLOC   CTX_BUF_BHG, x4
        ALLOC   CTX_BUF_BGN, x4
        ALLOC   CTX_BUF_BGV, x4
        mov     x4, #(Q4_RS * 4)
        mul     x4, x4, x3
        cmp     x2, #0
        csel    x4, x4, xzr, ne
        ALLOC   CTX_BUF_BHR, x4
        lsl     x4, x3, #4
        csel    x4, x4, xzr, ne
        ALLOC   CTX_BUF_BINJ, x4
        ALLOC   CTX_BUF_BPG, x4
        lsr     x4, x1, #2              // dim floats (x1 = HC dim floats or 0)
        mul     x4, x4, x3
        ALLOC   CTX_BUF_BPE, x4
        ALLOC   CTX_BUF_BPV, x4
        ALIGN64 x20
        str     x20, [x19, #CTX_ARENA_SIZE]
        mov     x0, x20
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    .Lerr_arena
        str     x0, [x19, #CTX_ARENA_BASE]
        add     x1, x19, #CTX_BUF_X     // relocate offsets to pointers
        mov     x2, #CTX_N_BUFS
2:      ldr     x3, [x1]
        add     x3, x3, x0
        str     x3, [x1], #8
        subs    x2, x2, #1
        b.ne    2b
        .irp f, MOE, MBX, MBXB, MY, MSEL, MGRP, MQ8, DN, DNB, H, HN, HG, HR, PE, RING, MH, INJF, BHN, BHG, BGN, BGV, BHR, BINJ, BPG, BPE, BPV
        ldr     x3, [x19, #CTX_BUF_\f]
        add     x3, x3, x0
        str     x3, [x19, #CTX_BUF_\f]
        .endr
        ldr     x0, [x19, #CTX_BUF_INV_FREQ]
        ldr     x1, [x19, #CTX_HEAD_DIM]
        ldr     x2, [x19, #CTX_IS_HYB]  // v6: RoPE on the first rot dims
        cbz     x2, 1f
        ldr     x1, [x19, #CTX_ROT]
1:      ldr     s0, [x19, #CTX_ROPE_THETA]
        bl      init_rope_freqs
        ldr     x0, [x19, #CTX_Q4F]     // QSA's buffers (qsa.s)
        tbz     x0, #2, 58f
        bl      qsa_init
        cmp     x0, #0
        b.lt    .Lerr_arena
58:     ldr     x0, [sp, #72]
        cmp     x0, #2                  // 2: no repack at all (--tokenize)
        b.eq    3f
        ADR_L   x1, g_q4_on             // the Q4 kernels need the repack
        ldr     w1, [x1]
        orr     x0, x0, x1
        cbz     x0, 3f
        mov     x0, x25
        bl      repack_model
        cmp     x0, #0
        b.lt    .Lret
        ADR_L   x9, mtp_on                      // the MTP block's matrices next
        ldr     x9, [x9]                        // to the repacked copy
        cbz     x9, 3f
        bl      mtp_repack
        cmp     x0, #0
        b.lt    .Lret
3:      ldr     x9, [x19, #CTX_IS_HYB]
        cbz     x9, 1f
        bl      emb_random
1:      mov     x0, #0
        b       .Lret
.Lmapped_err:
        mov     x0, x20
        bl      sys_close
.Lerr_mmap:
        mov     x0, #-2
        b       .Lret
.Lerr_close:
        mov     x0, x20
        bl      sys_close
.Lerr_open:
        mov     x0, #-1
        b       .Lret
.Lerr_hdr:
        mov     x0, #-3
        b       .Lret
.Lerr_ovl:
        mov     x0, #-5
        b       .Lret
.Lerr_arena:
        mov     x0, #-4
.Lret:  ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// int64 ovl_map(const char *path x0, uint8 *base x1, uint64 size x2) -> 0, or
// -1: the pages of an overlay (scripts/make_overlay.py) mapped over those of
// the model file of size bytes at base, so everything after it reads the other
// file they make. Its header: "ASMOVL1\0", the size, n, the CRC-32 of the pages
// (0 in older ones); then n entries of an offset, bytes (whole pages) and the
// 16 bytes that the model file has there; from the next whole page on, the
// entries' pages one after the other. All entries are checked before the first
// page is mapped.
ovl_map:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        mov     x19, x1                 // base
        mov     x20, x2                 // the model file's size
        bl      sys_open_ro
        cmp     x0, #0
        b.lt    8f
        mov     x21, x0                 // fd
        bl      sys_fstat_size
        mov     x22, x0                 // the overlay's size
        cmp     x22, #4096
        b.lt    7f
        mov     x1, x21
        bl      sys_mmap_file
        cmn     x0, #4096
        b.hi    7f
        mov     x23, x0                 // its header and entries
        ldr     x9, [x23]
        ldr     x10, =0x00314c564f4d5341 // "ASMOVL1\0"
        cmp     x9, x10
        b.ne    7f
        ldp     x9, x24, [x23, #8]      // n entries
        cmp     x9, x20
        b.ne    7f
        sub     x9, x24, #1
        lsr     x9, x9, #15             // 1 .. 32768 (mappings a process has)
        cbnz    x9, 7f
        lsl     x25, x24, #5
        add     x25, x25, #32
        add     x25, x25, #4095
        and     x25, x25, #~4095        // the first entry's pages
        cmp     x25, x22
        b.hi    7f
        add     x11, x20, #4095
        and     x11, x11, #~4095        // the end of the model's mapping
        add     x9, x23, #32
        mov     x10, x24
        mov     x12, x25
        mov     x13, #0                 // the end of the entry before
1:      ldp     x14, x15, [x9]          // offset, bytes
        orr     x16, x14, x15
        tst     x16, #4095
        b.ne    7f
        cbz     x15, 7f
        cmp     x14, x13
        b.lo    7f
        cmp     x14, x11
        b.hs    7f
        sub     x16, x11, x14
        cmp     x15, x16
        b.hi    7f
        add     x13, x14, x15
        sub     x16, x22, x12           // (x12 <= x22)
        cmp     x15, x16
        b.hi    7f
        add     x12, x12, x15
        add     x16, x19, x14           // made from this file?
        ldp     x16, x17, [x16]
        ldp     x14, x15, [x9, #16]
        cmp     x16, x14
        ccmp    x17, x15, #0, eq
        b.ne    7f
        add     x9, x9, #32
        subs    x10, x10, #1
        b.ne    1b
        add     x26, x23, #32
        mov     x27, x24
2:      ldp     x0, x1, [x26], #32
        add     x0, x19, x0
        mov     x2, #PROT_READ
        mov     x3, #(MAP_PRIVATE | MAP_FIXED)
        mov     x4, x21
        mov     x5, x25
        add     x25, x25, x1
        mov     x8, #SYS_mmap
        svc     #0
        cmn     x0, #4096
        b.hi    7f
        subs    x27, x27, #1
        b.ne    2b
        mov     x0, x23                 // which pages of which size (tkfile.s:
        lsl     x1, x24, #5             // tf_ident)
        add     x1, x1, #32
        bl      tf_crc
        ADR_L   x9, g_ovl_sum
        str     x0, [x9]
        mov     x0, x23
        mov     x1, x22
        bl      sys_munmap
        mov     x0, x21
        bl      sys_close
        mov     x0, #2
        ADR_L   x1, msg_ovl
        bl      write_cstr
        mov     x0, #2
        mov     x1, x25
        lsr     x1, x1, #20
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_ovl2
        bl      write_cstr
        mov     x0, #0
        b       9f
7:      mov     x0, x21
        bl      sys_close
8:      mov     x0, #-1
9:      ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// uint32 layer_layout(const void *hdr x0): offsets of the seven projections in
// a layer (g_proj_off) and their weight types (g_wt): Q8_0, or in a v4 file
// Q4_0 / Q4_K where HDR_Q4_MASK has the bit; rows of K + K/16 (Q8_0) or
// K/2 + K/16 (Q4) bytes, each matrix 64-byte aligned except k, v and up, which
// follow q, k and gate directly (fused matmuls); the layer size must match
// the header's stride. Also the embedding's type and row stride, g_q4_on,
// g_q4k_on, and g_lmh_off: 0 when the embedding is the LM head
// (HDR_FLAG_TIED_EMB, offset 112 = 0), else (Qwen3-8B) the offset 112 of a
// Q8_0 [vocab, dim] LM head with the embedding's row layout, 64-byte aligned
// and inside the file (the embedding is then Q8_0). Refused: anything else
// and K > Q8_MAX_K. w0 = 0 if valid (shared/transformer.asm has the same
// function).
layer_layout:
        ADR_L   x8, g_ctx
        mov     w9, #0                  // Q4 projections (mask)
        mov     w10, #0                 // their type (1 = Q4_0, 2 = Q4_K)
        mov     w11, #0                 // embedding type
        mov     x15, #0                 // offset of an untied LM head
        ldr     x1, [x8, #CTX_IS_LFM2]
        cbnz    x1, 6f                  // ALF2: Q8_0 descriptors, tied
        ldr     x15, [x0, #HDR_OFF_LM_HEAD]
        ldr     w2, [x0, #HDR_FLAGS]
        tbz     w2, #0, 1f              // HDR_FLAG_TIED_EMB
        cbnz    x15, 9f                 // tied: offset 112 = 0
        b       11f
1:      cbz     x15, 9f
        tst     x15, #63
        b.ne    9f
        cmp     x15, #128               // past the header
        b.lo    9f
        tbnz    w2, #4, 9f              // HDR_FLAG_Q4_EMBED
        ldr     x3, [x8, #CTX_DIM]
        ldr     x4, [x8, #CTX_Q4F]      // v7 (Q4F_LMH6): asm Q6_K rows, 210
        tbz     x4, #3, 13f             // bytes per 256 values
        tst     x3, #255
        b.ne    9f
        lsr     x3, x3, #8
        mov     x4, #210
        mul     x3, x3, x4
        b       14f
13:     add     x3, x3, x3, lsr #4      // Q8_0 row stride of dim
14:     ldr     x4, [x8, #CTX_VOCAB_SIZE]
        mul     x3, x3, x4
        adds    x3, x3, x15
        b.cs    9f
        ldr     x4, [x8, #CTX_MMAP_SIZE]
        cmp     x3, x4
        b.hi    9f
11:     ldr     x1, [x8, #CTX_IS_HYB]   // v6: descriptors (q35_validate), the
        cbz     x1, 12f                 // projections Q8_0, the experts Q4_K
        mov     w9, #0x80               // (g_q4_on: the repack; g_q4k_on: the
        mov     w10, #2                 // sums of the quantized x)
        b       6f
12:     ldr     w1, [x0, #HDR_VERSION]
        cmp     w1, #ASMBIN_VERSION_V4
        ccmp    w1, #ASMBIN_VERSION_V5, #4, ne
        b.ne    2f
        ldr     w2, [x0, #HDR_FLAGS]
        tbz     w2, #2, 9f              // FP16 scales
        ubfx    w11, w2, #4, #1         // Q4_0 embedding
        tbz     w2, #3, 2f
        ldr     w9, [x0, #HDR_Q4_MASK]
        and     w9, w9, #0x7f
        mov     w1, #0x7f
        cmp     w9, #0
        csel    w9, w1, w9, eq
        mov     w10, #1
        tbz     w2, #5, 2f
        mov     w10, #2                 // Q4_K
2:      and     w1, w9, #7              // the fused Q/K/V and gate/up matmuls
        cbz     w1, 21f                 // need one type per group
        cmp     w1, #7
        b.ne    9f
21:     and     w1, w9, #0x30
        cbz     w1, 22f
        cmp     w1, #0x30
        b.ne    9f
22:     ldr     x12, [x8, #CTX_DIM]
        ldr     x1, [x8, #CTX_HEAD_DIM]
        add     x12, x12, x1
        lsl     x12, x12, #3            // the four norm vectors come first
        mov     x13, #0                 // projection i
        mov     x7, #7                  // of seven, or q, k, v, o with experts
        ldr     x1, [x8, #CTX_IS_MOE]
        cbz     x1, 23f
        mov     x7, #4
23:     ADR_L   x14, proj_dims
3:      add     x1, x14, x13, lsl #1
        ldrb    w2, [x1]
        ldrb    w3, [x1, #1]
        ldr     x2, [x8, x2]            // M
        ldr     x3, [x8, x3]            // K
        cmp     x3, #Q8_MAX_K           // activation buffers, Q4_K header table
        b.hi    9f
        lsr     w4, w9, w13
        and     w4, w4, #1
        mul     w4, w4, w10             // type
        cbz     w4, 4f
        mov     x5, #63                 // Q4_0: K % 64 == 0, Q4_K: K % 256 == 0;
        mov     x6, #255                // rows K/2 + K/16
        cmp     w4, #2
        csel    x5, x6, x5, eq
        tst     x3, x5
        b.ne    9f
        lsr     x5, x3, #1
        add     x3, x5, x3, lsr #4
        b       5f
4:      add     x3, x3, x3, lsr #4      // Q8_0: rows K + K/16
5:      ADR_L   x5, g_wt
        str     w4, [x5, x13, lsl #2]
        add     x5, x12, #63
        and     x5, x5, #~63
        cmp     x13, #1                 // k, v, up: no padding before them
        ccmp    x13, #2, #4, ne
        ccmp    x13, #5, #4, ne
        b.ne    51f
        cmp     x5, x12
        b.ne    9f
51:     ADR_L   x6, g_proj_off
        str     x5, [x6, x13, lsl #3]
        madd    x12, x2, x3, x5
        add     x13, x13, #1
        cmp     x13, x7
        b.lo    3b
        add     x12, x12, #63
        and     x12, x12, #~63
        ldr     x1, [x8, #CTX_IS_MOE]   // experts: the router, F32 [experts][dim],
        cbz     x1, 52f                 // follows o
        ADR_L   x6, g_router_off
        str     x12, [x6]
        ldr     x1, [x8, #CTX_N_EXP]
        ldr     x2, [x8, #CTX_DIM]
        mul     x1, x1, x2
        add     x12, x12, x1, lsl #2
        add     x12, x12, #63
        and     x12, x12, #~63
52:
        ldr     x1, [x0, #HDR_LAYER_STRIDE]
        cmp     x12, x1
        b.ne    9f
6:      ADR_L   x5, g_lmh_off
        str     x15, [x5]
        ADR_L   x5, g_emb_wt
        str     w11, [x5]
        ldr     x3, [x8, #CTX_DIM]
        cbz     w11, 7f
        tst     x3, #63
        b.ne    9f
        lsr     x5, x3, #1
        add     x3, x5, x3, lsr #4
        b       8f
7:      add     x3, x3, x3, lsr #4
8:      ADR_L   x5, g_emb_rs
        str     x3, [x5]
        orr     w1, w9, w11
        cmp     w1, #0
        cset    w1, ne
        ADR_L   x5, g_q4_on
        str     w1, [x5]
        cmp     w9, #0
        ccmp    w10, #2, #0, ne
        cset    w1, eq
        ADR_L   x5, g_q4k_on            // quantization writes the x sums
        str     w1, [x5]
        mov     w0, #0
        ret
9:      mov     w0, #1
        ret

// repack_proj(src x0, dst x1, M x2, K x3, projection x4): repack_rows with the
// weight type of projection x4 (g_wt)
repack_proj:
        ADR_L   x9, g_wt
        ldr     w4, [x9, x4, lsl #2]
        b       repack_rows

// emb_row(row x0, out x1, K x2): dequant_row_q8_0 / _q4_0 by g_emb_wt
emb_row:
        ADR_L   x9, g_emb_wt
        ldr     w9, [x9]
        cbnz    w9, dequant_row_q4_0
        b       dequant_row_q8_0

// void emb_ask(const uint32 *toks x0, uint64 from x1, uint64 to x2): the pages
// of the embedding's rows of toks[from .. to - 1] asked for (MADV_WILLNEED).
// The rows are read from the file's mapping, and those of words not used yet
// are on the disk: asked for together they come together, while emb_row would
// wait for one after the other.
emb_ask:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
1:      cmp     x20, x21
        b.hs    9f
        ldr     w0, [x19, x20, lsl #2]
        ADR_L   x9, g_emb_rs
        ldr     x1, [x9]
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_EMB_PTR]
        madd    x0, x0, x1, x9
        add     x1, x0, x1
        and     x0, x0, #~4095
        sub     x1, x1, x0
        mov     x2, #MADV_WILLNEED
        bl      sys_madvise
        add     x20, x20, #1
        b       1b
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void emb_random(void): v6 and v7 read their embedding by rows only, a word's
// here, a word's there: a row that is not in memory is read alone (4 KiB), not
// with the 128 KiB around it.
emb_random:
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_EMB_PTR]
        ldr     x1, [x9, #CTX_VOCAB_SIZE]
        ADR_L   x9, g_emb_rs
        ldr     x9, [x9]
        mul     x1, x1, x9
        and     x9, x0, #4095
        sub     x0, x0, x9
        add     x1, x1, x9
        mov     x2, #MADV_RANDOM
        b       sys_madvise

// int64 repack_model(int hugepages x0) — copy every matrix (Q8_0, Q4_0 or
// Q4_K, by g_wt / g_lmh_wt) into a 4-row interleaved buffer at the same offsets
// as in the file; sets g_mm_delta. The LM head is the embedding when tied; an
// untied model reads its embedding by rows only, so that is not repacked. The
// matrices are taken as they follow each other in the file: every layer's dense
// ones, then every layer's experts, the LM head (repack_rows reads ahead).
repack_model:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x27, x0
        mov     x24, #(2 << 20)
        ldr     x0, [x19, #CTX_MMAP_SIZE]
        add     x0, x0, x24
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    8f
        add     x20, x0, x24
        sub     x20, x20, #1
        and     x20, x20, #~((2 << 20) - 1)
        cbz     x27, 1f
        mov     x0, x20
        ldr     x1, [x19, #CTX_MMAP_SIZE]
        mov     x2, #MADV_HUGEPAGE
        bl      sys_madvise
1:      ldr     x0, [x19, #CTX_MMAP_BASE]
        sub     x20, x20, x0            // delta
        ldr     x21, [x19, #CTX_DIM]
        ldr     x22, [x19, #CTX_HEAD_DIM]
        add     x26, x21, x21, lsr #4   // dim row stride
        mov     x23, #0                 // layer
        ldr     x0, [x19, #CTX_IS_LFM2]
        cbnz    x0, 20f
        ldr     x0, [x19, #CTX_IS_HYB]
        cbnz    x0, 25f
2:      ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x23, x0
        b.hs    3f
        ldr     x0, [x19, #CTX_LAYER_STRIDE]
        ldr     x1, [x19, #CTX_LAYERS_PTR]
        madd    x25, x23, x0, x1        // layer l; projections at g_proj_off
        ADR_L   x9, g_proj_off
        ldr     x0, [x9]                // q, k, v (one type, rows contiguous)
        add     x0, x0, x25
        add     x1, x0, x20
        ldr     x2, [x19, #CTX_Q_DIM]
        ldr     x3, [x19, #CTX_KV_DIM]
        add     x2, x2, x3, lsl #1
        mov     x3, x21
        mov     x4, #0
        bl      repack_proj
        ADR_L   x9, g_proj_off          // o
        ldr     x0, [x9, #24]
        add     x0, x0, x25
        add     x1, x0, x20
        mov     x2, x21
        ldr     x3, [x19, #CTX_Q_DIM]
        mov     x4, #3
        bl      repack_proj
        ldr     x0, [x19, #CTX_IS_MOE]  // experts in place of gate/up and down
        cbz     x0, 21f
        add     x23, x23, #1
        b       2b
21:     ADR_L   x9, g_proj_off          // gate + up
        ldr     x0, [x9, #32]
        add     x0, x0, x25
        add     x1, x0, x20
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        lsl     x2, x2, #1
        mov     x3, x21
        mov     x4, #4
        bl      repack_proj
        ADR_L   x9, g_proj_off          // down
        ldr     x0, [x9, #48]
        add     x0, x0, x25
        add     x1, x0, x20
        mov     x2, x21
        ldr     x3, [x19, #CTX_HIDDEN_DIM]
        mov     x4, #6
        bl      repack_proj
        add     x23, x23, #1
        b       2b
20:     // LFM2: the matrices at the file offsets of the validated descriptors
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x23, x0
        b.hs    3f
        ldr     x0, [x19, #CTX_LAYER_STRIDE]
        ldr     x1, [x19, #CTX_LAYERS_PTR]
        madd    x25, x23, x0, x1        // descriptor of layer l
        ldr     x24, [x19, #CTX_MMAP_BASE]
        ldr     x0, [x25]               // 1 = attention, 0 = short convolution
        ldr     x2, [x19, #CTX_Q_DIM]
        ldr     x3, [x19, #CTX_KV_DIM]
        add     x2, x2, x3, lsl #1      // q, k, v rows
        add     x3, x21, x21, lsl #1    // or B, C, x rows of in_proj
        cmp     x0, #0
        csel    x2, x2, x3, ne
        ldr     x0, [x25, #(8 * 5)]
        add     x0, x0, x24
        add     x1, x0, x20
        mov     x3, x21
        mov     w4, #0
        bl      repack_rows
        ldr     x0, [x25, #(8 * 8)]     // o_proj / out_proj, K = q_dim = dim
        add     x0, x0, x24
        add     x1, x0, x20
        mov     x2, x21
        mov     x3, x21
        mov     w4, #0
        bl      repack_rows
        ldr     x0, [x25, #(8 * 10)]    // gate + up
        add     x0, x0, x24
        add     x1, x0, x20
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        lsl     x2, x2, #1
        mov     x3, x21
        mov     w4, #0
        bl      repack_rows
        ldr     x0, [x25, #(8 * 12)]    // down
        add     x0, x0, x24
        add     x1, x0, x20
        mov     x2, x21
        ldr     x3, [x19, #CTX_HIDDEN_DIM]
        mov     w4, #0
        bl      repack_rows
        add     x23, x23, #1
        b       20b
25:     // v6: the Q8_0 matrices of each layer's descriptor (moe_repack: their
        // pages out of the page cache after the copy)
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x23, x0
        b.hs    3f
        ldr     x0, [x19, #CTX_LAYER_STRIDE]
        ldr     x1, [x19, #CTX_LAYERS_PTR]
        madd    x25, x23, x0, x1        // descriptor of layer l
        ldr     x24, [x19, #CTX_MMAP_BASE]
        ldr     x0, [x25, #D_KIND]
        ldr     x2, [x19, #CTX_Q_DIM]   // attention: q, k, v and gate rows
        ldr     x3, [x19, #CTX_KV_DIM]
        add     x2, x2, x3
        lsl     x2, x2, #1
        ldr     x3, [x19, #CTX_NKH]     // DeltaNet: q, k, v and z rows
        ldr     x4, [x19, #CTX_NVH]
        add     x3, x3, x4
        lsl     x3, x3, #8
        cmp     x0, #0
        csel    x2, x2, x3, ne
        ldr     x0, [x25, #D_PROJ]
        add     x0, x0, x24
        add     x1, x0, x20
        mov     x3, x21
        ADR_L   x9, g_wt                // Q8_0, or in 6 or 5 bits (Q4F_D*);
        ldr     w4, [x9, #(4 * WTI_PROJ)] // the file's pages out after
        bl      moe_repack
        ldr     x0, [x25, #D_O]         // the output projection, K = q_dim
        add     x0, x0, x24
        add     x1, x0, x20
        mov     x2, x21
        ldr     x3, [x19, #CTX_Q_DIM]
        ADR_L   x9, g_wt                // Q8_0, or in 6 or 5 bits (Q4F_D*);
        ldr     w4, [x9, #(4 * WTI_O)] // the file's pages out after
        bl      moe_repack
        ldr     x0, [x25, #D_SHGU]      // the shared expert: gate + up
        add     x0, x0, x24
        add     x1, x0, x20
        ldr     x2, [x19, #CTX_SH_DIM]
        lsl     x2, x2, #1
        mov     x3, x21
        ADR_L   x9, g_wt                // Q8_0, or in 6 or 5 bits (Q4F_D*);
        ldr     w4, [x9, #(4 * WTI_SH)] // the file's pages out after
        bl      moe_repack
        ldr     x0, [x25, #D_SHD]       // its down
        add     x0, x0, x24
        add     x1, x0, x20
        mov     x2, x21
        ldr     x3, [x19, #CTX_SH_DIM]
        ADR_L   x9, g_wt                // Q8_0, or in 6 or 5 bits (Q4F_D*);
        ldr     w4, [x9, #(4 * WTI_SH)] // the file's pages out after
        bl      moe_repack
        ldr     x0, [x19, #CTX_IS_Q4]   // v7: the layer's two mixers
        cbz     x0, 26f
        mov     x0, x23
        mov     x1, x20
        bl      q4_repack_layer
26:     add     x23, x23, #1
        b       25b
3:      ldr     x0, [x19, #CTX_IS_Q4]   // v7: the final mixer
        cbz     x0, 34f
        mov     x0, x20
        bl      q4_repack_final
34:     ldr     x0, [x19, #CTX_IS_MOE]  // the experts
        cbz     x0, 36f
        mov     x23, #0
35:     mov     x0, x23
        mov     x1, x20
        bl      moe_repack_layer
        add     x23, x23, #1
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x23, x0
        b.lo    35b
36:     ADR_L   x0, g_mm_delta
        str     x20, [x0]
        ADR_L   x9, g_lmh_late          // LM head: of a v7 file with --head-pq
        ldr     x10, [x9]               // maybe later, or never (lmh_settle)
        ADR_L   x11, g_lmh_wt
        ldr     w11, [x11]
        cmp     w11, #5
        ccmp    x10, #0, #4, eq
        b.ne    37f
        str     xzr, [x9]
        bl      lmh_copy
37:
        ldr     x0, [x19, #CTX_IS_MOE]  // experts: the file's pages out of this
        cbz     x0, 33f                 // process (a 20 GB file and its copy
        ldr     x0, [x19, #CTX_MMAP_BASE] // would fill the memory; the norms,
        ldr     x1, [x19, #CTX_MMAP_SIZE] // routers and embedding rows come back
        mov     x2, #MADV_DONTNEED      // on demand)
        bl      sys_madvise
33:     mov     x0, #0
        b       9f
8:      mov     x0, #-5
9:      ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void lmh_copy(void): the LM head's repacked copy (after repack_model's others)
lmh_copy:
        ADR_L   x9, g_lmh_ptr
        ldr     x0, [x9]
        ADR_L   x9, g_mm_delta
        ldr     x1, [x9]
        add     x1, x1, x0
        ADR_L   x9, g_ctx
        ldr     x2, [x9, #CTX_VOCAB_SIZE]
        ldr     x3, [x9, #CTX_DIM]
        ADR_L   x9, g_lmh_wt            // Q8_0, Q4_0, or in v7 Q6_K
        ldr     w4, [x9]
        b       repack_rows

// void lmh_settle(void): after the files of --mtp-pq and --head-pq: the LM head
// that repack_model left out (g_lmh_late, set by main before it). With heads.s's
// codes for the trunk's tokens and the drafts' only some hundred rows a token are
// asked for their exact logits. A copy of all of them would take a sixtieth of the
// model's memory for these: there is none, the rows are used as they lie in the
// file (matmulq6.s), whose pages the system can take back and read again. Without
// such codes: the copy after all.
//
// heads.s has its rows from the file in either case. Those asked for most get a
// copy of their own (hq_fill). All pages are read now, as repacking would have
// done. (Not under MADV_RANDOM: when Linux 6.3 or later is short of memory, a page
// of such a mapping counts as not used, however often it is.) With g_lmh_lazy, for a
// system with little memory: only hq_fill's now, and under MADV_RANDOM, so that a
// row asked for later is read alone.
lmh_settle:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x19, g_lmh_late
        ldr     x9, [x19]
        cbz     x9, 3f
        ADR_L   x9, g_mm_delta          // (--norepack, --tokenize: no copies)
        ldr     x9, [x9]
        cbz     x9, 1f
        ADR_L   x9, hq_map
        ldr     x9, [x9]
        ADR_L   x10, sure_on
        ldr     x10, [x10]
        cmp     x9, #0
        ccmp    x10, #0, #4, ne
        b.ne    2f
        bl      lmh_copy
        bl      lmh_span                // the file's pages out of this process, as
        mov     x2, #MADV_DONTNEED      // repack_model did with the others
        bl      sys_madvise
1:      str     xzr, [x19]
        b       3f
2:      ADR_L   x9, g_lmh_kt
        mov     x10, #KT_LMH_FILE
        str     x10, [x9]
        mov     x0, #2
        ADR_L   x1, msg_lmh_1
        bl      write_cstr
        bl      lmh_span
        lsr     x1, x1, #20
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_lmh_2
        bl      write_cstr
3:      ADR_L   x9, hq_map
        ldr     x9, [x9]
        cbz     x9, 9f
        bl      lmh_span
        ADR_L   x9, g_lmh_lazy
        ldr     x9, [x9]
        cbz     x9, 4f
        mov     x2, #MADV_RANDOM
        bl      sys_madvise
        b       5f
4:      add     x1, x0, x1
        bl      load_all
5:      bl      hq_fill
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// lmh_span() -> x0, x1: the whole pages of the file with the LM head's rows of
// asm Q6_K, their first address and bytes. Leaf, x9-x11.
lmh_span:
        ADR_L   x9, g_lmh_ptr
        ldr     x0, [x9]
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_VOCAB_SIZE]
        ldr     x10, [x9, #CTX_DIM]
        lsr     x10, x10, #8
        mov     x11, #210
        mul     x10, x10, x11
        mul     x1, x1, x10
        and     x9, x0, #4095
        sub     x0, x0, x9
        add     x1, x1, x9
        ret

// void transformer_forward(uint32 token w0, uint64 pos x1, int compute_logits x2)
        .equ F_LOGITS,    96
        .equ F_IN_NORM,   104
        .equ F_Q_NORM,    112
        .equ F_K_NORM,    120
        .equ F_POST_NORM, 128
        .equ F_QKV,       136
        .equ F_O,         144
        .equ F_GATE_UP,   152
        .equ F_DOWN,      160
        .equ F_TAPS,      168             // LFM2 convolution kernel, 0 = attention
        .equ F_PAIR,      176             // attention: 1, 3 attn_pair_dec, 2 attn_tri_dec
        .equ F_DESC,      184             // v6: the layer's descriptor
        .equ F_SIZE,      192
transformer_forward:
        MPROF   14
        stp     x29, x30, [sp, #-F_SIZE]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     w23, w0                 // token
        mov     x20, x1                 // pos
        str     x2, [sp, #F_LOGITS]
        ldr     x21, [x19, #CTX_DIM]
        ldr     x22, [x19, #CTX_HEAD_DIM]
        // per-token attention constants shared with the workers
        ADR_L   x9, tp_pos
        str     x20, [x9]
        ucvtf   s0, x22
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s0, s1, s0              // 1 / sqrt(head_dim)
        ADR_L   x9, tp_scale
        str     s0, [x9]
        ldr     x0, [x19, #CTX_N_HEADS]
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        udiv    x0, x0, x1
        ADR_L   x9, tp_gqa
        str     w0, [x9]
        and     x2, x0, #1              // attn_pair_dec: pairs of query heads
        cmp     x22, #128               // per kv head, head_dim 128 (1: QK-norm,
        ccmp    x2, #0, #0, eq          // RoPE and the cache in the items by
        cset    x1, eq                  // ap_decode_prep) or 256 (3: v6, those
        cmp     x22, #256               // on this thread before them)
        ccmp    x2, #0, #0, eq
        mov     x3, #3
        csel    x1, x3, x1, eq
        cmp     x22, #64                // attn_tri_dec: LFM2, three query
        ccmp    x0, #3, #0, eq          // heads of 64 values per kv head, on
        ADR_L   x9, tp_mixed            // one kind of core (its 8 chunks were
        ldr     x9, [x9]                // slower than 24 single heads on A76
        ccmp    x9, #0, #0, eq          // and A55 together)
        mov     x2, #2
        csel    x1, x2, x1, eq
        str     x1, [sp, #F_PAIR]
        ADR_L   x9, tf_mode                     // mtp_step: the streams given,
        ldr     x9, [x9]                        // layers tf_first .. tf_end - 1
        cbnz    x9, 1f
        // 1. embedding row (tied with the LM head) -> buf_x
        ADR_L   x2, g_emb_rs
        ldr     x2, [x2]
        ldr     x0, [x19, #CTX_EMB_PTR]
        madd    x0, x23, x2, x0
        ldr     x1, [x19, #CTX_BUF_X]
        mov     x2, x21
        bl      emb_row
        ldr     x0, [x19, #CTX_IS_Q4]   // v7: the streams of the residual,
        cbz     x0, 1f                  // and the reads of this token's rows
        mov     x0, x20                 // of the n-gram table started
        bl      q4_streams
        mov     w0, w23
        bl      q4_ple_prefetch
1:
        // 2. RoPE cos/sin for this position (shared by all layers)
        ldr     x0, [x19, #CTX_BUF_COS]
        ldr     x1, [x19, #CTX_BUF_SIN]
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        lsr     x3, x22, #1
        ldr     x9, [x19, #CTX_IS_HYB]  // v6: the rotary dims of a head
        cbz     x9, 1f
        ldr     x3, [x19, #CTX_ROT]
        lsr     x3, x3, #1
1:      mov     x4, x20
        bl      compute_rope_cs
        ADR_L   x9, tf_first
        ldr     x24, [x9]               // layer (0 but in mtp_step)
.Llayer:
        mov     x0, #1                  // --rest: when the board is too hot
        bl      rest_look
        ldr     x0, [x19, #CTX_N_LAYERS]
        ADR_L   x9, tf_end
        ldr     x9, [x9]
        cmp     x9, #0
        csel    x0, x0, x9, eq
        cmp     x24, x0
        b.hs    .Llayers_done
        // tensor pointers of layer l (export_weights.py layout)
        ldr     x0, [x19, #CTX_LAYER_STRIDE]
        ldr     x1, [x19, #CTX_LAYERS_PTR]
        madd    x0, x24, x0, x1
        ldr     x1, [x19, #CTX_IS_HYB]
        cbnz    x1, .Lhyb
        ldr     x1, [x19, #CTX_IS_LFM2]
        cbnz    x1, .Ldesc
        str     xzr, [sp, #F_TAPS]
        str     x0, [sp, #F_IN_NORM]
        add     x0, x0, x21, lsl #2
        str     x0, [sp, #F_Q_NORM]
        add     x0, x0, x22, lsl #2
        str     x0, [sp, #F_K_NORM]
        add     x0, x0, x22, lsl #2
        str     x0, [sp, #F_POST_NORM]
        ldr     x0, [sp, #F_IN_NORM]    // projections: offsets from layer_layout
        ADR_L   x9, g_proj_off
        ldr     x1, [x9]
        add     x1, x1, x0
        str     x1, [sp, #F_QKV]        // q, k, v rows are contiguous
        ldr     x1, [x9, #24]
        add     x1, x1, x0
        str     x1, [sp, #F_O]
        ldr     x1, [x9, #32]
        add     x1, x1, x0
        str     x1, [sp, #F_GATE_UP]    // gate, up rows are contiguous
        ldr     x1, [x9, #48]
        add     x1, x1, x0
        str     x1, [sp, #F_DOWN]
        ldr     x1, [x19, #CTX_IS_MOE]  // experts: F_GATE_UP holds the router
        cbz     x1, .Lin_norm
        ADR_L   x9, g_router_off
        ldr     x1, [x9]
        add     x1, x1, x0
        str     x1, [sp, #F_GATE_UP]
        b       .Lin_norm
.Ldesc: // LFM2: absolute file offsets of the validated ALF2 descriptor;
        // nonzero taps select the short convolution instead of attention
        ldr     x9, [x19, #CTX_MMAP_BASE]
        .macro  RESOLVE slot, k
        ldr     x1, [x0, #(8 * \k)]
        add     x1, x1, x9
        str     x1, [sp, #\slot]
        .endm
        RESOLVE F_IN_NORM, 1
        RESOLVE F_POST_NORM, 2
        RESOLVE F_Q_NORM, 3
        RESOLVE F_K_NORM, 4
        RESOLVE F_QKV, 5
        RESOLVE F_O, 8
        RESOLVE F_GATE_UP, 10
        RESOLVE F_DOWN, 12
        ldr     x1, [x0, #(8 * 9)]
        cbz     x1, 60f
        add     x1, x1, x9
60:     str     x1, [sp, #F_TAPS]
        b       .Lin_norm
.Lhyb:  // v6: the descriptor's file offsets; its kind picks DeltaNet
        // (dn_step) or the attention with the output gate
        str     x0, [sp, #F_DESC]
        ldr     x9, [x19, #CTX_MMAP_BASE]
        RESOLVE F_IN_NORM, 1
        RESOLVE F_POST_NORM, 2
        RESOLVE F_Q_NORM, 3
        RESOLVE F_K_NORM, 4
        RESOLVE F_QKV, 5
        RESOLVE F_O, 8
        RESOLVE F_GATE_UP, 10
        str     xzr, [sp, #F_TAPS]
.Lin_norm:
        ldr     x0, [x19, #CTX_IS_Q4]   // v7: PLE (on its layer) and the
        cbz     x0, 64f                 // attention mixer of the streams
        mov     x0, x24
        mov     w1, w23
        mov     x2, x20
        bl      q4_pre
        MPROF   24                      // decode: PLE and the attention mixer
        b       65f
64:     // input RMSNorm
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [sp, #F_IN_NORM]
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
65:
        ldr     x0, [x19, #CTX_IS_HYB]
        cbz     x0, 63f
        ldr     x1, [sp, #F_DESC]
        ldr     x0, [x1, #D_KIND]
        cbnz    x0, .Lattn
        mov     x0, x24                 // DeltaNet: its heads into buf_att_out
        bl      dn_step
        MPROF   28                      // decode: the DeltaNet heads
        b       .Lo_main
63:     ldr     x0, [sp, #F_TAPS]
        cbz     x0, .Lattn
        // LFM2 short convolution: B, C, x = in_proj(xb) into the FFN scratch
        // (3 dim <= 2 hidden_dim, consumed before gate/up), the step with the
        // history of layer l (zeroed at position 0) into buf_att_out
        ldr     x0, [sp, #F_QKV]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_GATE]
        add     x3, x21, x21, lsl #1
        mov     x4, x21
        SET_KTAB 0
        bl      tp_matmul
        lsl     x0, x21, #3
        ldr     x1, [x19, #CTX_BUF_CONV]
        madd    x25, x24, x0, x1
        cbnz    x20, 62f
        mov     x0, x25
        lsl     x1, x21, #3
61:     stp     xzr, xzr, [x0], #16
        subs    x1, x1, #16
        b.ne    61b
62:     ldr     x0, [x19, #CTX_BUF_ATT_OUT]
        ldr     x1, [x19, #CTX_BUF_GATE]
        ldr     x2, [sp, #F_TAPS]
        mov     x3, x25
        mov     x4, x21
        bl      lfm2_shortconv_step
        b       .Lo_proj
.Lattn: // fused Q + K + V
        ADR_L   x9, tf_kvonly                   // mtp_prefill's step: K and V
        ldr     x9, [x9]                        // only (.Lkv_only: heads of
        cbz     x9, 89f                         // 256, Q8_0 or Q5_K rows)
        ldr     x9, [sp, #F_PAIR]
        cmp     x9, #3
        b.ne    89f
        ADR_L   x9, g_wt
        ldr     w9, [x9]
        cbz     w9, .Lkv_only
        cmp     w9, #4
        b.eq    .Lkv_only
89:     ldr     x0, [sp, #F_QKV]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_Q]
        ldr     x3, [x19, #CTX_Q_DIM]
        ldr     x4, [x19, #CTX_KV_DIM]
        add     x3, x3, x4, lsl #1
        ldr     x4, [x19, #CTX_IS_HYB]  // v6: and the gate rows after v
        cbz     x4, 86f
        ldr     x4, [x19, #CTX_Q_DIM]
        add     x3, x3, x4
86:     mov     x4, x21
        SET_KTAB 0
        bl      tp_matmul
        MPROF   25                      // decode: Q/K/V (and gate) rows
        // Qwen3 pairs: the attention items take QK-norm, RoPE and the K/V
        // rows of their heads with them (ap_decode_prep) instead of this
        // thread running them alone
        ldr     x0, [sp, #F_PAIR]
        cmp     x0, #1
        b.ne    85f
        ADR_L   x9, g_kv_off
        ldr     x2, [x9, x24, lsl #3]   // layer_kv_base
        ADR_L   x9, tp_kv_base
        str     x2, [x9]
        ldr     x0, [sp, #F_Q_NORM]
        ADR_L   x9, ap_qnorm
        str     x0, [x9]
        ldr     x0, [sp, #F_K_NORM]
        ADR_L   x9, ap_knorm
        str     x0, [x9]
        ADR_L   x9, ap_stamp
        ldr     w0, [x9]
        add     w0, w0, #1
        str     w0, [x9]
        ADR_L   x9, ap_prep
        mov     x0, #1
        str     x0, [x9]
        b       .Ldec_pairs
85:     // QK-norm per head
        ldr     x25, [x19, #CTX_BUF_Q]
        ldr     x26, [x19, #CTX_N_HEADS]
1:      mov     x0, x25
        mov     x1, x25
        ldr     x2, [sp, #F_Q_NORM]
        mov     x3, x22
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x25, x25, x22, lsl #2
        subs    x26, x26, #1
        b.ne    1b
        ldr     x25, [x19, #CTX_BUF_K]
        ldr     x26, [x19, #CTX_N_KV_HEADS]
2:      mov     x0, x25
        mov     x1, x25
        ldr     x2, [sp, #F_K_NORM]
        mov     x3, x22
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x25, x25, x22, lsl #2
        subs    x26, x26, #1
        b.ne    2b
        // split-half RoPE on Q and K (v6: on the first rot dims of a head)
        ldr     x0, [x19, #CTX_BUF_Q]
        ldr     x1, [x19, #CTX_BUF_COS]
        ldr     x2, [x19, #CTX_BUF_SIN]
        ldr     x3, [x19, #CTX_N_HEADS]
        mov     x4, x22
        bl      rope_any
        ldr     x0, [x19, #CTX_BUF_K]
        ldr     x1, [x19, #CTX_BUF_COS]
        ldr     x2, [x19, #CTX_BUF_SIN]
        ldr     x3, [x19, #CTX_N_KV_HEADS]
        mov     x4, x22
        bl      rope_any
        // K, V -> head-major cache[slot of l, kv_h, pos, head_dim], f32, or
        // f16 with g_kv16 (FCVTN: round to nearest even)
.Lkv_write:
        ldr     x0, [x19, #CTX_MAX_SEQ]
        ADR_L   x9, g_kv_off
        ldr     x2, [x9, x24, lsl #3]   // layer_kv_base
        ADR_L   x9, tp_kv_base
        str     x2, [x9]
        ADR_L   x9, g_kv16
        ldr     x9, [x9]
        lsl     x3, x22, #2             // head_bytes
        lsr     x8, x3, x9              // bytes of a cache row
        mul     x4, x0, x8              // kv_head_stride
        madd    x5, x20, x8, x2
        ldr     x6, [x19, #CTX_BUF_K_CACHE]
        add     x6, x6, x5
        ldr     x7, [x19, #CTX_BUF_V_CACHE]
        add     x7, x7, x5
        ldr     x10, [x19, #CTX_BUF_K]
        ldr     x11, [x19, #CTX_BUF_V]
        ldr     x12, [x19, #CTX_N_KV_HEADS]
3:      mov     x13, #0
        cbnz    x9, 87f
4:      add     x14, x10, x13
        ldp     q0, q1, [x14]
        add     x14, x11, x13
        ldp     q2, q3, [x14]
        add     x14, x6, x13
        stp     q0, q1, [x14]
        add     x14, x7, x13
        stp     q2, q3, [x14]
        add     x13, x13, #32
        cmp     x13, x3
        b.lo    4b
        b       88f
87:     add     x14, x10, x13
        ldp     q0, q1, [x14]
        add     x14, x11, x13
        ldp     q2, q3, [x14]
        fcvtn   v0.4h, v0.4s
        fcvtn2  v0.8h, v1.4s
        fcvtn   v2.4h, v2.4s
        fcvtn2  v2.8h, v3.4s
        add     x14, x6, x13, lsr #1
        str     q0, [x14]
        add     x14, x7, x13, lsr #1
        str     q2, [x14]
        add     x13, x13, #32
        cmp     x13, x3
        b.lo    87b
88:     add     x10, x10, x3
        add     x11, x11, x3
        add     x6, x6, x4
        add     x7, x7, x4
        subs    x12, x12, #1
        b.ne    3b
        // parallel GQA attention: by kv head (attn_kv_dec) or pairs of query
        // heads (attn_pair_dec), the three of a kv head of LFM2 by
        // attn_tri_dec, else one head per chunk
        ldr     x0, [sp, #F_PAIR]
        cbz     x0, 73f
        cmp     x0, #2
        b.eq    74f
.Ldec_pairs:
        ldr     x0, [x19, #CTX_Q4F]     // QSA: the rows the indexer picks
        tbz     x0, #2, 1f              // (qsa.s), copied past its budget
        mov     x0, x24
        mov     x1, x20
        bl      qsa_dec
1:      ADR_L   x9, tf_kvonly           // mtp_prefill's step: the entry is
        ldr     x9, [x9]                // made, nothing after it runs
        cbz     x9, 76f
        ADR_L   x9, qsa_st
        str     xzr, [x9]
        b       .Llayers_done
76:     ldr     x0, [sp, #F_PAIR]       // heads of 256 (3) and a multiple of
        ADR_L   x9, tp_gqa              // 4 query heads per kv head: by kv
        ldr     w9, [x9]                // head (attn_kv_dec), else by pairs
        and     x9, x9, #3
        cmp     x0, #3
        ccmp    x9, #0, #0, eq
        b.ne    2f
        ADR_L   x9, ah_on               // QSA over an f16 cache: in half
        ldr     x9, [x9]                // precision (attnh.s)
        cbz     x9, 77f
        mov     x0, x24
        mov     x1, x20
        bl      attn_h_dec
        cbnz    x0, 3f
77:     bl      attn_kv_dec
        b       3f
2:      ADR_L   x0, attn_pair_dec
        ldr     x1, [x19, #CTX_N_HEADS]
        lsr     x1, x1, #1
        bl      tp_for
3:      ADR_L   x9, ap_prep
        str     xzr, [x9]
        ADR_L   x9, qsa_st
        str     xzr, [x9]
        b       .Lo_proj
74:     ADR_L   x0, attn_tri_dec
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        bl      tp_for
        b       .Lo_proj
73:     ldr     x0, [x19, #CTX_N_HEADS]
        bl      tp_attn
.Lo_proj:
        MPROF   28                      // decode: the attention (or DeltaNet) core
        ldr     x0, [x19, #CTX_IS_HYB]  // v6: the attention's output times
        cbz     x0, .Lo_main            // sigmoid of the gate rows (after v)
        ldr     x0, [x19, #CTX_BUF_ATT_OUT]
        ldr     x1, [x19, #CTX_BUF_V]
        ldr     x2, [x19, #CTX_KV_DIM]
        add     x1, x1, x2, lsl #2
        ldr     x2, [x19, #CTX_Q_DIM]
        bl      q35_gate
.Lo_main:
        MPROF   46                      // decode: the attention's gate
        // output projection + residual (K = q_dim = dim for LFM2)
        ldr     x0, [sp, #F_O]
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        ldr     x2, [x19, #CTX_BUF_XB]
        mov     x3, x21
        ldr     x4, [x19, #CTX_Q_DIM]
        SET_KTAB 3
        bl      tp_matmul
        MPROF   29                      // decode: O (and the gate)
        ldr     x0, [x19, #CTX_IS_Q4]   // v7: into the streams by their weights,
        cbz     x0, 66f                 // then the MLP mixer (buf_x = 0 for the
        ldr     x0, [x19, #CTX_BUF_XB]  // experts' sum)
        bl      q4_add
        mov     x0, x24
        bl      q4_pre_mlp
        MPROF   30                      // decode: the adds and the MLP mixer
        b       67f
66:     ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_XB]
        mov     x2, x21
        bl      vec_add
        // post-attention RMSNorm + SwiGLU MLP + residual
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [sp, #F_POST_NORM]
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
67:
        ldr     x0, [x19, #CTX_IS_MOE]  // experts (moe.s): buf_x += their sum
        cbz     x0, 96f
        ldr     x0, [x19, #CTX_IS_HYB]  // v6: the shared expert first
        cbz     x0, 97f
        ldr     x0, [sp, #F_DESC]
        bl      q35_shared
97:     mov     x0, x24
        ldr     x1, [sp, #F_GATE_UP]
        bl      moe_ffn
        ldr     x0, [x19, #CTX_IS_Q4]   // v7: the MLP's output into the streams
        cbz     x0, 98f
        ldr     x0, [x19, #CTX_BUF_X]
        bl      q4_add
98:     add     x24, x24, #1
        b       .Llayer
96:     ldr     x0, [sp, #F_GATE_UP]
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_GATE]
        ldr     x3, [x19, #CTX_HIDDEN_DIM]
        lsl     x3, x3, #1
        mov     x4, x21
        SET_KTAB 4
        bl      tp_matmul
        ldr     x0, [x19, #CTX_BUF_GATE]
        ldr     x1, [x19, #CTX_BUF_UP]
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        bl      silu_mul
        ldr     x0, [sp, #F_DOWN]
        ldr     x1, [x19, #CTX_BUF_GATE]
        ldr     x2, [x19, #CTX_BUF_XB]
        mov     x3, x21
        ldr     x4, [x19, #CTX_HIDDEN_DIM]
        SET_KTAB 6
        bl      tp_matmul
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_XB]
        mov     x2, x21
        bl      vec_add
        add     x24, x24, #1
        b       .Llayer
// mtp_prefill's step (tf_kvonly, heads of 256): the block's entry at this
// position is its K and V rows and its indexer's raw key, and nothing reads
// its output: of the fused projection (Q8_0 or Q5_K) only the K and V rows after the
// q_dim rows of Q, the same values as in the whole GEMV; K's norm and RoPE;
// then the cache and qsa_dec as on the whole path, and the layer ends there
.Lkv_only:
        mov     x0, x21
        ADR_L   x9, g_wt
        ldr     w1, [x9]
        bl      moe_rowbytes
        ldr     x9, [x19, #CTX_Q_DIM]
        ldr     x10, [sp, #F_QKV]
        madd    x0, x9, x0, x10
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_K]
        ldr     x3, [x19, #CTX_KV_DIM]
        lsl     x3, x3, #1
        mov     x4, x21
        SET_KTAB 0
        bl      tp_matmul
        ldr     x25, [x19, #CTX_BUF_K]
        ldr     x26, [x19, #CTX_N_KV_HEADS]
1:      mov     x0, x25
        mov     x1, x25
        ldr     x2, [sp, #F_K_NORM]
        mov     x3, x22
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x25, x25, x22, lsl #2
        subs    x26, x26, #1
        b.ne    1b
        ldr     x0, [x19, #CTX_BUF_K]
        ldr     x1, [x19, #CTX_BUF_COS]
        ldr     x2, [x19, #CTX_BUF_SIN]
        ldr     x3, [x19, #CTX_N_KV_HEADS]
        mov     x4, x22
        bl      rope_any
        b       .Lkv_write

.Llayers_done:
        ldr     x0, [sp, #F_LOGITS]
        cbz     x0, 9f
        ldr     x0, [x19, #CTX_IS_Q4]   // v7: the final mixer is the final norm
        cbz     x0, 68f
        ADR_L   x9, tf_fin              // (mtp_step: the MTP block's head mixer)
        ldr     x0, [x9]
        cbz     x0, 70f
        ldr     x1, [x19, #CTX_BUF_X]
        mov     x2, #0
        bl      q4_mix
        b       69f
70:     bl      q4_final
        mov     x0, #0                  // --head-log
        bl      mtp_log
        b       69f
68:     ldr     x0, [x19, #CTX_BUF_X]   // final RMSNorm + LM head
        mov     x1, x0
        ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
69:     ADR_L   x9, tf_nohead           // mtp_draft_tok with --mtp-pq: the
        ldr     x9, [x9]                // head's input in buf_x, no head
        cbnz    x9, 9f
        ADR_L   x0, g_lmh_ptr
        ldr     x0, [x0]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        mov     x4, x21
        SET_KTAB_LMH
        bl      tp_matmul
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #F_SIZE
        ret

// Pool items of the batched prefill (tp_for: x0 = item, x1 = kernel variant
// of the calling core). qkv_item runs the batch kernel on the rows of one
// head for all tokens and then QK-norm, RoPE and the KV cache copy of these
// rows while they are still in the core's cache; mm_item is a plain chunk of
// rows; norm_item and silu_item work on tokens. Every item makes the same
// calls on the same data as the single-thread code, so the results do not
// depend on the core that takes it. Parameters: fb_*, tp_pos, tp_kv_base,
// tp_ab_b, and g_mm_b / g_mm_m4 (tokens, output token stride) for the kernel.
// Fusing gate/up with SwiGLU and the projections with the residual add, as
// the x86-64 build does, measured slower here (results/prefill-fused.txt).

        .macro  PICK_KERNEL reg         // batch kernel for variant x1 and the job's
        ADR_L   x10, g_ktab             // weight type (g_ktab); clobbers x10
        ldr     x10, [x10]
        add     x10, x10, x1, lsl #3
        ADR_L   \reg, batch_kernels
        ldr     \reg, [\reg, x10]
        .endm

// fb_mm(W x0, out x1, M x2, K x3, projection x4) -> x0 = mm_item chunks:
// matrix of the next matmul job, its weight type (g_ktab, by the index 0 q ..
// 6 down) and its rows per chunk (tp_rows_pf)
fb_mm:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_wt
        ldr     w10, [x9, x4, lsl #2]
        mov     x9, #40
        mul     x10, x10, x9
        ADR_L   x9, g_ktab
        str     x10, [x9]
        ADR_L   x9, g_mm_delta
        ldr     x9, [x9]
        add     x0, x0, x9              // repacked copy of the matrix
        ADR_L   x9, fb_w
        str     x0, [x9]
        ADR_L   x9, fb_o
        str     x1, [x9]
        ADR_L   x9, fb_m
        str     x2, [x9]
        ADR_L   x9, fb_k
        str     x3, [x9]
        lsl     x9, x2, #2
        ADR_L   x10, g_mm_m4
        str     x9, [x10]
        mov     x0, x2
        bl      tp_rows_pf
        ADR_L   x9, fb_rows
        str     x0, [x9]
        mov     x0, x1
        ldp     x29, x30, [sp], #16
        ret

// void norm_item(uint64 t x0)
// If fb_res: BX[t] += BXB[t] (residual of the projection that wrote BXB).
// Then BXB[t] = RMSNorm(BX[t]) * fb_norm, quantized into the q8b slot of t.
norm_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, g_ctx
        mov     x20, x0                 // t
        ADR_L   x9, fb_res
        ldr     x9, [x9]
        cbz     x9, 1f
        ldr     x2, [x19, #CTX_DIM]
        mul     x5, x20, x2
        ldr     x0, [x19, #CTX_BUF_BX]
        add     x0, x0, x5, lsl #2
        ldr     x1, [x19, #CTX_BUF_BXB]
        add     x1, x1, x5, lsl #2
        bl      vec_add
1:      ldr     x3, [x19, #CTX_DIM]
        mul     x5, x20, x3
        ldr     x0, [x19, #CTX_BUF_BXB]
        add     x0, x0, x5, lsl #2
        ldr     x1, [x19, #CTX_BUF_BX]
        add     x1, x1, x5, lsl #2
        ADR_L   x9, fb_norm
        ldr     x2, [x9]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ldr     x1, [x19, #CTX_DIM]
        mul     x5, x20, x1
        ldr     x0, [x19, #CTX_BUF_BXB]
        add     x0, x0, x5, lsl #2
        mov     x2, x20
        mov     x3, #0
        bl      quantize_x_slot
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void npu_norm_item(uint64 g x0): norm_item for the NPU, tokens 4 g ..
// 4 g + 3 of the NPU's pass (fewer in the last group), rows fb_t0 + t of the
// pass (a half of it when pipelined): if fb_res, BX += the outputs of the
// last matmul (O, or down of the previous layer); then RMSNorm(BX) * fb_norm
// into four rows on the stack (they stay in this core's caches, where rows
// of BXB would go to memory and back), and their fp16 into the input of the
// next matmul (Q/K/V or gate/up). Four tokens share the 64-byte lines of the
// NPU's planes. With fb_post = 1 (the experts' input, moe_prefill) the norms
// go into their rows of BXB in f32 instead; with 2 into both (q35_prefill,
// whose CPU items read those rows too).
npu_norm_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x29, sp
        ADR_L   x19, g_ctx
        ldr     x9, [x19, #CTX_DIM]
        lsl     x9, x9, #4
        sub     sp, sp, x9
        mov     x24, sp                 // x24 = the four rows
        lsl     x20, x0, #2             // t0 in the NPU's pass
        ADR_L   x9, fb_t0
        ldr     x23, [x9]
        add     x23, x23, x20           // x23 = its row
        ADR_L   x9, fb_post
        ldr     x9, [x9]
        cbz     x9, 5f
        ldr     x9, [x19, #CTX_DIM]     // fb_post: the rows of BXB
        mul     x9, x9, x23
        ldr     x10, [x19, #CTX_BUF_BXB]
        add     x24, x10, x9, lsl #2
5:
        ADR_L   x9, tp_ab_b
        ldr     x21, [x9]
        sub     x21, x21, x20
        cmp     x21, #4
        mov     x9, #4
        csel    x21, x21, x9, lo        // x21 = tokens of the group
        ADR_L   x9, fb_res
        ldr     x9, [x9]
        cbz     x9, 2f
        ldr     x2, [x19, #CTX_DIM]
        mul     x5, x23, x2
        ldr     x3, [x19, #CTX_BUF_BX]
        add     x3, x3, x5, lsl #2
        cmp     x21, #4
        b.lo    1f
        mov     x0, x20                 // residual of four tokens
        lsl     x4, x2, #2
        mov     x1, #0
        lsr     x2, x2, #2
        mov     x5, #1
        bl      npu_gather4
        b       2f
1:      mov     x22, #0                 // the last group: one token at a time
11:     ldr     x2, [x19, #CTX_DIM]
        add     x0, x20, x22
        add     x5, x23, x22
        mul     x5, x5, x2
        ldr     x3, [x19, #CTX_BUF_BX]
        add     x3, x3, x5, lsl #2
        mov     x1, #0
        lsr     x2, x2, #2
        mov     x4, #1
        bl      npu_gather
        add     x22, x22, #1
        cmp     x22, x21
        b.lo    11b
2:      mov     x22, #0                 // the norms
21:     ldr     x3, [x19, #CTX_DIM]
        add     x5, x23, x22
        mul     x5, x5, x3
        mul     x0, x22, x3
        add     x0, x24, x0, lsl #2
        ldr     x1, [x19, #CTX_BUF_BX]
        add     x1, x1, x5, lsl #2
        ADR_L   x9, fb_norm
        ldr     x2, [x9]
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x22, x22, #1
        cmp     x22, x21
        b.lo    21b
        ADR_L   x9, fb_post
        ldr     x9, [x9]
        cmp     x9, #1
        b.eq    9f
        ldr     x3, [x19, #CTX_DIM]
        mov     x1, x24
        cmp     x21, #4
        b.lo    3f
        mov     x0, x20                 // their fp16 into the next input
        lsl     x2, x3, #2
        lsr     x4, x3, #3
        mov     x3, #0
        bl      npu_scatter4
        b       9f
3:      mov     x22, #0
31:     ldr     x3, [x19, #CTX_DIM]
        add     x0, x20, x22
        mul     x1, x22, x3
        add     x1, x24, x1, lsl #2
        mov     x2, #0
        lsr     x3, x3, #3
        bl      npu_scatter
        add     x22, x22, #1
        cmp     x22, x21
        b.lo    31b
9:      mov     sp, x29
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void npu_silu_item(uint64 i x0): silu_item for the NPU, quarter i % 4 of
// tokens 4 (i / 4) .. 4 (i / 4) + 3 of the NPU's pass (fewer in the last
// group), in pieces of up to 1024 channels: their gate and up from the
// outputs of gate + up into rows on the stack (they stay in this core's
// caches, where rows of BGU would go to memory and back), gate = silu(gate)
// * up there, and its fp16 into the input of down. In v6 those of the shared
// expert (its size for hidden_dim).
        .macro  SILU_HID reg            // hidden_dim, or the shared expert's
        ldr     \reg, [x19, #CTX_HIDDEN_DIM] // size in v6; clobbers x9, x10
        ldr     x9, [x19, #CTX_IS_HYB]
        ldr     x10, [x19, #CTX_SH_DIM]
        cmp     x9, #0
        csel    \reg, \reg, x10, eq
        .endm
npu_silu_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        mov     x29, sp
        sub     sp, sp, #(4 * 8192)
        mov     x23, sp                 // x23 = gate of token 0, up at + 4 KiB
        mov     x25, #8192              // x25 = row stride
        ADR_L   x19, g_ctx
        lsr     x20, x0, #2
        lsl     x20, x20, #2            // x20 = t0
        and     x0, x0, #3              // quarter
        SILU_HID x5
        lsr     x1, x5, #5              // blocks of 32
        mul     x2, x1, x0
        lsr     x2, x2, #2              // first block of the quarter
        madd    x3, x1, x0, x1          // (quarter + 1) * blocks
        lsr     x3, x3, #2
        lsl     x22, x3, #5             // x22 = the quarter's end
        lsl     x21, x2, #5             // x21 = k0 of the piece
        ADR_L   x9, tp_ab_b
        ldr     x24, [x9]
        sub     x24, x24, x20
        cmp     x24, #4
        mov     x9, #4
        csel    x24, x24, x9, lo        // x24 = tokens of the group
1:      sub     x27, x22, x21
        mov     x9, #1024
        cmp     x27, x9
        csel    x27, x27, x9, lo        // x27 = channels of the piece
        cmp     x24, #4
        b.lo    5f
        mov     x0, x20                 // gate and up of four tokens
        lsr     x1, x21, #2
        lsr     x2, x27, #2
        mov     x3, x23
        mov     x4, x25
        mov     x5, #0
        bl      npu_gather4
        SILU_HID x5
        mov     x0, x20                 // up + k0: rows hidden_dim + k0 ..
        add     x1, x21, x5
        lsr     x1, x1, #2
        lsr     x2, x27, #2
        add     x3, x23, #4096
        mov     x4, x25
        mov     x5, #0
        bl      npu_gather4
        b       6f
5:      mov     x26, #0                 // the last group: one token at a time
51:     add     x0, x20, x26
        lsr     x1, x21, #2
        lsr     x2, x27, #2
        madd    x3, x26, x25, x23
        mov     x4, #0
        bl      npu_gather
        SILU_HID x5
        add     x0, x20, x26
        add     x1, x21, x5
        lsr     x1, x1, #2
        lsr     x2, x27, #2
        madd    x3, x26, x25, x23
        add     x3, x3, #4096
        mov     x4, #0
        bl      npu_gather
        add     x26, x26, #1
        cmp     x26, x24
        b.lo    51b
6:      mov     x26, #0                 // SwiGLU of each token
61:     madd    x0, x26, x25, x23
        add     x1, x0, #4096
        mov     x2, x27
        bl      silu_mul
        add     x26, x26, #1
        cmp     x26, x24
        b.lo    61b
        cmp     x24, #4
        b.lo    7f
        mov     x0, x20                 // into the input of down
        mov     x1, x23
        mov     x2, x25
        lsr     x3, x21, #3
        lsr     x4, x27, #3
        bl      npu_scatter4
        b       8f
7:      mov     x26, #0
71:     add     x0, x20, x26
        madd    x1, x26, x25, x23
        lsr     x2, x21, #3
        lsr     x3, x27, #3
        bl      npu_scatter
        add     x26, x26, #1
        cmp     x26, x24
        b.lo    71b
8:      add     x21, x21, x27
        cmp     x21, x22
        b.lo    1b
        mov     sp, x29
        ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void qkv_item(uint64 i x0, uint64 variant x1)
// Rows of head i of the fused Q/K/V matrix (q heads, then k, then v) for all
// tokens (with the NPU, those of tokens fb_t0 .. fb_t0 + tp_ab_b - 1, from
// the planes of its outputs). Then per token t: q heads get QK-norm and RoPE;
// k heads QK-norm, RoPE and the copy into the K cache at pos0 + t; v heads
// the copy into the V cache. With the K and V in the NPU's layouts too
// (npa_wr) the head goes there (npa_head). With the attention on the NPU
// (npa_act) nothing reads the rows of BQKV: the head's rows go on the stack
// instead (they stay in this core's caches) and from there into the layouts.
        .equ QI_STRIDE, 96                      // bytes per token of the rows
        .equ QI_ROWS,   104                     // the rows on the stack, else 0
qkv_item:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x0, [sp, #80]
        mov     x29, sp
        ADR_L   x9, g_mm_m4
        ldr     x9, [x9]
        stp     x9, xzr, [x29, #QI_STRIDE]
        ADR_L   x19, g_ctx
        mov     x20, x0                 // i
        PICK_KERNEL x9
        ldr     x22, [x19, #CTX_HEAD_DIM]
        mul     x3, x20, x22            // first row of the head
        ldr     x1, [x19, #CTX_BUF_BQKV]
        add     x21, x1, x3, lsl #2
        ADR_L   x10, fb_t0              // (x9 holds the kernel)
        ldr     x10, [x10]
        ADR_L   x11, g_mm_m4
        ldr     x11, [x11]
        madd    x21, x10, x11, x21      // x21 = its output for token fb_t0
        ADR_L   x0, fb_w
        ldr     x0, [x0]
        ldr     x2, [x19, #CTX_DIM]
        add     x4, x3, x22
        ADR_L   x10, fb_npu
        ldr     x10, [x10]
        cbnz    x10, 11f
        blr     x9
        b       10f
11:     lsr     x25, x3, #2             // NPU: the head's rows of every token
        ADR_L   x9, tp_ab_b             // from the planes of its outputs
        ldr     x24, [x9]
        ADR_L   x9, npa_act
        ldr     x9, [x9]
        cbz     x9, 13f
        lsl     x27, x22, #2            // the attention on the NPU: rows on
        mul     x9, x24, x27            // the stack
        add     x9, x9, #15
        and     x9, x9, #~15
        sub     sp, sp, x9
        mov     x21, sp
        stp     x27, x21, [x29, #QI_STRIDE]
13:     mov     x26, x21
        ldr     x27, [x29, #QI_STRIDE]
        mov     x23, #0
12:     mov     x0, x23
        mov     x1, x25
        lsr     x2, x22, #2
        mov     x3, x26
        mov     x4, #0
        bl      npu_gather
        add     x26, x26, x27
        add     x23, x23, #1
        cmp     x23, x24
        b.lo    12b
10:     ADR_L   x9, fb_qnorm
        ldr     x23, [x9]               // x23 = QK-norm weights, 0 for v heads
        mov     x24, #0                 // x24 = cache row of token 0, 0 for q heads
        ldr     x0, [x19, #CTX_N_HEADS]
        subs    x20, x20, x0
        b.lo    3f
        ADR_L   x9, fb_knorm
        ldr     x23, [x9]
        ldr     x6, [x19, #CTX_BUF_K_CACHE]
        ldr     x0, [x19, #CTX_N_KV_HEADS]
        subs    x20, x20, x0
        b.hs    1f
        add     x20, x20, x0            // k head
        b       2f
1:      mov     x23, #0                 // v head
        ldr     x6, [x19, #CTX_BUF_V_CACHE]
2:      ldr     x0, [x19, #CTX_MAX_SEQ]
        ADR_L   x9, tp_pos
        ldr     x1, [x9]
        ADR_L   x9, fb_t0
        ldr     x9, [x9]
        add     x1, x1, x9
        madd    x20, x20, x0, x1        // kv head * max_seq + pos0 + fb_t0
        mul     x20, x20, x22
        ADR_L   x9, g_kv16
        ldr     x9, [x9]
        mov     x10, #2
        sub     x10, x10, x9
        lsl     x20, x20, x10           // f32 or f16 elements
        ADR_L   x9, tp_kv_base
        ldr     x1, [x9]
        add     x20, x1, x20
        add     x24, x6, x20
3:      mov     x20, #0                 // t - fb_t0
        ADR_L   x9, fb_t0
        ldr     x25, [x9]
        mul     x25, x25, x22
        lsl     x25, x25, #1            // RoPE table offset of token t
        ADR_L   x9, tp_ab_b
        ldr     x26, [x9]
        ldr     x27, [x29, #QI_STRIDE]  // token stride of the rows
4:      cmp     x20, x26
        b.hs    9f
        cbz     x23, 5f
        mov     x0, x21
        mov     x1, x21
        mov     x2, x23
        mov     x3, x22
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        mov     x0, x21
        ldr     x1, [x19, #CTX_BUF_BCOS]
        add     x1, x1, x25
        ldr     x2, [x19, #CTX_BUF_BSIN]
        add     x2, x2, x25
        mov     x3, #1
        mov     x4, x22
        bl      rope_apply
5:      cbz     x24, 7f
        lsl     x3, x22, #2             // head bytes
        mov     x13, #0
        ADR_L   x9, g_kv16
        ldr     x9, [x9]
        cbnz    x9, 89f
6:      add     x14, x21, x13
        ldp     q0, q1, [x14]
        add     x14, x24, x13
        stp     q0, q1, [x14]
        add     x13, x13, #32
        cmp     x13, x3
        b.lo    6b
        add     x24, x24, x3
        b       7f
89:     add     x14, x21, x13           // f16 cache (FCVTN, round to nearest even)
        ldp     q0, q1, [x14]
        fcvtn   v0.4h, v0.4s
        fcvtn2  v0.8h, v1.4s
        add     x14, x24, x13, lsr #1
        str     q0, [x14]
        add     x13, x13, #32
        cmp     x13, x3
        b.lo    89b
        add     x24, x24, x3, lsr #1
7:      add     x21, x21, x27
        add     x25, x25, x22, lsl #1
        add     x20, x20, #1
        b       4b
9:      ldp     x2, x1, [x29, #QI_STRIDE]
        ldr     x0, [x29, #88]
        cbz     x1, 92f
        bl      npa_head_rows           // from the rows on the stack
        b       91f
92:     ADR_L   x9, npa_wr              // the K and V in the NPU's layouts: the
        ldr     x9, [x9]                // head there too
        cbz     x9, 91f
        bl      npa_head
91:     mov     sp, x29
        ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// void mm_item(uint64 i x0, uint64 variant x1, uint64 n x2)
// Rows of chunks i .. i + n - 1 (fb_rows rows each) of the matrix fb_w (fb_m
// rows, K = fb_k) for all tokens into fb_o.
mm_item:
        stp     x29, x30, [sp, #-16]!
        PICK_KERNEL x9
        ADR_L   x10, fb_rows
        ldr     x10, [x10]
        mul     x3, x0, x10             // r0
        madd    x4, x2, x10, x3
        ADR_L   x11, fb_m
        ldr     x11, [x11]
        cmp     x4, x11
        csel    x4, x4, x11, lo         // r1 = min(r0 + n rows, M)
        ADR_L   x0, fb_w
        ldr     x0, [x0]
        ADR_L   x1, fb_o
        ldr     x1, [x1]
        ADR_L   x2, fb_k
        ldr     x2, [x2]
        blr     x9
        ldp     x29, x30, [sp], #16
        ret

// void silu_item(uint64 i x0)
// SwiGLU of quarter i % 4 of token i / 4 (gate = silu(gate) * up in place),
// then that quarter of the gate into the q8b slot of the token.
silu_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        lsr     x20, x0, #2             // t
        and     x0, x0, #3              // quarter
        ldr     x5, [x19, #CTX_HIDDEN_DIM]
        lsr     x1, x5, #5              // blocks of 32
        mul     x2, x1, x0
        lsr     x2, x2, #2              // first block of the quarter
        madd    x3, x1, x0, x1          // (quarter + 1) * blocks
        lsr     x3, x3, #2
        sub     x3, x3, x2
        lsl     x22, x3, #5             // x22 = floats in the quarter
        lsl     x21, x2, #5             // x21 = k0
        lsl     x6, x5, #3
        mul     x6, x6, x20
        ldr     x0, [x19, #CTX_BUF_BGU]
        add     x0, x0, x6              // gate of token t
        add     x0, x0, x21, lsl #2     // + k0
        add     x1, x0, x5, lsl #2      // up + k0
        mov     x2, x22
        bl      silu_mul
        ldr     x5, [x19, #CTX_HIDDEN_DIM]
        lsl     x6, x5, #3
        mul     x6, x6, x20
        ldr     x0, [x19, #CTX_BUF_BGU]
        add     x0, x0, x6
        add     x0, x0, x21, lsl #2
        mov     x1, x22
        mov     x2, x20
        mov     x3, x21
        bl      quantize_x_slot
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void conv_item(uint64 i x0, uint64 variant x1)
// LFM2 short convolution of channels c0 = 32 i .. c0 + 31 for the batch: the
// rows of these channels in the B, C and x planes of in_proj (fb_w, output
// fb_o = buf_bgu, token stride g_mm_m4) for all tokens, then for each token in
// order the convolution step of the single-token path on these channels
// (lfm2_shortconv_strided, history fb_hist, kernel fb_taps) into buf_batt.
// Channels are independent, so the split does not change any result.
conv_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        lsl     x20, x0, #5             // c0
        PICK_KERNEL x21
        ldr     x22, [x19, #CTX_DIM]
        mov     x23, #0                 // plane B, C, x
1:      madd    x3, x23, x22, x20       // r0
        add     x4, x3, #32
        ADR_L   x0, fb_w
        ldr     x0, [x0]
        ADR_L   x1, fb_o
        ldr     x1, [x1]
        mov     x2, x22
        blr     x21
        add     x23, x23, #1
        cmp     x23, #3
        b.lo    1b
        mov     x23, #0                 // t
        ADR_L   x9, tp_ab_b
        ldr     x24, [x9]
2:      cmp     x23, x24
        b.hs    9f
        madd    x0, x23, x22, x20
        ldr     x1, [x19, #CTX_BUF_BATT]
        add     x0, x1, x0, lsl #2      // out: channel c0 of token t
        ADR_L   x9, g_mm_m4
        ldr     x9, [x9]
        ADR_L   x1, fb_o
        ldr     x1, [x1]
        madd    x1, x23, x9, x1
        add     x1, x1, x20, lsl #2     // B of channel c0, token t
        ADR_L   x9, fb_taps
        ldr     x2, [x9]
        add     x2, x2, x20, lsl #2
        ADR_L   x9, fb_hist
        ldr     x3, [x9]
        add     x3, x3, x20, lsl #2
        mov     x4, #32
        lsl     x5, x22, #2             // plane stride
        bl      lfm2_shortconv_strided
        add     x23, x23, #1
        b       2b
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void transformer_forward_batch(const uint32 *toks x0, uint64 B x1, uint64 pos0 x2,
//                                int compute_logits x3)
// Prompt prefill of B <= MAX_BATCH tokens at pos0 .. pos0 + B - 1: weights are
// streamed once per layer for the batch in pool jobs (mm_item; qkv_item also
// runs QK-norm, RoPE and the KV copy of its head), residual adds, RMSNorm,
// quantization and SwiGLU are pool jobs over the tokens (norm_item,
// silu_item), the attention of all tokens is one pool job (attn_pair_item),
// and token t attends to 0 .. pos0 + t after the whole batch is in the KV
// cache. LFM2 short-convolution layers run conv_item instead of Q/K/V and
// attention; LFM2 attention (head_dim 64, 3 query heads per kv head) is one
// pool job of attn_tri_item. Other head layouts take the per-token path.
// Bit-identical to B transformer_forward calls.
        .equ FB_TOKS,     96
        .equ FB_POS0,     104
        .equ FB_LOGITS,   112
        .equ FB_IN_NORM,  120
        .equ FB_Q_NORM,   128
        .equ FB_K_NORM,   136
        .equ FB_POST_NORM, 144
        .equ FB_QKV,      152
        .equ FB_O,        160
        .equ FB_GU,       168
        .equ FB_DOWN,     176
        .equ FB_QKVM,     184
        .equ FB_SAVE_Q,   192
        .equ FB_SAVE_ATT, 200
        .equ FB_PAIR,     208             // batched attention: 1 attn_pair_item,
                                          // 2 attn_tri_item, 0 per token
        .equ FB_TAPS,     216             // LFM2 convolution kernel, 0 = attention
        .equ FB_SZ,       224
transformer_forward_batch:
        stp     x29, x30, [sp, #-FB_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        str     x0, [sp, #FB_TOKS]
        mov     x20, x1                 // B
        str     x2, [sp, #FB_POS0]
        str     x3, [sp, #FB_LOGITS]
        ldr     x21, [x19, #CTX_DIM]
        ldr     x22, [x19, #CTX_HEAD_DIM]
        ucvtf   s0, x22
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s0, s1, s0
        ADR_L   x9, tp_scale
        str     s0, [x9]
        ldr     x0, [x19, #CTX_N_HEADS]
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        udiv    x0, x0, x1
        ADR_L   x9, tp_gqa
        str     w0, [x9]
        and     x1, x0, #1              // attn_pair_item needs pairs of query
        cmp     x22, #128               // heads per kv head and head_dim 128,
        ccmp    x1, #0, #0, eq          // attn_tri_item three query heads per
        cset    x1, eq                  // kv head and head_dim 64 (LFM2)
        cmp     x0, #3
        mov     x3, #64
        ccmp    x22, x3, #0, eq
        mov     x2, #2
        csel    x1, x2, x1, eq
        str     x1, [sp, #FB_PAIR]
        ADR_L   x9, g_npu_on            // the matmuls of a pass of NPU_MIN_B
        ldr     x9, [x9]                // tokens or more on the NPU
        cmp     x20, #NPU_MIN_B
        csel    x9, x9, xzr, hs
        ADR_L   x10, fb_npu
        str     x9, [x10]
        ADR_L   x10, npa_act            // and its attention (npa_pass)
        str     xzr, [x10]
        ADR_L   x10, npa_wr
        str     xzr, [x10]
        .ifdef NPU_PROF
        mov     x0, #6
        bl      npu_prof_mark
        .endif
        ldr     x0, [x19, #CTX_Q_DIM]
        ldr     x1, [x19, #CTX_KV_DIM]
        add     x0, x0, x1, lsl #1
        str     x0, [sp, #FB_QKVM]
        // embeddings and RoPE tables of every token
        mov     x23, #0
1:      cmp     x23, x20
        b.hs    2f
        ldr     x0, [sp, #FB_TOKS]
        ldr     w0, [x0, x23, lsl #2]
        ADR_L   x2, g_emb_rs
        ldr     x2, [x2]
        ldr     x1, [x19, #CTX_EMB_PTR]
        madd    x0, x0, x2, x1
        mul     x1, x23, x21
        lsl     x1, x1, #2
        ldr     x2, [x19, #CTX_BUF_BX]
        add     x1, x1, x2
        mov     x2, x21
        bl      emb_row
        lsl     x5, x22, #1
        mul     x5, x5, x23             // t * (head_dim / 2) * 4
        ldr     x0, [x19, #CTX_BUF_BCOS]
        add     x0, x0, x5
        ldr     x1, [x19, #CTX_BUF_BSIN]
        add     x1, x1, x5
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        lsr     x3, x22, #1
        ldr     x4, [sp, #FB_POS0]
        add     x4, x4, x23
        bl      compute_rope_cs
        add     x23, x23, #1
        b       1b
2:      ADR_L   x9, g_mm_b              // tokens for the kernel and the items
        str     x20, [x9]
        ADR_L   x9, tp_ab_b
        str     x20, [x9]
        ADR_L   x9, fb_t0
        str     xzr, [x9]
        mov     x24, #0                 // layer
        ADR_L   x9, fb_npu              // the NPU and the CPU at once on the two
        ldr     x9, [x9]                // halves of the pass, when the helper
        cbz     x9, .Lfb_layer          // thread submits the jobs
        ADR_L   x9, npu_hok
        ldr     x9, [x9]
        cbz     x9, 1f
        cmp     x20, #(2 * NPU_MIN_B)
        b.lo    1f
        mov     x0, x20                 // and when the halves do not read the
        bl      npu_pipe_ok             // weights much more often
        cbnz    x0, .Lfb_pipe
1:      ldr     x0, [sp, #FB_POS0]      // the pass in one piece on the NPU: its
        mov     x1, x20                 // attention there too?
        mov     x2, #0
        bl      npa_pass
.Lfb_layer:
        mov     x0, x20
        bl      rest_look
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x24, x0
        b.hs    .Lfb_layers_done
        ldr     x0, [x19, #CTX_LAYER_STRIDE]
        ldr     x1, [x19, #CTX_LAYERS_PTR]
        madd    x0, x24, x0, x1
        ldr     x1, [x19, #CTX_IS_LFM2]
        cbnz    x1, 63f
        str     xzr, [sp, #FB_TAPS]
        str     x0, [sp, #FB_IN_NORM]
        add     x0, x0, x21, lsl #2
        str     x0, [sp, #FB_Q_NORM]
        add     x0, x0, x22, lsl #2
        str     x0, [sp, #FB_K_NORM]
        add     x0, x0, x22, lsl #2
        str     x0, [sp, #FB_POST_NORM]
        ldr     x0, [sp, #FB_IN_NORM]   // projections: offsets from layer_layout
        ADR_L   x9, g_proj_off
        ldr     x1, [x9]
        add     x1, x1, x0
        str     x1, [sp, #FB_QKV]
        ldr     x1, [x9, #24]
        add     x1, x1, x0
        str     x1, [sp, #FB_O]
        ldr     x1, [x9, #32]
        add     x1, x1, x0
        str     x1, [sp, #FB_GU]
        ldr     x1, [x9, #48]
        add     x1, x1, x0
        str     x1, [sp, #FB_DOWN]
        b       64f
63:     ldr     x9, [x19, #CTX_MMAP_BASE]   // LFM2 descriptor, as in transformer_forward
        RESOLVE FB_IN_NORM, 1
        RESOLVE FB_POST_NORM, 2
        RESOLVE FB_Q_NORM, 3
        RESOLVE FB_K_NORM, 4
        RESOLVE FB_QKV, 5
        RESOLVE FB_O, 8
        RESOLVE FB_GU, 10
        RESOLVE FB_DOWN, 12
        ldr     x1, [x0, #(8 * 9)]
        cbz     x1, 65f
        add     x1, x1, x9
65:     str     x1, [sp, #FB_TAPS]
64:     ADR_L   x9, g_kv_off
        ldr     x2, [x9, x24, lsl #3]
        ADR_L   x9, tp_kv_base
        str     x2, [x9]
        // residual of the previous layer's FFN, input RMSNorm and quantization
        ldr     x0, [sp, #FB_IN_NORM]
        ADR_L   x9, fb_norm
        str     x0, [x9]
        cmp     x24, #0
        cset    x0, ne
        ADR_L   x9, fb_res
        str     x0, [x9]
        ADR_L   x9, fb_npu
        ldr     x9, [x9]
        cbz     x9, 66f
        mov     x0, #0                  // NPU: the norm writes the input of Q/K/V
        mov     x1, x20
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        ADR_L   x0, npu_norm_item
        add     x1, x20, #3
        lsr     x1, x1, #2
        bl      tp_for
        .ifdef NPU_PROF
        mov     x0, #0
        bl      npu_prof_mark
        .endif
        b       70f
66:     ADR_L   x0, norm_item
        mov     x1, x20
        bl      tp_for
        ldr     x0, [sp, #FB_TAPS]
        cbz     x0, 70f
        // LFM2 short convolution: in_proj rows and the step of 32 channels for
        // all tokens per chunk (conv_item) into buf_batt, then its quantization
        // for out_proj (the q8b slots hold the input until every chunk is done)
        ldr     x0, [sp, #FB_QKV]
        ldr     x1, [x19, #CTX_BUF_BGU]
        add     x2, x21, x21, lsl #1    // B, C, x rows
        mov     x3, x21
        mov     x4, #0
        bl      fb_mm
        ldr     x0, [sp, #FB_TAPS]
        ADR_L   x9, fb_taps
        str     x0, [x9]
        lsl     x0, x21, #3
        ldr     x1, [x19, #CTX_BUF_CONV]
        madd    x0, x24, x0, x1         // history planes of layer l
        ADR_L   x9, fb_hist
        str     x0, [x9]
        ldr     x1, [sp, #FB_POS0]
        cbnz    x1, 72f
        lsl     x1, x21, #3
71:     stp     xzr, xzr, [x0], #16
        subs    x1, x1, #16
        b.ne    71b
72:     ADR_L   x0, conv_item
        lsr     x1, x21, #5
        bl      tp_for
        ldr     x0, [x19, #CTX_BUF_BATT]
        mov     x1, x21
        mov     x2, x20
        lsl     x3, x21, #2
        bl      quantize_x_batch
        b       81f
70:     // Q, K, V by heads with QK-norm, RoPE and the KV cache at pos0 + t
        ldr     x0, [sp, #FB_QKV]
        ldr     x1, [x19, #CTX_BUF_BQKV]
        ldr     x2, [sp, #FB_QKVM]
        mov     x3, x21
        mov     x4, #0
        bl      fb_mm
        ADR_L   x9, fb_npu
        ldr     x9, [x9]
        cbz     x9, 73f
        mov     x0, x24                 // NPU: Q, K, V (qkv_item reads the planes)
        bl      npu_mm_run
        cbnz    x0, .Lfb_npu_err
        .ifdef NPU_PROF
        mov     x0, #1
        bl      npu_prof_mark
        .endif
73:     ldr     x0, [sp, #FB_Q_NORM]
        ADR_L   x9, fb_qnorm
        str     x0, [x9]
        ldr     x0, [sp, #FB_K_NORM]
        ADR_L   x9, fb_knorm
        str     x0, [x9]
        ldr     x0, [sp, #FB_POS0]
        ADR_L   x9, tp_pos
        str     x0, [x9]
        ADR_L   x9, npa_wr              // the K and V in the NPU's layouts: the
        ldr     x9, [x9]                // pass in slot 0
        cbz     x9, 74f
        mov     x0, #0
        bl      npa_half
        mov     x0, x24
        mov     x1, #0
        bl      npa_use
74:     ADR_L   x0, qkv_item
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        ldr     x2, [x19, #CTX_N_HEADS]
        add     x1, x2, x1, lsl #1
        bl      tp_for
        .ifdef NPU_PROF
        mov     x0, #2
        bl      npu_prof_mark
        .endif
        ADR_L   x9, npa_act
        ldr     x9, [x9]
        cbz     x9, 75f
        mov     x0, x24                 // scores, softmax, P V, the input of O
        mov     x1, #0
        bl      npa_qk_submit
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        mov     x0, #0
        bl      npu_mm_post
        mov     x0, x24
        mov     x1, #0
        bl      npa_smax
        mov     x0, x24
        mov     x1, #0
        bl      npa_pv_submit
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        mov     x0, #0
        bl      npu_mm_post
        mov     x0, x24
        mov     x1, #0
        bl      npa_out
        .ifdef NPU_PROF
        mov     x0, #3
        bl      npu_prof_mark
        .endif
        b       84f
75:     // attention of the whole batch in one pool job: a chunk is a pair of
        // query heads of a group of tokens (its outputs come back quantized)
        ldr     x0, [sp, #FB_PAIR]
        cbz     x0, 80f
        ADR_L   x9, tp_att_shift
        ldr     x3, [x9]
        mov     x4, #1
        lsl     x4, x4, x3
        sub     x4, x4, #1
        add     x2, x20, x4
        lsr     x2, x2, x3              // token groups
        cmp     x0, #2
        b.eq    82f
        ldr     x1, [x19, #CTX_N_HEADS]
        lsr     x1, x1, #1              // head pairs
        mul     x1, x1, x2
        ADR_L   x0, attn_pair_item
        bl      tp_for
        b       81f
82:     ldr     x1, [x19, #CTX_N_KV_HEADS]  // LFM2: the three heads of a kv head
        mul     x1, x1, x2
        ADR_L   x0, attn_tri_item
        bl      tp_for
        b       81f
80:     // otherwise per token: point buf_q / buf_att_out at token t (no copies)
        ldr     x0, [x19, #CTX_BUF_Q]
        str     x0, [sp, #FB_SAVE_Q]
        ldr     x0, [x19, #CTX_BUF_ATT_OUT]
        str     x0, [sp, #FB_SAVE_ATT]
        mov     x23, #0
9:      cmp     x23, x20
        b.hs    10f
        ldr     x0, [sp, #FB_QKVM]
        lsl     x0, x0, #2
        mul     x0, x0, x23
        ldr     x1, [x19, #CTX_BUF_BQKV]
        add     x0, x0, x1
        str     x0, [x19, #CTX_BUF_Q]
        ldr     x0, [x19, #CTX_Q_DIM]
        lsl     x0, x0, #2
        mul     x0, x0, x23
        ldr     x1, [x19, #CTX_BUF_BATT]
        add     x0, x0, x1
        str     x0, [x19, #CTX_BUF_ATT_OUT]
        ldr     x0, [sp, #FB_POS0]
        add     x0, x0, x23
        ADR_L   x9, tp_pos
        str     x0, [x9]
        ldr     x0, [x19, #CTX_N_HEADS]
        bl      tp_attn
        add     x23, x23, #1
        b       9b
10:     ldr     x0, [sp, #FB_SAVE_Q]
        str     x0, [x19, #CTX_BUF_Q]
        ldr     x0, [sp, #FB_SAVE_ATT]
        str     x0, [x19, #CTX_BUF_ATT_OUT]
        ldr     x0, [x19, #CTX_BUF_BATT] // outputs into the q8b slots
        ldr     x1, [x19, #CTX_Q_DIM]
        mov     x2, x20
        lsl     x3, x1, #2
        bl      quantize_x_batch
81:     ADR_L   x9, fb_npu
        ldr     x9, [x9]
        cbz     x9, 83f
        .ifdef NPU_PROF
        mov     x0, #3
        bl      npu_prof_mark
        .endif
        mov     x0, #1                  // NPU: output projection of buf_batt
        mov     x1, x20
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        ldr     x0, [x19, #CTX_BUF_BATT]
        ldr     x1, [x19, #CTX_Q_DIM]
        lsl     x1, x1, #2
        mov     x2, x20
        bl      npu_pack_rows
        .ifdef NPU_PROF
        mov     x0, #4
        bl      npu_prof_mark
        .endif
84:     mov     x0, x24
        bl      npu_mm_run
        cbnz    x0, .Lfb_npu_err
        .ifdef NPU_PROF
        mov     x0, #1
        bl      npu_prof_mark
        .endif
        ldr     x0, [sp, #FB_POST_NORM] // residual and RMSNorm write the input of
        ADR_L   x9, fb_norm             // gate + up
        str     x0, [x9]
        mov     x0, #1
        ADR_L   x9, fb_res
        str     x0, [x9]
        mov     x0, #2
        mov     x1, x20
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        ADR_L   x0, npu_norm_item
        add     x1, x20, #3
        lsr     x1, x1, #2
        bl      tp_for
        .ifdef NPU_PROF
        mov     x0, #0
        bl      npu_prof_mark
        .endif
        mov     x0, x24
        bl      npu_mm_run
        cbnz    x0, .Lfb_npu_err
        .ifdef NPU_PROF
        mov     x0, #1
        bl      npu_prof_mark
        .endif
        mov     x0, #3                  // SwiGLU writes the input of down
        mov     x1, x20
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        ADR_L   x0, npu_silu_item
        add     x1, x20, #3
        lsr     x1, x1, #2
        lsl     x1, x1, #2
        bl      tp_for
        .ifdef NPU_PROF
        mov     x0, #5
        bl      npu_prof_mark
        .endif
        mov     x0, x24                 // the next layer's norm adds the residual
        bl      npu_mm_run
        cbnz    x0, .Lfb_npu_err
        .ifdef NPU_PROF
        mov     x0, #1
        bl      npu_prof_mark
        .endif
        b       88f
83:     ldr     x0, [sp, #FB_O]         // output projection for the batch
        ldr     x1, [x19, #CTX_BUF_BXB]
        mov     x2, x21
        ldr     x3, [x19, #CTX_Q_DIM]
        mov     x4, #3
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        // residual, post-attention RMSNorm and quantization
        ldr     x0, [sp, #FB_POST_NORM]
        ADR_L   x9, fb_norm
        str     x0, [x9]
        mov     x0, #1
        ADR_L   x9, fb_res
        str     x0, [x9]
        ADR_L   x0, norm_item
        mov     x1, x20
        bl      tp_for
        ldr     x0, [sp, #FB_GU]        // fused gate + up for the batch
        ldr     x1, [x19, #CTX_BUF_BGU]
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        lsl     x2, x2, #1
        mov     x3, x21
        mov     x4, #4
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        ADR_L   x0, silu_item           // SwiGLU, a quarter of a token per chunk
        lsl     x1, x20, #2
        bl      tp_for
        ldr     x0, [sp, #FB_DOWN]      // down projection (input: gate half); the
        ldr     x1, [x19, #CTX_BUF_BXB] // next layer's norm_item adds the residual
        mov     x2, x21
        ldr     x3, [x19, #CTX_HIDDEN_DIM]
        mov     x4, #6
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
88:     add     x24, x24, #1
        b       .Lfb_layer
.Lfb_layers_done:
        ADR_L   x9, fb_npu
        ldr     x9, [x9]
        cbz     x9, 16f
        sub     x0, x20, #1             // NPU: the last FFN's residual of the last
        mul     x5, x0, x21             // token (only its hidden state is needed)
        ldr     x3, [x19, #CTX_BUF_BX]
        add     x3, x3, x5, lsl #2
        mov     x1, #0
        lsr     x2, x21, #2
        mov     x4, #1
        bl      npu_gather
        b       18f
16:     mov     x23, #0
17:     cmp     x23, x20                // residual of the last FFN
        b.hs    18f
        mul     x5, x23, x21
        lsl     x5, x5, #2
        ldr     x0, [x19, #CTX_BUF_BX]
        add     x0, x0, x5
        ldr     x1, [x19, #CTX_BUF_BXB]
        add     x1, x1, x5
        mov     x2, x21
        bl      vec_add
        add     x23, x23, #1
        b       17b
18:
.Lfb_logits:
        ldr     x0, [sp, #FB_LOGITS]
        cbz     x0, 19f
        sub     x1, x20, #1             // final RMSNorm of the last token + LM head
        mul     x1, x1, x21
        lsl     x1, x1, #2
        ldr     x2, [x19, #CTX_BUF_BX]
        add     x1, x1, x2
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ADR_L   x0, g_lmh_ptr
        ldr     x0, [x0]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        mov     x4, x21
        SET_KTAB_LMH
        bl      tp_matmul
        .ifdef NPU_PROF
        mov     x0, #6
        bl      npu_prof_mark
        .endif
19:     ADR_L   x9, fb_npu
        str     xzr, [x9]
        ADR_L   x9, npa_act
        str     xzr, [x9]
        ADR_L   x9, npa_wr
        str     xzr, [x9]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #FB_SZ
        ret
.Lfb_npu_err:
        mov     x0, #2
        ADR_L   x1, msg_npu_err
        bl      write_cstr
        mov     x0, #1
        b       sys_exit_group

// void moe_prefill(const uint32 *toks x0, uint64 n x1, int compute_logits x2,
//                  uint64 pass x3)
// The prompt of a model with experts (.asmbin v5), layer by layer: each
// layer's attention in passes with the items of transformer_forward_batch
// (norm, Q/K/V with QK-norm, RoPE and the KV cache, the attention, O, the
// residual and the post-attention norm), its rows in windows of buf_mbx
// (residual) and buf_mbxb (the experts' input); then the layer's experts for
// all n tokens at once (moe_layer_batch: each expert's matrices once per
// group of up to MAX_BATCH of its tokens), which add their outputs to
// buf_mbx in each token's order of choice. On the CPU, passes of MAX_BATCH
// tokens: bit-identical to n transformer_forward calls. With the NPU
// (g_npu_on, n >= NPU_MIN_B) passes of equal size, at most `pass` tokens (the
// split of K in npu_init assumes those): Q/K/V and O there in fp16, the
// attention too where npa_pass puts it (each layer's passes from position 0
// into that layer's K and V layouts, npa_rewind), the norms' f32 rows for the
// experts (fb_post); the experts stay on the threads. The logits of the last
// token when asked.
        .equ MP_TOKS,     96
        .equ MP_LOGITS,   104
        .equ MP_SAVE_BX,  112
        .equ MP_SAVE_BXB, 120
        .equ MP_IN_NORM,  128
        .equ MP_Q_NORM,   136
        .equ MP_K_NORM,   144
        .equ MP_POST_NORM, 152
        .equ MP_QKV,      160
        .equ MP_O,        168
        .equ MP_ROUTER,   176
        .equ MP_PASS,     184             // NPU: tokens per pass; 0: the CPU
        .equ MP_SZ,       192
moe_prefill:
        stp     x29, x30, [sp, #-MP_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        str     x0, [sp, #MP_TOKS]
        mov     x20, x1                 // n
        str     x2, [sp, #MP_LOGITS]
        mov     x9, #0                  // the NPU: passes of equal size up to
        ADR_L   x10, g_npu_on           // `pass` tokens
        ldr     x10, [x10]
        cbz     x10, 1f
        cmp     x1, #NPU_MIN_B
        b.lo    1f
        mov     x10, #NPU_BATCH
        cmp     x3, x10
        csel    x3, x3, x10, ls
        cbz     x3, 1f
        add     x9, x1, x3
        sub     x9, x9, #1
        udiv    x9, x9, x3              // passes
        add     x10, x1, x9
        sub     x10, x10, #1
        udiv    x9, x10, x9             // tokens of each
1:      str     x9, [sp, #MP_PASS]
        MPROF   15
        ldr     x21, [x19, #CTX_DIM]
        ldr     x22, [x19, #CTX_HEAD_DIM]
        ucvtf   s0, x22
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s0, s1, s0
        ADR_L   x9, tp_scale
        str     s0, [x9]
        ldr     x0, [x19, #CTX_N_HEADS]
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        udiv    x0, x0, x1
        ADR_L   x9, tp_gqa
        str     w0, [x9]
        ADR_L   x9, fb_npu              // the CPU only
        str     xzr, [x9]
        ADR_L   x9, npa_act
        str     xzr, [x9]
        ADR_L   x9, npa_wr
        str     xzr, [x9]
        ADR_L   x9, fb_t0
        str     xzr, [x9]
        ldr     x0, [x19, #CTX_BUF_BX]
        str     x0, [sp, #MP_SAVE_BX]
        ldr     x0, [x19, #CTX_BUF_BXB]
        str     x0, [sp, #MP_SAVE_BXB]
        mov     x23, #0                 // embeddings of every token into buf_mbx
1:      cmp     x23, x20
        b.hs    2f
        ldr     x0, [sp, #MP_TOKS]
        ldr     w0, [x0, x23, lsl #2]
        ADR_L   x2, g_emb_rs
        ldr     x2, [x2]
        ldr     x1, [x19, #CTX_EMB_PTR]
        madd    x0, x0, x2, x1
        mul     x1, x23, x21
        ldr     x2, [x19, #CTX_BUF_MBX]
        add     x1, x2, x1, lsl #2
        mov     x2, x21
        bl      emb_row
        add     x23, x23, #1
        b       1b
2:      mov     x24, #0                 // layer
.Lmp_layer:
        mov     x0, x20
        bl      rest_look
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x24, x0
        b.hs    .Lmp_done
        ldr     x0, [x19, #CTX_LAYER_STRIDE]
        ldr     x1, [x19, #CTX_LAYERS_PTR]
        madd    x0, x24, x0, x1
        str     x0, [sp, #MP_IN_NORM]
        add     x1, x0, x21, lsl #2
        str     x1, [sp, #MP_Q_NORM]
        add     x1, x1, x22, lsl #2
        str     x1, [sp, #MP_K_NORM]
        add     x1, x1, x22, lsl #2
        str     x1, [sp, #MP_POST_NORM]
        ADR_L   x9, g_proj_off
        ldr     x1, [x9]
        add     x1, x1, x0
        str     x1, [sp, #MP_QKV]
        ldr     x1, [x9, #24]
        add     x1, x1, x0
        str     x1, [sp, #MP_O]
        ADR_L   x9, g_router_off
        ldr     x1, [x9]
        add     x1, x1, x0
        str     x1, [sp, #MP_ROUTER]
        ADR_L   x9, g_kv_off
        ldr     x2, [x9, x24, lsl #3]
        ADR_L   x9, tp_kv_base
        str     x2, [x9]
        ldr     x9, [sp, #MP_PASS]      // NPU: this layer's K and V layouts from
        cbz     x9, 1f                  // position 0
        bl      npa_rewind
1:      MPROF   15
        mov     x25, #0                 // pos0 of the pass
.Lmp_pass:
        cmp     x25, x20
        b.hs    .Lmp_experts
        sub     x26, x20, x25
        ldr     x9, [sp, #MP_PASS]
        cmp     x9, #0
        mov     x10, #MAX_BATCH
        csel    x9, x9, x10, ne
        cmp     x26, x9
        csel    x26, x26, x9, ls        // B
        mul     x0, x25, x21            // the pass's windows of the prompt's rows
        lsl     x0, x0, #2
        ldr     x1, [x19, #CTX_BUF_MBX]
        add     x1, x1, x0
        str     x1, [x19, #CTX_BUF_BX]
        ldr     x1, [x19, #CTX_BUF_MBXB]
        add     x1, x1, x0
        str     x1, [x19, #CTX_BUF_BXB]
        mov     x23, #0                 // RoPE tables of its tokens
3:      cmp     x23, x26
        b.hs    4f
        lsl     x5, x22, #1
        mul     x5, x5, x23
        ldr     x0, [x19, #CTX_BUF_BCOS]
        add     x0, x0, x5
        ldr     x1, [x19, #CTX_BUF_BSIN]
        add     x1, x1, x5
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        lsr     x3, x22, #1
        add     x4, x25, x23
        bl      compute_rope_cs
        add     x23, x23, #1
        b       3b
4:      ADR_L   x9, g_mm_b
        str     x26, [x9]
        ADR_L   x9, tp_ab_b
        str     x26, [x9]
        ADR_L   x9, tp_pos
        str     x25, [x9]
        ldr     x9, [sp, #MP_PASS]
        cbz     x9, .Lmp_cpu
        cmp     x26, #NPU_MIN_B
        b.hs    .Lmp_npu
.Lmp_cpu:
        ldr     x0, [sp, #MP_IN_NORM]   // input norm (the experts added their
        ADR_L   x9, fb_norm             // outputs to buf_mbx already)
        str     x0, [x9]
        ADR_L   x9, fb_res
        str     xzr, [x9]
        ADR_L   x0, norm_item
        mov     x1, x26
        bl      tp_for
        ldr     x0, [sp, #MP_QKV]       // Q, K, V by heads with QK-norm, RoPE
        ldr     x1, [x19, #CTX_BUF_BQKV] // and the KV cache at pos0 + t
        ldr     x2, [x19, #CTX_Q_DIM]
        ldr     x3, [x19, #CTX_KV_DIM]
        add     x2, x2, x3, lsl #1
        mov     x3, x21
        mov     x4, #0
        bl      fb_mm
        ldr     x0, [sp, #MP_Q_NORM]
        ADR_L   x9, fb_qnorm
        str     x0, [x9]
        ldr     x0, [sp, #MP_K_NORM]
        ADR_L   x9, fb_knorm
        str     x0, [x9]
        ADR_L   x0, qkv_item
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        ldr     x2, [x19, #CTX_N_HEADS]
        add     x1, x2, x1, lsl #1
        bl      tp_for
        ADR_L   x9, tp_att_shift        // the attention: pairs of query heads of
        ldr     x3, [x9]                // groups of tokens (outputs quantized)
        mov     x4, #1
        lsl     x4, x4, x3
        sub     x4, x4, #1
        add     x2, x26, x4
        lsr     x2, x2, x3
        ldr     x1, [x19, #CTX_N_HEADS]
        lsr     x1, x1, #1
        mul     x1, x1, x2
        ADR_L   x0, attn_pair_item
        bl      tp_for
        ldr     x0, [sp, #MP_O]         // output projection
        ldr     x1, [x19, #CTX_BUF_BXB]
        mov     x2, x21
        ldr     x3, [x19, #CTX_Q_DIM]
        mov     x4, #3
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        ldr     x0, [sp, #MP_POST_NORM] // residual and post-attention norm: the
        ADR_L   x9, fb_norm             // experts' input in buf_mbxb
        str     x0, [x9]
        mov     x0, #1
        ADR_L   x9, fb_res
        str     x0, [x9]
        ADR_L   x0, norm_item
        mov     x1, x26
        bl      tp_for
        add     x25, x25, x26
        b       .Lmp_pass
.Lmp_npu:
        ADR_L   x9, fb_npu              // the pass on the NPU, as in
        mov     x10, #1                 // transformer_forward_batch
        str     x10, [x9]
        mov     x0, x25                 // its K and V into the NPU's layouts, its
        mov     x1, x26                 // attention there?
        mov     x2, #0
        bl      npa_pass
        ldr     x0, [sp, #MP_IN_NORM]   // input norm into the input of Q/K/V
        ADR_L   x9, fb_norm
        str     x0, [x9]
        ADR_L   x9, fb_res
        str     xzr, [x9]
        mov     x0, #0
        mov     x1, x26
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        ADR_L   x0, npu_norm_item
        add     x1, x26, #3
        lsr     x1, x1, #2
        bl      tp_for
        ldr     x0, [sp, #MP_QKV]       // Q, K, V (qkv_item reads the planes)
        ldr     x1, [x19, #CTX_BUF_BQKV]
        ldr     x2, [x19, #CTX_Q_DIM]
        ldr     x3, [x19, #CTX_KV_DIM]
        add     x2, x2, x3, lsl #1
        mov     x3, x21
        mov     x4, #0
        bl      fb_mm
        mov     x0, x24
        bl      npu_mm_run
        cbnz    x0, .Lfb_npu_err
        ldr     x0, [sp, #MP_Q_NORM]
        ADR_L   x9, fb_qnorm
        str     x0, [x9]
        ldr     x0, [sp, #MP_K_NORM]
        ADR_L   x9, fb_knorm
        str     x0, [x9]
        ADR_L   x9, npa_wr
        ldr     x9, [x9]
        cbz     x9, 5f
        mov     x0, #0
        bl      npa_half
        mov     x0, x24
        mov     x1, #0
        bl      npa_use
5:      ADR_L   x0, qkv_item
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        ldr     x2, [x19, #CTX_N_HEADS]
        add     x1, x2, x1, lsl #1
        bl      tp_for
        ADR_L   x9, npa_act
        ldr     x9, [x9]
        cbz     x9, 6f
        mov     x0, x24                 // scores, softmax, P V, the input of O
        mov     x1, #0
        bl      npa_qk_submit
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        mov     x0, #0
        bl      npu_mm_post
        mov     x0, x24
        mov     x1, #0
        bl      npa_smax
        mov     x0, x24
        mov     x1, #0
        bl      npa_pv_submit
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        mov     x0, #0
        bl      npu_mm_post
        mov     x0, x24
        mov     x1, #0
        bl      npa_out
        b       7f
6:      ADR_L   x9, tp_att_shift        // the threads' attention (outputs f32 in
        ldr     x3, [x9]                // buf_batt), the input of O from them
        mov     x4, #1
        lsl     x4, x4, x3
        sub     x4, x4, #1
        add     x2, x26, x4
        lsr     x2, x2, x3
        ldr     x1, [x19, #CTX_N_HEADS]
        lsr     x1, x1, #1
        mul     x1, x1, x2
        ADR_L   x0, attn_pair_item
        bl      tp_for
        mov     x0, #1
        mov     x1, x26
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        ldr     x0, [x19, #CTX_BUF_BATT]
        ldr     x1, [x19, #CTX_Q_DIM]
        lsl     x1, x1, #2
        mov     x2, x26
        bl      npu_pack_rows
7:      mov     x0, x24                 // O
        bl      npu_mm_run
        cbnz    x0, .Lfb_npu_err
        ldr     x0, [sp, #MP_POST_NORM] // residual and post-attention norm: the
        ADR_L   x9, fb_norm             // experts' input, f32 rows of buf_mbxb
        str     x0, [x9]
        mov     x0, #1
        ADR_L   x9, fb_res
        str     x0, [x9]
        ADR_L   x9, fb_post
        str     x0, [x9]
        ADR_L   x0, npu_norm_item
        add     x1, x26, #3
        lsr     x1, x1, #2
        bl      tp_for
        ADR_L   x9, fb_post
        str     xzr, [x9]
        ADR_L   x9, fb_npu
        str     xzr, [x9]
        ADR_L   x9, npa_act
        str     xzr, [x9]
        ADR_L   x9, npa_wr
        str     xzr, [x9]
        add     x25, x25, x26
        b       .Lmp_pass
.Lmp_experts:
        MPROF   7
        mov     x0, x24
        ldr     x1, [sp, #MP_ROUTER]
        mov     x2, x20
        bl      moe_layer_batch
        add     x24, x24, #1
        b       .Lmp_layer
.Lmp_done:
        ldr     x0, [sp, #MP_SAVE_BX]
        str     x0, [x19, #CTX_BUF_BX]
        ldr     x0, [sp, #MP_SAVE_BXB]
        str     x0, [x19, #CTX_BUF_BXB]
        ldr     x0, [sp, #MP_LOGITS]
        cbz     x0, 9f
        sub     x1, x20, #1             // final RMSNorm of the last token + LM head
        mul     x1, x1, x21
        ldr     x2, [x19, #CTX_BUF_MBX]
        add     x1, x2, x1, lsl #2
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ADR_L   x0, g_lmh_ptr
        ldr     x0, [x0]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        mov     x4, x21
        SET_KTAB_LMH
        bl      tp_matmul
9:
        .ifdef MOE_PROF
        MPROF   8
        mov     x0, #0
        mov     x1, #9
        bl      moe_prof_print
        .endif
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #MP_SZ
        ret

        // NPU_PROF: the pipelined pass's time in submits, cache drops, CPU
        // steps and waits for the NPU (npu_prof_mark slots 0-3)
        .macro FBP_MARK slot
        .ifdef NPU_PROF
        str     x0, [sp, #-16]!
        mov     x0, #\slot
        bl      npu_prof_mark
        ldr     x0, [sp], #16
        .endif
        .endm
// The pass on the NPU and the CPU at once (fb_npu, the helper thread, B >=
// 2 * NPU_MIN_B, npu_pipe_ok): the tokens in two halves h = 0, 1 (n0 = B / 2
// rounded up to 4 tokens, n1 = B - n0), each an NPU pass of its own in slot
// h. While the NPU runs a matmul of one half, the threads run a CPU step of
// the other; per layer, job | CPU step:
//   Q/K/V(0) | norm(1)          Q/K/V(1) | heads, attention, O input(0)
//   O(0) | heads, attention, O input(1)     O(1) | norm 2(0)
//   gate/up(0) | norm 2(1)      gate/up(1) | SwiGLU(0)
//   down(0) | SwiGLU(1)         down(1) | norm of the next layer(0)
// Each CPU step reads the outputs of the job before it (of its half, the
// caches dropped by npu_mm_post) and writes the input of its half's next job;
// half 1 attends to the K and V of half 0, which the step before has written.
// One job runs at a time. The logits are those of the pass in one piece.
.Lfb_pipe:
        add     x0, x20, #1
        lsr     x0, x0, #1
        add     x0, x0, #3
        and     x0, x0, #~3             // n0
        sub     x1, x20, x0             // n1
        ADR_L   x9, fbp_n
        stp     x0, x1, [x9]            // tokens of each half,
        stp     xzr, x0, [x9, #16]      // its first token
        ldr     x0, [sp, #FB_QKVM]      // token stride of the Q/K/V outputs
        lsl     x0, x0, #2
        ADR_L   x9, g_mm_m4
        str     x0, [x9]
        ldr     x0, [sp, #FB_POS0]
        ADR_L   x9, tp_pos
        str     x0, [x9]
        mov     x1, x20                 // its attention on the NPU too?
        mov     x2, #1
        bl      npa_pass
        mov     x0, #0                  // the input norm of layer 0, half 0
        mov     x1, #0
        bl      fbp_norm1
        ADR_L   x9, npa_act
        ldr     x9, [x9]
        cbnz    x9, .Lfbq_layer
.Lfbp_layer:
        mov     x0, x20
        bl      rest_look
        mov     x0, x24                 // Q/K/V(0) | norm(1)
        mov     x1, #0
        bl      npu_mm_submit
        FBP_MARK 0
        cbz     x24, 1f
        mov     x0, #1
        bl      npu_mm_post
        FBP_MARK 1
1:      mov     x0, x24
        mov     x1, #1
        bl      fbp_norm1
        FBP_MARK 2
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        mov     x0, x24                 // Q/K/V(1) | attention(0)
        mov     x1, #1
        bl      npu_mm_submit
        FBP_MARK 0
        mov     x0, #0
        bl      npu_mm_post
        FBP_MARK 1
        mov     x0, x24
        mov     x1, #0
        bl      fbp_attn
        FBP_MARK 2
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        mov     x0, x24                 // O(0) | attention(1)
        mov     x1, #0
        bl      npu_mm_submit
        FBP_MARK 0
        mov     x0, #1
        bl      npu_mm_post
        FBP_MARK 1
        mov     x0, x24
        mov     x1, #1
        bl      fbp_attn
        FBP_MARK 2
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        mov     x0, x24                 // O(1) | norm 2(0)
        mov     x1, #1
        bl      npu_mm_submit
        FBP_MARK 0
        mov     x0, #0
        bl      npu_mm_post
        FBP_MARK 1
        mov     x0, x24
        mov     x1, #0
        bl      fbp_norm2
        FBP_MARK 2
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        mov     x0, x24                 // gate/up(0) | norm 2(1)
        mov     x1, #0
        bl      npu_mm_submit
        FBP_MARK 0
        mov     x0, #1
        bl      npu_mm_post
        FBP_MARK 1
        mov     x0, x24
        mov     x1, #1
        bl      fbp_norm2
        FBP_MARK 2
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        mov     x0, x24                 // gate/up(1) | SwiGLU(0)
        mov     x1, #1
        bl      npu_mm_submit
        FBP_MARK 0
        mov     x0, #0
        bl      npu_mm_post
        FBP_MARK 1
        mov     x0, x24
        mov     x1, #0
        bl      fbp_silu
        FBP_MARK 2
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        mov     x0, x24                 // down(0) | SwiGLU(1)
        mov     x1, #0
        bl      npu_mm_submit
        FBP_MARK 0
        mov     x0, #1
        bl      npu_mm_post
        FBP_MARK 1
        mov     x0, x24
        mov     x1, #1
        bl      fbp_silu
        FBP_MARK 2
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        mov     x0, x24                 // down(1) | norm of the next layer(0)
        mov     x1, #1
        bl      npu_mm_submit
        FBP_MARK 0
        mov     x0, #0
        bl      npu_mm_post
        FBP_MARK 1
        add     x24, x24, #1
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x24, x0
        b.hs    2f
        mov     x0, x24
        mov     x1, #0
        bl      fbp_norm1
        FBP_MARK 2
2:      bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x24, x0
        b.lo    .Lfbp_layer
.Lfbp_tail:
        mov     x0, #1                  // the last down's residual of the last
        bl      npu_mm_post             // token, in half 1 (only its hidden
        mov     x0, #1                  // state is needed)
        bl      npu_use
        ADR_L   x9, fbp_n
        ldr     x0, [x9, #8]
        sub     x0, x0, #1
        sub     x5, x20, #1
        mul     x5, x5, x21
        ldr     x3, [x19, #CTX_BUF_BX]
        add     x3, x3, x5, lsl #2
        mov     x1, #0
        lsr     x2, x21, #2
        mov     x4, #1
        bl      npu_gather
        ADR_L   x9, fb_t0
        str     xzr, [x9]
        ADR_L   x9, tp_ab_b
        str     x20, [x9]
        b       .Lfb_logits

// The pipelined pass with its attention on the NPU too (npa_act): per
// layer, job | CPU step:
//   Q/K/V(0) | norm(1)          Q/K/V(1) | heads(0)
//   QK^T(0) | heads(1)          QK^T(1) | softmax(0)
//   P V(0) | softmax(1)         P V(1) | O input(0)
//   O(0) | O input(1)           O(1) | norm 2(0)
//   gate/up(0) | norm 2(1)      gate/up(1) | SwiGLU(0)
//   down(0) | SwiGLU(1)         down(1) | norm of the next layer(0)
// heads: QK-norm, RoPE, the K and V caches and the NPU's layouts of the half
// (fbp_heads); softmax: the scores into P (npa_smax); O input: O^T into the
// input of O (npa_out). As in .Lfbp_layer each CPU step reads the outputs of
// the job before it of its half and writes the input of its half's next job.
        .macro FBQ_STAGE submit, jh, cpu, ch
        mov     x0, x24
        mov     x1, #\jh
        bl      \submit
        FBP_MARK 0
        mov     x0, #\ch
        bl      npu_mm_post
        FBP_MARK 1
        mov     x0, x24
        mov     x1, #\ch
        bl      \cpu
        FBP_MARK 2
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        .endm
.Lfbq_layer:
        mov     x0, x20
        bl      rest_look
        mov     x0, x24                 // Q/K/V(0) | norm(1)
        mov     x1, #0
        bl      npu_mm_submit
        FBP_MARK 0
        cbz     x24, 1f
        mov     x0, #1
        bl      npu_mm_post
        FBP_MARK 1
1:      mov     x0, x24
        mov     x1, #1
        bl      fbp_norm1
        FBP_MARK 2
        bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        FBQ_STAGE npu_mm_submit, 1, fbp_heads, 0
        FBQ_STAGE npa_qk_submit, 0, fbp_heads, 1
        FBQ_STAGE npa_qk_submit, 1, npa_smax, 0
        FBQ_STAGE npa_pv_submit, 0, npa_smax, 1
        FBQ_STAGE npa_pv_submit, 1, npa_out, 0
        FBQ_STAGE npu_mm_submit, 0, npa_out, 1
        FBQ_STAGE npu_mm_submit, 1, fbp_norm2, 0
        FBQ_STAGE npu_mm_submit, 0, fbp_norm2, 1
        FBQ_STAGE npu_mm_submit, 1, fbp_silu, 0
        FBQ_STAGE npu_mm_submit, 0, fbp_silu, 1
        mov     x0, x24                 // down(1) | norm of the next layer(0)
        mov     x1, #1
        bl      npu_mm_submit
        FBP_MARK 0
        mov     x0, #0
        bl      npu_mm_post
        FBP_MARK 1
        add     x24, x24, #1
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x24, x0
        b.hs    2f
        mov     x0, x24
        mov     x1, #0
        bl      fbp_norm1
        FBP_MARK 2
2:      bl      npu_mm_wait
        cbnz    x0, .Lfb_npu_err
        FBP_MARK 3
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x24, x0
        b.lo    .Lfbq_layer
        b       .Lfbp_tail

// void fbp_half(uint64 h x0): fb_t0 and tp_ab_b of half h of a pipelined
// pass (fbp_n). Leaf.
fbp_half:
        ADR_L   x9, fbp_n
        ldr     x10, [x9, x0, lsl #3]   // tokens
        add     x9, x9, #16
        ldr     x11, [x9, x0, lsl #3]   // first token
        ADR_L   x9, tp_ab_b
        str     x10, [x9]
        ADR_L   x9, fb_t0
        str     x11, [x9]
        ret

// uint64 fbp_layer(uint64 l x0) -> the weights of layer l (its in_norm, then
// q_norm, k_norm, post_norm, the projections). Leaf; clobbers x10-x12 only.
fbp_layer:
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_LAYER_STRIDE]
        ldr     x12, [x10, #CTX_LAYERS_PTR]
        madd    x0, x0, x11, x12
        ret

// void fbp_norm1(uint64 l x0, uint64 h x1): the input RMSNorm of layer l for
// half h, after the residual of down of layer l - 1 (l > 0): the input of
// Q/K/V in slot h. fbp_norm2: the post-attention RMSNorm after the residual
// of O: the input of gate/up. fbp_norm(l x0, h x1, m x2, weights x3, res x4).
fbp_norm1:
        stp     x29, x30, [sp, #-16]!
        mov     x9, x0
        bl      fbp_layer
        mov     x3, x0
        mov     x0, x9
        cmp     x0, #0
        cset    x4, ne
        mov     x2, #0
        bl      fbp_norm
        ldp     x29, x30, [sp], #16
        ret
fbp_norm2:
        stp     x29, x30, [sp, #-16]!
        mov     x9, x0
        bl      fbp_layer
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_DIM]
        ldr     x12, [x10, #CTX_HEAD_DIM]
        add     x11, x11, x12, lsl #1
        add     x3, x0, x11, lsl #2     // post_norm
        mov     x0, x9
        mov     x4, #1
        mov     x2, #2
        bl      fbp_norm
        ldp     x29, x30, [sp], #16
        ret
fbp_norm:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADR_L   x9, fb_norm
        str     x3, [x9]
        ADR_L   x9, fb_res
        str     x4, [x9]
        mov     x0, x20
        bl      fbp_half
        mov     x0, x21
        ADR_L   x9, tp_ab_b
        ldr     x1, [x9]
        mov     x2, x19
        mov     x3, x20
        bl      npu_mm_in
        mov     x0, x20                 // npu_up: the outputs of down or O
        bl      npu_use
        ADR_L   x0, npu_norm_item
        ADR_L   x9, tp_ab_b
        ldr     x1, [x9]
        add     x1, x1, #3
        lsr     x1, x1, #2
        bl      tp_for
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void fbp_heads(uint64 l x0, uint64 h x1): the Q/K/V heads of layer l for
// half h: QK-norm, RoPE, the K and V cache, and with the K and V in the
// NPU's layouts (npa_wr) those there (npa_half, npa_use, npa_head)
fbp_heads:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADR_L   x21, g_ctx
        bl      fbp_layer
        ldr     x1, [x21, #CTX_DIM]
        add     x0, x0, x1, lsl #2      // q_norm
        ADR_L   x9, fb_qnorm
        str     x0, [x9]
        ldr     x1, [x21, #CTX_HEAD_DIM]
        add     x0, x0, x1, lsl #2      // k_norm
        ADR_L   x9, fb_knorm
        str     x0, [x9]
        ADR_L   x9, g_kv_off
        ldr     x0, [x9, x19, lsl #3]
        ADR_L   x9, tp_kv_base
        str     x0, [x9]
        mov     x0, x20
        bl      fbp_half
        mov     x0, x20                 // npu_up: the outputs of Q/K/V
        bl      npu_use
        ADR_L   x9, npa_wr
        ldr     x9, [x9]
        cbz     x9, 1f
        mov     x0, x20
        bl      npa_half
        mov     x0, x19
        mov     x1, x20
        bl      npa_use
1:      ADR_L   x0, qkv_item
        ldr     x1, [x21, #CTX_N_KV_HEADS]
        ldr     x2, [x21, #CTX_N_HEADS]
        add     x1, x2, x1, lsl #1
        bl      tp_for
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void fbp_attn(uint64 l x0, uint64 h x1): the Q/K/V heads of layer l for
// half h (fbp_heads), their attention, and the input of O in slot h
fbp_attn:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADR_L   x21, g_ctx
        bl      fbp_heads
        ADR_L   x9, tp_att_shift        // head pairs x groups of tokens
        ldr     x3, [x9]
        mov     x4, #1
        lsl     x4, x4, x3
        sub     x4, x4, #1
        ADR_L   x9, tp_ab_b
        ldr     x2, [x9]
        add     x2, x2, x4
        lsr     x2, x2, x3
        ldr     x1, [x21, #CTX_N_HEADS]
        lsr     x1, x1, #1
        mul     x1, x1, x2
        ADR_L   x0, attn_pair_item
        bl      tp_for
        mov     x0, #1                  // the input of O: buf_batt from token
        ADR_L   x9, tp_ab_b             // fb_t0
        ldr     x1, [x9]
        mov     x2, x19
        mov     x3, x20
        bl      npu_mm_in
        ADR_L   x9, fb_t0
        ldr     x0, [x9]
        ldr     x1, [x21, #CTX_Q_DIM]
        lsl     x1, x1, #2
        ldr     x2, [x21, #CTX_BUF_BATT]
        madd    x0, x0, x1, x2
        ADR_L   x9, tp_ab_b
        ldr     x2, [x9]
        bl      npu_pack_rows
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void fbp_silu(uint64 l x0, uint64 h x1): SwiGLU of half h from the outputs
// of gate/up: the input of down of layer l in slot h
fbp_silu:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        mov     x0, x20
        bl      fbp_half
        mov     x0, #3
        ADR_L   x9, tp_ab_b
        ldr     x1, [x9]
        mov     x2, x19
        mov     x3, x20
        bl      npu_mm_in
        mov     x0, x20                 // npu_up: the outputs of gate/up
        bl      npu_use
        ADR_L   x0, npu_silu_item
        ADR_L   x9, tp_ab_b
        ldr     x1, [x9]
        add     x1, x1, #3
        lsr     x1, x1, #2
        lsl     x1, x1, #2
        bl      tp_for
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gqa_attn_head(uint64 h x0) — one query head over cache[l, kv_h, 0..pos]
// Inputs come from tp_kv_base, tp_pos, tp_scale, tp_gqa (set per token/layer).
gqa_attn_head:
        sub     sp, sp, #1040           // [96]: bytes of a cache row, [104]:
        stp     x29, x30, [sp, #-96]!   // g_kv16, [112]: an f16 row as f32
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x20, x0                 // h
        ldr     x21, [x19, #CTX_HEAD_DIM]
        lsl     x22, x21, #2            // head_bytes
        ADR_L   x9, g_kv16
        ldr     x9, [x9]
        str     x9, [sp, #104]
        lsr     x7, x22, x9
        str     x7, [sp, #96]           // cache row bytes (f32, f16)
        ADR_L   x9, tp_gqa
        ldr     w1, [x9]
        udiv    x2, x20, x1             // kv_h
        ldr     x3, [x19, #CTX_MAX_SEQ]
        mul     x4, x3, x7
        ADR_L   x9, tp_kv_base
        ldr     x5, [x9]
        madd    x23, x2, x4, x5         // byte offset of this kv head's rows
        ldr     x24, [x19, #CTX_BUF_Q]
        madd    x24, x20, x22, x24      // q_head
        lsl     x6, x3, #2
        ldr     x25, [x19, #CTX_BUF_ATT_SCR]
        madd    x25, x20, x6, x25       // private scores
        ADR_L   x9, tp_pos
        ldr     x26, [x9]
        ldr     x27, [x19, #CTX_BUF_K_CACHE]
        add     x27, x27, x23
        mov     x28, #0
1:      cmp     x28, x26                // scores[t] = q . k_t * scale
        b.hi    2f
        mov     x1, x27
        ldr     x9, [sp, #104]
        cbz     x9, 11f
        mov     x0, x27                 // f16 cache: the row as f32 first
        ldr     x1, [sp, #96]
        add     x2, sp, #112
        bl      kv_f16_f32
        add     x1, sp, #112
11:     mov     x0, x24
        mov     x2, x21
        bl      dot_f32
        ADR_L   x9, tp_scale
        ldr     s1, [x9]
        fmul    s0, s0, s1
        str     s0, [x25, x28, lsl #2]
        ldr     x9, [sp, #96]
        add     x27, x27, x9
        add     x28, x28, #1
        b       1b
2:      mov     x0, x25
        add     x1, x26, #1
        bl      softmax
        ldr     x24, [x19, #CTX_BUF_ATT_OUT]
        madd    x24, x20, x22, x24      // att_head
        movi    v0.4s, #0
        mov     x9, #0
3:      str     q0, [x24, x9]
        add     x9, x9, #16
        cmp     x9, x22
        b.lo    3b
        ldr     x27, [x19, #CTX_BUF_V_CACHE]
        add     x27, x27, x23
        mov     x28, #0
4:      cmp     x28, x26                // att_head += p_t * v_t
        b.hi    5f
        mov     x1, x27
        ldr     x9, [sp, #104]
        cbz     x9, 41f
        mov     x0, x27
        ldr     x1, [sp, #96]
        add     x2, sp, #112
        bl      kv_f16_f32
        add     x1, sp, #112
41:     ldr     s0, [x25, x28, lsl #2]
        mov     x0, x24
        mov     x2, x21
        bl      saxpy_f32
        ldr     x9, [sp, #96]
        add     x27, x27, x9
        add     x28, x28, #1
        b       4b
5:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        add     sp, sp, #1040
        ret

// ap_decode_prep(pair x0) — decode with ap_prep = 1: the per-head steps the
// single-token path ran on one thread before the attention. QK-norm and RoPE
// of query heads h = 2 pair and h + 1; the first pair of a kv head also
// QK-norm and RoPE of its k head and the K and V rows at tp_pos into the
// caches, then kv_ready of the head = ap_stamp (a release store); the other
// pairs of the kv head (more than two query heads per kv head) wait for it
// (acquire loads). Items are claimed in order and only wait for a lower one.
// The same calls on the same values as before, so the bits stay the same.
ap_decode_prep:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        lsl     x20, x0, #1             // h
        ldr     x22, [x19, #CTX_HEAD_DIM]
        lsl     x23, x22, #2            // bytes of a head
        ldr     x21, [x19, #CTX_BUF_Q]
        madd    x21, x20, x23, x21      // q of head h
        mov     x24, #2
1:      mov     x0, x21
        mov     x1, x21
        ADR_L   x2, ap_qnorm
        ldr     x2, [x2]
        mov     x3, x22
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        mov     x0, x21
        ldr     x1, [x19, #CTX_BUF_COS]
        ldr     x2, [x19, #CTX_BUF_SIN]
        mov     x3, #1
        mov     x4, x22
        bl      rope_apply
        add     x21, x21, x23
        subs    x24, x24, #1
        b.ne    1b
        ADR_L   x9, tp_gqa
        ldr     w9, [x9]
        udiv    x21, x20, x9            // kv head
        msub    x10, x21, x9, x20       // h mod gqa
        ADR_L   x24, kv_ready
        add     x24, x24, x21, lsl #2   // its flag
        cbnz    x10, 5f
        ldr     x20, [x19, #CTX_BUF_K]
        madd    x20, x21, x23, x20      // k of the kv head
        mov     x0, x20
        mov     x1, x20
        ADR_L   x2, ap_knorm
        ldr     x2, [x2]
        mov     x3, x22
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        mov     x0, x20
        ldr     x1, [x19, #CTX_BUF_COS]
        ldr     x2, [x19, #CTX_BUF_SIN]
        mov     x3, #1
        mov     x4, x22
        bl      rope_apply
        ldr     x0, [x19, #CTX_MAX_SEQ] // rows (kv head * max_seq + tp_pos)
        ADR_L   x9, tp_pos              // * row bytes past tp_kv_base
        ldr     x9, [x9]
        madd    x0, x21, x0, x9
        ADR_L   x9, g_kv16
        ldr     x9, [x9]
        lsr     x8, x23, x9             // bytes of a cache row
        ADR_L   x10, tp_kv_base
        ldr     x10, [x10]
        madd    x5, x0, x8, x10
        ldr     x6, [x19, #CTX_BUF_K_CACHE]
        add     x6, x6, x5
        ldr     x7, [x19, #CTX_BUF_V_CACHE]
        add     x7, x7, x5
        ldr     x11, [x19, #CTX_BUF_V]
        madd    x11, x21, x23, x11      // v of the kv head
        mov     x13, #0
        cbnz    x9, 3f
2:      add     x14, x20, x13
        ldp     q0, q1, [x14]
        add     x14, x11, x13
        ldp     q2, q3, [x14]
        add     x14, x6, x13
        stp     q0, q1, [x14]
        add     x14, x7, x13
        stp     q2, q3, [x14]
        add     x13, x13, #32
        cmp     x13, x23
        b.lo    2b
        b       4f
3:      add     x14, x20, x13           // f16 cache: FCVTN, round to nearest even
        ldp     q0, q1, [x14]
        add     x14, x11, x13
        ldp     q2, q3, [x14]
        fcvtn   v0.4h, v0.4s
        fcvtn2  v0.8h, v1.4s
        fcvtn   v2.4h, v2.4s
        fcvtn2  v2.8h, v3.4s
        add     x14, x6, x13, lsr #1
        str     q0, [x14]
        add     x14, x7, x13, lsr #1
        str     q2, [x14]
        add     x13, x13, #32
        cmp     x13, x23
        b.lo    3b
4:      ADR_L   x9, ap_stamp
        ldr     w9, [x9]
        stlr    w9, [x24]               // after the rows
        b       6f
5:      ADR_L   x9, ap_stamp
        ldr     w9, [x9]
7:      ldar    w10, [x24]
        cmp     w10, w9
        b.eq    6f
        yield
        b       7b
6:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void attn_pair_dec(uint64 pair x0, uint64 variant x1) — decode attention
// of query heads h = 2 * pair and h + 1 for the token at tp_pos by the code
// of attn_pair_item below, a group of one token: q from buf_q, scores in
// buf_att_scr, outputs in buf_att_out as gqa_attn_head writes them (not
// quantized: the output projection does that). Bit-identical to
// gqa_attn_head; it reads every K and V row once for both heads and keeps the
// sums over V in registers over the positions of a chunk, instead of a
// dot_f32 and a saxpy_f32 call per position and head. A chunk of V rows is
// walked head_dim / 32 times, 32 outputs at a time, and each walk prefetches
// into L2 its lines of the row ATT_DEC_VPF rows ahead. A thread on an A55
// walks chunks of ATT_DEC_CHUNK positions (results/decode-attention.txt). One
// on an A76 walks chunks of ATT_DEC_CHUNK_BIG, so that a walk fetches the next
// chunk, and prefetches the K rows ATT_DEC_KPF bytes ahead as well; without
// the prefetch one pass over the rows was no faster there than two
// (results/decode-depth.txt). Heads of 256 values (Qwen3.5/3.6) take the
// kernels of ap_kern256 and chunks of half the positions (the same bytes).
attn_pair_dec:
        ADR_L   x9, ap_prep
        ldr     x9, [x9]
        cbz     x9, .Lapd_frame
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        bl      ap_decode_prep
        ldp     x0, x1, [sp, #16]
        ldp     x29, x30, [sp], #32
.Lapd_frame:
        sub     sp, sp, #(AP_SCR >> 12), lsl #12
        stp     x29, x30, [sp, #-AP_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        bl      ap_ktab
        mov     x9, #ATT_DEC_CHUNK
        mov     x10, #ATT_DEC_CHUNK_BIG
        cmp     x1, #0                  // variant 0: A55
        csel    x9, x9, x10, eq
        lsr     x9, x9, x13             // heads of 256: half the rows, the same bytes
        str     x9, [sp, #AP_C]
        str     xzr, [sp, #AP_PFL]
        ldr     x9, [x12, #APK_SC]      // the K rows are prefetched on an A76,
        ldr     x10, [x12, #APK_SCPF]   // the V rows on every core
        csel    x9, x9, x10, eq
        str     x9, [sp, #AP_SCFN]
        ldr     x9, [x12, #APK_VLPF]
        str     x9, [sp, #AP_VLFN]
        lsl     x21, x0, #1             // h
        mov     x9, #1
        str     x9, [sp, #AP_DEC]
        str     xzr, [sp, #AP_GPU]      // the CPU's scores
        str     xzr, [sp, #AP_B0]       // one token, at tp_pos
        str     x9, [sp, #AP_B1]
        ADR_L   x9, tp_pos
        ldr     x8, [x9]
        ADR_L   x9, qsa_st              // QSA: over the n rows listed for it,
        ldr     x9, [x9]                // as if at position n - 1
        cbz     x9, 1f
        sub     x8, x9, #1
1:      str     x8, [sp, #AP_POS0]
        add     x8, x8, #1
        str     x8, [sp, #AP_NMAX]
        str     xzr, [sp, #AP_QSTR]
        str     xzr, [sp, #AP_OSTR]
        str     xzr, [sp, #AP_SSTR]
        ldr     x2, [x19, #CTX_BUF_Q]
        madd    x2, x21, x14, x2
        str     x2, [sp, #AP_QBASE]
        ldr     x2, [x19, #CTX_BUF_ATT_OUT]
        madd    x2, x21, x14, x2
        str     x2, [sp, #AP_OBASE]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        lsl     x4, x3, #2
        str     x4, [sp, #AP_RSTR]
        ldr     x6, [x19, #CTX_BUF_ATT_SCR]
        madd    x6, x21, x4, x6         // rows of heads h, h + 1 as gqa_attn_head
        str     x6, [sp, #AP_SBASE]
        b       .Lap_kv

// void attn_pair_item(uint64 item x0, uint64 variant x1) — one chunk of the
// batched prefill attention: query heads h and h + 1 (h = 2 * pair) of a group
// of consecutive tokens b0 .. b1 - 1 of the pass, 2^tp_att_shift of them (the
// whole pass, or 8 tokens when A76 and A55 cores work together). Both
// heads read kv head h / gqa (gqa is even); head_dim is 128 or 256 (the
// kernels of ap_kern128 or ap_kern256, see ap_ktab). Groups of the
// last tokens (the most positions) go first. The positions are walked in
// chunks of ATT_CHUNK rows (ATT_CHUNK_LITTLE on an A55): the scores, and then
// the outputs, of every token of the group are computed on one chunk of K or
// V rows while it is in L1, so a K/V row comes from L2 or DRAM once per group
// instead of once per token (results/attn-groups.txt); with heads of 256 a
// chunk has half the rows, the same bytes. On an A55 the next
// chunk of rows is prefetched into L2 meanwhile (on the A76 that lost 1-2%).
// Scores of two tokens at a time use a 2 head x 2 token x 4 position tile
// (ap_scores4: one q or K load per two multiply-adds), the remaining
// positions a 2 head x 2 position tile (ap_scores; results/long-prompts.txt);
// values keep 2 heads x 32 outputs in registers over the positions
// of a chunk, starting from zero on the first chunk and from the stored sums
// on the next ones, so every output is accumulated over the positions in
// order. Every float operation matches gqa_attn_head (dot_f32, softmax,
// saxpy_f32) lane for lane: the output is bit-identical. The 2 head_dim
// outputs of each token are then quantized into its q8b slot (whole Q8_0
// blocks) for the output projection; not in v6, whose q35_prefill multiplies
// them by the output gate first (and reads q from the rows of buf_dnb,
// ap_qsrc). In QSA's groups with masks (qsa_pf_grp, the groups past the budget
// that attn_kv_pass does not take: qsa_st)
// every token sees all rows of the union, and the rows that are not its own
// get -inf before the softmax (qsa_mask_rows) and weigh 0. A pair's scores
// are then computed only on the blocks of four rows of a chunk where one of
// the two owns a row (on the others both scores turn to -inf anyway), and a
// token's sums only over the blocks where it owns one (the others would add
// exact zeros; its outputs start at zero before the first chunk): the same
// scores and sums as over the whole union. The union's rows stay in the
// cache: every chunk of them is staged on the stack by their positions
// (ap_cvt, AP_QRL), widened from an f16 cache or copied from an f32 one.
// With the pass's scores on the GPU (gx_agmode, gpux.s) the items go head
// group by head group (of 4 heads, 2 pairs), each group's last tokens first,
// and each item waits for its group's job (gx_await_group). If the scores came
// they replace the scores phase: each token's rows of the GPU's buffer go into
// its score rows before its softmax (ap_gsc); they are the bits of
// ap_scores4 / ap_scores (aqk, KERNELS.md section 16). With --gpu-check
// (gx_agmode 2) the item computes its own and compares them (ap_gsc).
        .equ AP_B0,     96              // first token of the group
        .equ AP_B1,     104             // past its last token
        .equ AP_POS0,   112
        .equ AP_C,      120             // positions per chunk
        .equ AP_NMAX,   128             // positions of the last token
        .equ AP_C0,     136             // chunk start, end
        .equ AP_C1,     144
        .equ AP_QSTR,   152             // bytes per token: buf_bqkv
        .equ AP_SSTR,   160             //   scores
        .equ AP_OSTR,   168             //   buf_batt
        .equ AP_RSTR,   176             // bytes per score row
        .equ AP_QBASE,  184             // q, scores and outputs of head h, token 0
        .equ AP_SBASE,  192
        .equ AP_OBASE,  200
        .equ AP_DEC,    208             // 1: decode (attn_pair_dec, attn_tri_dec), no quantization
        .equ AP_PFL,    216             // 1: prefetch the next chunk (A55, prefill)
        .equ AP_SCFN,   224             // ap_scores(_pf), LFM2 ap3_scores4(_pf)
        .equ AP_VLFN,   232             // ap_values(_pf), LFM2 ap3_values(_pf)
        .equ AP_KV16,   240             // f16 cache: 1 chunks widened by ap_cvt
                                        // (prefill), 2 rows read by the kernels
        .equ AP_KSRC,   248             // K / V rows of the kv head in the cache
        .equ AP_VSRC,   256
        .equ AP_RSH,    264             // log2 of the bytes of a cache row
        .equ AP_KTAB,   272             // the kernels of the head size (ap_ktab)
        .equ AP_QBITS,  280             // QSA's groups: rows of the chunk still to do
        .equ AP_QR,     288             //   the run being done: first row, end
        .equ AP_QRL,    304             // QSA's groups: the union's positions (qsa_rl), else 0
        .equ AP_HG,     320             // the scores on the GPU (gx_agmode): the head group,
        .equ AP_GPU,    328             // 1: its scores came (gx_await_group)
        .equ AP_SZ,     336
        .equ APK_SC,    0               // in ap_kern128 / ap_kern256: ap_scores
        .equ APK_SCPF,  8               //   ap_scores_pf
        .equ APK_SCH,   16              //   ap_scores_h_pf
        .equ APK_SC4,   24              //   ap_scores4
        .equ APK_VL,    32              //   ap_values
        .equ APK_VLPF,  40              //   ap_values_pf
        .equ APK_VLH,   48              //   ap_values_h_pf
        .equ AP_SCR,    16384           // above the frame: f32 copy of a chunk of f16
                                        // rows (prefill; decode widens in registers)
        .if     ATT_CHUNK * 512 > AP_SCR || ATT_CHUNK_LITTLE * 512 > AP_SCR
        .error  "a chunk of f32 K/V rows must fit in AP_SCR"
        .endif
attn_pair_item:
        sub     sp, sp, #(AP_SCR >> 12), lsl #12
        stp     x29, x30, [sp, #-AP_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        bl      ap_ktab
        mov     x9, #ATT_CHUNK
        mov     x10, #ATT_CHUNK_LITTLE
        cmp     x1, #0                  // variant 0: A55
        csel    x9, x10, x9, eq
        lsr     x9, x9, x13             // heads of 256: half the rows, the same bytes
        str     x9, [sp, #AP_C]
        cset    x9, eq
        str     x9, [sp, #AP_PFL]
        ldr     x9, [x12, #APK_SC]
        str     x9, [sp, #AP_SCFN]
        ldr     x9, [x12, #APK_VL]
        str     x9, [sp, #AP_VLFN]
        ldr     x2, [x19, #CTX_N_HEADS]
        lsr     x2, x2, #1              // head pairs
        str     xzr, [sp, #AP_GPU]
        ADR_L   x9, gx_agmode           // the pass's scores on the GPU: by
        ldr     x9, [x9]                // head group
        cbnz    x9, .Lap_ghg
        udiv    x3, x0, x2              // rank of the group, last tokens first
        msub    x4, x3, x2, x0          // pair
        b       .Lap_pair
.Lap_ghg:
        ADR_L   x9, tp_ab_b             // R groups of tokens: 2 R items a head
        ldr     x5, [x9]                // group, its rank and pair
        ADR_L   x9, tp_att_shift
        ldr     x9, [x9]
        mov     x10, #1
        lsl     x10, x10, x9
        add     x6, x5, x10
        sub     x6, x6, #1
        lsr     x6, x6, x9
        lsl     x6, x6, #1
        udiv    x7, x0, x6              // the head group
        msub    x8, x7, x6, x0
        lsr     x3, x8, #1              // rank
        and     x4, x8, #1
        add     x4, x4, x7, lsl #1      // pair
        str     x7, [sp, #AP_HG]
        mov     x9, #1                  // its job to wait for
        str     x9, [sp, #AP_GPU]
.Lap_pair:
        lsl     x21, x4, #1             // h
        ADR_L   x9, tp_ab_b
        ldr     x5, [x9]                // B
        ADR_L   x9, tp_att_shift
        ldr     x9, [x9]                // tokens per group 2^x9
        mov     x10, #1
        lsl     x10, x10, x9
        add     x6, x5, x10
        sub     x6, x6, #1
        lsr     x6, x6, x9              // groups
        sub     x6, x6, #1
        sub     x6, x6, x3              // group
        lsl     x6, x6, x9              // b0
        add     x7, x6, x10
        cmp     x7, x5
        csel    x7, x7, x5, ls          // b1 = min(b0 + 2^x9, B)
        ADR_L   x9, fb_t0               // tokens from fb_t0 (a half of the
        ldr     x9, [x9]                // pass when pipelined)
        add     x6, x6, x9
        add     x7, x7, x9
        str     x6, [sp, #AP_B0]
        str     x7, [sp, #AP_B1]
        ADR_L   x9, tp_pos
        ldr     x8, [x9]
        ADR_L   x9, qsa_st              // QSA (q35_prefill): every token of the
        ldr     x9, [x9]                // group over the n rows copied for it
        cbz     x9, 1f                  // (its mask keeps its own), token b0 as
        sub     x8, x9, x6              // if at position n - 1
        sub     x8, x8, #1
        str     x8, [sp, #AP_POS0]
        str     x9, [sp, #AP_NMAX]
        b       2f
1:      str     x8, [sp, #AP_POS0]
        add     x8, x8, x7
        str     x8, [sp, #AP_NMAX]
2:
        ldr     x0, [x19, #CTX_Q_DIM]
        ldr     x1, [x19, #CTX_KV_DIM]
        add     x1, x0, x1, lsl #1
        lsl     x1, x1, #2
        ldr     x2, [x19, #CTX_BUF_BQKV]
        ADR_L   x9, ap_qsrc             // v6 (q35_prefill): q of token t at
        ldp     x10, x11, [x9]          // ap_qsrc + t * ap_qrow, the rows of
        cmp     x10, #0                 // buf_dnb
        csel    x2, x2, x10, eq
        csel    x1, x1, x11, eq
        str     x1, [sp, #AP_QSTR]
        madd    x2, x21, x14, x2
        str     x2, [sp, #AP_QBASE]
        lsl     x1, x0, #2
        str     x1, [sp, #AP_OSTR]
        ldr     x2, [x19, #CTX_BUF_BATT]
        madd    x2, x21, x14, x2
        str     x2, [sp, #AP_OBASE]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        lsl     x4, x3, #2
        str     x4, [sp, #AP_RSTR]
        ldr     x5, [x19, #CTX_N_HEADS]
        mul     x5, x5, x4
        str     x5, [sp, #AP_SSTR]
        ldr     x6, [x19, #CTX_BUF_BSCR]
        madd    x6, x21, x4, x6
        str     x6, [sp, #AP_SBASE]
        str     xzr, [sp, #AP_DEC]
.Lap_kv:                                // x21 = h, x3 = max_seq
        ADR_L   x9, tp_gqa
        ldr     w6, [x9]
        udiv    x6, x21, x6             // kv head
        ADR_L   x15, qsa_st             // QSA (qsa_st[0] rows: decode's, or the
        ldr     x16, [x15]              // union of a prompt's group): read from
        str     xzr, [sp, #AP_QRL]      // the cache by their positions (qsa_rl),
        cbz     x16, 1f                 // a chunk at a time (ap_cvt)
        ADR_L   x9, qsa_rl
        ldr     x9, [x9]
        str     x9, [sp, #AP_QRL]
1:      mul     x6, x6, x3
        ADR_L   x9, g_kv16
        ldr     x10, [x9]
        str     x10, [sp, #AP_KV16]
        ldr     x12, [sp, #AP_KTAB]
        ldr     x11, [x19, #CTX_HEAD_DIM]   // log2 of the bytes of a cache row:
        clz     x11, x11                // 9 for heads of 128 (f16 8), 10 for 256
        mov     x9, #65
        sub     x11, x9, x11
        sub     x11, x11, x10
        str     x11, [sp, #AP_RSH]
        lsl     x6, x6, x11             // kv_h * max_seq * row bytes
        ADR_L   x9, tp_kv_base
        ldr     x7, [x9]
        add     x6, x6, x7
        ldr     x7, [x19, #CTX_BUF_K_CACHE]
        add     x26, x7, x6             // K rows of the kv head
        ldr     x7, [x19, #CTX_BUF_V_CACHE]
        add     x27, x7, x6             // V rows
        str     x26, [sp, #AP_KSRC]
        str     x27, [sp, #AP_VSRC]
        cbz     x10, 90f                // f16 cache, decode: kernels that
        ldr     x9, [sp, #AP_DEC]       // widen the rows in registers and
        cbz     x9, 89f                 // prefetch them on every core, no
        ldr     x9, [x12, #APK_SCH]     // copies
        str     x9, [sp, #AP_SCFN]
        ldr     x9, [x12, #APK_VLH]
        str     x9, [sp, #AP_VLFN]
        mov     x9, #2
        str     x9, [sp, #AP_KV16]
        b       90f
89:     ldr     x9, [x12, #APK_SC]      // prefill: the kernels read f32 copies
        str     x9, [sp, #AP_SCFN]      // of each chunk on the stack (ap_cvt)
        ldr     x9, [x12, #APK_VL]
        str     x9, [sp, #AP_VLFN]
90:     ldr     x9, [sp, #AP_QRL]       // QSA: every chunk staged (from an
        cbz     x9, 92f                 // f32 cache too) for the prompt's
        mov     x9, #1                  // kernels, at most AP_SCR bytes of
        str     x9, [sp, #AP_KV16]      // f32 rows (decode too)
        ldr     x12, [sp, #AP_KTAB]
        ldr     x9, [x12, #APK_SC]
        str     x9, [sp, #AP_SCFN]
        ldr     x9, [x12, #APK_VL]
        str     x9, [sp, #AP_VLFN]
        ldr     x9, [x19, #CTX_HEAD_DIM]
        lsl     x9, x9, #2
        mov     x10, #AP_SCR
        udiv    x9, x10, x9
        ldr     x10, [sp, #AP_C]
        cmp     x10, x9
        csel    x10, x10, x9, ls
        str     x10, [sp, #AP_C]
92:     ldr     x9, [sp, #AP_GPU]       // the GPU's scores of the head group:
        cbz     x9, 94f                 // wait for its job (1: they came, else
        ldr     x0, [sp, #AP_HG]        // 0: the CPU's)
        bl      gx_await_group
        str     x0, [sp, #AP_GPU]
        cbz     x0, 94f
        ADR_L   x9, gx_agmode           // mode 1: they replace the scores
        ldr     x9, [x9]                // phase (ap_gsc copies them before
        cmp     x9, #1                  // each softmax); 2: compared after it
        b.eq    4f
94:

        // scores: per chunk of positions, every token of the group
        str     xzr, [sp, #AP_C0]
1:      ldr     x0, [sp, #AP_C0]
        ldr     x1, [sp, #AP_NMAX]
        cmp     x0, x1
        b.hs    4f
        ldr     x2, [sp, #AP_C]
        add     x2, x0, x2
        cmp     x2, x1
        csel    x2, x2, x1, lo
        str     x2, [sp, #AP_C1]
        ldr     x9, [sp, #AP_PFL]       // on an A55: the next chunk of rows
        cbz     x9, 62f                 // into L2 meanwhile
        ldr     x9, [sp, #AP_C]
        add     x9, x2, x9
        cmp     x9, x1
        csel    x9, x9, x1, lo
        ldr     x12, [sp, #AP_KSRC]
        ldr     x13, [sp, #AP_RSH]
        lsl     x10, x2, x13
        add     x10, x12, x10
        lsl     x11, x9, x13
        add     x11, x12, x11
61:     cmp     x10, x11
        b.hs    62f
        prfm    pldl2keep, [x10]
        add     x10, x10, #64
        b       61b
62:     ldr     x9, [sp, #AP_KV16]      // f16 cache: the chunk's K rows as f32
        cmp     x9, #1
        b.ne    91f
        ldr     x0, [sp, #AP_KSRC]
        bl      ap_cvt
        mov     x26, x10
91:     ADR_L   x9, qsa_st              // QSA's groups: only the blocks a
        ldr     x9, [x9, #32]           // token of the pair owns a row of
        cbnz    x9, .Lap_qsc
        ldr     x22, [sp, #AP_B0]       // tokens in pairs: tiles of four
2:      ldr     x1, [sp, #AP_B1]        // positions by ap_scores4, the rest by
        cmp     x22, x1                 // ap_scores per token
        b.hs    3f
        bl      ap_token                // x1 = end of the chunk for token x22
        ldr     x0, [sp, #AP_C0]
        ldr     x9, [sp, #AP_QSTR]
        ldr     x10, [sp, #AP_QBASE]
        madd    x23, x22, x9, x10       // q of head h (h + 1 a head further)
        add     x10, x22, #1
        ldr     x11, [sp, #AP_B1]
        cmp     x10, x11
        b.hs    24f                     // last token of an odd group: alone
        mov     x3, x9
        ldr     x4, [sp, #AP_SSTR]
        ldr     x9, [sp, #AP_KTAB]
        ldr     x9, [x9, #APK_SC4]
        blr     x9                      // ap_scores4: x0 = first position left
        mov     x28, x0
        cmp     x0, x1
        b.hs    25f
        ldr     x9, [sp, #AP_SCFN]      // token x22 from there
        blr     x9
25:     add     x22, x22, #1            // token x22 + 1 from there
        bl      ap_token
        ldr     x9, [sp, #AP_QSTR]
        add     x23, x23, x9
        mov     x0, x28
24:     cmp     x0, x1
        b.hs    21f
        ldr     x9, [sp, #AP_SCFN]
        blr     x9
21:     add     x22, x22, #1
        b       2b
3:
.Lap_sc_next:
        ldr     x0, [sp, #AP_C1]
        str     x0, [sp, #AP_C0]
        b       1b

4:      ldr     x22, [sp, #AP_B0]       // softmax of both rows of every token
5:      ldr     x1, [sp, #AP_B1]
        cmp     x22, x1
        b.hs    6f
        ldr     x9, [sp, #AP_GPU]       // the GPU's scores: into the rows, or
        cbz     x9, 51f                 // compared with them
        bl      ap_gsc
51:     ldr     x9, [sp, #AP_SSTR]      // QSA's masks: the union's rows that
        ldr     x10, [sp, #AP_SBASE]    // are not the token's own to -inf
        madd    x0, x22, x9, x10
        ldr     x9, [sp, #AP_RSTR]
        add     x1, x0, x9
        ldr     x2, [sp, #AP_NMAX]
        mov     x3, x22
        bl      qsa_mask_rows
        ldr     x9, [sp, #AP_SSTR]
        ldr     x10, [sp, #AP_SBASE]
        madd    x0, x22, x9, x10
        bl      ap_npos
        bl      softmax
        ldr     x9, [sp, #AP_SSTR]
        ldr     x10, [sp, #AP_SBASE]
        madd    x0, x22, x9, x10
        ldr     x9, [sp, #AP_RSTR]
        add     x0, x0, x9
        bl      ap_npos
        bl      softmax
        add     x22, x22, #1
        b       5b

6:      ADR_L   x9, qsa_st              // QSA's groups: the outputs from zero,
        ldr     x9, [x9, #32]           // each block of rows a token owns adds
        cbz     x9, 75f                 // on (.Lap_qvl)
        ldr     x22, [sp, #AP_B0]
        ldr     x13, [x19, #CTX_HEAD_DIM]
        lsl     x13, x13, #3            // bytes of both heads' outputs
72:     ldr     x1, [sp, #AP_B1]
        cmp     x22, x1
        b.hs    75f
        ldr     x9, [sp, #AP_OSTR]
        ldr     x10, [sp, #AP_OBASE]
        madd    x10, x22, x9, x10
        mov     x11, x13
73:     stp     xzr, xzr, [x10], #16
        subs    x11, x11, #16
        b.ne    73b
        add     x22, x22, #1
        b       72b
75:     str     xzr, [sp, #AP_C0]       // outputs: per chunk, every token
7:      ldr     x0, [sp, #AP_C0]
        ldr     x1, [sp, #AP_NMAX]
        cmp     x0, x1
        b.hs    10f
        ldr     x2, [sp, #AP_C]
        add     x2, x0, x2
        cmp     x2, x1
        csel    x2, x2, x1, lo
        str     x2, [sp, #AP_C1]
        ldr     x9, [sp, #AP_PFL]       // on an A55: the next chunk of rows
        cbz     x9, 64f                 // into L2 meanwhile
        ldr     x9, [sp, #AP_C]
        add     x9, x2, x9
        cmp     x9, x1
        csel    x9, x9, x1, lo
        ldr     x12, [sp, #AP_VSRC]
        ldr     x13, [sp, #AP_RSH]
        lsl     x10, x2, x13
        add     x10, x12, x10
        lsl     x11, x9, x13
        add     x11, x12, x11
63:     cmp     x10, x11
        b.hs    64f
        prfm    pldl2keep, [x10]
        add     x10, x10, #64
        b       63b
64:     ldr     x9, [sp, #AP_KV16]      // f16 cache: the chunk's V rows as f32
        cmp     x9, #1
        b.ne    93f
        ldr     x0, [sp, #AP_VSRC]
        bl      ap_cvt
        mov     x27, x10
93:     ADR_L   x9, qsa_st
        ldr     x9, [x9, #32]
        cbnz    x9, .Lap_qvl
        ldr     x22, [sp, #AP_B0]
8:      ldr     x1, [sp, #AP_B1]
        cmp     x22, x1
        b.hs    9f
        bl      ap_token
        ldr     x0, [sp, #AP_C0]
        cmp     x0, x1
        b.hs    81f
        ldr     x9, [sp, #AP_OSTR]
        ldr     x10, [sp, #AP_OBASE]
        madd    x28, x22, x9, x10       // outputs of head h (h + 1 at +512)
        cmp     x0, #0
        cset    x2, eq                  // first chunk: sums start at zero
        ldr     x9, [sp, #AP_VLFN]
        blr     x9
81:     add     x22, x22, #1
        b       8b
9:
.Lap_vl_next:
        ldr     x0, [sp, #AP_C1]
        str     x0, [sp, #AP_C0]
        b       7b

10:     ldr     x9, [sp, #AP_DEC]       // decode: the outputs stay as they are
        cbnz    x9, 12f
        ADR_L   x9, fb_npu              // so they do for the NPU, and in v6
        ldr     x9, [x9]                // (q35_prefill gates them first)
        ldr     x10, [x19, #CTX_IS_HYB]
        orr     x9, x9, x10
        cbnz    x9, 12f
        ldr     x22, [sp, #AP_B0]       // heads h, h + 1 of every token into its
11:     ldr     x1, [sp, #AP_B1]        // q8b slot at element h * head_dim
        cmp     x22, x1
        b.hs    12f
        ldr     x9, [sp, #AP_OSTR]
        ldr     x10, [sp, #AP_OBASE]
        madd    x0, x22, x9, x10
        ldr     x3, [x19, #CTX_HEAD_DIM]
        lsl     x1, x3, #1
        mov     x2, x22
        mul     x3, x21, x3
        bl      quantize_x_slot
        add     x22, x22, #1
        b       11b
12:     ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #AP_SZ
        add     sp, sp, #(AP_SCR >> 12), lsl #12
        ret

.Lap_qsc:                               // QSA's groups, the scores of a chunk:
        ldr     x22, [sp, #AP_B0]       // per pair of tokens (or the last one of
70:     ldr     x1, [sp, #AP_B1]        // an odd group) the runs of blocks with
        cmp     x22, x1                 // a row of one of them
        b.hs    .Lap_sc_next
        mov     x0, x22
        bl      ap_qsa_bits
        mov     x28, x0
        add     x0, x22, #1
        ldr     x1, [sp, #AP_B1]
        cmp     x0, x1
        b.hs    71f
        bl      ap_qsa_bits
        orr     x28, x28, x0
71:     bl      ap_qsa_blocks
        str     x28, [sp, #AP_QBITS]
76:     bl      ap_qsa_run
        cmp     x0, x1
        b.hs    79f
        stp     x0, x1, [sp, #AP_QR]
        bl      ap_token                // token x22's score rows
        ldp     x0, x1, [sp, #AP_QR]
        ldr     x9, [sp, #AP_QSTR]
        ldr     x10, [sp, #AP_QBASE]
        madd    x23, x22, x9, x10       // its q of head h
        add     x10, x22, #1
        ldr     x11, [sp, #AP_B1]
        cmp     x10, x11
        b.hs    78f
        mov     x3, x9
        ldr     x4, [sp, #AP_SSTR]
        ldr     x9, [sp, #AP_KTAB]
        ldr     x9, [x9, #APK_SC4]
        blr     x9                      // ap_scores4: x0 = first position left
        mov     x28, x0
        cmp     x0, x1
        b.hs    77f
        ldr     x9, [sp, #AP_SCFN]      // token x22 from there
        blr     x9
77:     add     x22, x22, #1            // token x22 + 1 from there
        bl      ap_token
        sub     x22, x22, #1
        ldr     x1, [sp, #(AP_QR + 8)]
        mov     x0, x28
        ldr     x9, [sp, #AP_QSTR]
        add     x23, x23, x9
        cmp     x0, x1
        b.hs    76b
        ldr     x9, [sp, #AP_SCFN]
        blr     x9
        b       76b
78:     ldr     x9, [sp, #AP_SCFN]      // the last token of an odd group
        blr     x9
        b       76b
79:     add     x22, x22, #2
        b       70b

.Lap_qvl:                               // QSA's groups, the sums of a chunk: per
        ldr     x22, [sp, #AP_B0]       // token the runs of blocks with a row
70:     ldr     x1, [sp, #AP_B1]        // of its own, on from its stored sums
        cmp     x22, x1
        b.hs    .Lap_vl_next
        mov     x0, x22
        bl      ap_qsa_bits
        mov     x28, x0
        bl      ap_qsa_blocks
        str     x28, [sp, #AP_QBITS]
        bl      ap_token                // its weights x24 / x25
        ldr     x9, [sp, #AP_OSTR]
        ldr     x10, [sp, #AP_OBASE]
        madd    x28, x22, x9, x10       // its outputs of head h (h + 1 after)
71:     bl      ap_qsa_run
        cmp     x0, x1
        b.hs    72f
        mov     x2, #0
        ldr     x9, [sp, #AP_VLFN]
        blr     x9
        b       71b
72:     add     x22, x22, #1
        b       70b

// ap_gsc: token x22 of attn_pair_item in a pass whose scores the GPU
// computed (AP_GPU; same sp): its rows of heads h (x21) and h + 1 in the
// GPU's buffer (gx_asc: [token][head][gx_aS] floats), n = its positions of
// them (ap_npos), out of the CPUs' caches first (DC CIVAC: no CPU writes that
// buffer, so this only drops stale lines); gx_agmode 1: copied into its score
// rows, where its softmax then runs; 2 (--gpu-check): compared with them word
// for word (the CPU's own, made by the scores phase), the counts into gx_achk
// (compared, differing; the first item to find one records it: the token's
// position, the head, the key's position, the GPU's and the CPU's words).
// Leaf, reads the frame (same sp), clobbers x0-x17.
ap_gsc:
        ldr     x9, [sp, #AP_POS0]
        add     x16, x9, x22            // the token's position
        add     x1, x16, #1             // n
        ldr     x9, [sp, #AP_NMAX]
        cmp     x1, x9
        csel    x1, x1, x9, ls
        ldr     x9, [x19, #CTX_N_HEADS]
        madd    x9, x22, x9, x21        // (token, h)
        ADR_L   x10, gx_aS
        ldr     x10, [x10]
        mul     x9, x9, x10
        ADR_L   x11, gx_asc
        ldr     x11, [x11]
        add     x2, x11, x9, lsl #2     // the GPU's row of h
        ldr     x9, [sp, #AP_SSTR]
        ldr     x11, [sp, #AP_SBASE]
        madd    x4, x22, x9, x11        // the CPU's row of h
        ldr     x9, [sp, #AP_RSTR]
        mov     x17, #0                 // the head: h, then h + 1
        mrs     x12, ctr_el0            // the line size
        ubfx    x12, x12, #16, #4
        mov     x13, #4
        lsl     x12, x13, x12
1:      add     x5, x2, x1, lsl #2      // DC CIVAC the GPU's row
        sub     x13, x12, #1
        bic     x6, x2, x13
        dsb     sy
2:      cmp     x6, x5
        b.hs    3f
        dc      civac, x6
        add     x6, x6, x12
        b       2b
3:      dsb     sy
        ADR_L   x13, gx_agmode
        ldr     x13, [x13]
        cmp     x13, #1
        b.ne    .Lgs_cmp
        mov     x6, #0                  // copy n floats
4:      add     x7, x6, #4
        cmp     x7, x1
        b.hi    5f
        lsl     x13, x6, #2
        ldr     q0, [x2, x13]
        str     q0, [x4, x13]
        mov     x6, x7
        b       4b
5:      cmp     x6, x1
        b.hs    .Lgs_next
        ldr     s0, [x2, x6, lsl #2]
        str     s0, [x4, x6, lsl #2]
        add     x6, x6, #1
        b       5b
.Lgs_cmp:
        mov     x6, #0                  // compare: differing, the first of them
        mov     x7, #0
        mov     x8, #-1
6:      cmp     x6, x1
        b.hs    8f
        ldr     w13, [x2, x6, lsl #2]
        ldr     w14, [x4, x6, lsl #2]
        cmp     w13, w14
        b.eq    7f
        add     x7, x7, #1
        cmn     x8, #1
        csel    x8, x6, x8, eq
7:      add     x6, x6, #1
        b       6b
8:      ADR_L   x13, gx_achk
        add     x14, x13, #8
        stadd   x1, [x14]               // compared
        cbz     x7, .Lgs_next
        ldaddal x7, x14, [x13]          // differing; the first to find one
        cbnz    x14, .Lgs_next          // records it
        add     x15, x21, x17
        stp     x16, x15, [x13, #16]    // the token's position, the head
        str     x8, [x13, #32]          // the key's position
        ldr     w14, [x2, x8, lsl #2]
        ldr     w15, [x4, x8, lsl #2]
        stp     x14, x15, [x13, #40]    // the GPU's word, the CPU's
.Lgs_next:
        add     x17, x17, #1
        cmp     x17, #2
        b.hs    9f
        ADR_L   x10, gx_aS              // head h + 1
        ldr     x10, [x10]
        add     x2, x2, x10, lsl #2
        add     x4, x4, x9
        b       1b
9:      ret

// ap_qsa_bits: x0 = the rows of the chunk [AP_C0] .. [AP_C1] - 1 that token
// x0 owns by its QSA mask (qsa_pf_grp), bit i for row AP_C0 + i; a chunk
// lies in one 64-bit word of a mask (ATT_CHUNK divides 64). Leaf, reads the
// frame of attn_pair_item (same sp), clobbers x9-x13.
        .if     (64 % ATT_CHUNK) || (64 % ATT_CHUNK_LITTLE)
        .error  "a chunk of the attention must lie in one word of QSA's masks"
        .endif
ap_qsa_bits:
        ADR_L   x9, qsa_st
        ldr     x10, [x9, #32]          // the masks
        ldp     x11, x12, [x9, #40]     // bytes of one, the group's first token
        sub     x0, x0, x12
        madd    x10, x0, x11, x10       // token x0's
        ldr     x11, [sp, #AP_C0]
        ldr     x12, [sp, #AP_C1]
        lsr     x13, x11, #6
        ldr     x0, [x10, x13, lsl #3]
        lsr     x0, x0, x11             // from row C0 (the shift is mod 64)
        sub     x12, x12, x11           // the chunk's rows
        cmp     x12, #64
        b.hs    1f
        mov     x9, #-1
        lsl     x9, x9, x12
        bic     x0, x0, x9
1:      ret

// ap_qsa_blocks: x28 = the rows of every block of four rows (from AP_C0, a
// multiple of four) that holds a bit of x28. Leaf, clobbers x9, x10.
ap_qsa_blocks:
        lsr     x9, x28, #1
        orr     x9, x9, x28
        orr     x9, x9, x28, lsr #2
        orr     x9, x9, x28, lsr #3
        and     x9, x9, #0x1111111111111111     // a bit per block
        lsl     x10, x9, #4
        sub     x28, x10, x9                    // 15 times it: the four rows
        ret

// ap_qsa_run: the first run of rows of AP_QBITS as positions x0 .. x1 - 1
// (bit i: row AP_C0 + i; at most to AP_C1), its bits cleared; x0 = x1 when
// none is left. Leaf, reads and writes the frame (same sp), clobbers x9-x12.
ap_qsa_run:
        ldr     x9, [sp, #AP_QBITS]
        ldr     x0, [sp, #AP_C0]
        cbz     x9, 2f
        rbit    x10, x9
        clz     x10, x10                // its first row
        lsr     x11, x9, x10
        mvn     x11, x11
        rbit    x11, x11
        clz     x11, x11                // its rows
        add     x11, x10, x11           // its end
        mov     x12, #0
        cmp     x11, #64
        b.hs    1f
        mov     x12, #-1
        lsl     x12, x12, x11
        and     x12, x9, x12            // the rows after it
1:      str     x12, [sp, #AP_QBITS]
        ldr     x12, [sp, #AP_C1]
        add     x1, x0, x11
        add     x0, x0, x10
        cmp     x1, x12
        csel    x1, x1, x12, lo
        ret
2:      mov     x1, x0
        ret

// ap_token: for token x22 of attn_pair_item (reads its frame, same sp):
// x1 = min(pos0 + x22 + 1, chunk end), x24 / x25 = the score rows of heads
// h / h + 1. Leaf, clobbers x9, x10.
// ap_npos: x1 = the positions of token x22 for its softmax, POS0 + x22 + 1,
// at most NMAX (QSA's groups: the rows of the union). Leaf, x1, x9.
ap_npos:
        ldr     x9, [sp, #AP_POS0]
        add     x1, x9, x22
        add     x1, x1, #1
        ldr     x9, [sp, #AP_NMAX]
        cmp     x1, x9
        csel    x1, x1, x9, ls
        ret

ap_token:
        ldr     x9, [sp, #AP_POS0]
        add     x1, x9, x22
        add     x1, x1, #1              // positions of the token
        ldr     x9, [sp, #AP_C1]
        cmp     x1, x9
        csel    x1, x1, x9, lo
        ldr     x9, [sp, #AP_SSTR]
        ldr     x10, [sp, #AP_SBASE]
        madd    x24, x22, x9, x10
        ldr     x9, [sp, #AP_RSTR]
        add     x25, x24, x9
        ret

// ap_ktab: for attn_pair_dec and attn_pair_item (writes their frame, same
// sp; x19 = g_ctx): AP_KTAB and x12 = the kernels of the head size
// (ap_kern128, ap_kern256), x13 = 1 with heads of 256 (chunks of half the
// positions), x14 = bytes of a head. Leaf, clobbers x9.
ap_ktab:
        ldr     x14, [x19, #CTX_HEAD_DIM]
        cmp     x14, #256
        cset    x13, eq
        ADR_L   x12, ap_kern128
        ADR_L   x9, ap_kern256
        csel    x12, x9, x12, eq
        str     x12, [sp, #AP_KTAB]
        lsl     x14, x14, #2
        ret

// kv_f16_f32: the f16 values at x0 (x1 bytes, a multiple of 64) as f32 at x2,
// an exact widening; the source is prefetched KV_CVT_PF bytes ahead into L2.
// Leaf, clobbers x0-x2, v0-v7 (not x10, which ap_cvt returns).
kv_f16_f32:
1:      prfm    pldl2keep, [x0, #KV_CVT_PF]
        ldp     q0, q1, [x0], #32
        ldp     q2, q3, [x0], #32
        fcvtl   v4.4s, v0.4h
        fcvtl2  v5.4s, v0.8h
        fcvtl   v6.4s, v1.4h
        fcvtl2  v7.4s, v1.8h
        stp     q4, q5, [x2], #32
        stp     q6, q7, [x2], #32
        fcvtl   v4.4s, v2.4h
        fcvtl2  v5.4s, v2.8h
        fcvtl   v6.4s, v3.4h
        fcvtl2  v7.4s, v3.8h
        stp     q4, q5, [x2], #32
        stp     q6, q7, [x2], #32
        subs    x1, x1, #64
        b.hi    1b
        ret

// ap_cvt: f16 cache — the rows [AP_C0] .. [AP_C1] - 1 of the K or V rows at
// x0 (2^[AP_RSH] bytes each) as f32 into the scratch above the frame of
// attn_pair_item / attn_tri_item (same sp), where the kernels read them as
// they read the f32 cache: x10 = their base (f32 row t at x10 + t * 2^(AP_RSH
// + 1)). Every core then computes on the same widened values, so the paths
// stay bit-identical with each other. With AP_QRL (QSA: decode's rows or the
// union of a prompt's group, either cache) row t of the chunk is the cache row
// of position AP_QRL[t], widened from f16 or copied from f32, in runs of
// consecutive positions.
// Clobbers x0-x2, x9-x11, v0-v7; with AP_QRL also x3-x6, x12-x15.
ap_cvt:
        ldr     x9, [sp, #AP_QRL]
        cbnz    x9, 5f
        ldr     x9, [sp, #AP_C0]
        ldr     x10, [sp, #AP_C1]
        ldr     x11, [sp, #AP_RSH]
        sub     x1, x10, x9
        lsl     x1, x1, x11             // f16 bytes of the chunk
        lsl     x10, x9, x11
        add     x0, x0, x10             // f16 row c0
        add     x2, sp, #AP_SZ          // its f32 copy
        add     x11, x11, #1
        lsl     x9, x9, x11
        sub     x10, x2, x9
        b       kv_f16_f32
5:      mov     x15, x30
        ldr     x12, [sp, #AP_C0]       // row t
        ldr     x13, [sp, #AP_C1]
        ldr     x11, [sp, #AP_RSH]      // log2 of a cache row's bytes
        mov     x14, x0                 // the kv head's rows in the cache
        ADR_L   x4, g_kv16
        ldr     x4, [x4]
        add     x2, sp, #AP_SZ          // f32 row C0
        add     x10, x11, x4
        lsl     x10, x12, x10
        sub     x10, x2, x10            // the base
6:      cmp     x12, x13
        b.hs    8f
        ldr     w0, [x9, x12, lsl #2]   // its position
        add     x3, x12, #1             // the run of consecutive positions
7:      cmp     x3, x13
        b.hs    71f
        ldr     w5, [x9, x3, lsl #2]
        sub     x5, x5, x0
        sub     x6, x3, x12
        cmp     x5, x6
        b.ne    71f
        add     x3, x3, #1
        b       7b
71:     sub     x1, x3, x12
        lsl     x1, x1, x11             // its bytes in the cache
        lsl     x0, x0, x11
        add     x0, x14, x0
        mov     x12, x3
        cbz     x4, 72f
        bl      kv_f16_f32              // (x2 goes on past its f32 rows)
        b       6b
72:     ldp     q0, q1, [x0], #32       // f32 rows: copied
        ldp     q2, q3, [x0], #32
        stp     q0, q1, [x2], #32
        stp     q2, q3, [x2], #32
        subs    x1, x1, #64
        b.hi    72b
        b       6b
8:      mov     x30, x15
        ret

// ap_scores: scores of positions x0 .. x1 - 1 (pairs t, t + 1 for both heads,
// odd tail: t twice) from q x23 and K rows x26 into rows x24 / x25. Leaf,
// clobbers x9-x15, x20, v0-v31. ap_scores_h_pf, decode with the f16 cache:
// the K rows x26 are the f16 rows of the cache, widened in registers (fcvtl,
// exact), so the products and sums are those of ap_scores on f32 copies.
// Heads of 128 values; the _256 kernels the same for heads of 256.
        .macro  AP_PRF base, off, bytes // the lines of bytes at base + off into L2
        .if \bytes > 0
        prfm    pldl2keep, [\base, #(\off)]
        AP_PRF  \base, (\off + 64), (\bytes - 64)
        .endif
        .endm
        .macro  AP_SCORES pf, h=0, hd=128
        mov     x20, x0
1:      add     x10, x26, x20, lsl #(9 + \hd / 256 - \h)    // K row t
        .if \pf                         // the two rows ATT_DEC_KPF bytes ahead
        AP_PRF  x10, ATT_DEC_KPF, ((8 * \hd) >> \h)
        .endif
        add     x11, x10, #((4 * \hd) >> \h)    // K row t + 1
        add     x12, x20, #1
        cmp     x12, x1
        csel    x11, x11, x10, lo
        mov     x13, x23
        add     x14, x23, #(4 * \hd)
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        mov     x15, #(\hd / 16)        // 16 floats per step, accumulators as in dot_f32
2:
        .if \h
        ldp     q0, q1, [x13], #32      // q h
        ldp     q8, q10, [x10], #32     // K t: 16 f16 values, 0-7 in v8, 8-15 in v10
        ldp     q12, q14, [x11], #32    // K t + 1
        ldp     q4, q5, [x14], #32      // q h + 1
        fcvtl2  v9.4s, v8.8h            // values 4-7
        fcvtl   v8.4s, v8.4h            // 0-3
        fcvtl2  v13.4s, v12.8h
        fcvtl   v12.4s, v12.4h
        fmla    v16.4s, v0.4s, v8.4s    // (h, t): v16..v19
        ldp     q2, q3, [x13], #32
        fmla    v17.4s, v1.4s, v9.4s
        fcvtl2  v11.4s, v10.8h          // 12-15
        fmla    v20.4s, v0.4s, v12.4s   // (h, t + 1): v20..v23
        fcvtl   v10.4s, v10.4h          // 8-11
        fmla    v21.4s, v1.4s, v13.4s
        ldp     q6, q7, [x14], #32
        fcvtl2  v15.4s, v14.8h
        fmla    v24.4s, v4.4s, v8.4s    // (h + 1, t): v24..v27
        fcvtl   v14.4s, v14.4h
        fmla    v25.4s, v5.4s, v9.4s
        fmla    v28.4s, v4.4s, v12.4s   // (h + 1, t + 1): v28..v31
        fmla    v29.4s, v5.4s, v13.4s
        .else
        ldp     q0, q1, [x13], #32      // q h
        ldp     q8, q9, [x10], #32      // K t
        ldp     q12, q13, [x11], #32    // K t + 1
        ldp     q4, q5, [x14], #32      // q h + 1
        fmla    v16.4s, v0.4s, v8.4s    // (h, t): v16..v19
        ldp     q2, q3, [x13], #32
        fmla    v17.4s, v1.4s, v9.4s
        ldp     q10, q11, [x10], #32
        fmla    v20.4s, v0.4s, v12.4s   // (h, t + 1): v20..v23
        ldp     q14, q15, [x11], #32
        fmla    v21.4s, v1.4s, v13.4s
        ldp     q6, q7, [x14], #32
        fmla    v24.4s, v4.4s, v8.4s    // (h + 1, t): v24..v27
        fmla    v25.4s, v5.4s, v9.4s
        fmla    v28.4s, v4.4s, v12.4s   // (h + 1, t + 1): v28..v31
        fmla    v29.4s, v5.4s, v13.4s
        .endif
        fmla    v18.4s, v2.4s, v10.4s
        fmla    v19.4s, v3.4s, v11.4s
        fmla    v22.4s, v2.4s, v14.4s
        fmla    v23.4s, v3.4s, v15.4s
        fmla    v26.4s, v6.4s, v10.4s
        fmla    v27.4s, v7.4s, v11.4s
        fmla    v30.4s, v6.4s, v14.4s
        fmla    v31.4s, v7.4s, v15.4s
        subs    x15, x15, #1
        b.ne    2b
        fadd    v16.4s, v16.4s, v17.4s  // reduction order of dot_f32
        fadd    v18.4s, v18.4s, v19.4s
        fadd    v16.4s, v16.4s, v18.4s
        fadd    v20.4s, v20.4s, v21.4s
        fadd    v22.4s, v22.4s, v23.4s
        fadd    v20.4s, v20.4s, v22.4s
        fadd    v24.4s, v24.4s, v25.4s
        fadd    v26.4s, v26.4s, v27.4s
        fadd    v24.4s, v24.4s, v26.4s
        fadd    v28.4s, v28.4s, v29.4s
        fadd    v30.4s, v30.4s, v31.4s
        fadd    v28.4s, v28.4s, v30.4s
        faddp   v16.4s, v16.4s, v20.4s
        faddp   v24.4s, v24.4s, v28.4s
        faddp   v16.4s, v16.4s, v24.4s  // (h, t) (h, t + 1) (h + 1, t) (h + 1, t + 1)
        ADR_L   x9, tp_scale
        ld1r    {v0.4s}, [x9]
        fmul    v16.4s, v16.4s, v0.4s
        add     x9, x24, x20, lsl #2
        add     x10, x25, x20, lsl #2
        cmp     x12, x1
        b.hs    3f
        str     d16, [x9]
        st1     {v16.d}[1], [x10]
        add     x20, x20, #2
        cmp     x20, x1
        b.lo    1b
        ret
3:      str     s16, [x9]               // last position of an odd count
        st1     {v16.s}[2], [x10]
        ret
        .endm
ap_scores:
        AP_SCORES 0
ap_scores_pf:                           // decode on the A76: with prefetch
        AP_SCORES 1
ap_scores_h_pf:                         // decode, f16 cache
        AP_SCORES 1, 1
ap_scores_256:                          // the same for heads of 256 values
        AP_SCORES 0, 0, 256
ap_scores_pf_256:
        AP_SCORES 1, 0, 256
ap_scores_h_pf_256:
        AP_SCORES 1, 1, 256

// ap_scores4: scores of tokens x22 and x22 + 1 for both heads (q rows x23,
// x23 + 512, x23 + x3, x23 + x3 + 512; ap_scores4_256: heads of 256, + 1024)
// in tiles of four positions from x0 on
// while all four lie below x1, the end of token x22 (token x22 + 1 ends at
// x1 or later). A tile is 16 dot products of 128 floats; dot_f32 keeps four
// accumulator vectors per product, one per 16-byte column of each 64-byte
// step, and adds them as (a0 + a1) + (a2 + a3). Here the four columns are
// accumulated one after the other over the 8 steps (16 with heads of 256),
// 16 products at a time
// (one load of q or K per two multiply-adds instead of one), and the partial
// vectors wait on the stack: every lane sees the same multiply-adds in the
// same order, then the same additions. Scores go to rows x24 / x25 (token
// x22) and x24 + x4 / x25 + x4 (token x22 + 1). Returns x0 = the first
// position not done. Leaf, clobbers x9-x12, v0-v31.
        .macro  SC4_STEP s, a, hd       // one 64-byte step of column a
        ldr     q0, [x23, #(64 * \s + \a)]
        ldr     q4, [x10, #(64 * \s + \a)]
        ldr     q1, [x23, #(4 * \hd + 64 * \s + \a)]
        ldr     q5, [x10, #(4 * \hd + 64 * \s + \a)]
        fmla    v16.4s, v0.4s, v4.4s
        ldr     q2, [x12, #(64 * \s + \a)]
        fmla    v20.4s, v1.4s, v4.4s
        ldr     q6, [x10, #(8 * \hd + 64 * \s + \a)]
        fmla    v17.4s, v0.4s, v5.4s
        ldr     q3, [x12, #(4 * \hd + 64 * \s + \a)]
        fmla    v21.4s, v1.4s, v5.4s
        ldr     q7, [x10, #(12 * \hd + 64 * \s + \a)]
        fmla    v24.4s, v2.4s, v4.4s
        fmla    v25.4s, v2.4s, v5.4s
        fmla    v18.4s, v0.4s, v6.4s
        fmla    v22.4s, v1.4s, v6.4s
        fmla    v26.4s, v2.4s, v6.4s
        fmla    v28.4s, v3.4s, v4.4s
        fmla    v29.4s, v3.4s, v5.4s
        fmla    v30.4s, v3.4s, v6.4s
        fmla    v19.4s, v0.4s, v7.4s
        fmla    v23.4s, v1.4s, v7.4s
        fmla    v27.4s, v2.4s, v7.4s
        fmla    v31.4s, v3.4s, v7.4s
        .endm
        .macro  SC4_COL a, hd           // column a of the 16 products, from zero
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        SC4_STEP 0, \a, \hd
        SC4_STEP 1, \a, \hd
        SC4_STEP 2, \a, \hd
        SC4_STEP 3, \a, \hd
        SC4_STEP 4, \a, \hd
        SC4_STEP 5, \a, \hd
        SC4_STEP 6, \a, \hd
        SC4_STEP 7, \a, \hd
        .if \hd > 128
        SC4_STEP 8, \a, \hd
        SC4_STEP 9, \a, \hd
        SC4_STEP 10, \a, \hd
        SC4_STEP 11, \a, \hd
        SC4_STEP 12, \a, \hd
        SC4_STEP 13, \a, \hd
        SC4_STEP 14, \a, \hd
        SC4_STEP 15, \a, \hd
        .endif
        .endm
        .macro  SC4_PUT o               // v16-v31 to the stack at o
        stp     q16, q17, [sp, #(\o)]
        stp     q18, q19, [sp, #(\o + 32)]
        stp     q20, q21, [sp, #(\o + 64)]
        stp     q22, q23, [sp, #(\o + 96)]
        stp     q24, q25, [sp, #(\o + 128)]
        stp     q26, q27, [sp, #(\o + 160)]
        stp     q28, q29, [sp, #(\o + 192)]
        stp     q30, q31, [sp, #(\o + 224)]
        .endm
        .macro  SC4_ADD o               // v16-v31 += the 16 vectors at o
        ldp     q0, q1, [sp, #(\o)]
        ldp     q2, q3, [sp, #(\o + 32)]
        ldp     q4, q5, [sp, #(\o + 64)]
        ldp     q6, q7, [sp, #(\o + 96)]
        ldp     q8, q9, [sp, #(\o + 128)]
        ldp     q10, q11, [sp, #(\o + 160)]
        ldp     q12, q13, [sp, #(\o + 192)]
        ldp     q14, q15, [sp, #(\o + 224)]
        fadd    v16.4s, v16.4s, v0.4s
        fadd    v17.4s, v17.4s, v1.4s
        fadd    v18.4s, v18.4s, v2.4s
        fadd    v19.4s, v19.4s, v3.4s
        fadd    v20.4s, v20.4s, v4.4s
        fadd    v21.4s, v21.4s, v5.4s
        fadd    v22.4s, v22.4s, v6.4s
        fadd    v23.4s, v23.4s, v7.4s
        fadd    v24.4s, v24.4s, v8.4s
        fadd    v25.4s, v25.4s, v9.4s
        fadd    v26.4s, v26.4s, v10.4s
        fadd    v27.4s, v27.4s, v11.4s
        fadd    v28.4s, v28.4s, v12.4s
        fadd    v29.4s, v29.4s, v13.4s
        fadd    v30.4s, v30.4s, v14.4s
        fadd    v31.4s, v31.4s, v15.4s
        .endm
        .macro  AP_SCORES4 hd
        sub     sp, sp, #512
        add     x12, x23, x3            // q of token x22 + 1, head h
        ADR_L   x9, tp_scale
        ldr     w11, [x9]
1:      add     x9, x0, #4
        cmp     x9, x1
        b.hi    9f
        add     x10, x26, x0, lsl #(9 + \hd / 256)  // K rows p .. p + 3
        SC4_COL 0, \hd
        SC4_PUT 0
        SC4_COL 16, \hd
        SC4_ADD 0                       // a0 + a1
        SC4_PUT 0
        SC4_COL 32, \hd
        SC4_PUT 256
        SC4_COL 48, \hd
        SC4_ADD 256                     // a2 + a3
        SC4_ADD 0                       // (a0 + a1) + (a2 + a3)
        faddp   v16.4s, v16.4s, v17.4s  // per q row: positions p .. p + 3
        faddp   v18.4s, v18.4s, v19.4s
        faddp   v16.4s, v16.4s, v18.4s
        faddp   v20.4s, v20.4s, v21.4s
        faddp   v22.4s, v22.4s, v23.4s
        faddp   v20.4s, v20.4s, v22.4s
        faddp   v24.4s, v24.4s, v25.4s
        faddp   v26.4s, v26.4s, v27.4s
        faddp   v24.4s, v24.4s, v26.4s
        faddp   v28.4s, v28.4s, v29.4s
        faddp   v30.4s, v30.4s, v31.4s
        faddp   v28.4s, v28.4s, v30.4s
        dup     v0.4s, w11
        fmul    v16.4s, v16.4s, v0.4s
        fmul    v20.4s, v20.4s, v0.4s
        fmul    v24.4s, v24.4s, v0.4s
        fmul    v28.4s, v28.4s, v0.4s
        lsl     x9, x0, #2
        str     q16, [x24, x9]
        str     q20, [x25, x9]
        add     x9, x9, x4
        str     q24, [x24, x9]
        str     q28, [x25, x9]
        add     x0, x0, #4
        b       1b
9:      add     sp, sp, #512
        ret
        .endm
ap_scores4:
        AP_SCORES4 128
ap_scores4_256:                         // heads of 256 values
        AP_SCORES4 256

// ap_values: outputs of heads h / h + 1 at x28 / x28 + 512 (the _256
// kernels: heads of 256, x28 + 1024) over positions
// x0 .. x1 - 1 of the V rows x27 with the weights in rows x24 / x25; the sums
// start at zero if x2 != 0, else at the stored outputs. Leaf, clobbers
// x9-x13, x20, v0-v31. ap_values_h_pf, decode with the f16 cache: x27 are
// the f16 rows, widened in registers as in ap_scores_h_pf.
        .macro  AP_VALUES pf, h=0, hd=128
        mov     x20, #0
5:      add     x9, x28, x20
        cbz     x2, 51f
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        b       52f
51:     ldp     q16, q17, [x9]          // sums of the previous chunks
        ldp     q18, q19, [x9, #32]
        ldp     q20, q21, [x9, #64]
        ldp     q22, q23, [x9, #96]
        add     x10, x9, #(4 * \hd)
        ldp     q24, q25, [x10]
        ldp     q26, q27, [x10, #32]
        ldp     q28, q29, [x10, #64]
        ldp     q30, q31, [x10, #96]
52:
        .if \h
        add     x10, x27, x20, lsr #1   // f16: 64 bytes per block of 32
        add     x10, x10, x0, lsl #(8 + \hd / 256) // V row t0, this block
        .else
        add     x10, x27, x20
        add     x10, x10, x0, lsl #(9 + \hd / 256) // V row t0, this block
        .endif
        add     x11, x24, x0, lsl #2    // weight of t0, head h
        add     x12, x25, x0, lsl #2
        sub     x13, x1, x0
6:      ldr     s8, [x11], #4           // weight of position t, head h
        ldr     s9, [x12], #4           // head h + 1
        .if \h
        .if \pf                         // this block of the row ATT_DEC_VPF rows ahead
        prfm    pldl2keep, [x10, #(ATT_DEC_VPF * 2 * \hd)]
        .endif
        ldp     q0, q2, [x10]           // values 0-7 in v0, 8-15 in v2
        ldp     q4, q6, [x10, #32]      // 16-23 in v4, 24-31 in v6
        fcvtl2  v1.4s, v0.8h
        fcvtl   v0.4s, v0.4h
        fcvtl2  v3.4s, v2.8h
        fcvtl   v2.4s, v2.4h
        fmla    v16.4s, v0.4s, v8.s[0]
        fcvtl2  v5.4s, v4.8h
        fmla    v24.4s, v0.4s, v9.s[0]
        fcvtl   v4.4s, v4.4h
        fmla    v17.4s, v1.4s, v8.s[0]
        fcvtl2  v7.4s, v6.8h
        fmla    v25.4s, v1.4s, v9.s[0]
        fcvtl   v6.4s, v6.4h
        add     x10, x10, #(2 * \hd)
        .else
        .if \pf                         // this block of the row ATT_DEC_VPF rows ahead
        prfm    pldl2keep, [x10, #(ATT_DEC_VPF * 4 * \hd)]
        prfm    pldl2keep, [x10, #(ATT_DEC_VPF * 4 * \hd + 64)]
        .endif
        ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        fmla    v16.4s, v0.4s, v8.s[0]
        ldp     q4, q5, [x10, #64]
        fmla    v24.4s, v0.4s, v9.s[0]
        ldp     q6, q7, [x10, #96]
        fmla    v17.4s, v1.4s, v8.s[0]
        add     x10, x10, #(4 * \hd)
        fmla    v25.4s, v1.4s, v9.s[0]
        .endif
        fmla    v18.4s, v2.4s, v8.s[0]
        fmla    v26.4s, v2.4s, v9.s[0]
        fmla    v19.4s, v3.4s, v8.s[0]
        fmla    v27.4s, v3.4s, v9.s[0]
        fmla    v20.4s, v4.4s, v8.s[0]
        fmla    v28.4s, v4.4s, v9.s[0]
        fmla    v21.4s, v5.4s, v8.s[0]
        fmla    v29.4s, v5.4s, v9.s[0]
        fmla    v22.4s, v6.4s, v8.s[0]
        fmla    v30.4s, v6.4s, v9.s[0]
        fmla    v23.4s, v7.4s, v8.s[0]
        fmla    v31.4s, v7.4s, v9.s[0]
        subs    x13, x13, #1
        b.ne    6b
        stp     q16, q17, [x9]
        stp     q18, q19, [x9, #32]
        stp     q20, q21, [x9, #64]
        stp     q22, q23, [x9, #96]
        add     x9, x9, #(4 * \hd)
        stp     q24, q25, [x9]
        stp     q26, q27, [x9, #32]
        stp     q28, q29, [x9, #64]
        stp     q30, q31, [x9, #96]
        add     x20, x20, #128
        cmp     x20, #(4 * \hd)
        b.lo    5b
        ret
        .endm
ap_values:
        AP_VALUES 0
ap_values_pf:                           // decode: with prefetch
        AP_VALUES 1
ap_values_h_pf:                         // decode, f16 cache
        AP_VALUES 1, 1
ap_values_256:                          // the same for heads of 256 values
        AP_VALUES 0, 0, 256
ap_values_pf_256:
        AP_VALUES 1, 0, 256
ap_values_h_pf_256:
        AP_VALUES 1, 1, 256
        .if     ATT_DEC_VPF * 1024 + 64 > 32760
        .error  "ATT_DEC_VPF: at most 31 with heads of 256 (the prfm offset)"
        .endif

        .pushsection .rodata
        .balign 8
ap_kern128:                             // the kernels of attn_pair_* by APK_*
        .quad   ap_scores, ap_scores_pf, ap_scores_h_pf, ap_scores4
        .quad   ap_values, ap_values_pf, ap_values_h_pf
ap_kern256:
        .quad   ap_scores_256, ap_scores_pf_256, ap_scores_h_pf_256, ap_scores4_256
        .quad   ap_values_256, ap_values_pf_256, ap_values_h_pf_256
        .popsection

// void attn_kv_dec(void) — decode attention of every query head for the
// token at tp_pos with heads of 256 values (F_PAIR 3: QK-norm, RoPE and the
// cache rows done before) and a multiple of 4 query heads per kv head, by kv
// head instead of by pair of query heads: each of the n rows of K and V (the
// qsa_st[0] rows QSA lists in qsa_rl, else the cache's tp_pos + 1) comes from
// the cache once for all query heads of its kv head instead of once per pair,
// in three jobs:
//  1. ak_sc_item, kv head g x block of AK_SP positions: the scores of g's
//     query heads, tiles of 4 heads x 4 positions by ap_scores4 (its two heads
//     h, h + 1 and, as its second token, h + 2, h + 3: one q or K load per two
//     multiply-adds), the tile's 4 rows (a block of QSA, consecutive in the
//     cache) loaded for all quads of heads; the last n mod 4 positions by the
//     pair kernel;
//  2. ak_sm_item, a query head: the softmax of its n scores;
//  3. ak_vl_item, kv head g x slice of AK_VS outputs: the outputs of g's query
//     heads in the slice over the n positions in order, chunks of AK_VC rows
//     staged as f32 on the stack (copied, or widened from f16), 4 heads x 16
//     outputs in registers over a chunk (ap_values4: one V load per four
//     multiply-adds).
// Every score is dot_f32's (ap_scores4 and ap_scores keep its order), the
// softmax the same call on the same row, every output the same chain of
// fused multiply-adds over the positions in order from zero as in
// attn_pair_dec: the outputs are bit-identical to it. For Qwen4 after 4181
// tokens (QSA's 2048 rows) the attention's and DeltaNet's core took 11.2 ms a
// token instead of 17.4 by pairs (results/qwen4.txt, section 23).
        .equ AK_SP,     64              // positions of a scores item (a multiple of 4)
        .equ AK_VS,     64              // outputs of a values item
        .equ AK_VSH,    6               // log2 of AK_VS
        .equ AK_VC,     64              // rows of a staged chunk of V (a multiple of 4)
        .equ AK_VPF,    64              // V rows prefetched this many rows ahead (L1)
        .equ AK_KPF,    1               // K rows prefetched this many tiles ahead (L2)
        .if     (AK_VS != 32) && (AK_VS != 64)
        .error  "AK_VS: 32 or 64 values (whole lines of f16 rows)"
        .endif
attn_kv_dec:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADR_L   x19, g_ctx
        ADR_L   x9, qsa_st              // the rows: QSA's list, else the
        ldr     x10, [x9]               // cache up to the token
        ADR_L   x11, qsa_rl
        ldr     x11, [x11]
        ADR_L   x12, tp_pos
        ldr     x12, [x12]
        add     x12, x12, #1
        cmp     x10, #0
        csel    x10, x12, x10, eq       // n
        csel    x11, xzr, x11, eq       // the list (0: in order)
        ADR_L   x9, ak_n
        stp     x10, x11, [x9]
        add     x20, x10, #(AK_SP - 1)
        mov     x13, #AK_SP
        udiv    x20, x20, x13           // blocks of a kv head
        str     x20, [x9, #16]
        ADR_L   x0, ak_sc_item
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        mul     x1, x1, x20
        bl      tp_for
        ADR_L   x0, ak_sm_item
        ldr     x1, [x19, #CTX_N_HEADS]
        bl      tp_for
        ADR_L   x0, ak_vl_item
        ldr     x1, [x19, #CTX_N_KV_HEADS]
        ldr     x2, [x19, #CTX_HEAD_DIM]
        lsr     x2, x2, #AK_VSH
        mul     x1, x1, x2
        bl      tp_for
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ak_sm_item(head x0): the softmax of the head's n scores (as attn_pair_dec).
ak_sm_item:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_BUF_ATT_SCR]
        ldr     x11, [x9, #CTX_MAX_SEQ]
        lsl     x11, x11, #2
        madd    x0, x0, x11, x10
        ADR_L   x9, ak_n
        ldr     x1, [x9]
        b       softmax

// ak_sc_item(item x0): kv head g = item / blocks, the scores of its query
// heads at the positions of block b = item mod blocks (AK_SP of them, the
// last block to n). With an f16 cache a tile's 4 rows are widened onto the
// stack first (exact), as ap_cvt does for the prompt's kernels.
        .equ AKS_KB,    96              // K rows of the kv head in the cache
        .equ AKS_RL,    104             // the list (0: the cache in order)
        .equ AKS_RS,    112             // bytes of a score row
        .equ AKS_NQ,    120             // quads of query heads of a kv head
        .equ AKS_PT,    128             // end of the item's tiles
        .equ AKS_P1,    136             // end of the item's positions
        .equ AKS_SH,    144             // log2 of the bytes of a cache row
        .equ AKS_SH32,  152             // of an f32 row
        .equ AKS_K16,   160             // 1: f16 cache
        .equ AKS_SC4,   168             // ap_scores4(_256)
        .equ AKS_SC,    176             // the pair kernel of the last rows
        .equ AKS_HB,    184             // bytes of a head's q (f32)
        .equ AKS_P,     192             // the first of the last rows
        .equ AKS_SZ,    208
        .equ AKS_STG,   4096            // above the frame: 4 rows widened (heads of 256)
ak_sc_item:
        sub     sp, sp, #AKS_STG
        stp     x29, x30, [sp, #-AKS_SZ]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        ADR_L   x9, ak_n
        ldp     x10, x11, [x9]          // n, the list
        ldr     x12, [x9, #16]          // blocks of a kv head
        str     x11, [sp, #AKS_RL]
        udiv    x20, x0, x12            // kv head g
        msub    x21, x20, x12, x0
        mov     x9, #AK_SP
        mul     x21, x21, x9            // p0
        add     x22, x21, x9
        cmp     x22, x10
        csel    x22, x22, x10, lo       // p1 = min(p0 + AK_SP, n)
        str     x22, [sp, #AKS_P1]
        and     x9, x22, #~3            // tiles to p1 & ~3 (p1 = n only in the
        str     x9, [sp, #AKS_PT]       // last block)
        ldr     x14, [x19, #CTX_HEAD_DIM]
        lsl     x9, x14, #2
        str     x9, [sp, #AKS_HB]
        cmp     x14, #256
        ADR_L   x12, ap_kern128
        ADR_L   x9, ap_kern256
        csel    x12, x9, x12, eq
        ldr     x9, [x12, #APK_SC4]
        str     x9, [sp, #AKS_SC4]
        ADR_L   x9, g_kv16
        ldr     x10, [x9]
        str     x10, [sp, #AKS_K16]
        ldr     x9, [x12, #APK_SC]      // the last rows: f32 rows, or f16 ones
        ldr     x11, [x12, #APK_SCH]    // widened in registers
        cmp     x10, #0
        csel    x9, x9, x11, eq
        str     x9, [sp, #AKS_SC]
        clz     x11, x14                // log2 of an f32 row's bytes: 10 for
        mov     x9, #65                 // heads of 256, 9 for 128
        sub     x11, x9, x11
        str     x11, [sp, #AKS_SH32]
        sub     x11, x11, x10           // of a cache row (f16: half)
        str     x11, [sp, #AKS_SH]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        lsl     x9, x3, #2
        str     x9, [sp, #AKS_RS]
        mul     x6, x20, x3             // the kv head's rows, g max_seq rows
        lsl     x6, x6, x11             // into the layer's
        ADR_L   x9, tp_kv_base
        ldr     x7, [x9]
        add     x6, x6, x7
        ldr     x7, [x19, #CTX_BUF_K_CACHE]
        add     x6, x7, x6
        str     x6, [sp, #AKS_KB]
        ADR_L   x9, tp_gqa
        ldr     w9, [x9]
        lsr     x10, x9, #2
        str     x10, [sp, #AKS_NQ]
        mul     x10, x20, x9            // h0 = g gqa
        ldr     x11, [sp, #AKS_HB]
        ldr     x27, [x19, #CTX_BUF_Q]
        madd    x27, x10, x11, x27      // q of h0
        ldr     x9, [sp, #AKS_RS]
        ldr     x28, [x19, #CTX_BUF_ATT_SCR]
        madd    x28, x10, x9, x28       // its score row
1:      ldr     x9, [sp, #AKS_PT]       // tiles of 4 positions
        cmp     x21, x9
        b.hs    5f
        ldr     x10, [sp, #AKS_RL]
        mov     x11, x21
        cbz     x10, 2f
        ldr     w11, [x10, x21, lsl #2] // the cache row of position p
2:      ldr     x12, [sp, #AKS_SH]
        ldr     x13, [sp, #AKS_KB]
        lsl     x11, x11, x12
        add     x0, x13, x11            // the tile's 4 rows
        add     x9, x21, #(4 * AK_KPF)  // a later tile's rows into L2 (QSA's
        ldr     x14, [sp, #AKS_PT]      // blocks are apart: no stream for the
        cmp     x9, x14                 // hardware's prefetch)
        b.hs    22f
        mov     x14, x9
        cbz     x10, 21f
        ldr     w14, [x10, x9, lsl #2]
21:     lsl     x14, x14, x12
        add     x14, x13, x14
        mov     x15, #4
        lsl     x15, x15, x12
        add     x15, x14, x15
23:     prfm    pldl2keep, [x14]
        add     x14, x14, #64
        cmp     x14, x15
        b.lo    23b
22:     ldr     x9, [sp, #AKS_K16]
        cbz     x9, 3f
        ldr     x1, [sp, #AKS_HB]       // f16: widened above the frame
        lsl     x1, x1, #1
        add     x2, sp, #AKS_SZ
        bl      kv_f16_f32
        add     x0, sp, #AKS_SZ
3:      ldr     x12, [sp, #AKS_SH32]    // as the rows of an f32 layout from p
        lsl     x13, x21, x12
        sub     x26, x0, x13
        mov     x20, #0                 // quad j: heads h0 + 4 j .. h0 + 4 j + 3
4:      ldr     x3, [sp, #AKS_HB]
        lsl     x9, x3, #2
        madd    x23, x20, x9, x27       // q of its first head
        lsl     x3, x3, #1              // ap_scores4's second token: 2 heads on
        ldr     x9, [sp, #AKS_RS]
        lsl     x10, x9, #2
        madd    x24, x20, x10, x28      // score rows of its heads
        add     x25, x24, x9
        lsl     x4, x9, #1              // (2 rows on)
        mov     x0, x21
        add     x1, x21, #4
        ldr     x9, [sp, #AKS_SC4]
        blr     x9
        add     x20, x20, #1
        ldr     x9, [sp, #AKS_NQ]
        cmp     x20, x9
        b.lo    4b
        add     x21, x21, #4
        b       1b
5:      cmp     x21, x22                // the last n mod 4 positions (the last
        b.hs    9f                      // block only: consecutive rows), by the
        str     x21, [sp, #AKS_P]       // pair kernel, a pair of heads at a time
        ldr     x10, [sp, #AKS_RL]
        mov     x11, x21
        cbz     x10, 6f
        ldr     w11, [x10, x21, lsl #2]
6:      sub     x11, x11, x21
        ldr     x12, [sp, #AKS_SH]
        ldr     x13, [sp, #AKS_KB]
        lsl     x11, x11, x12
        add     x26, x13, x11           // row of position t at x26 + t << sh
        ldr     x22, [sp, #AKS_NQ]
        lsl     x22, x22, #1            // pairs of the kv head
        mov     x21, #0
7:      ldr     x9, [sp, #AKS_HB]
        lsl     x9, x9, #1
        madd    x23, x21, x9, x27       // q of head h0 + 2 k
        ldr     x9, [sp, #AKS_RS]
        lsl     x10, x9, #1
        madd    x24, x21, x10, x28
        add     x25, x24, x9
        ldr     x0, [sp, #AKS_P]
        ldr     x1, [sp, #AKS_P1]
        ldr     x9, [sp, #AKS_SC]
        blr     x9                      // (clobbers x9-x15, x20)
        add     x21, x21, #1
        cmp     x21, x22
        b.lo    7b
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #AKS_SZ
        add     sp, sp, #AKS_STG
        ret

// ak_vl_item(item x0): kv head g = item / (head_dim / AK_VS), the outputs
// d0 .. d0 + AK_VS - 1 of its query heads, d0 = (item mod that) AK_VS, over
// the n positions: per chunk of AK_VC rows their AK_VS values staged as f32
// (the row AK_VPF ahead prefetched meanwhile), then every quad of heads and
// 16 outputs on from its sums (ap_values4).
        .equ AKV_VB,    96              // the slice's values in the kv head's row 0
        .equ AKV_RL,    104             // the list (0: the cache in order)
        .equ AKV_RS,    112             // bytes of a weight row
        .equ AKV_NQ,    120             // quads of query heads of a kv head
        .equ AKV_N,     128
        .equ AKV_SH,    136             // log2 of the bytes of a cache row
        .equ AKV_K16,   144             // 1: f16 cache
        .equ AKV_VL4,   152             // ap_values4(_256)
        .equ AKV_HB,    160             // bytes of a head's outputs
        .equ AKV_SZ,    176
        .equ AKV_STG,   (AK_VC * AK_VS * 4)     // above the frame: the chunk as f32
ak_vl_item:
        sub     sp, sp, #AKV_STG
        stp     x29, x30, [sp, #-AKV_SZ]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        ldr     x14, [x19, #CTX_HEAD_DIM]
        lsr     x12, x14, #AK_VSH       // slices of a kv head
        udiv    x20, x0, x12            // g
        msub    x21, x20, x12, x0
        lsl     x21, x21, #AK_VSH       // d0
        ADR_L   x9, ak_n
        ldp     x10, x11, [x9]
        str     x10, [sp, #AKV_N]
        str     x11, [sp, #AKV_RL]
        lsl     x9, x14, #2
        str     x9, [sp, #AKV_HB]
        ADR_L   x12, ap_vl4k
        cmp     x14, #256
        cset    x9, eq
        lsl     x9, x9, #4
        ldr     x9, [x12, x9]
        str     x9, [sp, #AKV_VL4]
        ADR_L   x9, g_kv16
        ldr     x10, [x9]
        str     x10, [sp, #AKV_K16]
        clz     x11, x14
        mov     x9, #65
        sub     x11, x9, x11
        sub     x11, x11, x10
        str     x11, [sp, #AKV_SH]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        lsl     x9, x3, #2
        str     x9, [sp, #AKV_RS]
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
        str     x6, [sp, #AKV_VB]
        ADR_L   x9, tp_gqa
        ldr     w9, [x9]
        lsr     x10, x9, #2
        str     x10, [sp, #AKV_NQ]
        mul     x10, x20, x9            // h0 = g gqa
        ldr     x11, [sp, #AKV_HB]
        ldr     x28, [x19, #CTX_BUF_ATT_OUT]
        madd    x28, x10, x11, x28
        add     x28, x28, x21, lsl #2   // h0's outputs in the slice
        ldr     x9, [sp, #AKV_RS]
        ldr     x27, [x19, #CTX_BUF_ATT_SCR]
        madd    x27, x10, x9, x27       // h0's weights
        mov     x22, #0                 // chunk c0 .. c1 - 1
1:      ldr     x15, [sp, #AKV_N]
        cmp     x22, x15
        b.hs    9f
        add     x23, x22, #AK_VC
        cmp     x23, x15
        csel    x23, x23, x15, lo
        ldr     x10, [sp, #AKV_RL]
        ldr     x11, [sp, #AKV_SH]
        ldr     x12, [sp, #AKV_VB]
        ldr     x13, [sp, #AKV_K16]
        add     x2, sp, #AKV_SZ
        mov     x9, x22
2:      add     x14, x9, #AK_VPF        // the row AK_VPF ahead into L1
        cmp     x14, x15
        b.hs    22f
        mov     x0, x14
        cbz     x10, 21f
        ldr     w0, [x10, x14, lsl #2]
21:     lsl     x0, x0, x11
        add     x0, x12, x0
        .set    ak_o, 0
        .rept   AK_VS / 32              // f16: the slice's lines
        prfm    pldl1keep, [x0, #ak_o]
        .set    ak_o, ak_o + 64
        .endr
        cbnz    x13, 22f
        .rept   AK_VS / 32              // f32: twice as many
        prfm    pldl1keep, [x0, #ak_o]
        .set    ak_o, ak_o + 64
        .endr
22:     mov     x0, x9
        cbz     x10, 23f
        ldr     w0, [x10, x9, lsl #2]
23:     lsl     x0, x0, x11
        add     x0, x12, x0
        cbnz    x13, 24f
        .set    ak_o, 0
        .rept   AK_VS / 16              // f32: copied
        ldp     q0, q1, [x0, #ak_o]
        ldp     q2, q3, [x0, #(ak_o + 32)]
        stp     q0, q1, [x2, #ak_o]
        stp     q2, q3, [x2, #(ak_o + 32)]
        .set    ak_o, ak_o + 64
        .endr
        b       25f
24:
        .set    ak_o, 0
        .rept   AK_VS / 32              // f16: widened (exact)
        ldp     q0, q2, [x0, #ak_o]
        ldp     q4, q6, [x0, #(ak_o + 32)]
        fcvtl2  v1.4s, v0.8h
        fcvtl   v0.4s, v0.4h
        fcvtl2  v3.4s, v2.8h
        fcvtl   v2.4s, v2.4h
        fcvtl2  v5.4s, v4.8h
        fcvtl   v4.4s, v4.4h
        fcvtl2  v7.4s, v6.8h
        fcvtl   v6.4s, v6.4h
        stp     q0, q1, [x2, #(2 * ak_o)]
        stp     q2, q3, [x2, #(2 * ak_o + 32)]
        stp     q4, q5, [x2, #(2 * ak_o + 64)]
        stp     q6, q7, [x2, #(2 * ak_o + 96)]
        .set    ak_o, ak_o + 64
        .endr
25:     add     x2, x2, #(AK_VS * 4)
        add     x9, x9, #1
        cmp     x9, x23
        b.lo    2b
        mov     x20, #0                 // quad j
3:      mov     x21, #0                 // 16 outputs s
4:      ldr     x9, [sp, #AKV_HB]
        lsl     x10, x9, #2
        madd    x3, x20, x10, x28
        add     x3, x3, x21, lsl #6     // outputs of head h0 + 4 j, s
        ldr     x4, [sp, #AKV_RS]
        lsl     x10, x4, #2
        madd    x5, x20, x10, x27       // its weights
        add     x6, sp, #AKV_SZ
        add     x6, x6, x21, lsl #6     // the chunk's values of s
        mov     x0, x22
        mov     x1, x23
        cmp     x22, #0
        cset    x2, eq                  // first chunk: from zero
        ldr     x9, [sp, #AKV_VL4]
        blr     x9
        add     x21, x21, #1
        cmp     x21, #(AK_VS / 16)
        b.lo    4b
        add     x20, x20, #1
        ldr     x9, [sp, #AKV_NQ]
        cmp     x20, x9
        b.lo    3b
        mov     x22, x23
        b       1b
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #AKV_SZ
        add     sp, sp, #AKV_STG
        ret

// ap_values4: the outputs of 4 heads (16 values each: head h at x3, the
// others 4 head_dim bytes apart) over positions x0 .. x1 - 1: weights of
// head h at x5 + 4 t (the others x4 bytes apart), values of row t at x6 +
// (t - x0) 4 AK_VS (16 f32); the sums start at zero if x2 != 0, else at the
// stored outputs. Each output takes one fused multiply-add per position in
// order, as in ap_values. Leaf, clobbers x9-x15, v0-v31.
        .macro  AV4_POS a, b, c, d, l   // a position's 16 values into the 4 heads
        fmla    v16.4s, \a\().4s, v8.s[\l]
        fmla    v17.4s, \b\().4s, v8.s[\l]
        fmla    v18.4s, \c\().4s, v8.s[\l]
        fmla    v19.4s, \d\().4s, v8.s[\l]
        fmla    v20.4s, \a\().4s, v9.s[\l]
        fmla    v21.4s, \b\().4s, v9.s[\l]
        fmla    v22.4s, \c\().4s, v9.s[\l]
        fmla    v23.4s, \d\().4s, v9.s[\l]
        fmla    v24.4s, \a\().4s, v10.s[\l]
        fmla    v25.4s, \b\().4s, v10.s[\l]
        fmla    v26.4s, \c\().4s, v10.s[\l]
        fmla    v27.4s, \d\().4s, v10.s[\l]
        fmla    v28.4s, \a\().4s, v11.s[\l]
        fmla    v29.4s, \b\().4s, v11.s[\l]
        fmla    v30.4s, \c\().4s, v11.s[\l]
        fmla    v31.4s, \d\().4s, v11.s[\l]
        .endm
        .macro  AV4_IN hd               // the sums of 16 outputs of 4 heads: from
        cbz     x2, 1f                  // zero, or on from the stored ones
        movi    v16.4s, #0
        movi    v17.4s, #0
        movi    v18.4s, #0
        movi    v19.4s, #0
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        b       2f
1:      ldp     q16, q17, [x3]
        ldp     q18, q19, [x3, #32]
        add     x9, x3, #(4 * \hd)
        ldp     q20, q21, [x9]
        ldp     q22, q23, [x9, #32]
        add     x9, x9, #(4 * \hd)
        ldp     q24, q25, [x9]
        ldp     q26, q27, [x9, #32]
        add     x9, x9, #(4 * \hd)
        ldp     q28, q29, [x9]
        ldp     q30, q31, [x9, #32]
2:
        .endm
        .macro  AV4_ROWS4               // 4 rows from x10 on by the next weights
        ldr     q8, [x11], #16          // positions t .. t + 3 of each head
        ldr     q9, [x12], #16
        ldr     q10, [x13], #16
        ldr     q11, [x14], #16
        ldp     q0, q1, [x10]           // row t
        ldp     q2, q3, [x10, #32]
        ldp     q4, q5, [x10, #(4 * AK_VS)]     // row t + 1
        ldp     q6, q7, [x10, #(4 * AK_VS + 32)]
        AV4_POS v0, v1, v2, v3, 0
        AV4_POS v4, v5, v6, v7, 1
        ldp     q0, q1, [x10, #(8 * AK_VS)]     // rows t + 2, t + 3
        ldp     q2, q3, [x10, #(8 * AK_VS + 32)]
        ldp     q4, q5, [x10, #(12 * AK_VS)]
        ldp     q6, q7, [x10, #(12 * AK_VS + 32)]
        AV4_POS v0, v1, v2, v3, 2
        AV4_POS v4, v5, v6, v7, 3
        .endm
        .macro  AV4_ROW                 // one row, x10 on to the next
        ldr     s8, [x11], #4
        ldr     s9, [x12], #4
        ldr     s10, [x13], #4
        ldr     s11, [x14], #4
        ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        AV4_POS v0, v1, v2, v3, 0
        add     x10, x10, #(4 * AK_VS)
        .endm
        .macro  AV4_OUT hd
        stp     q16, q17, [x3]
        stp     q18, q19, [x3, #32]
        add     x9, x3, #(4 * \hd)
        stp     q20, q21, [x9]
        stp     q22, q23, [x9, #32]
        add     x9, x9, #(4 * \hd)
        stp     q24, q25, [x9]
        stp     q26, q27, [x9, #32]
        add     x9, x9, #(4 * \hd)
        stp     q28, q29, [x9]
        stp     q30, q31, [x9, #32]
        ret
        .endm
        .macro  AP_VALUES4 hd
        AV4_IN  \hd
        add     x11, x5, x0, lsl #2     // weights of position x0: head h
        add     x12, x11, x4            // h + 1
        add     x13, x12, x4            // h + 2
        add     x14, x13, x4            // h + 3
        mov     x10, x6
        sub     x15, x1, x0
        subs    x15, x15, #4
        b.lo    4f
3:      AV4_ROWS4
        add     x10, x10, #(16 * AK_VS)
        subs    x15, x15, #4
        b.hs    3b
4:      adds    x15, x15, #4
        b.eq    6f
5:      AV4_ROW                         // the last positions one at a time
        subs    x15, x15, #1
        b.ne    5b
6:      AV4_OUT \hd
        .endm
ap_values4:
        AP_VALUES4 128
ap_values4_256:                         // heads of 256 values
        AP_VALUES4 256

// ap_values4m: ap_values4 over the rows whose bits are set in x7 (attnpass.s):
// row r of up to 64 at x6 + r 4 AK_VS, in blocks of 4 with all or none of
// them, but for the last block, of which the first ones. The weights of these
// rows lie one after the other: head h's from x5 on, the others' x4 bytes
// apart. Outputs, x2 and the order as in ap_values4. Leaf, clobbers x7,
// x9-x15, v0-v31.
        .macro  AP_VALUES4M hd
        AV4_IN  \hd
        mov     x11, x5
        add     x12, x11, x4
        add     x13, x12, x4
        add     x14, x13, x4
        cbz     x7, 6f
3:      rbit    x9, x7
        clz     x9, x9                  // the next block's first row
        add     x10, x6, x9, lsl #(AK_VSH + 2)
        lsr     x15, x7, x9
        and     x15, x15, #15
        cmp     x15, #15
        b.ne    5f
        lsl     x15, x15, x9
        AV4_ROWS4
        bics    x7, x7, x15
        b.ne    3b
        b       6f
5:      AV4_ROW                         // the last block's
        lsr     x15, x15, #1
        cbnz    x15, 5b
6:      AV4_OUT \hd
        .endm
ap_values4m:
        AP_VALUES4M 128
ap_values4m_256:
        AP_VALUES4M 256

        .pushsection .rodata
        .balign 8
ap_vl4k:                                // ap_values4, ap_values4m by head size:
        .quad   ap_values4, ap_values4m // 128,
        .quad   ap_values4_256, ap_values4m_256         // 256
        .popsection

// void attn_tri_dec(uint64 kv head x0, uint64 variant x1) — decode attention
// of LFM2 query heads h = 3 g .. 3 g + 2 of kv head g for the token at tp_pos
// by the code of attn_tri_item below, a group of one token: q from buf_q,
// scores in buf_att_scr, outputs in buf_att_out as gqa_attn_head writes them
// (not quantized: the output projection does that). Bit-identical to
// gqa_attn_head; it reads every K and V row once for the three heads instead
// of a dot_f32 and a saxpy_f32 call per position and head. Chunks and
// prefetch as in attn_pair_dec: ATT_DEC_CHUNK positions on an A55,
// ATT_DEC_CHUNK_BIG with the K rows prefetched on an A76, the V rows
// prefetched on every core (results/decode-depth.txt).
attn_tri_dec:
        sub     sp, sp, #(AP_SCR >> 12), lsl #12
        stp     x29, x30, [sp, #-AP_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x9, #ATT_DEC_CHUNK
        mov     x10, #ATT_DEC_CHUNK_BIG
        cmp     x1, #0                  // variant 0: A55
        csel    x9, x9, x10, eq
        str     x9, [sp, #AP_C]
        str     xzr, [sp, #AP_PFL]
        ADR_L   x9, ap3_scores4         // the K rows are prefetched on an A76,
        ADR_L   x10, ap3_scores4_pf     // the V rows on every core
        csel    x9, x9, x10, eq
        str     x9, [sp, #AP_SCFN]
        ADR_L   x9, ap3_values_pf
        str     x9, [sp, #AP_VLFN]
        add     x21, x0, x0, lsl #1     // h = 3 g
        mov     x9, #1
        str     x9, [sp, #AP_DEC]
        str     xzr, [sp, #AP_B0]       // one token, at tp_pos
        str     x9, [sp, #AP_B1]
        ADR_L   x9, tp_pos
        ldr     x8, [x9]
        str     x8, [sp, #AP_POS0]
        add     x8, x8, #1
        str     x8, [sp, #AP_NMAX]
        str     xzr, [sp, #AP_QSTR]
        str     xzr, [sp, #AP_OSTR]
        str     xzr, [sp, #AP_SSTR]
        ldr     x2, [x19, #CTX_BUF_Q]
        add     x2, x2, x21, lsl #8
        str     x2, [sp, #AP_QBASE]
        ldr     x2, [x19, #CTX_BUF_ATT_OUT]
        add     x2, x2, x21, lsl #8
        str     x2, [sp, #AP_OBASE]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        lsl     x4, x3, #2
        str     x4, [sp, #AP_RSTR]
        ldr     x6, [x19, #CTX_BUF_ATT_SCR]
        madd    x6, x21, x4, x6         // rows of heads h .. h + 2 as gqa_attn_head
        str     x6, [sp, #AP_SBASE]
        b       .Ltri_kv

// void attn_tri_item(uint64 item x0, uint64 variant x1) — one chunk of the
// batched prefill attention of LFM2 (head_dim 64, three query heads per kv
// head): query heads h = 3 g .. 3 g + 2 of kv head g for a group of tokens of
// the pass, walked like attn_pair_item (chunks of positions, scores of every
// token of the group on one chunk of K rows, softmax, then the sums over V on
// one chunk of V rows). Scores of a token use a 3 head x 4 position tile
// (ap3_scores4), the last positions dot_f32 itself; the sums over V keep 3
// heads x 16 outputs in registers over the positions of a chunk (ap3_values).
// Every float operation matches gqa_attn_head (dot_f32, softmax, saxpy_f32)
// lane for lane: the output is bit-identical. The 192 outputs of each token
// are then quantized into its q8b slot (6 Q8_0 blocks) for the output
// projection.
attn_tri_item:
        sub     sp, sp, #(AP_SCR >> 12), lsl #12
        stp     x29, x30, [sp, #-AP_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x9, #ATT_CHUNK
        mov     x10, #ATT_CHUNK_LITTLE
        cmp     x1, #0                  // variant 0: A55
        csel    x9, x10, x9, eq
        str     x9, [sp, #AP_C]
        cset    x9, eq
        str     x9, [sp, #AP_PFL]
        ADR_L   x9, ap3_scores4
        str     x9, [sp, #AP_SCFN]
        ADR_L   x9, ap3_values
        str     x9, [sp, #AP_VLFN]
        str     xzr, [sp, #AP_DEC]
        ldr     x2, [x19, #CTX_N_KV_HEADS]
        udiv    x3, x0, x2              // rank of the group, last tokens first
        msub    x4, x3, x2, x0          // kv head g
        add     x21, x4, x4, lsl #1     // h = 3 g
        ADR_L   x9, tp_ab_b
        ldr     x5, [x9]                // B
        ADR_L   x9, tp_att_shift
        ldr     x9, [x9]                // tokens per group 2^x9
        mov     x10, #1
        lsl     x10, x10, x9
        add     x6, x5, x10
        sub     x6, x6, #1
        lsr     x6, x6, x9              // groups
        sub     x6, x6, #1
        sub     x6, x6, x3              // group
        lsl     x6, x6, x9              // b0
        add     x7, x6, x10
        cmp     x7, x5
        csel    x7, x7, x5, ls          // b1 = min(b0 + 2^x9, B)
        ADR_L   x9, fb_t0               // tokens from fb_t0 (a half of the
        ldr     x9, [x9]                // pass when pipelined)
        add     x6, x6, x9
        add     x7, x7, x9
        str     x6, [sp, #AP_B0]
        str     x7, [sp, #AP_B1]
        ADR_L   x9, tp_pos
        ldr     x8, [x9]
        str     x8, [sp, #AP_POS0]
        add     x8, x8, x7
        str     x8, [sp, #AP_NMAX]
        ldr     x0, [x19, #CTX_Q_DIM]
        ldr     x1, [x19, #CTX_KV_DIM]
        add     x1, x0, x1, lsl #1
        lsl     x1, x1, #2
        str     x1, [sp, #AP_QSTR]
        ldr     x2, [x19, #CTX_BUF_BQKV]
        add     x2, x2, x21, lsl #8
        str     x2, [sp, #AP_QBASE]
        lsl     x1, x0, #2
        str     x1, [sp, #AP_OSTR]
        ldr     x2, [x19, #CTX_BUF_BATT]
        add     x2, x2, x21, lsl #8
        str     x2, [sp, #AP_OBASE]
        ldr     x3, [x19, #CTX_MAX_SEQ]
        lsl     x4, x3, #2
        str     x4, [sp, #AP_RSTR]
        ldr     x5, [x19, #CTX_N_HEADS]
        mul     x5, x5, x4
        str     x5, [sp, #AP_SSTR]
        ldr     x6, [x19, #CTX_BUF_BSCR]
        madd    x6, x21, x4, x6
        str     x6, [sp, #AP_SBASE]
.Ltri_kv:                               // x21 = h, x3 = max_seq
        ldr     x6, [x19, #CTX_HEAD_DIM]
        mul     x6, x6, x3              // x3 = max_seq
        ADR_L   x9, g_kv16
        ldr     x10, [x9]
        str     x10, [sp, #AP_KV16]
        mov     x11, #2
        sub     x11, x11, x10
        lsl     x6, x6, x11             // bytes of one kv head (f32, f16)
        mov     x11, #8                 // cache rows of 256 bytes, f16 128
        sub     x11, x11, x10
        str     x11, [sp, #AP_RSH]
        ADR_L   x9, tp_gqa
        ldr     w7, [x9]
        udiv    x7, x21, x7             // kv head
        mul     x6, x6, x7
        ADR_L   x9, tp_kv_base
        ldr     x7, [x9]
        add     x6, x6, x7
        ldr     x7, [x19, #CTX_BUF_K_CACHE]
        add     x26, x7, x6             // K rows of the kv head
        str     x26, [sp, #AP_KSRC]
        ldr     x7, [x19, #CTX_BUF_V_CACHE]
        add     x27, x7, x6             // V rows
        str     x27, [sp, #AP_VSRC]
        str     xzr, [sp, #AP_QRL]      // (no QSA: ap_cvt reads them in order)
        cbz     x10, 92f                // f16 cache: as in .Lap_kv
        ldr     x9, [sp, #AP_DEC]
        cbz     x9, 89f
        ADR_L   x9, ap3_scores4_h_pf
        str     x9, [sp, #AP_SCFN]
        ADR_L   x9, ap3_values_h_pf
        str     x9, [sp, #AP_VLFN]
        mov     x9, #2
        str     x9, [sp, #AP_KV16]
        b       92f
89:     ADR_L   x9, ap3_scores4
        str     x9, [sp, #AP_SCFN]
        ADR_L   x9, ap3_values
        str     x9, [sp, #AP_VLFN]
92:

        // scores: per chunk of positions, every token of the group
        str     xzr, [sp, #AP_C0]
1:      ldr     x0, [sp, #AP_C0]
        ldr     x1, [sp, #AP_NMAX]
        cmp     x0, x1
        b.hs    4f
        ldr     x2, [sp, #AP_C]
        add     x2, x0, x2
        cmp     x2, x1
        csel    x2, x2, x1, lo
        str     x2, [sp, #AP_C1]
        ldr     x9, [sp, #AP_PFL]       // on an A55: the next chunk of rows
        cbz     x9, 62f                 // into L2 meanwhile
        ldr     x9, [sp, #AP_C]
        add     x9, x2, x9
        cmp     x9, x1
        csel    x9, x9, x1, lo
        ldr     x12, [sp, #AP_KSRC]
        ldr     x13, [sp, #AP_RSH]
        lsl     x10, x2, x13
        add     x10, x12, x10
        lsl     x11, x9, x13
        add     x11, x12, x11
61:     cmp     x10, x11
        b.hs    62f
        prfm    pldl2keep, [x10]
        add     x10, x10, #64
        b       61b
62:     ldr     x9, [sp, #AP_KV16]      // f16 cache: the chunk's K rows as f32
        cmp     x9, #1
        b.ne    94f
        ldr     x0, [sp, #AP_KSRC]
        bl      ap_cvt
        mov     x26, x10
94:     ldr     x22, [sp, #AP_B0]
2:      ldr     x1, [sp, #AP_B1]
        cmp     x22, x1
        b.hs    3f
        bl      ap_token                // x1 = end of the chunk for token x22
        ldr     x0, [sp, #AP_C0]
        cmp     x0, x1
        b.hs    21f
        ldr     x9, [sp, #AP_QSTR]
        ldr     x10, [sp, #AP_QBASE]
        madd    x23, x22, x9, x10       // q of head h (h + 1, h + 2 at +256, +512)
        ldr     x4, [sp, #AP_RSTR]
        ldr     x9, [sp, #AP_SCFN]
        blr     x9                      // ap3_scores4: x0 = first position left
        mov     x20, x0                 // the rest: dot_f32 per head and position
        mov     x28, x1
23:     cmp     x20, x28
        b.hs    21f
        mov     x25, #0                 // head j
24:     ldr     x9, [sp, #AP_KV16]
        cmp     x9, #2
        b.eq    26f
        add     x1, x26, x20, lsl #8    // K row
        add     x0, x23, x25, lsl #8    // q of head h + j
        mov     x2, #64
        bl      dot_f32
        b       27f
26:     add     x1, x26, x20, lsl #7    // f16 K row (decode)
        add     x0, x23, x25, lsl #8
        mov     x2, #64
        bl      dot_f16
27:
        ADR_L   x9, tp_scale
        ldr     s1, [x9]
        fmul    s0, s0, s1
        ldr     x9, [sp, #AP_RSTR]
        madd    x9, x25, x9, x24        // score row of head h + j
        str     s0, [x9, x20, lsl #2]
        add     x25, x25, #1
        cmp     x25, #3
        b.lo    24b
        add     x20, x20, #1
        b       23b
21:     add     x22, x22, #1
        b       2b
3:      ldr     x0, [sp, #AP_C1]
        str     x0, [sp, #AP_C0]
        b       1b

4:      ldr     x22, [sp, #AP_B0]       // softmax of the three rows of every token
5:      ldr     x1, [sp, #AP_B1]
        cmp     x22, x1
        b.hs    6f
        mov     x25, #0
51:     ldr     x9, [sp, #AP_SSTR]
        ldr     x10, [sp, #AP_SBASE]
        madd    x0, x22, x9, x10
        ldr     x9, [sp, #AP_RSTR]
        madd    x0, x25, x9, x0
        ldr     x1, [sp, #AP_POS0]
        add     x1, x1, x22
        add     x1, x1, #1
        bl      softmax
        add     x25, x25, #1
        cmp     x25, #3
        b.lo    51b
        add     x22, x22, #1
        b       5b

6:      str     xzr, [sp, #AP_C0]       // outputs: per chunk, every token
7:      ldr     x0, [sp, #AP_C0]
        ldr     x1, [sp, #AP_NMAX]
        cmp     x0, x1
        b.hs    10f
        ldr     x2, [sp, #AP_C]
        add     x2, x0, x2
        cmp     x2, x1
        csel    x2, x2, x1, lo
        str     x2, [sp, #AP_C1]
        ldr     x9, [sp, #AP_PFL]       // on an A55: the next chunk of rows
        cbz     x9, 64f                 // into L2 meanwhile
        ldr     x9, [sp, #AP_C]
        add     x9, x2, x9
        cmp     x9, x1
        csel    x9, x9, x1, lo
        ldr     x12, [sp, #AP_VSRC]
        ldr     x13, [sp, #AP_RSH]
        lsl     x10, x2, x13
        add     x10, x12, x10
        lsl     x11, x9, x13
        add     x11, x12, x11
63:     cmp     x10, x11
        b.hs    64f
        prfm    pldl2keep, [x10]
        add     x10, x10, #64
        b       63b
64:     ldr     x9, [sp, #AP_KV16]      // f16 cache: the chunk's V rows as f32
        cmp     x9, #1
        b.ne    95f
        ldr     x0, [sp, #AP_VSRC]
        bl      ap_cvt
        mov     x27, x10
95:     ldr     x22, [sp, #AP_B0]
8:      ldr     x1, [sp, #AP_B1]
        cmp     x22, x1
        b.hs    9f
        bl      ap_token
        ldr     x0, [sp, #AP_C0]
        cmp     x0, x1
        b.hs    81f
        ldr     x9, [sp, #AP_OSTR]
        ldr     x10, [sp, #AP_OBASE]
        madd    x28, x22, x9, x10       // outputs of head h (h + 1, h + 2 at +256, +512)
        ldr     x4, [sp, #AP_RSTR]
        cmp     x0, #0
        cset    x2, eq                  // first chunk: sums start at zero
        ldr     x9, [sp, #AP_VLFN]
        blr     x9                      // ap3_values
81:     add     x22, x22, #1
        b       8b
9:      ldr     x0, [sp, #AP_C1]
        str     x0, [sp, #AP_C0]
        b       7b

10:     ldr     x9, [sp, #AP_DEC]       // decode: the outputs stay as they are
        cbnz    x9, 12f
        ldr     x22, [sp, #AP_B0]       // heads h .. h + 2 of every token into
11:     ldr     x1, [sp, #AP_B1]        // its q8b slot at element h * 64
        cmp     x22, x1
        b.hs    12f
        ldr     x9, [sp, #AP_OSTR]
        ldr     x10, [sp, #AP_OBASE]
        madd    x0, x22, x9, x10
        mov     x1, #192
        mov     x2, x22
        lsl     x3, x21, #6
        bl      quantize_x_slot
        add     x22, x22, #1
        b       11b
12:     ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #AP_SZ
        add     sp, sp, #(AP_SCR >> 12), lsl #12
        ret

        .macro  SC3_STEP o, a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, h=0
        .if \h                          // f16 K rows of 128 bytes, widened here
        ldr     q0, [x23, #(\o)]
        ldr     d4, [x10, #((\o) / 2)]
        ldr     q1, [x23, #(256 + \o)]
        ldr     d5, [x10, #(128 + (\o) / 2)]
        fcvtl   v4.4s, v4.4h
        ldr     q2, [x23, #(512 + \o)]
        fcvtl   v5.4s, v5.4h
        ldr     d6, [x10, #(256 + (\o) / 2)]
        fmla    \a00\().4s, v0.4s, v4.4s
        ldr     d7, [x10, #(384 + (\o) / 2)]
        fmla    \a10\().4s, v1.4s, v4.4s
        fcvtl   v6.4s, v6.4h
        fmla    \a01\().4s, v0.4s, v5.4s
        fcvtl   v7.4s, v7.4h
        fmla    \a11\().4s, v1.4s, v5.4s
        .else
        ldr     q0, [x23, #(\o)]       // q of heads h, h + 1, h + 2; K rows p .. p + 3
        ldr     q4, [x10, #(\o)]
        ldr     q1, [x23, #(256 + \o)]
        ldr     q5, [x10, #(256 + \o)]
        fmla    \a00\().4s, v0.4s, v4.4s
        ldr     q2, [x23, #(512 + \o)]
        fmla    \a10\().4s, v1.4s, v4.4s
        ldr     q6, [x10, #(512 + \o)]
        fmla    \a01\().4s, v0.4s, v5.4s
        ldr     q7, [x10, #(768 + \o)]
        fmla    \a11\().4s, v1.4s, v5.4s
        .endif
        fmla    \a20\().4s, v2.4s, v4.4s
        fmla    \a21\().4s, v2.4s, v5.4s
        fmla    \a02\().4s, v0.4s, v6.4s
        fmla    \a12\().4s, v1.4s, v6.4s
        fmla    \a22\().4s, v2.4s, v6.4s
        fmla    \a03\().4s, v0.4s, v7.4s
        fmla    \a13\().4s, v1.4s, v7.4s
        fmla    \a23\().4s, v2.4s, v7.4s
        .endm
        .macro  SC3_COL a, a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, h=0
        movi    \a00\().4s, #0
        movi    \a01\().4s, #0
        movi    \a02\().4s, #0
        movi    \a03\().4s, #0
        movi    \a10\().4s, #0
        movi    \a11\().4s, #0
        movi    \a12\().4s, #0
        movi    \a13\().4s, #0
        movi    \a20\().4s, #0
        movi    \a21\().4s, #0
        movi    \a22\().4s, #0
        movi    \a23\().4s, #0
        SC3_STEP (\a), \a00, \a01, \a02, \a03, \a10, \a11, \a12, \a13, \a20, \a21, \a22, \a23, \h
        SC3_STEP (64 + \a), \a00, \a01, \a02, \a03, \a10, \a11, \a12, \a13, \a20, \a21, \a22, \a23, \h
        SC3_STEP (128 + \a), \a00, \a01, \a02, \a03, \a10, \a11, \a12, \a13, \a20, \a21, \a22, \a23, \h
        SC3_STEP (192 + \a), \a00, \a01, \a02, \a03, \a10, \a11, \a12, \a13, \a20, \a21, \a22, \a23, \h
        .endm
        .macro  SC3_ADD                 // v20-v31 += v8-v19
        fadd    v20.4s, v20.4s, v8.4s
        fadd    v21.4s, v21.4s, v9.4s
        fadd    v22.4s, v22.4s, v10.4s
        fadd    v23.4s, v23.4s, v11.4s
        fadd    v24.4s, v24.4s, v12.4s
        fadd    v25.4s, v25.4s, v13.4s
        fadd    v26.4s, v26.4s, v14.4s
        fadd    v27.4s, v27.4s, v15.4s
        fadd    v28.4s, v28.4s, v16.4s
        fadd    v29.4s, v29.4s, v17.4s
        fadd    v30.4s, v30.4s, v18.4s
        fadd    v31.4s, v31.4s, v19.4s
        .endm
// ap3_scores4: scores of token x22 of attn_tri_item for heads h .. h + 2 (q
// rows x23, x23 + 256, x23 + 512) in tiles of four positions from x0 on
// while all four lie below x1: 12 dot products of 64 floats per tile, their
// four accumulator columns (as in dot_f32) computed one after the other,
// columns 0 and 1 in v20-v31 and v8-v19, (a0 + a1) on the stack while 2 and 3
// run, then (a0 + a1) + (a2 + a3) as dot_f32 adds them. Scores go to rows x24,
// x25 and x25 + x4. K rows x26, 256 bytes each. Returns x0 = the first
// position not done. Leaf, clobbers x9-x12, v0-v31.
        .macro  AP3_SCORES4 pf, h=0
        sub     sp, sp, #192
        add     x12, x25, x4            // score row of head h + 2
        ADR_L   x9, tp_scale
        ldr     w11, [x9]
1:      add     x9, x0, #4
        cmp     x9, x1
        b.hi    9f
        add     x10, x26, x0, lsl #(8 - \h)    // K rows p .. p + 3
        .if \pf && \h                   // the four f16 rows ATT_DEC_KPF bytes ahead
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 0)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 64)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 128)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 192)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 256)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 320)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 384)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 448)]
        .endif
        .if \pf && !\h                  // the four rows ATT_DEC_KPF bytes ahead
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 0)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 64)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 128)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 192)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 256)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 320)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 384)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 448)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 512)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 576)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 640)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 704)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 768)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 832)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 896)]
        prfm    pldl2keep, [x10, #(ATT_DEC_KPF + 960)]
        .endif
        SC3_COL 0, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, \h
        SC3_COL 16, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, \h
        SC3_ADD                         // a0 + a1
        stp     q20, q21, [sp, #0]
        stp     q22, q23, [sp, #32]
        stp     q24, q25, [sp, #64]
        stp     q26, q27, [sp, #96]
        stp     q28, q29, [sp, #128]
        stp     q30, q31, [sp, #160]
        SC3_COL 32, v20, v21, v22, v23, v24, v25, v26, v27, v28, v29, v30, v31, \h
        SC3_COL 48, v8, v9, v10, v11, v12, v13, v14, v15, v16, v17, v18, v19, \h
        SC3_ADD                         // a2 + a3
        ldp     q8, q9, [sp, #0]
        ldp     q10, q11, [sp, #32]
        ldp     q12, q13, [sp, #64]
        ldp     q14, q15, [sp, #96]
        ldp     q16, q17, [sp, #128]
        ldp     q18, q19, [sp, #160]
        SC3_ADD                         // (a2 + a3) + (a0 + a1)
        faddp   v20.4s, v20.4s, v21.4s  // per head: positions p .. p + 3
        faddp   v22.4s, v22.4s, v23.4s
        faddp   v20.4s, v20.4s, v22.4s
        faddp   v24.4s, v24.4s, v25.4s
        faddp   v26.4s, v26.4s, v27.4s
        faddp   v24.4s, v24.4s, v26.4s
        faddp   v28.4s, v28.4s, v29.4s
        faddp   v30.4s, v30.4s, v31.4s
        faddp   v28.4s, v28.4s, v30.4s
        dup     v0.4s, w11
        fmul    v20.4s, v20.4s, v0.4s
        fmul    v24.4s, v24.4s, v0.4s
        fmul    v28.4s, v28.4s, v0.4s
        lsl     x9, x0, #2
        str     q20, [x24, x9]
        str     q24, [x25, x9]
        str     q28, [x12, x9]
        add     x0, x0, #4
        b       1b
9:      add     sp, sp, #192
        ret
        .endm
ap3_scores4:
        AP3_SCORES4 0
ap3_scores4_pf:                         // decode on the A76: with prefetch
        AP3_SCORES4 1
ap3_scores4_h_pf:                       // decode, f16 cache (as ap_scores_h_pf)
        AP3_SCORES4 1, 1

// ap3_values: outputs of heads h .. h + 2 at x28, x28 + 256, x28 + 512 over
// positions x0 .. x1 - 1 of the V rows x27 (256 bytes each) with the weights
// in rows x24, x25 and x25 + x4; the sums start at zero if x2 != 0, else at
// the stored outputs. Four blocks of 16 outputs per head. Leaf, clobbers
// x9-x15, x20, v0-v3, v8-v10, v20-v31.
        .macro  AP3_VALUES pf, h=0
        add     x12, x25, x4            // weights of head h + 2
        mov     x20, #0
5:      add     x9, x28, x20
        cbz     x2, 51f
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        movi    v28.4s, #0
        movi    v29.4s, #0
        movi    v30.4s, #0
        movi    v31.4s, #0
        b       52f
51:     ldp     q20, q21, [x9]          // sums of the previous chunks
        ldp     q22, q23, [x9, #32]
        ldp     q24, q25, [x9, #256]
        ldp     q26, q27, [x9, #288]
        ldp     q28, q29, [x9, #512]
        ldp     q30, q31, [x9, #544]
52:
        .if \h
        add     x10, x27, x20, lsr #1   // f16: 32 bytes per block of 16
        add     x10, x10, x0, lsl #7    // V row t0, this block
        .else
        add     x10, x27, x20
        add     x10, x10, x0, lsl #8    // V row t0, this block
        .endif
        add     x11, x24, x0, lsl #2    // weights of t0
        add     x14, x25, x0, lsl #2
        add     x15, x12, x0, lsl #2
        sub     x13, x1, x0
6:      ldr     s8, [x11], #4
        ldr     s9, [x14], #4
        ldr     s10, [x15], #4
        .if \h
        .if \pf                         // this block of the row ATT_DEC_VPF rows ahead
        prfm    pldl2keep, [x10, #(ATT_DEC_VPF * 128)]
        .endif
        ldp     q0, q2, [x10]           // values 0-7 in v0, 8-15 in v2
        add     x10, x10, #128
        fcvtl2  v1.4s, v0.8h
        fcvtl   v0.4s, v0.4h
        fcvtl2  v3.4s, v2.8h
        fcvtl   v2.4s, v2.4h
        .else
        .if \pf                         // this block of the row ATT_DEC_VPF rows ahead
        prfm    pldl2keep, [x10, #(ATT_DEC_VPF * 256)]
        .endif
        ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        add     x10, x10, #256
        .endif
        fmla    v20.4s, v0.4s, v8.s[0]
        fmla    v24.4s, v0.4s, v9.s[0]
        fmla    v28.4s, v0.4s, v10.s[0]
        fmla    v21.4s, v1.4s, v8.s[0]
        fmla    v25.4s, v1.4s, v9.s[0]
        fmla    v29.4s, v1.4s, v10.s[0]
        fmla    v22.4s, v2.4s, v8.s[0]
        fmla    v26.4s, v2.4s, v9.s[0]
        fmla    v30.4s, v2.4s, v10.s[0]
        fmla    v23.4s, v3.4s, v8.s[0]
        fmla    v27.4s, v3.4s, v9.s[0]
        fmla    v31.4s, v3.4s, v10.s[0]
        subs    x13, x13, #1
        b.ne    6b
        stp     q20, q21, [x9]
        stp     q22, q23, [x9, #32]
        stp     q24, q25, [x9, #256]
        stp     q26, q27, [x9, #288]
        stp     q28, q29, [x9, #512]
        stp     q30, q31, [x9, #544]
        add     x20, x20, #64
        cmp     x20, #256
        b.lo    5b
        ret
        .endm
        .section .rodata
msg_npu_err: .asciz "error: the NPU job failed\n"
msg_ovl:  .asciz "[asm-llm] overlay: "
msg_ovl2: .asciz " MiB of pages over the model file's\n"
msg_lmh_1: .asciz "[asm-llm] mtp    : the LM head's rows from the file, no copy of its "
msg_lmh_2: .asciz " MiB\n"
proj_dims:                              // CTX offsets of M and K of q .. down
        .byte   CTX_Q_DIM, CTX_DIM, CTX_KV_DIM, CTX_DIM, CTX_KV_DIM, CTX_DIM
        .byte   CTX_DIM, CTX_Q_DIM, CTX_HIDDEN_DIM, CTX_DIM, CTX_HIDDEN_DIM, CTX_DIM
        .byte   CTX_DIM, CTX_HIDDEN_DIM
        .text
ap3_values:
        AP3_VALUES 0
ap3_values_pf:                          // decode: with prefetch
        AP3_VALUES 1
ap3_values_h_pf:                        // decode, f16 cache
        AP3_VALUES 1, 1

        .data
        .balign 8
g_batch_cap: .quad MAX_BATCH            // tokens of the pass buffers (main.s)
        .bss
        .balign 64
g_ctx:  .skip   CTX_SIZE
        .balign 8
fb_t0:    .skip 8                       // first token of the items with the NPU (0, or
                                        // a half of a pipelined pass), tp_ab_b tokens
fbp_n:    .skip 32                      // pipelined pass: tokens, first token of each half
fb_norm:  .skip 8                       // RMSNorm weights of norm_item
fb_res:   .skip 8                       // 1 = norm_item adds the residual first
fb_post:  .skip 8                       // 1 = npu_norm_item writes f32 rows of BXB
fb_qnorm: .skip 8                       // QK-norm weights of qkv_item
fb_knorm: .skip 8
fb_w:     .skip 8                       // repacked weights of the matmul items
fb_o:     .skip 8                       // output of mm_item
fb_rows:  .skip 8                       // rows per mm_item chunk
fb_m:     .skip 8                       // rows of the matrix
        .balign 8
ap_prep:  .skip 8                       // 1 = attn_pair_dec runs ap_decode_prep first
ap_qnorm: .skip 8                       // QK-norm weights of the layer (decode)
ap_knorm: .skip 8
ap_qsrc:  .skip 8                       // v6 prefill: q of token t at ap_qsrc +
ap_qrow:  .skip 8                       // t * ap_qrow when ap_qsrc != 0 (attn_pair_item)
ap_stamp: .skip 4                       // decode layers run through attn_pair_dec
        .balign 8
ak_n:     .skip 24                      // attn_kv_dec: rows, their list (0: the
                                        // cache in order), blocks of a kv head
        .balign 4
kv_ready: .skip 4 * 128                 // per kv head: ap_stamp once its K/V rows are in
fb_k:     .skip 8                       // K of the matrix
fb_taps:  .skip 8                       // LFM2 convolution kernel of conv_item
fb_hist:  .skip 8                       // its history planes
g_kv_off: .skip 8 * MAX_LAYERS          // KV cache byte offset of each layer
g_proj_off: .skip 8 * 7                 // q, k, v, o, gate, up, down: offset in a layer
g_router_off: .skip 8                   // experts (.asmbin v5): the router's offset
g_emb_rs: .skip 8                       // row stride of the embedding
g_ovl_path: .skip 8                     // --overlay: the file, set before model_init
g_ovl_sum: .skip 8                      // and the CRC-32 of its table
g_wt:     .skip 4 * 7                   // their weight types (0 Q8_0, 1 Q4_0, 2 Q4_K)
g_kv16:   .skip 8                       // 1: K/V cache in f16 (--kv f16), set before model_init
g_emb_wt: .skip 4                       // the embedding's
g_q4_on:  .skip 4                       // the model has Q4 weights
g_lmh_wt: .skip 4                       // the LM head's weight type
        .balign 8
g_lmh_kt: .skip 8                       // its kernels in gemv_kernels (g_ktab)
g_lmh_late: .skip 8                     // 1: no copy of it (lmh_settle)
g_lmh_lazy: .skip 8                     // 1: nor all of it read at the start
g_lmh_off: .skip 8                      // file offset of an untied LM head (0 = tied)
g_lmh_ptr: .skip 8                      // the LM head (the embedding when tied)
