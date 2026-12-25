// ============================================================================
// q35.s — Qwen3.5/3.6 with experts (.asmbin v6, scripts/export_gguf_q35.py):
// the layers of Gated DeltaNet, the output gate and the partial RoPE of the
// full attention layers, and the shared expert beside the mixture of experts.
//
// Gated DeltaNet, per token (as Hugging Face's Qwen3_5Moe and llama.cpp run
// it): the fused projection gives q, k, v (the convolution's channels) and
// z; a causal depthwise convolution of 4 taps and SiLU run over the
// channels; q and k are L2-normalized per head, q scaled by 1/sqrt(128);
// beta = sigmoid(b), g = A softplus(a + dt_bias) from two F32 rows per value
// head. Each value head j keeps a state S (128 x 128, f32, rows of the key
// dims) and reads key head j mod (key heads) (the GGUF's order of the value
// heads): S <- exp(g) S; delta = (v - S^T k) beta; S <- S + k delta^T; the
// output is S^T q, then RMSNorm of the head times its weight and silu(z).
// The state is read and written once per token: by blocks of 32 columns,
// whose 16 KiB stay in the core's cache between the two passes (S^T k and
// S^T q from the old state, then the update; o = exp(g) S^T q + delta k.q).
// ============================================================================
        .include "constants.s"

        .equ    DP_S, 0
        .equ    DP_Q, 8
        .equ    DP_K, 16
        .equ    DP_V, 24
        .equ    DP_Z, 32
        .equ    DP_OUT, 40
        .equ    DP_NW, 48
        .equ    DP_NKH, 56
        .equ    QP_S, 0                         // q35_prefill's layer and pass (qp)
        .equ    QP_DNB, 8
        .equ    QP_B, 16
        .equ    QP_POS0, 24
        .equ    QP_ROW, 32
        .equ    QP_M, 40
        .equ    QP_BA, 48
        .equ    QP_CONV, 56
        .equ    QP_QN, 64
        .equ    QP_KN, 72
        .equ    QP_SHG, 80
        .equ    QP_GATE, 88
        .equ    QP_NKH, 96
        .equ    QP_DTA, 104                     // the layer's dt bias and A
        .equ    QP_UD, 112                      // q35_rows_item: rows, their
        .equ    QP_US, 120                      // stride in bytes, their values
        .equ    QP_UM, 128
        .equ    QP_PD, 136                      // q35_pack_item: the same
        .equ    QP_PS, 144
        .equ    QP_PK, 152
        .equ    QP_BA16, 160                    // b, a's BF16 rows (q4_rows_bf16), or 0
        .equ    QP_GR, 168                      // q35_grp_item: 1: q35_rows_item first,
        .equ    QP_GF1, 176                     // then per token the item QP_GF1 and
        .equ    QP_GF2, 184                     // QP_GF2 (0: none)
        .equ    QP_MI, 192                      // q35_mnp_item: its parts
        .equ    SNP_SHIFT, 18                   // q35_snap: chunks of the DeltaNet slots
        .equ    SNP_CHUNK, 1 << SNP_SHIFT       // for the pool (q35_snap_item)

        .text
        .global q35_validate, dn_step, dn_alloc, q35_gate, q35_rope, q35_shared
        .global g_dn_off, rope_any, q35_prefill, q35_snap, q35_snap_bytes, snp_copy
        .global g_dn_bytes, dn_delta, snp_nodn, dn_dlt, q35_snap_slots, q35_cut
        .global dn_pend, dn_hsrc, dn_rbuf, q35_dn_flush, dnr_bytes, qp_g1
        .global dnb_head_item, qp_gates, dn_gnorm

        .macro  SET_KTAB0 idx           // the kernels of a dense matrix (WTI_*: g_wt,
        ADR_L   x9, g_wt                // all 0, Q8_0, in v6)
        ldr     w10, [x9, #(4 * \idx)]
        mov     x9, #40
        mul     x10, x10, x9
        ADR_L   x9, g_ktab
        str     x10, [x9]
        .endm
        .macro  QP_DNBA                 // q35_prefill: DeltaNet's b and a of the
        ldr     x0, [x27, #D_DTA]       // pass's tokens from their rows of
        add     x0, x0, x22             // buf_bxb (dnb_ba_item), and the gates
        str     x0, [x28, #QP_DTA]      // from them (dnb_gates_item): the
        ADR_L   x0, dnb_ba_item         // steps of the layer that need not
        mov     x1, x26                 // the fused projection; few tokens
        cmp     x26, #MOE_SMALL         // (--mtp-spec): 4 rows an item
        b.hi    98f
        ADR_L   x0, dnb_bas_item
        ldr     x1, [x19, #CTX_NVH]
        lsr     x1, x1, #1
98:     bl      tp_for
        ADR_L   x0, dnb_gates_item
        mov     x1, x26
        bl      tp_for
        .endm

// uint32 q35_validate(const void *hdr x0, uint64 size x1) -> w0 = 0, or 1:
// the fields of an .asmbin v6 after moe_validate: the shapes the kernels
// below assume (key and value head dims 128, 4 taps, value heads even and a
// multiple of the key heads, x 128 = n_heads x head_dim, the rotary dims
// a multiple of 8 up to head_dim, the shared expert a multiple of 32 within
// the MLP buffers), each layer's descriptor (kind 0 or 1, its tensors
// 64-byte aligned and inside the file); into g_ctx (CTX_IS_HYB = 1), the
// chat tokens into g_chat, the tokenizer flags into g_tok_marks. Leaf.
q35_validate:
        cmp     x1, #256
        b.lo    9f
        ldr     w2, [x0, #HDR6_KD]
        cmp     w2, #128
        b.ne    9f
        ldr     w2, [x0, #HDR6_VD]
        cmp     w2, #128
        b.ne    9f
        ldr     w2, [x0, #HDR6_TAPS]
        cmp     w2, #4
        b.ne    9f
        ldr     w2, [x0, #HDR6_NKH]
        ldr     w3, [x0, #HDR6_NVH]
        cbz     w2, 9f
        cbz     w3, 9f
        tbnz    w3, #0, 9f                      // (b/a: 4 rows an item, 2 a head)
        cmp     w3, #64
        b.hi    9f
        udiv    w4, w3, w2
        msub    w4, w4, w2, w3
        cbnz    w4, 9f
        ldr     w4, [x0, #HDR_N_HEADS]
        ldr     w5, [x0, #HDR_HEAD_DIM]
        mul     w4, w4, w5
        lsl     w6, w3, #7
        cmp     w4, w6                          // value dims = q dims
        b.ne    9f
        ldr     w6, [x0, #HDR6_ROT]
        cbz     w6, 9f
        tst     w6, #7
        b.ne    9f
        cmp     w6, w5
        b.hi    9f
        ldr     w6, [x0, #HDR6_SH_DIM]
        cbz     w6, 9f
        tst     w6, #31
        b.ne    9f
        ldr     w7, [x0, #HDR_HIDDEN_DIM]
        cmp     w6, w7
        b.hi    9f
        // descriptors: x2 = pointer, x3 = layers left
        ldr     x2, [x0, #HDR_OFF_LAYERS]
        ldr     x3, [x0, #HDR_LAYER_STRIDE]
        cmp     x3, #DESC_SZ
        b.ne    9f
        ldr     w3, [x0, #HDR_N_LAYERS]
        mov     x4, #DESC_SZ
        madd    x4, x3, x4, x2
        cmp     x4, x1
        b.hi    9f
        add     x2, x2, x0
        ldr     w14, [x0, #HDR_VERSION]         // v7: no input and post-attention
        cmp     w14, #ASMBIN_VERSION_V7         // norms (fields 1, 2: the hyper-
        mov     x14, #0x2D0                     // connections of q4.s instead)
        mov     x15, #0x2D6
        csel    x14, x15, x14, eq
1:      cbz     x3, 8f
        ldr     x4, [x2, #D_KIND]
        cmp     x4, #1
        b.hi    9f
        mov     x5, #8                          // fields 1 .. 13
2:      ldr     x6, [x2, x5]
        lsr     x7, x5, #3                      // 0 = none: the k norm, b/a, the
        mov     x8, x14                         // taps, dt/A (fields 4, 6, 7, 9)
        lsr     x8, x8, x7                      // may be absent
        tbz     x8, #0, 3f
        cbz     x6, 4f
3:      cbz     x6, 9f
        tst     x6, #63
        b.ne    9f
        cmp     x6, x1
        b.hs    9f
4:      add     x5, x5, #8
        cmp     x5, #D_SHG
        b.ls    2b
        cbnz    x4, 5f                          // DeltaNet: all four present
        ldr     x6, [x2, #D_BA]
        cbz     x6, 9f
        ldr     x6, [x2, #D_CONV]
        cbz     x6, 9f
        ldr     x6, [x2, #D_DTA]
        cbz     x6, 9f
        b       6f
5:      ldr     x6, [x2, #D_KN]                 // attention: the k norm
        cbz     x6, 9f
6:      // the large matrices inside the file: the fused projection
        ldr     w6, [x0, #HDR_DIM]
        add     x7, x6, x6, lsr #4              // Q8_0 row bytes of dim
        ldr     w8, [x0, #HDR_N_HEADS]
        ldr     w9, [x0, #HDR_HEAD_DIM]
        mul     w8, w8, w9                      // q_dim
        ldr     w9, [x0, #HDR_N_KV_HEADS]
        ldr     w10, [x0, #HDR_HEAD_DIM]
        mul     w9, w9, w10                     // kv_dim
        add     w10, w8, w9
        lsl     w10, w10, #1                    // attention: 2 q_dim + 2 kv_dim rows
        cbnz    x4, 7f
        ldr     w10, [x0, #HDR6_NKH]            // DeltaNet: 2 nkh 128 + 2 nvh 128
        ldr     w11, [x0, #HDR6_NVH]
        add     w10, w10, w11
        lsl     w10, w10, #8
7:      ldr     x11, [x2, #D_PROJ]
        madd    x11, x10, x7, x11
        cmp     x11, x1
        b.hi    9f
        add     x11, x8, x8, lsr #4             // o: dim rows of q_dim
        ldr     x12, [x2, #D_O]
        madd    x11, x11, x6, x12
        cmp     x11, x1
        b.hi    9f
        ldr     w11, [x0, #HDR6_SH_DIM]         // shared gate/up and down
        lsl     x12, x11, #1
        ldr     x13, [x2, #D_SHGU]
        madd    x12, x12, x7, x13
        cmp     x12, x1
        b.hi    9f
        add     x12, x11, x11, lsr #4
        ldr     x13, [x2, #D_SHD]
        madd    x12, x12, x6, x13
        cmp     x12, x1
        b.hi    9f
        add     x2, x2, #DESC_SZ
        sub     x3, x3, #1
        b       1b
8:      ADR_L   x10, g_ctx
        mov     x11, #1
        str     x11, [x10, #CTX_IS_HYB]
        .irp    f, ROT, SH_DIM, NKH, NVH, KD, VD, TAPS
        ldr     w11, [x0, #HDR6_\f]
        str     x11, [x10, #CTX_\f]
        .endr
        ADR_L   x10, g_chat
        add     x11, x0, #HDR6_CHAT
        ldp     q0, q1, [x11]
        stp     q0, q1, [x10]
        ldr     w11, [x0, #HDR6_TOKF]
        and     w11, w11, #1
        ADR_L   x10, g_tok_marks
        str     w11, [x10]
        mov     w0, #0
        ret
9:      mov     w0, #1
        ret

// uint64 dn_alloc(uint64 offset x0) -> x0 = the next free offset: the
// DeltaNet slots of the arena from offset x0 on (g_dn_off[l] for every layer
// of kind 0, relative to CTX_BUF_DN); each slot holds the state of the value
// heads (nvh x 128 x 128 f32) and the convolution's history (3 planes of the
// channels); their bytes in g_dn_bytes. Called by model_init with CTX_BUF_DN
// = x0.
dn_alloc:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_NVH]
        lsl     x10, x10, #16                   // states: nvh x 64 KiB
        ldr     x11, [x9, #CTX_NKH]
        ldr     x12, [x9, #CTX_NVH]
        add     x11, x12, x11, lsl #1
        lsl     x11, x11, #7                    // channels: 2 nkh 128 + nvh 128
        add     x11, x11, x11, lsl #1
        add     x10, x10, x11, lsl #2           // + 3 history planes
        add     x10, x10, #63
        and     x10, x10, #~63
        ldr     x11, [x9, #CTX_N_LAYERS]
        ldr     x12, [x9, #CTX_LAYERS_PTR]
        ADR_L   x13, g_dn_off
        mov     x14, #0                         // layer
        mov     x15, x0                         // start of the slots
        mov     x16, #0                         // offset of the next slot
1:      cmp     x14, x11
        b.hs    2f
        str     x16, [x13, x14, lsl #3]
        ldr     x17, [x12, #D_KIND]
        cbnz    x17, 3f
        add     x16, x16, x10
3:      add     x12, x12, #DESC_SZ
        add     x14, x14, #1
        b       1b
2:      ADR_L   x9, g_dn_bytes
        str     x16, [x9]
        add     x0, x15, x16
        ret

// void dn_step(uint64 l x0, const uint64 *desc x1): DeltaNet layer l for the
// token at tp_pos (transformer_forward): buf_xb in, the heads' gated outputs
// [nvh][128] into buf_att_out (the output projection follows there). At
// position 0 the layer's state and history are zeroed first.
        .equ DS_SZ,     112
dn_step:
        stp     x29, x30, [sp, #-DS_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #96]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        ldr     x22, [x19, #CTX_MMAP_BASE]
        ADR_L   x9, g_dn_off
        ldr     x23, [x9, x20, lsl #3]
        ldr     x9, [x19, #CTX_BUF_DN]
        add     x23, x23, x9                    // the layer's slot: states, history
        ldr     x24, [x19, #CTX_NKH]
        lsl     x24, x24, #9                    // bytes of q (= of k): nkh 128 f32
        ldr     x25, [x19, #CTX_NVH]            // value heads
        ldr     x26, [x19, #CTX_BUF_Q]          // q | k | v | z
        mov     x0, x20                         // what --mtp-spec's last pass
        bl      dnp_layer                       // left to do
        ADR_L   x9, tp_pos
        ldr     x9, [x9]
        cbnz    x9, 2f
        mov     x0, x23                         // position 0: zero the slot
        lsl     x1, x25, #16
        add     x2, x25, x24, lsr #8            // channels / 128
        lsl     x2, x2, #7
        add     x2, x2, x2, lsl #1
        add     x1, x1, x2, lsl #2
        movi    v0.4s, #0
1:      stp     q0, q0, [x0], #32
        subs    x1, x1, #32
        b.hi    1b
2:      // the fused projection: q, k, v (2 nkh + nvh heads of 128) and z (nvh)
        ldr     x0, [x21, #D_PROJ]
        add     x0, x0, x22
        ldr     x1, [x19, #CTX_BUF_XB]
        mov     x2, x26
        lsl     x3, x25, #1                     // rows: 2 nkh 128 + 2 nvh 128
        add     x3, x3, x24, lsr #8
        lsl     x3, x3, #7
        ldr     x4, [x19, #CTX_DIM]
        SET_KTAB0 WTI_PROJ
        bl      tp_matmul
        MPROF   25                              // decode: the fused projection
        // b and a: 2 nvh rows of dim (F32, or BF16 from q4_rows_bf16), four
        // rows an item of the pool (dn_ba_item)
        ldr     x10, [x21, #D_BA]
        add     x10, x10, x22
        mov     x11, #0
        R16     x12, x20, R16_BA, x9
        cbz     x12, 3f
        mov     x10, x12
        mov     x11, #1
3:      ADR_L   x9, dn_bap
        stp     x10, x11, [x9]
        ADR_L   x0, dn_ba_item
        lsl     x1, x25, #1
        add     x1, x1, #3
        lsr     x1, x1, #2
        bl      tp_for
        MPROF   26                              // decode: b and a
        // the convolution over the channels, in place, and its history, then
        // the L2 norms of q (scaled by 1/sqrt(128)) and k: a block of 128
        // channels an item of the pool (dn_conv_item)
        ADR_L   x9, dn_cvp
        ldr     x2, [x19, #CTX_NVH]
        lsl     x1, x2, #16
        add     x1, x1, x23                     // history after the states
        stp     x26, x1, [x9]
        ldr     x2, [x21, #D_CONV]
        add     x2, x2, x22
        add     x3, x25, x24, lsr #8
        lsl     x3, x3, #7                      // channels: 2 nkh 128 + nvh 128
        lsl     x4, x3, #2
        stp     x2, x4, [x9, #16]
        lsr     x5, x24, #9
        str     x5, [x9, #32]
        ADR_L   x0, dn_conv_item
        lsr     x1, x3, #7
        bl      tp_for
        // the gates: beta = sigmoid(b), decay = exp(A softplus(a + dt))
        ADR_L   x0, dn_ba
        ldr     x1, [x21, #D_DTA]
        add     x1, x1, x22
        ADR_L   x2, dn_beta
        ADR_L   x3, dn_decay
        mov     x4, x25
        bl      dn_gates
        MPROF   27                              // decode: conv, norms, gates
6:      // the heads, a job of the pool
        ADR_L   x9, dn_par
        str     x23, [x9, #DP_S]
        str     x26, [x9, #DP_Q]
        add     x0, x26, x24
        str     x0, [x9, #DP_K]
        add     x0, x0, x24
        str     x0, [x9, #DP_V]
        add     x0, x0, x25, lsl #9
        str     x0, [x9, #DP_Z]
        ldr     x0, [x19, #CTX_BUF_ATT_OUT]
        str     x0, [x9, #DP_OUT]
        ldr     x0, [x21, #D_QN]
        add     x0, x0, x22
        str     x0, [x9, #DP_NW]
        lsr     x0, x24, #9
        str     x0, [x9, #DP_NKH]
        ADR_L   x0, dn_head_item
        mov     x1, x25
        bl      tp_for
        ldp     d8, d9, [sp, #96]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #DS_SZ
        ret

// void dn_ba_item(uint64 i x0): b and a rows 4 i .. 4 i + 3 for buf_xb into
// dn_ba (dn_step), from the layer's rows at dn_bap: F32 by moe_dot4, or BF16
// (q4_rows_bf16) by moe_dot4_bf16, bit for bit the same.
dn_ba_item:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, dn_bap
        ldp     x10, x11, [x9]                  // the rows, 1: BF16
        ADR_L   x12, g_ctx
        ldr     x5, [x12, #CTX_DIM]
        lsl     x13, x5, #2
        lsr     x13, x13, x11                   // bytes of a row
        lsl     x14, x0, #2
        mul     x14, x14, x13
        add     x1, x10, x14
        add     x2, x1, x13
        add     x3, x2, x13
        add     x4, x3, x13
        ADR_L   x6, dn_ba
        add     x6, x6, x0, lsl #4
        mov     x7, #4
        ldr     x0, [x12, #CTX_BUF_XB]
        cbnz    x11, 1f
        bl      moe_dot4
        ldp     x29, x30, [sp], #16
        ret
1:      bl      moe_dot4_bf16
        ldp     x29, x30, [sp], #16
        ret

// void dn_conv_item(uint64 i x0): dn_conv of channels 128 i .. 128 i + 127
// (dn_cvp: x, the history, the taps, plane bytes, nkh), then, in a block of
// q or k, its head's L2 norm (dn_l2norm; q scaled by 1/sqrt(128)): each
// channel and head as dn_step ran them, bit for bit.
dn_conv_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADR_L   x20, dn_cvp
        lsl     x9, x19, #9                     // the block's byte offset
        ldp     x0, x1, [x20]
        add     x0, x0, x9
        add     x1, x1, x9
        ldp     x2, x4, [x20, #16]
        add     x2, x2, x9
        mov     x3, #128
        bl      dn_conv
        ldr     x9, [x20, #32]                  // nkh
        cmp     x19, x9, lsl #1
        b.hs    9f                              // v: no norm
        ldr     x0, [x20]
        add     x0, x0, x19, lsl #9
        mov     x1, #1
        fmov    s0, #1.0                        // k
        cmp     x19, x9
        b.hs    1f
        ADR_L   x10, dn_consts
        ldr     s0, [x10]                       // q: 1/sqrt(128)
1:      bl      dn_l2norm
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void dn_gates(const float *ba x0, const float *dta x1, float *beta x2,
// float *decay x3, uint64 nvh x4): per value head h, from b = ba[h], a =
// ba[nvh + h], dt = dta[h], A = dta[nvh + h]: beta[h] = sigmoid(b), decay[h]
// = exp(A softplus(a + dt)) (softplus with the threshold 20 of torch), in
// double precision.
dn_gates:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     d8, [sp, #64]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
        mov     x24, #0
1:      cmp     x24, x23
        b.hs    3f
        ldr     s0, [x19, x24, lsl #2]          // b
        fcvt    d0, s0
        fneg    d0, d0
        ADR_L   x9, dn_consts
        ldr     d1, [x9, #24]                   // 700
        fmin    d0, d0, d1
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fdiv    d0, d1, d0
        fcvt    s0, d0
        str     s0, [x21, x24, lsl #2]
        add     x9, x19, x23, lsl #2
        ldr     s0, [x9, x24, lsl #2]           // a
        ldr     s1, [x20, x24, lsl #2]          // dt
        fadd    s0, s0, s1
        fcvt    d8, s0
        fmov    d1, #20.0
        fcmp    d8, d1
        b.gt    2f
        ADR_L   x9, dn_consts
        ldr     d1, [x9, #8]                    // -700
        fmax    d0, d8, d1
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        bl      log_f64
        fmov    d8, d0
2:      add     x9, x20, x23, lsl #2
        ldr     s0, [x9, x24, lsl #2]           // A
        fcvt    d0, s0
        fmul    d0, d0, d8                      // g
        ADR_L   x9, dn_consts
        ldr     d1, [x9, #8]
        fmax    d0, d0, d1
        bl      exp_f64
        fcvt    s0, d0
        str     s0, [x22, x24, lsl #2]
        add     x24, x24, #1
        b       1b
3:      ldr     d8, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void dn_conv(float *x x0, float *hist x1, const float *taps x2, uint64 n x3,
// uint64 plane x4): x[c] = silu(t0 h0 + t1 h1 + t2 h2 + t3 x) for n channels
// (a multiple of 4), the taps tap-major [4][channels], the history planes h0
// (oldest) .. h2 [3][channels], plane = channels * 4 bytes apart; then h0 <-
// h1, h1 <- h2, h2 <- x (before the update). Leaf, clobbers x0-x9, v0-v31.
dn_conv:
        EXP_CONSTS
        add     x5, x1, x4                      // h1
        add     x6, x5, x4                      // h2
        add     x7, x2, x4                      // t1
        add     x8, x7, x4                      // t2
        add     x4, x8, x4                      // t3
1:      ldr     q16, [x1]                       // h0
        ldr     q17, [x5]                       // h1
        ldr     q18, [x6]                       // h2
        ldr     q19, [x0]                       // x
        ldr     q0, [x2], #16
        ldr     q1, [x7], #16
        ldr     q2, [x8], #16
        ldr     q3, [x4], #16
        fmul    v0.4s, v0.4s, v16.4s
        fmla    v0.4s, v1.4s, v17.4s
        fmla    v0.4s, v2.4s, v18.4s
        fmla    v0.4s, v3.4s, v19.4s            // a
        str     q17, [x1], #16
        str     q18, [x5], #16
        str     q19, [x6], #16
        mov     v16.16b, v0.16b
        fabs    v1.4s, v0.4s
        fneg    v1.4s, v1.4s
        EXP1    v1, v2, v3, v4, v5, v6          // e = exp(-|a|)
        cmlt    v7.4s, v16.4s, #0
        bsl     v7.16b, v1.16b, v30.16b         // a < 0 ? e : 1
        fadd    v1.4s, v1.4s, v30.4s
        fmul    v7.4s, v7.4s, v16.4s
        fdiv    v7.4s, v7.4s, v1.4s             // silu(a)
        str     q7, [x0], #16
        subs    x3, x3, #4
        b.ne    1b
        ret

// void dn_l2norm(float *x x0, uint64 heads x1, float scale s0): each head
// of 128 values times scale / sqrt(sum x^2 + 1e-6). Leaf.
dn_l2norm:
        fmov    s6, s0                          // the scale (v0 holds data below)
        ADR_L   x9, dn_consts
        ldr     s7, [x9, #16]                   // 1e-6
1:      cbz     x1, 3f
        mov     x2, x0
        movi    v16.4s, #0
        movi    v17.4s, #0
        mov     x3, #8
2:      ldp     q0, q1, [x2], #32
        ldp     q2, q3, [x2], #32
        fmla    v16.4s, v0.4s, v0.4s
        fmla    v17.4s, v1.4s, v1.4s
        fmla    v16.4s, v2.4s, v2.4s
        fmla    v17.4s, v3.4s, v3.4s
        subs    x3, x3, #1
        b.ne    2b
        fadd    v16.4s, v16.4s, v17.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        fadd    s16, s16, s7
        fsqrt   s16, s16
        fdiv    s16, s6, s16
        mov     x3, #32
2:      ldr     q0, [x0]
        fmul    v0.4s, v0.4s, v16.s[0]
        str     q0, [x0], #16
        subs    x3, x3, #1
        b.ne    2b
        sub     x1, x1, #1
        b       1b
3:      ret

// The steps of a value head for one token on a block of 32 columns of S (128
// rows of 32 f32 at x8; x7 = the columns' first byte): x2 = q, x3 = k, x4 =
// v, x6 = o, s26 = decay, s27 = beta.
        .macro  DNH_KQ                          // s28 = k . q
        movi    v0.4s, #0
        movi    v1.4s, #0
        mov     x10, #0
70:     ldr     q16, [x3, x10]
        ldr     q17, [x2, x10]
        fmla    v0.4s, v16.4s, v17.4s
        add     x10, x10, #16
        ldr     q16, [x3, x10]
        ldr     q17, [x2, x10]
        fmla    v1.4s, v16.4s, v17.4s
        add     x10, x10, #16
        cmp     x10, #512
        b.lo    70b
        fadd    v0.4s, v0.4s, v1.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s28, v0.2s
        .endm
        .macro  DNH_IN                          // S^T k (v0-v7), S^T q (v8-v15)
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movi    v6.4s, #0
        movi    v7.4s, #0
        movi    v8.4s, #0
        movi    v9.4s, #0
        movi    v10.4s, #0
        movi    v11.4s, #0
        movi    v12.4s, #0
        movi    v13.4s, #0
        movi    v14.4s, #0
        movi    v15.4s, #0
        mov     x10, #0                         // key dim i (bytes)
71:     ldr     q24, [x3, x10]                  // k[i .. i+3]
        ldr     q25, [x2, x10]                  // q[i .. i+3]
        .irp    lane, 0, 1, 2, 3
        ldp     q16, q17, [x8]
        ldp     q18, q19, [x8, #32]
        ldp     q20, q21, [x8, #64]
        ldp     q22, q23, [x8, #96]
        add     x8, x8, #128
        fmla    v0.4s, v16.4s, v24.s[\lane]
        fmla    v1.4s, v17.4s, v24.s[\lane]
        fmla    v2.4s, v18.4s, v24.s[\lane]
        fmla    v3.4s, v19.4s, v24.s[\lane]
        fmla    v4.4s, v20.4s, v24.s[\lane]
        fmla    v5.4s, v21.4s, v24.s[\lane]
        fmla    v6.4s, v22.4s, v24.s[\lane]
        fmla    v7.4s, v23.4s, v24.s[\lane]
        fmla    v8.4s, v16.4s, v25.s[\lane]
        fmla    v9.4s, v17.4s, v25.s[\lane]
        fmla    v10.4s, v18.4s, v25.s[\lane]
        fmla    v11.4s, v19.4s, v25.s[\lane]
        fmla    v12.4s, v20.4s, v25.s[\lane]
        fmla    v13.4s, v21.4s, v25.s[\lane]
        fmla    v14.4s, v22.4s, v25.s[\lane]
        fmla    v15.4s, v23.4s, v25.s[\lane]
        .endr
        add     x10, x10, #16
        cmp     x10, #512
        b.lo    71b
        .endm
        .macro  DNH_DELTA                       // v0-v7 = delta; o of the columns
        // delta = (v - decay S^T k) beta; o = decay S^T q + delta (k . q)
        add     x8, x4, x7
        ldp     q16, q17, [x8]
        ldp     q18, q19, [x8, #32]
        ldp     q20, q21, [x8, #64]
        ldp     q22, q23, [x8, #96]
        fmls    v16.4s, v0.4s, v26.s[0]
        fmls    v17.4s, v1.4s, v26.s[0]
        fmls    v18.4s, v2.4s, v26.s[0]
        fmls    v19.4s, v3.4s, v26.s[0]
        fmls    v20.4s, v4.4s, v26.s[0]
        fmls    v21.4s, v5.4s, v26.s[0]
        fmls    v22.4s, v6.4s, v26.s[0]
        fmls    v23.4s, v7.4s, v26.s[0]
        fmul    v0.4s, v16.4s, v27.s[0]
        fmul    v1.4s, v17.4s, v27.s[0]
        fmul    v2.4s, v18.4s, v27.s[0]
        fmul    v3.4s, v19.4s, v27.s[0]
        fmul    v4.4s, v20.4s, v27.s[0]
        fmul    v5.4s, v21.4s, v27.s[0]
        fmul    v6.4s, v22.4s, v27.s[0]
        fmul    v7.4s, v23.4s, v27.s[0]
        fmul    v8.4s, v8.4s, v26.s[0]
        fmul    v9.4s, v9.4s, v26.s[0]
        fmul    v10.4s, v10.4s, v26.s[0]
        fmul    v11.4s, v11.4s, v26.s[0]
        fmul    v12.4s, v12.4s, v26.s[0]
        fmul    v13.4s, v13.4s, v26.s[0]
        fmul    v14.4s, v14.4s, v26.s[0]
        fmul    v15.4s, v15.4s, v26.s[0]
        fmla    v8.4s, v0.4s, v28.s[0]
        fmla    v9.4s, v1.4s, v28.s[0]
        fmla    v10.4s, v2.4s, v28.s[0]
        fmla    v11.4s, v3.4s, v28.s[0]
        fmla    v12.4s, v4.4s, v28.s[0]
        fmla    v13.4s, v5.4s, v28.s[0]
        fmla    v14.4s, v6.4s, v28.s[0]
        fmla    v15.4s, v7.4s, v28.s[0]
        add     x8, x6, x7
        stp     q8, q9, [x8]
        stp     q10, q11, [x8, #32]
        stp     q12, q13, [x8, #64]
        stp     q14, q15, [x8, #96]
        .endm
        .macro  DNH_UPD copy=0                  // S = decay S + k delta^T (with
                                                // copy also into the block at x14)
        mov     x10, #0
72:     ldr     q24, [x3, x10]
        .irp    lane, 0, 1, 2, 3
        ldp     q16, q17, [x8]
        ldp     q18, q19, [x8, #32]
        ldp     q20, q21, [x8, #64]
        ldp     q22, q23, [x8, #96]
        fmul    v16.4s, v16.4s, v26.s[0]
        fmul    v17.4s, v17.4s, v26.s[0]
        fmul    v18.4s, v18.4s, v26.s[0]
        fmul    v19.4s, v19.4s, v26.s[0]
        fmul    v20.4s, v20.4s, v26.s[0]
        fmul    v21.4s, v21.4s, v26.s[0]
        fmul    v22.4s, v22.4s, v26.s[0]
        fmul    v23.4s, v23.4s, v26.s[0]
        fmla    v16.4s, v0.4s, v24.s[\lane]
        fmla    v17.4s, v1.4s, v24.s[\lane]
        fmla    v18.4s, v2.4s, v24.s[\lane]
        fmla    v19.4s, v3.4s, v24.s[\lane]
        fmla    v20.4s, v4.4s, v24.s[\lane]
        fmla    v21.4s, v5.4s, v24.s[\lane]
        fmla    v22.4s, v6.4s, v24.s[\lane]
        fmla    v23.4s, v7.4s, v24.s[\lane]
        stp     q16, q17, [x8]
        stp     q18, q19, [x8, #32]
        stp     q20, q21, [x8, #64]
        stp     q22, q23, [x8, #96]
        add     x8, x8, #128
        .if     \copy
        stp     q16, q17, [x14]
        stp     q18, q19, [x14, #32]
        stp     q20, q21, [x14, #64]
        stp     q22, q23, [x14, #96]
        add     x14, x14, #128
        .endif
        .endr
        add     x10, x10, #16
        cmp     x10, #512
        b.lo    72b
        .endm

// void dn_head_item(uint64 j x0, uint64 variant x1, uint64 n x2): value
// head j of dn_par's layer (tp_for item): its state, the output of the head
// (S^T q of the updated state), RMSNorm of it by the gated norm's weight
// times silu(z) into out[j]. See the top of the file.
dn_head_item:
        ADR_L   x9, dn_par
        ldr     x10, [x9, #DP_NKH]
        udiv    x11, x0, x10
        msub    x11, x11, x10, x0               // key head j mod nkh
        ldr     x2, [x9, #DP_Q]
        add     x2, x2, x11, lsl #9             // q
        ldr     x3, [x9, #DP_K]
        add     x3, x3, x11, lsl #9             // k
        ldr     x4, [x9, #DP_V]
        add     x4, x4, x0, lsl #9              // v
        ldr     x5, [x9, #DP_S]
        add     x5, x5, x0, lsl #16             // S (64 KiB, see dn_head_core)
        ldr     x6, [x9, #DP_OUT]
        add     x6, x6, x0, lsl #9              // o
        ldr     x12, [x9, #DP_Z]
        add     x12, x12, x0, lsl #9            // z
        ldr     x13, [x9, #DP_NW]               // the gated norm's weight
        ADR_L   x10, dn_decay
        ldr     s26, [x10, x0, lsl #2]
        ADR_L   x10, dn_beta
        ldr     s27, [x10, x0, lsl #2]
// dn_head_core: one value head for one token. x2 = q, x3 = k (128 f32 each),
// x4 = v, x5 = S: four blocks of 32 columns one after the other, each its 128
// rows of 32 f32 (16 KiB), so a block is read as one stream (rows of 128
// columns read a block's 128 bytes of each 512-byte row, every fourth pair of
// cache lines), x6 = o (out), x12 = z, x13 = the gated norm's
// weight, s26 = decay, s27 = beta. Leaf, clobbers x7-x11, v0-v31.
dn_head_core:
        DNH_KQ
        mov     x7, #0                          // column block (bytes)
2:      add     x8, x5, x7, lsl #7              // row 0 of the block
        DNH_IN
        DNH_DELTA
        add     x8, x5, x7, lsl #7
        DNH_UPD
        add     x7, x7, #128
        cmp     x7, #512
        b.lo    2b
        // gated RMSNorm: o * w / sqrt(mean o^2 + eps) * silu(z); also on its
        // own (gxdnh.s, the GPU's heads): dn_gnorm(o x6, z x12, w x13), o in
        // place, x7-x11 and v0-v31 clobbered
dn_gnorm:
        movi    v0.4s, #0
        movi    v1.4s, #0
        mov     x10, #0
5:      add     x9, x6, x10
        ldp     q16, q17, [x9]
        fmla    v0.4s, v16.4s, v16.4s
        fmla    v1.4s, v17.4s, v17.4s
        add     x10, x10, #32
        cmp     x10, #512
        b.lo    5b
        fadd    v0.4s, v0.4s, v1.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
        ADR_L   x10, dn_consts
        ldr     s1, [x10, #20]                  // 1/128
        fmul    s0, s0, s1
        ADR_L   x10, g_ctx
        ldr     s1, [x10, #CTX_RMS_EPS]
        fadd    s0, s0, s1
        fsqrt   s0, s0
        fmov    s1, #1.0
        fdiv    s19, s1, s0                     // 1 / rms
        ldr     x11, [x10, #CTX_Q4F]            // v7 (Q4F_SIG): sigmoid(z)
        and     x11, x11, #Q4F_SIG
        neg     x11, x11
        dup     v8.2d, x11
        mov     x7, x13
        mov     x8, x12
        EXP_CONSTS
        mov     x10, #0
6:      ldr     q16, [x8, x10]                  // z
        fabs    v1.4s, v16.4s
        fneg    v1.4s, v1.4s
        EXP1    v1, v2, v3, v4, v5, v6          // e = exp(-|z|)
        cmlt    v7.4s, v16.4s, #0
        bsl     v7.16b, v1.16b, v30.16b
        fadd    v1.4s, v1.4s, v30.4s
        mov     v9.16b, v8.16b                  // z, or 1 for sigmoid
        bsl     v9.16b, v30.16b, v16.16b
        fmul    v7.4s, v7.4s, v9.4s
        fdiv    v7.4s, v7.4s, v1.4s             // silu(z) (v7: sigmoid(z))
        ldr     q17, [x6, x10]                  // o
        ldr     q18, [x7, x10]                  // w
        fmul    v17.4s, v17.4s, v19.s[0]
        fmul    v17.4s, v17.4s, v18.4s
        fmul    v17.4s, v17.4s, v7.4s
        str     q17, [x6, x10]
        add     x10, x10, #16
        cmp     x10, #512
        b.lo    6b
        ret

// void q35_gate(float *out x0, const float *gate x1, uint64 n x2): out *=
// sigmoid(gate) (n a multiple of 4), the output gate of the attention.
// Leaf, clobbers x0-x2, x9, v0-v31.
q35_gate:
        EXP_CONSTS
1:      ldr     q16, [x1], #16
        fabs    v1.4s, v16.4s
        fneg    v1.4s, v1.4s
        EXP1    v1, v2, v3, v4, v5, v6          // e = exp(-|g|)
        cmlt    v7.4s, v16.4s, #0
        bsl     v7.16b, v1.16b, v30.16b         // g < 0 ? e : 1
        fadd    v1.4s, v1.4s, v30.4s
        fdiv    v7.4s, v7.4s, v1.4s             // sigmoid(g)
        ldr     q17, [x0]
        fmul    v17.4s, v17.4s, v7.4s
        str     q17, [x0], #16
        subs    x2, x2, #4
        b.ne    1b
        ret

// void rope_any(float *vec x0, const float *cos x1, const float *sin x2,
// uint64 heads x3, uint64 head_dim x4): rope_apply, or in v6 q35_rope on the
// first rot dims of each head
rope_any:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_IS_HYB]
        cbnz    x10, 1f
        b       rope_apply
1:      ldr     x5, [x9, #CTX_ROT]
        b       q35_rope

// void q35_rope(float *x x0, const float *cos x1, const float *sin x2,
// uint64 heads x3, uint64 head_dim x4, uint64 rot x5): split-half RoPE
// (rope_apply) on the first rot dims of each head of head_dim.
q35_rope:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        lsl     x23, x4, #2
        mov     x24, x5
1:      cbz     x22, 2f
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, #1
        mov     x4, x24
        bl      rope_apply
        add     x19, x19, x23
        sub     x22, x22, #1
        b       1b
2:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void q35_shared(const uint64 *desc x0): the shared expert of the layer for
// the token (transformer_forward, before moe_ffn): gate/up of buf_xb into
// buf_gate, SwiGLU, down into buf_att_out; buf_x += sigmoid(w . buf_xb)
// times it.
q35_shared:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        mov     x20, x0
        ldr     x21, [x19, #CTX_MMAP_BASE]
        ldr     x22, [x19, #CTX_SH_DIM]
        ldr     x0, [x20, #D_SHGU]
        add     x0, x0, x21
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_GATE]
        lsl     x3, x22, #1
        ldr     x4, [x19, #CTX_DIM]
        SET_KTAB0 WTI_SH
        bl      tp_matmul
        ldr     x0, [x19, #CTX_BUF_GATE]
        add     x1, x0, x22, lsl #2
        mov     x2, x22
        bl      silu_mul
        ldr     x0, [x20, #D_SHD]
        add     x0, x0, x21
        ldr     x1, [x19, #CTX_BUF_GATE]
        ldr     x2, [x19, #CTX_BUF_ATT_OUT]
        ldr     x3, [x19, #CTX_DIM]
        mov     x4, x22
        SET_KTAB0 WTI_SH
        bl      tp_matmul
        ldr     x0, [x20, #D_SHG]
        add     x0, x0, x21
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_DIM]
        bl      moe_dot
        fcvt    d0, s0                          // sigmoid of the gate's logit
        fneg    d0, d0
        ADR_L   x9, dn_consts
        ldr     d1, [x9, #24]                   // 700
        fmin    d0, d0, d1
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fdiv    d0, d1, d0
        fcvt    s0, d0
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_ATT_OUT]
        ldr     x2, [x19, #CTX_DIM]
        bl      moe_axpy
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 dn_slot_bytes(void) -> x0: bytes of a DeltaNet slot (dn_alloc).
// Leaf, clobbers x9-x11.
dn_slot_bytes:
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_NVH]
        lsl     x0, x0, #16                     // states: nvh x 64 KiB
        ldr     x10, [x9, #CTX_NKH]
        ldr     x11, [x9, #CTX_NVH]
        add     x10, x11, x10, lsl #1
        lsl     x10, x10, #7                    // channels
        add     x10, x10, x10, lsl #1
        add     x0, x0, x10, lsl #2             // + 3 history planes
        add     x0, x0, #63
        and     x0, x0, #~63
        ret

// void q35_prefill(const uint32 *toks x0, uint64 n x1, int compute_logits x2,
//                  uint64 pass x3, uint64 start x4)
// The prompt of an .asmbin v6 from position start (0, or a snapshot's
// position after q35_snap restored its state: the KV cache before it is
// kept), layer by layer, in passes of
// up to MAX_BATCH tokens with the items of the batched prefill (norm_item,
// the batch kernels by mm_item): the input norm, the fused projection of the
// pass into buf_dnb [B][rows]; DeltaNet: b and a (dnb_ba_item), the
// convolution by blocks of 128 channels over the tokens in turn
// (dnb_conv_item), the L2 norms (dnb_norm_item), the gates, the heads, each
// over the tokens in turn with its state in the core's cache (dnb_head_item);
// attention: QK-norm, RoPE and the KV cache per token (qa_item), then the
// attention of pairs of query heads over groups of tokens (attn_pair_item,
// q from the rows of buf_dnb; token by token by tp_attn for other head
// shapes), the output gate; the output projection of buf_batt, the
// residual and the post-attention norm into buf_mbxb; the shared expert of
// the pass. Then the layer's experts for all tokens (moe_layer_batch). The
// DeltaNet states and histories end as after n transformer_forward calls;
// the logits of the last token when asked. The passes are of equal size; with
// a snapshot's position inside the prompt (q35_cut, --serve) one of them ends
// there, those before it and those after it are of equal size, and between
// them each layer leaves its part of the snapshot (q35_snap_layer). With the
// NPU (g_npu_on, n >=
// NPU_MIN_B) passes of at most `pass` tokens (the split of K in
// npu_init assumes those), whose fused projection, output projection and
// shared expert run there in fp16 (npu_norm_item writes the norms into the
// input of the next matmul, q35_rows_item its outputs into buf_dnb,
// dnb_qn_item the gated buf_batt into the input of O, npu_silu_item and
// q35_shadd_item the shared expert); DeltaNet, the attention and the
// experts stay on the threads, DeltaNet by key heads from the outputs of the
// one matmul to the input of the other (dnb_kh_item) when none of its value
// heads runs on the GPU. While the NPU runs the fused projection the
// threads compute what reads only its input rows of buf_bxb: DeltaNet's b,
// a and gates (QP_DNBA), the indexer's raw keys and queries (qsa_pf_pre).
// In v7 (q4.s) gated residuals over the streams of every token take the
// place of the norms (q4_pf_mix before the mixer and the MLP, q4_pf_hadd and
// q4_pf_hy add their outputs to the streams), PLE runs on its layer for the
// tokens of each pass before its mixer (q4_pf_ple) and the final mixer of the
// last token's streams is the final norm (q4_pf_final). With the NPU the
// mixers' matmuls run there too (q35_mixn), their norms, silu and means on
// the threads, the steps between two matmuls in one item per four tokens:
// the means go into buf_bxb and the inputs of the fused projection and of
// gate/up (q4_meang), and the outputs of O into the streams in the MLP
// mixer's first item. With the router's logits on the GPU (gpux.s:
// gpux_rbegin) each pass's go there as a job after its MLP mixer
// (gpux_rpost), while the pass goes on. With the attention's scores on the
// GPU (gpux.s: gpux_abegin) qa_item also writes each token's K' rows and Qmix
// (gx_aput_token), a job per head group goes out right after it
// (gpux_apost), and attn_pair_item's items, by head group, each wait for
// their group's job and take its scores (gx_await_group). With PLE's keys
// and values on the GPU (gpux_pbegin) it computes them from the prompt's
// start, in chunks, while it has no other job; PLE's passes take them from
// there (gpux_pple).
        .equ QF_TOKS,     96
        .equ QF_LOGITS,   104
        .equ QF_SAVE_BX,  112
        .equ QF_SAVE_BXB, 120
        .equ QF_SAVE_Q,   128
        .equ QF_SAVE_ATT, 136
        .equ QF_PASS,     144             // NPU: tokens per pass; 0: the CPU;
        .equ QF_CPUP,     152             // the CPU's tokens per pass; then both
        .equ QF_PASS2,    160             // for the passes from QF_CUT on
        .equ QF_START,    176             // the first position
        .equ QF_SAVE_N,   184             // the attention's items (across gpux_amode)
        .equ QF_CUT,      192             // a snapshot's position (q35_cut), or n
        .equ QF_SZ,       208
q35_prefill:
        stp     x29, x30, [sp, #-QF_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        .ifdef MOE_PROF
        ADR_L   x9, moe_prof                    // per prompt: the slots from
        mov     x10, #0                         // zero, the first mark now
97:     str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #(MPROF_LAST / 8)
        b.lo    97b
        mrs     x10, cntvct_el0
        str     x10, [x9, #MPROF_LAST]
        .endif
        str     x0, [sp, #QF_TOKS]
        mov     x20, x1                         // n
        str     x2, [sp, #QF_LOGITS]
        str     x4, [sp, #QF_START]
        str     x3, [sp, #QF_PASS]              // (set again below)
        mov     x1, x4                          // the embedding's rows asked for
        mov     x2, x20                         // first: the prompt waits for
        bl      emb_ask                         // them below
        ldr     x0, [sp, #QF_START]             // buf_mq8 from its first row
        bl      q35_q8rows
        mov     x0, x20                         // (the GPU's copy of V: none)
        bl      ga_run
        ldr     x0, [sp, #QF_TOKS]
        mov     x1, x20                         // v7: the n-gram table's rows
        ldr     x2, [sp, #QF_START]             // of the prompt asked for by a
        bl      q4_pf_ple_prefetch              // thread of their own
        ldr     x0, [sp, #QF_TOKS]
        ldr     x2, [sp, #QF_LOGITS]
        ldr     x3, [sp, #QF_PASS]
        ldr     x4, [sp, #QF_START]
        ADR_L   x9, q35_cut                     // a snapshot inside: start <
        ldp     x9, x10, [x9]                   // q35_cut < n, and its buffer
        cmp     x10, #0
        ccmp    x9, x4, #0, ne
        ccmp    x9, x20, #2, hi
        csel    x23, x9, x20, lo
        str     x23, [sp, #QF_CUT]
        mov     x10, #NPU_BATCH                 // the NPU: passes of up to `pass`
        cmp     x3, x10                         // tokens
        csel    x3, x3, x10, ls
        ADR_L   x10, g_npu_on
        ldr     x10, [x10]
        sub     x11, x20, x4                    // the tokens to run
        cmp     x10, #0
        ccmp    x11, #NPU_MIN_B, #0, ne
        csel    x24, x3, xzr, hs
        ADR_L   x9, gd_aopt                     // more of them than a pass: with
        ldr     x9, [x9]                        // --gpu-ahead the GPU starts
        cmp     x11, x24                        // while the passes run
        csel    x9, x9, xzr, hi
        ADR_L   x10, gd_aheadp
        str     x9, [x10]
        sub     x0, x23, x4
        mov     x1, x24
        bl      qp_even
        str     x0, [sp, #QF_PASS]
        sub     x0, x20, x23
        bl      qp_even
        str     x0, [sp, #QF_PASS2]
        cbz     x24, 41f                        // the NPU: its matmuls cut for
        ldr     x9, [sp, #QF_PASS]              // passes of this size
        cmp     x0, x9
        csel    x0, x0, x9, hs
        bl      npu_ring_lay
        mov     x3, x24
41:     sub     x9, x3, #1                      // the CPU: of up to `pass`, at
        mov     x1, #MAX_BATCH                  // most MAX_BATCH, equal too (a
        cmp     x9, x1                          // small last one would stream the
        csel    x1, x3, x1, lo                  // weights for a few tokens)
        sub     x0, x23, x4
        bl      qp_even
        str     x0, [sp, #QF_CPUP]
        sub     x0, x20, x23
        bl      qp_even
        str     x0, [sp, #(QF_PASS2 + 8)]
        ldr     x21, [x19, #CTX_DIM]
        ldr     x22, [x19, #CTX_MMAP_BASE]
        ADR_L   x28, qp
        ldr     x0, [x19, #CTX_HEAD_DIM]        // the attention's constants
        ucvtf   s0, x0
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
        ADR_L   x9, fb_npu                      // the CPU (per pass below)
        str     xzr, [x9]
        ADR_L   x9, fb_post
        str     xzr, [x9]
        ADR_L   x9, npa_act
        str     xzr, [x9]
        ADR_L   x9, npa_wr
        str     xzr, [x9]
        ADR_L   x9, fb_t0
        str     xzr, [x9]
        ldr     x0, [x19, #CTX_BUF_BX]
        str     x0, [sp, #QF_SAVE_BX]
        ldr     x0, [x19, #CTX_BUF_BXB]
        str     x0, [sp, #QF_SAVE_BXB]
        ldr     x0, [x19, #CTX_BUF_Q]
        str     x0, [sp, #QF_SAVE_Q]
        ldr     x0, [x19, #CTX_BUF_ATT_OUT]
        str     x0, [sp, #QF_SAVE_ATT]
        ldr     x0, [x19, #CTX_BUF_DNB]
        str     x0, [x28, #QP_DNB]
        ldr     x0, [x19, #CTX_NKH]
        str     x0, [x28, #QP_NKH]
        ldr     x9, [sp, #QF_START]             // the DeltaNet slots from zero
        cbnz    x9, 3f                          // (at start 0)
        bl      dn_slot_bytes
        mov     x23, x0
        mov     x24, #0
1:      ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x24, x0
        b.hs    3f
        ldr     x0, [x19, #CTX_LAYERS_PTR]
        add     x0, x0, x24, lsl #7
        ldr     x0, [x0, #D_KIND]
        cbnz    x0, 2f
        ADR_L   x9, g_dn_off
        ldr     x0, [x9, x24, lsl #3]
        ldr     x9, [x19, #CTX_BUF_DN]
        add     x0, x0, x9
        mov     x1, x23
        movi    v0.4s, #0
4:      stp     q0, q0, [x0], #32
        subs    x1, x1, #32
        b.hi    4b
2:      add     x24, x24, #1
        b       1b
3:      ldr     x23, [sp, #QF_START]            // embeddings into buf_mbx
5:      cmp     x23, x20
        b.hs    6f
        ldr     x0, [sp, #QF_TOKS]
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
        b       5b
6:      ldr     x0, [x19, #CTX_IS_Q4]           // v7: the streams of every token
        cbz     x0, 7f
        ldr     x0, [sp, #QF_START]
        bl      q35_shift
        ldr     x9, [sp, #QF_START]
        sub     x0, x20, x9
        bl      q4_pf_streams
        ldr     x0, [sp, #QF_START]
        neg     x0, x0
        bl      q35_shift
7:      MPROF   15
        bl      nx_ready                        // --gpu: a short prompt without it,
        ADR_L   x9, gx_dnh_set                  // and one whose passes and experts
        ldr     x9, [x9]                        // run on the NPU, which is faster
        ADR_L   x10, gx_dnh                     // alone, unless the GPU is asked
        ldr     x10, [x10]                      // for: heads of DeltaNet,
        cmp     x9, #0
        csel    x9, x10, xzr, ne
        ADR_L   x10, gx_check                   // --gpu-check
        ldr     x10, [x10]
        orr     x9, x9, x10
        ADR_L   x10, gx_share                   // or a share
        ldr     x10, [x10]
        mov     x11, #GX_SHARE_AUTO
        eor     x10, x10, x11
        orr     x9, x9, x10
        ldr     x10, [sp, #QF_PASS]
        ldr     x11, [sp, #QF_PASS2]
        orr     x10, x10, x11
        cmp     x10, #0
        ccmp    x0, #0, #4, ne
        ccmp    x9, #0, #0, ne
        cset    x0, eq
        ldr     x9, [sp, #QF_START]
        sub     x9, x20, x9
        bl      gpux_hold
        ldr     x9, [sp, #QF_PASS]              // the router's logits of the
        ldr     x10, [sp, #QF_PASS2]            // prompt on the NPU, or on the GPU?
        orr     x9, x9, x10                     // (gpux.s)
        ADR_L   x10, npu_nrt
        ldr     x10, [x10]
        cmp     x9, #0
        ccmp    x10, #0, #4, ne
        b.ne    71f
        ldr     x0, [sp, #QF_START]
        mov     x1, x20
        bl      gpux_rbegin
71:
        ldr     x0, [sp, #QF_START]             // its attention's scores?
        mov     x1, x20
        bl      gpux_abegin
        ldr     x0, [sp, #QF_START]             // DeltaNet's heads too? (gxdnh.s)
        ldr     x9, [sp, #QF_PASS]              // Passes on the NPU: only if asked
        ldr     x10, [sp, #QF_PASS2]            // for: by key heads the threads are
        orr     x9, x9, x10                     // as fast alone, and the GPU has the
        ADR_L   x10, gx_dnh_set                 // experts
        ldr     x10, [x10]
        cmp     x9, #0
        ccmp    x10, #0, #0, ne
        csel    x1, x20, x0, ne
        bl      gx_dbegin
        ldr     x9, [sp, #QF_PASS]              // and PLE's keys and values from
        ldr     x10, [sp, #QF_PASS2]            // now, unless the NPU has them
        orr     x9, x9, x10
        ADR_L   x10, npu_ple
        ldr     x10, [x10]
        cmp     x9, #0
        ccmp    x10, #0, #4, ne
        b.ne    72f
        ldr     x0, [sp, #QF_TOKS]
        ldr     x1, [sp, #QF_START]
        mov     x2, x20
        bl      gpux_pbegin
72:
        mov     x24, #0                         // layer
.Lqp_layer:
        ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x24, x0
        b.hs    .Lqp_done
        mov     x0, x24                 // what the GPU does while its passes run
        ldr     x1, [sp, #QF_START]
        mov     x2, x20
        bl      gd_layer
        ldr     x27, [x19, #CTX_LAYERS_PTR]
        add     x27, x27, x24, lsl #7           // descriptor
        ADR_L   x9, g_kv_off
        ldr     x0, [x9, x24, lsl #3]
        ADR_L   x9, tp_kv_base
        str     x0, [x9]
        ADR_L   x9, g_dn_off
        ldr     x0, [x9, x24, lsl #3]
        ldr     x9, [x19, #CTX_BUF_DN]
        add     x0, x0, x9
        str     x0, [x28, #QP_S]
        .irp    f, BA, CONV, QN, KN, SHG
        ldr     x0, [x27, #D_\f]
        add     x0, x0, x22
        str     x0, [x28, #QP_\f]
        .endr
        R16     x0, x24, R16_BA, x9             // b, a's BF16 rows, or 0
        str     x0, [x28, #QP_BA16]
        ldr     x0, [x27, #D_KIND]
        str     x0, [x28, #QP_GATE]
        ldr     x1, [x19, #CTX_Q_DIM]           // rows of the fused projection
        ldr     x2, [x19, #CTX_KV_DIM]
        add     x1, x1, x2
        lsl     x1, x1, #1
        ldr     x2, [x19, #CTX_NKH]
        ldr     x3, [x19, #CTX_NVH]
        add     x2, x2, x3
        lsl     x2, x2, #8
        cmp     x0, #0
        csel    x1, x1, x2, ne
        str     x1, [x28, #QP_M]
        lsl     x1, x1, #2
        str     x1, [x28, #QP_ROW]
        ldr     x25, [sp, #QF_START]            // pos0 of the pass
.Lqp_pass:
        ldr     x0, [sp, #QF_START]             // --rest: when the board is too hot
        sub     x0, x20, x0
        bl      rest_look
        cmp     x25, x20
        b.hs    .Lqp_experts
        ldr     x9, [sp, #QF_CUT]               // at a snapshot's position: what
        cmp     x25, x9                         // the layer carries past it
        b.ne    80f
        mov     x0, x24
        bl      q35_snap_layer
80:     ldr     x9, [sp, #QF_CUT]               // the passes before it, or after
        add     x10, sp, #QF_PASS
        add     x11, sp, #QF_PASS2
        cmp     x25, x9
        csel    x10, x11, x10, hs
        csel    x26, x20, x9, hs
        sub     x26, x26, x25                   // the tokens left there
        ldp     x9, x10, [x10]
        cmp     x9, #0
        csel    x9, x9, x10, ne
        cmp     x26, x9
        csel    x26, x26, x9, ls                // B
        ldr     x0, [x19, #CTX_Q4F]             // v7: on its layer, PLE of the
        tbz     x0, #1, 82f                     // pass's tokens first (Q4F_PLE)
        ldr     w0, [x22, #HDR7_PLE]
        cmp     x24, x0
        b.ne    82f
        ldr     x0, [sp, #QF_TOKS]
        add     x1, x25, x26
        mov     x2, x25
        ldr     x3, [sp, #QF_PASS]              // (there too when the pass is on
        cmp     x3, #0                          // the NPU, as below)
        ccmp    x26, #NPU_MIN_B, #0, ne
        ADR_L   x3, npu_ple
        ldr     x3, [x3]
        ccmp    x3, #0, #4, hs
        cset    x3, ne
        bl      q4_pf_ple
        cbnz    x0, .Lqp_npu_err
        add     x9, x25, x26                    // after the last pass, the GPU's
        cmp     x9, x20                         // share told (gpux.s)
        b.lo    81f
        mov     x0, x24
        bl      gpux_pfin
81:     MPROF   13
82:     str     x26, [x28, #QP_B]
        str     x25, [x28, #QP_POS0]
        mul     x0, x25, x21
        lsl     x0, x0, #2
        ldr     x1, [x19, #CTX_BUF_MBX]
        add     x1, x1, x0
        str     x1, [x19, #CTX_BUF_BX]
        ldr     x1, [x19, #CTX_BUF_MBXB]
        add     x1, x1, x0
        str     x1, [x19, #CTX_BUF_BXB]
        ADR_L   x9, g_mm_b
        str     x26, [x9]
        ADR_L   x9, tp_ab_b
        str     x26, [x9]
        ADR_L   x9, tp_pos
        str     x25, [x9]
        ldr     x9, [sp, #QF_PASS]              // the pass on the NPU: one of
        cmp     x9, #0                          // NPU_MIN_B tokens or more
        ccmp    x26, #NPU_MIN_B, #0, ne
        cset    x9, hs
        ADR_L   x10, fb_npu
        str     x9, [x10]
        ldr     x0, [x27, #D_IN]                // the input norm
        add     x0, x0, x22
        ADR_L   x10, fb_norm
        str     x0, [x10]
        ADR_L   x10, fb_res
        str     xzr, [x10]
        cbnz    x9, .Lqp_npu_in
        ldr     x0, [x19, #CTX_IS_Q4]           // v7: the attention mixer of the
        cbz     x0, 11f                         // streams (and the q8b slots)
        mov     x0, x25
        bl      q4_pf_hy_pass
        ldr     x0, [x19, #CTX_DESC7]
        add     x0, x0, x24, lsl #7
        mov     x1, x26
        mov     x2, x25
        ldr     x3, [x19, #CTX_BUF_BINJ]
        mov     x4, #0
        bl      q4_pf_mix
        MPROF   9
        b       12f
11:     ADR_L   x0, norm_item                   // (and the q8b slots)
        mov     x1, x26
        bl      tp_for
12:
        ldr     x0, [x27, #D_PROJ]              // the fused projection
        add     x0, x0, x22
        ldr     x1, [x28, #QP_DNB]
        ldr     x2, [x28, #QP_M]
        mov     x3, x21
        mov     x4, #WTI_PROJ
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
.Lqp_mix:
        MPROF   16
        ldr     x0, [x27, #D_KIND]
        cbnz    x0, .Lqp_attn
        QP_DNBA                                 // DeltaNet: b, a, the gates (with
.Lqp_dn:                                        // the NPU while it ran the fused
        ADR_L   x0, dnb_conv_item               // projection), the convolution,
        ldr     x1, [x19, #CTX_NKH]             // the L2 norms
        ldr     x2, [x19, #CTX_NVH]
        add     x1, x2, x1, lsl #1              // channels / 128
        bl      tp_for
        ADR_L   x0, dnb_norm_item
        mov     x1, x26
        bl      tp_for
        MPROF   17
        ADR_L   x9, dn_delta                    // --mtp-spec: the drafts'
        ldr     x9, [x9]                        // records of the layer
        cbz     x9, 4f
        mov     x0, x24
        bl      dnr_layer
4:      mov     x0, x24                         // the heads: the pool's alone, or
        mov     x1, x26                         // with the GPU's (gxdnh.s)
        bl      gx_dheads
        ADR_L   x9, dn_delta
        ldr     x9, [x9]
        cbz     x9, 3f
        mov     x0, x26
        bl      dnr_save
3:      MPROF   18
        b       .Lqp_out
.Lqp_attn:
        mov     x0, x24                         // the pass's scores on the GPU?
        mov     x1, x25                         // (gpux.s: qa_item writes K' and
        mov     x2, x26                         // Qmix for it)
        ldr     x3, [x28, #QP_DNB]
        ldr     x4, [x28, #QP_ROW]
        bl      gpux_apre
        ADR_L   x0, qa_item                     // QK-norm, RoPE, the cache
        mov     x1, x26
        bl      tp_for
        bl      gpux_apost                      // their jobs, one per head group
        MPROF   19
        mov     x23, #0
        ldr     x0, [x19, #CTX_Q4F]             // QSA (qsa.s): the indexer of the
        tbz     x0, #2, .Lqp_noqsa              // pass, whether a token of it is
        mov     x0, x24                         // past the budget
        mov     x1, x26
        mov     x2, x25
        bl      qsa_pf
        mov     x23, x0
.Lqp_noqsa:
        ADR_L   x9, ah_on                       // QSA over an f16 cache: in half
        ldr     x9, [x9]                        // precision (attnh.s)
        cbnz    x9, .Lqp_half
.Lqp_full:
        ADR_L   x9, qp_g1                       // a pass of --mtp-spec: its tokens
        ldr     x9, [x9]                        // over their rows at once
        cbnz    x9, .Lqp_kvp                    // (attnpass.s)
        cbnz    x23, .Lqp_qsa
.Lqp_dense:
        ldr     x0, [x19, #CTX_HEAD_DIM]        // heads of 128 or 256 values, an
        mov     x10, #256                       // even count per kv head: pairs
        cmp     x0, #128                        // of query heads of groups of
        ccmp    x0, x10, #4, ne                 // tokens (attn_pair_item)
        ADR_L   x9, tp_gqa
        ldr     w9, [x9]
        and     x9, x9, #1
        ccmp    x9, #0, #0, eq
        b.ne    .Lqp_tok
        ADR_L   x9, ap_qsrc                     // q from the rows of buf_dnb
        ldr     x0, [x28, #QP_DNB]
        ldr     x1, [x28, #QP_ROW]
        stp     x0, x1, [x9]
        ADR_L   x9, tp_att_shift
        ldr     x3, [x9]
        mov     x4, #1
        lsl     x4, x4, x3
        sub     x4, x4, #1
        add     x2, x26, x4
        lsr     x2, x2, x3                      // groups of tokens
        ldr     x1, [x19, #CTX_N_HEADS]
        lsr     x1, x1, #1                      // pairs of heads
        mul     x1, x1, x2
        str     x1, [sp, #QF_SAVE_N]
        bl      gpux_amode                      // the GPU's scores of the pass?
        ldr     x1, [sp, #QF_SAVE_N]
        ADR_L   x0, attn_pair_item
        bl      tp_for
        bl      gpux_apass_end
        MPROF   20
        ADR_L   x9, ap_qsrc
        str     xzr, [x9]
        b       .Lqp_out
.Lqp_kvp:
        ADR_L   x9, ap_qsrc                     // q from the rows of buf_dnb
        ldr     x0, [x28, #QP_DNB]
        ldr     x1, [x28, #QP_ROW]
        stp     x0, x1, [x9]
        mov     x0, x24
        mov     x1, x26
        mov     x2, x25
        mov     x3, x23
        mov     x4, #0
        bl      attn_kv_pass
        ADR_L   x9, ap_qsrc
        str     xzr, [x9]
        cbnz    x0, 1f
        cbnz    x23, .Lqp_qsa                   // (not a pass it takes)
        b       .Lqp_dense
1:      bl      gpux_apass_end                  // (no GPU job reaches here)
        MPROF   20
        b       .Lqp_out
.Lqp_half:                                      // groups of AH_G tokens
        ADR_L   x9, ap_qsrc
        ldr     x0, [x28, #QP_DNB]
        ldr     x1, [x28, #QP_ROW]
        stp     x0, x1, [x9]
        mov     x0, x24                         // with the GPU (gxattn.s), or
        mov     x1, x26
        mov     x2, x25
        bl      ga_pass
        cbnz    x0, 2f
        str     xzr, [sp, #QF_SAVE_N]           // the threads alone
1:      ldr     x3, [sp, #QF_SAVE_N]
        mov     x0, x24
        sub     x1, x26, x3
        mov     x9, #AH_G
        cmp     x1, x9
        csel    x1, x1, x9, ls
        add     x2, x25, x3
        bl      attn_h_pass
        cbz     x0, 2f
        ldr     x3, [sp, #QF_SAVE_N]
        add     x3, x3, #AH_G
        str     x3, [sp, #QF_SAVE_N]
        cmp     x3, x26
        b.lo    1b
2:      ADR_L   x9, ap_qsrc
        str     xzr, [x9]
        cbz     x0, .Lqp_full                   // (a layer without an indexer)
        MPROF   20
        b       .Lqp_out
.Lqp_tok:
        mov     x23, #0                         // each token's attention
9:      cmp     x23, x26
        b.hs    10f
        add     x0, x25, x23
        ADR_L   x9, tp_pos
        str     x0, [x9]
        ldr     x0, [x28, #QP_DNB]
        ldr     x1, [x28, #QP_ROW]
        madd    x0, x23, x1, x0
        str     x0, [x19, #CTX_BUF_Q]
        ldr     x0, [x19, #CTX_BUF_BATT]
        ldr     x1, [x19, #CTX_Q_DIM]
        mul     x1, x1, x23
        add     x0, x0, x1, lsl #2
        str     x0, [x19, #CTX_BUF_ATT_OUT]
        ldr     x0, [x19, #CTX_N_HEADS]
        bl      tp_attn
        add     x23, x23, #1
        b       9b
10:     bl      gpux_apass_end                  // (no GPU job reaches here)
        MPROF   20
        ldr     x0, [sp, #QF_SAVE_Q]
        str     x0, [x19, #CTX_BUF_Q]
        ldr     x0, [sp, #QF_SAVE_ATT]
        str     x0, [x19, #CTX_BUF_ATT_OUT]
        ADR_L   x9, tp_pos
        str     x25, [x9]
        b       .Lqp_out
.Lqp_qsa:                                       // QSA past the budget: groups of
        ADR_L   x9, ap_qsrc                     // QSA_G tokens, each over its own
        ldr     x0, [x28, #QP_DNB]              // rows (attn_kv_pass). A group it
        ldr     x1, [x28, #QP_ROW]              // does not take (tp_ab_b tokens
        stp     x0, x1, [x9]                    // from fb_t0): each over the union
                                                // of their rows with a mask of its
                                                // own (qsa_pf_grp), or the cache;
                                                // a pass of --mtp-spec (qp_g1), of
                                                // more tokens than it takes, one
                                                // token at a time: the union is then
                                                // the token's own rows, in the lanes
                                                // decode adds them, so the pass is
                                                // decode's bit for bit here too
        mov     x23, #0
.Lqp_qsa_grp:
        cmp     x23, x26
        b.hs    .Lqp_qsa_done
        ADR_L   x9, qp_g1
        ldr     x9, [x9]
        cbnz    x9, .Lqp_qsa_old
        sub     x2, x26, x23
        mov     x1, #QSA_G              // each token over its own rows
        cmp     x2, x1
        csel    x1, x2, x1, ls
        add     x2, x25, x23
        add     x9, x2, x1
        lsr     x9, x9, #2
        ADR_L   x10, qsa_keep
        ldr     x10, [x10]
        cmp     x9, x10
        cset    x3, hi
        mov     x0, x24
        mov     x4, x23
        bl      attn_kv_pass
        cbnz    x0, .Lqp_qsa_next
.Lqp_qsa_old:
        sub     x2, x26, x23
        ADR_L   x9, qp_g1                       // a pass of --mtp-spec: groups
        ldr     x9, [x9]                        // of one token
        cmp     x9, #0
        mov     x9, #QSA_G
        csinc   x9, x9, xzr, eq
        cmp     x2, x9
        csel    x2, x2, x9, ls
        mov     x0, x24
        mov     x1, x23
        mov     x3, x25
        bl      qsa_pf_grp
        MPROF   36                              // QSA's picks and copies
        ADR_L   x9, fb_t0
        str     x23, [x9]
        sub     x2, x26, x23
        ADR_L   x9, qp_g1                       // a pass of --mtp-spec: groups
        ldr     x9, [x9]                        // of one token
        cmp     x9, #0
        mov     x9, #QSA_G
        csinc   x9, x9, xzr, eq
        cmp     x2, x9
        csel    x2, x2, x9, ls
        ADR_L   x9, tp_ab_b
        str     x2, [x9]
        ADR_L   x9, tp_att_shift                // the attention's groups of tokens
        ldr     x3, [x9]
        mov     x4, #1
        lsl     x4, x4, x3
        sub     x4, x4, #1
        add     x2, x2, x4
        lsr     x2, x2, x3
        ldr     x1, [x19, #CTX_N_HEADS]
        lsr     x1, x1, #1
        mul     x1, x1, x2
        ADR_L   x0, attn_pair_item
        bl      tp_for
        MPROF   37                              // the attention of the group
        ADR_L   x9, qp_g1                       // a pass of --mtp-spec: groups
        ldr     x9, [x9]                        // of one token
        cmp     x9, #0
        mov     x9, #QSA_G
        csinc   x9, x9, xzr, eq
        add     x23, x23, x9
        b       .Lqp_qsa_grp
.Lqp_qsa_next:
        add     x23, x23, #QSA_G
        b       .Lqp_qsa_grp
.Lqp_qsa_done:
        bl      gpux_apass_end                  // (no GPU job reaches here)
        MPROF   20
        ADR_L   x9, fb_t0
        str     xzr, [x9]
        ADR_L   x9, tp_ab_b
        str     x26, [x9]
        ADR_L   x9, qsa_st
        str     xzr, [x9]
        str     xzr, [x9, #32]
        ADR_L   x9, ap_qsrc
        str     xzr, [x9]
.Lqp_out:
        ADR_L   x9, fb_npu
        ldr     x9, [x9]
        cbnz    x9, .Lqp_npu_out
        ADR_L   x0, dnb_q_item                  // buf_batt (gated) into the slots
        mov     x1, x26
        bl      tp_for
        ldr     x0, [x27, #D_O]                 // the output projection
        add     x0, x0, x22
        ldr     x1, [x19, #CTX_BUF_BXB]
        mov     x2, x21
        ldr     x3, [x19, #CTX_Q_DIM]
        mov     x4, #WTI_O
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        ldr     x0, [x19, #CTX_IS_Q4]           // v7: into the streams, then the
        cbz     x0, 14f                         // MLP mixer (its weights per token
        MPROF   10                              // in buf_injf, the rows of buf_bx
        mov     x0, x26                         // = 0 for the MLP's sum)
        mov     x1, x25
        ldr     x2, [x19, #CTX_BUF_BINJ]
        bl      q4_pf_hadd_lz                   // (made by that mixer's norms)
        MPROF   11
        ldr     x0, [x19, #CTX_DESC7]
        add     x0, x0, x24, lsl #7
        add     x0, x0, #D7_FNORM
        mov     x1, x26
        mov     x2, x25
        ldr     x3, [x19, #CTX_BUF_INJF]
        add     x3, x3, x25, lsl #4
        mov     x4, #1
        bl      q4_pf_mix
        MPROF   12
        mov     x0, x24                         // the router's logits of the
        mov     x1, x25                         // pass to the GPU (gpux.s)
        mov     x2, x26
        bl      gpux_rpost
        b       15f
14:     ldr     x0, [x27, #D_POST]              // residual, post-attention norm
        add     x0, x0, x22
        ADR_L   x9, fb_norm
        str     x0, [x9]
        mov     x0, #1
        ADR_L   x9, fb_res
        str     x0, [x9]
        ADR_L   x0, norm_item
        mov     x1, x26
        bl      tp_for
15:     MPROF   21
        ADR_L   x0, sh_in_item                  // the shared expert of the pass
        mov     x1, x26
        bl      tp_for
        ldr     x0, [x27, #D_SHGU]
        add     x0, x0, x22
        ldr     x1, [x28, #QP_DNB]
        ldr     x2, [x19, #CTX_SH_DIM]
        lsl     x2, x2, #1
        mov     x3, x21
        mov     x4, #WTI_SH
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        ADR_L   x0, sh_silu_item
        mov     x1, x26
        bl      tp_for
        ldr     x0, [x27, #D_SHD]
        add     x0, x0, x22
        ldr     x1, [x19, #CTX_BUF_BATT]
        mov     x2, x21
        ldr     x3, [x19, #CTX_SH_DIM]
        mov     x4, #WTI_SH
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        ADR_L   x0, sh_add_item
        mov     x1, x26
        bl      tp_for
.Lqp_next:
        MPROF   22
        add     x25, x25, x26
        b       .Lqp_pass
.Lqp_experts:
        ldr     x9, [sp, #QF_PASS]              // passes on the NPU: some of the
        ldr     x10, [sp, #QF_PASS2]            // experts there too (npux.s)
        orr     x9, x9, x10
        ADR_L   x10, nx_go
        str     x9, [x10]
        mov     x0, x24                         // the layer's attention on the
        bl      gpux_alayer                     // GPU: its counts, --gpu-check
        mov     x0, x24                         // the GPU's heads' state back into
        bl      gx_dlend                        // the slots (gxdnh.s)
        ldr     x0, [sp, #QF_START]             // the experts of every token
        bl      q35_shift                       // from start (their rows' buffers
        mov     x0, x24                         // from start's rows)
        ldr     x1, [x27, #D_ROUTER]
        add     x1, x1, x22
        ldr     x9, [sp, #QF_START]
        sub     x2, x20, x9
        bl      moe_layer_batch
        ADR_L   x9, q4_hy_pend                  // (this layer's mixers made them)
        str     xzr, [x9]
        ldr     x0, [x19, #CTX_IS_Q4]           // v7: the MLP's output into the
        cbz     x0, 16f                         // streams
        ldr     x9, [sp, #QF_START]
        sub     x0, x20, x9
        ldr     x10, [sp, #QF_PASS]             // one pass on the CPU (not two,
        cbnz    x10, 19f                        // for a snapshot or by --batch),
        ldr     x10, [sp, #QF_CUT]              // a layer after this one, and
        cmp     x10, x20                        // that not PLE's: with its
        b.lo    19f                             // mixer's norms
        ldr     x10, [sp, #QF_CPUP]
        cmp     x10, x0
        b.lo    19f
        cmp     x0, #MOE_SMALL
        b.hi    19f
        add     x11, x24, #1
        ldr     x10, [x19, #CTX_N_LAYERS]
        cmp     x11, x10
        b.hs    19f
        ldr     w10, [x22, #HDR7_PLE]
        cmp     x11, x10
        b.eq    19f
        bl      q4_pf_hy_lz
        b       16f
19:     add     x11, x24, #1                    // else, unless it is PLE's or
        ldr     x10, [x19, #CTX_N_LAYERS]       // there is none, in each of its
        cmp     x11, x10                        // passes (q4_pf_hy_pass)
        b.hs    191f
        ldr     w10, [x22, #HDR7_PLE]
        cmp     x11, x10
        b.eq    191f
        ADR_L   x9, q4_hy_pend
        mov     x10, #1
        str     x10, [x9]
        b       16f
191:    bl      q4_pf_hy
16:     ldr     x0, [sp, #QF_START]
        neg     x0, x0
        bl      q35_shift
        add     x24, x24, #1
        b       .Lqp_layer
.Lqp_done:
        ldr     x0, [sp, #QF_START]             // (buf_mq8 as it was)
        neg     x0, x0
        bl      q35_q8rows
        bl      gpux_rend                       // (and PLE's)
        bl      gpux_aend
        bl      gx_dend
        bl      gpux_free
        ldr     x0, [sp, #QF_SAVE_BX]
        str     x0, [x19, #CTX_BUF_BX]
        ldr     x0, [sp, #QF_SAVE_BXB]
        str     x0, [x19, #CTX_BUF_BXB]
        ldr     x0, [sp, #QF_LOGITS]
        cbz     x0, 13f
        ldr     x0, [x19, #CTX_IS_Q4]           // v7: the final mixer of the last
        cbz     x0, 17f                         // token's streams (--head-log:
        ADR_L   x9, g_hlog_fd                   // of each one's)
        ldr     x9, [x9]
        ldr     x24, [sp, #QF_START]
        cmp     x9, #0
        csel    x24, x24, x20, ne
        add     x24, x24, #1
20:     cmp     x24, x20
        b.hs    21f
        mov     x0, x24
        bl      q4_pf_final
        add     x24, x24, #1
        b       20b
21:     mov     x0, x20
        bl      q4_pf_final
        b       18f
17:     sub     x1, x20, #1                     // final norm of the last token,
        mul     x1, x1, x21                     // the LM head
        ldr     x2, [x19, #CTX_BUF_MBX]
        add     x1, x2, x1, lsl #2
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_FINAL_NORM_PTR]
        mov     x3, x21
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
18:
        ADR_L   x0, g_lmh_ptr
        ldr     x0, [x0]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        mov     x4, x21
        SET_KTAB_LMH
        bl      tp_matmul
13:
        .ifdef MOE_PROF
        MPROF   23
        mov     x0, #0                          // the experts' steps, then those
        mov     x1, #7                          // of the layers
        bl      moe_prof_print
        mov     x0, #15
        mov     x1, #9
        bl      moe_prof_print
        mov     x0, #36                         // QSA's groups: the picks and
        mov     x1, #2                          // copies, the attention
        bl      moe_prof_print
        mov     x0, #2                          // v7: the mixers and the adds
        ADR_L   x1, qp_prof7                    // into the streams (slots of
        bl      write_cstr                      // generation, cleared for it)
        mov     x0, #9
        mov     x1, #5
        bl      moe_prof_print
        ADR_L   x9, moe_prof
        stp     xzr, xzr, [x9, #(8 * 9)]
        stp     xzr, xzr, [x9, #(8 * 11)]
        str     xzr, [x9, #(8 * 13)]
        stp     xzr, xzr, [x9, #(8 * 36)]   // (attnh.s: in generation too)
        ADR_L   x9, npu_ring_ns         // the NPU's ring (npu.s): its
        ldp     x23, x24, [x9]          // conversions, and those that ran
        stp     xzr, xzr, [x9]          // before a matmul, not meanwhile
        cbz     x23, 19f
        mov     x25, #16960
        movk    x25, #15, lsl #16       // 1e6
        mov     x0, #2
        ADR_L   x1, qp_ring1
        bl      write_cstr
        ucvtf   d0, x23
        ucvtf   d1, x25
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, qp_ring2
        bl      write_cstr
        ucvtf   d0, x24
        ucvtf   d1, x25
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, qp_ring3
        bl      write_cstr
        mov     x23, #0                 // the groups of 16 rows, by who
20:     mov     x0, #2                  // converted them
        ADR_L   x9, qp_rby
        ldr     x1, [x9, x23, lsl #3]
        bl      write_cstr
        ADR_L   x9, npu_rcnt
        ldr     x1, [x9, x23, lsl #3]
        str     xzr, [x9, x23, lsl #3]
        mov     x0, #2
        bl      write_u64
        add     x23, x23, #1
        cmp     x23, #3
        b.lo    20b
        mov     x0, #2
        ADR_L   x1, qp_rby3
        bl      write_cstr
19:
        .endif
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #QF_SZ
        ret
.Lqp_npu_in:                                    // the NPU: the input norm into
        ldr     x0, [x19, #CTX_IS_Q4]           // the input of the fused
        cbnz    x0, .Lqp_npu_in7                // projection (matmul 4 in an
        ldr     x0, [x27, #D_KIND]              // attention layer: npu_init),
        cmp     x0, #0                          // and into the f32 rows of
        mov     x0, #4                          // buf_bxb (dnb_ba_item reads
        csel    x0, xzr, x0, eq                 // them); its outputs into the
        mov     x1, x26                         // rows of buf_dnb
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        mov     x0, #2
        ADR_L   x9, fb_post
        str     x0, [x9]
        ADR_L   x0, npu_norm_item
        add     x1, x26, #3
        lsr     x1, x1, #2
        bl      tp_for
        ADR_L   x9, fb_post
        str     xzr, [x9]
.Lqp_npu_proj:                                  // the fused projection; while the
        mov     x0, x24                         // NPU runs it, the threads' steps
        bl      npu_mm_go                       // of the pass on its inputs alone
        ldr     x0, [x27, #D_KIND]              // (the rows of buf_bxb): DeltaNet's
        cbnz    x0, 41f                         // b, a and gates, the indexer's
        QP_DNBA                                 // raw keys (and queries past its
        b       42f                             // budget: qsa_pf_pre)
41:     ldr     x0, [x19, #CTX_Q4F]
        tbz     x0, #2, 42f
        mov     x0, x24
        mov     x1, x26
        mov     x2, x25
        bl      qsa_pf_pre
42:     bl      npu_mm_end
        cbnz    x0, .Lqp_npu_err
        ldr     x0, [x27, #D_KIND]              // a DeltaNet layer by key heads,
        cbnz    x0, 43f                         // from the projection's outputs to
        bl      dnb_kh_ok                       // the input of O
        cbz     x0, 43f
        MPROF   16
        mov     x0, #1
        mov     x1, x26
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        ADR_L   x0, dnb_kh_item
        ldr     x1, [x19, #CTX_NKH]
        bl      tp_for
        MPROF   18
        b       .Lqp_npu_o
43:     ldr     x0, [x28, #QP_DNB]
        ldr     x1, [x28, #QP_ROW]
        ldr     x2, [x28, #QP_M]
        stp     x0, x1, [x28, #QP_UD]
        str     x2, [x28, #QP_UM]
        ADR_L   x0, q35_rows_item
        add     x1, x26, #3
        lsr     x1, x1, #2
        bl      tp_for
        MPROF   16
        ldr     x0, [x27, #D_KIND]
        cbnz    x0, .Lqp_attn
        b       .Lqp_dn
.Lqp_npu_out:                                   // the NPU: buf_batt (gated) into
        mov     x0, #1                          // the input of O, O
        mov     x1, x26
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        ADR_L   x0, dnb_qn_item
        add     x1, x26, #3
        lsr     x1, x1, #2
        bl      tp_for
.Lqp_npu_o:
        mov     x0, x24
        bl      npu_mm_run
        cbnz    x0, .Lqp_npu_err
        ldr     x0, [x19, #CTX_IS_Q4]
        cbnz    x0, .Lqp_npu_out7
        ldr     x0, [x27, #D_POST]              // the residual, the post-attention
        add     x0, x0, x22                     // norm: f32 rows of buf_mbxb (the
        ADR_L   x9, fb_norm                     // experts' input) and the input
        str     x0, [x9]                        // of the shared expert's gate/up
        mov     x0, #1
        ADR_L   x9, fb_res
        str     x0, [x9]
        mov     x0, #2
        ADR_L   x9, fb_post
        str     x0, [x9]
        mov     x0, #2
        mov     x1, x26
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        ADR_L   x0, npu_norm_item
        add     x1, x26, #3
        lsr     x1, x1, #2
        bl      tp_for
        ADR_L   x9, fb_post
        str     xzr, [x9]
.Lqp_npu_sh:
        MPROF   21
        mov     x0, x24                         // the shared expert: gate/up,
        bl      npu_mm_run                      // SwiGLU into the input of down,
        cbnz    x0, .Lqp_npu_err                // down, its outputs times the
        mov     x0, #3                          // gate onto the residual
        mov     x1, x26
        mov     x2, x24
        mov     x3, #0
        bl      npu_mm_in
        add     x1, x26, #3
        lsr     x1, x1, #2                      // groups of four tokens
        lsl     x2, x1, #2
        ADR_L   x9, npu_nrt                     // with the router's logits: each
        ldr     x9, [x9]                        // token's experts too
        cbz     x9, 21f
        add     x2, x2, x1
        ADR_L   x9, mr_router                   // (its rows, for the best ones)
        ldr     x10, [x27, #D_ROUTER]
        add     x10, x10, x22
        str     x10, [x9]
        R16     x10, x24, R16_ROUTER, x11
        str     x10, [x9, #16]
        ADR_L   x9, mr_npu                      // (the tokens from the prompt's
        ldr     x10, [x9]                       // first that have them)
        ldr     x11, [sp, #QF_START]
        add     x11, x11, x10
        cmp     x11, x25
        b.ne    21f
        add     x10, x10, x26
        str     x10, [x9]
21:     ADR_L   x0, q35_shsel_item
        mov     x1, x2
        bl      tp_for
        add     x9, x25, x26                    // tokens to come, and the
        cmp     x9, x20                         // experts of all so far known:
        b.hs    22f                             // the weights of those with the
        ldr     x1, [sp, #QF_START]             // most for the NPU, ahead (npux.s)
        sub     x2, x9, x1
        ADR_L   x9, mr_npu
        ldr     x9, [x9]
        cmp     x9, x2
        b.ne    22f
        mov     x0, x24
        sub     x3, x20, x1
        bl      nx_plan
22:     mov     x0, x24
        bl      npu_mm_run
        cbnz    x0, .Lqp_npu_err
        ADR_L   x0, q35_shadd_item
        mov     x1, x26
        bl      tp_for
        add     x9, x25, x26                    // tokens to come: groups of the
        cmp     x9, x20                         // experts of those so far need not
        b.hs    23f                             // wait for them (early.s)
        ldr     x1, [sp, #QF_START]
        sub     x2, x9, x1
        ADR_L   x9, mr_npu
        ldr     x9, [x9]
        cmp     x9, x2
        b.ne    23f
        and     x2, x2, #~3                     // (moe_rrest_item chooses again
        mov     x0, x24                         // from a multiple of 4 on)
        bl      me_pass
23:     ADR_L   x9, fb_npu
        str     xzr, [x9]
        b       .Lqp_next
.Lqp_npu_in7:                                   // v7: the attention mixer of the
        mov     x0, x25
        bl      q4_pf_hy_pass
        ldr     x0, [x19, #CTX_DESC7]           // streams (matmuls 5 and 6), its
        add     x0, x0, x24, lsl #7             // means into the rows of buf_bxb
        mov     x1, x26                         // and the input of the fused
        mov     x2, x25                         // projection (matmul 4 in an
        ldr     x3, [x19, #CTX_BUF_BINJ]        // attention layer)
        mov     x4, #0
        mov     x5, #5
        mov     x6, x24
        ldr     x7, [x27, #D_KIND]
        cmp     x7, #0
        mov     x7, #4
        csel    x7, xzr, x7, eq
        bl      q35_mixn
        cbnz    x0, .Lqp_npu_err
        MPROF   9
        b       .Lqp_npu_proj
.Lqp_npu_out7:                                  // v7: the outputs of O into the
        MPROF   10                              // streams, then the MLP mixer
        ldr     x0, [x19, #CTX_DESC7]           // (q35_mixn: matmuls 7 and 8;
        add     x0, x0, x24, lsl #7             // buf_bx = 0 for the MLP's sum),
        add     x0, x0, #D7_FNORM               // its means into buf_bxb and the
        mov     x1, x26                         // input of gate/up (slot 11, the
        mov     x2, x25                         // adds into the streams, is in
        ldr     x3, [x19, #CTX_BUF_INJF]        // slot 12 on the NPU)
        add     x3, x3, x25, lsl #4
        mov     x4, #1
        mov     x5, #7
        mov     x6, x24
        mov     x7, #2
        bl      q35_mixn
        cbnz    x0, .Lqp_npu_err
        MPROF   12
        b       .Lqp_npu_sh
.Lqp_npu_err:
        mov     x0, #2
        ADR_L   x1, msg_npu_err
        bl      write_cstr
        mov     x0, #1
        b       sys_exit_group

// uint64 qp_even(uint64 n x0, uint64 most x1) -> x0: the tokens of a pass when
// n tokens run in passes of equal size, up to `most` (n or `most` 0: 0). Leaf,
// x9.
qp_even:
        cbz     x1, 1f
        cbz     x0, 2f
        add     x9, x0, x1
        sub     x9, x9, #1
        udiv    x9, x9, x1                      // passes
        add     x0, x0, x9
        sub     x0, x0, #1
        udiv    x0, x0, x9
        ret
1:      mov     x0, #0
2:      ret

// void q35_shift(int64 rows x0): the prompt's per-token buffers that the
// experts, q4_pf_streams and q4_pf_hy index from token 0 (buf_mbx, buf_mbxb,
// buf_my, buf_msel, buf_mq8, buf_mh, buf_injf) moved by that many rows, so
// that a prompt from start runs them over its tokens only. Leaf.
q35_shift:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        lsl     x11, x10, #2                    // a row of dim floats
        mul     x11, x11, x0
        .irp    f, MBX, MBXB
        ldr     x12, [x9, #CTX_BUF_\f]
        add     x12, x12, x11
        str     x12, [x9, #CTX_BUF_\f]
        .endr
        lsl     x12, x11, #2                    // HC rows of dim
        ldr     x13, [x9, #CTX_BUF_MH]
        add     x13, x13, x12
        str     x13, [x9, #CTX_BUF_MH]
        ldr     x13, [x9, #CTX_N_USED]          // n_used rows of dim
        mul     x12, x11, x13
        ldr     x13, [x9, #CTX_BUF_MY]
        add     x13, x13, x12
        str     x13, [x9, #CTX_BUF_MY]
        add     x12, x10, x10, lsr #2           // a quantized row: dim * 5 / 4
        mul     x12, x12, x0
        ldr     x13, [x9, #CTX_BUF_MQ8]
        add     x13, x13, x12
        str     x13, [x9, #CTX_BUF_MQ8]
        lsl     x12, x0, #6                     // choices: 64 bytes a token
        ldr     x13, [x9, #CTX_BUF_MSEL]
        add     x13, x13, x12
        str     x13, [x9, #CTX_BUF_MSEL]
        lsl     x12, x0, #4                     // HC weights: 16 bytes
        ldr     x13, [x9, #CTX_BUF_INJF]
        add     x13, x13, x12
        str     x13, [x9, #CTX_BUF_INJF]
        ret

// void q35_q8rows(int64 rows x0): buf_mq8 back by that many rows. They hold the
// experts' inputs of one layer, which nothing reads after it, so those of a run
// begin at the buffer's first row, wherever the run starts: q35_prefill moves it
// back by its start, and forth at the end. (In the GPU's memory it has as many
// rows as the longest run and no more: gxdirect.s.) Leaf, x9-x11.
q35_q8rows:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        add     x10, x10, x10, lsr #2           // a quantized row: dim * 5 / 4
        ldr     x11, [x9, #CTX_BUF_MQ8]
        msub    x11, x10, x0, x11
        str     x11, [x9, #CTX_BUF_MQ8]
        ret

// uint64 q35_snap_bytes(void) -> x0: the bytes of a snapshot of the state a
// prompt leaves for the positions after it (q35_snap)
// void q35_snap(uint64 restore x0, void *buf x1): that state into buf
// (restore 0) or back from it (1): the DeltaNet slots; in v7 also the QSA
// rings of the raw keys of the current block, PLE's ring and its context.
// The KV cache and QSA's block keys before the position stay valid in place,
// so the next prompt that extends this one runs from there (q35_prefill's
// start, --serve). Leaf but for memcpy-like loops.
q35_snap_bytes:
        ADR_L   x9, g_dn_bytes
        ldr     x0, [x9]
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_IS_Q4]
        cbz     x10, 9f
        ldr     x10, [x9, #CTX_N_LAYERS]        // QSA rings: 4 KiB a layer (the
                                                // trunk's: the MTP block's entries
                                                // are only ever of kept tokens)
        add     x0, x0, x10, lsl #12
        ldr     x10, [x9, #CTX_DIM]             // PLE's ring, its context
        mov     x11, #(PLE_RING * HC * 4)
        madd    x0, x10, x11, x0
        add     x0, x0, #64
9:      ret
q35_snap:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0                         // restore
        mov     x20, x1                         // the snapshot's next byte
        ADR_L   x21, g_ctx
        ADR_L   x9, snp_nodn                    // (--mtp-spec: the slots stay,
        ldr     x9, [x9]                        // a pass writes the other ones)
        cbnz    x9, 7f
        ADR_L   x9, snp                         // the DeltaNet slots: chunks of
        ldr     x0, [x21, #CTX_BUF_DN]          // SNP_CHUNK bytes, items of the
        ADR_L   x10, g_dn_bytes                 // pool (q35_snap_item)
        ldr     x1, [x10]
        stp     x0, x20, [x9]
        stp     x1, x19, [x9, #16]
        add     x20, x20, x1
        mov     x9, #SNP_CHUNK
        sub     x9, x9, #1
        add     x1, x1, x9
        lsr     x1, x1, #SNP_SHIFT
        ADR_L   x0, q35_snap_item
        bl      tp_for
7:      ldr     x9, [x21, #CTX_IS_Q4]
        cbz     x9, 8f
        ADR_L   x9, qsa_ring
        ldr     x0, [x9]
        ldr     x1, [x21, #CTX_N_LAYERS]
        lsl     x1, x1, #12
        cbz     x0, 1f                          // no indexer: zeros kept
        bl      9f
        b       2f
1:      add     x20, x20, x1
2:      ldr     x0, [x21, #CTX_BUF_RING]
        ldr     x1, [x21, #CTX_DIM]
        mov     x9, #(PLE_RING * HC * 4)
        mul     x1, x1, x9
        bl      9f
        ldr     x9, [x21, #CTX_PLE_CTX]         // the context: 8 bytes, its
        cbz     x19, 3f                         // own 64 in the snapshot
        ldr     x9, [x20]
        str     x9, [x21, #CTX_PLE_CTX]
3:      str     x9, [x20]
        add     x20, x20, #64
8:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
9:      mov     x2, x20                         // x1 bytes (a multiple of 32)
        add     x20, x20, x1                    // between x0 and the snapshot
        cbz     x19, snp_copy
        mov     x3, x0                          // restore: snapshot -> x0
        mov     x0, x2
        mov     x2, x3
snp_copy:                                       // x1 bytes from x0 to x2 (both on)
        cbz     x1, 12f
11:     ldp     q0, q1, [x0], #32
        stp     q0, q1, [x2], #32
        subs    x1, x1, #32
        b.hi    11b
12:     ret

// void q35_snap_layer(uint64 l x0): q35_prefill between two passes of layer l,
// at q35_cut: what the layer carries over from the tokens before it into
// q35_cut's snapshot, where q35_snap puts it: a DeltaNet layer's slot (its
// heads on the GPU into it first: gx_dsync), the QSA ring; on PLE's layer,
// before its next tokens, PLE's ring and context.
q35_snap_layer:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        ADR_L   x9, q35_cut
        ldr     x20, [x9, #8]                   // the snapshot
        ADR_L   x21, g_ctx
        ldr     x9, [x21, #CTX_LAYERS_PTR]
        add     x9, x9, x19, lsl #7
        ldr     x9, [x9, #D_KIND]
        cbnz    x9, 1f
        bl      gx_dsync
        bl      dn_slot_bytes
        ADR_L   x9, g_dn_off
        ldr     x10, [x9, x19, lsl #3]
        ldr     x11, [x21, #CTX_BUF_DN]
        add     x11, x11, x10
        add     x12, x20, x10
        ADR_L   x9, snp                         // (q35_snap_item)
        stp     x11, x12, [x9]
        stp     x0, xzr, [x9, #16]
        add     x1, x0, #(SNP_CHUNK - 4096)
        add     x1, x1, #4095
        lsr     x1, x1, #SNP_SHIFT
        ADR_L   x0, q35_snap_item
        bl      tp_for
1:      ldr     x9, [x21, #CTX_IS_Q4]
        cbz     x9, 9f
        ADR_L   x9, g_dn_bytes
        ldr     x9, [x9]
        add     x20, x20, x9
        ADR_L   x9, qsa_ring
        ldr     x0, [x9]
        cbz     x0, 2f                          // no indexer
        lsl     x9, x19, #12
        add     x0, x0, x9
        add     x2, x20, x9
        mov     x1, #4096
        bl      snp_copy
2:      ldr     x9, [x21, #CTX_Q4F]             // (Q4F_PLE)
        tbz     x9, #1, 9f
        ldr     x9, [x21, #CTX_MMAP_BASE]
        ldr     w9, [x9, #HDR7_PLE]
        cmp     x9, x19
        b.ne    9f
        ldr     x9, [x21, #CTX_N_LAYERS]
        add     x2, x20, x9, lsl #12
        ldr     x0, [x21, #CTX_BUF_RING]
        ldr     x1, [x21, #CTX_DIM]
        mov     x9, #(PLE_RING * HC * 4)
        mul     x1, x1, x9
        bl      snp_copy
        ldr     x9, [x21, #CTX_PLE_CTX]
        str     x9, [x2]
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q35_snap_slots(const void *snap x0, uint64 first x1, uint64 last x2):
// the rings' slots of positions first .. last back from a snapshot of
// q35_snap without the DeltaNet slots (main.s, spec_snapshot): QSA's raw keys
// of each layer (slot pos mod QSA_R) and PLE's convolution history (pos mod
// PLE_RING). For a --mtp-spec pass that keeps its first tokens only: the
// later ones rewrote these slots, which hold positions the next ones read.
// Leaf, x3-x14, v0, v1.
q35_snap_slots:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_IS_Q4]
        cbz     x10, 9f
        ldr     x10, [x9, #CTX_N_LAYERS]
        ldr     x11, [x9, #CTX_DIM]
        mov     x12, #(HC * 4)
        mul     x11, x11, x12                   // bytes of a PLE slot
        ADR_L   x12, qsa_ring
        ldr     x12, [x12]
        ldr     x13, [x9, #CTX_BUF_RING]
        add     x14, x0, x10, lsl #12           // PLE's ring in the snapshot
1:      cmp     x1, x2
        b.hi    9f
        cbz     x12, 4f                         // no indexer
        and     x3, x1, #(QSA_R - 1)
        lsl     x3, x3, #9                      // the slot's 512 bytes
        mov     x4, #0                          // layer
2:      add     x5, x0, x4, lsl #12
        add     x5, x5, x3
        add     x6, x12, x4, lsl #12
        add     x6, x6, x3
        mov     x7, #512
3:      ldp     q0, q1, [x5], #32
        stp     q0, q1, [x6], #32
        subs    x7, x7, #32
        b.ne    3b
        add     x4, x4, #1
        cmp     x4, x10
        b.lo    2b
4:      mov     x3, #PLE_RING
        udiv    x4, x1, x3
        msub    x4, x4, x3, x1
        mul     x4, x4, x11
        add     x5, x14, x4
        add     x6, x13, x4
        mov     x7, x11
5:      ldp     q0, q1, [x5], #32
        stp     q0, q1, [x6], #32
        subs    x7, x7, #32
        b.ne    5b
        add     x1, x1, #1
        b       1b
9:      ret

// void q35_snap_item(uint64 i x0): chunk i of q35_snap's copy of the
// DeltaNet slots (snp: the slots, the snapshot's part, its bytes, restore)
q35_snap_item:
        ADR_L   x9, snp
        ldp     x10, x11, [x9]
        ldp     x12, x13, [x9, #16]
        lsl     x14, x0, #SNP_SHIFT             // the chunk's offset
        sub     x1, x12, x14
        mov     x15, #SNP_CHUNK
        cmp     x1, x15
        csel    x1, x1, x15, lo                 // its bytes (a multiple of 32)
        add     x0, x10, x14                    // the slots -> the snapshot,
        add     x2, x11, x14                    // or back
        cbz     x13, 1f
        mov     x3, x0
        mov     x0, x2
        mov     x2, x3
1:      cbz     x1, 3f
2:      ldp     q0, q1, [x0], #32
        stp     q0, q1, [x2], #32
        subs    x1, x1, #32
        b.hi    2b
3:      ret

// int q35_mixn(const uint64 *slots x0, uint64 B x1, uint64 pos0 x2, float
// *inj x3, uint64 zbx x4, uint64 m x5, uint64 layer x6, uint64 next x7) -> 0,
// or the NPU's error: q4_pf_mix for a pass on the NPU, its matmuls there,
// the threads' steps between two matmuls in one item per four tokens (one
// 64-byte line of each plane of the NPU's inputs and outputs, q35_grp_item),
// each step on rows still in the core's cache. Before matmul m (down and
// inject: the attention mixer's 5, the MLP's 7), the normalized streams into
// rows of buf_bhn and in fp16 into its input; for the MLP's mixer first the
// outputs of O into rows of buf_bxb and into the streams (q4_hadd_item by
// the attention mixer's weights, as q4_pf_hadd). Then its outputs r into
// rows of buf_bhr (lr + HC values rounded up to 32, zeros past them), silu of
// them and the streams' weights into inj (q4_lo_item), silu(r) into the
// input of m + 1 (up). Then the gated means of the streams by its outputs
// (the gates' logits, read in place by q4_meang) into the blocks' inputs in
// buf_bxb and the input of matmul next (the fused projection or gate/up),
// for the last group of fewer than four tokens through rows of buf_bhg. The
// same operations on the same values as the steps one by one: the same bits.
q35_mixn:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        mov     x20, x1                         // B
        bl      q4_sigt_fill                    // the gates' table, once (q4.s)
        mov     x21, x5                         // m
        mov     x22, x6                         // layer
        mov     x25, x7                         // next
        mov     x27, x2                         // pos0
        ADR_L   x19, g_ctx
        ADR_L   x23, qp
        ldr     x9, [x19, #CTX_HC_LR]
        add     x9, x9, #(HC + 31)
        and     x9, x9, #~31                    // m's N: the values of an r row
        lsl     x24, x9, #2                     // its bytes
        mov     x5, x24
        bl      q4_pf_mix_set
        mov     x0, x21                         // m: the normalized streams, a row
        mov     x1, x20                         // of buf_bhn (HC dim values) a
        mov     x2, x22                         // token
        mov     x3, #0
        bl      npu_mm_in
        ldr     x0, [x19, #CTX_BUF_BHN]
        ldr     x1, [x19, #CTX_DIM]
        lsl     x1, x1, #2
        lsl     x2, x1, #2
        stp     x0, x2, [x23, #QP_PD]
        str     x1, [x23, #QP_PK]
        ADR_L   x9, q4_hn_item
        stp     xzr, x9, [x23, #QP_GR]
        str     xzr, [x23, #QP_GF2]
        cmp     x21, #7                         // the MLP's mixer: O's outputs
        b.ne    1f                              // first, a row of buf_bxb a token,
        mov     x0, x20                         // into the streams
        mov     x1, x27
        ldr     x2, [x19, #CTX_BUF_BINJ]
        bl      q4_pf_hadd_set
        ldr     x0, [x19, #CTX_BUF_BXB]
        ldr     x1, [x19, #CTX_DIM]
        lsl     x2, x1, #2
        stp     x0, x2, [x23, #QP_UD]
        str     x1, [x23, #QP_UM]
        mov     x9, #1
        ADR_L   x10, q4_hadd_item
        ADR_L   x11, q4_hn_item
        stp     x9, x10, [x23, #QP_GR]
        str     x11, [x23, #QP_GF2]
1:      ADR_L   x0, q35_hn4_item
        add     x1, x20, #3
        lsr     x1, x1, #2
        bl      tp_for
        bl      q4_pf_hy_done
        mov     x0, x22
        bl      npu_mm_run
        cbnz    x0, 9f
        ldr     x0, [x19, #CTX_BUF_BHR]         // r: its rows, silu and the weights
        stp     x0, x24, [x23, #QP_UD]          // (q4_lo_item), silu(r) (lr values
        lsr     x1, x24, #2                     // a row) into the input of up
        str     x1, [x23, #QP_UM]
        stp     x0, x24, [x23, #QP_PD]
        ldr     x1, [x19, #CTX_HC_LR]
        str     x1, [x23, #QP_PK]
        mov     x9, #1
        ADR_L   x10, q4_lo_item
        stp     x9, x10, [x23, #QP_GR]
        str     xzr, [x23, #QP_GF2]
        add     x0, x21, #1                     // up
        mov     x1, x20
        mov     x2, x22
        mov     x3, #0
        bl      npu_mm_in
        ADR_L   x0, q35_grp_item
        add     x1, x20, #3
        lsr     x1, x1, #2
        bl      tp_for
        mov     x0, x22
        bl      npu_mm_run
        cbnz    x0, 9f
        ldr     x0, [x19, #CTX_BUF_BHG]         // the means: through rows of the
        ldr     x1, [x19, #CTX_DIM]             // gates' logits (HC dim) in the
        lsl     x1, x1, #2                      // last group of fewer tokens
        lsl     x2, x1, #2                      // (q4_mean_item), into the rows
        stp     x0, x2, [x23, #QP_UD]           // of buf_bxb (dim values) and the
        str     x1, [x23, #QP_UM]               // input of next
        ldr     x0, [x19, #CTX_BUF_BXB]
        lsr     x2, x1, #2
        stp     x0, x1, [x23, #QP_PD]
        str     x2, [x23, #QP_PK]
        mov     x9, #1
        ADR_L   x10, q4_mean_item
        stp     x9, x10, [x23, #QP_GR]
        str     xzr, [x23, #QP_GF2]
        mov     x0, x25
        mov     x1, x20
        mov     x2, x22
        mov     x3, #0
        bl      npu_mm_in
        add     x1, x20, #3
        lsr     x1, x1, #2                      // the pass's groups of four
        ADR_L   x9, tp_n_threads                // tokens: equal parts of up to
        ldr     x9, [x9]                        // four of them, as many for
        add     x10, x1, x9, lsl #2             // each thread
        sub     x10, x10, #1
        udiv    x10, x10, x9
        lsr     x10, x10, #2
        mul     x1, x10, x9
        str     x1, [x23, #QP_MI]
        ADR_L   x0, q35_mnp_item
        bl      tp_for
        mov     x0, #0
9:      ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void q35_grp_item(uint64 g x0): q35_mixn's steps of tokens 4 g .. 4 g + 3
// of the pass (fewer in the last group) one after the other on one core: the
// outputs of the last matmul into their rows (q35_rows_item) when QP_GR, then
// per token the item QP_GF1 and then QP_GF2 (0: none), then their rows into
// the input of the next matmul (q35_pack_item)
q35_grp_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x21, x0                         // g
        lsl     x19, x0, #2                     // t
        ADR_L   x9, tp_ab_b
        ldr     x20, [x9]
        add     x9, x19, #4
        cmp     x20, x9
        csel    x20, x20, x9, lo                // the group's end
        ADR_L   x22, qp
        ldr     x9, [x22, #QP_GR]
        cbz     x9, 1f
        bl      q35_rows_item
1:      mov     x0, x19
        ldr     x9, [x22, #QP_GF1]
        blr     x9
        ldr     x9, [x22, #QP_GF2]
        cbz     x9, 2f
        mov     x0, x19
        blr     x9
2:      add     x19, x19, #1
        cmp     x19, x20
        b.lo    1b
        mov     x0, x21
        bl      q35_pack_item
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q35_hn4_item(uint64 g x0): q35_mixn's first step of tokens 4 g .. 4 g +
// 3: four tokens by q4_hn4 from the streams into the planes of the input, the
// last group of fewer by q35_grp_item (through rows of buf_bhn)
q35_hn4_item:
        lsl     x1, x0, #2                      // t0
        ADR_L   x9, tp_ab_b
        ldr     x9, [x9]
        sub     x9, x9, x1
        cmp     x9, #4
        b.lo    q35_grp_item
        mov     x0, x1
        ADR_L   x9, qp
        ldr     x1, [x9, #QP_GR]                // the MLP's mixer: O's outputs
        b       q4_hn4_g

// void q35_mnp_item(uint64 i x0): part i of QP_MI of q35_mixn's means: about
// as many groups of four tokens as the others, at most four, which q4_meang
// takes at once on the planes of up's outputs and of next's input, as far as
// one tile of both holds them; the last group of fewer tokens by q35_grp_item
// (rows of buf_bhg, q4_mean_item, rows of buf_bxb)
q35_mnp_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x9, tp_ab_b
        ldr     x9, [x9]
        add     x9, x9, #3
        lsr     x9, x9, #2                      // the pass's groups
        ADR_L   x10, qp
        ldr     x10, [x10, #QP_MI]
        mul     x19, x0, x9
        add     x20, x19, x9
        udiv    x19, x19, x10                   // the part's first group, the one
        udiv    x20, x20, x10                   // after its last
1:      cmp     x19, x20
        b.hs    9f
        lsl     x0, x19, #2                     // t0
        ADR_L   x9, tp_ab_b
        ldr     x9, [x9]
        sub     x9, x9, x0
        lsr     x9, x9, #2                      // full groups from there
        cbz     x9, 3f
        sub     x21, x20, x19
        cmp     x9, x21
        csel    x21, x9, x21, lo
        bl      npu_lines4
        lsr     x9, x4, #2                      // the groups left in the tiles
        cmp     x9, x21
        csel    x21, x9, x21, lo
        lsl     x4, x19, #2
        mov     x5, x21
        bl      q4_meang
        add     x19, x19, x21
        b       1b
3:      mov     x0, x19
        bl      q35_grp_item
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q35_shsel_item(uint64 i x0): npu_silu_item of the shared expert for the
// four quarters of each group of four tokens, then moe_nsel_item for each group
q35_shsel_item:
        ADR_L   x9, tp_ab_b
        ldr     x9, [x9]
        add     x9, x9, #3
        and     x9, x9, #~3
        subs    x9, x0, x9
        b.lo    npu_silu_item
        mov     x0, x9
        b       moe_nsel_item

// void q35_pack_item(uint64 g x0): the rows of tokens 4 g .. 4 g + 3 of the
// pass (fewer in the last group; QP_PD, QP_PS bytes apart, QP_PK values a
// row: buf_bxb's, or the mixers' in q35_mixn) in fp16 into the input of the
// next matmul, four tokens in one 64-byte line of each plane.
q35_pack_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        lsl     x19, x0, #2                     // t0
        ADR_L   x9, tp_ab_b
        ldr     x20, [x9]
        sub     x20, x20, x19
        cmp     x20, #4
        mov     x9, #4
        csel    x20, x20, x9, lo                // tokens of the group
        ADR_L   x9, qp
        ldr     x22, [x9, #QP_PD]
        ldr     x21, [x9, #QP_PS]
        madd    x22, x19, x21, x22              // row t0
        cmp     x20, #4
        b.lo    1f
        mov     x0, x19
        mov     x1, x22
        mov     x2, x21
        mov     x3, #0
        ldr     x4, [x9, #QP_PK]
        lsr     x4, x4, #3
        bl      npu_scatter4
        b       9f
1:      mov     x0, x19                         // the last group: one token at
        mov     x1, x22                         // a time
        mov     x2, #0
        ADR_L   x9, qp
        ldr     x3, [x9, #QP_PK]
        lsr     x3, x3, #3
        bl      npu_scatter
        add     x19, x19, #1
        add     x22, x22, x21
        subs    x20, x20, #1
        b.ne    1b
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void q35_rows_item(uint64 g x0): the NPU's outputs of the last matmul
// (QP_UM values: the fused projection, or O in v7) for tokens 4 g .. 4 g + 3
// of the pass (fewer in the last group) into their f32 rows (QP_UD, QP_US
// bytes apart: buf_dnb, or buf_bxb), which the CPU's items of the pass read.
q35_rows_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        lsl     x19, x0, #2                     // t0
        ADR_L   x9, tp_ab_b
        ldr     x20, [x9]
        sub     x20, x20, x19
        cmp     x20, #4
        mov     x9, #4
        csel    x20, x20, x9, lo                // tokens of the group
        mov     x21, #0
        bl      npu_copies
        cbnz    x0, 5f
        cmp     x20, #4
        b.lo    1f
        mov     x0, x19                         // four tokens: one 64-byte line
        ADR_L   x9, qp                          // of each plane
        ldr     x3, [x9, #QP_UD]
        ldr     x4, [x9, #QP_US]
        madd    x3, x19, x4, x3
        ldr     x2, [x9, #QP_UM]
        lsr     x2, x2, #2
        mov     x1, #0
        mov     x5, #0
        bl      npu_gather4
        b       9f
1:      add     x0, x19, x21                    // the last group: one token at
        ADR_L   x9, qp                          // a time
        ldr     x3, [x9, #QP_UD]
        ldr     x4, [x9, #QP_US]
        madd    x3, x0, x4, x3
        ldr     x2, [x9, #QP_UM]
        lsr     x2, x2, #2
        mov     x1, #0
        mov     x4, #0
        bl      npu_gather
        add     x21, x21, #1
        cmp     x21, x20
        b.lo    1b
        b       9f
5:      str     x0, [sp, #40]                   // the outputs in three copies, x0
6:      ADR_L   x9, qp                          // planes apart (in fours): their
        ldr     x3, [x9, #QP_UD]                // sums
        ldr     x4, [x9, #QP_US]
        madd    x3, x19, x4, x3
        ldr     x2, [x9, #QP_UM]
        lsr     x2, x2, #2
        ldr     x1, [sp, #40]
        mul     x1, x1, x21
        cmp     x20, #4
        b.lo    7f
        mov     x0, x19
        mov     x5, x21
        bl      npu_gather4
        b       8f
7:      str     x20, [sp, #-16]!
71:     sub     x20, x20, #1
        add     x0, x19, x20
        ADR_L   x9, qp
        ldr     x3, [x9, #QP_UD]
        ldr     x4, [x9, #QP_US]
        madd    x3, x0, x4, x3
        ldr     x2, [x9, #QP_UM]
        lsr     x2, x2, #2
        ldr     x1, [sp, #(16 + 40)]
        mul     x1, x1, x21
        mov     x4, x21
        bl      npu_gather
        cbnz    x20, 71b
        ldr     x20, [sp], #16
8:      add     x21, x21, #1
        cmp     x21, #3
        b.lo    6b
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void dnb_ba_item(uint64 t x0): b and a of token t (its row of buf_bxb)
// into qp_ba[t].
dnb_ba_item:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        ADR_L   x9, g_ctx
        ldr     x21, [x9, #CTX_DIM]
        ldr     x10, [x9, #CTX_NVH]
        lsl     x22, x10, #1                    // rows left
        ldr     x19, [x9, #CTX_BUF_BXB]
        mul     x10, x0, x21
        add     x19, x19, x10, lsl #2
        ADR_L   x20, qp_ba
        add     x20, x20, x0, lsl #9
        ADR_L   x9, qp
        ldr     x23, [x9, #QP_BA]
        lsl     x24, x21, #2
        ldr     x25, [x9, #QP_BA16]             // BF16 rows (q4_rows_bf16): by
        cbz     x25, 1f                         // moe_dot4_bf16, bit for bit
        mov     x23, x25
        lsr     x24, x24, #1
1:      mov     x0, x19
        mov     x1, x23
        add     x2, x1, x24
        add     x3, x2, x24
        add     x4, x3, x24
        add     x23, x4, x24
        mov     x5, x21
        mov     x6, x20
        mov     x7, #4
        cbnz    x25, 2f
        bl      moe_dot4
        b       3f
2:      bl      moe_dot4_bf16
3:      add     x20, x20, #16
        subs    x22, x22, #4
        b.hi    1b
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// DN_COPY src, dst, bytes, tmp: bytes (a multiple of 64) from src to dst, each
// 64-byte line of dst zeroed first with DC ZVA (no read of the line it
// replaces) when DCZID_EL0 allows 64-byte blocks; clobbers v0-v3, tmp, and
// leaves src and dst as they were.
        .macro  DN_COPY src, dst, bytes, tmp
        stp     \src, \dst, [sp, #-16]!
        mrs     \tmp, dczid_el0
        and     \tmp, \tmp, #0x1f
        cmp     \tmp, #4                       // BS 4 (64 bytes), DZP 0
        mov     \tmp, #\bytes
        b.ne    92f
91:     ldp     q0, q1, [\src], #32
        ldp     q2, q3, [\src], #32
        dc      zva, \dst
        stp     q0, q1, [\dst], #32
        stp     q2, q3, [\dst], #32
        subs    \tmp, \tmp, #64
        b.ne    91b
        b       93f
92:     ldp     q0, q1, [\src], #32
        ldp     q2, q3, [\src], #32
        stp     q0, q1, [\dst], #32
        stp     q2, q3, [\dst], #32
        subs    \tmp, \tmp, #64
        b.ne    92b
93:     ldp     \src, \dst, [sp], #16
        .endm

// void dnb_bas_item(uint64 i x0): dnb_ba_item's rows 4 i .. 4 i + 3 for every
// token of the pass: the rows read from memory once for a few tokens, by all
// the cores, and not once a token by its core.
dnb_bas_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x9, g_ctx
        ldr     x21, [x9, #CTX_DIM]
        ldr     x19, [x9, #CTX_BUF_BXB]
        ADR_L   x20, qp_ba
        add     x20, x20, x0, lsl #4
        ADR_L   x9, qp
        ldr     x22, [x9, #QP_B]
        lsl     x24, x21, #2                    // a row's bytes
        ldr     x23, [x9, #QP_BA]
        ldr     x10, [x9, #QP_BA16]
        cbz     x10, 1f
        mov     x23, x10
        lsr     x24, x24, #1
1:      lsl     x11, x24, #2
        madd    x23, x0, x11, x23               // row 4 i
2:      mov     x0, x19
        mov     x1, x23
        add     x2, x1, x24
        add     x3, x2, x24
        add     x4, x3, x24
        mov     x5, x21
        mov     x6, x20
        mov     x7, #4
        cmp     x24, x21, lsl #2
        b.ne    3f
        bl      moe_dot4
        b       4f
3:      bl      moe_dot4_bf16
4:      add     x19, x19, x21, lsl #2           // the next token
        add     x20, x20, #512
        subs    x22, x22, #1
        b.ne    2b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void dnb_conv_item(uint64 i x0): the convolution of channels 128 i ..
// 128 i + 127 for the pass's tokens in turn (their rows of buf_dnb). With
// dn_delta (--mtp-spec), first the trunk's history from the set of the last
// pass's last draft taken (dn_hsrc), then the confirmed token's update of the
// trunk's and before each draft a copy into its own set of slots (dn_dlt).
dnb_conv_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_NKH]
        ldr     x11, [x9, #CTX_NVH]
        add     x10, x11, x10, lsl #1
        lsl     x19, x10, #9                    // plane bytes: channels * 4
        lsl     x20, x0, #9                     // the block's byte offset
        ADR_L   x9, qp
        ldr     x21, [x9, #QP_S]
        ADR_L   x10, g_ctx
        ldr     x10, [x10, #CTX_NVH]
        add     x21, x21, x10, lsl #16          // the history
        add     x21, x21, x20
        mov     x25, x21                        // (the trunk's)
        ADR_L   x9, qp                          // 512 bytes of each of 7 planes:
        ldr     x9, [x9, #QP_CONV]              // too short for the core's own
        add     x9, x9, x20                     // prefetches
        mov     x11, x21
        mov     x10, #7
5:      cmp     x10, #4
        csel    x11, x9, x11, eq                // after the history, the taps
        .irp    o, 0, 64, 128, 192, 256, 320, 384, 448
        prfm    pldl1keep, [x11, #\o]
        .endr
        add     x11, x11, x19
        subs    x10, x10, #1
        b.ne    5b
        ADR_L   x9, dn_delta
        ldr     x9, [x9]
        ADR_L   x10, dn_hsrc
        ldr     x10, [x10]
        cmp     x9, #0
        ccmp    x10, #0, #4, ne
        b.eq    4f
        add     x21, x25, x10
        mov     x13, x25
        bl      dnb_hist
        mov     x21, x25
4:      ADR_L   x9, qp
        ldr     x22, [x9, #QP_CONV]
        add     x22, x22, x20
        ldr     x23, [x9, #QP_DNB]
        add     x23, x23, x20
        ldr     x24, [x9, #QP_B]
        mov     x26, #0                         // tokens done
        mov     x27, #0                         // the set of slots (dn_dlt)
1:      cmp     x26, x24
        b.hs    2f
        mov     x0, x23
        mov     x1, x21
        mov     x2, x22
        mov     x3, #128
        mov     x4, x19
        bl      dn_conv
        ADR_L   x9, qp
        ldr     x9, [x9, #QP_ROW]
        add     x23, x23, x9
        add     x26, x26, #1
        cmp     x26, x24                        // the last token: no copy
        b.hs    1b
        ADR_L   x9, dn_delta
        ldr     x9, [x9]
        cbz     x9, 1b
        ADR_L   x9, dn_dlt
        ldr     x9, [x9, x27, lsl #3]
        add     x27, x27, #1
        add     x13, x25, x9
        bl      dnb_hist
        mov     x21, x13
        b       1b
2:      ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// dnb_hist: the 3 history planes of a block of channels (512 bytes each, x19
// apart) from x21 to x13. Leaf, x11, x12, x14, x15, v0-v3.
dnb_hist:
        mov     x11, #3
        mov     x12, x21
        mov     x15, x13
1:      DN_COPY x12, x15, 512, x14
        add     x12, x12, x19
        add     x15, x15, x19
        subs    x11, x11, #1
        b.ne    1b
        ret

// void dnb_norm_item(uint64 t x0): the L2 norms of q (scaled) and k of
// token t.
dnb_norm_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, qp
        ldr     x19, [x9, #QP_DNB]
        ldr     x10, [x9, #QP_ROW]
        madd    x19, x0, x10, x19
        ldr     x20, [x9, #QP_NKH]
        mov     x0, x19
        mov     x1, x20
        ADR_L   x9, dn_consts
        ldr     s0, [x9]
        bl      dn_l2norm
        add     x0, x19, x20, lsl #9
        mov     x1, x20
        fmov    s0, #1.0
        bl      dn_l2norm
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void dnb_head_item(uint64 j x0): value head j over the pass's tokens in
// turn (dn_head_core), the outputs into the tokens' rows of buf_batt; with
// --mtp-spec (dn_delta) dnp_head_item.
dnb_head_item:
        ADR_L   x9, dn_delta
        ldr     x9, [x9]
        cbnz    x9, dnp_head_item
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0                         // j
        ADR_L   x20, qp
        ldr     x28, [x20, #QP_NKH]
        udiv    x10, x19, x28
        msub    x21, x10, x28, x19              // its key head
        ldr     x22, [x20, #QP_DNB]             // the token's row
        ldr     x23, [x20, #QP_B]
        ldr     x24, [x20, #QP_S]
        add     x24, x24, x19, lsl #16          // S of head j
        ADR_L   x9, g_ctx
        ldr     x25, [x9, #CTX_BUF_BATT]
        add     x25, x25, x19, lsl #9           // its output in the token's row
        ldr     x26, [x9, #CTX_Q_DIM]
        lsl     x26, x26, #2
        ADR_L   x27, qp_gates
        add     x27, x27, x19, lsl #2
1:      cbz     x23, 2f
        add     x2, x22, x21, lsl #9            // q
        add     x9, x21, x28
        add     x3, x22, x9, lsl #9             // k
        add     x9, x19, x28, lsl #1
        add     x4, x22, x9, lsl #9             // v
        mov     x5, x24
        mov     x6, x25
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_NVH]
        add     x9, x9, x28, lsl #1
        add     x9, x9, x19
        add     x12, x22, x9, lsl #9            // z
        ldr     x13, [x20, #QP_QN]              // the gated norm's weight
        ldr     s27, [x27]                      // beta
        ldr     s26, [x27, #256]                // decay
        bl      dn_head_core
        ldr     x9, [x20, #QP_ROW]
        add     x22, x22, x9
        add     x25, x25, x26
        add     x27, x27, #512
        sub     x23, x23, #1
        b       1b
2:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// ---------------------------------------------------------------------------
// A DeltaNet layer of a prompt's pass on the NPU, by key heads: four tokens at
// a time from the outputs of the fused projection (fp16 planes) to the input
// of O (dnb_kh_item).
// ---------------------------------------------------------------------------

// DNN_SILU a, b: silu of two vectors in place as dn_conv computes it (the
// constants of EXP_CONSTS in v20-v31). Clobbers v0-v11.
        .macro  DNN_SILU a, b
        fabs    v0.4s, \a\().4s
        fabs    v6.4s, \b\().4s
        fneg    v0.4s, v0.4s
        fneg    v6.4s, v6.4s
        EXP2    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11
        cmlt    v1.4s, \a\().4s, #0
        cmlt    v7.4s, \b\().4s, #0
        bsl     v1.16b, v0.16b, v30.16b         // a < 0 ? e : 1
        bsl     v7.16b, v6.16b, v30.16b
        fadd    v0.4s, v0.4s, v30.4s
        fadd    v6.4s, v6.4s, v30.4s
        fmul    v1.4s, v1.4s, \a\().4s
        fmul    v7.4s, v7.4s, \b\().4s
        fdiv    \a\().4s, v1.4s, v0.4s
        fdiv    \b\().4s, v7.4s, v6.4s
        .endm

// DNN_HALF l, ll, h: channels 0-3 (fcvtl, .4h) or 4-7 (fcvtl2, .8h) of the
// plane's line in v16-v19 for its four tokens: the convolution over the last
// three tokens' values and these, silu, into their rows (x12-x15) at x10. x11 =
// the four channels' record: their 4 taps, the 3 tokens before (the oldest
// first).
        .macro  DNN_HALF l, h
        \l      v0.4s, v16.\h
        \l      v1.4s, v17.\h
        \l      v2.4s, v18.\h
        \l      v3.4s, v19.\h
        ldp     q8, q9, [x11]
        ldp     q10, q11, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldr     q6, [x11, #96]
        fmul    v12.4s, v8.4s, v4.4s
        fmul    v13.4s, v8.4s, v5.4s
        fmul    v14.4s, v8.4s, v6.4s
        fmul    v15.4s, v8.4s, v0.4s
        fmla    v12.4s, v9.4s, v5.4s
        fmla    v13.4s, v9.4s, v6.4s
        fmla    v14.4s, v9.4s, v0.4s
        fmla    v15.4s, v9.4s, v1.4s
        fmla    v12.4s, v10.4s, v6.4s
        fmla    v13.4s, v10.4s, v0.4s
        fmla    v14.4s, v10.4s, v1.4s
        fmla    v15.4s, v10.4s, v2.4s
        fmla    v12.4s, v11.4s, v0.4s
        fmla    v13.4s, v11.4s, v1.4s
        fmla    v14.4s, v11.4s, v2.4s
        fmla    v15.4s, v11.4s, v3.4s
        stp     q1, q2, [x11, #64]
        str     q3, [x11, #96]
        add     x11, x11, #128
        DNN_SILU v12, v13
        DNN_SILU v14, v15
        str     q12, [x12, x10]
        str     q13, [x13, x10]
        str     q14, [x14, x10]
        str     q15, [x15, x10]
        add     x10, x10, #16
        .endm


// void dnb_conv4(const uint16 *line x0, uint64 plane x1, float *table x2,
// float *rows x3, uint64 row x4): 128 channels of four tokens of the NPU's
// outputs (their 16 planes' lines from x0, plane bytes apart: npu_lines4)
// through the convolution and silu into the tokens' rows, row bytes apart:
// dn_conv's operations on the same values, so its bits. The table: for each
// four channels their 4 taps, then the values of the three tokens before (the
// oldest first), which become these tokens' last three; 128 bytes. Leaf,
// clobbers x0, x2, x9-x15, v0-v31.
dnb_conv4:
        EXP_CONSTS
        mov     x11, x2
        mov     x12, x3
        add     x13, x12, x4
        add     x14, x13, x4
        add     x15, x14, x4
        mov     x10, #0
1:      ldp     q16, q17, [x0]
        ldp     q18, q19, [x0, #32]
        prfm    pldl2keep, [x0, #64]            // the next four tokens'
        add     x0, x0, x1
        DNN_HALF fcvtl, 4h
        DNN_HALF fcvtl2, 8h
        cmp     x10, #512
        b.lo    1b
        ret

// DNN_SUMS: v0.s[t] = the sum of the squares of the 128 values of row t of
// four, from x12, x1 bytes apart (x12-x15 the rows then), added as dn_l2norm
// and dn_gnorm do. Clobbers x9, x10, v0-v7, v16, v17.
        .macro  DNN_SUMS
        add     x13, x12, x1
        add     x14, x13, x1
        add     x15, x14, x1
        .irp    r, v0.4s, v1.4s, v2.4s, v3.4s, v4.4s, v5.4s, v6.4s, v7.4s
        movi    \r, #0
        .endr
        mov     x10, #0
31:     add     x9, x12, x10
        ldp     q16, q17, [x9]
        fmla    v0.4s, v16.4s, v16.4s
        fmla    v1.4s, v17.4s, v17.4s
        add     x9, x13, x10
        ldp     q16, q17, [x9]
        fmla    v2.4s, v16.4s, v16.4s
        fmla    v3.4s, v17.4s, v17.4s
        add     x9, x14, x10
        ldp     q16, q17, [x9]
        fmla    v4.4s, v16.4s, v16.4s
        fmla    v5.4s, v17.4s, v17.4s
        add     x9, x15, x10
        ldp     q16, q17, [x9]
        fmla    v6.4s, v16.4s, v16.4s
        fmla    v7.4s, v17.4s, v17.4s
        add     x10, x10, #32
        cmp     x10, #512
        b.lo    31b
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        faddp   v0.4s, v0.4s, v2.4s
        faddp   v4.4s, v4.4s, v6.4s
        faddp   v0.4s, v0.4s, v4.4s
        .endm

// void dnb_l2n4(float *rows x0, uint64 row x1, float scale s0): dn_l2norm of
// four rows of 128 values, row bytes apart. Leaf, clobbers x9, x10, x12-x15,
// v0-v7, v16-v21.
dnb_l2n4:
        dup     v20.4s, v0.s[0]
        ADR_L   x9, dn_consts
        ldr     s21, [x9, #16]
        dup     v21.4s, v21.s[0]
        mov     x12, x0
        DNN_SUMS
        fadd    v0.4s, v0.4s, v21.4s
        fsqrt   v0.4s, v0.4s
        fdiv    v0.4s, v20.4s, v0.4s
        mov     x10, #0
32:     add     x9, x12, x10
        ldp     q16, q17, [x9]
        fmul    v16.4s, v16.4s, v0.s[0]
        fmul    v17.4s, v17.4s, v0.s[0]
        stp     q16, q17, [x9]
        add     x9, x13, x10
        ldp     q16, q17, [x9]
        fmul    v16.4s, v16.4s, v0.s[1]
        fmul    v17.4s, v17.4s, v0.s[1]
        stp     q16, q17, [x9]
        add     x9, x14, x10
        ldp     q16, q17, [x9]
        fmul    v16.4s, v16.4s, v0.s[2]
        fmul    v17.4s, v17.4s, v0.s[2]
        stp     q16, q17, [x9]
        add     x9, x15, x10
        ldp     q16, q17, [x9]
        fmul    v16.4s, v16.4s, v0.s[3]
        fmul    v17.4s, v17.4s, v0.s[3]
        stp     q16, q17, [x9]
        add     x10, x10, #32
        cmp     x10, #512
        b.lo    32b
        ret

// void dnb_gn4(const float *o x0, uint64 row x1, const uint16 *z x2, uint64
// plane x3, uint16 *in x4, uint64 plane x5, const float *w x6): dn_gnorm of
// four tokens' outputs of a value head (rows row bytes apart), their z from
// the 16 planes' lines at x2 of the NPU's outputs, the results in fp16 (as
// npu_scatter4 rounds them) into the lines at x4 of the next matmul's input:
// the same operations on the same values. Leaf, clobbers x2, x4, x6, x9-x15,
// v0-v31.
        .macro  DNN_GN4 sig
2:      ldp     q16, q17, [x6], #32             // w
        .irp    t, 0, 1, 2, 3
        ldr     q12, [x2, #(16 * \t)]
        fcvtl2  v13.4s, v12.8h                  // z
        fcvtl   v12.4s, v12.4h
        fabs    v0.4s, v12.4s
        fabs    v6.4s, v13.4s
        fneg    v0.4s, v0.4s
        fneg    v6.4s, v6.4s
        EXP2    v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11
        cmlt    v1.4s, v12.4s, #0
        cmlt    v7.4s, v13.4s, #0
        bsl     v1.16b, v0.16b, v30.16b
        bsl     v7.16b, v6.16b, v30.16b
        fadd    v0.4s, v0.4s, v30.4s
        fadd    v6.4s, v6.4s, v30.4s
        .if     \sig == 0
        fmul    v1.4s, v1.4s, v12.4s            // v6: silu(z)
        fmul    v7.4s, v7.4s, v13.4s
        .endif
        fdiv    v1.4s, v1.4s, v0.4s
        fdiv    v7.4s, v7.4s, v6.4s
        .if     \t == 0
        add     x9, x12, x10
        .elseif \t == 1
        add     x9, x13, x10
        .elseif \t == 2
        add     x9, x14, x10
        .else
        add     x9, x15, x10
        .endif
        ldp     q14, q15, [x9]                  // o
        fmul    v14.4s, v14.4s, v18.s[\t]
        fmul    v15.4s, v15.4s, v18.s[\t]
        fmul    v14.4s, v14.4s, v16.4s
        fmul    v15.4s, v15.4s, v17.4s
        fmul    v14.4s, v14.4s, v1.4s
        fmul    v15.4s, v15.4s, v7.4s
        fcvtn   v14.4h, v14.4s
        fcvtn2  v14.8h, v15.4s
        str     q14, [x4, #(16 * \t)]
        .endr
        prfm    pldl2keep, [x2, #64]
        add     x2, x2, x3
        add     x4, x4, x5
        add     x10, x10, #32
        cmp     x10, #512
        b.lo    2b
        .endm
dnb_gn4:
        mov     x12, x0
        DNN_SUMS
        ADR_L   x10, dn_consts
        ldr     s1, [x10, #20]                  // 1/128
        fmul    v0.4s, v0.4s, v1.s[0]
        ADR_L   x10, g_ctx
        add     x9, x10, #CTX_RMS_EPS
        ld1r    {v1.4s}, [x9]
        fadd    v0.4s, v0.4s, v1.4s
        fsqrt   v0.4s, v0.4s
        fmov    v1.4s, #1.0
        fdiv    v18.4s, v1.4s, v0.4s            // 1 / rms
        ldr     x11, [x10, #CTX_Q4F]
        EXP_CONSTS
        mov     x10, #0
        tst     x11, #Q4F_SIG
        b.eq    5f
        DNN_GN4 1
        ret
5:      DNN_GN4 0
        ret

// The frame of a key head's four tokens: k and q, values i .. i + 3 of the
// four in one line, their dot products; per value head the coefficients and
// the deltas of a block's columns, scaled for S.
        .equ    H4_C,   0                       // f32 [7][4]
        .equ    H4_D,   128                     // f32 [2][4 tokens][16 columns]
        .equ    H4_P,   640                     // f32 [4][4], dnb_pack4
        .equ    H4_K,   704                     // f32 [32][4 tokens][4]
        .equ    H4_Q,   (H4_K + 2048)
        .equ    H4_SZ,  (H4_Q + 2048)


// void dnb_pack4(const float *q x2, const float *k x3, uint64 row x7, void
// *frame x15): the four tokens' q and k (rows row bytes apart) into the
// frame's H4_Q and H4_K, and the products of k_i with k_j (i < j) and q_j (i
// <= j) into H4_P: k1k2 k1k3 k1k4 k2k3, k2k4 k3k4 k1q1 k1q2, k2q2 k1q3 k2q3
// k3q3, k1q4 k2q4 k3q4 k4q4. Leaf, clobbers x1, x10-x14, x16, x17, v0-v23.
dnb_pack4:
        add     x10, x2, x7                     // q of tokens 2, 3, 4
        add     x11, x10, x7
        add     x12, x11, x7
        add     x13, x3, x7                     // k
        add     x14, x13, x7
        add     x1, x14, x7
        .irp    r, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        movi    v\r\().4s, #0
        .endr
        mov     x16, #0
        add     x17, x15, #H4_Q
        add     x15, x15, #H4_K
1:      ldr     q16, [x3, x16]
        ldr     q17, [x13, x16]
        ldr     q18, [x14, x16]
        ldr     q19, [x1, x16]
        ldr     q20, [x2, x16]
        ldr     q21, [x10, x16]
        ldr     q22, [x11, x16]
        ldr     q23, [x12, x16]
        stp     q16, q17, [x15], #32
        stp     q18, q19, [x15], #32
        stp     q20, q21, [x17], #32
        stp     q22, q23, [x17], #32
        fmla    v0.4s, v16.4s, v17.4s           // k1 . k2
        fmla    v1.4s, v16.4s, v18.4s           // k1 . k3
        fmla    v2.4s, v16.4s, v19.4s           // k1 . k4
        fmla    v3.4s, v17.4s, v18.4s           // k2 . k3
        fmla    v4.4s, v17.4s, v19.4s           // k2 . k4
        fmla    v5.4s, v18.4s, v19.4s           // k3 . k4
        fmla    v6.4s, v16.4s, v20.4s           // k1 . q1
        fmla    v7.4s, v16.4s, v21.4s           // k1 . q2
        fmla    v8.4s, v17.4s, v21.4s           // k2 . q2
        fmla    v9.4s, v16.4s, v22.4s           // k1 . q3
        fmla    v10.4s, v17.4s, v22.4s          // k2 . q3
        fmla    v11.4s, v18.4s, v22.4s          // k3 . q3
        fmla    v12.4s, v16.4s, v23.4s          // k1 . q4
        fmla    v13.4s, v17.4s, v23.4s          // k2 . q4
        fmla    v14.4s, v18.4s, v23.4s          // k3 . q4
        fmla    v15.4s, v19.4s, v23.4s          // k4 . q4
        add     x16, x16, #16
        cmp     x16, #512
        b.lo    1b
        sub     x15, x15, #(2048 + H4_K)
        faddp   v0.4s, v0.4s, v1.4s
        faddp   v2.4s, v2.4s, v3.4s
        faddp   v4.4s, v4.4s, v5.4s
        faddp   v6.4s, v6.4s, v7.4s
        faddp   v8.4s, v8.4s, v9.4s
        faddp   v10.4s, v10.4s, v11.4s
        faddp   v12.4s, v12.4s, v13.4s
        faddp   v14.4s, v14.4s, v15.4s
        faddp   v0.4s, v0.4s, v2.4s             // k1k2 k1k3 k1k4 k2k3
        faddp   v1.4s, v4.4s, v6.4s             // k2k4 k3k4 k1q1 k1q2
        faddp   v2.4s, v8.4s, v10.4s            // k2q2 k1q3 k2q3 k3q3
        faddp   v3.4s, v12.4s, v14.4s           // k1q4 k2q4 k3q4 k4q4
        add     x10, x15, #H4_P
        stp     q0, q1, [x10]
        stp     q2, q3, [x10, #32]
        ret

// void dnb_head4(const float *v x4, float *S x5, float *o x6, uint64 row x7,
// uint64 orow x8, const float *gates x9, void *frame x15): a value head's step
// (dn_head_core up to the gated norm) for four tokens in turn, after
// dnb_pack4: v in rows row bytes apart, the outputs orow, their gates (beta,
// and 256 bytes on decay) 512. The same recurrence with the state S read and
// written once: with d_j, b_j the tokens' decays and betas, D_ij = d_i+1 ..
// d_j and D_0j = d_1 .. d_j,
//   delta_j = (v_j - D_0j S^T k_j - sum i<j D_ij (k_i . k_j) delta_i) b_j
//   o_j = D_0j S^T q_j + sum i<=j D_ij (k_i . q_j) delta_i
//   S = D_04 S + sum i D_i4 k_i delta_i^T
// For each vector of S 13 multiply-adds and a store where token by token takes
// 16 and four. Rounded in another order: the results differ from
// dn_head_core's in the last bits. Leaf, clobbers x1-x3, x7-x14, x16, x17,
// v0-v31.
dnb_head4:
        ldr     s16, [x9, #256]                 // d1 .. d4
        ldr     s20, [x9]                       // b1 .. b4
        add     x9, x9, #512
        ldr     s17, [x9, #256]
        ldr     s21, [x9]
        add     x9, x9, #512
        ldr     s18, [x9, #256]
        ldr     s22, [x9]
        add     x9, x9, #512
        ldr     s19, [x9, #256]
        ldr     s23, [x9]
        fmov    s31, #1.0
        fmul    s24, s17, s18                   // D13
        fmul    s25, s18, s19                   // D24
        fmul    s26, s24, s19                   // D14
        fmul    s27, s16, s17                   // D02
        fmul    s28, s27, s18                   // D03
        fmul    s29, s28, s19                   // D04
        ins     v16.s[1], v27.s[0]              // D01 D02 D03 D04
        ins     v16.s[2], v28.s[0]
        ins     v16.s[3], v29.s[0]
        ins     v20.s[1], v21.s[0]              // b1 b2 b3 b4
        ins     v20.s[2], v22.s[0]
        ins     v20.s[3], v23.s[0]
        mov     v4.16b, v17.16b                 // D12 D13 D14 D23
        ins     v4.s[1], v24.s[0]
        ins     v4.s[2], v26.s[0]
        ins     v4.s[3], v18.s[0]
        mov     v5.16b, v25.16b                 // D24 D34 1 D12
        ins     v5.s[1], v19.s[0]
        ins     v5.s[2], v31.s[0]
        ins     v5.s[3], v17.s[0]
        mov     v6.16b, v31.16b                 // 1 D13 D23 1
        ins     v6.s[1], v24.s[0]
        ins     v6.s[2], v18.s[0]
        ins     v6.s[3], v31.s[0]
        mov     v7.16b, v26.16b                 // D14 D24 D34 1
        ins     v7.s[1], v25.s[0]
        ins     v7.s[2], v19.s[0]
        ins     v7.s[3], v31.s[0]
        add     x10, x15, #H4_P
        ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        fmul    v0.4s, v0.4s, v4.4s
        fmul    v1.4s, v1.4s, v5.4s
        fmul    v2.4s, v2.4s, v6.4s
        fmul    v3.4s, v3.4s, v7.4s
        stp     q16, q20, [x15, #H4_C]
        stp     q0, q1, [x15, #(H4_C + 32)]
        stp     q2, q3, [x15, #(H4_C + 64)]
        str     q7, [x15, #(H4_C + 96)]
        add     x10, x4, x7                     // v of tokens 2, 3, 4
        add     x11, x10, x7
        add     x12, x11, x7
        add     x13, x6, x8                     // o
        add     x14, x13, x8
        add     x1, x14, x8
        mov     x16, #0                         // the columns' first byte
2:      add     x8, x5, x16, lsl #7             // a block of 32: 16 KiB of S
        mov     x9, #0                          // 8 columns at a time: S^T k (v0-v7)
21:     .irp    r, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        movi    v\r\().4s, #0                   // and S^T q (v8-v15) of the four
        .endr
        add     x2, x15, #H4_K
        add     x3, x15, #H4_Q
        add     x7, x8, x9
        mov     x17, #32
22:     ldp     q24, q25, [x2], #32
        ldp     q26, q27, [x2], #32
        ldp     q28, q29, [x3], #32
        ldp     q30, q31, [x3], #32
        .irp    l, 0, 1, 2, 3
        ldp     q16, q17, [x7, #(128 * \l)]
        fmla    v0.4s, v16.4s, v24.s[\l]
        fmla    v1.4s, v17.4s, v24.s[\l]
        fmla    v2.4s, v16.4s, v25.s[\l]
        fmla    v3.4s, v17.4s, v25.s[\l]
        fmla    v4.4s, v16.4s, v26.s[\l]
        fmla    v5.4s, v17.4s, v26.s[\l]
        fmla    v6.4s, v16.4s, v27.s[\l]
        fmla    v7.4s, v17.4s, v27.s[\l]
        fmla    v8.4s, v16.4s, v28.s[\l]
        fmla    v9.4s, v17.4s, v28.s[\l]
        fmla    v10.4s, v16.4s, v29.s[\l]
        fmla    v11.4s, v17.4s, v29.s[\l]
        fmla    v12.4s, v16.4s, v30.s[\l]
        fmla    v13.4s, v17.4s, v30.s[\l]
        fmla    v14.4s, v16.4s, v31.s[\l]
        fmla    v15.4s, v17.4s, v31.s[\l]
        .endr
        add     x7, x7, #512
        subs    x17, x17, #1
        b.ne    22b
        ldp     q24, q25, [x15, #H4_C]          // D0j; b
        ldp     q26, q27, [x15, #(H4_C + 32)]   // D_ij times the products of
        ldp     q28, q29, [x15, #(H4_C + 64)]   // k and k, k and q
        ldr     q30, [x15, #(H4_C + 96)]        // D_i4
        add     x17, x16, x9
        add     x2, x4, x17
        ldp     q16, q17, [x2]
        add     x2, x10, x17
        ldp     q18, q19, [x2]
        add     x2, x11, x17
        ldp     q20, q21, [x2]
        add     x2, x12, x17
        ldp     q22, q23, [x2]
        .irp    h, 0, 1
        .if     \h == 0
        fmls    v16.4s, v0.4s, v24.s[0]
        fmls    v18.4s, v2.4s, v24.s[1]
        fmls    v20.4s, v4.4s, v24.s[2]
        fmls    v22.4s, v6.4s, v24.s[3]
        fmul    v0.4s, v16.4s, v25.s[0]         // delta_1
        fmls    v18.4s, v0.4s, v26.s[0]
        fmls    v20.4s, v0.4s, v26.s[1]
        fmls    v22.4s, v0.4s, v26.s[2]
        fmul    v2.4s, v18.4s, v25.s[1]         // delta_2
        fmls    v20.4s, v2.4s, v26.s[3]
        fmls    v22.4s, v2.4s, v27.s[0]
        fmul    v4.4s, v20.4s, v25.s[2]         // delta_3
        fmls    v22.4s, v4.4s, v27.s[1]
        fmul    v6.4s, v22.4s, v25.s[3]         // delta_4
        fmul    v8.4s, v8.4s, v24.s[0]
        fmul    v10.4s, v10.4s, v24.s[1]
        fmul    v12.4s, v12.4s, v24.s[2]
        fmul    v14.4s, v14.4s, v24.s[3]
        fmla    v8.4s, v0.4s, v27.s[2]          // o_1
        fmla    v10.4s, v0.4s, v27.s[3]
        fmla    v12.4s, v0.4s, v28.s[1]
        fmla    v14.4s, v0.4s, v29.s[0]
        fmla    v10.4s, v2.4s, v28.s[0]         // o_2
        fmla    v12.4s, v2.4s, v28.s[2]
        fmla    v14.4s, v2.4s, v29.s[1]
        fmla    v12.4s, v4.4s, v28.s[3]         // o_3
        fmla    v14.4s, v4.4s, v29.s[2]
        fmla    v14.4s, v6.4s, v29.s[3]         // o_4
        fmul    v0.4s, v0.4s, v30.s[0]
        fmul    v2.4s, v2.4s, v30.s[1]
        fmul    v4.4s, v4.4s, v30.s[2]
        .else
        fmls    v17.4s, v1.4s, v24.s[0]         // the other four columns
        fmls    v19.4s, v3.4s, v24.s[1]
        fmls    v21.4s, v5.4s, v24.s[2]
        fmls    v23.4s, v7.4s, v24.s[3]
        fmul    v1.4s, v17.4s, v25.s[0]
        fmls    v19.4s, v1.4s, v26.s[0]
        fmls    v21.4s, v1.4s, v26.s[1]
        fmls    v23.4s, v1.4s, v26.s[2]
        fmul    v3.4s, v19.4s, v25.s[1]
        fmls    v21.4s, v3.4s, v26.s[3]
        fmls    v23.4s, v3.4s, v27.s[0]
        fmul    v5.4s, v21.4s, v25.s[2]
        fmls    v23.4s, v5.4s, v27.s[1]
        fmul    v7.4s, v23.4s, v25.s[3]
        fmul    v9.4s, v9.4s, v24.s[0]
        fmul    v11.4s, v11.4s, v24.s[1]
        fmul    v13.4s, v13.4s, v24.s[2]
        fmul    v15.4s, v15.4s, v24.s[3]
        fmla    v9.4s, v1.4s, v27.s[2]
        fmla    v11.4s, v1.4s, v27.s[3]
        fmla    v13.4s, v1.4s, v28.s[1]
        fmla    v15.4s, v1.4s, v29.s[0]
        fmla    v11.4s, v3.4s, v28.s[0]
        fmla    v13.4s, v3.4s, v28.s[2]
        fmla    v15.4s, v3.4s, v29.s[1]
        fmla    v13.4s, v5.4s, v28.s[3]
        fmla    v15.4s, v5.4s, v29.s[2]
        fmla    v15.4s, v7.4s, v29.s[3]
        fmul    v1.4s, v1.4s, v30.s[0]
        fmul    v3.4s, v3.4s, v30.s[1]
        fmul    v5.4s, v5.4s, v30.s[2]
        .endif
        .endr
        add     x2, x6, x17
        stp     q8, q9, [x2]
        add     x2, x13, x17
        stp     q10, q11, [x2]
        add     x2, x14, x17
        stp     q12, q13, [x2]
        add     x2, x1, x17
        stp     q14, q15, [x2]
        and     x2, x9, #32                     // D_i4 delta_i for S
        and     x3, x9, #64
        add     x2, x2, x3, lsl #2
        add     x3, x15, #H4_D
        add     x2, x2, x3
        stp     q0, q1, [x2]
        stp     q2, q3, [x2, #64]
        stp     q4, q5, [x2, #128]
        stp     q6, q7, [x2, #192]
        add     x9, x9, #32
        cmp     x9, #128
        b.lo    21b
        mov     x9, #0                          // S, 16 columns at a time
        add     x2, x15, #H4_D
        ldr     q28, [x15, #H4_C]
23:     ldp     q0, q1, [x2], #32
        ldp     q2, q3, [x2], #32
        ldp     q4, q5, [x2], #32
        ldp     q6, q7, [x2], #32
        ldp     q8, q9, [x2], #32
        ldp     q10, q11, [x2], #32
        ldp     q12, q13, [x2], #32
        ldp     q14, q15, [x2], #32
        add     x3, x15, #H4_K
        add     x7, x8, x9
        mov     x17, #32
24:     ldp     q24, q25, [x3], #32
        ldp     q26, q27, [x3], #32
        .irp    l, 0, 1, 2, 3
        ldp     q16, q17, [x7, #(128 * \l)]
        ldp     q18, q19, [x7, #(128 * \l + 32)]
        fmul    v16.4s, v16.4s, v28.s[3]
        fmul    v17.4s, v17.4s, v28.s[3]
        fmul    v18.4s, v18.4s, v28.s[3]
        fmul    v19.4s, v19.4s, v28.s[3]
        fmla    v16.4s, v0.4s, v24.s[\l]
        fmla    v17.4s, v1.4s, v24.s[\l]
        fmla    v18.4s, v2.4s, v24.s[\l]
        fmla    v19.4s, v3.4s, v24.s[\l]
        fmla    v16.4s, v4.4s, v25.s[\l]
        fmla    v17.4s, v5.4s, v25.s[\l]
        fmla    v18.4s, v6.4s, v25.s[\l]
        fmla    v19.4s, v7.4s, v25.s[\l]
        fmla    v16.4s, v8.4s, v26.s[\l]
        fmla    v17.4s, v9.4s, v26.s[\l]
        fmla    v18.4s, v10.4s, v26.s[\l]
        fmla    v19.4s, v11.4s, v26.s[\l]
        fmla    v16.4s, v12.4s, v27.s[\l]
        fmla    v17.4s, v13.4s, v27.s[\l]
        fmla    v18.4s, v14.4s, v27.s[\l]
        fmla    v19.4s, v15.4s, v27.s[\l]
        stp     q16, q17, [x7, #(128 * \l)]
        stp     q18, q19, [x7, #(128 * \l + 32)]
        .endr
        add     x7, x7, #512
        subs    x17, x17, #1
        b.ne    24b
        add     x9, x9, #64
        cmp     x9, #128
        b.lo    23b
        add     x16, x16, #128
        cmp     x16, #512
        b.lo    2b
        ret


// The frame of dnb_kh_item: a block's table (dnb_conv4) for q, k and the v of
// up to two value heads, the four tokens' rows of the same, their outputs of a
// value head, dnb_pack4's frame.
        .equ    KH_T,   0                       // [4][4096]
        .equ    KH_R,   16384                   // f32 [4: q, k, v, v][4 tokens][128]
        .equ    KH_O,   24576                   // f32 [4 tokens][128]
        .equ    KH_H,   26624
        .equ    KH_SZ,  (KH_H + H4_SZ)
        .equ    KH_LN,  96                      // the record under x29: npu_lines4's
        .equ    KH_VH,  128                     // x0-x3; the value head, its v's
        .equ    KH_REC, 144                     // table and row

// void dnb_kh_item(uint64 jk x0): a DeltaNet layer of a pass on the NPU for
// key head jk and its value heads (jk and jk + nkh, at most two): from the
// planes of the fused projection's outputs (npu_up) to those of O's input
// (npk), four tokens at a time: q, k and v through the convolution and silu
// (dnb_conv4), q and k with their L2 norms (dnb_l2n4), the heads' recurrence
// (dnb_pack4, dnb_head4), the gated norm with z from its planes (dnb_gn4).
// Nothing but the planes and S goes through memory: step by step for all heads
// (q35_rows_item, dnb_conv_item, dnb_norm_item, dnb_head_item, dnb_qn_item)
// the rows in f32 did several times, 48 MB a layer for 186 tokens instead of
// 6. The last B mod 4 tokens one by one, with those items' functions.
dnb_kh_item:
        stp     x29, x30, [sp, #-KH_REC]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        sub     x9, sp, #(KH_SZ & ~4095)
        sub     x9, x9, #(KH_SZ & 4095)
        and     sp, x9, #~63
        mov     x19, x0                         // jk
        ADR_L   x20, qp
        mov     x21, #0                         // token t
        ldr     x22, [x20, #QP_B]
        mov     x23, sp                         // the tables
        add     x24, sp, #KH_R                  // the rows
        add     x25, sp, #(KH_H & ~4095)
        add     x25, x25, #(KH_H & 4095)        // dnb_pack4's frame
        ldr     x28, [x20, #QP_NKH]
        mov     x27, #0                         // the tables: taps, history
1:      bl      .Lkh_block                      // x9, x10: the block's history and
        cbz     x9, 2f                          // taps, x11: a plane's bytes
        add     x12, x23, x27, lsl #12
        mov     x13, #32
11:     add     x14, x10, x11, lsl #1
        ldr     q0, [x10]
        ldr     q1, [x10, x11]
        ldr     q2, [x14]
        ldr     q3, [x14, x11]
        add     x14, x9, x11, lsl #1
        ldr     q4, [x9]
        ldr     q5, [x9, x11]
        ldr     q6, [x14]
        stp     q0, q1, [x12]
        stp     q2, q3, [x12, #32]
        stp     q4, q5, [x12, #64]
        str     q6, [x12, #96]
        add     x9, x9, #16
        add     x10, x10, #16
        add     x12, x12, #128
        subs    x13, x13, #1
        b.ne    11b
        add     x27, x27, #1
        b       1b
2:      add     x9, x21, #4                     // four tokens
        cmp     x9, x22
        b.hi    5f
        mov     x0, x21
        bl      npu_lines4
        stp     x0, x1, [x29, #KH_LN]
        stp     x2, x3, [x29, #(KH_LN + 16)]
        mov     x27, #0                         // q, k, the v's
3:      bl      .Lkh_block
        cbz     x9, 31f
        ldp     x0, x1, [x29, #KH_LN]
        madd    x0, x12, x1, x0                 // the block's first plane
        add     x2, x23, x27, lsl #12
        add     x3, x24, x27, lsl #11
        mov     x4, #512
        bl      dnb_conv4
        cmp     x27, #1
        b.hi    30f
        ADR_L   x9, dn_consts                   // q (its scale) or k: the norms
        ldr     s0, [x9]
        fmov    s1, #1.0
        fcsel   s0, s0, s1, lo
        add     x0, x24, x27, lsl #11
        mov     x1, #512
        bl      dnb_l2n4
30:     add     x27, x27, #1
        b       3b
31:     mov     x2, x24
        add     x3, x24, #2048
        mov     x7, #512
        mov     x15, x25
        bl      dnb_pack4
        mov     x26, x19                        // value head j
        mov     x27, #2
4:      ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_NVH]
        cmp     x26, x9
        b.hs    45f
        add     x4, x24, x27, lsl #11
        ldr     x5, [x20, #QP_S]
        add     x5, x5, x26, lsl #16
        add     x6, x24, #(KH_O - KH_R)
        mov     x7, #512
        mov     x8, #512
        ADR_L   x9, qp_gates
        add     x9, x9, x21, lsl #9
        add     x9, x9, x26, lsl #2
        mov     x15, x25
        bl      dnb_head4
        add     x0, x24, #(KH_O - KH_R)
        mov     x1, #512
        ldp     x2, x3, [x29, #KH_LN]           // z's lines
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_NVH]
        add     x9, x9, x28, lsl #1
        add     x9, x9, x26
        lsl     x9, x9, #4
        madd    x2, x9, x3, x2
        ldp     x4, x5, [x29, #(KH_LN + 16)]    // the input of O
        lsl     x9, x26, #4
        madd    x4, x9, x5, x4
        ldr     x6, [x20, #QP_QN]
        bl      dnb_gn4
        add     x26, x26, x28
        add     x27, x27, #1
        b       4b
45:     add     x21, x21, #4
        b       2b
5:      mov     x27, #0                         // the history back
51:     bl      .Lkh_block
        cbz     x9, 6f
        add     x12, x23, x27, lsl #12
        mov     x13, #32
52:     ldp     q4, q5, [x12, #64]
        ldr     q6, [x12, #96]
        add     x14, x9, x11, lsl #1
        str     q4, [x9]
        str     q5, [x9, x11]
        str     q6, [x14]
        add     x9, x9, #16
        add     x12, x12, #128
        subs    x13, x13, #1
        b.ne    52b
        add     x27, x27, #1
        b       51b
6:      cmp     x21, x22                        // the last tokens, one by one
        b.hs    9f
        mov     x27, #0
61:     bl      .Lkh_block
        cbz     x9, 62f
        stp     x9, x10, [x29, #KH_LN]
        str     x11, [x29, #(KH_LN + 16)]
        mov     x0, x21
        lsl     x1, x12, #1                     // (planes of 4 values)
        mov     x2, #32
        add     x3, x24, x27, lsl #11
        mov     x4, #0
        bl      npu_gather
        add     x0, x24, x27, lsl #11
        ldp     x1, x2, [x29, #KH_LN]
        mov     x3, #128
        ldr     x4, [x29, #(KH_LN + 16)]
        bl      dn_conv
        cmp     x27, #1
        b.hi    60f
        ADR_L   x9, dn_consts
        ldr     s0, [x9]
        fmov    s1, #1.0
        fcsel   s0, s0, s1, lo
        add     x0, x24, x27, lsl #11
        mov     x1, #1
        bl      dn_l2norm
60:     add     x27, x27, #1
        b       61b
62:     mov     x26, x19
        mov     x27, #2
7:      ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_NVH]
        cmp     x26, x9
        b.hs    75f
        add     x10, x9, x28, lsl #1            // z
        add     x10, x10, x26
        mov     x0, x21
        lsl     x1, x10, #5
        mov     x2, #32
        add     x3, x24, #(KH_O - KH_R)
        add     x3, x3, #512
        mov     x4, #0
        bl      npu_gather
        mov     x2, x24
        add     x3, x24, #2048
        add     x4, x24, x27, lsl #11
        ldr     x5, [x20, #QP_S]
        add     x5, x5, x26, lsl #16
        add     x6, x24, #(KH_O - KH_R)
        add     x12, x6, #512
        ldr     x13, [x20, #QP_QN]
        ADR_L   x9, qp_gates
        add     x9, x9, x21, lsl #9
        add     x9, x9, x26, lsl #2
        ldr     s27, [x9]
        ldr     s26, [x9, #256]
        bl      dn_head_core
        mov     x0, x21
        add     x1, x24, #(KH_O - KH_R)
        lsl     x2, x26, #4
        mov     x3, #16
        bl      npu_scatter
        add     x26, x26, x28
        add     x27, x27, #1
        b       7b
75:     add     x21, x21, #1
        b       6b
9:      mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #KH_REC
        ret
// the item's block x27 (q, k, v of its first value head, of its second): x9 =
// its history (0: no such block), x10 = its taps, x11 = bytes of their planes,
// x12 = the first of its planes of 8 channels. Leaf, x13.
.Lkh_block:
        ADR_L   x13, g_ctx
        ldr     x13, [x13, #CTX_NVH]
        add     x11, x13, x28, lsl #1
        lsl     x11, x11, #9
        madd    x12, x27, x28, x19              // the block's number: jk + x27 nkh
        lsr     x9, x11, #9
        cmp     x12, x9
        b.hs    1f
        ldr     x9, [x20, #QP_S]
        add     x9, x9, x13, lsl #16
        add     x9, x9, x12, lsl #9
        ldr     x10, [x20, #QP_CONV]
        add     x10, x10, x12, lsl #9
        lsl     x12, x12, #4
        ret
1:      mov     x9, #0
        ret

// uint64 dnb_kh_ok(void) -> 1 when a DeltaNet layer of a pass on the NPU goes
// by key heads (dnb_kh_item): no value heads on the GPU in this prompt
// (gx_dheads reads the rows of buf_dnb), no pass of drafts (dn_delta), the
// projection's outputs in one copy (npu_copies), at most two value heads per
// key head.
dnb_kh_ok:
        stp     x29, x30, [sp, #-16]!
        bl      npu_copies
        ADR_L   x9, gx_dact
        ldr     x9, [x9]
        orr     x0, x0, x9
        ADR_L   x9, dn_delta
        ldr     x9, [x9]
        orr     x0, x0, x9
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_NVH]
        ldr     x9, [x9, #CTX_NKH]
        cmp     x10, x9, lsl #1
        ccmp    x0, #0, #0, ls
        cset    x0, eq
        ldp     x29, x30, [sp], #16
        ret

// ---------------------------------------------------------------------------
// --mtp-spec: S of a value head in a pass of a confirmed token and drafts.
// The trunk's S (64 KiB a head, 60 MB in all for Qwen4) goes through memory
// once a pass, read and written: S after the confirmed token stays there, the
// drafts work on a copy of each block of 32 columns (16 KiB) that does not
// leave the core's L1 cache, and what the last pass's drafts taken still owe
// the trunk's S (dn_pend of them) is done when the next pass has the block in
// hand: their updates S = decay S + k delta^T, from the records the pass kept
// (dn_rbuf), are the same operations on the same values as in a pass of these
// tokens, bit for bit. The convolution's history likewise from the set of the
// last draft taken (dn_hsrc, dnb_conv_item). dnp_layer and q35_dn_flush do
// the same for a layer alone or all (a token without drafts, dn_step; the end
// of the loop).
// A record (draft t of a layer, t = 1 .. SPEC_BMAX - 1): k [nkh][128], delta
// [nvh][128], a row of qp_gates (decay at 256 + 4 j).
// ---------------------------------------------------------------------------

// uint64 dnr_bytes(void) -> x0: a record's bytes. Leaf, x9, x10.
dnr_bytes:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_NKH]
        ldr     x0, [x9, #CTX_NVH]
        add     x0, x0, x10
        add     x0, x0, #1
        lsl     x0, x0, #9
        ret

// void dnr_layer(uint64 layer x0): dnr_p for the layer: its first draft's
// record, a record's bytes, the offsets in it of delta and of the decays
dnr_layer:
        stp     x29, x30, [sp, #-16]!
        mov     x11, x0
        bl      dnr_bytes
        mov     x9, #SPEC_BMAX
        madd    x9, x11, x9, xzr
        add     x9, x9, #1                      // (record 0 is not used)
        ADR_L   x10, dn_rbuf
        ldr     x10, [x10]
        madd    x9, x9, x0, x10
        ADR_L   x11, dnr_p
        stp     x9, x0, [x11]
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_NKH]
        lsl     x10, x10, #9
        sub     x9, x0, #256
        stp     x10, x9, [x11, #16]
        ldp     x29, x30, [sp], #16
        ret

// void dnr_save(uint64 B x0): after the heads of a layer (dnr_layer): k and
// the gates of the pass's drafts into their records (delta is there)
dnr_save:
        ADR_L   x9, dnr_p
        ldp     x2, x3, [x9]                    // record, its bytes
        ldp     x4, x5, [x9, #16]               // k's bytes, the decays
        ADR_L   x9, qp
        ldr     x6, [x9, #QP_DNB]
        ldr     x7, [x9, #QP_ROW]
        add     x6, x6, x4                      // k of the token's row
        ADR_L   x8, qp_gates
1:      subs    x0, x0, #1
        b.eq    9f
        add     x6, x6, x7                      // the next token: a draft
        add     x8, x8, #512
        mov     x9, #0
2:      add     x10, x6, x9
        ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        add     x10, x2, x9
        stp     q0, q1, [x10]
        stp     q2, q3, [x10, #32]
        add     x9, x9, #64
        cmp     x9, x4
        b.lo    2b
        add     x10, x2, x5
        add     x11, x8, #256
        mov     x9, #256
3:      ldp     q0, q1, [x11], #32
        stp     q0, q1, [x10], #32
        subs    x9, x9, #32
        b.ne    3b
        add     x2, x2, x3
        b       1b
9:      ret

// DNP_OWED: the updates that the last pass's drafts taken (x23 > 0 of them)
// owe the block x7 of head j's S (x24): x21 = its key head, x19 = j, x25 =
// dnr_p. Clobbers x3, x8-x12, v0-v7, v16-v24, v26.
        .macro  DNP_OWED
        ldp     x11, x12, [x25]                 // the first draft's record
        mov     x9, x23
73:     add     x3, x11, x21, lsl #9            // its k
        ldr     x10, [x25, #16]
        add     x10, x11, x10
        add     x10, x10, x19, lsl #9
        add     x10, x10, x7                    // delta of the block's columns
        ldp     q0, q1, [x10]
        ldp     q2, q3, [x10, #32]
        ldp     q4, q5, [x10, #64]
        ldp     q6, q7, [x10, #96]
        ldr     x10, [x25, #24]
        add     x10, x11, x10
        ldr     s26, [x10, x19, lsl #2]         // decay
        add     x8, x24, x7, lsl #7
        DNH_UPD
        add     x11, x11, x12
        subs    x9, x9, #1
        b.ne    73b
        .endm

// void dnp_head_item(uint64 j x0): value head j over a --mtp-spec pass's
// tokens (from dnb_head_item): block by block of S what the last pass owes,
// the confirmed token's update in place, the drafts on the copy, their deltas
// into the records; then the gated norms of the outputs.
        .equ    DHF_T, 0                        // per token: q, k, v, o, decay
        .equ    DHF_TSZ, 64                     // and beta, k . q, z
        .equ    DHF_BLK, ((DHF_T + SPEC_BMAX * DHF_TSZ + 63) & ~63)
        .equ    DHF_SZ, (DHF_BLK + 16384)
dnp_head_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        sub     x9, sp, #(DHF_SZ & ~4095)
        sub     x9, x9, #(DHF_SZ & 4095)
        and     sp, x9, #~63
        mov     x19, x0                         // j
        ADR_L   x20, qp
        ldr     x26, [x20, #QP_NKH]
        udiv    x10, x19, x26
        msub    x21, x10, x26, x19              // its key head
        ldr     x24, [x20, #QP_S]
        add     x24, x24, x19, lsl #16          // S of head j
        ADR_L   x25, dnr_p
        ADR_L   x9, dn_pend
        ldr     x23, [x9]
        ldr     x22, [x20, #QP_B]
        // each token's inputs
        add     x27, sp, #DHF_T
        ldr     x9, [x20, #QP_DNB]              // the token's row
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_BUF_BATT]
        add     x11, x11, x19, lsl #9           // o
        ldr     x12, [x10, #CTX_Q_DIM]
        ldr     x13, [x10, #CTX_NVH]
        add     x13, x13, x26, lsl #1
        add     x13, x13, x19                   // z's row
        ADR_L   x14, qp_gates
        add     x14, x14, x19, lsl #2
        mov     x15, x22
1:      add     x2, x9, x21, lsl #9             // q
        add     x3, x2, x26, lsl #9             // k
        add     x4, x9, x26, lsl #10
        add     x4, x4, x19, lsl #9             // v
        stp     x2, x3, [x27]
        stp     x4, x11, [x27, #16]
        ldr     s27, [x14]                      // beta
        ldr     s26, [x14, #256]                // decay
        DNH_KQ
        stp     s26, s27, [x27, #32]
        str     s28, [x27, #40]
        add     x10, x9, x13, lsl #9
        str     x10, [x27, #48]                 // z
        ldr     x10, [x20, #QP_ROW]
        add     x9, x9, x10
        add     x11, x11, x12, lsl #2
        add     x14, x14, #512
        add     x27, x27, #DHF_TSZ
        subs    x15, x15, #1
        b.ne    1b
        mov     x7, #0                          // the block's first column (bytes)
2:      cbz     x23, 3f
        DNP_OWED
3:      add     x27, sp, #DHF_T                 // the confirmed token
        ldp     x2, x3, [x27]
        ldp     x4, x6, [x27, #16]
        ldp     s26, s27, [x27, #32]
        ldr     s28, [x27, #40]
        add     x8, x24, x7, lsl #7
        DNH_IN
        DNH_DELTA
        add     x8, x24, x7, lsl #7
        add     x14, sp, #DHF_BLK
        DNH_UPD copy=1
        add     x8, x24, x7, lsl #7             // the block's dirty lines start for
        add     x9, x8, #16384                  // the memory now, while the drafts
31:     dc      cvac, x8                        // run in the L1 cache on the copy:
        add     x8, x8, #64                     // 2 MiB a layer would else leave the
        cmp     x8, x9                          // caches during the matrices after
        b.lo    31b                             // it, which need the whole bandwidth
        sub     x28, x22, #1                    // drafts left
        ldr     x15, [x25, #16]
        ldr     x9, [x25]
        add     x15, x15, x9
        add     x15, x15, x19, lsl #9
        add     x15, x15, x7                    // the draft's delta
        cbz     x28, 5f
4:      add     x27, x27, #DHF_TSZ
        ldp     x2, x3, [x27]
        ldp     x4, x6, [x27, #16]
        ldp     s26, s27, [x27, #32]
        ldr     s28, [x27, #40]
        add     x8, sp, #DHF_BLK
        DNH_IN
        DNH_DELTA
        stp     q0, q1, [x15]
        stp     q2, q3, [x15, #32]
        stp     q4, q5, [x15, #64]
        stp     q6, q7, [x15, #96]
        ldr     x9, [x25, #8]
        add     x15, x15, x9
        subs    x28, x28, #1
        b.eq    5f                              // the last one's update: owed
        add     x8, sp, #DHF_BLK
        DNH_UPD
        b       4b
5:      add     x7, x7, #128
        cmp     x7, #512
        b.lo    2b
        add     x27, sp, #DHF_T                 // the gated norms
6:      ldr     x6, [x27, #24]
        ldr     x12, [x27, #48]
        ldr     x13, [x20, #QP_QN]
        bl      dn_gnorm
        add     x27, x27, #DHF_TSZ
        subs    x22, x22, #1
        b.ne    6b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void dnp_item(uint64 j x0): what the last pass owes head j's S of the layer
// at dnp_s; item nvh: the layer's convolution history from the set at dn_hsrc
dnp_item:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_NVH]
        cmp     x0, x10
        b.lo    1f
        ADR_L   x11, dnp_s
        ldr     x11, [x11]
        add     x11, x11, x10, lsl #16          // the trunk's
        ADR_L   x12, dn_hsrc
        ldr     x12, [x12]
        add     x12, x11, x12
        ldr     x9, [x9, #CTX_NKH]
        add     x10, x10, x9, lsl #1
        add     x10, x10, x10, lsl #1           // 3 planes of the channels
2:      mov     x9, #512
3:      ldp     q0, q1, [x12], #32
        stp     q0, q1, [x11], #32
        subs    x9, x9, #32
        b.ne    3b
        subs    x10, x10, #1
        b.ne    2b
        ret
1:      stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #-16]!
        mov     x19, x0
        ldr     x10, [x9, #CTX_NKH]
        udiv    x11, x19, x10
        msub    x21, x11, x10, x19
        ADR_L   x9, dnp_s
        ldr     x24, [x9]
        add     x24, x24, x19, lsl #16
        ADR_L   x9, dn_pend
        ldr     x23, [x9]
        ADR_L   x25, dnr_p
        mov     x7, #0
4:      DNP_OWED
        add     x7, x7, #128
        cmp     x7, #512
        b.lo    4b
        ldr     x25, [sp], #16
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void dnp_layer(uint64 layer x0): the trunk's state of a DeltaNet layer with
// what the last pass owes it (nothing with dn_pend = 0); dn_pend stays for
// the other layers
dnp_layer:
        ADR_L   x9, dn_pend
        ldr     x9, [x9]
        cbz     x9, 9f
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_dn_off
        ldr     x10, [x9, x0, lsl #3]
        ADR_L   x9, g_ctx
        ldr     x11, [x9, #CTX_BUF_DN]
        add     x10, x10, x11
        ADR_L   x9, dnp_s
        str     x10, [x9]
        bl      dnr_layer
        ADR_L   x0, dnp_item
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_NVH]
        add     x1, x1, #1
        bl      tp_for
        ldp     x29, x30, [sp], #16
9:      ret

// void q35_dn_flush(void): the trunk's DeltaNet states with all that the last
// --mtp-spec pass owes them
q35_dn_flush:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x9, dn_pend
        ldr     x9, [x9]
        cbz     x9, 9f
        mov     x19, #0
1:      ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_N_LAYERS]
        cmp     x19, x10
        b.hs    2f
        ldr     x10, [x9, #CTX_LAYERS_PTR]
        add     x10, x10, x19, lsl #7
        ldr     x10, [x10, #D_KIND]
        cbnz    x10, 3f                         // attention: no state
        mov     x0, x19
        bl      dnp_layer
3:      add     x19, x19, #1
        b       1b
2:      ADR_L   x9, dn_pend
        str     xzr, [x9]
        ADR_L   x9, dn_hsrc
        str     xzr, [x9]
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void qa_item(uint64 t x0): token t of an attention pass: QK-norm of its q
// and k heads, RoPE at pos0 + t (its cos and sin into its rows of buf_bcos,
// buf_bsin), its K and V into the cache; with the scores on the GPU its K'
// rows and Qmix (gx_aput_token).
qa_item:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0
        ADR_L   x20, g_ctx
        ADR_L   x21, qp
        ldr     x22, [x21, #QP_DNB]
        ldr     x9, [x21, #QP_ROW]
        madd    x22, x19, x9, x22               // q, k, v, gate of the token
        ldr     x23, [x20, #CTX_HEAD_DIM]
        ldr     x24, [x20, #CTX_N_HEADS]
        mov     x25, x22
1:      mov     x0, x25
        mov     x1, x25
        ldr     x2, [x21, #QP_QN]
        mov     x3, x23
        ldr     s0, [x20, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x25, x25, x23, lsl #2
        subs    x24, x24, #1
        b.ne    1b
        ldr     x24, [x20, #CTX_N_KV_HEADS]     // x25: k
2:      mov     x0, x25
        mov     x1, x25
        ldr     x2, [x21, #QP_KN]
        mov     x3, x23
        ldr     s0, [x20, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x25, x25, x23, lsl #2
        subs    x24, x24, #1
        b.ne    2b
        lsl     x9, x23, #1                     // (head_dim / 2) floats a token
        mul     x9, x9, x19
        ldr     x24, [x20, #CTX_BUF_BCOS]
        add     x24, x24, x9
        ldr     x26, [x20, #CTX_BUF_BSIN]
        add     x26, x26, x9
        mov     x0, x24
        mov     x1, x26
        ldr     x2, [x20, #CTX_BUF_INV_FREQ]
        ldr     x3, [x20, #CTX_ROT]
        lsr     x3, x3, #1
        ldr     x4, [x21, #QP_POS0]
        add     x4, x4, x19
        bl      compute_rope_cs
        mov     x0, x22
        mov     x1, x24
        mov     x2, x26
        ldr     x3, [x20, #CTX_N_HEADS]
        mov     x4, x23
        ldr     x5, [x20, #CTX_ROT]
        bl      q35_rope
        ldr     x0, [x20, #CTX_Q_DIM]
        add     x0, x22, x0, lsl #2
        mov     x1, x24
        mov     x2, x26
        ldr     x3, [x20, #CTX_N_KV_HEADS]
        mov     x4, x23
        ldr     x5, [x20, #CTX_ROT]
        bl      q35_rope
        ldr     x0, [x20, #CTX_Q_DIM]
        add     x0, x22, x0, lsl #2             // k
        ldr     x1, [x20, #CTX_KV_DIM]
        add     x1, x0, x1, lsl #2              // v
        ldr     x2, [x21, #QP_POS0]
        add     x2, x2, x19
        bl      kv_store
        mov     x0, x19                         // the scores on the GPU: its K'
        bl      gx_aput_token                   // rows and Qmix (gpux.s)
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void kv_store(const float *k x0, const float *v x1, uint64 pos x2): the kv
// heads into the cache of the layer at tp_kv_base, row pos (f32, or f16 with
// g_kv16), as transformer_forward stores them. Leaf.
kv_store:
        ADR_L   x9, g_ctx
        ldr     x3, [x9, #CTX_HEAD_DIM]
        lsl     x3, x3, #2                      // head bytes
        ADR_L   x10, g_kv16
        ldr     x10, [x10]
        lsr     x4, x3, x10                     // bytes of a cache row
        ldr     x5, [x9, #CTX_MAX_SEQ]
        mul     x5, x5, x4                      // kv head stride
        ADR_L   x11, tp_kv_base
        ldr     x11, [x11]
        madd    x11, x2, x4, x11
        ldr     x6, [x9, #CTX_BUF_K_CACHE]
        add     x6, x6, x11
        ldr     x7, [x9, #CTX_BUF_V_CACHE]
        add     x7, x7, x11
        ldr     x12, [x9, #CTX_N_KV_HEADS]
1:      mov     x13, #0
        cbnz    x10, 3f
2:      add     x14, x0, x13
        ldp     q0, q1, [x14]
        add     x14, x1, x13
        ldp     q2, q3, [x14]
        add     x14, x6, x13
        stp     q0, q1, [x14]
        add     x14, x7, x13
        stp     q2, q3, [x14]
        add     x13, x13, #32
        cmp     x13, x3
        b.lo    2b
        b       4f
3:      add     x14, x0, x13
        ldp     q0, q1, [x14]
        add     x14, x1, x13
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
        b.lo    3b
4:      add     x0, x0, x3
        add     x1, x1, x3
        add     x6, x6, x5
        add     x7, x7, x5
        subs    x12, x12, #1
        b.ne    1b
        ret

// void dnb_gates_item(uint64 t x0): token t's beta and decay of each value
// head (dn_gates) from its b and a (qp_ba) into qp_gates
dnb_gates_item:
        ADR_L   x9, qp
        ldr     x1, [x9, #QP_DTA]
        ADR_L   x10, g_ctx
        ldr     x4, [x10, #CTX_NVH]
        ADR_L   x2, qp_gates
        add     x2, x2, x0, lsl #9
        add     x3, x2, #256
        ADR_L   x9, qp_ba
        add     x0, x9, x0, lsl #9
        b       dn_gates

// void dnb_q_item(uint64 t x0): token t's row of buf_batt (times sigmoid of
// its gate rows in an attention layer) into its q8b slot.
dnb_q_item:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        bl      dnb_gate
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_Q_DIM]
        mov     x2, x19
        mov     x3, #0
        bl      quantize_x_slot
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void dnb_qn_item(uint64 g x0): dnb_q_item for the NPU, tokens 4 g ..
// 4 g + 3 of the pass (fewer in the last group): their rows of buf_batt
// (gated in an attention layer) in fp16 into the input of O, four tokens
// in one 64-byte line of each plane.
dnb_qn_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        lsl     x19, x0, #2                     // t0
        ADR_L   x9, tp_ab_b
        ldr     x20, [x9]
        sub     x20, x20, x19
        cmp     x20, #4
        mov     x9, #4
        csel    x20, x20, x9, lo                // tokens of the group
        mov     x21, #0
1:      add     x0, x19, x21
        bl      dnb_gate
        add     x21, x21, #1
        cmp     x21, x20
        b.lo    1b
        ADR_L   x9, g_ctx
        ldr     x3, [x9, #CTX_Q_DIM]
        ldr     x1, [x9, #CTX_BUF_BATT]
        mul     x10, x19, x3
        add     x1, x1, x10, lsl #2             // row t0
        cmp     x20, #4
        b.lo    2f
        mov     x0, x19
        lsl     x2, x3, #2
        lsr     x4, x3, #3
        mov     x3, #0
        bl      npu_scatter4
        b       9f
2:      mov     x21, #0                         // the last group: one token at
3:      add     x0, x19, x21                    // a time
        ADR_L   x9, g_ctx
        ldr     x3, [x9, #CTX_Q_DIM]
        ldr     x1, [x9, #CTX_BUF_BATT]
        mul     x10, x0, x3
        add     x1, x1, x10, lsl #2
        mov     x2, #0
        lsr     x3, x3, #3
        bl      npu_scatter
        add     x21, x21, #1
        cmp     x21, x20
        b.lo    3b
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// float *dnb_gate(uint64 t x0) -> x0: token t's row of buf_batt, times
// sigmoid of its gate rows (buf_dnb) in an attention layer.
dnb_gate:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_Q_DIM]
        ldr     x20, [x9, #CTX_BUF_BATT]
        mul     x11, x19, x10
        add     x20, x20, x11, lsl #2
        ADR_L   x9, qp
        ldr     x11, [x9, #QP_GATE]
        cbz     x11, 1f
        ldr     x1, [x9, #QP_DNB]
        ldr     x11, [x9, #QP_ROW]
        madd    x1, x19, x11, x1
        ADR_L   x9, g_ctx
        ldr     x11, [x9, #CTX_KV_DIM]
        add     x11, x10, x11, lsl #1           // the gate rows after q, k, v
        add     x1, x1, x11, lsl #2
        mov     x0, x20
        mov     x2, x10
        bl      q35_gate
1:      mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void sh_in_item(uint64 t x0): token t's row of buf_bxb into its q8b slot.
sh_in_item:
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_DIM]
        ldr     x10, [x9, #CTX_BUF_BXB]
        mul     x11, x0, x1
        mov     x2, x0
        add     x0, x10, x11, lsl #2
        mov     x3, #0
        b       quantize_x_slot

// void sh_silu_item(uint64 t x0): SwiGLU of token t's gate/up row of the
// shared expert (buf_dnb), the result into its q8b slot.
sh_silu_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        ADR_L   x9, g_ctx
        ldr     x20, [x9, #CTX_SH_DIM]
        ADR_L   x9, qp
        ldr     x21, [x9, #QP_DNB]
        mul     x11, x19, x20
        add     x21, x21, x11, lsl #3
        mov     x0, x21
        add     x1, x21, x20, lsl #2
        mov     x2, x20
        bl      silu_mul
        mov     x0, x21
        mov     x1, x20
        mov     x2, x19
        mov     x3, #0
        bl      quantize_x_slot
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void sh_add_item(uint64 t x0): token t's row of buf_bx += sigmoid(w .
// its row of buf_bxb) times its row of the shared expert's outputs
// (buf_batt, rows of dim).
sh_add_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_DIM]
        mul     x20, x0, x19
        lsl     x20, x20, #2
        mov     x0, x20
        bl      sh_gate
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_BX]
        add     x0, x0, x20
        ldr     x1, [x9, #CTX_BUF_BATT]
        add     x1, x1, x20
        mov     x2, x19
        bl      moe_axpy
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void q35_shadd_item(uint64 t x0): sh_add_item for the NPU: the outputs of
// the shared expert's down there (token t of the pass) through a row on the
// stack.
q35_shadd_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x29, sp
        mov     x21, x0                         // t
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_DIM]
        lsl     x20, x19, #2
        sub     sp, sp, x20
        mov     x22, sp                         // the row
        mul     x20, x21, x20                   // the token's offset in the rows
        mov     x0, x21
        mov     x1, #0
        lsr     x2, x19, #2
        mov     x3, x22
        mov     x4, #0
        bl      npu_gather
        mov     x0, x20
        bl      sh_gate
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_BX]
        add     x0, x0, x20
        mov     x1, x22
        mov     x2, x19
        bl      moe_axpy
        mov     sp, x29
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// float sh_gate(uint64 off x0) -> s0: sigmoid(w . the row of buf_bxb at
// byte offset off), the shared expert's gate (w: qp's QP_SHG).
sh_gate:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_BUF_BXB]
        add     x1, x1, x0
        ldr     x2, [x9, #CTX_DIM]
        ADR_L   x10, qp
        ldr     x0, [x10, #QP_SHG]
        bl      moe_dot
        fcvt    d0, s0
        fneg    d0, d0
        ADR_L   x9, dn_consts
        ldr     d1, [x9, #24]
        fmin    d0, d0, d1
        bl      exp_f64
        fmov    d1, #1.0
        fadd    d0, d0, d1
        fdiv    d0, d1, d0
        fcvt    s0, d0
        ldp     x29, x30, [sp], #16
        ret

        .data
        .p2align 3
dn_consts:
        .single 0.08838834764831845             // 1/sqrt(128)
        .single 0
        .double -700.0
        .single 1e-6
        .single 0.0078125                       // 1/128
        .double 700.0

        .ifdef MOE_PROF
        .section .rodata
qp_prof7: .asciz " v7 (attention mixer, O, adds to the streams, MLP mixer, PLE):"
qp_ring1: .asciz "[asm-llm] npu ring: "
qp_ring2: .asciz " ms converting layers, "
qp_ring3: .asciz " ms of them before a matmul (not while the NPU ran)"
qp_rby0: .asciz "; groups of 16 rows by the side threads "
qp_rby1: .asciz ", in the waits "
qp_rby2: .asciz ", before a matmul "
qp_rby3: .asciz "\n"
        .balign 8
qp_rby: .quad   qp_rby0, qp_rby1, qp_rby2
        .text
        .endif

        .bss
        .p2align 6
g_dn_off: .skip 8 * MAX_LAYERS                  // DeltaNet slot of layer l (bytes)
g_dn_bytes: .skip 8                             // the bytes of all slots
dn_pend:  .skip 8                               // --mtp-spec: the drafts taken whose
                                                // updates the trunk's S lacks
dn_hsrc:  .skip 8                               // the last one's set of slots minus
                                                // the trunk's (its history)
qp_g1:    .skip 8                               // 1: a pass of --mtp-spec (its
                                                // attention: attn_kv_pass, or
                                                // attn_h_pass)
dn_rbuf:  .skip 8                               // the drafts' records [layer][SPEC_BMAX]
dnr_p:    .skip 32                              // a layer's: the first, a record's
                                                // bytes, delta's and the decays' offsets
dnp_s:    .skip 8                               // dnp_layer: the layer's slot
dn_dlt:   .skip 8 * SPEC_DMAX                   // --mtp-spec: the sets of slots of a
                                                // pass (the history after each draft)
                                                // minus the trunk's
dn_delta: .skip 8                               // not 0: a --mtp-spec pass of drafts
snp_nodn: .skip 8                               // 1: q35_snap without the slots
dn_ba:    .skip 4 * 128                         // b [nvh], a [nvh]
dn_bap:   .skip 16                              // dn_ba_item: the layer's b, a rows, 1: BF16
dn_cvp:   .skip 40                              // dn_conv_item: x, history, taps, plane, nkh
dn_beta:  .skip 4 * 64
dn_decay: .skip 4 * 64
dn_par:   .skip 64                              // the heads' job (dn_head_item)
snp:      .skip 32                              // q35_snap_item's slots, snapshot, bytes, restore
q35_cut:  .skip 16                              // --serve: a snapshot inside the prompt: its
                                                // position, its buffer (0: none)
qp:       .skip 200                             // q35_prefill's layer and pass
qp_ba:    .skip 512 * NPU_BATCH                 // b, a [token][128] (passes of
qp_gates: .skip 512 * NPU_BATCH                 // NPU_BATCH tokens with the NPU),
                                                // beta [64], decay [64] a token
