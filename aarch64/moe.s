// ============================================================================
// moe.s — a mixture of experts in place of the MLP (Qwen3-30B-A3B and the
// like: the .asmbin v5 of scripts/export_gguf_moe.py), for one token
//
// Each layer's router (F32 [experts][dim], in the layer's block after o)
// scores the token's normalized x; the n_used best experts run, each as one
// matmul of its gate and up rows (Q4_K), SwiGLU and a matmul of its down rows
// (Q4_K, or Q8_0 where the GGUF had Q6_K), and x gets their outputs weighted
// by the softmax of their scores: Qwen3's renormalized top-k probabilities,
// whose common denominator cancels. The experts of every layer follow the
// layers in the file; a table gives each layer's offsets and types.
// ============================================================================
        .include "constants.s"

        .text
        .global moe_validate, moe_repack_layer, moe_ffn

// uint32 moe_validate(const void *hdr x0, uint64 size x1) -> w0 = 0, or 1:
// the expert fields of an .asmbin v5 into g_ctx (CTX_IS_MOE = 1), each
// layer's experts inside the file, K of every matmul a multiple of 256
// (Q4_K) and at most Q8_MAX_K. Leaf.
moe_validate:
        ldr     w2, [x0, #HDR_FLAGS]
        mov     w3, #(HDR_FLAG_MOE | HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4K | HDR_FLAG_FP16_SCALES)
        and     w4, w2, w3
        cmp     w4, w3
        b.ne    9f
        ldr     w3, [x0, #HDR_MOE_N_EXP]        // x3 = experts
        ldr     w4, [x0, #HDR_MOE_N_USED]       // x4 = used per token
        ldr     w5, [x0, #HDR_MOE_EXP_DIM]      // x5 = expert_dim
        ldr     w6, [x0, #HDR_MOE_RENORM]
        cmp     w6, #1
        b.ne    9f
        cbz     w3, 9f
        cmp     w3, #MOE_MAX_EXP
        b.hi    9f
        cbz     w4, 9f
        cmp     w4, #MOE_MAX_USED
        b.hi    9f
        cmp     w4, w3
        b.hi    9f
        cbz     w5, 9f
        tst     w5, #255
        b.ne    9f
        mov     w6, #Q8_MAX_K
        cmp     w5, w6
        b.hi    9f
        mul     w6, w4, w5                      // the MLP buffers hold the
        ldr     w7, [x0, #HDR_HIDDEN_DIM]       // used experts' gate and up
        cmp     w6, w7
        b.ne    9f
        ldr     w7, [x0, #HDR_DIM]              // x7 = dim
        cbz     w7, 9f
        tst     w7, #255
        b.ne    9f
        ldr     w8, [x0, #HDR_N_LAYERS]         // x8 = layers
        cmp     w8, #MAX_LAYERS
        b.hi    9f
        ldr     x9, [x0, #HDR_MOE_TABLE]        // x9 = offset of the table
        tst     x9, #7
        b.ne    9f
        cmp     x9, x1
        b.hi    9f
        add     x10, x9, x8, lsl #5
        cmp     x10, x1
        b.hi    9f
        add     x10, x0, x9                     // entry
        mov     x11, x8
1:      cbz     x11, 8f
        ldr     w12, [x10, #MOE_TAB_TGU]        // gate/up: experts * 2 expert_dim
        mov     x13, x7                         // rows of dim
        cmp     w12, #2
        b.eq    2f
        cbnz    w12, 9f
        add     x14, x13, x13, lsr #4           // Q8_0: K + K/16 bytes a row
        b       3f
2:      lsr     x14, x13, #1                    // Q4_K: K/2 + K/16
        add     x14, x14, x13, lsr #4
3:      mul     x14, x14, x5
        lsl     x14, x14, #1
        mul     x14, x14, x3
        ldr     x15, [x10, #MOE_TAB_GU]
        tst     x15, #63
        b.ne    9f
        cmp     x15, x1
        b.hi    9f
        add     x14, x14, x15
        cmp     x14, x1
        b.hi    9f
        ldr     w12, [x10, #MOE_TAB_TDOWN]      // down: experts * dim rows of
        mov     x13, x5                         // expert_dim
        cmp     w12, #2
        b.eq    4f
        cbnz    w12, 9f
        add     x14, x13, x13, lsr #4
        b       5f
4:      lsr     x14, x13, #1
        add     x14, x14, x13, lsr #4
5:      mul     x14, x14, x7
        mul     x14, x14, x3
        ldr     x15, [x10, #MOE_TAB_DOWN]
        tst     x15, #63
        b.ne    9f
        cmp     x15, x1
        b.hi    9f
        add     x14, x14, x15
        cmp     x14, x1
        b.hi    9f
        add     x10, x10, #MOE_TAB_SZ
        sub     x11, x11, #1
        b       1b
8:      ADR_L   x10, g_ctx
        mov     x11, #1
        str     x11, [x10, #CTX_IS_MOE]
        str     x3, [x10, #CTX_N_EXP]
        str     x4, [x10, #CTX_N_USED]
        str     x5, [x10, #CTX_EXP_DIM]
        add     x9, x0, x9
        str     x9, [x10, #CTX_MOE_TAB]
        mov     w0, #0
        ret
9:      mov     w0, #1
        ret

// void moe_repack_layer(uint64 l x0, int64 delta x1): the experts of layer l
// (gate/up and down of each) into the 4-row interleaved copy of the file
// (repack_model)
moe_repack_layer:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        mov     x20, x1
        ldr     x21, [x19, #CTX_MOE_TAB]
        add     x21, x21, x0, lsl #5            // the layer's entry
        ldr     x22, [x19, #CTX_MMAP_BASE]
        ldr     x0, [x21, #MOE_TAB_GU]
        add     x0, x0, x22
        add     x1, x0, x20
        ldr     x2, [x19, #CTX_N_EXP]
        ldr     x3, [x19, #CTX_EXP_DIM]
        mul     x2, x2, x3
        lsl     x2, x2, #1
        ldr     x3, [x19, #CTX_DIM]
        ldr     w4, [x21, #MOE_TAB_TGU]
        bl      moe_repack
        ldr     x0, [x21, #MOE_TAB_DOWN]
        add     x0, x0, x22
        add     x1, x0, x20
        ldr     x2, [x19, #CTX_N_EXP]
        ldr     x3, [x19, #CTX_DIM]
        mul     x2, x2, x3
        ldr     x3, [x19, #CTX_EXP_DIM]
        ldr     w4, [x21, #MOE_TAB_TDOWN]
        bl      moe_repack
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// moe_repack(src x0, dst x1, M x2, K x3, type w4): the repack of the type
moe_repack:
        cmp     w4, #2
        b.eq    repack_q4k_4x4
        b       repack_q8_0_4x4

// void moe_ffn(uint64 l x0, const float *router x1): layer l's experts for
// the token (transformer_forward): logits of buf_xb, the n_used largest (the
// first on ties), the softmax of theirs as weights; for each chosen expert
// its gate/up matmul into slot j of buf_gate (2 expert_dim floats; buf_up
// follows buf_gate, together n_used of them), SwiGLU there, its down matmul
// into slot j of the outputs; buf_x += the weighted outputs.
// buf_moe: logits [experts], choices [MOE_MAX_USED] u32, weights
// [MOE_MAX_USED] f32, then (64-byte aligned) the outputs [n_used][dim]
        .equ ME_ENTRY,  96
        .equ ME_SLOT,   104
        .equ ME_SZ,     112
moe_ffn:
        stp     x29, x30, [sp, #-ME_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x20, x0                         // layer
        mov     x21, x1                         // router
        ldr     x22, [x19, #CTX_BUF_MOE]        // logits
        ldr     x23, [x19, #CTX_N_EXP]
        ldr     x24, [x19, #CTX_DIM]
        mov     x25, #0
1:      mul     x0, x25, x24
        add     x0, x21, x0, lsl #2
        ldr     x1, [x19, #CTX_BUF_XB]
        mov     x2, x24
        bl      moe_dot
        str     s0, [x22, x25, lsl #2]
        add     x25, x25, #1
        cmp     x25, x23
        b.lo    1b
        ldr     x26, [x19, #CTX_N_USED]
        add     x27, x22, x23, lsl #2           // choices
        add     x28, x27, #(4 * MOE_MAX_USED)   // their weights
        mov     x25, #0
2:      mov     x0, x22                         // the largest logit left
        mov     x1, x23
        bl      argmax_f32
        str     w0, [x27, x25, lsl #2]
        ldr     s0, [x22, x0, lsl #2]
        str     s0, [x28, x25, lsl #2]
        movz    w1, #0xff80, lsl #16            // -inf: taken
        str     w1, [x22, x0, lsl #2]
        add     x25, x25, #1
        cmp     x25, x26
        b.lo    2b
        mov     x0, x28
        mov     x1, x26
        bl      softmax
        ldr     x9, [x19, #CTX_MOE_TAB]
        add     x9, x9, x20, lsl #5
        str     x9, [sp, #ME_ENTRY]
        mov     x25, #0                         // j
3:      ldr     x9, [sp, #ME_ENTRY]             // gate/up of expert choices[j]:
        ldr     w10, [x9, #MOE_TAB_TGU]         // 2 expert_dim rows of dim at
        mov     x11, #40                        // off_gu + e * rows * row bytes
        mul     x11, x10, x11
        ADR_L   x12, g_ktab
        str     x11, [x12]
        mov     x0, x24
        mov     w1, w10
        bl      moe_rowbytes
        ldr     x13, [x19, #CTX_EXP_DIM]
        lsl     x14, x13, #1                    // rows
        mul     x0, x0, x14
        ldr     w12, [x27, x25, lsl #2]
        mul     x0, x0, x12
        ldr     x9, [sp, #ME_ENTRY]
        ldr     x1, [x9, #MOE_TAB_GU]
        add     x0, x0, x1
        ldr     x1, [x19, #CTX_MMAP_BASE]
        add     x0, x0, x1
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_GATE]
        mul     x3, x25, x14
        add     x2, x2, x3, lsl #2
        str     x2, [sp, #ME_SLOT]
        mov     x3, x14
        mov     x4, x24
        bl      tp_matmul
        ldr     x0, [sp, #ME_SLOT]              // gate = silu(gate) * up
        ldr     x2, [x19, #CTX_EXP_DIM]
        add     x1, x0, x2, lsl #2
        bl      silu_mul
        ldr     x9, [sp, #ME_ENTRY]             // down: dim rows of expert_dim
        ldr     w10, [x9, #MOE_TAB_TDOWN]
        mov     x11, #40
        mul     x11, x10, x11
        ADR_L   x12, g_ktab
        str     x11, [x12]
        ldr     x0, [x19, #CTX_EXP_DIM]
        mov     w1, w10
        bl      moe_rowbytes
        mul     x0, x0, x24
        ldr     w12, [x27, x25, lsl #2]
        mul     x0, x0, x12
        ldr     x9, [sp, #ME_ENTRY]
        ldr     x1, [x9, #MOE_TAB_DOWN]
        add     x0, x0, x1
        ldr     x1, [x19, #CTX_MMAP_BASE]
        add     x0, x0, x1
        ldr     x1, [sp, #ME_SLOT]
        bl      moe_outputs
        mul     x3, x25, x24
        add     x2, x2, x3, lsl #2
        mov     x3, x24
        ldr     x4, [x19, #CTX_EXP_DIM]
        bl      tp_matmul
        add     x25, x25, #1
        cmp     x25, x26
        b.lo    3b
        mov     x25, #0                         // buf_x += weight j * output j
4:      bl      moe_outputs
        mul     x3, x25, x24
        add     x1, x2, x3, lsl #2
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     s0, [x28, x25, lsl #2]
        mov     x2, x24
        bl      moe_axpy
        add     x25, x25, #1
        cmp     x25, x26
        b.lo    4b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #ME_SZ
        ret

// moe_outputs -> x2 = the outputs in buf_moe (x22 = buf_moe, x23 =
// experts, as in moe_ffn). Leaf; x0, x1, x3, x4 kept.
moe_outputs:
        add     x2, x22, x23, lsl #2
        add     x2, x2, #(8 * MOE_MAX_USED + 63)
        and     x2, x2, #~63
        ret

// uint64 moe_rowbytes(uint64 K x0, uint32 type w1) -> bytes of a row: Q4_K
// K/2 + K/16, Q8_0 K + K/16. Leaf.
moe_rowbytes:
        lsr     x2, x0, #4
        cmp     w1, #2
        b.eq    1f
        add     x0, x0, x2
        ret
1:      add     x0, x2, x0, lsr #1
        ret

// float moe_dot(const float *a x0, const float *b x1, uint64 n x2) -> s0
// (n a multiple of 16). Leaf.
moe_dot:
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
        b.ne    1b
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v0.4s, v0.4s, v2.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
        ret

// void moe_axpy(float *x x0, const float *y x1, float w s0, uint64 n x2):
// x += w y (n a multiple of 8). Leaf.
moe_axpy:
1:      ldp     q1, q2, [x0]
        ldp     q3, q4, [x1], #32
        fmla    v1.4s, v3.4s, v0.s[0]
        fmla    v2.4s, v4.4s, v0.s[0]
        stp     q1, q2, [x0], #32
        subs    x2, x2, #8
        b.ne    1b
        ret
