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

        .equ MG_W,      0                       // mg: the chosen experts' repacked
        .equ MG_ROWS,   128                     // gate/up rows, their count, K,
        .equ MG_K,      136                     // buf_gate, rows per chunk, chunks
        .equ MG_OUT,    144                     // per expert
        .equ MG_CHUNK,  152
        .equ MG_CPE,    160
        .equ MG_SZ,     168
        .equ MD_KMAX,   1024                    // moe_down_item: expert_dim at most

        .text
        .global moe_validate, moe_repack_layer, moe_ffn, moe_layer_batch
        .global moe_dot, moe_dot4, moe_dot4_bf16, moe_axpy, moe_repack, moe_rowbytes
        .global repack_rows, load_all
        .global moe_own_item, mo_st, mo_open, moe_dot4_a16, moe_nsel_item, mr_npu, mr_router
        .global moe_group, moe_q8_item
        .global mo_ends

// uint32 moe_validate(const void *hdr x0, uint64 size x1) -> w0 = 0, or 1:
// the expert fields of an .asmbin v5 into g_ctx (CTX_IS_MOE = 1), each
// layer's experts inside the file, K of every matmul a multiple of 256
// (Q4_K) and at most Q8_MAX_K. Leaf.
moe_validate:
        ldr     w2, [x0, #HDR_FLAGS]
        mov     w3, #(HDR_FLAG_MOE | HDR_FLAG_Q4_LAYERS | HDR_FLAG_Q4K | HDR_FLAG_FP16_SCALES)
        tbz     w2, #7, 0f                      // v6 (HDR_FLAG_HYBRID): Q8_0
        mov     w3, #(HDR_FLAG_MOE | HDR_FLAG_HYBRID | HDR_FLAG_FP16_SCALES)
0:      and     w4, w2, w3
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
        ldr     w10, [x0, #HDR_HEAD_DIM]        // the prompt's attention by pairs
        cmp     w10, #128                       // of query heads (moe_prefill):
        b.eq    0f                              // head_dim 128, an even number of
        tbz     w2, #7, 9f                      // query heads per kv head (v6: its
0:      ldr     w10, [x0, #HDR_N_HEADS]         // prompt runs token by token)
        ldr     w11, [x0, #HDR_N_KV_HEADS]
        cbz     w11, 9f
        udiv    w12, w10, w11
        msub    w13, w12, w11, w10
        cbnz    w13, 9f
        tbnz    w12, #0, 9f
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
        cmp     w12, #4                         // Q8_0 (0), Q4_K (2), IQ4_XS (3),
        b.hi    9f                              // Q5_K (4)
        cmp     w12, #1
        b.eq    9f
        add     x14, x13, x13, lsr #4           // Q8_0: K + K/16 bytes a row
        cbz     w12, 3f
        lsr     x14, x13, #1                    // Q4_K, IQ4_XS: K/2 + K/16
        add     x14, x14, x13, lsr #4
        cmp     w12, #4
        b.ne    3f
        add     x14, x14, x13, lsr #3           // Q5_K: + K/8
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
        cmp     w12, #4
        b.hi    9f
        cmp     w12, #1
        b.eq    9f
        add     x14, x13, x13, lsr #4
        cbz     w12, 5f
        lsr     x14, x13, #1
        add     x14, x14, x13, lsr #4
        cmp     w12, #4
        b.ne    5f
        add     x14, x14, x13, lsr #3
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

// moe_repack(src x0, dst x1, M x2, K x3, type w4): repack_rows, then the source
// rows' pages out of the process and out of the page cache
// (MADV_PAGEOUT): a 20 GB file in the cache (just written, or read for the
// copy) and the 20 GB copy filled the memory, and reclaim swapped out GBs of
// the copy even with the cache left; the first request then waited for them
moe_repack:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0                         // src
        bl      repack_rows
        and     x1, x0, #~4095                  // from the page of the first row to
        and     x0, x19, #~4095                 // that of the last one's end: the
        subs    x1, x1, x0                      // next matrix begins in it
        b.eq    3f
        stp     x0, x1, [sp, #-16]!
        mov     x2, #MADV_PAGEOUT               // out of the page cache too
        bl      sys_madvise
        ldp     x9, x10, [sp], #16
        cmp     x0, #0
        b.ge    3f
        mov     x0, x9                          // (a kernel before 5.4: only out
        mov     x1, x10                         // of this process)
        mov     x2, #MADV_DONTNEED
        bl      sys_madvise
3:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// const void *repack_rows(const void *src x0, void *dst x1, uint64 M x2,
// uint64 K x3, uint32 type w4) -> the end of the source rows: a matrix of the
// file into the 4-row interleaved copy, by its type there (WT_Q6_0, WT_Q5_0:
// Q8_0 rows in the file). In parts of up to LD_PART bytes, the reads of the
// file's next LD_AHEAD bytes started before each (load_ask): the page faults
// alone would read 128 KiB at a time.
        .equ LD_PART,   2 << 20
        .equ LD_AHEAD,  16 << 20
        .equ LD_PIECE,  512 << 10
repack_rows:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0                         // src
        mov     x20, x1                         // dst
        mov     x21, x2                         // the rows left
        mov     x22, x3                         // K
        ADR_L   x23, repack_tab
        ubfiz   x9, x4, #5, #3
        add     x23, x23, x9                    // the type's entry
        ldrh    w24, [x23, #16]
        ldrh    w25, [x23, #18]
        mul     x24, x24, x22
        lsr     x24, x24, #8                    // bytes of a row in the file
        mul     x25, x25, x22
        lsr     x25, x25, #8                    // and in the copy
        mov     x9, #LD_PART
        udiv    x26, x9, x24
        and     x26, x26, #~3
        cmp     x26, #4
        mov     x9, #4
        csel    x26, x26, x9, hs                // rows of a part
        madd    x27, x21, x24, x19              // the end of the source rows
1:      cbz     x21, 9f
        cmp     x21, x26
        csel    x28, x21, x26, lo
        mov     x0, x19
        mov     x1, x27
        bl      load_ask
        ldr     x9, [x23, #8]                   // 6 and 5 bits: the flag's promise,
        cbz     x9, 2f                          // checked: a code out of them would
        mov     x0, x19                         // become another one
        mov     x1, x28
        mov     x2, x22
        blr     x9
        cbz     x0, 7f
2:      mov     x0, x19
        mov     x1, x20
        mov     x2, x28
        mov     x3, x22
        ldr     x9, [x23]
        blr     x9
        madd    x19, x28, x24, x19
        madd    x20, x28, x25, x20
        sub     x21, x21, x28
        b       1b
7:      mov     x0, #2
        ADR_L   x1, msg_not6
        bl      write_cstr
        mov     x0, #1
        b       sys_exit_group
9:      mov     x0, x27
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

        .macro  REPACK fn, file, copy, fits=0   // bytes of 256 weights in each
        .quad   \fn, \fits
        .hword  \file, \copy
        .skip   12
        .endm
        .section .rodata
        .balign 8
repack_tab:                                     // by type
        REPACK  repack_q8_0_4x4, 272, 272
        REPACK  repack_q4_0_4x4, 144, 144
        REPACK  repack_q4k_4x4, 144, 144
        REPACK  repack_iq4xs_4x4, 144, 144
        REPACK  repack_q5k_4x4, 176, 176
        REPACK  repack_q6k_4x4, 210, 210
        REPACK  repack_q6_0_4x4, 272, 208, fits_q6_0
        REPACK  repack_q5_0_4x4, 272, 176, fits_q5_0
        .if     WT_Q6_0 != 6 || WT_Q5_0 != 7
        .error  "repack_tab: the types' order"
        .endif
        .text

// void load_ask(const void *p x0, const void *end x1): the reads of the file's
// LD_AHEAD bytes from p on started, but for those asked for already (the parts
// follow each other): up to the end of the model's file, in another file (the
// MTP block's) up to end. LD_PIECE at a time, as one MADV_WILLNEED starts no
// more than the disk's largest request.
load_ask:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_MMAP_BASE]
        ldr     x11, [x9, #CTX_MMAP_SIZE]
        sub     x12, x0, x10
        cmp     x12, x11
        add     x10, x10, x11
        csel    x22, x10, x1, lo
        add     x22, x22, #4095
        and     x22, x22, #~4095                // the end's page
        mov     x9, #LD_AHEAD
        add     x20, x0, x9
        cmp     x20, x22
        csel    x20, x20, x22, lo               // as far as this
        and     x19, x0, #~4095
        ADR_L   x21, ld_asked
        ldp     x9, x10, [x21]                  // [from, to) was asked for: go on
        cmp     x19, x9                         // from its end if p lies in it
        ccmp    x19, x10, #2, hs
        csel    x9, x9, x19, ls
        csel    x19, x10, x19, ls
        str     x9, [x21]
1:      cmp     x19, x20
        b.hs    2f
        mov     x0, x19
        sub     x1, x22, x19
        mov     x9, #LD_PIECE
        cmp     x1, x9
        csel    x1, x1, x9, lo
        add     x19, x19, x1
        mov     x2, #MADV_WILLNEED
        bl      sys_madvise
        b       1b
2:      str     x19, [x21, #8]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void load_all(const void *p x0, const void *end x1): the reads of all of the
// file's bytes from p to end started (load_ask)
load_all:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
1:      mov     x0, x19
        mov     x1, x20
        bl      load_ask
        mov     x9, #LD_AHEAD
        add     x19, x19, x9
        cmp     x19, x20
        b.lo    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void moe_ffn(uint64 l x0, const float *router x1): layer l's experts for
// the token (transformer_forward): logits of buf_xb (a job of the pool,
// moe_rdot_item), the n_used largest (the first on ties), the softmax of
// theirs as weights; for each chosen expert
// its gate/up matmul into slot j of buf_gate (2 expert_dim floats; buf_up
// follows buf_gate, together n_used of them), SwiGLU there, its down matmul
// into slot j of the outputs; buf_x += the weighted outputs.
// buf_moe: logits [experts], choices [MOE_MAX_USED] u32, weights
// [MOE_MAX_USED] f32, then (64-byte aligned) the outputs [n_used][dim]
        .equ ME_ENTRY,  96
        .equ ME_SLOT,   104
        .equ ME_SZ,     112
moe_ffn:
        MPROF   9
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
        R16     x10, x20, R16_ROUTER, x11       // or its BF16 rows (q4_rows_bf16)
        ADR_L   x9, mrd                         // the router's dots, 8 experts an
        stp     x21, x10, [x9]                  // item of the pool
        ADR_L   x0, moe_rdot_item
        add     x1, x23, #7
        lsr     x1, x1, #3
        bl      tp_for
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
        MPROF   10
        ldr     x9, [x19, #CTX_MOE_TAB]
        add     x9, x9, x20, lsl #5
        str     x9, [sp, #ME_ENTRY]
        ldr     x0, [x19, #CTX_BUF_XB]          // gate/up of the chosen experts:
        mov     x1, x24                         // x quantized once, one job over
        bl      quantize_x_q8_0                 // their rows (moe_gu_item), each
        ldr     x9, [sp, #ME_ENTRY]             // expert's 2 expert_dim rows of
        ldr     w10, [x9, #MOE_TAB_TGU]         // dim into slot j of buf_gate
        mov     x11, #40
        mul     x11, x10, x11
        ADR_L   x12, g_ktab
        str     x11, [x12]
        mov     x0, x24
        mov     w1, w10
        bl      moe_rowbytes
        ldr     x13, [x19, #CTX_EXP_DIM]
        lsl     x14, x13, #1                    // rows
        mul     x15, x0, x14                    // bytes of an expert
        ADR_L   x9, mg
        str     x14, [x9, #MG_ROWS]
        str     x24, [x9, #MG_K]
        ldr     x10, [x19, #CTX_BUF_GATE]
        str     x10, [x9, #MG_OUT]
        lsr     x10, x14, #3                    // chunks: an eighth of the rows,
        add     x10, x10, #3                    // whole 4-row groups
        and     x10, x10, #~3
        str     x10, [x9, #MG_CHUNK]
        add     x11, x14, x10
        sub     x11, x11, #1
        udiv    x11, x11, x10
        str     x11, [x9, #MG_CPE]
        ldr     x10, [sp, #ME_ENTRY]
        ldr     x10, [x10, #MOE_TAB_GU]
        ldr     x12, [x19, #CTX_MMAP_BASE]
        add     x10, x10, x12
        ADR_L   x12, g_mm_delta
        ldr     x12, [x12]
        add     x10, x10, x12                   // repacked gate/up of expert 0
        add     x13, x9, #MG_W
        mov     x25, #0
5:      ldr     w12, [x27, x25, lsl #2]
        madd    x12, x12, x15, x10
        str     x12, [x13, x25, lsl #3]
        add     x25, x25, #1
        cmp     x25, x26
        b.lo    5b
        ADR_L   x0, moe_gu_item
        mul     x1, x11, x26
        bl      tp_for
        MPROF   11
        ldr     x9, [sp, #ME_ENTRY]             // down in Q5_K (Qwen4's) on the
        ldr     w10, [x9, #MOE_TAB_TDOWN]       // repacked copy: one job over the
        cmp     w10, #4                         // chosen experts' rows, each on
        b.ne    30f                             // its own x (moe_down_item)
        ldr     x13, [x19, #CTX_EXP_DIM]
        cmp     x13, #MD_KMAX
        b.hi    30f
        ADR_L   x9, g_mm_delta
        ldr     x9, [x9]
        cbz     x9, 30f
        ADR_L   x0, moe_sq_item                 // each expert's SwiGLU and x
        mov     x1, x26                         // quantized, an item each
        bl      tp_for
        ldr     x0, [x19, #CTX_EXP_DIM]
        mov     w1, #4
        bl      moe_rowbytes
        mul     x15, x0, x24                    // bytes of an expert's down
        ldr     x9, [sp, #ME_ENTRY]
        ldr     x10, [x9, #MOE_TAB_DOWN]
        ldr     x12, [x19, #CTX_MMAP_BASE]
        add     x10, x10, x12
        ADR_L   x12, g_mm_delta
        ldr     x12, [x12]
        add     x10, x10, x12                   // repacked down of expert 0
        ADR_L   x13, md
        mov     x25, #0
32:     ldr     w12, [x27, x25, lsl #2]
        madd    x12, x12, x15, x10
        str     x12, [x13, x25, lsl #3]         // MG_W
        add     x25, x25, #1
        cmp     x25, x26
        b.lo    32b
        str     x24, [x13, #MG_ROWS]            // dim rows of expert_dim
        ldr     x9, [x19, #CTX_EXP_DIM]
        str     x9, [x13, #MG_K]
        bl      moe_outputs
        str     x2, [x13, #MG_OUT]
        lsr     x10, x24, #3                    // chunks: an eighth of the rows,
        add     x10, x10, #3                    // whole 4-row groups
        and     x10, x10, #~3
        str     x10, [x13, #MG_CHUNK]
        add     x11, x24, x10
        sub     x11, x11, #1
        udiv    x11, x11, x10
        str     x11, [x13, #MG_CPE]
        ADR_L   x0, moe_down_item
        mul     x1, x11, x26
        bl      tp_for
        b       34f
30:     mov     x25, #0                         // j: SwiGLU and down
3:      ldr     x13, [x19, #CTX_EXP_DIM]
        lsl     x14, x13, #1
        ldr     x2, [x19, #CTX_BUF_GATE]
        mul     x3, x25, x14
        add     x0, x2, x3, lsl #2
        str     x0, [sp, #ME_SLOT]              // gate = silu(gate) * up
        add     x1, x0, x13, lsl #2
        mov     x2, x13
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
34:     MPROF   12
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
        MPROF   13
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #ME_SZ
        ret

// int moe_few(uint64 l x0, const float *router x1, uint64 n x2): layer l's
// experts for the n <= MOE_SMALL rows of buf_mbxb and buf_mbx of a pass
// (--mtp-spec's passes of 2 to 5 tokens), each token's as moe_ffn computes
// them, but an expert chosen by several of the tokens read once for them:
// the router's logits of each token (mf_rdot_item) and its choices and
// weights as moe_ffn's; the union of the chosen experts; gate/up as one job
// over (expert, chunk) items, each chunk's rows for every token that chose
// the expert in turn (the next ones from L2), by the GEMV kernels on that
// token's own x (the _x entries); SwiGLU and its quantization per (token,
// choice) (mf_sq_item); down as one job as gate/up (mf_down_item); then
// buf_mbx[t] += w_tj output_tj for j = 0, 1, .. as moe_ffn adds them. Every
// value is moe_ffn's bit for bit. Returns x0 = 0, or -1 (nothing done) when
// the layer's experts are not those of these kernels (repacked Q4_K or
// IQ4_XS gate/up, Q5_K down), the sizes exceed the buffers or a token's
// logits are not numbers (expert 0 for every choice; the NPU's outputs may be
// inf until main checks the prompt's logits); the caller then runs moe_ffn
// per token.
        .equ MF_KMAX,   4096                    // dim at most
        .equ MF_EXP,    512                     // experts at most
        .equ MF_SLOTS,  MOE_SMALL * MOE_MAX_USED        // (token, choice): t MOE_MAX_USED + j
        .equ MF_GS,     2 * MD_KMAX * 4         // bytes of a slot's gate/up rows
        .equ MF_B,      0                       // mf_st: tokens
        .equ MF_G,      8                       //   router items per token (8 experts each)
        .equ MF_NU,     16                      //   choices per token
        .equ MF_N,      24                      //   experts of the union
        .equ MF_W,      32                      //   expert 0's repacked rows (gate/up, then down)
        .equ MF_EB,     40                      //   bytes of an expert's
        .equ MF_ROWS,   48                      //   rows of an expert
        .equ MF_K,      56                      //   K of the kernels
        .equ MF_CH,     64                      //   rows of a chunk
        .equ MF_CPE,    72                      //   chunks per expert
        .equ MF_KT,     80                      //   the kernels by variant
        .equ MF_KT2,    88                      //   the two-x kernels of gate/up, or 0
        .equ MF_KTN,    96                      //   matmulxn.s's for 1 to 4 x
        .equ MF_SZ,     112
moe_few:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x20, x0                         // layer
        mov     x21, x1                         // router
        mov     x22, x2                         // n
        ADR_L   x9, g_mm_delta                  // the kinds of these kernels
        ldr     x9, [x9]
        cbz     x9, 90f
        ldr     x23, [x19, #CTX_MOE_TAB]
        add     x23, x23, x20, lsl #5           // the layer's entry
        ldr     w10, [x23, #MOE_TAB_TGU]
        cmp     w10, #2                         // Q4_K or IQ4_XS
        ccmp    w10, #3, #4, ne
        b.ne    90f
        ldr     w10, [x23, #MOE_TAB_TDOWN]
        cmp     w10, #4                         // Q5_K
        b.ne    90f
        ldr     x9, [x19, #CTX_EXP_DIM]
        cmp     x9, #MD_KMAX
        b.hi    90f
        ldr     x9, [x19, #CTX_DIM]
        cmp     x9, #MF_KMAX
        b.hi    90f
        ldr     x9, [x19, #CTX_N_EXP]
        cmp     x9, #MF_EXP
        b.hi    90f
        MPROF   9
        R16     x10, x20, R16_ROUTER, x11       // the router (its BF16 rows, if any)
        ADR_L   x9, mrd
        stp     x21, x10, [x9]
        ADR_L   x24, mf_st
        str     x22, [x24, #MF_B]
        ldr     x9, [x19, #CTX_N_EXP]
        add     x9, x9, #7
        lsr     x9, x9, #3
        str     x9, [x24, #MF_G]
        ADR_L   x0, mf_rdot_item                // each token's logits, 8 experts
        mul     x1, x9, x22                     // an item
        ADR_L   x11, mf_rdotb_item              // BF16 rows: of all the tokens in
        cmp     x10, #0                         // an item
        csel    x0, x11, x0, ne
        csel    x1, x9, x1, ne
        bl      tp_for
        ldr     x25, [x19, #CTX_N_USED]         // each token's choices and their
        str     x25, [x24, #MF_NU]              // weights as moe_ffn's
        mov     x26, #0                         // t
1:      cmp     x26, x22
        b.hs    4f
        ADR_L   x27, mf_lg
        mov     x9, #(MF_EXP * 4)
        madd    x27, x26, x9, x27
        ADR_L   x28, mf_ch
        add     x28, x28, x26, lsl #6           // MOE_MAX_USED u32 a token
        mov     x20, #0                         // j (the layer is in the entry, x23)
2:      mov     x0, x27
        ldr     x1, [x19, #CTX_N_EXP]
        bl      argmax_f32
        str     w0, [x28, x20, lsl #2]
        ldr     s0, [x27, x0, lsl #2]
        ADR_L   x9, mf_w
        add     x9, x9, x26, lsl #6
        str     s0, [x9, x20, lsl #2]
        movz    w1, #0xff80, lsl #16            // -inf: taken
        str     w1, [x27, x0, lsl #2]
        add     x20, x20, #1
        cmp     x20, x25
        b.lo    2b
        ADR_L   x0, mf_w
        add     x0, x0, x26, lsl #6
        mov     x1, x25
        bl      softmax
        ldr     x9, [x19, #CTX_DIM]             // its x quantized for gate/up
        mul     x10, x26, x9
        ldr     x0, [x19, #CTX_BUF_MBXB]
        add     x0, x0, x10, lsl #2
        mov     x1, x9
        mov     x10, #MF_KMAX
        mul     x10, x26, x10
        ADR_L   x2, mf_xq
        add     x2, x2, x10
        ADR_L   x3, mf_xs
        add     x3, x3, x10, lsr #3
        ADR_L   x5, mf_xf
        add     x5, x5, x10, lsr #3
        bl      quantize_core
        mov     x10, #MF_KMAX
        mul     x10, x26, x10
        ADR_L   x0, mf_xs
        add     x0, x0, x10, lsr #3
        ADR_L   x1, mf_xf
        add     x1, x1, x10, lsr #3
        ADR_L   x2, mf_xz
        add     x2, x2, x10, lsr #2
        ldr     x3, [x19, #CTX_DIM]
        bl      mf_zip
        add     x26, x26, #1
        b       1b
4:      mov     x26, #0                         // the union: per expert its slots
        mov     x27, #0                         // entries
        ADR_L   x28, mf_ue
5:      cmp     x26, x22
        b.hs    9f
        mov     x20, #0
6:      ADR_L   x9, mf_ch
        add     x9, x9, x26, lsl #6
        ldr     w10, [x9, x20, lsl #2]          // e
        add     x11, x20, x26, lsl #4           // its slot (MOE_MAX_USED = 16)
        mov     x12, #0
7:      cmp     x12, x27
        b.hs    8f
        ldr     w13, [x28, x12, lsl #2]
        cmp     w13, w10
        b.ne    71f
        ADR_L   x14, mf_un                      // a token before chose it
        ldr     w15, [x14, x12, lsl #2]
        cmp     w15, #8                         // (more than an entry holds: a
        b.hs    90f                             // token took it for each choice)
        ADR_L   x16, mf_us
        add     x16, x16, x12, lsl #5           // MOE_SMALL (<= 8) u32 an entry
        str     w11, [x16, x15, lsl #2]
        add     w15, w15, #1
        str     w15, [x14, x12, lsl #2]
        b       81f
71:     add     x12, x12, #1
        b       7b
8:      str     w10, [x28, x27, lsl #2]         // a new one
        ADR_L   x14, mf_un
        mov     w15, #1
        str     w15, [x14, x27, lsl #2]
        ADR_L   x16, mf_us
        lsl     x17, x27, #5
        str     w11, [x16, x17]
        add     x27, x27, #1
81:     add     x20, x20, #1
        cmp     x20, x25
        b.lo    6b
        add     x26, x26, #1
        b       5b
9:      str     x27, [x24, #MF_N]
        MPROF   10
        ldr     w1, [x23, #MOE_TAB_TGU]         // gate/up: (expert, chunk) items
        ldr     x0, [x19, #CTX_DIM]
        str     x0, [x24, #MF_K]
        bl      moe_rowbytes
        ldr     x9, [x19, #CTX_EXP_DIM]
        lsl     x9, x9, #1                      // rows
        str     x9, [x24, #MF_ROWS]
        mul     x0, x0, x9
        str     x0, [x24, #MF_EB]
        ldr     x10, [x23, #MOE_TAB_GU]
        ldr     x11, [x19, #CTX_MMAP_BASE]
        add     x10, x10, x11
        ADR_L   x11, g_mm_delta
        ldr     x11, [x11]
        add     x10, x10, x11
        str     x10, [x24, #MF_W]
        bl      mf_chunks
        ldr     w10, [x23, #MOE_TAB_TGU]
        ADR_L   x11, q4k_x_kernels
        ADR_L   x12, iq4xs_x_kernels
        cmp     w10, #2
        csel    x11, x11, x12, eq
        str     x11, [x24, #MF_KT]
        ADR_L   x11, q4k_x2_kernels             // the two-x kernels
        ADR_L   x12, iq4xs_x2_kernels
        csel    x11, x11, x12, eq
        str     x11, [x24, #MF_KT2]
        ADR_L   x11, q4k_xn_kernels
        ADR_L   x12, iq4xs_xn_kernels
        csel    x11, x11, x12, eq
        str     x11, [x24, #MF_KTN]
        ADR_L   x0, mf_gu_item
        ldr     x1, [x24, #MF_CPE]
        mul     x1, x1, x27
        bl      tp_for
        MPROF   11
        ADR_L   x0, mf_sq_item                  // SwiGLU and x for down per slot
        mul     x1, x22, x25
        bl      tp_for
        ldr     x0, [x19, #CTX_EXP_DIM]         // down: (expert, chunk) items
        str     x0, [x24, #MF_K]
        mov     w1, #4
        bl      moe_rowbytes
        ldr     x9, [x19, #CTX_DIM]
        str     x9, [x24, #MF_ROWS]
        mul     x0, x0, x9
        str     x0, [x24, #MF_EB]
        ldr     x10, [x23, #MOE_TAB_DOWN]
        ldr     x11, [x19, #CTX_MMAP_BASE]
        add     x10, x10, x11
        ADR_L   x11, g_mm_delta
        ldr     x11, [x11]
        add     x10, x10, x11
        str     x10, [x24, #MF_W]
        bl      mf_chunks
        ADR_L   x0, mf_down_item
        ldr     x1, [x24, #MF_CPE]
        mul     x1, x1, x27
        bl      tp_for
        MPROF   12
        ADR_L   x0, mf_acc_item                 // buf_mbx[t] += w_tj output_tj,
        lsl     x1, x22, #2                     // j in order
        bl      tp_for
13:     MPROF   13
        mov     x0, #0
        b       99f
90:     mov     x0, #-1
99:     ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void mf_acc_item(uint64 i x0): quarter i mod 4 of token t = i / 4's row of
// buf_mbx += w_tj times output_tj's, j in order
mf_acc_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x9, g_ctx
        lsr     x10, x0, #2                     // t
        and     x11, x0, #3
        ldr     x12, [x9, #CTX_DIM]
        lsr     x20, x12, #2                    // values (dim a multiple of 32)
        mul     x11, x11, x20                   // from
        madd    x12, x10, x12, x11
        ldr     x19, [x9, #CTX_BUF_MBX]
        add     x19, x19, x12, lsl #2
        ADR_L   x21, mf_o                       // the token's slots
        mov     x12, #(MF_KMAX * 4 * MOE_MAX_USED)
        madd    x21, x10, x12, x21
        add     x21, x21, x11, lsl #2
        ADR_L   x22, mf_w
        add     x22, x22, x10, lsl #6
        ADR_L   x9, mf_st
        ldr     x23, [x9, #MF_NU]
1:      mov     x0, x19
        mov     x1, x21
        ldr     s0, [x22], #4
        mov     x2, x20
        bl      moe_axpy
        add     x21, x21, #(MF_KMAX * 4)
        subs    x23, x23, #1
        b.ne    1b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// mf_chunks: mf_st's chunk of an expert's MF_ROWS rows (an eighth, whole
// 4-row groups, as moe_ffn's) and their count. Leaf, x9-x11.
mf_chunks:
        ADR_L   x9, mf_st
        ldr     x10, [x9, #MF_ROWS]
        lsr     x11, x10, #3
        add     x11, x11, #3
        and     x11, x11, #~3
        str     x11, [x9, #MF_CH]
        add     x10, x10, x11
        sub     x10, x10, #1
        udiv    x10, x10, x11
        str     x10, [x9, #MF_CPE]
        ret

// void mf_rdotb_item(uint64 i x0): the logits (mf_lg) of experts 8 i ..
// 8 i + 7 for every token's row of buf_mbxb, by the router's BF16 rows, each
// read once (bf16_rows: moe_dot's bits)
mf_rdotb_item:
        ADR_L   x9, g_ctx
        lsl     x10, x0, #3                     // expert
        ldr     x11, [x9, #CTX_N_EXP]
        sub     x4, x11, x10
        cmp     x4, #8
        mov     x11, #8
        csel    x4, x4, x11, lo                 // rows
        ldr     x3, [x9, #CTX_DIM]
        ldr     x1, [x9, #CTX_BUF_MBXB]
        lsl     x6, x3, #2
        ADR_L   x11, mrd
        ldr     x11, [x11, #8]
        mul     x12, x10, x3
        add     x0, x11, x12, lsl #1
        ADR_L   x2, mf_lg
        add     x2, x2, x10, lsl #2
        ADR_L   x5, mf_st
        ldr     x5, [x5, #MF_B]
        mov     x7, #(MF_EXP * 4)
        b       bf16_rows

// void mf_rdot_item(uint64 i x0): moe_rdot_item for token i / MF_G's row of
// buf_mbxb, experts 8 (i mod MF_G) .. + 7, into its logits (mf_lg)
mf_rdot_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        ADR_L   x9, mf_st
        ldr     x10, [x9, #MF_G]
        udiv    x11, x0, x10                    // t
        msub    x20, x11, x10, x0
        lsl     x20, x20, #3                    // expert
        add     x21, x20, #8
        ldr     x9, [x19, #CTX_N_EXP]
        cmp     x21, x9
        csel    x21, x21, x9, lo                // end
        ldr     x9, [x19, #CTX_DIM]
        mul     x10, x11, x9
        ldr     x23, [x19, #CTX_BUF_MBXB]
        add     x23, x23, x10, lsl #2           // its x
        ADR_L   x24, mf_lg
        mov     x9, #(MF_EXP * 4)
        madd    x24, x11, x9, x24               // its logits
        ADR_L   x9, mrd
        ldr     x22, [x9, #8]
        cbnz    x22, 2f
1:      ADR_L   x9, mrd
        ldr     x0, [x9]
        ldr     x2, [x19, #CTX_DIM]
        mul     x1, x20, x2
        add     x0, x0, x1, lsl #2
        mov     x1, x23
        bl      moe_dot
        str     s0, [x24, x20, lsl #2]
        add     x20, x20, #1
        cmp     x20, x21
        b.lo    1b
        b       9f
2:      ldr     x5, [x19, #CTX_DIM]             // BF16 rows as moe_rdot_item
        mul     x9, x20, x5
        add     x1, x22, x9, lsl #1
        lsl     x9, x5, #1
        add     x2, x1, x9
        add     x3, x2, x9
        add     x4, x3, x9
        mov     x0, x23
        add     x6, x24, x20, lsl #2
        mov     x7, #4
        bl      moe_dot4_bf16
        add     x20, x20, #4
        cmp     x20, x21
        b.lo    2b
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void mf_gu_item(uint64 i x0, uint64 variant x1): rows of chunk i mod CPE of
// the gate/up of expert i / CPE of the union for each of its slots in turn,
// on its token's own x (mf_xq, mf_xs, mf_xf) into the slot's rows of mf_g.
// mf_down_item: the same for down, on the slot's own x (mf_dq, mf_ds, mf_df)
// into its row of mf_o.
mf_gu_item:
        cmp     x1, #4                          // four A76
        b.eq    mf_gu_xn
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        mov     x26, #0                         // gate/up
        b       1f
mf_down_item:
        cmp     x1, #4
        b.eq    mf_down_xn
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        mov     x26, #1                         // down
1:      ADR_L   x19, mf_st
        ldr     x9, [x19, #MF_CPE]
        udiv    x20, x0, x9                     // u
        msub    x10, x20, x9, x0
        ldr     x11, [x19, #MF_CH]
        mul     x21, x10, x11                   // r0
        add     x22, x21, x11
        ldr     x12, [x19, #MF_ROWS]
        cmp     x22, x12
        csel    x22, x22, x12, lo               // r1
        ADR_L   x9, mf_ue
        ldr     w9, [x9, x20, lsl #2]           // e
        ldr     x10, [x19, #MF_EB]
        ldr     x23, [x19, #MF_W]
        madd    x23, x9, x10, x23               // its rows
        cbnz    x26, 2f
        ldr     x24, [x19, #MF_KT]
        b       3f
2:      ADR_L   x24, q5k_x_kernels
3:      ldr     x24, [x24, x1, lsl #3]          // the kernel of the core
        ldr     x9, [x19, #MF_KT2]              // and its two-x one (none on an
        ADR_L   x10, q5k_x2_kernels             // A55)
        cmp     x26, #0
        csel    x9, x9, x10, eq
        mov     x27, #0
        cbz     x9, 31f
        ldr     x27, [x9, x1, lsl #3]
31:     mov     x25, #0                         // k
4:      ADR_L   x9, mf_un
        ldr     w9, [x9, x20, lsl #2]
        cmp     x25, x9
        b.hs    9f
        ADR_L   x9, mf_us
        add     x9, x9, x20, lsl #5
        ldr     w10, [x9, x25, lsl #2]          // slot s
        mov     x0, x23
        ldr     x2, [x19, #MF_K]
        mov     x3, x21
        mov     x4, x22
        cbnz    x26, 5f
        mov     x9, #MF_GS                      // gate/up: the slot's rows, its
        ADR_L   x1, mf_g                        // token's x
        madd    x1, x10, x9, x1
        lsr     x11, x10, #4                    // t (MOE_MAX_USED = 16)
        mov     x12, #MF_KMAX
        mul     x12, x11, x12
        ADR_L   x14, mf_xq
        add     x14, x14, x12
        ADR_L   x15, mf_xs
        add     x15, x15, x12, lsr #3
        ADR_L   x8, mf_xf
        add     x8, x8, x12, lsr #3
        b       6f
5:      mov     x9, #(MF_KMAX * 4)              // down: the slot's output and x
        ADR_L   x1, mf_o
        madd    x1, x10, x9, x1
        mov     x12, #MD_KMAX
        mul     x12, x10, x12
        ADR_L   x14, mf_dq
        add     x14, x14, x12
        ADR_L   x15, mf_ds
        add     x15, x15, x12, lsr #3
        ADR_L   x8, mf_df
        add     x8, x8, x12, lsr #3
6:      cbz     x27, 7f                         // two slots in turn: the two-x
        ADR_L   x9, mf_un                       // kernel on both, its second x
        ldr     w9, [x9, x20, lsl #2]           // and output by their deltas
        add     x11, x25, #1
        cmp     x11, x9
        b.hs    7f
        ADR_L   x9, mf_us
        add     x9, x9, x20, lsl #5
        ldr     w11, [x9, x11, lsl #2]          // the next slot
        sub     x12, x11, x10
        cbnz    x26, 8f
        mov     x9, #MF_GS
        mul     x5, x12, x9                     // gate/up: its rows from the
        lsr     x11, x11, #4                    // first's, its token's x
        lsr     x12, x10, #4
        sub     x11, x11, x12
        mov     x12, #MF_KMAX
        mul     x9, x11, x12                    // (int8)
        lsr     x18, x9, #3                     // its scales and sums
        blr     x27
        add     x25, x25, #2
        b       4b
8:      mov     x9, #(MF_KMAX * 4)              // down: its output and its x
        mul     x5, x12, x9
        mov     x9, #MD_KMAX
        mul     x9, x12, x9
        lsr     x18, x9, #3
        blr     x27
        add     x25, x25, #2
        b       4b
7:      blr     x24
        add     x25, x25, #1
        b       4b
9:      ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// The same items on four A76: the chunk's rows for up to four of the expert's
// slots at once, the weights read and taken apart once for them (matmulxn.s:
// each output the one-x kernel's bit for bit). Its table: 24 bytes a slot, the
// int8 x, its scales and sums (mf_zip), the output.
mf_down_xn:
        stp     x29, x30, [sp, #-192]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x28, [sp, #80]
        mov     x28, #2
        ADR_L   x19, mf_st
        ADR_L   x26, q5k_xn_kernels
        ADR_L   x12, mf_dq                      // by slot
        ADR_L   x13, mf_dz
        ADR_L   x14, mf_o
        mov     x15, #MD_KMAX
        mov     x16, #(MF_KMAX * 4)
        mov     x17, #0
        b       1f
mf_gu_xn:
        stp     x29, x30, [sp, #-192]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x28, [sp, #80]
        mov     x28, #2
        ADR_L   x19, mf_st
        ldr     x26, [x19, #MF_KTN]
        ADR_L   x12, mf_xq                      // by token (slot / 16), the
        ADR_L   x13, mf_xz                      // output by slot
        ADR_L   x14, mf_g
        mov     x15, #MF_KMAX
        mov     x16, #MF_GS
        mov     x17, #4
1:      ldr     x9, [x19, #MF_CPE]
        udiv    x20, x0, x9                     // u
        msub    x10, x20, x9, x0
        ldr     x11, [x19, #MF_CH]
        mul     x21, x10, x11                   // r0
        add     x22, x21, x11
        ldr     x9, [x19, #MF_ROWS]
        cmp     x22, x9
        csel    x22, x22, x9, lo                // r1
        ADR_L   x9, mf_ue
        ldr     w9, [x9, x20, lsl #2]           // e
        ldr     x10, [x19, #MF_EB]
        ldr     x23, [x19, #MF_W]
        madd    x23, x9, x10, x23               // its rows
        ADR_L   x9, mf_un
        ldr     w25, [x9, x20, lsl #2]          // its slots
        ADR_L   x24, mf_us
        add     x24, x24, x20, lsl #5
        add     x29, sp, #96                    // the table
        cmp     x25, #4
        mov     x18, #4
        csel    x18, x25, x18, lo               // slots now
        mov     x9, #0
2:      ldr     w10, [x24], #4                  // slot s
        madd    x11, x10, x16, x14              // its output
        lsr     x10, x10, x17
        mul     x10, x10, x15
        add     x0, x12, x10                    // its x
        lsr     x10, x10, x28
        add     x1, x13, x10
        mov     x2, #24
        madd    x2, x9, x2, x29
        stp     x0, x1, [x2]
        str     x11, [x2, #16]
        add     x9, x9, #1
        cmp     x9, x18
        b.lo    2b
        mov     x0, x23
        mov     x1, x29
        ldr     x2, [x19, #MF_K]
        mov     x3, x21
        mov     x4, x22
        sub     x25, x25, x18
        add     x9, x26, x18, lsl #3
        ldur    x9, [x9, #-8]
        cbnz    x25, 3f
        blr     x9
        ldr     x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #192
        ret
3:      stp     x12, x13, [sp, #-48]!           // a fifth token's slot
        stp     x14, x15, [sp, #16]
        stp     x16, x17, [sp, #32]
        blr     x9
        ldp     x14, x15, [sp, #16]
        ldp     x16, x17, [sp, #32]
        ldp     x12, x13, [sp], #48
        mov     x18, x25
        mov     x9, #0
        b       2b

// void mf_sq_item(uint64 i x0): slot (t = i / NU, j = i mod NU)'s SwiGLU (gate
// = silu(gate) * up in its rows of mf_g) and that x quantized for down into
// mf_dq, mf_ds, mf_df, as moe_sq_item
mf_sq_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, mf_st
        ldr     x10, [x9, #MF_NU]
        udiv    x11, x0, x10                    // t
        msub    x12, x11, x10, x0               // j
        add     x19, x12, x11, lsl #4           // the slot
        mov     x9, #MF_GS
        ADR_L   x20, mf_g
        madd    x20, x19, x9, x20
        ADR_L   x9, g_ctx
        ldr     x2, [x9, #CTX_EXP_DIM]
        mov     x0, x20
        add     x1, x20, x2, lsl #2
        bl      silu_mul
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_EXP_DIM]
        mov     x0, x20
        mov     x10, #MD_KMAX
        mul     x10, x19, x10
        ADR_L   x2, mf_dq
        add     x2, x2, x10
        ADR_L   x3, mf_ds
        add     x3, x3, x10, lsr #3
        ADR_L   x5, mf_df
        add     x5, x5, x10, lsr #3
        bl      quantize_core
        mov     x10, #MD_KMAX
        mul     x10, x19, x10
        ADR_L   x0, mf_ds
        add     x0, x0, x10, lsr #3
        ADR_L   x1, mf_df
        add     x1, x1, x10, lsr #3
        ADR_L   x2, mf_dz
        add     x2, x2, x10, lsr #2
        ADR_L   x9, g_ctx
        ldr     x3, [x9, #CTX_EXP_DIM]
        bl      mf_zip
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// mf_zip: x2[2 b] = x0[b], x2[2 b + 1] = x1[b] for the x3 / 32 blocks of an
// x (a multiple of 4): its scales and scaled sums as matmulxn.s takes them.
// Leaf, x0-x3, v0-v3.
mf_zip:
        ldr     q0, [x0], #16
        ldr     q1, [x1], #16
        zip1    v2.4s, v0.4s, v1.4s
        zip2    v3.4s, v0.4s, v1.4s
        stp     q2, q3, [x2], #32
        subs    x3, x3, #128
        b.ne    mf_zip
        ret

        .section .rodata
msg_not6: .ascii "[asm-llm] the file's flags of 6- or 5-bit dense rows (16 to 256 at offset"
        .asciz  " 236) are wrong: a row has a larger code\n"
        .balign 8
        .balign 8
q4k_x_kernels:                          // mf_gu_item, by kernel variant
        .quad   matmul_q4k_4x4_a55_x, matmul_q4k_4x4_pf1_x, matmul_q4k_4x4_pf2_x
        .quad   matmul_q4k_4x4_pf3_x, matmul_q4k_4x4_pf_x
q4k_xn_kernels:                         // mf_gu_xn and mf_down_xn, by slots
        .quad   matmul_q4k_4x4_x1, matmul_q4k_4x4_x2, matmul_q4k_4x4_x3, matmul_q4k_4x4_x4
iq4xs_xn_kernels:
        .quad   matmul_iq4xs_4x4_x1, matmul_iq4xs_4x4_x2, matmul_iq4xs_4x4_x3, matmul_iq4xs_4x4_x4
q5k_xn_kernels:
        .quad   matmul_q5k_4x4_x1, matmul_q5k_4x4_x2, matmul_q5k_4x4_x3, matmul_q5k_4x4_x4
q4k_x2_kernels:                         // the same for two slots (0: none)
        .quad   0, matmul_q4k_4x4_pf1_x2, matmul_q4k_4x4_pf2_x2
        .quad   matmul_q4k_4x4_pf3_x2, matmul_q4k_4x4_pf_x2
iq4xs_x2_kernels:
        .quad   0, matmul_iq4xs_4x4_pf1_x2, matmul_iq4xs_4x4_pf2_x2
        .quad   matmul_iq4xs_4x4_pf3_x2, matmul_iq4xs_4x4_pf_x2
q5k_x2_kernels:                         // mf_down_item's
        .quad   0, matmul_q5k_4x4_pf1_x2, matmul_q5k_4x4_pf2_x2
        .quad   matmul_q5k_4x4_pf3_x2, matmul_q5k_4x4_pf_x2
iq4xs_x_kernels:
        .quad   matmul_iq4xs_4x4_a55_x, matmul_iq4xs_4x4_pf1_x, matmul_iq4xs_4x4_pf2_x
        .quad   matmul_iq4xs_4x4_pf3_x, matmul_iq4xs_4x4_pf_x
        .text

// void moe_layer_batch(uint64 l x0, const float *router x1, uint64 n x2):
// layer l's experts for the n prompt rows of buf_mbxb (moe_prefill). Router
// items choose and weigh each token's experts as moe_ffn does; a counting
// sort lists each expert's (token, choice) pairs in token order; each expert
// runs over groups of up to MAX_BATCH of its tokens: their rows into the q8b
// slots (each token's row quantized once a layer into buf_mq8, moe_q8_item,
// and copied there, moe_slots), gate/up as a batch job (mm_item), SwiGLU and
// its quantization, down as a batch job into buf_bqkv, each token's row to
// buf_my[t][j]; the steps by rows are jobs of the pool too (moe_items). Then
// items add w_tj buf_my[t][j] to buf_mbx[t] for j = 0, 1, .. in turn, as
// moe_ffn adds them, so the sums are its own bit for bit.
// With --gpu (gx_on, gpux.s) gpux_select gives the GPU the experts with the
// most tokens before the loop (gx_sel[e] = 1 + its batch), whose rows of
// buf_my its thread writes while the loop runs the others; gpux_wait then
// says whether it did, else (no kernel yet, a failure) a second pass of the
// loop runs those experts here, so the sums keep the same order. The router's
// logits may come from the GPU too (q35_prefill posts a job per pass): when
// gpux_rwait says they are there for every token, moe_rsel_item makes the
// choices and weights from them, the same as moe_router_item's. A pass on the
// NPU makes them itself (moe_nsel_item): mr_npu says for how many tokens from
// the prompt's first one.
// In a prompt whose passes run on the NPU (nx_go) nx_select gives it the
// experts with the most tokens (npux.s), and nx_run runs both. With
// --gpu-direct the GPU takes some of the threads' groups (gxdirect.s).
// buf_mgrp: start [experts + 1], cursors [experts], the list (u32 t << 4 | j)
// At most MOE_SMALL tokens (the passes of --mtp-spec) run as decode's moe_ffn
// each, on their rows copied into buf_xb and buf_x: the same choices, weights
// and sums, with one job of gate/up and one of down over a token's experts
// instead of the jobs of every expert and group below.
        .if     MOE_MAX_USED != 16 || MOE_SMALL > 8
        .error  "moe_few: slots t * 16 + j and 8 u32 an entry"
        .endif
        .equ ML_ENTRY,  96
        .equ ML_G,      104
        .equ ML_GX,     112                     // experts the GPU took (gpux.s)
        .equ ML_PASS,   120                     // 0: the others, 1: the GPU's here
        .equ ML_WHOLE,  128                     // 1: groups on one thread (moe_own_item)
        .equ ML_SZ,     144
moe_layer_batch:
        stp     x29, x30, [sp, #-ML_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x20, x0                         // layer
        mov     x21, x2                         // n
        cmp     x21, #MOE_SMALL
        b.hi    10f
        mov     x23, x1                         // a few tokens: moe_few (an
        mov     x0, x20                         // expert read once for them),
        mov     x2, x21                         // else moe_ffn each
        bl      moe_few
        cbz     x0, .Lml_ret
        mov     x22, #0
11:     cmp     x22, x21
        b.hs    .Lml_ret
        ldr     x24, [x19, #CTX_DIM]
        mul     x24, x22, x24
        lsl     x24, x24, #2                    // the token's row
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_MBXB]
        add     x1, x1, x24
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        bl      mtp_copy
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_BUF_MBX]
        add     x1, x1, x24
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        bl      mtp_copy
        mov     x0, x20
        mov     x1, x23
        bl      moe_ffn
        ldr     x0, [x19, #CTX_BUF_MBX]
        add     x0, x0, x24
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        bl      mtp_copy
        add     x22, x22, #1
        b       11b
10:     ADR_L   x9, mr_router
        stp     x1, x21, [x9]
        R16     x10, x20, R16_ROUTER, x11       // or its BF16 rows (q4_rows_bf16)
        str     x10, [x9, #16]
        ADR_L   x9, mr_npu                      // chosen in the passes on the NPU?
        ldr     x10, [x9]
        str     xzr, [x9]
        lsr     x11, x10, #2
        str     x11, [x9, #8]
        cbz     x10, 100f
        subs    x1, x21, x10
        b.ls    101f
        ADR_L   x0, moe_rrest_item              // but for the last tokens
        add     x1, x21, #3
        lsr     x1, x1, #2
        sub     x1, x1, x11
        bl      tp_for
        b       101f
100:    mov     x0, x20                         // the GPU's logits of the layer
        mov     x1, x21                         // (gpux.s), else the CPU's
        bl      gpux_rwait
        ADR_L   x9, moe_router_item
        ADR_L   x10, moe_rsel_item
        cmp     x0, #0
        csel    x0, x9, x10, eq                 // each token's choices and weights,
        add     x1, x21, #3                     // four tokens an item
        lsr     x1, x1, #2
        bl      tp_for
        bl      gpux_rcheck                     // --gpu-check: the GPU's logits
101:    mov     x0, x20
        bl      mo_open
        str     x0, [sp, #ML_WHOLE]
        ADR_L   x9, nx_go                       // (for nx_select below; the GPU
        ldr     x9, [x9]                        // reads the f32 rows)
        ADR_L   x10, gx_on
        ldr     x10, [x10]
        cmp     x10, #0
        csel    x9, x9, xzr, eq
        ADR_L   x10, nx_hf
        str     x9, [x10]
        mov     x0, x20                         // no more groups ahead of it
        bl      me_end                          // (early.s); each token's row
        ADR_L   x9, me_q0                       // quantized once, those that it
        str     x0, [x9]                        // did not do
        sub     x1, x21, x0
        ADR_L   x0, me_rest_item
        bl      tp_for
        ldr     x22, [x19, #CTX_BUF_MGRP]       // start
        ldr     x23, [x19, #CTX_N_EXP]
        add     x24, x22, x23, lsl #2
        add     x24, x24, #4                    // counts, then cursors
        add     x25, x24, x23, lsl #2
        add     x25, x25, #15
        and     x25, x25, #~15                  // list
        ldr     x26, [x19, #CTX_BUF_MSEL]       // choices [t][16]
        ldr     x27, [x19, #CTX_N_USED]
        mov     x0, #0
1:      str     wzr, [x24, x0, lsl #2]
        add     x0, x0, #1
        cmp     x0, x23
        b.lo    1b
        mov     x0, #0                          // t
2:      cmp     x0, x21
        b.hs    4f
        mov     x1, #0                          // j
3:      add     x2, x1, x0, lsl #4
        ldr     w3, [x26, x2, lsl #2]
        tbnz    w3, #31, 31f                    // (its output is there: early.s)
        ldr     w4, [x24, x3, lsl #2]
        add     w4, w4, #1
        str     w4, [x24, x3, lsl #2]
31:     add     x1, x1, #1
        cmp     x1, x27
        b.lo    3b
        add     x0, x0, #1
        b       2b
4:      mov     w5, #0                          // start[e]: the counts before e
        mov     x0, #0
5:      str     w5, [x22, x0, lsl #2]
        ldr     w4, [x24, x0, lsl #2]
        str     w5, [x24, x0, lsl #2]           // cursor
        add     w5, w5, w4
        add     x0, x0, #1
        cmp     x0, x23
        b.lo    5b
        str     w5, [x22, x23, lsl #2]
        mov     x0, #0                          // the list, tokens in order
6:      cmp     x0, x21
        b.hs    8f
        mov     x1, #0
7:      add     x2, x1, x0, lsl #4              // t << 4 | j
        ldr     w3, [x26, x2, lsl #2]
        tbnz    w3, #31, 71f
        ldr     w4, [x24, x3, lsl #2]
        str     w2, [x25, x4, lsl #2]
        add     w4, w4, #1
        str     w4, [x24, x3, lsl #2]
71:     add     x1, x1, #1
        cmp     x1, x27
        b.lo    7b
        add     x0, x0, #1
        b       6b
8:      MPROF   0
        ldr     x9, [x19, #CTX_MOE_TAB]         // the layer's entry; the types of
        add     x9, x9, x20, lsl #5             // its matrices for fb_mm (as
        str     x9, [sp, #ML_ENTRY]             // projections 4 and 6)
        ldr     w10, [x9, #MOE_TAB_TGU]
        ldr     w11, [x9, #MOE_TAB_TDOWN]
        ADR_L   x12, g_wt
        str     w10, [x12, #16]
        str     w11, [x12, #24]
        str     xzr, [sp, #ML_GX]
        str     xzr, [sp, #ML_PASS]
        ADR_L   x9, gx_on                       // --gpu: its experts of the layer
        ldr     x9, [x9]
        cbz     x9, 12f
        mov     x0, x20
        mov     x1, x21
        bl      gpux_select
        str     x0, [sp, #ML_GX]
12:     ADR_L   x9, nx_go                       // a prompt on the NPU: the experts
        ldr     x10, [x9]                       // with the most tokens there
        str     xzr, [x9]
        ldr     x9, [sp, #ML_WHOLE]
        cbz     x9, 14f
        cbz     x10, .Lml_own
        ldr     x9, [sp, #ML_GX]                // (unless the GPU has some)
        cbnz    x9, .Lml_own
        mov     x0, x22
        mov     x1, x25
        mov     x2, x20
        bl      nx_select
        cbz     x0, .Lml_own
        ADR_L   x9, nx_hf                       // its inputs in fp16, if they are
        ldr     x9, [x9]                        // not yet
        cbnz    x9, 13f
        ADR_L   x0, nx_half_item
        mov     x1, x21
        bl      tp_for
13:
        mov     x0, x22                         // the others' groups
        mov     x1, x25
        ADR_L   x2, nx_sel
        mov     x3, #0
        bl      mo_order
        str     x0, [sp, #ML_G]
        mov     x1, x20                         // --gpu-direct: the Mali too
        mov     x2, x21                         // (gxdirect.s)
        bl      gd_plan
        ldr     x0, [sp, #ML_G]
        mov     x1, x21
        bl      nx_run
        str     x0, [sp, #ML_G]
        bl      gd_finish
        ldr     x0, [sp, #ML_G]
        MPROF   2
        cbz     x0, .Lml_acc
        mov     x0, x22                         // it failed: its experts here
        mov     x1, x25
        ADR_L   x2, nx_sel
        mov     x3, #1
        bl      mo_order
        mov     x1, x0
        ADR_L   x0, moe_own_item
        mov     x2, #MO_SIDE
        bl      tp_for_side
        b       .Lml_acc
.Lml_own:
        mov     x0, x22                         // groups of an expert's pairs, each
        mov     x1, x25                         // on one thread; with the GPU of the
        ADR_L   x2, gx_sel                      // experts of this pass only
        ldr     x9, [sp, #ML_GX]
        cmp     x9, #0
        csel    x2, x2, xzr, ne
        ldr     x3, [sp, #ML_PASS]
        bl      mo_order
        str     x0, [sp, #ML_G]
        mov     x1, x20                         // --gpu-direct: the Mali too
        mov     x2, x21
        bl      gd_plan
        cbz     x0, 15f
        mov     x0, x21
        bl      gd_groups
        MPROF   2
        b       .Lml_end
15:     ldr     x1, [sp, #ML_G]
        ADR_L   x0, moe_own_item
        mov     x2, #MO_SIDE                    // many tokens: the side threads help
        mov     x9, #-1                         // (threads.s); few: most groups are
        cmp     x21, #MO_SIDE_B                 // read as fast as the memory gives
        csel    x2, x2, x9, hs                  // them, and the A76 are faster alone
        bl      tp_for_side
        MPROF   2
        b       .Lml_end
14:     mov     x26, #0                         // expert e
.Lml_exp:
        cmp     x26, x23
        b.hs    .Lml_end
        ldr     x9, [sp, #ML_GX]                // with the GPU: the experts of this
        cbz     x9, 13f                         // pass only (gx_sel[e] = 0 the first,
        ADR_L   x10, gx_sel                     // else the second)
        ldrb    w10, [x10, x26]
        cmp     w10, #0
        cset    x10, ne
        ldr     x11, [sp, #ML_PASS]
        cmp     x10, x11
        b.ne    .Lml_next
13:     ldr     w27, [x22, x26, lsl #2]         // its first pair
        add     x9, x26, #1
        ldr     w28, [x22, x9, lsl #2]          // its end
.Lml_group:
        cmp     x27, x28
        b.hs    .Lml_next
        sub     x9, x28, x27
        mov     x10, #MAX_BATCH
        cmp     x9, x10
        csel    x9, x9, x10, ls
        str     x9, [sp, #ML_G]
        ADR_L   x10, g_mm_b
        str     x9, [x10]
        add     x10, x25, x27, lsl #2           // the group's pairs for the items
        ADR_L   x11, mlb
        stp     x10, x9, [x11]
        bl      moe_slots                       // their rows into the q8b slots
        MPROF   1
        ldr     x9, [sp, #ML_ENTRY]             // gate/up: 2 expert_dim rows of dim
        ldr     x0, [x19, #CTX_DIM]
        ldr     w1, [x9, #MOE_TAB_TGU]
        bl      moe_rowbytes
        ldr     x1, [x19, #CTX_EXP_DIM]
        lsl     x1, x1, #1
        mul     x0, x0, x1
        mul     x0, x0, x26
        ldr     x9, [sp, #ML_ENTRY]
        ldr     x1, [x9, #MOE_TAB_GU]
        add     x0, x0, x1
        ldr     x1, [x19, #CTX_MMAP_BASE]
        add     x0, x0, x1
        ldr     x1, [x19, #CTX_BUF_BGU]
        ldr     x2, [x19, #CTX_EXP_DIM]
        lsl     x2, x2, #1
        ldr     x3, [x19, #CTX_DIM]
        mov     x4, #4
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        MPROF   2
        ADR_L   x0, moe_silu_item               // SwiGLU and its quantization
        ldr     x1, [sp, #ML_G]
        bl      moe_items
        MPROF   3
        ldr     x9, [sp, #ML_ENTRY]             // down: dim rows of expert_dim
        ldr     x0, [x19, #CTX_EXP_DIM]
        ldr     w1, [x9, #MOE_TAB_TDOWN]
        bl      moe_rowbytes
        ldr     x1, [x19, #CTX_DIM]
        mul     x0, x0, x1
        mul     x0, x0, x26
        ldr     x9, [sp, #ML_ENTRY]
        ldr     x1, [x9, #MOE_TAB_DOWN]
        add     x0, x0, x1
        ldr     x1, [x19, #CTX_MMAP_BASE]
        add     x0, x0, x1
        ldr     x1, [x19, #CTX_BUF_BQKV]
        ldr     x2, [x19, #CTX_DIM]
        ldr     x3, [x19, #CTX_EXP_DIM]
        mov     x4, #6
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        MPROF   4
        ADR_L   x0, moe_copy_item               // each token's row to buf_my[t][j]
        ldr     x1, [sp, #ML_G]
        bl      moe_items
        MPROF   5
        ldr     x9, [sp, #ML_G]
        add     x27, x27, x9
        b       .Lml_group
.Lml_next:
        add     x26, x26, #1
        b       .Lml_exp
.Lml_end:
        ldr     x9, [sp, #ML_GX]                // the GPU's experts: their rows of
        cbz     x9, .Lml_acc                    // buf_my written, or a second pass
        ldr     x9, [sp, #ML_PASS]              // runs them here
        cbnz    x9, .Lml_chk
        bl      gpux_wait
        cbnz    x0, .Lml_acc
        mov     x9, #1
        str     x9, [sp, #ML_PASS]
        ldr     x9, [sp, #ML_WHOLE]
        cbnz    x9, .Lml_own
        mov     x26, #0
        b       .Lml_exp
.Lml_chk:
        bl      gpux_check                      // --gpu-check: the GPU's outputs
.Lml_acc:
        bl      me_wait                         // (groups that began before)
        ADR_L   x0, moe_acc_item
        mov     x1, x21
        bl      tp_for
        bl      gd_fresh
        MPROF   6
.Lml_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #ML_SZ
        ret

// The experts of a prompt on four A76 or more: an expert's (token, choice)
// pairs, up to MO_B of them at a time, are one item of the pool: gate/up,
// SwiGLU and down of all of them on one thread, in an area of its own. The
// threads meet once a layer, not at every step of every expert, and what a
// step wrote is still in the core's caches for the next. Five pairs and more
// run by matmulgn.s's kernels (matmul_*_4x4b_c), fewer by matmulxn.s's, which
// read an expert from memory once for up to four x. Every value is moe_ffn's
// bit for bit.
//
// With few pairs an expert is read as fast as the memory gives it, with many
// the kernels work on it for longer than that. So one thread at a time
// (MO_FEWT) takes the groups of at most MO_FEW pairs, from the list's end, and
// the others those with the most, from its start: together they use both.
        .equ MO_B,      32                      // pairs of a group at most
        .equ MO_FEW,    3
        .equ MO_FEWT,   1
        .equ MO_SIDE,   16                      // groups left for a side thread to take
        .equ MO_SIDE_B, 128                     // one; the least tokens of such a pass
        .equ MO_DR,     256                     // down's rows at a time
        .equ MO_DS,     (MO_DR * 4 + 64)        // from pair to pair: not all in the
        .equ MO_GPAD,   320                     // same sets of L1 (gate/up's rows)
        .if     MO_B != MAX_BATCH || (MO_DR & 15) != 0
        .error  "moe_own_item: the slots, down's rows"
        .endif
        .equ MO_LIST,   0                       // mo_st: the layer's pairs (buf_mgrp)
        .equ MO_GRP,    8                       //   the groups: u32 first pair, u16
                                                //   pairs, u16 expert; the most first
        .equ MO_GUW,    16                      //   the repacked gate/up rows
        .equ MO_GUB,    24                      //   bytes of an expert's
        .equ MO_DNW,    32                      //   down's
        .equ MO_DNB,    40
        .equ MO_GUC,    48                      //   the kernels of 5 pairs and more:
        .equ MO_DNC,    56                      //   gate/up's, down's
        .equ MO_GUX,    64                      //   of up to 4: their tables
        .equ MO_DNX,    72
        .equ MO_SZ,     80
        .equ MOA_XQ,    0                       // an area: the slots of x (int8)
        .equ MOA_XS,    (MO_B * XQ_STRIDE)      // their scales, sums
        .equ MOA_GU,    (MOA_XS + 2 * MO_B * XS_STRIDE)         // gate/up's rows
        .equ MOA_DN,    (MOA_GU + MO_B * (8 * MD_KMAX + MO_GPAD)) // down's; with up
        .equ MOA_SZ,    ((MOA_DN + MO_B * MO_DS + 4095) & ~4095)  // to 4 pairs tables

// uint64 mo_open(uint64 l x0) -> x0 = 1 when layer l's experts run by
// moe_own_item (mo_st filled in but for the lists), else 0: other kinds of
// weights, fewer threads or other cores. Leaf but for moe_rowbytes.
mo_open:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x19, g_ctx
        ADR_L   x9, g_mm_delta
        ldr     x9, [x9]
        cbz     x9, 8f
        ADR_L   x9, tp_mixed
        ldr     x9, [x9]
        cbnz    x9, 8f
        ADR_L   x9, tp_main_variant
        ldr     x9, [x9]
        cmp     x9, #4
        b.ne    8f
        ADR_L   x9, tp_n_sum                    // (and the side threads; that of
        ldr     x9, [x9]                        // the GPU: gd_sides)
        cmp     x9, #MO_AREAS
        b.hi    8f
        ldr     x20, [x19, #CTX_MOE_TAB]
        add     x20, x20, x0, lsl #5            // the layer's entry
        ldr     w10, [x20, #MOE_TAB_TGU]
        sub     w10, w10, #2                    // Q4_K, IQ4_XS or Q5_K
        cmp     w10, #2
        b.hi    8f
        ldr     w11, [x20, #MOE_TAB_TDOWN]
        sub     w11, w11, #2
        cmp     w11, #2
        b.hi    8f
        ldr     x9, [x19, #CTX_EXP_DIM]
        cmp     x9, #MD_KMAX
        b.hi    8f
        ldr     x9, [x19, #CTX_DIM]
        cmp     x9, #MF_KMAX
        b.hi    8f
        ADR_L   x21, mo_st
        ADR_L   x9, mo_kern
        add     x12, x9, #24
        ldr     x13, [x9, x10, lsl #3]
        ldr     x14, [x9, x11, lsl #3]
        stp     x13, x14, [x21, #MO_GUC]
        ldr     x13, [x12, x10, lsl #3]
        ldr     x14, [x12, x11, lsl #3]
        stp     x13, x14, [x21, #MO_GUX]
        ldr     x0, [x19, #CTX_DIM]
        ldr     w1, [x20, #MOE_TAB_TGU]
        bl      moe_rowbytes
        ldr     x9, [x19, #CTX_EXP_DIM]
        lsl     x9, x9, #1
        mul     x0, x0, x9
        str     x0, [x21, #MO_GUB]
        ldr     x0, [x19, #CTX_EXP_DIM]
        ldr     w1, [x20, #MOE_TAB_TDOWN]
        bl      moe_rowbytes
        ldr     x9, [x19, #CTX_DIM]
        mul     x0, x0, x9
        str     x0, [x21, #MO_DNB]
        ldr     x9, [x19, #CTX_MMAP_BASE]       // the repacked copies
        ADR_L   x10, g_mm_delta
        ldr     x10, [x10]
        add     x9, x9, x10
        ldr     x10, [x20, #MOE_TAB_GU]
        add     x10, x10, x9
        str     x10, [x21, #MO_GUW]
        ldr     x10, [x20, #MOE_TAB_DOWN]
        add     x10, x10, x9
        str     x10, [x21, #MO_DNW]
        mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 mo_order(const uint32 *start x0, uint32 *list x1, const uint8 *sel x2,
// uint64 want x3) -> x0 = the groups of the experts with pairs, by falling
// size, behind the list: an expert's pairs in ceil(pairs / MO_B) groups of
// about the same size. sel != 0: only the experts whose byte there is != 0
// (want 1) or 0 (want 0). Leaf.
mo_order:
        ADR_L   x9, g_ctx
        ldr     x4, [x9, #CTX_N_EXP]
        ldr     w5, [x0, x4, lsl #2]            // the layer's pairs
        add     x5, x1, x5, lsl #2
        add     x5, x5, #15
        and     x5, x5, #~15                    // the groups' list
        ADR_L   x9, mo_st
        stp     x1, x5, [x9]                    // MO_LIST, MO_GRP
        ADR_L   x6, mo_lv                       // groups of each size
        mov     x9, #0
1:      str     wzr, [x6, x9, lsl #2]
        add     x9, x9, #1
        cmp     x9, #(MO_B + 1)
        b.ls    1b
        mov     x7, #0                          // first the counts, then the places
2:      mov     x9, #0                          // e
3:      ldr     w10, [x0, x9, lsl #2]           // its first pair
        add     x11, x9, #1
        ldr     w11, [x0, x11, lsl #2]
        subs    w11, w11, w10                   // its pairs
        b.eq    6f
        cbz     x2, 4f
        ldrb    w12, [x2, x9]
        cmp     w12, #0
        cset    x12, ne
        cmp     x12, x3
        b.ne    6f
4:      add     w12, w11, #(MO_B - 1)
        lsr     w12, w12, #5                    // groups
        .if     MO_B != 32
        .error  "mo_order: groups of 32 pairs"
        .endif
        udiv    w13, w11, w12                   // pairs of each,
        msub    w14, w13, w12, w11              // the first w14 of them one more
5:      cmp     w14, #0
        cinc    w15, w13, ne                    // this one's
        csetm   w16, ne
        add     w14, w14, w16
        ldr     w16, [x6, x15, lsl #2]
        add     w17, w16, #1
        str     w17, [x6, x15, lsl #2]
        cbz     x7, 51f
        orr     x17, x10, x15, lsl #32
        orr     x17, x17, x9, lsl #48
        str     x17, [x5, x16, lsl #3]
51:     add     w10, w10, w15
        subs    w12, w12, #1
        b.ne    5b
6:      add     x9, x9, #1
        cmp     x9, x4
        b.lo    3b
        cbnz    x7, 8f
        mov     w12, #0                         // the first place of each size, the
        mov     x9, #MO_B                       // largest first
7:      ldr     w13, [x6, x9, lsl #2]
        str     w12, [x6, x9, lsl #2]
        add     w12, w12, w13
        subs    x9, x9, #1
        b.ne    7b
        mov     x7, #1
        mov     w8, w12
        b       2b
8:      mov     w0, w8
        ADR_L   x9, mo_ends                     // none taken yet
        lsl     x10, x0, #16
        str     x10, [x9]
        ret

// void moe_own_item(uint64 i x0, uint64 variant x1): one of mo_order's groups.
// i only counts the calls: the group is the first or the last of those left
// (mo_ends: u16 the first, u16 the end, u16 the threads with one of the few).
// A side thread, on an A55 (variant 0), takes the last. With --gpu-direct some
// are the GPU's (gd_ends, gxdirect.s): when no other is left, the last of them,
// if there is one
        .equ MOS_OWN,   96                      // the kernels' own[4]
        .equ MOS_AREA,  128                     // the area's bit
        .equ MOS_FEW,   136                     // 1: one of the few
        .equ MOS_DN,    144                     // the expert's down rows
        .equ MOS_MQ8,   160                     // buf_mq8, buf_my as the pairs count
        .equ MOS_MY,    168                     // their tokens
        .equ MOS_SZ,    176
moe_own_item:
        stp     x29, x30, [sp, #-MOS_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        ADR_L   x19, g_ctx
        ADR_L   x20, mo_st
        ldr     x14, [x20, #MO_GRP]
        ADR_L   x13, mo_ends
        ldr     x9, [x13]
1:      and     x10, x9, #0xFFFF                // the first group left
        ubfx    x11, x9, #16, #16               // their end
        cmp     x10, x11
        b.hs    31f
        cbz     x1, 21f
        ubfx    x12, x9, #32, #16
        cmp     x12, #MO_FEWT
        b.hs    2f
        sub     x11, x11, #1                    // the last of them, with few pairs
        ldr     x22, [x14, x11, lsl #3]
        ubfx    x15, x22, #32, #16
        cmp     x15, #MO_FEW
        b.hi    2f
        mov     x15, #1
        sub     x10, x9, #0x10000
        add     x10, x10, x15, lsl #32
        b       3f
21:     sub     x11, x11, #1
        ldr     x22, [x14, x11, lsl #3]
        mov     x15, #0
        sub     x10, x9, #0x10000
        b       3f
31:     ADR_L   x13, gd_ends                    // none: the GPU's
        ldr     x9, [x13]
32:     and     x10, x9, #0xFFFF
        ubfx    x11, x9, #16, #16
        cmp     x10, x11
        b.hs    .Lmo_ret
        sub     x11, x11, #1
        ldr     x22, [x14, x11, lsl #3]
        mov     x15, #0
        sub     x10, x9, #0x10000
        mov     x11, x9
        casal   x11, x10, [x13]
        cmp     x11, x9
        mov     x9, x11
        b.ne    32b
        b       33f
2:      ldr     x22, [x14, x10, lsl #3]
        mov     x15, #0
        add     x10, x9, #1
3:      mov     x11, x9
        casal   x11, x10, [x13]
        cmp     x11, x9
        mov     x9, x11
        b.ne    1b
33:     str     x15, [x29, #MOS_FEW]
        ldr     x24, [x20, #MO_LIST]
        add     x24, x24, w22, uxtw #2          // its pairs
        ldr     x9, [x19, #CTX_BUF_MQ8]
        ldr     x10, [x19, #CTX_BUF_MY]
        stp     x9, x10, [x29, #MOS_MQ8]
.Lmo_group:
        ADR_L   x10, mo_used                    // an area: there are as many as
4:      ldr     x9, [x10]                       // threads
        mvn     x11, x9                         // the first free one
        rbit    x11, x11
        clz     x11, x11
        mov     x12, #1
        lsl     x12, x12, x11
        ldseta  x12, x13, [x10]
        tst     x13, x12
        b.ne    4b
        str     x12, [x29, #MOS_AREA]
        ADR_L   x21, mo_area
        ldr     x9, =MOA_SZ
        madd    x21, x11, x9, x21
        lsr     x23, x22, #48                   // e
        ubfx    x22, x22, #32, #16              // how many
        ldp     x10, x11, [x20, #MO_DNW]
        madd    x10, x23, x11, x10
        str     x10, [x29, #MOS_DN]
        ldp     x10, x11, [x20, #MO_GUW]
        madd    x23, x23, x11, x10              // its gate/up rows
        ldr     x9, [x19, #CTX_EXP_DIM]
        lsl     x25, x9, #3
        add     x25, x25, #MO_GPAD              // from one's gate/up rows to the next's
        cmp     x22, #4
        b.ls    .Lmo_few
        // five pairs or more: their rows into the slots
        ldr     x0, [x19, #CTX_DIM]
        ldr     x10, [x29, #MOS_MQ8]
        add     x11, x0, x0, lsr #2             // bytes of a quantized row
        add     x12, x21, #MOA_XQ
        ldr     x13, =MOA_XS
        add     x13, x21, x13
        str     x22, [x29, #MOS_OWN]
        stp     x12, x13, [x29, #(MOS_OWN + 16)]
        mov     x9, #0
5:      ldr     w14, [x24, x9, lsl #2]
        lsr     x14, x14, #4                    // t
        madd    x14, x14, x11, x10              // its int8, scales, sums
        mov     x15, x12
        mov     x16, x0
6:      ldp     q0, q1, [x14], #32
        stp     q0, q1, [x15], #32
        subs    x16, x16, #32
        b.ne    6b
        mov     x15, x13
        lsr     x16, x0, #3
        add     x17, x14, x16
        ldr     x1, =Q8B_XF_OFF
        add     x1, x13, x1
7:      ldp     q0, q1, [x14], #32              // (K a multiple of 256)
        stp     q0, q1, [x15], #32
        ldp     q2, q3, [x17], #32
        stp     q2, q3, [x1], #32
        subs    x16, x16, #32
        b.ne    7b
        ldr     x15, =XQ_STRIDE
        add     x12, x12, x15
        ldr     x15, =XS_STRIDE
        add     x13, x13, x15
        add     x9, x9, #1
        cmp     x9, x22
        b.lo    5b
        ldr     x26, =MOA_GU                    // gate/up: 2 expert_dim rows
        add     x26, x21, x26
        str     x25, [x29, #(MOS_OWN + 8)]
        mov     x0, x23
        mov     x1, x26
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #0
        ldr     x4, [x19, #CTX_EXP_DIM]
        lsl     x4, x4, #1
        add     x5, x29, #MOS_OWN
        ldr     x9, [x20, #MO_GUC]
        blr     x9
        mov     x27, #0                         // SwiGLU, and its rows into the slots
        ldp     x23, x28, [x29, #(MOS_OWN + 16)]
8:      mov     x0, x26
        ldr     x2, [x19, #CTX_EXP_DIM]
        add     x1, x0, x2, lsl #2
        bl      silu_mul
        mov     x0, x26
        ldr     x1, [x19, #CTX_EXP_DIM]
        mov     x2, x23
        mov     x3, x28
        ldr     x5, =Q8B_XF_OFF
        add     x5, x28, x5
        bl      quantize_core
        add     x26, x26, x25
        ldr     x9, =XQ_STRIDE
        add     x23, x23, x9
        ldr     x9, =XS_STRIDE
        add     x28, x28, x9
        add     x27, x27, #1
        cmp     x27, x22
        b.lo    8b
        mov     x9, #MO_DS                      // down, MO_DR of its rows at a time
        str     x9, [x29, #(MOS_OWN + 8)]
        ldr     x26, =MOA_DN
        add     x26, x21, x26
        mov     x27, #0                         // the first of them
9:      ldr     x0, [x29, #MOS_DN]
        sub     x1, x26, x27, lsl #2
        ldr     x2, [x19, #CTX_EXP_DIM]
        mov     x3, x27
        add     x4, x27, #MO_DR
        ldr     x9, [x19, #CTX_DIM]
        cmp     x4, x9
        csel    x4, x4, x9, lo
        sub     x28, x4, x3
        add     x5, x29, #MOS_OWN
        ldr     x9, [x20, #MO_DNC]
        blr     x9
        ldr     x9, [x29, #MOS_MY]              // to buf_my[t][j]
        ldr     x10, [x19, #CTX_N_USED]
        ldr     x11, [x19, #CTX_DIM]
        mov     x12, #0
        mov     x13, x26
10:     ldr     w14, [x24, x12, lsl #2]
        lsr     x15, x14, #4                    // t
        and     x14, x14, #15                   // j
        madd    x14, x15, x10, x14
        madd    x14, x14, x11, x27
        add     x0, x9, x14, lsl #2
        mov     x1, x13
        lsl     x2, x28, #2
        bl      moe_copy
        add     x13, x13, #MO_DS
        add     x12, x12, #1
        cmp     x12, x22
        b.lo    10b
        add     x27, x27, x28
        ldr     x9, [x19, #CTX_DIM]
        cmp     x27, x9
        b.lo    9b
        b       .Lmo_done
        // up to 4: the kernels take tables of x, scales and sums in turn
.Lmo_few:
        ldr     x28, =MOA_DN
        add     x28, x21, x28                   // gate/up's table, 96 on down's
        mov     x26, #0
11:     ldr     w12, [x24, x26, lsl #2]
        lsr     x13, x12, #4                    // t
        and     x12, x12, #15                   // j
        ldr     x3, [x19, #CTX_DIM]
        ldr     x10, [x29, #MOS_MQ8]
        add     x11, x3, x3, lsr #2
        madd    x14, x13, x11, x10              // the token's int8
        add     x0, x14, x3
        add     x1, x0, x3, lsr #3
        ldr     x15, =MOA_XS
        add     x15, x21, x15
        mov     x9, #(MF_KMAX / 4)
        madd    x15, x26, x9, x15               // both
        ldr     x16, =MOA_GU
        add     x16, x21, x16
        madd    x16, x26, x25, x16              // its gate/up rows
        mov     x9, #24
        madd    x9, x26, x9, x28
        stp     x14, x15, [x9]
        str     x16, [x9, #16]
        ldr     x17, =XQ_STRIDE
        madd    x17, x26, x17, x21              // its x for down
        stp     x17, x15, [x9, #96]
        ldr     x16, [x19, #CTX_N_USED]
        madd    x12, x13, x16, x12
        mul     x12, x12, x3
        ldr     x16, [x29, #MOS_MY]
        add     x12, x16, x12, lsl #2           // buf_my[t][j]
        str     x12, [x9, #112]
        mov     x2, x15
        bl      mf_zip
        add     x26, x26, #1
        cmp     x26, x22
        b.lo    11b
        ldr     x9, [x20, #MO_GUX]              // the kernel of so many x
        add     x9, x9, x22, lsl #3
        ldur    x9, [x9, #-8]
        mov     x0, x23
        mov     x1, x28
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #0
        ldr     x4, [x19, #CTX_EXP_DIM]
        lsl     x4, x4, #1
        blr     x9
        mov     x26, #0                         // SwiGLU and its x for down
12:     mov     x9, #24
        madd    x27, x26, x9, x28
        ldr     x0, [x27, #16]
        ldr     x2, [x19, #CTX_EXP_DIM]
        add     x1, x0, x2, lsl #2
        bl      silu_mul
        ldr     x0, [x27, #16]
        ldr     x1, [x19, #CTX_EXP_DIM]
        ldr     x2, [x27, #96]
        add     x3, x28, #192                   // a row's scales and sums
        add     x5, x3, x1, lsr #3
        bl      quantize_core
        ldr     x3, [x19, #CTX_EXP_DIM]
        add     x0, x28, #192
        add     x1, x0, x3, lsr #3
        ldr     x2, [x27, #104]
        bl      mf_zip
        add     x26, x26, #1
        cmp     x26, x22
        b.lo    12b
        ldr     x9, [x20, #MO_DNX]              // down: dim rows, to buf_my
        add     x9, x9, x22, lsl #3
        ldur    x9, [x9, #-8]
        ldr     x0, [x29, #MOS_DN]
        add     x1, x28, #96
        ldr     x2, [x19, #CTX_EXP_DIM]
        mov     x3, #0
        ldr     x4, [x19, #CTX_DIM]
        blr     x9
.Lmo_done:
        ldr     x12, [x29, #MOS_AREA]
        ADR_L   x10, mo_used
        stclrl  x12, [x10]
        ldr     x12, [x29, #MOS_FEW]
        cbz     x12, 13f
        mov     x12, #-1
        lsl     x12, x12, #32
        ADR_L   x10, mo_ends
        staddl  x12, [x10]
.Lmo_ret:
13:     ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #MOS_SZ
        ret

// void moe_group(uint64 group x0, const uint32 *pairs x1, uint8 *mq8 x2,
// float *my x3): moe_own_item for a group that the caller has (early.s): its
// pairs' number and expert as in MO_GRP; mq8, my: the rows of token 0 of the
// pairs in buf_mq8 and buf_my. After mo_open of the layer
moe_group:
        stp     x29, x30, [sp, #-MOS_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        ADR_L   x19, g_ctx
        ADR_L   x20, mo_st
        mov     x22, x0
        mov     x24, x1
        stp     x2, x3, [x29, #MOS_MQ8]
        str     xzr, [x29, #MOS_FEW]
        b       .Lmo_group

        .section .rodata
        .balign 8
mo_kern:                                        // by type - 2
        .quad   matmul_q4k_4x4b_c, matmul_iq4xs_4x4b_c, matmul_q5k_4x4b_c
        .quad   q4k_xn_kernels, iq4xs_xn_kernels, q5k_xn_kernels
        .text
        .ltorg


// void moe_items(void (*fn)(uint64 i) x0, uint64 n x1): fn(i) for i < n of
// moe_layer_batch's group, as a job of the pool from MOE_POOL_MIN items, else
// on this thread (a job of the pool costs more than a few rows)
        .equ MOE_POOL_MIN, 4
moe_items:
        cmp     x1, #MOE_POOL_MIN
        b.hs    tp_for
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, #0
1:      cmp     x21, x20
        b.hs    2f
        mov     x0, x21
        mov     x1, #1
        mov     x2, #1
        blr     x19
        add     x21, x21, #1
        b       1b
2:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void moe_q8_item(uint64 t x0): token t's row of buf_mbxb quantized into
// its row of buf_mq8 (int8, scales, Q4_K sums: the bytes quantize_x_slot
// writes), once a layer for all its experts (moe_slots); for experts on the
// NPU (nx_hf, npux.s) then the row itself in fp16, in its first half
moe_q8_item:
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_DIM]
        ldr     x10, [x9, #CTX_BUF_MBXB]
        mul     x11, x0, x1
        add     x10, x10, x11, lsl #2           // the row
        add     x12, x1, x1, lsr #2             // bytes of a quantized row
        ldr     x13, [x9, #CTX_BUF_MQ8]
        madd    x2, x0, x12, x13                // its int8
        add     x3, x2, x1                      // its scales
        add     x5, x3, x1, lsr #3              // its sums
        mov     x0, x10
        ADR_L   x9, nx_hf
        ldr     x9, [x9]
        ADR_L   x10, gd_mq8                     // (--gpu-direct: the GPU reads
        ldr     x10, [x10]                      // them)
        orr     x11, x9, x10
        cbz     x11, quantize_core
        stp     x29, x30, [sp, #-48]!
        stp     x0, x1, [sp, #16]
        stp     x9, x10, [sp, #32]
        str     x2, [sp, #-16]!
        bl      quantize_core
        ldr     x0, [sp], #16
        ldr     x10, [sp, #40]
        cbz     x10, 1f
        ldr     x1, [sp, #24]
        add     x1, x1, x1, lsr #2
        bl      gpu_cache_clean
1:      ldp     x0, x1, [sp, #16]
        ldr     x9, [sp, #32]
        ldp     x29, x30, [sp], #48
        cbnz    x9, nx_half
        ret

// void moe_slots(void): the q8b slots of moe_layer_batch's group (mlb: its
// pairs, their count) from buf_mq8: slot i the quantized row of pair i's
// token, as quantize_x_slot would write it. Leaf.
moe_slots:
        ADR_L   x9, mlb
        ldp     x10, x11, [x9]                  // the pairs, their count
        ADR_L   x9, g_ctx
        ldr     x12, [x9, #CTX_DIM]
        ldr     x13, [x9, #CTX_BUF_MQ8]
        add     x14, x12, x12, lsr #2           // bytes of a quantized row
        ADR_L   x15, q8b_xq
        ADR_L   x16, q8b_xs
        ldr     x7, =Q8B_XF_OFF
        mov     x17, #0                         // i
1:      cmp     x17, x11
        b.hs    9f
        ldr     w0, [x10, x17, lsl #2]
        lsr     x0, x0, #4                      // t
        madd    x0, x0, x14, x13                // its row
        mov     x1, #XQ_STRIDE
        madd    x1, x17, x1, x15                // slot i: int8
        mov     x2, x12
2:      ldp     q0, q1, [x0], #32
        stp     q0, q1, [x1], #32
        subs    x2, x2, #32
        b.ne    2b
        mov     x1, #XS_STRIDE
        madd    x1, x17, x1, x16                // its scales, its sums
        add     x4, x1, x7
        lsr     x2, x12, #5                     // blocks
        add     x5, x0, x2, lsl #2              // the row's sums
3:      ldr     w3, [x0], #4
        str     w3, [x1], #4
        ldr     w3, [x5], #4
        str     w3, [x4], #4
        subs    x2, x2, #1
        b.ne    3b
        add     x17, x17, #1
        b       1b
9:      ret

// void moe_silu_item(uint64 i x0): SwiGLU of the group's row i of buf_bgu
// (gate/up's outputs) and its quantization into q8b slot i
moe_silu_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADR_L   x20, g_ctx
        ldr     x2, [x20, #CTX_EXP_DIM]
        lsl     x9, x2, #3
        mul     x9, x9, x19
        ldr     x0, [x20, #CTX_BUF_BGU]
        add     x0, x0, x9
        add     x1, x0, x2, lsl #2
        bl      silu_mul
        ldr     x1, [x20, #CTX_EXP_DIM]
        lsl     x9, x1, #3
        mul     x9, x9, x19
        ldr     x0, [x20, #CTX_BUF_BGU]
        add     x0, x0, x9
        mov     x2, x19
        mov     x3, #0
        bl      quantize_x_slot
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void moe_copy_item(uint64 i x0): the group's row i of buf_bqkv (down's
// outputs) to buf_my[t][j] of its pair
moe_copy_item:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, mlb
        ldr     x10, [x9]
        ldr     w10, [x10, x0, lsl #2]
        lsr     x12, x10, #4                    // t
        and     x13, x10, #15                   // j
        ADR_L   x11, g_ctx
        ldr     x14, [x11, #CTX_N_USED]
        madd    x12, x12, x14, x13
        ldr     x2, [x11, #CTX_DIM]
        mul     x12, x12, x2
        mul     x9, x0, x2
        ldr     x0, [x11, #CTX_BUF_MY]
        add     x0, x0, x12, lsl #2
        ldr     x1, [x11, #CTX_BUF_BQKV]
        add     x1, x1, x9, lsl #2
        lsl     x2, x2, #2
        bl      moe_copy
        ldp     x29, x30, [sp], #16
        ret

// void moe_router_item(uint64 g x0): tokens 4 g .. 4 g + 3 of
// moe_layer_batch (fewer in the last group): their router logits of
// buf_mbxb (on the stack; moe_dot4 reads each router row once for the four),
// then for each its n_used largest (the first on ties) and the softmax of
// theirs into buf_msel, as moe_ffn chooses. buf_msel: choices
// [max_seq][MOE_MAX_USED] u32, then weights [max_seq][MOE_MAX_USED]
        .equ MR_J,      96                      // the choice being made
        .equ MR_SZ,     112
moe_router_item:
        stp     x29, x30, [sp, #-MR_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        ADR_L   x19, g_ctx
        lsl     x20, x0, #2                     // t0
        ADR_L   x9, mr_router
        ldr     x27, [x9, #8]                   // n
        sub     x27, x27, x20
        cmp     x27, #4
        mov     x9, #4
        csel    x27, x27, x9, lo                // tokens of the group
        ldr     x21, [x19, #CTX_N_EXP]
        lsl     x28, x21, #2                    // bytes of a token's logits
        lsl     x9, x28, #2
        sub     sp, sp, x9
        mov     x22, sp                         // logits [4][experts]
        ldr     x23, [x19, #CTX_DIM]
        mul     x24, x20, x23
        ldr     x9, [x19, #CTX_BUF_MBXB]
        add     x24, x9, x24, lsl #2            // the first token's row
        lsl     x26, x23, #2                    // bytes of a row
        mov     x25, #0                         // expert
1:      ADR_L   x9, mr_router
        ldr     x0, [x9]
        ldr     x10, [x9, #16]                  // BF16 rows, or 0
        mul     x1, x25, x23
        add     x0, x0, x1, lsl #2
        cbz     x10, 4f
        add     x0, x10, x1, lsl #1
4:      mov     x1, x24                         // the rows of the four, the last
        sub     x9, x27, #1                     // one again past the group
        cmp     x9, #1
        csinc   x10, x9, xzr, lo
        madd    x2, x10, x26, x24
        cmp     x9, #2
        mov     x10, #2
        csel    x10, x9, x10, lo
        madd    x3, x10, x26, x24
        cmp     x9, #3
        mov     x10, #3
        csel    x10, x9, x10, lo
        madd    x4, x10, x26, x24
        mov     x5, x23
        add     x6, x22, x25, lsl #2
        mov     x7, x28
        ADR_L   x9, mr_router
        ldr     x9, [x9, #16]
        cbnz    x9, 5f
        bl      moe_dot4
        b       6f
5:      bl      moe_dot4_a16
6:      add     x25, x25, #1
        cmp     x25, x21
        b.lo    1b
.Lmr_sel:
        mov     x25, #0                         // token of the group
2:      ldr     x26, [x19, #CTX_N_USED]
        add     x9, x20, x25                    // t
        ldr     x10, [x19, #CTX_BUF_MSEL]
        add     x23, x10, x9, lsl #6            // its choices
        ldr     x11, [x19, #CTX_MAX_SEQ]
        add     x24, x10, x11, lsl #6
        add     x24, x24, x9, lsl #6            // its weights
        str     xzr, [x29, #MR_J]
3:      madd    x0, x25, x28, x22               // its logits
        mov     x1, x21
        bl      argmax_f32
        ldr     x9, [x29, #MR_J]
        madd    x10, x25, x28, x22
        str     w0, [x23, x9, lsl #2]
        ldr     s0, [x10, x0, lsl #2]
        str     s0, [x24, x9, lsl #2]
        movz    w1, #0xff80, lsl #16
        str     w1, [x10, x0, lsl #2]
        add     x9, x9, #1
        str     x9, [x29, #MR_J]
        cmp     x9, x26
        b.lo    3b
        mov     x0, x24
        mov     x1, x26
        bl      softmax
        add     x25, x25, #1
        cmp     x25, x27
        b.lo    2b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #MR_SZ
        ret

// void moe_rsel_item(uint64 g x0): moe_router_item for tokens 4 g .. 4 g + 3
// with the logits the GPU computed for them (gpux.s: gx_rlog, a row of the
// experts' f32 per token from the prompt's start, the bits of moe_dot4_a16):
// each row out of the CPU's caches first (DC CIVAC: only the GPU wrote it),
// then copied onto the stack, where the same choices and weights are made
// from it as moe_router_item makes them
moe_rsel_item:
        stp     x29, x30, [sp, #-MR_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        ADR_L   x19, g_ctx
        lsl     x20, x0, #2                     // t0
        ADR_L   x9, mr_router
        ldr     x27, [x9, #8]                   // n
        sub     x27, x27, x20
        cmp     x27, #4
        mov     x9, #4
        csel    x27, x27, x9, lo                // tokens of the group
        ldr     x21, [x19, #CTX_N_EXP]
        lsl     x28, x21, #2                    // bytes of a token's logits
        lsl     x9, x28, #2
        sub     sp, sp, x9
        mov     x22, sp                         // logits [4][experts]
        mov     x25, #0                         // token of the group
1:      ADR_L   x9, gx_rlog
        ldr     x9, [x9]
        add     x10, x20, x25
        madd    x23, x10, x28, x9               // its row of the GPU's
        mov     x0, x23
        mov     x1, x28
        bl      gpu_cache_inval
        madd    x0, x25, x28, x22
        mov     x1, x23
        mov     x2, x28                         // (experts a multiple of 32)
        bl      moe_copy
        add     x25, x25, #1
        cmp     x25, x27
        b.lo    1b
        b       .Lmr_sel

// void moe_rrest_item(uint64 i x0): moe_router_item of the groups after those
// chosen on the NPU's logits (a group that they fill in part again)
moe_rrest_item:
        ADR_L   x9, mr_npu
        ldr     x9, [x9, #8]
        add     x0, x0, x9
        b       moe_router_item

// void moe_nsel_item(uint64 g x0): moe_router_item for tokens 4 g .. 4 g + 3 of
// a pass on the NPU (fewer in the last group), whose logits are the last rows
// of the shared expert's gate/up matmul there (npu.s: npu_nrt); buf_msel's
// rows from the pass's first position (tp_pos) on. Those logits are fp16 and
// so choose wrongly between experts that are nearly equal: they give MR_MORE
// experts more than a token has, whose logits are then computed here from its
// row of buf_mbxb, bit for bit moe_router_item's, and the choice is made from
// these
        .equ MR_MORE,   4
        .equ MR_CMAX,   ((MOE_MAX_USED + MR_MORE + 3) & ~3)
moe_nsel_item:
        stp     x29, x30, [sp, #-MR_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        ADR_L   x19, g_ctx
        lsl     x24, x0, #2                     // t0 in the pass
        ADR_L   x9, tp_ab_b
        ldr     x27, [x9]
        sub     x27, x27, x24
        cmp     x27, #4
        mov     x9, #4
        csel    x27, x27, x9, lo                // tokens of the group
        ADR_L   x9, tp_pos
        ldr     x20, [x9]
        add     x20, x20, x24                   // their first row of buf_msel
        ldr     x21, [x19, #CTX_N_EXP]
        lsl     x28, x21, #2                    // bytes of a token's logits
        lsl     x9, x28, #2
        sub     sp, sp, x9
        mov     x22, sp                         // logits [4][experts]
        ldr     x23, [x19, #CTX_SH_DIM]
        lsr     x23, x23, #1                    // after gate and up (planes of 4)
        cmp     x27, #4
        b.lo    1f
        mov     x0, x24
        mov     x1, x23
        lsr     x2, x21, #2
        mov     x3, x22
        mov     x4, x28
        mov     x5, #0
        bl      npu_gather4
        b       3f
1:      mov     x25, #0                         // the last group: one at a time
2:      add     x0, x24, x25
        mov     x1, x23
        lsr     x2, x21, #2
        madd    x3, x25, x28, x22
        mov     x4, #0
        bl      npu_gather
        add     x25, x25, #1
        cmp     x25, x27
        b.lo    2b
3:      sub     sp, sp, #(MR_CMAX * 8)          // a token's candidates, their logits
        ldr     x24, [x19, #CTX_N_USED]
        add     x24, x24, #(MR_MORE + 3)
        and     x24, x24, #~3                   // how many
        mov     x25, #0                         // token of the group
4:      madd    x23, x25, x28, x22              // its logits
        mov     x26, #0
5:      mov     x0, x23                         // the largest, in turn
        mov     x1, x21
        bl      argmax_f32
        str     w0, [sp, x26, lsl #2]
        movz    w1, #0xff80, lsl #16            // -inf
        str     w1, [x23, x0, lsl #2]
        add     x26, x26, #1
        cmp     x26, x24
        b.lo    5b
        dup     v0.4s, w1                       // no other expert
        mov     x9, x23
        mov     x10, x21
6:      stp     q0, q0, [x9], #32
        subs    x10, x10, #8
        b.ne    6b
        mov     x26, #0                         // the candidates' logits, four a
7:      ldr     x5, [x19, #CTX_DIM]             // time
        ldr     x0, [x19, #CTX_BUF_MBXB]
        add     x9, x20, x25
        mul     x9, x9, x5
        add     x0, x0, x9, lsl #2              // the token's row
        ADR_L   x9, mr_router
        ldr     x10, [x9, #16]                  // BF16 rows, or F32
        ldr     x11, [x9]
        cmp     x10, #0
        csel    x10, x10, x11, ne
        lsl     x11, x5, #1
        cset    x12, eq
        lsl     x11, x11, x12                   // bytes of a row
        add     x12, sp, x26, lsl #2
        ldp     w1, w2, [x12]
        ldp     w3, w4, [x12, #8]
        madd    x1, x1, x11, x10
        madd    x2, x2, x11, x10
        madd    x3, x3, x11, x10
        madd    x4, x4, x11, x10
        add     x6, x12, #(MR_CMAX * 4)
        mov     x7, #4
        b.eq    8f
        bl      moe_dot4_bf16
        b       9f
8:      bl      moe_dot4
9:      add     x26, x26, #4
        cmp     x26, x24
        b.lo    7b
        mov     x26, #0
10:     ldr     w9, [sp, x26, lsl #2]
        add     x10, sp, x26, lsl #2
        ldr     w10, [x10, #(MR_CMAX * 4)]
        str     w10, [x23, x9, lsl #2]
        add     x26, x26, #1
        cmp     x26, x24
        b.lo    10b
        add     x25, x25, #1
        cmp     x25, x27
        b.lo    4b
        b       .Lmr_sel

// void moe_acc_item(uint64 t x0): buf_mbx[t] += w_tj buf_my[t][j] for j = 0,
// 1, .. n_used - 1 in turn (moe_ffn's order). A row that the GPU made is in its
// own area (gxdirect.s: gd_src): the caches have older values of that at most,
// so its lines are dropped first.
moe_acc_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, #0
        ADR_L   x22, gd_up
        ldr     x22, [x22]
        cbz     x22, 1f                         // no --gpu-direct
        ADR_L   x22, gd_src
        ldr     x22, [x22]
        ldr     x9, [x19, #CTX_N_USED]
        ldr     x10, [x19, #CTX_DIM]
        lsl     x24, x10, #2                    // bytes of a row
        ldr     x11, [x19, #CTX_BUF_MY]
        ADR_L   x12, gd_my0
        ldr     x12, [x12]
        sub     x11, x11, x12
        udiv    x11, x11, x24
        madd    x11, x20, x9, x11
        add     x22, x22, x11, lsl #2           // the token's entries
        ADR_L   x23, gd_y
        ldr     x23, [x23]
        sub     x23, x23, x24                   // (entries from 1)
        mov     x12, #0
        mov     x13, #0
11:     ldr     w10, [x22, x12, lsl #2]
        cbz     w10, 13f
        mov     x13, #1
        madd    x10, x10, x24, x23
        add     x11, x10, x24
12:     dc      civac, x10
        add     x10, x10, #64
        cmp     x10, x11
        b.lo    12b
13:     add     x12, x12, #1
        cmp     x12, x9
        b.lo    11b
        cbz     x13, 1f
        dsb     sy
1:      ldr     x9, [x19, #CTX_N_USED]
        cmp     x21, x9
        b.hs    2f
        ldr     x2, [x19, #CTX_DIM]
        mul     x3, x20, x2
        ldr     x0, [x19, #CTX_BUF_MBX]
        add     x0, x0, x3, lsl #2
        madd    x4, x20, x9, x21
        mul     x4, x4, x2
        ldr     x1, [x19, #CTX_BUF_MY]
        add     x1, x1, x4, lsl #2
        cbz     x22, 14f
        ldr     w4, [x22, x21, lsl #2]
        cbz     w4, 14f
        madd    x1, x4, x24, x23
14:     ldr     x5, [x19, #CTX_BUF_MSEL]
        ldr     x6, [x19, #CTX_MAX_SEQ]
        add     x5, x5, x6, lsl #6
        add     x5, x5, x20, lsl #6
        ldr     s0, [x5, x21, lsl #2]
        bl      moe_axpy
        add     x21, x21, #1
        b       1b
2:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void moe_copy(void *dst x0, const void *src x1, uint64 bytes x2) (a
// multiple of 64). Leaf.
moe_copy:
1:      ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        stp     q0, q1, [x0], #32
        stp     q2, q3, [x0], #32
        subs    x2, x2, #64
        b.ne    1b
        ret

// void moe_gu_item(uint64 i x0, uint64 variant x1): rows of chunk i % mg_cpe
// of the gate/up of chosen expert i / mg_cpe (moe_ffn) by the GEMV kernel of
// the calling core, on the x quantized for all of them
moe_gu_item:
        stp     x29, x30, [sp, #-16]!
        mov     x17, x1                         // kernel variant
        ADR_L   x9, mg
        ldr     x10, [x9, #MG_CPE]
        udiv    x11, x0, x10                    // j
        msub    x12, x11, x10, x0               // chunk
        ldr     x13, [x9, #MG_CHUNK]
        mul     x3, x12, x13                    // r0
        add     x4, x3, x13
        ldr     x14, [x9, #MG_ROWS]
        cmp     x4, x14
        csel    x4, x4, x14, lo                 // r1
        add     x15, x9, #MG_W
        ldr     x0, [x15, x11, lsl #3]
        ldr     x1, [x9, #MG_OUT]
        mul     x16, x11, x14
        add     x1, x1, x16, lsl #2             // slot j of buf_gate
        ldr     x2, [x9, #MG_K]
        ADR_L   x10, g_ktab
        ldr     x10, [x10]
        ADR_L   x9, gemv_kernels
        add     x9, x9, x10
        ldr     x9, [x9, x17, lsl #3]
        blr     x9
        ldp     x29, x30, [sp], #16
        ret

// void moe_sq_item(uint64 j x0): chosen expert j's SwiGLU (gate = silu(gate)
// * up in its slot of buf_gate) and that x quantized for down into md_xq,
// md_xs, md_xf (moe_ffn)
moe_sq_item:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        ADR_L   x9, g_ctx
        ldr     x13, [x9, #CTX_EXP_DIM]
        lsl     x14, x13, #1
        ldr     x2, [x9, #CTX_BUF_GATE]
        mul     x3, x19, x14
        add     x0, x2, x3, lsl #2
        str     x0, [sp, #24]
        add     x1, x0, x13, lsl #2
        mov     x2, x13
        bl      silu_mul
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_EXP_DIM]
        ldr     x0, [sp, #24]
        mul     x9, x19, x1                     // j K
        ADR_L   x2, md_xq
        add     x2, x2, x9
        ADR_L   x3, md_xs
        add     x3, x3, x9, lsr #3              // a float a block of 32
        ADR_L   x5, md_xf
        add     x5, x5, x9, lsr #3
        bl      quantize_core
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void moe_down_item(uint64 i x0, uint64 variant x1): rows of chunk i % cpe
// of the Q5_K down of chosen expert i / cpe (md, laid out as mg) by the GEMV
// kernel of the calling core, on that expert's own x (md_xq, md_xs, md_xf;
// moe_ffn): the rows and sums of the tp_matmul it replaces, bit for bit
moe_down_item:
        stp     x29, x30, [sp, #-16]!
        mov     x17, x1                         // kernel variant
        ADR_L   x9, md
        ldr     x10, [x9, #MG_CPE]
        udiv    x11, x0, x10                    // j
        msub    x12, x11, x10, x0               // chunk
        ldr     x13, [x9, #MG_CHUNK]
        mul     x3, x12, x13                    // r0
        add     x4, x3, x13
        ldr     x16, [x9, #MG_ROWS]
        cmp     x4, x16
        csel    x4, x4, x16, lo                 // r1
        ldr     x0, [x9, x11, lsl #3]           // MG_W: expert j's down
        ldr     x1, [x9, #MG_OUT]
        mul     x16, x11, x16
        add     x1, x1, x16, lsl #2             // output j
        ldr     x2, [x9, #MG_K]
        mul     x16, x11, x2                    // j K
        ADR_L   x14, md_xq
        add     x14, x14, x16
        ADR_L   x15, md_xs
        add     x15, x15, x16, lsr #3
        ADR_L   x8, md_xf
        add     x8, x8, x16, lsr #3
        ADR_L   x9, q5k_x_kernels
        ldr     x9, [x9, x17, lsl #3]
        blr     x9
        ldp     x29, x30, [sp], #16
        ret

        .section .rodata
        .balign 8
q5k_x_kernels:                          // moe_down_item, by kernel variant
        .quad   matmul_q5k_4x4_a55_x, matmul_q5k_4x4_pf1_x, matmul_q5k_4x4_pf2_x
        .quad   matmul_q5k_4x4_pf3_x, matmul_q5k_4x4_pf_x
        .text

// void moe_rdot_item(uint64 i x0): router logits of experts 8 i .. 8 i + 7
// (fewer in the last item) for buf_xb into buf_moe, by moe_dot (moe_ffn)
moe_rdot_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        lsl     x20, x0, #3                     // expert
        add     x21, x20, #8
        ldr     x9, [x19, #CTX_N_EXP]
        cmp     x21, x9
        csel    x21, x21, x9, lo                // end
        ADR_L   x9, mrd
        ldr     x22, [x9, #8]
        cbnz    x22, 2f
1:      ADR_L   x9, mrd
        ldr     x0, [x9]
        ldr     x2, [x19, #CTX_DIM]
        mul     x1, x20, x2
        add     x0, x0, x1, lsl #2
        ldr     x1, [x19, #CTX_BUF_XB]
        bl      moe_dot
        ldr     x9, [x19, #CTX_BUF_MOE]
        str     s0, [x9, x20, lsl #2]
        add     x20, x20, #1
        cmp     x20, x21
        b.lo    1b
        b       9f
2:      ldr     x3, [x19, #CTX_DIM]             // BF16 rows: bf16_rows, bit for
        mul     x9, x20, x3                     // bit moe_dot of each
        add     x0, x22, x9, lsl #1
        ldr     x1, [x19, #CTX_BUF_XB]
        ldr     x2, [x19, #CTX_BUF_MOE]
        add     x2, x2, x20, lsl #2
        sub     x4, x21, x20
        mov     x5, #1
        mov     x6, #0
        mov     x7, #0
        bl      bf16_rows
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// moe_outputs -> x2 = the outputs in buf_moe (x22 = buf_moe, x23 =
// experts, as in moe_ffn). Leaf; x0, x1, x3, x4 kept.
moe_outputs:
        add     x2, x22, x23, lsl #2
        add     x2, x2, #(8 * MOE_MAX_USED + 63)
        and     x2, x2, #~63
        ret

// uint64 moe_rowbytes(uint64 K x0, uint32 type w1) -> bytes of a row: Q4_K
// and IQ4_XS K/2 + K/16, Q5_K K/2 + K/16 + K/8, Q8_0 K + K/16, Q6_0 (in the
// repacked copy) K/2 + K/4 + K/16, Q5_0 (the same) K/2 + K/8 + K/16. Leaf.
moe_rowbytes:
        lsr     x2, x0, #4
        cmp     w1, #WT_Q6_0
        b.eq    3f
        cmp     w1, #WT_Q5_0
        ccmp    w1, #4, #4, ne                  // Q5_K: K/2 + K/16 + K/8
        b.eq    2f
        cmp     w1, #2                          // Q4_K and IQ4_XS: K/2 + K/16
        ccmp    w1, #3, #4, ne
        b.eq    1f
        add     x0, x0, x2
        ret
1:      add     x0, x2, x0, lsr #1
        ret
2:      add     x2, x2, x0, lsr #3
        add     x0, x2, x0, lsr #1
        ret
3:      add     x2, x2, x0, lsr #2
        add     x0, x2, x0, lsr #1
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

// void moe_dot4(const float *a x0, const float *b0 x1, *b1 x2, *b2 x3,
// *b3 x4, uint64 n x5, float *out x6, uint64 ostride x7): out[k * ostride
// bytes] = moe_dot(a, bk, n) for k = 0 .. 3, bit for bit (the same four
// accumulators and sums per row), a read once. Leaf.
        .macro  DOT4ACC a0, a1, a2, a3, p
        ldp     q28, q29, [\p], #32
        ldp     q30, q31, [\p], #32
        fmla    \a0\().4s, v4.4s, v28.4s
        fmla    \a1\().4s, v5.4s, v29.4s
        fmla    \a2\().4s, v6.4s, v30.4s
        fmla    \a3\().4s, v7.4s, v31.4s
        .endm
        .macro  DOT4SUM a0, a1, a2, a3
        fadd    \a0\().4s, \a0\().4s, \a1\().4s
        fadd    \a2\().4s, \a2\().4s, \a3\().4s
        fadd    \a0\().4s, \a0\().4s, \a2\().4s
        faddp   \a0\().4s, \a0\().4s, \a0\().4s
        faddp   s28, \a0\().2s
        str     s28, [x6]
        add     x6, x6, x7
        .endm
moe_dot4:
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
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
1:      ldp     q4, q5, [x0], #32
        ldp     q6, q7, [x0], #32
        DOT4ACC v0, v1, v2, v3, x1
        DOT4ACC v16, v17, v18, v19, x2
        DOT4ACC v20, v21, v22, v23, x3
        DOT4ACC v24, v25, v26, v27, x4
        subs    x5, x5, #16
        b.ne    1b
        DOT4SUM v0, v1, v2, v3
        DOT4SUM v16, v17, v18, v19
        DOT4SUM v20, v21, v22, v23
        DOT4SUM v24, v25, v26, v27
        ret

// void moe_dot4_a16(const uint16 *a x0, const float *b0 x1, *b1 x2, *b2 x3,
// *b3 x4, uint64 n x5, float *out x6, uint64 ostride x7): moe_dot4 with a in
// BF16 (a router's row, q4_rows_bf16), each 16 values widened exactly (SHLL
// #16) into the registers that moe_dot4 loads their F32 values into: bit for
// bit moe_dot4 on those values. Leaf.
moe_dot4_a16:
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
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
1:      ldp     q4, q6, [x0], #32               // values 0-7, 8-15
        shll2   v5.4s, v4.8h, #16               // 4-7
        shll    v4.4s, v4.4h, #16               // 0-3
        shll2   v7.4s, v6.8h, #16               // 12-15
        shll    v6.4s, v6.4h, #16               // 8-11
        DOT4ACC v0, v1, v2, v3, x1
        DOT4ACC v16, v17, v18, v19, x2
        DOT4ACC v20, v21, v22, v23, x3
        DOT4ACC v24, v25, v26, v27, x4
        subs    x5, x5, #16
        b.ne    1b
        DOT4SUM v0, v1, v2, v3
        DOT4SUM v16, v17, v18, v19
        DOT4SUM v20, v21, v22, v23
        DOT4SUM v24, v25, v26, v27
        ret

// void moe_dot4_bf16(const float *a x0, const uint16 *b0 x1, *b1 x2, *b2 x3,
// *b3 x4, uint64 n x5 (a multiple of 32), float *out x6, uint64 ostride x7):
// moe_dot4 with BF16 rows. Each 16 values are widened exactly (SHLL #16)
// into the registers that moe_dot4 loads their F32 values into, so the
// products and the sums are moe_dot4's on those values, bit for bit. Each
// row is prefetched 512 bytes ahead. Leaf.
        .macro  DOT4ACC16 a0, a1, a2, a3, p
        ldp     q28, q30, [\p], #32            // values 0-7, 8-15
        shll2   v29.4s, v28.8h, #16             // 4-7
        shll    v28.4s, v28.4h, #16             // 0-3
        shll2   v31.4s, v30.8h, #16             // 12-15
        shll    v30.4s, v30.4h, #16             // 8-11
        fmla    \a0\().4s, v4.4s, v28.4s
        fmla    \a1\().4s, v5.4s, v29.4s
        fmla    \a2\().4s, v6.4s, v30.4s
        fmla    \a3\().4s, v7.4s, v31.4s
        .endm
moe_dot4_bf16:
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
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
1:      prfm    pldl1strm, [x1, #512]
        prfm    pldl1strm, [x2, #512]
        prfm    pldl1strm, [x3, #512]
        prfm    pldl1strm, [x4, #512]
        .rept   2
        ldp     q4, q5, [x0], #32
        ldp     q6, q7, [x0], #32
        DOT4ACC16 v0, v1, v2, v3, x1
        DOT4ACC16 v16, v17, v18, v19, x2
        DOT4ACC16 v20, v21, v22, v23, x3
        DOT4ACC16 v24, v25, v26, v27, x4
        .endr
        subs    x5, x5, #32
        b.ne    1b
        DOT4SUM v0, v1, v2, v3
        DOT4SUM v16, v17, v18, v19
        DOT4SUM v20, v21, v22, v23
        DOT4SUM v24, v25, v26, v27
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

        .ifdef MOE_PROF
// void moe_prof_print(uint64 first x0, uint64 n x1): ms of slots first ..
// first + n - 1 of moe_prof (MPROF) to stderr
        .global moe_prof_print, moe_prof
moe_prof_print:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        add     x20, x0, x1
1:      mov     x0, #2
        ADR_L   x1, mp_names
        add     x1, x1, x19, lsl #3
        bl      write_cstr
        ADR_L   x9, moe_prof
        ldr     x0, [x9, x19, lsl #3]
        ucvtf   d0, x0
        mrs     x1, cntfrq_el0
        ucvtf   d1, x1
        fdiv    d0, d0, d1
        mov     x1, #1000
        ucvtf   d1, x1
        fmul    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    1b
        mov     x0, #2
        ADR_L   x1, mp_nl
        bl      write_cstr
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
// void tp_prof_print(void): the pool's jobs since generation started, the
// main thread's part of them and its wait for the others (threads.s, tp_prof)
        .global tp_prof_print
tp_prof_print:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x0, #2
        ADR_L   x1, tpp_1
        bl      write_cstr
        ADR_L   x19, tp_prof
        ldr     x1, [x19, #8]
        mov     x0, #2
        bl      write_u64
        mov     x20, #0                 // its two times in ms
1:      mov     x0, #2
        ADR_L   x1, tpp_2
        cmp     x20, #0
        b.eq    2f
        ADR_L   x1, tpp_3
2:      bl      write_cstr
        lsl     x9, x20, #4             // 0: ticks of the parts, 16: of the waits
        ldr     x0, [x19, x9]
        ucvtf   d0, x0
        mrs     x1, cntfrq_el0
        ucvtf   d1, x1
        fdiv    d0, d0, d1
        mov     x1, #1000
        ucvtf   d1, x1
        fmul    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        add     x20, x20, #1
        cmp     x20, #2
        b.lo    1b
        mov     x0, #2
        ADR_L   x1, mp_nl
        bl      write_cstr
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void tok_prof_mark(void): the counter now into tokp_t[tokp_n++], up to
// TOKP_MAX marks (tokp_n = 0 starts over): the times of generation's tokens.
// Uses x9-x12 only.
        .global tok_prof_mark, tok_prof_print, tokp_n
tok_prof_mark:
        ADR_L   x9, tokp_n
        ldr     x10, [x9]
        cmp     x10, #TOKP_MAX
        b.hs    1f
        mrs     x11, cntvct_el0
        ADR_L   x12, tokp_t
        str     x11, [x12, x10, lsl #3]
        add     x10, x10, #1
        str     x10, [x9]
1:      ret
// void tok_prof_print(void): ms between consecutive marks to stderr
tok_prof_print:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x0, #2
        ADR_L   x1, tokp_1
        bl      write_cstr
        ADR_L   x9, tokp_n
        ldr     x20, [x9]
        mov     x19, #1
1:      cmp     x19, x20
        b.hs    2f
        mov     x0, #2
        ADR_L   x1, tokp_sp
        bl      write_cstr
        ADR_L   x9, tokp_t
        add     x9, x9, x19, lsl #3
        ldp     x10, x11, [x9, #-8]
        sub     x0, x11, x10
        ucvtf   d0, x0
        mrs     x1, cntfrq_el0
        ucvtf   d1, x1
        fdiv    d0, d0, d1
        mov     x1, #1000
        ucvtf   d1, x1
        fmul    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        add     x19, x19, #1
        b       1b
2:      mov     x0, #2
        ADR_L   x1, mp_nl
        bl      write_cstr
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .section .rodata
tokp_1: .asciz " token times:"
tokp_sp: .asciz " "
tpp_1:  .asciz " pool jobs "
tpp_2:  .asciz ", the main thread's parts "
tpp_3:  .asciz " ms, its waits for the others "
mp_names: .ascii " router\0 quant\0\0 gu\0\0\0\0\0 silu\0\0\0 down\0\0\0 copy\0\0\0 acc\0\0\0\0 attn\0\0\0 rest\0\0\0"
        .ascii " dattn\0\0 route\0\0 dgu\0\0\0\0 ddown\0\0 axpy\0\0\0 head\0\0\0"
        .ascii " setup\0\0 proj\0\0\0 dnprep\0 dnhead\0 qkrope\0 attn\0\0\0 o+norm\0"
        .ascii " shared\0 final\0\0"
        .ascii " dmix\0\0\0 dproj\0\0 dba\0\0\0\0 dgates\0 dcore\0\0 do\0\0\0\0\0 dmlpmx\0 dple\0\0\0"
        .ascii " dqprep\0 dscore\0 dselct\0 dgathr\0 qsel\0\0\0 qatt\0\0\0 d38\0\0\0\0 d39\0\0\0\0"
        .ascii " mxin\0\0\0 mxnorm\0 mxdown\0 mxlo\0\0\0 mxup\0\0\0 mxmean\0 dqgate\0 d47\0\0\0\0"
mp_nl:  .asciz " ms\n"
        .text
        .endif

        .bss
        .balign 8
        .ifdef MOE_PROF
moe_prof: .skip MPROF_LAST + 8          // MPROF: ticks per slot, the last mark
tokp_n:   .skip 8                       // tok_prof_mark: marks so far
tokp_t:   .skip TOKP_MAX * 8            // their counter values
        .endif
ld_asked:  .skip 16                     // load_ask: the file's part asked for, from and to
mr_router: .skip 24                     // the router of moe_layer_batch's layer, n, its BF16 rows
mr_npu:    .skip 16                     // tokens of the layer chosen on the NPU's logits, their groups
mlb:       .skip 16                     // its group: the pairs' list entries, their count
mrd:       .skip 16                     // moe_ffn's router (moe_rdot_item), its BF16 rows
mg:        .skip MG_SZ                  // moe_ffn's gate/up job (moe_gu_item)
md:        .skip MG_SZ                  // its Q5_K down job (moe_down_item)
        .balign 16
md_xq:     .skip MOE_MAX_USED * MD_KMAX         // the experts' x for down: int8,
md_xs:     .skip MOE_MAX_USED * MD_KMAX / 8     // a scale and a scaled sum per
md_xf:     .skip MOE_MAX_USED * MD_KMAX / 8     // block of 32
mo_st:     .skip MO_SZ                  // moe_own_item's
mo_ends:   .skip 8                      // the groups left, threads with a small one
mo_used:   .skip 8                      // the areas taken: a bit each
mo_lv:     .skip (MO_B + 2) * 4
        .balign 4096
mo_area:   .skip MO_AREAS * MOA_SZ
        .balign 64
mf_st:     .skip MF_SZ                  // moe_few: its jobs' parameters
mf_lg:     .skip MOE_SMALL * MF_EXP * 4         // each token's router logits,
mf_ch:     .skip MF_SLOTS * 4                   // choices and weights
mf_w:      .skip MF_SLOTS * 4
mf_ue:     .skip MF_SLOTS * 4                   // the union: an entry's expert,
mf_un:     .skip MF_SLOTS * 4                   // its slots' count, its slots
mf_us:     .skip MF_SLOTS * 32
        .balign 64
mf_xq:     .skip MOE_SMALL * MF_KMAX            // each token's x for gate/up
mf_xs:     .skip MOE_SMALL * MF_KMAX / 8
mf_xf:     .skip MOE_SMALL * MF_KMAX / 8
mf_xz:     .skip MOE_SMALL * MF_KMAX / 4                // both, interleaved
        .balign 64
mf_dq:     .skip MF_SLOTS * MD_KMAX             // each slot's x for down
mf_ds:     .skip MF_SLOTS * MD_KMAX / 8
mf_df:     .skip MF_SLOTS * MD_KMAX / 8
mf_dz:     .skip MF_SLOTS * MD_KMAX / 4
        .balign 64
mf_g:      .skip MF_SLOTS * MF_GS               // each slot's gate/up rows
mf_o:      .skip MF_SLOTS * MF_KMAX * 4         // and down output
