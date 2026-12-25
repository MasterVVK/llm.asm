// ============================================================================
// early.s — groups of the experts for the GPU before a layer's last pass,
// AArch64.
//
// A prompt of several passes on the NPU (q35.s) runs a layer's experts once,
// for all its tokens, after the layer's last pass. But a token's experts and
// their input are known at the end of its pass, and until the last one is over
// the GPU has nothing to do. So with --gpu-ahead, in the layers that the GPU has
// kernels for, its thread takes groups (moe.s) of the pairs so far for it, those
// of the experts with the most pairs first (gxdirect.s: gd_run, me_take). What
// the GPU reads makes the NPU wait for the memory, so an expert's groups lie side
// by side: a batch reads its weights once. (With --gpu-direct alone there are no
// such groups: which experts the NPU takes is settled after the last pass, and
// it takes the same ones as without the GPU.)
// The list of groups is made anew after every pass (me_build), of the pairs
// (token, choice) that none has taken; buf_msel's choices of the others get
// their bit 31, which keeps them out of the layer's lists later. The pool makes
// it while the NPU has a matmul (me_chunk). It runs no groups itself, nor do
// the side threads: the passes became longer by as much as the experts' phase
// became shorter when they did.
//
// The experts with a place in the layer's plan (npux.s: nx_plan) have no groups
// here, and the NPU gets no others of the layer (nx_select). So the numbers of
// the tokens alone say what runs in fp16 there, not how far the GPU came; and a
// token's output is the same in any group.
// ============================================================================
        .include "constants.s"

        .text
        .global me_pass, me_chunk, me_end, me_wait, me_counts
        .global me_take, me_took
        .global me_rest_item, me_q0

        .equ ME_B,      32                      // pairs of a group at most (moe.s: MO_B; at
                                                // least ME_MIN: constants.s)
        .equ ME_K,      64                      // the experts' order: by pairs / 8, these
                                                // and more alike
        // me_st
        .equ ME_LAYER,  0                       // the layer + 1, 0: none
        .equ ME_ROW,    8                       // the run's first row in the buffers
        .equ ME_SEEN,   16                      // its tokens whose passes are over,
        .equ ME_Q8,     24                      // those quantized (moe_q8_item),
        .equ ME_LTOK,   32                      // those whose pairs the list has
        .equ ME_N,      40                      // the list's groups; they (as MO_GRP
        .equ ME_GRP,    48                      // has them, moe.s), by expert;
        .equ ME_PAIRS,  56                      // their pairs, as buf_mgrp has them
        .equ ME_MQ8,    64                      // the rows of the run's first token
        .equ ME_MY,     72                      // in buf_mq8, buf_my
        .equ ME_MSEL,   80                      // and buf_msel
        .equ ME_SZ,     88
        .if     ME_N != ME_LTOK + 8
        .error  "me_build: ME_LTOK, ME_N"
        .endif

// void me_pass(uint64 layer x0, uint64 row x1, uint64 seen x2): a pass of the
// layer that is not its last is over: the choices and the experts' input of the
// run's first `seen` tokens are there, in the buffers' rows from `row` on, and
// nothing reads that input any more. Nothing in a layer without a plan or whose
// experts may go to the NPU (gd_own).
me_pass:
        ADR_L   x9, me_st
        ldr     x10, [x9, #ME_LAYER]
        add     x11, x0, #1
        cmp     x10, x11
        b.eq    9f
        stp     x29, x30, [sp, #-48]!
        stp     x0, x1, [sp, #16]
        str     x2, [sp, #32]
        bl      nx_planned
        cbz     x0, 1f
        ldr     x0, [sp, #16]
        bl      gd_own
1:      mov     x3, x0
        ldp     x0, x1, [sp, #16]
        ldr     x2, [sp, #32]
        ldp     x29, x30, [sp], #48
        cbz     x3, 10f
        ADR_L   x9, me_st                       // the layer's first
        add     x0, x0, #1
        stp     x0, x1, [x9]
        stp     xzr, xzr, [x9, #ME_Q8]
        str     xzr, [x9, #ME_N]
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_DIM]
        ldr     x12, [x10, #CTX_BUF_MQ8]
        add     x13, x11, x11, lsr #2           // bytes of a quantized row
        madd    x12, x13, x1, x12
        ldr     x13, [x10, #CTX_N_USED]
        mul     x13, x13, x11
        mul     x13, x13, x1
        ldr     x14, [x10, #CTX_BUF_MY]
        add     x13, x14, x13, lsl #2
        stp     x12, x13, [x9, #ME_MQ8]
        ldr     x12, [x10, #CTX_BUF_MSEL]
        add     x12, x12, x1, lsl #6
        str     x12, [x9, #ME_MSEL]
        ADR_L   x10, me_dn
        mov     x11, #MOE_MAX_EXP
2:      str     wzr, [x10], #4
        subs    x11, x11, #1
        b.ne    2b
9:      str     x2, [x9, #ME_SEEN]
10:     ret

// uint64 me_chunk(void) -> x0: 1 when it did a part of what me_pass's tokens
// need before the GPU's thread can have groups of them, 0 when nothing is left
// (npu.s: npu_mm_end, while the NPU has a matmul): their rows quantized by the
// pool, then the list; both once a pass and short
me_chunk:
        ADR_L   x9, me_st
        ldr     x10, [x9, #ME_LAYER]
        cbz     x10, 8f
        ldp     x10, x11, [x9, #ME_SEEN]
        ldr     x12, [x9, #ME_LTOK]
        cmp     x12, x10
        b.hs    8f
        stp     x29, x30, [sp, #-16]!
        cmp     x11, x10
        b.hs    1f
        str     x10, [x9, #ME_Q8]
        ldr     x12, [x9, #ME_ROW]
        add     x12, x12, x11
        ADR_L   x13, me_q0
        str     x12, [x13]
        ADR_L   x13, nx_hf                      // (the plan's experts will want
        mov     x12, #1                         // them in fp16)
        str     x12, [x13]
        ADR_L   x0, me_rest_item
        sub     x1, x10, x11
        bl      tp_for
        b       2f
1:      bl      me_build
2:      mov     x0, #1
        ldp     x29, x30, [sp], #16
        ret
8:      mov     x0, #0
        ret

// void me_rest_item(uint64 i x0): moe_q8_item of row me_q0 + i. Leaf but for it
me_rest_item:
        ADR_L   x9, me_q0
        ldr     x9, [x9]
        add     x0, x0, x9
        b       moe_q8_item

// uint64 me_take(uint64 *groups x0, uint32 *pairs x1, uint64 blocks x2) ->
// x0: how many groups it took for the GPU's thread, the only one that may ask
// (gxdirect.s: gd_eclaim), 0: none; x1: their pairs, x2: their blocks of 8: the
// next ones, as many as fit into `blocks`. Their words (as in ME_GRP)
// with the places of their pairs in `pairs`, which it copies: the list may be
// made anew while they run. me_took: when their rows of buf_my are written.
// Leaf, x3-x17.
me_take:
        mov     x15, #0                         // blocks
        mov     x16, #0                         // pairs
        mov     x17, #0                         // groups
        ADR_L   x11, me_busy
        mov     w12, #1
        str     w12, [x11]
        dmb     ish                             // before the look at me_open
        ADR_L   x9, me_open
        ldar    w10, [x9]
        cbz     w10, 4f
        ADR_L   x9, me_st
        ldr     x13, [x9, #ME_N]
        ldp     x3, x5, [x9, #ME_GRP]
        ADR_L   x6, me_next
        ldr     x7, [x6]
1:      cmp     x7, x13
        b.hs    3f
        ldr     x4, [x3, x7, lsl #3]            // does the next one fit?
        ubfx    x8, x4, #32, #16
        add     x9, x8, #7
        add     x9, x15, x9, lsr #3
        cmp     x9, x2
        b.hi    3f
        mov     x15, x9
        add     x7, x7, #1
        add     x9, x5, w4, uxtw #2
        lsr     x4, x4, #32
        orr     x4, x16, x4, lsl #32
        str     x4, [x0, x17, lsl #3]
        add     x17, x17, #1
2:      ldr     w4, [x9], #4
        str     w4, [x1, x16, lsl #2]
        add     x16, x16, #1
        subs    x8, x8, #1
        b.ne    2b
        b       1b
3:      str     x7, [x6]
        cbz     x17, 4f
        ADR_L   x9, me_run
        ldr     w10, [x9]
        add     w10, w10, #1
        str     w10, [x9]
4:      stlr    wzr, [x11]                      // the list may go
        mov     x0, x17
        mov     x1, x16
        mov     x2, x15
        ret

// void me_took(void): the groups of a me_take are done. Leaf, w9, x10.
me_took:
        ADR_L   x10, me_run
        ldr     w9, [x10]
        sub     w9, w9, #1
        stlr    w9, [x10]
        ret

// void me_close(void): no more groups of the list: the pairs of those taken,
// its first ones, marked in buf_msel (bit 31), their numbers added to me_dn.
// Leaf.
me_close:
        ADR_L   x9, me_open
        str     wzr, [x9]
        dmb     ish                             // before the look at me_busy
        ADR_L   x9, me_busy
1:      ldar    w10, [x9]
        cbz     w10, 2f
        yield
        b       1b
2:      ADR_L   x9, me_next
        ldr     x10, [x9]
        str     xzr, [x9]
        cbz     x10, 5f
        ADR_L   x9, me_st
        ldp     x11, x13, [x9, #ME_GRP]
        ldr     x14, [x9, #ME_MSEL]
        ADR_L   x15, me_dn
3:      ldr     x1, [x11], #8
        lsr     x2, x1, #48                     // its expert
        ubfx    x3, x1, #32, #16                // how many pairs
        ldr     w4, [x15, x2, lsl #2]
        add     w4, w4, w3
        str     w4, [x15, x2, lsl #2]
        add     x4, x13, w1, uxtw #2
4:      ldr     w5, [x4], #4
        ldr     w6, [x14, x5, lsl #2]
        orr     w6, w6, #0x80000000
        str     w6, [x14, x5, lsl #2]
        subs    x3, x3, #1
        b.ne    4b
        subs    x10, x10, #1
        b.ne    3b
5:      ret

// ME_KEY k, n: k = where in me_first an expert of n pairs is counted
        .macro  ME_KEY k, n
        lsr     \k, \n, #3
        cmp     \k, #(ME_K - 1)
        b.ls    88f
        mov     \k, #(ME_K - 1)
88:
        .endm

// void me_build(void): the list anew, if the GPU has the layer's rows by now:
// the pairs of the tokens so far that no group had, of the experts without a
// place in the plan, in groups of ME_B pairs and what is left of each expert,
// if ME_MIN or more: an expert's groups side by side, so that a batch reads its
// weights once (gd_list), those with the most pairs first (a counting sort). In
// buf_mgrp, which the layer's own lists need only later: numbers [experts],
// ends [experts], pairs, groups.
me_build:
        stp     x29, x30, [sp, #-16]!
        bl      me_close
        ADR_L   x9, me_st
        ldr     x0, [x9, #ME_SEEN]
        stp     x0, xzr, [x9, #ME_LTOK]         // (ME_N = 0: none so far)
        ldr     x0, [x9, #ME_LAYER]
        sub     x0, x0, #1
        ldp     x1, x2, [x9, #ME_MQ8]
        bl      gd_elay
        cbz     x0, 18f
        ADR_L   x15, me_st
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_N_EXP]
        ldr     x11, [x9, #CTX_N_USED]
        ldr     x12, [x9, #CTX_BUF_MGRP]
        add     x13, x12, x10, lsl #2
        add     x14, x13, x10, lsl #2
        add     x14, x14, #15
        and     x14, x14, #~15
        str     x14, [x15, #ME_PAIRS]
        ldr     x16, [x15, #ME_SEEN]
        ldr     x17, [x15, #ME_MSEL]
        ADR_L   x8, nx_slot
        mov     x0, #0                          // the experts' numbers
1:      str     wzr, [x12, x0, lsl #2]
        add     x0, x0, #1
        cmp     x0, x10
        b.lo    1b
        mov     x0, #0                          // token
2:      add     x1, x17, x0, lsl #6
        mov     x2, #0                          // choice
3:      ldr     w3, [x1, x2, lsl #2]
        tbnz    w3, #31, 4f
        ldrb    w4, [x8, x3]
        cbnz    w4, 4f
        ldr     w4, [x12, x3, lsl #2]
        add     w4, w4, #1
        str     w4, [x12, x3, lsl #2]
4:      add     x2, x2, #1
        cmp     x2, x11
        b.lo    3b
        add     x0, x0, #1
        cmp     x0, x16
        b.lo    2b
        mov     w5, #0                          // where each one's pairs begin
        mov     x0, #0
5:      str     w5, [x13, x0, lsl #2]
        ldr     w4, [x12, x0, lsl #2]
        add     w5, w5, w4
        add     x0, x0, #1
        cmp     x0, x10
        b.lo    5b
        mov     x0, #0                          // they, tokens in order
6:      add     x1, x17, x0, lsl #6
        mov     x2, #0
7:      ldr     w3, [x1, x2, lsl #2]
        tbnz    w3, #31, 8f
        ldrb    w4, [x8, x3]
        cbnz    w4, 8f
        ldr     w4, [x13, x3, lsl #2]
        add     w6, w2, w0, lsl #4              // t << 4 | j
        str     w6, [x14, x4, lsl #2]
        add     w4, w4, #1
        str     w4, [x13, x3, lsl #2]
8:      add     x2, x2, #1
        cmp     x2, x11
        b.lo    7b
        add     x0, x0, #1
        cmp     x0, x16
        b.lo    6b
        ADR_L   x7, me_first                    // the groups of the experts of each
        mov     x0, #0                          // key, then where they begin
9:      str     wzr, [x7, x0, lsl #2]
        add     x0, x0, #1
        cmp     x0, #ME_K
        b.lo    9b
        mov     x0, #0
10:     ldr     w1, [x12, x0, lsl #2]
        .if     ME_B != 32
        .error  "me_build: groups of 32 pairs"
        .endif
        ME_KEY  w4, w1
        and     w3, w1, #(ME_B - 1)
        cmp     w3, #ME_MIN
        lsr     w2, w1, #5
        cinc    w2, w2, hs
        ldr     w3, [x7, x4, lsl #2]
        add     w3, w3, w2
        str     w3, [x7, x4, lsl #2]
        add     x0, x0, #1
        cmp     x0, x10
        b.lo    10b
        mov     w1, #0
        mov     x0, #ME_K
12:     sub     x0, x0, #1
        ldr     w2, [x7, x0, lsl #2]
        str     w1, [x7, x0, lsl #2]
        add     w1, w1, w2
        cbnz    x0, 12b
        str     x1, [x15, #ME_N]
        add     x5, x14, w5, uxtw #2            // behind the pairs
        add     x5, x5, #15
        and     x5, x5, #~15
        str     x5, [x15, #ME_GRP]
        cbz     x1, 18f
        mov     x0, #0                          // expert
14:     ldr     w1, [x12, x0, lsl #2]
        ldr     w2, [x13, x0, lsl #2]
        sub     w2, w2, w1                      // its first pair
        ME_KEY  w6, w1
        ldr     w4, [x7, x6, lsl #2]            // its groups' places
        mov     w3, #ME_B
15:     cmp     w1, #ME_B
        b.hs    16f
        cmp     w1, #ME_MIN
        b.lo    17f
        mov     w3, w1
16:     orr     x9, x2, x3, lsl #32
        orr     x9, x9, x0, lsl #48
        str     x9, [x5, x4, lsl #3]
        add     x4, x4, #1
        add     w2, w2, w3
        subs    w1, w1, w3
        b.ne    15b
17:     str     w4, [x7, x6, lsl #2]
        add     x0, x0, #1
        cmp     x0, x10
        b.lo    14b
        ADR_L   x9, me_open                     // the GPU's thread may begin
        mov     w10, #1
        stlr    w10, [x9]                       // after the list
        bl      gd_kick
18:     ldp     x29, x30, [sp], #16
        ret

// uint64 me_end(uint64 layer x0) -> x0: the run's tokens whose rows are
// quantized: at the start of the layer's experts (moe.s: moe_layer_batch),
// before its lists: no group of it begins here any more. 0: none did.
me_end:
        ADR_L   x9, me_st
        ldr     x10, [x9, #ME_LAYER]
        add     x0, x0, #1
        cmp     x0, x10
        mov     x0, #0
        b.ne    9f
        stp     x29, x30, [sp, #-16]!
        bl      me_close
        ADR_L   x9, me_st
        ldr     x0, [x9, #ME_Q8]
        ldp     x29, x30, [sp], #16
9:      ret

// uint64 me_counts(uint64 layer x0) -> x0: 1 when groups of the layer may have
// run before its lists: nx_cnt then has their tokens too (npux.s: nx_select).
// Leaf, x9-x13.
me_counts:
        ADR_L   x9, me_st
        ldr     x10, [x9, #ME_LAYER]
        add     x0, x0, #1
        cmp     x0, x10
        cset    x0, eq
        b.ne    9f
        ADR_L   x9, me_dn
        ADR_L   x10, nx_cnt
        mov     x11, #MOE_MAX_EXP
1:      ldr     w12, [x9], #4
        ldr     w13, [x10]
        add     w13, w13, w12
        str     w13, [x10], #4
        subs    x11, x11, #1
        b.ne    1b
9:      ret

// void me_wait(void): the GPU's groups of the layer are done; not after
// GD_LIMIT_S: a call of its driver does not return (gxdirect.s: gd_await). Leaf.
me_wait:
        ADR_L   x9, me_st
        ldr     x10, [x9, #ME_LAYER]
        cbz     x10, 9f
        mrs     x12, cntfrq_el0
        mov     x13, #GD_LIMIT_S
        mul     x12, x12, x13
        mrs     x13, cntvct_el0
        add     x12, x12, x13
        ADR_L   x10, me_run
1:      ldar    w11, [x10]
        cbz     w11, 2f
        yield
        mrs     x13, cntvct_el0
        cmp     x13, x12
        b.lo    1b
        b       gd_hang
2:      str     xzr, [x9, #ME_LAYER]
9:      ret

        .bss
        .balign 64
me_open: .skip 64                               // u32: 1 the GPU's thread may take groups
me_busy: .skip 64                               // u32: 1 it looks at the list
me_run: .skip 64                                // u32: its batches that are not done
me_next: .skip 64                               // the list's groups that it has
me_st:  .skip ME_SZ
me_q0:  .skip 8                                 // the first row of me_rest_item
me_dn:  .skip 4 * MOE_MAX_EXP                   // pairs of each expert that ran
me_first: .skip 4 * ME_K                        // where the groups of a key begin
