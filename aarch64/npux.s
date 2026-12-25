// ============================================================================
// npux.s — the experts with the most tokens of a prompt on the NPU, AArch64.
//
// A prompt's tokens choose their experts unevenly: of 556 tokens a fifth of a
// layer's experts can have most of the pairs (token, expert). For such an
// expert the threads repeat the same matmuls token after token while the NPU,
// between the matmuls of the passes, is idle; but its weights would take 6.3
// MB in fp16, all experts 64 GB. So they are converted as they are needed:
// the threads turn an expert's rows into the NPU's fp16 (nx_conv_*) in a
// buffer that the next experts use again, the NPU runs gate/up and down over
// all its tokens, and the threads, meanwhile, the experts with few tokens
// (moe.s: moe_own_item).
//
// nx_select chooses the experts by the numbers of their tokens alone, so the
// outputs do not depend on the time anything takes. A unit is an expert and at
// most NX_T of its tokens; a round three units, one for each core of the NPU
// (which then reads the unit's input once).
//
// The conversion is what the NPU waits for. But a prompt of more than one pass
// knows most of a layer's hot experts after the first pass: its other tokens
// mostly choose the same ones. So nx_plan makes the choice from that pass's
// tokens, for as many experts as there is time for, and the side threads
// convert their weights into places of their own while the other passes run
// (nx_ahead). What is not ready when the experts start is converted then, as
// that of the experts that the plan did not have; a prompt gives the same
// outputs either way.
//
// Step j of a layer:
//   prepare (while job j - 1 runs): the inputs and gate/up's weights of round
//     j, down's weights of round j - 1;
//   finish (when job j - 1 is done): SwiGLU of round j - 1 into down's input,
//     down's outputs of round j - 2 into buf_my, as moe_own_item leaves them;
//   job j: gate/up of round j and down of round j - 1.
// Every thread runs nx_work until the last step is done: it takes the next
// item of these lists, or else a group of the other experts. Side threads
// (threads.s), on A55 cores, prepare first: the conversion is bound by the
// memory, which they use nearly as well; the others leave that to them as long
// as they have groups to run. Before such a group a side thread converts the
// next layer's dense weights (npu.s: npu_ring_bg), for the same reason. If the
// NPU fails, the threads run its experts.
// ============================================================================
        .include "constants.s"

        .text
        .global nx_init, nx_bytes, nx_select, nx_run, nx_sel, nx_go, nx_ready
        .global nx_fewer
        .global nx_plan, nx_ahead, nx_hf, nx_half, nx_half_item
        .global nx_planned, nx_slot, nx_cnt
        .global nx_cold                         // (gxdirect.s)

        .equ NX_T,      352                     // tokens of a unit at most
        .equ NX_UMAX,   512                     // units of a layer
        .equ NX_CX,     4                       // items: a unit's input,
        .equ NX_CG,     16                      // its gate/up rows,
        .equ NX_CD,     8                       // its down rows,
        .equ NX_CT,     4                       // SwiGLU, its outputs
        .equ NX_ITEMS,  (NX_CG + NX_CD)         // the items of an expert's weights
        .ifndef NX_L
        .equ NX_L,      48                      // experts converted ahead at most
        .endif
        // nx_u: a unit's first pair, their number (u16), its expert (u16), K'
        .equ NXU_KP,    8                       // of gate/up (u32); its weights are
        .equ NXU_SLOT,  12                      // there: their place + 1, else 0
        .equ NXU_SZ,    16

        // nx_st
        .equ NXS_ON,    0                       // 1: the buffer is there
        .equ NXS_WG,    8                       // bytes of a unit's gate/up,
        .equ NXS_WD,    16                      // down,
        .equ NXS_XB,    24                      // input,
        .equ NXS_GB,    32                      // gate/up outputs,
        .equ NXS_IB,    40                      // down input,
        .equ NXS_OB,    48                      // down outputs
        .equ NXS_OD,    56                      // where the areas begin: down's
        .equ NXS_OX,    64                      // weights (gate/up's at 0), the
        .equ NXS_OG,    72                      // inputs, ... in this order; two
        .equ NXS_OI,    80                      // rounds of the first three, one
        .equ NXS_OO,    88                      // of the others, three units each
        .equ NXS_T,     96                      // tokens of a unit at most
        .equ NXS_LIST,  104                     // the layer's pairs (buf_mgrp)
        .equ NXS_H,     112                     // units,
        .equ NXS_R,     120                     // rounds
        .equ NXS_J,     128                     // the step
        .equ NXS_PR,    136                     // prepare: items, next, done
        .equ NXS_PO,    160                     // finish: the same
        .equ NXS_POPEN, 184                     // 1: the step's job before is done
        .equ NXS_INFL,  192                     // 1: a job runs
        .equ NXS_FIN,   200                     // 1: all done
        .equ NXS_ERR,   208                     // 1: the NPU failed
        .equ NXS_CGU,   216                     // the conversions of the layer's
        .equ NXS_CDN,   224                     // types
        .equ NXS_SIDE,  232                     // groups left for a side thread to
        .equ NXS_OL,    240                     // take one; the weights converted
        .equ NXS_LN,    248                     // ahead, places there
        .equ NXS_PL,    256                     // the layer of the plan + 1 (0: none)
        .equ NXS_PD,    264                     // the items its threads have taken
        .equ NXS_LC,    272                     // places that the plan may have now
        .equ NXS_PAIR,  280                     // the layer's NXC_PAIR (nx_worth)
        .equ NXS_SZ,    320
        // nx_cost: us of the threads together for a pair of a token and an
        .equ NXC_PAIR,  0                       // expert,
        .equ NXC_EXP,   4                       // for an expert at least (its
        .equ NXC_NEED,  8                       // weights from memory); for experts
        .equ NXC_AHEAD, 24                      // converted as needed, and ahead:
        .equ NXC_UNIT,  0                       //   of the NPU for a unit,
        .equ NXC_NPAIR, 4                       //   for a pair of it; the least
        .equ NXC_MIN,   8                       //   tokens of an expert there; of
        .equ NXC_MEM,   12                      //   the memory for a unit
        // items: kind | unit's core << 4 | part << 8 | round << 16
        .equ NXI_X,     1
        .equ NXI_G,     2
        .equ NXI_D,     3
        .equ NXI_S,     4
        .equ NXI_O,     5

// uint64 nx_bytes(void) -> x0: the bytes of the buffer (npu.s: npu_nx_alloc),
// 0 for models without experts or of other sizes: expert_dim a multiple of
// 256, dim a power of two. Fills in nx_st's sizes. Leaf.
nx_bytes:
        ADR_L   x9, g_ctx
        ADR_L   x10, nx_st
        str     xzr, [x10, #NXS_ON]
        ldr     x11, [x9, #CTX_IS_MOE]
        cbz     x11, 8f
        ldr     x11, [x9, #CTX_DIM]
        ldr     x12, [x9, #CTX_EXP_DIM]
        cbz     x12, 8f
        tst     x12, #255
        b.ne    8f
        sub     x13, x11, #1                    // (gate/up's K is cut in halves)
        tst     x11, x13
        b.ne    8f
        cmp     x11, #512
        b.lo    8f
        mov     x13, #NX_T                      // down's input in 12 banks of 32
        lsl     x14, x12, #6                    // KiB beside two groups of its
        mov     x9, #0x7fff                     // rows
        add     x14, x14, x9
        lsr     x14, x14, #15
        mov     x15, #12
        subs    x15, x15, x14
        b.ls    8f
        lsl     x15, x15, #14
        udiv    x15, x15, x12
        and     x15, x15, #~15
        cmp     x13, x15
        csel    x13, x13, x15, lo
        str     x13, [x10, #NXS_T]
        mul     x14, x11, x12
        lsl     x15, x14, #2                    // gate/up: 2 expert_dim rows
        lsl     x16, x14, #1
        stp     x15, x16, [x10, #NXS_WG]
        mul     x17, x13, x11
        lsl     x17, x17, #1                    // T rows of dim
        mul     x14, x13, x12
        lsl     x14, x14, #1                    // of expert_dim
        lsl     x9, x14, #1
        stp     x17, x9, [x10, #NXS_XB]
        stp     x14, x17, [x10, #NXS_IB]
        add     x15, x15, x15, lsl #1           // three units,
        add     x16, x16, x16, lsl #1
        add     x17, x17, x17, lsl #1
        add     x9, x9, x9, lsl #1
        add     x14, x14, x14, lsl #1
        lsl     x0, x15, #1                     // two rounds
        str     x0, [x10, #NXS_OD]
        add     x0, x0, x16, lsl #1
        str     x0, [x10, #NXS_OX]
        add     x0, x0, x17, lsl #1
        str     x0, [x10, #NXS_OG]
        add     x0, x0, x9
        str     x0, [x10, #NXS_OI]
        add     x0, x0, x14
        str     x0, [x10, #NXS_OO]
        add     x0, x0, x17
        ADR_L   x9, tp_n_side                   // and those converted ahead (by
        ldr     x9, [x9]                        // the side threads)
        cmp     x9, #0
        mov     x9, #NX_L
        csel    x9, x9, xzr, ne
        stp     x0, x9, [x10, #NXS_OL]
        ldp     x15, x16, [x10, #NXS_WG]
        add     x15, x15, x16
        madd    x0, x15, x9, x0
        ret
8:      mov     x0, #0
        ret

// void nx_init(uint64 on x0): the buffer is there (1) or not (0: no thread
// writes into it any more).
nx_init:
        ADR_L   x9, nx_st
        str     x0, [x9, #NXS_ON]
        cbz     x0, nx_still
        ret

// uint64 nx_fewer(void) -> x10: the bytes of the buffer without places for
// weights converted ahead; from now on it has none. Leaf, x9.
nx_fewer:
        ADR_L   x9, nx_st
        str     xzr, [x9, #NXS_LN]
        ldr     x10, [x9, #NXS_OL]
        ret

// uint64 nx_ready(void) -> 1: experts of a prompt whose passes run on the NPU
// go there: the buffer is there, and the pool runs the others of every layer
// as nx_select needs it (mo_open: four A76, these kinds of weights). x9-x14.
nx_ready:
        ADR_L   x9, nx_st
        ldr     x0, [x9, #NXS_ON]
        cbz     x0, 9f
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_N_LAYERS]
1:      sub     x19, x19, #1
        mov     x0, x19
        bl      mo_open
        cbz     x0, 2f
        cbnz    x19, 1b
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
9:      ret

// NX_KP t, k, kp: K of a part of k values for t tokens: k, or its half, or its
// quarter .., the largest whose inputs leave two groups of the weights room in
// the 12 banks of 32 KiB of a core. Clobbers x16, x17
        .macro  NX_KP t, k, kp
        mov     \kp, \k
885:    mul     x16, \t, \kp
        add     x16, x16, #0x3, lsl #12         // (t kp + 2^14 - 1) >> 14
        add     x16, x16, #0xfff
        lsr     x16, x16, #14
        lsl     x17, \kp, #6                    // two groups of 16 rows
        add     x17, x17, #0x7, lsl #12
        add     x17, x17, #0xfff
        add     x16, x16, x17, lsr #15
        cmp     x16, #12
        b.ls    886f
        lsr     \kp, \kp, #1
        b       885b
886:
        .endm

// uint64 nx_worth(uint64 layer x0) -> x0: NXS_PAIR, what a pair of the layer
// costs without the NPU: 0 where all of them are for the GPU and the threads
// (gd_own). Leaf but for that, x9, x10.
nx_worth:
        stp     x29, x30, [sp, #-16]!
        bl      gd_own
        ADR_L   x9, nx_cost
        ldr     w10, [x9, #NXC_PAIR]
        cmp     x0, #0
        csel    x10, x10, xzr, eq
        ADR_L   x9, nx_st
        str     x10, [x9, #NXS_PAIR]
        mov     x0, x10
        ldp     x29, x30, [sp], #16
        ret

// nx_open: what nx_select and nx_plan have in common, with the experts' tokens
// in nx_cnt: x19 = nx_st, x20 = experts, x21 = nx_cnt, x22 = nx_slot, x24, x26 =
// the threads' and the memory's time with all experts on the threads, x25 (the
// NPU's), x27 (units or places) = 0. Leaf.
nx_open:
        ADR_L   x19, nx_st
        ADR_L   x9, g_ctx
        ldr     x20, [x9, #CTX_N_EXP]
        ADR_L   x21, nx_cnt
        ADR_L   x22, nx_slot
        ADR_L   x9, nx_cost
        ldr     w10, [x9, #NXC_EXP]
        ldr     w9, [x19, #NXS_PAIR]
        mov     x24, #0
        mov     x25, #0
        mov     x26, #0
        mov     x27, #0
        mov     x11, #0
1:      ldr     w12, [x21, x11, lsl #2]
        cbz     w12, 2f
        mul     w12, w12, w9
        cmp     w12, w10
        csel    w12, w12, w10, hi
        add     x24, x24, x12
        add     x26, x26, x10
2:      add     x11, x11, #1
        cmp     x11, x20
        b.lo    1b
        ret

// void nx_pick(uint64 how x0): experts for the NPU by falling numbers of tokens
// (nx_cnt, 0 for those taken): how 0 those without a place, converted as they
// are needed, 1 those with one, 2 any, for a place (nx_plan); as long as by
// nx_cost both the NPU's units and all that the layer reads and writes in
// memory (weights are written and read again in fp16) take no longer than the
// threads with the experts left to them. how 0, 1: their units into nx_u, and
// nx_sel. x19-x22, x24-x27 of nx_open, x28 = the first pair of each expert.
// Leaf.
nx_pick:
        ADR_L   x23, nx_cost + NXC_NEED
        cbz     x0, .Lnp_next
        add     x23, x23, #(NXC_AHEAD - NXC_NEED)
.Lnp_next:
        mov     x9, #0                          // the most tokens, the first
        mov     x10, #0                         // expert with them
        cmp     x0, #1
        cset    w17, eq
        mov     x11, #0
1:      ldrb    w13, [x22, x11]
        ldr     w12, [x21, x11, lsl #2]
        cmp     w13, #0
        cset    w13, ne
        cmp     w13, w17
        csel    w12, w12, wzr, eq
        cmp     w12, w9
        csel    x9, x12, x9, hi
        csel    x10, x11, x10, hi
        add     x11, x11, #1
        cmp     x11, x20
        b.lo    1b
        cbz     x9, 9f
        ldr     w12, [x23, #NXC_MIN]
        cmp     x9, x12
        b.lo    9f
        ldr     x11, [x19, #NXS_T]              // tokens of a unit at most
        cmp     x0, #1
        b.ne    2f
        ldrb    w12, [x22, x10]                 // with the K' of its place
        ADR_L   x13, nx_pk - 2
        ldrh    w8, [x13, x12, lsl #1]
        lsl     x13, x8, #6
        add     x13, x13, #0x7, lsl #12
        add     x13, x13, #0xfff
        lsr     x13, x13, #15                   // (NX_KP)
        mov     x14, #12
        sub     x14, x14, x13
        lsl     x14, x14, #14
        udiv    x14, x14, x8
        and     x14, x14, #~3
        cmp     x14, x11
        csel    x11, x14, x11, lo
2:      add     x12, x9, x11
        sub     x12, x12, #1
        udiv    x12, x12, x11                   // its units
        ldp     w14, w15, [x23, #NXC_UNIT]
        madd    x13, x12, x14, x25
        madd    x13, x9, x15, x13               // the NPU's time with it
        cmp     x13, x24
        b.hi    9f
        ldr     w14, [x23, #NXC_MEM]
        madd    x14, x12, x14, x26              // the memory's
        cmp     x14, x24
        b.hi    9f
        cmp     x0, #2
        b.eq    3f
        add     x15, x27, x12
        cmp     x15, #NX_UMAX
        b.hi    9f
        b       4f
3:      ldr     x15, [x19, #NXS_LC]
        cmp     x27, x15
        b.hs    9f
4:      mov     x25, x13
        mov     x26, x14
        ADR_L   x13, nx_cost
        ldr     w14, [x13, #NXC_EXP]
        ldr     w13, [x19, #NXS_PAIR]
        mul     w13, w13, w9
        cmp     w13, w14
        csel    w13, w13, w14, hi
        sub     x24, x24, x13
        str     wzr, [x21, x10, lsl #2]
        cmp     x0, #2
        b.eq    7f
        ADR_L   x13, nx_sel
        mov     w14, #1
        strb    w14, [x13, x10]
        ldrb    w7, [x22, x10]                  // its place + 1, or 0
        ldr     w6, [x28, x10, lsl #2]          // its first pair
        udiv    x13, x9, x12                    // pairs of a unit, the first x14
        msub    x14, x13, x12, x9               // of them one more
        ADR_L   x15, nx_u
        add     x15, x15, x27, lsl #4
        .if     NXU_SZ != 16
        .error  "nx_pick: a unit of 16 bytes"
        .endif
        add     x27, x27, x12
5:      cmp     x14, #0
        cinc    x5, x13, ne
        csetm   x4, ne
        add     x14, x14, x4
        cbnz    w7, 6f
        add     x3, x5, #3                      // K' for its tokens
        and     x3, x3, #~3
        ADR_L   x4, g_ctx
        ldr     x4, [x4, #CTX_DIM]
        NX_KP   x3, x4, x8
6:      orr     x4, x6, x5, lsl #32
        orr     x4, x4, x10, lsl #48
        orr     x3, x8, x7, lsl #32
        stp     x4, x3, [x15], #NXU_SZ
        add     x6, x6, x5
        subs    x12, x12, #1
        b.ne    5b
        b       .Lnp_next
7:      add     x27, x27, #1                    // a place, its expert, and K' for
        strb    w27, [x22, x10]                 // an eighth more tokens than here
        ADR_L   x13, nx_pe - 2
        strh    w10, [x13, x27, lsl #1]
        add     x13, x9, x12
        sub     x13, x13, #1
        udiv    x13, x13, x12
        add     x13, x13, x13, lsr #3
        add     x13, x13, #3
        and     x13, x13, #~3
        cmp     x13, x11
        csel    x13, x13, x11, lo
        ADR_L   x14, g_ctx
        ldr     x14, [x14, #CTX_DIM]
        NX_KP   x13, x14, x15
        ADR_L   x13, nx_pk - 2
        strh    w15, [x13, x27, lsl #1]
        b       .Lnp_next
9:      ret

// void nx_types(uint64 layer x0): the conversions of the layer's types. Leaf.
nx_types:
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_MOE_TAB]
        add     x9, x9, x0, lsl #5
        ldr     w10, [x9, #MOE_TAB_TGU]
        ldr     w11, [x9, #MOE_TAB_TDOWN]
        ADR_L   x9, nx_convs - 16               // (types from 2 on)
        ldr     x10, [x9, x10, lsl #3]
        ldr     x11, [x9, x11, lsl #3]
        ADR_L   x9, nx_st
        stp     x10, x11, [x9, #NXS_CGU]
        ret

        .macro  NX_SAVE
        stp     x29, x30, [sp, #-128]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        .endm
        .macro  NX_REST
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        .endm

// uint64 nx_select(const uint32 *start x0, uint32 *list x1, uint64 layer x2)
// -> x0: 1 when experts of the layer go to the NPU: nx_sel[e] = 1 for those,
// their units in nx_u: first the experts of the layer's plan, then others, as
// nx_pick chooses them; those whose weights are there at the front.
nx_select:
        ADR_L   x3, nx_st
        ldr     x9, [x3, #NXS_ON]
        cbnz    x9, 1f
        mov     x0, #0
        ret
1:      NX_SAVE
        mov     x28, x0
        str     x1, [x3, #NXS_LIST]
        str     x2, [sp, #96]
        bl      nx_close                        // the plan's list ends
        ldr     x0, [sp, #96]
        bl      nx_types
        ldr     x0, [sp, #96]
        bl      nx_worth
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_N_EXP]
        ADR_L   x10, nx_cnt
        ADR_L   x11, nx_sel
        mov     x12, #0
        ldr     w13, [x28]
2:      strb    wzr, [x11, x12]
        add     x12, x12, #1
        ldr     w14, [x28, x12, lsl #2]
        sub     w13, w14, w13
        str     w13, [x10], #4                  // the experts' tokens
        mov     w13, w14
        cmp     x12, x9
        b.lo    2b
        ldr     x0, [sp, #96]                   // and those that ran before
        bl      me_counts                       // (early.s): then the plan's
        str     x0, [sp, #104]                  // experts are all it may have
        bl      nx_open
        ldr     x9, [x19, #NXS_PL]
        ldr     x10, [sp, #96]
        add     x10, x10, #1
        cmp     x9, x10
        b.ne    3f
        mov     x0, #1
        bl      nx_pick
        b       4f
3:      bl      nx_noslot                       // (another layer's plan)
4:      ldr     x0, [sp, #104]
        cbnz    x0, 41f
        bl      nx_pick
41:     bl      nx_noslot
        str     xzr, [x19, #NXS_PL]
        cbz     x27, 9f
        str     x27, [x19, #NXS_H]
        add     x9, x27, #2
        mov     x10, #3
        udiv    x9, x9, x10
        str     x9, [x19, #NXS_R]
        ADR_L   x9, nx_u                        // whose weights are there?
        ADR_L   x10, nx_sdone - 4
        mov     x11, x27
        mov     x14, #0
5:      ldr     w12, [x9, #NXU_SLOT]
        cbz     w12, 6f
        add     x13, x10, x12, lsl #2
        ldar    w13, [x13]
        cmp     w13, #NX_ITEMS
        csel    w12, w12, wzr, eq
        cinc    x14, x14, eq
        str     w12, [x9, #NXU_SLOT]
6:      add     x9, x9, #NXU_SZ
        subs    x11, x11, #1
        b.ne    5b
        cbz     x14, 8f
        ADR_L   x10, nx_v                       // those first
        add     x11, x10, x14, lsl #4           // the others
        ADR_L   x9, nx_u
        mov     x12, x27
7:      ldp     x13, x14, [x9], #NXU_SZ
        lsr     x15, x14, #32
        cbz     x15, 71f
        stp     x13, x14, [x10], #NXU_SZ
        b       72f
71:     stp     x13, x14, [x11], #NXU_SZ
72:     subs    x12, x12, #1
        b.ne    7b
        ADR_L   x9, nx_u
        ADR_L   x10, nx_v
        mov     x12, x27
73:     ldp     x13, x14, [x10], #NXU_SZ
        stp     x13, x14, [x9], #NXU_SZ
        subs    x12, x12, #1
        b.ne    73b
8:      mov     x0, #1
        b       91f
9:      mov     x0, #0
91:     NX_REST
        ret

// nx_noslot: no expert has a place (x20, x22 of nx_open). Leaf.
nx_noslot:
        mov     x9, #0
1:      strb    wzr, [x22, x9]
        add     x9, x9, #1
        cmp     x9, x20
        b.lo    1b
        ret

// void nx_plan(uint64 layer x0, uint64 row x1, uint64 seen x2, uint64 all x3):
// after a pass of a prompt that is not the layer's last: the choices of the
// layer's first tokens so far, seen of all (rows of buf_msel from row on), as
// if the others chose alike: nx_pick's experts for them get a place each, and
// the side threads their weights to convert (nx_ahead). A layer's first plan
// stays; none with the GPU's experts, or when the threads do not run groups of
// an expert's tokens (mo_open). As many as the side threads can convert while
// the other passes run: a place for NX_LT tokens to come. In a layer whose
// experts are the GPU's (gd_own) a plan has no places: it tells early.s and
// nx_select that groups of all of them may run ahead there.
        .equ NX_LT,     12
nx_plan:
        ADR_L   x9, nx_st
        ldp     x10, x11, [x9, #NXS_LN]
        ldr     x9, [x9, #NXS_ON]
        cbz     x9, 1f
        add     x9, x0, #1
        cmp     x9, x11
        b.eq    1f
        ADR_L   x9, gx_on
        ldr     x9, [x9]
        cbnz    x9, 1f
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        bl      gd_own                          // (no places: neither the memory
        mov     x9, x0                          // for them nor side threads, or
        ldp     x0, x1, [sp, #16]               // the results would hang on both)
        ldp     x29, x30, [sp], #32
        cbnz    x9, 2f
        ADR_L   x9, nx_st
        ldr     x9, [x9, #NXS_LN]
        cbz     x9, 1f
        ADR_L   x9, tp_n_side                   // (who would convert them)
        ldr     x9, [x9]
        cbnz    x9, 2f
1:      ret
        .if     NXS_PL != NXS_LN + 8
        .error  "nx_plan: LN, PL"
        .endif
2:      NX_SAVE
        stp     x0, x1, [sp, #96]
        stp     x2, x3, [sp, #112]
        bl      nx_still
        ADR_L   x19, nx_st
        str     xzr, [x19, #NXS_PL]
        ldr     x0, [sp, #96]
        bl      mo_open
        cbz     x0, 9f
        ldr     x0, [sp, #96]
        bl      nx_worth
        cbz     x0, 81f
        ldr     x9, [x19, #NXS_LN]
        cbz     x9, 81f
        ADR_L   x9, tp_n_side
        ldr     x9, [x9]
        cbz     x9, 81f
        ldr     x0, [sp, #96]
        bl      nx_types
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_N_EXP]
        ldr     x11, [x9, #CTX_N_USED]
        ldr     x12, [x9, #CTX_BUF_MSEL]
        ldp     x13, x14, [sp, #104]            // row, seen
        add     x12, x12, x13, lsl #6
        ADR_L   x13, nx_cnt
        mov     x15, #0
5:      str     wzr, [x13, x15, lsl #2]
        add     x15, x15, #1
        cmp     x15, x10
        b.lo    5b
6:      mov     x15, #0
61:     ldr     w16, [x12, x15, lsl #2]
        ldr     w17, [x13, x16, lsl #2]
        add     w17, w17, #1
        str     w17, [x13, x16, lsl #2]
        add     x15, x15, #1
        cmp     x15, x11
        b.lo    61b
        add     x12, x12, #64
        subs    x14, x14, #1
        b.ne    6b
        ldp     x11, x12, [sp, #112]            // seen, all
        mov     x15, #0
7:      ldr     w16, [x13, x15, lsl #2]
        madd    x16, x16, x12, x11
        sub     x16, x16, #1
        udiv    x16, x16, x11
        str     w16, [x13, x15, lsl #2]
        add     x15, x15, #1
        cmp     x15, x10
        b.lo    7b
        bl      nx_open
        bl      nx_noslot
        ldp     x9, x10, [sp, #112]             // seen, all
        sub     x9, x10, x9
        mov     x10, #NX_LT
        udiv    x9, x9, x10
        ldr     x10, [x19, #NXS_LN]
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [x19, #NXS_LC]
        mov     x0, #2
        bl      nx_pick
        cbnz    x27, 71f
        ldr     x0, [sp, #96]                   // none is worth a place: groups
        bl      gd_own                          // may run ahead on the GPU all
        cbz     x0, 9f                          // the same
        b       82f
71:     ADR_L   x9, nx_sdone
        mov     x10, #0
8:      str     wzr, [x9, x10, lsl #2]
        add     x10, x10, #1
        cmp     x10, x27
        b.lo    8b
        ldr     x9, [sp, #96]
        add     x9, x9, #1
        str     x9, [x19, #NXS_PL]
        mov     x9, #NX_ITEMS
        mul     x9, x9, x27
        ADR_L   x10, nx_pclaim
        ldr     x11, [x10]
        lsr     x11, x11, #48
        add     x11, x11, #1                    // the list's number
        lsl     x11, x11, #48
        orr     x11, x11, x9, lsl #24
        stlr    x11, [x10]
        bl      tp_side_kick
        b       9f
81:     bl      nx_open                         // a plan without places
        bl      nx_noslot
82:     ldr     x9, [sp, #96]
        add     x9, x9, #1
        str     x9, [x19, #NXS_PL]
9:      NX_REST
        ret

// uint64 nx_planned(uint64 layer x0) -> 1: nx_plan gave experts of the layer a
// place. Leaf, x9.
nx_planned:
        ADR_L   x9, nx_st
        ldr     x9, [x9, #NXS_PL]
        add     x0, x0, #1
        cmp     x0, x9
        cset    x0, eq
        ret

// void nx_still(void): the plan's list closed (that of a prompt that ended may
// be open), and no thread at an item of it any more. Leaf but for nx_close.
nx_still:
        stp     x29, x30, [sp, #-16]!
        bl      nx_close
        ADR_L   x9, nx_st
        ldr     x11, [x9, #NXS_PD]
        str     xzr, [x9, #NXS_PD]
        ADR_L   x10, nx_pdone
1:      ldar    x12, [x10]
        cmp     x12, x11
        b.hs    2f
        yield
        b       1b
2:      str     xzr, [x10]
        ldp     x29, x30, [sp], #16
        ret

// void nx_close(void): no more items of the plan's list, NXS_PD: how many were
// taken. Leaf.
nx_close:
        ADR_L   x9, nx_pclaim
        ldar    x2, [x9]
1:      ubfx    x4, x2, #24, #24
        cbz     x4, 2f                          // none
        and     x3, x2, #0xFFFFFF
        bic     x5, x2, #0xFFFFFFFFFFFF
        mov     x6, x2
        casal   x6, x5, [x9]
        cmp     x6, x2
        mov     x2, x6
        b.ne    1b
        ADR_L   x9, nx_st
        str     x3, [x9, #NXS_PD]
2:      ret

// uint64 nx_ahead(void) -> 1 when it converted an item of the plan's list, 0
// when none is left (npu.s: npu_bg, what a side thread does between jobs).
// The claim word: the list's number, its items, the next one.
nx_ahead:
        ADR_L   x9, nx_pclaim
        ldar    x2, [x9]
1:      and     x3, x2, #0xFFFFFF
        ubfx    x4, x2, #24, #24
        cmp     x3, x4
        b.hs    8f
        add     x5, x2, #1
        mov     x6, x2
        casal   x6, x5, [x9]
        cmp     x6, x2
        mov     x2, x6
        b.ne    1b
        stp     x29, x30, [sp, #-32]!
        mov     x4, #NX_ITEMS
        udiv    x7, x3, x4                      // the place
        msub    x4, x7, x4, x3                  // the item
        str     x7, [sp, #16]
        ADR_L   x9, nx_pe
        ldrh    w15, [x9, x7, lsl #1]
        ADR_L   x9, nx_pk
        ldrh    w13, [x9, x7, lsl #1]
        ADR_L   x9, nx_st
        ldp     x10, x11, [x9, #NXS_WG]
        ldr     x1, [x9, #NXS_OL]
        add     x11, x11, x10
        madd    x1, x7, x11, x1
        subs    x5, x4, #NX_CG
        b.hs    2f
        bl      nx_gconv
        b       3f
2:      mov     x4, x5
        add     x1, x1, x10
        bl      nx_dconv
3:      ldr     x7, [sp, #16]
        ADR_L   x9, nx_sdone
        add     x9, x9, x7, lsl #2
        mov     w10, #1
        ldaddal w10, w11, [x9]                  // after its lines (their DSB)
        ADR_L   x9, nx_pdone
        ldaddal x10, x11, [x9]
        ldp     x29, x30, [sp], #32
        mov     x0, #1
        ret
8:      mov     x0, #0
        ret

// nx_nu r, rd: the units of round r (r below 0: a large number), 0 outside.
// x9 = nx_st; clobbers x16
        .macro  NX_NU r, rd
        ldr     \rd, [x9, #NXS_H]
        add     x16, \r, \r, lsl #1
        subs    \rd, \rd, x16
        csel    \rd, \rd, xzr, hi
        ldr     x16, [x9, #NXS_R]
        cmp     \r, x16
        csel    \rd, \rd, xzr, lo
        mov     x16, #3
        cmp     \rd, x16
        csel    \rd, \rd, x16, lo
        .endm

// void nx_lists(void): the items of step J. x9 = nx_st; clobbers x10-x17
nx_lists:
        ldr     x10, [x9, #NXS_J]
        NX_NU   x10, x11                        // rounds J, J - 1, J - 2
        sub     x10, x10, #1
        NX_NU   x10, x12
        sub     x10, x10, #1
        NX_NU   x10, x13
        mov     x14, #(NX_CX + NX_CG)
        mul     x11, x11, x14
        add     x11, x11, x12, lsl #3
        .if     NX_CD != 8 || NX_CT != 4
        .error  "nx_lists: the parts"
        .endif
        stp     x11, xzr, [x9, #NXS_PR]
        str     xzr, [x9, #(NXS_PR + 16)]
        add     x12, x12, x13
        lsl     x12, x12, #2
        stp     x12, xzr, [x9, #NXS_PO]
        str     xzr, [x9, #(NXS_PO + 16)]
        str     xzr, [x9, #NXS_POPEN]
        ret

// int nx_run(uint64 groups x0, uint64 n x1) -> 0, 1 when the NPU failed (its
// experts not done): the units of nx_select on the NPU and the groups of
// mo_order for the other experts of a layer of n tokens by the pool and the
// side threads. A failed job ends the NPU's part in the experts for good
// (nx_init), with a line about it.
nx_run:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, nx_cold
        str     x0, [x9]
        ADR_L   x9, nx_st
        mov     x10, #16                        // (moe.s: MO_SIDE, MO_SIDE_B)
        mov     x11, #-1
        lsr     x11, x11, #1
        cmp     x1, #128
        csel    x10, x10, x11, hs
        str     x10, [x9, #NXS_SIDE]
        str     xzr, [x9, #NXS_J]
        str     xzr, [x9, #NXS_INFL]
        str     xzr, [x9, #NXS_FIN]
        str     xzr, [x9, #NXS_ERR]
        bl      nx_lists
        bl      gd_post                         // the GPU's part (gxdirect.s)
        ADR_L   x0, nx_work
        ADR_L   x1, tp_n_sum
        ldr     x1, [x1]
        mov     x2, #1
        bl      tp_for_side
        ADR_L   x9, nx_st
        ldr     x0, [x9, #NXS_ERR]
        cbz     x0, 1f
        str     xzr, [x9, #NXS_ON]
        mov     x0, #2
        ADR_L   x1, msg_nx_err
        bl      write_cstr
        mov     x0, #1
1:      ldp     x29, x30, [sp], #16
        ret
        .section .rodata
msg_nx_err: .asciz "[asm-llm] npu    : a job of the experts failed: from now on they stay on the threads\n"
        .text

// the lock of nx_st: x9 = nx_st after NX_GET; w10, w11 clobbered
        .macro  NX_GET
        ADR_L   x9, nx_lock
        mov     w10, #1
881:    swpa    w10, w11, [x9]
        cbz     w11, 883f
882:    yield
        ldr     w11, [x9]
        cbnz    w11, 882b
        b       881b
883:    ADR_L   x9, nx_st
        .endm
        .macro  NX_PUT
        ADR_L   x10, nx_lock
        stlr    wzr, [x10]
        .endm

// int64 nx_take(uint64 which x0) -> x0: an item of the step, 0: none now, -1:
// all done; which: 1 of its finish, 2 of its prepare, 3 of both (the first
// first)
nx_take:
        NX_GET
        ldr     x10, [x9, #NXS_FIN]
        cbnz    x10, 8f
        ldr     x10, [x9, #NXS_POPEN]
        cbnz    x10, 2f
        ldr     x10, [x9, #NXS_INFL]
        cbz     x10, 1f
        ADR_L   x11, npu_hgen
        ldr     w11, [x11]
        ADR_L   x12, npu_hdone
        ldar    w12, [x12]
        cmp     w11, w12
        b.ne    3f                              // the job still runs
        str     xzr, [x9, #NXS_INFL]
        ADR_L   x11, npu_hres
        ldr     x11, [x11]
        cbz     x11, 1f
        mov     x10, #1
        str     x10, [x9, #NXS_ERR]
        str     x10, [x9, #NXS_FIN]
        b       8f
1:      mov     x10, #1
        str     x10, [x9, #NXS_POPEN]
2:      tbz     x0, #0, 3f
        ldp     x10, x11, [x9, #NXS_PO]
        cmp     x11, x10
        b.hs    3f
        add     x10, x11, #1
        str     x10, [x9, #(NXS_PO + 8)]
        ldr     x12, [x9, #NXS_J]
        sub     x12, x12, #1
        NX_NU   x12, x13
        mov     x0, #NXI_S                      // SwiGLU of round J - 1
        subs    x14, x11, x13, lsl #2
        b.lo    21f
        mov     x11, x14
        sub     x12, x12, #1
        mov     x0, #NXI_O                      // the outputs of round J - 2
21:     lsr     x13, x11, #2
        and     x11, x11, #3
        b       7f
3:      tbz     x0, #1, 6f
        ldp     x10, x11, [x9, #NXS_PR]
        cmp     x11, x10
        b.hs    6f
        add     x10, x11, #1
        str     x10, [x9, #(NXS_PR + 8)]
        ldr     x12, [x9, #NXS_J]
        NX_NU   x12, x13
        mov     x14, #(NX_CX + NX_CG)
        mul     x13, x13, x14
        subs    x15, x11, x13
        b.hs    31f
        udiv    x13, x11, x14                   // round J: input, gate/up
        msub    x11, x13, x14, x11
        mov     x0, #NXI_X
        subs    x14, x11, #NX_CX
        b.lo    7f
        mov     x11, x14
        mov     x0, #NXI_G
        b       7f
31:     sub     x12, x12, #1                    // round J - 1: down
        lsr     x13, x15, #3
        and     x11, x15, #7
        mov     x0, #NXI_D
        b       7f
6:      mov     x0, #0
        b       9f
7:      orr     x0, x0, x13, lsl #4
        orr     x0, x0, x11, lsl #8
        orr     x0, x0, x12, lsl #16
        b       9f
8:      mov     x0, #-1
9:      NX_PUT
        ret

// void nx_done(uint64 item x0): it is done; the last one of a step starts the
// step's job and opens the next step
nx_done:
        stp     x29, x30, [sp, #-16]!
        and     x0, x0, #15
        NX_GET
        mov     x10, #(NXS_PR + 16)
        mov     x11, #(NXS_PO + 16)
        cmp     x0, #NXI_S
        csel    x10, x10, x11, lo
        ldr     x11, [x9, x10]
        add     x11, x11, #1
        str     x11, [x9, x10]
        ldr     x10, [x9, #NXS_POPEN]
        cbz     x10, 9f
        ldr     x10, [x9, #NXS_PR]
        ldr     x11, [x9, #(NXS_PR + 16)]
        cmp     x10, x11
        ldr     x10, [x9, #NXS_PO]
        ldr     x11, [x9, #(NXS_PO + 16)]
        ccmp    x10, x11, #0, eq
        b.ne    9f
        ldp     x10, x11, [x9, #NXS_R]
        cmp     x11, x10
        b.ls    1f
        mov     x10, #1
        str     x10, [x9, #NXS_FIN]
        b       9f
        .if     NXS_J != NXS_R + 8
        .error  "nx_done: R, J"
        .endif
1:      mov     x0, x11
        bl      nx_job
        ADR_L   x9, nx_st
        mov     x10, #1
        str     x10, [x9, #NXS_INFL]
        ldr     x10, [x9, #NXS_J]
        add     x10, x10, #1
        str     x10, [x9, #NXS_J]
        bl      nx_lists
9:      NX_PUT
        ldp     x29, x30, [sp], #16
        ret

// (x0, x1, x2) NX_UNIT r, c: x0 = the unit of round r on core c, x1 = its
// tokens up to a multiple of 4, x2 = r % 2 * 3 + c, its place in the areas of
// two rounds. x9 = nx_st kept; clobbers x16, x17
        .macro  NX_UNIT r, c
        .if     NXU_SZ != 16
        .error  "NX_UNIT: a unit of 16 bytes"
        .endif
        add     x16, \r, \r, lsl #1
        add     x16, x16, \c
        ADR_L   x17, nx_u
        add     x0, x17, x16, lsl #4
        ldrh    w1, [x0, #4]
        add     x1, x1, #3
        and     x1, x1, #~3
        and     x16, \r, #1
        add     x16, x16, x16, lsl #1
        add     x2, x16, \c
        .endm

// nx_wofs: x0, x2 = the unit and its place in the areas, as NX_UNIT leaves them
// -> x10, x11 = where its weights begin in the buffer, gate/up's and down's:
// there, or in its expert's place. x9 = nx_st; clobbers x12-x14. Leaf.
nx_wofs:
        ldp     x12, x13, [x9, #NXS_WG]
        ldr     x11, [x9, #NXS_OD]
        ldr     w14, [x0, #NXU_SLOT]
        mul     x10, x2, x12
        madd    x11, x2, x13, x11
        cbz     w14, 1f
        ldr     x10, [x9, #NXS_OL]
        sub     x14, x14, #1
        add     x13, x13, x12
        madd    x10, x14, x13, x10
        add     x11, x10, x12
1:      ret

// void nx_job(uint64 j x0): job j: on each core gate/up of its unit of round
// j, part by part of K, and down of its unit of round j - 1
nx_job:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0                         // j
        ADR_L   x20, g_ctx
        ADR_L   x9, npu_nxb
        ldr     w21, [x9, #16]                  // the buffer's address there
        bl      npu_xj_new
        mov     x22, #0                         // core
1:      mov     x28, #0                         // tasks
        ADR_L   x9, nx_st
        NX_NU   x19, x10
        cmp     x22, x10
        b.hs    3f
        NX_UNIT x19, x22
        mov     x23, x1                         // T
        mov     x24, x2
        ldr     x25, [x20, #CTX_DIM]
        ldr     w26, [x0, #NXU_KP]              // K'
        bl      nx_wofs
        str     x10, [sp, #96]
        mov     x27, #0                         // the part's first value
2:      ADR_L   x9, nx_st
        ldr     x10, [x9, #NXS_XB]              // input: planes of T * 16 bytes
        ldr     x11, [x9, #NXS_OX]
        madd    x4, x24, x10, x11
        mul     x10, x27, x23
        add     x4, x4, x10, lsl #1
        add     x4, x4, x21
        ldr     x3, [x20, #CTX_EXP_DIM]
        lsl     x3, x3, #1
        ldr     x5, [sp, #96]                   // its weights
        mul     x10, x27, x3
        add     x5, x5, x10, lsl #1
        add     x5, x5, x21
        ldr     x10, [x9, #NXS_GB]
        ldr     x11, [x9, #NXS_OG]
        madd    x6, x22, x10, x11
        add     x6, x6, x21
        cmp     x27, #0
        cset    x7, ne                          // a later part adds to the sums
        mov     x0, x22
        mov     x1, x23
        mov     x2, x26
        bl      npu_xj_add
        add     x28, x28, #1
        add     x27, x27, x26
        cmp     x27, x25
        b.lo    2b
3:      ADR_L   x9, nx_st
        sub     x10, x19, #1
        NX_NU   x10, x11
        cmp     x22, x11
        b.hs    4f
        NX_UNIT x10, x22
        bl      nx_wofs
        add     x5, x11, x21
        ldr     x10, [x9, #NXS_IB]
        ldr     x11, [x9, #NXS_OI]
        madd    x4, x22, x10, x11
        add     x4, x4, x21
        ldr     x10, [x9, #NXS_OB]
        ldr     x11, [x9, #NXS_OO]
        madd    x6, x22, x10, x11
        add     x6, x6, x21
        mov     x7, #0
        mov     x0, x22
        ldr     x2, [x20, #CTX_EXP_DIM]
        ldr     x3, [x20, #CTX_DIM]
        bl      npu_xj_add
        add     x28, x28, #1
4:      cbnz    x28, 5f
        ADR_L   x9, nx_st                       // a core without a unit: 4 rows
        ldr     x4, [x9, #NXS_OX]               // of nothing
        add     x4, x4, x21
        mov     x5, x21
        ldr     x10, [x9, #NXS_GB]
        ldr     x11, [x9, #NXS_OG]
        madd    x6, x22, x10, x11
        add     x6, x6, x21
        mov     x7, #0
        mov     x0, x22
        mov     x1, #4
        mov     x2, #32
        mov     x3, #32
        bl      npu_xj_add
5:      add     x22, x22, #1
        cmp     x22, #3
        b.lo    1b
        bl      npu_xj_go
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// void nx_work(uint64 i x0, uint64 variant x1): a thread's part of nx_run: the
// items of the steps and the groups of the other experts until all are done
nx_work:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x1
        ADR_L   x9, tp_n_side                   // an A76 beside side threads
        ldr     x9, [x9]                        // leaves the preparations to
        cmp     x9, #0                          // them while it has groups
        ccmp    x19, #0, #4, ne
        mov     x9, #3
        mov     x20, #1
        csel    x20, x9, x20, eq                // x20: what it takes first
1:      cbz     x20, 2f                         // (0: the steps are done)
        mov     x0, x20
        bl      nx_take
        tbnz    x0, #63, 7f
        cbnz    x0, 5f
2:      cbnz    x19, 22f                        // a side thread: the next layer's
        ADR_L   x10, nx_cold                    // dense weights, as long as there
        ldr     x9, [x10]                       // is something else to do here
        cmp     x9, #0
        ccmp    x20, #0, #0, le
        b.eq    22f
        bl      npu_ring_bg
        cbnz    x0, 1b
22:     ADR_L   x10, nx_cold                    // a group of the others
        ldr     x9, [x10]
        cmp     x9, #0
        b.le    4f
        cbnz    x19, 3f
        ADR_L   x11, nx_st                      // a side thread: if many are left
        ldr     x11, [x11, #NXS_SIDE]
        cmp     x9, x11
        b.lt    4f
3:      mov     x9, #-1
        ldadd   x9, x9, [x10]
        cmp     x9, #0
        b.le    4f
        mov     x0, #0
        mov     x1, x19
        bl      moe_own_item
        b       1b
4:      cbz     x20, 9f                         // nothing left
        cmp     x20, #3
        b.eq    6f
        mov     x0, #3                          // the preparations then
        bl      nx_take
        tbnz    x0, #63, 7f
        cbz     x0, 6f
5:      mov     x21, x0
        and     x9, x21, #15
        ubfx    x3, x21, #4, #4                 // core
        ubfx    x4, x21, #8, #8                 // part
        lsr     x5, x21, #16                    // round
        ADR_L   x10, nx_items
        ldr     x10, [x10, x9, lsl #3]
        blr     x10
        mov     x0, x21
        bl      nx_done
        b       1b
6:      mov     x9, #32                         // nothing now
61:     yield
        subs    x9, x9, #1
        b.ne    61b
        b       1b
7:      mov     x20, #0
        b       2b
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

        .section .rodata
        .balign 8
nx_items: .quad 0, nx_x_item, nx_g_item, nx_d_item, nx_s_item, nx_o_item
nx_convs: .quad nx_conv_q4k, nx_conv_iq4xs, nx_conv_q5k // by type - 2
        .data
        .balign 8
nx_cost:                                        // NXC_*, in us
        .word   22, 68
        .word   2500, 3, 40, 1700               // as needed
        .word   600, 3, 8, 260                  // ahead
        .text

// void nx_{x,g,d,s,o}_item(core x3, part x4, round x5): the items. x:
// part of NX_CX of a unit's input, the rows of buf_mbxb of its tokens (fp16:
// nx_half), four of them in a 64-byte line of each plane of 8 values
nx_x_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, g_ctx
        ADR_L   x9, nx_st
        NX_UNIT x5, x3
        bl      nx_part
        ldr     x10, [x9, #NXS_XB]
        ldr     x11, [x9, #NXS_OX]
        madd    x25, x2, x10, x11
        add     x25, x25, x26                   // its input
1:      cmp     x23, x24
        b.hs    9f
        mov     x0, x23
        bl      nx_quad
        ldr     x7, [x19, #CTX_BUF_MBXB]
        ldr     x8, [x19, #CTX_DIM]
        lsl     x9, x8, #2
        lsr     x3, x3, #4                      // their rows
        lsr     x4, x4, #4
        lsr     x5, x5, #4
        lsr     x6, x6, #4
        madd    x3, x3, x9, x7
        madd    x4, x4, x9, x7
        madd    x5, x5, x9, x7
        madd    x6, x6, x9, x7
        add     x0, x25, x23, lsl #4
        lsl     x1, x22, #4
        lsr     x2, x8, #5
        bl      nx_zip4
        add     x23, x23, #4
        b       1b
9:      dsb     sy
        b       nx_leave

// void nx_half_item(uint64 t x0): row t of buf_mbxb in fp16, in its first half.
// nx_half: the row at x0 of x1 values. Leaf.
nx_half_item:
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_DIM]
        ldr     x10, [x9, #CTX_BUF_MBXB]
        mul     x11, x0, x1
        add     x0, x10, x11, lsl #2
nx_half:
        mov     x2, x0
1:      ldp     q0, q1, [x0], #32
        ldp     q2, q3, [x0], #32
        fcvtn   v0.4h, v0.4s
        fcvtn2  v0.8h, v1.4s
        fcvtn   v2.4h, v2.4s
        fcvtn2  v2.8h, v3.4s
        stp     q0, q2, [x2], #32
        subs    x1, x1, #16
        b.ne    1b
        ret

// nx_part: for the items by tokens: x0, x1, x4 = the unit, its T, the part ->
// x20 its pairs, x21 their count, x22 = T, x23 .. x24 the part's tokens, x26
// the buffer. x2, x3, x9 kept
nx_part:
        ldr     x20, [x9, #NXS_LIST]
        ldr     w10, [x0]
        add     x20, x20, x10, lsl #2
        ldrh    w21, [x0, #4]
        mov     x22, x1
        lsr     x10, x1, #2                     // groups of four tokens
        mul     x23, x10, x4
        add     x24, x23, x10
        lsr     x23, x23, #2                    // (NX_CX = NX_CT = 4)
        lsr     x24, x24, #2
        lsl     x23, x23, #2
        lsl     x24, x24, #2
        ADR_L   x26, npu_nxb
        ldr     x26, [x26]
        ret
        .if     NX_CX != 4 || NX_CT != 4
        .error  "nx_part: four parts"
        .endif

// nx_quad: x3-x6 = the pairs of tokens x0 .. x0 + 3 of the unit, the last one
// again past its end. Clobbers x7, x8
nx_quad:
        sub     x7, x21, #1
        ldr     w3, [x20, x0, lsl #2]
        .irp    r, 4, 5, 6
        add     x0, x0, #1
        cmp     x0, x7
        csel    x8, x0, x7, lo
        ldr     w\r, [x20, x8, lsl #2]
        .endr
        ret

nx_leave:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// nx_put4: the fp16 of rows x3-x6 into the 64-byte lines at x0, one every x1
// bytes, x2 of them, and those lines to memory. Leaf.
nx_put4:
        mov     x7, x0
        mov     x8, x2
1:      ldp     q16, q17, [x3], #32
        ldp     q18, q19, [x4], #32
        ldp     q20, q21, [x5], #32
        ldp     q22, q23, [x6], #32
        fcvtn   v0.4h, v16.4s
        fcvtn2  v0.8h, v17.4s
        fcvtn   v1.4h, v18.4s
        fcvtn2  v1.8h, v19.4s
        fcvtn   v2.4h, v20.4s
        fcvtn2  v2.8h, v21.4s
        fcvtn   v3.4h, v22.4s
        fcvtn2  v3.8h, v23.4s
        stp     q0, q1, [x7]
        stp     q2, q3, [x7, #32]
        add     x7, x7, x1
        subs    x8, x8, #1
        b.ne    1b
2:      dc      cvac, x0
        add     x0, x0, x1
        subs    x2, x2, #1
        b.ne    2b
        ret

// nx_zip4: the same from rows of fp16, 4 x2 lines. The prefetches (here and
// below) are for the A55: with them four take half of the time for this, a
// quarter for SwiGLU's input, two thirds for the outputs (352 tokens); the lines
// of a plane are a page or a good part of it apart, too far for any core's own.
nx_zip4:
        mov     x7, x0
        mov     x8, x2
1:      prfm    pldl1keep, [x3, #256]
        prfm    pldl1keep, [x4, #256]
        prfm    pldl1keep, [x5, #256]
        prfm    pldl1keep, [x6, #256]
        .rept   4
        ldr     q0, [x3], #16
        ldr     q1, [x4], #16
        ldr     q2, [x5], #16
        ldr     q3, [x6], #16
        stp     q0, q1, [x7]
        stp     q2, q3, [x7, #32]
        add     x7, x7, x1
        .endr
        subs    x8, x8, #1
        b.ne    1b
        lsl     x2, x2, #2
        b       2b

// nx_get4: rows x3-x6 = the f32 of such lines, x2 of them at x0, for rows in
// the core's cache. Leaf, clobbers x10
nx_get4:
        lsl     x10, x1, #3                     // eight lines on
1:      prfm    pldl1keep, [x0, x10]
        ldp     q16, q17, [x0]
        ldp     q18, q19, [x0, #32]
        fcvtl   v0.4s, v16.4h
        fcvtl2  v1.4s, v16.8h
        fcvtl   v2.4s, v17.4h
        fcvtl2  v3.4s, v17.8h
        fcvtl   v4.4s, v18.4h
        fcvtl2  v5.4s, v18.8h
        fcvtl   v6.4s, v19.4h
        fcvtl2  v7.4s, v19.8h
        stp     q0, q1, [x3], #32
        stp     q2, q3, [x4], #32
        stp     q4, q5, [x5], #32
        stp     q6, q7, [x6], #32
        add     x0, x0, x1
        subs    x2, x2, #1
        b.ne    1b
        ret

// nx_get4w: the same for rows in memory, x2 even: two planes at a time, so that
// each line of a row is written whole. In halves, with those of the other rows
// between them, a core reads it from memory first: four A76 made 7.1 GB/s of f32
// instead of 9.3, four A55 4.6 instead of 8.0. Leaf, clobbers x10, x11
        .macro  NX_ROW16 row, a, b
        fcvtl   v0.4s, v\a\().4h
        fcvtl2  v1.4s, v\a\().8h
        fcvtl   v2.4s, v\b\().4h
        fcvtl2  v3.4s, v\b\().8h
        stp     q0, q1, [\row], #32
        stp     q2, q3, [\row], #32
        .endm
nx_get4w:
        lsl     x10, x1, #3
1:      add     x11, x0, x1
        prfm    pldl1keep, [x0, x10]
        prfm    pldl1keep, [x11, x10]
        ldp     q16, q17, [x0]
        ldp     q18, q19, [x0, #32]
        ldp     q20, q21, [x11]
        ldp     q22, q23, [x11, #32]
        NX_ROW16 x3, 16, 20
        NX_ROW16 x4, 17, 21
        NX_ROW16 x5, 18, 22
        NX_ROW16 x6, 19, 23
        add     x0, x11, x1
        subs    x2, x2, #2
        b.ne    1b
        ret

// nx_drop: x3 bytes at x0 and every x1 bytes, x2 times, out of the caches: the
// NPU has written them. Leaf, clobbers x4, x5
nx_drop:
1:      mov     x4, x3
        mov     x5, x0
2:      dc      civac, x5
        add     x5, x5, #64
        subs    x4, x4, #64
        b.hi    2b
        add     x0, x0, x1
        subs    x2, x2, #1
        b.ne    1b
        dsb     sy
        ret

// g, d: a sixteenth of a unit's gate/up rows, an eighth of its down rows into
// fp16, when they are not there yet
nx_g_item:
        ADR_L   x9, nx_st
        NX_UNIT x5, x3
        ldr     w10, [x0, #NXU_SLOT]
        cbnz    w10, nx_there
        ldr     w13, [x0, #NXU_KP]
        ldrh    w15, [x0, #6]                   // e
        ldr     x16, [x9, #NXS_WG]
        mul     x1, x2, x16
// nx_gconv, nx_dconv: part x4 of the gate/up rows (K' = x13), of the down rows
// of expert x15 to x1 in the buffer
nx_gconv:
        ADR_L   x9, nx_st
        ADR_L   x10, g_ctx
        ldr     x2, [x10, #CTX_DIM]
        ldr     x12, [x10, #CTX_EXP_DIM]
        lsl     x3, x12, #1                     // N
        lsr     x14, x3, #4                     // groups of 16 rows
        mul     x5, x4, x14
        add     x6, x5, x14
        lsr     x5, x5, #4                      // (NX_CG = 16)
        lsr     x6, x6, #4
        .if     NX_CG != 16
        .error  "nx_gconv: sixteen parts"
        .endif
        ADR_L   x17, mo_st
        ldp     x16, x17, [x17, #16]            // (moe.s: MO_GUW, MO_GUB)
        madd    x0, x15, x17, x16
        ADR_L   x16, npu_nxb
        ldr     x16, [x16]
        add     x1, x1, x16
        mov     x4, x13
        ldr     x16, [x9, #NXS_CGU]
        br      x16
nx_d_item:
        ADR_L   x9, nx_st
        NX_UNIT x5, x3
        ldr     w10, [x0, #NXU_SLOT]
        cbnz    w10, nx_there
        ldrh    w15, [x0, #6]                   // e
        ldr     x16, [x9, #NXS_WD]
        ldr     x17, [x9, #NXS_OD]
        madd    x1, x2, x16, x17
nx_dconv:
        ADR_L   x9, nx_st
        ADR_L   x10, g_ctx
        ldr     x3, [x10, #CTX_DIM]             // N
        ldr     x2, [x10, #CTX_EXP_DIM]
        lsr     x14, x3, #4
        mul     x5, x4, x14
        add     x6, x5, x14
        lsr     x5, x5, #3                      // (NX_CD = 8)
        lsr     x6, x6, #3
        .if     NX_CD != 8
        .error  "nx_dconv: eight parts"
        .endif
        ADR_L   x17, mo_st
        ldp     x16, x17, [x17, #32]            // (MO_DNW, MO_DNB)
        madd    x0, x15, x17, x16
        ADR_L   x16, npu_nxb
        ldr     x16, [x16]
        add     x1, x1, x16
        mov     x4, x2
        ldr     x16, [x9, #NXS_CDN]
        br      x16
nx_there:
        ret

// s: SwiGLU of a part of a unit's tokens: gate/up's outputs into down's input
nx_s_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        ADR_L   x19, g_ctx
        ADR_L   x9, nx_st
        NX_UNIT x5, x3
        bl      nx_part
        cmp     x23, x24
        b.hs    9f
        ldr     x10, [x9, #NXS_GB]
        ldr     x11, [x9, #NXS_OG]
        madd    x25, x3, x10, x11
        add     x25, x25, x26                   // gate/up's outputs
        ldr     x10, [x9, #NXS_IB]
        ldr     x11, [x9, #NXS_OI]
        madd    x27, x3, x10, x11
        add     x27, x27, x26                   // down's input
        ldr     x28, [x19, #CTX_EXP_DIM]
        lsl     x9, x28, #5                     // 8 rows
        sub     sp, sp, x9
        mov     x26, sp
        add     x0, x25, x23, lsl #4
        lsl     x1, x22, #4
        lsr     x2, x28, #2
        sub     x3, x24, x23
        lsl     x3, x3, #4
        bl      nx_drop
1:      lsl     x9, x28, #2                     // the gates of four tokens
        mov     x3, x26
        add     x4, x3, x9
        add     x5, x4, x9
        add     x6, x5, x9
        add     x0, x25, x23, lsl #4
        lsl     x1, x22, #4
        lsr     x2, x28, #3
        bl      nx_get4                         // (x0, x3-x6 past them)
        lsl     x9, x28, #2                     // their ups
        add     x3, x26, x28, lsl #4
        add     x4, x3, x9
        add     x5, x4, x9
        add     x6, x5, x9
        lsr     x2, x28, #3
        bl      nx_get4
        mov     x20, #0
2:      madd    x0, x20, x28, xzr
        add     x0, x26, x0, lsl #2
        add     x1, x0, x28, lsl #4
        mov     x2, x28
        bl      silu_mul
        add     x20, x20, #1
        cmp     x20, #4
        b.lo    2b
        lsl     x9, x28, #2
        mov     x3, x26
        add     x4, x3, x9
        add     x5, x4, x9
        add     x6, x5, x9
        add     x0, x27, x23, lsl #4
        lsl     x1, x22, #4
        lsr     x2, x28, #3
        bl      nx_put4
        add     x23, x23, #4
        cmp     x23, x24
        b.lo    1b
        dsb     sy
9:      mov     sp, x29
        ldp     x27, x28, [sp, #80]
        b       nx_leave

// o: down's outputs of a part of a unit's tokens into buf_my[t][j]
nx_o_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        ADR_L   x19, g_ctx
        ADR_L   x9, nx_st
        NX_UNIT x5, x3
        bl      nx_part
        cmp     x23, x24
        b.hs    9f
        ldr     x10, [x9, #NXS_OB]
        ldr     x11, [x9, #NXS_OO]
        madd    x25, x3, x10, x11
        add     x25, x25, x26
        ldr     x28, [x19, #CTX_DIM]
        sub     sp, sp, x28, lsl #2             // a row for the tokens past the
        mov     x27, sp                         // unit's end
        add     x0, x25, x23, lsl #4
        lsl     x1, x22, #4
        lsr     x2, x28, #3
        sub     x3, x24, x23
        lsl     x3, x3, #4
        bl      nx_drop
1:      mov     x0, x23
        bl      nx_quad
        ldr     x7, [x19, #CTX_BUF_MY]
        ldr     x8, [x19, #CTX_N_USED]
        lsl     x9, x28, #2
        mov     x10, #0
        .irp    r, x3, x4, x5, x6
        and     x11, \r, #15                    // j
        lsr     \r, \r, #4                      // t
        madd    \r, \r, x8, x11
        madd    \r, \r, x9, x7
        add     x11, x23, x10
        cmp     x11, x21
        csel    \r, \r, x27, lo
        add     x10, x10, #1
        .endr
        add     x0, x25, x23, lsl #4
        lsl     x1, x22, #4
        lsr     x2, x28, #3
        bl      nx_get4w
        add     x23, x23, #4
        cmp     x23, x24
        b.lo    1b
9:      mov     sp, x29
        ldp     x27, x28, [sp, #80]
        b       nx_leave
        .ltorg

        .bss
        .balign 64
nx_lock: .skip 64
nx_cold: .skip 64                               // the groups left, a thread's claim
nx_st:  .skip NXS_SZ
nx_u:   .skip NX_UMAX * NXU_SZ
nx_v:   .skip NX_UMAX * NXU_SZ                  // (while they are put in order)
nx_go:  .skip 8                                 // the prompt's passes run on the NPU
nx_hf:  .skip 8                                 // the experts' inputs are fp16 (moe_q8_item)
nx_cnt: .skip MOE_MAX_EXP * 4
nx_sel: .skip MOE_MAX_EXP                       // u8 per expert: 1 the NPU's
nx_slot: .skip MOE_MAX_EXP                      // its place + 1, 0 without one
        .balign 64
nx_pclaim: .skip 64                             // the plan's list (nx_ahead)
nx_pdone: .skip 64                              // its items that are done
nx_sdone: .skip NX_L * 4 + 4                    // those of each place
nx_pe:  .skip NX_L * 2 + 2                      // each place's expert, its K'
nx_pk:  .skip NX_L * 2 + 2

// ----------------------------------------------------------------------------
// An expert's rows for the NPU: void nx_conv_{q4k,iq4xs,q5k}(const void *W x0,
// uint16 *dst x1, uint64 K x2, uint64 N x3, uint64 Kp x4, uint64 g0 x5,
// uint64 g1 x6): groups g0 .. g1 - 1 of 16 of its N rows of K values, from the
// rows as the threads' kernels keep them (repack_q4k_4x4 and the others), into
// the NPU's fp16 (npu.s: npu_conv_item): part j holds the values from j Kp on
// of every row (Kp a divisor of K and a multiple of 256), at j N Kp; in it a
// group's blocks of 32 values, 16 rows of 64 bytes each. A block of 32 values
// has 16 codes (Q5_K 32): their values d sc q - dmin m (IQ4_XS d sc kv[q]) are
// made in f32, where the products are exact, rounded to fp16 once, and TBL
// looks up the low and the high bytes. At a group's end its lines go to
// memory: the NPU does not see the caches. Leaf, clobbers v0-v31.
// ----------------------------------------------------------------------------
// NXC_ROWS: the 8 vectors of a pair of sub-blocks at x11 (a k-group each, the
// four rows' 4 codes) -> v0-v3 the codes 0 .. 15 of rows 0 .. 3, v4-v7 16 .. 31
        .macro  NXC_ROWS
        ldp     q0, q1, [x11], #32
        ldp     q2, q3, [x11], #32
        ldp     q4, q5, [x11], #32
        ldp     q6, q7, [x11], #32
        .irp    v, 0, 4
        .if     \v
        trn1    v16.4s, v4.4s, v5.4s
        trn2    v17.4s, v4.4s, v5.4s
        trn1    v18.4s, v6.4s, v7.4s
        trn2    v19.4s, v6.4s, v7.4s
        trn1    v4.2d, v16.2d, v18.2d
        trn1    v5.2d, v17.2d, v19.2d
        trn2    v6.2d, v16.2d, v18.2d
        trn2    v7.2d, v17.2d, v19.2d
        .else
        trn1    v16.4s, v0.4s, v1.4s
        trn2    v17.4s, v0.4s, v1.4s
        trn1    v18.4s, v2.4s, v3.4s
        trn2    v19.4s, v2.4s, v3.4s
        trn1    v0.2d, v16.2d, v18.2d
        trn1    v1.2d, v17.2d, v19.2d
        trn2    v2.2d, v16.2d, v18.2d
        trn2    v3.2d, v17.2d, v19.2d
        .endif
        .endr
        .endm

// NXC_T16 s, m, r: the 16 values s[r] v26..v29 - m[r] (m none: without it) in
// fp16: their low bytes in v17, their high bytes in v16. Clobbers v18, v19, v24
        .macro  NXC_T16 s, m, r
        fmul    v16.4s, v26.4s, \s\().s[\r]
        fmul    v17.4s, v27.4s, \s\().s[\r]
        fmul    v18.4s, v28.4s, \s\().s[\r]
        fmul    v19.4s, v29.4s, \s\().s[\r]
        .ifnc   \m, none
        dup     v24.4s, \m\().s[\r]
        fsub    v16.4s, v16.4s, v24.4s
        fsub    v17.4s, v17.4s, v24.4s
        fsub    v18.4s, v18.4s, v24.4s
        fsub    v19.4s, v19.4s, v24.4s
        .endif
        fcvtn   v16.4h, v16.4s
        fcvtn2  v16.8h, v17.4s
        fcvtn   v18.4h, v18.4s
        fcvtn2  v18.8h, v19.4s
        uzp1    v17.16b, v16.16b, v18.16b
        uzp2    v16.16b, v16.16b, v18.16b
        .endm

// NXC_PUT p, r: the values of the 32 codes in v18, v19 at row r of block p
        .macro  NXC_PUT p, r
        tbl     v30.16b, {v17.16b}, v18.16b
        tbl     v31.16b, {v16.16b}, v18.16b
        tbl     v8.16b, {v17.16b}, v19.16b
        tbl     v9.16b, {v16.16b}, v19.16b
        zip1    v16.16b, v30.16b, v31.16b
        zip2    v17.16b, v30.16b, v31.16b
        zip1    v18.16b, v8.16b, v9.16b
        zip2    v19.16b, v8.16b, v9.16b
        stp     q16, q17, [\p, #(64 * \r)]
        stp     q18, q19, [\p, #(64 * \r + 32)]
        .endm

// NXC_PAIR16 m0, m1: four rows of a pair of sub-blocks: S in v20, v21, M in
// m0, m1, the codes at x11; to x9 and x10, which move on to the next pair's
        .macro  NXC_PAIR16 m0, m1
        NXC_ROWS
        .irp    r, 0, 1, 2, 3
        NXC_T16 v20, \m0, \r
        NXC_LO  \r
        NXC_PUT x9, \r
        NXC_T16 v21, \m1, \r
        NXC_HI  \r
        NXC_PUT x10, \r
        .endr
        add     x9, x9, #2048
        add     x10, x10, #2048
        .endm
        .macro  NXC_LO r                        // the first sub-block's codes of
        .if     \r == 0                         // row r
        and     v18.16b, v0.16b, v25.16b
        and     v19.16b, v4.16b, v25.16b
        .elseif \r == 1
        and     v18.16b, v1.16b, v25.16b
        and     v19.16b, v5.16b, v25.16b
        .elseif \r == 2
        and     v18.16b, v2.16b, v25.16b
        and     v19.16b, v6.16b, v25.16b
        .else
        and     v18.16b, v3.16b, v25.16b
        and     v19.16b, v7.16b, v25.16b
        .endif
        .endm
        .macro  NXC_HI r                        // the second's
        .if     \r == 0
        ushr    v18.16b, v0.16b, #4
        ushr    v19.16b, v4.16b, #4
        .elseif \r == 1
        ushr    v18.16b, v1.16b, #4
        ushr    v19.16b, v5.16b, #4
        .elseif \r == 2
        ushr    v18.16b, v2.16b, #4
        ushr    v19.16b, v6.16b, #4
        .else
        ushr    v18.16b, v3.16b, #4
        ushr    v19.16b, v7.16b, #4
        .endif
        .endm

// the header of four rows' super-block (matmulq4.s: Q4K_DECODE) and S = d sc,
// M = dmin m of a pair of sub-blocks (Q4K_SM2)
        .macro  NXC_HDR
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x11], #64
        movi    v4.16b, #0x3F
        and     v10.16b, v0.16b, v4.16b
        and     v11.16b, v1.16b, v4.16b
        ushr    v12.16b, v0.16b, #2
        ushr    v13.16b, v1.16b, #2
        bit     v12.16b, v2.16b, v25.16b
        sri     v13.16b, v2.16b, #4
        fcvtl   v14.4s, v3.4h
        fcvtl2  v15.4s, v3.8h
        .endm
        .macro  NXC_SM sc, mn, l, h
        uxtl\h  v21.8h, \sc\().\l
        uxtl\h  v23.8h, \mn\().\l
        uxtl    v20.4s, v21.4h
        uxtl2   v21.4s, v21.8h
        uxtl    v22.4s, v23.4h
        uxtl2   v23.4s, v23.8h
        ucvtf   v20.4s, v20.4s
        ucvtf   v21.4s, v21.4s
        ucvtf   v22.4s, v22.4s
        ucvtf   v23.4s, v23.4s
        fmul    v20.4s, v20.4s, v14.4s
        fmul    v21.4s, v21.4s, v14.4s
        fmul    v22.4s, v22.4s, v15.4s
        fmul    v23.4s, v23.4s, v15.4s
        .endm

// a super-block of four rows, by type
        .macro  NXC_SB_q4k
        NXC_HDR
        NXC_SM  v10, v12, 8b
        NXC_PAIR16 v22, v23
        NXC_SM  v10, v12, 16b, 2
        NXC_PAIR16 v22, v23
        NXC_SM  v11, v13, 8b
        NXC_PAIR16 v22, v23
        NXC_SM  v11, v13, 16b, 2
        NXC_PAIR16 v22, v23
        .endm
        .macro  NXC_SQ sc, l, h                 // IQ4_XS: S alone, sc signed
        sxtl\h  v21.8h, \sc\().\l
        sxtl    v20.4s, v21.4h
        sxtl2   v21.4s, v21.8h
        scvtf   v20.4s, v20.4s
        scvtf   v21.4s, v21.4s
        fmul    v20.4s, v20.4s, v14.4s
        fmul    v21.4s, v21.4s, v14.4s
        .endm
        .macro  NXC_SB_iq4xs
        ldp     q10, q11, [x11], #32
        ldp     q12, q13, [x11], #32
        fcvtl   v14.4s, v12.4h
        NXC_SQ  v10, 8b
        NXC_PAIR16 none, none
        NXC_SQ  v10, 16b, 2
        NXC_PAIR16 none, none
        NXC_SQ  v11, 8b
        NXC_PAIR16 none, none
        NXC_SQ  v11, 16b, 2
        NXC_PAIR16 none, none
        .endm

// Q5_K: the values of 32 codes, their low bytes in v30, v31, the high in v16,
// v17; x12: the numbers 0 .. 31 in f32
        .macro  NXC_T32 s, m, r
        ldp     q16, q17, [x12]
        ldp     q18, q19, [x12, #32]
        ldp     q26, q27, [x12, #64]
        ldp     q28, q29, [x12, #96]
        dup     v24.4s, \m\().s[\r]
        .irp    v, v16.4s, v17.4s, v18.4s, v19.4s, v26.4s, v27.4s, v28.4s, v29.4s
        fmul    \v, \v, \s\().s[\r]
        fsub    \v, \v, v24.4s
        .endr
        fcvtn   v16.4h, v16.4s
        fcvtn2  v16.8h, v17.4s
        fcvtn   v18.4h, v18.4s
        fcvtn2  v18.8h, v19.4s
        fcvtn   v26.4h, v26.4s
        fcvtn2  v26.8h, v27.4s
        fcvtn   v28.4h, v28.4s
        fcvtn2  v28.8h, v29.4s
        uzp1    v30.16b, v16.16b, v18.16b
        uzp1    v31.16b, v26.16b, v28.16b
        uzp2    v16.16b, v16.16b, v18.16b
        uzp2    v17.16b, v26.16b, v28.16b
        .endm
// the fifth bits of the 32 codes in v18, v19 (row r's 4 bytes for codes 0 .. 15
// and its 4 for 16 .. 31 at x11, matmulq4.s: H0, H1), and the values
        .macro  NXC_PUT5 p, r, sh
        add     x13, x11, #(4 * \r)
        ld1r    {v26.4s}, [x13]
        add     x13, x13, #16
        ld1r    {v27.4s}, [x13]
        movi    v29.16b, #0x10
        ushl    v26.16b, v26.16b, \sh\().16b
        ushl    v27.16b, v27.16b, \sh\().16b
        bit     v18.16b, v26.16b, v29.16b
        bit     v19.16b, v27.16b, v29.16b
        tbl     v26.16b, {v30.16b, v31.16b}, v18.16b
        tbl     v27.16b, {v16.16b, v17.16b}, v18.16b
        tbl     v28.16b, {v30.16b, v31.16b}, v19.16b
        tbl     v29.16b, {v16.16b, v17.16b}, v19.16b
        zip1    v16.16b, v26.16b, v27.16b
        zip2    v17.16b, v26.16b, v27.16b
        zip1    v18.16b, v28.16b, v29.16b
        zip2    v19.16b, v28.16b, v29.16b
        stp     q16, q17, [\p, #(64 * \r)]
        stp     q18, q19, [\p, #(64 * \r + 32)]
        .endm
        .macro  NXC_PAIR32
        NXC_ROWS
        .irp    r, 0, 1, 2, 3
        NXC_T32 v20, v22, \r
        NXC_LO  \r
        NXC_PUT5 x9, \r, v8
        NXC_T32 v21, v23, \r
        NXC_HI  \r
        NXC_PUT5 x10, \r, v9
        .endr
        add     x11, x11, #32
        add     x9, x9, #2048
        add     x10, x10, #2048
        .endm
        .macro  NXC_SB_q5k
        NXC_HDR
        NXC_SM  v10, v12, 8b
        NXC_PAIR32
        NXC_SM  v10, v12, 16b, 2
        NXC_PAIR32
        NXC_SM  v11, v13, 8b
        NXC_PAIR32
        NXC_SM  v11, v13, 16b, 2
        NXC_PAIR32
        .endm

        .macro  NXC_FN type, five
nx_conv_\type:
        lsr     x7, x2, #1
        add     x7, x7, x2, lsr #4
        .if     \five
        add     x7, x7, x2, lsr #3
        .endif
        lsl     x7, x7, #2                      // bytes of four rows
        mul     x8, x3, x4
        lsl     x8, x8, #1                      // of a part
        lsr     x14, x2, #8                     // super-blocks of a row
        lsr     x15, x4, #8                     // of a part's
        lsl     x16, x4, #5                     // bytes of a group in a part
        sub     x17, x8, x16                    // from there to the next part's
        movi    v25.16b, #0x0F
        .ifc    \type, iq4xs
        ADR_L   x12, nxc_kv
        .else
        ADR_L   x12, nxc_q
        .endif
        .if     \five
        ldp     q8, q9, [x12, #128]
        .else
        ldp     q26, q27, [x12]
        ldp     q28, q29, [x12, #32]
        .endif
1:      lsl     x9, x5, #2
        madd    x11, x9, x7, x0                 // the group's rows
        mov     x2, #0                          // four of them
2:      madd    x9, x5, x16, x1                 // their place in part 0
        add     x9, x9, x2, lsl #8
        mov     x3, x14
        mov     x4, x15
3:      add     x10, x9, #1024                  // the next block
        NXC_SB_\type
        subs    x4, x4, #1
        b.ne    4f
        add     x9, x9, x17
        mov     x4, x15
4:      subs    x3, x3, #1
        b.ne    3b
        add     x2, x2, #1
        cmp     x2, #4
        b.lo    2b
        madd    x9, x5, x16, x1                 // its lines to memory
        mov     x3, x14
5:      mov     x10, x9
        mov     x4, x16
6:      dc      cvac, x10
        add     x10, x10, #64
        subs    x4, x4, #64
        b.ne    6b
        add     x9, x9, x8
        subs    x3, x3, x15
        b.ne    5b
        add     x5, x5, #1
        cmp     x5, x6
        b.lo    1b
        dsb     sy
        ret
        .endm

        .text
        NXC_FN  q4k, 0
        NXC_FN  iq4xs, 0
        NXC_FN  q5k, 1

        .section .rodata
        .balign 16
nxc_q:  .float  0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15
        .float  16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        .byte   4, 4, 4, 4, 2, 2, 2, 2, 0, 0, 0, 0, -2, -2, -2, -2
        .byte   3, 3, 3, 3, 1, 1, 1, 1, -1, -1, -1, -1, -3, -3, -3, -3
nxc_kv: .float  -127, -104, -83, -65, -49, -35, -22, -10    // iq4_kv (matmuliq.s)
        .float  1, 13, 25, 38, 53, 69, 89, 113
        .text
