// ============================================================================
// gxsplit.s — the rows (activations) of the GPU's expert kernel on the CPU's
// packed weights (shaders/mm_dq.vasm, which describes them), made from the
// quantized rows that the threads' kernels read. Checked against split_rows of
// scripts/valhall_dq.py.
// ============================================================================
        .include "constants.s"

        .text
        .global gx_split

// GXS_SUB g, e, q5: sub-block e (0, 1) of pair g (0, 1) of the 4 slots: their
// next 32 int8, 8 k-groups of 4, by the k-groups' parity: the even ones of
// slots 0, 1, 2, 3 at pair g + 64 e, the odd ones of slots 2, 3, 0, 1 160 bytes
// on; q5 = 1: the first two k-groups of the 4 slots, then their last two
        .macro  GXS_SUB g, e, q5
        ldp     q0, q1, [x4], #32
        ldp     q2, q3, [x5], #32
        ldp     q4, q5, [x6], #32
        ldp     q6, q7, [x7], #32
        uzp1    v16.4s, v0.4s, v1.4s            // slot 0: k-groups 0, 2, 4, 6
        uzp2    v20.4s, v0.4s, v1.4s            // 1, 3, 5, 7
        uzp1    v17.4s, v2.4s, v3.4s
        uzp2    v21.4s, v2.4s, v3.4s
        uzp1    v18.4s, v4.4s, v5.4s
        uzp2    v22.4s, v4.4s, v5.4s
        uzp1    v19.4s, v6.4s, v7.4s
        uzp2    v23.4s, v6.4s, v7.4s
        .if \q5
        zip1    v0.2d, v16.2d, v17.2d
        zip1    v1.2d, v18.2d, v19.2d
        zip2    v2.2d, v16.2d, v17.2d
        zip2    v3.2d, v18.2d, v19.2d
        zip1    v4.2d, v22.2d, v23.2d
        zip1    v5.2d, v20.2d, v21.2d
        zip2    v6.2d, v22.2d, v23.2d
        zip2    v7.2d, v20.2d, v21.2d
        stp     q0, q1, [x0, #(320 * \g + 64 * \e)]
        stp     q2, q3, [x0, #(320 * \g + 64 * \e + 32)]
        stp     q4, q5, [x0, #(320 * \g + 64 * \e + 160)]
        stp     q6, q7, [x0, #(320 * \g + 64 * \e + 192)]
        .else
        stp     q16, q17, [x0, #(320 * \g + 64 * \e)]
        stp     q18, q19, [x0, #(320 * \g + 64 * \e + 32)]
        stp     q22, q23, [x0, #(320 * \g + 64 * \e + 160)]
        stp     q20, q21, [x0, #(320 * \g + 64 * \e + 192)]
        .endif
        .endm

// GXS_TAB a, b, at: xs, xf of the slots at a, b (their xs; xf is x9 bytes on)
// for the next 4 sub-blocks: xs a, xf a, xs b, xf b of the first two at x0 + at,
// of the others 320 bytes on
        .macro  GXS_TAB a, b, at
        ldr     q1, [\a, x9]
        ldr     q0, [\a], #16
        ldr     q3, [\b, x9]
        ldr     q2, [\b], #16
        zip1    v4.4s, v0.4s, v1.4s
        zip2    v5.4s, v0.4s, v1.4s
        zip1    v6.4s, v2.4s, v3.4s
        zip2    v7.4s, v2.4s, v3.4s
        zip1    v0.2d, v4.2d, v6.2d
        zip2    v1.2d, v4.2d, v6.2d
        zip1    v2.2d, v5.2d, v7.2d
        zip2    v3.2d, v5.2d, v7.2d
        stp     q0, q1, [x0, #\at]
        stp     q2, q3, [x0, #(\at + 320)]
        .endm

        .macro  GXS_LOOP q5
1:      GXS_SUB 0, 0, \q5
        GXS_SUB 0, 1, \q5
        GXS_SUB 1, 0, \q5
        GXS_SUB 1, 1, \q5
        GXS_TAB x13, x14, 128                   // lane parity 0: slots 0, 1
        GXS_TAB x15, x16, 288                   // 1: slots 2, 3
        add     x0, x0, #640
        subs    x2, x2, #128
        b.hi    1b
        ret
        .endm

// void gx_split(void *group x0, const void *const rows[4] x1, uint64 K x2,
// uint64 q5k x3): a group of 4 slots for mm_dq: 5 K bytes, from its slots' rows
// as moe_q8_item leaves them: int8 [K], f32 xs [K / 32], xf [K / 32]. q5k: the
// order of the Q5_K kernel's halves. K a multiple of 128. Leaf; clobbers x0-x16,
// v0-v7, v16-v23.
gx_split:
        ldp     x4, x5, [x1]
        ldp     x6, x7, [x1, #16]
        lsr     x9, x2, #3                      // xf - xs
        add     x13, x4, x2                     // the slots' xs
        add     x14, x5, x2
        add     x15, x6, x2
        add     x16, x7, x2
        cbnz    x3, 5f
        GXS_LOOP 0
5:      GXS_LOOP 1
