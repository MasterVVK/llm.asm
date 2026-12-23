// ============================================================================
// gxsplit.s — the rows (activations) of the GPU's expert kernel on the CPU's
// packed weights (shaders/mm_dq.vasm, which describes them), made from the
// quantized rows that the threads' kernels read. Checked against split_rows of
// scripts/valhall_dq.py.
// ============================================================================
        .include "constants.s"

        .text
        .global gx_split8

// GXS_UZP s, a, b, e: the next 32 int8 of the slot at \s into v\a, v\b, then its
// even k-groups (of 4) in v\e and its odd ones in v\b
        .macro  GXS_UZP s, a, b, e
        ldp     q\a, q\b, [\s], #32
        uzp1    v\e\().4s, v\a\().4s, v\b\().4s
        uzp2    v\b\().4s, v\a\().4s, v\b\().4s
        .endm

// GXS_ZIP a, b, t: the first 8 bytes of v\a, v\b in v\t, their last 8 in v\b
        .macro  GXS_ZIP a, b, t
        zip1    v\t\().2d, v\a\().2d, v\b\().2d
        zip2    v\b\().2d, v\a\().2d, v\b\().2d
        .endm

// GXS_LINE p, at, a, b, c, d: a line of 4 q registers
        .macro  GXS_LINE p, at, a, b, c, d
        stp     q\a, q\b, [\p, #(\at)]
        stp     q\c, q\d, [\p, #(\at + 32)]
        .endm

// GXS_SUB p, at, q5: a sub-block of the 8 slots, its 4 lines of int8 at \p + \at.
// Line j: the even k-groups of slot j, the odd ones of slot j ^ 2, the same of
// slots 4 + j and 4 + (j ^ 2); q5 = 1: lines 0 and 1 the first two of slots 0, 1
// (even), 2, 3 (odd), 4, 5, 6, 7 and of 2, 3, 0, 1, 6, 7, 4, 5, then the last two
        .macro  GXS_SUB p, at, q5
        GXS_UZP x4, 0, 1, 24                    // slot i: even v(24 + i); odd v1, v3,
        GXS_UZP x5, 2, 3, 25                    // v5, v7, v17, v19, v21, v23
        GXS_UZP x6, 4, 5, 26
        GXS_UZP x7, 6, 7, 27
        GXS_UZP x8, 16, 17, 28
        GXS_UZP x9, 18, 19, 29
        GXS_UZP x10, 20, 21, 30
        GXS_UZP x11, 22, 23, 31
        .if \q5
        GXS_ZIP 24, 25, 0                       // slots 0, 1 even
        GXS_ZIP 5, 7, 2                         // 2, 3 odd
        GXS_ZIP 28, 29, 4                       // 4, 5 even
        GXS_ZIP 21, 23, 6                       // 6, 7 odd
        GXS_ZIP 26, 27, 16                      // 2, 3 even
        GXS_ZIP 1, 3, 18                        // 0, 1 odd
        GXS_ZIP 30, 31, 20                      // 6, 7 even
        GXS_ZIP 17, 19, 22                      // 4, 5 odd
        GXS_LINE \p, \at, 0, 2, 4, 6
        GXS_LINE \p, (\at + 64), 16, 18, 20, 22
        GXS_LINE \p, (\at + 128), 25, 7, 29, 23
        GXS_LINE \p, (\at + 192), 27, 3, 31, 19
        .else
        GXS_LINE \p, \at, 24, 5, 28, 21
        GXS_LINE \p, (\at + 64), 25, 7, 29, 23
        GXS_LINE \p, (\at + 128), 26, 1, 30, 17
        GXS_LINE \p, (\at + 192), 27, 3, 31, 19
        .endif
        .endm

// GXS_TAB s, t, o0, o1, o2, o3: xs, xf of the slots at \s, \t (their xs x12, their
// xf x13 bytes on) for the next 4 sub-blocks: xs, xf of \s, xs, xf of \t for
// sub-block e in v\o<e>; clobbers v24-v31
        .macro  GXS_TAB s, t, o0, o1, o2, o3
        ldr     q24, [\s, x12]
        ldr     q25, [\s, x13]
        ldr     q26, [\t, x12]
        ldr     q27, [\t, x13]
        zip1    v28.4s, v24.4s, v25.4s
        zip2    v29.4s, v24.4s, v25.4s
        zip1    v30.4s, v26.4s, v27.4s
        zip2    v31.4s, v26.4s, v27.4s
        zip1    v\o0\().2d, v28.2d, v30.2d
        zip2    v\o1\().2d, v28.2d, v30.2d
        zip1    v\o2\().2d, v29.2d, v31.2d
        zip2    v\o3\().2d, v29.2d, v31.2d
        .endm

        .macro  GXS_LOOP q5
1:      add     x14, x0, #640
        GXS_TAB x4, x5, 0, 4, 16, 20
        GXS_TAB x6, x7, 1, 5, 17, 21
        GXS_TAB x8, x9, 2, 6, 18, 22
        GXS_TAB x10, x11, 3, 7, 19, 23
        GXS_LINE x0, 256, 0, 1, 2, 3
        GXS_LINE x0, 576, 4, 5, 6, 7
        GXS_LINE x14, 256, 16, 17, 18, 19
        GXS_LINE x14, 576, 20, 21, 22, 23
        GXS_SUB x0, 0, \q5
        GXS_SUB x0, 320, \q5
        GXS_SUB x14, 0, \q5
        GXS_SUB x14, 320, \q5
        sub     x12, x12, #112                  // the int8 went 128 on, xs and xf
        sub     x13, x13, #112                  // go 16
        add     x0, x0, #1280
        subs    x2, x2, #128
        b.hi    1b
        ret
        .endm

// void gx_split8(void *group x0, const void *const rows[8] x1, uint64 K x2,
// uint64 q5k x3): a group of 8 slots for mm_dq, 10 K bytes, from its slots' rows
// as moe_q8_item leaves them: int8 [K], f32 xs [K / 32], xf [K / 32] (a row may be
// given for several slots: at the end of a batch for the slots that nobody owns).
// q5k: the order of the Q5_K kernel's halves. K a multiple of 128. Leaf; clobbers
// x0-x14, v0-v7, v16-v31.
gx_split8:
        ldp     x4, x5, [x1]
        ldp     x6, x7, [x1, #16]
        ldp     x8, x9, [x1, #32]
        ldp     x10, x11, [x1, #48]
        mov     x12, x2                         // the slots' xs, their xf
        add     x13, x2, x2, lsr #3
        cbnz    x3, 5f
        GXS_LOOP 0
5:      GXS_LOOP 1
