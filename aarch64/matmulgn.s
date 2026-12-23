// ============================================================================
// matmulgn.s: the prompt's matrix products on the Cortex-A76, 4 rows by up to 8
// tokens at a time.
//
// Written by scripts/gen_gemm_kernels.py, which describes them. Do not edit.
//
// void matmul_{iq4xs,q4k,q5k}_4x4b_u{1,2,3,}, matmul_q8_0_4x4b_pf{1,2,3,},
// matmul_{q6_0,q5_0}_4x4m_pf{1,2,3,}(const void *w x0, float *out x1, uint64 K x2,
// uint64 r0 x3, uint64 r1 x4), by the A76 threads: rows r0 .. r1 (multiples of
// 4) of the repacked matrix w times the g_mm_b tokens of the q8b slots, token
// t's outputs at out + t * g_mm_m4. The first three pass up to 4 tokens on to
// matmul_*_4x4b_pf*; the callers of the last do. Clobbers x5-x17, v0-v31
// (v8-v15 whole), x30; up to 88 KiB of stack below its frame.
// void matmul_{iq4xs,q4k,q5k}_4x4b_c(w x0, out x1, K x2, r0 x3, r1 x4, const
// uint64 own[4] x5): the same for own[0] tokens, 5 or more, whose slots start
// at own[2] (int8, XQ_STRIDE apart) and own[3] (scales, XS_STRIDE apart, and
// Q8B_XF_OFF bytes on the sums), token t's outputs at out + t * own[1]:
// threads that run matrix products of their own at a time (moe.s).
// ============================================================================
        .include "constants.s"

        .equ GN_TMP, 96                         // in the frame: 32 bytes of the unpacking,
        .equ GN_LIST, 128                       // the list of the tiles
        .equ GN_ITEM, 48
        .equ GN_FRAME, GN_LIST + 6 * GN_ITEM
        .if MAX_BATCH > 36
        .error "GN_LIST: 6 tiles of 6 tokens"
        .endif
        .if Q8B_XF_OFF != 32 * XS_STRIDE
        .error "the kernels take q8b_xf 32 slots after q8b_xs"
        .endif

        .section .rodata
        .balign 64
gn_const:                                       // the sums' start: 1.5 x 2^23
        .rept 8
        .word 0x4B400000
        .endr
        .equ GN_KV, . - gn_const                // IQ4_XS's 16 values
        .byte -127, -104, -83, -65, -49, -35, -22, -10
        .byte 1, 13, 25, 38, 53, 69, 89, 113
        .rept 4                                 // -1.5 x 2^23
        .word 0xCB400000
        .endr
        .equ GN_K3F, . - gn_const               // the 6 bits of a scale
        .fill 16, 1, 0x3F
        .rept 4                                 // -2^23
        .word 0xCB000000
        .endr
        .equ GN_K23, . - gn_const               // 2^23
        .rept 4
        .word 0x4B000000
        .endr
        .balign 32
        // TBL, by sub-block (mod 4): the 4 rows' bytes under the exponent byte of 2^23,
        // the scale's from {bytes, 2^23}, the minimum's from {2^23, bytes}
        .equ GN_IDX, . - gn_const
        .byte 0, 16, 16, 19, 1, 16, 16, 19, 2, 16, 16, 19, 3, 16, 16, 19
        .byte 16, 0, 0, 3, 17, 0, 0, 3, 18, 0, 0, 3, 19, 0, 0, 3
        .byte 4, 16, 16, 19, 5, 16, 16, 19, 6, 16, 16, 19, 7, 16, 16, 19
        .byte 20, 0, 0, 3, 21, 0, 0, 3, 22, 0, 0, 3, 23, 0, 0, 3
        .byte 8, 16, 16, 19, 9, 16, 16, 19, 10, 16, 16, 19, 11, 16, 16, 19
        .byte 24, 0, 0, 3, 25, 0, 0, 3, 26, 0, 0, 3, 27, 0, 0, 3
        .byte 12, 16, 16, 19, 13, 16, 16, 19, 14, 16, 16, 19, 15, 16, 16, 19
        .byte 28, 0, 0, 3, 29, 0, 0, 3, 30, 0, 0, 3, 31, 0, 0, 3
        .equ GN_BIT, . - gn_const               // bit k of a nibble as 0x10
        .byte 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16, 0, 16
        .byte 0, 0, 16, 16, 0, 0, 16, 16, 0, 0, 16, 16, 0, 0, 16, 16
        .byte 0, 0, 0, 0, 16, 16, 16, 16, 0, 0, 0, 0, 16, 16, 16, 16
        .byte 0, 0, 0, 0, 0, 0, 0, 0, 16, 16, 16, 16, 16, 16, 16, 16
        .balign 8
gn_tab_s:                                       // by the tokens of a tile
        .quad 0, 0, 0, 0, gn_s4, gn_s5, gn_s6, gn_s7, gn_s8
gn_tab_sm:                                      // by the tokens of a tile
        .quad 0, 0, 0, 0, gn_sm4, gn_sm5, gn_sm6, gn_sm7, gn_sm8
gn_tab_d:                                       // by the tokens of a tile
        .quad 0, gn_d1, gn_d2, gn_d3, gn_d4, gn_d5, gn_d6
gn_tab_e:                                       // by the tokens of a tile
        .quad 0, gn_e1, gn_e2, gn_e3, gn_e4, gn_e5, gn_e6
gn_tab_f:                                       // by the tokens of a tile
        .quad 0, gn_f1, gn_f2, gn_f3, gn_f4, gn_f5, gn_f6

        .text
        .global matmul_iq4xs_4x4b_c
matmul_iq4xs_4x4b_c:
        ldr     x9, [x5]
        mov     x8, #3072
        b       gn_iq4xs
        .global matmul_iq4xs_4x4b_u1
matmul_iq4xs_4x4b_u1:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #12288
        cmp     x9, #4
        b.ls    matmul_iq4xs_4x4b_pf1
        mov     x5, #0
        b       gn_iq4xs
        .global matmul_iq4xs_4x4b_u2
matmul_iq4xs_4x4b_u2:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #6144
        cmp     x9, #4
        b.ls    matmul_iq4xs_4x4b_pf2
        mov     x5, #0
        b       gn_iq4xs
        .global matmul_iq4xs_4x4b_u3
matmul_iq4xs_4x4b_u3:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #4096
        cmp     x9, #4
        b.ls    matmul_iq4xs_4x4b_pf3
        mov     x5, #0
        b       gn_iq4xs
        .global matmul_iq4xs_4x4b_u
matmul_iq4xs_4x4b_u:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #3072
        cmp     x9, #4
        b.ls    matmul_iq4xs_4x4b_pf
        mov     x5, #0
        b       gn_iq4xs

        .global matmul_q4k_4x4b_c
matmul_q4k_4x4b_c:
        ldr     x9, [x5]
        mov     x8, #3072
        b       gn_q4k
        .global matmul_q4k_4x4b_u1
matmul_q4k_4x4b_u1:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #12288
        cmp     x9, #4
        b.ls    matmul_q4k_4x4b_pf1
        mov     x5, #0
        b       gn_q4k
        .global matmul_q4k_4x4b_u2
matmul_q4k_4x4b_u2:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #6144
        cmp     x9, #4
        b.ls    matmul_q4k_4x4b_pf2
        mov     x5, #0
        b       gn_q4k
        .global matmul_q4k_4x4b_u3
matmul_q4k_4x4b_u3:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #4096
        cmp     x9, #4
        b.ls    matmul_q4k_4x4b_pf3
        mov     x5, #0
        b       gn_q4k
        .global matmul_q4k_4x4b_u
matmul_q4k_4x4b_u:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #3072
        cmp     x9, #4
        b.ls    matmul_q4k_4x4b_pf
        mov     x5, #0
        b       gn_q4k

        .global matmul_q5k_4x4b_c
matmul_q5k_4x4b_c:
        ldr     x9, [x5]
        mov     x8, #3072
        b       gn_q5k
        .global matmul_q5k_4x4b_u1
matmul_q5k_4x4b_u1:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #12288
        cmp     x9, #4
        b.ls    matmul_q5k_4x4b_pf1
        mov     x5, #0
        b       gn_q5k
        .global matmul_q5k_4x4b_u2
matmul_q5k_4x4b_u2:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #6144
        cmp     x9, #4
        b.ls    matmul_q5k_4x4b_pf2
        mov     x5, #0
        b       gn_q5k
        .global matmul_q5k_4x4b_u3
matmul_q5k_4x4b_u3:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #4096
        cmp     x9, #4
        b.ls    matmul_q5k_4x4b_pf3
        mov     x5, #0
        b       gn_q5k
        .global matmul_q5k_4x4b_u
matmul_q5k_4x4b_u:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #3072
        cmp     x9, #4
        b.ls    matmul_q5k_4x4b_pf
        mov     x5, #0
        b       gn_q5k

        .global matmul_q8_0_4x4b_pf1
matmul_q8_0_4x4b_pf1:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #12288
        mov     x7, #6144
        b       gn_q8_0
        .global matmul_q8_0_4x4b_pf2
matmul_q8_0_4x4b_pf2:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #6144
        mov     x7, #3072
        b       gn_q8_0
        .global matmul_q8_0_4x4b_pf3
matmul_q8_0_4x4b_pf3:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #4096
        mov     x7, #1536
        b       gn_q8_0
        .global matmul_q8_0_4x4b_pf
matmul_q8_0_4x4b_pf:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #3072
        mov     x7, #PF4
        b       gn_q8_0

        .global matmul_q6_0_4x4m_pf1
matmul_q6_0_4x4m_pf1:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #12288
        b       gn_q6_0
        .global matmul_q6_0_4x4m_pf2
matmul_q6_0_4x4m_pf2:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #6144
        b       gn_q6_0
        .global matmul_q6_0_4x4m_pf3
matmul_q6_0_4x4m_pf3:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #4096
        b       gn_q6_0
        .global matmul_q6_0_4x4m_pf
matmul_q6_0_4x4m_pf:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #3072
        b       gn_q6_0

        .global matmul_q5_0_4x4m_pf1
matmul_q5_0_4x4m_pf1:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #12288
        b       gn_q5_0
        .global matmul_q5_0_4x4m_pf2
matmul_q5_0_4x4m_pf2:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #6144
        b       gn_q5_0
        .global matmul_q5_0_4x4m_pf3
matmul_q5_0_4x4m_pf3:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #4096
        b       gn_q5_0
        .global matmul_q5_0_4x4m_pf
matmul_q5_0_4x4m_pf:
        ADR_L   x9, g_mm_b
        ldr     x9, [x9]
        mov     x8, #3072
        b       gn_q5_0

gn_iq4xs:
        cmp     x4, x3
        b.ls    9f
        stp     x29, x30, [sp, #-GN_FRAME]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        .if     (Q8_MAX_K / 64 * 288) % 4096
        .error  "sub sp, #n, lsl #12 takes whole pages"
        .endif
        sub     x12, sp, #(Q8_MAX_K / 64 * 288 / 4096 + 1), lsl #12
        and     sp, x12, #~4095         // the copy at a page's start
        mov     x6, #9
        mul     x6, x6, x2
        lsr     x6, x6, #2              // bytes of a group
        lsr     x3, x3, #2
        madd    x10, x3, x6, x0         // group of row r0
        mov     x0, x6
        add     x1, x1, x3, lsl #4      // out of token 0, row r0
        lsr     x4, x4, #2
        sub     x4, x4, x3              // groups
        lsr     x2, x2, #6              // pairs of blocks
        cbz     x5, 7f
        ldp     x20, x26, [x5, #8]      // a call's own slots and outputs
        ldr     x27, [x5, #24]
        b       8f
7:
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
        ADR_L   x26, q8b_xq
        ADR_L   x27, q8b_xs
8:
        ADR_L   x12, gn_const
        add     x23, x9, #7             // tiles of up to 8 tokens
        lsr     x23, x23, #3
        udiv    x6, x9, x23             // x6 tokens each, the first x7 tiles one more
        msub    x7, x6, x23, x9
        ADR_L   x19, gn_tab_s
        add     x24, x29, #GN_LIST      // the list of the tiles: the slots of their x,
        mov     x25, x24                // their code (as a group's first, later), outputs
        mov     x21, #0
        mov     x28, x23
5:
        cmp     x7, #0
        cinc    x3, x6, ne
        csetm   x9, ne
        add     x7, x7, x9
        stp     x26, x27, [x25]
        ldr     x11, [x19, x3, lsl #3]
        ldr     x13, [x19, x3, lsl #3]
        stp     x11, x13, [x25, #16]
        str     x21, [x25, #32]
        add     x25, x25, #GN_ITEM
        mov     x9, #XQ_STRIDE
        madd    x26, x3, x9, x26
        mov     x9, #XS_STRIDE
        madd    x27, x3, x9, x27
        madd    x21, x3, x20, x21
        subs    x28, x28, #1
        b.ne    5b
        mov     x25, #GN_ITEM           // from tile to tile, backwards in every other
        cmp     x8, x0                  // group: its first x are those just used
        csel    x8, x8, x0, lo          // the first group: its first x8 bytes now
        mov     x6, x10
        add     x7, x10, x8
0:
        prfm    pldl2keep, [x6]
        add     x6, x6, #64
        cmp     x6, x7
        b.lo    0b
        add     x9, x10, x0             // the tiles ask for the next group
1:
        mov     x11, x10                // take the group apart
        mov     x13, sp
        lsr     x17, x2, #2
        add     x7, x11, x8
        add     x13, x13, #512
        movi    v31.16b, #0x0F
        ldp     q30, q29, [x12, #GN_KV]
        ldr     q28, [x12]
4:
        ldr     d27, [x11, #32]
        fcvtl   v27.4s, v27.4h
        ldp     q0, q1, [x11, #64]
        and     v2.16b, v0.16b, v31.16b
        ldp     q4, q5, [x11, #96]
        and     v3.16b, v1.16b, v31.16b
        ushr    v0.16b, v0.16b, #4
        ushr    v1.16b, v1.16b, #4
        ldp     q8, q9, [x11, #128]
        fmul    v24.4s, v27.4s, v29.4s
        tbl     v2.16b, {v30.16b}, v2.16b
        tbl     v3.16b, {v30.16b}, v3.16b
        tbl     v0.16b, {v30.16b}, v0.16b
        tbl     v1.16b, {v30.16b}, v1.16b
        prfm    pldl1keep, [x7]
        and     v6.16b, v4.16b, v31.16b
        and     v7.16b, v5.16b, v31.16b
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        stp     q24, q24, [x29, #GN_TMP]
        ldp     q12, q13, [x11, #160]
        stp     q2, q3, [x13, #-512]
        stp     q0, q1, [x13, #-384]
        tbl     v6.16b, {v30.16b}, v6.16b
        tbl     v7.16b, {v30.16b}, v7.16b
        tbl     v4.16b, {v30.16b}, v4.16b
        tbl     v5.16b, {v30.16b}, v5.16b
        and     v10.16b, v8.16b, v31.16b
        and     v11.16b, v9.16b, v31.16b
        ushr    v8.16b, v8.16b, #4
        ushr    v9.16b, v9.16b, #4
        ldp     q16, q17, [x11, #192]
        stp     q6, q7, [x13, #-480]
        stp     q4, q5, [x13, #-352]
        tbl     v10.16b, {v30.16b}, v10.16b
        tbl     v11.16b, {v30.16b}, v11.16b
        tbl     v8.16b, {v30.16b}, v8.16b
        tbl     v9.16b, {v30.16b}, v9.16b
        prfm    pldl1keep, [x7, #64]
        and     v14.16b, v12.16b, v31.16b
        and     v15.16b, v13.16b, v31.16b
        ushr    v12.16b, v12.16b, #4
        ushr    v13.16b, v13.16b, #4
        ldp     q0, q1, [x11, #224]
        stp     q10, q11, [x13, #-448]
        stp     q8, q9, [x13, #-320]
        tbl     v14.16b, {v30.16b}, v14.16b
        tbl     v15.16b, {v30.16b}, v15.16b
        ldp     q25, q26, [x11]
        tbl     v12.16b, {v30.16b}, v12.16b
        tbl     v13.16b, {v30.16b}, v13.16b
        and     v18.16b, v16.16b, v31.16b
        and     v19.16b, v17.16b, v31.16b
        ushr    v16.16b, v16.16b, #4
        ushr    v17.16b, v17.16b, #4
        stp     q14, q15, [x13, #-416]
        stp     q12, q13, [x13, #-288]
        tbl     v18.16b, {v30.16b}, v18.16b
        ldp     q22, q23, [x29, #(GN_TMP)]
        tbl     v19.16b, {v30.16b}, v19.16b
        tbl     v16.16b, {v30.16b}, v16.16b
        ldp     q4, q5, [x11, #256]
        tbl     v17.16b, {v30.16b}, v17.16b
        prfm    pldl1keep, [x7, #128]
        and     v2.16b, v0.16b, v31.16b
        and     v3.16b, v1.16b, v31.16b
        ushr    v0.16b, v0.16b, #4
        ushr    v1.16b, v1.16b, #4
        sxtl    v20.8h, v25.8b
        saddw2  v21.4s, v28.4s, v20.8h
        saddw   v20.4s, v28.4s, v20.4h
        stp     q18, q19, [x13, #-224]
        stp     q16, q17, [x13, #-96]
        tbl     v2.16b, {v30.16b}, v2.16b
        ldp     q8, q9, [x11, #288]
        tbl     v3.16b, {v30.16b}, v3.16b
        tbl     v0.16b, {v30.16b}, v0.16b
        tbl     v1.16b, {v30.16b}, v1.16b
        fmla    v22.4s, v20.4s, v27.4s
        fmla    v23.4s, v21.4s, v27.4s
        and     v6.16b, v4.16b, v31.16b
        and     v7.16b, v5.16b, v31.16b
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        stp     q2, q3, [x13, #-192]
        ldp     q12, q13, [x11, #320]
        stp     q0, q1, [x13, #-64]
        prfm    pldl1keep, [x7, #192]
        stp     q22, q23, [x13, #-256]
        tbl     v6.16b, {v30.16b}, v6.16b
        tbl     v7.16b, {v30.16b}, v7.16b
        tbl     v4.16b, {v30.16b}, v4.16b
        tbl     v5.16b, {v30.16b}, v5.16b
        and     v10.16b, v8.16b, v31.16b
        and     v11.16b, v9.16b, v31.16b
        ushr    v8.16b, v8.16b, #4
        ushr    v9.16b, v9.16b, #4
        stp     q6, q7, [x13, #-160]
        stp     q4, q5, [x13, #-32]
        tbl     v10.16b, {v30.16b}, v10.16b
        ldp     q22, q23, [x29, #(GN_TMP)]
        tbl     v11.16b, {v30.16b}, v11.16b
        tbl     v8.16b, {v30.16b}, v8.16b
        ldp     q16, q17, [x11, #352]
        tbl     v9.16b, {v30.16b}, v9.16b
        and     v14.16b, v12.16b, v31.16b
        and     v15.16b, v13.16b, v31.16b
        ushr    v12.16b, v12.16b, #4
        ushr    v13.16b, v13.16b, #4
        sxtl2   v20.8h, v25.16b
        saddw2  v21.4s, v28.4s, v20.8h
        prfm    pldl1keep, [x7, #256]
        saddw   v20.4s, v28.4s, v20.4h
        stp     q10, q11, [x13, #-128]
        stp     q8, q9, [x13, #0]
        tbl     v14.16b, {v30.16b}, v14.16b
        ldp     q0, q1, [x11, #384]
        tbl     v15.16b, {v30.16b}, v15.16b
        tbl     v12.16b, {v30.16b}, v12.16b
        tbl     v13.16b, {v30.16b}, v13.16b
        fmla    v22.4s, v20.4s, v27.4s
        fmla    v23.4s, v21.4s, v27.4s
        and     v18.16b, v16.16b, v31.16b
        and     v19.16b, v17.16b, v31.16b
        ushr    v16.16b, v16.16b, #4
        ushr    v17.16b, v17.16b, #4
        stp     q14, q15, [x13, #64]
        ldp     q4, q5, [x11, #416]
        stp     q12, q13, [x13, #192]
        stp     q22, q23, [x13, #32]
        tbl     v18.16b, {v30.16b}, v18.16b
        tbl     v19.16b, {v30.16b}, v19.16b
        tbl     v16.16b, {v30.16b}, v16.16b
        tbl     v17.16b, {v30.16b}, v17.16b
        and     v2.16b, v0.16b, v31.16b
        prfm    pldl1keep, [x7, #320]
        and     v3.16b, v1.16b, v31.16b
        ushr    v0.16b, v0.16b, #4
        ushr    v1.16b, v1.16b, #4
        stp     q18, q19, [x13, #96]
        stp     q16, q17, [x13, #224]
        tbl     v2.16b, {v30.16b}, v2.16b
        ldp     q22, q23, [x29, #(GN_TMP)]
        tbl     v3.16b, {v30.16b}, v3.16b
        tbl     v0.16b, {v30.16b}, v0.16b
        ldp     q8, q9, [x11, #448]
        tbl     v1.16b, {v30.16b}, v1.16b
        and     v6.16b, v4.16b, v31.16b
        and     v7.16b, v5.16b, v31.16b
        ushr    v4.16b, v4.16b, #4
        ushr    v5.16b, v5.16b, #4
        sxtl    v20.8h, v26.8b
        saddw2  v21.4s, v28.4s, v20.8h
        saddw   v20.4s, v28.4s, v20.4h
        stp     q2, q3, [x13, #128]
        stp     q0, q1, [x13, #256]
        tbl     v6.16b, {v30.16b}, v6.16b
        ldp     q12, q13, [x11, #480]
        tbl     v7.16b, {v30.16b}, v7.16b
        tbl     v4.16b, {v30.16b}, v4.16b
        prfm    pldl1keep, [x7, #384]
        tbl     v5.16b, {v30.16b}, v5.16b
        fmla    v22.4s, v20.4s, v27.4s
        fmla    v23.4s, v21.4s, v27.4s
        and     v10.16b, v8.16b, v31.16b
        and     v11.16b, v9.16b, v31.16b
        ushr    v8.16b, v8.16b, #4
        ushr    v9.16b, v9.16b, #4
        stp     q6, q7, [x13, #160]
        ldp     q16, q17, [x11, #512]
        stp     q4, q5, [x13, #288]
        stp     q22, q23, [x13, #320]
        tbl     v10.16b, {v30.16b}, v10.16b
        tbl     v11.16b, {v30.16b}, v11.16b
        tbl     v8.16b, {v30.16b}, v8.16b
        tbl     v9.16b, {v30.16b}, v9.16b
        and     v14.16b, v12.16b, v31.16b
        and     v15.16b, v13.16b, v31.16b
        ushr    v12.16b, v12.16b, #4
        ushr    v13.16b, v13.16b, #4
        stp     q10, q11, [x13, #352]
        stp     q8, q9, [x13, #480]
        prfm    pldl1keep, [x7, #448]
        tbl     v14.16b, {v30.16b}, v14.16b
        ldp     q22, q23, [x29, #(GN_TMP)]
        tbl     v15.16b, {v30.16b}, v15.16b
        tbl     v12.16b, {v30.16b}, v12.16b
        ldp     q0, q1, [x11, #544]
        tbl     v13.16b, {v30.16b}, v13.16b
        and     v18.16b, v16.16b, v31.16b
        and     v19.16b, v17.16b, v31.16b
        ushr    v16.16b, v16.16b, #4
        ushr    v17.16b, v17.16b, #4
        sxtl2   v20.8h, v26.16b
        saddw2  v21.4s, v28.4s, v20.8h
        saddw   v20.4s, v28.4s, v20.4h
        stp     q14, q15, [x13, #384]
        stp     q12, q13, [x13, #512]
        tbl     v18.16b, {v30.16b}, v18.16b
        tbl     v19.16b, {v30.16b}, v19.16b
        tbl     v16.16b, {v30.16b}, v16.16b
        tbl     v17.16b, {v30.16b}, v17.16b
        fmla    v22.4s, v20.4s, v27.4s
        fmla    v23.4s, v21.4s, v27.4s
        and     v2.16b, v0.16b, v31.16b
        and     v3.16b, v1.16b, v31.16b
        prfm    pldl1keep, [x7, #512]
        ushr    v0.16b, v0.16b, #4
        ushr    v1.16b, v1.16b, #4
        stp     q18, q19, [x13, #416]
        stp     q16, q17, [x13, #544]
        stp     q22, q23, [x13, #608]
        tbl     v2.16b, {v30.16b}, v2.16b
        tbl     v3.16b, {v30.16b}, v3.16b
        tbl     v0.16b, {v30.16b}, v0.16b
        tbl     v1.16b, {v30.16b}, v1.16b
        stp     q2, q3, [x13, #448]
        stp     q0, q1, [x13, #576]
        subs    x17, x17, #1
        add     x11, x11, #576
        add     x13, x13, #1152
        add     x7, x7, #576
        b.ne    4b
        mov     x8, #512                // the later groups come from L2
        add     x5, x10, x0
        add     x6, x5, x0
        cmp     x4, #1
        csel    x5, x5, x6, eq          // nothing after the last one
        sub     x5, x5, #192
        mov     x28, x23
        ldr     x7, [x24, #16]
        b       3f
2:
        add     x24, x24, x25
        ldr     x7, [x24, #24]
3:
        ldp     x13, x15, [x24]
        ldr     x21, [x24, #32]
        mov     x6, #XQ_STRIDE
        add     x14, x13, x6, lsl #2
        mov     x6, #XS_STRIDE
        add     x16, x15, x6, lsl #5    // q8b_xf - q8b_xs: 32 slots
        add     x21, x21, x1
        mov     x11, sp
        mov     x17, x2
        blr     x7
        subs    x28, x28, #1
        b.ne    2b
        neg     x25, x25
        add     x1, x1, #16
        add     x10, x10, x0
        subs    x4, x4, #1
        b.ne    1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #GN_FRAME
9:
        ret

gn_q4k:
        cmp     x4, x3
        b.ls    9f
        stp     x29, x30, [sp, #-GN_FRAME]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        .if     (Q8_MAX_K / 64 * 320) % 4096
        .error  "sub sp, #n, lsl #12 takes whole pages"
        .endif
        sub     x12, sp, #(Q8_MAX_K / 64 * 320 / 4096 + 1), lsl #12
        and     sp, x12, #~4095         // the copy at a page's start
        mov     x6, #9
        mul     x6, x6, x2
        lsr     x6, x6, #2              // bytes of a group
        lsr     x3, x3, #2
        madd    x10, x3, x6, x0         // group of row r0
        mov     x0, x6
        add     x1, x1, x3, lsl #4      // out of token 0, row r0
        lsr     x4, x4, #2
        sub     x4, x4, x3              // groups
        lsr     x2, x2, #6              // pairs of blocks
        cbz     x5, 7f
        ldp     x20, x26, [x5, #8]      // a call's own slots and outputs
        ldr     x27, [x5, #24]
        b       8f
7:
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
        ADR_L   x26, q8b_xq
        ADR_L   x27, q8b_xs
8:
        ADR_L   x12, gn_const
        add     x23, x9, #7             // tiles of up to 8 tokens
        lsr     x23, x23, #3
        udiv    x6, x9, x23             // x6 tokens each, the first x7 tiles one more
        msub    x7, x6, x23, x9
        ADR_L   x19, gn_tab_sm
        add     x24, x29, #GN_LIST      // the list of the tiles: the slots of their x,
        mov     x25, x24                // their code (as a group's first, later), outputs
        mov     x21, #0
        mov     x28, x23
5:
        cmp     x7, #0
        cinc    x3, x6, ne
        csetm   x9, ne
        add     x7, x7, x9
        stp     x26, x27, [x25]
        ldr     x11, [x19, x3, lsl #3]
        ldr     x13, [x19, x3, lsl #3]
        stp     x11, x13, [x25, #16]
        str     x21, [x25, #32]
        add     x25, x25, #GN_ITEM
        mov     x9, #XQ_STRIDE
        madd    x26, x3, x9, x26
        mov     x9, #XS_STRIDE
        madd    x27, x3, x9, x27
        madd    x21, x3, x20, x21
        subs    x28, x28, #1
        b.ne    5b
        mov     x25, #GN_ITEM           // from tile to tile, backwards in every other
        cmp     x8, x0                  // group: its first x are those just used
        csel    x8, x8, x0, lo          // the first group: its first x8 bytes now
        mov     x6, x10
        add     x7, x10, x8
0:
        prfm    pldl2keep, [x6]
        add     x6, x6, #64
        cmp     x6, x7
        b.lo    0b
        add     x9, x10, x0             // the tiles ask for the next group
1:
        mov     x11, x10                // take the group apart
        mov     x13, sp
        lsr     x17, x2, #2
        add     x7, x11, x8
        add     x13, x13, #512
        movi    v31.16b, #0x0F
        ldr     q30, [x12, #GN_K3F]
        ldr     q29, [x12, #GN_K23]
        movi    v1.16b, #0
        movi    v4.8h, #0x4B, lsl #8
4:
        ldp     q0, q3, [x11]
        ushr    v2.16b, v0.16b, #2
        ldp     q14, q15, [x11, #64]
        and     v0.16b, v0.16b, v30.16b
        ldp     q6, q7, [x11, #32]
        ushr    v5.16b, v3.16b, #2
        ldp     q18, q19, [x11, #96]
        and     v3.16b, v3.16b, v30.16b
        ldp     q22, q23, [x11, #128]
        and     v16.16b, v14.16b, v31.16b
        ushr    v14.16b, v14.16b, #4
        and     v17.16b, v15.16b, v31.16b
        ushr    v15.16b, v15.16b, #4
        bit     v2.16b, v6.16b, v31.16b
        prfm    pldl1keep, [x7]
        sri     v5.16b, v6.16b, #4
        fcvtl   v6.4s, v7.4h
        fcvtl2  v7.4s, v7.8h
        stp     q16, q17, [x13, #-512]
        stp     q14, q15, [x13, #-384]
        ldp     q14, q15, [x11, #160]
        and     v20.16b, v18.16b, v31.16b
        ushr    v18.16b, v18.16b, #4
        and     v21.16b, v19.16b, v31.16b
        ushr    v19.16b, v19.16b, #4
        stp     q20, q21, [x13, #-480]
        stp     q18, q19, [x13, #-352]
        and     v24.16b, v22.16b, v31.16b
        ushr    v22.16b, v22.16b, #4
        ldp     q18, q19, [x11, #192]
        and     v25.16b, v23.16b, v31.16b
        ushr    v23.16b, v23.16b, #4
        stp     q24, q25, [x13, #-448]
        stp     q22, q23, [x13, #-320]
        and     v16.16b, v14.16b, v31.16b
        ushr    v14.16b, v14.16b, #4
        prfm    pldl1keep, [x7, #64]
        and     v17.16b, v15.16b, v31.16b
        ushr    v15.16b, v15.16b, #4
        zip1    v9.16b, v0.16b, v1.16b
        zip1    v10.16b, v2.16b, v1.16b
        ldp     q22, q23, [x11, #224]
        stp     q16, q17, [x13, #-416]
        stp     q14, q15, [x13, #-288]
        zip2    v11.8h, v9.8h, v4.8h
        zip1    v9.8h, v9.8h, v4.8h
        zip2    v12.8h, v10.8h, v4.8h
        zip1    v10.8h, v10.8h, v4.8h
        and     v20.16b, v18.16b, v31.16b
        ushr    v18.16b, v18.16b, #4
        and     v21.16b, v19.16b, v31.16b
        ushr    v19.16b, v19.16b, #4
        ldp     q14, q15, [x11, #256]
        fsub    v9.4s, v9.4s, v29.4s
        fsub    v10.4s, v10.4s, v29.4s
        fsub    v11.4s, v11.4s, v29.4s
        fsub    v12.4s, v12.4s, v29.4s
        prfm    pldl1keep, [x7, #128]
        stp     q20, q21, [x13, #-192]
        stp     q18, q19, [x13, #-64]
        and     v24.16b, v22.16b, v31.16b
        ushr    v22.16b, v22.16b, #4
        and     v25.16b, v23.16b, v31.16b
        ushr    v23.16b, v23.16b, #4
        fmul    v9.4s, v9.4s, v6.4s
        fmul    v10.4s, v10.4s, v7.4s
        fmul    v11.4s, v11.4s, v6.4s
        fmul    v12.4s, v12.4s, v7.4s
        ldp     q18, q19, [x11, #288]
        stp     q24, q25, [x13, #-160]
        stp     q22, q23, [x13, #-32]
        and     v16.16b, v14.16b, v31.16b
        ushr    v14.16b, v14.16b, #4
        and     v17.16b, v15.16b, v31.16b
        ushr    v15.16b, v15.16b, #4
        zip2    v13.16b, v0.16b, v1.16b
        zip2    v26.16b, v2.16b, v1.16b
        stp     q9, q10, [x13, #-256]
        prfm    pldl1keep, [x7, #192]
        stp     q11, q12, [x13, #-224]
        ldp     q22, q23, [x11, #320]
        stp     q16, q17, [x13, #-128]
        stp     q14, q15, [x13, #0]
        zip2    v27.8h, v13.8h, v4.8h
        zip1    v13.8h, v13.8h, v4.8h
        zip2    v28.8h, v26.8h, v4.8h
        zip1    v26.8h, v26.8h, v4.8h
        and     v20.16b, v18.16b, v31.16b
        ushr    v18.16b, v18.16b, #4
        and     v21.16b, v19.16b, v31.16b
        ushr    v19.16b, v19.16b, #4
        ldp     q14, q15, [x11, #352]
        fsub    v13.4s, v13.4s, v29.4s
        fsub    v26.4s, v26.4s, v29.4s
        fsub    v27.4s, v27.4s, v29.4s
        fsub    v28.4s, v28.4s, v29.4s
        stp     q20, q21, [x13, #-96]
        stp     q18, q19, [x13, #32]
        and     v24.16b, v22.16b, v31.16b
        ushr    v22.16b, v22.16b, #4
        prfm    pldl1keep, [x7, #256]
        and     v25.16b, v23.16b, v31.16b
        ushr    v23.16b, v23.16b, #4
        fmul    v13.4s, v13.4s, v6.4s
        fmul    v26.4s, v26.4s, v7.4s
        fmul    v27.4s, v27.4s, v6.4s
        fmul    v28.4s, v28.4s, v7.4s
        ldp     q18, q19, [x11, #384]
        stp     q24, q25, [x13, #128]
        stp     q22, q23, [x13, #256]
        and     v16.16b, v14.16b, v31.16b
        ushr    v14.16b, v14.16b, #4
        and     v17.16b, v15.16b, v31.16b
        ushr    v15.16b, v15.16b, #4
        zip1    v9.16b, v3.16b, v1.16b
        zip1    v10.16b, v5.16b, v1.16b
        stp     q13, q26, [x13, #64]
        stp     q27, q28, [x13, #96]
        ldp     q22, q23, [x11, #416]
        stp     q16, q17, [x13, #160]
        stp     q14, q15, [x13, #288]
        prfm    pldl1keep, [x7, #320]
        zip2    v11.8h, v9.8h, v4.8h
        zip1    v9.8h, v9.8h, v4.8h
        zip2    v12.8h, v10.8h, v4.8h
        zip1    v10.8h, v10.8h, v4.8h
        and     v20.16b, v18.16b, v31.16b
        ushr    v18.16b, v18.16b, #4
        and     v21.16b, v19.16b, v31.16b
        ushr    v19.16b, v19.16b, #4
        ldp     q14, q15, [x11, #448]
        fsub    v9.4s, v9.4s, v29.4s
        fsub    v10.4s, v10.4s, v29.4s
        fsub    v11.4s, v11.4s, v29.4s
        fsub    v12.4s, v12.4s, v29.4s
        stp     q20, q21, [x13, #192]
        stp     q18, q19, [x13, #320]
        and     v24.16b, v22.16b, v31.16b
        ushr    v22.16b, v22.16b, #4
        and     v25.16b, v23.16b, v31.16b
        ushr    v23.16b, v23.16b, #4
        fmul    v9.4s, v9.4s, v6.4s
        prfm    pldl1keep, [x7, #384]
        fmul    v10.4s, v10.4s, v7.4s
        fmul    v11.4s, v11.4s, v6.4s
        fmul    v12.4s, v12.4s, v7.4s
        ldp     q18, q19, [x11, #480]
        stp     q24, q25, [x13, #224]
        stp     q22, q23, [x13, #352]
        and     v16.16b, v14.16b, v31.16b
        ushr    v14.16b, v14.16b, #4
        and     v17.16b, v15.16b, v31.16b
        ushr    v15.16b, v15.16b, #4
        zip2    v13.16b, v3.16b, v1.16b
        zip2    v26.16b, v5.16b, v1.16b
        stp     q9, q10, [x13, #384]
        stp     q11, q12, [x13, #416]
        ldp     q22, q23, [x11, #512]
        stp     q16, q17, [x13, #448]
        stp     q14, q15, [x13, #576]
        zip2    v27.8h, v13.8h, v4.8h
        zip1    v13.8h, v13.8h, v4.8h
        zip2    v28.8h, v26.8h, v4.8h
        zip1    v26.8h, v26.8h, v4.8h
        prfm    pldl1keep, [x7, #448]
        and     v20.16b, v18.16b, v31.16b
        ushr    v18.16b, v18.16b, #4
        and     v21.16b, v19.16b, v31.16b
        ushr    v19.16b, v19.16b, #4
        ldp     q14, q15, [x11, #544]
        fsub    v13.4s, v13.4s, v29.4s
        fsub    v26.4s, v26.4s, v29.4s
        fsub    v27.4s, v27.4s, v29.4s
        fsub    v28.4s, v28.4s, v29.4s
        stp     q20, q21, [x13, #480]
        stp     q18, q19, [x13, #608]
        and     v24.16b, v22.16b, v31.16b
        ushr    v22.16b, v22.16b, #4
        and     v25.16b, v23.16b, v31.16b
        ushr    v23.16b, v23.16b, #4
        fmul    v13.4s, v13.4s, v6.4s
        fmul    v26.4s, v26.4s, v7.4s
        fmul    v27.4s, v27.4s, v6.4s
        fmul    v28.4s, v28.4s, v7.4s
        prfm    pldl1keep, [x7, #512]
        stp     q24, q25, [x13, #512]
        stp     q22, q23, [x13, #640]
        and     v16.16b, v14.16b, v31.16b
        ushr    v14.16b, v14.16b, #4
        and     v17.16b, v15.16b, v31.16b
        ushr    v15.16b, v15.16b, #4
        stp     q13, q26, [x13, #704]
        stp     q27, q28, [x13, #736]
        stp     q16, q17, [x13, #544]
        stp     q14, q15, [x13, #672]
        subs    x17, x17, #1
        add     x11, x11, #576
        add     x13, x13, #1280
        add     x7, x7, #576
        b.ne    4b
        mov     x8, #512                // the later groups come from L2
        add     x5, x10, x0
        add     x6, x5, x0
        cmp     x4, #1
        csel    x5, x5, x6, eq          // nothing after the last one
        sub     x5, x5, #192
        mov     x28, x23
        ldr     x7, [x24, #16]
        b       3f
2:
        add     x24, x24, x25
        ldr     x7, [x24, #24]
3:
        ldp     x13, x15, [x24]
        ldr     x21, [x24, #32]
        mov     x6, #XQ_STRIDE
        add     x14, x13, x6, lsl #2
        mov     x6, #XS_STRIDE
        add     x16, x15, x6, lsl #5    // q8b_xf - q8b_xs: 32 slots
        add     x21, x21, x1
        mov     x11, sp
        mov     x17, x2
        blr     x7
        subs    x28, x28, #1
        b.ne    2b
        neg     x25, x25
        add     x1, x1, #16
        add     x10, x10, x0
        subs    x4, x4, #1
        b.ne    1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #GN_FRAME
9:
        ret

gn_q5k:
        cmp     x4, x3
        b.ls    9f
        stp     x29, x30, [sp, #-GN_FRAME]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        .if     (Q8_MAX_K / 64 * 320) % 4096
        .error  "sub sp, #n, lsl #12 takes whole pages"
        .endif
        sub     x12, sp, #(Q8_MAX_K / 64 * 320 / 4096 + 1), lsl #12
        and     sp, x12, #~4095         // the copy at a page's start
        mov     x6, #11
        mul     x6, x6, x2
        lsr     x6, x6, #2              // bytes of a group
        lsr     x3, x3, #2
        madd    x10, x3, x6, x0         // group of row r0
        mov     x0, x6
        add     x1, x1, x3, lsl #4      // out of token 0, row r0
        lsr     x4, x4, #2
        sub     x4, x4, x3              // groups
        lsr     x2, x2, #6              // pairs of blocks
        cbz     x5, 7f
        ldp     x20, x26, [x5, #8]      // a call's own slots and outputs
        ldr     x27, [x5, #24]
        b       8f
7:
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
        ADR_L   x26, q8b_xq
        ADR_L   x27, q8b_xs
8:
        ADR_L   x12, gn_const
        add     x23, x9, #7             // tiles of up to 8 tokens
        lsr     x23, x23, #3
        udiv    x6, x9, x23             // x6 tokens each, the first x7 tiles one more
        msub    x7, x6, x23, x9
        ADR_L   x19, gn_tab_sm
        add     x24, x29, #GN_LIST      // the list of the tiles: the slots of their x,
        mov     x25, x24                // their code (as a group's first, later), outputs
        mov     x21, #0
        mov     x28, x23
5:
        cmp     x7, #0
        cinc    x3, x6, ne
        csetm   x9, ne
        add     x7, x7, x9
        stp     x26, x27, [x25]
        ldr     x11, [x19, x3, lsl #3]
        ldr     x13, [x19, x3, lsl #3]
        stp     x11, x13, [x25, #16]
        str     x21, [x25, #32]
        add     x25, x25, #GN_ITEM
        mov     x9, #XQ_STRIDE
        madd    x26, x3, x9, x26
        mov     x9, #XS_STRIDE
        madd    x27, x3, x9, x27
        madd    x21, x3, x20, x21
        subs    x28, x28, #1
        b.ne    5b
        mov     x25, #GN_ITEM           // from tile to tile, backwards in every other
        cmp     x8, x0                  // group: its first x are those just used
        csel    x8, x8, x0, lo          // the first group: its first x8 bytes now
        mov     x6, x10
        add     x7, x10, x8
0:
        prfm    pldl2keep, [x6]
        add     x6, x6, #64
        cmp     x6, x7
        b.lo    0b
        add     x9, x10, x0             // the tiles ask for the next group
1:
        mov     x11, x10                // take the group apart
        mov     x13, sp
        lsr     x17, x2, #2
        add     x7, x11, x8
        add     x13, x13, #512
        movi    v31.16b, #0x0F
        ldp     q30, q29, [x12, #GN_K3F]
        ldr     q1, [x12, #GN_K23]
        mov     v4.16b, v1.16b
        ldp     q24, q25, [x12, #GN_BIT]
        ldp     q26, q27, [x12, #(GN_BIT + 32)]
4:
        ldp     q0, q3, [x11]
        ushr    v2.16b, v0.16b, #2
        ldr     q28, [x11, #192]
        and     v0.16b, v0.16b, v30.16b
        ldp     q6, q7, [x11, #32]
        ushr    v5.16b, v3.16b, #2
        ldp     q12, q13, [x11, #64]
        and     v3.16b, v3.16b, v30.16b
        and     v17.16b, v28.16b, v31.16b
        bit     v2.16b, v6.16b, v31.16b
        sri     v5.16b, v6.16b, #4
        fcvtl   v6.4s, v7.4h
        fcvtl2  v7.4s, v7.8h
        tbl     v14.16b, {v24.16b}, v17.16b
        prfm    pldl1keep, [x7]
        tbl     v15.16b, {v25.16b}, v17.16b
        ldp     q18, q19, [x11, #96]
        tbl     v16.16b, {v26.16b}, v17.16b
        tbl     v17.16b, {v27.16b}, v17.16b
        fmul    v8.4s, v6.4s, v29.4s
        fmul    v9.4s, v7.4s, v29.4s
        bit     v14.16b, v12.16b, v31.16b
        sri     v15.16b, v12.16b, #4
        bit     v16.16b, v13.16b, v31.16b
        sri     v17.16b, v13.16b, #4
        ushr    v23.16b, v28.16b, #4
        ldr     q28, [x11, #208]
        stp     q8, q9, [x29, #GN_TMP]
        stp     q14, q16, [x13, #-512]
        ldp     q12, q13, [x11, #128]
        stp     q15, q17, [x13, #-384]
        tbl     v20.16b, {v24.16b}, v23.16b
        tbl     v21.16b, {v25.16b}, v23.16b
        tbl     v22.16b, {v26.16b}, v23.16b
        tbl     v23.16b, {v27.16b}, v23.16b
        ldp     q8, q9, [x12, #(GN_IDX)]
        bit     v20.16b, v18.16b, v31.16b
        sri     v21.16b, v18.16b, #4
        bit     v22.16b, v19.16b, v31.16b
        prfm    pldl1keep, [x7, #64]
        sri     v23.16b, v19.16b, #4
        and     v17.16b, v28.16b, v31.16b
        stp     q20, q22, [x13, #-480]
        stp     q21, q23, [x13, #-352]
        tbl     v14.16b, {v24.16b}, v17.16b
        ldp     q10, q11, [x29, #(GN_TMP)]
        tbl     v15.16b, {v25.16b}, v17.16b
        tbl     v16.16b, {v26.16b}, v17.16b
        ldp     q18, q19, [x11, #160]
        tbl     v17.16b, {v27.16b}, v17.16b
        bit     v14.16b, v12.16b, v31.16b
        sri     v15.16b, v12.16b, #4
        bit     v16.16b, v13.16b, v31.16b
        sri     v17.16b, v13.16b, #4
        ushr    v23.16b, v28.16b, #4
        ldr     q28, [x11, #352]
        tbl     v8.16b, {v0.16b, v1.16b}, v8.16b
        tbl     v9.16b, {v1.16b, v2.16b}, v9.16b
        stp     q14, q16, [x13, #-448]
        stp     q15, q17, [x13, #-320]
        tbl     v20.16b, {v24.16b}, v23.16b
        tbl     v21.16b, {v25.16b}, v23.16b
        tbl     v22.16b, {v26.16b}, v23.16b
        tbl     v23.16b, {v27.16b}, v23.16b
        ldp     q12, q13, [x11, #224]
        prfm    pldl1keep, [x7, #128]
        fmla    v10.4s, v8.4s, v6.4s
        fmla    v11.4s, v9.4s, v7.4s
        ldp     q8, q9, [x12, #(GN_IDX + 32)]
        bit     v20.16b, v18.16b, v31.16b
        sri     v21.16b, v18.16b, #4
        bit     v22.16b, v19.16b, v31.16b
        sri     v23.16b, v19.16b, #4
        stp     q10, q11, [x13, #-256]
        ldp     q10, q11, [x29, #(GN_TMP)]
        and     v17.16b, v28.16b, v31.16b
        stp     q20, q22, [x13, #-416]
        stp     q21, q23, [x13, #-288]
        tbl     v14.16b, {v24.16b}, v17.16b
        tbl     v15.16b, {v25.16b}, v17.16b
        tbl     v16.16b, {v26.16b}, v17.16b
        tbl     v17.16b, {v27.16b}, v17.16b
        ldp     q18, q19, [x11, #256]
        tbl     v8.16b, {v0.16b, v1.16b}, v8.16b
        tbl     v9.16b, {v1.16b, v2.16b}, v9.16b
        bit     v14.16b, v12.16b, v31.16b
        sri     v15.16b, v12.16b, #4
        bit     v16.16b, v13.16b, v31.16b
        sri     v17.16b, v13.16b, #4
        fmla    v10.4s, v8.4s, v6.4s
        prfm    pldl1keep, [x7, #192]
        fmla    v11.4s, v9.4s, v7.4s
        ldp     q8, q9, [x12, #(GN_IDX + 64)]
        ushr    v23.16b, v28.16b, #4
        ldr     q28, [x11, #368]
        stp     q14, q16, [x13, #-192]
        stp     q15, q17, [x13, #-64]
        stp     q10, q11, [x13, #-224]
        tbl     v20.16b, {v24.16b}, v23.16b
        ldp     q10, q11, [x29, #(GN_TMP)]
        tbl     v21.16b, {v25.16b}, v23.16b
        tbl     v22.16b, {v26.16b}, v23.16b
        ldp     q12, q13, [x11, #288]
        tbl     v23.16b, {v27.16b}, v23.16b
        bit     v20.16b, v18.16b, v31.16b
        sri     v21.16b, v18.16b, #4
        bit     v22.16b, v19.16b, v31.16b
        sri     v23.16b, v19.16b, #4
        and     v17.16b, v28.16b, v31.16b
        tbl     v8.16b, {v0.16b, v1.16b}, v8.16b
        tbl     v9.16b, {v1.16b, v2.16b}, v9.16b
        stp     q20, q22, [x13, #-160]
        stp     q21, q23, [x13, #-32]
        tbl     v14.16b, {v24.16b}, v17.16b
        tbl     v15.16b, {v25.16b}, v17.16b
        prfm    pldl1keep, [x7, #256]
        tbl     v16.16b, {v26.16b}, v17.16b
        tbl     v17.16b, {v27.16b}, v17.16b
        ldp     q18, q19, [x11, #320]
        fmla    v10.4s, v8.4s, v6.4s
        fmla    v11.4s, v9.4s, v7.4s
        ldp     q8, q9, [x12, #(GN_IDX + 96)]
        bit     v14.16b, v12.16b, v31.16b
        sri     v15.16b, v12.16b, #4
        bit     v16.16b, v13.16b, v31.16b
        sri     v17.16b, v13.16b, #4
        stp     q10, q11, [x13, #64]
        ldp     q10, q11, [x29, #(GN_TMP)]
        ushr    v23.16b, v28.16b, #4
        ldr     q28, [x11, #512]
        stp     q14, q16, [x13, #-128]
        stp     q15, q17, [x13, #0]
        tbl     v20.16b, {v24.16b}, v23.16b
        tbl     v21.16b, {v25.16b}, v23.16b
        tbl     v22.16b, {v26.16b}, v23.16b
        tbl     v23.16b, {v27.16b}, v23.16b
        ldp     q12, q13, [x11, #384]
        tbl     v8.16b, {v0.16b, v1.16b}, v8.16b
        tbl     v9.16b, {v1.16b, v2.16b}, v9.16b
        bit     v20.16b, v18.16b, v31.16b
        sri     v21.16b, v18.16b, #4
        bit     v22.16b, v19.16b, v31.16b
        prfm    pldl1keep, [x7, #320]
        sri     v23.16b, v19.16b, #4
        fmla    v10.4s, v8.4s, v6.4s
        fmla    v11.4s, v9.4s, v7.4s
        ldp     q8, q9, [x12, #(GN_IDX)]
        and     v17.16b, v28.16b, v31.16b
        stp     q20, q22, [x13, #-96]
        stp     q21, q23, [x13, #32]
        stp     q10, q11, [x13, #96]
        tbl     v14.16b, {v24.16b}, v17.16b
        ldp     q10, q11, [x29, #(GN_TMP)]
        tbl     v15.16b, {v25.16b}, v17.16b
        tbl     v16.16b, {v26.16b}, v17.16b
        ldp     q18, q19, [x11, #416]
        tbl     v17.16b, {v27.16b}, v17.16b
        bit     v14.16b, v12.16b, v31.16b
        sri     v15.16b, v12.16b, #4
        bit     v16.16b, v13.16b, v31.16b
        sri     v17.16b, v13.16b, #4
        ushr    v23.16b, v28.16b, #4
        ldr     q28, [x11, #528]
        tbl     v8.16b, {v3.16b, v4.16b}, v8.16b
        tbl     v9.16b, {v4.16b, v5.16b}, v9.16b
        stp     q14, q16, [x13, #128]
        stp     q15, q17, [x13, #256]
        tbl     v20.16b, {v24.16b}, v23.16b
        prfm    pldl1keep, [x7, #384]
        tbl     v21.16b, {v25.16b}, v23.16b
        tbl     v22.16b, {v26.16b}, v23.16b
        tbl     v23.16b, {v27.16b}, v23.16b
        ldp     q12, q13, [x11, #448]
        fmla    v10.4s, v8.4s, v6.4s
        fmla    v11.4s, v9.4s, v7.4s
        ldp     q8, q9, [x12, #(GN_IDX + 32)]
        bit     v20.16b, v18.16b, v31.16b
        sri     v21.16b, v18.16b, #4
        bit     v22.16b, v19.16b, v31.16b
        sri     v23.16b, v19.16b, #4
        stp     q10, q11, [x13, #384]
        ldp     q10, q11, [x29, #(GN_TMP)]
        and     v17.16b, v28.16b, v31.16b
        stp     q20, q22, [x13, #160]
        stp     q21, q23, [x13, #288]
        tbl     v14.16b, {v24.16b}, v17.16b
        tbl     v15.16b, {v25.16b}, v17.16b
        tbl     v16.16b, {v26.16b}, v17.16b
        tbl     v17.16b, {v27.16b}, v17.16b
        ldp     q18, q19, [x11, #480]
        tbl     v8.16b, {v3.16b, v4.16b}, v8.16b
        tbl     v9.16b, {v4.16b, v5.16b}, v9.16b
        bit     v14.16b, v12.16b, v31.16b
        prfm    pldl1keep, [x7, #448]
        sri     v15.16b, v12.16b, #4
        bit     v16.16b, v13.16b, v31.16b
        sri     v17.16b, v13.16b, #4
        fmla    v10.4s, v8.4s, v6.4s
        fmla    v11.4s, v9.4s, v7.4s
        ldp     q8, q9, [x12, #(GN_IDX + 64)]
        ushr    v23.16b, v28.16b, #4
        ldr     q28, [x11, #672]
        stp     q14, q16, [x13, #192]
        stp     q15, q17, [x13, #320]
        stp     q10, q11, [x13, #416]
        tbl     v20.16b, {v24.16b}, v23.16b
        ldp     q10, q11, [x29, #(GN_TMP)]
        tbl     v21.16b, {v25.16b}, v23.16b
        tbl     v22.16b, {v26.16b}, v23.16b
        ldp     q12, q13, [x11, #544]
        tbl     v23.16b, {v27.16b}, v23.16b
        bit     v20.16b, v18.16b, v31.16b
        sri     v21.16b, v18.16b, #4
        bit     v22.16b, v19.16b, v31.16b
        sri     v23.16b, v19.16b, #4
        and     v17.16b, v28.16b, v31.16b
        tbl     v8.16b, {v3.16b, v4.16b}, v8.16b
        tbl     v9.16b, {v4.16b, v5.16b}, v9.16b
        stp     q20, q22, [x13, #224]
        prfm    pldl1keep, [x7, #512]
        stp     q21, q23, [x13, #352]
        tbl     v14.16b, {v24.16b}, v17.16b
        tbl     v15.16b, {v25.16b}, v17.16b
        tbl     v16.16b, {v26.16b}, v17.16b
        tbl     v17.16b, {v27.16b}, v17.16b
        ldp     q18, q19, [x11, #576]
        fmla    v10.4s, v8.4s, v6.4s
        fmla    v11.4s, v9.4s, v7.4s
        ldp     q8, q9, [x12, #(GN_IDX + 96)]
        bit     v14.16b, v12.16b, v31.16b
        sri     v15.16b, v12.16b, #4
        bit     v16.16b, v13.16b, v31.16b
        sri     v17.16b, v13.16b, #4
        stp     q10, q11, [x13, #704]
        ldp     q10, q11, [x29, #(GN_TMP)]
        ushr    v23.16b, v28.16b, #4
        ldr     q28, [x11, #688]
        stp     q14, q16, [x13, #448]
        stp     q15, q17, [x13, #576]
        tbl     v20.16b, {v24.16b}, v23.16b
        tbl     v21.16b, {v25.16b}, v23.16b
        tbl     v22.16b, {v26.16b}, v23.16b
        tbl     v23.16b, {v27.16b}, v23.16b
        ldp     q12, q13, [x11, #608]
        tbl     v8.16b, {v3.16b, v4.16b}, v8.16b
        tbl     v9.16b, {v4.16b, v5.16b}, v9.16b
        prfm    pldl1keep, [x7, #576]
        bit     v20.16b, v18.16b, v31.16b
        sri     v21.16b, v18.16b, #4
        bit     v22.16b, v19.16b, v31.16b
        sri     v23.16b, v19.16b, #4
        fmla    v10.4s, v8.4s, v6.4s
        fmla    v11.4s, v9.4s, v7.4s
        and     v17.16b, v28.16b, v31.16b
        stp     q20, q22, [x13, #480]
        stp     q21, q23, [x13, #608]
        ldp     q18, q19, [x11, #640]
        stp     q10, q11, [x13, #736]
        tbl     v14.16b, {v24.16b}, v17.16b
        tbl     v15.16b, {v25.16b}, v17.16b
        tbl     v16.16b, {v26.16b}, v17.16b
        tbl     v17.16b, {v27.16b}, v17.16b
        bit     v14.16b, v12.16b, v31.16b
        sri     v15.16b, v12.16b, #4
        bit     v16.16b, v13.16b, v31.16b
        sri     v17.16b, v13.16b, #4
        ushr    v23.16b, v28.16b, #4
        stp     q14, q16, [x13, #512]
        prfm    pldl1keep, [x7, #640]
        stp     q15, q17, [x13, #640]
        tbl     v20.16b, {v24.16b}, v23.16b
        tbl     v21.16b, {v25.16b}, v23.16b
        tbl     v22.16b, {v26.16b}, v23.16b
        tbl     v23.16b, {v27.16b}, v23.16b
        bit     v20.16b, v18.16b, v31.16b
        sri     v21.16b, v18.16b, #4
        bit     v22.16b, v19.16b, v31.16b
        sri     v23.16b, v19.16b, #4
        stp     q20, q22, [x13, #544]
        stp     q21, q23, [x13, #672]
        subs    x17, x17, #1
        add     x11, x11, #704
        add     x13, x13, #1280
        add     x7, x7, #704
        b.ne    4b
        mov     x8, #512                // the later groups come from L2
        add     x5, x10, x0
        add     x6, x5, x0
        cmp     x4, #1
        csel    x5, x5, x6, eq          // nothing after the last one
        sub     x5, x5, #192
        mov     x28, x23
        ldr     x7, [x24, #16]
        b       3f
2:
        add     x24, x24, x25
        ldr     x7, [x24, #24]
3:
        ldp     x13, x15, [x24]
        ldr     x21, [x24, #32]
        mov     x6, #XQ_STRIDE
        add     x14, x13, x6, lsl #2
        mov     x6, #XS_STRIDE
        add     x16, x15, x6, lsl #5    // q8b_xf - q8b_xs: 32 slots
        add     x21, x21, x1
        mov     x11, sp
        mov     x17, x2
        blr     x7
        subs    x28, x28, #1
        b.ne    2b
        neg     x25, x25
        add     x1, x1, #16
        add     x10, x10, x0
        subs    x4, x4, #1
        b.ne    1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #GN_FRAME
9:
        ret

gn_q8_0:
        cmp     x4, x3
        b.ls    9f
        stp     x29, x30, [sp, #-GN_FRAME]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        sub     x12, sp, #(Q8_MAX_K / 64 * 32)        // the scales as f32
        and     sp, x12, #~63
        mov     x6, #17
        mul     x6, x6, x2
        lsr     x6, x6, #2              // bytes of a group
        lsr     x3, x3, #2
        madd    x10, x3, x6, x0         // group of row r0
        mov     x0, x6
        add     x1, x1, x3, lsl #4      // out of token 0, row r0
        lsr     x4, x4, #2
        sub     x4, x4, x3              // groups
        lsr     x2, x2, #6              // pairs of blocks
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
        ADR_L   x26, q8b_xq
        ADR_L   x27, q8b_xs
        ADR_L   x12, gn_const
        add     x23, x9, #5             // tiles of up to 6 tokens
        mov     x6, #6
        udiv    x23, x23, x6
        cmp     x23, #1
        csel    x8, x7, x8, eq          // one tile a group: the GEMV's prefetch
        udiv    x6, x9, x23             // x6 tokens each, the first x7 tiles one more
        msub    x7, x6, x23, x9
        ADR_L   x19, gn_tab_d
        ADR_L   x22, gn_tab_e
        ADR_L   x21, gn_tab_f
        csel    x22, x21, x22, eq
        add     x24, x29, #GN_LIST      // the list of the tiles: the slots of their x,
        mov     x25, x24                // their code (as a group's first, later), outputs
        mov     x21, #0
        mov     x28, x23
5:
        cmp     x7, #0
        cinc    x3, x6, ne
        csetm   x9, ne
        add     x7, x7, x9
        stp     x26, x27, [x25]
        ldr     x11, [x22, x3, lsl #3]
        ldr     x13, [x19, x3, lsl #3]
        stp     x11, x13, [x25, #16]
        str     x21, [x25, #32]
        add     x25, x25, #GN_ITEM
        mov     x9, #XQ_STRIDE
        madd    x26, x3, x9, x26
        mov     x9, #XS_STRIDE
        madd    x27, x3, x9, x27
        madd    x21, x3, x20, x21
        subs    x28, x28, #1
        b.ne    5b
        mov     x25, #GN_ITEM           // from tile to tile, backwards in every other
        cmp     x8, x0                  // group: its first x are those just used
        csel    x8, x8, x0, lo          // the first group: its first x8 bytes now
        mov     x6, x10
        add     x7, x10, x8
0:
        prfm    pldl2keep, [x6]
        add     x6, x6, #64
        cmp     x6, x7
        b.lo    0b
        mov     x9, x7                  // the tiles go on, to the end of the next group
1:
        add     x5, x10, x0
        add     x6, x5, x0
        cmp     x4, #1
        csel    x5, x5, x6, eq          // nothing after the last one
        sub     x5, x5, #192
        mov     x28, x23
        ldr     x7, [x24, #16]
        b       3f
2:
        add     x24, x24, x25
        ldr     x7, [x24, #24]
3:
        ldp     x13, x15, [x24]
        ldr     x21, [x24, #32]
        mov     x6, #XQ_STRIDE
        add     x14, x13, x6, lsl #2
        mov     x6, #XS_STRIDE
        add     x16, x15, x6, lsl #5    // q8b_xf - q8b_xs: 32 slots
        add     x21, x21, x1
        mov     x11, x10
        mov     x3, sp
        mov     x17, x2
        blr     x7
        subs    x28, x28, #1
        b.ne    2b
        neg     x25, x25
        add     x1, x1, #16
        add     x10, x10, x0
        subs    x4, x4, #1
        b.ne    1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #GN_FRAME
9:
        ret

gn_q6_0:
        cmp     x4, x3
        b.ls    9f
        stp     x29, x30, [sp, #-GN_FRAME]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        .if     (Q8_MAX_K / 64 * 304) % 4096
        .error  "sub sp, #n, lsl #12 takes whole pages"
        .endif
        sub     x12, sp, #(Q8_MAX_K / 64 * 304 / 4096 + 1), lsl #12
        and     sp, x12, #~4095         // the copy at a page's start
        mov     x6, #13
        mul     x6, x6, x2
        lsr     x6, x6, #2              // bytes of a group
        lsr     x3, x3, #2
        madd    x10, x3, x6, x0         // group of row r0
        mov     x0, x6
        add     x1, x1, x3, lsl #4      // out of token 0, row r0
        lsr     x4, x4, #2
        sub     x4, x4, x3              // groups
        lsr     x2, x2, #6              // pairs of blocks
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
        ADR_L   x26, q8b_xq
        ADR_L   x27, q8b_xs
        ADR_L   x12, gn_const
        add     x23, x9, #5             // tiles of up to 6 tokens
        mov     x6, #6
        udiv    x23, x23, x6
        udiv    x6, x9, x23             // x6 tokens each, the first x7 tiles one more
        msub    x7, x6, x23, x9
        ADR_L   x19, gn_tab_d
        add     x24, x29, #GN_LIST      // the list of the tiles: the slots of their x,
        mov     x25, x24                // their code (as a group's first, later), outputs
        mov     x21, #0
        mov     x28, x23
5:
        cmp     x7, #0
        cinc    x3, x6, ne
        csetm   x9, ne
        add     x7, x7, x9
        stp     x26, x27, [x25]
        ldr     x11, [x19, x3, lsl #3]
        ldr     x13, [x19, x3, lsl #3]
        stp     x11, x13, [x25, #16]
        str     x21, [x25, #32]
        add     x25, x25, #GN_ITEM
        mov     x9, #XQ_STRIDE
        madd    x26, x3, x9, x26
        mov     x9, #XS_STRIDE
        madd    x27, x3, x9, x27
        madd    x21, x3, x20, x21
        subs    x28, x28, #1
        b.ne    5b
        mov     x25, #GN_ITEM           // from tile to tile, backwards in every other
        cmp     x8, x0                  // group: its first x are those just used
        csel    x8, x8, x0, lo          // the first group: its first x8 bytes now
        mov     x6, x10
        add     x7, x10, x8
0:
        prfm    pldl2keep, [x6]
        add     x6, x6, #64
        cmp     x6, x7
        b.lo    0b
        add     x9, x10, x0             // the tiles ask for the next group
1:
        mov     x11, x10                // take the group apart
        add     x13, sp, #(Q8_MAX_K / 64 * 32)
        mov     x3, sp
        mov     x17, x2
        add     x7, x11, x8
        movi    v31.16b, #0xFC
        fmov    v30.4s, #0.25
4:
        ldr     q26, [x11]
        fcvtl   v27.4s, v26.4h
        ldp     q0, q1, [x11, #16]
        fcvtl2  v28.4s, v26.8h
        ldr     q2, [x11, #48]
        and     v3.16b, v0.16b, v31.16b
        ldp     q6, q7, [x11, #64]
        shl     v24.16b, v2.16b, #2
        ldr     q8, [x11, #96]
        prfm    pldl1keep, [x7]
        and     v4.16b, v1.16b, v31.16b
        ldp     q12, q13, [x11, #112]
        and     v5.16b, v2.16b, v31.16b
        ldr     q14, [x11, #144]
        sli     v24.16b, v1.16b, #4
        fmul    v27.4s, v27.4s, v30.4s
        fmul    v28.4s, v28.4s, v30.4s
        stp     q3, q4, [x13, #16]
        sli     v24.16b, v0.16b, #6
        and     v9.16b, v6.16b, v31.16b
        ldp     q18, q19, [x11, #160]
        shl     v25.16b, v8.16b, #2
        ldr     q20, [x11, #192]
        prfm    pldl1keep, [x7, #64]
        and     v10.16b, v7.16b, v31.16b
        and     v11.16b, v8.16b, v31.16b
        sli     v25.16b, v7.16b, #4
        stp     q27, q28, [x3]
        stp     q5, q24, [x13, #48]
        stp     q9, q10, [x13, #80]
        sli     v25.16b, v6.16b, #6
        and     v15.16b, v12.16b, v31.16b
        shl     v24.16b, v14.16b, #2
        and     v16.16b, v13.16b, v31.16b
        prfm    pldl1keep, [x7, #128]
        and     v17.16b, v14.16b, v31.16b
        sli     v24.16b, v13.16b, #4
        stp     q11, q25, [x13, #112]
        stp     q15, q16, [x13, #144]
        sli     v24.16b, v12.16b, #6
        and     v21.16b, v18.16b, v31.16b
        shl     v25.16b, v20.16b, #2
        and     v22.16b, v19.16b, v31.16b
        and     v23.16b, v20.16b, v31.16b
        prfm    pldl1keep, [x7, #192]
        sli     v25.16b, v19.16b, #4
        stp     q17, q24, [x13, #176]
        stp     q21, q22, [x13, #208]
        sli     v25.16b, v18.16b, #6
        stp     q23, q25, [x13, #240]
        subs    x17, x17, #1
        add     x11, x11, #208
        add     x13, x13, #272
        add     x3, x3, #32
        add     x7, x7, #208
        b.ne    4b
        mov     x8, #512                // the later groups come from L2
        add     x5, x10, x0
        add     x6, x5, x0
        cmp     x4, #1
        csel    x5, x5, x6, eq          // nothing after the last one
        sub     x5, x5, #192
        mov     x28, x23
        ldr     x7, [x24, #16]
        b       3f
2:
        add     x24, x24, x25
        ldr     x7, [x24, #24]
3:
        ldp     x13, x15, [x24]
        ldr     x21, [x24, #32]
        mov     x6, #XQ_STRIDE
        add     x14, x13, x6, lsl #2
        mov     x6, #XS_STRIDE
        add     x16, x15, x6, lsl #5    // q8b_xf - q8b_xs: 32 slots
        add     x21, x21, x1
        add     x11, sp, #(Q8_MAX_K / 64 * 32)
        mov     x3, sp
        mov     x17, x2
        blr     x7
        subs    x28, x28, #1
        b.ne    2b
        neg     x25, x25
        add     x1, x1, #16
        add     x10, x10, x0
        subs    x4, x4, #1
        b.ne    1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #GN_FRAME
9:
        ret

gn_q5_0:
        cmp     x4, x3
        b.ls    9f
        stp     x29, x30, [sp, #-GN_FRAME]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x29, sp
        .if     (Q8_MAX_K / 64 * 304) % 4096
        .error  "sub sp, #n, lsl #12 takes whole pages"
        .endif
        sub     x12, sp, #(Q8_MAX_K / 64 * 304 / 4096 + 1), lsl #12
        and     sp, x12, #~4095         // the copy at a page's start
        mov     x6, #11
        mul     x6, x6, x2
        lsr     x6, x6, #2              // bytes of a group
        lsr     x3, x3, #2
        madd    x10, x3, x6, x0         // group of row r0
        mov     x0, x6
        add     x1, x1, x3, lsl #4      // out of token 0, row r0
        lsr     x4, x4, #2
        sub     x4, x4, x3              // groups
        lsr     x2, x2, #6              // pairs of blocks
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
        ADR_L   x26, q8b_xq
        ADR_L   x27, q8b_xs
        ADR_L   x12, gn_const
        add     x23, x9, #5             // tiles of up to 6 tokens
        mov     x6, #6
        udiv    x23, x23, x6
        udiv    x6, x9, x23             // x6 tokens each, the first x7 tiles one more
        msub    x7, x6, x23, x9
        ADR_L   x19, gn_tab_d
        add     x24, x29, #GN_LIST      // the list of the tiles: the slots of their x,
        mov     x25, x24                // their code (as a group's first, later), outputs
        mov     x21, #0
        mov     x28, x23
5:
        cmp     x7, #0
        cinc    x3, x6, ne
        csetm   x9, ne
        add     x7, x7, x9
        stp     x26, x27, [x25]
        ldr     x11, [x19, x3, lsl #3]
        ldr     x13, [x19, x3, lsl #3]
        stp     x11, x13, [x25, #16]
        str     x21, [x25, #32]
        add     x25, x25, #GN_ITEM
        mov     x9, #XQ_STRIDE
        madd    x26, x3, x9, x26
        mov     x9, #XS_STRIDE
        madd    x27, x3, x9, x27
        madd    x21, x3, x20, x21
        subs    x28, x28, #1
        b.ne    5b
        mov     x25, #GN_ITEM           // from tile to tile, backwards in every other
        cmp     x8, x0                  // group: its first x are those just used
        csel    x8, x8, x0, lo          // the first group: its first x8 bytes now
        mov     x6, x10
        add     x7, x10, x8
0:
        prfm    pldl2keep, [x6]
        add     x6, x6, #64
        cmp     x6, x7
        b.lo    0b
        add     x9, x10, x0             // the tiles ask for the next group
1:
        mov     x11, x10                // take the group apart
        add     x13, sp, #(Q8_MAX_K / 64 * 32)
        mov     x3, sp
        mov     x17, x2
        add     x7, x11, x8
        movi    v31.16b, #0xF8
        fmov    v30.4s, #0.125
        movi    v29.16b, #4
4:
        ldr     q26, [x11]
        fcvtl   v27.4s, v26.4h
        ldp     q0, q1, [x11, #16]
        fcvtl2  v28.4s, v26.8h
        ldp     q2, q3, [x11, #48]
        and     v5.16b, v0.16b, v31.16b
        ldr     q4, [x11, #80]
        and     v6.16b, v1.16b, v31.16b
        ldp     q13, q14, [x11, #96]
        and     v7.16b, v2.16b, v31.16b
        ldp     q15, q16, [x11, #128]
        and     v8.16b, v3.16b, v31.16b
        prfm    pldl1keep, [x7]
        fmul    v27.4s, v27.4s, v30.4s
        fmul    v28.4s, v28.4s, v30.4s
        and     v9.16b, v4.16b, v31.16b
        shl     v10.16b, v1.16b, #3
        ldr     q17, [x11, #160]
        add     v12.16b, v1.16b, v1.16b
        shl     v11.16b, v3.16b, #3
        stp     q27, q28, [x3]
        stp     q5, q6, [x13, #16]
        bit     v12.16b, v3.16b, v29.16b
        sli     v10.16b, v0.16b, #5
        stp     q7, q8, [x13, #48]
        sli     v11.16b, v2.16b, #5
        and     v18.16b, v13.16b, v31.16b
        and     v19.16b, v14.16b, v31.16b
        prfm    pldl1keep, [x7, #64]
        and     v20.16b, v15.16b, v31.16b
        and     v21.16b, v16.16b, v31.16b
        add     v12.16b, v12.16b, v12.16b
        stp     q9, q10, [x13, #80]
        and     v12.16b, v12.16b, v31.16b
        sli     v12.16b, v4.16b, #5
        and     v22.16b, v17.16b, v31.16b
        shl     v23.16b, v14.16b, #3
        add     v25.16b, v14.16b, v14.16b
        shl     v24.16b, v16.16b, #3
        stp     q11, q12, [x13, #112]
        stp     q18, q19, [x13, #144]
        bit     v25.16b, v16.16b, v29.16b
        sli     v23.16b, v13.16b, #5
        prfm    pldl1keep, [x7, #128]
        stp     q20, q21, [x13, #176]
        sli     v24.16b, v15.16b, #5
        add     v25.16b, v25.16b, v25.16b
        stp     q22, q23, [x13, #208]
        and     v25.16b, v25.16b, v31.16b
        sli     v25.16b, v17.16b, #5
        stp     q24, q25, [x13, #240]
        subs    x17, x17, #1
        add     x11, x11, #176
        add     x13, x13, #272
        add     x3, x3, #32
        add     x7, x7, #176
        b.ne    4b
        mov     x8, #512                // the later groups come from L2
        add     x5, x10, x0
        add     x6, x5, x0
        cmp     x4, #1
        csel    x5, x5, x6, eq          // nothing after the last one
        sub     x5, x5, #192
        mov     x28, x23
        ldr     x7, [x24, #16]
        b       3f
2:
        add     x24, x24, x25
        ldr     x7, [x24, #24]
3:
        ldp     x13, x15, [x24]
        ldr     x21, [x24, #32]
        mov     x6, #XQ_STRIDE
        add     x14, x13, x6, lsl #2
        mov     x6, #XS_STRIDE
        add     x16, x15, x6, lsl #5    // q8b_xf - q8b_xs: 32 slots
        add     x21, x21, x1
        add     x11, sp, #(Q8_MAX_K / 64 * 32)
        mov     x3, sp
        mov     x17, x2
        blr     x7
        subs    x28, x28, #1
        b.ne    2b
        neg     x25, x25
        add     x1, x1, #16
        add     x10, x10, x0
        subs    x4, x4, #1
        b.ne    1b
        mov     sp, x29
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #GN_FRAME
9:
        ret

        .balign 32
gn_s4:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        ldp     q30, q29, [x11]
        ldp     q28, q27, [x11, #32]
        ldr     q8, [x13]
        ldp     q4, q5, [x12]
        ldr     q9, [x13, #(XQ_STRIDE)]
        ldp     q24, q23, [x11, #64]
        ldr     q19, [x13, #(XQ_STRIDE + 16)]
        ldr     q20, [x13, #16]
        ldr     q10, [x13, #(2 * XQ_STRIDE)]
3:
        ldp     q6, q7, [x12]
        sdot    v4.4s, v30.16b, v8.4b[0]
        ldr     q11, [x13, #(3 * XQ_STRIDE)]
        sdot    v5.4s, v30.16b, v9.4b[0]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v6.4s, v30.16b, v10.4b[0]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v7.4s, v30.16b, v11.4b[0]
        sdot    v4.4s, v29.16b, v8.4b[1]
        sdot    v5.4s, v29.16b, v9.4b[1]
        sdot    v6.4s, v29.16b, v10.4b[1]
        sdot    v7.4s, v29.16b, v11.4b[1]
        ldp     q22, q21, [x11, #96]
        sdot    v4.4s, v28.16b, v8.4b[2]
        sdot    v5.4s, v28.16b, v9.4b[2]
        sdot    v6.4s, v28.16b, v10.4b[2]
        sdot    v7.4s, v28.16b, v11.4b[2]
        sdot    v4.4s, v27.16b, v8.4b[3]
        sdot    v5.4s, v27.16b, v9.4b[3]
        prfm    pldl2keep, [x9]
        sdot    v6.4s, v27.16b, v10.4b[3]
        ldp     q26, q25, [x11, #256]
        sdot    v7.4s, v27.16b, v11.4b[3]
        ldr     s8, [x15]
        sdot    v4.4s, v24.16b, v20.4b[0]
        ldr     s9, [x15, #(XS_STRIDE)]
        sdot    v5.4s, v24.16b, v19.4b[0]
        sdot    v6.4s, v24.16b, v18.4b[0]
        sdot    v7.4s, v24.16b, v17.4b[0]
        sdot    v4.4s, v23.16b, v20.4b[1]
        sdot    v5.4s, v23.16b, v19.4b[1]
        ldr     s10, [x15, #(2 * XS_STRIDE)]
        sdot    v6.4s, v23.16b, v18.4b[1]
        ldr     s11, [x15, #(3 * XS_STRIDE)]
        sdot    v7.4s, v23.16b, v17.4b[1]
        sdot    v4.4s, v22.16b, v20.4b[2]
        sdot    v5.4s, v22.16b, v19.4b[2]
        sdot    v6.4s, v22.16b, v18.4b[2]
        sdot    v7.4s, v22.16b, v17.4b[2]
        ldp     q30, q29, [x11, #128]
        sdot    v4.4s, v21.16b, v20.4b[3]
        sdot    v5.4s, v21.16b, v19.4b[3]
        sdot    v6.4s, v21.16b, v18.4b[3]
        sdot    v7.4s, v21.16b, v17.4b[3]
        fmul    v8.4s, v26.4s, v8.s[0]
        fmul    v9.4s, v26.4s, v9.s[0]
        fsub    v4.4s, v4.4s, v31.4s
        fsub    v5.4s, v5.4s, v31.4s
        ldp     q28, q27, [x11, #160]
        fmla    v0.4s, v4.4s, v8.4s
        ldr     q8, [x13, #32]
        fmla    v1.4s, v5.4s, v9.4s
        ldp     q4, q5, [x12]
        fmul    v10.4s, v26.4s, v10.s[0]
        ldr     q9, [x13, #(XQ_STRIDE + 32)]
        fmul    v11.4s, v26.4s, v11.s[0]
        ldp     q24, q23, [x11, #192]
        fsub    v6.4s, v6.4s, v31.4s
        ldr     q19, [x13, #(XQ_STRIDE + 48)]
        fsub    v7.4s, v7.4s, v31.4s
        ldr     q20, [x13, #48]
        fmla    v2.4s, v6.4s, v10.4s
        ldr     q10, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v3.4s, v7.4s, v11.4s
        ldp     q6, q7, [x12]
        prfm    pldl2keep, [x9, #64]
        sdot    v4.4s, v30.16b, v8.4b[0]
        ldr     q11, [x13, #(3 * XQ_STRIDE + 32)]
        sdot    v5.4s, v30.16b, v9.4b[0]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v6.4s, v30.16b, v10.4b[0]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v7.4s, v30.16b, v11.4b[0]
        sdot    v4.4s, v29.16b, v8.4b[1]
        sdot    v5.4s, v29.16b, v9.4b[1]
        sdot    v6.4s, v29.16b, v10.4b[1]
        sdot    v7.4s, v29.16b, v11.4b[1]
        ldp     q22, q21, [x11, #224]
        sdot    v4.4s, v28.16b, v8.4b[2]
        sdot    v5.4s, v28.16b, v9.4b[2]
        sdot    v6.4s, v28.16b, v10.4b[2]
        sdot    v7.4s, v28.16b, v11.4b[2]
        sdot    v4.4s, v27.16b, v8.4b[3]
        sdot    v5.4s, v27.16b, v9.4b[3]
        sdot    v6.4s, v27.16b, v10.4b[3]
        sdot    v7.4s, v27.16b, v11.4b[3]
        ldr     s8, [x15, #4]
        sdot    v4.4s, v24.16b, v20.4b[0]
        ldr     s9, [x15, #(XS_STRIDE + 4)]
        sdot    v5.4s, v24.16b, v19.4b[0]
        sdot    v6.4s, v24.16b, v18.4b[0]
        sdot    v7.4s, v24.16b, v17.4b[0]
        sdot    v4.4s, v23.16b, v20.4b[1]
        sdot    v5.4s, v23.16b, v19.4b[1]
        ldr     s10, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v6.4s, v23.16b, v18.4b[1]
        ldr     s11, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v7.4s, v23.16b, v17.4b[1]
        sdot    v4.4s, v22.16b, v20.4b[2]
        sdot    v5.4s, v22.16b, v19.4b[2]
        sdot    v6.4s, v22.16b, v18.4b[2]
        sdot    v7.4s, v22.16b, v17.4b[2]
        ldp     q30, q29, [x11, #288]
        sdot    v4.4s, v21.16b, v20.4b[3]
        prfm    pldl2keep, [x9, #128]
        sdot    v5.4s, v21.16b, v19.4b[3]
        sdot    v6.4s, v21.16b, v18.4b[3]
        sdot    v7.4s, v21.16b, v17.4b[3]
        fmul    v8.4s, v25.4s, v8.s[0]
        fmul    v9.4s, v25.4s, v9.s[0]
        fsub    v4.4s, v4.4s, v31.4s
        fsub    v5.4s, v5.4s, v31.4s
        ldp     q28, q27, [x11, #320]
        fmla    v0.4s, v4.4s, v8.4s
        ldr     q8, [x13, #64]
        fmla    v1.4s, v5.4s, v9.4s
        ldp     q4, q5, [x12]
        fmul    v10.4s, v25.4s, v10.s[0]
        ldr     q9, [x13, #(XQ_STRIDE + 64)]
        fmul    v11.4s, v25.4s, v11.s[0]
        ldp     q24, q23, [x11, #352]
        fsub    v6.4s, v6.4s, v31.4s
        ldr     q19, [x13, #(XQ_STRIDE + 80)]
        fsub    v7.4s, v7.4s, v31.4s
        ldr     q20, [x13, #80]
        fmla    v2.4s, v6.4s, v10.4s
        ldr     q10, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v3.4s, v7.4s, v11.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #288
        add     x13, x13, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        st1     {v0.4s}, [x6], x20
        st1     {v1.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v3.4s}, [x6], x20
        ret

        .balign 32
gn_s5:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        ldp     q30, q29, [x11]
        ldr     q10, [x13]
        ldp     q5, q6, [x12]
        ldr     q11, [x13, #(XQ_STRIDE)]
        ldp     q28, q27, [x11, #32]
        ldr     q12, [x13, #(2 * XQ_STRIDE)]
        ldp     q7, q8, [x12]
        ldr     q13, [x13, #(3 * XQ_STRIDE)]
3:
        ldr     q9, [x12]
        sdot    v5.4s, v30.16b, v10.4b[0]
        ldr     q14, [x14]
        sdot    v6.4s, v30.16b, v11.4b[0]
        sdot    v7.4s, v30.16b, v12.4b[0]
        ldp     q24, q23, [x11, #64]
        sdot    v8.4s, v30.16b, v13.4b[0]
        ldr     q20, [x13, #16]
        sdot    v9.4s, v30.16b, v14.4b[0]
        ldr     q19, [x13, #(XQ_STRIDE + 16)]
        sdot    v5.4s, v29.16b, v10.4b[1]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v6.4s, v29.16b, v11.4b[1]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v7.4s, v29.16b, v12.4b[1]
        ldr     q16, [x14, #16]
        sdot    v8.4s, v29.16b, v13.4b[1]
        sdot    v9.4s, v29.16b, v14.4b[1]
        sdot    v5.4s, v28.16b, v10.4b[2]
        sdot    v6.4s, v28.16b, v11.4b[2]
        sdot    v7.4s, v28.16b, v12.4b[2]
        sdot    v8.4s, v28.16b, v13.4b[2]
        ldp     q22, q21, [x11, #96]
        sdot    v9.4s, v28.16b, v14.4b[2]
        sdot    v5.4s, v27.16b, v10.4b[3]
        sdot    v6.4s, v27.16b, v11.4b[3]
        sdot    v7.4s, v27.16b, v12.4b[3]
        prfm    pldl2keep, [x9]
        sdot    v8.4s, v27.16b, v13.4b[3]
        sdot    v9.4s, v27.16b, v14.4b[3]
        sdot    v5.4s, v24.16b, v20.4b[0]
        sdot    v6.4s, v24.16b, v19.4b[0]
        sdot    v7.4s, v24.16b, v18.4b[0]
        ldp     q26, q25, [x11, #256]
        sdot    v8.4s, v24.16b, v17.4b[0]
        ldr     s10, [x15]
        sdot    v9.4s, v24.16b, v16.4b[0]
        ldr     s11, [x15, #(XS_STRIDE)]
        sdot    v5.4s, v23.16b, v20.4b[1]
        sdot    v6.4s, v23.16b, v19.4b[1]
        sdot    v7.4s, v23.16b, v18.4b[1]
        sdot    v8.4s, v23.16b, v17.4b[1]
        sdot    v9.4s, v23.16b, v16.4b[1]
        ldr     s12, [x15, #(2 * XS_STRIDE)]
        sdot    v5.4s, v22.16b, v20.4b[2]
        ldr     s13, [x15, #(3 * XS_STRIDE)]
        sdot    v6.4s, v22.16b, v19.4b[2]
        sdot    v7.4s, v22.16b, v18.4b[2]
        sdot    v8.4s, v22.16b, v17.4b[2]
        sdot    v9.4s, v22.16b, v16.4b[2]
        sdot    v5.4s, v21.16b, v20.4b[3]
        ldr     s14, [x15, #(4 * XS_STRIDE)]
        sdot    v6.4s, v21.16b, v19.4b[3]
        sdot    v7.4s, v21.16b, v18.4b[3]
        sdot    v8.4s, v21.16b, v17.4b[3]
        ldp     q30, q29, [x11, #128]
        sdot    v9.4s, v21.16b, v16.4b[3]
        fmul    v10.4s, v26.4s, v10.s[0]
        fmul    v11.4s, v26.4s, v11.s[0]
        fsub    v5.4s, v5.4s, v31.4s
        fsub    v6.4s, v6.4s, v31.4s
        fmla    v0.4s, v5.4s, v10.4s
        ldr     q10, [x13, #32]
        fmla    v1.4s, v6.4s, v11.4s
        ldp     q5, q6, [x12]
        fmul    v12.4s, v26.4s, v12.s[0]
        ldr     q11, [x13, #(XQ_STRIDE + 32)]
        fmul    v13.4s, v26.4s, v13.s[0]
        fsub    v7.4s, v7.4s, v31.4s
        ldp     q28, q27, [x11, #160]
        fsub    v8.4s, v8.4s, v31.4s
        fmla    v2.4s, v7.4s, v12.4s
        ldr     q12, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v3.4s, v8.4s, v13.4s
        ldp     q7, q8, [x12]
        fmul    v14.4s, v26.4s, v14.s[0]
        ldr     q13, [x13, #(3 * XQ_STRIDE + 32)]
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v4.4s, v9.4s, v14.4s
        ldr     q9, [x12]
        prfm    pldl2keep, [x9, #64]
        sdot    v5.4s, v30.16b, v10.4b[0]
        ldr     q14, [x14, #32]
        sdot    v6.4s, v30.16b, v11.4b[0]
        sdot    v7.4s, v30.16b, v12.4b[0]
        ldp     q24, q23, [x11, #192]
        sdot    v8.4s, v30.16b, v13.4b[0]
        ldr     q20, [x13, #48]
        sdot    v9.4s, v30.16b, v14.4b[0]
        ldr     q19, [x13, #(XQ_STRIDE + 48)]
        sdot    v5.4s, v29.16b, v10.4b[1]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v6.4s, v29.16b, v11.4b[1]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v7.4s, v29.16b, v12.4b[1]
        ldr     q16, [x14, #48]
        sdot    v8.4s, v29.16b, v13.4b[1]
        sdot    v9.4s, v29.16b, v14.4b[1]
        sdot    v5.4s, v28.16b, v10.4b[2]
        sdot    v6.4s, v28.16b, v11.4b[2]
        sdot    v7.4s, v28.16b, v12.4b[2]
        sdot    v8.4s, v28.16b, v13.4b[2]
        ldp     q22, q21, [x11, #224]
        sdot    v9.4s, v28.16b, v14.4b[2]
        sdot    v5.4s, v27.16b, v10.4b[3]
        sdot    v6.4s, v27.16b, v11.4b[3]
        sdot    v7.4s, v27.16b, v12.4b[3]
        sdot    v8.4s, v27.16b, v13.4b[3]
        sdot    v9.4s, v27.16b, v14.4b[3]
        sdot    v5.4s, v24.16b, v20.4b[0]
        sdot    v6.4s, v24.16b, v19.4b[0]
        sdot    v7.4s, v24.16b, v18.4b[0]
        sdot    v8.4s, v24.16b, v17.4b[0]
        ldr     s10, [x15, #4]
        sdot    v9.4s, v24.16b, v16.4b[0]
        ldr     s11, [x15, #(XS_STRIDE + 4)]
        sdot    v5.4s, v23.16b, v20.4b[1]
        sdot    v6.4s, v23.16b, v19.4b[1]
        sdot    v7.4s, v23.16b, v18.4b[1]
        sdot    v8.4s, v23.16b, v17.4b[1]
        sdot    v9.4s, v23.16b, v16.4b[1]
        ldr     s12, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v5.4s, v22.16b, v20.4b[2]
        ldr     s13, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v6.4s, v22.16b, v19.4b[2]
        sdot    v7.4s, v22.16b, v18.4b[2]
        sdot    v8.4s, v22.16b, v17.4b[2]
        sdot    v9.4s, v22.16b, v16.4b[2]
        sdot    v5.4s, v21.16b, v20.4b[3]
        ldr     s14, [x15, #(4 * XS_STRIDE + 4)]
        prfm    pldl2keep, [x9, #128]
        sdot    v6.4s, v21.16b, v19.4b[3]
        sdot    v7.4s, v21.16b, v18.4b[3]
        sdot    v8.4s, v21.16b, v17.4b[3]
        ldp     q30, q29, [x11, #288]
        sdot    v9.4s, v21.16b, v16.4b[3]
        fmul    v10.4s, v25.4s, v10.s[0]
        fmul    v11.4s, v25.4s, v11.s[0]
        fsub    v5.4s, v5.4s, v31.4s
        fsub    v6.4s, v6.4s, v31.4s
        fmla    v0.4s, v5.4s, v10.4s
        ldr     q10, [x13, #64]
        fmla    v1.4s, v6.4s, v11.4s
        ldp     q5, q6, [x12]
        fmul    v12.4s, v25.4s, v12.s[0]
        ldr     q11, [x13, #(XQ_STRIDE + 64)]
        fmul    v13.4s, v25.4s, v13.s[0]
        fsub    v7.4s, v7.4s, v31.4s
        ldp     q28, q27, [x11, #320]
        fsub    v8.4s, v8.4s, v31.4s
        fmla    v2.4s, v7.4s, v12.4s
        ldr     q12, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v3.4s, v8.4s, v13.4s
        ldp     q7, q8, [x12]
        fmul    v14.4s, v25.4s, v14.s[0]
        ldr     q13, [x13, #(3 * XQ_STRIDE + 64)]
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v4.4s, v9.4s, v14.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #288
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        st1     {v0.4s}, [x6], x20
        st1     {v1.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v3.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        ret

        .balign 32
gn_s6:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        ldp     q30, q29, [x11]
        ldr     q12, [x13]
        ldp     q6, q7, [x12]
        ldr     q13, [x13, #(XQ_STRIDE)]
        ldr     q14, [x13, #(2 * XQ_STRIDE)]
        ldp     q8, q9, [x12]
        ldr     q15, [x13, #(3 * XQ_STRIDE)]
        ldp     q28, q27, [x11, #32]
        ldr     q16, [x14]
3:
        ldp     q10, q11, [x12]
        sdot    v6.4s, v30.16b, v12.4b[0]
        ldr     q17, [x14, #(XQ_STRIDE)]
        sdot    v7.4s, v30.16b, v13.4b[0]
        sdot    v8.4s, v30.16b, v14.4b[0]
        sdot    v9.4s, v30.16b, v15.4b[0]
        sdot    v10.4s, v30.16b, v16.4b[0]
        sdot    v11.4s, v30.16b, v17.4b[0]
        sdot    v6.4s, v29.16b, v12.4b[1]
        ldp     q24, q23, [x11, #64]
        sdot    v7.4s, v29.16b, v13.4b[1]
        ldr     q20, [x13, #16]
        sdot    v8.4s, v29.16b, v14.4b[1]
        ldr     q19, [x13, #(XQ_STRIDE + 16)]
        sdot    v9.4s, v29.16b, v15.4b[1]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v10.4s, v29.16b, v16.4b[1]
        sdot    v11.4s, v29.16b, v17.4b[1]
        sdot    v6.4s, v28.16b, v12.4b[2]
        sdot    v7.4s, v28.16b, v13.4b[2]
        sdot    v8.4s, v28.16b, v14.4b[2]
        sdot    v9.4s, v28.16b, v15.4b[2]
        sdot    v10.4s, v28.16b, v16.4b[2]
        sdot    v11.4s, v28.16b, v17.4b[2]
        sdot    v6.4s, v27.16b, v12.4b[3]
        sdot    v7.4s, v27.16b, v13.4b[3]
        ldp     q22, q21, [x11, #96]
        sdot    v8.4s, v27.16b, v14.4b[3]
        sdot    v9.4s, v27.16b, v15.4b[3]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 16)]
        prfm    pldl2keep, [x9]
        sdot    v10.4s, v27.16b, v16.4b[3]
        ldr     q16, [x14, #16]
        sdot    v11.4s, v27.16b, v17.4b[3]
        ldr     q17, [x14, #(XQ_STRIDE + 16)]
        sdot    v6.4s, v24.16b, v20.4b[0]
        sdot    v7.4s, v24.16b, v19.4b[0]
        sdot    v8.4s, v24.16b, v18.4b[0]
        sdot    v9.4s, v24.16b, v15.4b[0]
        sdot    v10.4s, v24.16b, v16.4b[0]
        sdot    v11.4s, v24.16b, v17.4b[0]
        sdot    v6.4s, v23.16b, v20.4b[1]
        ldp     q26, q25, [x11, #256]
        sdot    v7.4s, v23.16b, v19.4b[1]
        ldr     s12, [x15]
        sdot    v8.4s, v23.16b, v18.4b[1]
        ldr     s13, [x15, #(XS_STRIDE)]
        sdot    v9.4s, v23.16b, v15.4b[1]
        sdot    v10.4s, v23.16b, v16.4b[1]
        sdot    v11.4s, v23.16b, v17.4b[1]
        sdot    v6.4s, v22.16b, v20.4b[2]
        sdot    v7.4s, v22.16b, v19.4b[2]
        ldr     s14, [x15, #(2 * XS_STRIDE)]
        sdot    v8.4s, v22.16b, v18.4b[2]
        sdot    v9.4s, v22.16b, v15.4b[2]
        sdot    v10.4s, v22.16b, v16.4b[2]
        sdot    v11.4s, v22.16b, v17.4b[2]
        sdot    v6.4s, v21.16b, v20.4b[3]
        sdot    v7.4s, v21.16b, v19.4b[3]
        sdot    v8.4s, v21.16b, v18.4b[3]
        sdot    v9.4s, v21.16b, v15.4b[3]
        ldr     s15, [x15, #(3 * XS_STRIDE)]
        sdot    v10.4s, v21.16b, v16.4b[3]
        ldr     s16, [x15, #(4 * XS_STRIDE)]
        sdot    v11.4s, v21.16b, v17.4b[3]
        ldr     s17, [x15, #(5 * XS_STRIDE)]
        fmul    v12.4s, v26.4s, v12.s[0]
        fmul    v13.4s, v26.4s, v13.s[0]
        ldp     q30, q29, [x11, #128]
        fsub    v6.4s, v6.4s, v31.4s
        fsub    v7.4s, v7.4s, v31.4s
        fmla    v0.4s, v6.4s, v12.4s
        ldr     q12, [x13, #32]
        fmla    v1.4s, v7.4s, v13.4s
        ldp     q6, q7, [x12]
        fmul    v14.4s, v26.4s, v14.s[0]
        ldr     q13, [x13, #(XQ_STRIDE + 32)]
        fmul    v15.4s, v26.4s, v15.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v2.4s, v8.4s, v14.4s
        ldr     q14, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v3.4s, v9.4s, v15.4s
        ldp     q8, q9, [x12]
        fmul    v16.4s, v26.4s, v16.s[0]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 32)]
        fmul    v17.4s, v26.4s, v17.s[0]
        ldp     q28, q27, [x11, #160]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        fmla    v4.4s, v10.4s, v16.4s
        ldr     q16, [x14, #32]
        fmla    v5.4s, v11.4s, v17.4s
        ldp     q10, q11, [x12]
        prfm    pldl2keep, [x9, #64]
        sdot    v6.4s, v30.16b, v12.4b[0]
        ldr     q17, [x14, #(XQ_STRIDE + 32)]
        sdot    v7.4s, v30.16b, v13.4b[0]
        sdot    v8.4s, v30.16b, v14.4b[0]
        sdot    v9.4s, v30.16b, v15.4b[0]
        sdot    v10.4s, v30.16b, v16.4b[0]
        sdot    v11.4s, v30.16b, v17.4b[0]
        sdot    v6.4s, v29.16b, v12.4b[1]
        ldp     q24, q23, [x11, #192]
        sdot    v7.4s, v29.16b, v13.4b[1]
        ldr     q20, [x13, #48]
        sdot    v8.4s, v29.16b, v14.4b[1]
        ldr     q19, [x13, #(XQ_STRIDE + 48)]
        sdot    v9.4s, v29.16b, v15.4b[1]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v10.4s, v29.16b, v16.4b[1]
        sdot    v11.4s, v29.16b, v17.4b[1]
        sdot    v6.4s, v28.16b, v12.4b[2]
        sdot    v7.4s, v28.16b, v13.4b[2]
        sdot    v8.4s, v28.16b, v14.4b[2]
        sdot    v9.4s, v28.16b, v15.4b[2]
        sdot    v10.4s, v28.16b, v16.4b[2]
        sdot    v11.4s, v28.16b, v17.4b[2]
        sdot    v6.4s, v27.16b, v12.4b[3]
        sdot    v7.4s, v27.16b, v13.4b[3]
        ldp     q22, q21, [x11, #224]
        sdot    v8.4s, v27.16b, v14.4b[3]
        sdot    v9.4s, v27.16b, v15.4b[3]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v10.4s, v27.16b, v16.4b[3]
        ldr     q16, [x14, #48]
        sdot    v11.4s, v27.16b, v17.4b[3]
        ldr     q17, [x14, #(XQ_STRIDE + 48)]
        sdot    v6.4s, v24.16b, v20.4b[0]
        sdot    v7.4s, v24.16b, v19.4b[0]
        sdot    v8.4s, v24.16b, v18.4b[0]
        sdot    v9.4s, v24.16b, v15.4b[0]
        sdot    v10.4s, v24.16b, v16.4b[0]
        sdot    v11.4s, v24.16b, v17.4b[0]
        sdot    v6.4s, v23.16b, v20.4b[1]
        sdot    v7.4s, v23.16b, v19.4b[1]
        ldr     s12, [x15, #4]
        sdot    v8.4s, v23.16b, v18.4b[1]
        ldr     s13, [x15, #(XS_STRIDE + 4)]
        sdot    v9.4s, v23.16b, v15.4b[1]
        sdot    v10.4s, v23.16b, v16.4b[1]
        sdot    v11.4s, v23.16b, v17.4b[1]
        sdot    v6.4s, v22.16b, v20.4b[2]
        sdot    v7.4s, v22.16b, v19.4b[2]
        ldr     s14, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v8.4s, v22.16b, v18.4b[2]
        sdot    v9.4s, v22.16b, v15.4b[2]
        sdot    v10.4s, v22.16b, v16.4b[2]
        sdot    v11.4s, v22.16b, v17.4b[2]
        sdot    v6.4s, v21.16b, v20.4b[3]
        sdot    v7.4s, v21.16b, v19.4b[3]
        prfm    pldl2keep, [x9, #128]
        sdot    v8.4s, v21.16b, v18.4b[3]
        sdot    v9.4s, v21.16b, v15.4b[3]
        ldr     s15, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v10.4s, v21.16b, v16.4b[3]
        ldr     s16, [x15, #(4 * XS_STRIDE + 4)]
        sdot    v11.4s, v21.16b, v17.4b[3]
        ldr     s17, [x15, #(5 * XS_STRIDE + 4)]
        fmul    v12.4s, v25.4s, v12.s[0]
        fmul    v13.4s, v25.4s, v13.s[0]
        ldp     q30, q29, [x11, #288]
        fsub    v6.4s, v6.4s, v31.4s
        fsub    v7.4s, v7.4s, v31.4s
        fmla    v0.4s, v6.4s, v12.4s
        ldr     q12, [x13, #64]
        fmla    v1.4s, v7.4s, v13.4s
        ldp     q6, q7, [x12]
        fmul    v14.4s, v25.4s, v14.s[0]
        ldr     q13, [x13, #(XQ_STRIDE + 64)]
        fmul    v15.4s, v25.4s, v15.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v2.4s, v8.4s, v14.4s
        ldr     q14, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v3.4s, v9.4s, v15.4s
        ldp     q8, q9, [x12]
        fmul    v16.4s, v25.4s, v16.s[0]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 64)]
        fmul    v17.4s, v25.4s, v17.s[0]
        ldp     q28, q27, [x11, #320]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        fmla    v4.4s, v10.4s, v16.4s
        ldr     q16, [x14, #64]
        fmla    v5.4s, v11.4s, v17.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #288
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        st1     {v0.4s}, [x6], x20
        st1     {v1.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v3.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v5.4s}, [x6], x20
        ret

        .balign 32
gn_s7:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movi    v6.4s, #0
        ldp     q30, q29, [x11]
        ldr     q14, [x13]
        ldp     q7, q8, [x12]
        ldr     q15, [x13, #(XQ_STRIDE)]
        ldr     q16, [x13, #(2 * XQ_STRIDE)]
        ldp     q9, q10, [x12]
        ldr     q17, [x13, #(3 * XQ_STRIDE)]
        ldp     q28, q27, [x11, #32]
        ldr     q18, [x14]
        ldp     q11, q12, [x12]
        ldr     q19, [x14, #(XQ_STRIDE)]
3:
        ldr     q13, [x12]
        sdot    v7.4s, v30.16b, v14.4b[0]
        ldr     q20, [x14, #(2 * XQ_STRIDE)]
        sdot    v8.4s, v30.16b, v15.4b[0]
        sdot    v9.4s, v30.16b, v16.4b[0]
        sdot    v10.4s, v30.16b, v17.4b[0]
        sdot    v11.4s, v30.16b, v18.4b[0]
        sdot    v12.4s, v30.16b, v19.4b[0]
        sdot    v13.4s, v30.16b, v20.4b[0]
        sdot    v7.4s, v29.16b, v14.4b[1]
        sdot    v8.4s, v29.16b, v15.4b[1]
        sdot    v9.4s, v29.16b, v16.4b[1]
        sdot    v10.4s, v29.16b, v17.4b[1]
        ldp     q24, q23, [x11, #64]
        sdot    v11.4s, v29.16b, v18.4b[1]
        ldr     q22, [x13, #16]
        sdot    v12.4s, v29.16b, v19.4b[1]
        ldr     q21, [x13, #(XQ_STRIDE + 16)]
        sdot    v13.4s, v29.16b, v20.4b[1]
        sdot    v7.4s, v28.16b, v14.4b[2]
        sdot    v8.4s, v28.16b, v15.4b[2]
        sdot    v9.4s, v28.16b, v16.4b[2]
        sdot    v10.4s, v28.16b, v17.4b[2]
        sdot    v11.4s, v28.16b, v18.4b[2]
        sdot    v12.4s, v28.16b, v19.4b[2]
        sdot    v13.4s, v28.16b, v20.4b[2]
        sdot    v7.4s, v27.16b, v14.4b[3]
        sdot    v8.4s, v27.16b, v15.4b[3]
        ldp     q30, q29, [x11, #96]
        sdot    v9.4s, v27.16b, v16.4b[3]
        ldr     q16, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v10.4s, v27.16b, v17.4b[3]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 16)]
        prfm    pldl2keep, [x9]
        sdot    v11.4s, v27.16b, v18.4b[3]
        ldr     q18, [x14, #16]
        sdot    v12.4s, v27.16b, v19.4b[3]
        ldr     q19, [x14, #(XQ_STRIDE + 16)]
        sdot    v13.4s, v27.16b, v20.4b[3]
        ldr     q20, [x14, #(2 * XQ_STRIDE + 16)]
        sdot    v7.4s, v24.16b, v22.4b[0]
        sdot    v8.4s, v24.16b, v21.4b[0]
        sdot    v9.4s, v24.16b, v16.4b[0]
        sdot    v10.4s, v24.16b, v17.4b[0]
        sdot    v11.4s, v24.16b, v18.4b[0]
        sdot    v12.4s, v24.16b, v19.4b[0]
        sdot    v13.4s, v24.16b, v20.4b[0]
        sdot    v7.4s, v23.16b, v22.4b[1]
        sdot    v8.4s, v23.16b, v21.4b[1]
        sdot    v9.4s, v23.16b, v16.4b[1]
        sdot    v10.4s, v23.16b, v17.4b[1]
        ldp     q26, q25, [x11, #256]
        sdot    v11.4s, v23.16b, v18.4b[1]
        ldr     s14, [x15]
        sdot    v12.4s, v23.16b, v19.4b[1]
        ldr     s15, [x15, #(XS_STRIDE)]
        sdot    v13.4s, v23.16b, v20.4b[1]
        sdot    v7.4s, v30.16b, v22.4b[2]
        sdot    v8.4s, v30.16b, v21.4b[2]
        sdot    v9.4s, v30.16b, v16.4b[2]
        sdot    v10.4s, v30.16b, v17.4b[2]
        sdot    v11.4s, v30.16b, v18.4b[2]
        sdot    v12.4s, v30.16b, v19.4b[2]
        sdot    v13.4s, v30.16b, v20.4b[2]
        sdot    v7.4s, v29.16b, v22.4b[3]
        sdot    v8.4s, v29.16b, v21.4b[3]
        sdot    v9.4s, v29.16b, v16.4b[3]
        ldr     s16, [x15, #(2 * XS_STRIDE)]
        sdot    v10.4s, v29.16b, v17.4b[3]
        ldr     s17, [x15, #(3 * XS_STRIDE)]
        sdot    v11.4s, v29.16b, v18.4b[3]
        ldr     s18, [x15, #(4 * XS_STRIDE)]
        sdot    v12.4s, v29.16b, v19.4b[3]
        ldr     s19, [x15, #(5 * XS_STRIDE)]
        sdot    v13.4s, v29.16b, v20.4b[3]
        fmul    v14.4s, v26.4s, v14.s[0]
        fmul    v15.4s, v26.4s, v15.s[0]
        ldr     s20, [x15, #(6 * XS_STRIDE)]
        fsub    v7.4s, v7.4s, v31.4s
        fsub    v8.4s, v8.4s, v31.4s
        ldp     q28, q27, [x11, #128]
        fmla    v0.4s, v7.4s, v14.4s
        ldr     q14, [x13, #32]
        fmla    v1.4s, v8.4s, v15.4s
        ldp     q7, q8, [x12]
        fmul    v16.4s, v26.4s, v16.s[0]
        ldr     q15, [x13, #(XQ_STRIDE + 32)]
        fmul    v17.4s, v26.4s, v17.s[0]
        fsub    v9.4s, v9.4s, v31.4s
        fsub    v10.4s, v10.4s, v31.4s
        fmla    v2.4s, v9.4s, v16.4s
        ldr     q16, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v3.4s, v10.4s, v17.4s
        ldp     q9, q10, [x12]
        fmul    v18.4s, v26.4s, v18.s[0]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 32)]
        fmul    v19.4s, v26.4s, v19.s[0]
        fsub    v11.4s, v11.4s, v31.4s
        fsub    v12.4s, v12.4s, v31.4s
        ldp     q24, q23, [x11, #160]
        fmla    v4.4s, v11.4s, v18.4s
        ldr     q18, [x14, #32]
        fmla    v5.4s, v12.4s, v19.4s
        ldp     q11, q12, [x12]
        fmul    v20.4s, v26.4s, v20.s[0]
        ldr     q19, [x14, #(XQ_STRIDE + 32)]
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v6.4s, v13.4s, v20.4s
        ldr     q13, [x12]
        prfm    pldl2keep, [x9, #64]
        sdot    v7.4s, v28.16b, v14.4b[0]
        ldr     q20, [x14, #(2 * XQ_STRIDE + 32)]
        sdot    v8.4s, v28.16b, v15.4b[0]
        sdot    v9.4s, v28.16b, v16.4b[0]
        sdot    v10.4s, v28.16b, v17.4b[0]
        sdot    v11.4s, v28.16b, v18.4b[0]
        sdot    v12.4s, v28.16b, v19.4b[0]
        sdot    v13.4s, v28.16b, v20.4b[0]
        sdot    v7.4s, v27.16b, v14.4b[1]
        sdot    v8.4s, v27.16b, v15.4b[1]
        sdot    v9.4s, v27.16b, v16.4b[1]
        sdot    v10.4s, v27.16b, v17.4b[1]
        ldr     q22, [x13, #48]
        sdot    v11.4s, v27.16b, v18.4b[1]
        ldp     q30, q29, [x11, #192]
        sdot    v12.4s, v27.16b, v19.4b[1]
        ldr     q21, [x13, #(XQ_STRIDE + 48)]
        sdot    v13.4s, v27.16b, v20.4b[1]
        sdot    v7.4s, v24.16b, v14.4b[2]
        sdot    v8.4s, v24.16b, v15.4b[2]
        sdot    v9.4s, v24.16b, v16.4b[2]
        sdot    v10.4s, v24.16b, v17.4b[2]
        sdot    v11.4s, v24.16b, v18.4b[2]
        sdot    v12.4s, v24.16b, v19.4b[2]
        sdot    v13.4s, v24.16b, v20.4b[2]
        sdot    v7.4s, v23.16b, v14.4b[3]
        sdot    v8.4s, v23.16b, v15.4b[3]
        ldp     q28, q27, [x11, #224]
        sdot    v9.4s, v23.16b, v16.4b[3]
        ldr     q16, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v10.4s, v23.16b, v17.4b[3]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v11.4s, v23.16b, v18.4b[3]
        ldr     q18, [x14, #48]
        sdot    v12.4s, v23.16b, v19.4b[3]
        ldr     q19, [x14, #(XQ_STRIDE + 48)]
        sdot    v13.4s, v23.16b, v20.4b[3]
        ldr     q20, [x14, #(2 * XQ_STRIDE + 48)]
        sdot    v7.4s, v30.16b, v22.4b[0]
        sdot    v8.4s, v30.16b, v21.4b[0]
        sdot    v9.4s, v30.16b, v16.4b[0]
        sdot    v10.4s, v30.16b, v17.4b[0]
        sdot    v11.4s, v30.16b, v18.4b[0]
        sdot    v12.4s, v30.16b, v19.4b[0]
        sdot    v13.4s, v30.16b, v20.4b[0]
        sdot    v7.4s, v29.16b, v22.4b[1]
        sdot    v8.4s, v29.16b, v21.4b[1]
        sdot    v9.4s, v29.16b, v16.4b[1]
        sdot    v10.4s, v29.16b, v17.4b[1]
        sdot    v11.4s, v29.16b, v18.4b[1]
        ldr     s14, [x15, #4]
        sdot    v12.4s, v29.16b, v19.4b[1]
        ldr     s15, [x15, #(XS_STRIDE + 4)]
        sdot    v13.4s, v29.16b, v20.4b[1]
        sdot    v7.4s, v28.16b, v22.4b[2]
        sdot    v8.4s, v28.16b, v21.4b[2]
        sdot    v9.4s, v28.16b, v16.4b[2]
        sdot    v10.4s, v28.16b, v17.4b[2]
        sdot    v11.4s, v28.16b, v18.4b[2]
        sdot    v12.4s, v28.16b, v19.4b[2]
        sdot    v13.4s, v28.16b, v20.4b[2]
        sdot    v7.4s, v27.16b, v22.4b[3]
        sdot    v8.4s, v27.16b, v21.4b[3]
        prfm    pldl2keep, [x9, #128]
        sdot    v9.4s, v27.16b, v16.4b[3]
        ldr     s16, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v10.4s, v27.16b, v17.4b[3]
        ldr     s17, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v11.4s, v27.16b, v18.4b[3]
        ldr     s18, [x15, #(4 * XS_STRIDE + 4)]
        sdot    v12.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(5 * XS_STRIDE + 4)]
        sdot    v13.4s, v27.16b, v20.4b[3]
        fmul    v14.4s, v25.4s, v14.s[0]
        fmul    v15.4s, v25.4s, v15.s[0]
        ldr     s20, [x15, #(6 * XS_STRIDE + 4)]
        fsub    v7.4s, v7.4s, v31.4s
        fsub    v8.4s, v8.4s, v31.4s
        ldp     q30, q29, [x11, #288]
        fmla    v0.4s, v7.4s, v14.4s
        ldr     q14, [x13, #64]
        fmla    v1.4s, v8.4s, v15.4s
        ldp     q7, q8, [x12]
        fmul    v16.4s, v25.4s, v16.s[0]
        ldr     q15, [x13, #(XQ_STRIDE + 64)]
        fmul    v17.4s, v25.4s, v17.s[0]
        fsub    v9.4s, v9.4s, v31.4s
        fsub    v10.4s, v10.4s, v31.4s
        fmla    v2.4s, v9.4s, v16.4s
        ldr     q16, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v3.4s, v10.4s, v17.4s
        ldp     q9, q10, [x12]
        fmul    v18.4s, v25.4s, v18.s[0]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 64)]
        fmul    v19.4s, v25.4s, v19.s[0]
        fsub    v11.4s, v11.4s, v31.4s
        fsub    v12.4s, v12.4s, v31.4s
        ldp     q28, q27, [x11, #320]
        fmla    v4.4s, v11.4s, v18.4s
        ldr     q18, [x14, #64]
        fmla    v5.4s, v12.4s, v19.4s
        ldp     q11, q12, [x12]
        fmul    v20.4s, v25.4s, v20.s[0]
        ldr     q19, [x14, #(XQ_STRIDE + 64)]
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v6.4s, v13.4s, v20.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #288
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        st1     {v0.4s}, [x6], x20
        st1     {v1.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v3.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v5.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        ret

        .balign 32
gn_s8:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movi    v6.4s, #0
        movi    v7.4s, #0
        ldp     q30, q29, [x11]
        ldr     q16, [x13]
        ldp     q8, q9, [x12]
        ldr     q17, [x13, #(XQ_STRIDE)]
        ldr     q18, [x13, #(2 * XQ_STRIDE)]
        ldp     q10, q11, [x12]
        ldr     q19, [x13, #(3 * XQ_STRIDE)]
        ldr     q20, [x14]
        ldp     q12, q13, [x12]
        ldr     q21, [x14, #(XQ_STRIDE)]
        ldp     q28, q27, [x11, #32]
        ldr     q22, [x14, #(2 * XQ_STRIDE)]
3:
        ldp     q14, q15, [x12]
        sdot    v8.4s, v30.16b, v16.4b[0]
        ldr     q23, [x14, #(3 * XQ_STRIDE)]
        sdot    v9.4s, v30.16b, v17.4b[0]
        sdot    v10.4s, v30.16b, v18.4b[0]
        sdot    v11.4s, v30.16b, v19.4b[0]
        sdot    v12.4s, v30.16b, v20.4b[0]
        sdot    v13.4s, v30.16b, v21.4b[0]
        sdot    v14.4s, v30.16b, v22.4b[0]
        sdot    v15.4s, v30.16b, v23.4b[0]
        sdot    v8.4s, v29.16b, v16.4b[1]
        sdot    v9.4s, v29.16b, v17.4b[1]
        sdot    v10.4s, v29.16b, v18.4b[1]
        sdot    v11.4s, v29.16b, v19.4b[1]
        sdot    v12.4s, v29.16b, v20.4b[1]
        sdot    v13.4s, v29.16b, v21.4b[1]
        sdot    v14.4s, v29.16b, v22.4b[1]
        ldr     q24, [x13, #16]
        sdot    v15.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #64]
        sdot    v8.4s, v28.16b, v16.4b[2]
        sdot    v9.4s, v28.16b, v17.4b[2]
        sdot    v10.4s, v28.16b, v18.4b[2]
        sdot    v11.4s, v28.16b, v19.4b[2]
        sdot    v12.4s, v28.16b, v20.4b[2]
        sdot    v13.4s, v28.16b, v21.4b[2]
        sdot    v14.4s, v28.16b, v22.4b[2]
        sdot    v15.4s, v28.16b, v23.4b[2]
        sdot    v8.4s, v27.16b, v16.4b[3]
        sdot    v9.4s, v27.16b, v17.4b[3]
        ldr     q17, [x13, #(XQ_STRIDE + 16)]
        sdot    v10.4s, v27.16b, v18.4b[3]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v11.4s, v27.16b, v19.4b[3]
        ldr     q19, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v12.4s, v27.16b, v20.4b[3]
        ldr     q20, [x14, #16]
        prfm    pldl2keep, [x9]
        sdot    v13.4s, v27.16b, v21.4b[3]
        ldr     q21, [x14, #(XQ_STRIDE + 16)]
        sdot    v14.4s, v27.16b, v22.4b[3]
        ldr     q22, [x14, #(2 * XQ_STRIDE + 16)]
        sdot    v15.4s, v27.16b, v23.4b[3]
        ldr     q23, [x14, #(3 * XQ_STRIDE + 16)]
        sdot    v8.4s, v30.16b, v24.4b[0]
        ldp     q28, q27, [x11, #96]
        sdot    v9.4s, v30.16b, v17.4b[0]
        sdot    v10.4s, v30.16b, v18.4b[0]
        sdot    v11.4s, v30.16b, v19.4b[0]
        sdot    v12.4s, v30.16b, v20.4b[0]
        sdot    v13.4s, v30.16b, v21.4b[0]
        sdot    v14.4s, v30.16b, v22.4b[0]
        sdot    v15.4s, v30.16b, v23.4b[0]
        sdot    v8.4s, v29.16b, v24.4b[1]
        sdot    v9.4s, v29.16b, v17.4b[1]
        sdot    v10.4s, v29.16b, v18.4b[1]
        sdot    v11.4s, v29.16b, v19.4b[1]
        sdot    v12.4s, v29.16b, v20.4b[1]
        sdot    v13.4s, v29.16b, v21.4b[1]
        sdot    v14.4s, v29.16b, v22.4b[1]
        ldp     q26, q25, [x11, #256]
        sdot    v15.4s, v29.16b, v23.4b[1]
        ldr     s16, [x15]
        sdot    v8.4s, v28.16b, v24.4b[2]
        sdot    v9.4s, v28.16b, v17.4b[2]
        sdot    v10.4s, v28.16b, v18.4b[2]
        sdot    v11.4s, v28.16b, v19.4b[2]
        sdot    v12.4s, v28.16b, v20.4b[2]
        sdot    v13.4s, v28.16b, v21.4b[2]
        sdot    v14.4s, v28.16b, v22.4b[2]
        sdot    v15.4s, v28.16b, v23.4b[2]
        sdot    v8.4s, v27.16b, v24.4b[3]
        sdot    v9.4s, v27.16b, v17.4b[3]
        ldr     s17, [x15, #(XS_STRIDE)]
        sdot    v10.4s, v27.16b, v18.4b[3]
        ldr     s18, [x15, #(2 * XS_STRIDE)]
        sdot    v11.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(3 * XS_STRIDE)]
        sdot    v12.4s, v27.16b, v20.4b[3]
        ldr     s20, [x15, #(4 * XS_STRIDE)]
        sdot    v13.4s, v27.16b, v21.4b[3]
        ldr     s21, [x15, #(5 * XS_STRIDE)]
        sdot    v14.4s, v27.16b, v22.4b[3]
        sdot    v15.4s, v27.16b, v23.4b[3]
        fmul    v16.4s, v26.4s, v16.s[0]
        fmul    v17.4s, v26.4s, v17.s[0]
        ldr     s22, [x15, #(6 * XS_STRIDE)]
        fsub    v8.4s, v8.4s, v31.4s
        ldr     s23, [x15, #(7 * XS_STRIDE)]
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v0.4s, v8.4s, v16.4s
        fmla    v1.4s, v9.4s, v17.4s
        ldp     q30, q29, [x11, #128]
        fmul    v18.4s, v26.4s, v18.s[0]
        ldr     q16, [x13, #32]
        fmul    v19.4s, v26.4s, v19.s[0]
        ldp     q8, q9, [x12]
        fsub    v10.4s, v10.4s, v31.4s
        ldr     q17, [x13, #(XQ_STRIDE + 32)]
        fsub    v11.4s, v11.4s, v31.4s
        fmla    v2.4s, v10.4s, v18.4s
        ldr     q18, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v3.4s, v11.4s, v19.4s
        ldp     q10, q11, [x12]
        fmul    v20.4s, v26.4s, v20.s[0]
        ldr     q19, [x13, #(3 * XQ_STRIDE + 32)]
        fmul    v21.4s, v26.4s, v21.s[0]
        fsub    v12.4s, v12.4s, v31.4s
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v4.4s, v12.4s, v20.4s
        ldr     q20, [x14, #32]
        fmla    v5.4s, v13.4s, v21.4s
        ldp     q12, q13, [x12]
        fmul    v22.4s, v26.4s, v22.s[0]
        ldr     q21, [x14, #(XQ_STRIDE + 32)]
        fmul    v23.4s, v26.4s, v23.s[0]
        fsub    v14.4s, v14.4s, v31.4s
        fsub    v15.4s, v15.4s, v31.4s
        ldp     q28, q27, [x11, #160]
        fmla    v6.4s, v14.4s, v22.4s
        ldr     q22, [x14, #(2 * XQ_STRIDE + 32)]
        fmla    v7.4s, v15.4s, v23.4s
        ldp     q14, q15, [x12]
        prfm    pldl2keep, [x9, #64]
        sdot    v8.4s, v30.16b, v16.4b[0]
        ldr     q23, [x14, #(3 * XQ_STRIDE + 32)]
        sdot    v9.4s, v30.16b, v17.4b[0]
        sdot    v10.4s, v30.16b, v18.4b[0]
        sdot    v11.4s, v30.16b, v19.4b[0]
        sdot    v12.4s, v30.16b, v20.4b[0]
        sdot    v13.4s, v30.16b, v21.4b[0]
        sdot    v14.4s, v30.16b, v22.4b[0]
        sdot    v15.4s, v30.16b, v23.4b[0]
        sdot    v8.4s, v29.16b, v16.4b[1]
        sdot    v9.4s, v29.16b, v17.4b[1]
        sdot    v10.4s, v29.16b, v18.4b[1]
        sdot    v11.4s, v29.16b, v19.4b[1]
        sdot    v12.4s, v29.16b, v20.4b[1]
        sdot    v13.4s, v29.16b, v21.4b[1]
        sdot    v14.4s, v29.16b, v22.4b[1]
        ldr     q24, [x13, #48]
        sdot    v15.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #192]
        sdot    v8.4s, v28.16b, v16.4b[2]
        sdot    v9.4s, v28.16b, v17.4b[2]
        sdot    v10.4s, v28.16b, v18.4b[2]
        sdot    v11.4s, v28.16b, v19.4b[2]
        sdot    v12.4s, v28.16b, v20.4b[2]
        sdot    v13.4s, v28.16b, v21.4b[2]
        sdot    v14.4s, v28.16b, v22.4b[2]
        sdot    v15.4s, v28.16b, v23.4b[2]
        sdot    v8.4s, v27.16b, v16.4b[3]
        sdot    v9.4s, v27.16b, v17.4b[3]
        ldr     q17, [x13, #(XQ_STRIDE + 48)]
        sdot    v10.4s, v27.16b, v18.4b[3]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v11.4s, v27.16b, v19.4b[3]
        ldr     q19, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v12.4s, v27.16b, v20.4b[3]
        ldr     q20, [x14, #48]
        sdot    v13.4s, v27.16b, v21.4b[3]
        ldr     q21, [x14, #(XQ_STRIDE + 48)]
        sdot    v14.4s, v27.16b, v22.4b[3]
        ldr     q22, [x14, #(2 * XQ_STRIDE + 48)]
        sdot    v15.4s, v27.16b, v23.4b[3]
        ldr     q23, [x14, #(3 * XQ_STRIDE + 48)]
        sdot    v8.4s, v30.16b, v24.4b[0]
        ldp     q28, q27, [x11, #224]
        sdot    v9.4s, v30.16b, v17.4b[0]
        sdot    v10.4s, v30.16b, v18.4b[0]
        sdot    v11.4s, v30.16b, v19.4b[0]
        sdot    v12.4s, v30.16b, v20.4b[0]
        sdot    v13.4s, v30.16b, v21.4b[0]
        sdot    v14.4s, v30.16b, v22.4b[0]
        sdot    v15.4s, v30.16b, v23.4b[0]
        sdot    v8.4s, v29.16b, v24.4b[1]
        sdot    v9.4s, v29.16b, v17.4b[1]
        sdot    v10.4s, v29.16b, v18.4b[1]
        sdot    v11.4s, v29.16b, v19.4b[1]
        sdot    v12.4s, v29.16b, v20.4b[1]
        sdot    v13.4s, v29.16b, v21.4b[1]
        sdot    v14.4s, v29.16b, v22.4b[1]
        sdot    v15.4s, v29.16b, v23.4b[1]
        ldr     s16, [x15, #4]
        sdot    v8.4s, v28.16b, v24.4b[2]
        sdot    v9.4s, v28.16b, v17.4b[2]
        sdot    v10.4s, v28.16b, v18.4b[2]
        sdot    v11.4s, v28.16b, v19.4b[2]
        sdot    v12.4s, v28.16b, v20.4b[2]
        sdot    v13.4s, v28.16b, v21.4b[2]
        sdot    v14.4s, v28.16b, v22.4b[2]
        sdot    v15.4s, v28.16b, v23.4b[2]
        sdot    v8.4s, v27.16b, v24.4b[3]
        sdot    v9.4s, v27.16b, v17.4b[3]
        ldr     s17, [x15, #(XS_STRIDE + 4)]
        prfm    pldl2keep, [x9, #128]
        sdot    v10.4s, v27.16b, v18.4b[3]
        ldr     s18, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v11.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v12.4s, v27.16b, v20.4b[3]
        ldr     s20, [x15, #(4 * XS_STRIDE + 4)]
        sdot    v13.4s, v27.16b, v21.4b[3]
        ldr     s21, [x15, #(5 * XS_STRIDE + 4)]
        sdot    v14.4s, v27.16b, v22.4b[3]
        sdot    v15.4s, v27.16b, v23.4b[3]
        fmul    v16.4s, v25.4s, v16.s[0]
        fmul    v17.4s, v25.4s, v17.s[0]
        ldr     s22, [x15, #(6 * XS_STRIDE + 4)]
        fsub    v8.4s, v8.4s, v31.4s
        ldr     s23, [x15, #(7 * XS_STRIDE + 4)]
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v0.4s, v8.4s, v16.4s
        fmla    v1.4s, v9.4s, v17.4s
        ldp     q30, q29, [x11, #288]
        fmul    v18.4s, v25.4s, v18.s[0]
        ldr     q16, [x13, #64]
        fmul    v19.4s, v25.4s, v19.s[0]
        ldp     q8, q9, [x12]
        fsub    v10.4s, v10.4s, v31.4s
        ldr     q17, [x13, #(XQ_STRIDE + 64)]
        fsub    v11.4s, v11.4s, v31.4s
        fmla    v2.4s, v10.4s, v18.4s
        ldr     q18, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v3.4s, v11.4s, v19.4s
        ldp     q10, q11, [x12]
        fmul    v20.4s, v25.4s, v20.s[0]
        ldr     q19, [x13, #(3 * XQ_STRIDE + 64)]
        fmul    v21.4s, v25.4s, v21.s[0]
        fsub    v12.4s, v12.4s, v31.4s
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v4.4s, v12.4s, v20.4s
        ldr     q20, [x14, #64]
        fmla    v5.4s, v13.4s, v21.4s
        ldp     q12, q13, [x12]
        fmul    v22.4s, v25.4s, v22.s[0]
        ldr     q21, [x14, #(XQ_STRIDE + 64)]
        fmul    v23.4s, v25.4s, v23.s[0]
        fsub    v14.4s, v14.4s, v31.4s
        fsub    v15.4s, v15.4s, v31.4s
        ldp     q28, q27, [x11, #320]
        fmla    v6.4s, v14.4s, v22.4s
        ldr     q22, [x14, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v15.4s, v23.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #288
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        st1     {v0.4s}, [x6], x20
        st1     {v1.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v3.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v5.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        st1     {v7.4s}, [x6], x20
        ret

        .balign 32
gn_sm4:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        ldp     q30, q29, [x11]
        ldp     q28, q27, [x11, #32]
        ldr     q8, [x13]
        ldp     q4, q5, [x12]
        ldr     q9, [x13, #(XQ_STRIDE)]
        ldp     q20, q19, [x11, #64]
        ldr     q10, [x13, #(2 * XQ_STRIDE)]
        ldp     q6, q7, [x12]
        ldr     q11, [x13, #(3 * XQ_STRIDE)]
3:
        ldr     q16, [x13, #16]
        sdot    v4.4s, v30.16b, v8.4b[0]
        ldr     q15, [x13, #(XQ_STRIDE + 16)]
        sdot    v5.4s, v30.16b, v9.4b[0]
        ldr     q14, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v6.4s, v30.16b, v10.4b[0]
        ldr     q13, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v7.4s, v30.16b, v11.4b[0]
        sdot    v4.4s, v29.16b, v8.4b[1]
        sdot    v5.4s, v29.16b, v9.4b[1]
        sdot    v6.4s, v29.16b, v10.4b[1]
        sdot    v7.4s, v29.16b, v11.4b[1]
        ldp     q18, q17, [x11, #96]
        sdot    v4.4s, v28.16b, v8.4b[2]
        sdot    v5.4s, v28.16b, v9.4b[2]
        sdot    v6.4s, v28.16b, v10.4b[2]
        sdot    v7.4s, v28.16b, v11.4b[2]
        sdot    v4.4s, v27.16b, v8.4b[3]
        sdot    v5.4s, v27.16b, v9.4b[3]
        sdot    v6.4s, v27.16b, v10.4b[3]
        ldp     q26, q25, [x11, #256]
        sdot    v7.4s, v27.16b, v11.4b[3]
        ldr     s8, [x15]
        prfm    pldl2keep, [x9]
        sdot    v4.4s, v20.16b, v16.4b[0]
        ldr     s9, [x15, #(XS_STRIDE)]
        sdot    v5.4s, v20.16b, v15.4b[0]
        sdot    v6.4s, v20.16b, v14.4b[0]
        sdot    v7.4s, v20.16b, v13.4b[0]
        sdot    v4.4s, v19.16b, v16.4b[1]
        sdot    v5.4s, v19.16b, v15.4b[1]
        ldr     s24, [x16]
        sdot    v6.4s, v19.16b, v14.4b[1]
        ldr     s21, [x16, #(XS_STRIDE)]
        sdot    v7.4s, v19.16b, v13.4b[1]
        ldr     s10, [x15, #(2 * XS_STRIDE)]
        sdot    v4.4s, v18.16b, v16.4b[2]
        ldr     s11, [x15, #(3 * XS_STRIDE)]
        sdot    v5.4s, v18.16b, v15.4b[2]
        sdot    v6.4s, v18.16b, v14.4b[2]
        sdot    v7.4s, v18.16b, v13.4b[2]
        sdot    v4.4s, v17.16b, v16.4b[3]
        sdot    v5.4s, v17.16b, v15.4b[3]
        sdot    v6.4s, v17.16b, v14.4b[3]
        sdot    v7.4s, v17.16b, v13.4b[3]
        ldp     q30, q29, [x11, #128]
        fmul    v8.4s, v26.4s, v8.s[0]
        fmul    v9.4s, v26.4s, v9.s[0]
        fsub    v4.4s, v4.4s, v31.4s
        fsub    v5.4s, v5.4s, v31.4s
        ldp     q28, q27, [x11, #160]
        fmla    v0.4s, v4.4s, v8.4s
        ldr     q8, [x13, #32]
        fmla    v1.4s, v5.4s, v9.4s
        ldp     q4, q5, [x12]
        fmls    v0.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(2 * XS_STRIDE)]
        fmls    v1.4s, v25.4s, v21.s[0]
        ldr     s21, [x16, #(3 * XS_STRIDE)]
        fmul    v10.4s, v26.4s, v10.s[0]
        ldr     q9, [x13, #(XQ_STRIDE + 32)]
        fmul    v11.4s, v26.4s, v11.s[0]
        fsub    v6.4s, v6.4s, v31.4s
        fsub    v7.4s, v7.4s, v31.4s
        ldp     q20, q19, [x11, #192]
        fmla    v2.4s, v6.4s, v10.4s
        ldr     q10, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v3.4s, v7.4s, v11.4s
        ldp     q6, q7, [x12]
        fmls    v2.4s, v25.4s, v24.s[0]
        ldr     q11, [x13, #(3 * XQ_STRIDE + 32)]
        fmls    v3.4s, v25.4s, v21.s[0]
        ldr     q16, [x13, #48]
        prfm    pldl2keep, [x9, #64]
        sdot    v4.4s, v30.16b, v8.4b[0]
        ldr     q15, [x13, #(XQ_STRIDE + 48)]
        sdot    v5.4s, v30.16b, v9.4b[0]
        ldr     q14, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v6.4s, v30.16b, v10.4b[0]
        ldr     q13, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v7.4s, v30.16b, v11.4b[0]
        sdot    v4.4s, v29.16b, v8.4b[1]
        sdot    v5.4s, v29.16b, v9.4b[1]
        sdot    v6.4s, v29.16b, v10.4b[1]
        sdot    v7.4s, v29.16b, v11.4b[1]
        ldp     q18, q17, [x11, #224]
        sdot    v4.4s, v28.16b, v8.4b[2]
        sdot    v5.4s, v28.16b, v9.4b[2]
        sdot    v6.4s, v28.16b, v10.4b[2]
        sdot    v7.4s, v28.16b, v11.4b[2]
        sdot    v4.4s, v27.16b, v8.4b[3]
        sdot    v5.4s, v27.16b, v9.4b[3]
        sdot    v6.4s, v27.16b, v10.4b[3]
        ldp     q23, q22, [x11, #288]
        sdot    v7.4s, v27.16b, v11.4b[3]
        ldr     s8, [x15, #4]
        sdot    v4.4s, v20.16b, v16.4b[0]
        ldr     s9, [x15, #(XS_STRIDE + 4)]
        sdot    v5.4s, v20.16b, v15.4b[0]
        sdot    v6.4s, v20.16b, v14.4b[0]
        sdot    v7.4s, v20.16b, v13.4b[0]
        sdot    v4.4s, v19.16b, v16.4b[1]
        sdot    v5.4s, v19.16b, v15.4b[1]
        ldr     s24, [x16, #4]
        sdot    v6.4s, v19.16b, v14.4b[1]
        ldr     s21, [x16, #(XS_STRIDE + 4)]
        sdot    v7.4s, v19.16b, v13.4b[1]
        ldr     s10, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v4.4s, v18.16b, v16.4b[2]
        ldr     s11, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v5.4s, v18.16b, v15.4b[2]
        sdot    v6.4s, v18.16b, v14.4b[2]
        sdot    v7.4s, v18.16b, v13.4b[2]
        sdot    v4.4s, v17.16b, v16.4b[3]
        sdot    v5.4s, v17.16b, v15.4b[3]
        sdot    v6.4s, v17.16b, v14.4b[3]
        sdot    v7.4s, v17.16b, v13.4b[3]
        ldp     q30, q29, [x11, #320]
        prfm    pldl2keep, [x9, #128]
        fmul    v8.4s, v23.4s, v8.s[0]
        fmul    v9.4s, v23.4s, v9.s[0]
        fsub    v4.4s, v4.4s, v31.4s
        fsub    v5.4s, v5.4s, v31.4s
        ldp     q28, q27, [x11, #352]
        fmla    v0.4s, v4.4s, v8.4s
        ldr     q8, [x13, #64]
        fmla    v1.4s, v5.4s, v9.4s
        ldp     q4, q5, [x12]
        fmls    v0.4s, v22.4s, v24.s[0]
        ldr     s24, [x16, #(2 * XS_STRIDE + 4)]
        fmls    v1.4s, v22.4s, v21.s[0]
        ldr     s21, [x16, #(3 * XS_STRIDE + 4)]
        fmul    v10.4s, v23.4s, v10.s[0]
        ldr     q9, [x13, #(XQ_STRIDE + 64)]
        fmul    v11.4s, v23.4s, v11.s[0]
        fsub    v6.4s, v6.4s, v31.4s
        fsub    v7.4s, v7.4s, v31.4s
        ldp     q20, q19, [x11, #384]
        fmla    v2.4s, v6.4s, v10.4s
        ldr     q10, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v3.4s, v7.4s, v11.4s
        ldp     q6, q7, [x12]
        fmls    v2.4s, v22.4s, v24.s[0]
        ldr     q11, [x13, #(3 * XQ_STRIDE + 64)]
        fmls    v3.4s, v22.4s, v21.s[0]
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #320
        add     x13, x13, #64
        add     x15, x15, #8
        add     x16, x16, #8
        b.ne    3b
        mov     x6, x21
        st1     {v0.4s}, [x6], x20
        st1     {v1.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v3.4s}, [x6], x20
        ret

        .balign 32
gn_sm5:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        ldp     q30, q29, [x11]
        ldr     q10, [x13]
        ldp     q5, q6, [x12]
        ldr     q11, [x13, #(XQ_STRIDE)]
        ldp     q28, q27, [x11, #32]
        ldr     q12, [x13, #(2 * XQ_STRIDE)]
        ldp     q7, q8, [x12]
        ldr     q13, [x13, #(3 * XQ_STRIDE)]
        ldr     q9, [x12]
3:
        ldr     q14, [x14]
        sdot    v5.4s, v30.16b, v10.4b[0]
        sdot    v6.4s, v30.16b, v11.4b[0]
        sdot    v7.4s, v30.16b, v12.4b[0]
        ldp     q20, q19, [x11, #64]
        sdot    v8.4s, v30.16b, v13.4b[0]
        ldr     q16, [x13, #16]
        sdot    v9.4s, v30.16b, v14.4b[0]
        ldr     q15, [x13, #(XQ_STRIDE + 16)]
        sdot    v5.4s, v29.16b, v10.4b[1]
        sdot    v6.4s, v29.16b, v11.4b[1]
        sdot    v7.4s, v29.16b, v12.4b[1]
        sdot    v8.4s, v29.16b, v13.4b[1]
        sdot    v9.4s, v29.16b, v14.4b[1]
        sdot    v5.4s, v28.16b, v10.4b[2]
        sdot    v6.4s, v28.16b, v11.4b[2]
        sdot    v7.4s, v28.16b, v12.4b[2]
        sdot    v8.4s, v28.16b, v13.4b[2]
        ldp     q18, q17, [x11, #96]
        sdot    v9.4s, v28.16b, v14.4b[2]
        sdot    v5.4s, v27.16b, v10.4b[3]
        sdot    v6.4s, v27.16b, v11.4b[3]
        sdot    v7.4s, v27.16b, v12.4b[3]
        ldr     q12, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v8.4s, v27.16b, v13.4b[3]
        ldr     q13, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v9.4s, v27.16b, v14.4b[3]
        ldr     q14, [x14, #16]
        prfm    pldl2keep, [x9]
        sdot    v5.4s, v20.16b, v16.4b[0]
        sdot    v6.4s, v20.16b, v15.4b[0]
        sdot    v7.4s, v20.16b, v12.4b[0]
        ldp     q26, q25, [x11, #256]
        sdot    v8.4s, v20.16b, v13.4b[0]
        ldr     s10, [x15]
        sdot    v9.4s, v20.16b, v14.4b[0]
        ldr     s11, [x15, #(XS_STRIDE)]
        sdot    v5.4s, v19.16b, v16.4b[1]
        sdot    v6.4s, v19.16b, v15.4b[1]
        sdot    v7.4s, v19.16b, v12.4b[1]
        sdot    v8.4s, v19.16b, v13.4b[1]
        sdot    v9.4s, v19.16b, v14.4b[1]
        ldr     s24, [x16]
        sdot    v5.4s, v18.16b, v16.4b[2]
        ldr     s21, [x16, #(XS_STRIDE)]
        sdot    v6.4s, v18.16b, v15.4b[2]
        sdot    v7.4s, v18.16b, v12.4b[2]
        sdot    v8.4s, v18.16b, v13.4b[2]
        sdot    v9.4s, v18.16b, v14.4b[2]
        sdot    v5.4s, v17.16b, v16.4b[3]
        sdot    v6.4s, v17.16b, v15.4b[3]
        sdot    v7.4s, v17.16b, v12.4b[3]
        ldr     s12, [x15, #(2 * XS_STRIDE)]
        sdot    v8.4s, v17.16b, v13.4b[3]
        ldr     s13, [x15, #(3 * XS_STRIDE)]
        sdot    v9.4s, v17.16b, v14.4b[3]
        ldr     s14, [x15, #(4 * XS_STRIDE)]
        fmul    v10.4s, v26.4s, v10.s[0]
        fmul    v11.4s, v26.4s, v11.s[0]
        fsub    v5.4s, v5.4s, v31.4s
        fsub    v6.4s, v6.4s, v31.4s
        ldp     q30, q29, [x11, #128]
        fmla    v0.4s, v5.4s, v10.4s
        ldr     q10, [x13, #32]
        fmla    v1.4s, v6.4s, v11.4s
        ldp     q5, q6, [x12]
        fmls    v0.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(2 * XS_STRIDE)]
        fmls    v1.4s, v25.4s, v21.s[0]
        ldr     s21, [x16, #(3 * XS_STRIDE)]
        fmul    v12.4s, v26.4s, v12.s[0]
        ldr     q11, [x13, #(XQ_STRIDE + 32)]
        fmul    v13.4s, v26.4s, v13.s[0]
        fsub    v7.4s, v7.4s, v31.4s
        fsub    v8.4s, v8.4s, v31.4s
        ldp     q28, q27, [x11, #160]
        fmla    v2.4s, v7.4s, v12.4s
        ldr     q12, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v3.4s, v8.4s, v13.4s
        ldp     q7, q8, [x12]
        fmls    v2.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(4 * XS_STRIDE)]
        fmls    v3.4s, v25.4s, v21.s[0]
        ldr     q13, [x13, #(3 * XQ_STRIDE + 32)]
        fmul    v14.4s, v26.4s, v14.s[0]
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v4.4s, v9.4s, v14.4s
        ldr     q9, [x12]
        fmls    v4.4s, v25.4s, v24.s[0]
        ldr     q14, [x14, #32]
        prfm    pldl2keep, [x9, #64]
        sdot    v5.4s, v30.16b, v10.4b[0]
        sdot    v6.4s, v30.16b, v11.4b[0]
        sdot    v7.4s, v30.16b, v12.4b[0]
        ldp     q20, q19, [x11, #192]
        sdot    v8.4s, v30.16b, v13.4b[0]
        ldr     q16, [x13, #48]
        sdot    v9.4s, v30.16b, v14.4b[0]
        ldr     q15, [x13, #(XQ_STRIDE + 48)]
        sdot    v5.4s, v29.16b, v10.4b[1]
        sdot    v6.4s, v29.16b, v11.4b[1]
        sdot    v7.4s, v29.16b, v12.4b[1]
        sdot    v8.4s, v29.16b, v13.4b[1]
        sdot    v9.4s, v29.16b, v14.4b[1]
        sdot    v5.4s, v28.16b, v10.4b[2]
        sdot    v6.4s, v28.16b, v11.4b[2]
        sdot    v7.4s, v28.16b, v12.4b[2]
        sdot    v8.4s, v28.16b, v13.4b[2]
        ldp     q18, q17, [x11, #224]
        sdot    v9.4s, v28.16b, v14.4b[2]
        sdot    v5.4s, v27.16b, v10.4b[3]
        sdot    v6.4s, v27.16b, v11.4b[3]
        sdot    v7.4s, v27.16b, v12.4b[3]
        ldr     q12, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v8.4s, v27.16b, v13.4b[3]
        ldr     q13, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v9.4s, v27.16b, v14.4b[3]
        ldr     q14, [x14, #48]
        sdot    v5.4s, v20.16b, v16.4b[0]
        sdot    v6.4s, v20.16b, v15.4b[0]
        sdot    v7.4s, v20.16b, v12.4b[0]
        ldp     q23, q22, [x11, #288]
        sdot    v8.4s, v20.16b, v13.4b[0]
        ldr     s10, [x15, #4]
        sdot    v9.4s, v20.16b, v14.4b[0]
        ldr     s11, [x15, #(XS_STRIDE + 4)]
        sdot    v5.4s, v19.16b, v16.4b[1]
        sdot    v6.4s, v19.16b, v15.4b[1]
        sdot    v7.4s, v19.16b, v12.4b[1]
        sdot    v8.4s, v19.16b, v13.4b[1]
        sdot    v9.4s, v19.16b, v14.4b[1]
        ldr     s24, [x16, #4]
        sdot    v5.4s, v18.16b, v16.4b[2]
        ldr     s21, [x16, #(XS_STRIDE + 4)]
        sdot    v6.4s, v18.16b, v15.4b[2]
        sdot    v7.4s, v18.16b, v12.4b[2]
        sdot    v8.4s, v18.16b, v13.4b[2]
        sdot    v9.4s, v18.16b, v14.4b[2]
        sdot    v5.4s, v17.16b, v16.4b[3]
        sdot    v6.4s, v17.16b, v15.4b[3]
        sdot    v7.4s, v17.16b, v12.4b[3]
        ldr     s12, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v8.4s, v17.16b, v13.4b[3]
        ldr     s13, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v9.4s, v17.16b, v14.4b[3]
        ldr     s14, [x15, #(4 * XS_STRIDE + 4)]
        prfm    pldl2keep, [x9, #128]
        fmul    v10.4s, v23.4s, v10.s[0]
        fmul    v11.4s, v23.4s, v11.s[0]
        fsub    v5.4s, v5.4s, v31.4s
        fsub    v6.4s, v6.4s, v31.4s
        ldp     q30, q29, [x11, #320]
        fmla    v0.4s, v5.4s, v10.4s
        ldr     q10, [x13, #64]
        fmla    v1.4s, v6.4s, v11.4s
        ldp     q5, q6, [x12]
        fmls    v0.4s, v22.4s, v24.s[0]
        ldr     s24, [x16, #(2 * XS_STRIDE + 4)]
        fmls    v1.4s, v22.4s, v21.s[0]
        ldr     s21, [x16, #(3 * XS_STRIDE + 4)]
        fmul    v12.4s, v23.4s, v12.s[0]
        ldr     q11, [x13, #(XQ_STRIDE + 64)]
        fmul    v13.4s, v23.4s, v13.s[0]
        fsub    v7.4s, v7.4s, v31.4s
        fsub    v8.4s, v8.4s, v31.4s
        ldp     q28, q27, [x11, #352]
        fmla    v2.4s, v7.4s, v12.4s
        ldr     q12, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v3.4s, v8.4s, v13.4s
        ldp     q7, q8, [x12]
        fmls    v2.4s, v22.4s, v24.s[0]
        ldr     s24, [x16, #(4 * XS_STRIDE + 4)]
        fmls    v3.4s, v22.4s, v21.s[0]
        ldr     q13, [x13, #(3 * XQ_STRIDE + 64)]
        fmul    v14.4s, v23.4s, v14.s[0]
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v4.4s, v9.4s, v14.4s
        ldr     q9, [x12]
        fmls    v4.4s, v22.4s, v24.s[0]
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #320
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        add     x16, x16, #8
        b.ne    3b
        mov     x6, x21
        st1     {v0.4s}, [x6], x20
        st1     {v1.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v3.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        ret

        .balign 32
gn_sm6:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        ldp     q30, q29, [x11]
        ldr     q12, [x13]
        ldp     q6, q7, [x12]
        ldr     q13, [x13, #(XQ_STRIDE)]
        ldr     q14, [x13, #(2 * XQ_STRIDE)]
        ldp     q8, q9, [x12]
        ldr     q15, [x13, #(3 * XQ_STRIDE)]
        ldp     q28, q27, [x11, #32]
        ldr     q16, [x14]
        ldp     q10, q11, [x12]
        ldr     q17, [x14, #(XQ_STRIDE)]
3:
        sdot    v6.4s, v30.16b, v12.4b[0]
        sdot    v7.4s, v30.16b, v13.4b[0]
        sdot    v8.4s, v30.16b, v14.4b[0]
        sdot    v9.4s, v30.16b, v15.4b[0]
        sdot    v10.4s, v30.16b, v16.4b[0]
        sdot    v11.4s, v30.16b, v17.4b[0]
        sdot    v6.4s, v29.16b, v12.4b[1]
        sdot    v7.4s, v29.16b, v13.4b[1]
        ldr     q20, [x13, #16]
        sdot    v8.4s, v29.16b, v14.4b[1]
        ldr     q19, [x13, #(XQ_STRIDE + 16)]
        sdot    v9.4s, v29.16b, v15.4b[1]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v10.4s, v29.16b, v16.4b[1]
        sdot    v11.4s, v29.16b, v17.4b[1]
        ldp     q30, q29, [x11, #64]
        sdot    v6.4s, v28.16b, v12.4b[2]
        sdot    v7.4s, v28.16b, v13.4b[2]
        sdot    v8.4s, v28.16b, v14.4b[2]
        sdot    v9.4s, v28.16b, v15.4b[2]
        sdot    v10.4s, v28.16b, v16.4b[2]
        sdot    v11.4s, v28.16b, v17.4b[2]
        sdot    v6.4s, v27.16b, v12.4b[3]
        sdot    v7.4s, v27.16b, v13.4b[3]
        sdot    v8.4s, v27.16b, v14.4b[3]
        sdot    v9.4s, v27.16b, v15.4b[3]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v10.4s, v27.16b, v16.4b[3]
        ldr     q16, [x14, #16]
        sdot    v11.4s, v27.16b, v17.4b[3]
        ldr     q17, [x14, #(XQ_STRIDE + 16)]
        prfm    pldl2keep, [x9]
        sdot    v6.4s, v30.16b, v20.4b[0]
        ldp     q28, q27, [x11, #96]
        sdot    v7.4s, v30.16b, v19.4b[0]
        sdot    v8.4s, v30.16b, v18.4b[0]
        sdot    v9.4s, v30.16b, v15.4b[0]
        sdot    v10.4s, v30.16b, v16.4b[0]
        sdot    v11.4s, v30.16b, v17.4b[0]
        sdot    v6.4s, v29.16b, v20.4b[1]
        ldp     q26, q25, [x11, #256]
        sdot    v7.4s, v29.16b, v19.4b[1]
        ldr     s12, [x15]
        sdot    v8.4s, v29.16b, v18.4b[1]
        ldr     s13, [x15, #(XS_STRIDE)]
        sdot    v9.4s, v29.16b, v15.4b[1]
        sdot    v10.4s, v29.16b, v16.4b[1]
        sdot    v11.4s, v29.16b, v17.4b[1]
        sdot    v6.4s, v28.16b, v20.4b[2]
        sdot    v7.4s, v28.16b, v19.4b[2]
        ldr     s24, [x16]
        sdot    v8.4s, v28.16b, v18.4b[2]
        ldr     s21, [x16, #(XS_STRIDE)]
        sdot    v9.4s, v28.16b, v15.4b[2]
        ldr     s14, [x15, #(2 * XS_STRIDE)]
        sdot    v10.4s, v28.16b, v16.4b[2]
        sdot    v11.4s, v28.16b, v17.4b[2]
        sdot    v6.4s, v27.16b, v20.4b[3]
        sdot    v7.4s, v27.16b, v19.4b[3]
        sdot    v8.4s, v27.16b, v18.4b[3]
        sdot    v9.4s, v27.16b, v15.4b[3]
        ldr     s15, [x15, #(3 * XS_STRIDE)]
        sdot    v10.4s, v27.16b, v16.4b[3]
        sdot    v11.4s, v27.16b, v17.4b[3]
        ldr     s16, [x15, #(4 * XS_STRIDE)]
        fmul    v12.4s, v26.4s, v12.s[0]
        ldr     s17, [x15, #(5 * XS_STRIDE)]
        fmul    v13.4s, v26.4s, v13.s[0]
        fsub    v6.4s, v6.4s, v31.4s
        fsub    v7.4s, v7.4s, v31.4s
        ldp     q30, q29, [x11, #128]
        fmla    v0.4s, v6.4s, v12.4s
        ldr     q12, [x13, #32]
        fmla    v1.4s, v7.4s, v13.4s
        ldp     q6, q7, [x12]
        fmls    v0.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(2 * XS_STRIDE)]
        fmls    v1.4s, v25.4s, v21.s[0]
        ldr     s21, [x16, #(3 * XS_STRIDE)]
        fmul    v14.4s, v26.4s, v14.s[0]
        ldr     q13, [x13, #(XQ_STRIDE + 32)]
        fmul    v15.4s, v26.4s, v15.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v2.4s, v8.4s, v14.4s
        ldr     q14, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v3.4s, v9.4s, v15.4s
        ldp     q8, q9, [x12]
        fmls    v2.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(4 * XS_STRIDE)]
        fmls    v3.4s, v25.4s, v21.s[0]
        ldr     s21, [x16, #(5 * XS_STRIDE)]
        fmul    v16.4s, v26.4s, v16.s[0]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 32)]
        fmul    v17.4s, v26.4s, v17.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        ldp     q28, q27, [x11, #160]
        fmla    v4.4s, v10.4s, v16.4s
        ldr     q16, [x14, #32]
        fmla    v5.4s, v11.4s, v17.4s
        ldp     q10, q11, [x12]
        fmls    v4.4s, v25.4s, v24.s[0]
        ldr     q17, [x14, #(XQ_STRIDE + 32)]
        fmls    v5.4s, v25.4s, v21.s[0]
        prfm    pldl2keep, [x9, #64]
        sdot    v6.4s, v30.16b, v12.4b[0]
        sdot    v7.4s, v30.16b, v13.4b[0]
        sdot    v8.4s, v30.16b, v14.4b[0]
        sdot    v9.4s, v30.16b, v15.4b[0]
        sdot    v10.4s, v30.16b, v16.4b[0]
        sdot    v11.4s, v30.16b, v17.4b[0]
        sdot    v6.4s, v29.16b, v12.4b[1]
        sdot    v7.4s, v29.16b, v13.4b[1]
        ldr     q20, [x13, #48]
        sdot    v8.4s, v29.16b, v14.4b[1]
        ldr     q19, [x13, #(XQ_STRIDE + 48)]
        sdot    v9.4s, v29.16b, v15.4b[1]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v10.4s, v29.16b, v16.4b[1]
        sdot    v11.4s, v29.16b, v17.4b[1]
        ldp     q30, q29, [x11, #192]
        sdot    v6.4s, v28.16b, v12.4b[2]
        sdot    v7.4s, v28.16b, v13.4b[2]
        sdot    v8.4s, v28.16b, v14.4b[2]
        sdot    v9.4s, v28.16b, v15.4b[2]
        sdot    v10.4s, v28.16b, v16.4b[2]
        sdot    v11.4s, v28.16b, v17.4b[2]
        sdot    v6.4s, v27.16b, v12.4b[3]
        sdot    v7.4s, v27.16b, v13.4b[3]
        sdot    v8.4s, v27.16b, v14.4b[3]
        sdot    v9.4s, v27.16b, v15.4b[3]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v10.4s, v27.16b, v16.4b[3]
        ldr     q16, [x14, #48]
        sdot    v11.4s, v27.16b, v17.4b[3]
        ldr     q17, [x14, #(XQ_STRIDE + 48)]
        sdot    v6.4s, v30.16b, v20.4b[0]
        ldp     q28, q27, [x11, #224]
        sdot    v7.4s, v30.16b, v19.4b[0]
        sdot    v8.4s, v30.16b, v18.4b[0]
        sdot    v9.4s, v30.16b, v15.4b[0]
        sdot    v10.4s, v30.16b, v16.4b[0]
        sdot    v11.4s, v30.16b, v17.4b[0]
        sdot    v6.4s, v29.16b, v20.4b[1]
        ldp     q23, q22, [x11, #288]
        sdot    v7.4s, v29.16b, v19.4b[1]
        ldr     s12, [x15, #4]
        sdot    v8.4s, v29.16b, v18.4b[1]
        ldr     s13, [x15, #(XS_STRIDE + 4)]
        sdot    v9.4s, v29.16b, v15.4b[1]
        sdot    v10.4s, v29.16b, v16.4b[1]
        sdot    v11.4s, v29.16b, v17.4b[1]
        sdot    v6.4s, v28.16b, v20.4b[2]
        sdot    v7.4s, v28.16b, v19.4b[2]
        ldr     s24, [x16, #4]
        sdot    v8.4s, v28.16b, v18.4b[2]
        ldr     s21, [x16, #(XS_STRIDE + 4)]
        sdot    v9.4s, v28.16b, v15.4b[2]
        ldr     s14, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v10.4s, v28.16b, v16.4b[2]
        sdot    v11.4s, v28.16b, v17.4b[2]
        sdot    v6.4s, v27.16b, v20.4b[3]
        sdot    v7.4s, v27.16b, v19.4b[3]
        sdot    v8.4s, v27.16b, v18.4b[3]
        sdot    v9.4s, v27.16b, v15.4b[3]
        ldr     s15, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v10.4s, v27.16b, v16.4b[3]
        sdot    v11.4s, v27.16b, v17.4b[3]
        ldr     s16, [x15, #(4 * XS_STRIDE + 4)]
        prfm    pldl2keep, [x9, #128]
        fmul    v12.4s, v23.4s, v12.s[0]
        ldr     s17, [x15, #(5 * XS_STRIDE + 4)]
        fmul    v13.4s, v23.4s, v13.s[0]
        fsub    v6.4s, v6.4s, v31.4s
        fsub    v7.4s, v7.4s, v31.4s
        ldp     q30, q29, [x11, #320]
        fmla    v0.4s, v6.4s, v12.4s
        ldr     q12, [x13, #64]
        fmla    v1.4s, v7.4s, v13.4s
        ldp     q6, q7, [x12]
        fmls    v0.4s, v22.4s, v24.s[0]
        ldr     s24, [x16, #(2 * XS_STRIDE + 4)]
        fmls    v1.4s, v22.4s, v21.s[0]
        ldr     s21, [x16, #(3 * XS_STRIDE + 4)]
        fmul    v14.4s, v23.4s, v14.s[0]
        ldr     q13, [x13, #(XQ_STRIDE + 64)]
        fmul    v15.4s, v23.4s, v15.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v2.4s, v8.4s, v14.4s
        ldr     q14, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v3.4s, v9.4s, v15.4s
        ldp     q8, q9, [x12]
        fmls    v2.4s, v22.4s, v24.s[0]
        ldr     s24, [x16, #(4 * XS_STRIDE + 4)]
        fmls    v3.4s, v22.4s, v21.s[0]
        ldr     s21, [x16, #(5 * XS_STRIDE + 4)]
        fmul    v16.4s, v23.4s, v16.s[0]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 64)]
        fmul    v17.4s, v23.4s, v17.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        ldp     q28, q27, [x11, #352]
        fmla    v4.4s, v10.4s, v16.4s
        ldr     q16, [x14, #64]
        fmla    v5.4s, v11.4s, v17.4s
        ldp     q10, q11, [x12]
        fmls    v4.4s, v22.4s, v24.s[0]
        ldr     q17, [x14, #(XQ_STRIDE + 64)]
        fmls    v5.4s, v22.4s, v21.s[0]
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #320
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        add     x16, x16, #8
        b.ne    3b
        mov     x6, x21
        st1     {v0.4s}, [x6], x20
        st1     {v1.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v3.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v5.4s}, [x6], x20
        ret

        .balign 32
gn_sm7:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movi    v6.4s, #0
        ldp     q30, q29, [x11]
        ldr     q15, [x13, #(XQ_STRIDE)]
        ldr     q14, [x13]
        ldp     q7, q8, [x12]
        ldr     q16, [x13, #(2 * XQ_STRIDE)]
        ldp     q9, q10, [x12]
        ldr     q17, [x13, #(3 * XQ_STRIDE)]
        ldr     q18, [x14]
        ldp     q11, q12, [x12]
        ldr     q19, [x14, #(XQ_STRIDE)]
        ldp     q28, q27, [x11, #32]
        ldr     q13, [x12]
3:
        ldr     q20, [x14, #(2 * XQ_STRIDE)]
        sdot    v7.4s, v30.16b, v14.4b[0]
        sdot    v8.4s, v30.16b, v15.4b[0]
        sdot    v9.4s, v30.16b, v16.4b[0]
        sdot    v10.4s, v30.16b, v17.4b[0]
        sdot    v11.4s, v30.16b, v18.4b[0]
        sdot    v12.4s, v30.16b, v19.4b[0]
        sdot    v13.4s, v30.16b, v20.4b[0]
        sdot    v7.4s, v29.16b, v14.4b[1]
        sdot    v8.4s, v29.16b, v15.4b[1]
        sdot    v9.4s, v29.16b, v16.4b[1]
        sdot    v10.4s, v29.16b, v17.4b[1]
        sdot    v11.4s, v29.16b, v18.4b[1]
        sdot    v12.4s, v29.16b, v19.4b[1]
        sdot    v13.4s, v29.16b, v20.4b[1]
        ldp     q30, q29, [x11, #64]
        sdot    v7.4s, v28.16b, v14.4b[2]
        sdot    v8.4s, v28.16b, v15.4b[2]
        sdot    v9.4s, v28.16b, v16.4b[2]
        sdot    v10.4s, v28.16b, v17.4b[2]
        sdot    v11.4s, v28.16b, v18.4b[2]
        sdot    v12.4s, v28.16b, v19.4b[2]
        sdot    v13.4s, v28.16b, v20.4b[2]
        sdot    v7.4s, v27.16b, v14.4b[3]
        ldr     q14, [x13, #16]
        sdot    v8.4s, v27.16b, v15.4b[3]
        ldr     q15, [x13, #(XQ_STRIDE + 16)]
        sdot    v9.4s, v27.16b, v16.4b[3]
        ldr     q16, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v10.4s, v27.16b, v17.4b[3]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v11.4s, v27.16b, v18.4b[3]
        ldr     q18, [x14, #16]
        sdot    v12.4s, v27.16b, v19.4b[3]
        ldr     q19, [x14, #(XQ_STRIDE + 16)]
        sdot    v13.4s, v27.16b, v20.4b[3]
        ldr     q20, [x14, #(2 * XQ_STRIDE + 16)]
        prfm    pldl2keep, [x9]
        sdot    v7.4s, v30.16b, v14.4b[0]
        ldp     q28, q27, [x11, #96]
        sdot    v8.4s, v30.16b, v15.4b[0]
        sdot    v9.4s, v30.16b, v16.4b[0]
        sdot    v10.4s, v30.16b, v17.4b[0]
        sdot    v11.4s, v30.16b, v18.4b[0]
        sdot    v12.4s, v30.16b, v19.4b[0]
        sdot    v13.4s, v30.16b, v20.4b[0]
        sdot    v7.4s, v29.16b, v14.4b[1]
        sdot    v8.4s, v29.16b, v15.4b[1]
        sdot    v9.4s, v29.16b, v16.4b[1]
        sdot    v10.4s, v29.16b, v17.4b[1]
        sdot    v11.4s, v29.16b, v18.4b[1]
        ldp     q26, q25, [x11, #256]
        sdot    v12.4s, v29.16b, v19.4b[1]
        sdot    v13.4s, v29.16b, v20.4b[1]
        sdot    v7.4s, v28.16b, v14.4b[2]
        sdot    v8.4s, v28.16b, v15.4b[2]
        sdot    v9.4s, v28.16b, v16.4b[2]
        sdot    v10.4s, v28.16b, v17.4b[2]
        ldr     s24, [x16]
        sdot    v11.4s, v28.16b, v18.4b[2]
        ldr     s21, [x16, #(XS_STRIDE)]
        sdot    v12.4s, v28.16b, v19.4b[2]
        sdot    v13.4s, v28.16b, v20.4b[2]
        sdot    v7.4s, v27.16b, v14.4b[3]
        ldr     s14, [x15]
        sdot    v8.4s, v27.16b, v15.4b[3]
        ldr     s15, [x15, #(XS_STRIDE)]
        sdot    v9.4s, v27.16b, v16.4b[3]
        ldr     s16, [x15, #(2 * XS_STRIDE)]
        sdot    v10.4s, v27.16b, v17.4b[3]
        ldr     s17, [x15, #(3 * XS_STRIDE)]
        sdot    v11.4s, v27.16b, v18.4b[3]
        sdot    v12.4s, v27.16b, v19.4b[3]
        sdot    v13.4s, v27.16b, v20.4b[3]
        ldr     s18, [x15, #(4 * XS_STRIDE)]
        fmul    v14.4s, v26.4s, v14.s[0]
        ldr     s19, [x15, #(5 * XS_STRIDE)]
        fmul    v15.4s, v26.4s, v15.s[0]
        fsub    v7.4s, v7.4s, v31.4s
        fsub    v8.4s, v8.4s, v31.4s
        fmla    v0.4s, v7.4s, v14.4s
        fmla    v1.4s, v8.4s, v15.4s
        ldr     s20, [x15, #(6 * XS_STRIDE)]
        fmls    v0.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(2 * XS_STRIDE)]
        fmls    v1.4s, v25.4s, v21.s[0]
        ldr     s21, [x16, #(3 * XS_STRIDE)]
        fmul    v16.4s, v26.4s, v16.s[0]
        ldp     q30, q29, [x11, #128]
        fmul    v17.4s, v26.4s, v17.s[0]
        ldr     q15, [x13, #(XQ_STRIDE + 32)]
        fsub    v9.4s, v9.4s, v31.4s
        ldr     q14, [x13, #32]
        fsub    v10.4s, v10.4s, v31.4s
        ldp     q7, q8, [x12]
        fmla    v2.4s, v9.4s, v16.4s
        ldr     q16, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v3.4s, v10.4s, v17.4s
        ldp     q9, q10, [x12]
        fmls    v2.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(4 * XS_STRIDE)]
        fmls    v3.4s, v25.4s, v21.s[0]
        ldr     s21, [x16, #(5 * XS_STRIDE)]
        fmul    v18.4s, v26.4s, v18.s[0]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 32)]
        fmul    v19.4s, v26.4s, v19.s[0]
        fsub    v11.4s, v11.4s, v31.4s
        fsub    v12.4s, v12.4s, v31.4s
        fmla    v4.4s, v11.4s, v18.4s
        ldr     q18, [x14, #32]
        fmla    v5.4s, v12.4s, v19.4s
        ldp     q11, q12, [x12]
        fmls    v4.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(6 * XS_STRIDE)]
        fmls    v5.4s, v25.4s, v21.s[0]
        ldr     q19, [x14, #(XQ_STRIDE + 32)]
        fmul    v20.4s, v26.4s, v20.s[0]
        fsub    v13.4s, v13.4s, v31.4s
        ldp     q28, q27, [x11, #160]
        fmla    v6.4s, v13.4s, v20.4s
        ldr     q13, [x12]
        fmls    v6.4s, v25.4s, v24.s[0]
        ldr     q20, [x14, #(2 * XQ_STRIDE + 32)]
        prfm    pldl2keep, [x9, #64]
        sdot    v7.4s, v30.16b, v14.4b[0]
        sdot    v8.4s, v30.16b, v15.4b[0]
        sdot    v9.4s, v30.16b, v16.4b[0]
        sdot    v10.4s, v30.16b, v17.4b[0]
        sdot    v11.4s, v30.16b, v18.4b[0]
        sdot    v12.4s, v30.16b, v19.4b[0]
        sdot    v13.4s, v30.16b, v20.4b[0]
        sdot    v7.4s, v29.16b, v14.4b[1]
        sdot    v8.4s, v29.16b, v15.4b[1]
        sdot    v9.4s, v29.16b, v16.4b[1]
        sdot    v10.4s, v29.16b, v17.4b[1]
        sdot    v11.4s, v29.16b, v18.4b[1]
        sdot    v12.4s, v29.16b, v19.4b[1]
        sdot    v13.4s, v29.16b, v20.4b[1]
        ldp     q30, q29, [x11, #192]
        sdot    v7.4s, v28.16b, v14.4b[2]
        sdot    v8.4s, v28.16b, v15.4b[2]
        sdot    v9.4s, v28.16b, v16.4b[2]
        sdot    v10.4s, v28.16b, v17.4b[2]
        sdot    v11.4s, v28.16b, v18.4b[2]
        sdot    v12.4s, v28.16b, v19.4b[2]
        sdot    v13.4s, v28.16b, v20.4b[2]
        sdot    v7.4s, v27.16b, v14.4b[3]
        ldr     q14, [x13, #48]
        sdot    v8.4s, v27.16b, v15.4b[3]
        ldr     q15, [x13, #(XQ_STRIDE + 48)]
        sdot    v9.4s, v27.16b, v16.4b[3]
        ldr     q16, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v10.4s, v27.16b, v17.4b[3]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v11.4s, v27.16b, v18.4b[3]
        ldr     q18, [x14, #48]
        sdot    v12.4s, v27.16b, v19.4b[3]
        ldr     q19, [x14, #(XQ_STRIDE + 48)]
        sdot    v13.4s, v27.16b, v20.4b[3]
        ldr     q20, [x14, #(2 * XQ_STRIDE + 48)]
        sdot    v7.4s, v30.16b, v14.4b[0]
        ldp     q28, q27, [x11, #224]
        sdot    v8.4s, v30.16b, v15.4b[0]
        sdot    v9.4s, v30.16b, v16.4b[0]
        sdot    v10.4s, v30.16b, v17.4b[0]
        sdot    v11.4s, v30.16b, v18.4b[0]
        sdot    v12.4s, v30.16b, v19.4b[0]
        sdot    v13.4s, v30.16b, v20.4b[0]
        sdot    v7.4s, v29.16b, v14.4b[1]
        sdot    v8.4s, v29.16b, v15.4b[1]
        sdot    v9.4s, v29.16b, v16.4b[1]
        sdot    v10.4s, v29.16b, v17.4b[1]
        sdot    v11.4s, v29.16b, v18.4b[1]
        ldp     q23, q22, [x11, #288]
        sdot    v12.4s, v29.16b, v19.4b[1]
        sdot    v13.4s, v29.16b, v20.4b[1]
        sdot    v7.4s, v28.16b, v14.4b[2]
        sdot    v8.4s, v28.16b, v15.4b[2]
        sdot    v9.4s, v28.16b, v16.4b[2]
        sdot    v10.4s, v28.16b, v17.4b[2]
        ldr     s24, [x16, #4]
        sdot    v11.4s, v28.16b, v18.4b[2]
        ldr     s21, [x16, #(XS_STRIDE + 4)]
        sdot    v12.4s, v28.16b, v19.4b[2]
        sdot    v13.4s, v28.16b, v20.4b[2]
        sdot    v7.4s, v27.16b, v14.4b[3]
        ldr     s14, [x15, #4]
        sdot    v8.4s, v27.16b, v15.4b[3]
        ldr     s15, [x15, #(XS_STRIDE + 4)]
        sdot    v9.4s, v27.16b, v16.4b[3]
        ldr     s16, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v10.4s, v27.16b, v17.4b[3]
        ldr     s17, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v11.4s, v27.16b, v18.4b[3]
        sdot    v12.4s, v27.16b, v19.4b[3]
        sdot    v13.4s, v27.16b, v20.4b[3]
        ldr     s18, [x15, #(4 * XS_STRIDE + 4)]
        prfm    pldl2keep, [x9, #128]
        fmul    v14.4s, v23.4s, v14.s[0]
        ldr     s19, [x15, #(5 * XS_STRIDE + 4)]
        fmul    v15.4s, v23.4s, v15.s[0]
        fsub    v7.4s, v7.4s, v31.4s
        fsub    v8.4s, v8.4s, v31.4s
        fmla    v0.4s, v7.4s, v14.4s
        fmla    v1.4s, v8.4s, v15.4s
        ldr     s20, [x15, #(6 * XS_STRIDE + 4)]
        fmls    v0.4s, v22.4s, v24.s[0]
        ldr     s24, [x16, #(2 * XS_STRIDE + 4)]
        fmls    v1.4s, v22.4s, v21.s[0]
        ldr     s21, [x16, #(3 * XS_STRIDE + 4)]
        fmul    v16.4s, v23.4s, v16.s[0]
        ldp     q30, q29, [x11, #320]
        fmul    v17.4s, v23.4s, v17.s[0]
        ldr     q15, [x13, #(XQ_STRIDE + 64)]
        fsub    v9.4s, v9.4s, v31.4s
        ldr     q14, [x13, #64]
        fsub    v10.4s, v10.4s, v31.4s
        ldp     q7, q8, [x12]
        fmla    v2.4s, v9.4s, v16.4s
        ldr     q16, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v3.4s, v10.4s, v17.4s
        ldp     q9, q10, [x12]
        fmls    v2.4s, v22.4s, v24.s[0]
        ldr     s24, [x16, #(4 * XS_STRIDE + 4)]
        fmls    v3.4s, v22.4s, v21.s[0]
        ldr     s21, [x16, #(5 * XS_STRIDE + 4)]
        fmul    v18.4s, v23.4s, v18.s[0]
        ldr     q17, [x13, #(3 * XQ_STRIDE + 64)]
        fmul    v19.4s, v23.4s, v19.s[0]
        fsub    v11.4s, v11.4s, v31.4s
        fsub    v12.4s, v12.4s, v31.4s
        fmla    v4.4s, v11.4s, v18.4s
        ldr     q18, [x14, #64]
        fmla    v5.4s, v12.4s, v19.4s
        ldp     q11, q12, [x12]
        fmls    v4.4s, v22.4s, v24.s[0]
        ldr     s24, [x16, #(6 * XS_STRIDE + 4)]
        fmls    v5.4s, v22.4s, v21.s[0]
        ldr     q19, [x14, #(XQ_STRIDE + 64)]
        fmul    v20.4s, v23.4s, v20.s[0]
        fsub    v13.4s, v13.4s, v31.4s
        ldp     q28, q27, [x11, #352]
        fmla    v6.4s, v13.4s, v20.4s
        ldr     q13, [x12]
        fmls    v6.4s, v22.4s, v24.s[0]
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #320
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        add     x16, x16, #8
        b.ne    3b
        mov     x6, x21
        st1     {v0.4s}, [x6], x20
        st1     {v1.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v3.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v5.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        ret

        .balign 32
gn_sm8:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movi    v6.4s, #0
        movi    v7.4s, #0
        ldp     q30, q29, [x11]
        ldr     q17, [x13, #(XQ_STRIDE)]
        ldr     q16, [x13]
        ldp     q8, q9, [x12]
        ldr     q18, [x13, #(2 * XQ_STRIDE)]
        ldp     q10, q11, [x12]
        ldr     q19, [x13, #(3 * XQ_STRIDE)]
        ldr     q20, [x14]
        ldp     q12, q13, [x12]
        ldr     q21, [x14, #(XQ_STRIDE)]
        ldp     q28, q27, [x11, #32]
        ldr     q22, [x14, #(2 * XQ_STRIDE)]
        ldp     q14, q15, [x12]
3:
        ldr     q23, [x14, #(3 * XQ_STRIDE)]
        sdot    v8.4s, v30.16b, v16.4b[0]
        sdot    v9.4s, v30.16b, v17.4b[0]
        sdot    v10.4s, v30.16b, v18.4b[0]
        sdot    v11.4s, v30.16b, v19.4b[0]
        sdot    v12.4s, v30.16b, v20.4b[0]
        sdot    v13.4s, v30.16b, v21.4b[0]
        sdot    v14.4s, v30.16b, v22.4b[0]
        sdot    v15.4s, v30.16b, v23.4b[0]
        sdot    v8.4s, v29.16b, v16.4b[1]
        sdot    v9.4s, v29.16b, v17.4b[1]
        sdot    v10.4s, v29.16b, v18.4b[1]
        sdot    v11.4s, v29.16b, v19.4b[1]
        sdot    v12.4s, v29.16b, v20.4b[1]
        sdot    v13.4s, v29.16b, v21.4b[1]
        sdot    v14.4s, v29.16b, v22.4b[1]
        sdot    v15.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #64]
        sdot    v8.4s, v28.16b, v16.4b[2]
        sdot    v9.4s, v28.16b, v17.4b[2]
        sdot    v10.4s, v28.16b, v18.4b[2]
        sdot    v11.4s, v28.16b, v19.4b[2]
        sdot    v12.4s, v28.16b, v20.4b[2]
        sdot    v13.4s, v28.16b, v21.4b[2]
        sdot    v14.4s, v28.16b, v22.4b[2]
        sdot    v15.4s, v28.16b, v23.4b[2]
        sdot    v8.4s, v27.16b, v16.4b[3]
        ldr     q16, [x13, #16]
        sdot    v9.4s, v27.16b, v17.4b[3]
        ldr     q17, [x13, #(XQ_STRIDE + 16)]
        sdot    v10.4s, v27.16b, v18.4b[3]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v11.4s, v27.16b, v19.4b[3]
        ldr     q19, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v12.4s, v27.16b, v20.4b[3]
        ldr     q20, [x14, #16]
        sdot    v13.4s, v27.16b, v21.4b[3]
        ldr     q21, [x14, #(XQ_STRIDE + 16)]
        sdot    v14.4s, v27.16b, v22.4b[3]
        ldr     q22, [x14, #(2 * XQ_STRIDE + 16)]
        sdot    v15.4s, v27.16b, v23.4b[3]
        ldr     q23, [x14, #(3 * XQ_STRIDE + 16)]
        prfm    pldl2keep, [x9]
        sdot    v8.4s, v30.16b, v16.4b[0]
        ldp     q28, q27, [x11, #96]
        sdot    v9.4s, v30.16b, v17.4b[0]
        sdot    v10.4s, v30.16b, v18.4b[0]
        sdot    v11.4s, v30.16b, v19.4b[0]
        sdot    v12.4s, v30.16b, v20.4b[0]
        sdot    v13.4s, v30.16b, v21.4b[0]
        sdot    v14.4s, v30.16b, v22.4b[0]
        sdot    v15.4s, v30.16b, v23.4b[0]
        sdot    v8.4s, v29.16b, v16.4b[1]
        sdot    v9.4s, v29.16b, v17.4b[1]
        sdot    v10.4s, v29.16b, v18.4b[1]
        sdot    v11.4s, v29.16b, v19.4b[1]
        sdot    v12.4s, v29.16b, v20.4b[1]
        sdot    v13.4s, v29.16b, v21.4b[1]
        sdot    v14.4s, v29.16b, v22.4b[1]
        sdot    v15.4s, v29.16b, v23.4b[1]
        ldp     q26, q25, [x11, #256]
        sdot    v8.4s, v28.16b, v16.4b[2]
        sdot    v9.4s, v28.16b, v17.4b[2]
        sdot    v10.4s, v28.16b, v18.4b[2]
        sdot    v11.4s, v28.16b, v19.4b[2]
        sdot    v12.4s, v28.16b, v20.4b[2]
        sdot    v13.4s, v28.16b, v21.4b[2]
        ldr     s24, [x16]
        sdot    v14.4s, v28.16b, v22.4b[2]
        sdot    v15.4s, v28.16b, v23.4b[2]
        sdot    v8.4s, v27.16b, v16.4b[3]
        ldr     s16, [x15]
        sdot    v9.4s, v27.16b, v17.4b[3]
        ldr     s17, [x15, #(XS_STRIDE)]
        sdot    v10.4s, v27.16b, v18.4b[3]
        ldr     s18, [x15, #(2 * XS_STRIDE)]
        sdot    v11.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(3 * XS_STRIDE)]
        sdot    v12.4s, v27.16b, v20.4b[3]
        sdot    v13.4s, v27.16b, v21.4b[3]
        sdot    v14.4s, v27.16b, v22.4b[3]
        sdot    v15.4s, v27.16b, v23.4b[3]
        ldr     s20, [x15, #(4 * XS_STRIDE)]
        fmul    v16.4s, v26.4s, v16.s[0]
        ldr     s21, [x15, #(5 * XS_STRIDE)]
        fmul    v17.4s, v26.4s, v17.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v0.4s, v8.4s, v16.4s
        fmla    v1.4s, v9.4s, v17.4s
        ldr     s22, [x15, #(6 * XS_STRIDE)]
        fmls    v0.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(XS_STRIDE)]
        fmls    v1.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(2 * XS_STRIDE)]
        fmul    v18.4s, v26.4s, v18.s[0]
        ldr     s23, [x15, #(7 * XS_STRIDE)]
        fmul    v19.4s, v26.4s, v19.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        ldp     q30, q29, [x11, #128]
        fsub    v11.4s, v11.4s, v31.4s
        ldr     q17, [x13, #(XQ_STRIDE + 32)]
        fmla    v2.4s, v10.4s, v18.4s
        ldr     q16, [x13, #32]
        fmla    v3.4s, v11.4s, v19.4s
        ldp     q8, q9, [x12]
        fmls    v2.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(3 * XS_STRIDE)]
        fmls    v3.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(4 * XS_STRIDE)]
        fmul    v20.4s, v26.4s, v20.s[0]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 32)]
        fmul    v21.4s, v26.4s, v21.s[0]
        ldp     q10, q11, [x12]
        fsub    v12.4s, v12.4s, v31.4s
        ldr     q19, [x13, #(3 * XQ_STRIDE + 32)]
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v4.4s, v12.4s, v20.4s
        ldr     q20, [x14, #32]
        fmla    v5.4s, v13.4s, v21.4s
        ldp     q12, q13, [x12]
        fmls    v4.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(5 * XS_STRIDE)]
        fmls    v5.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(6 * XS_STRIDE)]
        fmul    v22.4s, v26.4s, v22.s[0]
        ldr     q21, [x14, #(XQ_STRIDE + 32)]
        fmul    v23.4s, v26.4s, v23.s[0]
        fsub    v14.4s, v14.4s, v31.4s
        fsub    v15.4s, v15.4s, v31.4s
        ldp     q28, q27, [x11, #160]
        fmla    v6.4s, v14.4s, v22.4s
        ldr     q22, [x14, #(2 * XQ_STRIDE + 32)]
        fmla    v7.4s, v15.4s, v23.4s
        ldp     q14, q15, [x12]
        fmls    v6.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(7 * XS_STRIDE)]
        fmls    v7.4s, v25.4s, v24.s[0]
        ldr     q23, [x14, #(3 * XQ_STRIDE + 32)]
        prfm    pldl2keep, [x9, #64]
        sdot    v8.4s, v30.16b, v16.4b[0]
        sdot    v9.4s, v30.16b, v17.4b[0]
        sdot    v10.4s, v30.16b, v18.4b[0]
        sdot    v11.4s, v30.16b, v19.4b[0]
        sdot    v12.4s, v30.16b, v20.4b[0]
        sdot    v13.4s, v30.16b, v21.4b[0]
        sdot    v14.4s, v30.16b, v22.4b[0]
        sdot    v15.4s, v30.16b, v23.4b[0]
        sdot    v8.4s, v29.16b, v16.4b[1]
        sdot    v9.4s, v29.16b, v17.4b[1]
        sdot    v10.4s, v29.16b, v18.4b[1]
        sdot    v11.4s, v29.16b, v19.4b[1]
        sdot    v12.4s, v29.16b, v20.4b[1]
        sdot    v13.4s, v29.16b, v21.4b[1]
        sdot    v14.4s, v29.16b, v22.4b[1]
        sdot    v15.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #192]
        sdot    v8.4s, v28.16b, v16.4b[2]
        sdot    v9.4s, v28.16b, v17.4b[2]
        sdot    v10.4s, v28.16b, v18.4b[2]
        sdot    v11.4s, v28.16b, v19.4b[2]
        sdot    v12.4s, v28.16b, v20.4b[2]
        sdot    v13.4s, v28.16b, v21.4b[2]
        sdot    v14.4s, v28.16b, v22.4b[2]
        sdot    v15.4s, v28.16b, v23.4b[2]
        sdot    v8.4s, v27.16b, v16.4b[3]
        ldr     q16, [x13, #48]
        sdot    v9.4s, v27.16b, v17.4b[3]
        ldr     q17, [x13, #(XQ_STRIDE + 48)]
        sdot    v10.4s, v27.16b, v18.4b[3]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v11.4s, v27.16b, v19.4b[3]
        ldr     q19, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v12.4s, v27.16b, v20.4b[3]
        ldr     q20, [x14, #48]
        sdot    v13.4s, v27.16b, v21.4b[3]
        ldr     q21, [x14, #(XQ_STRIDE + 48)]
        sdot    v14.4s, v27.16b, v22.4b[3]
        ldr     q22, [x14, #(2 * XQ_STRIDE + 48)]
        sdot    v15.4s, v27.16b, v23.4b[3]
        ldr     q23, [x14, #(3 * XQ_STRIDE + 48)]
        sdot    v8.4s, v30.16b, v16.4b[0]
        ldp     q28, q27, [x11, #224]
        sdot    v9.4s, v30.16b, v17.4b[0]
        sdot    v10.4s, v30.16b, v18.4b[0]
        sdot    v11.4s, v30.16b, v19.4b[0]
        sdot    v12.4s, v30.16b, v20.4b[0]
        sdot    v13.4s, v30.16b, v21.4b[0]
        sdot    v14.4s, v30.16b, v22.4b[0]
        sdot    v15.4s, v30.16b, v23.4b[0]
        sdot    v8.4s, v29.16b, v16.4b[1]
        sdot    v9.4s, v29.16b, v17.4b[1]
        sdot    v10.4s, v29.16b, v18.4b[1]
        sdot    v11.4s, v29.16b, v19.4b[1]
        sdot    v12.4s, v29.16b, v20.4b[1]
        sdot    v13.4s, v29.16b, v21.4b[1]
        sdot    v14.4s, v29.16b, v22.4b[1]
        sdot    v15.4s, v29.16b, v23.4b[1]
        ldp     q26, q25, [x11, #288]
        sdot    v8.4s, v28.16b, v16.4b[2]
        sdot    v9.4s, v28.16b, v17.4b[2]
        sdot    v10.4s, v28.16b, v18.4b[2]
        sdot    v11.4s, v28.16b, v19.4b[2]
        sdot    v12.4s, v28.16b, v20.4b[2]
        sdot    v13.4s, v28.16b, v21.4b[2]
        ldr     s24, [x16, #4]
        sdot    v14.4s, v28.16b, v22.4b[2]
        sdot    v15.4s, v28.16b, v23.4b[2]
        sdot    v8.4s, v27.16b, v16.4b[3]
        ldr     s16, [x15, #4]
        sdot    v9.4s, v27.16b, v17.4b[3]
        ldr     s17, [x15, #(XS_STRIDE + 4)]
        sdot    v10.4s, v27.16b, v18.4b[3]
        ldr     s18, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v11.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v12.4s, v27.16b, v20.4b[3]
        sdot    v13.4s, v27.16b, v21.4b[3]
        sdot    v14.4s, v27.16b, v22.4b[3]
        sdot    v15.4s, v27.16b, v23.4b[3]
        ldr     s20, [x15, #(4 * XS_STRIDE + 4)]
        prfm    pldl2keep, [x9, #128]
        fmul    v16.4s, v26.4s, v16.s[0]
        ldr     s21, [x15, #(5 * XS_STRIDE + 4)]
        fmul    v17.4s, v26.4s, v17.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        fmla    v0.4s, v8.4s, v16.4s
        fmla    v1.4s, v9.4s, v17.4s
        ldr     s22, [x15, #(6 * XS_STRIDE + 4)]
        fmls    v0.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(XS_STRIDE + 4)]
        fmls    v1.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(2 * XS_STRIDE + 4)]
        fmul    v18.4s, v26.4s, v18.s[0]
        ldr     s23, [x15, #(7 * XS_STRIDE + 4)]
        fmul    v19.4s, v26.4s, v19.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        ldp     q30, q29, [x11, #320]
        fsub    v11.4s, v11.4s, v31.4s
        ldr     q17, [x13, #(XQ_STRIDE + 64)]
        fmla    v2.4s, v10.4s, v18.4s
        ldr     q16, [x13, #64]
        fmla    v3.4s, v11.4s, v19.4s
        ldp     q8, q9, [x12]
        fmls    v2.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(3 * XS_STRIDE + 4)]
        fmls    v3.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(4 * XS_STRIDE + 4)]
        fmul    v20.4s, v26.4s, v20.s[0]
        ldr     q18, [x13, #(2 * XQ_STRIDE + 64)]
        fmul    v21.4s, v26.4s, v21.s[0]
        ldp     q10, q11, [x12]
        fsub    v12.4s, v12.4s, v31.4s
        ldr     q19, [x13, #(3 * XQ_STRIDE + 64)]
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v4.4s, v12.4s, v20.4s
        ldr     q20, [x14, #64]
        fmla    v5.4s, v13.4s, v21.4s
        ldp     q12, q13, [x12]
        fmls    v4.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(5 * XS_STRIDE + 4)]
        fmls    v5.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(6 * XS_STRIDE + 4)]
        fmul    v22.4s, v26.4s, v22.s[0]
        ldr     q21, [x14, #(XQ_STRIDE + 64)]
        fmul    v23.4s, v26.4s, v23.s[0]
        fsub    v14.4s, v14.4s, v31.4s
        fsub    v15.4s, v15.4s, v31.4s
        ldp     q28, q27, [x11, #352]
        fmla    v6.4s, v14.4s, v22.4s
        ldr     q22, [x14, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v15.4s, v23.4s
        ldp     q14, q15, [x12]
        fmls    v6.4s, v25.4s, v24.s[0]
        ldr     s24, [x16, #(7 * XS_STRIDE + 4)]
        fmls    v7.4s, v25.4s, v24.s[0]
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #320
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        add     x16, x16, #8
        b.ne    3b
        mov     x6, x21
        st1     {v0.4s}, [x6], x20
        st1     {v1.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v3.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v5.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        st1     {v7.4s}, [x6], x20
        ret

        .balign 32
gn_d1:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        ldp     q30, q29, [x11, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q24, [x13, #16]
        ldp     q26, q25, [x3]
3:
        ldr     q2, [x12]
        ldr     q3, [x13]
        sdot    v2.4s, v30.16b, v3.4b[0]
        sdot    v2.4s, v29.16b, v3.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v2.4s, v28.16b, v3.4b[2]
        prfm    pldl2keep, [x9]
        sdot    v2.4s, v27.16b, v3.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v2.4s, v30.16b, v24.4b[0]
        ldr     s3, [x15]
        sdot    v2.4s, v29.16b, v24.4b[1]
        ldp     q30, q29, [x11, #144]
        sdot    v2.4s, v28.16b, v24.4b[2]
        sdot    v2.4s, v27.16b, v24.4b[3]
        ldp     q28, q27, [x11, #176]
        fmul    v3.4s, v26.4s, v3.s[0]
        ldr     q24, [x13, #48]
        fsub    v2.4s, v2.4s, v31.4s
        fmla    v0.4s, v2.4s, v3.4s
        ldr     q2, [x12]
        ldr     q3, [x13, #32]
        prfm    pldl2keep, [x9, #64]
        sdot    v2.4s, v30.16b, v3.4b[0]
        sdot    v2.4s, v29.16b, v3.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v2.4s, v28.16b, v3.4b[2]
        sdot    v2.4s, v27.16b, v3.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v2.4s, v30.16b, v24.4b[0]
        ldr     s3, [x15, #4]
        sdot    v2.4s, v29.16b, v24.4b[1]
        ldp     q30, q29, [x11, #288]
        sdot    v2.4s, v28.16b, v24.4b[2]
        prfm    pldl2keep, [x9, #128]
        sdot    v2.4s, v27.16b, v24.4b[3]
        ldp     q28, q27, [x11, #320]
        fmul    v3.4s, v25.4s, v3.s[0]
        ldr     q24, [x13, #80]
        fsub    v2.4s, v2.4s, v31.4s
        ldp     q26, q25, [x3, #32]
        fmla    v1.4s, v2.4s, v3.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        st1     {v0.4s}, [x6], x20
        ret

        .balign 32
gn_d2:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        ldp     q30, q29, [x11, #16]
        ldr     q24, [x13, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q23, [x13, #(XQ_STRIDE + 16)]
        ldp     q26, q25, [x3]
        ldr     q6, [x13]
3:
        ldp     q4, q5, [x12]
        sdot    v4.4s, v30.16b, v6.4b[0]
        ldr     q7, [x13, #(XQ_STRIDE)]
        sdot    v5.4s, v30.16b, v7.4b[0]
        sdot    v4.4s, v29.16b, v6.4b[1]
        sdot    v5.4s, v29.16b, v7.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v4.4s, v28.16b, v6.4b[2]
        sdot    v5.4s, v28.16b, v7.4b[2]
        sdot    v4.4s, v27.16b, v6.4b[3]
        ldr     s6, [x15]
        prfm    pldl2keep, [x9]
        sdot    v5.4s, v27.16b, v7.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v4.4s, v30.16b, v24.4b[0]
        ldr     s7, [x15, #(XS_STRIDE)]
        sdot    v5.4s, v30.16b, v23.4b[0]
        sdot    v4.4s, v29.16b, v24.4b[1]
        sdot    v5.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #144]
        sdot    v4.4s, v28.16b, v24.4b[2]
        sdot    v5.4s, v28.16b, v23.4b[2]
        sdot    v4.4s, v27.16b, v24.4b[3]
        ldr     q24, [x13, #48]
        sdot    v5.4s, v27.16b, v23.4b[3]
        ldp     q28, q27, [x11, #176]
        fmul    v6.4s, v26.4s, v6.s[0]
        ldr     q23, [x13, #(XQ_STRIDE + 48)]
        fmul    v7.4s, v26.4s, v7.s[0]
        fsub    v4.4s, v4.4s, v31.4s
        fsub    v5.4s, v5.4s, v31.4s
        fmla    v0.4s, v4.4s, v6.4s
        ldr     q6, [x13, #32]
        fmla    v2.4s, v5.4s, v7.4s
        ldp     q4, q5, [x12]
        prfm    pldl2keep, [x9, #64]
        sdot    v4.4s, v30.16b, v6.4b[0]
        ldr     q7, [x13, #(XQ_STRIDE + 32)]
        sdot    v5.4s, v30.16b, v7.4b[0]
        sdot    v4.4s, v29.16b, v6.4b[1]
        sdot    v5.4s, v29.16b, v7.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v4.4s, v28.16b, v6.4b[2]
        sdot    v5.4s, v28.16b, v7.4b[2]
        sdot    v4.4s, v27.16b, v6.4b[3]
        ldr     s6, [x15, #4]
        sdot    v5.4s, v27.16b, v7.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v4.4s, v30.16b, v24.4b[0]
        ldr     s7, [x15, #(XS_STRIDE + 4)]
        sdot    v5.4s, v30.16b, v23.4b[0]
        sdot    v4.4s, v29.16b, v24.4b[1]
        sdot    v5.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #288]
        sdot    v4.4s, v28.16b, v24.4b[2]
        sdot    v5.4s, v28.16b, v23.4b[2]
        prfm    pldl2keep, [x9, #128]
        sdot    v4.4s, v27.16b, v24.4b[3]
        ldr     q24, [x13, #80]
        sdot    v5.4s, v27.16b, v23.4b[3]
        ldp     q28, q27, [x11, #320]
        fmul    v6.4s, v25.4s, v6.s[0]
        ldr     q23, [x13, #(XQ_STRIDE + 80)]
        fmul    v7.4s, v25.4s, v7.s[0]
        fsub    v4.4s, v4.4s, v31.4s
        fsub    v5.4s, v5.4s, v31.4s
        ldp     q26, q25, [x3, #32]
        fmla    v1.4s, v4.4s, v6.4s
        ldr     q6, [x13, #64]
        fmla    v3.4s, v5.4s, v7.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        ret

        .balign 32
gn_d3:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        ldp     q30, q29, [x11, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q22, [x13, #(2 * XQ_STRIDE + 16)]
        ldr     q23, [x13, #(XQ_STRIDE + 16)]
        ldr     q24, [x13, #16]
        ldr     q9, [x13]
        ldp     q6, q7, [x12]
        ldr     q10, [x13, #(XQ_STRIDE)]
3:
        ldr     q8, [x12]
        sdot    v6.4s, v30.16b, v9.4b[0]
        ldr     q11, [x13, #(2 * XQ_STRIDE)]
        sdot    v7.4s, v30.16b, v10.4b[0]
        sdot    v8.4s, v30.16b, v11.4b[0]
        sdot    v6.4s, v29.16b, v9.4b[1]
        sdot    v7.4s, v29.16b, v10.4b[1]
        sdot    v8.4s, v29.16b, v11.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v6.4s, v28.16b, v9.4b[2]
        sdot    v7.4s, v28.16b, v10.4b[2]
        ldp     q26, q25, [x3]
        sdot    v8.4s, v28.16b, v11.4b[2]
        sdot    v6.4s, v27.16b, v9.4b[3]
        ldr     s9, [x15]
        sdot    v7.4s, v27.16b, v10.4b[3]
        ldr     s10, [x15, #(XS_STRIDE)]
        prfm    pldl2keep, [x9]
        sdot    v8.4s, v27.16b, v11.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v6.4s, v30.16b, v24.4b[0]
        sdot    v7.4s, v30.16b, v23.4b[0]
        ldr     s11, [x15, #(2 * XS_STRIDE)]
        sdot    v8.4s, v30.16b, v22.4b[0]
        sdot    v6.4s, v29.16b, v24.4b[1]
        sdot    v7.4s, v29.16b, v23.4b[1]
        sdot    v8.4s, v29.16b, v22.4b[1]
        ldp     q30, q29, [x11, #144]
        sdot    v6.4s, v28.16b, v24.4b[2]
        sdot    v7.4s, v28.16b, v23.4b[2]
        sdot    v8.4s, v28.16b, v22.4b[2]
        sdot    v6.4s, v27.16b, v24.4b[3]
        sdot    v7.4s, v27.16b, v23.4b[3]
        sdot    v8.4s, v27.16b, v22.4b[3]
        ldp     q28, q27, [x11, #176]
        fmul    v9.4s, v26.4s, v9.s[0]
        fmul    v10.4s, v26.4s, v10.s[0]
        ldr     q22, [x13, #(2 * XQ_STRIDE + 48)]
        fsub    v6.4s, v6.4s, v31.4s
        ldr     q23, [x13, #(XQ_STRIDE + 48)]
        fsub    v7.4s, v7.4s, v31.4s
        ldr     q24, [x13, #48]
        fmla    v0.4s, v6.4s, v9.4s
        ldr     q9, [x13, #32]
        fmla    v2.4s, v7.4s, v10.4s
        ldp     q6, q7, [x12]
        fmul    v11.4s, v26.4s, v11.s[0]
        ldr     q10, [x13, #(XQ_STRIDE + 32)]
        fsub    v8.4s, v8.4s, v31.4s
        fmla    v4.4s, v8.4s, v11.4s
        ldr     q8, [x12]
        prfm    pldl2keep, [x9, #64]
        sdot    v6.4s, v30.16b, v9.4b[0]
        ldr     q11, [x13, #(2 * XQ_STRIDE + 32)]
        sdot    v7.4s, v30.16b, v10.4b[0]
        sdot    v8.4s, v30.16b, v11.4b[0]
        sdot    v6.4s, v29.16b, v9.4b[1]
        sdot    v7.4s, v29.16b, v10.4b[1]
        sdot    v8.4s, v29.16b, v11.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v6.4s, v28.16b, v9.4b[2]
        sdot    v7.4s, v28.16b, v10.4b[2]
        sdot    v8.4s, v28.16b, v11.4b[2]
        sdot    v6.4s, v27.16b, v9.4b[3]
        ldr     s9, [x15, #4]
        sdot    v7.4s, v27.16b, v10.4b[3]
        ldr     s10, [x15, #(XS_STRIDE + 4)]
        sdot    v8.4s, v27.16b, v11.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v6.4s, v30.16b, v24.4b[0]
        sdot    v7.4s, v30.16b, v23.4b[0]
        ldr     s11, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v8.4s, v30.16b, v22.4b[0]
        sdot    v6.4s, v29.16b, v24.4b[1]
        sdot    v7.4s, v29.16b, v23.4b[1]
        sdot    v8.4s, v29.16b, v22.4b[1]
        ldp     q30, q29, [x11, #288]
        sdot    v6.4s, v28.16b, v24.4b[2]
        sdot    v7.4s, v28.16b, v23.4b[2]
        sdot    v8.4s, v28.16b, v22.4b[2]
        sdot    v6.4s, v27.16b, v24.4b[3]
        prfm    pldl2keep, [x9, #128]
        sdot    v7.4s, v27.16b, v23.4b[3]
        sdot    v8.4s, v27.16b, v22.4b[3]
        ldp     q28, q27, [x11, #320]
        fmul    v9.4s, v25.4s, v9.s[0]
        fmul    v10.4s, v25.4s, v10.s[0]
        ldr     q22, [x13, #(2 * XQ_STRIDE + 80)]
        fsub    v6.4s, v6.4s, v31.4s
        ldr     q23, [x13, #(XQ_STRIDE + 80)]
        fsub    v7.4s, v7.4s, v31.4s
        ldr     q24, [x13, #80]
        fmla    v1.4s, v6.4s, v9.4s
        ldr     q9, [x13, #64]
        fmla    v3.4s, v7.4s, v10.4s
        ldp     q6, q7, [x12]
        fmul    v11.4s, v25.4s, v11.s[0]
        ldr     q10, [x13, #(XQ_STRIDE + 64)]
        fsub    v8.4s, v8.4s, v31.4s
        fmla    v5.4s, v8.4s, v11.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        ret

        .balign 32
gn_d4:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movi    v6.4s, #0
        movi    v7.4s, #0
        ldp     q30, q29, [x11, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q12, [x13]
        ldp     q8, q9, [x12]
        ldr     q13, [x13, #(XQ_STRIDE)]
        ldr     q23, [x13, #(XQ_STRIDE + 16)]
        ldr     q24, [x13, #16]
        ldr     q14, [x13, #(2 * XQ_STRIDE)]
3:
        ldp     q10, q11, [x12]
        sdot    v8.4s, v30.16b, v12.4b[0]
        ldr     q15, [x13, #(3 * XQ_STRIDE)]
        sdot    v9.4s, v30.16b, v13.4b[0]
        ldr     q22, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v10.4s, v30.16b, v14.4b[0]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v11.4s, v30.16b, v15.4b[0]
        sdot    v8.4s, v29.16b, v12.4b[1]
        sdot    v9.4s, v29.16b, v13.4b[1]
        sdot    v10.4s, v29.16b, v14.4b[1]
        sdot    v11.4s, v29.16b, v15.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v8.4s, v28.16b, v12.4b[2]
        sdot    v9.4s, v28.16b, v13.4b[2]
        sdot    v10.4s, v28.16b, v14.4b[2]
        sdot    v11.4s, v28.16b, v15.4b[2]
        sdot    v8.4s, v27.16b, v12.4b[3]
        sdot    v9.4s, v27.16b, v13.4b[3]
        ldp     q26, q25, [x3]
        prfm    pldl2keep, [x9]
        sdot    v10.4s, v27.16b, v14.4b[3]
        ldr     s12, [x15]
        sdot    v11.4s, v27.16b, v15.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v8.4s, v30.16b, v24.4b[0]
        ldr     s13, [x15, #(XS_STRIDE)]
        sdot    v9.4s, v30.16b, v23.4b[0]
        sdot    v10.4s, v30.16b, v22.4b[0]
        sdot    v11.4s, v30.16b, v21.4b[0]
        sdot    v8.4s, v29.16b, v24.4b[1]
        sdot    v9.4s, v29.16b, v23.4b[1]
        ldr     s14, [x15, #(2 * XS_STRIDE)]
        sdot    v10.4s, v29.16b, v22.4b[1]
        ldr     s15, [x15, #(3 * XS_STRIDE)]
        sdot    v11.4s, v29.16b, v21.4b[1]
        sdot    v8.4s, v28.16b, v24.4b[2]
        sdot    v9.4s, v28.16b, v23.4b[2]
        sdot    v10.4s, v28.16b, v22.4b[2]
        sdot    v11.4s, v28.16b, v21.4b[2]
        ldp     q30, q29, [x11, #144]
        sdot    v8.4s, v27.16b, v24.4b[3]
        sdot    v9.4s, v27.16b, v23.4b[3]
        sdot    v10.4s, v27.16b, v22.4b[3]
        sdot    v11.4s, v27.16b, v21.4b[3]
        fmul    v12.4s, v26.4s, v12.s[0]
        fmul    v13.4s, v26.4s, v13.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        ldp     q28, q27, [x11, #176]
        fmla    v0.4s, v8.4s, v12.4s
        ldr     q12, [x13, #32]
        fmla    v2.4s, v9.4s, v13.4s
        ldp     q8, q9, [x12]
        fmul    v14.4s, v26.4s, v14.s[0]
        ldr     q13, [x13, #(XQ_STRIDE + 32)]
        fmul    v15.4s, v26.4s, v15.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        ldr     q23, [x13, #(XQ_STRIDE + 48)]
        fsub    v11.4s, v11.4s, v31.4s
        ldr     q24, [x13, #48]
        fmla    v4.4s, v10.4s, v14.4s
        ldr     q14, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v6.4s, v11.4s, v15.4s
        ldp     q10, q11, [x12]
        prfm    pldl2keep, [x9, #64]
        sdot    v8.4s, v30.16b, v12.4b[0]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 32)]
        sdot    v9.4s, v30.16b, v13.4b[0]
        ldr     q22, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v10.4s, v30.16b, v14.4b[0]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v11.4s, v30.16b, v15.4b[0]
        sdot    v8.4s, v29.16b, v12.4b[1]
        sdot    v9.4s, v29.16b, v13.4b[1]
        sdot    v10.4s, v29.16b, v14.4b[1]
        sdot    v11.4s, v29.16b, v15.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v8.4s, v28.16b, v12.4b[2]
        sdot    v9.4s, v28.16b, v13.4b[2]
        sdot    v10.4s, v28.16b, v14.4b[2]
        sdot    v11.4s, v28.16b, v15.4b[2]
        sdot    v8.4s, v27.16b, v12.4b[3]
        sdot    v9.4s, v27.16b, v13.4b[3]
        sdot    v10.4s, v27.16b, v14.4b[3]
        ldr     s12, [x15, #4]
        sdot    v11.4s, v27.16b, v15.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v8.4s, v30.16b, v24.4b[0]
        ldr     s13, [x15, #(XS_STRIDE + 4)]
        sdot    v9.4s, v30.16b, v23.4b[0]
        sdot    v10.4s, v30.16b, v22.4b[0]
        sdot    v11.4s, v30.16b, v21.4b[0]
        sdot    v8.4s, v29.16b, v24.4b[1]
        sdot    v9.4s, v29.16b, v23.4b[1]
        ldr     s14, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v10.4s, v29.16b, v22.4b[1]
        ldr     s15, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v11.4s, v29.16b, v21.4b[1]
        sdot    v8.4s, v28.16b, v24.4b[2]
        sdot    v9.4s, v28.16b, v23.4b[2]
        sdot    v10.4s, v28.16b, v22.4b[2]
        sdot    v11.4s, v28.16b, v21.4b[2]
        ldp     q30, q29, [x11, #288]
        sdot    v8.4s, v27.16b, v24.4b[3]
        prfm    pldl2keep, [x9, #128]
        sdot    v9.4s, v27.16b, v23.4b[3]
        sdot    v10.4s, v27.16b, v22.4b[3]
        sdot    v11.4s, v27.16b, v21.4b[3]
        fmul    v12.4s, v25.4s, v12.s[0]
        fmul    v13.4s, v25.4s, v13.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        ldp     q28, q27, [x11, #320]
        fmla    v1.4s, v8.4s, v12.4s
        ldr     q12, [x13, #64]
        fmla    v3.4s, v9.4s, v13.4s
        ldp     q8, q9, [x12]
        fmul    v14.4s, v25.4s, v14.s[0]
        ldr     q13, [x13, #(XQ_STRIDE + 64)]
        fmul    v15.4s, v25.4s, v15.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        ldr     q23, [x13, #(XQ_STRIDE + 80)]
        fsub    v11.4s, v11.4s, v31.4s
        ldr     q24, [x13, #80]
        fmla    v5.4s, v10.4s, v14.4s
        ldr     q14, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v11.4s, v15.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        ret

        .balign 32
gn_d5:
        ldr     q31, [x12]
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
        ldp     q30, q29, [x11, #16]
        ldr     q15, [x13]
        ldp     q10, q11, [x12]
        ldr     q16, [x13, #(XQ_STRIDE)]
        ldp     q28, q27, [x11, #48]
        ldr     q17, [x13, #(2 * XQ_STRIDE)]
        ldp     q12, q13, [x12]
        ldr     q18, [x13, #(3 * XQ_STRIDE)]
3:
        ldr     q14, [x12]
        sdot    v10.4s, v30.16b, v15.4b[0]
        ldr     q19, [x14]
        sdot    v11.4s, v30.16b, v16.4b[0]
        sdot    v12.4s, v30.16b, v17.4b[0]
        sdot    v13.4s, v30.16b, v18.4b[0]
        ldr     q24, [x13, #16]
        sdot    v14.4s, v30.16b, v19.4b[0]
        ldr     q23, [x13, #(XQ_STRIDE + 16)]
        sdot    v10.4s, v29.16b, v15.4b[1]
        ldr     q22, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v11.4s, v29.16b, v16.4b[1]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v12.4s, v29.16b, v17.4b[1]
        ldr     q20, [x14, #16]
        sdot    v13.4s, v29.16b, v18.4b[1]
        sdot    v14.4s, v29.16b, v19.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v10.4s, v28.16b, v15.4b[2]
        sdot    v11.4s, v28.16b, v16.4b[2]
        sdot    v12.4s, v28.16b, v17.4b[2]
        sdot    v13.4s, v28.16b, v18.4b[2]
        sdot    v14.4s, v28.16b, v19.4b[2]
        sdot    v10.4s, v27.16b, v15.4b[3]
        sdot    v11.4s, v27.16b, v16.4b[3]
        sdot    v12.4s, v27.16b, v17.4b[3]
        prfm    pldl2keep, [x9]
        sdot    v13.4s, v27.16b, v18.4b[3]
        sdot    v14.4s, v27.16b, v19.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v10.4s, v30.16b, v24.4b[0]
        sdot    v11.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v30.16b, v22.4b[0]
        ldp     q26, q25, [x3]
        sdot    v13.4s, v30.16b, v21.4b[0]
        ldr     s15, [x15]
        sdot    v14.4s, v30.16b, v20.4b[0]
        ldr     s16, [x15, #(XS_STRIDE)]
        sdot    v10.4s, v29.16b, v24.4b[1]
        sdot    v11.4s, v29.16b, v23.4b[1]
        sdot    v12.4s, v29.16b, v22.4b[1]
        sdot    v13.4s, v29.16b, v21.4b[1]
        sdot    v14.4s, v29.16b, v20.4b[1]
        ldr     s17, [x15, #(2 * XS_STRIDE)]
        sdot    v10.4s, v28.16b, v24.4b[2]
        ldr     s18, [x15, #(3 * XS_STRIDE)]
        sdot    v11.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v28.16b, v22.4b[2]
        sdot    v13.4s, v28.16b, v21.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v10.4s, v27.16b, v24.4b[3]
        ldr     s19, [x15, #(4 * XS_STRIDE)]
        sdot    v11.4s, v27.16b, v23.4b[3]
        sdot    v12.4s, v27.16b, v22.4b[3]
        sdot    v13.4s, v27.16b, v21.4b[3]
        ldp     q30, q29, [x11, #144]
        sdot    v14.4s, v27.16b, v20.4b[3]
        fmul    v15.4s, v26.4s, v15.s[0]
        fmul    v16.4s, v26.4s, v16.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        fmla    v0.4s, v10.4s, v15.4s
        ldr     q15, [x13, #32]
        fmla    v2.4s, v11.4s, v16.4s
        ldp     q10, q11, [x12]
        fmul    v17.4s, v26.4s, v17.s[0]
        ldr     q16, [x13, #(XQ_STRIDE + 32)]
        fmul    v18.4s, v26.4s, v18.s[0]
        fsub    v12.4s, v12.4s, v31.4s
        ldp     q28, q27, [x11, #176]
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v4.4s, v12.4s, v17.4s
        ldr     q17, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v6.4s, v13.4s, v18.4s
        ldp     q12, q13, [x12]
        fmul    v19.4s, v26.4s, v19.s[0]
        ldr     q18, [x13, #(3 * XQ_STRIDE + 32)]
        fsub    v14.4s, v14.4s, v31.4s
        fmla    v8.4s, v14.4s, v19.4s
        ldr     q14, [x12]
        prfm    pldl2keep, [x9, #64]
        sdot    v10.4s, v30.16b, v15.4b[0]
        ldr     q19, [x14, #32]
        sdot    v11.4s, v30.16b, v16.4b[0]
        sdot    v12.4s, v30.16b, v17.4b[0]
        sdot    v13.4s, v30.16b, v18.4b[0]
        ldr     q24, [x13, #48]
        sdot    v14.4s, v30.16b, v19.4b[0]
        ldr     q23, [x13, #(XQ_STRIDE + 48)]
        sdot    v10.4s, v29.16b, v15.4b[1]
        ldr     q22, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v11.4s, v29.16b, v16.4b[1]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v12.4s, v29.16b, v17.4b[1]
        ldr     q20, [x14, #48]
        sdot    v13.4s, v29.16b, v18.4b[1]
        sdot    v14.4s, v29.16b, v19.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v10.4s, v28.16b, v15.4b[2]
        sdot    v11.4s, v28.16b, v16.4b[2]
        sdot    v12.4s, v28.16b, v17.4b[2]
        sdot    v13.4s, v28.16b, v18.4b[2]
        sdot    v14.4s, v28.16b, v19.4b[2]
        sdot    v10.4s, v27.16b, v15.4b[3]
        sdot    v11.4s, v27.16b, v16.4b[3]
        sdot    v12.4s, v27.16b, v17.4b[3]
        sdot    v13.4s, v27.16b, v18.4b[3]
        sdot    v14.4s, v27.16b, v19.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v10.4s, v30.16b, v24.4b[0]
        sdot    v11.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v30.16b, v22.4b[0]
        sdot    v13.4s, v30.16b, v21.4b[0]
        ldr     s15, [x15, #4]
        sdot    v14.4s, v30.16b, v20.4b[0]
        ldr     s16, [x15, #(XS_STRIDE + 4)]
        sdot    v10.4s, v29.16b, v24.4b[1]
        sdot    v11.4s, v29.16b, v23.4b[1]
        sdot    v12.4s, v29.16b, v22.4b[1]
        sdot    v13.4s, v29.16b, v21.4b[1]
        sdot    v14.4s, v29.16b, v20.4b[1]
        ldr     s17, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v10.4s, v28.16b, v24.4b[2]
        ldr     s18, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v11.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v28.16b, v22.4b[2]
        sdot    v13.4s, v28.16b, v21.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v10.4s, v27.16b, v24.4b[3]
        ldr     s19, [x15, #(4 * XS_STRIDE + 4)]
        prfm    pldl2keep, [x9, #128]
        sdot    v11.4s, v27.16b, v23.4b[3]
        sdot    v12.4s, v27.16b, v22.4b[3]
        sdot    v13.4s, v27.16b, v21.4b[3]
        ldp     q30, q29, [x11, #288]
        sdot    v14.4s, v27.16b, v20.4b[3]
        fmul    v15.4s, v25.4s, v15.s[0]
        fmul    v16.4s, v25.4s, v16.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        fmla    v1.4s, v10.4s, v15.4s
        ldr     q15, [x13, #64]
        fmla    v3.4s, v11.4s, v16.4s
        ldp     q10, q11, [x12]
        fmul    v17.4s, v25.4s, v17.s[0]
        ldr     q16, [x13, #(XQ_STRIDE + 64)]
        fmul    v18.4s, v25.4s, v18.s[0]
        fsub    v12.4s, v12.4s, v31.4s
        ldp     q28, q27, [x11, #320]
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v5.4s, v12.4s, v17.4s
        ldr     q17, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v13.4s, v18.4s
        ldp     q12, q13, [x12]
        fmul    v19.4s, v25.4s, v19.s[0]
        ldr     q18, [x13, #(3 * XQ_STRIDE + 64)]
        fsub    v14.4s, v14.4s, v31.4s
        fmla    v9.4s, v14.4s, v19.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        fadd    v8.4s, v8.4s, v9.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        st1     {v8.4s}, [x6], x20
        ret

        .balign 32
gn_d6:
        ldr     q31, [x12]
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
        ldp     q30, q29, [x11, #16]
        ldr     q18, [x13]
        ldp     q12, q13, [x12]
        ldr     q19, [x13, #(XQ_STRIDE)]
        ldr     q20, [x13, #(2 * XQ_STRIDE)]
        ldp     q14, q15, [x12]
        ldr     q21, [x13, #(3 * XQ_STRIDE)]
        ldp     q28, q27, [x11, #48]
        ldr     q22, [x14]
3:
        ldp     q16, q17, [x12]
        sdot    v12.4s, v30.16b, v18.4b[0]
        ldr     q23, [x14, #(XQ_STRIDE)]
        sdot    v13.4s, v30.16b, v19.4b[0]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v29.16b, v18.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        ldr     q24, [x13, #16]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v12.4s, v28.16b, v18.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v27.16b, v18.4b[3]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     q19, [x13, #(XQ_STRIDE + 16)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     q20, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 16)]
        prfm    pldl2keep, [x9]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     q22, [x14, #16]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     q23, [x14, #(XQ_STRIDE + 16)]
        sdot    v12.4s, v30.16b, v24.4b[0]
        ldp     q28, q27, [x11, #112]
        sdot    v13.4s, v30.16b, v19.4b[0]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v29.16b, v24.4b[1]
        ldp     q26, q25, [x3]
        sdot    v13.4s, v29.16b, v19.4b[1]
        ldr     s18, [x15]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        sdot    v12.4s, v28.16b, v24.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v27.16b, v24.4b[3]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(XS_STRIDE)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     s20, [x15, #(2 * XS_STRIDE)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     s21, [x15, #(3 * XS_STRIDE)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     s22, [x15, #(4 * XS_STRIDE)]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     s23, [x15, #(5 * XS_STRIDE)]
        fmul    v18.4s, v26.4s, v18.s[0]
        fmul    v19.4s, v26.4s, v19.s[0]
        ldp     q30, q29, [x11, #144]
        fsub    v12.4s, v12.4s, v31.4s
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v0.4s, v12.4s, v18.4s
        ldr     q18, [x13, #32]
        fmla    v2.4s, v13.4s, v19.4s
        ldp     q12, q13, [x12]
        fmul    v20.4s, v26.4s, v20.s[0]
        ldr     q19, [x13, #(XQ_STRIDE + 32)]
        fmul    v21.4s, v26.4s, v21.s[0]
        fsub    v14.4s, v14.4s, v31.4s
        fsub    v15.4s, v15.4s, v31.4s
        fmla    v4.4s, v14.4s, v20.4s
        ldr     q20, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v6.4s, v15.4s, v21.4s
        ldp     q14, q15, [x12]
        fmul    v22.4s, v26.4s, v22.s[0]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 32)]
        fmul    v23.4s, v26.4s, v23.s[0]
        ldp     q28, q27, [x11, #176]
        fsub    v16.4s, v16.4s, v31.4s
        fsub    v17.4s, v17.4s, v31.4s
        fmla    v8.4s, v16.4s, v22.4s
        ldr     q22, [x14, #32]
        fmla    v10.4s, v17.4s, v23.4s
        ldp     q16, q17, [x12]
        prfm    pldl2keep, [x9, #64]
        sdot    v12.4s, v30.16b, v18.4b[0]
        ldr     q23, [x14, #(XQ_STRIDE + 32)]
        sdot    v13.4s, v30.16b, v19.4b[0]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v29.16b, v18.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        ldr     q24, [x13, #48]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v12.4s, v28.16b, v18.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v27.16b, v18.4b[3]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     q19, [x13, #(XQ_STRIDE + 48)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     q20, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     q22, [x14, #48]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     q23, [x14, #(XQ_STRIDE + 48)]
        sdot    v12.4s, v30.16b, v24.4b[0]
        ldp     q28, q27, [x11, #240]
        sdot    v13.4s, v30.16b, v19.4b[0]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v29.16b, v24.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        ldr     s18, [x15, #4]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        sdot    v12.4s, v28.16b, v24.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v27.16b, v24.4b[3]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(XS_STRIDE + 4)]
        prfm    pldl2keep, [x9, #128]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     s20, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     s21, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     s22, [x15, #(4 * XS_STRIDE + 4)]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     s23, [x15, #(5 * XS_STRIDE + 4)]
        fmul    v18.4s, v25.4s, v18.s[0]
        fmul    v19.4s, v25.4s, v19.s[0]
        ldp     q30, q29, [x11, #288]
        fsub    v12.4s, v12.4s, v31.4s
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v1.4s, v12.4s, v18.4s
        ldr     q18, [x13, #64]
        fmla    v3.4s, v13.4s, v19.4s
        ldp     q12, q13, [x12]
        fmul    v20.4s, v25.4s, v20.s[0]
        ldr     q19, [x13, #(XQ_STRIDE + 64)]
        fmul    v21.4s, v25.4s, v21.s[0]
        fsub    v14.4s, v14.4s, v31.4s
        fsub    v15.4s, v15.4s, v31.4s
        fmla    v5.4s, v14.4s, v20.4s
        ldr     q20, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v15.4s, v21.4s
        ldp     q14, q15, [x12]
        fmul    v22.4s, v25.4s, v22.s[0]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 64)]
        fmul    v23.4s, v25.4s, v23.s[0]
        ldp     q28, q27, [x11, #320]
        fsub    v16.4s, v16.4s, v31.4s
        fsub    v17.4s, v17.4s, v31.4s
        fmla    v9.4s, v16.4s, v22.4s
        ldr     q22, [x14, #64]
        fmla    v11.4s, v17.4s, v23.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        fadd    v8.4s, v8.4s, v9.4s
        fadd    v10.4s, v10.4s, v11.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        st1     {v8.4s}, [x6], x20
        st1     {v10.4s}, [x6], x20
        ret

        .balign 32
gn_e1:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        ldr     q24, [x11]
        ldp     q30, q29, [x11, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q23, [x13, #16]
3:
        ldr     q2, [x12]
        ldr     q3, [x13]
        sdot    v2.4s, v30.16b, v3.4b[0]
        sdot    v2.4s, v29.16b, v3.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v2.4s, v28.16b, v3.4b[2]
        fcvtl   v26.4s, v24.4h
        prfm    pldl2keep, [x9]
        sdot    v2.4s, v27.16b, v3.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v2.4s, v30.16b, v23.4b[0]
        ldr     s3, [x15]
        fcvtl2  v25.4s, v24.8h
        sdot    v2.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #144]
        sdot    v2.4s, v28.16b, v23.4b[2]
        sdot    v2.4s, v27.16b, v23.4b[3]
        ldp     q28, q27, [x11, #176]
        stp     q26, q25, [x3]
        ldr     q23, [x13, #48]
        fmul    v3.4s, v26.4s, v3.s[0]
        ldr     q24, [x11, #272]
        prfm    pldl2keep, [x9, #64]
        fsub    v2.4s, v2.4s, v31.4s
        fmla    v0.4s, v2.4s, v3.4s
        ldr     q2, [x12]
        ldr     q3, [x13, #32]
        sdot    v2.4s, v30.16b, v3.4b[0]
        sdot    v2.4s, v29.16b, v3.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v2.4s, v28.16b, v3.4b[2]
        sdot    v2.4s, v27.16b, v3.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v2.4s, v30.16b, v23.4b[0]
        ldr     s3, [x15, #4]
        sdot    v2.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #288]
        prfm    pldl2keep, [x9, #128]
        sdot    v2.4s, v28.16b, v23.4b[2]
        sdot    v2.4s, v27.16b, v23.4b[3]
        ldp     q28, q27, [x11, #320]
        fmul    v3.4s, v25.4s, v3.s[0]
        ldr     q23, [x13, #80]
        fsub    v2.4s, v2.4s, v31.4s
        fmla    v1.4s, v2.4s, v3.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        st1     {v0.4s}, [x6], x20
        ret

        .balign 32
gn_e2:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        ldr     q24, [x11]
        ldp     q30, q29, [x11, #16]
        ldr     q23, [x13, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q22, [x13, #(XQ_STRIDE + 16)]
        ldr     q6, [x13]
3:
        ldp     q4, q5, [x12]
        sdot    v4.4s, v30.16b, v6.4b[0]
        ldr     q7, [x13, #(XQ_STRIDE)]
        sdot    v5.4s, v30.16b, v7.4b[0]
        sdot    v4.4s, v29.16b, v6.4b[1]
        sdot    v5.4s, v29.16b, v7.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v4.4s, v28.16b, v6.4b[2]
        sdot    v5.4s, v28.16b, v7.4b[2]
        fcvtl   v26.4s, v24.4h
        prfm    pldl2keep, [x9]
        sdot    v4.4s, v27.16b, v6.4b[3]
        ldr     s6, [x15]
        sdot    v5.4s, v27.16b, v7.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v4.4s, v30.16b, v23.4b[0]
        ldr     s7, [x15, #(XS_STRIDE)]
        sdot    v5.4s, v30.16b, v22.4b[0]
        fcvtl2  v25.4s, v24.8h
        sdot    v4.4s, v29.16b, v23.4b[1]
        sdot    v5.4s, v29.16b, v22.4b[1]
        ldp     q30, q29, [x11, #144]
        sdot    v4.4s, v28.16b, v23.4b[2]
        sdot    v5.4s, v28.16b, v22.4b[2]
        sdot    v4.4s, v27.16b, v23.4b[3]
        ldr     q23, [x13, #48]
        sdot    v5.4s, v27.16b, v22.4b[3]
        ldp     q28, q27, [x11, #176]
        stp     q26, q25, [x3]
        ldr     q22, [x13, #(XQ_STRIDE + 48)]
        fmul    v6.4s, v26.4s, v6.s[0]
        fmul    v7.4s, v26.4s, v7.s[0]
        fsub    v4.4s, v4.4s, v31.4s
        fsub    v5.4s, v5.4s, v31.4s
        prfm    pldl2keep, [x9, #64]
        fmla    v0.4s, v4.4s, v6.4s
        ldr     q6, [x13, #32]
        fmla    v2.4s, v5.4s, v7.4s
        ldp     q4, q5, [x12]
        sdot    v4.4s, v30.16b, v6.4b[0]
        ldr     q7, [x13, #(XQ_STRIDE + 32)]
        sdot    v5.4s, v30.16b, v7.4b[0]
        sdot    v4.4s, v29.16b, v6.4b[1]
        sdot    v5.4s, v29.16b, v7.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v4.4s, v28.16b, v6.4b[2]
        sdot    v5.4s, v28.16b, v7.4b[2]
        sdot    v4.4s, v27.16b, v6.4b[3]
        ldr     s6, [x15, #4]
        sdot    v5.4s, v27.16b, v7.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v4.4s, v30.16b, v23.4b[0]
        ldr     s7, [x15, #(XS_STRIDE + 4)]
        sdot    v5.4s, v30.16b, v22.4b[0]
        sdot    v4.4s, v29.16b, v23.4b[1]
        ldr     q24, [x11, #272]
        sdot    v5.4s, v29.16b, v22.4b[1]
        ldp     q30, q29, [x11, #288]
        sdot    v4.4s, v28.16b, v23.4b[2]
        sdot    v5.4s, v28.16b, v22.4b[2]
        prfm    pldl2keep, [x9, #128]
        sdot    v4.4s, v27.16b, v23.4b[3]
        ldr     q23, [x13, #80]
        sdot    v5.4s, v27.16b, v22.4b[3]
        ldp     q28, q27, [x11, #320]
        fmul    v6.4s, v25.4s, v6.s[0]
        ldr     q22, [x13, #(XQ_STRIDE + 80)]
        fmul    v7.4s, v25.4s, v7.s[0]
        fsub    v4.4s, v4.4s, v31.4s
        fsub    v5.4s, v5.4s, v31.4s
        fmla    v1.4s, v4.4s, v6.4s
        ldr     q6, [x13, #64]
        fmla    v3.4s, v5.4s, v7.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        ret

        .balign 32
gn_e3:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        ldp     q30, q29, [x11, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q24, [x11]
        ldr     q22, [x13, #(XQ_STRIDE + 16)]
        ldr     q23, [x13, #16]
        ldr     q9, [x13]
        ldp     q6, q7, [x12]
        ldr     q10, [x13, #(XQ_STRIDE)]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 16)]
3:
        ldr     q8, [x12]
        sdot    v6.4s, v30.16b, v9.4b[0]
        ldr     q11, [x13, #(2 * XQ_STRIDE)]
        sdot    v7.4s, v30.16b, v10.4b[0]
        sdot    v8.4s, v30.16b, v11.4b[0]
        sdot    v6.4s, v29.16b, v9.4b[1]
        sdot    v7.4s, v29.16b, v10.4b[1]
        sdot    v8.4s, v29.16b, v11.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v6.4s, v28.16b, v9.4b[2]
        sdot    v7.4s, v28.16b, v10.4b[2]
        sdot    v8.4s, v28.16b, v11.4b[2]
        fcvtl   v26.4s, v24.4h
        sdot    v6.4s, v27.16b, v9.4b[3]
        ldr     s9, [x15]
        prfm    pldl2keep, [x9]
        sdot    v7.4s, v27.16b, v10.4b[3]
        ldr     s10, [x15, #(XS_STRIDE)]
        sdot    v8.4s, v27.16b, v11.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v6.4s, v30.16b, v23.4b[0]
        sdot    v7.4s, v30.16b, v22.4b[0]
        sdot    v8.4s, v30.16b, v21.4b[0]
        fcvtl2  v25.4s, v24.8h
        ldr     s11, [x15, #(2 * XS_STRIDE)]
        sdot    v6.4s, v29.16b, v23.4b[1]
        sdot    v7.4s, v29.16b, v22.4b[1]
        sdot    v8.4s, v29.16b, v21.4b[1]
        ldp     q30, q29, [x11, #144]
        sdot    v6.4s, v28.16b, v23.4b[2]
        sdot    v7.4s, v28.16b, v22.4b[2]
        sdot    v8.4s, v28.16b, v21.4b[2]
        sdot    v6.4s, v27.16b, v23.4b[3]
        sdot    v7.4s, v27.16b, v22.4b[3]
        sdot    v8.4s, v27.16b, v21.4b[3]
        ldp     q28, q27, [x11, #176]
        stp     q26, q25, [x3]
        fmul    v9.4s, v26.4s, v9.s[0]
        fmul    v10.4s, v26.4s, v10.s[0]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 48)]
        fsub    v6.4s, v6.4s, v31.4s
        ldr     q22, [x13, #(XQ_STRIDE + 48)]
        fsub    v7.4s, v7.4s, v31.4s
        ldr     q23, [x13, #48]
        fmla    v0.4s, v6.4s, v9.4s
        ldr     q9, [x13, #32]
        fmla    v2.4s, v7.4s, v10.4s
        ldp     q6, q7, [x12]
        fmul    v11.4s, v26.4s, v11.s[0]
        ldr     q10, [x13, #(XQ_STRIDE + 32)]
        prfm    pldl2keep, [x9, #64]
        fsub    v8.4s, v8.4s, v31.4s
        fmla    v4.4s, v8.4s, v11.4s
        ldr     q8, [x12]
        sdot    v6.4s, v30.16b, v9.4b[0]
        ldr     q11, [x13, #(2 * XQ_STRIDE + 32)]
        sdot    v7.4s, v30.16b, v10.4b[0]
        sdot    v8.4s, v30.16b, v11.4b[0]
        sdot    v6.4s, v29.16b, v9.4b[1]
        sdot    v7.4s, v29.16b, v10.4b[1]
        sdot    v8.4s, v29.16b, v11.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v6.4s, v28.16b, v9.4b[2]
        sdot    v7.4s, v28.16b, v10.4b[2]
        sdot    v8.4s, v28.16b, v11.4b[2]
        sdot    v6.4s, v27.16b, v9.4b[3]
        ldr     s9, [x15, #4]
        sdot    v7.4s, v27.16b, v10.4b[3]
        ldr     s10, [x15, #(XS_STRIDE + 4)]
        sdot    v8.4s, v27.16b, v11.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v6.4s, v30.16b, v23.4b[0]
        sdot    v7.4s, v30.16b, v22.4b[0]
        ldr     s11, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v8.4s, v30.16b, v21.4b[0]
        sdot    v6.4s, v29.16b, v23.4b[1]
        sdot    v7.4s, v29.16b, v22.4b[1]
        sdot    v8.4s, v29.16b, v21.4b[1]
        ldp     q30, q29, [x11, #288]
        sdot    v6.4s, v28.16b, v23.4b[2]
        sdot    v7.4s, v28.16b, v22.4b[2]
        sdot    v8.4s, v28.16b, v21.4b[2]
        prfm    pldl2keep, [x9, #128]
        sdot    v6.4s, v27.16b, v23.4b[3]
        sdot    v7.4s, v27.16b, v22.4b[3]
        sdot    v8.4s, v27.16b, v21.4b[3]
        ldp     q28, q27, [x11, #320]
        fmul    v9.4s, v25.4s, v9.s[0]
        fmul    v10.4s, v25.4s, v10.s[0]
        ldr     q24, [x11, #272]
        fsub    v6.4s, v6.4s, v31.4s
        ldr     q22, [x13, #(XQ_STRIDE + 80)]
        fsub    v7.4s, v7.4s, v31.4s
        ldr     q23, [x13, #80]
        fmla    v1.4s, v6.4s, v9.4s
        ldr     q9, [x13, #64]
        fmla    v3.4s, v7.4s, v10.4s
        ldp     q6, q7, [x12]
        fmul    v11.4s, v25.4s, v11.s[0]
        ldr     q10, [x13, #(XQ_STRIDE + 64)]
        fsub    v8.4s, v8.4s, v31.4s
        ldr     q21, [x13, #(2 * XQ_STRIDE + 80)]
        fmla    v5.4s, v8.4s, v11.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        ret

        .balign 32
gn_e4:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movi    v6.4s, #0
        movi    v7.4s, #0
        ldp     q30, q29, [x11, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q12, [x13]
        ldp     q8, q9, [x12]
        ldr     q13, [x13, #(XQ_STRIDE)]
        ldr     q24, [x11]
        ldr     q23, [x13, #16]
        ldr     q14, [x13, #(2 * XQ_STRIDE)]
3:
        ldp     q10, q11, [x12]
        sdot    v8.4s, v30.16b, v12.4b[0]
        ldr     q15, [x13, #(3 * XQ_STRIDE)]
        sdot    v9.4s, v30.16b, v13.4b[0]
        ldr     q22, [x13, #(XQ_STRIDE + 16)]
        sdot    v10.4s, v30.16b, v14.4b[0]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v11.4s, v30.16b, v15.4b[0]
        ldr     q20, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v8.4s, v29.16b, v12.4b[1]
        sdot    v9.4s, v29.16b, v13.4b[1]
        sdot    v10.4s, v29.16b, v14.4b[1]
        sdot    v11.4s, v29.16b, v15.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v8.4s, v28.16b, v12.4b[2]
        sdot    v9.4s, v28.16b, v13.4b[2]
        sdot    v10.4s, v28.16b, v14.4b[2]
        sdot    v11.4s, v28.16b, v15.4b[2]
        fcvtl   v26.4s, v24.4h
        sdot    v8.4s, v27.16b, v12.4b[3]
        sdot    v9.4s, v27.16b, v13.4b[3]
        prfm    pldl2keep, [x9]
        sdot    v10.4s, v27.16b, v14.4b[3]
        sdot    v11.4s, v27.16b, v15.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v8.4s, v30.16b, v23.4b[0]
        sdot    v9.4s, v30.16b, v22.4b[0]
        ldr     s12, [x15]
        sdot    v10.4s, v30.16b, v21.4b[0]
        ldr     s13, [x15, #(XS_STRIDE)]
        sdot    v11.4s, v30.16b, v20.4b[0]
        fcvtl2  v25.4s, v24.8h
        sdot    v8.4s, v29.16b, v23.4b[1]
        sdot    v9.4s, v29.16b, v22.4b[1]
        sdot    v10.4s, v29.16b, v21.4b[1]
        ldr     s14, [x15, #(2 * XS_STRIDE)]
        sdot    v11.4s, v29.16b, v20.4b[1]
        ldr     s15, [x15, #(3 * XS_STRIDE)]
        sdot    v8.4s, v28.16b, v23.4b[2]
        sdot    v9.4s, v28.16b, v22.4b[2]
        sdot    v10.4s, v28.16b, v21.4b[2]
        sdot    v11.4s, v28.16b, v20.4b[2]
        sdot    v8.4s, v27.16b, v23.4b[3]
        ldp     q30, q29, [x11, #144]
        sdot    v9.4s, v27.16b, v22.4b[3]
        sdot    v10.4s, v27.16b, v21.4b[3]
        sdot    v11.4s, v27.16b, v20.4b[3]
        stp     q26, q25, [x3]
        fmul    v12.4s, v26.4s, v12.s[0]
        fmul    v13.4s, v26.4s, v13.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        ldp     q28, q27, [x11, #176]
        fmla    v0.4s, v8.4s, v12.4s
        ldr     q12, [x13, #32]
        fmla    v2.4s, v9.4s, v13.4s
        ldp     q8, q9, [x12]
        fmul    v14.4s, v26.4s, v14.s[0]
        ldr     q13, [x13, #(XQ_STRIDE + 32)]
        fmul    v15.4s, v26.4s, v15.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        ldr     q22, [x13, #(XQ_STRIDE + 48)]
        fsub    v11.4s, v11.4s, v31.4s
        ldr     q23, [x13, #48]
        prfm    pldl2keep, [x9, #64]
        fmla    v4.4s, v10.4s, v14.4s
        ldr     q14, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v6.4s, v11.4s, v15.4s
        ldp     q10, q11, [x12]
        sdot    v8.4s, v30.16b, v12.4b[0]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 32)]
        sdot    v9.4s, v30.16b, v13.4b[0]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v10.4s, v30.16b, v14.4b[0]
        ldr     q20, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v11.4s, v30.16b, v15.4b[0]
        sdot    v8.4s, v29.16b, v12.4b[1]
        sdot    v9.4s, v29.16b, v13.4b[1]
        sdot    v10.4s, v29.16b, v14.4b[1]
        sdot    v11.4s, v29.16b, v15.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v8.4s, v28.16b, v12.4b[2]
        sdot    v9.4s, v28.16b, v13.4b[2]
        sdot    v10.4s, v28.16b, v14.4b[2]
        sdot    v11.4s, v28.16b, v15.4b[2]
        sdot    v8.4s, v27.16b, v12.4b[3]
        sdot    v9.4s, v27.16b, v13.4b[3]
        sdot    v10.4s, v27.16b, v14.4b[3]
        ldr     s12, [x15, #4]
        sdot    v11.4s, v27.16b, v15.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v8.4s, v30.16b, v23.4b[0]
        ldr     s13, [x15, #(XS_STRIDE + 4)]
        sdot    v9.4s, v30.16b, v22.4b[0]
        sdot    v10.4s, v30.16b, v21.4b[0]
        sdot    v11.4s, v30.16b, v20.4b[0]
        sdot    v8.4s, v29.16b, v23.4b[1]
        sdot    v9.4s, v29.16b, v22.4b[1]
        ldr     s14, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v10.4s, v29.16b, v21.4b[1]
        ldr     s15, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v11.4s, v29.16b, v20.4b[1]
        sdot    v8.4s, v28.16b, v23.4b[2]
        sdot    v9.4s, v28.16b, v22.4b[2]
        sdot    v10.4s, v28.16b, v21.4b[2]
        sdot    v11.4s, v28.16b, v20.4b[2]
        ldp     q30, q29, [x11, #288]
        prfm    pldl2keep, [x9, #128]
        sdot    v8.4s, v27.16b, v23.4b[3]
        sdot    v9.4s, v27.16b, v22.4b[3]
        sdot    v10.4s, v27.16b, v21.4b[3]
        sdot    v11.4s, v27.16b, v20.4b[3]
        fmul    v12.4s, v25.4s, v12.s[0]
        fmul    v13.4s, v25.4s, v13.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        ldp     q28, q27, [x11, #320]
        fmla    v1.4s, v8.4s, v12.4s
        ldr     q12, [x13, #64]
        fmla    v3.4s, v9.4s, v13.4s
        ldp     q8, q9, [x12]
        fmul    v14.4s, v25.4s, v14.s[0]
        ldr     q13, [x13, #(XQ_STRIDE + 64)]
        fmul    v15.4s, v25.4s, v15.s[0]
        ldr     q24, [x11, #272]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        ldr     q23, [x13, #80]
        fmla    v5.4s, v10.4s, v14.4s
        ldr     q14, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v11.4s, v15.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        ret

        .balign 32
gn_e5:
        ldr     q31, [x12]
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
        ldp     q30, q29, [x11, #16]
        ldr     q15, [x13]
        ldp     q10, q11, [x12]
        ldr     q16, [x13, #(XQ_STRIDE)]
        ldp     q28, q27, [x11, #48]
        ldr     q17, [x13, #(2 * XQ_STRIDE)]
        ldp     q12, q13, [x12]
        ldr     q18, [x13, #(3 * XQ_STRIDE)]
        ldr     q24, [x11]
3:
        ldr     q14, [x12]
        sdot    v10.4s, v30.16b, v15.4b[0]
        ldr     q19, [x14]
        sdot    v11.4s, v30.16b, v16.4b[0]
        sdot    v12.4s, v30.16b, v17.4b[0]
        sdot    v13.4s, v30.16b, v18.4b[0]
        sdot    v14.4s, v30.16b, v19.4b[0]
        ldr     q23, [x13, #16]
        sdot    v10.4s, v29.16b, v15.4b[1]
        ldr     q22, [x13, #(XQ_STRIDE + 16)]
        sdot    v11.4s, v29.16b, v16.4b[1]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v12.4s, v29.16b, v17.4b[1]
        ldr     q20, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v13.4s, v29.16b, v18.4b[1]
        sdot    v14.4s, v29.16b, v19.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v10.4s, v28.16b, v15.4b[2]
        sdot    v11.4s, v28.16b, v16.4b[2]
        sdot    v12.4s, v28.16b, v17.4b[2]
        sdot    v13.4s, v28.16b, v18.4b[2]
        sdot    v14.4s, v28.16b, v19.4b[2]
        fcvtl   v26.4s, v24.4h
        sdot    v10.4s, v27.16b, v15.4b[3]
        sdot    v11.4s, v27.16b, v16.4b[3]
        prfm    pldl2keep, [x9]
        sdot    v12.4s, v27.16b, v17.4b[3]
        sdot    v13.4s, v27.16b, v18.4b[3]
        sdot    v14.4s, v27.16b, v19.4b[3]
        ldr     q19, [x14, #16]
        sdot    v10.4s, v30.16b, v23.4b[0]
        ldp     q28, q27, [x11, #112]
        sdot    v11.4s, v30.16b, v22.4b[0]
        sdot    v12.4s, v30.16b, v21.4b[0]
        sdot    v13.4s, v30.16b, v20.4b[0]
        sdot    v14.4s, v30.16b, v19.4b[0]
        fcvtl2  v25.4s, v24.8h
        ldr     s15, [x15]
        sdot    v10.4s, v29.16b, v23.4b[1]
        ldr     s16, [x15, #(XS_STRIDE)]
        sdot    v11.4s, v29.16b, v22.4b[1]
        sdot    v12.4s, v29.16b, v21.4b[1]
        sdot    v13.4s, v29.16b, v20.4b[1]
        sdot    v14.4s, v29.16b, v19.4b[1]
        sdot    v10.4s, v28.16b, v23.4b[2]
        ldr     s17, [x15, #(2 * XS_STRIDE)]
        sdot    v11.4s, v28.16b, v22.4b[2]
        ldr     s18, [x15, #(3 * XS_STRIDE)]
        sdot    v12.4s, v28.16b, v21.4b[2]
        sdot    v13.4s, v28.16b, v20.4b[2]
        sdot    v14.4s, v28.16b, v19.4b[2]
        sdot    v10.4s, v27.16b, v23.4b[3]
        sdot    v11.4s, v27.16b, v22.4b[3]
        sdot    v12.4s, v27.16b, v21.4b[3]
        sdot    v13.4s, v27.16b, v20.4b[3]
        ldp     q30, q29, [x11, #144]
        sdot    v14.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(4 * XS_STRIDE)]
        stp     q26, q25, [x3]
        fmul    v15.4s, v26.4s, v15.s[0]
        fmul    v16.4s, v26.4s, v16.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        fmla    v0.4s, v10.4s, v15.4s
        ldr     q15, [x13, #32]
        fmla    v2.4s, v11.4s, v16.4s
        ldp     q10, q11, [x12]
        fmul    v17.4s, v26.4s, v17.s[0]
        ldr     q16, [x13, #(XQ_STRIDE + 32)]
        fmul    v18.4s, v26.4s, v18.s[0]
        fsub    v12.4s, v12.4s, v31.4s
        ldp     q28, q27, [x11, #176]
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v4.4s, v12.4s, v17.4s
        ldr     q17, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v6.4s, v13.4s, v18.4s
        ldp     q12, q13, [x12]
        fmul    v19.4s, v26.4s, v19.s[0]
        ldr     q18, [x13, #(3 * XQ_STRIDE + 32)]
        prfm    pldl2keep, [x9, #64]
        fsub    v14.4s, v14.4s, v31.4s
        fmla    v8.4s, v14.4s, v19.4s
        ldr     q14, [x12]
        sdot    v10.4s, v30.16b, v15.4b[0]
        ldr     q19, [x14, #32]
        sdot    v11.4s, v30.16b, v16.4b[0]
        sdot    v12.4s, v30.16b, v17.4b[0]
        sdot    v13.4s, v30.16b, v18.4b[0]
        ldr     q23, [x13, #48]
        sdot    v14.4s, v30.16b, v19.4b[0]
        ldr     q22, [x13, #(XQ_STRIDE + 48)]
        sdot    v10.4s, v29.16b, v15.4b[1]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v11.4s, v29.16b, v16.4b[1]
        ldr     q20, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v12.4s, v29.16b, v17.4b[1]
        sdot    v13.4s, v29.16b, v18.4b[1]
        sdot    v14.4s, v29.16b, v19.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v10.4s, v28.16b, v15.4b[2]
        sdot    v11.4s, v28.16b, v16.4b[2]
        sdot    v12.4s, v28.16b, v17.4b[2]
        sdot    v13.4s, v28.16b, v18.4b[2]
        sdot    v14.4s, v28.16b, v19.4b[2]
        sdot    v10.4s, v27.16b, v15.4b[3]
        sdot    v11.4s, v27.16b, v16.4b[3]
        sdot    v12.4s, v27.16b, v17.4b[3]
        sdot    v13.4s, v27.16b, v18.4b[3]
        sdot    v14.4s, v27.16b, v19.4b[3]
        ldr     q19, [x14, #48]
        sdot    v10.4s, v30.16b, v23.4b[0]
        ldp     q28, q27, [x11, #240]
        sdot    v11.4s, v30.16b, v22.4b[0]
        sdot    v12.4s, v30.16b, v21.4b[0]
        sdot    v13.4s, v30.16b, v20.4b[0]
        ldr     s15, [x15, #4]
        sdot    v14.4s, v30.16b, v19.4b[0]
        ldr     s16, [x15, #(XS_STRIDE + 4)]
        sdot    v10.4s, v29.16b, v23.4b[1]
        sdot    v11.4s, v29.16b, v22.4b[1]
        sdot    v12.4s, v29.16b, v21.4b[1]
        sdot    v13.4s, v29.16b, v20.4b[1]
        sdot    v14.4s, v29.16b, v19.4b[1]
        ldr     s17, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v10.4s, v28.16b, v23.4b[2]
        ldr     s18, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v11.4s, v28.16b, v22.4b[2]
        sdot    v12.4s, v28.16b, v21.4b[2]
        sdot    v13.4s, v28.16b, v20.4b[2]
        sdot    v14.4s, v28.16b, v19.4b[2]
        sdot    v10.4s, v27.16b, v23.4b[3]
        prfm    pldl2keep, [x9, #128]
        sdot    v11.4s, v27.16b, v22.4b[3]
        sdot    v12.4s, v27.16b, v21.4b[3]
        sdot    v13.4s, v27.16b, v20.4b[3]
        ldp     q30, q29, [x11, #288]
        sdot    v14.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(4 * XS_STRIDE + 4)]
        fmul    v15.4s, v25.4s, v15.s[0]
        fmul    v16.4s, v25.4s, v16.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        fmla    v1.4s, v10.4s, v15.4s
        ldr     q15, [x13, #64]
        fmla    v3.4s, v11.4s, v16.4s
        ldp     q10, q11, [x12]
        fmul    v17.4s, v25.4s, v17.s[0]
        ldr     q16, [x13, #(XQ_STRIDE + 64)]
        fmul    v18.4s, v25.4s, v18.s[0]
        fsub    v12.4s, v12.4s, v31.4s
        ldp     q28, q27, [x11, #320]
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v5.4s, v12.4s, v17.4s
        ldr     q17, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v13.4s, v18.4s
        ldp     q12, q13, [x12]
        fmul    v19.4s, v25.4s, v19.s[0]
        ldr     q18, [x13, #(3 * XQ_STRIDE + 64)]
        fsub    v14.4s, v14.4s, v31.4s
        ldr     q24, [x11, #272]
        fmla    v9.4s, v14.4s, v19.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        fadd    v8.4s, v8.4s, v9.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        st1     {v8.4s}, [x6], x20
        ret

        .balign 32
gn_e6:
        ldr     q31, [x12]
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
        ldp     q30, q29, [x11, #16]
        ldr     q18, [x13]
        ldp     q12, q13, [x12]
        ldr     q19, [x13, #(XQ_STRIDE)]
        ldr     q20, [x13, #(2 * XQ_STRIDE)]
        ldp     q14, q15, [x12]
        ldr     q21, [x13, #(3 * XQ_STRIDE)]
        ldp     q28, q27, [x11, #48]
        ldr     q22, [x14]
3:
        ldp     q16, q17, [x12]
        sdot    v12.4s, v30.16b, v18.4b[0]
        ldr     q23, [x14, #(XQ_STRIDE)]
        sdot    v13.4s, v30.16b, v19.4b[0]
        ldr     q24, [x11]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v29.16b, v18.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v12.4s, v28.16b, v18.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        fcvtl   v26.4s, v24.4h
        sdot    v12.4s, v27.16b, v18.4b[3]
        ldr     q18, [x13, #16]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     q19, [x13, #(XQ_STRIDE + 16)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     q20, [x13, #(2 * XQ_STRIDE + 16)]
        prfm    pldl2keep, [x9]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     q22, [x14, #16]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     q23, [x14, #(XQ_STRIDE + 16)]
        sdot    v12.4s, v30.16b, v18.4b[0]
        ldp     q28, q27, [x11, #112]
        sdot    v13.4s, v30.16b, v19.4b[0]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        fcvtl2  v25.4s, v24.8h
        sdot    v12.4s, v29.16b, v18.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        sdot    v12.4s, v28.16b, v18.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v27.16b, v18.4b[3]
        ldr     s18, [x15]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(XS_STRIDE)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     s20, [x15, #(2 * XS_STRIDE)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     s21, [x15, #(3 * XS_STRIDE)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     s22, [x15, #(4 * XS_STRIDE)]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     s23, [x15, #(5 * XS_STRIDE)]
        stp     q26, q25, [x3]
        fmul    v18.4s, v26.4s, v18.s[0]
        fmul    v19.4s, v26.4s, v19.s[0]
        ldp     q30, q29, [x11, #144]
        fsub    v12.4s, v12.4s, v31.4s
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v0.4s, v12.4s, v18.4s
        ldr     q18, [x13, #32]
        fmla    v2.4s, v13.4s, v19.4s
        ldp     q12, q13, [x12]
        fmul    v20.4s, v26.4s, v20.s[0]
        ldr     q19, [x13, #(XQ_STRIDE + 32)]
        fmul    v21.4s, v26.4s, v21.s[0]
        fsub    v14.4s, v14.4s, v31.4s
        fsub    v15.4s, v15.4s, v31.4s
        fmla    v4.4s, v14.4s, v20.4s
        ldr     q20, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v6.4s, v15.4s, v21.4s
        ldp     q14, q15, [x12]
        fmul    v22.4s, v26.4s, v22.s[0]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 32)]
        fmul    v23.4s, v26.4s, v23.s[0]
        ldp     q28, q27, [x11, #176]
        fsub    v16.4s, v16.4s, v31.4s
        fsub    v17.4s, v17.4s, v31.4s
        prfm    pldl2keep, [x9, #64]
        fmla    v8.4s, v16.4s, v22.4s
        ldr     q22, [x14, #32]
        fmla    v10.4s, v17.4s, v23.4s
        ldp     q16, q17, [x12]
        sdot    v12.4s, v30.16b, v18.4b[0]
        ldr     q23, [x14, #(XQ_STRIDE + 32)]
        sdot    v13.4s, v30.16b, v19.4b[0]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v29.16b, v18.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v12.4s, v28.16b, v18.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v27.16b, v18.4b[3]
        ldr     q18, [x13, #48]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     q19, [x13, #(XQ_STRIDE + 48)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     q20, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     q22, [x14, #48]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     q23, [x14, #(XQ_STRIDE + 48)]
        sdot    v12.4s, v30.16b, v18.4b[0]
        ldp     q28, q27, [x11, #240]
        sdot    v13.4s, v30.16b, v19.4b[0]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v29.16b, v18.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        sdot    v12.4s, v28.16b, v18.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v27.16b, v18.4b[3]
        ldr     s18, [x15, #4]
        prfm    pldl2keep, [x9, #128]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(XS_STRIDE + 4)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     s20, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     s21, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     s22, [x15, #(4 * XS_STRIDE + 4)]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     s23, [x15, #(5 * XS_STRIDE + 4)]
        fmul    v18.4s, v25.4s, v18.s[0]
        fmul    v19.4s, v25.4s, v19.s[0]
        ldp     q30, q29, [x11, #288]
        fsub    v12.4s, v12.4s, v31.4s
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v1.4s, v12.4s, v18.4s
        ldr     q18, [x13, #64]
        fmla    v3.4s, v13.4s, v19.4s
        ldp     q12, q13, [x12]
        fmul    v20.4s, v25.4s, v20.s[0]
        ldr     q19, [x13, #(XQ_STRIDE + 64)]
        fmul    v21.4s, v25.4s, v21.s[0]
        fsub    v14.4s, v14.4s, v31.4s
        fsub    v15.4s, v15.4s, v31.4s
        fmla    v5.4s, v14.4s, v20.4s
        ldr     q20, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v15.4s, v21.4s
        ldp     q14, q15, [x12]
        fmul    v22.4s, v25.4s, v22.s[0]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 64)]
        fmul    v23.4s, v25.4s, v23.s[0]
        ldp     q28, q27, [x11, #320]
        fsub    v16.4s, v16.4s, v31.4s
        fsub    v17.4s, v17.4s, v31.4s
        fmla    v9.4s, v16.4s, v22.4s
        ldr     q22, [x14, #64]
        fmla    v11.4s, v17.4s, v23.4s
        add     x9, x9, #192
        cmp     x9, x5
        csel    x9, x9, x5, lo
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        add     x3, x3, #32
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        fadd    v8.4s, v8.4s, v9.4s
        fadd    v10.4s, v10.4s, v11.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        st1     {v8.4s}, [x6], x20
        st1     {v10.4s}, [x6], x20
        ret

        .balign 32
gn_f1:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        ldr     q24, [x11]
        ldp     q30, q29, [x11, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q23, [x13, #16]
3:
        ldr     q2, [x12]
        ldr     q3, [x13]
        sdot    v2.4s, v30.16b, v3.4b[0]
        sdot    v2.4s, v29.16b, v3.4b[1]
        ldp     q30, q29, [x11, #80]
        prfm    pldl1strm, [x9]
        sdot    v2.4s, v28.16b, v3.4b[2]
        fcvtl   v26.4s, v24.4h
        sdot    v2.4s, v27.16b, v3.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v2.4s, v30.16b, v23.4b[0]
        ldr     s3, [x15]
        fcvtl2  v25.4s, v24.8h
        prfm    pldl1strm, [x9, #64]
        sdot    v2.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #144]
        sdot    v2.4s, v28.16b, v23.4b[2]
        ldr     q24, [x11, #272]
        sdot    v2.4s, v27.16b, v23.4b[3]
        ldp     q28, q27, [x11, #176]
        fmul    v3.4s, v26.4s, v3.s[0]
        ldr     q23, [x13, #48]
        fsub    v2.4s, v2.4s, v31.4s
        prfm    pldl1strm, [x9, #128]
        fmla    v0.4s, v2.4s, v3.4s
        ldr     q2, [x12]
        ldr     q3, [x13, #32]
        sdot    v2.4s, v30.16b, v3.4b[0]
        sdot    v2.4s, v29.16b, v3.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v2.4s, v28.16b, v3.4b[2]
        prfm    pldl1strm, [x9, #192]
        sdot    v2.4s, v27.16b, v3.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v2.4s, v30.16b, v23.4b[0]
        ldr     s3, [x15, #4]
        sdot    v2.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #288]
        sdot    v2.4s, v28.16b, v23.4b[2]
        sdot    v2.4s, v27.16b, v23.4b[3]
        ldp     q28, q27, [x11, #320]
        prfm    pldl1strm, [x9, #256]
        fmul    v3.4s, v25.4s, v3.s[0]
        ldr     q23, [x13, #80]
        fsub    v2.4s, v2.4s, v31.4s
        fmla    v1.4s, v2.4s, v3.4s
        add     x9, x9, #272
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        st1     {v0.4s}, [x6], x20
        ret

        .balign 32
gn_f2:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        ldr     q24, [x11]
        ldp     q30, q29, [x11, #16]
        ldr     q23, [x13, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q22, [x13, #(XQ_STRIDE + 16)]
        ldr     q6, [x13]
3:
        ldp     q4, q5, [x12]
        sdot    v4.4s, v30.16b, v6.4b[0]
        ldr     q7, [x13, #(XQ_STRIDE)]
        sdot    v5.4s, v30.16b, v7.4b[0]
        sdot    v4.4s, v29.16b, v6.4b[1]
        sdot    v5.4s, v29.16b, v7.4b[1]
        ldp     q30, q29, [x11, #80]
        prfm    pldl1strm, [x9]
        sdot    v4.4s, v28.16b, v6.4b[2]
        sdot    v5.4s, v28.16b, v7.4b[2]
        fcvtl   v26.4s, v24.4h
        sdot    v4.4s, v27.16b, v6.4b[3]
        ldr     s6, [x15]
        sdot    v5.4s, v27.16b, v7.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v4.4s, v30.16b, v23.4b[0]
        ldr     s7, [x15, #(XS_STRIDE)]
        sdot    v5.4s, v30.16b, v22.4b[0]
        fcvtl2  v25.4s, v24.8h
        sdot    v4.4s, v29.16b, v23.4b[1]
        prfm    pldl1strm, [x9, #64]
        sdot    v5.4s, v29.16b, v22.4b[1]
        ldp     q30, q29, [x11, #144]
        sdot    v4.4s, v28.16b, v23.4b[2]
        sdot    v5.4s, v28.16b, v22.4b[2]
        sdot    v4.4s, v27.16b, v23.4b[3]
        ldr     q23, [x13, #48]
        sdot    v5.4s, v27.16b, v22.4b[3]
        ldp     q28, q27, [x11, #176]
        fmul    v6.4s, v26.4s, v6.s[0]
        ldr     q22, [x13, #(XQ_STRIDE + 48)]
        fmul    v7.4s, v26.4s, v7.s[0]
        fsub    v4.4s, v4.4s, v31.4s
        fsub    v5.4s, v5.4s, v31.4s
        fmla    v0.4s, v4.4s, v6.4s
        ldr     q6, [x13, #32]
        prfm    pldl1strm, [x9, #128]
        fmla    v2.4s, v5.4s, v7.4s
        ldp     q4, q5, [x12]
        sdot    v4.4s, v30.16b, v6.4b[0]
        ldr     q7, [x13, #(XQ_STRIDE + 32)]
        sdot    v5.4s, v30.16b, v7.4b[0]
        sdot    v4.4s, v29.16b, v6.4b[1]
        sdot    v5.4s, v29.16b, v7.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v4.4s, v28.16b, v6.4b[2]
        sdot    v5.4s, v28.16b, v7.4b[2]
        sdot    v4.4s, v27.16b, v6.4b[3]
        ldr     s6, [x15, #4]
        sdot    v5.4s, v27.16b, v7.4b[3]
        ldp     q28, q27, [x11, #240]
        prfm    pldl1strm, [x9, #192]
        sdot    v4.4s, v30.16b, v23.4b[0]
        ldr     s7, [x15, #(XS_STRIDE + 4)]
        sdot    v5.4s, v30.16b, v22.4b[0]
        sdot    v4.4s, v29.16b, v23.4b[1]
        ldr     q24, [x11, #272]
        sdot    v5.4s, v29.16b, v22.4b[1]
        ldp     q30, q29, [x11, #288]
        sdot    v4.4s, v28.16b, v23.4b[2]
        sdot    v5.4s, v28.16b, v22.4b[2]
        sdot    v4.4s, v27.16b, v23.4b[3]
        ldr     q23, [x13, #80]
        sdot    v5.4s, v27.16b, v22.4b[3]
        ldp     q28, q27, [x11, #320]
        fmul    v6.4s, v25.4s, v6.s[0]
        ldr     q22, [x13, #(XQ_STRIDE + 80)]
        prfm    pldl1strm, [x9, #256]
        fmul    v7.4s, v25.4s, v7.s[0]
        fsub    v4.4s, v4.4s, v31.4s
        fsub    v5.4s, v5.4s, v31.4s
        fmla    v1.4s, v4.4s, v6.4s
        ldr     q6, [x13, #64]
        fmla    v3.4s, v5.4s, v7.4s
        add     x9, x9, #272
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        ret

        .balign 32
gn_f3:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        ldp     q30, q29, [x11, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q24, [x11]
        ldr     q22, [x13, #(XQ_STRIDE + 16)]
        ldr     q23, [x13, #16]
        ldr     q9, [x13]
        ldp     q6, q7, [x12]
        ldr     q10, [x13, #(XQ_STRIDE)]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 16)]
3:
        ldr     q8, [x12]
        sdot    v6.4s, v30.16b, v9.4b[0]
        ldr     q11, [x13, #(2 * XQ_STRIDE)]
        sdot    v7.4s, v30.16b, v10.4b[0]
        sdot    v8.4s, v30.16b, v11.4b[0]
        sdot    v6.4s, v29.16b, v9.4b[1]
        sdot    v7.4s, v29.16b, v10.4b[1]
        sdot    v8.4s, v29.16b, v11.4b[1]
        ldp     q30, q29, [x11, #80]
        prfm    pldl1strm, [x9]
        sdot    v6.4s, v28.16b, v9.4b[2]
        sdot    v7.4s, v28.16b, v10.4b[2]
        sdot    v8.4s, v28.16b, v11.4b[2]
        fcvtl   v26.4s, v24.4h
        sdot    v6.4s, v27.16b, v9.4b[3]
        ldr     s9, [x15]
        sdot    v7.4s, v27.16b, v10.4b[3]
        ldr     s10, [x15, #(XS_STRIDE)]
        sdot    v8.4s, v27.16b, v11.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v6.4s, v30.16b, v23.4b[0]
        sdot    v7.4s, v30.16b, v22.4b[0]
        sdot    v8.4s, v30.16b, v21.4b[0]
        ldr     s11, [x15, #(2 * XS_STRIDE)]
        fcvtl2  v25.4s, v24.8h
        sdot    v6.4s, v29.16b, v23.4b[1]
        sdot    v7.4s, v29.16b, v22.4b[1]
        sdot    v8.4s, v29.16b, v21.4b[1]
        ldp     q30, q29, [x11, #144]
        prfm    pldl1strm, [x9, #64]
        sdot    v6.4s, v28.16b, v23.4b[2]
        sdot    v7.4s, v28.16b, v22.4b[2]
        sdot    v8.4s, v28.16b, v21.4b[2]
        sdot    v6.4s, v27.16b, v23.4b[3]
        sdot    v7.4s, v27.16b, v22.4b[3]
        sdot    v8.4s, v27.16b, v21.4b[3]
        ldp     q28, q27, [x11, #176]
        fmul    v9.4s, v26.4s, v9.s[0]
        fmul    v10.4s, v26.4s, v10.s[0]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 48)]
        fsub    v6.4s, v6.4s, v31.4s
        ldr     q22, [x13, #(XQ_STRIDE + 48)]
        fsub    v7.4s, v7.4s, v31.4s
        ldr     q23, [x13, #48]
        fmla    v0.4s, v6.4s, v9.4s
        ldr     q9, [x13, #32]
        fmla    v2.4s, v7.4s, v10.4s
        ldp     q6, q7, [x12]
        fmul    v11.4s, v26.4s, v11.s[0]
        ldr     q10, [x13, #(XQ_STRIDE + 32)]
        fsub    v8.4s, v8.4s, v31.4s
        prfm    pldl1strm, [x9, #128]
        fmla    v4.4s, v8.4s, v11.4s
        ldr     q8, [x12]
        sdot    v6.4s, v30.16b, v9.4b[0]
        ldr     q11, [x13, #(2 * XQ_STRIDE + 32)]
        sdot    v7.4s, v30.16b, v10.4b[0]
        sdot    v8.4s, v30.16b, v11.4b[0]
        sdot    v6.4s, v29.16b, v9.4b[1]
        sdot    v7.4s, v29.16b, v10.4b[1]
        sdot    v8.4s, v29.16b, v11.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v6.4s, v28.16b, v9.4b[2]
        sdot    v7.4s, v28.16b, v10.4b[2]
        sdot    v8.4s, v28.16b, v11.4b[2]
        sdot    v6.4s, v27.16b, v9.4b[3]
        ldr     s9, [x15, #4]
        sdot    v7.4s, v27.16b, v10.4b[3]
        ldr     s10, [x15, #(XS_STRIDE + 4)]
        sdot    v8.4s, v27.16b, v11.4b[3]
        ldp     q28, q27, [x11, #240]
        prfm    pldl1strm, [x9, #192]
        sdot    v6.4s, v30.16b, v23.4b[0]
        sdot    v7.4s, v30.16b, v22.4b[0]
        ldr     s11, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v8.4s, v30.16b, v21.4b[0]
        sdot    v6.4s, v29.16b, v23.4b[1]
        sdot    v7.4s, v29.16b, v22.4b[1]
        sdot    v8.4s, v29.16b, v21.4b[1]
        ldp     q30, q29, [x11, #288]
        sdot    v6.4s, v28.16b, v23.4b[2]
        sdot    v7.4s, v28.16b, v22.4b[2]
        sdot    v8.4s, v28.16b, v21.4b[2]
        sdot    v6.4s, v27.16b, v23.4b[3]
        sdot    v7.4s, v27.16b, v22.4b[3]
        sdot    v8.4s, v27.16b, v21.4b[3]
        ldp     q28, q27, [x11, #320]
        fmul    v9.4s, v25.4s, v9.s[0]
        fmul    v10.4s, v25.4s, v10.s[0]
        ldr     q24, [x11, #272]
        prfm    pldl1strm, [x9, #256]
        fsub    v6.4s, v6.4s, v31.4s
        ldr     q22, [x13, #(XQ_STRIDE + 80)]
        fsub    v7.4s, v7.4s, v31.4s
        ldr     q23, [x13, #80]
        fmla    v1.4s, v6.4s, v9.4s
        ldr     q9, [x13, #64]
        fmla    v3.4s, v7.4s, v10.4s
        ldp     q6, q7, [x12]
        fmul    v11.4s, v25.4s, v11.s[0]
        ldr     q10, [x13, #(XQ_STRIDE + 64)]
        fsub    v8.4s, v8.4s, v31.4s
        ldr     q21, [x13, #(2 * XQ_STRIDE + 80)]
        fmla    v5.4s, v8.4s, v11.4s
        add     x9, x9, #272
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        ret

        .balign 32
gn_f4:
        ldr     q31, [x12]
        movi    v0.4s, #0
        movi    v1.4s, #0
        movi    v2.4s, #0
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movi    v6.4s, #0
        movi    v7.4s, #0
        ldp     q30, q29, [x11, #16]
        ldp     q28, q27, [x11, #48]
        ldr     q12, [x13]
        ldp     q8, q9, [x12]
        ldr     q13, [x13, #(XQ_STRIDE)]
        ldr     q24, [x11]
        ldr     q23, [x13, #16]
        ldr     q14, [x13, #(2 * XQ_STRIDE)]
3:
        ldp     q10, q11, [x12]
        sdot    v8.4s, v30.16b, v12.4b[0]
        ldr     q15, [x13, #(3 * XQ_STRIDE)]
        sdot    v9.4s, v30.16b, v13.4b[0]
        ldr     q22, [x13, #(XQ_STRIDE + 16)]
        sdot    v10.4s, v30.16b, v14.4b[0]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v11.4s, v30.16b, v15.4b[0]
        ldr     q20, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v8.4s, v29.16b, v12.4b[1]
        sdot    v9.4s, v29.16b, v13.4b[1]
        sdot    v10.4s, v29.16b, v14.4b[1]
        sdot    v11.4s, v29.16b, v15.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v8.4s, v28.16b, v12.4b[2]
        prfm    pldl1strm, [x9]
        sdot    v9.4s, v28.16b, v13.4b[2]
        sdot    v10.4s, v28.16b, v14.4b[2]
        sdot    v11.4s, v28.16b, v15.4b[2]
        fcvtl   v26.4s, v24.4h
        sdot    v8.4s, v27.16b, v12.4b[3]
        sdot    v9.4s, v27.16b, v13.4b[3]
        sdot    v10.4s, v27.16b, v14.4b[3]
        sdot    v11.4s, v27.16b, v15.4b[3]
        ldp     q28, q27, [x11, #112]
        sdot    v8.4s, v30.16b, v23.4b[0]
        ldr     s12, [x15]
        sdot    v9.4s, v30.16b, v22.4b[0]
        ldr     s13, [x15, #(XS_STRIDE)]
        sdot    v10.4s, v30.16b, v21.4b[0]
        sdot    v11.4s, v30.16b, v20.4b[0]
        fcvtl2  v25.4s, v24.8h
        sdot    v8.4s, v29.16b, v23.4b[1]
        sdot    v9.4s, v29.16b, v22.4b[1]
        ldr     s14, [x15, #(2 * XS_STRIDE)]
        sdot    v10.4s, v29.16b, v21.4b[1]
        ldr     s15, [x15, #(3 * XS_STRIDE)]
        sdot    v11.4s, v29.16b, v20.4b[1]
        sdot    v8.4s, v28.16b, v23.4b[2]
        prfm    pldl1strm, [x9, #64]
        sdot    v9.4s, v28.16b, v22.4b[2]
        sdot    v10.4s, v28.16b, v21.4b[2]
        sdot    v11.4s, v28.16b, v20.4b[2]
        ldp     q30, q29, [x11, #144]
        sdot    v8.4s, v27.16b, v23.4b[3]
        sdot    v9.4s, v27.16b, v22.4b[3]
        sdot    v10.4s, v27.16b, v21.4b[3]
        sdot    v11.4s, v27.16b, v20.4b[3]
        fmul    v12.4s, v26.4s, v12.s[0]
        fmul    v13.4s, v26.4s, v13.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        fsub    v9.4s, v9.4s, v31.4s
        ldp     q28, q27, [x11, #176]
        fmla    v0.4s, v8.4s, v12.4s
        ldr     q12, [x13, #32]
        fmla    v2.4s, v9.4s, v13.4s
        ldp     q8, q9, [x12]
        fmul    v14.4s, v26.4s, v14.s[0]
        ldr     q13, [x13, #(XQ_STRIDE + 32)]
        fmul    v15.4s, v26.4s, v15.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        ldr     q22, [x13, #(XQ_STRIDE + 48)]
        fsub    v11.4s, v11.4s, v31.4s
        ldr     q23, [x13, #48]
        fmla    v4.4s, v10.4s, v14.4s
        ldr     q14, [x13, #(2 * XQ_STRIDE + 32)]
        prfm    pldl1strm, [x9, #128]
        fmla    v6.4s, v11.4s, v15.4s
        ldp     q10, q11, [x12]
        sdot    v8.4s, v30.16b, v12.4b[0]
        ldr     q15, [x13, #(3 * XQ_STRIDE + 32)]
        sdot    v9.4s, v30.16b, v13.4b[0]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v10.4s, v30.16b, v14.4b[0]
        ldr     q20, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v11.4s, v30.16b, v15.4b[0]
        sdot    v8.4s, v29.16b, v12.4b[1]
        sdot    v9.4s, v29.16b, v13.4b[1]
        sdot    v10.4s, v29.16b, v14.4b[1]
        sdot    v11.4s, v29.16b, v15.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v8.4s, v28.16b, v12.4b[2]
        sdot    v9.4s, v28.16b, v13.4b[2]
        sdot    v10.4s, v28.16b, v14.4b[2]
        sdot    v11.4s, v28.16b, v15.4b[2]
        sdot    v8.4s, v27.16b, v12.4b[3]
        sdot    v9.4s, v27.16b, v13.4b[3]
        sdot    v10.4s, v27.16b, v14.4b[3]
        ldr     s12, [x15, #4]
        sdot    v11.4s, v27.16b, v15.4b[3]
        ldp     q28, q27, [x11, #240]
        sdot    v8.4s, v30.16b, v23.4b[0]
        ldr     s13, [x15, #(XS_STRIDE + 4)]
        prfm    pldl1strm, [x9, #192]
        sdot    v9.4s, v30.16b, v22.4b[0]
        sdot    v10.4s, v30.16b, v21.4b[0]
        sdot    v11.4s, v30.16b, v20.4b[0]
        sdot    v8.4s, v29.16b, v23.4b[1]
        sdot    v9.4s, v29.16b, v22.4b[1]
        ldr     s14, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v10.4s, v29.16b, v21.4b[1]
        ldr     s15, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v11.4s, v29.16b, v20.4b[1]
        sdot    v8.4s, v28.16b, v23.4b[2]
        sdot    v9.4s, v28.16b, v22.4b[2]
        sdot    v10.4s, v28.16b, v21.4b[2]
        sdot    v11.4s, v28.16b, v20.4b[2]
        ldp     q30, q29, [x11, #288]
        sdot    v8.4s, v27.16b, v23.4b[3]
        sdot    v9.4s, v27.16b, v22.4b[3]
        sdot    v10.4s, v27.16b, v21.4b[3]
        sdot    v11.4s, v27.16b, v20.4b[3]
        fmul    v12.4s, v25.4s, v12.s[0]
        fmul    v13.4s, v25.4s, v13.s[0]
        fsub    v8.4s, v8.4s, v31.4s
        prfm    pldl1strm, [x9, #256]
        fsub    v9.4s, v9.4s, v31.4s
        ldp     q28, q27, [x11, #320]
        fmla    v1.4s, v8.4s, v12.4s
        ldr     q12, [x13, #64]
        fmla    v3.4s, v9.4s, v13.4s
        ldp     q8, q9, [x12]
        fmul    v14.4s, v25.4s, v14.s[0]
        ldr     q13, [x13, #(XQ_STRIDE + 64)]
        fmul    v15.4s, v25.4s, v15.s[0]
        ldr     q24, [x11, #272]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        ldr     q23, [x13, #80]
        fmla    v5.4s, v10.4s, v14.4s
        ldr     q14, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v11.4s, v15.4s
        add     x9, x9, #272
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        ret

        .balign 32
gn_f5:
        ldr     q31, [x12]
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
        ldp     q30, q29, [x11, #16]
        ldr     q15, [x13]
        ldp     q10, q11, [x12]
        ldr     q16, [x13, #(XQ_STRIDE)]
        ldp     q28, q27, [x11, #48]
        ldr     q17, [x13, #(2 * XQ_STRIDE)]
        ldp     q12, q13, [x12]
        ldr     q18, [x13, #(3 * XQ_STRIDE)]
        ldr     q24, [x11]
3:
        ldr     q14, [x12]
        sdot    v10.4s, v30.16b, v15.4b[0]
        ldr     q19, [x14]
        sdot    v11.4s, v30.16b, v16.4b[0]
        sdot    v12.4s, v30.16b, v17.4b[0]
        sdot    v13.4s, v30.16b, v18.4b[0]
        sdot    v14.4s, v30.16b, v19.4b[0]
        ldr     q23, [x13, #16]
        sdot    v10.4s, v29.16b, v15.4b[1]
        ldr     q22, [x13, #(XQ_STRIDE + 16)]
        sdot    v11.4s, v29.16b, v16.4b[1]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v12.4s, v29.16b, v17.4b[1]
        ldr     q20, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v13.4s, v29.16b, v18.4b[1]
        sdot    v14.4s, v29.16b, v19.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v10.4s, v28.16b, v15.4b[2]
        prfm    pldl1strm, [x9]
        sdot    v11.4s, v28.16b, v16.4b[2]
        sdot    v12.4s, v28.16b, v17.4b[2]
        sdot    v13.4s, v28.16b, v18.4b[2]
        sdot    v14.4s, v28.16b, v19.4b[2]
        fcvtl   v26.4s, v24.4h
        sdot    v10.4s, v27.16b, v15.4b[3]
        sdot    v11.4s, v27.16b, v16.4b[3]
        sdot    v12.4s, v27.16b, v17.4b[3]
        sdot    v13.4s, v27.16b, v18.4b[3]
        sdot    v14.4s, v27.16b, v19.4b[3]
        ldr     q19, [x14, #16]
        sdot    v10.4s, v30.16b, v23.4b[0]
        ldp     q28, q27, [x11, #112]
        sdot    v11.4s, v30.16b, v22.4b[0]
        sdot    v12.4s, v30.16b, v21.4b[0]
        sdot    v13.4s, v30.16b, v20.4b[0]
        sdot    v14.4s, v30.16b, v19.4b[0]
        ldr     s15, [x15]
        fcvtl2  v25.4s, v24.8h
        ldr     s16, [x15, #(XS_STRIDE)]
        sdot    v10.4s, v29.16b, v23.4b[1]
        sdot    v11.4s, v29.16b, v22.4b[1]
        sdot    v12.4s, v29.16b, v21.4b[1]
        sdot    v13.4s, v29.16b, v20.4b[1]
        sdot    v14.4s, v29.16b, v19.4b[1]
        ldr     s17, [x15, #(2 * XS_STRIDE)]
        sdot    v10.4s, v28.16b, v23.4b[2]
        ldr     s18, [x15, #(3 * XS_STRIDE)]
        prfm    pldl1strm, [x9, #64]
        sdot    v11.4s, v28.16b, v22.4b[2]
        sdot    v12.4s, v28.16b, v21.4b[2]
        sdot    v13.4s, v28.16b, v20.4b[2]
        sdot    v14.4s, v28.16b, v19.4b[2]
        sdot    v10.4s, v27.16b, v23.4b[3]
        sdot    v11.4s, v27.16b, v22.4b[3]
        sdot    v12.4s, v27.16b, v21.4b[3]
        sdot    v13.4s, v27.16b, v20.4b[3]
        ldp     q30, q29, [x11, #144]
        sdot    v14.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(4 * XS_STRIDE)]
        fmul    v15.4s, v26.4s, v15.s[0]
        fmul    v16.4s, v26.4s, v16.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        fsub    v11.4s, v11.4s, v31.4s
        fmla    v0.4s, v10.4s, v15.4s
        ldr     q15, [x13, #32]
        fmla    v2.4s, v11.4s, v16.4s
        ldp     q10, q11, [x12]
        fmul    v17.4s, v26.4s, v17.s[0]
        ldr     q16, [x13, #(XQ_STRIDE + 32)]
        fmul    v18.4s, v26.4s, v18.s[0]
        fsub    v12.4s, v12.4s, v31.4s
        ldp     q28, q27, [x11, #176]
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v4.4s, v12.4s, v17.4s
        ldr     q17, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v6.4s, v13.4s, v18.4s
        ldp     q12, q13, [x12]
        fmul    v19.4s, v26.4s, v19.s[0]
        ldr     q18, [x13, #(3 * XQ_STRIDE + 32)]
        fsub    v14.4s, v14.4s, v31.4s
        prfm    pldl1strm, [x9, #128]
        fmla    v8.4s, v14.4s, v19.4s
        ldr     q14, [x12]
        sdot    v10.4s, v30.16b, v15.4b[0]
        ldr     q19, [x14, #32]
        sdot    v11.4s, v30.16b, v16.4b[0]
        sdot    v12.4s, v30.16b, v17.4b[0]
        sdot    v13.4s, v30.16b, v18.4b[0]
        ldr     q23, [x13, #48]
        sdot    v14.4s, v30.16b, v19.4b[0]
        ldr     q22, [x13, #(XQ_STRIDE + 48)]
        sdot    v10.4s, v29.16b, v15.4b[1]
        ldr     q21, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v11.4s, v29.16b, v16.4b[1]
        ldr     q20, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v12.4s, v29.16b, v17.4b[1]
        sdot    v13.4s, v29.16b, v18.4b[1]
        sdot    v14.4s, v29.16b, v19.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v10.4s, v28.16b, v15.4b[2]
        sdot    v11.4s, v28.16b, v16.4b[2]
        sdot    v12.4s, v28.16b, v17.4b[2]
        sdot    v13.4s, v28.16b, v18.4b[2]
        sdot    v14.4s, v28.16b, v19.4b[2]
        sdot    v10.4s, v27.16b, v15.4b[3]
        sdot    v11.4s, v27.16b, v16.4b[3]
        sdot    v12.4s, v27.16b, v17.4b[3]
        sdot    v13.4s, v27.16b, v18.4b[3]
        sdot    v14.4s, v27.16b, v19.4b[3]
        ldr     q19, [x14, #48]
        sdot    v10.4s, v30.16b, v23.4b[0]
        ldp     q28, q27, [x11, #240]
        prfm    pldl1strm, [x9, #192]
        sdot    v11.4s, v30.16b, v22.4b[0]
        sdot    v12.4s, v30.16b, v21.4b[0]
        sdot    v13.4s, v30.16b, v20.4b[0]
        ldr     s15, [x15, #4]
        sdot    v14.4s, v30.16b, v19.4b[0]
        ldr     s16, [x15, #(XS_STRIDE + 4)]
        sdot    v10.4s, v29.16b, v23.4b[1]
        sdot    v11.4s, v29.16b, v22.4b[1]
        sdot    v12.4s, v29.16b, v21.4b[1]
        sdot    v13.4s, v29.16b, v20.4b[1]
        sdot    v14.4s, v29.16b, v19.4b[1]
        ldr     s17, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v10.4s, v28.16b, v23.4b[2]
        ldr     s18, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v11.4s, v28.16b, v22.4b[2]
        sdot    v12.4s, v28.16b, v21.4b[2]
        sdot    v13.4s, v28.16b, v20.4b[2]
        sdot    v14.4s, v28.16b, v19.4b[2]
        sdot    v10.4s, v27.16b, v23.4b[3]
        sdot    v11.4s, v27.16b, v22.4b[3]
        sdot    v12.4s, v27.16b, v21.4b[3]
        sdot    v13.4s, v27.16b, v20.4b[3]
        ldp     q30, q29, [x11, #288]
        sdot    v14.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(4 * XS_STRIDE + 4)]
        fmul    v15.4s, v25.4s, v15.s[0]
        fmul    v16.4s, v25.4s, v16.s[0]
        fsub    v10.4s, v10.4s, v31.4s
        prfm    pldl1strm, [x9, #256]
        fsub    v11.4s, v11.4s, v31.4s
        fmla    v1.4s, v10.4s, v15.4s
        ldr     q15, [x13, #64]
        fmla    v3.4s, v11.4s, v16.4s
        ldp     q10, q11, [x12]
        fmul    v17.4s, v25.4s, v17.s[0]
        ldr     q16, [x13, #(XQ_STRIDE + 64)]
        fmul    v18.4s, v25.4s, v18.s[0]
        fsub    v12.4s, v12.4s, v31.4s
        ldp     q28, q27, [x11, #320]
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v5.4s, v12.4s, v17.4s
        ldr     q17, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v13.4s, v18.4s
        ldp     q12, q13, [x12]
        fmul    v19.4s, v25.4s, v19.s[0]
        ldr     q18, [x13, #(3 * XQ_STRIDE + 64)]
        fsub    v14.4s, v14.4s, v31.4s
        ldr     q24, [x11, #272]
        fmla    v9.4s, v14.4s, v19.4s
        add     x9, x9, #272
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        fadd    v8.4s, v8.4s, v9.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        st1     {v8.4s}, [x6], x20
        ret

        .balign 32
gn_f6:
        ldr     q31, [x12]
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
        ldp     q30, q29, [x11, #16]
        ldr     q18, [x13]
        ldp     q12, q13, [x12]
        ldr     q19, [x13, #(XQ_STRIDE)]
        ldr     q20, [x13, #(2 * XQ_STRIDE)]
        ldp     q14, q15, [x12]
        ldr     q21, [x13, #(3 * XQ_STRIDE)]
        ldp     q28, q27, [x11, #48]
        ldr     q22, [x14]
3:
        ldp     q16, q17, [x12]
        sdot    v12.4s, v30.16b, v18.4b[0]
        ldr     q23, [x14, #(XQ_STRIDE)]
        sdot    v13.4s, v30.16b, v19.4b[0]
        ldr     q24, [x11]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v29.16b, v18.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #80]
        sdot    v12.4s, v28.16b, v18.4b[2]
        prfm    pldl1strm, [x9]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        fcvtl   v26.4s, v24.4h
        sdot    v12.4s, v27.16b, v18.4b[3]
        ldr     q18, [x13, #16]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     q19, [x13, #(XQ_STRIDE + 16)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     q20, [x13, #(2 * XQ_STRIDE + 16)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 16)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     q22, [x14, #16]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     q23, [x14, #(XQ_STRIDE + 16)]
        sdot    v12.4s, v30.16b, v18.4b[0]
        ldp     q28, q27, [x11, #112]
        sdot    v13.4s, v30.16b, v19.4b[0]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        fcvtl2  v25.4s, v24.8h
        sdot    v12.4s, v29.16b, v18.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        sdot    v12.4s, v28.16b, v18.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        prfm    pldl1strm, [x9, #64]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v27.16b, v18.4b[3]
        ldr     s18, [x15]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(XS_STRIDE)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     s20, [x15, #(2 * XS_STRIDE)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     s21, [x15, #(3 * XS_STRIDE)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     s22, [x15, #(4 * XS_STRIDE)]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     s23, [x15, #(5 * XS_STRIDE)]
        fmul    v18.4s, v26.4s, v18.s[0]
        fmul    v19.4s, v26.4s, v19.s[0]
        ldp     q30, q29, [x11, #144]
        fsub    v12.4s, v12.4s, v31.4s
        fsub    v13.4s, v13.4s, v31.4s
        fmla    v0.4s, v12.4s, v18.4s
        ldr     q18, [x13, #32]
        fmla    v2.4s, v13.4s, v19.4s
        ldp     q12, q13, [x12]
        fmul    v20.4s, v26.4s, v20.s[0]
        ldr     q19, [x13, #(XQ_STRIDE + 32)]
        fmul    v21.4s, v26.4s, v21.s[0]
        fsub    v14.4s, v14.4s, v31.4s
        fsub    v15.4s, v15.4s, v31.4s
        fmla    v4.4s, v14.4s, v20.4s
        ldr     q20, [x13, #(2 * XQ_STRIDE + 32)]
        fmla    v6.4s, v15.4s, v21.4s
        ldp     q14, q15, [x12]
        fmul    v22.4s, v26.4s, v22.s[0]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 32)]
        fmul    v23.4s, v26.4s, v23.s[0]
        ldp     q28, q27, [x11, #176]
        fsub    v16.4s, v16.4s, v31.4s
        fsub    v17.4s, v17.4s, v31.4s
        fmla    v8.4s, v16.4s, v22.4s
        ldr     q22, [x14, #32]
        prfm    pldl1strm, [x9, #128]
        fmla    v10.4s, v17.4s, v23.4s
        ldp     q16, q17, [x12]
        sdot    v12.4s, v30.16b, v18.4b[0]
        ldr     q23, [x14, #(XQ_STRIDE + 32)]
        sdot    v13.4s, v30.16b, v19.4b[0]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v29.16b, v18.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        ldp     q30, q29, [x11, #208]
        sdot    v12.4s, v28.16b, v18.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v27.16b, v18.4b[3]
        ldr     q18, [x13, #48]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     q19, [x13, #(XQ_STRIDE + 48)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     q20, [x13, #(2 * XQ_STRIDE + 48)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 48)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     q22, [x14, #48]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     q23, [x14, #(XQ_STRIDE + 48)]
        sdot    v12.4s, v30.16b, v18.4b[0]
        ldp     q28, q27, [x11, #240]
        prfm    pldl1strm, [x9, #192]
        sdot    v13.4s, v30.16b, v19.4b[0]
        sdot    v14.4s, v30.16b, v20.4b[0]
        sdot    v15.4s, v30.16b, v21.4b[0]
        sdot    v16.4s, v30.16b, v22.4b[0]
        sdot    v17.4s, v30.16b, v23.4b[0]
        sdot    v12.4s, v29.16b, v18.4b[1]
        sdot    v13.4s, v29.16b, v19.4b[1]
        sdot    v14.4s, v29.16b, v20.4b[1]
        sdot    v15.4s, v29.16b, v21.4b[1]
        sdot    v16.4s, v29.16b, v22.4b[1]
        sdot    v17.4s, v29.16b, v23.4b[1]
        sdot    v12.4s, v28.16b, v18.4b[2]
        sdot    v13.4s, v28.16b, v19.4b[2]
        sdot    v14.4s, v28.16b, v20.4b[2]
        sdot    v15.4s, v28.16b, v21.4b[2]
        sdot    v16.4s, v28.16b, v22.4b[2]
        sdot    v17.4s, v28.16b, v23.4b[2]
        sdot    v12.4s, v27.16b, v18.4b[3]
        ldr     s18, [x15, #4]
        sdot    v13.4s, v27.16b, v19.4b[3]
        ldr     s19, [x15, #(XS_STRIDE + 4)]
        sdot    v14.4s, v27.16b, v20.4b[3]
        ldr     s20, [x15, #(2 * XS_STRIDE + 4)]
        sdot    v15.4s, v27.16b, v21.4b[3]
        ldr     s21, [x15, #(3 * XS_STRIDE + 4)]
        sdot    v16.4s, v27.16b, v22.4b[3]
        ldr     s22, [x15, #(4 * XS_STRIDE + 4)]
        sdot    v17.4s, v27.16b, v23.4b[3]
        ldr     s23, [x15, #(5 * XS_STRIDE + 4)]
        fmul    v18.4s, v25.4s, v18.s[0]
        fmul    v19.4s, v25.4s, v19.s[0]
        ldp     q30, q29, [x11, #288]
        fsub    v12.4s, v12.4s, v31.4s
        fsub    v13.4s, v13.4s, v31.4s
        prfm    pldl1strm, [x9, #256]
        fmla    v1.4s, v12.4s, v18.4s
        ldr     q18, [x13, #64]
        fmla    v3.4s, v13.4s, v19.4s
        ldp     q12, q13, [x12]
        fmul    v20.4s, v25.4s, v20.s[0]
        ldr     q19, [x13, #(XQ_STRIDE + 64)]
        fmul    v21.4s, v25.4s, v21.s[0]
        fsub    v14.4s, v14.4s, v31.4s
        fsub    v15.4s, v15.4s, v31.4s
        fmla    v5.4s, v14.4s, v20.4s
        ldr     q20, [x13, #(2 * XQ_STRIDE + 64)]
        fmla    v7.4s, v15.4s, v21.4s
        ldp     q14, q15, [x12]
        fmul    v22.4s, v25.4s, v22.s[0]
        ldr     q21, [x13, #(3 * XQ_STRIDE + 64)]
        fmul    v23.4s, v25.4s, v23.s[0]
        ldp     q28, q27, [x11, #320]
        fsub    v16.4s, v16.4s, v31.4s
        fsub    v17.4s, v17.4s, v31.4s
        fmla    v9.4s, v16.4s, v22.4s
        ldr     q22, [x14, #64]
        fmla    v11.4s, v17.4s, v23.4s
        add     x9, x9, #272
        subs    x17, x17, #1
        add     x11, x11, #272
        add     x13, x13, #64
        add     x14, x14, #64
        add     x15, x15, #8
        b.ne    3b
        mov     x6, x21
        fadd    v0.4s, v0.4s, v1.4s
        fadd    v2.4s, v2.4s, v3.4s
        fadd    v4.4s, v4.4s, v5.4s
        fadd    v6.4s, v6.4s, v7.4s
        fadd    v8.4s, v8.4s, v9.4s
        fadd    v10.4s, v10.4s, v11.4s
        st1     {v0.4s}, [x6], x20
        st1     {v2.4s}, [x6], x20
        st1     {v4.4s}, [x6], x20
        st1     {v6.4s}, [x6], x20
        st1     {v8.4s}, [x6], x20
        st1     {v10.4s}, [x6], x20
        ret

