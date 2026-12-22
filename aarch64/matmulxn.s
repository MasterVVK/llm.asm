// ============================================================================
// matmulxn.s: the experts' GEMVs for 1 to 4 x at once on the Cortex-A76.
//
// Written by scripts/gen_moe_kernels.py, which describes them. Do not edit.
//
// void matmul_{q4k,iq4xs,q5k}_4x4_x{1..4}(const void *w x0, const void *t x1,
// uint64 K x2, uint64 r0 x3, uint64 r1 x4): rows r0 .. r1 (multiples of 4) of
// the repacked matrix w times each x of the table t, 24 bytes an x: its int8
// values, their scales and scaled sums by block of 32 in turn (mf_zip), the
// output (f32, by row). Clobbers x5-x17, v0-v31 (v8-v15 whole).
// ============================================================================
        .include "constants.s"

        .section .rodata
        .balign 64
xn_const:
        .equ XN_SUM, 0                          // the sums' start: 1.5 x 2^23
        .rept 8
        .word 0x4B400000
        .endr
        .equ XN_K3F, 32
        .fill 16, 1, 0x3F
        .rept 4                                 // -2^23
        .word 0xCB000000
        .endr
        .equ XN_K23, 64                         // 2^23's exponent byte, zeros
        .fill 15, 1, 0
        .byte 0x4B
        .equ XN_KV, 80                          // IQ4_XS's 16 values
        .byte -127, -104, -83, -65, -49, -35, -22, -10
        .byte 1, 13, 25, 38, 53, 69, 89, 113
        .equ XN_U23, 96
        .rept 4                                 // 2^23 + 128
        .word 0x4B000080
        .endr
        .equ XN_K80, 112
        .fill 16, 1, 0x80
        .equ XN_IDX, 128                        // by sub-block (mod 4): the four
        .byte 0, 16, 16, 31, 1, 16, 16, 31, 2, 16, 16, 31, 3, 16, 16, 31
        .byte 16, 0, 0, 15, 17, 0, 0, 15, 18, 0, 0, 15, 19, 0, 0, 15
        .byte 4, 16, 16, 31, 5, 16, 16, 31, 6, 16, 16, 31, 7, 16, 16, 31
        .byte 20, 0, 0, 15, 21, 0, 0, 15, 22, 0, 0, 15, 23, 0, 0, 15
        .byte 8, 16, 16, 31, 9, 16, 16, 31, 10, 16, 16, 31, 11, 16, 16, 31
        .byte 24, 0, 0, 15, 25, 0, 0, 15, 26, 0, 0, 15, 27, 0, 0, 15
        .byte 12, 16, 16, 31, 13, 16, 16, 31, 14, 16, 16, 31, 15, 16, 16, 31
        .byte 28, 0, 0, 15, 29, 0, 0, 15, 30, 0, 0, 15, 31, 0, 0, 15
        .if . - xn_const != 256
        .error "xn_const"
        .endif

        .text
        .global matmul_q4k_4x4_x1
        .balign 32
matmul_q4k_4x4_x1:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11], #32
        ldp     q2, q3, [x11], #32
        ldp     q30, q4, [x9, #XN_K3F]
        and     v24.16b, v0.16b, v30.16b
        and     v5.16b, v1.16b, v30.16b
        ushr    v26.16b, v0.16b, #2
        ushr    v6.16b, v1.16b, #2
        bit     v26.16b, v2.16b, v31.16b
        sri     v6.16b, v2.16b, #4
        stp     q5, q6, [sp, #80]
        fcvtl   v27.4s, v3.4h
        fcvtl2  v28.4s, v3.8h
        fmul    v0.4s, v27.4s, v4.4s
        fmul    v1.4s, v28.4s, v4.4s
        stp     q0, q1, [sp, #48]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        ldr     q24, [sp, #80]
        ldr     q26, [sp, #96]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_q4k_4x4_x2
        .balign 32
matmul_q4k_4x4_x2:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        ldp     x13, x17, [x1, #24]
        ldr     x22, [x1, #40]
        add     x22, x22, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        movi    v21.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11], #32
        ldp     q2, q3, [x11], #32
        ldp     q30, q4, [x9, #XN_K3F]
        and     v24.16b, v0.16b, v30.16b
        and     v5.16b, v1.16b, v30.16b
        ushr    v26.16b, v0.16b, #2
        ushr    v6.16b, v1.16b, #2
        bit     v26.16b, v2.16b, v31.16b
        sri     v6.16b, v2.16b, #4
        stp     q5, q6, [sp, #80]
        fcvtl   v27.4s, v3.4h
        fcvtl2  v28.4s, v3.8h
        fmul    v0.4s, v27.4s, v4.4s
        fmul    v1.4s, v28.4s, v4.4s
        stp     q0, q1, [sp, #48]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        ldr     q24, [sp, #80]
        ldr     q26, [sp, #96]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        str     q21, [x22], #16
        sub     x13, x13, x2
        sub     x17, x17, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_q4k_4x4_x3
        .balign 32
matmul_q4k_4x4_x3:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        ldp     x13, x17, [x1, #24]
        ldr     x22, [x1, #40]
        add     x22, x22, x3, lsl #2
        ldp     x14, x19, [x1, #48]
        ldr     x23, [x1, #64]
        add     x23, x23, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11], #32
        ldp     q2, q3, [x11], #32
        ldp     q30, q4, [x9, #XN_K3F]
        and     v24.16b, v0.16b, v30.16b
        and     v5.16b, v1.16b, v30.16b
        ushr    v26.16b, v0.16b, #2
        ushr    v6.16b, v1.16b, #2
        bit     v26.16b, v2.16b, v31.16b
        sri     v6.16b, v2.16b, #4
        stp     q5, q6, [sp, #80]
        fcvtl   v27.4s, v3.4h
        fcvtl2  v28.4s, v3.8h
        fmul    v0.4s, v27.4s, v4.4s
        fmul    v1.4s, v28.4s, v4.4s
        stp     q0, q1, [sp, #48]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        ldr     q24, [sp, #80]
        ldr     q26, [sp, #96]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        str     q21, [x22], #16
        sub     x13, x13, x2
        sub     x17, x17, x2, lsr #2
        str     q22, [x23], #16
        sub     x14, x14, x2
        sub     x19, x19, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_q4k_4x4_x4
        .balign 32
matmul_q4k_4x4_x4:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        ldp     x13, x17, [x1, #24]
        ldr     x22, [x1, #40]
        add     x22, x22, x3, lsl #2
        ldp     x14, x19, [x1, #48]
        ldr     x23, [x1, #64]
        add     x23, x23, x3, lsl #2
        ldp     x15, x20, [x1, #72]
        ldr     x24, [x1, #88]
        add     x24, x24, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11], #32
        ldp     q2, q3, [x11], #32
        ldp     q30, q4, [x9, #XN_K3F]
        and     v24.16b, v0.16b, v30.16b
        and     v5.16b, v1.16b, v30.16b
        ushr    v26.16b, v0.16b, #2
        ushr    v6.16b, v1.16b, #2
        bit     v26.16b, v2.16b, v31.16b
        sri     v6.16b, v2.16b, #4
        stp     q5, q6, [sp, #80]
        fcvtl   v27.4s, v3.4h
        fcvtl2  v28.4s, v3.8h
        fmul    v0.4s, v27.4s, v4.4s
        fmul    v1.4s, v28.4s, v4.4s
        stp     q0, q1, [sp, #48]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldr     q11, [x20]
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldr     q11, [x20], #16
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldr     q11, [x20]
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldr     q11, [x20], #16
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        ldr     q24, [sp, #80]
        ldr     q26, [sp, #96]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldr     q11, [x20]
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldr     q11, [x20], #16
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        and     v30.16b, v4.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldr     q11, [x20]
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ushr    v4.16b, v4.16b, #4
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldr     q11, [x20], #16
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[3]
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        str     q21, [x22], #16
        sub     x13, x13, x2
        sub     x17, x17, x2, lsr #2
        str     q22, [x23], #16
        sub     x14, x14, x2
        sub     x19, x19, x2, lsr #2
        str     q23, [x24], #16
        sub     x15, x15, x2
        sub     x20, x20, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_iq4xs_4x4_x1
        .balign 32
matmul_iq4xs_4x4_x1:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        ldr     q26, [x9, #XN_KV]
        ldr     q28, [x9, #XN_U23]
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11]
        ldr     q3, [x11, #32]
        add     x11, x11, #64
        ldr     q30, [x9, #XN_K80]
        eor     v24.16b, v0.16b, v30.16b
        eor     v5.16b, v1.16b, v30.16b
        str     q5, [sp, #80]
        fcvtl   v27.4s, v3.4h
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldr     q8, [x9, #(XN_IDX + 0)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldr     q8, [x9, #(XN_IDX + 32)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldr     q8, [x9, #(XN_IDX + 64)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldr     q8, [x9, #(XN_IDX + 96)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        ldr     q24, [sp, #80]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldr     q8, [x9, #(XN_IDX + 0)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldr     q8, [x9, #(XN_IDX + 32)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldr     q8, [x9, #(XN_IDX + 64)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldr     q8, [x9, #(XN_IDX + 96)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_iq4xs_4x4_x2
        .balign 32
matmul_iq4xs_4x4_x2:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        ldp     x13, x17, [x1, #24]
        ldr     x22, [x1, #40]
        add     x22, x22, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        ldr     q26, [x9, #XN_KV]
        ldr     q28, [x9, #XN_U23]
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        movi    v21.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11]
        ldr     q3, [x11, #32]
        add     x11, x11, #64
        ldr     q30, [x9, #XN_K80]
        eor     v24.16b, v0.16b, v30.16b
        eor     v5.16b, v1.16b, v30.16b
        str     q5, [sp, #80]
        fcvtl   v27.4s, v3.4h
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldr     q8, [x9, #(XN_IDX + 0)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldr     q8, [x9, #(XN_IDX + 32)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldr     q8, [x9, #(XN_IDX + 64)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldr     q8, [x9, #(XN_IDX + 96)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        ldr     q24, [sp, #80]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldr     q8, [x9, #(XN_IDX + 0)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldr     q8, [x9, #(XN_IDX + 32)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldr     q8, [x9, #(XN_IDX + 64)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldr     q8, [x9, #(XN_IDX + 96)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        str     q21, [x22], #16
        sub     x13, x13, x2
        sub     x17, x17, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_iq4xs_4x4_x3
        .balign 32
matmul_iq4xs_4x4_x3:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        ldp     x13, x17, [x1, #24]
        ldr     x22, [x1, #40]
        add     x22, x22, x3, lsl #2
        ldp     x14, x19, [x1, #48]
        ldr     x23, [x1, #64]
        add     x23, x23, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        ldr     q26, [x9, #XN_KV]
        ldr     q28, [x9, #XN_U23]
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11]
        ldr     q3, [x11, #32]
        add     x11, x11, #64
        ldr     q30, [x9, #XN_K80]
        eor     v24.16b, v0.16b, v30.16b
        eor     v5.16b, v1.16b, v30.16b
        str     q5, [sp, #80]
        fcvtl   v27.4s, v3.4h
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldr     q8, [x9, #(XN_IDX + 0)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldr     q8, [x9, #(XN_IDX + 32)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldr     q8, [x9, #(XN_IDX + 64)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldr     q8, [x9, #(XN_IDX + 96)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        ldr     q24, [sp, #80]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldr     q8, [x9, #(XN_IDX + 0)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldr     q8, [x9, #(XN_IDX + 32)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldr     q8, [x9, #(XN_IDX + 64)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldr     q8, [x9, #(XN_IDX + 96)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        str     q21, [x22], #16
        sub     x13, x13, x2
        sub     x17, x17, x2, lsr #2
        str     q22, [x23], #16
        sub     x14, x14, x2
        sub     x19, x19, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_iq4xs_4x4_x4
        .balign 32
matmul_iq4xs_4x4_x4:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        ldp     x13, x17, [x1, #24]
        ldr     x22, [x1, #40]
        add     x22, x22, x3, lsl #2
        ldp     x14, x19, [x1, #48]
        ldr     x23, [x1, #64]
        add     x23, x23, x3, lsl #2
        ldp     x15, x20, [x1, #72]
        ldr     x24, [x1, #88]
        add     x24, x24, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        ldr     q26, [x9, #XN_KV]
        ldr     q28, [x9, #XN_U23]
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11]
        ldr     q3, [x11, #32]
        add     x11, x11, #64
        ldr     q30, [x9, #XN_K80]
        eor     v24.16b, v0.16b, v30.16b
        eor     v5.16b, v1.16b, v30.16b
        str     q5, [sp, #80]
        fcvtl   v27.4s, v3.4h
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldr     q8, [x9, #(XN_IDX + 0)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        ldr     q8, [x20]
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldr     q8, [x9, #(XN_IDX + 32)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        ldr     q8, [x20], #16
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldr     q8, [x9, #(XN_IDX + 64)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        ldr     q8, [x20]
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldr     q8, [x9, #(XN_IDX + 96)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        ldr     q8, [x20], #16
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        ldr     q24, [sp, #80]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldr     q8, [x9, #(XN_IDX + 0)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        ldr     q8, [x20]
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldr     q8, [x9, #(XN_IDX + 32)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        ldr     q8, [x20], #16
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #128
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        and     v30.16b, v4.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        tbl     v30.16b, {v26.16b}, v30.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldr     q8, [x9, #(XN_IDX + 64)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        ldr     q8, [x20]
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        tbl     v0.16b, {v26.16b}, v0.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        tbl     v1.16b, {v26.16b}, v1.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        tbl     v2.16b, {v26.16b}, v2.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        tbl     v3.16b, {v26.16b}, v3.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ushr    v4.16b, v4.16b, #4
        tbl     v4.16b, {v26.16b}, v4.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        tbl     v5.16b, {v26.16b}, v5.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        tbl     v6.16b, {v26.16b}, v6.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        tbl     v7.16b, {v26.16b}, v7.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldr     q8, [x9, #(XN_IDX + 96)]
        tbl     v8.16b, {v24.16b, v25.16b}, v8.16b
        fsub    v8.4s, v8.4s, v28.4s
        fmul    v9.4s, v8.4s, v27.4s
        ldr     q8, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        ldr     q8, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        ldr     q8, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        ldr     q8, [x20], #16
        fsub    v19.4s, v19.4s, v29.4s
        fmul    v10.4s, v9.4s, v8.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        str     q21, [x22], #16
        sub     x13, x13, x2
        sub     x17, x17, x2, lsr #2
        str     q22, [x23], #16
        sub     x14, x14, x2
        sub     x19, x19, x2, lsr #2
        str     q23, [x24], #16
        sub     x15, x15, x2
        sub     x20, x20, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_q5k_4x4_x1
        .balign 32
matmul_q5k_4x4_x1:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        add     x5, x5, x2, lsr #3
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        movi    v22.16b, #0x10
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11], #32
        ldp     q2, q3, [x11], #32
        ldp     q30, q4, [x9, #XN_K3F]
        and     v24.16b, v0.16b, v30.16b
        and     v5.16b, v1.16b, v30.16b
        ushr    v26.16b, v0.16b, #2
        ushr    v6.16b, v1.16b, #2
        bit     v26.16b, v2.16b, v31.16b
        sri     v6.16b, v2.16b, #4
        stp     q5, q6, [sp, #80]
        fcvtl   v27.4s, v3.4h
        fcvtl2  v28.4s, v3.8h
        fmul    v0.4s, v27.4s, v4.4s
        fmul    v1.4s, v28.4s, v4.4s
        stp     q0, q1, [sp, #48]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q23, q19, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v21.16b, v23.16b, #4
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v21.16b, v23.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v21.16b, v23.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v21.16b, v19.16b, #4
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v21.16b, v19.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v21.16b, v19.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v21.16b, v23.16b, #3
        bit     v0.16b, v21.16b, v22.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v21.16b, v23.16b, #1
        bit     v1.16b, v21.16b, v22.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v21.16b, v23.16b, #1
        bit     v2.16b, v21.16b, v22.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v21.16b, v23.16b, #3
        bit     v3.16b, v21.16b, v22.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v21.16b, v19.16b, #3
        bit     v4.16b, v21.16b, v22.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v21.16b, v19.16b, #1
        bit     v5.16b, v21.16b, v22.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v21.16b, v19.16b, #1
        bit     v6.16b, v21.16b, v22.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v21.16b, v19.16b, #3
        bit     v7.16b, v21.16b, v22.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #416]
        prfm    pldl1strm, [x11, #480]
        prfm    pldl1strm, [x11, #544]
        ldp     q23, q19, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v21.16b, v23.16b, #4
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v21.16b, v23.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v21.16b, v23.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v21.16b, v19.16b, #4
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v21.16b, v19.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v21.16b, v19.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v21.16b, v23.16b, #3
        bit     v0.16b, v21.16b, v22.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v21.16b, v23.16b, #1
        bit     v1.16b, v21.16b, v22.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v21.16b, v23.16b, #1
        bit     v2.16b, v21.16b, v22.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v21.16b, v23.16b, #3
        bit     v3.16b, v21.16b, v22.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v21.16b, v19.16b, #3
        bit     v4.16b, v21.16b, v22.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v21.16b, v19.16b, #1
        bit     v5.16b, v21.16b, v22.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v21.16b, v19.16b, #1
        bit     v6.16b, v21.16b, v22.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v21.16b, v19.16b, #3
        bit     v7.16b, v21.16b, v22.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        ldr     q24, [sp, #80]
        ldr     q26, [sp, #96]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q23, q19, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v21.16b, v23.16b, #4
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v21.16b, v23.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v21.16b, v23.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v21.16b, v19.16b, #4
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v21.16b, v19.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v21.16b, v19.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v21.16b, v23.16b, #3
        bit     v0.16b, v21.16b, v22.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v21.16b, v23.16b, #1
        bit     v1.16b, v21.16b, v22.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v21.16b, v23.16b, #1
        bit     v2.16b, v21.16b, v22.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v21.16b, v23.16b, #3
        bit     v3.16b, v21.16b, v22.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v21.16b, v19.16b, #3
        bit     v4.16b, v21.16b, v22.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v21.16b, v19.16b, #1
        bit     v5.16b, v21.16b, v22.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v21.16b, v19.16b, #1
        bit     v6.16b, v21.16b, v22.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v21.16b, v19.16b, #3
        bit     v7.16b, v21.16b, v22.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #480]
        prfm    pldl1strm, [x11, #544]
        prfm    pldl1strm, [x11, #608]
        ldp     q23, q19, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v21.16b, v23.16b, #4
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v21.16b, v23.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v21.16b, v23.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v21.16b, v19.16b, #4
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v21.16b, v19.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v21.16b, v19.16b, #2
        bit     v30.16b, v21.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldr     q16, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v21.16b, v23.16b, #3
        bit     v0.16b, v21.16b, v22.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v21.16b, v23.16b, #1
        bit     v1.16b, v21.16b, v22.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v21.16b, v23.16b, #1
        bit     v2.16b, v21.16b, v22.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v21.16b, v23.16b, #3
        bit     v3.16b, v21.16b, v22.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v21.16b, v19.16b, #3
        bit     v4.16b, v21.16b, v22.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v21.16b, v19.16b, #1
        bit     v5.16b, v21.16b, v22.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v21.16b, v19.16b, #1
        bit     v6.16b, v21.16b, v22.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v21.16b, v19.16b, #3
        bit     v7.16b, v21.16b, v22.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_q5k_4x4_x2
        .balign 32
matmul_q5k_4x4_x2:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        ldp     x13, x17, [x1, #24]
        ldr     x22, [x1, #40]
        add     x22, x22, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        add     x5, x5, x2, lsr #3
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        movi    v22.16b, #0x10
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        movi    v21.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11], #32
        ldp     q2, q3, [x11], #32
        ldp     q30, q4, [x9, #XN_K3F]
        and     v24.16b, v0.16b, v30.16b
        and     v5.16b, v1.16b, v30.16b
        ushr    v26.16b, v0.16b, #2
        ushr    v6.16b, v1.16b, #2
        bit     v26.16b, v2.16b, v31.16b
        sri     v6.16b, v2.16b, #4
        stp     q5, q6, [sp, #80]
        fcvtl   v27.4s, v3.4h
        fcvtl2  v28.4s, v3.8h
        fmul    v0.4s, v27.4s, v4.4s
        fmul    v1.4s, v28.4s, v4.4s
        stp     q0, q1, [sp, #48]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q23, q18, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v19.16b, v23.16b, #4
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v19.16b, v23.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v19.16b, v23.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v19.16b, v18.16b, #4
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v19.16b, v18.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v18.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v19.16b, v18.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v19.16b, v23.16b, #3
        bit     v0.16b, v19.16b, v22.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v19.16b, v23.16b, #1
        bit     v1.16b, v19.16b, v22.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v19.16b, v23.16b, #1
        bit     v2.16b, v19.16b, v22.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v19.16b, v23.16b, #3
        bit     v3.16b, v19.16b, v22.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v19.16b, v18.16b, #3
        bit     v4.16b, v19.16b, v22.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v19.16b, v18.16b, #1
        bit     v5.16b, v19.16b, v22.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v19.16b, v18.16b, #1
        bit     v6.16b, v19.16b, v22.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v19.16b, v18.16b, #3
        bit     v7.16b, v19.16b, v22.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #416]
        prfm    pldl1strm, [x11, #480]
        prfm    pldl1strm, [x11, #544]
        ldp     q23, q18, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v19.16b, v23.16b, #4
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v19.16b, v23.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v19.16b, v23.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v19.16b, v18.16b, #4
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v19.16b, v18.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v18.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v19.16b, v18.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v19.16b, v23.16b, #3
        bit     v0.16b, v19.16b, v22.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v19.16b, v23.16b, #1
        bit     v1.16b, v19.16b, v22.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v19.16b, v23.16b, #1
        bit     v2.16b, v19.16b, v22.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v19.16b, v23.16b, #3
        bit     v3.16b, v19.16b, v22.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v19.16b, v18.16b, #3
        bit     v4.16b, v19.16b, v22.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v19.16b, v18.16b, #1
        bit     v5.16b, v19.16b, v22.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v19.16b, v18.16b, #1
        bit     v6.16b, v19.16b, v22.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v19.16b, v18.16b, #3
        bit     v7.16b, v19.16b, v22.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        ldr     q24, [sp, #80]
        ldr     q26, [sp, #96]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q23, q18, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v19.16b, v23.16b, #4
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v19.16b, v23.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v19.16b, v23.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v19.16b, v18.16b, #4
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v19.16b, v18.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v18.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v19.16b, v18.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v19.16b, v23.16b, #3
        bit     v0.16b, v19.16b, v22.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v19.16b, v23.16b, #1
        bit     v1.16b, v19.16b, v22.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v19.16b, v23.16b, #1
        bit     v2.16b, v19.16b, v22.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v19.16b, v23.16b, #3
        bit     v3.16b, v19.16b, v22.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v19.16b, v18.16b, #3
        bit     v4.16b, v19.16b, v22.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v19.16b, v18.16b, #1
        bit     v5.16b, v19.16b, v22.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v19.16b, v18.16b, #1
        bit     v6.16b, v19.16b, v22.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v19.16b, v18.16b, #3
        bit     v7.16b, v19.16b, v22.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #480]
        prfm    pldl1strm, [x11, #544]
        prfm    pldl1strm, [x11, #608]
        ldp     q23, q18, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v19.16b, v23.16b, #4
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v19.16b, v23.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v19.16b, v23.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v19.16b, v18.16b, #4
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v19.16b, v18.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v18.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v19.16b, v18.16b, #2
        bit     v30.16b, v19.16b, v22.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v19.16b, v23.16b, #3
        bit     v0.16b, v19.16b, v22.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v19.16b, v23.16b, #1
        bit     v1.16b, v19.16b, v22.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v19.16b, v23.16b, #1
        bit     v2.16b, v19.16b, v22.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v19.16b, v23.16b, #3
        bit     v3.16b, v19.16b, v22.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v19.16b, v18.16b, #3
        bit     v4.16b, v19.16b, v22.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v19.16b, v18.16b, #1
        bit     v5.16b, v19.16b, v22.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v19.16b, v18.16b, #1
        bit     v6.16b, v19.16b, v22.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v19.16b, v18.16b, #3
        bit     v7.16b, v19.16b, v22.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        str     q21, [x22], #16
        sub     x13, x13, x2
        sub     x17, x17, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_q5k_4x4_x3
        .balign 32
matmul_q5k_4x4_x3:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        ldp     x13, x17, [x1, #24]
        ldr     x22, [x1, #40]
        add     x22, x22, x3, lsl #2
        ldp     x14, x19, [x1, #48]
        ldr     x23, [x1, #64]
        add     x23, x23, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        add     x5, x5, x2, lsr #3
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        movi    v19.16b, #0x10
        ldr     q29, [x9, #XN_SUM]
1:
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11], #32
        ldp     q2, q3, [x11], #32
        ldp     q30, q4, [x9, #XN_K3F]
        and     v24.16b, v0.16b, v30.16b
        and     v5.16b, v1.16b, v30.16b
        ushr    v26.16b, v0.16b, #2
        ushr    v6.16b, v1.16b, #2
        bit     v26.16b, v2.16b, v31.16b
        sri     v6.16b, v2.16b, #4
        stp     q5, q6, [sp, #80]
        fcvtl   v27.4s, v3.4h
        fcvtl2  v28.4s, v3.8h
        fmul    v0.4s, v27.4s, v4.4s
        fmul    v1.4s, v28.4s, v4.4s
        stp     q0, q1, [sp, #48]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q23, q14, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v15.16b, v23.16b, #4
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v15.16b, v23.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v15.16b, v23.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v15.16b, v14.16b, #4
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v15.16b, v14.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v14.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v15.16b, v14.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v15.16b, v23.16b, #3
        bit     v0.16b, v15.16b, v19.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v15.16b, v23.16b, #1
        bit     v1.16b, v15.16b, v19.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v15.16b, v23.16b, #1
        bit     v2.16b, v15.16b, v19.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v15.16b, v23.16b, #3
        bit     v3.16b, v15.16b, v19.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v15.16b, v14.16b, #3
        bit     v4.16b, v15.16b, v19.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v15.16b, v14.16b, #1
        bit     v5.16b, v15.16b, v19.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v15.16b, v14.16b, #1
        bit     v6.16b, v15.16b, v19.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v15.16b, v14.16b, #3
        bit     v7.16b, v15.16b, v19.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #416]
        prfm    pldl1strm, [x11, #480]
        prfm    pldl1strm, [x11, #544]
        ldp     q23, q14, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v15.16b, v23.16b, #4
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v15.16b, v23.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v15.16b, v23.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v15.16b, v14.16b, #4
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v15.16b, v14.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v14.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v15.16b, v14.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v15.16b, v23.16b, #3
        bit     v0.16b, v15.16b, v19.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v15.16b, v23.16b, #1
        bit     v1.16b, v15.16b, v19.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v15.16b, v23.16b, #1
        bit     v2.16b, v15.16b, v19.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v15.16b, v23.16b, #3
        bit     v3.16b, v15.16b, v19.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v15.16b, v14.16b, #3
        bit     v4.16b, v15.16b, v19.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v15.16b, v14.16b, #1
        bit     v5.16b, v15.16b, v19.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v15.16b, v14.16b, #1
        bit     v6.16b, v15.16b, v19.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v15.16b, v14.16b, #3
        bit     v7.16b, v15.16b, v19.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        ldr     q24, [sp, #80]
        ldr     q26, [sp, #96]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q23, q14, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v15.16b, v23.16b, #4
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v15.16b, v23.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v15.16b, v23.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v15.16b, v14.16b, #4
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v15.16b, v14.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v14.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v15.16b, v14.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v15.16b, v23.16b, #3
        bit     v0.16b, v15.16b, v19.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v15.16b, v23.16b, #1
        bit     v1.16b, v15.16b, v19.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v15.16b, v23.16b, #1
        bit     v2.16b, v15.16b, v19.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v15.16b, v23.16b, #3
        bit     v3.16b, v15.16b, v19.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v15.16b, v14.16b, #3
        bit     v4.16b, v15.16b, v19.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v15.16b, v14.16b, #1
        bit     v5.16b, v15.16b, v19.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v15.16b, v14.16b, #1
        bit     v6.16b, v15.16b, v19.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v15.16b, v14.16b, #3
        bit     v7.16b, v15.16b, v19.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #480]
        prfm    pldl1strm, [x11, #544]
        prfm    pldl1strm, [x11, #608]
        ldp     q23, q14, [x11, #-32]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        and     v30.16b, v0.16b, v31.16b
        shl     v15.16b, v23.16b, #4
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v15.16b, v23.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v23.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v15.16b, v23.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        and     v30.16b, v4.16b, v31.16b
        shl     v15.16b, v14.16b, #4
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v15.16b, v14.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v14.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v15.16b, v14.16b, #2
        bit     v30.16b, v15.16b, v19.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldr     q18, [x9, #XN_SUM]
        ushr    v0.16b, v0.16b, #4
        shl     v15.16b, v23.16b, #3
        bit     v0.16b, v15.16b, v19.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v15.16b, v23.16b, #1
        bit     v1.16b, v15.16b, v19.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v15.16b, v23.16b, #1
        bit     v2.16b, v15.16b, v19.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v15.16b, v23.16b, #3
        bit     v3.16b, v15.16b, v19.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        ushr    v4.16b, v4.16b, #4
        shl     v15.16b, v14.16b, #3
        bit     v4.16b, v15.16b, v19.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v15.16b, v14.16b, #1
        bit     v5.16b, v15.16b, v19.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v15.16b, v14.16b, #1
        bit     v6.16b, v15.16b, v19.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v15.16b, v14.16b, #3
        bit     v7.16b, v15.16b, v19.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        fmla    v8.4s, v10.4s, v27.4s
        fmla    v9.4s, v11.4s, v28.4s
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v29.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        str     q21, [x22], #16
        sub     x13, x13, x2
        sub     x17, x17, x2, lsr #2
        str     q22, [x23], #16
        sub     x14, x14, x2
        sub     x19, x19, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

        .global matmul_q5k_4x4_x4
        .balign 32
matmul_q5k_4x4_x4:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-144]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x12, x16, [x1, #0]
        ldr     x21, [x1, #16]
        add     x21, x21, x3, lsl #2
        ldp     x13, x17, [x1, #24]
        ldr     x22, [x1, #40]
        add     x22, x22, x3, lsl #2
        ldp     x14, x19, [x1, #48]
        ldr     x23, [x1, #64]
        add     x23, x23, x3, lsl #2
        ldp     x15, x20, [x1, #72]
        ldr     x24, [x1, #88]
        add     x24, x24, x3, lsl #2
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4
        add     x5, x5, x2, lsr #3
        madd    x11, x3, x5, x0
        sub     x8, x4, x3
        lsr     x8, x8, #2
        lsr     x10, x2, #8
        ADR_L   x9, xn_const
        prfm    pldl1strm, [x11, #0]
        prfm    pldl1strm, [x11, #64]
        prfm    pldl1strm, [x11, #128]
        prfm    pldl1strm, [x11, #192]
        prfm    pldl1strm, [x11, #256]
        prfm    pldl1strm, [x11, #320]
        prfm    pldl1strm, [x11, #384]
        prfm    pldl1strm, [x11, #448]
        movi    v31.16b, #0x0F
        ldr     q25, [x9, #XN_K23]
        movi    v28.16b, #0x10
1:
        movi    v20.4s, #0
        movi    v21.4s, #0
        movi    v22.4s, #0
        movi    v23.4s, #0
        mov     x7, x10
2:
        ldp     q0, q1, [x11], #32
        ldp     q2, q3, [x11], #32
        ldp     q30, q4, [x9, #XN_K3F]
        and     v24.16b, v0.16b, v30.16b
        and     v5.16b, v1.16b, v30.16b
        ushr    v26.16b, v0.16b, #2
        ushr    v6.16b, v1.16b, #2
        bit     v26.16b, v2.16b, v31.16b
        sri     v6.16b, v2.16b, #4
        stp     q5, q6, [sp, #80]
        fcvtl   v7.4s, v3.4h
        fcvtl2  v30.4s, v3.8h
        stp     q7, q30, [sp, #112]
        fmul    v0.4s, v7.4s, v4.4s
        fmul    v1.4s, v30.4s, v4.4s
        stp     q0, q1, [sp, #48]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ldr     q27, [x11, #-32]
        and     v30.16b, v0.16b, v31.16b
        shl     v29.16b, v27.16b, #4
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v27.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        ldr     q27, [x11, #-16]
        and     v30.16b, v4.16b, v31.16b
        shl     v29.16b, v27.16b, #4
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v27.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        ldp     q12, q13, [sp, #112]
        fmla    v8.4s, v10.4s, v12.4s
        fmla    v9.4s, v11.4s, v13.4s
        ldr     q14, [x9, #XN_SUM]
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldr     q11, [x20]
        fsub    v19.4s, v19.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ldr     q27, [x11, #-32]
        ushr    v0.16b, v0.16b, #4
        shl     v29.16b, v27.16b, #3
        bit     v0.16b, v29.16b, v28.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v29.16b, v27.16b, #1
        bit     v1.16b, v29.16b, v28.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v29.16b, v27.16b, #1
        bit     v2.16b, v29.16b, v28.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v29.16b, v27.16b, #3
        bit     v3.16b, v29.16b, v28.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ldr     q27, [x11, #-16]
        ushr    v4.16b, v4.16b, #4
        shl     v29.16b, v27.16b, #3
        bit     v4.16b, v29.16b, v28.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v29.16b, v27.16b, #1
        bit     v5.16b, v29.16b, v28.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v29.16b, v27.16b, #1
        bit     v6.16b, v29.16b, v28.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v29.16b, v27.16b, #3
        bit     v7.16b, v29.16b, v28.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        ldp     q12, q13, [sp, #112]
        fmla    v8.4s, v10.4s, v12.4s
        fmla    v9.4s, v11.4s, v13.4s
        ldr     q14, [x9, #XN_SUM]
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldr     q11, [x20], #16
        fsub    v19.4s, v19.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #416]
        prfm    pldl1strm, [x11, #480]
        prfm    pldl1strm, [x11, #544]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ldr     q27, [x11, #-32]
        and     v30.16b, v0.16b, v31.16b
        shl     v29.16b, v27.16b, #4
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v27.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        ldr     q27, [x11, #-16]
        and     v30.16b, v4.16b, v31.16b
        shl     v29.16b, v27.16b, #4
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v27.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        ldp     q12, q13, [sp, #112]
        fmla    v8.4s, v10.4s, v12.4s
        fmla    v9.4s, v11.4s, v13.4s
        ldr     q14, [x9, #XN_SUM]
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldr     q11, [x20]
        fsub    v19.4s, v19.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ldr     q27, [x11, #-32]
        ushr    v0.16b, v0.16b, #4
        shl     v29.16b, v27.16b, #3
        bit     v0.16b, v29.16b, v28.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v29.16b, v27.16b, #1
        bit     v1.16b, v29.16b, v28.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v29.16b, v27.16b, #1
        bit     v2.16b, v29.16b, v28.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v29.16b, v27.16b, #3
        bit     v3.16b, v29.16b, v28.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ldr     q27, [x11, #-16]
        ushr    v4.16b, v4.16b, #4
        shl     v29.16b, v27.16b, #3
        bit     v4.16b, v29.16b, v28.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v29.16b, v27.16b, #1
        bit     v5.16b, v29.16b, v28.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v29.16b, v27.16b, #1
        bit     v6.16b, v29.16b, v28.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v29.16b, v27.16b, #3
        bit     v7.16b, v29.16b, v28.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        ldp     q12, q13, [sp, #112]
        fmla    v8.4s, v10.4s, v12.4s
        fmla    v9.4s, v11.4s, v13.4s
        ldr     q14, [x9, #XN_SUM]
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldr     q11, [x20], #16
        fsub    v19.4s, v19.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        ldr     q24, [sp, #80]
        ldr     q26, [sp, #96]
        prfm    pldl1strm, [x11, #448]
        prfm    pldl1strm, [x11, #512]
        prfm    pldl1strm, [x11, #576]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ldr     q27, [x11, #-32]
        and     v30.16b, v0.16b, v31.16b
        shl     v29.16b, v27.16b, #4
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v27.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        ldr     q27, [x11, #-16]
        and     v30.16b, v4.16b, v31.16b
        shl     v29.16b, v27.16b, #4
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v27.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 0)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        ldp     q12, q13, [sp, #112]
        fmla    v8.4s, v10.4s, v12.4s
        fmla    v9.4s, v11.4s, v13.4s
        ldr     q14, [x9, #XN_SUM]
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldr     q11, [x20]
        fsub    v19.4s, v19.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ldr     q27, [x11, #-32]
        ushr    v0.16b, v0.16b, #4
        shl     v29.16b, v27.16b, #3
        bit     v0.16b, v29.16b, v28.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v29.16b, v27.16b, #1
        bit     v1.16b, v29.16b, v28.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v29.16b, v27.16b, #1
        bit     v2.16b, v29.16b, v28.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v29.16b, v27.16b, #3
        bit     v3.16b, v29.16b, v28.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ldr     q27, [x11, #-16]
        ushr    v4.16b, v4.16b, #4
        shl     v29.16b, v27.16b, #3
        bit     v4.16b, v29.16b, v28.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v29.16b, v27.16b, #1
        bit     v5.16b, v29.16b, v28.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v29.16b, v27.16b, #1
        bit     v6.16b, v29.16b, v28.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v29.16b, v27.16b, #3
        bit     v7.16b, v29.16b, v28.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 32)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        ldp     q12, q13, [sp, #112]
        fmla    v8.4s, v10.4s, v12.4s
        fmla    v9.4s, v11.4s, v13.4s
        ldr     q14, [x9, #XN_SUM]
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldr     q11, [x20], #16
        fsub    v19.4s, v19.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[3]
        ldp     q0, q1, [x11, #0]
        ldp     q2, q3, [x11, #32]
        ldp     q4, q5, [x11, #64]
        ldp     q6, q7, [x11, #96]
        add     x11, x11, #160
        prfm    pldl1strm, [x11, #480]
        prfm    pldl1strm, [x11, #544]
        prfm    pldl1strm, [x11, #608]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ldr     q27, [x11, #-32]
        and     v30.16b, v0.16b, v31.16b
        shl     v29.16b, v27.16b, #4
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[0]
        sdot    v17.4s, v30.16b, v10.4b[0]
        sdot    v18.4s, v30.16b, v12.4b[0]
        sdot    v19.4s, v30.16b, v14.4b[0]
        and     v30.16b, v1.16b, v31.16b
        shl     v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[1]
        sdot    v17.4s, v30.16b, v10.4b[1]
        sdot    v18.4s, v30.16b, v12.4b[1]
        sdot    v19.4s, v30.16b, v14.4b[1]
        and     v30.16b, v2.16b, v31.16b
        bit     v30.16b, v27.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[2]
        sdot    v17.4s, v30.16b, v10.4b[2]
        sdot    v18.4s, v30.16b, v12.4b[2]
        sdot    v19.4s, v30.16b, v14.4b[2]
        and     v30.16b, v3.16b, v31.16b
        ushr    v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v8.4b[3]
        sdot    v17.4s, v30.16b, v10.4b[3]
        sdot    v18.4s, v30.16b, v12.4b[3]
        sdot    v19.4s, v30.16b, v14.4b[3]
        ldr     q27, [x11, #-16]
        and     v30.16b, v4.16b, v31.16b
        shl     v29.16b, v27.16b, #4
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[0]
        sdot    v17.4s, v30.16b, v11.4b[0]
        sdot    v18.4s, v30.16b, v13.4b[0]
        sdot    v19.4s, v30.16b, v15.4b[0]
        and     v30.16b, v5.16b, v31.16b
        shl     v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[1]
        sdot    v17.4s, v30.16b, v11.4b[1]
        sdot    v18.4s, v30.16b, v13.4b[1]
        sdot    v19.4s, v30.16b, v15.4b[1]
        and     v30.16b, v6.16b, v31.16b
        bit     v30.16b, v27.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[2]
        sdot    v17.4s, v30.16b, v11.4b[2]
        sdot    v18.4s, v30.16b, v13.4b[2]
        sdot    v19.4s, v30.16b, v15.4b[2]
        and     v30.16b, v7.16b, v31.16b
        ushr    v29.16b, v27.16b, #2
        bit     v30.16b, v29.16b, v28.16b
        sdot    v16.4s, v30.16b, v9.4b[3]
        sdot    v17.4s, v30.16b, v11.4b[3]
        sdot    v18.4s, v30.16b, v13.4b[3]
        sdot    v19.4s, v30.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 64)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        ldp     q12, q13, [sp, #112]
        fmla    v8.4s, v10.4s, v12.4s
        fmla    v9.4s, v11.4s, v13.4s
        ldr     q14, [x9, #XN_SUM]
        ldr     q11, [x16]
        fsub    v16.4s, v16.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[1]
        ldr     q11, [x17]
        fsub    v17.4s, v17.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[1]
        ldr     q11, [x19]
        fsub    v18.4s, v18.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[1]
        ldr     q11, [x20]
        fsub    v19.4s, v19.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[0]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[1]
        ldp     q8, q9, [x12], #32
        ldp     q10, q11, [x13], #32
        ldp     q12, q13, [x14], #32
        ldp     q14, q15, [x15], #32
        ldp     q16, q17, [x9, #XN_SUM]
        ldp     q18, q19, [x9, #XN_SUM]
        ldr     q27, [x11, #-32]
        ushr    v0.16b, v0.16b, #4
        shl     v29.16b, v27.16b, #3
        bit     v0.16b, v29.16b, v28.16b
        sdot    v16.4s, v0.16b, v8.4b[0]
        sdot    v17.4s, v0.16b, v10.4b[0]
        sdot    v18.4s, v0.16b, v12.4b[0]
        sdot    v19.4s, v0.16b, v14.4b[0]
        ushr    v1.16b, v1.16b, #4
        shl     v29.16b, v27.16b, #1
        bit     v1.16b, v29.16b, v28.16b
        sdot    v16.4s, v1.16b, v8.4b[1]
        sdot    v17.4s, v1.16b, v10.4b[1]
        sdot    v18.4s, v1.16b, v12.4b[1]
        sdot    v19.4s, v1.16b, v14.4b[1]
        ushr    v2.16b, v2.16b, #4
        ushr    v29.16b, v27.16b, #1
        bit     v2.16b, v29.16b, v28.16b
        sdot    v16.4s, v2.16b, v8.4b[2]
        sdot    v17.4s, v2.16b, v10.4b[2]
        sdot    v18.4s, v2.16b, v12.4b[2]
        sdot    v19.4s, v2.16b, v14.4b[2]
        ushr    v3.16b, v3.16b, #4
        ushr    v29.16b, v27.16b, #3
        bit     v3.16b, v29.16b, v28.16b
        sdot    v16.4s, v3.16b, v8.4b[3]
        sdot    v17.4s, v3.16b, v10.4b[3]
        sdot    v18.4s, v3.16b, v12.4b[3]
        sdot    v19.4s, v3.16b, v14.4b[3]
        ldr     q27, [x11, #-16]
        ushr    v4.16b, v4.16b, #4
        shl     v29.16b, v27.16b, #3
        bit     v4.16b, v29.16b, v28.16b
        sdot    v16.4s, v4.16b, v9.4b[0]
        sdot    v17.4s, v4.16b, v11.4b[0]
        sdot    v18.4s, v4.16b, v13.4b[0]
        sdot    v19.4s, v4.16b, v15.4b[0]
        ushr    v5.16b, v5.16b, #4
        shl     v29.16b, v27.16b, #1
        bit     v5.16b, v29.16b, v28.16b
        sdot    v16.4s, v5.16b, v9.4b[1]
        sdot    v17.4s, v5.16b, v11.4b[1]
        sdot    v18.4s, v5.16b, v13.4b[1]
        sdot    v19.4s, v5.16b, v15.4b[1]
        ushr    v6.16b, v6.16b, #4
        ushr    v29.16b, v27.16b, #1
        bit     v6.16b, v29.16b, v28.16b
        sdot    v16.4s, v6.16b, v9.4b[2]
        sdot    v17.4s, v6.16b, v11.4b[2]
        sdot    v18.4s, v6.16b, v13.4b[2]
        sdot    v19.4s, v6.16b, v15.4b[2]
        ushr    v7.16b, v7.16b, #4
        ushr    v29.16b, v27.16b, #3
        bit     v7.16b, v29.16b, v28.16b
        sdot    v16.4s, v7.16b, v9.4b[3]
        sdot    v17.4s, v7.16b, v11.4b[3]
        sdot    v18.4s, v7.16b, v13.4b[3]
        sdot    v19.4s, v7.16b, v15.4b[3]
        ldp     q8, q9, [sp, #48]
        ldp     q10, q11, [x9, #(XN_IDX + 96)]
        tbl     v10.16b, {v24.16b, v25.16b}, v10.16b
        tbl     v11.16b, {v25.16b, v26.16b}, v11.16b
        ldp     q12, q13, [sp, #112]
        fmla    v8.4s, v10.4s, v12.4s
        fmla    v9.4s, v11.4s, v13.4s
        ldr     q14, [x9, #XN_SUM]
        ldr     q11, [x16], #16
        fsub    v16.4s, v16.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v20.4s, v16.4s, v10.4s
        fmls    v20.4s, v9.4s, v11.s[3]
        ldr     q11, [x17], #16
        fsub    v17.4s, v17.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v21.4s, v17.4s, v10.4s
        fmls    v21.4s, v9.4s, v11.s[3]
        ldr     q11, [x19], #16
        fsub    v18.4s, v18.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v22.4s, v18.4s, v10.4s
        fmls    v22.4s, v9.4s, v11.s[3]
        ldr     q11, [x20], #16
        fsub    v19.4s, v19.4s, v14.4s
        fmul    v10.4s, v8.4s, v11.s[2]
        fmla    v23.4s, v19.4s, v10.4s
        fmls    v23.4s, v9.4s, v11.s[3]
        subs    x7, x7, #1
        b.ne    2b
        str     q20, [x21], #16
        sub     x12, x12, x2
        sub     x16, x16, x2, lsr #2
        str     q21, [x22], #16
        sub     x13, x13, x2
        sub     x17, x17, x2, lsr #2
        str     q22, [x23], #16
        sub     x14, x14, x2
        sub     x19, x19, x2, lsr #2
        str     q23, [x24], #16
        sub     x15, x15, x2
        sub     x20, x20, x2, lsr #2
        subs    x8, x8, #1
        b.ne    1b
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #144
9:      ret

