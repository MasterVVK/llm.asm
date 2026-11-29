// ============================================================================
// lfm2.s — LiquidAI/LFM2-700M support of the AArch64 port: the ALF2 layout
// check and the short convolution step (ports of shared/lfm2_layout.asm and
// shared/lfm2_shortconv.asm, same checks and the same formula).
// ============================================================================
        .include "constants.s"

        .text
        .global lfm2_validate, lfm2_shortconv_step, lfm2_shortconv_strided

// int lfm2_validate(const void *base x0, uint64 size x1) -> w0 = 0 or -1
// Validates the fixed LFM2-700M ALF2 v1 layout before any pointer is resolved:
// header fields, tokenizer tables, and every descriptor field at the exact
// start of its tensor, so Q/K/V and gate/up are contiguous for the fused
// matrix multiplies and every tensor lies inside the file.
lfm2_validate:
        mov     x2, #(1 << 30)
        cmp     x1, x2
        b.hi    .Lbad
        cmp     x1, #(128 + 64)
        b.lo    .Lbad
        ldr     x2, [x0, #HDR_FILE_SIZE]
        cmp     x2, x1
        b.ne    .Lbad
        .macro  EXACT off, val
        ldr     w2, [x0, #\off]
        ldr     w3, =\val
        cmp     w2, w3
        b.ne    .Lbad
        .endm
        EXACT   HDR_MAGIC, ALF2_MAGIC
        EXACT   HDR_VERSION, 1
        EXACT   HDR_DIM, 1536
        EXACT   HDR_HIDDEN_DIM, 6912
        EXACT   HDR_N_LAYERS, 16
        EXACT   HDR_N_HEADS, 24
        EXACT   HDR_N_KV_HEADS, 8
        EXACT   HDR_HEAD_DIM, 64
        EXACT   HDR_VOCAB_SIZE, 65536
        EXACT   HDR_FLAGS, 7
        EXACT   HDR_HT_MASK, 524287
        EXACT   HDR_EOS_1, 7
        EXACT   HDR_EOS_2, 2
        EXACT   HDR_RMS_EPS, 0x3727C5AC         // 1e-5f
        EXACT   HDR_ROPE_THETA, 0x49742400      // 1e6f
        ldr     w2, [x0, #HDR_MAX_SEQ_LEN]      // 1 .. 4096
        sub     w2, w2, #1
        cmp     w2, #4095
        b.hi    .Lbad
        ldr     x2, [x0, #HDR_LAYER_STRIDE]
        cmp     x2, #128
        b.ne    .Lbad
        ldr     x2, [x0, #HDR_OFF_TOKENIZER]
        cmp     x2, #128
        b.ne    .Lbad
        add     x10, x0, #128                   // tokenizer section
        ldr     x2, [x10, #TOKH_OFF_B2T]
        cmp     x2, #64
        b.ne    .Lbad
        ldr     x2, [x10, #TOKH_OFF_OFFSETS]
        cmp     x2, #1088
        b.ne    .Lbad
        ldr     x2, [x10, #TOKH_OFF_BYTES]
        ldr     x3, =263296
        cmp     x2, x3
        b.ne    .Lbad
        ldr     x2, [x10, #TOKH_OFF_HT]         // relative hash table offset
        cmp     x2, x3
        b.lo    .Lbad
        cmp     x2, x1
        b.hs    .Lbad
        tst     x2, #63
        b.ne    .Lbad
        ldr     x3, =(128 + 524288 * 16)
        add     x2, x2, x3
        ldr     x3, [x0, #HDR_OFF_EMBED]
        cmp     x2, x3
        b.ne    .Lbad
        ldr     x3, =(65536 * (1536 + 96))
        add     x2, x2, x3
        ldr     x3, [x0, #HDR_OFF_LAYERS]
        cmp     x2, x3
        b.ne    .Lbad
        add     x8, x0, x2                      // descriptor table
        add     x2, x2, #(16 * 128)
        cmp     x2, x1
        b.hi    .Lbad
        .macro  FIELD k, bytes                  // descriptor field k starts here
        ldr     x7, [x8, #(8 * \k)]
        cmp     x7, x2
        b.ne    .Lbad
        ldr     x3, =\bytes
        add     x2, x2, x3
        .endm
        .macro  ABSENT k
        ldr     x7, [x8, #(8 * \k)]
        cbnz    x7, .Lbad
        .endm
        mov     x4, #0                          // layer
        mov     w5, #((1 << 2) | (1 << 5) | (1 << 8) | (1 << 10) | (1 << 12) | (1 << 14))
1:      lsr     w6, w5, w4
        and     x6, x6, #1                      // 1 = attention layer
        ldr     x7, [x8]
        cmp     x7, x6
        b.ne    .Lbad
        FIELD   1, 1536 * 4
        FIELD   2, 1536 * 4
        cbz     x6, 2f
        FIELD   3, 64 * 4
        FIELD   4, 64 * 4
        FIELD   5, 1536 * 1632
        FIELD   6, 512 * 1632
        FIELD   7, 512 * 1632
        FIELD   8, 1536 * 1632
        ABSENT  9
        b       3f
2:      ABSENT  3
        ABSENT  4
        FIELD   5, 3 * 1536 * 1632
        ABSENT  6
        ABSENT  7
        FIELD   8, 1536 * 1632
        FIELD   9, 3 * 1536 * 4
3:      FIELD   10, 6912 * 1632
        FIELD   11, 6912 * 1632
        FIELD   12, 1536 * (6912 + 432)
        ABSENT  13
        ABSENT  14
        ABSENT  15
        add     x8, x8, #128
        add     x4, x4, #1
        cmp     x4, #16
        b.lo    1b
        ldr     x3, [x0, #HDR_OFF_FINAL_NORM]
        cmp     x2, x3
        b.ne    .Lbad
        ldr     x3, =(1536 * 4)
        add     x2, x2, x3
        cmp     x2, x1                          // the file ends after the final norm
        b.ne    .Lbad
        // token byte slices: offsets do not decrease and stay in the bytes area
        ldr     x9, [x10, #TOKH_OFF_HT]
        ldr     x3, =263296
        sub     x9, x9, x3
        add     x11, x10, #1088
        mov     x4, #0
        mov     x5, #0
        ldr     x6, =65537
4:      ldr     w7, [x11, x4, lsl #2]
        cmp     x7, x5
        b.lo    .Lbad
        cmp     x7, x9
        b.hi    .Lbad
        mov     x5, x7
        add     x4, x4, #1
        cmp     x4, x6
        b.lo    4b
        // byte -> token map inside the vocabulary
        add     x11, x10, #64
        mov     x4, #0
        mov     x6, #65536
5:      ldr     w7, [x11, x4, lsl #2]
        cmp     x7, x6
        b.hs    .Lbad
        add     x4, x4, #1
        cmp     x4, #256
        b.lo    5b
        // merge table: merged IDs inside the vocabulary and a vacant slot
        ldr     x11, [x10, #TOKH_OFF_HT]
        add     x11, x11, x10
        mov     x4, #524288
        mov     x5, #0
6:      ldr     w7, [x11, #HT_RANK]
        cmn     w7, #1
        b.ne    7f
        mov     x5, #1
        b       8f
7:      ldr     w7, [x11, #HT_MERGED]
        cmp     x7, x6
        b.hs    .Lbad
8:      add     x11, x11, #16
        subs    x4, x4, #1
        b.ne    6b
        cbz     x5, .Lbad
        mov     w0, #0
        ret
.Lbad:  mov     w0, #-1
        ret
        .ltorg

// void lfm2_shortconv_step(float *out x0, const float *bcx x1, const float *taps x2,
//                          float *hist x3, uint64 n x4)
// Bias-free depthwise causal convolution of one token, L = 3. bcx holds the
// planes B, C, x of n floats; taps is the transposed kernel [oldest..newest]
// [channel]; hist holds the two previous B*x planes (prev2, prev1), zero at
// position 0. out[c] = C[c] * ((w0*prev2 + w1*prev1) + w2*(B[c]*x[c])), the
// operation order of the x86-64 code, without fused multiply-add.
// lfm2_shortconv_strided takes the plane stride in bytes of bcx, taps and
// hist as a sixth argument x5, so the batched prefill runs the same code on
// a part of the channels (out stays contiguous). Lanes are independent, so a
// channel gets the same result in a call over all channels or over a part.
lfm2_shortconv_step:
        lsl     x5, x4, #2
lfm2_shortconv_strided:
        add     x6, x1, x5                      // C
        add     x7, x6, x5                      // x
        add     x8, x2, x5                      // w1
        add     x9, x8, x5                      // w2
        add     x10, x3, x5                     // prev1
        mov     x11, #0
1:      cmp     x4, #4
        b.lo    2f
        ldr     q0, [x1, x11]
        ldr     q1, [x7, x11]
        fmul    v0.4s, v0.4s, v1.4s             // B * x
        ldr     q1, [x3, x11]
        ldr     q2, [x2, x11]
        fmul    v1.4s, v1.4s, v2.4s             // w0 * prev2
        ldr     q2, [x10, x11]
        ldr     q3, [x8, x11]
        fmul    v3.4s, v2.4s, v3.4s             // w1 * prev1
        fadd    v1.4s, v1.4s, v3.4s
        ldr     q3, [x9, x11]
        fmul    v3.4s, v0.4s, v3.4s             // w2 * B * x
        fadd    v1.4s, v1.4s, v3.4s
        ldr     q3, [x6, x11]
        fmul    v1.4s, v1.4s, v3.4s             // * C
        str     q1, [x0, x11]
        str     q0, [x10, x11]                  // prev1 = B * x
        str     q2, [x3, x11]                   // prev2 = old prev1
        add     x11, x11, #16
        sub     x4, x4, #4
        b       1b
2:      cbz     x4, 3f
        ldr     s0, [x1, x11]
        ldr     s1, [x7, x11]
        fmul    s0, s0, s1
        ldr     s1, [x3, x11]
        ldr     s2, [x2, x11]
        fmul    s1, s1, s2
        ldr     s2, [x10, x11]
        ldr     s3, [x8, x11]
        fmul    s3, s2, s3
        fadd    s1, s1, s3
        ldr     s3, [x9, x11]
        fmul    s3, s0, s3
        fadd    s1, s1, s3
        ldr     s3, [x6, x11]
        fmul    s1, s1, s3
        str     s1, [x0, x11]
        str     s0, [x10, x11]
        str     s2, [x3, x11]
        add     x11, x11, #4
        sub     x4, x4, #1
        b       2b
3:      ret
