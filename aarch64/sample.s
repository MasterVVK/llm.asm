// ============================================================================
// sample.s - the next token drawn from the model's distribution (--temp)
//
// pick_token stands where the largest logit of the trunk was taken:
//
//   1. the logits of the tokens that the answer holds already are lowered, by
//      --presence-penalty once and by --frequency-penalty each time; without a
//      temperature the largest is taken then (argmax_f32)
//   2. the --top-k largest logits (SMP_KMAX at most; of equal ones the lower
//      tokens), by one pass over the vocabulary
//   3. p = softmax(logits / temperature) over these; of them, from the largest
//      down, the fewest whose sum is --top-p, none below --min-p times the
//      largest
//   4. one of those by their p and a number in [0, 1) made of --seed and the
//      token's position in the text, nothing else
//
// With --keep-script (script.s) the logits of some tokens count less at some
// positions: in step 2, and where the largest is taken.
//
// With the codes of --head-pq (heads.s) the logits do not have to be all there:
// pick_list does the same from the tokens that may be among those of step 2,
// the ones at most smp_span below the largest. A penalty of 0 or more only
// lowers logits: what is not in the list stays below it (hq_drawn looks how far
// down the list must reach then). One below 0 takes the whole head.
//
// So a draft (--mtp-spec, --lookup) is checked as in greedy decode, against
// the token drawn for its position: the text is the one that decode without
// drafts draws from the same seed (with the codes of --head-pq all but surely:
// heads.s), and its distribution is the model's whatever the drafts were.
//
// The settings (smp_cfg, constants.s: SMP_*) are those of the command line, or
// with --serve the request's.
// ============================================================================
        .include "constants.s"

        .equ    SEEN_MAX, 1 << 20               // tokens in the bitmap smp_seen (no
                                                // penalty for one beyond them)

        .text
        .global pick_token, pick_list, smp_set, smp_on, smp_whole, smp_span
        .global smp_cfg, smp_from, smp_more, smp_val

// CONST64 r, v: the 64-bit constant v
        .macro  CONST64 r, v
        movz    \r, #((\v) & 0xffff)
        movk    \r, #(((\v) >> 16) & 0xffff), lsl #16
        movk    \r, #(((\v) >> 32) & 0xffff), lsl #32
        movk    \r, #(((\v) >> 48) & 0xffff), lsl #48
        .endm

// SMP_K k, t, u: top-k as given (\k) into the tokens that it leaves: 0, or
// more than SMP_KMAX, stands for that many
        .macro  SMP_K k, t, u
        mov     \t, #SMP_KMAX
        sub     \u, \k, #1
        cmp     \u, \t
        csel    \k, \k, \t, lo
        .endm

// void smp_set(const void *cfg x0): the settings of the tokens from now on
// (SMP_SZ bytes). A temperature that is not above 0 is greedy decode; a top-p
// that is not below 1 takes all, a penalty that is no number is none. smp_on:
// whether anything but the largest logit is asked for (--keep-script apart).
// smp_whole: whether that takes the logits of the whole vocabulary: a penalty
// below 0, or no codes of heads.s (hence after hq_open and scr_open). smp_span:
// with a temperature T, how far below the largest logit a token may be and still
// count: T ln(100 k), k the tokens that top-k leaves, up to a power of two. All
// k together would have less than a hundredth of the largest one's probability
// below that. smp_more: how much further down pick_list's list reaches at first
// for the penalties: what they take off a token that the answer has once, and a
// sixteenth of it, as the differences are rounded. Leaf.
smp_set:
        ADR_L   x9, smp_cfg
        ldp     q0, q1, [x0]
        stp     q0, q1, [x9]
        ldr     s0, [x9, #SMP_TOPP]
        fmov    s1, #1.0
        fcmp    s0, s1
        fcsel   s0, s0, s1, mi
        str     s0, [x9, #SMP_TOPP]
        movi    v1.4s, #0
        ldp     s2, s3, [x9, #SMP_PRES]
        fcmp    s2, s2
        fcsel   s2, s2, s1, eq
        fcmp    s3, s3
        fcsel   s3, s3, s1, eq
        stp     s2, s3, [x9, #SMP_PRES]
        ldr     s0, [x9, #SMP_TEMP]
        fcmp    s0, #0.0
        cset    x10, gt                         // 1: drawn
        fcmp    s2, #0.0
        fccmp   s3, s1, #0, eq
        mov     x11, #2                         // 2: with a penalty
        csel    x10, x10, x11, eq
        ADR_L   x11, smp_on
        str     x10, [x11]
        ADR_L   x12, hq_map
        ldr     x12, [x12]
        cmp     x12, #0
        cset    x12, eq
        ADR_L   x11, scr_b
        ldr     w11, [x11]
        orr     x11, x11, x10                   // 0: greedy and nothing more
        cmp     x11, #0
        csel    x12, x12, xzr, ne
        fcmp    s2, #0.0
        fccmp   s3, s1, #8, ge
        csinc   x12, x12, xzr, ge
        ADR_L   x11, smp_whole
        str     x12, [x11]
        fadd    s2, s2, s3
        fmov    s3, #1.0625
        fmul    s2, s2, s3
        ADR_L   x11, smp_more
        str     s2, [x11]
        ldr     w10, [x9, #SMP_TOPK]
        SMP_K   w10, w11, w12
        sub     w10, w10, #1
        clz     w10, w10
        mov     w11, #32
        sub     w10, w11, w10                   // k <= 2^w10
        ucvtf   s2, w10
        movz    w10, #0x7218                    // ln 2
        movk    w10, #0x3f31, lsl #16
        fmov    s3, w10
        movz    w10, #0x5d8e                    // ln 100
        movk    w10, #0x4093, lsl #16
        fmov    s4, w10
        fmadd   s2, s2, s3, s4
        fmul    s2, s2, s0
        fmaxnm  s2, s2, s1                      // (0 in greedy decode)
        ADR_L   x11, smp_span
        str     s2, [x11]
        ret

// uint64 pick_token(float *logits x0, uint64 pos x1) -> x0: the token at
// position pos of the text, whose logits these are (changed by the penalties)
pick_token:
        ADR_L   x9, smp_on
        ldr     x9, [x9]
        ADR_L   x10, g_ctx
        ldr     x2, [x10, #CTX_VOCAB_SIZE]
        cbnz    x9, 1f
        ADR_L   x9, scr_b
        ldr     w9, [x9]
        cbnz    w9, 1f
        mov     x1, x2
        b       argmax_f32
1:      stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0                         // the logits
        mov     x20, x1                         // the position
        mov     x21, x2                         // the vocabulary
        ADR_L   x22, smp_cfg
        bl      smp_penal
        mov     x0, x20
        bl      scr_on
        ldr     s0, [x22, #SMP_TEMP]
        fcmp    s0, #0.0
        b.gt    11f
10:     mov     x0, x19
        mov     x1, x21
        bl      argmax_f32
        mov     x20, x0
        bl      scr_pen
        cbz     x0, 12f
        mov     x23, #1                         // counts less: the largest with
        bl      smp_top                         // that
        cbz     x0, 12f
        ADR_L   x9, smp_id
        ldr     w20, [x9]
12:     mov     x0, x20
        b       9f
11:     ldr     w23, [x22, #SMP_TOPK]
        SMP_K   w23, w9, w10
        cmp     x23, x21
        csel    x23, x23, x21, lo
        bl      smp_top
        cbz     x0, 10b                         // no logit above -inf
.Lpk_draw:                                      // x0 tokens in smp_val, smp_id
        ADR_L   x3, smp_val                     // p, 1 for the largest logit
        ADR_L   x4, smp_p
        ldr     s6, [x3]
        dup     v6.4s, v6.s[0]
        ldr     s7, [x22, #SMP_TEMP]
        dup     v7.4s, v7.s[0]
        EXP_CONSTS
        mov     x10, #0
        add     x11, x0, #3
        lsr     x11, x11, #2
3:      ldr     q0, [x3, x10, lsl #4]           // (-inf after the last)
        fsub    v0.4s, v0.4s, v6.4s
        fdiv    v0.4s, v0.4s, v7.4s
        EXP1    v0, v1, v2, v3, v4, v5
        str     q0, [x4, x10, lsl #4]
        add     x10, x10, #1
        cmp     x10, x11
        b.lo    3b
        movi    d16, #0                         // their sum
        mov     x10, #0
4:      ldr     s0, [x4, x10, lsl #2]
        fcvt    d0, s0
        fadd    d16, d16, d0
        add     x10, x10, #1
        cmp     x10, x0
        b.lo    4b
        ldp     s1, s2, [x22, #SMP_TOPP]        // (and SMP_MINP)
        fcvt    d1, s1
        fmul    d1, d1, d16
        movi    d17, #0                         // the sum of those that stay:
        mov     x10, #0                         // the first x10
5:      ldr     s0, [x4, x10, lsl #2]
        cbz     x10, 6f
        fcmp    s0, s2
        b.mi    7f
6:      fcvt    d0, s0
        fadd    d17, d17, d0
        add     x10, x10, #1
        cmp     x10, x0
        b.hs    7f
        fcmp    d17, d1
        b.mi    5b
7:      ldr     x9, [x22, #SMP_SEED]            // u: SplitMix64's number at the
        CONST64 x11, 0x9E3779B97F4A7C15         // position in the seed's
        add     x12, x20, #1                    // sequence, 53 bits of it
        madd    x9, x12, x11, x9
        eor     x9, x9, x9, lsr #30
        CONST64 x11, 0xBF58476D1CE4E5B9
        mul     x9, x9, x11
        eor     x9, x9, x9, lsr #27
        CONST64 x11, 0x94D049BB133111EB
        mul     x9, x9, x11
        eor     x9, x9, x9, lsr #31
        lsr     x9, x9, #11
        ucvtf   d0, x9, #53
        fmul    d0, d0, d17
        movi    d1, #0
        mov     x11, #0
8:      ldr     s2, [x4, x11, lsl #2]
        fcvt    d2, s2
        fadd    d1, d1, d2
        fcmp    d1, d0
        b.gt    85f
        add     x11, x11, #1
        cmp     x11, x10
        b.lo    8b
        mov     x11, #0                         // (sums that are no numbers)
85:     ADR_L   x9, smp_id
        ldr     w0, [x9, x11, lsl #2]
9:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 pick_list(const void *list x0, uint64 n x1, uint64 pos x2) -> x0: the
// token at position pos, as pick_token takes it after scr_on, from a list
// instead of all logits: n entries of 32 bytes in any order, the logits of four
// tokens (f32) and the first token / 4 (u32). An entry may be there more than
// once. -1: no logit above -inf. smp_val: the largest as it counts here
pick_list:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x20, x2
        ADR_L   x22, smp_cfg
        ldr     w23, [x22, #SMP_TOPK]
        SMP_K   w23, w9, w10
        ldr     s0, [x22, #SMP_TEMP]
        fcmp    s0, #0.0
        csinc   w23, w23, wzr, gt               // (greedy: one)
        mov     x6, x0
        add     x7, x0, x1, lsl #5
        mov     x9, #1
        bl      smp_count
        bl      smp_empty
1:      cmp     x6, x7
        b.hs    3f
        ldr     q0, [x6], #32
        fcmge   v4.4s, v0.4s, v16.4s
        shrn    v4.4h, v4.4s, #16               // 16 bits a token
        fmov    x8, d4
        cbz     x8, 1b
        ldur    w5, [x6, #-16]
        lsl     w5, w5, #2
        sub     x21, x6, #32
2:      rbit    x9, x8
        clz     x9, x9
        mov     x10, #0xffff
        lsl     x10, x10, x9
        bic     x8, x8, x10
        lsr     x9, x9, #4
        ldr     s1, [x21, x9, lsl #2]
        add     w9, w5, w9
        bl      smp_put
        cbnz    x8, 2b
        b       1b
3:      mov     x9, #0
        bl      smp_count
        cbz     x0, 4f
        ldr     s0, [x22, #SMP_TEMP]
        fcmp    s0, #0.0
        b.gt    .Lpk_draw
        ldr     w0, [x4]
        b       9b
4:      mov     x0, #-1
        b       9b

// The penalties (pick_token: x19 the logits, x20 the position, x21 the
// vocabulary, x22 the settings): the answer's tokens before the position are
// smp_text[smp_from ..]. Leaf.
smp_penal:
        ldp     s2, s3, [x22, #SMP_PRES]
        fcmp    s2, #0.0
        fccmp   s3, s3, #0, eq                  // (never unequal to itself)
        b.ne    1f
        fcmp    s3, #0.0
        b.eq    9f
1:      ADR_L   x9, smp_from
        ldp     x10, x11, [x9]                  // the first one's position, the
        ADR_L   x13, smp_seen                   // tokens by position
        mov     x12, x10
2:      cmp     x12, x20
        b.hs    4f
        ldr     w14, [x11, x12, lsl #2]
        add     x12, x12, #1
        cmp     x14, x21
        b.hs    2b
        ldr     s0, [x19, x14, lsl #2]
        fsub    s0, s0, s3
        cmp     x14, #SEEN_MAX
        b.hs    3f
        lsr     x15, x14, #6
        ldr     x16, [x13, x15, lsl #3]
        lsr     x17, x16, x14                   // (by the low 6 bits)
        tbnz    x17, #0, 3f
        mov     x17, #1
        lsl     x17, x17, x14
        orr     x16, x16, x17
        str     x16, [x13, x15, lsl #3]
        fsub    s0, s0, s2                      // the first time
3:      str     s0, [x19, x14, lsl #2]
        b       2b
4:      cmp     x10, x20                        // the bitmap empty again
        b.hs    9f
        ldr     w14, [x11, x10, lsl #2]
        add     x10, x10, #1
        cmp     x14, #SEEN_MAX
        b.hs    4b
        lsr     x15, x14, #6
        str     xzr, [x13, x15, lsl #3]
        b       4b
9:      ret

// smp_count: pick_list's penalties (x20 the position, x22 the settings): x9 = 1:
// how often the answer has each token before the position into smp_cnt, for
// smp_put (smp_pen); 0: that empty again. Without a penalty nothing. Leaf,
// x9-x14, s2, s3.
smp_count:
        ldp     s2, s3, [x22, #SMP_PRES]
        fadd    s2, s2, s3
        fcmp    s2, #0.0
        b.eq    9f
        ADR_L   x10, smp_pen
        str     x9, [x10]
        ADR_L   x10, smp_from
        ldp     x10, x11, [x10]
        ADR_L   x12, smp_cnt
1:      cmp     x10, x20
        b.hs    9f
        ldr     w13, [x11, x10, lsl #2]
        add     x10, x10, #1
        cmp     x13, #SEEN_MAX
        b.hs    1b
        ldrh    w14, [x12, x13, lsl #1]
        add     w14, w14, #1
        mul     w14, w14, w9
        strh    w14, [x12, x13, lsl #1]
        b       1b
9:      ret

// uint64 smp_top(void) -> x0: how many (x23 at most) of the x21 logits at x19
// are in smp_val, from the largest down, their tokens in smp_id; -inf after
// them. x23: 1 .. SMP_KMAX
smp_top:
        stp     x29, x30, [sp, #-16]!
        bl      smp_empty
        mov     x5, #0                          // the token
        and     x6, x21, #~15
        mov     x7, x19
2:      cmp     x5, x6
        b.hs    5f
        ldp     q0, q1, [x7]
        ldp     q2, q3, [x7, #32]
        fcmgt   v4.4s, v0.4s, v16.4s
        fcmgt   v5.4s, v1.4s, v16.4s
        fcmgt   v6.4s, v2.4s, v16.4s
        fcmgt   v7.4s, v3.4s, v16.4s
        uzp1    v4.8h, v4.8h, v5.8h
        uzp1    v6.8h, v6.8h, v7.8h
        uzp1    v4.16b, v4.16b, v6.16b
        shrn    v4.8b, v4.8h, #4                // 4 bits a token
        fmov    x8, d4
        cbnz    x8, 4f
3:      add     x7, x7, #64
        add     x5, x5, #16
        b       2b
4:      rbit    x9, x8
        clz     x9, x9
        mov     x10, #15
        lsl     x10, x10, x9
        bic     x8, x8, x10
        lsr     x9, x9, #2
        ldr     s1, [x7, x9, lsl #2]
        add     x9, x9, x5
        bl      smp_put
        cbnz    x8, 4b
        b       3b
5:      cmp     x5, x21                         // the last ones, fewer than 16
        b.hs    6f
        ldr     s1, [x19, x5, lsl #2]
        mov     x9, x5
        bl      smp_put
        add     x5, x5, #1
        b       5b
6:      ldp     x29, x30, [sp], #16
        ret

// smp_empty: no tokens yet: x0 = 0, x3 smp_val, all -inf, x4 smp_id, v16 the
// x23-th largest logit. Leaf, x9, x10.
smp_empty:
        ADR_L   x3, smp_val
        ADR_L   x4, smp_id
        movz    w9, #0xff80, lsl #16
        dup     v16.4s, w9
        mov     x9, x3
        mov     x10, #(SMP_KMAX / 4)
1:      str     q16, [x9], #16
        subs    x10, x10, #1
        b.ne    1b
        mov     x0, #0
        ret

// smp_put: smp_ins of a logit as it counts at this position: with smp_count's
// counts less the penalties, one after another as smp_penal takes them off, and
// scr_b less where scr_pen says so. x10-x14, s1-s3.
smp_put:
        ADR_L   x10, smp_pen
        ldr     x10, [x10]
        cbz     x10, 2f
        cmp     x9, #SEEN_MAX
        b.hs    2f
        ADR_L   x10, smp_cnt
        ldrh    w11, [x10, x9, lsl #1]
        cbz     w11, 2f
        ldp     s2, s3, [x22, #SMP_PRES]
        fsub    s1, s1, s3
        fsub    s1, s1, s2
1:      subs    w11, w11, #1
        b.eq    2f
        fsub    s1, s1, s3
        b       1b
2:      ADR_L   x10, scr_act
        ldr     x10, [x10]
        cbz     x10, smp_ins
        stp     x29, x30, [sp, #-32]!
        stp     x0, x9, [sp, #16]
        mov     w0, w9
        bl      scr_pen
        mov     x10, x0
        ldp     x0, x9, [sp, #16]
        ldp     x29, x30, [sp], #32
        cbz     x10, smp_ins
        ADR_L   x10, scr_b
        ldr     s2, [x10]
        fsub    s1, s1, s2

// smp_ins: token w9 with the logit s1 into its place among the x0 so far (the
// larger logit first, of equal ones the lower token), unless it is there
// already, x23 others come before it, or it is -inf or no number. Leaf,
// x10-x13, s2.
smp_ins:
        fcmp    s1, s16
        b.gt    1f
        b.ne    7f
        cmp     x0, x23                         // equal to the last of a full list
        b.lo    7f
1:      mov     x10, x0                         // its place
2:      cbz     x10, 4f
        sub     x11, x10, #1
        ldr     s2, [x3, x11, lsl #2]
        fcmp    s2, s1
        b.gt    4f
        b.ne    3f
        ldr     w12, [x4, x11, lsl #2]
        cmp     w12, w9
        b.eq    7f
        b.lo    4f
3:      mov     x10, x11
        b       2b
4:      cmp     x10, x23
        b.hs    7f
        cmp     x0, x23
        cinc    x0, x0, lo
        sub     x11, x0, #1                     // those after it one down
5:      cmp     x11, x10
        b.ls    6f
        sub     x13, x11, #1
        ldr     w12, [x3, x13, lsl #2]
        str     w12, [x3, x11, lsl #2]
        ldr     w12, [x4, x13, lsl #2]
        str     w12, [x4, x11, lsl #2]
        mov     x11, x13
        b       5b
6:      str     s1, [x3, x10, lsl #2]
        str     w9, [x4, x10, lsl #2]
        sub     x10, x23, #1
        ldr     s16, [x3, x10, lsl #2]
        dup     v16.4s, v16.s[0]
7:      ret

        .bss
        .balign 16
smp_cfg:  .skip SMP_SZ                  // the settings
smp_from: .skip 8                       // the position of the answer's first token
smp_text: .skip 8                       // the text's tokens by position, u32
smp_on:   .skip 8                       // 0: the largest logit is the token
smp_whole: .skip 8                      // not 0: every token's logit is needed
smp_span: .skip 4                       // the logits that count: largest - this
smp_more: .skip 4                       // the list's further reach for penalties
smp_pen:  .skip 8                       // 1: smp_put takes them off by smp_cnt
        .balign 16
smp_val:  .skip 4 * SMP_KMAX            // smp_top: the logits, their tokens
smp_id:   .skip 4 * SMP_KMAX
smp_p:    .skip 4 * SMP_KMAX            // pick_token: exp((logit - largest) / T)
smp_seen: .skip SEEN_MAX / 8            // smp_penal: a bit per token of the answer
smp_cnt:  .skip SEEN_MAX * 2            // smp_count: how often it has each, u16
