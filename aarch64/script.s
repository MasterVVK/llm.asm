// ============================================================================
// script.s - words of another script in an answer in Cyrillic (--keep-script)
//
// Now and then a model goes on with an English or a Chinese word in the middle
// of a Russian sentence, where the Russian one is nearly as likely. With
// --keep-script b the logits of such tokens count b less: one of them is still
// the next token where the text calls for it, that is where no other token is
// within b of it. All other logits stay as they are.
//
// Which tokens (scr_fl, made from their bytes): those with a letter of another
// script than Cyrillic, Latin and Greek, and those with a Latin or Greek word
// of two letters or more, not all in capitals (most letters beyond ASCII pass
// for small ones), and no digit. So SMS, DN50, CM3588 and x never count less.
// Nor does a word that the text before holds, whatever its capitals and
// however its tokens are cut there (scr_seen: also the beginning of one, from
// three letters on, as a longer word may take several tokens).
//
// Where (scr_on): in an answer, not in its <think> part, three of whose last
// four tokens with letters are Cyrillic, not in code (`, ```) or a formula ($,
// $$), and not within a word or a term in other letters, that is not after such
// a letter. A term right after an opening bracket or quotation mark is there on
// purpose; a Latin word right after any other mark or a digit, without a space,
// is a part of an address, a name or a unit (report.xlsx, 8080/tcp, nginx:alpine,
// **typing.com**): these do not count less either, whether the mark is the token
// before or the first character of their own. A text that goes on (no new turn)
// goes on with its state.
//
// pick_token and pick_list (sample.s) look at the logits with this, greedy or
// drawn; hq_trunk (heads.s) finds the rows for it. As without the option, the
// drafts change nothing in the text: the token for a position rests on the
// tokens before it.
// ============================================================================
        .include "constants.s"

        .equ    SF_CLS, 3                       // u16 per token. Its letters: 0 none,
        .equ    SCR_C, 1                        // Cyrillic,
        .equ    SCR_L, 2                        // Latin or Greek,
        .equ    SCR_O, 3                        // of other scripts
        .equ    SF_PEN, 2                       // bits: counts less
        .equ    SF_END, 3                       // its last character is a letter,
        .equ    SF_OPEN, 4                      // an opening bracket or quotation mark,
        .equ    SF_GLUE, 5                      // any mark or digit (no white space)
        .equ    SF_GO, 6                        // its first character is a letter
        .equ    SF_FENCE, 7                     // an odd number of ```, of other `,
        .equ    SF_TICK, 8                      // of $$, of other $
        .equ    SF_DD, 9
        .equ    SF_D, 10
        .equ    SF_NL, 11                       // a line's end

        .equ    SS_FENCE, 8                     // scr_st: bits 0-7 the letters of
        .equ    SS_TICK, 9                      // the last four tokens that have
        .equ    SS_DD, 10                       // some; bits: inside ```, `, $$, $,
        .equ    SS_D, 11                        // <think>; from bit 16 the last
        .equ    SS_THINK, 12                    // token's SF_*
        .equ    SS_IN, 0x1f00

        .equ    SEEN_BITS, 22                   // scr_seen: 2^22 bits by the hash

        .text
        .global scr_open, scr_start, scr_on, scr_pen, scr_b, scr_act

// uint64 scr_open(float b s0) -> x0: --keep-script b: the table of the
// vocabulary (0; 1: no memory)
scr_open:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x9, scr_b
        str     s0, [x9]
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_VOCAB_SIZE]
        lsl     x0, x19, #1
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    8f
        mov     x20, x0
        mov     x21, #0
1:      mov     w0, w21
        bl      scr_bytes
        bl      scr_class
        strh    w0, [x20, x21, lsl #1]
        add     x21, x21, #1
        cmp     x21, x19
        b.lo    1b
        bl      added_ranges                    // <|im_end|> and the like: none
2:      ldp     w9, w10, [x13], #8              // (first, last)
3:      cmp     x9, x19
        b.hs    4f
        strh    wzr, [x20, x9, lsl #1]
4:      add     x9, x9, #1
        cmp     x9, x10
        b.ls    3b
        subs    x14, x14, #1
        b.ne    2b
        ADR_L   x9, scr_fl
        str     x20, [x9]
        mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// (x0, x1) scr_bytes(uint32 token w0): a token's bytes and their number. Leaf.
scr_bytes:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_TOK_OFFS_PTR]
        add     x10, x10, w0, uxtw #2
        ldp     w11, w12, [x10]
        ldr     x0, [x9, #CTX_TOK_BYTES_PTR]
        add     x0, x0, x11
        sub     x1, x12, x11
        ret

        .equ    SR_WS, 0                        // what a character is (scr_ranges):
        .equ    SR_NONE, 1                      // white space, a mark or a digit,
        .equ    SR_OPEN, 2                      // an opening one, letters: Latin or
        .equ    SR_L, 3                         // Greek, the small ones, Cyrillic,
        .equ    SR_SMALL, 4                     // others
        .equ    SR_C, 5
        .equ    SR_O, 6

// (w8, w11) scr_char(const uint8 *p x0, const uint8 *end x1): the next
// character of a token's text, x0 after it, and what it is (SR_*); w8 = 0:
// none. A token may begin or end inside of a character: continuation bytes are
// passed over, one that is cut off counts by its first bytes. Leaf, x8-x11.
scr_char:
1:      mov     w8, #0
        cmp     x0, x1
        b.hs    9f
        ldrb    w8, [x0], #1
        cmp     w8, #0x80
        b.lo    4f
        cmp     w8, #0xc0
        b.lo    1b
        mov     w9, #1                          // the bytes after it, its bits
        mov     w10, #0x1f
        cmp     w8, #0xe0
        cinc    w9, w9, hs
        mov     w11, #0x0f
        csel    w10, w10, w11, lo
        cmp     w8, #0xf0
        cinc    w9, w9, hs
        mov     w11, #0x07
        csel    w10, w10, w11, lo
        and     w8, w8, w10
2:      lsl     w8, w8, #6                      // (cut off: zeros)
        cmp     x0, x1
        b.hs    3f
        ldrb    w11, [x0], #1
        bfxil   w8, w11, #0, #6
3:      subs    w9, w9, #1
        b.ne    2b
4:      ADR_L   x9, scr_ranges                  // the first range that ends above it
5:      ldp     w10, w11, [x9], #8
        cmp     w8, w10
        b.hs    5b
9:      ret

// uint32 scr_class(const uint8 *p x0, uint64 n x1) -> w0: the SF_* of a token's
// text. x1-x15.
scr_class:
        mov     x15, x30
        add     x1, x0, x1                      // the end
        mov     w2, #0                          // bits: 0 Cyrillic, 1 Latin, 2
        mov     w3, #0                          // others, 3 a small letter, 4 a
        mov     w4, #0                          // digit, 5 two letters in a row;
        mov     w5, #0                          // the last character: 1 a letter,
        mov     w6, #0                          // 4 none, 6 an opening mark, 0 white
        mov     w7, #0                          // space; Latin letters, `, $ in a
        mov     w12, #(1 << SF_GO)              // row; the bits SF_GO to SF_NL; is
        mov     w13, #0                         // it the first one? that one's w3
1:      bl      scr_char
        cbz     w8, 80f
        cmp     w11, #SR_L
        b.hs    5f
        cmp     w11, #SR_NONE                   // no letter
        mov     w3, #6
        mov     w9, #4
        csel    w3, w9, w3, eq
        csel    w3, wzr, w3, lo
        mov     w4, #0
        cmp     w12, #0
        csel    w13, w3, w13, ne
        mov     w12, #0
        cmp     w8, #'`'
        b.ne    2f
        mov     w6, #0
        eor     w7, w7, #(1 << SF_TICK)
        add     w5, w5, #1
        cmp     w5, #3                          // the third in a row: ``` instead
        b.lo    1b
        mov     w5, #0
        eor     w7, w7, #((1 << SF_TICK) | (1 << SF_FENCE))
        b       1b
2:      mov     w5, #0
        cmp     w8, #'$'
        b.ne    3f
        eor     w7, w7, #(1 << SF_D)
        eor     w6, w6, #1
        cbnz    w6, 1b
        eor     w7, w7, #(1 << SF_DD)           // the second: $$ instead of $
        b       1b
3:      mov     w6, #0
        cmp     w8, #'\n'
        b.ne    4f
        orr     w7, w7, #(1 << SF_NL)
4:      sub     w9, w8, #'0'
        cmp     w9, #10
        b.hs    1b
        orr     w2, w2, #16
        b       1b
5:      mov     w3, #1                          // a letter
        mov     w5, #0
        mov     w6, #0
        orr     w7, w7, w12
        mov     w12, #0
        cmp     w11, #SR_C
        b.hs    6f
        mov     w9, #2                          // Latin or Greek
        cmp     w4, #0
        mov     w4, #1
        mov     w10, #(2 | 32)
        csel    w9, w9, w10, eq
        orr     w2, w2, w9
        cmp     w11, #SR_SMALL
        b.ne    1b
        orr     w2, w2, #8
        b       1b
6:      mov     w4, #0
        mov     w9, #1
        mov     w10, #4
        csel    w9, w9, w10, eq
        orr     w2, w2, w9
        b       1b
80:     bfi     w7, w3, #SF_END, #3             // SF_END, SF_OPEN, SF_GLUE
        mov     w0, #SCR_O
        tbnz    w2, #2, 81f
        mov     w0, #SCR_C
        tbnz    w2, #0, 83f
        ubfx    w0, w2, #1, #1                  // Latin or none
        lsl     w0, w0, #1
        mov     w9, #(2 | 8 | 16 | 32)          // a word, a small letter, no digit
        and     w9, w2, w9
        cmp     w9, #(2 | 8 | 32)
        b.ne    83f
        cbz     w13, 82f                        // and no mark before it
        b       83f
81:     cmp     w13, #6                         // (no opening one)
        b.eq    83f
82:     orr     w0, w0, #(1 << SF_PEN)
83:     orr     w0, w0, w7
        ret     x15

// The hash of a word in other letters than Cyrillic (FNV-1a over its characters,
// ASCII ones as small ones): one more, w8 as scr_char gave it, into \h, \p the
// factor. Clobbers w8, w9, the flags.
        .macro  WORD_CH h, p
        sub     w9, w8, #'A'                    // a capital of ASCII
        cmp     w9, #26
        add     w9, w8, #32
        csel    w8, w9, w8, lo
        eor     \h, \h, w8
        mul     \h, \h, \p
        .endm
        .macro  WORD_0 h, p
        movz    \h, #0x9dc5
        movk    \h, #0x811c, lsl #16
        movz    \p, #0x0193
        movk    \p, #0x0100, lsl #16
        .endm

// uint32 scr_key(uint32 token w0) -> w0: the hash of the first word of a token,
// what stands before it passed over. x1, x8-x14, x16.
scr_key:
        mov     x16, x30
        bl      scr_bytes
        add     x1, x0, x1
        WORD_0  w12, w13
        mov     w14, #0                         // has it begun?
1:      bl      scr_char
        cbz     w8, 3f
        cmp     w11, #SR_L
        ccmp    w11, #SR_C, #4, hs
        b.eq    2f                              // no letter, or a Cyrillic one
        mov     w14, #1
        WORD_CH w12, w13
        b       1b
2:      cbz     w14, 1b
3:      mov     w0, w12
        ret     x16

// void scr_set(uint32 hash w0): the word's bit in scr_seen; x17 != 0: a bit
// that was not set goes into scr_rec too. x9-x13.
scr_set:
        eor     w0, w0, w0, lsr #SEEN_BITS
        and     w0, w0, #((1 << SEEN_BITS) - 1)
        ADR_L   x9, scr_seen
        lsr     w10, w0, #6
        ldr     x11, [x9, w10, uxtw #3]
        lsr     x12, x11, x0
        tbnz    x12, #0, 1f
        mov     x12, #1
        lsl     x12, x12, x0
        orr     x11, x11, x12
        str     x11, [x9, w10, uxtw #3]
        cbz     x17, 1f
        ADR_L   x9, scr_nrec
        ldr     x10, [x9]
        ADR_L   x11, scr_rec
        str     w0, [x11, x10, lsl #2]
        add     x10, x10, #1
        str     x10, [x9]
1:      ret

// uint64 scr_word(uint32 token w0, uint64 word x1, uint64 rec x2) -> x0: the
// words of a token of the text before, in other letters than Cyrillic, never
// count less from now on: the token's first one, and the word that its letters
// and those of the tokens before it make: at the token's end, at the word's,
// and after every letter from the third on (WORD_MARKS of a token at most).
// word: its hash so far, its letters << 32 (0: none has begun). rec != 0: a
// token that is not sure, see scr_rec.
        .equ    WORD_MARKS, 60
scr_word:
        ADR_L   x9, scr_fl
        ldr     x9, [x9]
        ldrh    w10, [x9, w0, uxtw #1]
        tbnz    w10, #1, 1f                     // (SCR_L or SCR_O)
        mov     x0, #0
        ret
1:      stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x17, x2
        mov     x22, x1                         // the word
        mov     w23, w0
        bl      scr_bytes
        mov     x19, x0
        add     x20, x0, x1
        mov     x21, #WORD_MARKS
2:      mov     x0, x19
        mov     x1, x20
        bl      scr_char
        mov     x19, x0
        cbz     w8, 6f
        cmp     w11, #SR_L
        ccmp    w11, #SR_C, #4, hs
        b.eq    5f                              // no such letter: the word ends
        WORD_0  w12, w13
        cmp     x22, #0
        csel    w12, w22, w12, ne
        WORD_CH w12, w13
        lsr     x10, x22, #32
        add     x10, x10, #1
        orr     x22, x12, x10, lsl #32
        mov     w0, w22
        cmp     x10, #3
        b.lo    2b
4:      cbz     x21, 2b
        sub     x21, x21, #1
        bl      scr_set
        b       2b
5:      lsr     x10, x22, #32                   // (one of 3 letters has its bit)
        mov     w0, w22
        mov     x22, #0
        sub     x10, x10, #1
        cmp     x10, #1
        b.ls    4b
        b       2b
6:      cbz     x22, 7f                         // the token's end
        mov     w0, w22
        bl      scr_set
7:      mov     w0, w23
        bl      scr_key
        bl      scr_set
        mov     x0, x22
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint32 scr_feed(uint32 token w0, uint32 state w1) -> w0: the SS_* after the
// token. Leaf, x9-x12.
scr_feed:
        ADR_L   x9, g_chat                      // <think>, </think>
        ldp     w10, w11, [x9, #8]
        ADR_L   x9, scr_fl
        ldr     x9, [x9]
        ldrh    w12, [x9, w0, uxtw #1]
        cmp     w0, w10
        b.ne    1f
        orr     w1, w1, #(1 << SS_THINK)
1:      cmp     w0, w11
        b.ne    2f
        mov     w1, #0
2:      tbz     w12, #SF_FENCE, 3f
        eor     w1, w1, #(1 << SS_FENCE)
        and     w1, w1, #~(1 << SS_TICK)
3:      ubfx    w9, w12, #SF_TICK, #3           // `, $$, $
        eor     w1, w1, w9, lsl #SS_TICK
        tbz     w12, #SF_NL, 4f
        and     w1, w1, #~(1 << SS_TICK)
        and     w1, w1, #~(1 << SS_D)
4:      ands    w9, w12, #SF_CLS
        b.eq    5f
        and     w10, w1, #0x3f
        orr     w9, w9, w10, lsl #2
        bfi     w1, w9, #0, #8
5:      bfi     w1, w12, #16, #16
        mov     w0, w1
        ret

// scr_tok: token w0 of the text (x1 != 0: one that is not sure): its words, but
// for those of a <think> part, and the state after it: x23 scr_word's word and
// w22 the SS_*, which the callers keep there
scr_tok:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     w19, w0
        mov     x2, x1
        mov     x1, x23
        mov     x23, #0
        tbnz    w22, #SS_THINK, 1f
        bl      scr_word
        mov     x23, x0
1:      mov     w0, w19
        mov     w1, w22
        bl      scr_feed
        mov     w22, w0
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void scr_start(uint64 n x0): an answer begins, its first token at position n:
// the words of the text before it (buf_prompt) and the state at its end: that
// of its last turn, of which there is nothing yet unless the text goes on
scr_start:
        ADR_L   x9, scr_act
        str     xzr, [x9]
        ADR_L   x9, scr_fl
        ldr     x9, [x9]
        cbz     x9, 9f
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        ADR_L   x9, scr_from
        stp     x0, x0, [x9]                    // (and scr_pos)
        ADR_L   x9, scr_nrec
        str     xzr, [x9]
        ADR_L   x9, scr_seen
        mov     x10, #(1 << (SEEN_BITS - 8))
1:      stp     xzr, xzr, [x9], #16
        stp     xzr, xzr, [x9], #16
        subs    x10, x10, #1
        b.ne    1b
        ADR_L   x9, g_ctx
        ldr     x20, [x9, #CTX_BUF_PROMPT]
        mov     x21, #0
        mov     w22, #0
        mov     x23, #0
2:      cmp     x21, x19
        b.hs    4f
        ldr     w0, [x20, x21, lsl #2]
        add     x21, x21, #1
        ADR_L   x9, g_chat
        ldr     w9, [x9]
        cmp     w0, w9
        b.eq    3f
        mov     x1, #0
        bl      scr_tok
        b       2b
3:      add     x21, x21, #1                    // a turn begins (its role is no
        mov     w22, #0                         // word)
        mov     x23, #0
        b       2b
4:      ADR_L   x9, scr_st
        str     w22, [x9]
        ADR_L   x9, scr_wd
        str     x23, [x9]
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
9:      ret

// uint64 scr_on(uint64 pos x0) -> x0: 1 when words of other scripts count less
// for the token at position pos (scr_pen tells which), after the text's tokens
// before it (smp_text: of these the last SPEC_BMAX - 1 may be drafts: their
// words' bits are taken back at the next call). Else 0, as always without
// --keep-script.
scr_on:
        ADR_L   x9, scr_act
        str     xzr, [x9]
        ADR_L   x9, scr_fl
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, scr_from
        ldr     x9, [x9]
        cmp     x0, x9
        b.lo    9f
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        ADR_L   x9, scr_nrec
        ldr     x10, [x9]
        str     xzr, [x9]
        ADR_L   x9, scr_rec
        ADR_L   x11, scr_seen
1:      cbz     x10, 2f
        sub     x10, x10, #1
        ldr     w12, [x9, x10, lsl #2]
        lsr     w13, w12, #6
        ldr     x14, [x11, w13, uxtw #3]
        mov     x15, #1
        lsl     x15, x15, x12
        bic     x14, x14, x15
        str     x14, [x11, w13, uxtw #3]
        b       1b
2:      ADR_L   x9, smp_from
        ldr     x21, [x9, #8]                   // smp_text
        ADR_L   x9, scr_pos
        ldr     x20, [x9]
        ADR_L   x9, scr_st
        ldr     w22, [x9]
        ADR_L   x9, scr_wd
        ldr     x23, [x9]
3:      add     x9, x20, #(SPEC_BMAX - 1)       // tokens that are sure
        cmp     x9, x19
        b.hs    4f
        ldr     w0, [x21, x20, lsl #2]
        mov     x1, #0
        bl      scr_tok
        add     x20, x20, #1
        b       3b
4:      ADR_L   x9, scr_pos
        str     x20, [x9]
        ADR_L   x9, scr_st
        str     w22, [x9]
        ADR_L   x9, scr_wd
        str     x23, [x9]
5:      cmp     x20, x19                        // the others
        b.hs    6f
        ldr     w0, [x21, x20, lsl #2]
        mov     x1, #1
        bl      scr_tok
        add     x20, x20, #1
        b       5b
6:      ADR_L   x9, scr_prev
        lsr     w10, w22, #16
        str     w10, [x9]
        mov     x0, #0
        tst     w22, #SS_IN
        b.ne    8f
        tbz     w10, #SF_END, 7f                // inside of a word in other
        tbnz    w10, #1, 8f                     // letters
7:      and     w9, w22, #0xff                  // SCR_C three times of the four
        bic     w9, w9, w9, lsr #1
        and     w10, w9, #0x11111111
        and     w9, w9, #0x44444444
        add     w9, w10, w9, lsr #2
        add     w9, w9, w9, lsr #4
        and     w9, w9, #7
        cmp     w9, #3
        cset    x0, hs
        ADR_L   x9, scr_act
        str     x0, [x9]
8:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
9:      mov     x0, #0
        ret

// uint64 scr_pen(uint32 token w0) -> x0: 1 when the token counts less at the
// position of the last scr_on. x9-x14.
scr_pen:
        ADR_L   x9, scr_act
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, scr_fl
        ldr     x9, [x9]
        ldrh    w10, [x9, w0, uxtw #1]
        tbz     w10, #SF_PEN, 9f
        tbz     w10, #SF_GO, 1f                 // goes on without a space:
        ADR_L   x9, scr_prev
        ldr     w11, [x9]
        tbnz    w11, #SF_OPEN, 9f               // a term in brackets or quotes,
        and     w10, w10, #SF_CLS
        cmp     w10, #SCR_O
        b.eq    1f
        tbnz    w11, #SF_GLUE, 9f               // a part of an address or the like
1:      stp     x29, x30, [sp, #-48]!           // a word of the text before?
        stp     x1, x8, [sp, #16]
        str     x16, [sp, #32]
        bl      scr_key
        ldr     x16, [sp, #32]
        ldp     x1, x8, [sp, #16]
        ldp     x29, x30, [sp], #48
        eor     w0, w0, w0, lsr #SEEN_BITS
        and     w0, w0, #((1 << SEEN_BITS) - 1)
        ADR_L   x9, scr_seen
        lsr     w10, w0, #6
        ldr     x11, [x9, w10, uxtw #3]
        lsr     x11, x11, x0
        tbnz    x11, #0, 9f
        mov     x0, #1
        ret
9:      mov     x0, #0
        ret

        .section .rodata
        .balign 4
scr_ranges:                                     // u32 the first character after it, what
        .word   0x21, SR_WS                     // ASCII
        .word   0x22, SR_NONE,    0x23, SR_OPEN         // !, "
        .word   0x27, SR_NONE,    0x29, SR_OPEN         // ' (
        .word   0x3c, SR_NONE,    0x3d, SR_OPEN         // <
        .word   0x41, SR_NONE,    0x5b, SR_L
        .word   0x5c, SR_OPEN,    0x61, SR_NONE         // [
        .word   0x7b, SR_SMALL,   0x7c, SR_OPEN         // {
        .word   0xa0, SR_NONE,    0xa1, SR_WS
        .word   0xab, SR_NONE,    0xac, SR_OPEN         // <<
        .word   0xc0, SR_NONE,    0xd7, SR_L
        .word   0xd8, SR_NONE,    0xdf, SR_L
        .word   0xf7, SR_SMALL,   0xf8, SR_NONE
        .word   0x2b0, SR_SMALL,  0x370, SR_NONE        // Latin
        .word   0x3ac, SR_L,      0x400, SR_SMALL       // Greek
        .word   0x530, SR_C
        .word   0x1e00, SR_O                            // Armenian to Khmer
        .word   0x2000, SR_SMALL                        // Latin, Greek
        .word   0x200c, SR_WS
        .word   0x2018, SR_NONE,  0x2019, SR_OPEN
        .word   0x201c, SR_NONE,  0x201d, SR_OPEN
        .word   0x201e, SR_NONE,  0x201f, SR_OPEN
        .word   0x202f, SR_NONE,  0x2030, SR_WS
        .word   0x2e80, SR_NONE                         // signs
        .word   0xd800, SR_O                            // Chinese, Japanese, Korean
        .word   0xf900, SR_NONE,  0xfb00, SR_O
        .word   0xfb07, SR_NONE,  0xfe00, SR_O          // (fi and the like), Arabic
        .word   0xfe30, SR_NONE,  0xfeff, SR_O
        .word   0xff01, SR_NONE,  0xfff0, SR_O          // the wide forms
        .word   0x10000, SR_NONE, 0x1d000, SR_O
        .word   0x20000, SR_NONE, 0x40000, SR_O         // (emoji: none)
        .word   0xffffffff, SR_NONE

        .bss
        .balign 8
scr_fl:   .skip 8                       // u16 [vocab]: SF_* (0: no --keep-script)
scr_act:  .skip 8                       // 1: scr_on's position is such a one
scr_from: .skip 8                       // the position of the answer's first token
scr_pos:  .skip 8                       // the tokens before this one are in
scr_wd:   .skip 8                       // scr_st, scr_wd (scr_word's) and scr_seen
scr_nrec: .skip 8                       // the bits that those after it, up to
scr_rec:  .skip 4 * (SPEC_BMAX - 1) * (WORD_MARKS + 3)  // scr_on's position, set
scr_st:   .skip 4                       // SS_*
scr_prev: .skip 4                       // the SF_* of the token before the position
scr_b:    .skip 4                       // f32: how much less
        .balign 64
scr_seen: .skip 1 << (SEEN_BITS - 3)    // the words of the text, a bit each
