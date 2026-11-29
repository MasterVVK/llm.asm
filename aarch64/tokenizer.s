// ============================================================================
// tokenizer.s — added tokens, pre-tokenizer split and BPE over the pre-built
// merge table + chat templates + token output (AArch64 port of
// shared/tokenizer.asm, same algorithm and the same Unicode class table)
// ============================================================================
        .include "constants.s"

        .section .rodata
        .include "unicode_table.s"      // uc_ranges, UC_N_RANGES
        .balign 4
added_qwen3: .word 151643, 151668       // <|endoftext|> .. </think>
added_lfm2:  .word 0, 13, 16, 500, 64011, 64011, 64014, 64014, 64394, 64399

        .text
        .global tok_encode_bpe, tok_build_chat_prompt, tok_write_stdout

// uint64 tok_encode_bpe(const uint8 *text x0, uint64 len x1, uint32 *out x2, uint64 max x3)
// The pipeline of the model's tokenizer.json, as the Hugging Face tokenizer
// runs it: added tokens (special tokens, <think> and the like, "python" of
// LFM2) are taken from the text first, the longest one at the leftmost
// position; the text between them is cut into pre-tokenizer pieces
// (pretok_len) and every piece is BPE-encoded on its own. Encoding stops
// before a piece that does not fit. Not done: the NFC normalization of
// Qwen3, which leaves NFC text (nearly all text) unchanged.
tok_encode_bpe:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        mov     x19, x0                 // text
        mov     x20, x1                 // len
        mov     x21, x2                 // out
        mov     x22, x3                 // max
        mov     x23, #0                 // tokens written
        mov     x24, #0                 // start of the current plain segment
        mov     x25, #0                 // position
        bl      added_first_bytes
1:      cmp     x25, x20
        b.hs    4f
        ldrb    w9, [x19, x25]
        ADR_L   x10, tok_first
        ldrb    w9, [x10, x9]           // can an added token start with this byte?
        cbz     w9, 3f
        add     x0, x19, x25
        sub     x1, x20, x25
        bl      added_match
        cbz     x1, 3f
        mov     w26, w0                 // token
        mov     x27, x1                 // its bytes
        add     x0, x19, x24            // the plain text before it
        sub     x1, x25, x24
        mov     x2, x21
        mov     x3, x23
        mov     x4, x22
        bl      plain_encode
        mov     x23, x0
        cbnz    x1, 5f
        cmp     x23, x22
        b.hs    5f
        str     w26, [x21, x23, lsl #2]
        add     x23, x23, #1
        add     x25, x25, x27
        mov     x24, x25
        b       1b
3:      add     x25, x25, #1
        b       1b
4:      add     x0, x19, x24
        sub     x1, x20, x24
        mov     x2, x21
        mov     x3, x23
        mov     x4, x22
        bl      plain_encode
        mov     x23, x0
5:      mov     x0, x23
        ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// (x0 = tokens, x1 = 1 if out is full) = plain_encode(x0 = text, x1 = len,
//     x2 = out, x3 = tokens already in out, x4 = max)
// Pre-tokenizer pieces of a text without added tokens, BPE per piece.
plain_encode:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
1:      cbz     x20, 2f
        mov     x0, x19
        mov     x1, x20
        bl      pretok_len
        mov     x24, x0
        add     x9, x22, x0             // a piece needs up to one ID per byte
        cmp     x9, x23
        b.hi    3f
        mov     x0, x19
        mov     x1, x24
        add     x2, x21, x22, lsl #2
        bl      bpe_piece
        add     x22, x22, x0
        add     x19, x19, x24
        sub     x20, x20, x24
        b       1b
2:      mov     x1, #0
        b       4f
3:      mov     x1, #1
4:      mov     x0, x22
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 pretok_len(const uint8 *p x0, uint64 rem x1) -> x0 = bytes of the
// next piece (rem >= 1) under the pre-tokenizer pattern of Qwen3 and LFM2:
//   (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,D} |
//    ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// D = 1 for Qwen3 and 3 for LFM2. The first alternative that matches wins and
// each one is greedy, so one forward pass decides it without a regex engine.
// The case-insensitive letters are the ASCII ones plus the long s (U+017F),
// as in the Hugging Face tokenizers library.
pretok_len:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        ldrb    w9, [x19]               // contractions
        cmp     w9, #0x27
        b.ne    10f
        cmp     x20, #1
        b.ls    10f
        ldrb    w9, [x19, #1]
        orr     w10, w9, #0x20
        mov     x0, #2
        cmp     w10, #'s'
        b.eq    90f
        cmp     w10, #'t'
        b.eq    90f
        cmp     w10, #'m'
        b.eq    90f
        cmp     w10, #'d'
        b.eq    90f
        cmp     x20, #2
        b.ls    10f
        mov     x0, #3
        ldrb    w11, [x19, #2]
        cmp     w9, #0xC5               // U+017F = C5 BF
        b.ne    5f
        cmp     w11, #0xBF
        b.eq    90f
5:      orr     w11, w11, #0x20
        cmp     w10, #'l'
        b.ne    6f
        cmp     w11, #'l'
        b.eq    90f
6:      cmp     w11, #'e'
        b.ne    10f
        cmp     w10, #'r'
        b.eq    90f
        cmp     w10, #'v'
        b.eq    90f
10:     mov     x0, x19
        mov     x1, x20
        bl      char_info
        mov     w21, w10                // first code point
        mov     x22, x11                // its bytes
        mov     w23, w12                // its class
        cmp     w23, #1                 // letters, optionally after one character
        b.eq    20f                     // that is no CR/LF/letter/number
        cmp     w23, #2
        b.eq    30f
        cmp     w21, #10
        b.eq    40f
        cmp     w21, #13
        b.eq    40f
        cmp     x20, x22
        b.ls    40f
        add     x0, x19, x22
        sub     x1, x20, x22
        bl      char_info
        cmp     w12, #1
        b.ne    40f
20:     add     x0, x19, x22
        sub     x1, x20, x22
        mov     w2, #1
        mov     w3, #-1
        bl      class_run
        add     x0, x0, x22
        b       90f
30:     mov     x0, x19                 // digits
        mov     x1, x20
        mov     w2, #2
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_IS_LFM2]
        mov     w3, #1
        mov     w10, #3
        cmp     x9, #0
        csel    w3, w3, w10, eq
        bl      class_run
        b       90f
40:     mov     x24, #0                 // an optional space, other characters, CR/LF
        cbz     w23, 41f
        cmp     w21, #0x20
        b.ne    50f
        cmp     x20, #1
        b.ls    50f
        add     x0, x19, #1
        sub     x1, x20, #1
        bl      char_info
        cbnz    w12, 50f
        mov     x24, #1
41:     add     x0, x19, x24
        sub     x1, x20, x24
        mov     w2, #0
        mov     w3, #-1
        bl      class_run
        add     x0, x0, x24
42:     cmp     x0, x20
        b.hs    90f
        ldrb    w9, [x19, x0]
        cmp     w9, #10
        b.eq    43f
        cmp     w9, #13
        b.ne    90f
43:     add     x0, x0, #1
        b       42b
50:     mov     x22, #0                 // whitespace: up to its last CR/LF if it
        mov     x23, #0                 // has one; else all of it at the end of
        mov     x21, #0                 // the text or when it is one character;
51:     cmp     x22, x20                // else all but the last character
        b.hs    53f
        add     x0, x19, x22
        sub     x1, x20, x22
        bl      char_info
        cmp     w12, #3
        b.ne    53f
        add     x21, x21, #1            // characters
        mov     x24, x11                // bytes of the last one
        add     x22, x22, x11           // bytes scanned
        cmp     w10, #10
        b.eq    52f
        cmp     w10, #13
        b.ne    51b
52:     mov     x23, x22                // end of the last CR/LF
        b       51b
53:     mov     x0, x23
        cbnz    x23, 90f
        mov     x0, x22
        cmp     x22, x20
        b.hs    90f
        cmp     x21, #1
        b.ls    90f
        sub     x0, x22, x24
90:     ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 class_run(const uint8 *p x0, uint64 rem x1, uint32 class w2, uint32 max w3)
// -> x0 = bytes of the longest prefix of at most w3 characters of that class
class_run:
        stp     x29, x30, [sp, #-16]!
        mov     x4, x0
        mov     x5, x1
        mov     x6, #0
1:      cbz     w3, 2f
        cmp     x6, x5
        b.hs    2f
        add     x0, x4, x6
        sub     x1, x5, x6
        bl      char_info
        cmp     w12, w2
        b.ne    2f
        add     x6, x6, x11
        sub     w3, w3, #1
        b       1b
2:      mov     x0, x6
        ldp     x29, x30, [sp], #16
        ret

// (w10 = code point, x11 = bytes, w12 = class) = char_info(x0 = p, x1 = rem >= 1)
// UTF-8 decoding; a malformed or cut sequence is one byte of class 0. Class
// from uc_ranges (binary search): 0 other, 1 letter, 2 number, 3 whitespace.
// Clobbers x13-x17 only.
char_info:
        ldrb    w10, [x0]
        mov     x11, #1
        cmp     w10, #0x80
        b.lo    3f
        cmp     w10, #0xC2
        b.lo    9f
        mov     w13, #1                 // continuation bytes
        and     w14, w10, #0x1F
        cmp     w10, #0xE0
        b.lo    1f
        mov     w13, #2
        and     w14, w10, #0x0F
        cmp     w10, #0xF0
        b.lo    1f
        mov     w13, #3
        and     w14, w10, #0x07
        cmp     w10, #0xF5
        b.hs    9f
1:      cmp     x1, x13
        b.ls    9f
        mov     w10, w14
2:      ldrb    w15, [x0, x11]
        and     w16, w15, #0xC0
        cmp     w16, #0x80
        b.ne    9f
        and     w15, w15, #0x3F
        orr     w10, w15, w10, lsl #6
        add     x11, x11, #1
        subs    w13, w13, #1
        b.ne    2b
3:      mov     w12, #0
        lsr     w13, w10, #18
        cbnz    w13, 8f
        ADR_L   x13, uc_ranges
        ldr     w14, [x13]
        cmp     w10, w14, lsr #14
        b.lo    8f
        mov     w15, #0                 // the last entry with first <= cp is in [lo, hi)
        mov     w16, #UC_N_RANGES
4:      add     w17, w15, #1
        cmp     w17, w16
        b.hs    6f
        add     w17, w15, w16
        lsr     w17, w17, #1
        ldr     w14, [x13, w17, uxtw #2]
        cmp     w10, w14, lsr #14
        b.lo    5f
        mov     w15, w17
        b       4b
5:      mov     w16, w17
        b       4b
6:      ldr     w14, [x13, w15, uxtw #2]
        sub     w17, w10, w14, lsr #14  // cp - first
        ubfx    w16, w14, #2, #12       // count - 1
        and     w12, w14, #3
        cmp     w17, w16
        b.ls    8f
        mov     w12, #0
8:      ret
9:      mov     w10, #-1
        mov     x11, #1
        mov     w12, #0
        ret

// (x13 = first/last ID pairs, x14 = pair count) of the added tokens of the
// model (special tokens and the other added_tokens of tokenizer.json, checked
// by the exporters). Clobbers x15.
added_ranges:
        ADR_L   x13, added_qwen3
        mov     x14, #1
        ADR_L   x15, g_ctx
        ldr     x15, [x15, #CTX_IS_LFM2]
        cbz     x15, 1f
        ADR_L   x13, added_lfm2
        mov     x14, #5
1:      ret

// void added_first_bytes(void) — tok_first[b] = 1 if an added token starts with b
added_first_bytes:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, tok_first
        mov     x10, x9
        mov     x11, #16
1:      stp     xzr, xzr, [x10], #16
        subs    x11, x11, #1
        b.ne    1b
        bl      added_ranges
        ADR_L   x15, g_ctx
        ldr     x16, [x15, #CTX_TOK_BYTES_PTR]
        ldr     x15, [x15, #CTX_TOK_OFFS_PTR]
        mov     w10, #1
2:      cbz     x14, 5f
        ldp     w11, w12, [x13], #8     // first, last
3:      cmp     w11, w12
        b.hi    4f
        add     x17, x15, x11, lsl #2
        ldp     w0, w1, [x17]           // start, end of its text
        cmp     w0, w1
        b.hs    6f
        ldrb    w0, [x16, x0]
        strb    w10, [x9, x0]
6:      add     w11, w11, #1
        b       3b
4:      sub     x14, x14, #1
        b       2b
5:      ldp     x29, x30, [sp], #16
        ret

// (w0 = token, x1 = bytes, 0 if none) = added_match(x0 = p, x1 = rem): the
// longest added token whose text starts at p
added_match:
        stp     x29, x30, [sp, #-16]!
        mov     x2, x0
        mov     x3, x1
        mov     x4, #0                  // best bytes
        mov     w5, #0                  // best token
        bl      added_ranges
        ADR_L   x15, g_ctx
        ldr     x16, [x15, #CTX_TOK_BYTES_PTR]
        ldr     x15, [x15, #CTX_TOK_OFFS_PTR]
1:      cbz     x14, 8f
        ldp     w6, w7, [x13], #8       // first, last
2:      cmp     w6, w7
        b.hi    7f
        add     x17, x15, x6, lsl #2
        ldp     w8, w9, [x17]
        sub     w9, w9, w8              // length of its text
        cbz     w9, 6f
        cmp     x9, x3
        b.hi    6f
        cmp     x9, x4
        b.ls    6f
        add     x10, x16, x8
        mov     x11, #0
3:      ldrb    w12, [x10, x11]
        ldrb    w17, [x2, x11]
        cmp     w12, w17
        b.ne    6f
        add     x11, x11, #1
        cmp     x11, x9
        b.lo    3b
        mov     x4, x9
        mov     w5, w6
6:      add     w6, w6, #1
        b       2b
7:      sub     x14, x14, #1
        b       1b
8:      mov     w0, w5
        mov     x1, x4
        ldp     x29, x30, [sp], #16
        ret

// uint64 bpe_piece(const uint8 *piece x0, uint64 len x1, uint32 *out x2)
// Byte -> base token, then repeatedly the lowest-rank merge (the first pair on
// equal ranks), as the Hugging Face BPE model does within one piece.
bpe_piece:
        cbz     x1, 9f
        ADR_L   x9, g_ctx
        ldr     x4, [x9, #CTX_B2T_PTR]
        ldr     x5, [x9, #CTX_HT_PTR]
        ldr     x6, [x9, #CTX_HT_MASK]
        mov     x7, #0
1:      ldrb    w10, [x0, x7]           // map bytes to base tokens
        ldr     w10, [x4, x10, lsl #2]
        str     w10, [x2, x7, lsl #2]
        add     x7, x7, #1
        cmp     x7, x1
        b.lo    1b
        ldr     x15, =0x9E3779B97F4A7C15
2:      cmp     x1, #2                  // merge loop, n = x1
        b.lo    8f
        mov     w11, #-1                // best rank
        mov     x12, #-1                // best index
        mov     w13, #0                 // best merged id
        sub     x14, x1, #1
        mov     x7, #0
3:      cmp     x7, x14
        b.hs    6f
        add     x16, x2, x7, lsl #2
        ldp     w17, w10, [x16]         // toks[i], toks[i+1]
        orr     x10, x10, x17, lsl #32  // key
        mul     x16, x10, x15
        lsr     x16, x16, #HT_SHIFT     // slot
4:      add     x17, x5, x16, lsl #4
        ldr     w3, [x17, #HT_RANK]
        cmn     w3, #1
        b.eq    5f                      // empty: pair not mergeable
        ldr     x8, [x17, #HT_KEY]
        cmp     x8, x10
        b.eq    7f
        add     x16, x16, #1
        and     x16, x16, x6
        b       4b
7:      cmp     w3, w11
        b.hs    5f
        mov     w11, w3
        mov     x12, x7
        ldr     w13, [x17, #HT_MERGED]
5:      add     x7, x7, #1
        b       3b
6:      cmp     x12, #0
        b.lt    8f
        str     w13, [x2, x12, lsl #2]  // apply merge, shift tail left
        add     x7, x12, #1
        sub     x14, x1, #1
10:     cmp     x7, x14
        b.hs    11f
        add     x16, x7, #1
        ldr     w10, [x2, x16, lsl #2]
        str     w10, [x2, x7, lsl #2]
        add     x7, x7, #1
        b       10b
11:     sub     x1, x1, #1
        b       2b
8:      mov     x0, x1
        ret
9:      mov     x0, #0
        ret

// uint64 tok_build_chat_prompt(const char *prompt x0, uint32 *out x1, uint64 max x2,
//                              int raw x3, int think x4)
// <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n[<think>\n\n</think>\n\n]
// LFM2: <|startoftext|><|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n
// (no think block); raw mode keeps the leading <|startoftext|>.
tok_build_chat_prompt:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
        bl      str_len
        mov     x1, x0
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_IS_LFM2]
        cbnz    x9, 3f
        cbz     x22, 1f
        mov     x0, x19                 // raw: encode prompt as is
        mov     x2, x20
        mov     x3, x21
        bl      tok_encode_bpe
        b       9f
1:      ldr     w5, =TOK_IM_START
        str     w5, [x20, #0]
        mov     w5, #TOK_USER
        str     w5, [x20, #4]
        mov     w5, #TOK_NL
        str     w5, [x20, #8]
        mov     x0, x19
        add     x2, x20, #12
        sub     x3, x21, #16
        bl      tok_encode_bpe
        add     x6, x0, #3              // count so far
        add     x7, x20, x6, lsl #2
        ldr     w5, =TOK_IM_END
        str     w5, [x7], #4
        mov     w5, #TOK_NL
        str     w5, [x7], #4
        ldr     w5, =TOK_IM_START
        str     w5, [x7], #4
        ldr     w5, =TOK_ASSISTANT
        str     w5, [x7], #4
        mov     w5, #TOK_NL
        str     w5, [x7], #4
        add     x6, x6, #5
        cbnz    x23, 2f
        ldr     w5, =TOK_THINK_START    // empty think block (default no-think mode)
        str     w5, [x7], #4
        mov     w5, #TOK_NL2
        str     w5, [x7], #4
        ldr     w5, =TOK_THINK_END
        str     w5, [x7], #4
        mov     w5, #TOK_NL2
        str     w5, [x7], #4
        add     x6, x6, #4
2:      mov     x0, x6
        b       9f
3:      mov     x0, #0                  // LFM2
        cmp     x21, #9
        b.lo    9f
        mov     w5, #LFM_BOS
        str     w5, [x20]
        cbz     x22, 4f
        mov     x0, x19                 // raw: BOS + prompt as is
        add     x2, x20, #4
        sub     x3, x21, #1
        bl      tok_encode_bpe
        add     x0, x0, #1
        b       9f
4:      mov     w5, #LFM_IM_START
        str     w5, [x20, #4]
        mov     w5, #LFM_USER
        str     w5, [x20, #8]
        mov     w5, #LFM_NL
        str     w5, [x20, #12]
        mov     x0, x19
        add     x2, x20, #16
        sub     x3, x21, #9
        bl      tok_encode_bpe
        add     x6, x0, #4              // count so far
        add     x7, x20, x6, lsl #2
        mov     w5, #LFM_IM_END
        str     w5, [x7], #4
        mov     w5, #LFM_NL
        str     w5, [x7], #4
        mov     w5, #LFM_IM_START
        str     w5, [x7], #4
        mov     w5, #LFM_ASSISTANT
        str     w5, [x7], #4
        mov     w5, #LFM_NL
        str     w5, [x7], #4
        add     x0, x6, #5
9:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void tok_write_stdout(uint32 token w0) — raw UTF-8 bytes of the token to fd 1
tok_write_stdout:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        mov     w0, w0
        cmp     x0, x10
        b.hs    1f
        ldr     x10, [x9, #CTX_TOK_OFFS_PTR]
        add     x10, x10, x0, lsl #2
        ldp     w11, w12, [x10]         // start, end
        subs    x2, x12, x11
        b.eq    1f
        ldr     x1, [x9, #CTX_TOK_BYTES_PTR]
        add     x1, x1, x11
        mov     x0, #1
        b       sys_write_all
1:      ret

        .bss
tok_first: .skip 256
