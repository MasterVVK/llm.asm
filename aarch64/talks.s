// ============================================================================
// talks.s — --talks: several conversations of --serve at once (v6, v7)
//
// A prompt that goes on from the last one starts at a state of that one
// (main.s: srv_reuse). With one KV cache the question of anybody else takes its
// place, and the next one of the first conversation is read from its beginning
// again: minutes for some ten thousand tokens. With --talks n up to n of them
// keep what they need for that: each has its own rows of the K and V caches and
// of the blocks' keys, its tokens and snapshots of the state. Another one comes
// into place by its pointers, a snapshot out and one in.
//
// The tokens alone say where a prompt goes. It starts from the state after the
// most of its tokens, whichever talk has it. It is run in the place of a talk whose
// whole last question it has: the talk goes on, or its answer is asked for again
// (the thoughts of an answer are not in the next prompt, which then goes on from a
// state before them; the same prompt once more starts after all of its tokens, and
// nothing is run: main.s, srv_same). Of several it is the one with the most tokens in
// common, and that one has the state itself or at least the rows up to it. While a question is
// being typed its text may change: then its turn's beginning is enough, unless more
// than a little would be lost. Else the prompt is a new talk, in a free place or in
// that of the talk that is worth the least, and begins with a copy of the rows up to
// the state. A state that another talk has is taken from it: the snapshots change
// places, no copy.
//
// What a talk is worth: its tokens that the prompt of now does not have, as they
// would have to be run again, above a level that rises to the worth of each talk that
// is given up (the GreedyDual rule of caches): a long one outlives many short ones,
// but not for ever. SLOT_SYS of one that is given up goes to another talk that begins
// with the same tokens.
//
// All of them have the room of one: when a prompt starts, its tokens, the most that
// its answer may have and what the other talks hold are no more than --ctx tokens
// and n snapshots; a snapshot counts as many tokens as their rows are its bytes
// (Qwen4: 63 MiB, 2.8 thousand tokens with --kv f16). Over it the others give up,
// the ones worth the least first, one of SLOT_LAST and SLOT_PREV each: the one
// without which fewer tokens would be run again; then whole talks go. What a talk
// holds no more goes back to the system: n talks never take more memory than one of
// --ctx tokens with its three snapshots and n snapshots more. A new talk is run in
// the place of the one whose state it starts from when there is no room beside that
// one, or when it is the next to go.
//
// No result depends on any of it, only how much of a prompt is run again. All of
// it is the main thread's, between two requests.
// ============================================================================
        .include "constants.s"

        .global talk_init, talk_pick, talk_find, talk_held, tk_here, tk_common, tk_n
        .global tk_cost, tk_rows_back, tk_snap_back, tk_place, tk_sync, tk_state, tk_mh
        .global tk_rows
        .global srv_slot, srv_toks, srv_live_n, srv_all_n, srv_mfrom, srv_part
        .global srv_later, tk_gone

        .equ TK_FEW,    1024                    // a question that is being typed stays
                                                // in its talk when its change loses
                                                // fewer tokens

        .text

// uint64 talk_init(uint64 n x0) -> x0: --serve, v6 and v7, before the first
// request: the places for so many talks, or for those that there is memory for
// (addresses only: a page is taken when it is written). The first one has the
// caches of model_init.
talk_init:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0
        ADR_L   x20, g_ctx
        bl      q35_snap_bytes
        add     x0, x0, #63
        and     x21, x0, #~63                   // a snapshot, then in v7 the rows of
        ADR_L   x9, tk_mh                       // the streams of a block (tk_rows)
        str     x21, [x9]
        ldr     x9, [x20, #CTX_IS_Q4]
        cbz     x9, 1f
        ldr     x9, [x20, #CTX_DIM]
        mov     x10, #(HC * 4 * QSA_B)
        madd    x21, x9, x10, x21
1:      ldr     x9, [x20, #CTX_BUF_K_CACHE]     // the bytes of K's rows, as many of
        ldr     x22, [x20, #CTX_BUF_V_CACHE]    // V's (transformer.s allocates them
        sub     x22, x22, x9                    // in this order)
        ADR_L   x9, qsa_kn                      // and of the blocks' keys
        ldr     x23, [x9]
        add     x9, x23, x22, lsl #1            // tk_cost: the bytes of a token's
        ldr     x10, [x20, #CTX_MAX_SEQ]        // rows, a snapshot's in such tokens
        udiv    x9, x9, x10                     // and in bytes
        add     x10, x21, x9
        sub     x10, x10, #1
        udiv    x10, x10, x9
        ADR_L   x11, tk_cost
        stp     x9, x10, [x11]
        str     x21, [x11, #16]
        ADR_L   x24, tk_rec
        mov     x25, #0
2:      mov     x9, #SRV_SLOTS
        mov     x10, #(MAX_PROMPT_TOKENS * 4)
        madd    x0, x21, x9, x10
        cbz     x25, 3f
        add     x0, x0, x22, lsl #1
        add     x0, x0, x23
3:      bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    7f
        mov     x9, #0
4:      add     x10, x24, x9, lsl #4
        stp     x0, xzr, [x10, #TK_SLOT]
        add     x0, x0, x21
        add     x9, x9, #1
        cmp     x9, #SRV_SLOTS
        b.lo    4b
        str     x0, [x24, #TK_TOKS]
        add     x0, x0, #(MAX_PROMPT_TOKENS * 4)
        cbnz    x25, 5f
        ldr     x9, [x20, #CTX_BUF_K_CACHE]
        ldr     x10, [x20, #CTX_BUF_V_CACHE]
        ADR_L   x11, qsa_k0
        ldr     x11, [x11]
        ADR_L   x12, tk_qkb
        str     x11, [x12]
        b       6f
5:      mov     x9, x0
        add     x10, x9, x22
        add     x11, x10, x22
6:      stp     x9, x10, [x24, #TK_K]
        str     x11, [x24, #TK_QK]
        add     x24, x24, #TK_SZ
        add     x25, x25, #1
        cmp     x25, x19
        b.lo    2b
7:      ADR_L   x9, tk_n
        str     x25, [x9]
        cbz     x25, 9f                         // no memory: every prompt from 0
        ADR_L   x0, tk_rec
        ADR_L   x9, tk_cur
        str     x0, [x9]
        ADR_L   x1, tk_here
        bl      tk_copy
9:      mov     x0, x25
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// const talk *talk_find(uint64 number x0) -> x0: that talk's record (the one in
// place: tk_here), or 0. Leaf, x1-x3, x9.
talk_find:
        cbz     x0, 4f
        ADR_L   x1, tk_here
        ldr     x9, [x1, #TK_NO]
        cmp     x9, x0
        b.eq    5f
        ADR_L   x2, tk_cur
        ldr     x2, [x2]
        ADR_L   x1, tk_rec
        ADR_L   x3, tk_n
        ldr     x3, [x3]
1:      cbz     x3, 4f
        cmp     x1, x2                          // (its record is an old one)
        b.eq    2f
        ldr     x9, [x1, #TK_NO]
        cmp     x9, x0
        b.eq    5f
2:      add     x1, x1, #TK_SZ
        sub     x3, x3, #1
        b       1b
4:      mov     x1, #0
5:      mov     x0, x1
        ret

        .macro  TK_HELD to, rec, t              // the snapshots that a talk has
        mov     \to, #0
        .irp    slot, SLOT_LAST, SLOT_PREV, SLOT_SYS
        ldr     \t, [\rec, #(TK_SLOT + 16 * \slot + 8)]
        cmp     \t, #0
        cinc    \to, \to, ne
        .endr
        .endm

// talk_held(void) -> x0: how many talks there are, x1: the tokens that they have,
// x2: their snapshots, x3: how many the last talk_pick has given up. Leaf, x9-x14.
talk_held:
        mov     x0, #0
        mov     x1, #0
        mov     x2, #0
        ADR_L   x9, tk_rec
        ADR_L   x10, tk_n
        ldr     x10, [x10]
        ADR_L   x11, tk_cur
        ldr     x11, [x11]
1:      cbz     x10, 3f
        mov     x12, x9
        cmp     x9, x11                         // (its record is an old one)
        b.ne    2f
        ADR_L   x12, tk_here
2:      ldr     x13, [x12, #TK_NO]
        cmp     x13, #0
        cinc    x0, x0, ne
        ldr     x13, [x12, #TK_ALL]
        add     x1, x1, x13
        TK_HELD x13, x12, x14
        add     x2, x2, x13
        add     x9, x9, #TK_SZ
        sub     x10, x10, #1
        b       1b
3:      ADR_L   x3, tk_gone
        ldr     x3, [x3]
        ret

        .macro  TK_STATE off, slot              // the state after the tokens at \off
        ldr     x12, [x26, #(\off)]             // of the talk x26: no more than the x0
        cmp     x12, x0                         // in common, less than x15, more than
        ccmp    x15, x12, #0, ls                // the best so far (x10, its slot x11)?
        ccmp    x12, x10, #0, hi
        mov     x13, #\slot
        csel    x10, x12, x10, hi
        csel    x11, x13, x11, hi
        .endm

        .macro  TK_STATES                       // the best of them all: x10 (0: none),
        ADR_L   x15, srv_same                   // x11. After less than the prompt's
        ldr     x15, [x15]                      // tokens, or all (main.s: srv_same)
        add     x15, x15, x23
        mov     x10, #0
        mov     x11, #0
        TK_STATE TK_SLOT + 16 * SLOT_SYS + 8, SLOT_SYS
        TK_STATE TK_SLOT + 16 * SLOT_PREV + 8, SLOT_PREV
        TK_STATE TK_SLOT + 16 * SLOT_LAST + 8, SLOT_LAST
        TK_STATE TK_LIVE, SLOT_LAST
        .endm

// void talk_pick(uint64 flags x0, uint64 most x1): --serve, v6 and v7, before
// srv_reuse: the talk that the prompt (x23 tokens in CTX_BUF_PROMPT, with an answer
// of at most x1) goes on, or a new one, is in place, with the state it starts from;
// tk_common: the most tokens that it has in common with any. Of the request's flags
// bit 14: a new talk, like none before it; bit SRV_PART: a part of a question.
// x23-x25 as in main.
talk_pick:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x26, x27, [sp, #48]
        ADR_L   x9, tk_common
        str     xzr, [x9]
        ADR_L   x9, tk_n
        ldr     x27, [x9]
        cbz     x27, 9f
        str     x0, [sp, #64]
        add     x1, x1, x23
        ldr     x9, [x25, #CTX_MAX_SEQ]
        cmp     x1, x9
        csel    x1, x1, x9, lo
        ADR_L   x9, tk_need
        str     x1, [x9]
        ADR_L   x9, tk_gone
        str     xzr, [x9]
        ADR_L   x9, tk_clock
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        ADR_L   x0, tk_here                     // the one in place as it is now
        ADR_L   x1, tk_cur
        ldr     x1, [x1]
        bl      tk_copy
        mov     x19, #0                         // the talk with the state after the
        mov     x20, #0                         // most tokens, how many, its slot,
        mov     x21, #0                         // what the talk has in common
        mov     x8, #0
        mov     x22, #0                         // the most in common with any
        mov     x16, #0                         // the one whose last question it has
        mov     x17, #0                         // and has the most in common with
        ADR_L   x26, tk_rec
1:      ldr     x9, [x26, #TK_NO]
        cbz     x9, 3f
        bl      tk_alike
        str     x0, [x26, #TK_COMMON]
        ADR_L   x9, tk_cur                      // (tk_park copies the one in place
        ldr     x9, [x9]                        // over its record)
        cmp     x9, x26
        b.ne    11f
        ADR_L   x9, tk_here
        str     x0, [x9, #TK_COMMON]
11:     ldr     x9, [sp, #64]
        tbnz    x9, #14, 3f
        ldr     x9, [x26, #TK_ALL]
        ldr     x10, [x26, #TK_ASKED]
        cmp     x10, x9                         // (as far as it was read)
        csel    x10, x10, x9, lo
        sub     x9, x9, x0                      // while it is typed: what is lost
        ldr     x11, [x26, #TK_PART]
        cmp     x11, #0
        csel    x9, x9, xzr, ne
        cmp     x9, #TK_FEW
        ccmp    x0, x10, #0, lo
        b.lo    2f
        ldr     x9, [x26, #TK_USED]             // of two the one used last
        add     x9, x9, x0, lsl #24
        cmp     x9, x17
        csel    x16, x26, x16, hi
        csel    x17, x9, x17, hi
2:      cmp     x0, x22
        csel    x22, x0, x22, hi
        TK_STATES
        cbz     x10, 3f
        cmp     x10, x20                        // of two after as many tokens the one
        ccmp    x0, x8, #0, eq                  // that has more in common
        ccmp    x10, x20, #2, ls
        b.ls    3f
        mov     x19, x26
        mov     x20, x10
        mov     x21, x11
        mov     x8, x0
3:      add     x26, x26, #TK_SZ
        subs    x27, x27, #1
        b.ne    1b
        ADR_L   x9, tk_common
        str     x22, [x9]
        mov     x26, x16                        // x26: where the prompt is run
        ldr     x9, [sp, #64]
        tbnz    x9, #14, 5f                     // (x26 and x20 are 0)
        str     x17, [sp, #72]
        mov     x0, x20
        bl      tf_want
        ldr     x17, [sp, #72]
        cbz     x0, 12f
        mov     x19, #0                         // a file has a state further on:
        mov     x20, #0                         // a new talk begins with it
        mov     x21, #0
        b       5f
12:     cbz     x26, 5f
        lsr     x0, x17, #24                    // (its tokens in common)
        TK_STATES                               // from a state of its own, when that
        cmp     x10, x20                        // is as far on
        csel    x19, x26, x19, eq
        csel    x21, x11, x21, eq
        b.eq    6f
        cmp     x0, x20                         // else from another one's, when it
        b.lo    5f                              // has the rows up to there (its
        ldr     x9, [x26, #TK_ALL]              // answer's last token has none yet)
        cmp     x20, x9
        b.lo    6f
5:      mov     x0, #0                          // a new one: in a free place, or in
        mov     x1, #0                          // that of the talk worth the least
        mov     x2, #1
        bl      tk_least
        mov     x26, x0
        cmp     x26, x19
        b.eq    51f
        bl      tk_leave
        mov     x0, x26
        mov     x1, x19
        bl      tk_fit
        cbnz    x0, 51f
        cmp     x19, #0                         // no room beside the one that has
        csel    x26, x19, x26, ne               // the state: in its place
51:     ADR_L   x9, tk_last                     // its number: 1 .. 2^24 - 1
        ldr     x27, [x9]
        add     x27, x27, #1
        and     x27, x27, #0xffffff
        cmp     x27, #0
        cinc    x27, x27, eq
        str     x27, [x9]
        cmp     x26, x19
        b.ne    52f
        mov     x0, x26                         // (from that state on)
        bl      tk_rise
        str     x27, [x26, #TK_NO]
        b       6f
52:     ldr     x9, [x26, #TK_NO]
        cbz     x9, 53f
        mov     x0, x26
        bl      tk_give_up
53:     str     x27, [x26, #TK_NO]
        ADR_L   x9, tf_use
        ldr     x9, [x9]
        cbnz    x9, 54f
        cbz     x20, 7f
        bl      tk_fork
        b       62f
54:     bl      tf_load                         // x20: its tokens, 0 when it is damaged
        b       7f
6:      bl      tk_leave
        cbz     x20, 7f
        cmp     x19, x26
        b.eq    7f
62:     mov     x0, x19                         // the state of another one
        mov     x1, x26
        mov     x2, x21
        bl      tk_take
7:      mov     x0, x26                         // its rows after the state: they are
        mov     x1, x20                         // written anew, as far as the prompt
        bl      tk_rows_back                    // is read
        mov     x0, x26
        mov     x1, #0
        bl      tk_fit
        ldr     x0, [sp, #64]
        bl      tk_asked
        str     x15, [x26, #TK_ASKED]
        ADR_L   x9, tk_level
        ldr     x9, [x9]
        ADR_L   x10, tk_clock
        ldr     x10, [x10]
        stp     x9, x10, [x26, #TK_LEVEL]
        mov     x0, x26
        ADR_L   x9, tk_cur
        ldr     x9, [x9]
        cmp     x9, x26
        b.eq    8f
        bl      tk_go
        b       9f
8:      ADR_L   x1, tk_here                     // in place already
        bl      tk_copy
9:      ldp     x26, x27, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// tk_asked(uint64 flags x0) -> x15: the prompt's tokens that the next one has to
// begin with to go on from it: up to the end of its last turn of a user
// (<|im_start|>user .. <|im_end|>), of a part of a question (bit SRV_PART) that
// turn's first two; without such a turn, or such an end, all. Leaf, x0, x1, x9-x14;
// x23, x25 as in main.
tk_asked:
        ldr     x10, [x25, #CTX_BUF_PROMPT]
        ADR_L   x11, g_chat
        ldp     w12, w13, [x11]
        ldr     w14, [x11, #16]
        ubfx    x11, x0, #SRV_PART, #1
        mov     x15, x23
        sub     x9, x23, #1
1:      cbz     x9, 3f
        sub     x9, x9, #1
        add     x1, x10, x9, lsl #2
        ldp     w0, w1, [x1]
        cmp     w0, w12
        ccmp    w1, w14, #0, eq
        b.ne    1b
        add     x9, x9, #2
        cbnz    x11, 4f
2:      cmp     x9, x23
        b.hs    3f
        ldr     w0, [x10, x9, lsl #2]
        add     x9, x9, #1
        cmp     w0, w13
        b.ne    2b
4:      mov     x15, x9
3:      ret

// a talk's record from x0 to x1. Leaf, x9-x11.
tk_copy:
        mov     x9, #(TK_SZ / 16)
1:      ldp     x10, x11, [x0], #16
        stp     x10, x11, [x1], #16
        subs    x9, x9, #1
        b.ne    1b
        ret

// uint64 tk_alike -> x0: the tokens at the start of the talk x26 that are the
// prompt's too. Leaf, x9-x13; x23, x25 as in main.
tk_alike:
        ldr     x9, [x26, #TK_ALL]
        cmp     x9, x23
        csel    x9, x9, x23, lo
        ldr     x10, [x26, #TK_TOKS]
        ldr     x11, [x25, #CTX_BUF_PROMPT]
// uint64 tk_same: of the x9 tokens at x10 and at x11 the first that are equal
tk_same:
        mov     x0, #0
1:      cmp     x0, x9
        b.hs    2f
        ldr     w12, [x10, x0, lsl #2]
        ldr     w13, [x11, x0, lsl #2]
        cmp     w12, w13
        b.ne    2f
        add     x0, x0, #1
        b       1b
2:      ret

        .macro  TK_WORTH to, rec, t             // a talk's tokens that the prompt of
        ldr     \to, [\rec, #TK_ALL]            // now lacks
        ldr     \t, [\rec, #TK_COMMON]
        sub     \to, \to, \t
        .endm

        .macro  TK_ORDER to, rec, t, u          // and what the talks go by: by that
        TK_WORTH \to, \rec, \t                  // above the level, of two alike the
        ldp     \t, \u, [\rec, #TK_LEVEL]      // one used longer ago first
        add     \t, \t, \to
        add     \to, \u, \t, lsl #24
        .endm

// talk *tk_least(const talk *a x0, const talk *b x1, int what x2) -> x0: the talk
// worth the least, of two the one used longer ago; not a nor b. what 1: a place
// where no talk is before any of them; 2: of those that have a SLOT_PREV beside
// their SLOT_LAST. 0: none. Leaf, x3-x9.
tk_least:
        mov     x3, #0
        mov     x4, #0
        ADR_L   x5, tk_rec
        ADR_L   x6, tk_n
        ldr     x6, [x6]
1:      cbz     x6, 5f
        cmp     x5, x0
        ccmp    x5, x1, #4, ne
        b.eq    3f
        ldr     x7, [x5, #TK_NO]
        cbz     x7, 4f
        cmp     x2, #2
        b.ne    2f
        ldr     x7, [x5, #(TK_SLOT + 16 * SLOT_PREV + 8)]
        cbz     x7, 3f
        ldr     x7, [x5, #(TK_SLOT + 16 * SLOT_LAST + 8)]
        cbz     x7, 3f
2:      TK_ORDER x9, x5, x7, x8
        cmp     x3, #0
        ccmp    x9, x4, #0, ne                  // (the first one: lo)
        b.hs    3f
        mov     x3, x5
        mov     x4, x9
3:      add     x5, x5, #TK_SZ
        sub     x6, x6, #1
        b       1b
4:      cmp     x2, #1
        b.ne    3b
        mov     x3, x5
5:      mov     x0, x3
        ret

// uint64 tk_fit(const talk *a x0, const talk *b x1) -> x0: whether there is room
// (see the top) for the prompt of now in the place a beside the other talks, none
// of them in place. What they hold is given up until it is so. 0: b (0: none) would
// have to go, as there is no room beside it and the talks that go after it, each of
// these with one state of its two; then nothing is given up. x25 as in main.
tk_fit:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADR_L   x9, tk_need
        ldr     x21, [x9]
        ldr     x9, [x25, #CTX_MAX_SEQ]
        ADR_L   x10, tk_n
        ldr     x10, [x10]
        ADR_L   x11, tk_cost
        ldr     x11, [x11, #8]
        madd    x22, x10, x11, x9               // the room
        cbz     x20, 1f
        TK_ORDER x4, x20, x5, x6
        mov     x0, x21
        ADR_L   x9, tk_rec
6:      cmp     x9, x19
        b.eq    8f
        TK_HELD x12, x9, x13
        cmp     x9, x20
        b.eq    7f
        TK_ORDER x5, x9, x6, x7
        cmp     x5, x4
        b.lo    8f                              // (it goes before b)
        ldr     x13, [x9, #(TK_SLOT + 16 * SLOT_PREV + 8)]
        ldr     x14, [x9, #(TK_SLOT + 16 * SLOT_LAST + 8)]
        cmp     x13, #0
        ccmp    x14, #0, #4, ne
        cset    x13, ne
        sub     x12, x12, x13
7:      ldr     x13, [x9, #TK_ALL]
        madd    x13, x12, x11, x13
        add     x0, x0, x13
8:      add     x9, x9, #TK_SZ
        subs    x10, x10, #1
        b.ne    6b
        cmp     x0, x22
        mov     x0, #0
        b.hi    9f
1:      mov     x0, x21
        ADR_L   x9, tk_rec
        ADR_L   x10, tk_n
        ldr     x10, [x10]
        ADR_L   x11, tk_cost
        ldr     x11, [x11, #8]
2:      cmp     x9, x19
        b.eq    3f
        TK_HELD x12, x9, x13
        ldr     x13, [x9, #TK_ALL]
        madd    x13, x12, x11, x13
        add     x0, x0, x13
3:      add     x9, x9, #TK_SZ
        subs    x10, x10, #1
        b.ne    2b
        cmp     x0, x22
        mov     x0, #1
        b.ls    9f
        mov     x0, x19
        mov     x1, x20
        mov     x2, #2
        bl      tk_least
        cbz     x0, 4f
        ldp     x9, x10, [x0, #(TK_SLOT + 16 * SLOT_PREV)]
        ldp     x11, x12, [x0, #(TK_SLOT + 16 * SLOT_LAST)]
        ldr     x13, [x0, #(TK_SLOT + 16 * SLOT_SYS + 8)]
        sub     x12, x12, x10                   // run again without SLOT_LAST,
        subs    x13, x10, x13                   // without SLOT_PREV (it may be before
        csel    x13, x13, xzr, hi               // SLOT_SYS)
        cmp     x12, x13
        b.hs    3f
        stp     x9, x10, [x0, #(TK_SLOT + 16 * SLOT_LAST)]
        str     x11, [x0, #(TK_SLOT + 16 * SLOT_PREV)]
3:      str     xzr, [x0, #(TK_SLOT + 16 * SLOT_PREV + 8)]
        b       5f
4:      mov     x0, x19
        mov     x1, #0
        mov     x2, #0
        bl      tk_least
        cbz     x0, 9f
        cmp     x0, x20
        csel    x0, x0, xzr, ne
        b.eq    9f
        bl      tk_give_up
5:      bl      tk_slots_back
        b       1b
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void tk_slots_back(const talk *t x0): the pages of the buffers of a talk's
// snapshots that are none (any more) back to the system. It is not in place.
tk_slots_back:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, #SRV_SLOTS
1:      ldp     x0, x9, [x19], #16              // (TK_SLOT is 0)
        cbnz    x9, 2f
        bl      tk_snap_back
2:      subs    x20, x20, #1
        b.ne    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void tk_snap_back(void *buffer x0): of one
tk_snap_back:
        ADR_L   x9, tk_cost
        ldr     x1, [x9, #16]
        mov     x2, #0
        mov     x3, #1
        b       rows_free_ab

// void tk_rise(const talk *t x0): that talk is given up: the level up to what it is
// worth. Leaf, x9-x11.
tk_rise:
        ldr     x9, [x0, #TK_LEVEL]
        TK_WORTH x10, x0, x11
        add     x9, x9, x10
        ADR_L   x11, tk_level
        ldr     x10, [x11]
        cmp     x9, x10
        csel    x9, x9, x10, hi
        str     x9, [x11]
        ADR_L   x11, tk_gone
        ldr     x9, [x11]
        add     x9, x9, #1
        str     x9, [x11]
        ret

// void tk_leave(void): the talk in place leaves it, when there is one and the
// prompt is not run there (x26 as in talk_pick)
tk_leave:
        ADR_L   x9, tk_cur
        ldr     x9, [x9]
        cbz     x9, 1f
        cmp     x9, x26
        b.ne    tk_park
1:      ret

// void tk_park(void): the talk in place leaves it (tk_cur: 0): the entries of
// the MTP block that it lacks are made, and the streams' rows of each snapshot go
// into it (tk_rows). SLOT_LAST keeps one state of two: the one after the prompt,
// from which the next prompt goes on when it lacks the answer's thoughts, or the
// one after the answer. That is the one that the prompt of now starts from (x19 -
// x21 as in talk_pick), else after an empty <think> block the answer's, else the
// one without which more tokens would be run again. x25 as in main.
tk_park:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, tk_here
        ldr     x9, [x9, #TK_NO]
        cbz     x9, 2f                          // no request yet
        bl      tk_entries
        ADR_L   x9, srv_live_n
        ldr     x1, [x9]
        ADR_L   x9, srv_slot
        ldr     x10, [x9, #(16 * SLOT_LAST + 8)]
        cmp     x1, x10
        b.ls    1f
        cbz     x10, 4f
        ADR_L   x11, tk_cur
        ldr     x11, [x11]
        cmp     x11, x19
        ccmp    x21, #SLOT_LAST, #0, eq
        b.ne    3f
        cmp     x20, x10
        b.eq    1f
        b       4f
3:      ADR_L   x11, srv_toks                   // the prompt's last token
        ldr     x11, [x11]
        add     x11, x11, x10, lsl #2
        ldur    w11, [x11, #-4]
        ADR_L   x12, g_chat
        ldr     w12, [x12, #12]                 // </think>
        cmp     w11, w12
        b.eq    4f
        ldr     x11, [x9, #(16 * SLOT_PREV + 8)]
        ldr     x12, [x9, #(16 * SLOT_SYS + 8)]
        cmp     x11, x12
        csel    x11, x11, x12, hi
        sub     x11, x10, x11                   // the last question's
        sub     x12, x1, x10                    // the answer's
        cmp     x11, x12
        b.hs    1f
4:      mov     x0, #SLOT_LAST
        bl      srv_save_slot
1:      mov     x0, #0
        bl      tk_streams
        ADR_L   x9, srv_live_n
        str     xzr, [x9]
        ADR_L   x0, tk_here
        ADR_L   x1, tk_cur
        ldr     x1, [x1]
        bl      tk_copy
        ADR_L   x0, tk_cur
        ldr     x0, [x0]
        bl      tk_slots_back
2:      ADR_L   x9, tk_cur
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret

// tk_entries: the entries of the MTP block that the talk in place lacks, up to its
// last state's
tk_entries:
        ADR_L   x9, srv_live_n
        ldr     x0, [x9]
        ADR_L   x9, srv_slot
        ldr     x10, [x9, #(16 * SLOT_LAST + 8)]
        cmp     x0, #0
        csel    x0, x0, x10, ne
        b       srv_entries

// void tk_sync(void): the talk in place stays there, and its record and snapshots
// become what those of a talk are that is not in place: with all that a state needs
tk_sync:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, tk_here
        ldr     x9, [x9, #TK_NO]
        cbz     x9, 1f                          // no request yet
        bl      tk_entries
        mov     x0, #0
        bl      tk_streams
        ADR_L   x0, tk_here
        ADR_L   x1, tk_cur
        ldr     x1, [x1]
        bl      tk_copy
1:      ldp     x29, x30, [sp], #16
        ret

// const talk *tk_state(void) -> x0: a talk with the state after the prompt's x23
// tokens, x1: its snapshot's buffer; 0: none has it. After tk_sync; x23, x25 as in
// main.
tk_state:
        stp     x29, x30, [sp, #-48]!
        stp     x26, x27, [sp, #16]
        ADR_L   x26, tk_rec
        ADR_L   x27, tk_n
        ldr     x27, [x27]
1:      cbz     x27, 4f
        ldr     x9, [x26, #TK_NO]
        cbz     x9, 3f
        .irp    slot, SLOT_SYS, SLOT_PREV, SLOT_LAST
        ldp     x1, x9, [x26, #(TK_SLOT + 16 * \slot)]
        cmp     x9, x23
        b.eq    2f
        .endr
        b       3f
2:      str     x1, [sp, #32]
        bl      tk_alike
        ldr     x1, [sp, #32]
        cmp     x0, x23
        mov     x0, x26
        b.eq    5f
3:      add     x26, x26, #TK_SZ
        sub     x27, x27, #1
        b       1b
4:      mov     x0, #0
5:      ldp     x26, x27, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void tk_go(talk *t x0): it comes into place: its record, the caches' pointers,
// and the streams' rows of its snapshots
tk_go:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, tk_cur
        str     x0, [x9]
        ADR_L   x1, tk_here
        bl      tk_copy
        ADR_L   x9, tk_here
        ADR_L   x10, g_ctx
        ldp     x11, x12, [x9, #TK_K]
        str     x11, [x10, #CTX_BUF_K_CACHE]
        str     x12, [x10, #CTX_BUF_V_CACHE]
        ldr     x11, [x9, #TK_QK]               // each layer's keys: from where they
        ADR_L   x12, tk_qkb                     // are now
        ldr     x13, [x12]
        str     x11, [x12]
        sub     x11, x11, x13
        ADR_L   x12, qsa_pk
        ldr     x13, [x10, #CTX_N_ALL]
1:      ldr     x14, [x12]
        cbz     x14, 2f
        add     x14, x14, x11
        str     x14, [x12]
2:      add     x12, x12, #8
        subs    x13, x13, #1
        b.ne    1b
        mov     x0, #1
        bl      tk_streams
        ldp     x29, x30, [sp], #16
        ret

// void tk_streams(int back x0): tk_rows for each snapshot of the talk in place
tk_streams:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, #0
1:      ADR_L   x0, srv_slot
        add     x0, x0, x20, lsl #4
        mov     x1, x19
        bl      tk_rows
        add     x20, x20, #1
        cmp     x20, #SRV_SLOTS
        b.lo    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void tk_rows(const uint64 slot[2] x0, int back x1): v7: the rows of the
// streams (buf_mh) of the last block of tokens before a snapshot, which the MTP
// block's entries are made from again (srv_reuse: mtp_from), into the snapshot,
// or back. They are indexed by position: another talk writes its own there.
tk_rows:
        ldp     x9, x10, [x0]
        cbz     x10, 1f                         // no snapshot
        ADR_L   x11, g_ctx
        ldr     x12, [x11, #CTX_IS_Q4]
        cbz     x12, 1f
        ldr     x12, [x11, #CTX_DIM]
        lsl     x12, x12, #4                    // a token's: HC rows of dim floats
        sub     x13, x10, #1
        and     x13, x13, #~(QSA_B - 1)
        sub     x14, x10, x13
        ldr     x15, [x11, #CTX_BUF_MH]
        madd    x15, x13, x12, x15
        ADR_L   x16, tk_mh
        ldr     x16, [x16]
        add     x9, x9, x16
        cmp     x1, #0
        csel    x0, x15, x9, eq
        csel    x2, x9, x15, eq
        mul     x1, x14, x12
        b       snp_copy
1:      ret

// void tk_take(talk *from x0, talk *to x1, uint64 slot x2): the snapshot in that
// slot of a talk that is not in place becomes the other one's: their buffers
// change places (of the talk in place in tk_here as well, which tk_park copies over
// its record)
tk_take:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x1
        add     x0, x0, x2, lsl #4
        add     x20, x1, x2, lsl #4
        ldp     x9, x10, [x0, #TK_SLOT]
        ldr     x11, [x20, #TK_SLOT]
        stp     x11, xzr, [x0, #TK_SLOT]
        stp     x9, x10, [x20, #TK_SLOT]
        mov     x0, x11
        bl      tk_snap_back
        ADR_L   x9, tk_cur
        ldr     x9, [x9]
        cmp     x9, x19
        b.ne    1f
        sub     x11, x20, x19
        ADR_L   x9, tk_here
        add     x9, x9, x11
        ldp     x10, x11, [x20, #TK_SLOT]
        stp     x10, x11, [x9, #TK_SLOT]
        add     x0, x20, #TK_SLOT
        mov     x1, #1
        bl      tk_rows
1:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// talk *tk_give_up(talk *t x0) -> x0: that talk ends: the level rises to its worth,
// its SLOT_SYS goes to a talk that begins with the same tokens and has none, its
// rows go back to the system
tk_give_up:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        bl      tk_rise
        ADR_L   x9, tk_cur
        ldr     x9, [x9]
        cmp     x9, x19
        b.ne    1f
        add     x0, x19, #(TK_SLOT + 16 * SLOT_SYS) // the one in place
        mov     x1, #0
        bl      tk_rows
        ADR_L   x9, tk_cur
        str     xzr, [x9]
1:      ldr     x20, [x19, #(TK_SLOT + 16 * SLOT_SYS + 8)]
        cbz     x20, 5f
        ADR_L   x21, tk_rec
        ADR_L   x22, tk_n
        ldr     x22, [x22]
2:      ldr     x9, [x21, #TK_NO]
        cbz     x9, 4f
        ldr     x9, [x21, #(TK_SLOT + 16 * SLOT_SYS + 8)] // (nor x19 itself)
        cbnz    x9, 4f
        ldr     x9, [x21, #(TK_SLOT + 16 * SLOT_LAST + 8)] // (its rows go so far)
        cmp     x9, x20
        b.lo    4f
        mov     x9, x20
        ldr     x10, [x19, #TK_TOKS]
        ldr     x11, [x21, #TK_TOKS]
        bl      tk_same
        cmp     x0, x20
        b.ne    4f
        mov     x0, x19
        mov     x1, x21
        mov     x2, #SLOT_SYS
        bl      tk_take
        b       5f
4:      add     x21, x21, #TK_SZ
        subs    x22, x22, #1
        b.ne    2b
5:      mov     x0, x19
        mov     x1, #0
        bl      tk_rows_back
        str     xzr, [x19, #(TK_SLOT + 16 * SLOT_LAST + 8)]
        str     xzr, [x19, #(TK_SLOT + 16 * SLOT_PREV + 8)]
        str     xzr, [x19, #(TK_SLOT + 16 * SLOT_SYS + 8)]
        stp     xzr, xzr, [x19, #TK_LIVE]       // and TK_ALL
        stp     xzr, xzr, [x19, #TK_MFROM]      // and TK_PART
        str     xzr, [x19, #TK_LATER]
        str     xzr, [x19, #TK_NO]
        mov     x0, x19
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void tk_fork(void): the new talk x26 begins like the talk x19 (neither is in
// place) up to a state after x20 tokens: copies of the tokens and of the rows. x25
// as in main.
tk_fork:
        stp     x29, x30, [sp, #-16]!
        str     x20, [x26, #TK_ALL]
        ldr     x9, [x19, #TK_MFROM]            // the MTP block's entries: the last
        sub     x10, x20, #1                    // one has the next token
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [x26, #TK_MFROM]
        ldr     x9, [x19, #TK_TOKS]
        ldr     x10, [x26, #TK_TOKS]
        mov     x11, #0
1:      ldr     w12, [x9, x11, lsl #2]
        str     w12, [x10, x11, lsl #2]
        add     x11, x11, #1
        cmp     x11, x20
        b.lo    1b
        ADR_L   x9, tk_job
        stp     x19, x26, [x9]
        str     x20, [x9, #16]
        ldr     x9, [x25, #CTX_N_ALL]
        ldr     x10, [x25, #CTX_N_KV_HEADS]
        mul     x1, x9, x10
        ADR_L   x0, tk_fork_item
        bl      tp_for
        ldp     x29, x30, [sp], #16
        ret

// void tk_fork_item(uint64 i x0): tk_fork's rows of one kv head of a layer, with
// the first head the keys of the layer's whole blocks
tk_fork_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        bl      tk_place
        tbnz    x0, #63, 2f
        mov     x19, x0
        mov     x20, x2
        ADR_L   x9, tk_job
        ldp     x21, x22, [x9]
        ldr     x23, [x9, #16]
        mul     x3, x23, x1
        ldr     x0, [x21, #TK_K]
        add     x0, x0, x19
        ldr     x2, [x22, #TK_K]
        add     x2, x2, x19
        mov     x1, x3
        bl      snp_copy                        // (x3 kept)
        ldr     x0, [x21, #TK_V]
        add     x0, x0, x19
        ldr     x2, [x22, #TK_V]
        add     x2, x2, x19
        mov     x1, x3
        bl      snp_copy
        tbnz    x20, #63, 2f
        ldr     x0, [x21, #TK_QK]
        add     x0, x0, x20
        ldr     x2, [x22, #TK_QK]
        add     x2, x2, x20
        lsr     x1, x23, #2                     // QSA_B tokens a block
        lsl     x1, x1, #9                      // QSA_D floats
        bl      snp_copy
2:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// tk_place(uint64 i x0): kv head i mod n_kv of layer i / n_kv -> x0: where its
// rows begin in a talk's K cache and in V's, -1: the layer has none (DeltaNet);
// x1: bytes of a row; x2: where the layer's blocks' keys begin in a talk's (with
// its first head and an indexer, else -1). Leaf, x9-x15.
tk_place:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_N_KV_HEADS]
        udiv    x11, x0, x10
        msub    x12, x11, x10, x0
        ldr     x13, [x9, #CTX_LAYERS_PTR]
        ldr     x14, [x9, #CTX_LAYER_STRIDE]
        madd    x13, x11, x14, x13
        ldr     x13, [x13, #D_KIND]
        mov     x0, #-1
        mov     x2, #-1
        ldr     x1, [x9, #CTX_HEAD_DIM]
        lsl     x1, x1, #2
        ADR_L   x14, g_kv16
        ldr     x14, [x14]
        lsr     x1, x1, x14
        cbz     x13, 1f
        ldr     x14, [x9, #CTX_MAX_SEQ]
        mul     x14, x14, x1
        ADR_L   x15, g_kv_off
        ldr     x15, [x15, x11, lsl #3]
        madd    x0, x12, x14, x15
        cbnz    x12, 1f
        ADR_L   x15, qsa_pk
        ldr     x15, [x15, x11, lsl #3]
        cbz     x15, 1f
        ADR_L   x14, tk_qkb
        ldr     x14, [x14]
        sub     x2, x15, x14
1:      ret

// void tk_rows_back(const talk *t x0, uint64 from x1): the pages of its rows from
// that token on back to the system. x25 as in main.
tk_rows_back:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ldr     x21, [x0, #TK_ALL]
        ldr     x9, [x25, #CTX_MAX_SEQ]         // (the last token of an answer that
        cmp     x21, x9                         // filled the cache has no row: the
        csel    x21, x21, x9, lo                // next head's begin there)
        cmp     x21, x1
        b.ls    9f
        mov     x19, x0
        mov     x20, x1
        ldr     x9, [x25, #CTX_N_ALL]
        ldr     x10, [x25, #CTX_N_KV_HEADS]
        mul     x22, x9, x10
1:      sub     x22, x22, #1
        mov     x0, x22
        bl      tk_place
        tbnz    x0, #63, 2f
        mov     x23, x0
        mov     x24, x2
        stp     x1, xzr, [sp, #-16]!
        ldr     x9, [x19, #TK_K]
        add     x0, x9, x23
        mov     x2, x20
        mov     x3, x21
        bl      rows_free_ab
        ldp     x1, x9, [sp], #16
        ldr     x9, [x19, #TK_V]
        add     x0, x9, x23
        mov     x2, x20
        mov     x3, x21
        bl      rows_free_ab
        tbnz    x24, #63, 2f
        ldr     x9, [x19, #TK_QK]
        add     x0, x9, x24
        mov     x1, #(QSA_D * 4)
        add     x2, x20, #(QSA_B - 1)
        lsr     x2, x2, #2                      // blocks of QSA_B tokens
        lsr     x3, x21, #2
        bl      rows_free_ab
2:      cbnz    x22, 1b
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

        .bss
        .balign 16
tk_here:  .skip TK_SZ                           // the talk in place (TK_*):
        .set    srv_slot, tk_here + TK_SLOT     // snapshots of the state, each a buffer
                                                // and its tokens (0: none)
        .set    srv_toks, tk_here + TK_TOKS     // the tokens whose rows the KV cache has:
                                                // the last prompt's, its answer's
        .set    srv_live_n, tk_here + TK_LIVE   // srv_live: the tokens of the state in
                                                // place (0: none)
        .set    srv_all_n, tk_here + TK_ALL     // all of srv_toks
        .set    srv_mfrom, tk_here + TK_MFROM   // the first entry the MTP block lacks
        .set    srv_part, tk_here + TK_PART     // the last prompt was a part of a question
        .set    srv_later, tk_here + TK_LATER   // where the rest of a prompt that ended
                                                // after a part of it is to leave the
                                                // snapshot of SLOT_PREV (0: nowhere)
tk_rec:   .skip TALKS_MAX * TK_SZ               // all of them (that of the one in place
                                                // is as it was when it came there)
tk_n:     .skip 8                               // places
tk_cur:   .skip 8                               // the record of the talk in place
tk_last:  .skip 8                               // the last number given
tk_level: .skip 8                               // see above
tk_clock: .skip 8                               // requests
tk_need:  .skip 8                               // the prompt's tokens and those that
                                                // its answer may have
tk_gone:  .skip 8                               // talks that talk_pick has given up
tk_cost:  .skip 24                              // talk_init: the bytes of a token's
                                                // rows; a snapshot in such tokens; its
                                                // bytes
tk_common: .skip 8                              // talk_pick
tk_mh:    .skip 8                               // where tk_rows' rows are in a snapshot
tk_qkb:   .skip 8                               // the blocks' keys that qsa_pk points to
tk_job:   .skip 24                              // tk_fork: the two talks, the tokens
