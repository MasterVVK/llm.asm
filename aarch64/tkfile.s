// ============================================================================
// tkfile.s — the beginning of a conversation of --serve in a file (v6, v7)
//
// A long text at the beginning of conversations, such as a document in the system
// turn, takes minutes to read, and what was read is gone with the engine, or with
// the talk that had it when other talks took its room (talks.s). On request the
// state after such a text goes into a file (tf_save), and another request names a
// file that its prompt may begin with (tf_want): when no talk has a state as far on,
// the prompt is a new talk that begins with the file's rows (tf_load), bit for bit
// those of the talk that the file was written from. The engine writes nothing of its
// own accord and makes no file: the server (scripts/serve.py, --docs) has made the
// one that it opens.
//
// The file: little-endian, its parts at multiples of 4096 bytes:
//   0       the header (TF_*), its own checksum last; 1024 to 4095: the server's,
//           which the engine does not look at
//   4096    the pieces' checksums, u32 each, with room for TF_MOST
//   20480   the tokens, u32 each
//   then the parts, each in pieces of at most TF_PIECE bytes: the snapshot
//           (q35_snap); in v7 the streams' rows of the last block of tokens before
//           it (tk_rows); then for each layer with a KV cache and each of its kv
//           heads the rows of K, those of V and, with the first head, the keys of
//           the layer's whole blocks. The MTP block has none of the last token,
//           whose entry waits for the next one (main.s: srv_entries): two files of
//           a text are the same bytes
// The checksums are CRC-32, as zlib's. A file that is not whole, or was made with
// other files of the model or another form of the KV cache (tf_ident), or that has
// other tokens than the prompt, is not used: a line on stderr says why, and the text
// is read.
// ============================================================================
        .include "constants.s"
        .arch_extension crc

        .global tf_want, tf_load, tf_save, tf_crc, tf_path, tf_use, tf_did, tf_drafts

        .ifndef TF_PIECE
        .equ TF_PIECE,  (8 << 20)
        .endif
        .equ TF_MOST,   4096
        .equ TF_BADS,   16                      // damaged files that are remembered (2^k)
        .equ TF_SUMS,   4096                    // where the pieces' checksums are
        .equ TF_TOKS,   (TF_SUMS + 4 * TF_MOST) // where the tokens are
        .equ TF_FORM,   1                       // the form of the file and of what is in
                                                // it: another one when q35_snap or the
                                                // rows change
        .equ TF_LOOKS,  256                     // tf_look

        // the header
        .equ TF_MAGIC,  0                       // "ASMTALK1"
        .equ TF_IDENT,  8                       // tf_ident
        .equ TF_N,      16                      // the tokens
        .equ TF_SIZE,   24                      // the bytes of the file
        .equ TF_PIECES, 32
        .equ TF_MFROM,  40                      // the first entry that the MTP block lacks
        .equ TF_TSUM,   48                      // u32, the checksums: the tokens',
        .equ TF_SSUM,   52                      // that of the pieces' checksums,
        .equ TF_HSUM,   56                      // that of the header before it
        .equ TF_HDR,    64

        .equ TF_RD,     0x88800                 // O_RDONLY | O_NOFOLLOW | O_CLOEXEC |
        .equ TF_WR,     0x88801                 // O_NONBLOCK (no waiting for a pipe's
                                                // other end), O_WRONLY | ..
        .equ TF_NOROOM, -28                     // -ENOSPC

        .text

// uint32 tf_crc(const void *p x0, uint64 bytes x1) -> w0: their CRC-32. Leaf, x1,
// x9-x13.
tf_crc:
        mov     w9, #-1
        subs    x1, x1, #32
        b.lo    2f
1:      ldp     x10, x11, [x0], #16
        ldp     x12, x13, [x0], #16
        crc32x  w9, w9, x10
        crc32x  w9, w9, x11
        crc32x  w9, w9, x12
        crc32x  w9, w9, x13
        subs    x1, x1, #32
        b.hs    1b
2:      adds    x1, x1, #32
        b.eq    4f
3:      ldrb    w10, [x0], #1
        crc32b  w9, w9, w10
        subs    x1, x1, #1
        b.ne    3b
4:      mvn     w0, w9
        ret

// int64 tf_io(void *p x0, uint64 bytes x1, uint64 at x2, uint64 call x3) -> x0: 0,
// or -1: so many bytes of the open file from there on, by SYS_pread64 or
// SYS_pwrite64. Leaf, x1-x3, x8-x12.
tf_io:
        ADR_L   x9, tf_fd
        ldr     x9, [x9]
        mov     x10, x0
        mov     x11, x1
        mov     x12, x2
        mov     x8, x3
1:      cbz     x11, 3f
        mov     x0, x9
        mov     x1, x10
        mov     x2, x11
        mov     x3, x12
        svc     #0
        cmn     x0, #4                          // -EINTR
        b.eq    1b
        cmp     x0, #0                          // (0: the file ends before)
        b.le    4f
        add     x10, x10, x0
        add     x12, x12, x0
        sub     x11, x11, x0
        b       1b
3:      mov     x0, #0
        ret
4:      mov     x0, #-1
        ret

// int64 tf_open(const char *path x0, uint64 flags x1) -> x0: tf_fd, or -errno
tf_open:
        mov     x2, x1
        mov     x1, x0
        mov     x0, #AT_FDCWD
        mov     x3, #0
        SYSCALL SYS_openat
        ADR_L   x9, tf_fd
        str     x0, [x9]
        ret

tf_close:
        ADR_L   x9, tf_fd
        ldr     x0, [x9]
        b       sys_close

// tf_mix(const uint64 *p x0, uint64 bytes x1): so many bytes, a multiple of 8, into
// the two checksums w19 and w20. Leaf, x0, x1, x9.
tf_mix:
        cbz     x1, 2f
1:      ldr     x9, [x0], #8
        crc32x  w19, w19, x9
        crc32cx w20, w20, x9
        subs    x1, x1, #8
        b.ne    1b
2:      ret

// tf_look(const void *file x0, uint64 bytes x1): a mapped file into the checksums:
// its size, its first 4096 bytes, 64 at each of TF_LOOKS places all over it
tf_look:
        stp     x29, x30, [sp, #-64]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        mov     x21, x0
        mov     x22, x1
        str     x1, [sp, #48]
        add     x0, sp, #48
        mov     x1, #8
        bl      tf_mix
        mov     x0, x21
        mov     x1, #4096
        cmp     x1, x22
        csel    x1, x1, x22, lo
        and     x1, x1, #~7
        bl      tf_mix
        mov     x9, #TF_LOOKS
        udiv    x23, x22, x9
        and     x23, x23, #~63                  // (0 in a small one)
        mov     x24, #0
        cbz     x23, 2f
1:      madd    x0, x24, x23, x21
        mov     x1, #64
        bl      tf_mix
        add     x24, x24, #1
        cmp     x24, #TF_LOOKS
        b.lo    1b
2:      ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 tf_ident(void) -> x0: what the rows and the states of this engine are made
// with, as two checksums: the form of the file, the shapes of the rows, the model's
// file (with the pages of an overlay in it), the overlay's table, the MTP block's
// file, whether a prompt's entries of that are made (tf_drafts), and the n-gram
// table. Looked at once.
tf_ident:
        ADR_L   x9, tf_id
        ldr     x0, [x9]
        cbnz    x0, 9f
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w19, #-1
        mov     w20, #-1
        ADR_L   x21, g_ctx
        mov     x9, #TF_FORM
        ldr     x10, [x21, #CTX_N_ALL]
        stp     x9, x10, [sp, #48]
        ldr     x9, [x21, #CTX_N_KV_HEADS]
        ldr     x10, [x21, #CTX_HEAD_DIM]
        stp     x9, x10, [sp, #64]
        ADR_L   x9, g_kv16
        ldr     x9, [x9]
        ADR_L   x10, tf_drafts
        ldr     x10, [x10]
        stp     x9, x10, [sp, #80]
        ADR_L   x9, tk_cost
        ldr     x9, [x9, #16]                   // the bytes of a snapshot
        ADR_L   x10, g_ovl_sum
        ldr     x10, [x10]
        stp     x9, x10, [sp, #96]
        add     x0, sp, #48
        mov     x1, #64
        bl      tf_mix
        ldr     x0, [x21, #CTX_MMAP_BASE]
        ldr     x1, [x21, #CTX_MMAP_SIZE]
        bl      tf_look
        ADR_L   x9, mtp_st                      // (its file and size: 0, 0)
        ldp     x0, x1, [x9]
        cbz     x0, 1f
        bl      tf_look
1:      ldr     x0, [x21, #CTX_PLE_TAB]
        cbz     x0, 2f
        ldr     x9, [x21, #CTX_MMAP_BASE]
        ldr     x1, [x9, #HDR7_TSIZE]
        ldr     x9, [x9, #HDR7_TOFF]
        sub     x1, x1, x9
        bl      tf_look
2:      orr     x0, x20, x19, lsl #32
        cmp     x0, #0
        cinc    x0, x0, eq
        ADR_L   x9, tf_id
        str     x0, [x9]
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
9:      ret

// tf_part(void *p x0, uint64 bytes x1): a part of the file in pieces: x22 of them so
// far, x23 where the next one begins. Leaf, x0, x1, x9-x12.
tf_part:
        cbz     x1, 3f
        ADR_L   x9, tf_tab
        mov     x10, #24
        madd    x9, x22, x10, x9
1:      mov     x10, #TF_MOST
        cmp     x22, x10
        b.hs    4f                              // (counted, no more than that)
        mov     x11, #TF_PIECE
        cmp     x1, x11
        csel    x11, x1, x11, lo
        stp     x0, x11, [x9], #16
        str     x23, [x9], #8
4:      mov     x11, #TF_PIECE
        cmp     x1, x11
        csel    x11, x1, x11, lo
        add     x0, x0, x11
        add     x23, x23, x11
        add     x22, x22, #1
        subs    x1, x1, x11
        b.ne    1b
        add     x23, x23, #4095
        and     x23, x23, #~4095
3:      ret

// tf_parts: the pieces of the state after the first x20 tokens of the talk x19, its
// snapshot at x21 -> x0: how many (more than TF_MOST: too many), x1: the bytes of the
// file
tf_parts:
        stp     x29, x30, [sp, #-80]!
        stp     x22, x23, [sp, #16]
        str     x28, [sp, #64]
        stp     x24, x25, [sp, #32]
        stp     x26, x27, [sp, #48]
        ADR_L   x25, g_ctx
        mov     x22, #0
        lsl     x23, x20, #2
        add     x23, x23, #TF_TOKS
        add     x23, x23, #4095
        and     x23, x23, #~4095
        bl      q35_snap_bytes
        mov     x1, x0
        mov     x0, x21
        bl      tf_part
        ldr     x9, [x25, #CTX_IS_Q4]
        cbz     x9, 1f
        ldr     x9, [x25, #CTX_DIM]             // the streams' rows, as tk_rows
        lsl     x9, x9, #4                      // has them
        sub     x10, x20, #1
        and     x10, x10, #~(QSA_B - 1)
        sub     x10, x20, x10
        mul     x1, x10, x9
        ADR_L   x9, tk_mh
        ldr     x9, [x9]
        add     x0, x21, x9
        bl      tf_part
1:      mov     x24, #0
2:      ldr     x9, [x25, #CTX_N_ALL]
        ldr     x10, [x25, #CTX_N_KV_HEADS]
        mul     x9, x9, x10
        cmp     x24, x9
        b.hs    4f
        ldr     x9, [x25, #CTX_N_LAYERS]
        mul     x9, x9, x10
        cmp     x24, x9                         // x28: its rows, in the MTP block one
        cset    x28, hs                         // fewer
        sub     x28, x20, x28
        mov     x0, x24
        bl      tk_place
        tbnz    x0, #63, 3f                     // no KV cache
        mov     x26, x2
        mul     x27, x28, x1
        ldr     x9, [x19, #TK_V]
        add     x9, x9, x0
        str     x9, [sp, #-16]!
        ldr     x9, [x19, #TK_K]
        add     x0, x9, x0
        mov     x1, x27
        bl      tf_part
        ldr     x0, [sp], #16
        mov     x1, x27
        bl      tf_part
        tbnz    x26, #63, 3f
        ldr     x9, [x19, #TK_QK]
        add     x0, x9, x26
        lsr     x1, x28, #2                     // QSA_B tokens a block
        lsl     x1, x1, #9                      // QSA_D floats
        bl      tf_part
3:      add     x24, x24, #1
        b       2b
4:      mov     x0, x22
        mov     x1, x23
        ldp     x26, x27, [sp, #48]
        ldp     x24, x25, [sp, #32]
        ldp     x22, x23, [sp, #16]
        ldr     x28, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

        .macro  TF_AT                           // piece x0: x19 its address, x20 its
        ADR_L   x9, tf_tab                      // bytes, x21 where it is in the file,
        mov     x10, #24                        // x22 its checksum's address
        madd    x9, x0, x10, x9
        ldp     x19, x20, [x9]
        ldr     x21, [x9, #16]
        ADR_L   x22, tf_sums
        add     x22, x22, x0, lsl #2
        .endm

// void tf_put_item(uint64 i x0): that piece into the file, its checksum into tf_sums
tf_put_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        TF_AT
        ADR_L   x9, tf_err                      // (one has failed)
        ldr     x9, [x9]
        cbnz    x9, 9f
        mov     x0, x19
        mov     x1, x20
        bl      tf_crc
        str     w0, [x22]
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, #SYS_pwrite64
        bl      tf_io
        cbz     x0, 9f
        ADR_L   x9, tf_err
        mov     x10, #1
        str     x10, [x9]
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void tf_get_item(uint64 i x0): that piece out of the file, and is it what was
// written? The whole of it is asked for at once: the disk then has one long read
tf_get_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        TF_AT
        ADR_L   x9, tf_err
        ldr     x9, [x9]
        cbnz    x9, 9f
        ADR_L   x9, tf_fd
        ldr     x0, [x9]
        mov     x1, x21
        mov     x2, x20
        mov     x3, #POSIX_FADV_WILLNEED
        SYSCALL SYS_fadvise64
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, #SYS_pread64
        bl      tf_io
        cbnz    x0, 8f
        mov     x0, x19
        mov     x1, x20
        bl      tf_crc
        ldr     w9, [x22]
        cmp     w0, w9
        b.eq    9f
8:      ADR_L   x9, tf_err
        mov     x10, #1
        str     x10, [x9]
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 tf_want(uint64 have x0) -> x0: 1 when the file that the request names
// (tf_path; 0: none) has the state after more of the prompt's first tokens than have,
// those of the best state in memory: so many more that its rows are back sooner than
// they are run (one token for each 64 of the file). talk_pick then makes a new talk
// for it, and tf_load fills that. x23, x25 as in main.
tf_want:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        ADR_L   x9, tf_use                      // and tf_did
        stp     xzr, xzr, [x9]
        ADR_L   x9, tf_path
        ldr     x0, [x9]
        cbz     x0, 9f
        ldr     x1, =TF_RD
        bl      tf_open
        ADR_L   x21, tf_msg_open
        tbnz    x0, #63, 7f
        ADR_L   x22, tf_hdr
        mov     x0, x22
        mov     x1, #TF_HDR
        mov     x2, #0
        mov     x3, #SYS_pread64
        bl      tf_io
        ADR_L   x21, tf_msg_bad
        cbnz    x0, 6f
        mov     x0, x22
        mov     x1, #TF_HSUM
        bl      tf_crc
        ldr     w9, [x22, #TF_HSUM]
        cmp     w9, w0
        b.ne    6f
        ldr     x9, [x22, #TF_MAGIC]
        ldr     x10, =0x314b4c41544d5341        // "ASMTALK1"
        cmp     x9, x10
        b.ne    6f
        cbz     x19, 1f                         // one whose state was damaged when it was
        ldr     x9, [x22, #TF_TSUM]             // read: not again while memory has some of
        bl      tf_bad                          // the prompt (one that is read in parts
        cbnz    x10, 6f                         // would begin anew with each)
1:      bl      tf_ident
        ADR_L   x21, tf_msg_other
        ldr     x9, [x22, #TF_IDENT]
        cmp     x9, x0
        b.ne    6f
        ADR_L   x21, tf_msg_text
        ldr     x20, [x22, #TF_N]               // its tokens: fewer than the prompt's
        sub     x9, x20, #1
        sub     x10, x23, #1
        cmp     x9, x10
        b.hs    6f
        sub     x9, x20, x19
        cmp     x9, x20, lsr #6
        b.le    5f                              // memory has as much
        ADR_L   x21, tf_msg_bad
        ADR_L   x9, tf_fd
        ldr     x0, [x9]
        bl      sys_fstat_size
        ldr     x9, [x22, #TF_SIZE]
        cmp     x0, x9
        b.ne    6f
        ldr     x1, [x22, #TF_PIECES]
        cmp     x1, #TF_MOST
        b.hi    6f
        lsl     x1, x1, #2
        ADR_L   x0, tf_sums
        mov     x2, #TF_SUMS
        mov     x3, #SYS_pread64
        bl      tf_io
        cbnz    x0, 6f
        ADR_L   x0, tf_sums
        ldr     x1, [x22, #TF_PIECES]
        lsl     x1, x1, #2
        bl      tf_crc
        ldr     w9, [x22, #TF_SSUM]
        cmp     w0, w9
        b.ne    6f
        ADR_L   x0, tf_toks
        lsl     x1, x20, #2                     // (fewer than MAX_PROMPT_TOKENS)
        ldr     x2, =TF_TOKS
        mov     x3, #SYS_pread64
        bl      tf_io
        cbnz    x0, 6f
        ADR_L   x0, tf_toks
        lsl     x1, x20, #2
        bl      tf_crc
        ldr     w9, [x22, #TF_TSUM]
        cmp     w0, w9
        b.ne    6f
        ADR_L   x21, tf_msg_text
        ADR_L   x9, tf_toks
        ldr     x10, [x25, #CTX_BUF_PROMPT]
        mov     x11, #0
1:      ldr     w12, [x9, x11, lsl #2]
        ldr     w13, [x10, x11, lsl #2]
        cmp     w12, w13
        b.ne    6f
        add     x11, x11, #1
        cmp     x11, x20
        b.lo    1b
        mov     x0, #1
        ADR_L   x9, tf_use
        str     x0, [x9]
        b       9f
5:      ADR_L   x9, tf_did
        mov     x10, #2
        str     x10, [x9]
        b       61f
6:      mov     x0, x21
        bl      tf_not
61:     bl      tf_close
        b       8f
7:      mov     x0, x21
        bl      tf_not
8:      mov     x0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void tf_not(const char *why x0): the file is not used: tf_did, and a line
tf_not:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        ADR_L   x9, tf_did
        mov     x10, #3
        str     x10, [x9]
        mov     x0, #2
        ADR_L   x1, tf_msg
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, tf_path
        ldr     x1, [x9]
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_cstr
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 tf_load(void) -> x20: the new talk x26 (free, not in place, its number set)
// begins as the file does that tf_want has found: its tokens and rows, and SLOT_SYS,
// where the conversations that begin with one text start (main.s: srv_reuse); so many
// tokens, or 0 when the file turns out to be damaged: a talk without any. x25 as in
// main.
tf_load:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        bl      sys_clock_ns
        str     x0, [sp, #48]
        ADR_L   x22, tf_hdr
        ldr     x20, [x22, #TF_N]
        mov     x19, x26
        ldr     x21, [x26, #(TK_SLOT + 16 * SLOT_SYS)]
        bl      tf_parts
        ADR_L   x23, tf_err
        mov     x9, #1
        str     x9, [x23]
        ldr     x9, [x22, #TF_PIECES]
        ldr     x10, [x22, #TF_SIZE]
        cmp     x0, x9
        ccmp    x1, x10, #0, eq
        b.ne    1f
        str     xzr, [x23]
        mov     x1, x0
        ADR_L   x0, tf_get_item
        bl      tp_for
1:      bl      tf_close
        ADR_L   x9, tf_use
        str     xzr, [x9]
        str     x20, [x26, #TK_ALL]
        ldr     x9, [x23]
        cbnz    x9, 5f
        str     x20, [x26, #(TK_SLOT + 16 * SLOT_SYS + 8)]
        ldr     x9, [x22, #TF_MFROM]            // (as in tk_fork)
        sub     x10, x20, #1
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [x26, #TK_MFROM]
        ADR_L   x9, tf_toks
        ldr     x10, [x26, #TK_TOKS]
        mov     x11, #0
2:      ldr     w12, [x9, x11, lsl #2]
        str     w12, [x10, x11, lsl #2]
        add     x11, x11, #1
        cmp     x11, x20
        b.lo    2b
        add     x0, x26, #(TK_SLOT + 16 * SLOT_SYS)
        mov     x1, #1                          // the streams' rows to where the MTP
        bl      tk_rows                         // block looks for them (tk_go does it
        ADR_L   x9, tf_did                      // too, but not for the only talk)
        mov     x10, #1
        str     x10, [x9]
        ldr     x9, [x22, #TF_TSUM]
        bl      tf_good
        mov     x0, #2                          // "kept text: n tokens from .. in .. s"
        ADR_L   x1, tf_msg
        bl      write_cstr
        mov     x0, #2
        mov     x1, x20
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, tf_msg_from
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, tf_path
        ldr     x1, [x9]
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, tf_msg_in
        bl      write_cstr
        bl      sys_clock_ns
        ldr     x9, [sp, #48]
        sub     x0, x0, x9
        ucvtf   d0, x0
        ldr     d1, =0x3e112e0be826d695         // 1e-9
        fmul    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, tf_msg_s
        bl      write_cstr
        b       9f
5:      ldr     x9, [x22, #TF_TSUM]             // nothing of it stays, but which one it
        bl      tf_bad                          // is, for tf_want
        cbnz    x10, 6f
        ADR_L   x11, tf_badf
        ldr     x12, [x11, #(8 * TF_BADS)]
        str     x9, [x11, x12, lsl #3]
        add     x12, x12, #1
        and     x12, x12, #(TF_BADS - 1)
        str     x12, [x11, #(8 * TF_BADS)]
6:      mov     x0, x26
        mov     x1, #0
        bl      tk_rows_back
        mov     x0, x21
        bl      tk_snap_back
        str     xzr, [x26, #TK_ALL]
        mov     x20, #0
        ADR_L   x0, tf_msg_bad
        bl      tf_not
9:      ldp     x22, x23, [sp, #32]
        ldp     x19, x21, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// tf_bad: x9 a file's TF_TSUM and TF_SSUM -> x10: their place in tf_badf, 0: they
// are not there. Leaf, x11, x12 too.
tf_bad:
        ADR_L   x11, tf_badf
        add     x12, x11, #(8 * TF_BADS)
        cbz     x9, 2f                          // (an empty place)
1:      ldr     x10, [x11], #8
        cmp     x10, x9
        b.eq    3f
        cmp     x11, x12
        b.lo    1b
2:      mov     x10, #0
        ret
3:      sub     x10, x11, #8
        ret

// tf_good: the file with these is whole (x9, x10 to x12 as tf_bad)
tf_good:
        stp     x29, x30, [sp, #-16]!
        bl      tf_bad
        cbz     x10, 1f
        str     xzr, [x10]
1:      ldp     x29, x30, [sp], #16
        ret

// uint64 tf_save(uint64 most x0) -> x0: the state after the prompt's x23 tokens, which
// a talk has, into the file at tf_path (it is there, and empty): 0, or what an error
// frame says (main.s): 4 no talk has it, 6 the file cannot be written, 7 it would
// have more than most MiB (0: any). x23, x25 as in main.
tf_save:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x26, [sp, #48]
        mov     x9, #4
        stp     x0, x9, [sp, #64]               // most, what is returned
        ADR_L   x9, tf_path
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, tk_n
        ldr     x9, [x9]
        cbz     x9, 9f
        bl      tk_sync
        bl      tk_state
        cbz     x0, 9f
        mov     x19, x0
        mov     x21, x1
        mov     x20, x23
        bl      tf_parts
        mov     x9, #7
        str     x9, [sp, #72]
        mov     x26, x0                         // the pieces
        cmp     x26, #TF_MOST
        b.hi    9f
        ldr     x9, [sp, #64]
        mov     x10, #0xfffff
        add     x10, x10, x1
        lsr     x10, x10, #20
        cmp     x9, #0
        ccmp    x10, x9, #0, ne
        b.hi    9f
        ADR_L   x22, tf_hdr
        ldr     x9, =0x314b4c41544d5341         // "ASMTALK1"
        str     x9, [x22, #TF_MAGIC]
        stp     x20, x1, [x22, #TF_N]           // and TF_SIZE
        str     x26, [x22, #TF_PIECES]
        ldr     x9, [x19, #TK_MFROM]
        sub     x10, x20, #1
        cmp     x9, x10
        csel    x9, x9, x10, lo
        str     x9, [x22, #TF_MFROM]
        str     xzr, [x22, #TF_HSUM]
        bl      tf_ident
        str     x0, [x22, #TF_IDENT]
        mov     x9, #6
        str     x9, [sp, #72]
        ADR_L   x9, tf_path
        ldr     x0, [x9]
        ldr     x1, =TF_WR
        bl      tf_open
        tbnz    x0, #63, 9f
        ldr     x1, [x22, #TF_SIZE]             // its size, and its room on the disk,
        SYSCALL SYS_ftruncate                   // all at once (where a file system does
        ADR_L   x9, tf_fd                       // not know that: as it is written)
        ldr     x0, [x9]
        mov     x1, #0
        mov     x2, #0
        ldr     x3, [x22, #TF_SIZE]
        SYSCALL SYS_fallocate
        cmn     x0, #-(TF_NOROOM)
        b.eq    8f
        ADR_L   x9, tf_err
        str     xzr, [x9]
        ADR_L   x0, tf_put_item
        mov     x1, x26
        bl      tp_for
        ADR_L   x9, tf_err
        ldr     x9, [x9]
        cbnz    x9, 8f
        ldr     x0, [x19, #TK_TOKS]
        lsl     x1, x20, #2
        bl      tf_crc
        str     w0, [x22, #TF_TSUM]
        ldr     x0, [x19, #TK_TOKS]
        lsl     x1, x20, #2
        ldr     x2, =TF_TOKS
        mov     x3, #SYS_pwrite64
        bl      tf_io
        cbnz    x0, 8f
        ADR_L   x0, tf_sums
        lsl     x1, x26, #2
        bl      tf_crc
        str     w0, [x22, #TF_SSUM]
        ADR_L   x0, tf_sums
        lsl     x1, x26, #2
        mov     x2, #TF_SUMS
        mov     x3, #SYS_pwrite64
        bl      tf_io
        cbnz    x0, 8f
        mov     x0, x22
        mov     x1, #TF_HSUM
        bl      tf_crc
        str     w0, [x22, #TF_HSUM]
        mov     x0, x22
        mov     x1, #TF_HDR
        mov     x2, #0
        mov     x3, #SYS_pwrite64
        bl      tf_io
        cbnz    x0, 8f
        str     xzr, [sp, #72]
        ldr     x9, [x22, #TF_TSUM]             // (it may be a damaged one, whole again)
        bl      tf_good
8:      bl      tf_close
9:      ldr     x0, [sp, #72]
        ldr     x26, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

        .section .rodata
tf_msg:       .asciz "kept text: "
tf_msg_from:  .asciz " tokens from "
tf_msg_in:    .asciz " in "
tf_msg_s:     .asciz " s\n"
tf_msg_open:  .asciz " cannot be opened, the text is read\n"
tf_msg_bad:   .asciz " is damaged, the text is read\n"
tf_msg_other: .asciz " was made with another model, overlay, MTP block or --kv, or without its drafts, the text is read\n"
tf_msg_text:  .asciz " has another text, the prompt is read\n"

        .bss
        .balign 16
tf_path:  .skip 8                               // the file that the request names (0: none)
tf_drafts: .skip 8                              // 1: --mtp-spec or --mtp-stats
tf_id:    .skip 8                               // tf_ident (0: not known yet)
tf_use:   .skip 8                               // 1: tf_want has found it fit for the prompt
tf_did:   .skip 8                               // 0: none named, 1: the prompt began with it,
                                                // 2: memory had as much, 3: not fit
tf_fd:    .skip 8
tf_err:   .skip 8                               // 1: a piece could not be written, or is not
                                                // what was written
tf_badf:  .skip (8 * TF_BADS)                   // the checksums (TF_TSUM, TF_SSUM) of files
                                                // that had such a piece (0: none), and
          .skip 8                               // the place of the next one
tf_hdr:   .skip TF_HDR
tf_sums:  .skip (4 * TF_MOST)
tf_tab:   .skip (24 * TF_MOST)                  // the pieces: address, bytes, where in the file
tf_toks:  .skip (4 * MAX_PROMPT_TOKENS)
