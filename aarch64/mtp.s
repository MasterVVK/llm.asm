// ============================================================================
// mtp.s — Qwen4's MTP block (scripts/export_gguf_q4_mtp.py) as one more layer
//
// With --mtp FILE the block becomes layer n_layers of the model: its v6 and
// v7 descriptors and its expert table entry follow copies of the file's
// (memory of their own), their offsets rebased so that the mapping's base plus
// an offset lands in the MTP file (its F32 tensors) and, plus g_mm_delta, in
// its repacked copy (the Q8_0 matrices and the experts), as for the trunk's
// layers. The layer then runs as any attention layer of the trunk, with a KV
// slot and QSA state of its own (CTX_N_ALL); the trunk's passes keep to
// layers 0 .. n_layers - 1.
//
// mtp_step(next, pos, logits) drafts the token after next: from the trunk's
// four streams after its last layer at pos (buf_h), hnorm is one RMS norm
// over all of them and enorm the norm of next's embedding; each stream s
// becomes eh_proj . [enorm ; hnorm_s]; the block runs at position pos
// (transformer_forward on that layer alone: its KV entry for pos), then its
// head mixer and the trunk's LM head (buf_logits). Every position needs its
// entry, the prompt's too (mtp_prefill): entry i is made of the trunk's
// streams at i and the token at i + 1, as llama.cpp's graph_mtp.
// ============================================================================
        .include "constants.s"

        .equ MH_DIM, 8                          // the MTP file's header
        .equ MH_HC, 12
        .equ MH_LR, 16
        .equ MH_NEXP, 20
        .equ MH_NUSED, 24
        .equ MH_EXPDIM, 28
        .equ MH_HEADS, 32
        .equ MH_KV, 36
        .equ MH_HD, 40
        .equ MH_SH, 44
        .equ MH_VOCAB, 48
        .equ MH_FLAGS, 52
        .equ MH_DESC, 56
        .equ MH_DESC7, 64
        .equ MH_TAB, 72
        .equ MH_EH, 80
        .equ MH_ENORM, 88
        .equ MH_HNORM, 96
        .equ MH_FNORM, 104
        .equ MH_FDOWN, 112
        .equ MH_FUP, 120
        .equ MH_SIZE, 128
        .equ MTP_HDR, 256
        .equ DESC_BYTES, 128                    // 16 u64, v6 and v7

        .equ MS_BASE, 0                         // mtp_st: the file's mapping, its
        .equ MS_SIZE, 8                         // size, hnorm and enorm (F32),
        .equ MS_HNORM, 16                       // eh_proj (an offset from the
        .equ MS_ENORM, 24                       // model's mapping, as the
        .equ MS_EH, 32                          // descriptors'), the head mixer
        .equ MS_FIN, 40                         // (3 such offsets: q4_mix)
        .equ MS_SZ, 64

        .text
        .global mtp_open, mtp_repack, mtp_step, mtp_prefill, g_mtp_path, mtp_on
        .global tf_first, tf_end, tf_mode, tf_fin, mtp_drafts, mtp_hits, mtp_draft
        .global mtp_copy, mtp_trunk_next, mtp_draft_from, mtp_trunk_next2

        .macro  MCHK off, ctxf                  // the header's u32 at off = the
        ldr     w9, [x20, #\off]                // model's field, else 7f
        ldr     x10, [x19, #\ctxf]
        cmp     x9, x10
        b.ne    7f
        .endm

// int64 mtp_open(void) -> 0, or -1: the MTP file at g_mtp_path mapped,
// checked against the model (model_init: after the validation of the file,
// with the dims, the descriptors and the expert table known; before the
// buffers of the layers), and appended to copies of the descriptors and of
// the expert table as layer n_layers; CTX_N_ALL = n_layers + 1.
mtp_open:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, g_ctx
        ADR_L   x9, g_mtp_path
        ldr     x0, [x9]
        bl      sys_open_ro
        cmp     x0, #0
        b.lt    9f
        mov     x22, x0                         // fd
        bl      sys_fstat_size
        mov     x21, x0                         // size
        cmp     x21, #MTP_HDR
        b.lt    8f
        mov     x0, x21
        mov     x1, x22
        bl      sys_mmap_file
        mov     x20, x0
        mov     x0, x22
        bl      sys_close
        cmn     x20, #4096
        b.hi    9f
        ldr     w9, [x20]                       // "AMTP", version 1
        movz    w10, #0x4D41
        movk    w10, #0x5054, lsl #16
        cmp     w9, w10
        b.ne    7f
        ldr     w9, [x20, #4]
        cmp     w9, #1
        b.ne    7f
        MCHK    MH_DIM, CTX_DIM
        MCHK    MH_LR, CTX_HC_LR
        MCHK    MH_NEXP, CTX_N_EXP
        MCHK    MH_NUSED, CTX_N_USED
        MCHK    MH_EXPDIM, CTX_EXP_DIM
        MCHK    MH_HEADS, CTX_N_HEADS
        MCHK    MH_KV, CTX_N_KV_HEADS
        MCHK    MH_HD, CTX_HEAD_DIM
        MCHK    MH_SH, CTX_SH_DIM
        MCHK    MH_VOCAB, CTX_VOCAB_SIZE
        ldr     w9, [x20, #MH_HC]
        cmp     w9, #HC
        b.ne    7f
        ldr     w9, [x20, #MH_FLAGS]            // an indexer as the trunk's
        ldr     x10, [x19, #CTX_Q4F]
        eor     x9, x9, x10
        tst     x9, #Q4F_QSA
        b.ne    7f
        ldr     x9, [x20, #MH_SIZE]
        cmp     x9, x21
        b.ne    7f
        // the descriptors and the table entry inside the file, and every
        // offset they hold (and the head's) 64-byte aligned and inside
        ldr     x0, [x20, #MH_DESC]
        mov     x1, #DESC_BYTES
        bl      mtp_inside
        cbnz    x0, 7f
        ldr     x0, [x20, #MH_DESC7]
        mov     x1, #DESC_BYTES
        bl      mtp_inside
        cbnz    x0, 7f
        ldr     x0, [x20, #MH_TAB]
        mov     x1, #MOE_TAB_SZ
        bl      mtp_inside
        cbnz    x0, 7f
        ldr     x23, [x20, #MH_DESC]            // (v6: entry 0 is the kind)
        add     x23, x23, x20
        add     x23, x23, #8
        mov     x24, #15
        bl      mtp_offs
        cbnz    x0, 7f
        ldr     x23, [x20, #MH_DESC7]
        add     x23, x23, x20
        mov     x24, #16
        bl      mtp_offs
        cbnz    x0, 7f
        ldr     x23, [x20, #MH_TAB]
        add     x23, x23, x20
        mov     x24, #2
        bl      mtp_offs
        cbnz    x0, 7f
        add     x23, x20, #MH_EH
        mov     x24, #6
        bl      mtp_offs
        cbnz    x0, 7f
        ldr     x9, [x20, #MH_TAB]              // the experts' down, the last
        add     x9, x9, x20                     // block of the file, inside
        ldr     w1, [x9, #MOE_TAB_TDOWN]
        ldr     x0, [x19, #CTX_EXP_DIM]
        bl      moe_rowbytes
        ldr     x9, [x20, #MH_TAB]
        add     x9, x9, x20
        ldr     x10, [x9, #MOE_TAB_DOWN]
        ldr     x11, [x19, #CTX_N_EXP]
        ldr     x12, [x19, #CTX_DIM]
        mul     x11, x11, x12
        madd    x10, x11, x0, x10
        cmp     x10, x21
        b.hi    7f
        // copies: n + 1 v6 descriptors, n + 1 v7, n + 1 table entries
        ldr     x22, [x19, #CTX_N_LAYERS]
        cmp     x22, #(MAX_LAYERS - 1)
        b.hs    7f
        ldr     x23, [x19, #CTX_LAYER_STRIDE]
        cmp     x23, #DESC_BYTES
        b.ne    7f
        add     x24, x22, #1
        lsl     x0, x24, #8                     // 2 x 128 bytes a layer
        add     x0, x0, x24, lsl #5             // + 32
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    7f
        mov     x25, x0
        ldr     x26, [x19, #CTX_MMAP_BASE]
        sub     x26, x20, x26                   // file offsets -> the model's
        mov     x0, x25                         // the v6 descriptors
        ldr     x1, [x19, #CTX_LAYERS_PTR]
        lsl     x2, x22, #7
        bl      mtp_copy
        ldr     x1, [x20, #MH_DESC]             // the block's kind, then its
        add     x1, x1, x20                     // offsets
        mov     x2, #1
        bl      mtp_copy_words
        mov     x2, #15
        bl      mtp_rebase
        str     x25, [x19, #CTX_LAYERS_PTR]
        add     x25, x25, x24, lsl #7
        mov     x0, x25                         // the v7 descriptors
        ldr     x1, [x19, #CTX_DESC7]
        lsl     x2, x22, #7
        bl      mtp_copy
        ldr     x1, [x20, #MH_DESC7]
        add     x1, x1, x20
        mov     x2, #16
        bl      mtp_rebase
        str     x25, [x19, #CTX_DESC7]
        add     x25, x25, x24, lsl #7
        mov     x0, x25                         // the expert table
        ldr     x1, [x19, #CTX_MOE_TAB]
        lsl     x2, x22, #5
        bl      mtp_copy
        ldr     x1, [x20, #MH_TAB]
        add     x1, x1, x20
        mov     x2, #(MOE_TAB_SZ / 8)
        bl      mtp_copy_words                  // its types unchanged, then
        sub     x9, x0, #MOE_TAB_SZ             // its two offsets rebased
        ldp     x10, x11, [x9]
        add     x10, x10, x26
        add     x11, x11, x26
        stp     x10, x11, [x9]
        str     x25, [x19, #CTX_MOE_TAB]
        str     x24, [x19, #CTX_N_ALL]
        ADR_L   x9, mtp_st
        stp     x20, x21, [x9, #MS_BASE]
        ldr     x10, [x20, #MH_HNORM]
        add     x10, x10, x20
        ldr     x11, [x20, #MH_ENORM]
        add     x11, x11, x20
        stp     x10, x11, [x9, #MS_HNORM]
        ldr     x10, [x20, #MH_EH]
        add     x10, x10, x26
        str     x10, [x9, #MS_EH]
        ldr     x10, [x20, #MH_FNORM]
        add     x10, x10, x26
        ldr     x11, [x20, #MH_FDOWN]
        add     x11, x11, x26
        ldr     x12, [x20, #MH_FUP]
        add     x12, x12, x26
        stp     x10, x11, [x9, #MS_FIN]
        str     x12, [x9, #(MS_FIN + 16)]
        ADR_L   x9, mtp_on
        mov     x10, #1
        str     x10, [x9]
        mov     x0, #0
        b       10f
7:      mov     x0, #2                          // not an MTP file of this model
        ADR_L   x1, mtp_msg_bad
        bl      write_cstr
        mov     x0, #-1
        b       10f
8:      mov     x0, x22
        bl      sys_close
9:      mov     x0, #2
        ADR_L   x1, mtp_msg_open
        bl      write_cstr
        mov     x0, #-1
10:     ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// mtp_inside(offset x0, bytes x1) -> x0 = 0 if 64-byte aligned and the bytes
// inside the MTP file (size x21), else 1. Leaf.
mtp_inside:
        tst     x0, #63
        b.ne    1f
        adds    x9, x0, x1
        b.cs    1f
        cmp     x9, x21
        b.hi    1f
        mov     x0, #0
        ret
1:      mov     x0, #1
        ret

// mtp_offs(u64 *x23, count x24) -> x0 = 0 if every nonzero offset there is
// 64-byte aligned and inside the MTP file (size x21), else 1. Leaf.
mtp_offs:
        mov     x10, #0
1:      cmp     x10, x24
        b.hs    2f
        ldr     x9, [x23, x10, lsl #3]
        add     x10, x10, #1
        cbz     x9, 1b
        tst     x9, #63
        b.ne    3f
        cmp     x9, x21
        b.hs    3f
        b       1b
2:      mov     x0, #0
        ret
3:      mov     x0, #1
        ret

// mtp_copy(dst x0, src x1, bytes x2, a multiple of 8) -> x0 = dst + bytes;
// mtp_copy_words: the same with x2 in u64. Leaf.
mtp_copy:
        lsr     x2, x2, #3
mtp_copy_words:
        cbz     x2, 2f
1:      ldr     x9, [x1], #8
        str     x9, [x0], #8
        subs    x2, x2, #1
        b.ne    1b
2:      ret

// mtp_rebase(dst x0, src x1, count x2): the count u64 offsets of the MTP file
// at src to dst, each nonzero one plus x26 (an offset from the model's
// mapping). Leaf.
mtp_rebase:
1:      ldr     x9, [x1], #8
        cbz     x9, 2f
        add     x9, x9, x26
2:      str     x9, [x0], #8
        subs    x2, x2, #1
        b.ne    1b
        ret

// int64 mtp_repack(void) -> 0, or -1: the block's Q8_0 matrices and experts
// repacked as the trunk's (moe_repack) into memory of their own, and their
// entries (descriptors, table, eh_proj, head mixer) rebased so that the
// model's mapping plus an entry plus g_mm_delta reaches the repacked rows
// (model_init, after repack_model). Without the repacked copy (--norepack)
// there is no MTP block.
mtp_repack:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        ADR_L   x9, g_mm_delta
        ldr     x27, [x9]
        cbz     x27, 9f
        ADR_L   x20, mtp_st
        ldp     x21, x22, [x20, #MS_BASE]       // the file, its size
        mov     x0, x22
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    9f
        mov     x23, x0                         // its repacked copy
        ldr     x24, [x19, #CTX_MMAP_BASE]
        sub     x25, x21, x24                   // entry - x25 = offset in the file
        sub     x26, x23, x27
        sub     x26, x26, x24                   // offset in the file + x26 = entry
        ldr     x28, [x19, #CTX_N_LAYERS]       // the block's descriptors
        ldr     x9, [x19, #CTX_LAYERS_PTR]
        add     x20, x9, x28, lsl #7
        ldr     x10, [x19, #CTX_Q_DIM]          // the fused projection
        ldr     x11, [x19, #CTX_KV_DIM]
        add     x1, x10, x11
        lsl     x1, x1, #1
        ldr     x2, [x19, #CTX_DIM]
        add     x0, x20, #D_PROJ
        mov     w3, #0
        bl      mtp_rp
        ldr     x1, [x19, #CTX_DIM]             // O
        ldr     x2, [x19, #CTX_Q_DIM]
        add     x0, x20, #D_O
        mov     w3, #0
        bl      mtp_rp
        ldr     x1, [x19, #CTX_SH_DIM]          // the shared expert's gate/up
        lsl     x1, x1, #1
        ldr     x2, [x19, #CTX_DIM]
        add     x0, x20, #D_SHGU
        mov     w3, #0
        bl      mtp_rp
        ldr     x1, [x19, #CTX_DIM]             // its down
        ldr     x2, [x19, #CTX_SH_DIM]
        add     x0, x20, #D_SHD
        mov     w3, #0
        bl      mtp_rp
        ldr     x9, [x19, #CTX_DESC7]           // both mixers' down and up
        add     x20, x9, x28, lsl #7
        mov     x28, #0
1:      ldr     x1, [x19, #CTX_HC_LR]
        add     x1, x1, #HC
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        add     x0, x20, #8
        mov     w3, #0
        bl      mtp_rp
        ldr     x1, [x19, #CTX_DIM]
        lsl     x1, x1, #2
        ldr     x2, [x19, #CTX_HC_LR]
        add     x0, x20, #16
        mov     w3, #0
        bl      mtp_rp
        add     x20, x20, #(D7_FNORM - D7_ANORM)
        add     x28, x28, #1
        cmp     x28, #2
        b.lo    1b
        ldr     x28, [x19, #CTX_N_LAYERS]       // the experts
        ldr     x9, [x19, #CTX_MOE_TAB]
        add     x20, x9, x28, lsl #5
        ldr     x1, [x19, #CTX_N_EXP]
        ldr     x9, [x19, #CTX_EXP_DIM]
        mul     x1, x1, x9
        lsl     x1, x1, #1
        ldr     x2, [x19, #CTX_DIM]
        add     x0, x20, #MOE_TAB_GU
        ldr     w3, [x20, #MOE_TAB_TGU]
        bl      mtp_rp
        ldr     x1, [x19, #CTX_N_EXP]
        ldr     x9, [x19, #CTX_DIM]
        mul     x1, x1, x9
        ldr     x2, [x19, #CTX_EXP_DIM]
        add     x0, x20, #MOE_TAB_DOWN
        ldr     w3, [x20, #MOE_TAB_TDOWN]
        bl      mtp_rp
        ADR_L   x20, mtp_st                     // eh_proj, the head mixer's down
        ldr     x1, [x19, #CTX_DIM]             // and up
        lsl     x2, x1, #1
        add     x0, x20, #MS_EH
        mov     w3, #0
        bl      mtp_rp
        ldr     x1, [x19, #CTX_HC_LR]
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        add     x0, x20, #(MS_FIN + 8)
        mov     w3, #0
        bl      mtp_rp
        ldr     x1, [x19, #CTX_DIM]
        lsl     x1, x1, #2
        ldr     x2, [x19, #CTX_HC_LR]
        add     x0, x20, #(MS_FIN + 16)
        mov     w3, #0
        bl      mtp_rp
        mov     x0, #2
        ADR_L   x1, mtp_msg_1
        bl      write_cstr
        lsr     x1, x22, #20
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, mtp_msg_2
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19, #CTX_N_LAYERS]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, mtp_msg_nl
        bl      write_cstr
        mov     x0, #0
        b       10f
9:      mov     x0, #2
        ADR_L   x1, mtp_msg_norep
        bl      write_cstr
        mov     x0, #-1
10:     ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// mtp_rp(u64 *entry x0, M x1, K x2, type w3): mtp_repack's step: the rows at
// the entry (minus x25: an offset in the MTP file at x21) repacked into the
// copy at x23 (moe_repack), the entry then that offset plus x26
mtp_rp:
        stp     x29, x30, [sp, #-32]!
        ldr     x9, [x0]
        sub     x9, x9, x25                     // its offset in the file
        stp     x0, x9, [sp, #16]
        mov     x10, x1
        mov     x11, x2
        mov     w4, w3
        add     x0, x21, x9
        add     x1, x23, x9
        mov     x2, x10
        mov     x3, x11
        bl      moe_repack
        ldp     x0, x9, [sp, #16]
        add     x9, x9, x26
        str     x9, [x0]
        ldp     x29, x30, [sp], #32
        ret

        .macro  SET_KTAB0M                      // the Q8_0 kernels (g_wt[0] = 0 in v7)
        ADR_L   x9, g_wt
        ldr     w10, [x9]
        mov     x9, #40
        mul     x10, x10, x9
        ADR_L   x9, g_ktab
        str     x10, [x9]
        .endm

// void mtp_step(uint32 next w0, uint64 pos x1, int logits x2): the MTP block
// at pos for the trunk's streams there (buf_h) and next, the token at pos + 1;
// with logits, its draft of the token at pos + 2 as logits in buf_logits.
// buf_h, buf_hn, buf_x, buf_xb and buf_q are its scratch (the top of the file).
mtp_step:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        mov     w20, w0
        mov     x21, x1
        mov     x22, x2
        ldr     x23, [x19, #CTX_DIM]
        ldr     x0, [x19, #CTX_BUF_HN]          // hnorm: one RMS norm over the
        ldr     x1, [x19, #CTX_BUF_H]           // four streams
        ADR_L   x9, mtp_st
        ldr     x2, [x9, #MS_HNORM]
        lsl     x3, x23, #2
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        ADR_L   x2, g_emb_rs                    // enorm of next's embedding row
        ldr     x2, [x2]
        ldr     x0, [x19, #CTX_EMB_PTR]
        madd    x0, x20, x2, x0
        ldr     x1, [x19, #CTX_BUF_X]
        mov     x2, x23
        bl      emb_row
        ldr     x0, [x19, #CTX_BUF_XB]
        ldr     x1, [x19, #CTX_BUF_X]
        ADR_L   x9, mtp_st
        ldr     x2, [x9, #MS_ENORM]
        mov     x3, x23
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        mov     x24, #0                         // stream s: eh_proj . [enorm ;
1:      ldr     x0, [x19, #CTX_BUF_Q]           // hnorm_s] into buf_h's stream s
        ldr     x1, [x19, #CTX_BUF_XB]
        lsl     x2, x23, #2
        bl      mtp_copy
        ldr     x1, [x19, #CTX_BUF_HN]
        mul     x9, x24, x23
        add     x1, x1, x9, lsl #2
        lsl     x2, x23, #2
        bl      mtp_copy
        ADR_L   x9, mtp_st
        ldr     x0, [x9, #MS_EH]
        ldr     x10, [x19, #CTX_MMAP_BASE]
        add     x0, x0, x10
        ldr     x1, [x19, #CTX_BUF_Q]
        ldr     x2, [x19, #CTX_BUF_H]
        mul     x9, x24, x23
        add     x2, x2, x9, lsl #2
        mov     x3, x23
        lsl     x4, x23, #1
        SET_KTAB0M
        bl      tp_matmul
        add     x24, x24, #1
        cmp     x24, #HC
        b.lo    1b
        ldr     x9, [x19, #CTX_N_LAYERS]        // the block alone, then its head
        ADR_L   x10, tf_first                   // mixer and the LM head
        str     x9, [x10]
        add     x9, x9, #1
        ADR_L   x10, tf_end
        str     x9, [x10]
        mov     x9, #1
        ADR_L   x10, tf_mode
        str     x9, [x10]
        ADR_L   x9, mtp_st
        add     x9, x9, #MS_FIN
        ADR_L   x10, tf_fin
        str     x9, [x10]
        mov     w0, w20
        mov     x1, x21
        mov     x2, x22
        bl      transformer_forward
        ADR_L   x10, tf_first
        str     xzr, [x10]
        ADR_L   x10, tf_end
        str     xzr, [x10]
        ADR_L   x10, tf_mode
        str     xzr, [x10]
        ADR_L   x10, tf_fin
        str     xzr, [x10]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void mtp_prefill(const uint32 *toks x0, uint64 a x1, uint64 b x2): the
// block's entries of positions a .. b - 1 from the trunk's streams there
// (buf_mh rows of the prompt) and the token after each (mtp_step, no logits)
mtp_prefill:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
1:      cmp     x21, x22
        b.hs    9f
        ldr     x0, [x19, #CTX_BUF_H]
        ldr     x1, [x19, #CTX_BUF_MH]
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #4                      // HC dim floats
        mul     x9, x21, x2
        add     x1, x1, x9
        bl      mtp_copy
        add     x9, x21, #1
        ldr     w0, [x20, x9, lsl #2]
        mov     x1, x21
        mov     x2, #0
        bl      mtp_step
        add     x21, x21, #1
        b       1b
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint32 mtp_trunk_next(uint64 n x0) -> x0: the trunk's next token after
// position n - 1 of the last q35_prefill (its streams in buf_mh): the final
// mixer of that row (q4_pf_final), the LM head into buf_logits, the argmax
mtp_trunk_next:
        stp     x29, x30, [sp, #-16]!
        bl      q4_pf_final
        ADR_L   x9, g_ctx
        ADR_L   x0, g_lmh_ptr
        ldr     x0, [x0]
        ldr     x1, [x9, #CTX_BUF_X]
        ldr     x2, [x9, #CTX_BUF_LOGITS]
        ldr     x3, [x9, #CTX_VOCAB_SIZE]
        ldr     x4, [x9, #CTX_DIM]
        ADR_L   x9, g_lmh_wt
        ldr     w10, [x9]
        mov     x9, #40
        mul     x10, x10, x9
        ADR_L   x9, g_ktab
        str     x10, [x9]
        bl      tp_matmul
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_LOGITS]
        ldr     x1, [x9, #CTX_VOCAB_SIZE]
        bl      argmax_f32
        ldp     x29, x30, [sp], #16
        ret

// (uint32 x0, uint32 x1) mtp_trunk_next2(uint64 n x0): the trunk's next
// tokens after positions n - 1 and n of the last q35_prefill: both final
// mixers (q4_pf_final; the first one's output kept, as the mixers' GEMVs
// quantize into q8_xq), both rows quantized (q8_xq / q8_xs and h2_xq /
// h2_xs), one job over the LM head's rows with the two-x GEMV (the weights
// read once, each output that of the GEMV bit for bit: mtp_h2_item), the
// argmax of each. Q6_K heads only (the caller checks g_lmh_wt = 5).
        .equ    H2_ROWS, 1024                   // LM head rows a pool item
mtp_trunk_next2:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x19, g_ctx
        mov     x20, x0
        ADR_L   x9, h2_st                       // the second logits (once)
        ldr     x0, [x9]
        cbnz    x0, 1f
        ldr     x0, [x19, #CTX_VOCAB_SIZE]
        lsl     x0, x0, #2
        ldr     x1, [x19, #CTX_DIM]
        add     x0, x0, x1, lsl #2              // and a row of the first x
        bl      sys_mmap_anon
        ADR_L   x9, h2_st
        str     x0, [x9]
1:      mov     x0, x20                         // row n - 1: its final mixer,
        bl      q4_pf_final                     // the output kept past the
        ADR_L   x9, h2_st                       // second logits
        ldr     x0, [x9]
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        add     x0, x0, x1, lsl #2
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        bl      mtp_copy
        add     x0, x20, #1                     // row n
        bl      q4_pf_final
        ldr     x0, [x19, #CTX_BUF_X]           // both quantized now
        ldr     x1, [x19, #CTX_DIM]
        ADR_L   x2, h2_xq
        ADR_L   x3, h2_xs
        ADR_L   x5, h2_xf
        bl      quantize_core
        ADR_L   x9, h2_st
        ldr     x0, [x9]
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        add     x0, x0, x1, lsl #2
        ldr     x1, [x19, #CTX_DIM]
        bl      quantize_x_q8_0
        ADR_L   x9, q6h2                        // the deltas of the second
        ADR_L   x10, h2_st                      // output, x and x scales
        ldr     x10, [x10]
        ldr     x11, [x19, #CTX_BUF_LOGITS]
        sub     x10, x10, x11
        ADR_L   x11, h2_xq
        ADR_L   x12, q8_xq
        sub     x11, x11, x12
        ADR_L   x12, h2_xs
        ADR_L   x13, q8_xs
        sub     x12, x12, x13
        stp     x10, x11, [x9]
        str     x12, [x9, #16]
        ADR_L   x0, mtp_h2_item
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        add     x1, x1, #(H2_ROWS - 1)
        lsr     x1, x1, #10
        bl      tp_for
        ldr     x0, [x19, #CTX_BUF_LOGITS]
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        bl      argmax_f32
        mov     x21, x0
        ADR_L   x9, h2_st
        ldr     x0, [x9]
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        bl      argmax_f32
        mov     x1, x0
        mov     x0, x21
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void mtp_h2_item(uint64 i x0, uint64 variant x1): rows of chunk i of the
// LM head (H2_ROWS a chunk) by the two-x Q6_K GEMV of the calling core
mtp_h2_item:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_ctx
        lsl     x3, x0, #10                     // r0
        add     x4, x3, #H2_ROWS
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        cmp     x4, x10
        csel    x4, x4, x10, lo                 // r1
        ADR_L   x10, h2_kernels
        ldr     x10, [x10, x1, lsl #3]
        ADR_L   x0, g_lmh_ptr
        ldr     x0, [x0]
        ADR_L   x11, g_mm_delta
        ldr     x11, [x11]
        add     x0, x0, x11                     // the repacked head
        ldr     x2, [x9, #CTX_DIM]
        ldr     x1, [x9, #CTX_BUF_LOGITS]
        blr     x10
        ldp     x29, x30, [sp], #16
        ret

// uint32 mtp_draft_from(const uint32 *toks x0, uint64 a x1, uint64 b x2) ->
// x0: the MTP block's entries of positions a .. b (each from the trunk's
// streams there in buf_mh and the token after it in toks), the last one with
// logits: their argmax, the draft of the token at b + 2
mtp_draft_from:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x2
        bl      mtp_prefill
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_H]
        ldr     x1, [x9, #CTX_BUF_MH]
        ldr     x2, [x9, #CTX_DIM]
        lsl     x2, x2, #4
        madd    x1, x20, x2, x1
        bl      mtp_copy
        add     x9, x20, #1
        ldr     w0, [x19, x9, lsl #2]
        mov     x1, x20
        mov     x2, #1
        bl      mtp_step
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_LOGITS]
        ldr     x1, [x9, #CTX_VOCAB_SIZE]
        bl      argmax_f32
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .section .rodata
        .balign 8
h2_kernels:                             // mtp_h2_item, by kernel variant
        .quad   matmul_q6k_4x4_2x_a55, matmul_q6k_4x4_2x_pf1, matmul_q6k_4x4_2x_pf2
        .quad   matmul_q6k_4x4_2x_pf3, matmul_q6k_4x4_2x_pf
mtp_msg_open:  .asciz "[asm-llm] mtp    : cannot open or map the MTP file\n"
mtp_msg_bad:   .asciz "[asm-llm] mtp    : not an MTP file of this model\n"
mtp_msg_norep: .asciz "[asm-llm] mtp    : the MTP block needs the repacked weights (no --norepack)\n"
mtp_msg_1:     .asciz "[asm-llm] mtp    : the MTP block, "
mtp_msg_2:     .asciz " MiB, as layer "
mtp_msg_nl:    .asciz "\n"

        .bss
        .balign 8
g_mtp_path: .skip 8                     // --mtp: the MTP file
mtp_on:     .skip 8                     // 1: the block is layer n_layers
mtp_st:     .skip MS_SZ
tf_first:   .skip 8                     // transformer_forward: its first layer,
tf_end:     .skip 8                     // its end (0: n_layers), 1: the streams
tf_mode:    .skip 8                     // given (no embedding), its final mixer
tf_fin:     .skip 8                     // (0: the trunk's)
mtp_drafts: .skip 8                     // --mtp-stats: drafts checked, and how
mtp_hits:   .skip 8                     // many were the trunk's next token
mtp_draft:  .skip 8                     // the last draft (main.s)
h2_st:      .skip 8                     // mtp_trunk_next2: the second logits, then
                                        // the first row's final mixer output
        .balign 16
h2_xq:      .skip 8192                  // its second x: int8 values, scales,
h2_xs:      .skip 1024                  // sums (dim at most 8192)
h2_xf:      .skip 1024
