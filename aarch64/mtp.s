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
        .equ MH_DWT, 140                        // version 2: the type of its dense rows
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
        .global mtp_draft_tok, mtp_pq_open, mtp_xrms_init, mtp_xrms_write, tf_nohead
        .global mtp_sure_heads, sure_n, sure_two, sure_full, sure_off, sure_on
        .global pq_scan, pq_range, pq_fill, mtp_full_head, mtp_log_open, mtp_log
        .global g_hlog_fd
        .global tf_kvonly
        .global mtp_trunk_nextn, mtp_chain, hn_tok, hn_xq, hn_xs, mtp_dr, mtp_prob, mtp_wantp
        .global mtp_csteps

        .macro  MTP_WT reg                      // the kernels of the block's dense rows
        ADR_L   x9, mtp_dwt                     // (g_wt's first four, WTI_*)
        ldr     \reg, [x9]
        ADR_L   x9, g_wt
        stp     \reg, \reg, [x9]
        stp     \reg, \reg, [x9, #8]
        .endm
        .macro  MTP_WT0                         // the trunk's again (Q8_0, or in
        ADR_L   x9, g_dense_wt                  // 6 or 5 bits: Q4F_D*)
        ldr     x10, [x9]
        ADR_L   x9, g_wt
        str     x10, [x9]
        ADR_L   x9, g_dense_wt
        ldr     x10, [x9, #8]
        ADR_L   x9, g_wt
        str     x10, [x9, #8]
        .endm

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
        ldr     w9, [x20]                       // "AMTP", version 1 or 2
        movz    w10, #0x4D41
        movk    w10, #0x5054, lsl #16
        cmp     w9, w10
        b.ne    7f
        ldr     w9, [x20, #4]                   // 1: the dense rows are Q8_0; 2:
        mov     w10, #0                         // Q5_K as well, by the header
        cmp     w9, #1
        b.eq    1f
        cmp     w9, #2
        b.ne    7f
        ldr     w10, [x20, #MH_DWT]
        cmp     w10, #0
        ccmp    w10, #4, #4, ne
        b.ne    7f
1:      ADR_L   x9, mtp_dwt
        str     w10, [x9]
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

// int64 mtp_repack(void) -> 0, or -1: the block's dense matrices and experts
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
        ADR_L   x9, mtp_dwt
        ldr     w3, [x9]
        bl      mtp_rp
        ldr     x1, [x19, #CTX_DIM]             // O
        ldr     x2, [x19, #CTX_Q_DIM]
        add     x0, x20, #D_O
        ADR_L   x9, mtp_dwt
        ldr     w3, [x9]
        bl      mtp_rp
        ldr     x1, [x19, #CTX_SH_DIM]          // the shared expert's gate/up
        lsl     x1, x1, #1
        ldr     x2, [x19, #CTX_DIM]
        add     x0, x20, #D_SHGU
        ADR_L   x9, mtp_dwt
        ldr     w3, [x9]
        bl      mtp_rp
        ldr     x1, [x19, #CTX_DIM]             // its down
        ldr     x2, [x19, #CTX_SH_DIM]
        add     x0, x20, #D_SHD
        ADR_L   x9, mtp_dwt
        ldr     w3, [x9]
        bl      mtp_rp
        ldr     x9, [x19, #CTX_DESC7]           // both mixers' down and up
        add     x20, x9, x28, lsl #7
        mov     x28, #0
1:      ldr     x1, [x19, #CTX_HC_LR]
        add     x1, x1, #HC
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        add     x0, x20, #8
        ADR_L   x9, mtp_dwt
        ldr     w3, [x9]
        bl      mtp_rp
        ldr     x1, [x19, #CTX_DIM]
        lsl     x1, x1, #2
        ldr     x2, [x19, #CTX_HC_LR]
        add     x0, x20, #16
        ADR_L   x9, mtp_dwt
        ldr     w3, [x9]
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
        ADR_L   x9, mtp_dwt
        ldr     w3, [x9]
        bl      mtp_rp
        ldr     x1, [x19, #CTX_HC_LR]
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        add     x0, x20, #(MS_FIN + 8)
        ADR_L   x9, mtp_dwt
        ldr     w3, [x9]
        bl      mtp_rp
        ldr     x1, [x19, #CTX_DIM]
        lsl     x1, x1, #2
        ldr     x2, [x19, #CTX_HC_LR]
        add     x0, x20, #(MS_FIN + 16)
        ADR_L   x9, mtp_dwt
        ldr     w3, [x9]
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
        MTP_WT  w10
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
        mov     x24, #0                         // stream s: [enorm ; hnorm_s]
1:      ldr     x0, [x19, #CTX_BUF_XB]          // into the q8b slot of token s
        mov     x1, x23                         // (its blocks as the GEMV's x)
        mov     x2, x24
        mov     x3, #0
        bl      quantize_x_slot
        ldr     x0, [x19, #CTX_BUF_HN]
        mul     x9, x24, x23
        add     x0, x0, x9, lsl #2
        mov     x1, x23
        mov     x2, x24
        mov     x3, x23
        bl      quantize_x_slot
        add     x24, x24, #1
        cmp     x24, #HC
        b.lo    1b
        mov     x9, #HC                         // eh_proj of the 4 streams with
        ADR_L   x10, g_mm_b                     // its rows read once (the batch
        str     x9, [x10]                       // kernel, each output the GEMV's
        ADR_L   x9, mtp_st                      // bit for bit) into buf_h's
        ldr     x0, [x9, #MS_EH]                // streams
        ldr     x10, [x19, #CTX_MMAP_BASE]
        add     x0, x0, x10
        ldr     x1, [x19, #CTX_BUF_H]
        mov     x2, x23
        lsl     x3, x23, #1
        mov     x4, #0                          // (g_wt[0]: MTP_WT)
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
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
        MTP_WT0
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void mtp_prefill(const uint32 *toks x0, uint64 a x1, uint64 b x2): the
// block's entries of positions a .. b - 1 from the trunk's streams there
// (buf_mh rows of the prompt) and the token after each (mtp_step, no logits).
// An entry is the block's K and V rows and its indexer's raw key: the steps
// run the block only up to them (tf_kvonly), as nothing reads its output.
// While MPB or more remain, MPB positions at a time (mtp_kv_batch: the same
// entries, each matrix read once for them).
        .equ    MPB, 8                          // positions of mtp_kv_batch (HC MPB <= MAX_BATCH)
mtp_prefill:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        ADR_L   x9, tf_kvonly
        mov     x10, #1
        str     x10, [x9]
2:      sub     x9, x22, x21
        cmp     x9, #MPB
        b.lo    1f
        mov     x0, x20
        mov     x1, x21
        mov     x2, #MPB
        bl      mtp_kv_batch
        add     x21, x21, #MPB
        b       2b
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
9:      ADR_L   x9, tf_kvonly
        str     xzr, [x9]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void mtp_kv_batch(const uint32 *toks x0, uint64 s x1, uint64 g x2): the
// block's entries of positions s .. s + g - 1 (g <= MPB, tf_kvonly set), as g
// of mtp_prefill's steps make them: per position its hnorm and the next
// token's enorm into the q8b slots HC i .. HC i + HC - 1 (as mtp_step's slots
// 0 .. HC - 1); eh_proj of the HC g slots in one batch job (each output the
// GEMV's bit for bit) into mpb_h; the attention mixer of the g positions
// over those streams (q4_pf_mix with buf_mh pointing at them: the block's
// inputs in buf_bxb rows 0 .. g - 1 and their q8b slots, the prompt's path,
// bit for bit decode's q4_mix); the K and V rows of the fused projection for
// the g slots in one batch job; per position K's norm and RoPE and the cache
// (mpb_kv_put); the indexer's raw keys and the blocks' keys (qsa_pf, which
// with tf_kvonly makes no queries).
mtp_kv_batch:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x20, x0                         // toks
        mov     x21, x1                         // s
        mov     x22, x2                         // g
        ldr     x23, [x19, #CTX_DIM]
        ADR_L   x9, mpb_h                       // the buffers (once)
        ldr     x0, [x9]
        cbnz    x0, 1f
        mov     x0, #(MPB * HC * 4)
        mul     x0, x0, x23
        ldr     x10, [x19, #CTX_KV_DIM]
        mov     x11, #(MPB * 8)
        madd    x0, x10, x11, x0
        bl      sys_mmap_anon
        ADR_L   x9, mpb_h
        str     x0, [x9]
1:      MTP_WT  w10
        mov     x24, #0                         // position i
2:      ldr     x0, [x19, #CTX_BUF_HN]          // hnorm of the trunk's streams
        ldr     x1, [x19, #CTX_BUF_MH]          // of s + i
        add     x9, x21, x24
        mul     x9, x9, x23
        add     x1, x1, x9, lsl #4
        ADR_L   x9, mtp_st
        ldr     x2, [x9, #MS_HNORM]
        lsl     x3, x23, #2
        ldr     s0, [x19, #CTX_RMS_EPS]
        bl      rmsnorm
        add     x9, x21, x24                    // enorm of the token after it
        add     x9, x9, #1
        ldr     w0, [x20, x9, lsl #2]
        ADR_L   x2, g_emb_rs
        ldr     x2, [x2]
        ldr     x9, [x19, #CTX_EMB_PTR]
        madd    x0, x0, x2, x9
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
        mov     x25, #0                         // stream: slot HC i + it gets
3:      add     x26, x25, x24, lsl #2           // [enorm ; hnorm of the stream]
        ldr     x0, [x19, #CTX_BUF_XB]
        mov     x1, x23
        mov     x2, x26
        mov     x3, #0
        bl      quantize_x_slot
        ldr     x0, [x19, #CTX_BUF_HN]
        mul     x9, x25, x23
        add     x0, x0, x9, lsl #2
        mov     x1, x23
        mov     x2, x26
        mov     x3, x23
        bl      quantize_x_slot
        add     x25, x25, #1
        cmp     x25, #HC
        b.lo    3b
        add     x24, x24, #1
        cmp     x24, x22
        b.lo    2b
        lsl     x9, x22, #2                     // eh_proj of the HC g slots
        ADR_L   x10, g_mm_b
        str     x9, [x10]
        ADR_L   x9, mtp_st
        ldr     x0, [x9, #MS_EH]
        ldr     x10, [x19, #CTX_MMAP_BASE]
        add     x0, x0, x10
        ADR_L   x1, mpb_h
        ldr     x1, [x1]
        mov     x2, x23
        lsl     x3, x23, #1
        mov     x4, #0                          // (g_wt[0]: MTP_WT)
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        ldr     x27, [x19, #CTX_N_LAYERS]       // the block's layer
        ldr     x28, [x19, #CTX_BUF_MH]         // its attention mixer over the
        ADR_L   x9, mpb_h                       // g positions' streams
        ldr     x9, [x9]
        str     x9, [x19, #CTX_BUF_MH]
        ldr     x0, [x19, #CTX_DESC7]
        add     x0, x0, x27, lsl #7
        mov     x1, x22
        mov     x2, #0
        ADR_L   x3, mpb_inj
        mov     x4, #0
        bl      q4_pf_mix
        str     x28, [x19, #CTX_BUF_MH]
        ADR_L   x10, g_mm_b                     // the K and V rows for the g
        str     x22, [x10]                      // slots
        ldr     x9, [x19, #CTX_LAYER_STRIDE]
        ldr     x10, [x19, #CTX_LAYERS_PTR]
        madd    x28, x27, x9, x10               // the layer's descriptor
        mov     x0, x23
        ADR_L   x9, mtp_dwt
        ldr     w1, [x9]
        bl      moe_rowbytes
        ldr     x9, [x19, #CTX_Q_DIM]           // the rows after those of Q
        ldr     x10, [x28, #D_PROJ]
        madd    x0, x9, x0, x10
        ldr     x10, [x19, #CTX_MMAP_BASE]
        add     x0, x0, x10
        ADR_L   x1, mpb_h
        ldr     x1, [x1]
        mov     x9, #(MPB * HC * 4)
        madd    x1, x9, x23, x1                 // mpb_kv: [g][K ; V]
        ldr     x2, [x19, #CTX_KV_DIM]
        lsl     x2, x2, #1
        mov     x3, x23
        mov     x4, #0
        bl      fb_mm
        mov     x1, x0
        ADR_L   x0, mm_item
        ADR_L   x2, tp_pstep
        ldr     x2, [x2]
        bl      tp_for_steps
        mov     x24, #0                         // per position: K's norm and
4:      ADR_L   x26, mpb_h                      // RoPE, the cache
        ldr     x26, [x26]
        mov     x9, #(MPB * HC * 4)
        madd    x26, x9, x23, x26
        ldr     x9, [x19, #CTX_KV_DIM]
        lsl     x10, x9, #3                     // a position's K and V bytes
        madd    x26, x24, x10, x26              // its K (V after kv_dim floats)
        mov     x25, x26
        ldr     x9, [x19, #CTX_N_KV_HEADS]
5:      mov     x0, x25
        mov     x1, x25
        ldr     x2, [x28, #D_KN]
        ldr     x10, [x19, #CTX_MMAP_BASE]
        add     x2, x2, x10
        ldr     x3, [x19, #CTX_HEAD_DIM]
        ldr     s0, [x19, #CTX_RMS_EPS]
        str     x9, [sp, #-16]!
        bl      rmsnorm
        ldr     x9, [sp], #16
        ldr     x10, [x19, #CTX_HEAD_DIM]
        add     x25, x25, x10, lsl #2
        subs    x9, x9, #1
        b.ne    5b
        ldr     x0, [x19, #CTX_BUF_COS]         // RoPE at s + i (the rotary dims
        ldr     x1, [x19, #CTX_BUF_SIN]         // of a head, as transformer_forward)
        ldr     x2, [x19, #CTX_BUF_INV_FREQ]
        ldr     x3, [x19, #CTX_HEAD_DIM]
        lsr     x3, x3, #1
        ldr     x9, [x19, #CTX_IS_HYB]
        cbz     x9, 6f
        ldr     x3, [x19, #CTX_ROT]
        lsr     x3, x3, #1
6:      add     x4, x21, x24
        bl      compute_rope_cs
        mov     x0, x26
        ldr     x1, [x19, #CTX_BUF_COS]
        ldr     x2, [x19, #CTX_BUF_SIN]
        ldr     x3, [x19, #CTX_N_KV_HEADS]
        ldr     x4, [x19, #CTX_HEAD_DIM]
        bl      rope_any
        mov     x0, x26
        ldr     x9, [x19, #CTX_KV_DIM]
        add     x1, x26, x9, lsl #2
        add     x2, x21, x24
        bl      mpb_kv_put
        add     x24, x24, #1
        cmp     x24, x22
        b.lo    4b
        ldr     x0, [x19, #CTX_Q4F]             // the indexer's raw keys and the
        tbz     x0, #2, 7f                      // blocks' keys of the g positions
        mov     x0, x27
        mov     x1, x22
        mov     x2, x21
        bl      qsa_pf
7:      MTP_WT0
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void mpb_kv_put(const float *k x0, const float *v x1, uint64 pos x2): the
// block's K and V rows at pos into its layer's cache, as transformer_forward
// writes them (f32, or f16 by FCVTN with g_kv16). Leaf.
mpb_kv_put:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_N_LAYERS]
        ADR_L   x11, g_kv_off
        ldr     x11, [x11, x10, lsl #3]         // the layer's KV base
        ldr     x12, [x9, #CTX_HEAD_DIM]
        lsl     x3, x12, #2                     // a head's bytes
        ADR_L   x13, g_kv16
        ldr     x13, [x13]
        lsr     x8, x3, x13                     // a cache row's bytes
        ldr     x14, [x9, #CTX_MAX_SEQ]
        mul     x4, x14, x8                     // a kv head's stride
        madd    x5, x2, x8, x11
        ldr     x6, [x9, #CTX_BUF_K_CACHE]
        add     x6, x6, x5
        ldr     x7, [x9, #CTX_BUF_V_CACHE]
        add     x7, x7, x5
        ldr     x12, [x9, #CTX_N_KV_HEADS]
1:      mov     x14, #0
        cbnz    x13, 3f
2:      add     x15, x0, x14
        ldp     q0, q1, [x15]
        add     x15, x1, x14
        ldp     q2, q3, [x15]
        add     x15, x6, x14
        stp     q0, q1, [x15]
        add     x15, x7, x14
        stp     q2, q3, [x15]
        add     x14, x14, #32
        cmp     x14, x3
        b.lo    2b
        b       4f
3:      add     x15, x0, x14
        ldp     q0, q1, [x15]
        add     x15, x1, x14
        ldp     q2, q3, [x15]
        fcvtn   v0.4h, v0.4s
        fcvtn2  v0.8h, v1.4s
        fcvtn   v2.4h, v2.4s
        fcvtn2  v2.8h, v3.4s
        add     x15, x6, x14, lsr #1
        str     q0, [x15]
        add     x15, x7, x14, lsr #1
        str     q2, [x15]
        add     x14, x14, #32
        cmp     x14, x3
        b.lo    3b
4:      add     x0, x0, x3
        add     x1, x1, x3
        add     x6, x6, x4
        add     x7, x7, x4
        subs    x12, x12, #1
        b.ne    1b
        ret

// uint32 mtp_trunk_next(uint64 n x0) -> x0: the trunk's next token after
// position n - 1 of the last q35_prefill (its streams in buf_mh): the final
// mixer of that row (q4_pf_final), the LM head into buf_logits, pick_token
mtp_trunk_next:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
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
        mov     x1, x19
        bl      pick_token
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// (uint32 x0, uint32 x1) mtp_trunk_next2(uint64 n x0): the trunk's next
// tokens after positions n - 1 and n of the last q35_prefill: both final
// mixers (q4_pf_final; the first one's output kept, as the mixers' GEMVs
// quantize into q8_xq), both rows quantized (q8_xq / q8_xs and h2_xq /
// h2_xs), one job over the LM head's rows with the two-x GEMV (the weights
// read once, each output that of the GEMV bit for bit: mtp_h2_item),
// pick_token on each. Q6_K heads only (the caller checks g_lmh_wt = 5).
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
        mov     x1, x20
        bl      pick_token
        mov     x21, x0
        ADR_L   x9, h2_st
        ldr     x0, [x9]
        add     x1, x20, #1
        bl      pick_token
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

// void mtp_trunk_nextn(uint64 n x0, uint64 m x1): the trunk's next tokens
// after positions n - 1 .. n + m - 2 of the last q35_prefill (3 <= m <= 5, a
// Q6_K head; --mtp-spec's passes with more than one draft) into hn_tok[0 ..
// m - 1]: the final mixers of the m rows (q4_pf_final, each output kept: the
// mixers' GEMVs quantize into q8_xq), the rows quantized into hn_xq / hn_xs
// (HN_XQ / HN_XS bytes apart), one job over the LM head's rows: the GEMV of
// all m x at once, the weights read and unpacked once (mtp_hn_item; with 5
// x the fifth from the cache after the others); every output that of the
// GEMV bit for bit. The logits: x 0 in buf_logits, x 1 .. 4 in hn_st.
        .equ    HN_SUB, 32                      // rows of mtp_hn_item's calls with 5 x
mtp_trunk_nextn:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        ADR_L   x9, hn_st                       // the logits of x 1 .. 4 and the
        ldr     x0, [x9]                        // rows of the 5 x (once)
        cbnz    x0, 1f
        ldr     x0, [x19, #CTX_VOCAB_SIZE]
        mov     x9, #(4 * (SPEC_BMAX - 1))
        mul     x0, x0, x9
        ldr     x1, [x19, #CTX_DIM]
        mov     x9, #(4 * SPEC_BMAX)
        madd    x0, x1, x9, x0
        bl      sys_mmap_anon
        ADR_L   x9, hn_st
        str     x0, [x9]
1:      mov     x22, #0                         // row i: its final mixer, kept
2:      add     x0, x20, x22
        bl      q4_pf_final
        mov     x0, x22
        bl      hn_row
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        bl      mtp_copy
        add     x22, x22, #1
        cmp     x22, x21
        b.lo    2b
        mov     x22, #0                         // each row quantized
3:      mov     x0, x22
        bl      hn_row
        ldr     x1, [x19, #CTX_DIM]
        ADR_L   x2, hn_xq
        mov     x9, #HN_XQ
        madd    x2, x22, x9, x2
        ADR_L   x3, hn_xs
        mov     x9, #HN_XS
        madd    x3, x22, x9, x3
        ADR_L   x5, hn_xf
        madd    x5, x22, x9, x5
        bl      quantize_core
        add     x22, x22, #1
        cmp     x22, x21
        b.lo    3b
        ADR_L   x9, hn_m
        str     x21, [x9]
        ADR_L   x0, mtp_hn_item
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        add     x1, x1, #(H2_ROWS - 1)
        lsr     x1, x1, #10
        bl      tp_for
        mov     x22, #0                         // the token of each
4:      ldr     x0, [x19, #CTX_BUF_LOGITS]
        cbz     x22, 5f
        ADR_L   x9, hn_st
        ldr     x0, [x9]
        ldr     x10, [x19, #CTX_VOCAB_SIZE]
        sub     x11, x22, #1
        mul     x10, x10, x11
        add     x0, x0, x10, lsl #2
5:      add     x1, x20, x22
        bl      pick_token
        ADR_L   x9, hn_tok
        str     x0, [x9, x22, lsl #3]
        add     x22, x22, #1
        cmp     x22, x21
        b.lo    4b
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// hn_row(uint64 i x0) -> x0: mtp_trunk_nextn's f32 row of x i (after the
// logits of x 1 .. SPEC_BMAX - 1 in hn_st). Leaf, x9-x11.
hn_row:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        mul     x0, x0, x10
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        mov     x11, #(SPEC_BMAX - 1)
        madd    x0, x10, x11, x0
        ADR_L   x9, hn_st
        ldr     x9, [x9]
        add     x0, x9, x0, lsl #2
        ret

// void mtp_hn_item(uint64 i x0, uint64 variant x1): rows of chunk i of the
// LM head (H2_ROWS a chunk) for the hn_m x: x 0 .. 2 (matmul_q6k_h3_*) or x 0
// .. 3 (h4), each row group's weights read once; with 5 x, HN_SUB rows at a
// time, h4 then x 4 on the same rows from the core's cache (matmul_q6k_h1_*)
mtp_hn_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x9, g_ctx
        lsl     x19, x0, #10                    // r0
        add     x20, x19, #H2_ROWS
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        cmp     x20, x10
        csel    x20, x20, x10, lo               // r1
        ldr     x21, [x9, #CTX_DIM]             // K
        ldr     x22, [x9, #CTX_BUF_LOGITS]      // x 0's output
        ADR_L   x23, hn_st                      // x 1's (x 2's .. 4's a row of
        ldr     x23, [x23]                      // logits apart)
        lsl     x24, x10, #2
        ADR_L   x25, g_lmh_ptr
        ldr     x25, [x25]
        ADR_L   x11, g_mm_delta
        ldr     x11, [x11]
        add     x25, x25, x11                   // the repacked head
        ADR_L   x11, hn_m
        ldr     x11, [x11]
        ADR_L   x12, h3_kernels
        ADR_L   x13, h4_kernels
        cmp     x11, #3
        csel    x12, x12, x13, eq
        ldr     x26, [x12, x1, lsl #3]          // the 3- or 4-x kernel
        mov     x27, #0                         // x 4's kernel, if any
        cmp     x11, #5
        b.lo    1f
        ADR_L   x12, h1_kernels
        ldr     x27, [x12, x1, lsl #3]
1:      mov     x28, x20                        // the call's rows: the chunk, or
        cbz     x27, 2f                         // HN_SUB with x 4
        add     x28, x19, #HN_SUB
        cmp     x28, x20
        csel    x28, x28, x20, lo
2:      mov     x0, x25
        mov     x1, x22
        mov     x2, x21
        mov     x3, x19
        mov     x4, x28
        mov     x5, x23
        add     x6, x23, x24
        add     x7, x6, x24
        blr     x26
        cbz     x27, 3f
        mov     x0, x25                         // x 4 on the same rows
        add     x1, x23, x24, lsl #1
        add     x1, x1, x24
        mov     x2, x21
        mov     x3, x19
        mov     x4, x28
        blr     x27
3:      mov     x19, x28
        cmp     x19, x20
        b.lo    1b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// uint64 mtp_chain(uint64 b x0, uint64 n x1, float theta s0) -> x0: the
// drafts of a --mtp-spec pass into mtp_dr: the one just made (mtp_draft, of
// position b + 2, its probability mtp_prob), then, while the product of the
// probabilities stays at theta or above and up to n drafts in all, the MTP
// block once more on its own output streams (buf_h) at b + i with the draft
// before: the draft of b + 2 + i. The block's entries of b + 1 .. they write
// (mtp_csteps of them) stay for the positions whose drafts the trunk takes:
// made with the right tokens, on the block's streams instead of the trunk's
// (under QEMU the drafts after them as good: 28/35, 62/82 and 90/99 of sky,
// Russian and code against 27/36, 62/84 and 91/97 with them remade); the
// others are remade from the trunk's streams (mtp_draft_from).
mtp_chain:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0                         // b
        mov     x20, x1                         // n
        fmov    w23, s0                         // theta
        ADR_L   x9, mtp_draft
        ldr     x10, [x9]
        ADR_L   x9, mtp_dr
        str     x10, [x9]
        ADR_L   x9, mtp_prob
        ldr     w22, [x9]                       // the product
        mov     x21, #1                         // drafts
        ADR_L   x9, mtp_csteps
        str     xzr, [x9]
        ADR_L   x9, g_ctx                       // the tokens at b and b + 1,
        ldr     x9, [x9, #CTX_BUF_PROMPT]       // the context of the drafts'
        add     x9, x9, x19, lsl #2             // n-gram rows
        ldp     w25, w26, [x9]
        ADR_L   x9, mtp_dr
        ldr     w0, [x9]
        mov     w1, w26
        mov     w2, w25
        bl      q4_ple_ask                      // the first draft's
1:      cmp     x21, x20
        b.hs    9f
        mov     w24, w23                        // the threshold of this draft:
        cmp     x21, #3                         // theta, the 4th's at least
        b.lo    11f                             // SPEC_GATE4
        movz    w9, #(SPEC_GATE4 & 0xffff)
        movk    w9, #(SPEC_GATE4 >> 16), lsl #16
        fmov    s0, w23
        fmov    s1, w9
        fmax    s0, s0, s1
        fmov    w24, s0
11:     fmov    s0, w22
        fmov    s1, w24
        fcmp    s0, s1
        b.lt    9f
        ADR_L   x9, mtp_dr
        sub     x10, x21, #1
        ldr     x0, [x9, x10, lsl #3]
        add     x1, x19, x21
        bl      mtp_draft_tok
        ADR_L   x9, mtp_csteps
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        ADR_L   x9, mtp_prob
        ldr     s1, [x9]
        fmov    s0, w22
        fmul    s0, s0, s1
        fmov    s1, w24
        fcmp    s0, s1
        b.lt    9f
        fmov    w22, s0
        ADR_L   x9, mtp_dr
        add     x9, x9, x21, lsl #3
        str     x0, [x9]
        ldur    x1, [x9, #-8]                   // its n-gram rows, after the
        mov     w2, w26                         // draft before
        cmp     x21, #1
        b.eq    12f
        ldur    x2, [x9, #-16]
12:     add     x21, x21, #1
        bl      q4_ple_ask
        b       1b
9:      mov     x0, x21
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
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
        bl      mtp_draft_tok
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ---------------------------------------------------------------------------
// The draft head by product quantization (--mtp-pq FILE, from
// scripts/export_head_pq.py). The file: a header of 64 bytes (u32 'APQ1',
// vocab, dim, 4, 16, 16), per subspace s of 4 dimensions the components of its
// 16 centroids ([s][j][c] f32), then per block of 16 rows of the LM head and
// per pair of subspaces (2p, 2p + 1) 16 bytes: byte r holds row r's code of
// subspace 2p in bits 0-3 and of 2p + 1 in bits 4-7.
// A draft (mtp_pq_head): per subspace the 16 dot products of x with its
// centroids, minus the least of them (every row's sum shifts by the same), in
// units that make the widest subspace span 0..pq_qmax (127 at dim 2048, so a
// row's sum fits 16 bits), rounded to bytes; a row's score is the sum of its
// codes' entries (NEON TBL, 16 rows at a time: mtp_pq_item). About the PQ_K
// best rows (pq_pick) get exact logits from the head itself, each on its
// group of 4 rows (the head's GEMV on those rows: bit for bit the logits of
// the full head), and the draft is the first of the largest of them: the
// full head's argmax whenever that row is among the candidates.
// With u32 24 = N > 0 the file ends in N subspaces (u16, ascending), those
// that move the scores most: the drafts then score the rows by them alone,
// from a copy of their codes made at load (pq_drafts: at N = 256 of 512 half
// the bytes a draft reads), and give PQ_KD rows exact logits.
// ---------------------------------------------------------------------------
        .equ    PQ_HDR, 64
        .equ    PQ_K, 256                       // candidates
        .equ    PQ_KD, 1024                     // by the drafts' subspaces alone
        .equ    PQX_CH, 8                       // candidates an item
        .equ    PQ_CAP, 4096                    // pq_pick's buffer at most: 4 K entries
        .equ    PQ_RB, 64                       // blocks of 16 rows an item
        .equ    PQ_DMAX, 4096                   // dim at most
        .equ    PQ_KEEP, 512                    // the second layer's rows always exact

// int64 mtp_pq_open(const char *path x0, uint64 layer x1) -> 0, or -1: the PQ
// file (layer 0: --mtp-pq's; 1: --head-pq's second layer, which must be that
// file's: its u32 28 is the sum of layer 0's centroids as u32 words) mapped,
// checked against the model (vocab, dim; a Q6_K LM head, whose GEMV gives the
// candidates' logits) and its pages read once; the scores' memory. An "APQ3"
// file (heads.s) serves the drafts as --mtp-pq's, both as --head-pq's.
mtp_pq_open:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x23, x1
        ADR_L   x19, g_ctx
        bl      sys_open_ro
        cmp     x0, #0
        b.lt    9f
        mov     x20, x0                         // fd
        bl      sys_fstat_size
        mov     x21, x0
        mov     x1, x20
        bl      sys_mmap_file
        cmn     x0, #4096
        b.hi    8f
        mov     x22, x0
        mov     x0, x20
        bl      sys_close
        ldr     w9, [x22]
        movz    w10, #0x5041
        movk    w10, #0x3351, lsl #16           // 'APQ3'
        cmp     w9, w10
        b.eq    20f
                                                // its size: 64 + 64 dim +
        ldr     x9, [x19, #CTX_VOCAB_SIZE]      // vocab dim / 8 (+ 4 PQ_KEEP,
        ldr     x10, [x19, #CTX_DIM]            // or + 2 N)
        mul     x11, x9, x10
        lsr     x11, x11, #3
        add     x11, x11, x10, lsl #6
        add     x11, x11, #PQ_HDR
        add     x11, x11, x23, lsl #11          // PQ_KEEP = 512
        subs    x24, x21, x11                   // the bytes of layer 0's list
        b.lo    7f
        cbz     x24, 15f
        cbnz    x23, 7f
15:     ldr     w9, [x22]                       // the header
        movz    w10, #0x5041
        movk    w10, #0x3151, lsl #16           // 'APQ1', 'APQ2'
        add     w10, w10, w23, lsl #24
        cmp     w9, w10
        b.ne    7f
        ldr     w9, [x22, #4]
        ldr     x10, [x19, #CTX_VOCAB_SIZE]
        cmp     x9, x10
        b.ne    7f
        tst     x9, #15                         // whole blocks of 16 rows
        b.ne    7f
        ldr     w9, [x22, #8]
        ldr     x10, [x19, #CTX_DIM]
        cmp     x9, x10
        b.ne    7f
        tst     x9, #31                         // pairs a multiple of 4
        b.ne    7f
        cmp     x9, #PQ_DMAX
        b.hi    7f
        ldr     x9, [x22, #12]                  // 4 dimensions, 16 centroids,
        movz    x10, #4                         // blocks of 16 rows
        movk    x10, #16, lsl #32
        cmp     x9, x10
        b.ne    7f
        ldr     w9, [x22, #20]
        cmp     w9, #16
        b.ne    7f
        cbnz    x23, 16f
        ldr     w9, [x22, #24]                  // the drafts' subspaces: N,
        cmp     x24, x9, lsl #1                 // whole groups of 4 pairs, each
        b.ne    7f                              // one of the file's
        tst     x9, #7
        b.ne    7f
        ldr     x10, [x19, #CTX_DIM]
        cmp     x9, x10, lsr #2
        b.hi    7f
        add     x11, x22, x21
17:     cbz     x9, 12f
        ldrh    w12, [x11, #-2]!
        cmp     x12, x10, lsr #2
        b.hs    7f
        sub     x9, x9, #1
        b       17b
16:
        ldr     w9, [x22, #24]                  // the second layer: its rows,
        cmp     w9, #PQ_KEEP                    // ascending
        b.ne    7f
        add     x9, x22, x21
        sub     x9, x9, #(4 * PQ_KEEP)
        ldr     x10, [x19, #CTX_VOCAB_SIZE]
        mov     x11, #-1
        mov     x12, #0
11:     ldr     w13, [x9, x12, lsl #2]
        cmp     x13, x11
        b.le    7f
        cmp     x13, x10
        b.hs    7f
        mov     x11, x13
        add     x12, x12, #1
        cmp     x12, #PQ_KEEP
        b.lo    11b
        ADR_L   x10, pq_map                     // made for this first layer?
        ldr     x10, [x10]
        cbz     x10, 7f
        add     x10, x10, #PQ_HDR
        ldr     x11, [x19, #CTX_DIM]
        lsl     x11, x11, #6
        movi    v0.4s, #0
13:     ldr     q1, [x10], #16
        add     v0.4s, v0.4s, v1.4s
        subs    x11, x11, #16
        b.ne    13b
        addv    s0, v0.4s
        fmov    w10, s0
        ldr     w11, [x22, #28]
        cmp     w10, w11
        b.ne    7f
        ADR_L   x10, pq_keep
        str     x9, [x10]
12:     ADR_L   x9, g_lmh_wt
        ldr     w9, [x9]
        cmp     w9, #5
        b.ne    6f
        mov     x0, x22
        mov     x1, x21
        bl      pq_touch
        cbnz    x23, 14f
        ldr     x0, [x19, #CTX_VOCAB_SIZE]      // the rows' scores (u16)
        lsl     x0, x0, #1
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    9f
        ADR_L   x9, pq_sc
        str     x0, [x9]
14:     ADR_L   x9, pq_map
        str     x22, [x9, x23, lsl #3]
        add     x10, x22, #PQ_HDR
        ADR_L   x9, pq_cent
        str     x10, [x9, x23, lsl #3]
        ldr     x11, [x19, #CTX_DIM]
        add     x10, x10, x11, lsl #6
        ADR_L   x9, pq_codes
        str     x10, [x9, x23, lsl #3]
        lsr     x11, x11, #2                    // subspaces: a row's sum at
        mov     x12, #65535                     // most 65535, a pair's at most
        udiv    x12, x12, x11                   // 255
        mov     x13, #127
        cmp     x12, x13
        csel    x12, x12, x13, lo
        ucvtf   s0, x12
        ADR_L   x9, pq_qmax
        str     s0, [x9]
        cbz     x24, 18f                        // the drafts' copy
        mov     x0, x22
        add     x1, x22, x21
        sub     x1, x1, x24
        lsr     x2, x24, #1
        bl      pq_drafts
        cbnz    x0, 9f
18:     ADR_L   x1, pq_msg_1
        ADR_L   x9, pq_msg_h
        cmp     x23, #0
        csel    x1, x1, x9, eq
        mov     x0, #2
        bl      write_cstr
        mov     x0, #2
        lsr     x1, x21, #20
        bl      write_u64
        cbz     x24, 19f
        mov     x0, #2
        ADR_L   x1, pq_msg_d
        bl      write_cstr
        ldr     x1, [x19, #CTX_VOCAB_SIZE]      // vocab N / 2 bytes
        mul     x1, x1, x24
        mov     x0, #2
        lsr     x1, x1, #22
        bl      write_u64
19:     mov     x0, #2
        ADR_L   x1, pq_msg_2
        bl      write_cstr
        ADR_L   x9, pq_on                       // (pq_on, or sure_on)
        mov     x10, #1
        str     x10, [x9, x23, lsl #3]
        mov     x0, #0
        b       10f
20:     ADR_L   x9, g_lmh_wt                    // heads.s's file
        ldr     w9, [x9]
        cmp     w9, #5
        b.ne    6f
        mov     x0, x22
        mov     x1, x21
        bl      hq_open
        cbnz    x0, 7f
        mov     x0, x22
        mov     x1, x21
        bl      pq_touch
        ADR_L   x9, pq_on                       // the drafts, and as --head-pq
        mov     x10, #1                         // the trunk too
        str     x10, [x9]
        cbz     x23, 21f
        str     x10, [x9, #8]
21:     ADR_L   x1, pq_msg_f
        ADR_L   x9, pq_msg_fh
        cmp     x23, #0
        csel    x1, x1, x9, eq
        mov     x0, #2
        bl      write_cstr
        mov     x0, #2
        lsr     x1, x21, #20
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, pq_msg_2
        bl      write_cstr
        mov     x0, #0
        b       10f
6:      mov     x0, #2
        ADR_L   x1, pq_msg_q6
        bl      write_cstr
        b       9f
7:      mov     x0, #2
        ADR_L   x1, pq_msg_bad
        bl      write_cstr
        b       9f
8:      mov     x0, x20
        bl      sys_close
9:      mov     x0, #-1
10:     ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void pq_touch(const uint8 *p x0, uint64 n x1): a mapped file's pages in memory
// now, not during the first drafts
pq_touch:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        mov     x2, #MADV_WILLNEED
        bl      sys_madvise
        mov     x9, #0
1:      ldrb    w10, [x19, x9]
        add     x9, x9, #4096
        cmp     x9, x20
        b.lo    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint32 mtp_draft_tok(uint32 next w0, uint64 pos x1) -> x0: the MTP block
// at pos (mtp_step) and its draft of the token at pos + 2: with --mtp-pq by
// mtp_pq_head (the block's forward without the LM head: tf_nohead), else the
// argmax of the head's logits. With --mtp-xrms the head's input adds to the
// sums of squares (mtp_xrms_add), with --head-log it goes to its file
// (mtp_log). mtp_prob: the draft's probability (the
// softmax of the candidates' logits with --mtp-pq; else of all the logits
// when mtp_wantp, 1 otherwise).
mtp_draft_tok:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, pq_on
        ldr     x9, [x9]
        cbz     x9, 1f
        ADR_L   x9, tf_nohead
        mov     x10, #1
        str     x10, [x9]
        mov     x2, #1
        bl      mtp_step
        ADR_L   x9, tf_nohead
        str     xzr, [x9]
        bl      mtp_xrms_add
        mov     x0, #1
        bl      mtp_log
        bl      mtp_pq_head
        ldp     x29, x30, [sp], #16
        ret
1:      mov     x2, #1
        bl      mtp_step
        bl      mtp_xrms_add
        mov     x0, #1
        bl      mtp_log
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_LOGITS]
        ldr     x1, [x9, #CTX_VOCAB_SIZE]
        bl      argmax_f32
        fmov    s0, #1.0
        ADR_L   x9, mtp_wantp
        ldr     x9, [x9]
        cbz     x9, 2f
        str     x0, [sp, #-16]!
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_BUF_LOGITS]
        ldr     s0, [x10, x0, lsl #2]
        mov     x0, x10
        ldr     x1, [x9, #CTX_VOCAB_SIZE]
        bl      logits_prob
        ldr     x0, [sp], #16
2:      ADR_L   x9, mtp_prob
        str     s0, [x9]
        ldp     x29, x30, [sp], #16
        ret

// float logits_prob(const float *l x0, uint64 n x1, float best s0) -> s0:
// 1 / the sum of exp(l - best) over the n logits (a multiple of 4; best their
// largest): the softmax of the largest. Leaf, x9, v0-v5, v18-v31.
logits_prob:
        dup     v18.4s, v0.s[0]
        EXP_CONSTS
        movi    v19.4s, #0
1:      ldr     q0, [x0], #16
        fsub    v0.4s, v0.4s, v18.4s
        EXP1    v0, v1, v2, v3, v4, v5
        fadd    v19.4s, v19.4s, v0.4s
        subs    x1, x1, #4
        b.hi    1b
        faddp   v19.4s, v19.4s, v19.4s
        faddp   s19, v19.2s
        fmov    s0, #1.0
        fdiv    s0, s0, s19
        ret

// int64 pq_drafts(const uint8 *file x0, const uint16 *list x1, uint64 N x2) ->
// 0, or -1 (no memory): the codes of the N subspaces of the list, as the
// file's (pairs of the list's subspaces in turn), into memory of their own
// (pq_dcodes), and their centroids into pq_dcent
pq_drafts:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_VOCAB_SIZE]
        mul     x0, x0, x2
        lsr     x0, x0, #1
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    8f
        ADR_L   x9, pq_dcodes
        str     x0, [x9]
        ADR_L   x9, pq_dlist
        str     x20, [x9]
        ADR_L   x9, pq_dn
        str     x21, [x9]
        ADR_L   x9, pq_dcent
        add     x10, x19, #PQ_HDR
        mov     x11, #0
1:      ldrh    w12, [x20, x11, lsl #1]
        add     x12, x10, x12, lsl #8
        mov     x13, #4
2:      ld1     {v0.16b-v3.16b}, [x12], #64
        st1     {v0.16b-v3.16b}, [x9], #64
        subs    x13, x13, #1
        b.ne    2b
        add     x11, x11, #1
        cmp     x11, x21
        b.lo    1b
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        ldr     x11, [x9, #CTX_VOCAB_SIZE]
        lsr     x11, x11, #4                    // blocks
        add     x12, x19, #PQ_HDR
        add     x12, x12, x10, lsl #6           // the block's codes
        movi    v31.16b, #0x0f
3:      mov     x13, #0
4:      add     x14, x20, x13, lsl #1
        ldrh    w15, [x14]                      // the pair's subspaces: a's code
        ldrh    w16, [x14, #2]                  // goes to bits 0-3, b's to 4-7
        lsr     x17, x15, #1
        ldr     q0, [x12, x17, lsl #4]
        lsr     x17, x16, #1
        ldr     q1, [x12, x17, lsl #4]
        tbz     w15, #0, 5f
        ushr    v0.16b, v0.16b, #4
5:      tbnz    w16, #0, 6f
        shl     v1.16b, v1.16b, #4
6:      mov     v2.16b, v31.16b
        bsl     v2.16b, v0.16b, v1.16b
        str     q2, [x0], #16
        add     x13, x13, #2
        cmp     x13, x21
        b.lo    4b
        add     x12, x12, x10, lsl #1           // 2 dim bytes a block
        subs    x11, x11, #1
        b.ne    3b
        mov     x0, #0
        b       9f
8:      mov     x0, #-1
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// float pq_prob(uint64 n x0, float best s0) -> s0: 1 / the sum of exp(l -
// best) over the logits of the groups of the n candidates (pq_out; pq_br in
// order, so a group shared by candidates comes once): the softmax of the
// largest among them. Leaf, x9-x14, v0-v5, v18-v31.
pq_prob:
        dup     v18.4s, v0.s[0]
        EXP_CONSTS
        movi    v19.4s, #0
        ADR_L   x10, pq_br
        ADR_L   x11, pq_out
        mov     x12, #0
        mov     w13, #-1                        // the group before (none)
1:      cmp     x12, x0
        b.hs    2f
        ldr     w14, [x10, x12, lsl #2]
        and     w14, w14, #~3
        cmp     w14, w13
        b.eq    3f
        mov     w13, w14
        ldr     q0, [x11, x12, lsl #4]
        fsub    v0.4s, v0.4s, v18.4s
        EXP1    v0, v1, v2, v3, v4, v5
        fadd    v19.4s, v19.4s, v0.4s
3:      add     x12, x12, #1
        b       1b
2:      faddp   v19.4s, v19.4s, v19.4s
        faddp   s19, v19.2s
        fmov    s0, #1.0
        fdiv    s0, s0, s19
        ret

// uint32 mtp_pq_head(void) -> x0: the draft for buf_x (the MTP block's head
// mixer output) as described above; with no candidate (no score above 0) the
// head over all rows. By heads.s's file: hq_draft.
mtp_pq_head:
        ADR_L   x9, hq_map
        ldr     x9, [x9]
        cbnz    x9, hq_draft
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x19, g_ctx
        ldr     x0, [x19, #CTX_BUF_X]           // the tables
        ADR_L   x1, pq_cent
        ldr     x1, [x1]
        ldr     x4, [x19, #CTX_DIM]
        lsr     x4, x4, #2
        ADR_L   x9, pq_dn
        ldr     x9, [x9]
        cbz     x9, 7f
        mov     x4, x9                          // of the drafts' subspaces: their
        ADR_L   x10, pq_dlist                   // parts of x in turn
        ldr     x10, [x10]
        ADR_L   x11, pq_dx
6:      ldrh    w12, [x10], #2
        ldr     q0, [x0, x12, lsl #4]
        str     q0, [x11], #16
        subs    x9, x9, #1
        b.ne    6b
        ADR_L   x0, pq_dx
        ADR_L   x1, pq_dcent
7:      ADR_L   x2, pq_lut8
        ADR_L   x3, pq_lutf
        bl      pq_lut
        ADR_L   x0, mtp_pq_item                 // the scores
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        lsr     x1, x1, #4
        add     x1, x1, #(PQ_RB - 1)
        lsr     x1, x1, #6                      // PQ_RB = 64
        bl      tp_for
        ADR_L   x0, pq_sc
        ldr     x0, [x0]
        mov     x1, #PQ_K
        mov     x2, #PQ_KD
        ADR_L   x9, pq_dn
        ldr     x9, [x9]
        cmp     x9, #0
        csel    x1, x1, x2, eq
        bl      pq_pick                         // the candidates
        mov     x20, x0
        ADR_L   x9, pq_nc
        str     x0, [x9]
        cbz     x20, 5f
        ldr     x0, [x19, #CTX_BUF_X]           // their groups' logits: x as
        ldr     x1, [x19, #CTX_DIM]             // the head's GEMV takes it
        bl      quantize_x_q8_0
        ADR_L   x0, mtp_pqx_item
        add     x1, x20, #(PQX_CH - 1)
        lsr     x1, x1, #3                      // PQX_CH = 8
        bl      tp_for
        ADR_L   x9, pq_br                       // the first of the largest
        ADR_L   x10, pq_out
        ldr     w11, [x9]
        and     w0, w11, #~3
        ldr     s0, [x10]
        mov     x12, #0                         // candidate j
1:      ldr     w11, [x9, x12, lsl #2]
        and     w11, w11, #~3
        add     x13, x10, x12, lsl #4
        mov     x14, #0                         // its row r0 + lane
2:      ldr     s1, [x13, x14, lsl #2]
        add     w15, w11, w14
        fcmp    s1, s0
        b.gt    3f
        b.ne    4f
        cmp     w15, w0
        b.hs    4f
3:      fmov    s0, s1
        mov     w0, w15
4:      add     x14, x14, #1
        cmp     x14, #4
        b.lo    2b
        add     x12, x12, #1
        cmp     x12, x20
        b.lo    1b
        mov     w21, w0                         // its probability among them
        mov     x0, x20
        bl      pq_prob
        ADR_L   x9, mtp_prob
        str     s0, [x9]
        mov     w0, w21
        b       9f
5:      ADR_L   x9, mtp_prob                    // no candidate (an unsure
        str     wzr, [x9]                       // draft: no more after it): the
        ADR_L   x0, g_lmh_ptr                   // head
        ldr     x0, [x0]
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_BUF_LOGITS]
        ldr     x3, [x19, #CTX_VOCAB_SIZE]
        ldr     x4, [x19, #CTX_DIM]
        ADR_L   x9, g_lmh_wt
        ldr     w10, [x9]
        mov     x9, #40
        mul     x10, x10, x9
        ADR_L   x9, g_ktab
        str     x10, [x9]
        bl      tp_matmul
        ldr     x0, [x19, #CTX_BUF_LOGITS]
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        bl      argmax_f32
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void pq_lut(const float *x x0, const float *cent x1, uint8 *lut x2, float
// *tmp x3, uint64 subspaces x4): tmp[s][c] = sum_j cent[s][j][c] x[4 s + j]
// (j in order) minus the least over c; lut[s][c] = round(tmp[s][c] * pq_qmax /
// the largest range of the subspaces), at most pq_qmax; pq_unit: what 1 in lut
// stands for (0: every range is 0, or x is not finite)
pq_lut:
        stp     x29, x30, [sp, #-16]!
        bl      pq_range
        ldp     x29, x30, [sp], #16
        movi    v27.4s, #0
        ADR_L   x10, pq_unit
        str     wzr, [x10]
        fcmp    s26, #0.0
        b.le    pq_fill
        ADR_L   x9, pq_qmax
        ldr     s27, [x9]
        fdiv    s28, s26, s27
        str     s28, [x10]
        fdiv    s27, s27, s26

// void pq_fill(uint8 *lut x2, const float *tmp x3, uint64 subspaces x4, float
// scale s27): lut = round(tmp scale). Leaf.
pq_fill:
        dup     v27.4s, v27.s[0]
3:      ld1     {v20.4s-v23.4s}, [x3], #64
        fmul    v20.4s, v20.4s, v27.4s
        fmul    v21.4s, v21.4s, v27.4s
        fmul    v22.4s, v22.4s, v27.4s
        fmul    v23.4s, v23.4s, v27.4s
        fcvtnu  v20.4s, v20.4s
        fcvtnu  v21.4s, v21.4s
        fcvtnu  v22.4s, v22.4s
        fcvtnu  v23.4s, v23.4s
        uqxtn   v20.4h, v20.4s
        uqxtn2  v20.8h, v21.4s
        uqxtn   v22.4h, v22.4s
        uqxtn2  v22.8h, v23.4s
        uqxtn   v20.8b, v20.8h
        uqxtn2  v20.16b, v22.8h
        str     q20, [x2], #16
        subs    x4, x4, #1
        b.ne    3b
        ret

// float pq_range(const float *x x0, const float *cent x1, float *tmp x3,
// uint64 subspaces x4) -> s26: pq_lut's tmp and the largest range, s25 the sum
// of the entries taken off (each subspace's least). Leaf; x2-x4 as they were.
pq_range:
        mov     x5, x3
        mov     x6, x4
        movi    v26.4s, #0                      // the largest range
        movi    v25.4s, #0                      // the least entries' sum
1:      ldr     q0, [x0], #16
        ld1     {v4.4s-v7.4s}, [x1], #64
        fmul    v20.4s, v4.4s, v0.s[0]
        fmul    v21.4s, v5.4s, v0.s[0]
        fmul    v22.4s, v6.4s, v0.s[0]
        fmul    v23.4s, v7.4s, v0.s[0]
        ld1     {v4.4s-v7.4s}, [x1], #64
        fmla    v20.4s, v4.4s, v0.s[1]
        fmla    v21.4s, v5.4s, v0.s[1]
        fmla    v22.4s, v6.4s, v0.s[1]
        fmla    v23.4s, v7.4s, v0.s[1]
        ld1     {v4.4s-v7.4s}, [x1], #64
        fmla    v20.4s, v4.4s, v0.s[2]
        fmla    v21.4s, v5.4s, v0.s[2]
        fmla    v22.4s, v6.4s, v0.s[2]
        fmla    v23.4s, v7.4s, v0.s[2]
        ld1     {v4.4s-v7.4s}, [x1], #64
        fmla    v20.4s, v4.4s, v0.s[3]
        fmla    v21.4s, v5.4s, v0.s[3]
        fmla    v22.4s, v6.4s, v0.s[3]
        fmla    v23.4s, v7.4s, v0.s[3]
        fmin    v16.4s, v20.4s, v21.4s
        fmin    v17.4s, v22.4s, v23.4s
        fmin    v16.4s, v16.4s, v17.4s
        fminv   s16, v16.4s
        fmax    v17.4s, v20.4s, v21.4s
        fmax    v18.4s, v22.4s, v23.4s
        fmax    v17.4s, v17.4s, v18.4s
        fmaxv   s17, v17.4s
        fsub    s17, s17, s16
        fmax    s26, s26, s17
        fadd    s25, s25, s16
        dup     v16.4s, v16.s[0]
        fsub    v20.4s, v20.4s, v16.4s
        fsub    v21.4s, v21.4s, v16.4s
        fsub    v22.4s, v22.4s, v16.4s
        fsub    v23.4s, v23.4s, v16.4s
        st1     {v20.4s-v23.4s}, [x5], #64
        subs    x6, x6, #1
        b.ne    1b
        ret

// void mtp_pq_item(uint64 i x0, uint64 variant x1): the scores of the rows of
// blocks [PQ_RB i, PQ_RB (i + 1)) of 16 rows (pq_scan)
mtp_pq_item:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        lsr     x10, x10, #4                    // blocks
        lsl     x11, x0, #6                     // b0 = PQ_RB i
        add     x12, x11, #PQ_RB
        cmp     x12, x10
        csel    x12, x12, x10, lo
        sub     x4, x12, x11                    // its blocks
        ADR_L   x0, pq_dcodes                   // the drafts' subspaces, or all
        ldr     x0, [x0]
        ADR_L   x13, pq_dn
        ldr     x13, [x13]
        cbnz    x13, 1f
        ADR_L   x0, pq_codes
        ldr     x0, [x0]
        ldr     x13, [x9, #CTX_DIM]
        lsr     x13, x13, #2
1:      mul     x14, x11, x13
        add     x0, x0, x14, lsl #3             // a block: 8 bytes a subspace
        ADR_L   x1, pq_lut8
        ADR_L   x2, pq_sc
        ldr     x2, [x2]
        add     x2, x2, x11, lsl #5             // 16 scores a block
        lsr     x3, x13, #1                     // pairs of subspaces
        b       pq_scan

// void pq_scan(const uint8 *codes x0, const uint8 *lut x1, uint16 *out x2,
// uint64 pairs x3 (a multiple of 4), uint64 blocks x4): per block of 16 rows
// their 16 sums of the tables' entries of their codes (lut: 16 bytes per
// subspace) into out. A pair of entries is added in bytes (at most 2 * 127),
// then into four u16 sums of even and odd pairs. Leaf.
        .equ    PQ_PF, 1024                     // its prefetch distance
pq_scan:
        movi    v31.16b, #0x0f
1:      movi    v24.8h, #0
        movi    v25.8h, #0
        movi    v26.8h, #0
        movi    v27.8h, #0
        mov     x9, x1
        mov     x10, x3
2:      prfm    pldl1strm, [x0, #PQ_PF]
        ld1     {v0.16b-v3.16b}, [x0], #64
        ld1     {v4.16b-v7.16b}, [x9], #64
        ld1     {v16.16b-v19.16b}, [x9], #64
        and     v20.16b, v0.16b, v31.16b
        ushr    v21.16b, v0.16b, #4
        and     v22.16b, v1.16b, v31.16b
        ushr    v23.16b, v1.16b, #4
        tbl     v20.16b, {v4.16b}, v20.16b
        tbl     v21.16b, {v5.16b}, v21.16b
        tbl     v22.16b, {v6.16b}, v22.16b
        tbl     v23.16b, {v7.16b}, v23.16b
        add     v20.16b, v20.16b, v21.16b
        add     v22.16b, v22.16b, v23.16b
        uaddw   v24.8h, v24.8h, v20.8b
        uaddw2  v25.8h, v25.8h, v20.16b
        uaddw   v26.8h, v26.8h, v22.8b
        uaddw2  v27.8h, v27.8h, v22.16b
        and     v20.16b, v2.16b, v31.16b
        ushr    v21.16b, v2.16b, #4
        and     v22.16b, v3.16b, v31.16b
        ushr    v23.16b, v3.16b, #4
        tbl     v20.16b, {v16.16b}, v20.16b
        tbl     v21.16b, {v17.16b}, v21.16b
        tbl     v22.16b, {v18.16b}, v22.16b
        tbl     v23.16b, {v19.16b}, v23.16b
        add     v20.16b, v20.16b, v21.16b
        add     v22.16b, v22.16b, v23.16b
        uaddw   v24.8h, v24.8h, v20.8b
        uaddw2  v25.8h, v25.8h, v20.16b
        uaddw   v26.8h, v26.8h, v22.8b
        uaddw2  v27.8h, v27.8h, v22.16b
        subs    x10, x10, #4
        b.ne    2b
        add     v24.8h, v24.8h, v26.8h
        add     v25.8h, v25.8h, v27.8h
        st1     {v24.8h, v25.8h}, [x2], #32
        subs    x4, x4, #1
        b.ne    1b
        ret

// uint64 pq_pick(const uint16 *sc x0, uint64 K x1) -> x0: the candidates'
// rows in pq_br (in order), about the K rows (a multiple of 8, at most PQ_CAP
// / 4) of the largest scores in sc: rows that tie at the threshold may be
// left out, and none is a candidate without a score above 0; every row left
// out has a score of at most pq_thr. The buffer pq_bs / pq_br (x14 / x15, x13
// entries, 4 K at most: x8) keeps the rows above the threshold T (w12, and
// v30 in each lane); full, it keeps only those above the K-th largest (x19)
// of its scores, which becomes T (pq_cut).
pq_pick:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x9, x0
        mov     x19, x1                         // K
        lsl     x8, x1, #2                      // the buffer's entries
        ADR_L   x10, g_ctx
        ldr     x10, [x10, #CTX_VOCAB_SIZE]
        ADR_L   x14, pq_bs
        ADR_L   x15, pq_br
        mov     x13, #0
        mov     w12, #0
        movi    v30.8h, #0
        mov     x11, #0
1:      str     xzr, [x14, x11, lsl #3]         // the buffer's scores 0
        add     x11, x11, #1
        cmp     x11, x19
        b.lo    1b
        mov     x11, #0                         // row
2:      cmp     x11, x10
        b.hs    6f
        add     x16, x9, x11, lsl #1
        ldr     q0, [x16]
        cmhi    v1.8h, v0.8h, v30.8h
        umaxv   h1, v1.8h
        fmov    w16, s1
        cbnz    w16, 3f
        add     x11, x11, #8
        b       2b
3:      add     x17, x11, #8                    // one of the 8 above T: each
4:      ldrh    w16, [x9, x11, lsl #1]          // against T in turn
        cmp     w16, w12
        b.ls    5f
        strh    w16, [x14, x13, lsl #1]
        str     w11, [x15, x13, lsl #2]
        add     x13, x13, #1
        cmp     x13, x8
        b.lo    5f
        bl      pq_cut
5:      add     x11, x11, #1
        cmp     x11, x17
        b.lo    4b
        b       2b
6:      cmp     x13, x19
        b.ls    7f
        bl      pq_cut
7:      mov     x0, x13
        ADR_L   x9, pq_thr
        str     w12, [x9]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// pq_cut (pq_pick): T = the K-th (x19) largest of the scores at x14 (4 K = x8
// of them, the unused ones 0), then only the x13 entries above it kept, in
// order, and the rest of the scores 0; x13, w12, v30 updated. Leaf; clobbers
// x0-x7, v1-v5.
pq_cut:
        mov     w0, #0                          // count(>= lo) >= K
        mov     w1, #65536                      // count(>= hi) < K
1:      sub     w2, w1, w0
        cmp     w2, #1
        b.ls    3f
        add     w2, w0, w1
        lsr     w2, w2, #1
        dup     v1.8h, w2
        movi    v2.8h, #0
        mov     x3, #0
        mov     x6, x14
2:      ldr     q3, [x6], #16
        cmhs    v4.8h, v3.8h, v1.8h
        sub     v2.8h, v2.8h, v4.8h
        add     x3, x3, #8
        cmp     x3, x8
        b.lo    2b
        uaddlv  s5, v2.8h
        fmov    w4, s5
        cmp     w4, w19
        csel    w0, w2, w0, hs
        csel    w1, w1, w2, hs
        b       1b
3:      mov     w12, w0
        dup     v30.8h, w12
        mov     x5, #0
        mov     x3, #0
4:      cmp     x3, x13
        b.hs    6f
        ldrh    w6, [x14, x3, lsl #1]
        cmp     w6, w12
        b.ls    5f
        ldr     w7, [x15, x3, lsl #2]
        strh    w6, [x14, x5, lsl #1]
        str     w7, [x15, x5, lsl #2]
        add     x5, x5, #1
5:      add     x3, x3, #1
        b       4b
6:      mov     x3, x5
7:      cmp     x3, x8
        b.hs    8f
        strh    wzr, [x14, x3, lsl #1]
        add     x3, x3, #1
        b       7b
8:      mov     x13, x5
        ret

// void mtp_pqx_item(uint64 i x0, uint64 variant x1): the logits of the groups
// of 4 rows of candidates j = PQX_CH i .. by the calling core's Q6_K GEMV of
// the head on those rows alone (the same sums as over all rows) into
// pq_out[4 j ..]
mtp_pqx_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        lsl     x19, x0, #3
        mov     x21, x1
        add     x20, x19, #PQX_CH
        ADR_L   x9, pq_nc
        ldr     x9, [x9]
        cmp     x20, x9
        csel    x20, x20, x9, lo
1:      ADR_L   x9, pq_br
        ldr     w3, [x9, x19, lsl #2]
        and     x3, x3, #~3                     // r0
        ADR_L   x10, pq_out
        add     x10, x10, x19, lsl #4
        mov     x1, x21
        bl      pqx_go
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    1b
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// pqx_go: the logits of the group of 4 rows at x3 into x10, by variant x1
pqx_go:
        sub     x10, x10, x3, lsl #2            // out[r0] at x10
        ADR_L   x11, pqx_kernels
        ldr     x11, [x11, x1, lsl #3]
        ADR_L   x0, g_lmh_ptr
        ldr     x0, [x0]
        ADR_L   x12, g_mm_delta
        ldr     x12, [x12]
        add     x0, x0, x12                     // the repacked head
        mov     x1, x10
        ADR_L   x9, g_ctx
        ldr     x2, [x9, #CTX_DIM]
        add     x4, x3, #4
        br      x11

// ---------------------------------------------------------------------------
// The trunk's next tokens by PQ scores (--mtp-spec with --head-pq): the argmax
// of all rows, or the whole head when no margin vouches for it. The file of
// --mtp-pq is the first layer; --head-pq's holds the same codes of what the
// first leaves of each row, so that both scores together are about 1.7 times
// closer to the logits.
//
// For each x (sure_check): every row's score u, the about SURE_K rows with the
// largest, and the exact logits of their groups of 4 rows (as mtp_pq_head) and
// of the groups of the PQ_KEEP rows whose errors are the largest. The rows
// left out have u <= T, the threshold. The groups hold other rows too, a
// sample of the error e = logit - u unit of the rows left out: its mean m and
// deviation s. A row left out could beat the best logit L found only with an
// error of at least L - T unit; when that is SURE_Z or more deviations above
// m, L's row is taken. Else the second layer's scores are added and the same
// is done again, and when that does not do either, the whole head runs for
// this x. This rests on how the errors are distributed (the largest seen, and
// the choice of SURE_Z: results/qwen4.txt), it is no proof: hence an option.
// ---------------------------------------------------------------------------
        .ifndef SURE_K
        .equ    SURE_K, 1024                    // candidates
        .endif
        .ifndef SURE_Z
        .equ    SURE_Z, 13                      // deviations
        .endif
        .equ    SURE_MIN, 512                   // rows in the sample at least
        .equ    SURE_CH, 16                     // groups an item
        .equ    SURE_SB, 8                      // blocks a scan before the next x
        .equ    SURE_G, SURE_K + PQ_KEEP        // groups at most

// void mtp_sure_heads(uint64 n x0, uint64 m x1, const uint64 *dr x2): the
// trunk's next tokens after positions n - 1 .. n + m - 2 of the last
// q35_prefill (1 <= m <= SPEC_BMAX) into hn_tok, up to the first that is not
// its draft dr[i] (i < m - 1; the later ones are not needed): the final
// mixers of the m rows, the PQ scores of all m in one sweep of the codes
// (SURE_SB blocks for each x in turn, the codes from the core's cache after
// the first), then x by x the candidates (mtp_sure1). By heads.s's file:
// hq_trunk.
mtp_sure_heads:
        ADR_L   x9, hq_map
        ldr     x9, [x9]
        cbnz    x9, hq_trunk
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        ADR_L   x19, g_ctx
        mov     x20, x0
        mov     x21, x1
        mov     x23, x2
        ADR_L   x9, sure_m
        str     x21, [x9]
        ADR_L   x9, sure_st                     // the scores [m][vocab] u16, the
        ldr     x0, [x9]                        // x rows [m][dim] f32 (once)
        cbnz    x0, 1f
        ldr     x0, [x19, #CTX_VOCAB_SIZE]
        lsl     x0, x0, #1
        ldr     x1, [x19, #CTX_DIM]
        add     x0, x0, x1, lsl #2
        mov     x1, #SPEC_BMAX
        mul     x0, x0, x1
        bl      sys_mmap_anon
        ADR_L   x9, sure_st
        str     x0, [x9]
1:      mov     x22, #0                         // each row's final mixer, its
2:      add     x0, x20, x22                    // tables
        bl      q4_pf_final
        mov     x0, x22
        bl      sure_row
        ldr     x1, [x19, #CTX_BUF_X]
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        bl      mtp_copy
        ldr     x0, [x19, #CTX_BUF_X]
        ADR_L   x1, pq_cent
        ldr     x1, [x1]
        ADR_L   x2, sure_lut
        mov     x9, #(PQ_DMAX * 4)
        madd    x2, x22, x9, x2
        ADR_L   x3, pq_lutf
        ldr     x4, [x19, #CTX_DIM]
        lsr     x4, x4, #2
        bl      pq_lut
        ADR_L   x9, pq_unit
        ldr     w10, [x9]
        ADR_L   x9, sure_unit
        str     w10, [x9, x22, lsl #2]
        add     x22, x22, #1
        cmp     x22, x21
        b.lo    2b
        ADR_L   x0, mtp_sure_scan
        ldr     x1, [x19, #CTX_VOCAB_SIZE]
        lsr     x1, x1, #4
        add     x1, x1, #(PQ_RB - 1)
        lsr     x1, x1, #6
        bl      tp_for
        mov     x22, #0
3:      mov     x0, x22
        bl      mtp_sure1
        ADR_L   x9, hn_tok
        str     x0, [x9, x22, lsl #3]
        add     x10, x22, #1
        cmp     x10, x21
        b.hs    4f
        ldr     x11, [x23, x22, lsl #3]         // its draft refused: the rest
        mov     x22, x10                        // is not looked at
        cmp     x11, x0
        b.eq    3b
4:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// sure_row(uint64 i x0) -> x0: mtp_sure_heads' f32 row of x i. Leaf, x9-x11.
sure_row:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        ldr     x11, [x9, #CTX_DIM]
        mul     x0, x0, x11
        mov     x11, #SPEC_BMAX
        mul     x10, x10, x11
        ADR_L   x9, sure_st
        ldr     x9, [x9]
        add     x9, x9, x10, lsl #1
        add     x0, x9, x0, lsl #2
        ret

// void mtp_sure_scan(uint64 i x0): the PQ scores of blocks [PQ_RB i, PQ_RB (i
// + 1)) of 16 rows for each of the sure_m x (pq_scan), SURE_SB blocks at a time
mtp_sure_scan:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x9, g_ctx
        ldr     x24, [x9, #CTX_VOCAB_SIZE]
        ldr     x23, [x9, #CTX_DIM]
        lsr     x10, x24, #4                    // blocks
        lsl     x19, x0, #6                     // b
        add     x20, x19, #PQ_RB
        cmp     x20, x10
        csel    x20, x20, x10, lo               // the end
        ADR_L   x9, sure_m
        ldr     x25, [x9]
1:      sub     x26, x20, x19                   // blocks now
        cmp     x26, #SURE_SB
        mov     x9, #SURE_SB
        csel    x26, x26, x9, lo
        mov     x21, #0                         // x
2:      ADR_L   x0, pq_codes
        ldr     x0, [x0]
        mul     x9, x19, x23
        add     x0, x0, x9, lsl #1              // a block: 2 dim bytes
        ADR_L   x1, sure_lut
        mov     x9, #(PQ_DMAX * 4)
        madd    x1, x21, x9, x1
        ADR_L   x2, sure_st
        ldr     x2, [x2]
        mul     x9, x21, x24
        add     x2, x2, x9, lsl #1
        add     x2, x2, x19, lsl #5             // 16 scores a block
        lsr     x3, x23, #3
        mov     x4, x26
        bl      pq_scan
        add     x21, x21, #1
        cmp     x21, x25
        b.lo    2b
        add     x19, x19, x26
        cmp     x19, x20
        b.lo    1b
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// uint32 mtp_sure1(uint64 i x0) -> x0: the argmax of the whole head for x i
// of mtp_sure_heads (the first of the largest, as argmax_f32)
mtp_sure1:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, g_ctx
        mov     x21, x0                         // i
        bl      sure_row
        mov     x1, x0
        ldr     x0, [x19, #CTX_BUF_X]           // x as the head's GEMV takes it
        ldr     x2, [x19, #CTX_DIM]             // (buf_x and q8_xq)
        lsl     x2, x2, #2
        bl      mtp_copy
        ldr     x0, [x19, #CTX_BUF_X]
        ldr     x1, [x19, #CTX_DIM]
        bl      quantize_x_q8_0
        ADR_L   x9, sure_n
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        ADR_L   x9, sure_best                   // no logit yet
        mov     w10, #-1
        str     w10, [x9, #4]
        ADR_L   x9, sure_st
        ldr     x22, [x9]
        ldr     x9, [x19, #CTX_VOCAB_SIZE]
        mul     x9, x9, x21
        add     x22, x22, x9, lsl #1            // its scores
        ADR_L   x9, sure_unit
        ldr     w10, [x9, x21, lsl #2]
        ADR_L   x9, sure_u
        str     w10, [x9]
        mov     x0, x22
        bl      sure_check
        cmn     x0, #1
        b.ne    9f
        ADR_L   x9, sure_two
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        mov     x0, x22                         // the second layer's scores to
        bl      sure_second                     // them
        cbnz    x0, 8f
        mov     x0, x22
        bl      sure_check
        cmn     x0, #1
        b.ne    9f
8:      ADR_L   x9, sure_full
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        ldr     x1, [x19, #CTX_BUF_X]           // the whole head
        bl      mtp_full_head
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// int64 sure_second(uint16 *u x0) -> 0, or -1 (u as it was): the second
// layer's scores for buf_x added to u, in sure_u's unit. Its tables have a
// unit 2^k times finer (k from -3, coarser, to 6), the most their bytes hold;
// its sums are rounded to u's. -1 when that unit is 0 or k would be less.
sure_second:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, sure_z
        str     x0, [x9]
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_X]
        ldr     x4, [x9, #CTX_DIM]
        lsr     x4, x4, #2
        ADR_L   x1, pq_cent
        ldr     x1, [x1, #8]
        ADR_L   x3, pq_lutf
        bl      pq_range
        ADR_L   x9, pq_qmax
        ldr     s0, [x9]
        ADR_L   x9, sure_u
        ldr     s1, [x9]
        mov     x0, #-1
        fcmp    s1, #0.0
        b.le    9f                              // (or NaN)
        fdiv    s0, s0, s26
        fmul    s0, s0, s1                      // its best scale / u's
        fmov    w9, s0
        ubfx    w9, w9, #23, #8
        sub     w9, w9, #127                    // k = its log2, down
        cmn     w9, #3
        b.lt    9f
        mov     w10, #6
        cmp     w9, w10
        csel    w9, w9, w10, lt
        neg     w10, w9
        ADR_L   x11, sure_sh
        str     w10, [x11]
        add     w9, w9, #127                    // 2^k
        lsl     w9, w9, #23
        fmov    s27, w9
        fdiv    s27, s27, s1
        ADR_L   x2, pq_lut8
        bl      pq_fill
        ADR_L   x0, mtp_sure_scan2
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_VOCAB_SIZE]
        lsr     x1, x1, #4
        add     x1, x1, #(PQ_RB - 1)
        lsr     x1, x1, #6
        bl      tp_for
        mov     x0, #0
9:      ldp     x29, x30, [sp], #16
        ret

// void mtp_sure_scan2(uint64 i x0): the second layer's scores of blocks [PQ_RB
// i, PQ_RB (i + 1)) of 16 rows (into pq_sc), rounded, added to sure_z's
mtp_sure_scan2:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        lsr     x10, x10, #4                    // blocks
        lsl     x19, x0, #6                     // b0 = PQ_RB i
        add     x12, x19, #PQ_RB
        cmp     x12, x10
        csel    x12, x12, x10, lo
        sub     x20, x12, x19                   // its blocks
        ldr     x13, [x9, #CTX_DIM]
        ADR_L   x0, pq_codes
        ldr     x0, [x0, #8]
        mul     x14, x19, x13
        add     x0, x0, x14, lsl #1
        ADR_L   x1, pq_lut8
        ADR_L   x2, pq_sc
        ldr     x2, [x2]
        add     x2, x2, x19, lsl #5
        lsr     x3, x13, #3
        mov     x4, x20
        bl      pq_scan
        ADR_L   x9, pq_sc
        ldr     x9, [x9]
        add     x9, x9, x19, lsl #5
        ADR_L   x10, sure_z
        ldr     x10, [x10]
        add     x10, x10, x19, lsl #5
        ADR_L   x11, sure_sh
        ldr     w11, [x11]
        dup     v0.8h, w11
1:      ldp     q1, q2, [x9], #32
        ldp     q3, q4, [x10]
        uqrshl  v1.8h, v1.8h, v0.8h             // (v0 negative: to the right,
        uqrshl  v2.8h, v2.8h, v0.8h             // rounded)
        uqadd   v3.8h, v3.8h, v1.8h
        uqadd   v4.8h, v4.8h, v2.8h
        stp     q3, q4, [x10], #32
        subs    x20, x20, #1
        b.ne    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// int64 sure_check(const uint16 *u x0) -> x0: the row of the largest logit
// when the margin vouches for it, else -1 (as described above). The unit of u
// is sure_u; sure_best holds the best logit of the checks for this x so far
// (f32, row; row -1: none), and takes the best of this one.
sure_check:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x1, #SURE_K
        bl      pq_pick
        cbz     x0, 8f
        ADR_L   x9, pq_br                       // the groups of the candidates
        add     x10, x9, x0, lsl #2             // and of the rows always exact:
        ADR_L   x11, pq_keep                    // both ascending
        ldr     x11, [x11]
        add     x12, x11, #(4 * PQ_KEEP)
        ADR_L   x13, sure_g
        mov     x20, #0                         // groups
        mov     w14, #-1                        // the last one
1:      mov     w15, #-1
        mov     w16, #-1
        cmp     x9, x10
        b.hs    2f
        ldr     w15, [x9]
        lsr     w15, w15, #2
2:      cmp     x11, x12
        b.hs    3f
        ldr     w16, [x11]
        lsr     w16, w16, #2
3:      cmp     w15, w16
        csel    w17, w15, w16, lo
        cmn     w17, #1
        b.eq    5f
        add     x2, x9, #4
        cmp     w15, w17
        csel    x9, x2, x9, eq
        add     x2, x11, #4
        cmp     w16, w17
        csel    x11, x2, x11, eq
        cmp     w17, w14
        b.eq    1b
        mov     w14, w17
        str     w17, [x13, x20, lsl #2]
        add     x20, x20, #1
        b       1b
5:      ADR_L   x9, sure_gn
        str     x20, [x9]
        ADR_L   x0, mtp_sure_item
        add     x1, x20, #(SURE_CH - 1)
        lsr     x1, x1, #4                      // SURE_CH = 16
        bl      tp_for
        ADR_L   x9, sure_g                      // the largest logit, and the
        ADR_L   x10, sure_out                   // sample: n, sum e, sum e^2
        ADR_L   x11, pq_thr                     // (f64)
        ldr     w11, [x11]                      // T
        ADR_L   x12, sure_u
        ldr     s16, [x12]                      // unit
        ADR_L   x12, sure_best
        ldr     s0, [x12]
        ldr     w0, [x12, #4]                   // its row
        ADR_L   x2, pq_keep
        ldr     x2, [x2]
        add     x3, x2, #(4 * PQ_KEEP)
        movi    d18, #0
        movi    d19, #0
        mov     x13, #0                         // n
        mov     x12, #0                         // group j
1:      ldr     w14, [x9, x12, lsl #2]
        lsl     w14, w14, #2                    // its row
        mov     x16, #4
2:      ldr     s1, [x10], #4
        cmn     w0, #1
        b.eq    3f
        fcmp    s1, s0
        b.gt    3f
        b.ne    4f
        cmp     w14, w0                         // (the first of the largest)
        b.hs    4f
3:      fmov    s0, s1
        mov     w0, w14
4:      cmp     x2, x3                          // always exact: no sample
        b.hs    5f
        ldr     w6, [x2]
        cmp     w6, w14
        b.hi    5f
        add     x2, x2, #4                      // (its group is there, so none
        b       6f                              // of them is passed over)
5:      ldrh    w6, [x19, w14, uxtw #1]
        cmp     w6, w11
        b.hi    6f                              // a candidate
        ucvtf   s2, w6
        fmsub   s2, s2, s16, s1                 // e = logit - u unit
        fcvt    d2, s2
        fadd    d18, d18, d2
        fmadd   d19, d2, d2, d19
        add     x13, x13, #1
6:      add     w14, w14, #1
        subs    x16, x16, #1
        b.ne    2b
        add     x12, x12, #1
        cmp     x12, x20
        b.lo    1b
        ADR_L   x12, sure_best
        str     s0, [x12]
        str     w0, [x12, #4]
        cmp     x13, #SURE_MIN
        b.lo    8f
        ucvtf   d3, x13
        fdiv    d18, d18, d3                    // m
        fdiv    d19, d19, d3
        fmsub   d19, d18, d18, d19              // s^2
        fsqrt   d19, d19
        ucvtf   s2, w11
        fmsub   s2, s2, s16, s0                 // L - T unit
        fcvt    d2, s2
        fsub    d2, d2, d18                     // - m
        mov     x9, #SURE_Z
        ucvtf   d4, x9
        fmul    d4, d4, d19
        fcmp    d2, d4
        b.ge    9f                              // (false on NaN)
8:      mov     x0, #-1
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void mtp_sure_item(uint64 i x0, uint64 variant x1): the logits of groups
// SURE_CH i .. of sure_g (mtp_pqx_item's) into sure_out
mtp_sure_item:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        lsl     x19, x0, #4
        mov     x21, x1
        add     x20, x19, #SURE_CH
        ADR_L   x9, sure_gn
        ldr     x9, [x9]
        cmp     x20, x9
        csel    x20, x20, x9, lo
1:      ADR_L   x9, sure_g
        ldr     w3, [x9, x19, lsl #2]
        lsl     x3, x3, #2
        ADR_L   x10, sure_out
        add     x10, x10, x19, lsl #4
        mov     x1, x21
        bl      pqx_go
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    1b
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint32 mtp_full_head(x x1) -> x0: the LM head over all rows for x (buf_x)
// into buf_logits, the argmax
mtp_full_head:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_ctx
        ADR_L   x0, g_lmh_ptr
        ldr     x0, [x0]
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

// int64 mtp_log_open(const char *path x0) -> 0, or -1 (not Qwen4 with its MTP
// block, no such file): --head-log, the file that mtp_log writes to
mtp_log_open:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, mtp_on
        ldr     x9, [x9]
        cbz     x9, 1f
        bl      sys_open_wr
        cmp     x0, #0
        b.lt    1f
        ADR_L   x9, g_hlog_fd
        str     x0, [x9]
        mov     x0, #0
        b       2f
1:      mov     x0, #-1
2:      ldp     x29, x30, [sp], #16
        ret

// void mtp_log(uint64 kind x0): with --head-log, kind (u32; 0: the trunk's, 1:
// a draft's) and the head's input, buf_x, to its file
mtp_log:
        ADR_L   x9, g_hlog_fd
        ldr     x9, [x9]
        cbz     x9, 1f
        stp     x29, x30, [sp, #-32]!
        stp     x0, x9, [sp, #16]
        mov     x0, x9
        add     x1, sp, #16
        mov     x2, #4
        bl      sys_write_all
        ldr     x0, [sp, #24]
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_BUF_X]
        ldr     x2, [x9, #CTX_DIM]
        lsl     x2, x2, #2
        bl      sys_write_all
        ldp     x29, x30, [sp], #32
1:      ret

// int64 mtp_xrms_init(const char *path x0) -> 0, or -1 (dim above PQ_DMAX):
// --mtp-xrms: the drafts' head inputs summed up for their RMS at the end
mtp_xrms_init:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        cmp     x10, #PQ_DMAX
        b.hi    1f
        ADR_L   x9, g_xrms_path
        str     x0, [x9]
        mov     x0, #0
        ret
1:      mov     x0, #-1
        ret

// void mtp_xrms_add(void): with --mtp-xrms, pq_xss[i] += buf_x[i]^2 (f64) for
// i < dim and pq_xn += 1. Leaf.
mtp_xrms_add:
        ADR_L   x9, g_xrms_path
        ldr     x9, [x9]
        cbz     x9, 2f
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_BUF_X]
        ldr     x11, [x9, #CTX_DIM]
        ADR_L   x12, pq_xss
1:      ldr     q0, [x10], #16
        fcvtl   v1.2d, v0.2s
        fcvtl2  v2.2d, v0.4s
        ldp     q3, q4, [x12]
        fmla    v3.2d, v1.2d, v1.2d
        fmla    v4.2d, v2.2d, v2.2d
        stp     q3, q4, [x12], #32
        subs    x11, x11, #4
        b.ne    1b
        ADR_L   x9, pq_xn
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
2:      ret

// void mtp_xrms_write(void): with --mtp-xrms and any draft, sqrt(pq_xss[i] /
// pq_xn) for i < dim as f32 to its file (scripts/export_head_pq.py --xrms)
mtp_xrms_write:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, g_xrms_path
        ldr     x19, [x9]
        cbz     x19, 9f
        ADR_L   x9, pq_xn
        ldr     x10, [x9]
        cbz     x10, 9f
        ucvtf   d1, x10
        ADR_L   x9, g_ctx
        ldr     x20, [x9, #CTX_DIM]
        ADR_L   x12, pq_xss
        ADR_L   x13, pq_lutf
        mov     x14, #0
1:      ldr     d0, [x12, x14, lsl #3]
        fdiv    d0, d0, d1
        fsqrt   d0, d0
        fcvt    s0, d0
        str     s0, [x13, x14, lsl #2]
        add     x14, x14, #1
        cmp     x14, x20
        b.lo    1b
        mov     x0, x19
        bl      sys_open_wr
        cmp     x0, #0
        b.lt    8f
        mov     x19, x0
        ADR_L   x1, pq_lutf
        lsl     x2, x20, #2
        bl      sys_write_all
        mov     x0, x19
        bl      sys_close
        b       9f
8:      mov     x0, #2
        ADR_L   x1, pq_msg_wr
        bl      write_cstr
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .section .rodata
        .balign 8
h2_kernels:                             // mtp_h2_item, by kernel variant
        .quad   matmul_q6k_4x4_2x_a55, matmul_q6k_4x4_2x_pf1, matmul_q6k_4x4_2x_pf2
        .quad   matmul_q6k_4x4_2x_pf3, matmul_q6k_4x4_2x_pf
h3_kernels:                             // mtp_hn_item: x 0 .. 2, by variant
        .quad   matmul_q6k_h3_a55, matmul_q6k_h3_pf1, matmul_q6k_h3_pf2
        .quad   matmul_q6k_h3_pf3, matmul_q6k_h3_pf
h4_kernels:                             // x 0 .. 3
        .quad   matmul_q6k_h4_a55, matmul_q6k_h4_pf1, matmul_q6k_h4_pf2
        .quad   matmul_q6k_h4_pf3, matmul_q6k_h4_pf
h1_kernels:                             // x 4 (after h4 on the same rows)
        .quad   matmul_q6k_h1_a55, matmul_q6k_h1_pf1, matmul_q6k_h1_pf2
        .quad   matmul_q6k_h1_pf3, matmul_q6k_h1_pf
pqx_kernels:                            // mtp_pqx_item, by kernel variant
        .quad   matmul_q6k_4x4_a55, matmul_q6k_4x4_pf1, matmul_q6k_4x4_pf2
        .quad   matmul_q6k_4x4_pf3, matmul_q6k_4x4_pf
mtp_msg_open:  .asciz "[asm-llm] mtp    : cannot open or map the MTP file\n"
mtp_msg_bad:   .asciz "[asm-llm] mtp    : not an MTP file of this model\n"
mtp_msg_norep: .asciz "[asm-llm] mtp    : the MTP block needs the repacked weights (no --norepack)\n"
mtp_msg_1:     .asciz "[asm-llm] mtp    : the MTP block, "
mtp_msg_2:     .asciz " MiB, as layer "
mtp_msg_nl:    .asciz "\n"
pq_msg_1:      .asciz "[asm-llm] mtp    : the draft head by product quantization, "
pq_msg_h:      .asciz "[asm-llm] mtp    : the trunk's head by a second layer of it, "
pq_msg_d:      .asciz " MiB, of which a draft reads "
pq_msg_2:      .asciz " MiB\n"
pq_msg_f:      .asciz "[asm-llm] mtp    : the draft head by short codes of its rows, "
pq_msg_fh:     .asciz "[asm-llm] mtp    : the trunk's and the draft head by short codes of the rows, "
pq_msg_bad:    .asciz "[asm-llm] mtp    : not a PQ file of this model's LM head\n"
pq_msg_q6:     .asciz "[asm-llm] mtp    : --mtp-pq and --head-pq need a Q6_K LM head\n"
pq_msg_wr:     .asciz "[asm-llm] mtp    : cannot write the --mtp-xrms file\n"

        .bss
        .balign 8
g_mtp_path: .skip 8                     // --mtp: the MTP file
mtp_dwt:    .skip 8                     // the type of the block's dense rows: 0
                                        // Q8_0, 4 Q5_K (g_wt's numbers)
mtp_on:     .skip 8                     // 1: the block is layer n_layers
mtp_st:     .skip MS_SZ
tf_first:   .skip 8                     // transformer_forward: its first layer,
tf_end:     .skip 8                     // its end (0: n_layers), 1: the streams
tf_mode:    .skip 8                     // given (no embedding), its final mixer
tf_fin:     .skip 8                     // (0: the trunk's)
tf_nohead:  .skip 8                     // 1: no LM head after it (mtp_draft_tok)
tf_kvonly:  .skip 8                     // 1: the attention layer's K, V and indexer
                                        // key only (mtp_prefill)
mpb_h:      .skip 8                     // mtp_kv_batch: its streams [MPB][HC][dim],
                                        // then its K and V rows [MPB][2 kv_dim]
mpb_inj:    .skip 4 * HC * MPB          // the mixer's weights of the streams (unread)
pq_map:     .skip 16                    // --mtp-pq: the file's mapping (0: none),
pq_cent:    .skip 16                    // its centroids and codes, each then
pq_codes:   .skip 16                    // --head-pq's; the rows' scores (u16) and
pq_sc:      .skip 8                     // the tables' largest entry (f32)
pq_qmax:    .skip 8
g_hlog_fd:  .skip 8                     // --head-log: its file (0: none)
g_xrms_path: .skip 8                    // --mtp-xrms: its file, the drafts
pq_xn:      .skip 8                     // summed up
mtp_drafts: .skip 8                     // --mtp-stats: drafts checked, and how
mtp_hits:   .skip 8                     // many were the trunk's next token
mtp_draft:  .skip 8                     // the last draft (main.s)
h2_st:      .skip 8                     // mtp_trunk_next2: the second logits, then
                                        // the first row's final mixer output
        .balign 16
h2_xq:      .skip 8192                  // its second x: int8 values, scales,
h2_xs:      .skip 1024                  // sums (dim at most 8192)
h2_xf:      .skip 1024
hn_xq:      .skip SPEC_BMAX * HN_XQ     // mtp_trunk_nextn: its x (the same,
hn_xs:      .skip SPEC_BMAX * HN_XS     // HN_XQ / HN_XS bytes apart)
hn_xf:      .skip SPEC_BMAX * HN_XS
hn_st:      .skip 8                     // the logits of x 1 .., the x rows
hn_m:       .skip 8                     // the rows
hn_tok:     .skip 8 * SPEC_BMAX         // their tokens
mtp_dr:     .skip 8 * SPEC_DMAX         // mtp_chain: the drafts of a pass
mtp_prob:   .skip 8                     // mtp_draft_tok: the draft's probability
mtp_wantp:  .skip 8                     // 1: also without --mtp-pq
mtp_csteps: .skip 8                     // mtp_chain's steps (entries b + 1 ..)
        .balign 16
pq_lut8:    .skip PQ_DMAX * 4           // the tables (16 bytes a subspace)
pq_lutf:    .skip PQ_DMAX * 16          // their f32 values
pq_bs:      .skip 2 * PQ_CAP            // pq_pick's buffer: scores, rows
pq_br:      .skip 4 * PQ_CAP
pq_out:     .skip 4 * PQ_CAP            // the candidates' groups' logits
sure_lut:   .skip SPEC_BMAX * PQ_DMAX * 4 // mtp_sure_heads: the tables of its x
sure_unit:  .skip 4 * SPEC_BMAX         // and what a unit of their scores is
pq_dx:      .skip PQ_DMAX * 4           // the drafts' subspaces: x's parts,
pq_dcent:   .skip PQ_DMAX * 64          // their centroids
pq_unit:    .skip 4                     // pq_lut's last one
pq_thr:     .skip 4                     // pq_pick: the rows left out are at most this
sure_g:     .skip 4 * SURE_G            // sure_check: its groups' numbers and
sure_out:   .skip 16 * SURE_G           // logits,
sure_best:  .skip 8                     // the best logit so far and its row,
sure_u:     .skip 4                     // what a unit of the scores is
sure_sh:    .skip 4                     // sure_second: -k
        .balign 8
pq_dn:      .skip 8                     // how many (0: all are scanned), the
pq_dlist:   .skip 8                     // file's list of them, their codes
pq_dcodes:  .skip 8
pq_nc:      .skip 8                     // the candidates (mtp_pqx_item)
pq_keep:    .skip 8                     // --head-pq: the rows always exact
sure_st:    .skip 8                     // the scores, then the x rows
sure_m:     .skip 8                     // its x
sure_z:     .skip 8                     // sure_second's scores
sure_gn:    .skip 8                     // sure_g's groups
sure_n:     .skip 8                     // --mtp-stats: heads by the scores, those
sure_two:   .skip 8                     // that took the second layer, and those
sure_full:  .skip 8                     // that took the whole head
pq_on:      .skip 8                     // 1: the drafts' heads by codes, and
sure_on:    .skip 8                     // the trunk's (--mtp-pq, --head-pq)
sure_off:   .skip 8                     // 1: this request's by the whole head
pq_xss:     .skip 8 * PQ_DMAX           // --mtp-xrms: the sums of squares
