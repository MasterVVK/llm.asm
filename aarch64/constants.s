// ============================================================================
// constants.s — AArch64 Linux port: syscalls, .asmbin layout, runtime context
// GNU as syntax, zero libc. Mirrors shared/constants.inc of the x86-64 build.
// ============================================================================

        .arch   armv8.2-a+dotprod+fp16

// --- Linux AArch64 (asm-generic) syscall numbers ---
        .equ SYS_faccessat,     48
        .equ SYS_openat,        56
        .equ SYS_close,         57
        .equ SYS_read,          63
        .equ SYS_pread64,       67
        .equ SYS_pwrite64,      68
        .equ SYS_ftruncate,     46
        .equ SYS_fallocate,     47
        .equ SYS_fadvise64,     223
        .equ POSIX_FADV_WILLNEED, 3
        .equ SYS_write,         64
        .equ SYS_fstat,         80
        .equ SYS_ppoll,         73
        .equ SYS_exit,          93
        .equ SYS_exit_group,    94
        .equ SYS_clock_gettime, 113
        .equ SYS_munmap,        215
        .equ SYS_clone,         220
        .equ SYS_mmap,          222
        .equ SYS_madvise,       233
        .equ SYS_mincore,       232
        .equ SYS_sched_setaffinity, 122
        .equ SYS_sched_getaffinity, 123
        .equ SYS_futex,         98
        .equ FUTEX_WAIT_PRIVATE, 128
        .equ FUTEX_WAKE_PRIVATE, 129
        .equ MIDR_PART_A55,     0xD05

        .equ AT_FDCWD,          -100
        .equ O_RDONLY,          0
        .equ O_WRONLY_CREAT_TR, 0x241
        .equ PROT_READ,         1
        .equ PROT_RW,           3
        .equ MAP_PRIVATE,       2
        .equ MAP_PRIV_ANON,     0x22
        .equ MAP_FIXED,         0x10
        .equ MADV_HUGEPAGE,     14
        .equ MADV_DONTNEED,     4
        .equ MADV_RANDOM,       1
        .equ MADV_WILLNEED,     3
        .equ MADV_PAGEOUT,      21
        .equ CLOCK_MONOTONIC,   1
        // CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD |
        // CLONE_SYSVSEM, glibc's set for a thread: qemu-user refuses a thread
        // without CLONE_SYSVSEM (EINVAL), and the pool then ran on one thread
        .equ CLONE_THREAD_FLAGS, 0x00050F00
        // struct stat (asm-generic): st_size at 48, sizeof = 128
        .equ STAT_SIZE,         128
        .equ STAT_ST_SIZE,      48

// --- .asmbin header (128 bytes) ---
        .equ ASMBIN_MAGIC,      0x4C4D5341      // "ASML"
        .equ ALF2_MAGIC,        0x32464C41      // "ALF2", LFM2 descriptor format
        .equ HDR_FLAG_FP16_SCALES, 4
        .equ ASMBIN_VERSION_V4, 4               // v2 + Q4_0 / Q4_K tensors (upstream format)
        .equ HDR_FLAG_Q4_LAYERS, 8              // v4: the projections in HDR_Q4_MASK are Q4
        .equ HDR_FLAG_Q4_EMBED, 16              // v4: the tied embedding / LM head is Q4_0
        .equ HDR_FLAG_Q4K,      32              // v4: the Q4 projections are Q4_K
        .equ HDR_OFF_LM_HEAD,   112             // v4: u64 offset of an untied LM head (0 = tied)
        .equ HDR_Q4_MASK,       120             // v4: u32, bit i = projection i (q, k, v, o,
                                                // gate, up, down) is Q4; 0 = all seven
        .equ ASMBIN_VERSION_V5, 5               // v4 with a mixture of experts in place of
                                                // the MLP (scripts/export_gguf_moe.py)
        .equ HDR_FLAG_MOE,      64
        .equ HDR_MOE_N_EXP,     128             // v5: u32 experts
        .equ HDR_MOE_N_USED,    132             // u32 experts per token
        .equ HDR_MOE_EXP_DIM,   136             // u32 hidden size of an expert
        .equ HDR_MOE_RENORM,    140             // u32 1: the chosen ones' weights renormalized
        .equ HDR_MOE_TABLE,     144             // u64 offset of the per-layer expert table
        .equ MOE_TAB_GU,        0               // entry: u64 offset of gate/up (experts in
        .equ MOE_TAB_DOWN,      8               // turn), u64 of down, u32 type of gate/up,
        .equ MOE_TAB_TGU,       16              // u32 of down (0 Q8_0, 2 Q4_K), u64 0
        .equ MOE_TAB_TDOWN,     20
        .equ MOE_TAB_SZ,        32
        .equ MOE_MAX_EXP,       512
        .equ ASMBIN_VERSION_V6, 6               // v5 with layers of Gated DeltaNet
        .equ HDR_FLAG_HYBRID,   128             // (scripts/export_gguf_q35.py)
        .equ HDR6_ROT,          160             // v6: u32 rotary dims of a head
        .equ HDR6_SH_DIM,       164             // u32 size of the shared expert
        .equ HDR6_NKH,          168             // u32 DeltaNet key heads
        .equ HDR6_NVH,          172             // u32 value heads
        .equ HDR6_KD,           176             // u32 key head dim (128)
        .equ HDR6_VD,           180             // u32 value head dim (128)
        .equ HDR6_TAPS,         184             // u32 convolution taps (4)
        .equ HDR6_CHAT,         192             // 8 u32 chat tokens (g_chat)
        .equ HDR6_TOKF,         224             // u32 tokenizer flags: 1 = \p{M} as \p{L}
                                                // (v7: 2 = no NFC, 4 = merges ignored)
        .equ ASMBIN_VERSION_V7, 7               // v6 with hyper-connections and PLE (q4.s,
        .equ HEADER_V7,         512             // scripts/export_gguf_q4.py)
        .equ HDR7_LR,           232             // u32 low rank of the mixers (4 streams at 228)
        .equ HDR7_FLAGS,        236             // u32 Q4F_*
        .equ HDR7_DESC,         240             // u64 offset of the v7 descriptors
        .equ HDR7_FIN,          256             // u64 final mixer: norm, down, up
        .equ HDR7_PLE,          280             // u32 PLE layer, n-gram size, rows per n,
                                                // taps, eos, row dim
        .equ HDR7_MULT,         304             // u64 [3] hash multipliers
        .equ HDR7_HOFF,         328             // u32 [16] head offsets
        .equ HDR7_HSIZE,        392             // u32 [16] head sizes
        .equ HDR7_TROWS,        456             // u64 table rows
        .equ HDR7_TOFF,         464             // u64 offset of the rows in the table file
        .equ HDR7_TSIZE,        472             // u64 size of the table file
        .equ HDR7_TTYPE,        480             // u32 20 = IQ4_NL
        .equ HDR7_QSA,          484             // u32 indexer heads, head dim, budget, block
        .equ QSA_H,             4               // the indexer's shapes the code assumes
        .equ QSA_D,             128
        .equ QSA_B,             4               // positions of a block
        .equ QSA_R,             8               // positions of the raw keys' ring (two
                                                // blocks: a --mtp-spec pass of up to 8
                                                // tokens rewrites no slot of a kept one)
        .equ QSA_G,             8               // tokens of a group of the prompt (q35_prefill)
        .equ AH_G,              32              // the same with an f16 cache (attnh.s), a multiple
                                                // of QSA_G: the rows of the picks' buffers
        .equ Q4F_SIG,           1               // DeltaNet's output gate is sigmoid(z)
        .equ Q4F_PLE,           2
        .equ Q4F_QSA,           4
        .equ Q4F_LMH6,          8               // the LM head (offset 112) in asm Q6_K rows
        .equ Q4F_D6,            16              // every code of the dense Q8_0 rows is in
                                                // [-32, 31]: 6 bits in the repacked copy
        .equ Q4F_D5P,           32              // those of the fused projections in
        .equ Q4F_D5O,           64              // [-16, 15]: 5 bits; of O, the mixers and
        .equ Q4F_D5M,           128             // the shared experts
        .equ Q4F_D5S,           256
        .equ WT_Q6_0,           6               // their types in g_wt (matmulq60.s)
        .equ WT_Q5_0,           7
        .equ WTI_PROJ,          0               // g_wt's entries of a v6 or v7 file's
        .equ WTI_MIX,           1               // dense matrices: the fused projection,
        .equ WTI_SH,            2               // the mixers, the shared expert, O
        .equ WTI_O,             3
        .equ HC,                4               // streams of the residual
        .equ MOE_SMALL,         5               // tokens of a pass whose experts run
                                                // as decode's (moe_few; --mtp-spec)
        .equ PLE_RING,          10              // PLE convolution history (taps at -9 .. 0)
        .equ SPEC_DMAX,         4               // --mtp-spec: drafts of a pass, at most
        .equ SPEC_BMAX,         5               // its tokens with more than one draft
        .equ SPEC_GATE4,        0x3F666666      // the 4th draft's threshold at least (0.9)
        .equ HN_XQ,             8192            // mtp_trunk_nextn: bytes between its x
        .equ HN_XS,             1024            // (int8) and between their scales
        // v7 descriptor (16 u64 per layer, absolute file offsets)
        .equ D7_ANORM,  0               // the attention mixer's norm (F32 [HC x dim])
        .equ D7_ADI,    8               // its down + inject rows (Q8_0)
        .equ D7_AUP,    16              // its up rows (Q8_0)
        .equ D7_FNORM,  24              // the same of the MLP's mixer
        .equ D7_FDI,    32
        .equ D7_FUP,    40
        .equ D7_PK,     48              // PLE key (F32 [HC x dim][dim])
        .equ D7_PV,     56              // PLE value (F32 [dim][dim])
        .equ D7_PNK,    64              // PLE norms: key, streams, gated value
        .equ D7_PNQ,    72
        .equ D7_PNC,    80
        .equ D7_PTAPS,  88              // PLE taps (F32 [4][HC x dim])
        .equ D7_IQ,     96              // QSA indexer: q rows (F32 [QSA_H x QSA_D][dim]),
        .equ D7_IK,     104             //   k rows (F32 [QSA_D][dim]),
        .equ D7_IQN,    112             //   q_norm, k_norm (F32 [QSA_D])
        .equ D7_IKN,    120
        // v6 layer descriptor: kind (0 DeltaNet, 1 attention), then absolute
        // file offsets
        .equ D_KIND,    0
        .equ D_IN,      8               // input norm
        .equ D_POST,    16              // post-attention norm
        .equ D_QN,      24              // q norm, or DeltaNet's gated norm
        .equ D_KN,      32              // k norm
        .equ D_PROJ,    40              // fused input projection (Q8_0)
        .equ D_BA,      48              // DeltaNet b, a rows (F32)
        .equ D_CONV,    56              // DeltaNet taps (F32 [4][channels])
        .equ D_O,       64              // output projection (Q8_0)
        .equ D_DTA,     72              // DeltaNet dt bias, A (F32)
        .equ D_ROUTER,  80              // router (F32)
        .equ D_SHGU,    88              // shared expert gate/up (Q8_0)
        .equ D_SHD,     96              // its down (Q8_0)
        .equ D_SHG,     104             // its gate vector (F32)
        .equ DESC_SZ,   128
        .equ MOE_MAX_USED,      16
        .equ MO_AREAS,          9               // threads that run groups at most (moe.s):
                                                // eight and the GPU's (gxdirect.s)
        .ifndef GD_LIMIT_S
        .equ GD_LIMIT_S,        10              // s that the GPU's thread may take for what
        .endif                                  // it has (gxdirect.s, early.s)
        .equ ME_MIN,            8               // pairs of a group at least that a prompt's
                                                // earlier passes give (early.s; CTX_BUF_MGRP)
        .equ HDR_MAGIC,         0
        .equ HDR_VERSION,       4
        .equ HDR_DIM,           8
        .equ HDR_HIDDEN_DIM,    12
        .equ HDR_N_LAYERS,      16
        .equ HDR_N_HEADS,       20
        .equ HDR_N_KV_HEADS,    24
        .equ HDR_HEAD_DIM,      28
        .equ HDR_VOCAB_SIZE,    32
        .equ HDR_MAX_SEQ_LEN,   36
        .equ HDR_RMS_EPS,       40
        .equ HDR_ROPE_THETA,    44
        .equ HDR_EOS_1,         48
        .equ HDR_EOS_2,         52
        .equ HDR_HT_MASK,       56
        .equ HDR_FLAGS,         60
        .equ HDR_OFF_TOKENIZER, 64
        .equ HDR_OFF_EMBED,     72
        .equ HDR_OFF_LAYERS,    80
        .equ HDR_LAYER_STRIDE,  88
        .equ HDR_OFF_FINAL_NORM, 96
        .equ HDR_FILE_SIZE,     104

// --- Tokenizer section ---
        .equ TOKH_OFF_B2T,      0
        .equ TOKH_OFF_OFFSETS,  8
        .equ TOKH_OFF_BYTES,    16
        .equ TOKH_OFF_HT,       24
        .equ HT_KEY,            0
        .equ HT_MERGED,         8
        .equ HT_RANK,           12
        .equ HT_SHIFT,          45

// --- Qwen3 chat template token IDs ---
        .equ TOK_IM_START,      151644
        .equ TOK_IM_END,        151645
        .equ TOK_THINK_START,   151667
        .equ TOK_THINK_END,     151668
        .equ TOK_USER,          872
        .equ TOK_ASSISTANT,     77091
        .equ TOK_NL,            198
        .equ TOK_NL2,           271

// --- Fixed LiquidAI/LFM2-700M vocabulary from the pinned tokenizer ---
        .equ LFM_BOS,           1
        .equ LFM_IM_START,      6
        .equ LFM_IM_END,        7
        .equ LFM_USER,          6423
        .equ LFM_ASSISTANT,     64015
        .equ LFM_NL,            708

// --- Limits ---
        .equ MAX_THREADS,       64
        .equ MAX_LAYERS,        64              // size of the per-layer KV offset table
        .equ WORKER_STACK_SIZE, 262144          // matmul_q4_0_4x4b_u* keep a 68 KiB group on it, matmulgn.s up to 88 KiB
        .equ MAX_PROMPT_TOKENS, 262144          // the token buffer of a prompt (1 MB)
        .equ NPU_MAX_PROMPT,    8192            // the longest prompt whose attention the NPU runs
        .equ MAX_GEN_TOKENS,    8192
        .equ Q8_MAX_K,          16384
        .equ MAX_BATCH,         32              // prompt tokens per weight pass, at most
        .equ RUN_TOKENS,        2048            // tokens of a long prompt run at a
                                                // time (main.s: pr_part), and the
        .equ RUN_MAX,           (RUN_TOKENS + RUN_TOKENS / 2) // most of a run
        .equ GX_SHARE_AUTO,     255             // --gpu-share auto (gpux.s)
        .equ NPU_BATCH,         256             // with --npu (npu.s): the fp16 tiles of
                                                // the NPU need passes of a few hundred
        .equ NPU_MIN_B,         16              // smaller passes stay on the CPU
        .equ NPU_M_PLE,         9               // PLE's keys and values (npu.s: npu_ple):
        .equ NPU_L_PLE,         MAX_LAYERS      // the matmul, the layer of its block
        .equ NPU_XT,            8               // npux.s: tasks of a core in a job at most
        .equ GPU_MIN_HYB,       128             // v6, v7 with --gpu: prompts of less without
                                                // the GPU (--gpu-min)
        .equ NPU_MIN_HYB,       34              // v6, v7: and prompts of less (--npu-min):
                                                // the CPU's are faster up to about 28 with
                                                // side threads (threads.s), 39 without
        // Tokens per pass unless --batch (tp_init, main.s): 24 on one or four
        // A76, 2-6% faster there than 16, which stays best on the A55 and on
        // two or three A76; and a last pass of up to BATCH_MERGE tokens joins
        // the one before (34 tokens at 16: 16 + 18 instead of 16 + 16 + 2).
        // With Q4_0 or Q4_K gate/up weights the A76 alone take BATCH_Q4: their
        // kernels unpack a group once per pass (matmul_q4_0_4x4b_u*,
        // matmul_q4k_4x4b_u*), so more tokens share it (Qwen3 0.6B-8B: +1-8%
        // against 24 or 16, but 3-4% slower with the A55 cores too, which
        // keep BATCH_MIX).
        .ifndef DEFAULT_BATCH
        .equ DEFAULT_BATCH,     16
        .endif
        .ifndef BATCH_A76
        .equ BATCH_A76,         24
        .endif
        .ifndef BATCH_MERGE
        .equ BATCH_MERGE,       8
        .endif
        .ifndef BATCH_Q4
        .equ BATCH_Q4,          32              // Q4_0 or Q4_K on A76 cores alone
        .endif
        .ifndef BATCH_MIX
        .equ BATCH_MIX,         24              // A76 and A55 together
        .endif
        // per-token int8 slot of the batched prefill; +1536 starts the slots
        // 24 cache sets apart, so the activations of a pass spread over the
        // 4-way L1 (+64 put them one set apart, and the 16 rows of a 1536-wide
        // pass crowded into 39 sets: reloaded from L2 for every row group)
        .equ XQ_STRIDE,         (Q8_MAX_K + 1536)
        .equ XS_STRIDE,         ((Q8_MAX_K / 32) * 4 + 64)
        .equ Q8B_XF_OFF,        (MAX_BATCH * XS_STRIDE)   // q8b_xf - q8b_xs (Q4_K x sums)
        .ifndef CH_SHIFT
        .equ CH_SHIFT,          4               // 16 rows per dynamically claimed chunk
        .endif
        .ifndef ATT_TG_SHIFT                    // batched attention: 2^n tokens per
        .equ ATT_TG_SHIFT,      5               // chunk, the whole pass on one kind
        .endif                                  // of core,
        .ifndef ATT_TG_SHIFT_MIX
        .equ ATT_TG_SHIFT_MIX,  3               // with A76 and A55 together
        .endif
        .ifndef ATT_CHUNK
        .equ ATT_CHUNK,         32              // K/V rows walked at once (even)
        .endif
        .ifndef ATT_CHUNK_LITTLE
        .equ ATT_CHUNK_LITTLE,  16              // the same on an A55
        .endif
        .ifndef ATT_DEC_CHUNK
        .equ ATT_DEC_CHUNK,     128             // decode on A55 cores (attn_pair_dec, attn_tri_dec)
        .endif
        .ifndef ATT_DEC_CHUNK_BIG
        .equ ATT_DEC_CHUNK_BIG, 16              // the same on an A76
        .endif
        .ifndef ATT_DEC_VPF
        .equ ATT_DEC_VPF,       16              // V rows prefetched this many rows ahead (at most 63)
        .endif
        .ifndef KV_CVT_PF
        .equ KV_CVT_PF,         2048            // f16 K/V rows prefetched this many bytes ahead (ap_cvt)
        .endif
        .ifndef ATT_DEC_KPF
        .equ ATT_DEC_KPF,       3072            // K rows this many bytes ahead on an A76
        .endif
        .ifndef CH_SHIFT_LITTLE
        .equ CH_SHIFT_LITTLE,   8               // 256 rows when only A55 cores work
        .endif
        .ifndef CH_SHIFT_2
        .equ CH_SHIFT_2,        8               // two A76 threads: equal chunks of up to 256 rows
        .endif
        .ifndef CH_SHIFT_3
        .equ CH_SHIFT_3,        5               // three A76 threads: decode 32 rows,
        .endif
        .ifndef PF_SHIFT_3
        .equ PF_SHIFT_3,        8               // prefill items equal chunks of up to 256
        .endif
        .ifndef PF_SHIFT_4
        .equ PF_SHIFT_4,        5               // four A76 threads: prefill items 32 rows
        .endif
        .ifndef PF_SHIFT_MIX
        .equ PF_SHIFT_MIX,      3               // A76 and A55 together: matrix items of
        .endif                                  // 8 rows, claimed one at a time by an
        .ifndef PF_STEP_MIX                     // A55 and PF_STEP_MIX at a time by an
        .equ PF_STEP_MIX,       4               // A76 (tp_for_steps)
        .endif

// --- The talks of --serve (talks.s) ---
        .equ SLOT_LAST, 0                       // srv_slot: after the last prompt,
        .equ SLOT_PREV, 1                       // before it or in the middle of it,
        .equ SLOT_SYS,  2                       // before the first turn of a user
        .equ SRV_SLOTS, 3
        .equ TALKS_MAX, 16                      // --talks: at most
        .equ SRV_PART,  18                      // the bit of a request's flags that says:
                                                // a part of a question
        .equ TK_SLOT,   0                       // a talk's record: srv_slot
        .equ TK_TOKS,   (16 * SRV_SLOTS)        // srv_toks
        .equ TK_LIVE,   (TK_TOKS + 8)           // srv_live_n
        .equ TK_ALL,    (TK_TOKS + 16)          // srv_all_n
        .equ TK_MFROM,  (TK_TOKS + 24)          // srv_mfrom
        .equ TK_PART,   (TK_TOKS + 32)          // srv_part
        .equ TK_NO,     (TK_TOKS + 40)          // its number (0: no talk)
        .equ TK_K,      (TK_TOKS + 48)          // its rows: K's, V's
        .equ TK_V,      (TK_TOKS + 56)
        .equ TK_QK,     (TK_TOKS + 64)          // its blocks' keys
        .equ TK_LEVEL,  (TK_TOKS + 72)          // the level and the request when it
        .equ TK_USED,   (TK_TOKS + 80)          // was used last
        .equ TK_ASKED,  (TK_TOKS + 88)          // tk_asked of its last prompt
        .equ TK_COMMON, (TK_TOKS + 96)          // its tokens that the prompt begins with
        .equ TK_LATER,  (TK_TOKS + 104)         // srv_later
        .equ TK_SZ,     (TK_TOKS + 112)

// --- Runtime context (g_ctx) ---
        .equ CTX_MMAP_BASE,     0
        .equ CTX_MMAP_SIZE,     8
        .equ CTX_ARENA_BASE,    16
        .equ CTX_ARENA_SIZE,    24
        .equ CTX_B2T_PTR,       32
        .equ CTX_TOK_OFFS_PTR,  40
        .equ CTX_TOK_BYTES_PTR, 48
        .equ CTX_HT_PTR,        56
        .equ CTX_EMB_PTR,       64
        .equ CTX_LAYERS_PTR,    72
        .equ CTX_FINAL_NORM_PTR, 80
        .equ CTX_DIM,           88
        .equ CTX_HIDDEN_DIM,    96
        .equ CTX_N_LAYERS,      104
        .equ CTX_N_HEADS,       112
        .equ CTX_N_KV_HEADS,    120
        .equ CTX_HEAD_DIM,      128
        .equ CTX_Q_DIM,         136
        .equ CTX_KV_DIM,        144
        .equ CTX_VOCAB_SIZE,    152
        .equ CTX_MAX_SEQ,       160
        .equ CTX_LAYER_STRIDE,  168
        .equ CTX_HT_MASK,       176
        .equ CTX_EOS_1,         184
        .equ CTX_EOS_2,         192
        .equ CTX_RMS_EPS,       200             // f32
        .equ CTX_ROPE_THETA,    204             // f32
        .equ CTX_BUF_X,         208             // first of 16 arena pointers
        .equ CTX_BUF_XB,        216
        .equ CTX_BUF_Q,         224
        .equ CTX_BUF_K,         232
        .equ CTX_BUF_V,         240
        .equ CTX_BUF_ATT_OUT,   248
        .equ CTX_BUF_ATT_SCR,   256
        .equ CTX_BUF_GATE,      264
        .equ CTX_BUF_UP,        272
        .equ CTX_BUF_LOGITS,    280
        .equ CTX_BUF_INV_FREQ,  288
        .equ CTX_BUF_COS,       296
        .equ CTX_BUF_SIN,       304
        .equ CTX_BUF_K_CACHE,   312
        .equ CTX_BUF_V_CACHE,   320
        .equ CTX_BUF_PROMPT,    328
        .equ CTX_BUF_GEN,       336
        .equ CTX_BUF_BX,        344             // batched prefill: [MAX_BATCH][dim]
        .equ CTX_BUF_BXB,       352             // [MAX_BATCH][dim]
        .equ CTX_BUF_BQKV,      360             // [MAX_BATCH][q_dim + 2 kv_dim]
        .equ CTX_BUF_BATT,      368             // [MAX_BATCH][q_dim]
        .equ CTX_BUF_BGU,       376             // [MAX_BATCH][2 hidden_dim]
        .equ CTX_BUF_BCOS,      384             // [MAX_BATCH][head_dim / 2]
        .equ CTX_BUF_BSIN,      392
        .equ CTX_BUF_BSCR,      400             // [MAX_BATCH][n_heads][max_seq] attention scores
        .equ CTX_BUF_CONV,      408             // LFM2: two f32 history planes per layer
        .equ CTX_N_BUFS,        26
        .equ CTX_IS_LFM2,       416             // 1 = ALF2 descriptors (LFM2-700M)
        .equ CTX_IS_MOE,        424             // 1 = .asmbin v5: experts in place of the MLP
        .equ CTX_BUF_MOE,       432             // router logits, choices, weights, outputs
        .equ CTX_N_EXP,         440
        .equ CTX_N_USED,        448
        .equ CTX_EXP_DIM,       456
        .equ CTX_MOE_TAB,       464             // the expert table (in the file's mapping)
        .equ CTX_BUF_MBX,       472             // moe_prefill: the prompt's residual rows,
        .equ CTX_BUF_MBXB,      480             // the experts' normalized input rows,
        .equ CTX_BUF_MY,        488             // the outputs [token][choice][dim],
        .equ CTX_BUF_MSEL,      496             // choices and weights [token][MOE_MAX_USED],
        .equ CTX_BUF_MGRP,      504             // each expert's (token, choice) list
        .equ CTX_IS_HYB,        512             // 1 = .asmbin v6 (q35.s)
        .equ CTX_ROT,           520
        .equ CTX_SH_DIM,        528
        .equ CTX_NKH,           536
        .equ CTX_NVH,           544
        .equ CTX_KD,            552
        .equ CTX_VD,            560
        .equ CTX_TAPS,          568
        .equ CTX_BUF_DN,        576             // DeltaNet slots (g_dn_off)
        .equ CTX_BUF_DNB,       584             // q35_prefill: the fused rows of a pass
        .equ CTX_BUF_MQ8,       592             // moe_layer_batch: the experts' input
                                                // rows quantized once a layer, [max_seq]
                                                // of dim + dim / 4 bytes (int8, scales,
                                                // Q4_K sums)
        .equ CTX_IS_Q4,         600             // 1 = .asmbin v7 (q4.s)
        .equ CTX_HC_LR,         608             // the mixers' low rank
        .equ CTX_Q4F,           616             // Q4F_* (0 before v7: DeltaNet's silu gate)
        .equ CTX_DESC7,         624             // the v7 descriptors (in the mapping)
        .equ CTX_BUF_H,         632             // [HC][dim] the residual's streams
        .equ CTX_BUF_HN,        640             // [HC][dim] the normalized streams
        .equ CTX_BUF_HG,        648             // [HC][dim] the mixer's gate, PLE's key
        .equ CTX_BUF_HR,        656             // [low rank + HC] (+ PLE's gates)
        .equ CTX_BUF_PE,        664             // PLE: e [dim], value [dim], g v [HC][dim]
        .equ CTX_BUF_RING,      672             // PLE: [PLE_RING][HC][dim] normalized g v
        .equ CTX_PLE_TAB,       680             // the table's rows (mapped by q4_ple_open)
        .equ CTX_PLE_CTX,       688             // u32 x2: the next token's n-gram context
        .equ CTX_BUF_MH,        696             // q35_prefill v7: [max_seq][HC][dim] streams
        .equ CTX_BUF_INJF,      704             // [max_seq][HC] the MLP mixer's weights
        .equ CTX_BUF_BHN,       712             // a pass: [cap][HC][dim] normalized streams,
        .equ CTX_BUF_BHG,       720             // [cap][HC][dim] gate logits / PLE keys,
        .equ CTX_BUF_BGN,       728             // [cap][HC][dim] PLE's normalized g v,
        .equ CTX_BUF_BGV,       736             // [cap][HC][dim] PLE's g v,
        .equ CTX_BUF_BHR,       744             // [cap][Q4_RS] r,
        .equ CTX_BUF_BINJ,      752             // [cap][HC] the attention mixer's weights,
        .equ CTX_BUF_BPG,       760             // [cap][HC] PLE's gates,
        .equ CTX_BUF_BPE,       768             // [cap][dim] PLE's e,
        .equ CTX_BUF_BPV,       776             // [cap][dim] PLE's values
        .equ CTX_N_ALL,         784             // layers with state of their own: the
                                                // trunk's, with --mtp its MTP block too
        .equ Q4_RS,             512             // floats of an r row (low rank + HC)
        .equ CTX_SIZE,          832

// adrp + add for a symbol in a static executable
        .macro ADR_L reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
        .endm

// g_ktab for the next matmul job: the LM head's kernels (Q6_K rows in v7 files
// with Q4F_LMH6; with KT_LMH_FILE there is no copy of them, matmulq6.s).
// Clobbers x9, x10.
        .equ KT_LMH_FILE, 320
        .equ LMX_Q8,    1               // lmh_call: the kernel's x: q8_xq, q8_xs
        .equ LMX_Q8B,   2               // these and q6h2's second
        .equ LMX_HN3,   3               // hn_xq's first 3
        .equ LMX_HN4,   4               // its first 4
        .equ LMX_HN5,   5               // its fifth alone
        .macro SET_KTAB_LMH
        ADR_L   x9, g_lmh_kt
        ldr     x10, [x9]
        ADR_L   x9, g_ktab
        str     x10, [x9]
        .endm

// R16 rd, layer, off, tmp: rd = the layer's BF16 rows from q4_rows_bf16 (q4.s)
// at off (R16_ROUTER: its router's, R16_BA: DeltaNet's b and a), or 0: then
// the F32 rows of the file. Layers from Q4R16_MAX on have none. Clobbers tmp
// and the flags.
        .equ Q4R16_MAX, 128
        .equ R16_ROUTER, 0
        .equ R16_BA, 8
        .macro R16 rd, layer, off, tmp
        cmp     \layer, #Q4R16_MAX
        csel    \tmp, \layer, xzr, lo
        adrp    \rd, q4_r16
        add     \rd, \rd, :lo12:q4_r16
        add     \rd, \rd, \tmp, lsl #4
        ldr     \rd, [\rd, #\off]
        csel    \rd, \rd, xzr, lo
        .endm

// --defsym MOE_PROF=1 (tests): counter ticks since the last mark into slot
// s of moe_prof (moe.s), printed after the prompt by moe_prof_print; x0-x3
// and the flags kept. Slots 0-8 and 15: the prompt of a model with experts,
// 9-14 generation, 16-23 the steps of q35_prefill (v6)
        .equ MPROF_LAST, (8 * 48)       // moe_prof: the last mark after the slots
        .equ TOKP_MAX, 4096             // tok_prof_mark: marks of generation's tokens
        .macro MPROF s
        .ifdef MOE_PROF
        stp     x0, x1, [sp, #-32]!
        stp     x2, x3, [sp, #16]
        mrs     x3, nzcv
        mrs     x0, cntvct_el0
        adrp    x1, moe_prof
        add     x1, x1, :lo12:moe_prof
        ldr     x2, [x1, #MPROF_LAST]
        str     x0, [x1, #MPROF_LAST]
        sub     x0, x0, x2
        ldr     x2, [x1, #(8 * \s)]
        add     x2, x2, x0
        str     x2, [x1, #(8 * \s)]
        msr     nzcv, x3
        ldp     x2, x3, [sp, #16]
        ldp     x0, x1, [sp], #32
        .endif
        .endm

// raw syscall: number in x8
        .macro SYSCALL nr
        mov     x8, #\nr
        svc     #0
        .endm

// expf on 4 lanes, inline (math.s, npu.s): x < -87.33654 -> 0, x > 88.37626
// clamped; k = round-half-even(x * log2e), r = x - k * ln2 (in two parts),
// 2^k times a degree-6 Taylor polynomial of r. EXP_CONSTS loads the
// constants into v20-v31 once per call of the user (x9 clobbered); EXP1 /
// EXP2 compute one / two vectors, the two interleaved step by step so that
// the latency of one chain hides behind the other. Temporaries per vector:
// keep-mask m, k, k as an integer ki, polynomial p, q.
        .macro  EXP_CONSTS
        ADR_L   x9, expf_consts
        ld1r    {v20.4s}, [x9], #4      // exp_lo
        ld1r    {v21.4s}, [x9], #4      // exp_hi
        ld1r    {v22.4s}, [x9], #4      // log2e
        ld1r    {v23.4s}, [x9], #4      // ln2_hi
        ld1r    {v24.4s}, [x9], #4      // ln2_lo
        ld1r    {v25.4s}, [x9], #4      // c6
        ld1r    {v26.4s}, [x9], #4      // c5
        ld1r    {v27.4s}, [x9], #4      // c4
        ld1r    {v28.4s}, [x9], #4      // c3
        ld1r    {v29.4s}, [x9], #4      // c2
        ld1r    {v30.4s}, [x9], #4      // 1.0
        movi    v31.4s, #127
        .endm

        .macro  EXP_STEP a, m, k, ki, p, q, s
        .if \s == 0
        fcmge   \m\().4s, \a\().4s, v20.4s
        .elseif \s == 1
        fmax    \a\().4s, \a\().4s, v20.4s
        .elseif \s == 2
        fmin    \a\().4s, \a\().4s, v21.4s
        .elseif \s == 3
        fmul    \k\().4s, \a\().4s, v22.4s
        .elseif \s == 4
        frintn  \k\().4s, \k\().4s
        .elseif \s == 5
        fcvtzs  \ki\().4s, \k\().4s
        .elseif \s == 6
        fmls    \a\().4s, \k\().4s, v23.4s
        .elseif \s == 7
        fmls    \a\().4s, \k\().4s, v24.4s
        .elseif \s == 8
        mov     \p\().16b, v26.16b
        .elseif \s == 9
        fmla    \p\().4s, v25.4s, \a\().4s
        .elseif \s == 10
        mov     \q\().16b, v27.16b
        .elseif \s == 11
        fmla    \q\().4s, \p\().4s, \a\().4s
        .elseif \s == 12
        mov     \p\().16b, v28.16b
        .elseif \s == 13
        fmla    \p\().4s, \q\().4s, \a\().4s
        .elseif \s == 14
        mov     \q\().16b, v29.16b
        .elseif \s == 15
        fmla    \q\().4s, \p\().4s, \a\().4s
        .elseif \s == 16
        mov     \p\().16b, v30.16b
        .elseif \s == 17
        fmla    \p\().4s, \q\().4s, \a\().4s
        .elseif \s == 18
        mov     \q\().16b, v30.16b
        .elseif \s == 19
        fmla    \q\().4s, \p\().4s, \a\().4s
        .elseif \s == 20
        add     \ki\().4s, \ki\().4s, v31.4s
        .elseif \s == 21
        shl     \ki\().4s, \ki\().4s, #23
        .elseif \s == 22
        fmul    \a\().4s, \q\().4s, \ki\().4s
        .else
        and     \a\().16b, \a\().16b, \m\().16b
        .endif
        .endm

        .macro  EXP1 a, m, k, ki, p, q
        .irp    s, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
        EXP_STEP \a, \m, \k, \ki, \p, \q, \s
        .endr
        .endm

        .macro  EXP2 a, am, ak, aki, ap, aq, b, bm, bk, bki, bp, bq
        .irp    s, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23
        EXP_STEP \a, \am, \ak, \aki, \ap, \aq, \s
        EXP_STEP \b, \bm, \bk, \bki, \bp, \bq, \s
        .endr
        .endm

// smp_cfg (sample.s): how the next token is drawn; a request of --serve brings
// the same bytes
        .equ SMP_TEMP,  0               // f32 temperature (0: the largest logit)
        .equ SMP_TOPP,  4               // f32 --top-p
        .equ SMP_MINP,  8               // f32 --min-p
        .equ SMP_TOPK,  12              // u32 --top-k (0: SMP_KMAX)
        .equ SMP_PRES,  16              // f32 --presence-penalty
        .equ SMP_FREQ,  20              // f32 --frequency-penalty
        .equ SMP_SEED,  24              // u64 --seed
        .equ SMP_SZ,    32
        .equ SMP_KMAX,  256             // top-k at most

// aq_st (attnpass.s, attnh.s): the tokens of a pass whose attention runs together
        .equ AQ_NB,     0               // blocks of 4 rows in the union of its tokens' rows
        .equ AQ_NW,     8               // words of 16 of them
        .equ AQ_BL,     16              // u32 [AQ_NB] their first rows (0: the cache in order)
        .equ AQ_M,      24              // tokens
        .equ AQ_POS,    32              // the position of the first
        .equ AQ_RS,     40              // bytes of a head's scores
        .equ AQ_SS,     48              // of a token's
        .equ AQ_BM,     56              // u64 [tokens][AQ_WS] a bit per row of the union: its own
        .equ AQ_BR,     64              // u32 [tokens][AQ_WS] how many of them before the word
        .equ AQ_WS,     72
        .equ AQ_B0,     80              // the first token's row in buf_dnb, buf_batt
        .equ AQ_LAYER,  88              // the layer (attnh.s)
        .equ AQ_N,      96              // u64 [AH_G] rows of each token
        .equ AQ_K0,     (AQ_N + 8 * AH_G) // the first token whose sums the threads make (gxattn.s)
        .equ AQ_ST,     (AQ_K0 + 8)
        .equ AH_SCB,    (9 << 12)       // ah_sm_item: bytes of a quad's scores on its stack

        .ifndef PF4                     // the prefetch distance of the GEMV copies for four or
        .equ    PF4, 512                // more A76 (bytes of weights ahead): 512 by the board's
        .endif                          // decode shapes (window 83's dkbench), 1024 before
