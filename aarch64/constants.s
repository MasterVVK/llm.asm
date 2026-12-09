// ============================================================================
// constants.s — AArch64 Linux port: syscalls, .asmbin layout, runtime context
// GNU as syntax, zero libc. Mirrors shared/constants.inc of the x86-64 build.
// ============================================================================

        .arch   armv8.2-a+dotprod+fp16

// --- Linux AArch64 (asm-generic) syscall numbers ---
        .equ SYS_openat,        56
        .equ SYS_close,         57
        .equ SYS_read,          63
        .equ SYS_pread64,       67
        .equ SYS_write,         64
        .equ SYS_fstat,         80
        .equ SYS_exit,          93
        .equ SYS_exit_group,    94
        .equ SYS_clock_gettime, 113
        .equ SYS_munmap,        215
        .equ SYS_clone,         220
        .equ SYS_mmap,          222
        .equ SYS_madvise,       233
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
        .equ MADV_HUGEPAGE,     14
        .equ CLOCK_MONOTONIC,   1
        // CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD
        .equ CLONE_THREAD_FLAGS, 0x00010F00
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
        .equ WORKER_STACK_SIZE, 262144          // matmul_q4_0_4x4b_u* / q4k_4x4b_u* keep a 68 / 80 KiB group on it
        .equ MAX_PROMPT_TOKENS, 8192
        .equ MAX_GEN_TOKENS,    8192
        .equ Q8_MAX_K,          16384
        .equ MAX_BATCH,         32              // prompt tokens per weight pass, at most
        .equ NPU_BATCH,         256             // with --npu (npu.s): the fp16 tiles of
                                                // the NPU need passes of a few hundred
        .equ NPU_MIN_B,         16              // smaller passes stay on the CPU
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
        .equ CTX_SIZE,          448

// adrp + add for a symbol in a static executable
        .macro ADR_L reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
        .endm

// raw syscall: number in x8
        .macro SYSCALL nr
        mov     x8, #\nr
        svc     #0
        .endm
