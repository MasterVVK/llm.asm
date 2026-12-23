// ============================================================================
// gpudq.s — "gputest dq": the GPU's expert kernel on the CPU's packed weights
// (shaders/mm_dq.vasm) over imported memory, beside the tile kernel
// (shaders/mm_qk.vasm) on the same experts and rows. Included by gputest.s,
// whose helpers it uses; build_gpu.sh links the engine's row writer
// (gxsplit.s), tile maker (gxtile.s) and CPU kernels (matmul*.s) to it.
//
//   gputest [--dev PATH] dq DQ.bin TILE.bin [key=value ...]
//       DQ.bin: a variant of mm_dq with -DOUT=slots, TILE.bin: the variant of
//       mm_qk for the same matrices. MB MiB of random packed experts (codes,
//       scales and mins of all values, fp16 d and dmin normal) stand for a
//       model's: anonymous memory in 4 KiB pages, imported read-only, so the
//       GPU reads the very bytes that the CPU's kernels read. Each of R reps
//       picks E experts at random and S pairs (tokens) for each, and does
//       what the engine would for a batch, every step timed:
//       - mm_dq: gx_split8 writes the pairs' rows, they and the work list are
//         cleaned out of the CPU's caches, then the dispatch;
//       - the tile kernel: gx_tiles makes the experts' tiles in GPU memory
//         (one thread, cleaned), the rows are copied in groups of 4 with their
//         scale tables, then the dispatch;
//       - both kernels' outputs are compared bit for bit, and C of the experts
//         with matmul_q4k_4x4b_u / matmul_q5k_4x4b_u, whose time is one
//         thread's of the CPU.
//       GPU times are the GPU's timestamps around RUN_COMPUTE, clocks its
//       cycles by them; GOPS counts a product and an addition per weight and
//       pair (padding slots not). The means leave the first rep out; the last
//       line is how much of the other reps' time the GPU was at work.
// Keys:
// - q5k=0|1     the matrices: Q4_K (default) or Q5_K
// - k=K m=M     input length (a multiple of 256, the kernels' own -DK; default
//               2048) and rows (of 64; default 1024)
// - mb=MB       MiB of experts (default 512, at most 1024)
// - thp=0|1     1: ask for 2 MiB pages; gpu=1: a CPU-cached kbase buffer in
//               place of the import
// - experts=E   of a dispatch (default 64, at most 256); rand=0: in the order
//               of memory instead of at random
// - slots=S     pairs of each expert (default 8, at most 32); a multiple of 4
//               leaves no padding
// - tokens=T    token rows the pairs are drawn from (default 64)
// - reps=R      (default 8); burst=B: a dispatch is run B times in a row and
//               its last run counts (default 2)
// - pause=US    microseconds of sleep before every run (default 0); with
//               burst=1 the GPU is idle most of the time and its clock stays low
// - task=K      task increment (default 4, as the engine's)
// - tiles=0|1   0: without the tile kernel (TILE.bin not read)
// - check=C     experts of a rep checked with the CPU's kernel (default 2)
// - seed=N      of the random numbers (default 1)
// - show=0|1    0: print the means only
// - dry=1       no device: all but the dispatches and what reads their outputs
// - save=PREFIX the last rep's buffers as files: PREFIX.weights, .rows, .work,
//               .out, .tiles, .rowst, .workt, .outt, .ref (the CPU's outputs of
//               the experts checked), .perm (the experts, u32), .stok (each
//               slot's token, u32), .tok (the tokens' quantized rows);
//               scripts/valhall_dq.py --saved checks them offline
// GPU memory: the buffers and the tiles (96 MiB for the defaults) and MB MiB
// pinned.
// ============================================================================
        .equ DP_Q5K,            0
        .equ DP_K,              8
        .equ DP_M,              16
        .equ DP_MB,             24
        .equ DP_EXP,            32
        .equ DP_SLOTS,          40
        .equ DP_REPS,           48
        .equ DP_BURST,          56
        .equ DP_TOK,            64
        .equ DP_CHECK,          72
        .equ DP_TILES,          80
        .equ DP_TASK,           88
        .equ DP_SEED,           96
        .equ DP_GPU,            104
        .equ DP_THP,            112
        .equ DP_RAND,           120
        .equ DP_DRY,            128
        .equ DP_SHOW,           136
        .equ DP_SAVE,           144             // PREFIX or 0
        .equ DP_PAUSE,          152

        .equ DV_SB,             0               // bytes of a super-block of 4 rows
        .equ DV_EB,             8               // of an expert's packed matrix
        .equ DV_N,              16              // experts in the memory
        .equ DV_P,              24              // slots an expert, padded to 4
        .equ DV_ENT,            32              // entries of mm_dq's work list
        .equ DV_ENTT,           40              // and of the tile kernel's
        .equ DV_ROW,            48              // bytes of a token's row, 5 K / 4
        .equ DV_TILE,           56              // of a tile of 64 rows
        .equ DV_TB,             64              // of an expert's tiles
        .equ DV_NSLOT,          72              // slots of a dispatch, E * P
        .equ DV_PERM,           80              // u32 [N]: the rep's experts first
        .equ DV_STOK,           88              // u32 [NSLOT]: each slot's token
        .equ DV_TOKR,           96              // the tokens' quantized rows
        .equ DV_REF,            104             // the CPU kernel's outputs [C][S][M]
        .equ DV_RNG,            112             // the random numbers' state
        .equ DV_CODE,           120             // the kernels' GPU addresses
        .equ DV_CODET,          128
        .equ DV_DESC,           136             // the descriptors: CPU, GPU address
        .equ DV_DESCG,          144
        .equ DV_REP,            152             // the rep, from 1
        .equ DV_BUF,            160             // DQB_*: CPU, GPU address, bytes, 0
        .equ DQB_WEIGHTS,       (DV_BUF + 32 * 0)
        .equ DQB_ROWS,          (DV_BUF + 32 * 1)
        .equ DQB_WORK,          (DV_BUF + 32 * 2)
        .equ DQB_OUT,           (DV_BUF + 32 * 3)
        .equ DQB_TILES,         (DV_BUF + 32 * 4)
        .equ DQB_ROWST,         (DV_BUF + 32 * 5)
        .equ DQB_WORKT,         (DV_BUF + 32 * 6)
        .equ DQB_OUTT,          (DV_BUF + 32 * 7)
        .equ DV_T0,             (DV_BUF + 32 * 8)       // rep 2's start
        .equ DV_SIZE,           (DV_T0 + 8)

        .equ DT_SPLIT,          0               // a rep's times (ns) and clocks:
        .equ DT_CLEAN,          8               // mm_dq's rows, their cleaning
        .equ DT_DQ,             16              // mm_dq, its cycles
        .equ DT_DQC,            24
        .equ DT_TILES,          32              // the tiles, made and cleaned
        .equ DT_ROWST,          40              // the tile kernel's rows, cleaned
        .equ DT_CLEANT,         48
        .equ DT_TK,             56              // the tile kernel, its cycles
        .equ DT_TKC,            64
        .equ DT_CPU,            72              // the CPU's kernel, C experts
        .equ DT_N,              10

        .equ DQD_TSD,           0x40            // in the descriptors' page
        .equ DQD_SPD,           0x80
        .equ DQD_SPDT,          0xC0
        .equ DQD_FAU,           0x400
        .equ DQD_FAUT,          0x600

        .macro  DQ_TEXT s
        ADR_L   x0, \s
        bl      dq_ps
        .endm

cmd_dq:
        cmp     x19, #4                         // dq DQ.bin TILE.bin
        b.lo    usage
        add     x22, x20, #32                   // key=value ...
        sub     x23, x19, #4
1:      cbz     x23, 2f
        ldr     x24, [x22], #8
        sub     x23, x23, #1
        mov     x0, x24
        ADR_L   x1, dq_keys
        ADR_L   x2, dp
        bl      kv_num
        cmp     x0, #1
        b.eq    1b
        cbnz    x0, usage                       // out of range
        mov     x0, x24
        ADR_L   x1, s_key_save
        bl      kv_value
        cbz     x0, usage
        ADR_L   x9, dp
        str     x0, [x9, #DP_SAVE]
        b       1b
2:      bl      dq_sizes
        cbz     x0, 8f
        ADR_L   x19, dv
        ADR_L   x22, dp
        ldr     x9, [x22, #DP_DRY]
        cbnz    x9, 3f
        bl      gpu_open
        tbnz    x0, #63, 8f
        bl      gpu_queue_init
        tbnz    x0, #63, 8f
        ldr     x0, [x20, #16]                  // the kernels
        bl      read_shader
        cbz     x0, 8f
        bl      load_code
        cbz     x0, 8f
        ADR_L   x9, hv
        ldr     x10, [x9, #HV_EXEC_GPU]
        str     x10, [x19, #DV_CODE]
        ldr     x10, [x9, #HV_DESC_CPU]
        ldr     x11, [x9, #HV_DESC_GPU]
        str     x10, [x19, #DV_DESC]
        str     x11, [x19, #DV_DESCG]
        ldr     x9, [x22, #DP_TILES]
        cbz     x9, 3f
        ldr     x0, [x20, #24]
        bl      read_shader
        cbz     x0, 8f
        bl      load_code
        cbz     x0, 8f
        ADR_L   x9, hv
        ldr     x10, [x9, #HV_EXEC_GPU]
        str     x10, [x19, #DV_CODET]
3:      bl      dq_buffers
        cbz     x0, 8f
        bl      dq_weights
        cbz     x0, 8f
        bl      dq_tokens
        ldr     x9, [x22, #DP_DRY]
        cbnz    x9, 4f
        bl      dq_descs
        ADR_L   x0, s_h_before
        bl      hello_freq
4:      mov     x23, #1                         // the reps
5:      str     x23, [x19, #DV_REP]
        cmp     x23, #2
        b.ne    51f
        bl      sys_clock_ns
        str     x0, [x19, #DV_T0]
51:     bl      dq_rep
        cbz     x0, 8f
        ldr     x9, [x22, #DP_REPS]
        add     x23, x23, #1
        cmp     x23, x9
        b.ls    5b
        bl      dq_means
        bl      dq_save_all
        cbz     x0, 8f
        ldr     x9, [x22, #DP_DRY]
        cbnz    x9, 6f
        ADR_L   x0, s_h_after
        bl      hello_freq
6:      mov     x0, #1
        b       finish
8:      mov     x0, #0
        b       finish

// --- sizes and memory ------------------------------------------------------------

// uint64 dq_sizes(void) -> 1 if the parameters fit together (else 0, printed):
// the sizes in dv, and gpu_alloc_limit raised to what they need
dq_sizes:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, dp
        ADR_L   x20, dv
        ldr     x9, [x19, #DP_SEED]
        str     x9, [x20, #DV_RNG]
        ldr     x1, [x19, #DP_K]
        tst     x1, #255
        b.ne    8f
        ldr     x2, [x19, #DP_M]
        tst     x2, #63
        b.ne    8f
        ldr     x3, [x19, #DP_Q5K]
        mov     x4, #576                        // a super-block of 4 rows
        mov     x5, #704
        cmp     x3, #0
        csel    x4, x4, x5, eq
        str     x4, [x20, #DV_SB]
        lsr     x5, x1, #8
        mul     x4, x4, x5
        lsr     x5, x2, #2
        mul     x4, x4, x5                      // an expert
        str     x4, [x20, #DV_EB]
        ldr     x5, [x19, #DP_MB]
        lsl     x5, x5, #20
        udiv    x6, x5, x4
        str     x6, [x20, #DV_N]
        ldr     x7, [x19, #DP_EXP]              // E <= N, C <= E
        cmp     x7, x6
        b.hi    8f
        ldr     x8, [x19, #DP_CHECK]
        cmp     x8, x7
        b.hi    8f
        ldr     x8, [x19, #DP_SLOTS]
        add     x8, x8, #3
        and     x8, x8, #~3
        str     x8, [x20, #DV_P]
        mul     x9, x7, x8
        str     x9, [x20, #DV_NSLOT]
        lsr     x10, x9, #2                     // the work lists: a warp for 32 rows
        lsr     x11, x2, #5                     // x 4 slots or 16 x 8; for the tile
        mul     x11, x11, x10                   // kernel, 64 x 4
        add     x11, x11, #3
        and     x11, x11, #~3
        str     x11, [x20, #DV_ENT]
        cmp     x11, #0x10, lsl #12             // 65536 at most
        b.hi    8f
        lsr     x12, x2, #6
        mul     x12, x12, x10
        add     x12, x12, #3
        and     x12, x12, #~3
        str     x12, [x20, #DV_ENTT]
        add     x13, x1, x1, lsr #2             // a token's row
        str     x13, [x20, #DV_ROW]
        mov     x14, #1536                      // a record of a tile
        mov     x15, #1792
        cmp     x3, #0
        csel    x14, x14, x15, eq
        lsr     x15, x1, #5
        mul     x14, x14, x15
        str     x14, [x20, #DV_TILE]
        lsr     x15, x2, #6
        mul     x14, x14, x15
        str     x14, [x20, #DV_TB]
        str     x5, [x20, #(DQB_WEIGHTS + 16)]  // the buffers' bytes
        add     x15, x1, x1, lsl #2             // 10 K a group of 8 slots
        lsl     x15, x15, #1
        add     x16, x10, #1
        lsr     x16, x16, #1
        mul     x15, x15, x16
        str     x15, [x20, #(DQB_ROWS + 16)]
        lsl     x11, x11, #4
        str     x11, [x20, #(DQB_WORK + 16)]
        mul     x16, x9, x2
        lsl     x16, x16, #2
        str     x16, [x20, #(DQB_OUT + 16)]
        mul     x14, x14, x7
        str     x14, [x20, #(DQB_TILES + 16)]
        add     x17, x1, x1, lsl #1             // 6 K
        lsl     x17, x17, #1
        mul     x17, x17, x10
        str     x17, [x20, #(DQB_ROWST + 16)]
        lsl     x12, x12, #4
        str     x12, [x20, #(DQB_WORKT + 16)]
        str     x16, [x20, #(DQB_OUTT + 16)]
        add     x9, x15, x11
        add     x9, x9, x16, lsl #1
        add     x9, x9, x14
        add     x9, x9, x17
        add     x9, x9, x12
        ldr     x10, [x19, #DP_GPU]             // the weights too
        cmp     x10, #0
        csel    x10, x5, xzr, ne
        add     x9, x9, x10
        add     x9, x9, #(1 << 20)              // the code, ring, descriptors
        ADR_L   x10, gpu_alloc_limit
        str     x9, [x10]
        mov     x0, #1
        b       9f
8:      mov     x0, #2
        ADR_L   x1, s_dq_bad
        bl      write_cstr
        mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 dq_buffers(void) -> 1 when every buffer but the weights is there: the
// GPU's (CPU-cached; the inputs read-only for the GPU, the outputs filled with
// 0xDEADBEEF and cleaned), in a dry run and for the CPU's own anonymous memory
dq_buffers:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        ADR_L   x19, dv
        ADR_L   x20, dp
        mov     x21, #1                         // DQB_ROWS ..
1:      add     x22, x19, #DV_BUF
        add     x22, x22, x21, lsl #5
        cmp     x21, #4                         // the tile kernel's
        b.lo    2f
        ldr     x9, [x20, #DP_TILES]
        cbz     x9, 5f
2:      ldr     x0, [x22, #16]
        ldr     x9, [x20, #DP_DRY]
        cbz     x9, 3f
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    8f
        mov     x1, x0
        b       4f
3:      and     x9, x21, #3                     // 3 and 7: outputs
        cmp     x9, #3
        ldr     x1, =GMEM_IN_CACHED
        ldr     x9, =GMEM_DATA_CACHED
        csel    x1, x9, x1, eq
        bl      gpu_alloc
        cbz     x0, 8f
4:      stp     x0, x1, [x22]
        and     x9, x21, #3
        cmp     x9, #3
        b.ne    5f
        ldr     x1, [x22, #16]
        ldr     w9, =POISON
41:     subs    x1, x1, #4
        str     w9, [x0, x1]
        b.hi    41b
        ldr     x1, [x22, #16]
        bl      gpu_cache_clean
5:      add     x21, x21, #1
        cmp     x21, #8
        b.lo    1b
        ldr     x0, [x19, #DV_N]                // the CPU's own
        lsl     x0, x0, #2
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    8f
        str     x0, [x19, #DV_PERM]
        ldr     x9, [x19, #DV_N]
6:      subs    x9, x9, #1                      // perm[i] = i
        str     w9, [x0, x9, lsl #2]
        b.hi    6b
        ldr     x0, [x19, #DV_NSLOT]
        lsl     x0, x0, #2
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    8f
        str     x0, [x19, #DV_STOK]
        ldr     x0, [x19, #DV_ROW]
        ldr     x9, [x20, #DP_TOK]
        mul     x0, x0, x9
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    8f
        str     x0, [x19, #DV_TOKR]
        ldr     x0, [x20, #DP_CHECK]
        cbz     x0, 7f
        ldr     x9, [x20, #DP_SLOTS]
        mul     x0, x0, x9
        ldr     x9, [x20, #DP_M]
        mul     x0, x0, x9
        lsl     x0, x0, #2
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    8f
        str     x0, [x19, #DV_REF]
7:      mov     x0, #1
        b       9f
8:      mov     x0, #2
        ADR_L   x1, s_dq_nomem
        bl      write_cstr
        mov     x0, #0
9:      ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 dq_rand(uint64 n x0) -> a random number below n (xorshift64*, its high
// bits). Leaf.
dq_rand:
        ADR_L   x9, dv
        ldr     x10, [x9, #DV_RNG]
        eor     x10, x10, x10, lsr #12
        eor     x10, x10, x10, lsl #25
        eor     x10, x10, x10, lsr #27
        str     x10, [x9, #DV_RNG]
        ldr     x11, =2685821657736338717
        mul     x10, x10, x11
        umulh   x0, x10, x0
        ret

// void dq_fill(void *p x0, uint64 bytes x1): random bytes, 8 xorshift64 side by
// side; bytes a multiple of 64
dq_fill:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, #0
1:      mov     x0, #-1                         // the seeds, not 0
        bl      dq_rand
        orr     x0, x0, #1
        add     x9, sp, #48
        str     x0, [x9, x21, lsl #3]
        add     x21, x21, #1
        cmp     x21, #8
        b.lo    1b
        ldp     q0, q1, [sp, #48]
        ldp     q2, q3, [sp, #80]
2:
        .irp    r, 0, 1, 2, 3
        shl     v4.2d, v\r\().2d, #13
        eor     v\r\().16b, v\r\().16b, v4.16b
        ushr    v4.2d, v\r\().2d, #7
        eor     v\r\().16b, v\r\().16b, v4.16b
        shl     v4.2d, v\r\().2d, #17
        eor     v\r\().16b, v\r\().16b, v4.16b
        .endr
        stp     q0, q1, [x19], #32
        stp     q2, q3, [x19], #32
        subs    x20, x20, #64
        b.hi    2b
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// uint64 dq_weights(void) -> 1 when MB MiB of random experts are visible to the
// GPU: every byte random but the fp16 d and dmin of each super-block, which are
// made positive and normal (exponent field 3 to 6). Anonymous memory, imported;
// or with gpu=1 a kbase buffer
dq_weights:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, dv
        ADR_L   x20, dp
        add     x19, x19, #DQB_WEIGHTS
        ldr     x9, [x20, #DP_GPU]
        ldr     x10, [x20, #DP_DRY]
        cmp     x9, #0
        ccmp    x10, #0, #0, ne
        ldr     x0, [x19, #16]
        b.ne    1f
        ldr     x1, =GMEM_IN_CACHED
        bl      gpu_alloc
        cbz     x0, 8f
        stp     x0, x1, [x19]
        b       2f
1:      bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    7f
        stp     x0, x0, [x19]
        ldr     x1, [x19, #16]
        mov     x2, #MADV_NOHUGEPAGE
        mov     x3, #MADV_HUGEPAGE
        ldr     x9, [x20, #DP_THP]
        cmp     x9, #0
        csel    x2, x2, x3, eq
        bl      sys_madvise
2:      bl      sys_clock_ns
        mov     x21, x0
        ldr     x0, [x19]
        ldr     x1, [x19, #16]
        bl      dq_fill
        ADR_L   x9, dv
        ldr     x0, [x19]                       // d, dmin
        ldr     x2, [x9, #DV_SB]
        ldr     x1, [x9, #DV_EB]
        ldr     x10, [x9, #DV_N]
        mul     x1, x1, x10
        movi    v6.8h, #0x0F, lsl #8
        orr     v6.8h, #0xFF
        movi    v7.8h, #0x0C, lsl #8
3:      ldr     q5, [x0, #48]
        and     v5.16b, v5.16b, v6.16b
        add     v5.8h, v5.8h, v7.8h
        str     q5, [x0, #48]
        add     x0, x0, x2
        subs    x1, x1, x2
        b.hi    3b
        bl      sys_clock_ns
        sub     x22, x0, x21
        bl      put_pre                         // dq: N experts of B bytes, ...
        ADR_L   x9, dv
        ldr     x0, [x9, #DV_N]
        bl      dq_pu
        DQ_TEXT s_dq_w1
        ADR_L   x9, dv
        ldr     x0, [x9, #DV_EB]
        bl      dq_pu
        DQ_TEXT s_dq_w2
        mov     x0, x22
        bl      put_ms
        DQ_TEXT s_dq_w3
        ldr     x9, [x20, #DP_DRY]
        cbnz    x9, 6f
        ldr     x9, [x20, #DP_GPU]
        cbz     x9, 4f
        ldr     x0, [x19]
        ldr     x1, [x19, #16]
        bl      gpu_cache_clean
        DQ_TEXT s_dq_kbase
        b       6f
4:      bl      sys_clock_ns                    // the import
        mov     x21, x0
        ldr     x0, [x19]
        ldr     x1, [x19, #16]
        bl      gpu_import
        tbnz    x0, #63, 8f
        bl      gpu_import_mmap
        cbz     x0, 8f
        str     x0, [x19, #8]
        bl      sys_clock_ns
        sub     x22, x0, x21
        mov     x21, x0
        bl      gpu_import_map
        tbnz    x0, #63, 8f
        bl      sys_clock_ns
        sub     x21, x0, x21
        DQ_TEXT s_dq_i1
        mov     x0, x22
        bl      put_ms
        DQ_TEXT s_dq_i2
        mov     x0, x21
        bl      put_ms
        DQ_TEXT s_i_ms
6:      mov     x0, #1
        b       9f
7:      mov     x0, #2
        ADR_L   x1, s_dq_nomem
        bl      write_cstr
8:      mov     x0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void dq_tokens(void): T tokens' rows as moe_q8_item leaves them: random f32
// x, a scale of its own for each (2^-2 to 2^2), one block of zeros in every 8th,
// quantized by quantize_core: int8 [K], xs [K / 32], xf [K / 32]
dq_tokens:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        ADR_L   x19, dv
        ADR_L   x20, dp
        mov     w9, #1                          // with the blocks' sums
        ADR_L   x10, g_q4k_on
        str     w9, [x10]
        ldr     x22, [x19, #DV_TOKR]
        mov     x21, #0
1:      ADR_L   x23, dq_x
        mov     x0, x23
        ldr     x1, [x20, #DP_K]
        lsl     x1, x1, #2
        bl      dq_fill
        mov     x9, #5
        udiv    x10, x21, x9
        msub    x10, x10, x9, x21               // t % 5
        add     x10, x10, #(127 - 2)
        lsl     w10, w10, #23
        dup     v1.4s, w10
        mov     x0, x23
        ldr     x1, [x20, #DP_K]
2:      ldr     q0, [x0]
        scvtf   v0.4s, v0.4s, #31
        fmul    v0.4s, v0.4s, v1.4s
        str     q0, [x0], #16
        subs    x1, x1, #4
        b.hi    2b
        and     x9, x21, #7
        cmp     x9, #3
        b.ne    3f
        mov     x0, x23
        mov     x1, #128
        bl      gpu_zero_g
3:      mov     x0, x23
        ldr     x1, [x20, #DP_K]
        mov     x2, x22
        add     x3, x22, x1
        add     x5, x3, x1, lsr #3
        bl      quantize_core
        ldr     x9, [x19, #DV_ROW]
        add     x22, x22, x9
        add     x21, x21, #1
        ldr     x9, [x20, #DP_TOK]
        cmp     x21, x9
        b.lo    1b
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void dq_descs(void): the descriptors of both kernels in the page: a TSD (no
// TLS, no workgroup memory), an SPD each (.regs 64, preload r55 and r57) and
// their FAU tables
dq_descs:
        ADR_L   x9, dv
        ADR_L   x10, dp
        ldr     x11, [x9, #DV_DESC]
        mov     x12, #0x1F
        lsl     x12, x12, #32
        mov     x13, #0x10000000
        lsl     x13, x13, #32
        stp     x12, x13, [x11, #DQD_TSD]
        stp     xzr, xzr, [x11, #(DQD_TSD + 16)]
        mov     x12, #0x280
        lsl     x12, x12, #32
        orr     x12, x12, #0x18
        ldr     x13, [x9, #DV_CODE]
        stp     x12, x13, [x11, #DQD_SPD]
        stp     xzr, xzr, [x11, #(DQD_SPD + 16)]
        ldr     x13, [x9, #DV_CODET]
        stp     x12, x13, [x11, #DQD_SPDT]
        stp     xzr, xzr, [x11, #(DQD_SPDT + 16)]
        ldr     x14, [x10, #DP_M]
        add     x12, x11, #DQD_FAU              // mm_dq: out, weights, rows, work,
        ldr     x0, [x9, #(DQB_OUT + 8)]        // M | 0x10101010, the masks, the
        ldr     x1, [x9, #(DQB_WEIGHTS + 8)]    // steps
        stp     x0, x1, [x12]
        ldr     x0, [x9, #(DQB_ROWS + 8)]
        ldr     x1, [x9, #(DQB_WORK + 8)]
        stp     x0, x1, [x12, #16]
        ldr     x0, =0x1010101000000000
        orr     x0, x0, x14
        ldr     x1, =0x3F3F3F3F0F0F0F0F
        stp     x0, x1, [x12, #32]
        ldr     x0, [x9, #DV_SB]
        mov     x1, #2560
        orr     x0, x0, x1, lsl #32
        stp     x0, xzr, [x12, #48]
        add     x12, x11, #DQD_FAUT             // the tile kernel: out, tiles, rows,
        ldr     x0, [x9, #(DQB_OUTT + 8)]       // work, M | entries, the masks, the
        ldr     x1, [x9, #(DQB_TILES + 8)]      // steps
        stp     x0, x1, [x12]
        ldr     x0, [x9, #(DQB_ROWST + 8)]
        ldr     x1, [x9, #(DQB_WORKT + 8)]
        stp     x0, x1, [x12, #16]
        ldr     x0, [x9, #DV_ENTT]
        orr     x0, x14, x0, lsl #32
        ldr     x1, =0x101010100F0F0F0F
        stp     x0, x1, [x12, #32]
        ldr     x0, [x10, #DP_Q5K]
        mov     x1, #3584
        mov     x2, #3072
        cmp     x0, #0
        csel    x0, x1, x2, ne
        mov     x1, #64
        stp     x0, x1, [x12, #48]
        dsb     sy
        ret

// --- a rep -----------------------------------------------------------------------

// void dq_pick(void): the rep's experts, at random the first E of perm (a
// partial shuffle) or the next E in memory, and the token of every slot, the
// padding slots their expert's last
dq_pick:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, dv
        ADR_L   x20, dp
        ldr     x21, [x19, #DV_PERM]
        mov     x22, #0
1:      ldr     x9, [x20, #DP_RAND]
        cbz     x9, 2f
        ldr     x0, [x19, #DV_N]
        sub     x0, x0, x22
        bl      dq_rand
        add     x0, x0, x22
        ldr     w9, [x21, x0, lsl #2]
        ldr     w10, [x21, x22, lsl #2]
        str     w10, [x21, x0, lsl #2]
        str     w9, [x21, x22, lsl #2]
        b       3f
2:      ldr     x9, [x19, #DV_REP]
        sub     x9, x9, #1
        ldr     x10, [x20, #DP_EXP]
        madd    x9, x9, x10, x22
        ldr     x10, [x19, #DV_N]
        udiv    x11, x9, x10
        msub    x9, x11, x10, x9
        str     w9, [x21, x22, lsl #2]
3:      add     x22, x22, #1
        ldr     x9, [x20, #DP_EXP]
        cmp     x22, x9
        b.lo    1b
        ldr     x21, [x19, #DV_STOK]
        mov     x22, #0                         // slots
        mov     x23, #0                         // of the expert
4:      ldr     x9, [x20, #DP_SLOTS]
        cmp     x23, x9
        b.hs    5f
        ldr     x0, [x20, #DP_TOK]
        bl      dq_rand
        mov     x24, x0
5:      str     w24, [x21, x22, lsl #2]
        add     x22, x22, #1
        add     x23, x23, #1
        ldr     x9, [x19, #DV_P]
        cmp     x23, x9
        csel    x23, x23, xzr, lo
        ldr     x9, [x19, #DV_NSLOT]
        cmp     x22, x9
        b.lo    4b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void dq_rows(void): mm_dq's rows, by gx_split8 (DT_SPLIT; the slots that the
// last group lacks take the last slot's), and out of the CPU's caches (DT_CLEAN)
dq_rows:
        stp     x29, x30, [sp, #-128]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, dv
        ADR_L   x20, dp
        bl      sys_clock_ns
        mov     x24, x0
        ldr     x21, [x19, #DV_STOK]
        ldr     x22, [x19, #DQB_ROWS]
        ldr     x23, [x19, #DV_NSLOT]           // slots left
1:      add     x1, sp, #64                     // the rows of a group's 8
        ldr     x9, [x19, #DV_TOKR]
        ldr     x10, [x19, #DV_ROW]
        sub     x11, x23, #1
        mov     x12, #0
2:      cmp     x12, x11
        csel    x13, x12, x11, lo
        ldr     w13, [x21, x13, lsl #2]
        madd    x13, x13, x10, x9
        str     x13, [x1, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, #8
        b.lo    2b
        add     x21, x21, #32
        mov     x0, x22
        ldr     x2, [x20, #DP_K]
        ldr     x3, [x20, #DP_Q5K]
        bl      gx_split8
        ldr     x9, [x20, #DP_K]
        add     x9, x9, x9, lsl #2
        add     x22, x22, x9, lsl #1
        subs    x23, x23, #8
        b.gt    1b
        bl      sys_clock_ns
        sub     x9, x0, x24
        mov     x24, x0
        ADR_L   x10, dt
        str     x9, [x10, #DT_SPLIT]
        ldr     x0, [x19, #DQB_ROWS]
        ldr     x1, [x19, #(DQB_ROWS + 16)]
        bl      gpu_cache_clean
        bl      sys_clock_ns
        sub     x9, x0, x24
        ADR_L   x10, dt
        str     x9, [x10, #DT_CLEAN]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret

// void dq_work(void): mm_dq's work list (its header): by expert, 32 rows, then
// slots: a whole group of 8 of the rows' in two warps of 16 rows, half of one (the
// expert's first 4 slots after an odd number of halves, or its last 4) in one of 32
dq_work:
        ADR_L   x9, dv
        ADR_L   x10, dp
        ldr     x0, [x9, #DQB_WORK]
        ldr     x1, [x9, #(DQB_WORK + 16)]
        ldr     x11, [x9, #DV_PERM]
        ldr     x12, [x9, #DV_EB]
        lsr     x12, x12, #6
        ldr     x13, [x9, #DV_P]
        ldr     x14, [x10, #DP_M]
        ldr     x15, [x10, #DP_EXP]
        add     x16, x0, x1                     // the end of the list
        mov     w17, #0                         // the expert's first slot
1:      ldr     w2, [x11], #4
        mul     w2, w2, w12                     // its offset / 64
        mov     w3, #0                          // row
2:      mov     w4, #0                          // slot
3:      add     w5, w17, w4
        sub     w6, w13, w4
        tst     w5, #7
        ccmp    w6, #8, #0, eq                  // (else: lower)
        b.lo    4f
        mov     w6, #2
        add     w7, w3, #16
        stp     w2, w5, [x0], #8
        stp     w6, w3, [x0], #8
        stp     w2, w5, [x0], #8
        stp     w6, w7, [x0], #8
        add     w4, w4, #8
        b       5f
4:      mov     w6, #1
        stp     w2, w5, [x0], #8
        stp     w6, w3, [x0], #8
        add     w4, w4, #4
5:      cmp     w4, w13
        b.lo    3b
        add     w3, w3, #32
        cmp     w3, w14
        b.lo    2b
        add     w17, w17, w13
        subs    x15, x15, #1
        b.ne    1b
6:      cmp     x0, x16                         // the last workgroup's padding
        b.hs    7f
        stp     xzr, xzr, [x0], #16
        b       6b
7:      ldr     x0, [x9, #DQB_WORK]
        b       gpu_cache_clean

// void dq_tiles(void): the experts' tiles by gx_tiles, each cleaned (DT_TILES),
// the rows in groups of 4 with their scale tables (gx_rows_item's: DT_ROWST),
// cleaned (DT_CLEANT), and the tile kernel's work list
dq_tiles:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, dv
        ADR_L   x20, dp
        bl      sys_clock_ns
        mov     x24, x0
        ldr     x22, [x19, #DQB_TILES]
        mov     x21, #0
1:      ldr     x9, [x19, #DV_PERM]
        ldr     w9, [x9, x21, lsl #2]
        ldr     x10, [x19, #DV_EB]
        ldr     x0, [x19, #DQB_WEIGHTS]
        madd    x0, x9, x10, x0
        mov     x1, x22
        ldr     x2, [x20, #DP_M]
        ldr     x3, [x20, #DP_K]
        ldr     x4, [x20, #DP_Q5K]
        bl      gx_tiles
        mov     x0, x22
        ldr     x1, [x19, #DV_TB]
        add     x22, x22, x1
        bl      gpu_cache_clean
        add     x21, x21, #1
        ldr     x9, [x20, #DP_EXP]
        cmp     x21, x9
        b.lo    1b
        bl      sys_clock_ns
        sub     x9, x0, x24
        mov     x24, x0
        ADR_L   x10, dt
        str     x9, [x10, #DT_TILES]
        ldr     x22, [x19, #DQB_ROWST]          // the rows
        mov     x21, #0
2:      ldr     x9, [x19, #DV_STOK]
        ldr     w9, [x9, x21, lsl #2]
        ldr     x2, [x19, #DV_ROW]
        ldr     x1, [x19, #DV_TOKR]
        madd    x1, x9, x2, x1
        and     x9, x21, #3
        madd    x0, x9, x2, x22
        bl      copy64
        add     x21, x21, #1
        tst     x21, #3
        b.ne    2b
        mov     x0, x22
        ldr     x1, [x20, #DP_K]
        bl      dq_table
        ldr     x9, [x20, #DP_K]
        add     x9, x9, x9, lsl #1
        add     x22, x22, x9, lsl #1
        ldr     x9, [x19, #DV_NSLOT]
        cmp     x21, x9
        b.lo    2b
        bl      sys_clock_ns
        sub     x9, x0, x24
        mov     x24, x0
        ADR_L   x10, dt
        str     x9, [x10, #DT_ROWST]
        ldr     x0, [x19, #DQB_ROWST]
        ldr     x1, [x19, #(DQB_ROWST + 16)]
        bl      gpu_cache_clean
        bl      sys_clock_ns
        sub     x9, x0, x24
        ADR_L   x10, dt
        str     x9, [x10, #DT_CLEANT]
        ldr     x0, [x19, #DQB_WORKT]           // (tile's offset, slot, 4, row)
        ldr     x1, [x19, #(DQB_WORKT + 16)]
        add     x16, x0, x1
        mov     w2, #0                          // tile's offset
        mov     w17, #0                         // the expert's first slot
        ldr     x15, [x20, #DP_EXP]
        ldr     x14, [x20, #DP_M]
        ldr     x13, [x19, #DV_P]
        ldr     x12, [x19, #DV_TILE]
        mov     w6, #4
3:      mov     w3, #0
4:      mov     w4, #0
5:      add     w5, w17, w4
        stp     w2, w5, [x0], #8
        stp     w6, w3, [x0], #8
        add     w4, w4, #4
        cmp     w4, w13
        b.lo    5b
        add     w2, w2, w12
        add     w3, w3, #64
        cmp     w3, w14
        b.lo    4b
        add     w17, w17, w13
        subs    x15, x15, #1
        b.ne    3b
6:      cmp     x0, x16
        b.hs    7f
        stp     xzr, xzr, [x0], #16
        b       6b
7:      ldr     x0, [x19, #DQB_WORKT]
        bl      gpu_cache_clean
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void dq_table(void *group x0, uint64 K x1): gx_table of gpux.s: the group's
// scale table after its 4 rows. Leaf.
dq_table:
        add     x9, x1, x1, lsr #2              // a row
        add     x10, x0, x9, lsl #2             // the table
        lsr     x11, x1, #5                     // sub-blocks
        add     x14, x0, x1                     // row 0's xs
        mov     x12, #0                         // s
1:      mov     x13, #0                         // q
2:      madd    x15, x13, x9, x14
        ldr     w16, [x15, x12, lsl #2]         // xs[s]
        add     x15, x15, x1, lsr #3
        ldr     w17, [x15, x12, lsl #2]         // xf[s]
        stp     w16, w17, [x10], #8
        add     x13, x13, #1
        cmp     x13, #4
        b.lo    2b
        add     x12, x12, #1
        cmp     x12, x11
        b.lo    1b
        ret

// uint64 dq_dispatch(uint64 tile x0, uint64 *t x1) -> 1 if the dispatch of
// mm_dq (tile = 0) or of the tile kernel completed, each of its burst=B runs;
// t[0], t[1] = the last one's time (ns) and cycles
dq_dispatch:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x23, x1
        ADR_L   x9, dp
        ldr     x24, [x9, #DP_BURST]
1:      ADR_L   x9, dp                          // the pause: a poll of nothing
        ldr     x9, [x9, #DP_PAUSE]
        cbz     x9, 11f
        ldr     x10, =1000000
        udiv    x11, x9, x10
        msub    x9, x11, x10, x9
        mov     x10, #1000
        mul     x9, x9, x10
        stp     x11, x9, [sp, #64]
        mov     x0, #0
        mov     x1, #0
        add     x2, sp, #64
        mov     x3, #0
        mov     x4, #0
        SYSCALL SYS_ppoll
11:     ADR_L   x9, gpu_st                      // the timestamps: all ones until
        ldr     x20, [x9, #GS_EVT_CPU]          // written
        add     x20, x20, #TS_AREA
        mov     x10, #-1
        stp     x10, x10, [x20]
        stp     x10, x10, [x20, #16]
        dsb     sy
        ldr     x10, [x9, #GS_EVT_CACHED]
        cbz     x10, 2f
        mov     x0, x20
        mov     x1, #32
        bl      gpu_cache_clean
2:      ADR_L   x9, dv
        ADR_L   x10, dp
        ldr     x11, [x9, #DV_DESCG]
        add     x1, x11, #DQD_FAU               // FAU_0: the table | 8 << 56
        add     x2, x11, #DQD_SPD
        ldr     x5, [x9, #DV_ENT]
        cbz     x19, 3f
        add     x1, x11, #DQD_FAUT
        add     x2, x11, #DQD_SPDT
        ldr     x5, [x9, #DV_ENTT]
3:      mov     x0, #8
        orr     x1, x1, x0, lsl #56
        mov     x0, #0
        add     x3, x11, #DQD_TSD
        mov     x4, #63                         // 64 x 1 x 1, no merging
        lsr     x5, x5, #2
        ldr     x6, [x10, #DP_TASK]
        bl      disp_emit
        bl      gpu_cs_tail
        mov     x21, x0
        bl      gpu_submit
        tbnz    x0, #63, 8f
        mov     x0, x21
        ldr     x1, =WAIT_NS
        bl      gpu_wait
        tbnz    x0, #63, 8f
        subs    x24, x24, #1
        b.ne    1b
        ADR_L   x9, gpu_st
        ldr     x10, [x9, #GS_EVT_CACHED]
        cbz     x10, 4f
        mov     x0, x20
        mov     x1, #32
        bl      gpu_cache_inval
4:      ldp     x9, x10, [x20]
        ldp     x11, x12, [x20, #16]
        cmn     x9, #1
        ccmn    x11, #1, #4, ne
        b.eq    7f
        sub     x9, x11, x9
        sub     x10, x12, x10
        ldr     x11, =1000000000
        mul     x9, x9, x11
        mrs     x11, cntfrq_el0
        udiv    x9, x9, x11
        stp     x9, x10, [x23]
        mov     x0, #1
        b       9f
7:      mov     x0, #2
        ADR_L   x1, s_h_ts_none
        bl      write_cstr
8:      mov     x0, #0
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// uint64 dq_diff(const uint32 *a x0, const uint32 *b x1, uint64 words x2) ->
// the words that differ; the first one's index in dq_first. Leaf.
dq_diff:
        mov     x3, #0
        mov     x4, #0
1:      cmp     x3, x2
        b.hs    3f
        ldr     w5, [x0, x3, lsl #2]
        ldr     w6, [x1, x3, lsl #2]
        cmp     w5, w6
        b.eq    2f
        cbnz    x4, 11f
        ADR_L   x7, dq_first
        str     x3, [x7]
11:     add     x4, x4, #1
2:      add     x3, x3, #1
        b       1b
3:      mov     x0, x4
        ret

// uint64 dq_cpu(void) -> the words of mm_dq's outputs that differ from the CPU
// kernel's (0 in a dry run), over C experts spread over the dispatch: their
// pairs' rows in the kernel's token slots, the S pairs at once, one thread
// (DT_CPU); the outputs stay at DV_REF
dq_cpu:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        ADR_L   x19, dv
        ADR_L   x20, dp
        ADR_L   x9, dt
        str     xzr, [x9, #DT_CPU]
        mov     x27, #0                         // words that differ
        mov     x21, #0                         // c
1:      ldr     x9, [x20, #DP_CHECK]
        cmp     x21, x9
        b.hs    9f
        ldr     x10, [x20, #DP_EXP]             // expert c E / C of the dispatch
        mul     x10, x10, x21
        udiv    x22, x10, x9
        mov     x23, #0                         // its rows
2:      ldr     x9, [x19, #DV_P]
        madd    x9, x22, x9, x23
        ldr     x10, [x19, #DV_STOK]
        ldr     w9, [x10, x9, lsl #2]
        ldr     x10, [x19, #DV_ROW]
        ldr     x24, [x19, #DV_TOKR]
        madd    x24, x9, x10, x24               // the token's row
        ldr     x25, [x20, #DP_K]
        ADR_L   x0, q8b_xq
        mov     x9, #XQ_STRIDE
        madd    x0, x23, x9, x0
        mov     x1, x24
        mov     x2, x25
        bl      copy64
        ADR_L   x26, q8b_xs
        mov     x9, #XS_STRIDE
        madd    x26, x23, x9, x26
        mov     x0, x26
        add     x1, x24, x25
        lsr     x2, x25, #3
        bl      dq_copy8
        ldr     x9, =Q8B_XF_OFF
        add     x0, x26, x9
        add     x1, x24, x25
        add     x1, x1, x25, lsr #3
        lsr     x2, x25, #3
        bl      dq_copy8
        add     x23, x23, #1
        ldr     x9, [x20, #DP_SLOTS]
        cmp     x23, x9
        b.lo    2b
        ADR_L   x9, g_mm_b
        str     x23, [x9]
        ldr     x24, [x20, #DP_M]
        lsl     x10, x24, #2
        ADR_L   x9, g_mm_m4
        str     x10, [x9]
        mul     x25, x23, x10                   // bytes of its outputs
        ldr     x26, [x19, #DV_REF]
        madd    x26, x21, x25, x26
        bl      sys_clock_ns
        mov     x23, x0
        ldr     x9, [x19, #DV_PERM]
        ldr     w9, [x9, x22, lsl #2]
        ldr     x10, [x19, #DV_EB]
        ldr     x0, [x19, #DQB_WEIGHTS]
        madd    x0, x9, x10, x0
        mov     x1, x26
        ldr     x2, [x20, #DP_K]
        mov     x3, #0
        mov     x4, x24
        ldr     x9, [x20, #DP_Q5K]
        cbnz    x9, 3f
        bl      matmul_q4k_4x4b_u
        b       4f
3:      bl      matmul_q5k_4x4b_u
4:      bl      sys_clock_ns
        sub     x9, x0, x23
        ADR_L   x10, dt
        ldr     x11, [x10, #DT_CPU]
        add     x11, x11, x9
        str     x11, [x10, #DT_CPU]
        ldr     x9, [x20, #DP_DRY]
        cbnz    x9, 5f
        ldr     x9, [x19, #DV_P]
        mul     x9, x9, x22
        mul     x9, x9, x24
        ldr     x0, [x19, #DQB_OUT]
        add     x0, x0, x9, lsl #2
        mov     x1, x26
        lsr     x2, x25, #2
        bl      dq_diff
        add     x27, x27, x0
5:      add     x21, x21, #1
        b       1b
9:      mov     x0, x27
        ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void dq_copy8(void *dst x0, const void *src x1, uint64 bytes x2): bytes a
// multiple of 8. Leaf.
dq_copy8:
1:      ldr     x9, [x1], #8
        str     x9, [x0], #8
        subs    x2, x2, #8
        b.hi    1b
        ret

// uint64 dq_rep(void) -> 1 if the rep ran and every output is right: prints its
// times (dq_put), then what differs
dq_rep:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, dv
        ADR_L   x20, dp
        bl      dq_pick
        bl      dq_rows
        bl      dq_work
        ldr     x9, [x20, #DP_DRY]
        cbnz    x9, 1f
        mov     x0, #0
        ADR_L   x1, (dt + DT_DQ)
        bl      dq_dispatch
        cbz     x0, 8f
        ldr     x0, [x19, #DQB_OUT]
        ldr     x1, [x19, #(DQB_OUT + 16)]
        bl      gpu_cache_inval
1:      mov     x21, #0                         // words that differ
        ldr     x9, [x20, #DP_TILES]
        cbz     x9, 2f
        bl      dq_tiles
        ldr     x9, [x20, #DP_DRY]
        cbnz    x9, 2f
        mov     x0, #1
        ADR_L   x1, (dt + DT_TK)
        bl      dq_dispatch
        cbz     x0, 8f
        ldr     x0, [x19, #DQB_OUTT]
        ldr     x1, [x19, #(DQB_OUTT + 16)]
        bl      gpu_cache_inval
        ldr     x0, [x19, #DQB_OUT]
        ldr     x1, [x19, #DQB_OUTT]
        ldr     x2, [x19, #(DQB_OUT + 16)]
        lsr     x2, x2, #2
        bl      dq_diff
        mov     x21, x0
2:      bl      dq_cpu
        mov     x22, x0
        ADR_L   x9, dt                          // the sums, but the first rep's
        ADR_L   x10, ds
        ldr     x11, [x19, #DV_REP]
        cmp     x11, #1
        b.eq    4f
        mov     x11, #0
3:      ldr     x12, [x9, x11, lsl #3]
        ldr     x13, [x10, x11, lsl #3]
        add     x13, x13, x12
        str     x13, [x10, x11, lsl #3]
        add     x11, x11, #1
        cmp     x11, #DT_N
        b.lo    3b
4:      ldr     x9, [x20, #DP_SHOW]
        cbz     x9, 5f
        ADR_L   x0, dt
        mov     x1, #1
        ldr     x2, [x19, #DV_REP]
        bl      dq_put
5:      mov     x0, #1
        ldr     x9, [x20, #DP_DRY]
        cbnz    x9, 9f
        orr     x9, x21, x22
        cbz     x9, 9f
        DQ_TEXT s_dq_d1                         // N words of the tile kernel's,
        mov     x0, x21                         // N of the CPU's differ
        bl      dq_pu
        DQ_TEXT s_dq_d2
        mov     x0, x22
        bl      dq_pu
        DQ_TEXT s_dq_d3
        ADR_L   x9, dq_first
        ldr     x0, [x9]
        bl      dq_pu
        DQ_TEXT s_nl
8:      mov     x0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// --- what it prints ----------------------------------------------------------------

dq_ps:                                          // void (const char *s x0)
        mov     x1, x0
        mov     x0, #1
        b       write_cstr
dq_pu:                                          // void (uint64 v x0)
        mov     x1, x0
        mov     x0, #1
        b       write_u64
// void dq_pr(uint64 a x0, uint64 b x1): a / b with two decimals (0 for b = 0)
dq_pr:
        ucvtf   d0, x0
        ucvtf   d1, x1
        fdiv    d0, d0, d1
        cmp     x1, #0
        fmov    d1, xzr
        fcsel   d0, d0, d1, ne
        mov     x0, #1
        b       write_f64_2dp

// void dq_kernel(const uint64 *t x0, uint64 n x1): "T us, G GOPS at F MHz (G at
// 1 GHz)" of n dispatches of t[0] ns and t[1] cycles in all
dq_kernel:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ldp     x19, x20, [x0]
        mov     x21, x1
        ADR_L   x9, dp                          // 2 E S M K, n times
        ldr     x22, [x9, #DP_EXP]
        ldr     x10, [x9, #DP_SLOTS]
        mul     x22, x22, x10
        ldr     x10, [x9, #DP_M]
        mul     x22, x22, x10
        ldr     x10, [x9, #DP_K]
        mul     x22, x22, x10
        lsl     x22, x22, #1
        mul     x22, x22, x21
        mov     x9, #1000
        mov     x0, x19
        mul     x1, x21, x9
        bl      dq_pr
        DQ_TEXT s_dq_us
        mov     x0, x22
        mov     x1, x19
        bl      dq_pr
        DQ_TEXT s_dq_gops
        mov     x9, #1000                       // cycles / us
        mul     x0, x20, x9
        mov     x1, x19
        bl      dq_pr
        DQ_TEXT s_dq_mhz
        mov     x0, x22                         // operations a cycle: GOPS at 1 GHz
        mov     x1, x20
        bl      dq_pr
        DQ_TEXT s_dq_ghz
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void dq_put(const uint64 *t x0, uint64 n x1, uint64 rep x2): the times t
// (DT_*) of n reps in all, as means; rep 0: the line of the means
dq_put:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADR_L   x22, dp
        ADR_L   x23, dv
        ldr     x24, [x23, #DV_NSLOT]           // slots written in all
        mul     x24, x24, x20
        bl      dq_label
        DQ_TEXT s_dq_split
        ldr     x0, [x19, #DT_SPLIT]
        mov     x1, x24
        bl      dq_pr
        DQ_TEXT s_dq_plus
        ldr     x0, [x19, #DT_CLEAN]
        mov     x1, x24
        bl      dq_pr
        DQ_TEXT s_dq_slot
        ldr     x9, [x22, #DP_DRY]
        cbnz    x9, 1f
        DQ_TEXT s_dq_dq
        add     x0, x19, #DT_DQ
        mov     x1, x20
        bl      dq_kernel
1:      DQ_TEXT s_nl
        ldr     x9, [x22, #DP_TILES]
        cbz     x9, 3f
        bl      dq_label
        DQ_TEXT s_dq_mk
        ldr     x0, [x19, #DT_TILES]            // ms a dispatch, GB/s of packed
        ldr     x1, =1000000                    // weights
        mul     x1, x1, x20
        bl      dq_pr
        DQ_TEXT s_dq_mk2
        ldr     x0, [x22, #DP_EXP]
        ldr     x9, [x23, #DV_EB]
        mul     x0, x0, x9
        mul     x0, x0, x20
        ldr     x1, [x19, #DT_TILES]
        bl      dq_pr
        DQ_TEXT s_dq_mk3
        ldr     x0, [x19, #DT_ROWST]
        mov     x1, x24
        bl      dq_pr
        DQ_TEXT s_dq_plus
        ldr     x0, [x19, #DT_CLEANT]
        mov     x1, x24
        bl      dq_pr
        DQ_TEXT s_dq_slot
        ldr     x9, [x22, #DP_DRY]
        cbnz    x9, 2f
        DQ_TEXT s_dq_tk
        add     x0, x19, #DT_TK
        mov     x1, x20
        bl      dq_kernel
2:      DQ_TEXT s_nl
3:      ldr     x9, [x22, #DP_CHECK]
        cbz     x9, 4f
        bl      dq_label
        DQ_TEXT s_dq_cpu
        ldr     x0, [x22, #DP_CHECK]            // 2 C S M K
        ldr     x9, [x22, #DP_SLOTS]
        mul     x0, x0, x9
        ldr     x9, [x22, #DP_M]
        mul     x0, x0, x9
        ldr     x9, [x22, #DP_K]
        mul     x0, x0, x9
        lsl     x0, x0, #1
        mul     x0, x0, x20
        ldr     x1, [x19, #DT_CPU]
        bl      dq_pr
        DQ_TEXT s_dq_cpu2
4:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
dq_label:                                       // "dq: rep R: " or "dq: mean: "
        stp     x29, x30, [sp, #-16]!
        bl      put_pre
        cbz     x21, 1f
        DQ_TEXT s_dq_rep
        mov     x0, x21
        bl      dq_pu
        DQ_TEXT s_colon_sp
        b       2f
1:      DQ_TEXT s_dq_mean
2:      ldp     x29, x30, [sp], #16
        ret

// void dq_means(void): the means of the reps from the second on, and what the
// outputs were compared with
dq_means:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, dp
        ldr     x1, [x9, #DP_REPS]
        subs    x1, x1, #1
        b.eq    1f
        ADR_L   x0, ds
        mov     x2, #0
        bl      dq_put
        bl      dq_busy
1:      ADR_L   x9, dp
        ldr     x10, [x9, #DP_DRY]
        cbnz    x10, 3f
        ldr     x10, [x9, #DP_TILES]
        cbz     x10, 2f
        DQ_TEXT s_dq_right
2:      ADR_L   x9, dp
        ldr     x10, [x9, #DP_CHECK]
        cbz     x10, 3f
        DQ_TEXT s_dq_right2
3:      ldp     x29, x30, [sp], #16
        ret

// void dq_busy(void): how long the reps from the second on took, and the GPU's
// part of it, each dispatch's last time for all of its burst
dq_busy:
        ADR_L   x9, dp
        ldr     x10, [x9, #DP_DRY]
        cbnz    x10, 1f
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        bl      sys_clock_ns
        ADR_L   x9, dv
        ldr     x9, [x9, #DV_T0]
        sub     x19, x0, x9
        DQ_TEXT s_dq_b1
        mov     x0, x19
        bl      put_ms
        DQ_TEXT s_dq_b2
        ADR_L   x9, ds
        ldr     x0, [x9, #DT_DQ]
        ldr     x10, [x9, #DT_TK]
        add     x0, x0, x10
        ADR_L   x9, dp
        ldr     x10, [x9, #DP_BURST]
        mul     x0, x0, x10
        mov     x10, #100
        mul     x0, x0, x10
        mov     x1, x19
        bl      dq_pr
        DQ_TEXT s_dq_b3
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
1:      ret

// uint64 dq_save_all(void) -> 1 when save=PREFIX's files are written (or there
// is none)
dq_save_all:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, dv
        ADR_L   x20, dp
        ldr     x9, [x20, #DP_SAVE]
        cbz     x9, 7f
        mov     x21, #0
1:      ADR_L   x9, dq_exts                     // the buffers
        ldr     x0, [x9, x21, lsl #3]
        add     x9, x19, #DV_BUF
        add     x9, x9, x21, lsl #5
        ldr     x1, [x9]
        ldr     x2, [x9, #16]
        cbz     x1, 2f                          // (not made)
        bl      dq_save
        cbz     x0, 8f
2:      add     x21, x21, #1
        cmp     x21, #8
        b.lo    1b
        ldr     x21, [x20, #DP_CHECK]           // and the CPU's own
        cbz     x21, 3f
        ldr     x9, [x20, #DP_SLOTS]
        mul     x21, x21, x9
        ldr     x9, [x20, #DP_M]
        mul     x21, x21, x9
        ADR_L   x0, s_x_ref
        ldr     x1, [x19, #DV_REF]
        lsl     x2, x21, #2
        bl      dq_save
        cbz     x0, 8f
3:      ADR_L   x0, s_x_perm
        ldr     x1, [x19, #DV_PERM]
        ldr     x2, [x20, #DP_EXP]
        lsl     x2, x2, #2
        bl      dq_save
        cbz     x0, 8f
        ADR_L   x0, s_x_stok
        ldr     x1, [x19, #DV_STOK]
        ldr     x2, [x19, #DV_NSLOT]
        lsl     x2, x2, #2
        bl      dq_save
        cbz     x0, 8f
        ADR_L   x0, s_x_tok
        ldr     x1, [x19, #DV_TOKR]
        ldr     x2, [x19, #DV_ROW]
        ldr     x9, [x20, #DP_TOK]
        mul     x2, x2, x9
        bl      dq_save
        cbz     x0, 8f
7:      mov     x0, #1
8:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 dq_save(const char *ext x0, const void *p x1, uint64 bytes x2) -> 1 if
// PREFIX.ext holds them
dq_save:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x1
        mov     x20, x2
        ADR_L   x9, dp
        ldr     x9, [x9, #DP_SAVE]
        ADR_L   x10, dq_path
        mov     x11, #0
1:      ldrb    w12, [x9], #1                   // at most 480 characters of it
        cbz     w12, 2f
        cmp     x11, #480
        b.hs    2f
        strb    w12, [x10, x11]
        add     x11, x11, #1
        b       1b
2:      ldrb    w12, [x0], #1
        strb    w12, [x10, x11]
        add     x11, x11, #1
        cbnz    w12, 2b
        mov     x0, x10
        bl      sys_open_wr
        tbnz    x0, #63, 8f
        mov     x21, x0
        mov     x1, x19
        mov     x2, x20
        bl      sys_write_all
        mov     x0, x21
        bl      sys_close
        mov     x0, #1
        b       9f
8:      mov     x1, x0
        ADR_L   x0, dq_path
        bl      gpu_err
        mov     x0, #0
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

        .ltorg

        .section .rodata
        .balign 8
// the keys: name, offset in dp, min, max
dq_keys:
        .quad s_dk_q5k, DP_Q5K, 0, 1, 0
        .quad s_dk_k, DP_K, 256, 8192, 0
        .quad s_dk_m, DP_M, 64, 8192, 0
        .quad s_dk_mb, DP_MB, 1, IMPORT_MB_MAX, 0
        .quad s_dk_experts, DP_EXP, 1, 256, 0
        .quad s_dk_slots, DP_SLOTS, 1, MAX_BATCH, 0
        .quad s_dk_reps, DP_REPS, 1, 1000, 0
        .quad s_dk_burst, DP_BURST, 1, 1000, 0
        .quad s_dk_pause, DP_PAUSE, 0, 1000000, 0
        .quad s_dk_tokens, DP_TOK, 1, 4096, 0
        .quad s_dk_check, DP_CHECK, 0, 256, 0
        .quad s_dk_tiles, DP_TILES, 0, 1, 0
        .quad s_key_task, DP_TASK, 1, TASK_INCR_MAX, 0
        .quad s_dk_seed, DP_SEED, 1, -1, 0
        .quad s_dk_gpu, DP_GPU, 0, 1, 0
        .quad s_key_thp, DP_THP, 0, 1, 0
        .quad s_dk_rand, DP_RAND, 0, 1, 0
        .quad s_dk_dry, DP_DRY, 0, 1, 0
        .quad s_key_show, DP_SHOW, 0, 1, 0
        .quad 0, 0, 0, 0, 0
dq_exts:        .quad s_x_weights, s_x_rows, s_x_work, s_x_out
                .quad s_x_tiles, s_x_rowst, s_x_workt, s_x_outt
s_dk_q5k:       .asciz "q5k"
s_dk_k:         .asciz "k"
s_dk_m:         .asciz "m"
s_dk_mb:        .asciz "mb"
s_dk_experts:   .asciz "experts"
s_dk_slots:     .asciz "slots"
s_dk_reps:      .asciz "reps"
s_dk_burst:     .asciz "burst"
s_dk_pause:     .asciz "pause"
s_dk_tokens:    .asciz "tokens"
s_dk_check:     .asciz "check"
s_dk_tiles:     .asciz "tiles"
s_dk_seed:      .asciz "seed"
s_dk_gpu:       .asciz "gpu"
s_dk_rand:      .asciz "rand"
s_dk_dry:       .asciz "dry"
s_x_weights:    .asciz ".weights"
s_x_rows:       .asciz ".rows"
s_x_work:       .asciz ".work"
s_x_out:        .asciz ".out"
s_x_tiles:      .asciz ".tiles"
s_x_rowst:      .asciz ".rowst"
s_x_workt:      .asciz ".workt"
s_x_outt:       .asciz ".outt"
s_x_ref:        .asciz ".ref"
s_x_perm:       .asciz ".perm"
s_x_stok:       .asciz ".stok"
s_x_tok:        .asciz ".tok"
s_dq_bad:       .asciz "gputest: dq: k a multiple of 256 and m of 64; the memory must hold the experts of a dispatch, check at most those, and their warps be at most 65536\n"
s_dq_nomem:     .asciz "gputest: dq: no memory for a buffer\n"
s_dq_w1:        .asciz " experts of "
s_dq_w2:        .asciz " packed bytes, filled in "
s_dq_w3:        .asciz " ms\n"
s_dq_kbase:     .asciz "dq: weights in a kbase buffer\n"
s_dq_i1:        .asciz "dq: weights imported: import and mmap "
s_dq_i2:        .asciz " ms, map (pin) "
s_dq_rep:       .asciz "rep "
s_dq_mean:      .asciz "mean: "
s_dq_split:     .asciz "rows split "
s_dq_plus:      .asciz " + clean "
s_dq_slot:      .asciz " ns a slot"
s_dq_dq:        .asciz "; mm_dq "
s_dq_us:        .asciz " us, "
s_dq_gops:      .asciz " GOPS at "
s_dq_mhz:       .asciz " MHz ("
s_dq_ghz:       .asciz " at 1 GHz)"
s_dq_mk:        .asciz "tiles made in "
s_dq_mk2:       .asciz " ms ("
s_dq_mk3:       .asciz " GB/s), rows "
s_dq_tk:        .asciz "; tile kernel "
s_dq_cpu:       .asciz "CPU kernel, 1 thread: "
s_dq_cpu2:      .asciz " GOPS\n"
s_dq_d1:        .asciz "dq: words of mm_dq that differ: from the tile kernel's "
s_dq_d2:        .asciz ", from the CPU's "
s_dq_d3:        .asciz "; the first is word "
s_dq_b1:        .asciz "dq: these reps took "
s_dq_b2:        .asciz " ms, the GPU at work "
s_dq_b3:        .asciz " % of them\n"
s_dq_right:     .asciz "dq: in every rep mm_dq's outputs have the tile kernel's bits\n"
s_dq_right2:    .asciz "dq: in every rep they have the CPU kernel's bits for the experts checked\n"

        .data
        .balign 8
dp:             .quad 0, 2048, 1024, 512        // q5k, k, m, mb
                .quad 64, 8, 8, 2, 64, 2        // experts, slots, reps, burst, tokens, check
                .quad 1, 4, 1, 0, 0, 1, 0, 1, 0 // tiles, task, seed, gpu, thp, rand, dry, show, save
                .quad 0                         // pause

        .bss
        .balign 64
dv:             .skip DV_SIZE
dt:             .skip 8 * DT_N                  // a rep's times
ds:             .skip 8 * DT_N                  // their sums
dq_first:       .skip 8
dq_path:        .skip 512
        .balign 64
dq_x:           .skip 4 * 8192                  // a token's f32 x

        .text
