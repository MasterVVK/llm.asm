// ============================================================================
// gxdirect.s — the Mali-G610 as one more worker for a prompt's experts
// (--gpu-direct, AArch64, GNU as)
//
// moe_layer_batch runs a layer's experts in groups of up to 32 of an expert's
// (token, choice) pairs, a group on one thread (moe.s: mo_order, moe_own_item),
// beside those on the NPU (npux.s). Here a thread of its own gives some of the
// groups to the GPU: gate/up, SwiGLU with its quantization and down by the
// kernels of shaders/mm_dq.vasm and swq8.vasm. They read the experts' rows
// where they lie in the CPU's packed copy of the model, imported into the GPU's
// address space, so nothing is converted, and give the bits of the CPU's
// kernels: who runs a group changes no value.
//
// Whose groups. The GPU's time goes by groups, each with an expert's weights to
// read, and by blocks of 8 slots (a group of 9 pairs takes as long as one of
// 16), a thread's by an expert's rows and by pairs. So gd_plan sorts the sizes
// by the thread's time for each us of the GPU's (gd_rank_init) and gives the
// GPU the best ones, as many as it can finish while the threads run
// the others: they follow the threads' groups in one list, and gd_ends says
// which of them are left. The GPU's thread takes them from the front, a batch
// at a time, then the threads' largest; the threads take their own (mo_ends),
// then the GPU's from the end. Up to GD_SETS batches are under way at once, one
// runs, the others are queued behind it. No batch is taken that would end after
// the threads are done with what is left (gd_claim).
//
// Which experts the NPU has does not hang on the GPU: it computes what the
// threads would have, bit for bit, and the prompt's results are those of a run
// without it. --gpu-ahead gives that up for time. A prompt of several passes on
// the NPU knows most of a layer's pairs before its last pass (early.s): while
// the passes run the thread gives the GPU groups of these (gd_eclaim), and of the
// layers with a kernel (gd_own) the NPU gets no expert (npux.s: nx_worth), so
// all of them run in int8, whoever takes them. In a layer of types without a
// kernel the NPU has its experts as before, and so it has where the GPU makes the
// layer's attention instead (gd_layer).
//
// Whoever reads the memory makes the others wait for it, and a group's weights
// are most of what the GPU reads. So groups of one expert that follow each other
// in a batch are taken together (gd_list): the weights are read once.
//
// The thread copies no rows. For each slot of a batch it writes which token's
// row it wants, and a kernel of shaders/xq8.vasm gathers these from buf_mq8,
// which is in the GPU's memory then. The outputs stay where down writes them, in
// an area of gd_rows rows for a layer: gd_src says for each row of buf_my if its
// values are there, and moe_acc_item (moe.s) adds them up from there.
// All this memory is cached by the CPU, and the GPU does not see the caches: who
// writes rows for the GPU cleans them (DC CVAC: moe_q8_item, gd_fill, gd_list),
// who reads the GPU's rows drops the lines it may have of them first (DC CIVAC:
// moe_acc_item). The CPU never writes into the area.
//
// The rows are imported in the background after the start, GD_PIECE experts at
// a time, by the same thread (every call of gpu.s is its own): a layer whose
// rows are not all there yet runs without the GPU, as one whose types have no
// kernel does (gate/up in IQ4_XS).
//
// A job that fails: its groups run on the threads (gd_finish), and the GPU
// takes no more.
// ============================================================================
        .include "constants.s"
        .include "gpu_defs.s"

        .ifndef GD_SLOTS
        .equ GD_SLOTS,  128             // slots of a batch at most
        .endif
        .equ GD_BLOCKS, (GD_SLOTS / 8)  // blocks of 8, gx_split8's groups
        .equ GD_B,      32              // pairs of a group at most (MO_B)
        .if     (GD_SLOTS & 7) != 0 || GD_SLOTS < GD_B
        .error  "GD_SLOTS: whole blocks of 8, a whole group"
        .endif
        .ifndef GD_SETS
        .equ GD_SETS,   3               // batches under way at most
        .endif
        .equ GD_PIECE,  64              // experts of an import
        // The costs, in us. A group on an A76: GD_W0 + GD_W1 a pair. A batch on
        // the GPU: GD_FIX and gd_tb a block of 8 slots, as the last ones took
        // (GD_TB0 before the first). GD_PREP from its claim to its submission,
        // GD_OUT from its end until that is seen. GD_REST: what the groups that
        // run already still take of the threads
        .equ GD_W0,     450
        .equ GD_W1,     62
        .equ GD_TB0,    300
        .equ GD_FIX,    60
        .equ GD_PREP,   50
        .equ GD_OUT,    50
        .ifndef GD_REST
        .equ GD_REST,   3000
        .endif
        .equ GD_RG,     3               // what a group and a block of 8 slots
        .equ GD_RB,     2               // take of the GPU, one to the other
        .equ GD_PACE0,  (4 << 10)       // the threads' us of an A76 a us, << 10
        .ifndef GD_MIN
        .equ GD_MIN,    1               // a group's pairs for the GPU at least
        .endif
        .ifndef GD_SHARE
        .equ GD_SHARE,  18              // 16: a list that both finish together
        .endif
        .equ GD_STACK,  WORKER_STACK_SIZE // (it runs moe_group too: gd_run)
        .equ GD_WAIT_NS, 2000000000     // for a batch
        .equ GD_SPIN,   2000            // us in gd_finish before it sleeps
        .ifndef GD_AFROM
        .equ GD_AFROM,  800             // gd_layer: twice the tokens' mean position
        .endif                          // from which on the attention is the GPU's
        .equ GD_KMAX,   16384           // bytes of a kernel at most
        .equ GD_META,   4096            // gx_meta's size (gpux.s)
        .equ GD_TASK,   4               // task increment, workgroups
        .equ GD_FLUSH,  ((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40))

        .equ GDK_GU,    0               // the kernels: gate/up; SwiGLU for down
        .equ GDK_SW4,   1               // in Q4_K, in Q5_K; down in Q4_K, in
        .equ GDK_SW5,   2               // Q5_K
        .equ GDK_DN4,   3
        .equ GDK_DN5,   4
        .equ GDK_XQ,    5               // the rows of x for gate/up
        .equ GDK_N,     6

        .equ GDD_TSD,   0               // the descriptors' page (uncached):
        .equ GDD_SPD,   0x40            // TSD, each kernel's SPD, a batch's FAU
        .equ GDD_FAU,   0x200           // tables: gate/up's, SwiGLU's, down's,
        .equ GDD_FAUN,  0x80            // the rows'
        .equ GDD_SET,   (4 * GDD_FAUN)
        .equ GDT_BASE,  0x800           // in the sync object's page: a batch's
        .equ GDT_SET,   64              // start and end, time and cycles each
        .if     GDD_SPD + 64 * GDK_N > GDD_FAU || GDD_FAU + GD_SETS * GDD_SET > 4096 || GDT_BASE + GD_SETS * GDT_SET > 4096
        .error  "GD_SETS, GDK_N: the descriptors' page, the times'"
        .endif

        .equ GDB_XG,    0               // a batch's buffers (gd_set): rows for
        .equ GDB_YG,    8               // gate/up, its outputs
        .equ GDB_XD,    16              // for down
        .equ GDB_ST,    24              // u32 a slot: its token's row of x
        .equ GDB_LG,    32              // the work lists of both
        .equ GDB_LD,    40
        .equ GDB_N,     6
        .equ GDS_NG,    48              // its groups (0: none under way), their
        .equ GDS_BL,    56              // blocks and pairs
        .equ GDS_P,     64
        .equ GDS_SEQ,   72
        .equ GDS_JOB,   80              // its job, the pairs that its groups
        .equ GDS_LIST,  88              // count from: the job's, or GDS_PC
        .equ GDS_Y,     96              // the row of outputs of its first slot
        .equ GDS_G,     104             // the groups, as in MO_GRP
        // a slot's pair: u32 t << 4 | j, -1: none
        .equ GDS_T,     (GDS_G + 8 * GD_BLOCKS)
        .equ GDS_PC,    (GDS_T + 4 * GD_SLOTS) // copies of the pairs (gd_eclaim)
        .equ GDS_SZ,    (GDS_PC + 4 * GD_SLOTS)

        .equ GDJ_L,     0               // the job: layer, tokens, pairs' list,
        .equ GDJ_N,     8               // buf_mq8, buf_my, down's type (0 Q4_K,
        .equ GDJ_LIST,  16              // 1 Q5_K)
        .equ GDJ_Q8,    24
        .equ GDJ_MY,    32
        .equ GDJ_Q5,    40
        .equ GDJ_SZ,    48

        .equ GDL_GU,    0               // a layer: its rows in the packed copy
        .equ GDL_DN,    8               // (0: not imported), down's type
        .equ GDL_Q5,    16
        .equ GDL_SZ,    32

        .equ GDC_L,     0               // the prompt's counts: layers, batches,
        .equ GDC_B,     8               // groups, pairs, those of its layers,
        .equ GDC_G,     16              // blocks, the GPU's time and cycles,
        .equ GDC_P,     24              // the main thread's wait
        .equ GDC_ALL,   32
        .equ GDC_BL,    40
        .equ GDC_BUSY,  48
        .equ GDC_CYC,   56
        .equ GDC_WAIT,  64
        .equ GDC_E,     72              // pairs before their layer's last pass
        .equ GDC_N,     10

        .equ MO_LIST,   0               // mo_st (moe.s)
        .equ MO_GRP,    8
        .equ MO_GUW,    16
        .equ MO_DNW,    32
        .equ MO_SIDE,   16
        .equ MO_SIDE_B, 128

        .text
        .global gd_init, gd_plan, gd_post, gd_finish, gd_groups, gd_report
        .global gd_count0
        .global gd_close, gd_ends
        .global gd_fresh, gd_up, gd_mq8, gd_src, gd_my0, gd_y
        .global gd_elay, gd_kick, gd_own, gd_layer, gd_hang, gd_sides, gd_aopt, gd_aheadp, gd_few
        .global gd_stop, gd_idle, gd_meta_num, gx_load_meta, gx_load_code, gx_begin
        .global gx_end, gx_emit, gd_put_ms, gd_tpu

// GD_ADD f, x: x added to field f of the prompt's counts; clobbers x9, x10
        .macro  GD_ADD f, x
        ADR_L   x9, gd_cnt
        ldr     x10, [x9, #\f]
        add     x10, x10, \x
        str     x10, [x9, #\f]
        .endm

// GD_HAS l, no: the rows of layer l that the threads read (after mo_open) are
// those that were imported: x12 = down's type, else to `no`; clobbers x9-x11,
// x15
        .macro  GD_HAS l, no
        ADR_L   x15, mo_st
        ADR_L   x9, gd_lay
        add     x9, x9, \l, lsl #5
        ldar    x10, [x9]
        cbz     x10, \no
        ldr     x11, [x15, #MO_GUW]
        cmp     x10, x11
        b.ne    \no
        ldp     x10, x12, [x9, #GDL_DN]
        ldr     x11, [x15, #MO_DNW]
        cmp     x10, x11
        b.ne    \no
        .endm

// GD_SAY s: the string s to stderr
        .macro  GD_SAY s
        mov     x0, #2
        ADR_L   x1, \s
        bl      write_cstr
        .endm

// --- the start --------------------------------------------------------------

// void gd_init(uint64 gpu x0): --gpu-direct, after tp_init: the context, the
// GPU memory, the kernels and the thread, then gd_on = 1; on any failure, or
// when the GPU is --gpu's (gpu != 0), a message and the other workers alone
gd_init:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        cbnz    x0, 5f
        ADR_L   x19, g_ctx
        ldr     x9, [x19, #CTX_IS_MOE]
        cbz     x9, 7f
        ADR_L   x9, g_mm_delta          // the packed copy
        ldr     x9, [x9]
        cbz     x9, 7f
        ADR_L   x9, tp_mixed            // groups on one thread (mo_open)
        ldr     x9, [x9]
        cbnz    x9, 7f
        ADR_L   x9, tp_main_variant
        ldr     x9, [x9]
        cmp     x9, #4
        b.ne    7f
        ADR_L   x9, tp_n_sum            // (with the side threads: mo_open)
        ldr     x9, [x9]
        cmp     x9, #(MO_AREAS - 1)
        b.hi    7f
        ldr     x20, [x19, #CTX_DIM]    // gx_split8, the work lists
        ldr     x21, [x19, #CTX_EXP_DIM]
        orr     x9, x20, x21
        tst     x9, #127
        b.ne    7f
        ldr     x9, [x19, #CTX_N_EXP]
        cmp     x9, #MOE_MAX_EXP
        b.hi    7f
        ldr     x10, [x19, #CTX_MAX_SEQ] // a layer's groups at most: mo_order
        ldr     x11, [x19, #CTX_N_USED] // makes ceil(pairs / GD_B) an expert
        mul     x10, x10, x11
        mov     x11, #GD_B
        udiv    x10, x10, x11
        add     x23, x10, x9
        add     x0, x23, x23, lsl #1    // 8 bytes each in gd_grp, 4 in gd_pre
        lsl     x0, x0, #2              // and 4 more there
        add     x0, x0, #4
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    8f
        add     x10, x0, x23, lsl #3
        ADR_L   x9, gd_grp
        stp     x0, x10, [x9]           // (and gd_pre)
        ADR_L   x22, gd_size            // the buffers of a batch, whole pages:
        mov     x10, #(10 * GD_BLOCKS)
        mul     x9, x20, x10
        str     x9, [x22, #GDB_XG]      // 10 dim a block
        lsl     x9, x21, #3
        mov     x11, #GD_SLOTS
        mul     x9, x9, x11
        str     x9, [x22, #GDB_YG]      // 2 exp_dim f32 a slot
        mul     x9, x21, x10
        str     x9, [x22, #GDB_XD]      // 10 exp_dim a block
        lsl     x9, x11, #2
        str     x9, [x22, #GDB_ST]
        mov     x10, #GD_BLOCKS         // an entry of 16 bytes for 16 rows
        lsl     x9, x21, #1             // and a block
        mul     x9, x9, x10
        str     x9, [x22, #GDB_LG]
        mul     x9, x20, x10
        str     x9, [x22, #GDB_LD]
        mov     x23, #0
        mov     x9, #0
1:      ldr     x10, [x22, x9, lsl #3]
        add     x10, x10, #4095
        and     x10, x10, #~4095
        str     x10, [x22, x9, lsl #3]
        add     x23, x23, x10
        add     x9, x9, #1
        cmp     x9, #GDB_N
        b.lo    1b
        mov     x9, #GD_SETS
        mul     x23, x23, x9            // of all batches
        ldr     x11, [x19, #CTX_MAX_SEQ] // the tokens of a run: v6 and v7 read a
        ldr     x12, [x19, #CTX_IS_HYB] // long prompt in parts (main.s: pr_part;
        cmp     x12, #0                 // not with --head-log)
        mov     x12, #RUN_MAX
        ccmp    x11, x12, #0, ne
        csel    x12, x12, x11, hi
        ADR_L   x9, g_hlog_fd
        ldr     x9, [x9]
        cmp     x9, #0
        csel    x12, x12, x11, eq
        add     x10, x20, x20, lsr #2   // the rows of x: 5 / 4 dim a token
        mul     x10, x10, x12
        add     x10, x10, #4095
        and     x10, x10, #~4095
        ADR_L   x9, gd_size + 8 * GDB_N
        str     x10, [x9]
        mov     x13, #RUN_TOKENS        // the outputs' area: a row a pair of so
        cmp     x12, x13                // many tokens (of more, the threads run
        csel    x12, x12, x13, ls       // the groups that find no room), an
        ldr     x13, [x19, #CTX_N_USED] // eighth more for the slots that the
        mul     x12, x12, x13           // groups' last blocks leave empty
        add     x12, x12, x12, lsr #3
        .ifdef  GD_ROWS                 // (a test's)
        mov     x12, #GD_ROWS
        .endif
        and     x12, x12, #~7
        ADR_L   x13, gd_rows
        str     x12, [x13]
        lsl     x12, x12, #2
        mul     x12, x12, x20
        str     x12, [x9, #8]
        add     x9, x23, x10
        add     x9, x9, x12
        ldr     x10, =(8192 + CS_RING_SIZE + GDK_N * (GD_KMAX + 4096))
        add     x9, x9, x10             // with the sync page, the descriptors,
        ADR_L   x10, gpu_alloc_limit    // the ring, the code
        str     x9, [x10]
        ldr     x10, [x19, #CTX_N_USED] // u32 for each row of buf_my
        mul     x0, x11, x10
        lsl     x0, x0, #2
        add     x0, x0, #63
        and     x0, x0, #~63
        ADR_L   x9, gd_srcn
        str     x0, [x9]
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    8f
        ADR_L   x9, gd_src
        str     x0, [x9]
        bl      gpu_open
        tbnz    x0, #63, 8f
        bl      gpu_queue_init
        tbnz    x0, #63, 8f
        mov     x0, #4096
        ldr     x1, =GMEM_DATA
        bl      gpu_alloc
        cbz     x0, 8f
        ADR_L   x9, gd_desc
        str     x0, [x9]
        mov     x10, #0x1F              // TSD: no TLS, no workgroup memory
        lsl     x10, x10, #32
        mov     x11, #0x10000000
        lsl     x11, x11, #32
        stp     x10, x11, [x0, #GDD_TSD]
        stp     xzr, xzr, [x0, #(GDD_TSD + 16)]
        ADR_L   x9, gd_size + 8 * GDB_N
        ldr     x0, [x9, #8]
        ldr     x1, =GMEM_DATA_CACHED   // (the CPU's address is the GPU's)
        bl      gpu_alloc
        cbz     x0, 8f
        ADR_L   x9, gd_y
        str     x0, [x9]
        ADR_L   x9, gd_size + 8 * GDB_N
        ldr     x0, [x9]
        ldr     x1, =GMEM_DATA_CACHED
        bl      gpu_alloc
        cbz     x0, 8f
        ADR_L   x9, gd_mq8n             // (buf_mq8 once all is there)
        str     x0, [x9]
        mov     x0, x23
        ldr     x1, =GMEM_DATA_CACHED
        bl      gpu_alloc
        cbz     x0, 8f
        ADR_L   x11, gd_set             // each batch's buffers
        mov     x12, #GD_SETS
2:      mov     x9, #0
3:      str     x0, [x11, x9, lsl #3]
        ldr     x10, [x22, x9, lsl #3]
        add     x0, x0, x10
        add     x9, x9, #1
        cmp     x9, #GDB_N
        b.lo    3b
        add     x11, x11, #GDS_SZ
        subs    x12, x12, #1
        b.ne    2b
        mov     x24, #0                 // the kernels: gate/up's and its rows',
4:      mov     x0, x24                 // SwiGLU's and down's of one type
        bl      gd_load
        add     x24, x24, #1
        cmp     x24, #GDK_N
        b.lo    4b
        ADR_L   x9, gd_kern
        ldr     x10, [x9, #(8 * GDK_GU)]
        ldr     x11, [x9, #(8 * GDK_XQ)]
        cmp     x11, #0
        csel    x10, x10, xzr, ne
        ldp     x11, x12, [x9, #(8 * GDK_SW4)]
        ldp     x13, x14, [x9, #(8 * GDK_DN4)]
        cmp     x11, #0
        csel    x13, x13, xzr, ne
        cmp     x12, #0
        csel    x14, x14, xzr, ne
        ADR_L   x9, gd_types
        stp     x13, x14, [x9]          // (0: layers of this type without)
        orr     x13, x13, x14
        cmp     x10, #0
        ccmp    x13, #0, #4, ne
        b.eq    6f
        bl      gd_tables
        mrs     x9, cntfrq_el0
        ldr     x10, =1000000
        udiv    x9, x9, x10
        ADR_L   x10, gd_tpu
        str     x9, [x10]
        bl      gd_rank_init
        bl      ga_init                 // the attention's part (gxattn.s), before
        bl      gx_pick_cpus            // the thread; gx_tcpu[0]: its CPU
        mov     x0, #GD_STACK
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    8f
        add     x1, x0, #GD_STACK
        ldr     x0, =CLONE_THREAD_FLAGS
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_clone
        svc     #0
        cbz     x0, gd_thread           // the child, on its own stack
        tbnz    x0, #63, 8f
        ADR_L   x9, gx_tcpu
        ldrb    w1, [x9]
        bl      tp_pin
        ADR_L   x9, gx_ncpus_req        // a CPU of its own only if one was
        ldr     x9, [x9]                // named (--gpu-cpus): its work is about
        cmp     x9, #0                  // a quarter of an A55's while experts
        cset    x9, ne                  // run, and the side threads (main.s:
        ADR_L   x10, gx_nt              // tp_side_init) leave gx_nt of them
        str     x9, [x10]
        ADR_L   x11, gd_mq8             // buf_mq8 where the GPU reads it, the
        ldr     x9, [x19, #CTX_BUF_MQ8] // one before for gd_close
        ldr     x10, [x11, #8]
        stp     x10, x9, [x11]
        str     x10, [x19, #CTX_BUF_MQ8]
        ldr     x9, [x19, #CTX_BUF_MY]
        ADR_L   x10, gd_my0
        str     x9, [x10]
        mov     x9, #1
        ADR_L   x10, gd_up
        str     x9, [x10]
        ADR_L   x10, gd_all
        str     x9, [x10]
        ADR_L   x10, gd_on
        str     x9, [x10]
        GD_SAY  gdm_on
        mov     x0, #2
        ADR_L   x9, gx_tcpu
        ldrb    w9, [x9]
        ADR_L   x10, tp_cpu_list
        ldrb    w1, [x10, x9]
        bl      write_u64
        GD_SAY  gdm_own
        mov     x0, #2
        ADR_L   x9, gpu_alloc_limit
        ldr     x1, [x9]
        lsr     x1, x1, #20
        bl      write_u64
        GD_SAY  gdm_mib
        ADR_L   x9, gx_check            // --gpu-check is --gpu's: say so, its
        ldr     x9, [x9]                // silence would pass for a success
        cbz     x9, 9f
        GD_SAY  gdm_chk
        b       9f
5:      GD_SAY  gdm_gpu
        b       9f
6:      GD_SAY  gdm_kern
        mov     x0, #2
        ADR_L   x1, gx_kdir
        ldr     x1, [x1]
        bl      write_cstr
        GD_SAY  gdm_nl
        bl      gpu_close
        b       9f
7:      GD_SAY  gdm_model
        b       9f
8:      bl      gpu_close               // whatever was made
        ADR_L   x9, gx_nt               // (no CPU is this thread's)
        str     xzr, [x9]
        GD_SAY  gdm_off
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 gd_load(uint64 k x0) -> 1 if kernel k is loaded: gd_kern[k] its code's
// GPU address, its SPD in the descriptors. Its meta must say the type and the
// size it is made for (gd_knames) and 10 of these a block of 8 slots, the rows
// of gx_split8; swq8's and xq8's their threads a slot (gd_tps).
gd_load:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        ADR_L   x20, gd_knames
        add     x20, x20, x19, lsl #5   // name, key and type, key of the size
        ldr     x0, [x20]
        bl      gx_load_meta
        cbz     x0, 8f
        ldr     x0, [x20, #8]           // the type
        bl      gx_meta_find
        cbz     x0, 8f
        ldr     x1, [x20, #16]
        bl      gx_word_is
        cbz     x0, 8f
        ldr     x0, [x20, #24]          // the size
        bl      gd_meta_num
        cbz     x1, 8f
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        ldr     x11, [x9, #CTX_EXP_DIM]
        cmp     x19, #GDK_GU
        ccmp    x19, #GDK_XQ, #4, ne
        csel    x23, x10, x11, eq
        cmp     x0, x23
        b.ne    8f
        ADR_L   x0, gds_mblock          // the rows
        bl      gd_meta_num
        cbz     x1, 8f
        add     x9, x23, x23, lsl #2
        cmp     x0, x9, lsl #1
        b.ne    8f
        cmp     x19, #GDK_XQ
        b.eq    11f
        sub     x9, x19, #GDK_SW4
        cmp     x9, #(GDK_SW5 - GDK_SW4)
        b.hi    1f
11:     ADR_L   x0, gds_mtps
        bl      gd_meta_num
        cbz     x1, 8f
        ADR_L   x9, gd_tps
        cmp     x19, #GDK_XQ
        cset    x10, eq
        str     x0, [x9, x10, lsl #3]
        b       2f
1:      ADR_L   x0, gds_mout            // outputs by slots, not scattered
        bl      gx_meta_find
        cbz     x0, 8f
        ADR_L   x1, gds_slots
        bl      gx_word_is
        cbz     x0, 8f
2:      ldr     x0, [x20]
        ADR_L   x9, gd_desc
        ldr     x1, [x9]
        add     x1, x1, #GDD_SPD
        add     x1, x1, x19, lsl #6
        bl      gx_load_code
        cbz     x0, 8f
        ADR_L   x9, gd_kern
        str     x1, [x9, x19, lsl #3]
        b       9f
8:      mov     x0, #0
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 gx_load_meta(const char *name x0) -> 1 if NAME.meta is in gx_meta,
// NUL-terminated
gx_load_meta:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x1, gds_meta
        bl      gx_path
        ADR_L   x0, gx_pathbuf
        bl      sys_open_ro
        tbnz    x0, #63, 8f
        mov     x19, x0
        ADR_L   x1, gx_meta
        mov     x2, #(GD_META - 1)
        bl      sys_read_all
        mov     x20, x0
        mov     x0, x19
        bl      sys_close
        cmp     x20, #0
        b.le    8f
        ADR_L   x9, gx_meta
        strb    wzr, [x9, x20]
        mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 gx_load_code(const char *name x0, void *spd x1) -> x0 1, x1 the code's
// GPU address, if NAME.bin is there: its SPD by what gx_meta says of it
gx_load_code:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x20, x0
        mov     x19, x1
        ADR_L   x0, gds_spd0            // SPD word 0, preload mask
        bl      gd_meta_num
        cbz     x1, 8f
        mov     x22, x0
        ADR_L   x0, gds_preload
        bl      gd_meta_num
        cbz     x1, 8f
        orr     x22, x22, x0, lsl #32
        mov     x0, x20                 // the code
        ADR_L   x1, gds_bin
        bl      gx_path
        ADR_L   x0, gx_pathbuf
        bl      sys_open_ro
        tbnz    x0, #63, 8f
        mov     x20, x0
        bl      sys_fstat_size
        mov     x21, x0
        cmp     x0, #0
        b.le    7f
        tst     x21, #7
        b.ne    7f
        cmp     x21, #GD_KMAX
        b.hi    7f
        add     x0, x21, #(16 + 127)    // ALIGN(size + 16, 128), zeros after
        and     x0, x0, #~127           // the code
        ldr     x1, =GMEM_EXEC
        bl      gpu_alloc
        cbz     x0, 7f
        mov     x23, x0
        mov     x24, x1                 // the GPU's address
        add     x9, x21, #(16 + 127)
        and     x9, x9, #~127
3:      subs    x9, x9, #8
        str     xzr, [x23, x9]
        b.hi    3b
        mov     x0, x20
        mov     x1, x23
        mov     x2, x21
        bl      sys_read_all
        cmp     x0, x21
        b.ne    7f
        mov     x0, x20
        bl      sys_close
        dsb     sy
        stp     x22, x24, [x19]
        stp     xzr, xzr, [x19, #16]
        mov     x1, x24
        mov     x0, #1
        b       9f
7:      mov     x0, x20
        bl      sys_close
8:      mov     x0, #0
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// gd_meta_num(const char *key x0) -> x0 the number after key in gx_meta, x1 1
// if there is one
gd_meta_num:
        stp     x29, x30, [sp, #-16]!
        bl      gx_meta_find
        mov     x1, #0
        cbz     x0, 1f
        bl      gx_num
1:      ldp     x29, x30, [sp], #16
        ret

// void gd_tables(void): what stays the same in the FAU tables of all batches
// (mm_dq: out, weights, rows, work, M | 0x10101010, the masks, the steps;
// swq8: its input, its rows, the slots, the constants; xq8: its input, its rows,
// the slots' tokens). Leaf.
gd_tables:
        ADR_L   x9, gd_desc
        ldr     x9, [x9]
        add     x9, x9, #GDD_FAU
        ADR_L   x10, gd_set
        ADR_L   x11, g_ctx
        ldr     x12, [x11, #CTX_DIM]
        ldr     x13, [x11, #CTX_EXP_DIM]
        ldr     x14, =0x1010101000000000
        ldr     x15, =0x3F3F3F3F0F0F0F0F
        mov     x16, #2560
        lsl     x16, x16, #32           // from sub-block to sub-block of 256
        mov     x17, #GD_SETS
1:      ldp     x0, x1, [x10, #GDB_XG]
        ldp     x2, x3, [x10, #GDB_XD]
        ldp     x4, x5, [x10, #GDB_LG]
        add     x6, x9, #(3 * GDD_FAUN) // the rows of x
        str     x0, [x6, #8]
        stp     x3, xzr, [x6, #16]
        str     x1, [x9]                // gate/up: 2 exp_dim rows
        stp     x0, x4, [x9, #16]
        orr     x6, x14, x13, lsl #1
        stp     x6, x15, [x9, #32]
        add     x6, x16, #576
        str     x6, [x9, #48]
        stp     x1, x2, [x9, #GDD_FAUN] // SwiGLU
        ADR_L   x6, gx_sw_fau
        add     x7, x9, #(GDD_FAUN + 24)
        mov     x8, #13
2:      ldr     x0, [x6], #8
        str     x0, [x7], #8
        subs    x8, x8, #1
        b.ne    2b
        add     x7, x9, #(2 * GDD_FAUN) // down: dim rows; its steps by type
        stp     x2, x5, [x7, #16]
        orr     x6, x14, x12
        stp     x6, x15, [x7, #32]
        add     x9, x9, #GDD_SET
        add     x10, x10, #GDS_SZ
        subs    x17, x17, #1
        b.ne    1b
        ret

// void gd_rank_init(void): gd_rank = the sizes GD_MIN .. GD_B, those first that
// take a thread the longest for the time that they take the GPU: GD_RG for a
// group (its weights) and GD_RB a block of 8 slots: 32, 31, 24, 30, .. Leaf.
gd_rank_init:
        ADR_L   x9, gd_rank
        mov     x10, #0                 // so many so far
        mov     x11, #GD_MIN
        mov     x5, #GD_W0
        mov     x6, #GD_W1
        mov     x7, #GD_RB
        mov     x8, #GD_RG
1:      add     x12, x11, #7            // size x11: the GPU's time, a thread's
        lsr     x12, x12, #3
        madd    x12, x12, x7, x8
        madd    x13, x11, x6, x5
        mov     x14, x10                // its place among them
2:      cbz     x14, 3f
        sub     x15, x14, #1
        ldrb    w16, [x9, x15]
        add     x17, x16, #7
        lsr     x17, x17, #3
        madd    x17, x17, x7, x8
        madd    x0, x16, x6, x5
        mul     x1, x13, x17            // better than the one before?
        mul     x2, x0, x12
        cmp     x1, x2
        b.ls    3f
        strb    w16, [x9, x14]
        mov     x14, x15
        b       2b
3:      strb    w11, [x9, x14]
        add     x10, x10, #1
        add     x11, x11, #1
        cmp     x11, #GD_B
        b.ls    1b
        ret

// --- the main thread's part -------------------------------------------------

// uint64 gd_plan(uint64 groups x0, uint64 l x1, uint64 n x2) -> 1 when the GPU
// has a part in layer l of n tokens: mo_order's groups in a list of their own,
// the threads' first (mo_ends), by falling size as before, then the GPU's
// (gd_ends), the best for it first; else 0 and nothing is changed. After
// mo_open: only when its rows are those that were imported for the layer. Leaf.
gd_plan:
        ADR_L   x9, gd_on
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gd_few
        ldr     x9, [x9]
        cbnz    x9, 9f
        GD_HAS  x1, 9f
        mov     x11, #1                 // (counted with or without a part)
        GD_ADD  GDC_L, x11
        ADR_L   x9, g_ctx
        ldr     x11, [x9, #CTX_N_USED]
        mul     x11, x11, x2
        GD_ADD  GDC_ALL, x11
        cbz     x0, 9f
        ADR_L   x14, gd_job
        stp     x1, x2, [x14, #GDJ_L]
        str     x12, [x14, #GDJ_Q5]
        ldr     x10, [x15, #MO_LIST]
        str     x10, [x14, #GDJ_LIST]
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_BUF_MQ8]
        ldr     x11, [x9, #CTX_BUF_MY]
        stp     x10, x11, [x14, #GDJ_Q8]
        ldr     x1, [x15, #MO_GRP]
        ADR_L   x2, gd_sz               // groups of each size, their places
        mov     x9, #0
1:      str     wzr, [x2, x9, lsl #2]
        add     x9, x9, #1
        cmp     x9, #GD_B
        b.ls    1b
        mov     x3, #0                  // all pairs
        mov     x9, #0
2:      ldr     x10, [x1, x9, lsl #3]
        ubfx    x10, x10, #32, #16
        add     x3, x3, x10
        ldr     w11, [x2, x10, lsl #2]
        add     w11, w11, #1
        str     w11, [x2, x10, lsl #2]
        add     x9, x9, #1
        cmp     x9, x0
        b.lo    2b
        mov     x5, #GD_W0
        mov     x6, #GD_W1
        mul     x4, x0, x5
        madd    x4, x3, x6, x4          // the threads' time for all of them
        ADR_L   x9, gd_pairs
        stp     x3, x4, [x9]
        // the GPU's, size by size, until its time is that of the threads
        ADR_L   x9, gd_tb
        ldr     x7, [x9]
        add     x7, x7, #(GD_FIX / 4)
        ADR_L   x9, gd_pace
        ldr     x9, [x9]
        mul     x7, x7, x9              // a block in the threads' time << 10
        ADR_L   x8, gd_gsz              // how many of each size
        stp     xzr, xzr, [x8]
        stp     xzr, xzr, [x8, #16]
        stp     xzr, xzr, [x8, #32]
        stp     xzr, xzr, [x8, #48]
        str     xzr, [x8, #64]
        ADR_L   x17, gd_rank
        mov     x9, #0                  // the size's rank
        mov     x10, #0                 // blocks
        mov     x16, #0                 // groups
3:      ldrb    w11, [x17, x9]
        add     x12, x11, #7
        lsr     x12, x12, #3            // its blocks
        madd    x13, x11, x6, x5        // its time
        ldr     w14, [x2, x11, lsl #2]
        mov     x3, #0
4:      cmp     x3, x14
        b.hs    5f
        add     x12, x12, x10
        mul     x15, x12, x7
        sub     x4, x4, x13
        mov     x1, #(GD_SHARE << 6)    // << 10 and / 16
        mul     x1, x4, x1
        cmp     x15, x1
        b.hi    51f
        sub     x15, x12, x10           // one more
        mov     x10, x12
        mov     x12, x15
        add     x3, x3, #1
        add     x16, x16, #1
        b       4b
51:     strh    w3, [x8, x11, lsl #1]
        b       6f
5:      strh    w3, [x8, x11, lsl #1]
        add     x9, x9, #1
        cmp     x9, #(GD_B - GD_MIN + 1)
        b.lo    3b
6:      cbz     x16, gd_slow
        // the threads' groups, the GPU's behind them: the last ones of a size
        ADR_L   x15, mo_st
        ldr     x1, [x15, #MO_GRP]      // mo_order's list
        ADR_L   x3, gd_grp
        ldr     x3, [x3]
        str     x3, [x15, #MO_GRP]
        mov     x4, #0                  // from there
        mov     x7, #0                  // to here
        mov     x11, #GD_B
61:     ldr     w12, [x2, x11, lsl #2]  // those of the size, the GPU's
        ldrh    w13, [x8, x11, lsl #1]
        subs    x12, x12, x13
        b.eq    63f
62:     ldr     x14, [x1, x4, lsl #3]
        str     x14, [x3, x7, lsl #3]
        add     x4, x4, #1
        add     x7, x7, #1
        subs    x12, x12, #1
        b.ne    62b
63:     str     w4, [x2, x11, lsl #2]   // where the GPU's are
        add     x4, x4, x13
        subs    x11, x11, #1
        b.ne    61b
        mov     x9, #0                  // the best size for it first
64:     ldrb    w11, [x17, x9]
        ldrh    w13, [x8, x11, lsl #1]
        ldr     w4, [x2, x11, lsl #2]
        cbz     x13, 66f
65:     ldr     x14, [x1, x4, lsl #3]
        str     x14, [x3, x7, lsl #3]
        add     x4, x4, #1
        add     x7, x7, #1
        subs    x13, x13, #1
        b.ne    65b
66:     add     x9, x9, #1
        cmp     x9, #(GD_B - GD_MIN + 1)
        b.lo    64b
        ADR_L   x4, gd_pre              // the threads' time for those before
        ldr     x4, [x4]
        mov     w12, #0                 // each
        mov     x9, #0
7:      str     w12, [x4, x9, lsl #2]
        ldr     x14, [x3, x9, lsl #3]
        ubfx    x14, x14, #32, #16
        madd    w14, w14, w6, w5
        add     w12, w12, w14
        add     x9, x9, #1
        cmp     x9, x0
        b.lo    7b
        str     w12, [x4, x9, lsl #2]
        sub     x9, x0, x16
        lsl     x10, x9, #16
        ADR_L   x11, mo_ends
        str     x10, [x11]
        orr     x9, x9, x0, lsl #16
        ADR_L   x11, gd_ends
        str     x9, [x11]
        mov     x0, #1
        ADR_L   x10, gd_want            // for gd_post
        str     x0, [x10]
        ret
9:      mov     x0, #0
        ret

// uint64 gd_slow(void) -> 0: the GPU had no part in a layer, too slow by its
// last batches: a little of that is forgotten, or it would never be tried
// again. Leaf.
gd_slow:
        ADR_L   x9, gd_tb
        ldr     x10, [x9]
        subs    x11, x10, #GD_TB0
        b.ls    1f
        sub     x10, x10, x11, lsr #3
        str     x10, [x9]
1:      mov     x0, #0
        ret

// void gd_post(void): the GPU's thread starts on gd_plan's list, if there is
// one
gd_post:
        ADR_L   x11, gd_want
        ldr     x9, [x11]
        cbz     x9, 9f
        str     xzr, [x11]
        mrs     x10, cntvct_el0
        ADR_L   x9, gd_t0
        str     x10, [x9]
        ADR_L   x9, gd_fin
        str     wzr, [x9]
        mov     x10, #1                 // the job, after all that it needs: the
        ADR_L   x9, gd_state            // thread may look before gd_gen says so
        stlr    x10, [x9]
        ADR_L   x0, gd_gen
        ldr     w10, [x0]
        add     w10, w10, #1
        stlr    w10, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
9:      ret

// uint64 gd_elay(uint64 layer x0, uint8 *mq8 x1, float *my x2) -> x0: 1 when the
// GPU's thread may take groups of the layer from the list that early.s makes
// (me_take), their token 0 at these rows. While the list is closed: that thread
// has groups of this layer at most. Leaf.
gd_elay:
        ADR_L   x9, gd_on
        ldr     x9, [x9]
        cbz     x9, 9f
        GD_HAS  x0, 9f
        ADR_L   x9, gd_ejob
        str     x0, [x9, #GDJ_L]
        stp     x1, x2, [x9, #GDJ_Q8]
        str     x12, [x9, #GDJ_Q5]
        mov     x0, #1
        ret
9:      mov     x0, #0
        ret

// void gd_kick(void): the list is open: the GPU's thread looks at it
gd_kick:
        ADR_L   x0, gd_gen
        ldr     w10, [x0]
        add     w10, w10, #1
        stlr    w10, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        ret

// gd_hang: that thread has not come back in GD_LIMIT_S: a message and the end
gd_hang:
        GD_SAY  gdm_hang
        mov     x0, #1
        b       sys_exit_group

// void gd_await(const uint32 *a x0): asleep until *a is not 0; the GPU's thread
// sets and wakes it. That thread waits GD_WAIT_NS for a batch at most, so after
// GD_LIMIT_S a call of the driver does not return, and what it runs may still
// write to our memory: a message and the end of the process.
gd_await:
        stp     x29, x30, [sp, #-32]!
        mov     x9, #GD_LIMIT_S
        stp     x9, xzr, [sp, #16]      // timespec
        mov     x11, x0
1:      ldar    w9, [x11]
        cbnz    w9, 2f
        mov     x0, x11
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, #0
        add     x3, sp, #16
        mov     x8, #SYS_futex
        svc     #0
        cmn     x0, #110                // ETIMEDOUT
        b.ne    1b
        ldar    w9, [x11]
        cbz     w9, gd_hang
2:      ldp     x29, x30, [sp], #32
        ret

// void gd_finish(void): after the threads' job, when there was one of gd_post:
// the groups that are left after all, the wait for the batches under way, and
// on the threads what the GPU failed to do. A job that its thread did not start
// is taken back.
gd_finish:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, gd_state
        ldr     x9, [x9]
        cbz     x9, 9f
        mov     x0, #0
        ADR_L   x1, tp_main_variant
        ldr     x1, [x1]
        bl      gd_work
        mrs     x19, cntvct_el0
        ADR_L   x9, gd_state
        mov     x10, #1
        casal   x10, xzr, [x9]
        cmp     x10, #1
        b.eq    7f
        ADR_L   x9, gd_tpu
        ldr     x20, [x9]
        mov     x9, #GD_SPIN
        mul     x20, x20, x9
1:      ADR_L   x0, gd_fin
        ldar    w9, [x0]
        cbnz    w9, 3f
        mrs     x9, cntvct_el0
        sub     x9, x9, x19
        cmp     x9, x20
        b.hs    2f
        yield
        b       1b
2:      bl      gd_await                // it takes long
        b       1b
3:      mrs     x9, cntvct_el0
        sub     x11, x9, x19
        GD_ADD  GDC_WAIT, x11
        ADR_L   x12, gd_pairs
        ADR_L   x9, gd_state
        str     xzr, [x9]
        // the threads' pace: the time of an A76 for what they ran, by the time
        // that it took, a quarter of this layer's
        ADR_L   x9, gd_t0
        ldr     x9, [x9]
        sub     x9, x19, x9
        ADR_L   x10, gd_tpu
        ldr     x10, [x10]
        udiv    x9, x9, x10             // us
        cmp     x9, #1000
        b.lo    4f
        ldr     x10, [x12, #8]
        ADR_L   x11, gd_took
        ldr     x11, [x11]
        sub     x20, x10, x11
        cbnz    x11, 31f
        mov     x19, x9
        bl      gd_slow
        mov     x9, x19
31:     mov     x10, x20
        lsl     x10, x10, #10
        udiv    x10, x10, x9
        ADR_L   x11, gd_pace
        ldr     x12, [x11]
        add     x12, x12, x12, lsl #1
        add     x10, x10, x12
        lsr     x10, x10, #2
        mov     x12, #16                // (never 0)
        cmp     x10, x12
        csel    x10, x10, x12, hi
        str     x10, [x11]
4:      ADR_L   x10, gd_nbad            // the groups of a job that failed
        ldr     x1, [x10]
        cbz     x1, 7f
        str     xzr, [x10]
        ADR_L   x9, gd_ends
        str     xzr, [x9]
        ADR_L   x10, gd_bad
        ADR_L   x11, gd_grp
        ldr     x11, [x11]
        mov     x12, #0
5:      ldr     x13, [x10, x12, lsl #3]
        str     x13, [x11, x12, lsl #3]
        add     x12, x12, #1
        cmp     x12, x1
        b.lo    5b
        ADR_L   x9, mo_ends
        lsl     x10, x1, #16
        str     x10, [x9]
        ADR_L   x0, moe_own_item
        bl      tp_for
        b       9f
7:      ADR_L   x9, gd_ends
        str     xzr, [x9]
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gd_groups(uint64 n x0): gd_plan's groups of a layer of n tokens by the
// GPU and the threads; the side ones help with many tokens, as in
// moe_layer_batch
gd_groups:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        cmp     x0, #MO_SIDE_B
        cset    x19, hs
        bl      gd_post
        ADR_L   x0, gd_work
        ADR_L   x1, tp_n_sum
        ldr     x1, [x1]
        mov     x2, #1
        cbz     x19, 1f
        bl      tp_for_side
        b       2f
1:      ADR_L   x1, tp_n_threads
        ldr     x1, [x1]
        bl      tp_for
2:      bl      gd_finish
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gd_work(uint64 i x0, uint64 variant x1): an item of gd_groups: a
// thread's part, groups until none is left; a side thread's (variant 0) while
// many are
gd_work:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x1
1:      ADR_L   x9, mo_ends
        ldr     x9, [x9]
        ADR_L   x10, gd_ends
        ldr     x10, [x10]
        and     x11, x9, #0xFFFF
        ubfx    x9, x9, #16, #16
        sub     x9, x9, x11
        and     x11, x10, #0xFFFF
        ubfx    x10, x10, #16, #16
        sub     x10, x10, x11
        adds    x9, x9, x10
        b.eq    9f
        cbnz    x19, 2f
        cmp     x9, #MO_SIDE
        b.lo    9f
2:      mov     x0, #0
        mov     x1, x19
        bl      moe_own_item
        b       1b
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// --- the GPU's thread -------------------------------------------------------

// From clone(): on tp_cpu_list[gx_tcpu[0]] it runs the jobs of gd_post and,
// before a layer's, groups of early.s's list (gd_kick), imports the experts'
// rows while there is neither, and sleeps when all are there
gd_thread:
        mov     x29, #0
        ADR_L   x9, gx_tcpu
        ldrb    w1, [x9]
        mov     x0, #0                  // this thread
        bl      tp_pin
        mov     w19, #0                 // the generation seen
1:      ADR_L   x0, gd_gen
        ldar    w9, [x0]
        cmp     w9, w19
        b.ne    2f
        bl      gd_import
        cbnz    x0, 1b
        ADR_L   x0, gd_gen
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w19
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      mov     w19, w9
        ADR_L   x9, gd_quit
        ldr     x9, [x9]
        cbnz    x9, 3f
        ADR_L   x9, gd_on               // after a failure gd_finish takes a
        ldr     x9, [x9]                // job back that was there already
        cbz     x9, 1b
        ADR_L   x9, gd_state            // unless it was taken back
        mov     x10, #1
        mov     x11, #2
        casal   x10, x11, [x9]
        cmp     x10, #1
        b.eq    21f
        mov     x0, #1                  // or a list of early.s
        bl      gd_run
        b       1b
21:     mov     x0, #0
        bl      gd_run
        ADR_L   x0, gd_fin
        mov     w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
3:      ADR_L   x0, gd_gone
        mov     w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        mov     x0, #0
        mov     x8, #SYS_exit
        svc     #0

// void gd_layer(uint64 layer x0, uint64 start x1, uint64 end x2): a prompt's
// tokens start .. end - 1 come to a layer: what the GPU does there while the
// passes run (gd_ahead). With --gpu-ahead, groups of its experts; but its
// attention where gxattn.s has the kernels for it and the tokens come late
// enough in the text: that spares the threads more, and it cannot have both.
// What makes the difference are the run's numbers alone, not what the GPU has
// time for: it decides which experts are the NPU's. Leaf, x9-x11.
gd_layer:
        ADR_L   x9, gd_aheadp
        ldr     x10, [x9]
        ADR_L   x9, ga_can
        ldr     x9, [x9]
        cbz     x9, 1f
        ADR_L   x9, qsa_pk              // (0: a layer without attention)
        ldr     x9, [x9, x0, lsl #3]
        cbz     x9, 1f
        add     x9, x1, x2
        mov     x11, #GD_AFROM
        cmp     x9, x11
        csel    x10, x10, xzr, lo
1:      ADR_L   x9, gd_ahead
        str     x10, [x9]
        ret

// uint64 gd_own(uint64 layer x0) -> x0: 1 when the layer's experts are none of
// the NPU's, and groups of them run on the GPU while the passes do (nx_worth,
// me_pass): --gpu-ahead, a prompt of several passes (gd_ahead: gd_layer), with
// the GPU at work, where it has kernels for their types. Whether their rows are
// imported yet, or a job failed, makes no difference: the results would hang on
// it. As gd_kernel.
gd_own:
        ADR_L   x9, gd_ahead
        ldr     x9, [x9]
        cbz     x9, 1f
        ADR_L   x9, gd_few
        ldr     x9, [x9]
        cbnz    x9, 1f
        ADR_L   x9, gd_all
        ldr     x9, [x9]
        cbnz    x9, gd_kernel
1:      mov     x0, #0
        ret

// uint64 gd_kernel(uint64 layer x0) -> x0: 1 when there are kernels for the
// types of the layer's experts, x1: 1 when down is in Q5_K. Leaf, x9, x10.
gd_kernel:
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_MOE_TAB]
        add     x9, x9, x0, lsl #5              // the layer's entry
        mov     x0, #0
        ldr     w10, [x9, #MOE_TAB_TGU]         // Q4_K
        cmp     w10, #2
        b.ne    1f
        ldr     w10, [x9, #MOE_TAB_TDOWN]       // Q4_K or Q5_K
        cmp     w10, #2
        ccmp    w10, #4, #4, ne
        b.ne    1f
        ubfx    x1, x10, #2, #1
        ADR_L   x9, gd_types
        ldr     x9, [x9, x1, lsl #3]
        cmp     x9, #0
        cset    x0, ne
1:      ret

// uint64 gd_import(void) -> 1 when it did something: the next GD_PIECE experts'
// rows of the next matrix into the GPU's address space (gpu.s: import, alias,
// pin and map, read-only), their addresses into gd_off, from gd_base in units
// of 64 bytes; the layer is ready with its last ones. The line when all are
// there, or when an import failed: the layers so far are kept.
gd_import:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, gd_im              // layer, matrix, expert, slot
        ADR_L   x20, g_ctx
        ldp     x21, x22, [x19]
        tbnz    x21, #63, 9f            // (done)
        ldr     x9, [x20, #CTX_N_ALL]   // (with the MTP block's)
        cmp     x21, x9
        b.hs    7f
        mrs     x28, cntvct_el0
        ldr     x23, [x20, #CTX_MOE_TAB]
        add     x23, x23, x21, lsl #5   // the layer's entry
        mov     x0, x21                 // types that have a kernel?
        bl      gd_kernel
        cbz     x0, 5f
        mov     x24, x1                 // 1: Q5_K
        ldr     x10, [x20, #CTX_DIM]    // an expert's bytes: gate/up's 2
        ldr     x11, [x20, #CTX_EXP_DIM] // exp_dim rows of dim, down's dim of
        mul     x10, x10, x11           // exp_dim; 9 / 16 a weight in Q4_K,
        lsr     x25, x10, #4            // 11 / 16 in Q5_K
        mov     x12, #18
        mov     x13, #9
        add     x13, x13, x24, lsl #1
        cmp     x22, #0
        csel    x12, x12, x13, eq
        mul     x25, x25, x12
        ldr     x9, [x20, #CTX_MMAP_BASE] // its rows in the packed copy
        ADR_L   x10, g_mm_delta
        ldr     x10, [x10]
        add     x9, x9, x10
        ldr     x10, [x23, x22, lsl #3] // (MOE_TAB_GU, MOE_TAB_DOWN)
        .if     MOE_TAB_GU != 0 || MOE_TAB_DOWN != 8
        .error  "gd_import: the table"
        .endif
        add     x26, x9, x10
        ldp     x9, x10, [x19, #16]     // the first of its experts, the slot
        ldr     x11, [x20, #CTX_N_EXP]
        sub     x11, x11, x9
        mov     x12, #GD_PIECE
        cmp     x11, x12
        csel    x27, x11, x12, lo
        cmp     x10, #GS_IMP_SLOTS
        b.hs    6f
        mov     x0, x10
        bl      gpu_import_slot
        ldr     x9, [x19, #16]
        madd    x9, x9, x25, x26
        and     x0, x9, #~4095          // from its page on
        and     x9, x9, #4095
        madd    x1, x27, x25, x9
        bl      gpu_import
        tbnz    x0, #63, 6f
        bl      gpu_import_mmap
        cbz     x0, 61f
        ldr     x9, [x19, #16]
        madd    x9, x9, x25, x26
        and     x9, x9, #4095
        add     x24, x0, x9             // the GPU's address of the first
        bl      gpu_import_map
        tbnz    x0, #63, 61f
        ADR_L   x9, gd_base             // the first of all: the base 64 GiB
        ldr     x10, [x9]               // below it, half of what offsets of 31
        cbnz    x10, 1f                 // bits reach
        mov     x11, #(1 << 36)
        subs    x10, x24, x11
        csel    x10, x10, xzr, hi
        and     x10, x10, #~63
        str     x10, [x9]
1:      sub     x11, x24, x10
        madd    x12, x27, x25, x11      // all within that reach?
        lsr     x12, x12, #37
        cbnz    x12, 61f
        lsr     x11, x11, #6
        lsr     x12, x25, #6
        ADR_L   x13, gd_off
        add     x14, x22, x21, lsl #1
        mov     x15, #(4 * MOE_MAX_EXP)
        madd    x13, x14, x15, x13
        ldr     x14, [x19, #16]
        add     x13, x13, x14, lsl #2
        add     x14, x14, x27
        mov     x15, x27
2:      str     w11, [x13], #4
        add     w11, w11, w12
        subs    x15, x15, #1
        b.ne    2b
        ldr     x9, [x19, #24]
        add     x9, x9, #1
        str     x9, [x19, #24]
        ldr     x9, [x19, #32]          // the bytes so far
        madd    x9, x27, x25, x9
        str     x9, [x19, #32]
        str     x14, [x19, #16]
        ldr     x9, [x20, #CTX_N_EXP]
        cmp     x14, x9
        b.lo    8f
        str     xzr, [x19, #16]         // the matrix is there
        ADR_L   x13, gd_lay
        add     x13, x13, x21, lsl #5
        cbnz    x22, 3f
        str     x26, [x19, #48]         // gate/up's place
        mov     x22, #1
        str     x22, [x19, #8]
        b       8f
3:      ldr     w9, [x23, #MOE_TAB_TDOWN] // the layer is ready
        ubfx    x9, x9, #2, #1
        stp     x26, x9, [x13, #GDL_DN]
        ldr     x9, [x19, #48]
        stlr    x9, [x13]
        ldr     x9, [x19, #56]
        add     x9, x9, #1
        str     x9, [x19, #56]
        str     xzr, [x19, #8]
5:      add     x21, x21, #1            // the next layer
        str     x21, [x19]
        b       8f
61:     bl      gpu_import_drop         // whatever stage it reached
6:      GD_SAY  gdm_imp0
7:      mov     x9, #-1                 // the end (gd_idle: no call of gpu.s
        stlr    x9, [x19]               // comes after it)
        GD_SAY  gdm_imp1
        mov     x0, #2
        ldr     x1, [x19, #32]
        lsr     x1, x1, #20
        bl      write_u64
        GD_SAY  gdm_imp2
        mov     x0, #2
        ldr     x1, [x19, #56]
        bl      write_u64
        GD_SAY  gdm_imp3
        ldr     x0, [x19, #40]
        bl      gd_put_ms
        GD_SAY  gdm_ms
        b       9f
8:      mrs     x9, cntvct_el0
        sub     x9, x9, x28
        ldr     x10, [x19, #40]
        add     x10, x10, x9
        str     x10, [x19, #40]
        mov     x0, #1
        b       10f
9:      mov     x0, #0
10:     ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .ltorg

// void gd_run(uint64 early x0): batches as long as there are groups for one,
// GD_SETS under way: a layer's part of the GPU (gd_claim); early: what it can have
// of early.s's list (gd_eclaim). After a failure no job from then on; the groups
// of the batches not done into gd_bad, for the threads; the early ones run here
gd_run:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x22, x0
        cbnz    x22, 0f
        ADR_L   x9, gd_took
        str     xzr, [x9]
0:      ADR_L   x9, gd_qend
        str     xzr, [x9]
        mov     x19, #0                 // batches under way
        mov     x20, #0                 // the oldest of them
1:      cmp     x19, #GD_SETS
        b.hs    2f
        add     x21, x20, x19           // the next set, in turn
        subs    x9, x21, #GD_SETS
        csel    x21, x9, x21, hs
        ADR_L   x9, gd_set
        mov     x10, #GDS_SZ
        madd    x21, x21, x10, x9
        mov     x0, x21
        cbnz    x22, 11f
        bl      gd_claim
        b       12f
11:     bl      gd_eclaim
12:     cbz     x0, 2f
        mov     x0, x21
        bl      gd_fill
        mov     x0, x21
        bl      gd_submit
        tbnz    x0, #63, 8f
        add     x19, x19, #1
        b       1b
2:      cbz     x19, 9f
        ADR_L   x9, gd_set
        mov     x10, #GDS_SZ
        madd    x21, x20, x10, x9
        ldr     x0, [x21, #GDS_SEQ]
        ldr     x1, =GD_WAIT_NS
        bl      gpu_wait
        cbnz    x0, 8f
        sub     x19, x19, #1
        add     x20, x20, #1
        cmp     x20, #GD_SETS
        csel    x20, x20, xzr, lo
        mov     x0, x21
        mov     x1, x19
        mov     x2, x20
        bl      gd_take
        cbz     x22, 1b
        bl      me_took
        b       1b
8:      bl      gd_stop
        GD_SAY  gdm_fail
        cbnz    x22, 84f
        ADR_L   x9, gd_set              // what is not done, for the threads
        ADR_L   x10, gd_bad
        mov     x11, #0
        mov     x12, #GD_SETS
81:     ldr     x13, [x9, #GDS_NG]
        str     xzr, [x9, #GDS_NG]
        add     x14, x9, #GDS_G
82:     cbz     x13, 83f
        ldr     x15, [x14], #8
        str     x15, [x10, x11, lsl #3]
        add     x11, x11, #1
        sub     x13, x13, #1
        b       82b
83:     add     x9, x9, #GDS_SZ
        subs    x12, x12, #1
        b.ne    81b
        ADR_L   x9, gd_nbad
        str     x11, [x9]
        b       9f
84:     ADR_L   x19, gd_set             // or by this thread
        mov     x20, #GD_SETS
85:     ldr     x9, [x19, #GDS_NG]
        cbz     x9, 87f
        mov     x21, #0
86:     add     x9, x19, #GDS_G
        ldr     x0, [x9, x21, lsl #3]
        ldp     x9, x1, [x19, #GDS_JOB]
        add     x1, x1, w0, uxtw #2
        ldp     x2, x3, [x9, #GDJ_Q8]
        bl      moe_group
        add     x21, x21, #1
        ldr     x9, [x19, #GDS_NG]
        cmp     x21, x9
        b.lo    86b
        str     xzr, [x19, #GDS_NG]
        bl      me_took
87:     add     x19, x19, #GDS_SZ
        subs    x20, x20, #1
        b.ne    85b
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gd_stop(void): the GPU takes no more groups, and no other import starts
// (after a failure). Leaf.
gd_stop:
        ADR_L   x9, gd_on
        str     xzr, [x9]
        ADR_L   x9, gd_im
        mov     x10, #-1
        stlr    x10, [x9]
        ret

// uint64 gd_idle(void) -> x0: 1 while a prompt's passes run and the GPU's thread
// makes no call of gpu.s: the imports are done, no early groups. Then the main
// thread may (gxattn.s). Leaf.
gd_idle:
        ADR_L   x9, gd_on
        ldr     x9, [x9]
        ADR_L   x10, gd_ahead
        ldr     x10, [x10]
        cmp     x9, #0
        ccmp    x10, #0, #0, ne
        ADR_L   x11, gd_im
        ldar    x11, [x11]
        mov     x12, #-1
        ccmp    x11, x12, #0, eq
        cset    x0, eq
        ret

// uint64 gd_eclaim(gd_set *s x0) -> the blocks of a batch, 0: none: the next
// groups of early.s's list
gd_eclaim:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        bl      gd_room
        mov     x2, x0
        add     x0, x19, #GDS_G
        add     x1, x19, #GDS_PC
        bl      me_take
        cbz     x0, 9f
        .if     GDS_BL != GDS_NG + 8 || GDS_P != GDS_NG + 16
        .error  "gd_eclaim: the batch"
        .endif
        str     x0, [x19, #GDS_NG]
        stp     x2, x1, [x19, #GDS_BL]
        ADR_L   x9, gd_ejob
        add     x10, x19, #GDS_PC
        stp     x9, x10, [x19, #GDS_JOB]
        mov     x0, x2
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 gd_room(void) -> the blocks that a batch can have: GD_BLOCKS, or as many
// as the outputs' area still has rows for. Leaf, x9, x10.
gd_room:
        ADR_L   x9, gd_yn
        ldr     x9, [x9]
        ADR_L   x10, gd_rows
        ldr     x10, [x10]
        sub     x10, x10, x9
        lsr     x10, x10, #3
        mov     x0, #GD_BLOCKS
        cmp     x10, x0
        csel    x0, x10, x0, lo
        ret

// uint64 gd_claim(gd_set *s x0) -> the blocks of a batch, 0: none: the next
// groups of the GPU's list, else of the threads' largest (GD_MIN pairs or
// more), as many as fit into a batch and end before the threads would be done
// with the others. gd_qend: when the GPU has finished what it has.
gd_claim:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        bl      gd_room
        mov     x20, x0
        ADR_L   x9, gd_tpu
        ldr     x10, [x9]
        mrs     x11, cntvct_el0
        ADR_L   x9, gd_qend
        ldr     x12, [x9]
        subs    x12, x12, x11
        csel    x12, x12, xzr, gt
        udiv    x12, x12, x10           // us until it is free
        mov     x9, #GD_PREP
        cmp     x12, x9
        csel    x12, x12, x9, hi
        add     x8, x12, #(GD_FIX + GD_OUT)
        ADR_L   x9, gd_tb
        ldr     x7, [x9]
        ADR_L   x9, gd_pace
        ldr     x6, [x9]
        ADR_L   x5, gd_pre
        ldr     x5, [x5]
1:      ADR_L   x13, gd_ends
        ldr     x9, [x13]
        and     x1, x9, #0xFFFF
        ubfx    x2, x9, #16, #16
        ADR_L   x14, mo_ends
        ldr     x10, [x14]
        and     x3, x10, #0xFFFF
        ubfx    x4, x10, #16, #16
        ldr     w11, [x5, x1, lsl #2]   // the threads' time for what is left
        ldr     w12, [x5, x2, lsl #2]
        ldr     w15, [x5, x3, lsl #2]
        ldr     w16, [x5, x4, lsl #2]
        sub     x12, x12, x11
        add     x12, x12, x16
        sub     x12, x12, x15
        add     x12, x12, #GD_REST
        mov     x0, #1
        cmp     x1, x2
        b.lo    2f
        mov     x13, x14                // the threads' list
        mov     x9, x10
        mov     x1, x3
        mov     x2, x4
        mov     x0, #GD_MIN
2:      ADR_L   x14, gd_grp
        ldr     x14, [x14]
        mov     x3, x1                  // the end of the batch
        mov     x4, #0                  // its blocks
3:      cmp     x3, x2
        b.hs    4f
        ldr     x10, [x14, x3, lsl #3]
        ubfx    x10, x10, #32, #16      // pairs
        cmp     x10, x0
        b.lo    4f
        add     x11, x10, #7
        add     x11, x4, x11, lsr #3
        cmp     x11, x20
        b.hi    4f
        madd    x15, x11, x7, x8        // when it would end
        mul     x15, x15, x6
        add     x17, x5, x3, lsl #2
        ldp     w16, w17, [x17]
        sub     w16, w17, w16
        subs    x16, x12, x16           // and the threads the others
        b.ls    4f
        cmp     x15, x16, lsl #10
        b.hi    4f
        mov     x12, x16
        mov     x4, x11
        add     x3, x3, #1
        b       3b
4:      subs    x11, x3, x1             // groups
        b.eq    9f
        add     x10, x9, x11
        mov     x15, x9
        casal   x15, x10, [x13]
        cmp     x15, x9
        b.ne    1b
        str     x4, [x19, #GDS_BL]
        ADR_L   x15, gd_job
        ldr     x16, [x15, #GDJ_LIST]
        stp     x15, x16, [x19, #GDS_JOB]
        add     x15, x19, #GDS_G
        mov     x16, #0                 // pairs
        mov     x12, x11
5:      ldr     x10, [x14, x1, lsl #3]
        str     x10, [x15], #8
        ubfx    x10, x10, #32, #16
        add     x16, x16, x10
        add     x1, x1, #1
        subs    x12, x12, #1
        b.ne    5b
        str     x16, [x19, #GDS_P]
        str     x11, [x19, #GDS_NG]
        mov     x9, #GD_W0              // the threads' time that it saves
        mul     x12, x11, x9
        mov     x9, #GD_W1
        madd    x12, x16, x9, x12
        ADR_L   x9, gd_took
        ldr     x10, [x9]
        add     x10, x10, x12
        str     x10, [x9]
        ADR_L   x9, nx_cold             // the threads' count in npux.s
        neg     x10, x11
        ldaddal x10, x12, [x9]
        mov     x0, x4
        b       10f
9:      mov     x0, #0
10:     ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gd_fill(gd_set *s x0): which token's row of x each slot of the batch has
// (xq8 gathers them), its work lists and what its FAU tables lack, out of the
// CPU's caches; its rows of the outputs' area. A group's pairs take slots from
// a block's first on, the last pair again those that are left of its last block
// (gd_take leaves them out).
gd_fill:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        ldr     x20, [x19, #GDS_JOB]
        ldr     x9, [x19, #GDB_ST]
        add     x10, x19, #GDS_T
        add     x11, x19, #GDS_G
        ldr     x12, [x19, #GDS_NG]
        ldr     x13, [x19, #GDS_LIST]
1:      ldr     x14, [x11], #8          // a group
        add     x15, x13, w14, uxtw #2  // its pairs
        ubfx    x14, x14, #32, #16
        sub     x16, x14, #1            // the last one
        add     x14, x14, #7
        and     x14, x14, #~7           // its slots
        mov     x17, #0
2:      cmp     x17, x16
        csel    x0, x17, x16, lo
        ldr     w0, [x15, x0, lsl #2]
        lsr     w1, w0, #4              // t
        str     w1, [x9], #4
        cmp     x17, x16
        csinv   w0, w0, wzr, ls
        str     w0, [x10], #4
        add     x17, x17, #1
        cmp     x17, x14
        b.lo    2b
        subs    x12, x12, #1
        b.ne    1b
        ldr     x0, [x19, #GDB_ST]
        sub     x1, x9, x0
        bl      gpu_cache_clean
        ldr     x0, [x19, #GDB_LG]      // the lists: gate/up, down
        mov     x1, x19
        ADR_L   x9, g_ctx
        ldr     x2, [x9, #CTX_EXP_DIM]
        lsl     x2, x2, #1
        mov     x3, #0
        bl      gd_list
        ldr     x0, [x19, #GDB_LD]
        mov     x1, x19
        ADR_L   x9, g_ctx
        ldr     x2, [x9, #CTX_DIM]
        mov     x3, #1
        bl      gd_list
        mov     x0, x19                 // the tables
        bl      gd_set_fau
        ADR_L   x10, gd_base
        ldr     x10, [x10]
        str     x10, [x0, #8]           // gate/up: the weights' base
        ldr     x11, [x19, #GDS_BL]
        lsl     x11, x11, #3
        str     x11, [x0, #(GDD_FAUN + 16)] // SwiGLU: the slots
        str     x10, [x0, #(2 * GDD_FAUN + 8)] // down
        ldr     x11, [x20, #GDJ_Q5]
        mov     x12, #128
        mul     x11, x11, x12
        add     x11, x11, #576          // bytes of its super-block's 4 rows
        mov     x12, #2560
        orr     x11, x11, x12, lsl #32
        str     x11, [x0, #(2 * GDD_FAUN + 48)]
        ldr     x11, [x20, #GDJ_Q8]     // xq8: the rows of the job's tokens
        str     x11, [x0, #(3 * GDD_FAUN)]
        ADR_L   x9, gd_yn               // down's outputs: the area's next rows
        ldr     x10, [x9]
        str     x10, [x19, #GDS_Y]
        ldr     x11, [x19, #GDS_BL]
        add     x11, x10, x11, lsl #3
        str     x11, [x9]
        ADR_L   x9, g_ctx
        ldr     x11, [x9, #CTX_DIM]
        mul     x10, x10, x11
        ADR_L   x9, gd_y
        ldr     x9, [x9]
        add     x10, x9, x10, lsl #2
        str     x10, [x0, #(2 * GDD_FAUN)]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// gd_set_fau(gd_set *s x0) -> x0 its FAU tables, x1 its number. Leaf.
gd_set_fau:
        ADR_L   x9, gd_set
        sub     x1, x0, x9
        mov     x9, #GDS_SZ
        udiv    x1, x1, x9
        ADR_L   x9, gd_desc
        ldr     x9, [x9]
        add     x9, x9, #GDD_FAU
        mov     x10, #GDD_SET
        madd    x0, x1, x10, x9
        ret

// void gd_list(void *list x0, gd_set *s x1, uint64 M x2, uint64 kind x3):
// mm_dq's work list for the batch's M rows of gate/up (kind 0) or down (1): by
// expert, 32 rows, then blocks of 8 slots, two warps of 16 rows each: {the
// matrix from gd_base / 64, the block's first slot, 2, the first row}. The
// blocks of neighbouring groups of one expert are taken together: all of them
// find the weights in the GPU's cache that the first one read. Out of the CPU's
// caches.
gd_list:
        ldr     x9, [x1, #GDS_JOB]
        ldr     x9, [x9, #GDJ_L]
        add     x9, x3, x9, lsl #1
        ADR_L   x10, gd_off
        mov     x11, #(4 * MOE_MAX_EXP)
        madd    x3, x9, x11, x10        // the layer's offsets
        ldr     x4, [x1, #GDS_NG]
        add     x5, x1, #GDS_G
        mov     x6, #0                  // the group's first slot
        mov     x7, x0
        mov     w17, #2
1:      ldr     x9, [x5], #8
        lsr     x16, x9, #48            // its expert
        ldr     w10, [x3, x16, lsl #2]
        mov     x11, #0
11:     ubfx    x9, x9, #32, #16
        add     x9, x9, #7
        and     x9, x9, #~7
        add     x11, x11, x9            // its slots
        subs    x4, x4, #1
        b.eq    12f
        ldr     x9, [x5]                // and those of the next one
        cmp     x16, x9, lsr #48
        b.ne    12f
        add     x5, x5, #8
        b       11b
12:     mov     w12, #0                 // row
2:      mov     x13, x6                 // slot
        add     x14, x6, x11
        add     w15, w12, #16
3:      stp     w10, w13, [x7]
        stp     w17, w12, [x7, #8]
        stp     w10, w13, [x7, #16]
        stp     w17, w15, [x7, #24]
        add     x7, x7, #32
        add     x13, x13, #8
        cmp     x13, x14
        b.lo    3b
        add     w12, w12, #32
        cmp     w12, w2
        b.lo    2b
        mov     x6, x14
        cbnz    x4, 1b
        sub     x1, x7, x0
        b       gpu_cache_clean

// int64 gd_submit(gd_set *s x0) -> 0 or -errno: the batch: the GPU's time and
// cycle count, the rows of x, gate/up, SwiGLU and down, the GPU's caches cleaned,
// the time and count again, the completion
gd_submit:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     x19, x0
        bl      gd_set_fau
        mov     x20, x0
        ADR_L   x9, gpu_st              // its times
        ldr     x10, [x9, #GS_EVT_CPU]
        add     x0, x10, x1, lsl #6
        .if     GDT_SET != 64
        .error  "gd_submit: the times"
        .endif
        add     x0, x0, #GDT_BASE
        bl      gx_begin
        ldr     x22, [x19, #GDS_BL]
        ldr     x9, [x19, #GDS_JOB]
        ldr     x23, [x9, #GDJ_Q5]
        ADR_L   x9, gd_tps              // the rows of x: its threads
        ldr     x9, [x9, #8]
        mul     x3, x22, x9
        lsr     x3, x3, #3
        mov     x0, #GDK_XQ
        add     x1, x20, #(3 * GDD_FAUN)
        mov     x2, #4
        bl      gd_emit
        ADR_L   x9, g_ctx               // gate/up: a workgroup per 64 rows and
        ldr     x9, [x9, #CTX_EXP_DIM]  // block
        lsr     x9, x9, #5
        mul     x3, x22, x9
        mov     x0, #GDK_GU
        mov     x1, x20
        mov     x2, #8
        bl      gd_emit
        ADR_L   x9, gd_tps              // SwiGLU: its threads
        ldr     x9, [x9]
        mul     x3, x22, x9
        lsr     x3, x3, #3
        add     x0, x23, #GDK_SW4
        add     x1, x20, #GDD_FAUN
        mov     x2, #16
        bl      gd_emit
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_DIM]
        lsr     x9, x9, #6
        mul     x3, x22, x9
        add     x0, x23, #GDK_DN4
        add     x1, x20, #(2 * GDD_FAUN)
        mov     x2, #8
        bl      gd_emit
        bl      gx_end
        str     x0, [x19, #GDS_SEQ]
        mov     x20, x1
        ADR_L   x9, gd_tb               // when it will be done
        ldr     x9, [x9]
        mov     x10, #GD_FIX
        madd    x9, x9, x22, x10
        ADR_L   x10, gd_tpu
        ldr     x10, [x10]
        mul     x9, x9, x10
        mrs     x10, cntvct_el0
        ADR_L   x11, gd_qend
        ldr     x12, [x11]
        cmp     x12, x10
        csel    x12, x12, x10, hi
        add     x12, x12, x9
        str     x12, [x11]
        mov     x0, x20
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void gx_begin(uint64 *times x0): a job begins: its times (in the event page) are 0
// until written; the GPU's timestamp and cycle count go there
gx_begin:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        stp     xzr, xzr, [x0]
        stp     xzr, xzr, [x0, #16]
        mov     x1, #64
        bl      gpu_cache_clean
        bl      gpu_cs_begin
        ldr     x0, =((CS_REQ_RESOURCE << 56) | 1)
        bl      gpu_cs_emit
        movz    x0, #(CS_SET_SB_ENTRY << 8), lsl #48 // endpoint 0, other 0
        bl      gpu_cs_emit
        ADR_L   x9, gpu_st
        ldr     x10, [x9, #GS_EVT_CPU]
        ldr     x1, [x9, #GS_EVT_GPU]
        sub     x10, x19, x10
        add     x1, x1, x10
        mov     x0, #CSR_DATA
        bl      gpu_cs_move48
        mov     x0, #0
        bl      gd_stamp
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// gx_end(void) -> x0 the job's number, x1 0 or -errno: the GPU's caches
// cleaned, the time and count again, the completion, and into the ring with it
gx_end:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =(GD_FLUSH | CS_FLUSH_CLEAN_INV)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        mov     x0, #16
        bl      gd_stamp
        bl      gpu_cs_tail
        mov     x19, x0
        bl      gpu_submit
        mov     x1, x0
        mov     x0, x19
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gd_stamp(uint64 offset x0): STORE_STATE of the GPU's timestamp to
// [r44:r45 + offset], of its cycle counter behind it
gd_stamp:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        ldr     x0, =((CS_STORE_STATE << 56) | (CSR_DATA << 40))
        orr     x0, x0, x19
        bl      gpu_cs_emit
        ldr     x0, =((CS_STORE_STATE << 56) | (CSR_DATA << 40) | (1 << 32))
        add     x0, x0, x19
        add     x0, x0, #8
        bl      gpu_cs_emit
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gd_emit(uint64 k x0, void *fau x1, uint64 entries x2, uint64 n x3):
// kernel k's dispatch of n workgroups: gx_emit
gd_emit:
        orr     x2, x1, x2, lsl #56
        ADR_L   x9, gd_desc
        ldr     x9, [x9]
        add     x1, x9, #GDD_TSD
        add     x9, x9, #GDD_SPD
        add     x0, x9, x0, lsl #6

// void gx_emit(void *spd x0, void *tsd x1, uint64 fau x2, uint64 n x3): a
// dispatch of n workgroups of 64 along x into the command stream (fau: the
// table's address, its entries << 56): the GPU's caches cleaned and invalidated
// (it sees what the CPU and the dispatch before wrote), SRT 0, the FAU table,
// SPD, TSD, the size, RUN_COMPUTE, the WAIT for it
gx_emit:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x2
        mov     x21, x3
        mov     x22, x1
        dsb     sy
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =(GD_FLUSH | CS_FLUSH_CLEAN_INV_ALL)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        mov     x0, #CSR_SRT
        mov     x1, #0
        bl      gpu_cs_move64
        mov     x0, #CSR_FAU
        mov     x1, x20
        bl      gpu_cs_move64
        mov     x0, #CSR_SPD
        mov     x1, x19
        bl      gpu_cs_move64
        mov     x0, #CSR_TSD
        mov     x1, x22
        bl      gpu_cs_move64
        mov     x0, #CSR_GAO
        mov     x1, #0
        bl      gpu_cs_move32
        mov     x0, #CSR_WG_SIZE        // 64 x 1 x 1, no merging
        mov     x1, #63
        bl      gpu_cs_move32
        mov     x0, #CSR_JOB_OFFSET
        mov     x1, #0
        bl      gpu_cs_move32
        mov     x0, #(CSR_JOB_OFFSET + 1)
        mov     x1, #0
        bl      gpu_cs_move32
        mov     x0, #(CSR_JOB_OFFSET + 2)
        mov     x1, #0
        bl      gpu_cs_move32
        mov     x0, #CSR_JOB_SIZE
        mov     x1, x21
        bl      gpu_cs_move32
        mov     x0, #(CSR_JOB_SIZE + 1)
        mov     x1, #1
        bl      gpu_cs_move32
        mov     x0, #(CSR_JOB_SIZE + 2)
        mov     x1, #1
        bl      gpu_cs_move32
        movz    x0, #(CS_RUN_COMPUTE << 8), lsl #48
        orr     x0, x0, #GD_TASK
        bl      gpu_cs_emit
        bl      gpu_cs_wait_all
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gd_take(gd_set *s x0, uint64 more x1, uint64 next x2): a batch is done
// (more others are under way, the oldest of them set `next`): its times, and into
// gd_src where its pairs' outputs are
gd_take:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        stp     x1, x2, [sp, #-16]!
        mov     x20, x1
        ADR_L   x10, gd_set
        sub     x10, x19, x10
        mov     x9, #GDS_SZ
        udiv    x10, x10, x9
        ADR_L   x9, gpu_st
        ldr     x21, [x9, #GS_EVT_CPU]
        add     x21, x21, #GDT_BASE
        add     x21, x21, x10, lsl #6
        mov     x0, x21
        mov     x1, #GDT_SET
        bl      gpu_cache_inval
        ldp     x22, x11, [x21]
        ldp     x12, x13, [x21, #16]
        subs    x22, x12, x22
        csel    x22, x22, xzr, hi       // its ticks
        sub     x23, x13, x11
        GD_ADD  GDC_BUSY, x22
        GD_ADD  GDC_CYC, x23
        ldr     x23, [x19, #GDS_BL]
        GD_ADD  GDC_BL, x23
        ldr     x9, [x19, #GDS_P]
        mov     x11, x9
        GD_ADD  GDC_P, x11
        ldr     x9, [x19, #GDS_JOB]
        ADR_L   x10, gd_ejob
        cmp     x9, x10
        csel    x11, x11, xzr, eq
        GD_ADD  GDC_E, x11
        ldr     x11, [x19, #GDS_NG]
        GD_ADD  GDC_G, x11
        mov     x11, #1
        GD_ADD  GDC_B, x11
        ADR_L   x9, gd_tpu
        ldr     x24, [x9]
        udiv    x22, x22, x24
        subs    x22, x22, #GD_FIX       // us a block: half of what it was,
        b.ls    1f                      // half of this one's
        udiv    x22, x22, x23
        ADR_L   x9, gd_tb
        ldr     x10, [x9]
        add     x10, x10, x22
        add     x10, x10, #1
        lsr     x10, x10, #1
        str     x10, [x9]
1:      ldp     x20, x12, [sp], #16     // the others run now, one by one
        cbz     x20, 2f
        ADR_L   x9, gd_tb
        ldr     x9, [x9]
        mov     x13, #0                 // us
        mov     x14, #GDS_SZ
        ADR_L   x15, gd_set
11:     madd    x10, x12, x14, x15
        ldr     x10, [x10, #GDS_BL]
        madd    x13, x9, x10, x13
        add     x13, x13, #GD_FIX
        add     x12, x12, #1
        cmp     x12, #GD_SETS
        csel    x12, x12, xzr, lo
        subs    x20, x20, #1
        b.ne    11b
        mul     x9, x13, x24
        mrs     x10, cntvct_el0
        add     x9, x9, x10
        ADR_L   x10, gd_qend
        str     x9, [x10]
2:      ADR_L   x9, g_ctx
        ldr     x24, [x9, #CTX_DIM]
        lsl     x24, x24, #2            // bytes of a row
        ldr     x23, [x9, #CTX_N_USED]
        ldr     x9, [x19, #GDS_JOB]     // the job's first row in all of buf_my
        ldr     x9, [x9, #GDJ_MY]
        ADR_L   x10, gd_my0
        ldr     x10, [x10]
        sub     x9, x9, x10
        udiv    x20, x9, x24
        ADR_L   x10, gd_src
        ldr     x10, [x10]
        ldr     x11, [x19, #GDS_Y]
        add     x21, x19, #GDS_T
        ldr     x22, [x19, #GDS_BL]
        lsl     x22, x22, #3
3:      ldr     w9, [x21], #4
        add     w11, w11, #1            // (0: in buf_my itself)
        tbnz    w9, #31, 5f
        lsr     w12, w9, #4             // t
        and     w9, w9, #15             // j
        madd    x12, x12, x23, x20
        add     x12, x12, x9
        str     w11, [x10, x12, lsl #2]
5:      subs    x22, x22, #1
        b.ne    3b
        str     xzr, [x19, #GDS_NG]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// --- reports, the end -------------------------------------------------------

// void gd_report(void): after a prompt, a line about the GPU's part in it, if
// it had one, and one about the attention's
gd_report:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, gd_cnt
        ldr     x9, [x19, #GDC_B]
        cbz     x9, 9f
        ADR_L   x20, gd_rep
1:      ldp     x1, x9, [x20], #16      // a label, a function of the counts
        cbz     x1, 2f
        str     x9, [sp, #-16]!
        mov     x0, #2
        bl      write_cstr
        ldr     x9, [sp], #16
        cbz     x9, 1b
        mov     x0, x19
        blr     x9
        b       1b
2:      GD_SAY  gdm_nl
9:      bl      ga_report
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gd_fresh(void): a layer's outputs are in the sums: the area's rows are free
// again, and every row of buf_my has its own values. Leaf.
gd_fresh:
        ADR_L   x9, gd_yn
        ldr     x10, [x9]
        cbz     x10, 9f
        str     xzr, [x9]
        ADR_L   x9, gd_src
        ldr     x9, [x9]
        ADR_L   x10, gd_srcn
        ldr     x10, [x10]
        movi    v0.16b, #0
1:      stp     q0, q0, [x9], #32
        stp     q0, q0, [x9], #32
        subs    x10, x10, #64
        b.ne    1b
9:      ret

// void gd_count0(void): the counts from 0, at the start of a prompt. Leaf.
gd_count0:
        ADR_L   x9, gd_cnt
        mov     x10, #GDC_N
1:      str     xzr, [x9], #8
        subs    x10, x10, #1
        b.ne    1b
        ADR_L   x9, ga_cnt              // (the attention's)
        stp     xzr, xzr, [x9]
        stp     xzr, xzr, [x9, #16]
        b       gd_fresh                // (of a prompt that was stopped)

// gdr_*(counts x0): its numbers
gdr_b:  ldr     x1, [x0, #GDC_B]
        b       gdr_num
gdr_g:  ldr     x1, [x0, #GDC_G]
        b       gdr_num
gdr_p:  ldr     x1, [x0, #GDC_P]
        b       gdr_num
gdr_l:  ldr     x1, [x0, #GDC_L]
        b       gdr_num
gdr_e:  ldr     x1, [x0, #GDC_E]
        b       gdr_num
gdr_all: ldr    x1, [x0, #GDC_ALL]
gdr_num: mov    x0, #2
        b       write_u64
gdr_busy: ldr   x0, [x0, #GDC_BUSY]
        b       gd_put_ms
gdr_wait: ldr   x0, [x0, #GDC_WAIT]
        b       gd_put_ms
gdr_tb: ldp     x10, x11, [x0, #GDC_BL] // us a block
        ADR_L   x9, gd_tpu
        ldr     x9, [x9]
        mul     x10, x10, x9
        udiv    x1, x11, x10
        b       gdr_num
gdr_mhz: ldp    x10, x11, [x0, #GDC_BUSY] // cycles a us
        ADR_L   x9, gd_tpu
        ldr     x9, [x9]
        mul     x11, x11, x9
        udiv    x1, x11, x10
        b       gdr_num

// void gd_put_ms(uint64 ticks x0): in ms to stderr
gd_put_ms:
        stp     x29, x30, [sp, #-16]!
        bl      gx_ticks_ns
        ucvtf   d0, x0
        ADR_L   x9, gd_1e6
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        ldp     x29, x30, [sp], #16
        ret

// void gd_sides(void): after tp_side_init. The GPU's thread runs the groups of a
// batch that failed itself (gd_run), in an area like the others (moe.s:
// mo_area). So many side threads that none is left for it: no GPU.
gd_sides:
        ADR_L   x9, gd_up
        ldr     x9, [x9]
        cbz     x9, 1f
        ADR_L   x9, tp_n_sum
        ldr     x9, [x9]
        cmp     x9, #MO_AREAS
        b.hs    2f
1:      ret
2:      stp     x29, x30, [sp, #-16]!
        ADR_L   x9, gd_on
        str     xzr, [x9]
        ADR_L   x9, gd_all
        str     xzr, [x9]
        bl      gd_close
        GD_SAY  gdm_model
        ldp     x29, x30, [sp], #16
        ret

// void gd_close(void): the thread ends, then the context closes, with its
// imports
gd_close:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, gd_up
        ldr     x10, [x9]
        cbz     x10, 9f
        str     xzr, [x9]
        ADR_L   x9, gd_quit
        mov     x10, #1
        str     x10, [x9]
        ADR_L   x0, gd_gen
        ldr     w10, [x0]
        add     w10, w10, #1
        stlr    w10, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        ADR_L   x0, gd_gone
        bl      gd_await
        ADR_L   x9, gd_mq8              // buf_mq8 as it was
        ldp     x10, x11, [x9]
        str     xzr, [x9]
        ADR_L   x9, g_ctx
        ldr     x12, [x9, #CTX_BUF_MQ8]
        sub     x12, x12, x10
        add     x11, x11, x12
        str     x11, [x9, #CTX_BUF_MQ8]
        bl      gpu_close
9:      ldp     x29, x30, [sp], #16
        ret

        .section .rodata
        .balign 8
gd_1e6: .double 1000000.0
gd_knames:                              // name, the type's key, the type, the
        .quad   gdn_gu, gds_mtype, gds_q4k, gds_mk // size's key
        .quad   gdn_sw4, gds_mrows, gds_q4k, gds_me
        .quad   gdn_sw5, gds_mrows, gds_q5k, gds_me
        .quad   gdn_dn4, gds_mtype, gds_q4k, gds_mk
        .quad   gdn_dn5, gds_mtype, gds_q5k, gds_mk
        .quad   gdn_xq, gds_mrows, gds_q4k, gds_me
gd_rep: .quad   gdr_s0, gdr_p, gdr_s1, gdr_all, gdr_s2, gdr_l, gdr_s3, gdr_g
        .quad   gdr_s31, gdr_b, gdr_s4, gdr_busy, gdr_s5, gdr_tb, gdr_s6
        .quad   gdr_mhz, gdr_s7, gdr_wait, gdr_s8, gdr_e, gdr_s9, 0, 0, 0
gdr_s0: .asciz "[asm-llm] gpu    : "
gdr_s1: .asciz " of "
gdr_s2: .asciz " pairs of the experts of "
gdr_s3: .asciz " layers, "
gdr_s31: .asciz " groups in "
gdr_s4: .asciz " batches, busy "
gdr_s5: .asciz " ms ("
gdr_s6: .asciz " us a block of 8, "
gdr_s7: .asciz " MHz), waited for "
gdr_s8: .asciz " ms; "
gdr_s9: .asciz " pairs before their layer's last pass"
gdn_gu: .asciz "dq4_gu"
gdn_sw4: .asciz "swq8_dq4"
gdn_sw5: .asciz "swq8_dq5"
gdn_dn4: .asciz "dq4_dn"
gdn_dn5: .asciz "dq5_dn"
gdn_xq: .asciz "xq8_dq4"
gds_meta: .asciz ".meta"
gds_bin: .asciz ".bin"
gds_mtype: .asciz "meta type"
gds_mrows: .asciz "meta rows"
gds_mk: .asciz "meta K"
gds_me: .asciz "meta E"
gds_mblock: .asciz "meta group_bytes"
gds_mtps: .asciz "meta threads_per_slot"
gds_mout: .asciz "meta out"
gds_slots: .asciz "slots"
gds_q4k: .asciz "q4k"
gds_q5k: .asciz "q5k"
gds_spd0: .asciz "spd_word0"
gds_preload: .asciz "preload_mask"
gdm_nl: .asciz "\n"
gdm_ms: .asciz " ms\n"
gdm_on:
        .ascii "[asm-llm] gpu    : some of a prompt's experts on the Mali-G610,"
        .asciz " their rows read in place; its thread on CPU "
gdm_own:
        .asciz ", "
gdm_mib:
        .asciz " MiB of its own\n"
gdm_model:
        .ascii "[asm-llm] gpu    : --gpu-direct needs experts of 128 n values "
        .asciz "in the repacked copy and a pool of four A76, eight threads with --side: it is off\n"
gdm_kern:
        .ascii "[asm-llm] gpu    : --gpu-direct needs dq4_gu, swq8_dq5 and "
        .asciz "dq5_dn (or dq4 for both) in "
gdm_gpu:
        .asciz "[asm-llm] gpu    : --gpu-direct is off with --gpu\n"
gdm_chk:
        .ascii "[asm-llm] gpu    : --gpu-check compares nothing with "
        .asciz "--gpu-direct, it is for --gpu\n"
gdm_off:
        .asciz "[asm-llm] gpu    : --gpu-direct is off\n"
gdm_fail:
        .ascii "[asm-llm] gpu    : a batch of the experts failed: from now on "
        .asciz "they stay on the threads\n"
gdm_hang:
        .ascii "[asm-llm] gpu    : the GPU's driver does not answer: "
        .asciz "the engine ends\n"
gdm_imp0: .asciz "[asm-llm] gpu    : an import of the experts' rows failed\n"
gdm_imp1: .asciz "[asm-llm] gpu    : "
gdm_imp2: .asciz " MiB of the experts imported, "
gdm_imp3: .asciz " layers, in "

        .data
        .balign 8
gd_tb:  .quad   GD_TB0
gd_pace: .quad  GD_PACE0

        .bss
        .balign 64
gd_ends: .skip  64                      // u16 the first, u16 the end of the
                                        // GPU's groups that are left
gd_state: .skip 64                      // 0, 1 a job posted, 2 the thread's
gd_want: .skip  8                       // 1: gd_plan made a list for it
        .balign 64
gd_gen: .skip   64                      // futex words: jobs posted, this one
gd_fin: .skip   64                      // is done, the thread is gone
gd_gone: .skip  8
gd_quit: .skip  8
gd_on:  .skip   8                       // 1: layers may have a part of the GPU
gd_up:  .skip   8                       // the thread runs
gd_desc: .skip  8                       // the descriptors' page
gd_base: .skip  8                       // what gd_off counts from
gd_tpu: .skip   8                       // ticks of the counter a us
gd_tps: .skip   16                      // swq8's threads a slot, xq8's
gd_t0:  .skip   8                       // when the job was posted
gd_qend: .skip  8                       // when the GPU is done with what it has
gd_took: .skip  8                       // the threads' us of the layer's groups
                                        // that the GPU took
gd_nbad: .skip  8
gd_mq8: .skip   8                       // buf_mq8 in the GPU's memory (0: it is
gd_mq8n: .skip  8                       // not), the one before it
gd_y:   .skip   8                       // the outputs' area, its rows in use
gd_yn:  .skip   8
gd_src: .skip   8                       // u32 for each row of buf_my: 1 + the row of
gd_srcn: .skip  8                       // gd_y that has its values, 0: none; bytes
gd_my0: .skip   8                       // buf_my's first row
gd_types: .skip 16                      // != 0: the kernels for down in Q4_K,
                                        // in Q5_K
gd_pairs: .skip 16                      // the layer's pairs, the threads' us
gd_im:  .skip   64                      // the import: layer (-1: done), matrix,
                                        // expert, slot, bytes, ticks, gate/up's
                                        // rows, layers ready
gd_job: .skip   GDJ_SZ
gd_ejob: .skip  GDJ_SZ                  // the job of early.s's groups
gd_all: .skip   8                       // 1: the GPU is one of the workers
gd_aopt: .skip  8                       // 1: --gpu-ahead
gd_few: .skip   8                       // 1: a prompt without it: below --gpu-min, or the
                                        // request says so (--serve's bit 10): gpux_hold
gd_aheadp: .skip 8                      // the same in a prompt of several passes
gd_ahead: .skip 8                       // and in the layer (gd_layer, gd_own)
gd_cnt: .skip   8 * GDC_N
gd_size: .skip  8 * GDB_N + 16          // of a batch's buffers, of buf_mq8, gd_y
gd_rows: .skip  8                       // rows of gd_y
gd_kern: .skip  8 * GDK_N
gd_gsz: .skip   64 + 8                  // u16 by size
gd_sz:  .skip   4 * (GD_B + 2)
gd_rank: .skip  GD_B
        .balign 8
gd_set: .skip   GD_SETS * GDS_SZ
gd_lay: .skip   GDL_SZ * MAX_LAYERS
gd_bad: .skip   8 * GD_SETS * GD_BLOCKS
gd_grp: .skip   8                       // the layer's groups (mo_st's MO_GRP),
gd_pre: .skip   8                       // u32 for each: the threads' time for
                                        // those before it
gd_off: .skip   4 * 2 * MAX_LAYERS * MOE_MAX_EXP // by layer, matrix, expert
