// ============================================================================
// gxattn.s — the Mali-G610 in a prompt's half-precision attention (--gpu-direct,
// AArch64, GNU as)
//
// attn_h_pass (attnh.s) takes a pass in groups of up to AH_G tokens, by five
// stages: the queries as f16, the blocks that they pick, the scores, the softmax,
// the sums over V. The scores and the sums are most of the work, and the GPU
// makes them here with the bits of ah_tiles, ah_vals and ah_last (shaders/asc.vasm,
// avl.vasm), so who makes them changes no value. The threads keep the rest:
//
//   the threads   1, 2 of group g + 1    4 of group g    1, 2 of g + 2 ...
//   the GPU       3 of g    5 of g - 1   3 of g + 1      5 of g ...
//
// Two groups are under way, each with an aq_st of its own (a slot). Where the GPU
// would be the later one, the threads make the sums of a group's last tokens
// (ah_vl_item): ga_split.
//
// The GPU reads its own copy of K and V, of one layer at a time: ga_pass brings
// the rows up to the pass's last one into it before the first group. A layer's
// passes follow each other, so a row is copied once a run, 2 KB of it, and what
// owns the cache's pages (the talks, rows_back) knows nothing of the GPU. K's
// lines of 64 bytes, and those of the queries, lie transposed there as 4 x 4
// pairs of values, as asc.vasm's lanes take them. The softmax takes the scores
// from the GPU's memory (ah_from) and leaves a group's weights in one of GA_SETS
// buffers there, and with each quad of heads the list of the blocks that the
// token has (ga_quad); the outputs come into a buffer of a pass's rows, and
// ga_end copies them into buf_batt.
//
// The CPU caches this memory and the GPU does not see the caches: who writes for
// the GPU cleans the lines (DC CVAC), who reads what it wrote drops those it may
// have of them first (DC CIVAC) and never writes there.
//
// The main thread drives the GPU here. The thread of gxdirect.s has no work
// while the passes run, once the experts' rows are imported (before that the
// threads make all of it). With --gpu-ahead it has, in the layers and texts that
// gd_layer names, none of them one whose attention is made here.
//
// A job that fails: ga_pass says so, q35_prefill runs the pass's attention on the
// threads, and the GPU takes no more.
// ============================================================================
        .include "constants.s"
        .include "gpu_defs.s"

        .equ GA_SETS,   3               // groups whose sums are under way at most
        .equ GA_MIN,    4               // tokens of such a job, and of the threads' part
        .equ GA_CP,     64              // rows of a ga_cp_item
        .equ GA_WAIT_NS, 2000000000     // for a job
        .equ GA_SPIN,   500             // us in ga_await before it sleeps
        .equ GA_STAMP,  0xA00           // in the event page: a job's times, 64
                                        // bytes each (gxdirect.s: from GDT_BASE)
        // the costs before the first measured ones, ticks << 10 for a block of 4
        // rows of a token (16 heads): the GPU's for its sums and its scores, the
        // threads' for the sums; ticks of a row of the copy, of a group's jobs
        .equ GA_U0,     1500
        .equ GA_S0,     1500
        .equ GA_V0,     5000
        .ifndef GA_ROW
        .equ GA_ROW,    8
        .endif
        .ifndef GA_JOB
        .equ GA_JOB,    2000
        .endif
        .ifndef GA_SPARE
        .equ GA_SPARE,  1024            // MiB that a longer copy leaves to the system
        .endif
        // a pass's jobs, two a group, are looked at in their order, the last ones in
        // ga_end: no sync object may be used again before
        .if     2 * NPU_BATCH / AH_G > EVT_NSYNC
        .error  "ga_pass: more jobs in a pass than sync objects"
        .endif

        // a job: its tokens (0: none under way), their blocks, its number at the
        // GPU, its FAU table and times (0 ..), where in ga_st its cost is
        .equ GAJ_M,     0
        .equ GAJ_NB,    8
        .equ GAJ_SEQ,   16
        .equ GAJ_I,     24
        .equ GAJ_COST,  32
        // a set, the job of a group's sums: its weights, lists, norms
        .equ GAS_W,     40
        .equ GAS_L,     48
        .equ GAS_N,     56
        .equ GAS_SZ,    64
        // a slot, the job of a group's scores: its queries, lists, scores; where
        // its union (qsa_bl) and its tokens' bits of it (AQ_BM, AQ_BR) are; aq_st
        .equ GAG_Q,     40
        .equ GAG_L,     48
        .equ GAG_S,     56
        .equ GAG_BL,    64
        .equ GAG_BM,    72
        .equ GAG_AQ,    96
        .equ GAG_SZ,    ((GAG_AQ + AQ_ST + 15) & ~15)

        .equ GAD_TSD,   0               // the descriptors' page (uncached): TSD,
        .equ GAD_AVL,   0x40            // the kernels' SPD, a job's FAU table
        .equ GAD_ASC,   0x80
        .equ GAD_FAU,   0x100
        .equ GAD_FAUN,  8               // entries

        .text
        .global ga_init, ga_run, ga_pass, ga_place, ga_quad, ga_report, ga_cnt, ga_can

// void ga_init(void): --gpu-direct, the device and its queue open (gd_init): the
// kernels, the buffers. Without one of them the attention stays on the threads
ga_init:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, ga_st
        ADR_L   x20, g_ctx
        ADR_L   x9, ah_on
        ldr     x9, [x9]
        cbz     x9, 9f
        ldr     x9, [x20, #CTX_N_HEADS] // the kernels: 2 heads of K and V, 8 of
        ldr     x10, [x20, #CTX_N_KV_HEADS] // the queries for each
        cmp     x9, #16
        ccmp    x10, #2, #0, eq
        b.ne    9f
        ADR_L   x9, ah_qs               // 8 bytes a row and quad, a list of 4 a
        ldr     x9, [x9]                // block in lines of its own
        mov     x10, #AH_SCB
        cmp     x9, x10
        b.hi    9f
        lsr     x10, x9, #1
        add     x10, x10, #511
        and     x21, x10, #~511
        lsl     x10, x21, #2
        stp     x21, x10, [x19, #GA_WQ]
        add     x9, x9, #(15 * 64)      // a list of the scores: 8 bytes a block,
        lsr     x9, x9, #10             // 16 blocks at a time
        lsl     x9, x9, #7
        str     x9, [x19, #GA_LS]
        mov     x11, #AH_G
        mul     x22, x10, x11           // the weights of a set
        add     x23, x22, x22, lsr #3   // with the lists
        add     x10, x23, #(64 * AH_G)  // with the norms
        add     x10, x10, #4095
        and     x23, x10, #~4095
        ADR_L   x10, ah_ss              // the scores of a slot
        ldr     x10, [x10]
        mul     x24, x10, x11
        mul     x25, x9, x11            // with the lists
        add     x25, x25, x24
        add     x25, x25, #(AH_G * 8192) // with the queries
        add     x25, x25, #4095
        and     x25, x25, #~4095
        ADR_L   x9, g_batch_cap         // the outputs of a pass
        ldr     x9, [x9]
        ldr     x10, [x20, #CTX_Q_DIM]
        mul     x26, x9, x10
        lsl     x26, x26, #2
        mov     x9, #GA_SETS            // all of it, the kernels, the rows of K and
        madd    x9, x23, x9, x26        // V at most (16 KB: whole pages everywhere)
        add     x9, x9, x25, lsl #1
        ldr     x10, [x20, #CTX_MAX_SEQ]
        add     x9, x9, x10, lsl #11
        mov     x10, #(4096 * 14)
        add     x9, x9, x10
        ADR_L   x10, gpu_alloc_limit
        ldr     x11, [x10]
        add     x11, x11, x9
        str     x11, [x10]
        mov     x0, #4096
        ldr     x1, =GMEM_DATA
        bl      gpu_alloc
        cbz     x0, 8f
        str     x0, [x19, #GA_DESC]
        mov     x10, #0x1F              // TSD: no TLS, no workgroup memory
        lsl     x10, x10, #32
        mov     x11, #0x10000000
        lsl     x11, x11, #32
        stp     x10, x11, [x0, #GAD_TSD]
        stp     xzr, xzr, [x0, #(GAD_TSD + 16)]
        .irp    k, avl, asc
        ADR_L   x0, gan_\k
        bl      gx_load_meta
        cbz     x0, 8f
        ADR_L   x0, gan_\k\()_n
        bl      gd_meta_num
        .ifc    \k, avl
        cmp     x0, #256
        .else
        cmp     x0, #8
        .endif
        b.ne    8f
        ADR_L   x0, gan_wpt
        bl      gd_meta_num
        cmp     x0, #8
        b.ne    8f
        ADR_L   x0, gan_\k
        ldr     x1, [x19, #GA_DESC]
        .ifc    \k, avl
        add     x1, x1, #GAD_AVL
        .else
        add     x1, x1, #GAD_ASC
        .endif
        bl      gx_load_code
        cbz     x0, 8f
        .endr
        mov     x9, #1                  // (for gd_layer, whether there is room for
        ADR_L   x10, ga_can             // the rest or not)
        str     x9, [x10]
        mov     x0, x26
        ldr     x1, =GMEM_DATA_CACHED   // (the CPU's address is the GPU's)
        bl      gpu_alloc
        cbz     x0, 8f
        str     x0, [x19, #GA_OUT]
        mov     x9, #GA_SETS
        mul     x0, x23, x9
        ldr     x1, =GMEM_DATA_CACHED
        bl      gpu_alloc
        cbz     x0, 8f
        ADR_L   x9, ga_set
        mov     x10, #0
1:      add     x11, x0, x22
        add     x12, x11, x22, lsr #3
        stp     x0, x11, [x9, #GAS_W]
        str     x12, [x9, #GAS_N]
        str     xzr, [x9, #GAJ_M]
        mov     x13, #GA_U
        stp     x10, x13, [x9, #GAJ_I]
        add     x0, x0, x23
        add     x9, x9, #GAS_SZ
        add     x10, x10, #1
        cmp     x10, #GA_SETS
        b.lo    1b
        lsl     x0, x25, #1
        ldr     x1, =GMEM_DATA_CACHED
        bl      gpu_alloc
        cbz     x0, 8f
        ADR_L   x9, ga_slot             // the first with qsa_init's lists
        mov     x10, #GA_SETS
2:      add     x11, x0, x24
        ldr     x12, [x19, #GA_LS]
        mov     x13, #AH_G
        madd    x12, x12, x13, x11
        stp     x12, x11, [x9, #GAG_Q]
        str     x0, [x9, #GAG_S]
        str     xzr, [x9, #GAJ_M]
        mov     x13, #GA_S
        stp     x10, x13, [x9, #GAJ_I]
        add     x0, x0, x25
        add     x9, x9, #GAG_SZ
        add     x10, x10, #1
        cmp     x10, #(GA_SETS + 2)
        b.lo    2b
        ADR_L   x22, ga_slot
        ADR_L   x9, qsa_bl
        ldr     x9, [x9]
        ADR_L   x10, aq_st
        ldp     x11, x12, [x10, #AQ_BM]
        str     x9, [x22, #GAG_BL]
        stp     x11, x12, [x22, #GAG_BM]
        ldr     x9, [x20, #CTX_MAX_SEQ] // the second with its own
        add     x9, x9, #79             // (4 bytes a block, whole lines)
        and     x23, x9, #~63
        ldr     x24, [x10, #AQ_WS]
        mov     x10, #(12 * AH_G)
        madd    x0, x24, x10, x23
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    8f
        add     x22, x22, #GAG_SZ
        add     x9, x0, x23
        lsl     x10, x24, #3
        mov     x11, #AH_G
        madd    x10, x10, x11, x9
        str     x0, [x22, #GAG_BL]
        stp     x9, x10, [x22, #GAG_BM]
        mov     x9, #1
        str     x9, [x19, #GA_ON]
        b       9f
8:      mov     x0, #2
        ADR_L   x1, gam_off
        bl      write_cstr
9:      ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void ga_run(uint64 end x0): q35_prefill starts, its last token before position
// end: the copy of K and V has no layer's rows. Leaf.
ga_run:
        ADR_L   x9, ga_st
        stp     x0, xzr, [x9, #GA_END]
        ret

// uint64 ga_pass(uint64 layer x0, uint64 n x1, uint64 pos0 x2) -> x0: 1: the
// attention of a pass of n tokens is done, the first at pos0, as attn_h_pass
// does it group by group; 0: it is the threads' (nothing done, or a job failed).
// The first pass of a layer decides for all of it: what the threads need for the
// scores and sums must be worth the copy
ga_pass:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, ga_st
        ldr     x9, [x19, #GA_ON]
        cbz     x9, 8f
        ADR_L   x9, gd_few              // (below --gpu-min, or --serve's bit 10)
        ldr     x9, [x9]
        cbnz    x9, 8f
        ADR_L   x9, qsa_pk              // (a layer without an indexer: not
        ldr     x9, [x9, x0, lsl #3]    // attn_h_pass's)
        cbz     x9, 8f
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        bl      gd_idle
        cbz     x0, 8f
        add     x10, x20, #1
        ldr     x9, [x19, #GA_LAY]
        cmp     x9, x10
        b.eq    3f
        stp     x10, xzr, [x19, #GA_LAY] // (GA_OK: no)
        str     xzr, [x19, #GA_VR]
        ldr     x9, [x19, #GA_END]      // blocks of a token half way there,
        add     x10, x9, x22            // the threads' ticks for the sums of the
        lsr     x10, x10, #3            // rest of the run: about what the GPU
        ADR_L   x11, qsa_keep           // spares them, the scores with it
        ldr     x11, [x11]
        cmp     x10, x11
        csel    x10, x10, x11, ls
        sub     x11, x9, x22
        mul     x10, x10, x11
        ldr     x12, [x19, #GA_V]
        mul     x10, x10, x12
        lsr     x10, x10, #10
        mov     x12, #GA_ROW            // and the ticks for its copy and jobs
        mul     x12, x12, x9
        lsr     x11, x11, #5
        add     x11, x11, #1
        mov     x13, #GA_JOB
        madd    x12, x11, x13, x12
        cmp     x10, x12
        b.ls    8f
        ldr     x10, [x19, #GA_CAP]     // room for all of the run
        cmp     x9, x10
        b.ls    2f
        add     x23, x9, x9, lsr #2     // (a quarter more, for the next runs)
        add     x23, x23, #2047
        and     x23, x23, #~2047
        ADR_L   x10, g_ctx
        ldr     x10, [x10, #CTX_MAX_SEQ]
        add     x10, x10, #3            // (whole blocks)
        and     x10, x10, #~3
        cmp     x23, x10
        csel    x23, x23, x10, ls
        bl      npu_mem_avail           // (0: nobody knows)
        cbz     x0, 1f
        ldr     x9, [x19, #GA_CAP]
        sub     x9, x23, x9
        lsl     x9, x9, #11
        ldr     x10, =(GA_SPARE << 20)
        add     x9, x9, x10
        cmp     x0, x9
        b.lo    8f                      // little memory: the threads, this time
1:      ldr     x0, [x19, #GA_VB]
        stp     xzr, xzr, [x19, #GA_VB]
        cbz     x0, 1f
        bl      gpu_free
1:      lsl     x0, x23, #11
        ldr     x1, =GMEM_DATA_CACHED
        bl      gpu_alloc
        cbz     x0, 7f
        stp     x0, x23, [x19, #GA_VB]
2:      mov     x9, #1
        str     x9, [x19, #GA_OK]
3:      ldr     x9, [x19, #GA_OK]
        cbz     x9, 8f
        ldr     x10, [x19, #GA_VR]      // the rows that are not there yet
        add     x11, x22, x21
        subs    x9, x11, x10
        b.ls    4f
        str     x11, [x19, #GA_VR]
        add     x9, x9, #(GA_CP - 1)
        lsr     x9, x9, #6
        .if     GA_CP != 64
        .error  "ga_pass: 64 rows an item"
        .endif
        ADR_L   x12, ga_cpj             // from, up to, items a head
        stp     x10, x11, [x12]
        str     x9, [x12, #16]
        lsl     x1, x9, #1
        ADR_L   x0, ga_cp_item
        bl      tp_for
4:      ADR_L   x9, ga_tok              // nobody's outputs are there
        ADR_L   x10, g_batch_cap
        ldr     x10, [x10]
5:      str     xzr, [x9], #8
        subs    x10, x10, #8
        b.hi    5b
        str     x21, [x19, #GA_PN]
        mov     x23, #0                 // the next group's first token
        ADR_L   x24, ga_slot            // its slot
        mov     x25, #0                 // the slot before it, if its second half
                                        // is still to come
6:      mov     x26, #0
        subs    x2, x21, x23
        b.ls    61f
        mov     x9, #AH_G
        cmp     x2, x9
        csel    x2, x2, x9, ls
        mov     x0, x24
        mov     x1, x20
        add     x3, x22, x23
        mov     x4, x23
        add     x23, x23, x2
        bl      ga_first
        cbz     x0, 63f
        mov     x26, x24
        ADR_L   x9, ga_slot             // (the other one)
        add     x9, x9, x9
        add     x9, x9, #GAG_SZ
        sub     x24, x9, x24
61:     cbz     x25, 62f
        mov     x0, x25
        bl      ga_second
        cbz     x0, 63f
62:     mov     x25, x26
        cbnz    x25, 6b
        bl      ga_end
        mov     x20, x0
        b       64f
63:     mov     x20, #0
64:     bl      ga_place                // the threads' ways as they were
        str     xzr, [x19, #GA_CUR]
        ADR_L   x9, ah_from
        str     xzr, [x9]
        ADR_L   x0, ga_slot
        bl      ga_lists
        MPROF   37
        mov     x0, x20
        b       9f
7:      str     xzr, [x19, #GA_ON]      // no memory: not again
        mov     x0, #2
        ADR_L   x1, gam_off
        bl      write_cstr
8:      mov     x0, #0
9:      ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// ga_cp_item(item x0): GA_CP rows of a head of V and of K into the GPU's copy,
// K's lines transposed. Leaf.
ga_cp_item:
        ADR_L   x9, ga_cpj
        ldp     x10, x11, [x9]
        ldr     x9, [x9, #16]
        udiv    x12, x0, x9             // the head
        msub    x13, x12, x9, x0
        add     x10, x10, x13, lsl #6   // the rows [x10, x11)
        add     x14, x10, #GA_CP
        cmp     x14, x11
        csel    x11, x14, x11, lo
        ADR_L   x9, g_ctx
        ldr     x13, [x9, #CTX_MAX_SEQ]
        ldr     x14, [x9, #CTX_BUF_V_CACHE]
        ldr     x16, [x9, #CTX_BUF_K_CACHE]
        ADR_L   x9, tp_kv_base
        ldr     x9, [x9]
        madd    x13, x13, x12, x10
        add     x9, x9, x13, lsl #9
        add     x14, x14, x9            // from
        add     x16, x16, x9
        ADR_L   x9, ga_st
        ldp     x15, x13, [x9, #GA_VB]
        add     x17, x15, x13, lsl #10
        madd    x13, x13, x12, x10
        add     x15, x15, x13, lsl #9   // to
        add     x17, x17, x13, lsl #9
        sub     x11, x11, x10
        lsl     x11, x11, #3            // lines
1:      ldp     q0, q1, [x14], #32
        ldp     q2, q3, [x14], #32
        ldp     q4, q5, [x16], #32
        ldp     q6, q7, [x16], #32
        stp     q0, q1, [x15]
        stp     q2, q3, [x15, #32]
        dc      cvac, x15
        st4     {v4.4s-v7.4s}, [x17]
        dc      cvac, x17
        add     x15, x15, #64
        add     x17, x17, #64
        subs    x11, x11, #1
        b.ne    1b
        dsb     sy
        ret

// void ga_lists(slot *x0): qsa_pass's lists are the slot's. Leaf, x9-x11
ga_lists:
        ldr     x9, [x0, #GAG_BL]
        ADR_L   x10, qsa_bl
        str     x9, [x10]
        ldp     x9, x10, [x0, #GAG_BM]
        ADR_L   x11, aq_st
        stp     x9, x10, [x11, #AQ_BM]
        ret

// uint64 ga_first(slot *x0, uint64 layer x1, uint64 m x2, uint64 pos0 x3, uint64
// b0 x4) -> x0: stages 1 and 2 of a group (as attn_h_pass's arguments), and the
// GPU is given its scores. 0: ga_fail
ga_first:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        ADR_L   x20, ga_st
        mov     x21, x2
        mrs     x22, cntvct_el0
        str     x19, [x20, #GA_SLOT]    // (the items')
        bl      ga_lists
        mov     x0, x1
        mov     x1, x2
        mov     x2, x3
        mov     x3, x4
        ADR_L   x4, ga_q_item
        bl      ah_pick
        ADR_L   x0, ga_ls_item
        mov     x1, x21
        bl      tp_for
        ldp     x9, x10, [x20, #GA_VB]  // asc.vasm's table
        add     x9, x9, x10, lsl #10    // (K behind V)
        ldp     x13, x11, [x19, #GAG_Q]
        ldr     x12, [x19, #GAG_S]
        stp     x12, x9, [sp, #48]
        stp     x11, x13, [sp, #64]
        ldr     x11, [x20, #GA_LS]
        lsr     x10, x10, #2            // blocks from a head to the next
        orr     x11, x11, x10, lsl #32
        ADR_L   x9, ah_ss
        ldr     x12, [x9]
        ADR_L   x9, ah_qs
        ldr     x9, [x9]
        orr     x12, x12, x9, lsl #32
        stp     x11, x12, [sp, #80]
        ldr     x11, =0x3C003C00        // 1.0 twice, the scale
        ADR_L   x9, tp_scale
        ldr     w9, [x9]
        orr     x11, x11, x9, lsl #32
        ldr     x12, =((1 << 32) | 7)
        stp     x11, x12, [sp, #96]
        mov     x0, x19
        mov     x1, x21
        add     x2, sp, #48
        mov     x3, #GAD_ASC
        bl      ga_go
        add     x9, x19, #GAG_AQ        // the group waits for its second half
        ADR_L   x10, aq_st
        bl      ga_copy
        mrs     x9, cntvct_el0
        sub     x9, x9, x22
        udiv    x9, x9, x21
        str     x9, [x20, #GA_CA]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// ga_copy: aq_st at x10 to x9. Leaf, x9-x12
ga_copy:
        mov     x11, #AQ_ST
1:      ldr     x12, [x10], #8
        str     x12, [x9], #8
        subs    x11, x11, #8
        b.ne    1b
        ret

// uint64 ga_second(slot *x0) -> x0: stages 4 and 5 of the slot's group, the sums
// of the tokens before AQ_K0 by a job of the GPU's. 0: ga_fail
ga_second:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        ADR_L   x20, ga_st
        ADR_L   x9, aq_st
        add     x10, x0, #GAG_AQ
        bl      ga_copy
        mov     x0, x19                 // its scores
        bl      ga_await
        cbz     x0, 9f
        bl      ga_split
        cbz     x0, 9f
        mrs     x22, cntvct_el0
        ldr     x9, [x19, #GAG_S]
        ADR_L   x10, ah_from
        str     x9, [x10]
        ADR_L   x0, ah_sm_item
        ADR_L   x21, aq_st
        ldr     x1, [x21, #AQ_M]
        lsl     x1, x1, #2              // (4 quads of heads)
        bl      tp_for
        ADR_L   x10, ah_from
        str     xzr, [x10]
        mrs     x9, cntvct_el0
        sub     x9, x9, x22
        ldr     x10, [x21, #AQ_M]
        udiv    x9, x9, x10
        str     x9, [x20, #GA_CB]
        ldr     x19, [x20, #GA_CUR]
        cbz     x19, 3f
        ldr     x9, [x20, #GA_NEXT]     // the set after it
        add     x9, x9, #1
        cmp     x9, #GA_SETS
        csel    x9, x9, xzr, lo
        str     x9, [x20, #GA_NEXT]
        ldr     x10, [x21, #AQ_B0]      // avl.vasm's table
        ldr     x11, [x20, #GA_OUT]
        add     x11, x11, x10, lsl #14
        ldr     x12, [x20, #GA_VB]
        stp     x11, x12, [sp, #48]
        ldp     x11, x12, [x19, #GAS_W]
        stp     x11, x12, [sp, #64]
        ldr     x11, [x19, #GAS_N]
        ldp     x12, x13, [x20, #GA_WQ]
        orr     x12, x13, x12, lsl #32
        stp     x11, x12, [sp, #80]
        ldr     x11, =((1 << 32) | 15)
        mov     x12, #32
        stp     x11, x12, [sp, #96]
        ldr     x1, [x21, #AQ_K0]
        ADR_L   x11, ga_tok             // whose outputs these are
        add     x11, x11, x10
        mov     x12, x1
        mov     w13, #1
2:      strb    w13, [x11], #1
        subs    x12, x12, #1
        b.ne    2b
        mov     x0, x19
        add     x2, sp, #48
        mov     x3, #GAD_AVL
        bl      ga_go
        cbz     x0, 9f
3:      ldr     x9, [x21, #AQ_K0]
        ldr     x10, [x21, #AQ_M]
        cmp     x9, x10
        b.hs    4f
        mrs     x22, cntvct_el0         // the others' by the threads
        ADR_L   x0, ah_vl_item
        mov     x1, #(2 * 4)            // (slices of 64 of a head's 256)
        bl      tp_for
        mov     x0, x22
        bl      ga_share
4:      mov     x0, #1
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// ga_q_item(token k x0 of the group): its q as f16 for the GPU, the lines
// transposed, and its query of the indexer (ah_iq)
ga_q_item:
        ADR_L   x9, aq_st
        ldr     x9, [x9, #AQ_B0]
        add     x9, x9, x0              // its row of the pass
        ADR_L   x10, ap_qsrc
        ldp     x1, x10, [x10]
        madd    x1, x9, x10, x1
        ADR_L   x9, ga_st
        ldr     x9, [x9, #GA_SLOT]
        ldr     x9, [x9, #GAG_Q]
        add     x9, x9, x0, lsl #13
        mov     x2, #(4096 / 32)
1:      ldp     q0, q4, [x1], #32
        ldp     q1, q5, [x1], #32
        ldp     q2, q6, [x1], #32
        ldp     q3, q7, [x1], #32
        fcvtn   v0.4h, v0.4s
        fcvtn   v1.4h, v1.4s
        fcvtn   v2.4h, v2.4s
        fcvtn   v3.4h, v3.4s
        fcvtn2  v0.8h, v4.4s
        fcvtn2  v1.8h, v5.4s
        fcvtn2  v2.8h, v6.4s
        fcvtn2  v3.8h, v7.4s
        st4     {v0.4s-v3.4s}, [x9]
        dc      cvac, x9
        add     x9, x9, #64
        subs    x2, x2, #1
        b.ne    1b
        dsb     sy
        b       ah_iq

// ga_ls_item(token k x0 of the group): the list of its blocks for asc.vasm: where
// the rows of each lie in the copy of K, its number among them; the last one
// again up to 16 blocks, a mark on the last 16. Leaf but for x30, which it saves
ga_ls_item:
        ADR_L   x8, ga_st
        ldr     x9, [x8, #GA_SLOT]
        ldr     x9, [x9, #GAG_L]
        ldr     x10, [x8, #GA_LS]
        madd    x1, x0, x10, x9
        mov     x6, x1
        ADR_L   x15, aq_st
        ldr     x3, [x15, #AQ_BM]       // the bits of its rows
        ldr     x9, [x15, #AQ_WS]
        mul     x9, x9, x0
        add     x3, x3, x9, lsl #3
        ldr     x4, [x15, #AQ_BL]
        ldr     x2, [x15, #AQ_NW]
        mov     w5, #0
1:      ldr     x9, [x3], #8
        cbz     x9, 3f
2:      rbit    x10, x9
        clz     x10, x10
        and     x10, x10, #~3
        mov     x11, #15
        lsl     x11, x11, x10
        bic     x9, x9, x11
        ldr     w7, [x4, x10]           // its first row (4 bits, 4 bytes a block)
        lsr     w7, w7, #2
        stp     w7, w5, [x1], #8
        add     w5, w5, #1
        cbnz    x9, 2b
3:      add     x4, x4, #64
        subs    x2, x2, #1
        b.ne    1b
        sub     w9, w5, #1
4:      tst     w5, #15
        b.eq    5f
        stp     w7, w9, [x1], #8
        add     w5, w5, #1
        b       4b
5:      mov     x10, x1
        mov     x11, #16
6:      ldr     w9, [x10, #-4]!
        orr     w9, w9, #(1 << 31)
        str     w9, [x10], #-4
        subs    x11, x11, #1
        b.ne    6b
        mov     x0, x6
        sub     x1, x1, x6
        b       gpu_cache_clean

// uint64 ga_split(void) -> x0: whose the sums of the group in aq_st are: AQ_K0,
// the GPU's first tokens, their weights in a set (GA_CUR), or none and all
// weights stay in place (ah_w). As many as end the pass first, counted from the
// end of its softmax on: the threads have the first stages of the tokens after
// the next group (GA_CA ticks each), the softmax of all after this one (GA_CB)
// and the sums that the GPU does not get, the GPU what it has under way and those
// tokens' scores. 0: ga_fail
ga_split:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, ga_st
        ADR_L   x20, aq_st
        str     xzr, [x19, #GA_CUR]
        ldr     x21, [x20, #AQ_M]
        mov     x0, x21
        bl      ga_blocks
        ldp     x9, x10, [x19, #GA_U]   // the group's: the GPU's ticks for the
        ldr     x11, [x19, #GA_S]       // sums, the threads', the GPU's for the
        mul     x9, x9, x0              // scores
        mul     x10, x10, x0
        mul     x11, x11, x0
        lsr     x9, x9, #10
        lsr     x10, x10, #10
        lsr     x11, x11, #10
        ldr     x12, [x19, #GA_PN]      // R: the tokens after it
        ldr     x13, [x20, #AQ_B0]
        sub     x12, x12, x13
        sub     x12, x12, x21
        ldp     x13, x14, [x19, #GA_CA] // R - the next group's, of which the
        mov     x15, #AH_G              // first stages are done
        subs    x15, x12, x15
        csel    x15, x15, xzr, hi
        mul     x13, x13, x21           // (CA m - s) of them
        sub     x13, x13, x11
        mul     x13, x13, x15
        mul     x14, x14, x21           // CB m
        madd    x13, x14, x12, x13
        add     x12, x12, x21           // m + R
        madd    x13, x10, x12, x13
        mrs     x15, cntvct_el0         // what the GPU has then
        add     x15, x15, x14
        ldr     x14, [x19, #GA_QEND]
        subs    x14, x14, x15
        csel    x14, x14, xzr, gt
        msub    x13, x14, x21, x13
        cmp     x13, #0
        b.le    5f
        add     x9, x9, x10
        add     x9, x9, #1
        udiv    x13, x13, x9            // of these the GPU's
        cmp     x13, x12
        csel    x13, x13, x12, lo
        mul     x13, x13, x21
        udiv    x22, x13, x12
        cmp     x22, #GA_MIN
        b.lo    5f
        sub     x9, x21, x22
        cmp     x9, #GA_MIN
        csel    x22, x22, x21, hs
        ldr     x9, [x19, #GA_NEXT]
        ADR_L   x10, ga_set
        add     x9, x10, x9, lsl #6
        .if     GAS_SZ != 64
        .error  "ga_set"
        .endif
        str     x9, [x19, #GA_CUR]
        mov     x0, x9
        bl      ga_await                // (its last job)
        cbz     x0, 7f
        ldr     x9, [x19, #GA_CUR]
        ldr     x10, [x9, #GAS_W]
        ldp     x11, x12, [x19, #GA_WQ]
        ADR_L   x9, ah_w
        stp     x10, x11, [x9]
        str     x12, [x9, #16]
        str     x22, [x20, #AQ_K0]
        b       6f
5:      bl      ga_place
6:      mov     x0, #1
7:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void ga_place(void): the weights where the scores are. Leaf.
ga_place:
        ADR_L   x9, ah_sc
        ldr     x10, [x9]
        ADR_L   x9, ah_qs
        ldr     x11, [x9]
        ADR_L   x9, ah_ss
        ldr     x12, [x9]
        ADR_L   x9, ah_w
        stp     x10, x11, [x9]
        str     x12, [x9, #16]
        ret

// uint64 ga_blocks(uint64 m x0) -> x0: the blocks of the group's first m tokens.
// Leaf, x0, x9-x11
ga_blocks:
        ADR_L   x9, aq_st + AQ_N
        mov     x10, x0
        mov     x0, #0
        cbz     x10, 2f
1:      ldr     x11, [x9], #8
        add     x11, x11, #3
        add     x0, x0, x11, lsr #2
        subs    x10, x10, #1
        b.ne    1b
2:      ret

// ga_quad: the end of ah_sm_item (token k x6, quad j x7) when GA_CUR is a set: if
// the token is one of the GPU's, its blocks' list for the quad, its norms, and the
// lines of both and of the weights cleaned. Leaf but for x30, which it saves.
ga_quad:
        ADR_L   x15, aq_st
        ldr     x9, [x15, #AQ_K0]
        cmp     x6, x9
        b.lo    1f
        ret
1:      stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x8, ga_st
        ldr     x14, [x8, #GA_CUR]
        ldp     x9, x10, [x8, #GA_WQ]
        mul     x10, x10, x6
        madd    x9, x9, x7, x10         // the quad's weights in the set
        ldp     x19, x12, [x14, #GAS_W]
        add     x19, x19, x9
        add     x20, x12, x9, lsr #3    // its list
        ADR_L   x9, ah_ss               // its flags
        ldr     x9, [x9]
        ADR_L   x10, ah_qs
        ldr     x10, [x10]
        mul     x9, x9, x6
        madd    x9, x10, x7, x9
        ADR_L   x5, ah_fl
        ldr     x5, [x5]
        add     x5, x5, x9, lsr #6
        ADR_L   x9, tp_gqa              // its head's rows, in blocks
        ldr     w9, [x9]
        lsr     x9, x9, #2
        udiv    x9, x7, x9
        ldr     x10, [x8, #GA_CAP]
        lsr     x10, x10, #2
        mul     x12, x9, x10
        ldp     x3, x9, [x15, #AQ_BM]   // the bits of the token's rows
        ldr     x9, [x15, #AQ_WS]
        mul     x9, x9, x6
        add     x3, x3, x9, lsl #3
        ldr     x4, [x15, #AQ_BL]
        ldr     x2, [x15, #AQ_NW]
        mov     x1, x20
2:      ldr     x9, [x3], #8
        cbz     x9, 4f
3:      rbit    x10, x9
        clz     x10, x10
        and     x10, x10, #~3
        mov     x11, #15
        lsl     x11, x11, x10
        bic     x9, x9, x11
        ldr     w10, [x4, x10]          // its first row (4 bits, 4 bytes a block)
        ldrb    w11, [x5], #1
        add     w10, w12, w10, lsr #2
        orr     w10, w10, w11, lsl #28
        str     w10, [x1], #4
        cbnz    x9, 3b
4:      add     x4, x4, #64
        subs    x2, x2, #1
        b.ne    2b
        ldr     w9, [x1, #-4]           // the last one
        orr     w9, w9, #(1 << 27)
        str     w9, [x1, #-4]
        ldr     x9, [x14, #GAS_N]
        add     x9, x9, x6, lsl #6
        add     x0, x9, x7, lsl #4
        str     q14, [x0]
        sub     x21, x1, x20            // 4 bytes a block, 32 of weights
        mov     x1, #16
        bl      gpu_cache_clean
        mov     x0, x20
        mov     x1, x21
        bl      gpu_cache_clean
        mov     x0, x19
        lsl     x1, x21, #3
        bl      gpu_cache_clean
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 ga_go(job *x0, uint64 m x1, const uint64 *fau x2, uint64 spd x3) -> x0:
// the GPU gets the job: the kernel with its SPD at spd in the descriptors' page,
// its table fau, for the first m tokens of the group in aq_st. 0: ga_fail
ga_go:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x3
        ADR_L   x22, ga_st
        ldr     x23, [x22, #GA_DESC]
        ldr     x0, [x19, #GAJ_I]
        add     x24, x23, #GAD_FAU
        add     x24, x24, x0, lsl #6
        .set    ga_o, 0
        .rept   GAD_FAUN / 2
        ldp     x9, x10, [x2, #ga_o]
        stp     x9, x10, [x24, #ga_o]
        .set    ga_o, ga_o + 16
        .endr
        bl      ga_stamps
        bl      gx_begin
        add     x0, x23, x21
        add     x1, x23, #GAD_TSD
        mov     x2, #GAD_FAUN
        orr     x2, x24, x2, lsl #56
        lsl     x3, x20, #1             // 2 workgroups a token
        bl      gx_emit
        bl      gx_end
        cbnz    x1, 8f
        str     x0, [x19, #GAJ_SEQ]
        mov     x0, x20
        bl      ga_blocks
        stp     x20, x0, [x19, #GAJ_M]
        ldr     x9, [x19, #GAJ_COST]    // when it will be done
        ldr     x9, [x22, x9]
        mul     x9, x9, x0
        mrs     x10, cntvct_el0
        ldr     x11, [x22, #GA_QEND]
        cmp     x11, x10
        csel    x11, x11, x10, hi
        add     x11, x11, x9, lsr #10
        str     x11, [x22, #GA_QEND]
        mov     x0, #1
        b       9f
8:      bl      ga_fail
        mov     x0, #0
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 *ga_stamps(uint64 i x0) -> x0 where the times of job i are (the CPU's
// address; the GPU's is as far from the event page's). Leaf.
ga_stamps:
        ADR_L   x9, gpu_st
        ldr     x9, [x9, #GS_EVT_CPU]
        add     x0, x9, x0, lsl #6
        add     x0, x0, #GA_STAMP
        ret

// void ga_share(uint64 t0 x0): the threads made the sums of the group's tokens
// from AQ_K0 on, from t0 on: their ticks a block. Leaf
ga_share:
        ADR_L   x12, aq_st
        ldr     x13, [x12, #AQ_K0]
        ldr     x14, [x12, #AQ_M]
        sub     x15, x14, x13
        cmp     x15, #(AH_G / 4)        // (few tokens pay for the whole union)
        b.lo    9f
        ADR_L   x8, ga_st
        mrs     x9, cntvct_el0
        sub     x9, x9, x0
        add     x12, x12, #AQ_N
        mov     x11, #0
3:      ldr     x10, [x12, x13, lsl #3]
        add     x10, x10, #3
        add     x11, x11, x10, lsr #2
        add     x13, x13, #1
        cmp     x13, x14
        b.lo    3b
        lsl     x9, x9, #10
        udiv    x9, x9, x11
        ldr     x10, [x8, #GA_V]
        add     x9, x9, x10
        lsr     x9, x9, #1
        str     x9, [x8, #GA_V]
9:      ret

// uint64 ga_await(job *x0) -> x0: 1 when it is done without an error, or was not
// under way: what a block took into its cost. 0: ga_fail
ga_await:
        ldr     x9, [x0, #GAJ_M]
        cbnz    x9, 1f
        mov     x0, #1
        ret
1:      stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        ldr     x20, [x19, #GAJ_SEQ]
        mov     x0, x20
        bl      gpu_sync_off
        ADR_L   x9, gpu_st
        ldr     x11, [x9, #GS_EVT_CACHED]
        ldr     x9, [x9, #GS_EVT_CPU]
        add     x21, x9, x0
        ADR_L   x9, gd_tpu
        ldr     x9, [x9]
        mov     x10, #GA_SPIN
        mul     x9, x9, x10
        mrs     x10, cntvct_el0
        add     x9, x9, x10
2:      cbz     x11, 21f                // (as gpu_wait reads it)
        dc      civac, x21
        dsb     sy
21:     ldr     w10, [x21]
        sub     w10, w10, w20
        tbz     w10, #31, 3f
        mrs     x10, cntvct_el0
        cmp     x10, x9
        b.hs    3f
        yield
        b       2b
3:      mov     x0, x20                 // it sleeps if there is need, and has the
        ldr     x1, =GA_WAIT_NS         // job's error
        bl      gpu_wait
        cbnz    x0, 8f
        ldr     x0, [x19, #GAJ_I]
        bl      ga_stamps
        mov     x21, x0
        mov     x1, #64
        bl      gpu_cache_inval
        ldp     x9, x13, [x21]          // times, cycles
        ldp     x10, x14, [x21, #16]
        ldr     x11, [x19, #GAJ_NB]
        str     xzr, [x19, #GAJ_M]
        subs    x9, x10, x9
        b.ls    4f
        ADR_L   x12, ga_cnt
        sub     x14, x14, x13
        ldp     x13, x15, [x12, #16]
        add     x13, x13, x9
        add     x15, x15, x14
        stp     x13, x15, [x12, #16]
        ADR_L   x12, ga_st
        ldr     x13, [x19, #GAJ_COST]
        lsl     x9, x9, #10
        udiv    x9, x9, x11
        ldr     x10, [x12, x13]
        add     x9, x9, x10
        lsr     x9, x9, #1
        str     x9, [x12, x13]
4:      mov     x0, #1
        b       9f
8:      bl      ga_fail
        mov     x0, #0
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void ga_fail(void): a job failed: the GPU takes no more, neither here nor of the
// experts
ga_fail:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, ga_st
        ldr     x10, [x9, #GA_ON]
        cbz     x10, 1f
        str     xzr, [x9, #GA_ON]
        mov     x0, #2
        ADR_L   x1, gam_fail
        bl      write_cstr
        bl      gd_stop
1:      ldp     x29, x30, [sp], #16
        ret

// uint64 ga_end(void) -> x0: the end of a pass's attention: the GPU's outputs in
// buf_batt. 0: ga_fail
ga_end:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, ga_set
        mov     x20, #GA_SETS
1:      mov     x0, x19
        bl      ga_await
        cbz     x0, 9f
        add     x19, x19, #GAS_SZ
        subs    x20, x20, #1
        b.ne    1b
        ADR_L   x9, ga_tok              // how many it made
        ADR_L   x10, ga_st
        ldr     x1, [x10, #GA_PN]
        mov     x10, x1
        mov     x11, #0
2:      ldrb    w12, [x9], #1
        add     x11, x11, x12
        subs    x10, x10, #1
        b.ne    2b
        ADR_L   x9, ga_cnt
        ldp     x12, x13, [x9]
        add     x12, x12, x11
        add     x13, x13, x1
        stp     x12, x13, [x9]
        cbz     x11, 3f
        ADR_L   x0, ga_out_item
        bl      tp_for
3:      mov     x0, #1
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ga_out_item(token k x0 of the pass): its outputs into buf_batt, if the GPU made
// them. Leaf.
ga_out_item:
        ADR_L   x9, ga_tok
        ldrb    w9, [x9, x0]
        cbz     w9, 9f
        ADR_L   x9, ga_st
        ldr     x9, [x9, #GA_OUT]
        add     x9, x9, x0, lsl #14
        ADR_L   x10, g_ctx
        ldr     x10, [x10, #CTX_BUF_BATT]
        add     x10, x10, x0, lsl #14
        mov     x11, #(16384 / 64)
        mov     x12, x9
        dsb     sy
1:      dc      civac, x12
        add     x12, x12, #64
        subs    x11, x11, #1
        b.ne    1b
        dsb     sy
        mov     x11, #(16384 / 64)
2:      ldp     q0, q1, [x9], #32
        ldp     q2, q3, [x9], #32
        stp     q0, q1, [x10], #32
        stp     q2, q3, [x10], #32
        subs    x11, x11, #1
        b.ne    2b
9:      ret

// void ga_report(void): after a prompt, a line about the GPU's part in its
// attention, if it had one
ga_report:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x19, ga_cnt
        ldp     x9, x10, [x19, #8]
        cbz     x9, 9f
        cbz     x10, 9f
        mov     x0, #2
        ADR_L   x1, gam_r0
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19, #8]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gam_r1
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gam_r2
        bl      write_cstr
        ldr     x0, [x19, #16]
        bl      gd_put_ms
        mov     x0, #2
        ADR_L   x1, gam_r3
        bl      write_cstr
        ldp     x10, x11, [x19, #16]    // cycles a us
        ADR_L   x9, gd_tpu
        ldr     x9, [x9]
        mul     x11, x11, x9
        udiv    x1, x11, x10
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gam_r4
        bl      write_cstr
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .section .rodata
gan_avl: .asciz "avl"
gan_avl_n: .asciz "meta outputs"
gan_asc: .asciz "asc"
gan_asc_n: .asciz "meta heads"
gan_wpt: .asciz "meta warps_per_token"
gam_off:
        .asciz "[asm-llm] gpu    : no kernel (avl, asc) or no memory for the attention: it stays on the threads\n"
gam_r0: .asciz  "[asm-llm] gpu    : the attention's scores of "
gam_r1: .asciz  " tokens (each layer's), its sums of "
gam_r2: .asciz  ", busy "
gam_r3: .asciz  " ms ("
gam_r4: .asciz  " MHz)\n"
gam_fail:
        .asciz "[asm-llm] gpu    : a job of the attention failed: the GPU takes no more\n"

        .data
        .balign 8
        .equ GA_ON,     0               // 1: the GPU may be used
        .equ GA_SLOT,   8               // the slot whose group is at stage 1 or 2
        .equ GA_END,    16              // the run's end, the layer whose rows the
        .equ GA_LAY,    24              // copy has + 1 (0: none), its passes use the
        .equ GA_OK,     32              // GPU, rows that are there
        .equ GA_VR,     40
        .equ GA_VB,     48              // the copy: V, then K, rows of a head in it
        .equ GA_CAP,    56
        .equ GA_OUT,    64              // the outputs of a pass, the descriptors
        .equ GA_DESC,   72
        .equ GA_WQ,     80              // bytes of a quad's weights in a set, of a
        .equ GA_WT,     88              // token's
        .equ GA_LS,     96              // of a token's list for its scores
        .equ GA_PN,     104             // the pass's tokens
        .equ GA_NEXT,   112             // the next set; the one of the group under
        .equ GA_CUR,    120             // way, 0: none
        .equ GA_QEND,   128             // when the GPU is done with what it has
        .equ GA_U,      136             // ticks << 10 for a block's sums: the GPU's,
        .equ GA_V,      144             // the threads'; for its scores
        .equ GA_S,      152
        .equ GA_CA,     160             // the threads' ticks for a token's stages 1
        .equ GA_CB,     168             // and 2, for its softmax (the group before)
        .global ga_cur
        .set    ga_cur, ga_st + GA_CUR
ga_st:  .skip   GA_U
        .quad   GA_U0, GA_V0, GA_S0, GA_V0 / 1024 * 128, GA_V0 / 1024 * 128

        .bss
        .balign 8
ga_can: .skip   8                       // 1: the kernels are there
ga_cnt: .skip   32                      // the prompt's tokens (of each layer) whose sums
                                        // the GPU made, whose scores; its ticks, cycles
ga_set: .skip   GA_SETS * GAS_SZ
ga_slot: .skip  2 * GAG_SZ
ga_cpj: .skip   24
ga_tok: .skip   NPU_BATCH + 8           // u8 a token of the pass: 1: outputs in GA_OUT
