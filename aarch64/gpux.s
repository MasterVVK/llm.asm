// ============================================================================
// gpux.s — the prompt's experts on the RK3588's Mali-G610 (--gpu), beside the
// threads' (the plan: GPU-DESIGN.md; the kernels' interface: shaders/KERNELS.md)
//
// gpux_init (after tp_init) opens one GPU context for the run (gpu.s: one
// compute queue group and its queue), allocates GPU memory for a weight ring
// of two slots and the buffers of a batch of pair slots, loads the kernels of
// --gpu-kernels (mm_q4k_gu, mm_q4k_dn, mm_q5k_dn, their scatter forms
// mm_q4k_dn_sc and mm_q5k_dn_sc, swq8; each checked against its .meta) and
// starts the GPU thread and its helpers, each on a CPU of its own
// (--gpu-cpus; by default cpu0-2 where the pool leaves them). Per layer of the
// prompt, moe_layer_batch calls gpux_select after its counting sort: the
// experts with the most tokens go to the GPU until gx_share percent of the
// layer's pairs, in batches whose tiles fit a slot, and the job goes to the
// GPU thread. With its helpers it makes batch 0's G4K / G5K tiles (gxtile.s)
// from the CPU's repacked rows into slot 0 while the pool writes the pairs'
// quantized rows (moe_q8_item's, in groups of 4 slots with their scale
// tables, each expert's slots padded to a multiple of 4). Then, per batch,
// one submission: gate/up (mm_q4k_gu), SwiGLU and its quantization (swq8),
// down (mm_q*_dn_sc) writing each pair's output into buf_my[t][j] itself
// (buf_my's rows of the prompt imported into the GPU's address space, kept
// for the prompt); meanwhile the threads make the next batch's tiles in the
// other slot and drop the previous batch's output rows from the CPUs' caches.
// Without swq8 (or with --gpu-swiglu-cpu) SwiGLU runs on the threads between
// a gate/up and a down submission. Without the scatter kernels or the import
// (or with --gpu-merge) down writes gx_out, and the pool copies the outputs
// into buf_my after the wait (gx_merge_item).
// The pool runs the other experts meanwhile; moe_layer_batch then waits
// (gpux_wait), and moe_acc_item adds every buf_my[t][j] in the order of
// choice, as without the GPU.
//
// The GPU is not coherent with the CPUs' caches. Memory the GPU reads (tiles,
// rows, work lists, the row table) is cleaned to the point of coherency by
// the core that wrote it (DC CVAC, DSB) before the release that leads to the
// dispatch. No line of memory the GPU writes is dirty in a CPU's cache while
// it does: gx_gu and gx_out are never written by a CPU, and the rows of
// buf_my that the GPU's pairs own (CPUs write them in other layers: the CPU's
// pairs, a second pass) are cleaned by the rows job before the dispatch.
// After the GPU's completion their readers clean and invalidate them (DC
// CIVAC: with no dirty line, that only drops stale ones) before any load.
//
// Without the kernels (gx_kernel = 0) a dispatch is an empty job: the GPU
// writes nothing, and moe_layer_batch runs the GPU's experts on the threads
// after the others, so the logits are the CPU path's bit for bit while the
// rest runs. A failed dispatch does the same for its layer and turns the GPU
// off for the rest of the run (the threads end, the context closes).
// gpux_close at the end of the run does that too.
// ============================================================================
        .include "constants.s"
        .include "gpu_defs.s"

        .equ GX_SLOT_BYTES,   (32 << 20)        // a slot of the weight ring
        .ifndef GX_SLOTS_MAX                    // (tests: --defsym for small batches)
        .equ GX_SLOTS_MAX,    1024              // pair slots a batch (padded)
        .endif
        .ifndef GX_LAYER_SLOTS
        .equ GX_LAYER_SLOTS,  8192              // pair slots a layer (its rows, outputs)
        .endif
        .ifndef GX_TILE_CHUNK
        .equ GX_TILE_CHUNK,   (256 << 10)       // tile bytes an item of the threads makes
        .endif
        .equ GX_MAX_BATCH,    16                // batches a layer
        .equ GX_EXP_MAX,      128               // experts a batch (1024 / 8)
        .equ GX_MIN_TOKENS,   8                 // fewer: the expert stays on the CPU
        .equ GX_SHARE_DEF,    50                // % of a layer's pairs (--gpu-share)
        .equ GX_THREADS_MAX,  8                 // the GPU thread and its helpers
        .equ GX_SEGS_MAX,     4                 // segments of a job of the threads
        .equ GX_IMPORT_MAX,   (1 << 30)         // bytes of buf_my imported at most
        .equ GX_STACK,        65536
        .equ GX_WAIT_NS,      2000000000
        .equ GX_TASK,         4                 // task increment: Mesa's rule at
        .equ GX_WG,           64                // .regs 64 for workgroups of 64
        .equ GX_KERNEL_MAX,   65536             // bytes of a kernel's code
        .equ GX_META_MAX,     4096
        .equ GXK_GU,          0                 // a dispatch's kind (FAU table):
        .equ GXK_DN,          1                 // gate/up, down, swq8; for the
        .equ GXK_SW,          2                 // tiles, the part of a slot
        .equ GXB_GU,          1                 // gx_submit: its dispatches
        .equ GXB_SW,          2
        .equ GXB_DN,          4
        .equ GX_OK,           0                 // gx_status: the outputs are in buf_my
        .equ GX_STUB,         1                 // no kernels: the GPU wrote nothing
        .equ GX_FAIL,         2                 // a dispatch failed
        // gx_mem / gx_size: the GPU memory, in this order
        .equ GXM_RING,        0                 // 2 slots of tiles
        .equ GXM_ACT,         1                 // gate/up's rows of the layer: groups of
                                                // 4 slots, 6 dim
        .equ GXM_GU,          2                 // a batch's [slots][2 exp_dim] f32
        .equ GXM_DN,          3                 // a batch's down rows: groups of 4, 6 exp_dim
        .equ GXM_OUT,         4                 // the layer's [slots][dim] f32 (merge)
        .equ GXM_WGU,         5                 // the work lists, 16 bytes an entry
        .equ GXM_WDN,         6
        .equ GXM_ROWS,        7                 // the layer's row table (scatter): u32
        .equ GXM_DESC,        8                 // TSD, SPDs, FAU tables (uncached)
        .equ GXM_N,           9
        // the descriptor page
        .equ GXD_TSD,         0x000
        .equ GXD_SPD,         0x040             // + 0x40 per kernel
        .equ GXD_FAU,         0x200             // + 0x80 per kind: 16 entries
        // the kernels
        .equ GXN_GU,          0                 // mm_q4k_gu: G4K, K = dim
        .equ GXN_DN4,         1                 // mm_q4k_dn: G4K, K = exp_dim
        .equ GXN_DN5,         2                 // mm_q5k_dn: G5K, K = exp_dim
        .equ GXN_DN4S,        3                 // mm_q4k_dn_sc: the same into buf_my
        .equ GXN_DN5S,        4                 // mm_q5k_dn_sc
        .equ GXN_SW,          5                 // swq8: E = exp_dim
        .equ GXN_N,           6
        // gx_bx: per expert of the batch: first slot, real slots, slots, its
        // first pair in buf_mgrp's list (u32 each)
        .equ BX_FIRST,        0
        .equ BX_N,            4
        .equ BX_NP,           8
        .equ BX_P0,           12
        .equ BX_SZ,           16
        // gx_st: counts of the prompt (gpux_report)
        .equ GXS_L,           0                 // layers with GPU experts
        .equ GXS_E,           8                 // experts
        .equ GXS_P,           16                // pairs
        .equ GXS_B,           24                // batches
        .equ GXS_SWB,         32                // of them with SwiGLU on the GPU
        .equ GXS_SCB,         40                // with the outputs into buf_my
        .equ GXS_BYTES,       48                // tile bytes made
        .equ GXS_COPY,        56                // ns making them (the threads' sum)
        .equ GXS_PAR,         64                // ns of the GPU thread in jobs of the threads
        .equ GXS_RBYTES,      72                // bytes of the rows written
        .equ GXS_ROWS,        80                // ns of the rows' job (the pool)
        .equ GXS_SILU,        88                // ns of SwiGLU on the threads (sum)
        .equ GXS_QUANT,       96                // ns of its quantization, tables, padding
        .equ GXS_INV,         104               // ns dropping outputs from the caches (sum)
        .equ GXS_GPU,         112               // ns waiting for the GPU (the GPU thread)
        .equ GXS_MBYTES,      120               // bytes of outputs merged into buf_my
        .equ GXS_MERGE,       128               // ns of the merge (the pool)
        .equ GXS_CPU,         136               // ns of the threads' experts (the main thread)
        .equ GXS_WAIT,        144               // ns the main thread waited for the GPU thread
        .equ GXS_N,           19
        // gx_ly: the layer's counts of the GPU thread and its helpers
        .equ GXY_BYTES,       0                 // tile bytes
        .equ GXY_COPY,        8                 // ns making tiles (sum)
        .equ GXY_PAR,         16                // ns in jobs of the threads
        .equ GXY_SILU,        24                // ns of SwiGLU (sum)
        .equ GXY_QUANT,       32                // ns of its quantization (sum)
        .equ GXY_INV,         40                // ns dropping outputs from the caches
        .equ GXY_GPU,         48                // ns waiting for the GPU
        .equ GXY_N,           7

        .text
        .global gpux_init, gpux_select, gpux_wait, gpux_report, gpux_close
        .global gx_on, gx_share, gx_sel, gx_kdir, gx_verbose, gx_parse_cpus
        .global gpux_check, gx_check, gx_nosw, gx_nosc

// void gpux_init(void): --gpu, after tp_init: the context, the GPU memory, the
// kernels and the threads, then gx_on = 1; on any failure a message and the
// CPU alone
gpux_init:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        ldr     x9, [x19, #CTX_IS_MOE]
        cbnz    x9, 1f
        ADR_L   x0, gxm_nomoe
        bl      gx_msg
        b       .Lgi_ret
1:      ADR_L   x9, g_mm_delta                  // the GPU's tiles come from the
        ldr     x9, [x9]                        // CPU's 4-row repack
        cbnz    x9, 11f
        ADR_L   x0, gxm_norepack
        bl      gx_msg
        b       .Lgi_ret
11:     ldr     x20, [x19, #CTX_DIM]
        ldr     x21, [x19, #CTX_EXP_DIM]
        tst     x20, #63                        // tiles of 64 rows: dim and
        b.ne    12f                             // 2 exp_dim
        tst     x21, #31
        b.eq    13f
12:     ADR_L   x0, gxm_dims
        bl      gx_msg
        b       .Lgi_ret
13:     add     x9, x20, x20, lsr #2            // rows of x, of SwiGLU: dim, exp_dim
        add     x10, x21, x21, lsr #2           // int8 and their f32 scales, sums
        ADR_L   x11, gx_act_row
        stp     x9, x10, [x11]                  // gx_act_row, gx_dn_row
        ADR_L   x22, gx_size                    // the sizes, whole pages
        ldr     x9, =(2 * GX_SLOT_BYTES)
        str     x9, [x22, #(8 * GXM_RING)]
        mov     x10, #(GX_LAYER_SLOTS / 4)      // the layer's rows: groups of 4
        add     x9, x20, x20, lsl #1            // slots, 6 dim a group
        lsl     x9, x9, #1
        mul     x9, x9, x10
        str     x9, [x22, #(8 * GXM_ACT)]
        mov     x10, #GX_LAYER_SLOTS            // its outputs: dim f32 a slot
        lsl     x9, x20, #2
        mul     x9, x9, x10
        str     x9, [x22, #(8 * GXM_OUT)]
        mov     x10, #(GX_SLOTS_MAX / 4)        // a batch's down rows: 6 exp_dim
        add     x9, x21, x21, lsl #1            // a group
        lsl     x9, x9, #1
        mul     x9, x9, x10
        str     x9, [x22, #(8 * GXM_DN)]
        mov     x10, #GX_SLOTS_MAX
        lsl     x9, x21, #3                     // its gate/up outputs: 2 exp_dim
        mul     x9, x9, x10                     // f32 a slot
        str     x9, [x22, #(8 * GXM_GU)]
        mov     x10, #(GX_SLOTS_MAX / 4)        // an entry per warp: per tile and
        lsr     x9, x21, #5                     // group of 4 slots; gate/up has
        mul     x9, x9, x10                     // 2 exp_dim / 64 tiles
        add     x9, x9, #3                      // (and the padding of the last
        lsl     x9, x9, #4                      // workgroup)
        str     x9, [x22, #(8 * GXM_WGU)]
        lsr     x9, x20, #6                     // down: dim / 64 tiles
        mul     x9, x9, x10
        add     x9, x9, #3
        lsl     x9, x9, #4
        str     x9, [x22, #(8 * GXM_WDN)]
        ldr     x9, =(4 * GX_LAYER_SLOTS)       // the row table: a u32 a slot
        str     x9, [x22, #(8 * GXM_ROWS)]
        mov     x9, #4096
        str     x9, [x22, #(8 * GXM_DESC)]
        ldr     x23, =(4096 + CS_RING_SIZE + GXN_N * (GX_KERNEL_MAX + 4096)) // with
        mov     x24, #0                         // the sync page, the ring, the code
2:      ldr     x9, [x22, x24, lsl #3]
        add     x9, x9, #4095
        and     x9, x9, #~4095
        str     x9, [x22, x24, lsl #3]
        add     x23, x23, x9
        add     x24, x24, #1
        cmp     x24, #GXM_N
        b.lo    2b
        ADR_L   x9, gpu_alloc_limit
        str     x23, [x9]
        bl      gpu_open
        tbnz    x0, #63, .Lgi_fail
        bl      gpu_queue_init
        tbnz    x0, #63, .Lgi_fail
        mov     x24, #0                         // CPU-cached (the CPU writes them at
3:      ldr     x0, [x22, x24, lsl #3]          // its speed, then DC CVAC), the
        ldr     x1, =GMEM_DATA_CACHED           // descriptors uncached; SAME_VA: the
        cmp     x24, #GXM_DESC                  // CPU address is the GPU's
        ldr     x9, =GMEM_DATA
        csel    x1, x9, x1, eq
        bl      gpu_alloc
        cbz     x0, .Lgi_fail
        ADR_L   x9, gx_mem
        str     x0, [x9, x24, lsl #3]
        add     x24, x24, #1
        cmp     x24, #GXM_N
        b.lo    3b
        ADR_L   x9, gx_mem                      // TSD: no TLS, no workgroup memory
        ldr     x9, [x9, #(8 * GXM_DESC)]
        mov     x10, #0x1F
        lsl     x10, x10, #32
        mov     x11, #0x10000000
        lsl     x11, x11, #32
        stp     x10, x11, [x9, #GXD_TSD]
        bl      gx_load_kernels                 // gx_kernel = 1 with mm_q4k_gu
        bl      gx_pick_cpus                    // gx_tcpu[0 .. gx_nt)
        mov     x0, #GX_STACK                   // the GPU thread
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    .Lgi_fail
        add     x1, x0, #GX_STACK
        ldr     x0, =CLONE_THREAD_FLAGS
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_clone
        svc     #0
        cbz     x0, gx_thread                   // the child, on its own stack
        tbnz    x0, #63, .Lgi_fail
        ADR_L   x9, gx_tid
        str     x0, [x9]
        ADR_L   x9, gx_tcpu                     // it has this thread's one-CPU mask:
        ldrb    w1, [x9]                        // to its own CPU now (as tp_init)
        bl      tp_pin
        mov     x25, #1                         // its helpers: thread h on gx_tcpu[h]
4:      ADR_L   x9, gx_nt
        ldr     x9, [x9]
        cmp     x25, x9
        b.hs    5f
        mov     x0, #GX_STACK
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    5f                              // fewer helpers then
        add     x1, x0, #GX_STACK
        ADR_L   x9, gx_tcpu
        ldrb    w26, [x9, x25]
        ldr     x0, =CLONE_THREAD_FLAGS
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_clone
        svc     #0
        cbz     x0, gx_helper                   // the child: x25 its number, x26 its CPU
        tbnz    x0, #63, 5f
        mov     x1, x26
        bl      tp_pin
        add     x25, x25, #1
        b       4b
5:      ADR_L   x9, gx_nt                       // the threads that run
        str     x25, [x9]
        sub     x9, x25, #1
        ADR_L   x10, gx_nhelp
        str     x9, [x10]
        mov     x0, #1
        ADR_L   x9, gx_up
        str     x0, [x9]
        ADR_L   x9, gx_on
        str     x0, [x9]
        mov     x0, #2                          // threads on CPU c (A55|A76) ..,
        ADR_L   x1, gxm_cpu                     // their own | some shared with the
        bl      write_cstr                      // pool; ring, buffers, share, kernels
        mov     x23, #0
        mov     x24, #0                         // 1: one is the pool's
6:      ADR_L   x9, gx_nt
        ldr     x9, [x9]
        cmp     x23, x9
        b.hs    7f
        ADR_L   x9, gx_tcpu
        ldrb    w27, [x9, x23]
        ADR_L   x9, tp_n_threads
        ldr     x9, [x9]
        cmp     x27, x9
        csinc   x24, x24, xzr, hs
        mov     x0, #2
        ADR_L   x1, gxm_sp
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, tp_cpu_list
        ldrb    w1, [x9, x27]
        bl      write_u64
        mov     x0, #2
        ADR_L   x9, tp_big_count
        ldr     x9, [x9]
        cmp     x27, x9
        ADR_L   x1, gxm_a76
        ADR_L   x10, gxm_a55
        csel    x1, x1, x10, lo
        bl      write_cstr
        add     x23, x23, #1
        b       6b
7:      mov     x0, #2
        ADR_L   x1, gxm_own
        ADR_L   x10, gxm_shared
        cmp     x24, #0
        csel    x1, x1, x10, eq
        bl      write_cstr
        mov     x0, #2
        mov     x1, #0
        mov     x9, #GXM_ACT
71:     ldr     x10, [x22, x9, lsl #3]
        add     x1, x1, x10
        add     x9, x9, #1
        cmp     x9, #GXM_N
        b.lo    71b
        lsr     x1, x1, #10
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxm_kib
        bl      write_cstr
        mov     x0, #2
        mov     x1, #GX_SLOTS_MAX
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxm_slots
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_share
        ldr     x1, [x9]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxm_share
        bl      write_cstr
        ADR_L   x9, gx_kernel
        ldr     x9, [x9]
        cbz     x9, 8f
        mov     x0, #2                          // kernels from DIR: those loaded,
        ADR_L   x1, gxm_kfrom                   // then where SwiGLU and the outputs
        bl      write_cstr                      // go
        mov     x0, #2
        ADR_L   x1, gx_kdir
        ldr     x1, [x1]
        bl      write_cstr
        mov     x24, #0
72:     ADR_L   x9, gx_kgpu
        ldr     x9, [x9, x24, lsl #3]
        cbz     x9, 73f
        mov     x0, #2
        ADR_L   x1, gxm_sp
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, gx_knames
        ldr     x1, [x1, x24, lsl #3]
        bl      write_cstr
73:     add     x24, x24, #1
        cmp     x24, #GXN_N
        b.lo    72b
        ADR_L   x9, gx_kgpu
        ldr     x10, [x9, #(8 * GXN_SW)]
        ADR_L   x11, gx_nosw
        ldr     x11, [x11]
        cmp     x10, #0
        ccmp    x11, #0, #0, ne
        ADR_L   x1, gxm_swg
        ADR_L   x10, gxm_swc
        csel    x1, x1, x10, eq
        mov     x0, #2
        bl      write_cstr
        ADR_L   x9, gx_kgpu
        ldr     x10, [x9, #(8 * GXN_DN4S)]
        ldr     x11, [x9, #(8 * GXN_DN5S)]
        orr     x10, x10, x11
        ADR_L   x11, gx_nosc
        ldr     x11, [x11]
        cmp     x10, #0
        ccmp    x11, #0, #0, ne
        ADR_L   x0, gxm_scg
        ADR_L   x10, gxm_scm
        csel    x0, x0, x10, eq
        bl      gx_msg
        b       .Lgi_ret
8:      ADR_L   x0, gxm_stub
        bl      gx_msg
        b       .Lgi_ret
.Lgi_fail:
        bl      gpu_close                       // whatever was made
        ADR_L   x0, gxm_off
        bl      gx_msg
.Lgi_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void gx_pick_cpus(void): gx_tcpu[0 .. gx_nt) = the tp_cpu_list indices of
// the CPUs of the GPU thread (the first) and its helpers: those of --gpu-cpus
// that the taskset mask has; else cpu0, cpu1, cpu2 where the mask has them
// and the pool leaves them (the A55 of the RK3588 when the pool runs on the
// A76); else the first CPU the pool leaves, or the last one, shared
gx_pick_cpus:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, #0                         // the CPUs taken
        ADR_L   x9, gx_ncpus_req
        ldr     x20, [x9]
        cbz     x20, 5f
        mov     x21, #0
1:      cmp     x21, x20
        b.hs    4f
        ADR_L   x9, gx_cpus_req
        ldrb    w22, [x9, x21]
        mov     x0, x22
        bl      gx_cpu_index
        tbnz    x0, #63, 3f
        ADR_L   x10, gx_tcpu                    // once each
        mov     x9, #0
2:      cmp     x9, x19
        b.hs    21f
        ldrb    w11, [x10, x9]
        cmp     x11, x0
        b.eq    31f
        add     x9, x9, #1
        b       2b
21:     strb    w0, [x10, x19]
        add     x19, x19, #1
        b       31f
3:      mov     x0, #2                          // not in the taskset mask
        ADR_L   x1, gxm_nocpu
        bl      write_cstr
        mov     x0, #2
        mov     x1, x22
        bl      write_u64
        ADR_L   x0, gxm_nocpu2
        bl      gx_msg
31:     add     x21, x21, #1
        b       1b
4:      cbnz    x19, 9f
        ADR_L   x0, gxm_nocpus
        bl      gx_msg
5:      mov     x21, #0                         // cpu0-2, those the pool leaves
6:      cmp     x21, #3
        b.hs    7f
        mov     x0, x21
        bl      gx_cpu_index
        tbnz    x0, #63, 61f
        ADR_L   x9, tp_n_threads
        ldr     x9, [x9]
        cmp     x0, x9
        b.lo    61f
        ADR_L   x10, gx_tcpu
        strb    w0, [x10, x19]
        add     x19, x19, #1
61:     add     x21, x21, #1
        b       6b
7:      cbnz    x19, 9f
        ADR_L   x9, tp_n_threads                // the first the pool leaves, else
        ldr     x10, [x9]                       // the last (shared)
        ADR_L   x9, tp_cpu_count
        ldr     x11, [x9]
        sub     x12, x11, #1
        cmp     x10, x11
        csel    x0, x10, x12, lo
        cmp     x11, #0
        csel    x0, x0, xzr, ne
        ADR_L   x10, gx_tcpu
        strb    w0, [x10]
        mov     x19, #1
9:      ADR_L   x9, gx_nt
        str     x19, [x9]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// int64 gx_cpu_index(uint64 cpu x0) -> its index in tp_cpu_list, or -1. Leaf.
gx_cpu_index:
        ADR_L   x9, tp_cpu_count
        ldr     x10, [x9]
        ADR_L   x11, tp_cpu_list
        mov     x12, #0
1:      cmp     x12, x10
        b.hs    2f
        ldrb    w13, [x11, x12]
        cmp     x13, x0
        b.eq    3f
        add     x12, x12, #1
        b       1b
2:      mov     x0, #-1
        ret
3:      mov     x0, x12
        ret

// uint64 gx_parse_cpus(const char *s x0) -> 1 if s is a list of CPUs (N or
// N-M, comma-separated, at most GX_THREADS_MAX of them, each below 256):
// gx_cpus_req, gx_ncpus_req; else 0 (main.s: --gpu-cpus, --gpu-cpu). Leaf.
gx_parse_cpus:
        ADR_L   x10, gx_cpus_req
        mov     x9, #0                          // the CPUs so far
        mov     x15, #10
1:      mov     x11, #0                         // a number
        mov     x12, #0                         // its digits
2:      ldrb    w13, [x0]
        sub     w14, w13, #'0'
        cmp     w14, #9
        b.hi    3f
        madd    x11, x11, x15, x14
        add     x12, x12, #1
        add     x0, x0, #1
        cmp     x11, #255
        b.hi    9f
        b       2b
3:      cbz     x12, 9f
        cmp     w13, #'-'                       // a range N-M
        b.ne    5f
        add     x0, x0, #1
        mov     x16, x11
        mov     x11, #0
        mov     x12, #0
4:      ldrb    w13, [x0]
        sub     w14, w13, #'0'
        cmp     w14, #9
        b.hi    41f
        madd    x11, x11, x15, x14
        add     x12, x12, #1
        add     x0, x0, #1
        cmp     x11, #255
        b.hi    9f
        b       4b
41:     cbz     x12, 9f
        cmp     x11, x16
        b.lo    9f
42:     cmp     x9, #GX_THREADS_MAX
        b.hs    9f
        strb    w16, [x10, x9]
        add     x9, x9, #1
        cmp     x16, x11
        add     x16, x16, #1
        b.lo    42b
        b       6f
5:      cmp     x9, #GX_THREADS_MAX
        b.hs    9f
        strb    w11, [x10, x9]
        add     x9, x9, #1
6:      ldrb    w13, [x0]
        cbz     w13, 7f
        cmp     w13, #','
        b.ne    9f
        add     x0, x0, #1
        b       1b
7:      ADR_L   x10, gx_ncpus_req
        str     x9, [x10]
        mov     x0, #1
        ret
9:      mov     x0, #0
        ret

// void gx_load_kernels(void): each kernel of gx_knames whose DIR/NAME.meta
// fits this model (gx_load_kernel) is loaded from DIR/NAME.bin into
// executable memory, its SPD written (spd_word0, preload_mask of the meta);
// gx_kernel = 1 if mm_q4k_gu is, else none is kept (a message). A missing
// down kernel keeps its layers on the CPU, a missing scatter form the merge,
// a missing swq8 SwiGLU on the threads. DIR: gx_kdir.
gx_load_kernels:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, #0
1:      cmp     x19, #GXN_N
        b.hs    5f
        mov     x0, x19
        bl      gx_load_kernel
        cbnz    x0, 4f
        cbz     x19, 6f                         // no gate/up kernel: none
        mov     x0, #2
        ADR_L   x1, gxm_knone
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, gx_pathbuf
        bl      write_cstr
        ADR_L   x0, gxm_nl
        bl      gx_msg
4:      add     x19, x19, #1
        b       1b
5:      ADR_L   x9, gx_kernel
        mov     x10, #1
        str     x10, [x9]
        b       9f
6:      mov     x0, #2
        ADR_L   x1, gxm_knone
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, gx_pathbuf
        bl      write_cstr
        ADR_L   x0, gxm_nl
        bl      gx_msg
        ADR_L   x9, gx_kgpu
        str     xzr, [x9]
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 gx_load_kernel(uint64 i x0) -> 1 if kernel i is loaded (gx_kgpu[i]
// its code's GPU address, its SPD at GXD_SPD + 0x40 i), else 0 (gx_pathbuf:
// the file at fault). A matmul's meta must say its type, its K (dim for
// gate/up, exp_dim for down), a work-list entry per warp and its output
// (scatter for the _sc forms; slots, or nothing, for the others); swq8's its
// E (exp_dim) and its threads a slot (gx_sw_tps).
gx_load_kernel:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        ADR_L   x9, gx_knames
        ldr     x0, [x9, x19, lsl #3]
        ADR_L   x1, gxs_meta
        bl      gx_path
        ADR_L   x0, gx_pathbuf                  // the meta, NUL-terminated
        bl      sys_open_ro
        tbnz    x0, #63, 8f
        mov     x20, x0
        ADR_L   x1, gx_meta
        mov     x2, #(GX_META_MAX - 1)
        bl      sys_read_all
        mov     x21, x0
        mov     x0, x20
        bl      sys_close
        cbz     x21, 8f
        tbnz    x21, #63, 8f
        ADR_L   x9, gx_meta
        strb    wzr, [x9, x21]
        cmp     x19, #GXN_SW
        b.ne    1f
        ADR_L   x0, gxs_me                      // swq8: its E, exp_dim
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_EXP_DIM]
        cmp     x0, x10
        b.ne    8f
        ADR_L   x0, gxs_mtps                    // its threads a slot
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        cbz     x0, 8f
        ADR_L   x9, gx_sw_tps
        str     x0, [x9]
        b       3f
1:      ADR_L   x0, gxs_mtype                   // a matmul: its type
        bl      gx_meta_find
        cbz     x0, 8f
        ADR_L   x9, gx_ktypes
        ldr     x1, [x9, x19, lsl #3]
        bl      gx_word_is
        cbz     x0, 8f
        ADR_L   x0, gxs_mwork                   // a work-list entry per warp
        bl      gx_meta_find
        cbz     x0, 8f
        ADR_L   x1, gxs_warp
        bl      gx_word_is
        cbz     x0, 8f
        ADR_L   x0, gxs_mk                      // its K: dim, else exp_dim
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        ldr     x11, [x9, #CTX_EXP_DIM]
        cmp     x19, #GXN_GU
        csel    x10, x10, x11, eq
        cmp     x0, x10
        b.ne    8f
        ADR_L   x0, gxs_mout                    // its output
        bl      gx_meta_find
        cmp     x19, #GXN_DN4S
        b.hs    2f
        cbz     x0, 3f
        ADR_L   x1, gxs_slots
        bl      gx_word_is
        cbz     x0, 8f
        b       3f
2:      cbz     x0, 8f
        ADR_L   x1, gxs_scatter
        bl      gx_word_is
        cbz     x0, 8f
3:      ADR_L   x0, gxs_spd0                    // SPD word 0, preload mask
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        mov     x22, x0
        ADR_L   x0, gxs_preload
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        orr     x22, x22, x0, lsl #32
        ADR_L   x9, gx_knames                   // the code
        ldr     x0, [x9, x19, lsl #3]
        ADR_L   x1, gxs_bin
        bl      gx_path
        ADR_L   x0, gx_pathbuf
        bl      sys_open_ro
        tbnz    x0, #63, 8f
        mov     x20, x0
        bl      sys_fstat_size
        mov     x21, x0
        tbnz    x0, #63, 7f
        cbz     x21, 7f
        tst     x21, #7
        b.ne    7f
        mov     x9, #GX_KERNEL_MAX
        cmp     x21, x9
        b.hi    7f
        add     x0, x21, #(16 + 127)            // ALIGN(size + 16, 128), zeros after
        and     x0, x0, #~127
        str     x0, [sp, #-16]!
        ldr     x1, =GMEM_EXEC
        bl      gpu_alloc
        ldr     x2, [sp], #16
        cbz     x0, 7f
        mov     x23, x0                         // CPU address
        mov     x24, x1                         // GPU address
4:      subs    x2, x2, #8                      // all zeros, then the code
        str     xzr, [x23, x2]
        b.hi    4b
        mov     x0, x20
        mov     x1, x23
        mov     x2, x21
        bl      sys_read_all
        cmp     x0, x21
        b.ne    7f
        mov     x0, x20
        bl      sys_close
        dsb     sy
        ADR_L   x9, gx_kgpu
        str     x24, [x9, x19, lsl #3]
        ADR_L   x9, gx_mem                      // its SPD
        ldr     x9, [x9, #(8 * GXM_DESC)]
        add     x9, x9, #GXD_SPD
        add     x9, x9, x19, lsl #6
        stp     x22, x24, [x9]
        stp     xzr, xzr, [x9, #16]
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

// void gx_path(const char *name x0, const char *ext x1): gx_pathbuf = gx_kdir
// "/" name ext (cut at 255 bytes). Leaf.
gx_path:
        ADR_L   x9, gx_pathbuf
        mov     x10, #0
        ADR_L   x11, gx_kdir
        ldr     x11, [x11]
1:      ldrb    w12, [x11], #1
        cbz     w12, 2f
        cmp     x10, #255
        b.hs    5f
        strb    w12, [x9, x10]
        add     x10, x10, #1
        b       1b
2:      mov     w12, #'/'
        cmp     x10, #255
        b.hs    5f
        strb    w12, [x9, x10]
        add     x10, x10, #1
3:      ldrb    w12, [x0], #1
        cbz     w12, 4f
        cmp     x10, #255
        b.hs    5f
        strb    w12, [x9, x10]
        add     x10, x10, #1
        b       3b
4:      ldrb    w12, [x1], #1
        cbz     w12, 5f
        cmp     x10, #255
        b.hs    5f
        strb    w12, [x9, x10]
        add     x10, x10, #1
        b       4b
5:      strb    wzr, [x9, x10]
        ret

// const char *gx_meta_find(const char *key x0) -> the value after "key " at
// the start of a line of gx_meta, or 0. Leaf.
gx_meta_find:
        ADR_L   x9, gx_meta
1:      mov     x10, x0                         // a line: the key?
        mov     x11, x9
2:      ldrb    w12, [x10], #1
        cbz     w12, 3f
        ldrb    w13, [x11], #1
        cmp     w12, w13
        b.eq    2b
        b       4f
3:      ldrb    w13, [x11]
        cmp     w13, #' '
        b.ne    4f
        add     x0, x11, #1
        ret
4:      ldrb    w13, [x9], #1                   // the next line
        cbz     w13, 5f
        cmp     w13, #10
        b.ne    4b
        b       1b
5:      mov     x0, #0
        ret

// uint64 gx_num(const char *s x0) -> x0 the decimal or 0x-hex number at s, x1
// 1 if it is one up to a space, newline or the end. Leaf.
gx_num:
        mov     x2, #0
        mov     x1, #0
        ldrb    w9, [x0]
        cmp     w9, #'0'
        b.ne    3f
        ldrb    w9, [x0, #1]
        orr     w9, w9, #0x20
        cmp     w9, #'x'
        b.ne    3f
        add     x0, x0, #2
1:      ldrb    w9, [x0], #1                    // hex digits
        sub     w10, w9, #'0'
        cmp     w10, #9
        b.ls    2f
        orr     w10, w9, #0x20
        sub     w10, w10, #'a'
        cmp     w10, #5
        b.hi    6f
        add     w10, w10, #10
2:      lsl     x2, x2, #4
        add     x2, x2, x10
        mov     x1, #1
        b       1b
3:      mov     x11, #10
4:      ldrb    w9, [x0], #1                    // decimal digits
        sub     w10, w9, #'0'
        cmp     w10, #9
        b.hi    6f
        madd    x2, x2, x11, x10
        mov     x1, #1
        b       4b
6:      cmp     w9, #' '                        // the end of the number
        b.eq    7f
        cmp     w9, #10
        b.eq    7f
        cmp     w9, #13
        b.eq    7f
        cbz     w9, 7f
        mov     x1, #0
7:      mov     x0, x2
        ret

// uint64 gx_word_is(const char *s x0, const char *w x1) -> 1 if s starts with
// w followed by a space, newline or the end. Leaf.
gx_word_is:
1:      ldrb    w9, [x1], #1
        cbz     w9, 2f
        ldrb    w10, [x0], #1
        cmp     w9, w10
        b.eq    1b
        mov     x0, #0
        ret
2:      ldrb    w10, [x0]
        cmp     w10, #' '
        b.eq    3f
        cmp     w10, #10
        b.eq    3f
        cmp     w10, #13
        b.eq    3f
        cbz     w10, 3f
        mov     x0, #0
        ret
3:      mov     x0, #1
        ret

// uint64 gpux_select(uint64 l x0, uint64 n x1) -> the experts of layer l the
// GPU takes (0: none, and no job). After moe_layer_batch's counting sort
// (buf_mgrp: start[experts + 1], then the cursors, then the list of pairs).
// A layer goes to the GPU when its gate/up is Q4_K and its down Q4_K or
// Q5_K (with the kernels: one loaded for it; the scatter form when buf_my's
// rows of the n tokens are mapped on the GPU, gx_import). Its experts with
// the most pairs (at least GX_MIN_TOKENS, their slots padded to a multiple
// of 4 at most GX_SLOTS_MAX) go until gx_share percent of the layer's pairs,
// into batches of at most GX_SLOTS_MAX slots and GX_EXP_MAX experts whose
// tiles fit a slot, GX_MAX_BATCH at most; gx_sel[e] = 1 + its batch. The job
// then goes to the GPU thread (gx_gen), and the pool writes the rows (and
// the row table) of every batch.
gpux_select:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x9, gx_layer
        stp     x0, x1, [x9]                    // gx_layer, gx_n
        ADR_L   x21, g_ctx
        ADR_L   x9, gx_nsel                     // the last layer's choice undone
        ldr     x10, [x9]
        str     xzr, [x9]
        ADR_L   x11, gx_list
        ADR_L   x12, gx_sel
1:      cbz     x10, 2f
        sub     x10, x10, #1
        ldr     w13, [x11, x10, lsl #2]
        strb    wzr, [x12, x13]
        b       1b
2:      ADR_L   x9, gx_nb
        str     xzr, [x9]
        ldr     x22, [x21, #CTX_MOE_TAB]        // the layer's entry, its types
        ADR_L   x9, gx_layer
        ldr     x9, [x9]
        add     x22, x22, x9, lsl #5
        ADR_L   x9, gx_entry
        str     x22, [x9]
        ldr     w23, [x22, #MOE_TAB_TGU]
        ldr     w24, [x22, #MOE_TAB_TDOWN]
        cmp     w23, #2                         // gate/up Q4_K, down Q4_K or Q5_K
        b.ne    .Lgs_none
        cmp     w24, #2
        b.eq    3f
        cmp     w24, #4
        b.ne    .Lgs_none
3:      cmp     w24, #4                         // G5K for Q5_K
        cset    x9, eq
        ADR_L   x10, gx_g5k
        str     x9, [x10]
        add     x25, x9, #GXN_DN4               // down: the contiguous form (merge)
        ADR_L   x10, gx_kdn
        str     x25, [x10]
        ADR_L   x10, gx_lsw
        stp     xzr, xzr, [x10]                 // gx_lsw, gx_lsc
        ADR_L   x9, gx_kernel
        ldr     x9, [x9]
        cbz     x9, 31f                         // no kernels: empty jobs
        ADR_L   x9, gx_kgpu                     // SwiGLU on the GPU (swq8), unless
        ldr     x10, [x9, #(8 * GXN_SW)]        // --gpu-swiglu-cpu
        ADR_L   x11, gx_nosw
        ldr     x11, [x11]
        cmp     x10, #0
        ccmp    x11, #0, #0, ne
        cset    x10, eq
        ADR_L   x11, gx_lsw
        str     x10, [x11]
        add     x26, x25, #(GXN_DN4S - GXN_DN4) // the scatter form into buf_my,
        ldr     x10, [x9, x26, lsl #3]          // unless --gpu-merge
        cbz     x10, 32f
        ADR_L   x10, gx_nosc
        ldr     x10, [x10]
        cbnz    x10, 32f
        ADR_L   x9, gx_n
        ldr     x0, [x9]
        bl      gx_import
        cbz     x0, 32f
        ADR_L   x9, gx_kdn
        str     x26, [x9]
        mov     x9, #1
        ADR_L   x10, gx_lsc
        str     x9, [x10]
        b       31f
32:     ADR_L   x9, gx_kgpu                     // else the contiguous form for it
        ldr     x9, [x9, x25, lsl #3]
        cbz     x9, .Lgs_none
31:     ldr     x0, [x21, #CTX_DIM]             // the CPU's bytes of a row and of an
        mov     w1, w23                         // expert's gate/up, down (the source)
        bl      moe_rowbytes
        ADR_L   x9, gx_rb_gu
        str     x0, [x9]
        ldr     x9, [x21, #CTX_EXP_DIM]
        lsl     x9, x9, #1
        mul     x26, x0, x9
        ldr     x0, [x21, #CTX_EXP_DIM]
        mov     w1, w24
        bl      moe_rowbytes
        ADR_L   x9, gx_rb_dn
        str     x0, [x9]
        ldr     x9, [x21, #CTX_DIM]
        mul     x0, x0, x9
        ADR_L   x9, gx_src_gu
        stp     x26, x0, [x9]                   // gx_src_gu, gx_src_dn
        ldr     x9, [x21, #CTX_DIM]             // their tiles' bytes, 0.75 M K (48 K
        ldr     x10, [x21, #CTX_EXP_DIM]        // a tile of 64 rows), G5K 0.875 M K:
        mul     x11, x9, x10
        add     x12, x11, x11, lsl #1           // gate/up 1.5 dim exp_dim
        lsr     x12, x12, #1
        lsr     x13, x12, #1                    // down G4K 0.75 dim exp_dim
        ADR_L   x14, gx_g5k
        ldr     x14, [x14]
        cbz     x14, 33f
        mov     x15, #7                         // G5K 7/8 dim exp_dim
        mul     x13, x11, x15
        lsr     x13, x13, #3
33:     ADR_L   x15, gx_gu_bytes
        stp     x12, x13, [x15]                 // gx_gu_bytes, gx_dn_bytes
        add     x25, x12, x13                   // x25 = an expert's tile bytes
        mov     x15, #48                        // a tile's bytes: 48 K (G5K 56 K);
        mul     x11, x9, x15                    // gate/up K = dim, down K = exp_dim
        mov     x16, #56
        cmp     x14, #0
        csel    x16, x15, x16, eq
        mul     x16, x10, x16
        ADR_L   x15, gx_tb_gu
        stp     x11, x16, [x15]                 // gx_tb_gu, gx_tb_dn
        ldr     x17, =GX_TILE_CHUNK             // tiles an item of the threads:
        udiv    x0, x17, x11                    // about GX_TILE_CHUNK bytes, at
        cmp     x0, #1                          // least one
        csinc   x0, x0, xzr, hs
        udiv    x1, x17, x16
        cmp     x1, #1
        csinc   x1, x1, xzr, hs
        ADR_L   x15, gx_tc_gu
        stp     x0, x1, [x15]                   // gx_tc_gu, gx_tc_dn
        lsr     x2, x10, #5                     // items an expert: gate/up has
        add     x2, x2, x0                      // 2 exp_dim / 64 tiles, down
        sub     x2, x2, #1                      // dim / 64
        udiv    x2, x2, x0
        lsr     x3, x9, #6
        add     x3, x3, x1
        sub     x3, x3, #1
        udiv    x3, x3, x1
        ADR_L   x15, gx_ipe_gu
        stp     x2, x3, [x15]                   // gx_ipe_gu, gx_ipe_dn
        ldr     x9, =GX_SLOT_BYTES
        cmp     x25, x9
        b.hi    .Lgs_none
        ldr     x27, [x21, #CTX_BUF_MGRP]       // start[]
        ldr     x28, [x21, #CTX_N_EXP]
        ldr     w22, [x27, x28, lsl #2]         // the layer's pairs
        ADR_L   x9, gx_share
        ldr     x9, [x9]
        mul     x22, x22, x9
        mov     x9, #100
        udiv    x22, x22, x9                    // x22 = the GPU's share of them
        mov     x23, #0                         // x23 = pairs taken
        mov     x24, #0                         // x24 = batch
        mov     x26, #0                         // x26 = its tile bytes
        mov     x19, #0                         // x19 = its slots
        mov     x20, #0                         // x20 = experts taken
        str     xzr, [sp, #96]                  // the layer's slots
        ADR_L   x9, gx_bfirst
        str     wzr, [x9]
.Lgs_pick:
        cmp     x23, x22
        b.hs    .Lgs_end
        mov     x9, #0                          // e: the most pairs among those left
        mov     x10, #-1
        mov     x11, #(GX_MIN_TOKENS - 1)
        ADR_L   x12, gx_sel
        mov     x16, #(GX_SLOTS_MAX - 3)        // padded: at most GX_SLOTS_MAX
4:      cmp     x9, x28
        b.hs    5f
        ldrb    w13, [x12, x9]
        cbnz    w13, 41f
        add     x14, x27, x9, lsl #2
        ldp     w13, w15, [x14]                 // start[e], start[e + 1]
        sub     w13, w15, w13
        cmp     x13, x11
        b.ls    41f
        cmp     x13, x16
        b.hi    41f
        mov     x10, x9
        mov     x11, x13
41:     add     x9, x9, #1
        b       4b
5:      tbnz    x10, #63, .Lgs_end              // none left worth the GPU
        add     x15, x11, #3                    // its slots
        and     x15, x15, #~3
        ldr     x9, [sp, #96]                   // the layer's rows and outputs
        add     x9, x9, x15                     // hold GX_LAYER_SLOTS
        cmp     x9, #GX_LAYER_SLOTS
        b.hi    .Lgs_end
        add     x9, x26, x25                    // into this batch, or the next
        ldr     x12, =GX_SLOT_BYTES
        cmp     x9, x12
        b.hi    6f
        add     x9, x19, x15
        cmp     x9, #GX_SLOTS_MAX
        b.hi    6f
        ADR_L   x12, gx_bfirst                  // experts of the batch
        ldr     w12, [x12, x24, lsl #2]
        sub     x12, x20, x12
        cmp     x12, #GX_EXP_MAX
        b.lo    7f
6:      ADR_L   x12, gx_bslots
        str     w19, [x12, x24, lsl #2]
        add     x24, x24, #1
        cmp     x24, #GX_MAX_BATCH
        b.hs    .Lgs_full
        ADR_L   x12, gx_bfirst
        str     w20, [x12, x24, lsl #2]
        mov     x26, #0
        mov     x19, #0
7:      ADR_L   x12, gx_list
        str     w10, [x12, x20, lsl #2]
        add     x20, x20, #1
        ADR_L   x12, gx_sel
        add     x13, x24, #1
        strb    w13, [x12, x10]
        add     x26, x26, x25
        add     x19, x19, x15
        add     x23, x23, x11
        ldr     x9, [sp, #96]
        add     x9, x9, x15
        str     x9, [sp, #96]
        b       .Lgs_pick
.Lgs_end:
        cbz     x19, .Lgs_full                  // the last batch
        ADR_L   x12, gx_bslots
        str     w19, [x12, x24, lsl #2]
        add     x24, x24, #1
.Lgs_full:
        ADR_L   x12, gx_bfirst                  // the end of the last batch
        str     w20, [x12, x24, lsl #2]
        ADR_L   x12, gx_nb
        str     x24, [x12]
        ADR_L   x12, gx_nsel
        str     x20, [x12]
        cbz     x20, .Lgs_none
        ADR_L   x9, gx_st
        ldp     x10, x11, [x9, #GXS_L]
        add     x10, x10, #1
        add     x11, x11, x20
        stp     x10, x11, [x9, #GXS_L]
        ldp     x10, x11, [x9, #GXS_P]
        add     x10, x10, x23
        add     x11, x11, x24
        stp     x10, x11, [x9, #GXS_P]
        ldp     x10, x11, [x9, #GXS_SWB]        // batches with SwiGLU on the GPU,
        ADR_L   x12, gx_lsw                     // into buf_my
        ldp     x12, x13, [x12]
        madd    x10, x12, x24, x10
        madd    x11, x13, x24, x11
        stp     x10, x11, [x9, #GXS_SWB]
        ADR_L   x9, gx_lpairs                   // for --gpu-layers
        str     x23, [x9]
        bl      gx_layout
        ADR_L   x0, gx_gen                      // the job to the GPU thread: it
        ldr     w9, [x0]                        // makes batch 0's tiles while
        add     w9, w9, #1                      // the pool writes the rows
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        bl      sys_clock_ns
        mov     x21, x0
        ADR_L   x0, gx_rows_item                // the rows of every batch, a job
        mov     x1, x20                         // of the pool (an item per expert)
        bl      tp_for
        bl      sys_clock_ns
        ADR_L   x9, gx_t_sel                    // the threads' experts from now
        str     x0, [x9]
        sub     x0, x0, x21
        ADR_L   x9, gx_st
        ldr     x10, [x9, #GXS_ROWS]
        add     x10, x10, x0
        str     x10, [x9, #GXS_ROWS]
        ADR_L   x10, gx_lv
        str     x0, [x10, #(8 * 9)]             // the layer's rows ns
        ADR_L   x11, gx_lslots                  // their bytes: 6 dim a group
        ldr     x11, [x11]
        lsr     x11, x11, #2
        ADR_L   x12, g_ctx
        ldr     x12, [x12, #CTX_DIM]
        add     x12, x12, x12, lsl #1
        lsl     x12, x12, #1
        mul     x11, x11, x12
        str     x11, [x10, #(8 * 8)]
        ldr     x12, [x9, #GXS_RBYTES]
        add     x12, x12, x11
        str     x12, [x9, #GXS_RBYTES]
        ADR_L   x0, gx_gen                      // the rows are there
        ldr     w9, [x0]
        ADR_L   x0, gx_rows_done
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        mov     x0, x20
        b       .Lgs_ret
.Lgs_none:
        mov     x0, #0
.Lgs_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// uint64 gx_import(uint64 n x0) -> 1 when buf_my's rows of n tokens (from
// its base now, which q35_shift moves) are in the GPU's address space:
// gx_my_gpu = the GPU's address of buf_my. The import that holds them is
// kept (one per prompt); else they are imported in its place from the start
// of their first page (MEM_IMPORT of the user buffer, writable by the GPU;
// its alias, whose address is the GPU's of that page; pinned and mapped:
// gpu.s), after the old one is dropped (gx_imp_drop). The GPU writes only
// the rows of the row table. A range that failed is not tried again, nor one
// above GX_IMPORT_MAX bytes. The main thread, while the GPU's threads are
// idle.
gx_import:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_BUF_MY]          // lo
        ldr     x10, [x9, #CTX_N_USED]
        ldr     x11, [x9, #CTX_DIM]
        mul     x10, x10, x11
        lsl     x10, x10, #2                    // a token's rows
        mul     x20, x0, x10                    // the bytes
        add     x21, x19, x20                   // hi
        ADR_L   x9, gx_imp                      // inside the live import?
        ldp     x10, x11, [x9]
        cbz     x10, 1f
        cmp     x19, x10
        b.lo    1f
        cmp     x21, x11
        b.ls    8f
1:      ADR_L   x9, gx_imp_bad                  // a range that failed
        ldp     x10, x11, [x9]
        cmp     x19, x10
        ccmp    x21, x11, #0, eq
        b.eq    9f
        ldr     x9, =GX_IMPORT_MAX
        cmp     x20, x9
        b.hi    7f
        bl      sys_clock_ns
        mov     x22, x0
        bl      gx_imp_drop                     // the old one
        and     x0, x19, #~4095                 // from lo's page on
        sub     x1, x21, x0
        bl      gpu_import_rw
        tbnz    x0, #63, 6f
        bl      gpu_import_mmap
        cbz     x0, 6f
        ADR_L   x10, gx_imp                     // the GPU's address of that page
        str     x0, [x10, #16]
        bl      gpu_import_map
        tbnz    x0, #63, 6f
        ADR_L   x9, gx_imp
        and     x10, x19, #~4095
        stp     x10, x21, [x9]
        ADR_L   x9, gx_verbose                  // --gpu-layers: what it cost
        ldr     x9, [x9]
        cbz     x9, 8f
        mov     x0, #2
        ADR_L   x1, gxm_imp
        bl      write_cstr
        ucvtf   d0, x20
        ADR_L   x9, gx_mib
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, gxm_imp2
        bl      write_cstr
        bl      sys_clock_ns
        sub     x0, x0, x22
        bl      gx_put_ms
        ADR_L   x0, gxm_ms
        bl      gx_msg
8:      ADR_L   x9, gx_imp
        ldp     x10, x11, [x9]
        ldr     x12, [x9, #16]
        sub     x13, x19, x10
        add     x12, x12, x13
        ADR_L   x9, gx_my_gpu
        str     x12, [x9]
        mov     x0, #1
        b       10f
6:      bl      gpu_import_drop                 // whatever stage it reached
7:      ADR_L   x9, gx_imp_bad
        stp     x19, x21, [x9]
        ADR_L   x0, gxm_noimp
        bl      gx_msg
9:      mov     x0, #0
10:     ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gx_imp_drop(void): the live import of buf_my, if any, dropped (its
// pages cleaned first: gx_imp_clean), while the GPU runs nothing
gx_imp_drop:
        stp     x29, x30, [sp, #-16]!
        bl      gx_imp_clean
        cbz     x0, 9f
        bl      gpu_import_drop
9:      ldp     x29, x30, [sp], #16
        ret

// uint64 gx_imp_clean(void) -> 1 if an import of buf_my was live: its whole
// pages cleaned and gx_imp cleared, for its release. As the kernel lets the
// GPU's mapping go it invalidates those pages, and the CPUs' writes in them
// (buf_my, its neighbours) would be lost. No thread writes them meanwhile
// (the GPU's threads and the pool are idle).
gx_imp_clean:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, gx_imp
        ldp     x0, x1, [x9]
        cbz     x0, 9f
        stp     xzr, xzr, [x9]
        and     x0, x0, #~4095
        add     x1, x1, #4095
        and     x1, x1, #~4095
        sub     x1, x1, x0
        bl      gpu_cache_clean
        mov     x0, #1
9:      ldp     x29, x30, [sp], #16
        ret

// uint64 gpux_wait(void) -> 1 when the GPU's outputs of the layer are in
// buf_my, 0 when its experts are to run on the threads (no kernels, a
// failure: then the GPU is off for the rest of the run; --gpu-check). Waits
// for the GPU thread's job (gx_done = gx_gen): the GPU's threads then read
// and write nothing of the layer any more. The scatter form wrote the outputs
// into buf_my itself (and the GPU's threads dropped those rows from the
// caches); else they go there as a job of the pool (gx_merge_item). With
// --gpu-check they are kept in gx_out (copied there from buf_my: gx_save_item)
// for gpux_check. With --gpu-layers a line on the layer.
gpux_wait:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        bl      sys_clock_ns
        mov     x19, x0
        ADR_L   x9, gx_t_sel                    // the threads' experts since the
        ldr     x9, [x9]                        // rows were made
        sub     x21, x0, x9
        ADR_L   x9, gx_gen
        ldr     w20, [x9]
1:      ADR_L   x0, gx_done
        ldar    w9, [x0]
        cmp     w9, w20
        b.eq    2f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w9
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      bl      sys_clock_ns
        sub     x22, x0, x19                    // waited
        ADR_L   x9, gx_st
        ldr     x10, [x9, #GXS_WAIT]
        add     x10, x10, x22
        str     x10, [x9, #GXS_WAIT]
        ldr     x10, [x9, #GXS_CPU]
        add     x10, x10, x21
        str     x10, [x9, #GXS_CPU]
        ADR_L   x9, gx_lv
        stp     x21, x22, [x9, #(8 * 16)]       // the threads' experts, waited
        stp     xzr, xzr, [x9, #(8 * 14)]       // no merge yet
        ADR_L   x9, gx_status
        ldr     x19, [x9]
        cmp     x19, #GX_OK
        b.ne    3f
        ADR_L   x9, gx_check                    // --gpu-check: they stay in gx_out
        ldr     x9, [x9]                        // for gpux_check, the threads
        cbz     x9, 21f                         // recompute those experts
        mov     x9, #1
        ADR_L   x10, gx_chk_pending
        str     x9, [x10]
        mov     x19, #GX_STUB
        ADR_L   x9, gx_lsc
        ldr     x9, [x9]
        cbz     x9, 3f
        ADR_L   x0, gx_save_item                // (from buf_my, before the threads
        ADR_L   x9, gx_nsel                     // write those rows again)
        ldr     x1, [x9]
        bl      tp_for
        b       3f
21:     ADR_L   x9, gx_lsc                      // the scatter form: in buf_my
        ldr     x9, [x9]
        cbnz    x9, 3f
        bl      sys_clock_ns
        mov     x20, x0
        ADR_L   x0, gx_merge_item
        ADR_L   x9, gx_nsel
        ldr     x1, [x9]
        bl      tp_for
        bl      sys_clock_ns
        sub     x0, x0, x20
        ADR_L   x9, gx_lpairs                   // its bytes: dim f32 a pair
        ldr     x10, [x9]
        ADR_L   x9, g_ctx
        ldr     x11, [x9, #CTX_DIM]
        lsl     x11, x11, #2
        mul     x10, x10, x11
        ADR_L   x9, gx_lv
        stp     x10, x0, [x9, #(8 * 14)]
        ADR_L   x9, gx_st
        ldr     x11, [x9, #GXS_MERGE]
        add     x11, x11, x0
        str     x11, [x9, #GXS_MERGE]
        ldr     x11, [x9, #GXS_MBYTES]
        add     x11, x11, x10
        str     x11, [x9, #GXS_MBYTES]
3:      ADR_L   x9, gx_verbose
        ldr     x9, [x9]
        cbz     x9, 4f
        ADR_L   x9, gx_lv                       // the layer's line
        ADR_L   x10, gx_layer
        ldr     x11, [x10]
        str     x11, [x9]
        ADR_L   x10, gx_nsel
        ldr     x11, [x10]
        str     x11, [x9, #8]
        ADR_L   x10, gx_lpairs
        ldr     x11, [x10]
        str     x11, [x9, #16]
        ADR_L   x10, gx_nb
        ldr     x11, [x10]
        str     x11, [x9, #24]
        ADR_L   x10, gx_lslots
        ldr     x11, [x10]
        str     x11, [x9, #32]
        ADR_L   x10, gx_ly
        ldp     x11, x12, [x10, #GXY_BYTES]     // tile bytes, ns
        stp     x11, x12, [x9, #40]
        ldr     x11, [x10, #GXY_PAR]            // the jobs' ns
        str     x11, [x9, #56]
        ldp     x11, x12, [x10, #GXY_SILU]      // SwiGLU, quantization ns
        stp     x11, x12, [x9, #80]
        ldp     x11, x12, [x10, #GXY_INV]       // out of the caches, the GPU ns
        stp     x11, x12, [x9, #96]
        ADR_L   x0, gxr_layer
        mov     x1, x9
        bl      gx_fields
4:      cmp     x19, #GX_FAIL
        b.ne    5f
        ADR_L   x0, gxm_fail
        bl      gx_msg
        bl      gx_stop
5:      cmp     x19, #GX_OK
        cset    x0, eq
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gpux_check(void): --gpu-check, after moe_layer_batch's second pass
// recomputed the GPU's experts on the threads into buf_my: the GPU's outputs
// that gpux_wait kept in gx_out against them, bit for bit; "[asm-llm] gpu
// check l=L: D of N values differ; the first: batch b, expert e, slot s
// (token t, choice j), element i: GPU 0x.., CPU 0x..", or "N values
// equal". The run goes on with the threads' outputs. Nothing pending: none.
gpux_check:
        ADR_L   x9, gx_chk_pending
        ldr     x10, [x9]
        cbnz    x10, 1f
        ret
1:      str     xzr, [x9]
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        ldr     x20, [x19, #CTX_DIM]
        lsl     x21, x20, #2                    // an output row
        ADR_L   x9, gx_mem
        ldr     x22, [x9, #(8 * GXM_OUT)]
        mov     x0, x22                         // the GPU's, from memory (or the
        ADR_L   x9, gx_lslots                   // pool's copy of them: cleaned,
        ldr     x1, [x9]                        // so no line of gx_out stays dirty
        mul     x1, x1, x21                     // for a later dispatch)
        bl      gpu_cache_inval
        bl      gx_list_base
        mov     x23, x0
        ADR_L   x9, gx_chk                      // the count, the values compared,
        stp     xzr, xzr, [x9]                  // the first mismatch (8 words)
        mov     x24, #0                         // b
2:      ADR_L   x9, gx_nb
        ldr     x9, [x9]
        cmp     x24, x9
        b.hs    8f
        ADR_L   x9, gx_bfirst
        ldr     w25, [x9, x24, lsl #2]          // its experts
        add     x10, x24, #1
        ldr     w26, [x9, x10, lsl #2]
3:      cmp     x25, x26
        b.hs    7f
        ADR_L   x9, gx_bx
        add     x27, x9, x25, lsl #4
        mov     x28, #0                         // q
4:      ldr     w9, [x27, #BX_N]
        cmp     x28, x9
        b.hs    6f
        ldr     w9, [x27, #BX_P0]
        add     x9, x9, x28
        ldr     w9, [x23, x9, lsl #2]           // t << 4 | j
        lsr     x10, x9, #4
        and     x11, x9, #15
        ldr     x12, [x19, #CTX_N_USED]
        madd    x12, x10, x12, x11
        ldr     x13, [x19, #CTX_BUF_MY]
        madd    x13, x12, x21, x13              // the threads' buf_my[t][j]
        ldr     w14, [x27, #BX_FIRST]
        add     x14, x14, x28
        madd    x14, x14, x21, x22              // the GPU's slot
        mov     x15, #0                         // i
5:      cmp     x15, x20
        b.hs    51f
        ldr     w16, [x14, x15, lsl #2]
        ldr     w17, [x13, x15, lsl #2]
        cmp     w16, w17
        b.eq    52f
        ADR_L   x6, gx_chk
        ldr     x7, [x6]
        add     x7, x7, #1
        str     x7, [x6]
        cmp     x7, #1                          // the first: where
        b.ne    52f
        ldr     w7, [x27, #BX_FIRST]
        add     x7, x7, x28
        stp     x24, x7, [x6, #16]              // batch, slot
        ADR_L   x8, gx_list
        ldr     w8, [x8, x25, lsl #2]
        stp     x8, x10, [x6, #32]              // expert, token
        stp     x11, x15, [x6, #48]             // choice, element
        stp     x16, x17, [x6, #64]             // GPU, CPU
52:     add     x15, x15, #1
        b       5b
51:     ADR_L   x6, gx_chk
        ldr     x7, [x6, #8]
        add     x7, x7, x20
        str     x7, [x6, #8]
        add     x28, x28, #1
        b       4b
6:      add     x25, x25, #1
        b       3b
7:      add     x24, x24, #1
        b       2b
8:      ADR_L   x9, gx_chk                      // the line
        ldr     x10, [x9]
        ADR_L   x11, gx_cv                      // gx_fields' values: layer, D, N,
        ADR_L   x12, gx_layer                   // then the first mismatch's
        ldr     x12, [x12]
        stp     x12, x10, [x11]
        ldr     x12, [x9, #8]
        str     x12, [x11, #16]
        ldp     x12, x13, [x9, #16]
        stp     x12, x13, [x11, #24]
        ldp     x12, x13, [x9, #32]
        stp     x12, x13, [x11, #40]
        ldp     x12, x13, [x9, #48]
        stp     x12, x13, [x11, #56]
        ADR_L   x0, gxr_chk_eq
        cbz     x10, 9f
        ADR_L   x0, gxr_chk_ne
9:      mov     x1, x11
        bl      gx_fields
        ADR_L   x9, gx_chk                      // and the two words, in hex
        ldr     x10, [x9]
        cbz     x10, 10f
        mov     x0, #2
        ADR_L   x1, gxr_c_gpu
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_chk
        ldr     x1, [x9, #64]
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, gxr_c_cpu
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_chk
        ldr     x1, [x9, #72]
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, gxm_nl
        bl      write_cstr
10:     ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// void gpux_report(void): after a prompt with --gpu: its layers, experts,
// pairs, batches, the tiles made and their time, the GPU's threads' jobs, the
// rows, SwiGLU on the threads, the outputs dropped from the caches, the GPU
// thread's waits for the GPU, the merge, the threads' experts, the main
// thread's waits; then the counts from zero
gpux_report:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, gx_st
        ldr     x9, [x9, #GXS_L]
        cbz     x9, 9f
        ADR_L   x0, gxr_prompt
        ADR_L   x1, gx_st
        bl      gx_fields
        ADR_L   x9, gx_st
        mov     x10, #0
1:      str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #GXS_N
        b.lo    1b
9:      ldp     x29, x30, [sp], #16
        ret

// void gx_fields(const quad *table x0, const uint64 *values x1): on stderr,
// per entry of table (label, kind, index; label 0 ends it): the label, then
// values[index] as a number (kind 0), as ms from ns (1) or as MiB from bytes
// (2); kind 3: the label alone
gx_fields:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
1:      ldr     x1, [x19]
        cbz     x1, 9f
        mov     x0, #2
        bl      write_cstr
        ldp     x9, x10, [x19, #8]              // kind, index
        cmp     x9, #3
        b.eq    5f
        ldr     x0, [x20, x10, lsl #3]
        cmp     x9, #1
        b.eq    3f
        cmp     x9, #2
        b.eq    4f
        mov     x1, x0
        mov     x0, #2
        bl      write_u64
        b       5f
3:      bl      gx_put_ms
        b       5f
4:      ucvtf   d0, x0
        ADR_L   x9, gx_mib
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
5:      add     x19, x19, #24
        b       1b
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gpux_close(void): at the end of the run, the GPU's threads end and the
// context closes, if they are up
gpux_close:
        b       gx_stop

// --- the main thread's helpers ---------------------------------------------

// void gx_stop(void): gx_on = 0; the GPU thread acknowledges gx_quit (after
// its helpers have ended) and ends; the context closes (gpu_close: the queue
// and the group terminated, so the GPU writes nothing more, then buf_my's
// import released, its pages cleaned before: gx_imp_clean; the memory, the
// device)
gx_stop:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, gx_on
        str     xzr, [x9]
        ADR_L   x9, gx_up
        ldr     x10, [x9]
        cbz     x10, 3f
        str     xzr, [x9]
        ADR_L   x9, gx_quit
        mov     x10, #1
        str     x10, [x9]
        ADR_L   x0, gx_gen
        ldr     w9, [x0]
        add     w9, w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
1:      ADR_L   x9, gx_gen                      // its acknowledgement
        ldr     w10, [x9]
        ADR_L   x0, gx_done
        ldar    w9, [x0]
        cmp     w9, w10
        b.eq    2f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w9
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      bl      gx_imp_clean
        bl      gpu_close
3:      ldp     x29, x30, [sp], #16
        ret

// void gx_msg(const char *s x0): s on stderr
gx_msg:
        mov     x1, x0
        mov     x0, #2
        b       write_cstr

// void gx_put_ms(uint64 ns x0): ns / 1e6, two decimals, on stderr
gx_put_ms:
        ucvtf   d0, x0
        ADR_L   x9, gx_1e6
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        b       write_f64_2dp

// --- the GPU thread and its helpers ------------------------------------------

// The GPU thread, from clone(): pinned to tp_cpu_list[gx_tcpu[0]], it waits
// for a job (gx_gen), runs it (gx_run_layer), publishes gx_status and
// gx_done, and waits again; with gx_quit its helpers end first (gx_pquit,
// gx_hexit), then it acknowledges (gx_done) and exits.
gx_thread:
        mov     x29, #0
        ADR_L   x9, gx_tcpu
        ldrb    w1, [x9]
        mov     x0, #0                          // this thread
        bl      tp_pin
        mov     w19, #0                         // the generation seen
1:      ADR_L   x0, gx_gen
        ldar    w9, [x0]
        cmp     w9, w19
        b.ne    2f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w19
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      mov     w19, w9
        ADR_L   x9, gx_quit
        ldr     x9, [x9]
        cbnz    x9, 3f
        mov     w0, w19
        bl      gx_run_layer
        ADR_L   x9, gx_status
        str     x0, [x9]
        ADR_L   x0, gx_done
        stlr    w19, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
3:      ADR_L   x9, gx_pquit                    // the helpers end
        mov     x10, #1
        str     x10, [x9]
        ADR_L   x0, gx_pjob
        ldr     w9, [x0]
        add     w9, w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #0x7fffffff
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
4:      ADR_L   x0, gx_hexit
        ldar    w9, [x0]
        ADR_L   x10, gx_nhelp
        ldr     x10, [x10]
        cmp     x9, x10
        b.hs    5f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w9
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       4b
5:      ADR_L   x0, gx_done
        stlr    w19, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        mov     x0, #0
        mov     x8, #SYS_exit
        svc     #0

// A helper of the GPU thread, from clone() in gpux_init (x25 = its number,
// 1.., x26 = its CPU's index in tp_cpu_list): pinned there, it runs items of
// the GPU thread's jobs (gx_par) as they come (gx_pjob) until gx_pquit; then
// it counts itself out (gx_hexit) and exits.
gx_helper:
        mov     x29, #0
        mov     x19, x25
        mov     x0, #0
        mov     x1, x26
        bl      tp_pin
        mov     w20, #0                         // the job seen
1:      ADR_L   x0, gx_pjob
        ldar    w9, [x0]
        cmp     w9, w20
        b.ne    2f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w20
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      mov     w20, w9
        ADR_L   x9, gx_pquit
        ldr     x9, [x9]
        cbnz    x9, 3f
        mov     x0, x19
        bl      gx_par_work
        b       1b
3:      ADR_L   x0, gx_hexit
        mov     w9, #1
        ldaddal w9, w10, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        mov     x0, #0
        mov     x8, #SYS_exit
        svc     #0

// void gx_seg_add(void (*fn)(uint64 arg, uint64 i, uint64 thread) x0, uint64
// arg x1, uint64 n x2): a segment of n items (none when n = 0) for the next
// gx_par. Leaf.
gx_seg_add:
        cbz     x2, 1f
        ADR_L   x9, gx_pnseg
        ldr     x10, [x9]
        ADR_L   x11, gx_pseg
        mov     x12, #24
        madd    x11, x10, x12, x11
        stp     x0, x1, [x11]
        str     x2, [x11, #16]
        add     x10, x10, #1
        str     x10, [x9]
1:      ret

// void gx_seg_tiles(uint64 b x0, uint64 part x1): batch b's tiles of part
// GXK_GU (gate/up) or GXK_DN (down) as a segment: per expert of the batch,
// gx_ipe items of gx_tc tiles (gx_tile_item). Leaf.
gx_seg_tiles:
        ADR_L   x9, gx_bfirst
        ldr     w10, [x9, x0, lsl #2]
        add     x11, x0, #1
        ldr     w11, [x9, x11, lsl #2]
        sub     x10, x11, x10                   // its experts
        ADR_L   x9, gx_ipe_gu
        ldr     x9, [x9, x1, lsl #3]
        mul     x2, x10, x9
        orr     x1, x0, x1, lsl #32
        ADR_L   x0, gx_tile_item
        b       gx_seg_add

// void gx_seg_sw(uint64 b x0): batch b's SwiGLU on the threads as a segment,
// an item per group of 4 slots (gx_sw_item). Leaf.
gx_seg_sw:
        ADR_L   x9, gx_bslots
        ldr     w2, [x9, x0, lsl #2]
        lsr     x2, x2, #2
        mov     x1, x0
        ADR_L   x0, gx_sw_item
        b       gx_seg_add

// void gx_seg_inv(int64 b x0): with the scatter form, batch b's output rows
// of buf_my out of the CPUs' caches as a segment, an item per group of 4
// slots (gx_inv_item); none for b < 0. Leaf.
gx_seg_inv:
        tbnz    x0, #63, 1f
        ADR_L   x9, gx_lsc
        ldr     x9, [x9]
        cbz     x9, 1f
        ADR_L   x9, gx_bslots
        ldr     w2, [x9, x0, lsl #2]
        lsr     x2, x2, #2
        mov     x1, x0
        ADR_L   x0, gx_inv_item
        b       gx_seg_add
1:      ret

// void gx_par(void): the job of gx_pseg's segments on the GPU thread (thread
// 0) and its helpers: each claims the next item (gx_pclaim: items << 32 |
// next, so a late claim of a job before cannot take this job's items), runs
// fn(arg, i, thread) and counts it (gx_pdone); an item cleans what the GPU
// reads before its count is released. Returns when all are done, the
// segments emptied; its time in the counts (GXS_PAR, GXY_PAR).
gx_par:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, gx_pnseg
        ldr     x10, [x9]
        ADR_L   x11, gx_pseg
        mov     x20, #0                         // the job's items
1:      cbz     x10, 2f
        ldr     x12, [x11, #16]
        add     x20, x20, x12
        add     x11, x11, #24
        sub     x10, x10, #1
        b       1b
2:      cbz     x20, 9f
        mrs     x19, cntvct_el0
        ADR_L   x9, gx_pdone
        str     wzr, [x9]
        lsl     x10, x20, #32
        ADR_L   x9, gx_pclaim                   // the items out, after the
        stlr    x10, [x9]                       // segments and the count
        ADR_L   x9, gx_nhelp
        ldr     x9, [x9]
        cbz     x9, 3f
        ADR_L   x0, gx_pjob                     // the helpers woken
        ldr     w9, [x0]
        add     w9, w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #0x7fffffff
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
3:      mov     x0, #0
        bl      gx_par_work
4:      ADR_L   x0, gx_pdone                    // the helpers' last items
        ldar    w9, [x0]
        cmp     x9, x20
        b.eq    5f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w9
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       4b
5:      mrs     x0, cntvct_el0
        sub     x0, x0, x19
        bl      gx_ticks_ns
        ADR_L   x9, gx_st
        ldr     x10, [x9, #GXS_PAR]
        add     x10, x10, x0
        str     x10, [x9, #GXS_PAR]
        ADR_L   x9, gx_ly
        ldr     x10, [x9, #GXY_PAR]
        add     x10, x10, x0
        str     x10, [x9, #GXY_PAR]
9:      ADR_L   x9, gx_pnseg
        str     xzr, [x9]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_par_work(uint64 thread x0): items of the job until none is left;
// the last one done wakes the GPU thread
gx_par_work:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
1:      ADR_L   x9, gx_pclaim
        mov     x10, #1
        ldaddal x10, x11, [x9]
        mov     w12, w11                        // i
        lsr     x20, x11, #32                   // the job's items
        cmp     x12, x20
        b.hs    9f
        ADR_L   x14, gx_pseg                    // its segment
2:      ldr     x15, [x14, #16]
        cmp     x12, x15
        b.lo    3f
        sub     x12, x12, x15
        add     x14, x14, #24
        b       2b
3:      ldp     x16, x0, [x14]                  // fn, arg
        mov     x1, x12
        mov     x2, x19
        blr     x16
        ADR_L   x0, gx_pdone
        mov     w9, #1
        ldaddal w9, w10, [x0]
        add     w10, w10, #1
        cmp     x10, x20
        b.ne    1b
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 gx_run_layer(uint32 gen w0) -> gx_status: the job's batches in
// turn. Batch b's tiles are in slot b & 1: batch 0's are made first, while
// the pool writes every batch's rows (gpux_select: gx_rows_done = gen then).
// With swq8, batch b is one submission (gate/up, SwiGLU, down); while the GPU
// runs it, the threads make batch b + 1's tiles in the other slot (whose
// batch b - 1 is done) and drop batch b - 1's output rows from the caches.
// Without it: b's gate/up (meanwhile b + 1's gate/up tiles), SwiGLU on the
// threads, b's down (meanwhile b + 1's down tiles). The outputs are in
// buf_my (the scatter form) or in gx_out for the merge (gpux_wait).
gx_run_layer:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     w21, w0
        ADR_L   x9, gx_ly                       // the layer's counts from zero
        mov     x10, #0
1:      str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #GXY_N
        b.lo    1b
        ADR_L   x9, gx_nb
        ldr     x22, [x9]
        ADR_L   x9, gx_kernel
        ldr     x23, [x9]
        ADR_L   x9, gx_lsw
        ldr     x24, [x9]
        mov     x0, #0                          // batch 0's tiles
        mov     x1, #GXK_GU
        bl      gx_seg_tiles
        mov     x0, #0
        mov     x1, #GXK_DN
        bl      gx_seg_tiles
        bl      gx_par
2:      ADR_L   x0, gx_rows_done                // the rows of the layer's batches
        ldar    w9, [x0]
        cmp     w9, w21
        b.eq    3f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w9
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       2b
3:      mov     x19, #0                         // b
4:      cmp     x19, x22
        b.hs    8f
        cbz     x24, 5f
        mov     x0, x19                         // swq8: one submission
        mov     x1, #(GXB_GU | GXB_SW | GXB_DN)
        bl      gx_submit
        tbnz    x0, #63, 9f
        mov     x20, x0                         // its seq
        add     x0, x19, #1                     // the next batch's tiles
        cmp     x0, x22
        b.hs    41f
        mov     x1, #GXK_GU
        bl      gx_seg_tiles
        add     x0, x19, #1
        mov     x1, #GXK_DN
        bl      gx_seg_tiles
41:     sub     x0, x19, #1                     // the last one's outputs
        bl      gx_seg_inv
        bl      gx_par
        mov     x0, x20
        bl      gx_gpu_wait
        tbnz    x0, #63, 9f
        add     x19, x19, #1
        b       4b
5:      mov     x0, x19                         // gate/up
        mov     x1, #GXB_GU
        bl      gx_submit
        tbnz    x0, #63, 9f
        mov     x20, x0
        add     x0, x19, #1
        cmp     x0, x22
        b.hs    51f
        mov     x1, #GXK_GU
        bl      gx_seg_tiles
51:     sub     x0, x19, #1
        bl      gx_seg_inv
        bl      gx_par
        mov     x0, x20
        bl      gx_gpu_wait
        tbnz    x0, #63, 9f
        cbz     x23, 52f                        // SwiGLU on the threads (with
        mov     x0, x19                         // the kernels)
        bl      gx_seg_sw
        bl      gx_par
52:     mov     x0, x19                         // down
        mov     x1, #GXB_DN
        bl      gx_submit
        tbnz    x0, #63, 9f
        mov     x20, x0
        add     x0, x19, #1
        cmp     x0, x22
        b.hs    53f
        mov     x1, #GXK_DN
        bl      gx_seg_tiles
        bl      gx_par
53:     mov     x0, x20
        bl      gx_gpu_wait
        tbnz    x0, #63, 9f
        add     x19, x19, #1
        b       4b
8:      sub     x0, x22, #1                     // the last batch's outputs
        bl      gx_seg_inv
        bl      gx_par
        cmp     x23, #0
        mov     x0, #GX_STUB
        mov     x1, #GX_OK
        csel    x0, x0, x1, eq
        b       10f
9:      mov     x0, #GX_FAIL
10:     ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void gx_layout(void): per expert of the layer's choice (gx_list order) its
// slots in the layer's rows and outputs: gx_bx[i] = its first slot, pairs,
// slots (a multiple of 4), its first pair in the list; gx_gexp[g] = i for
// each of its groups of 4 slots; gx_bbase[b] the first slot of batch b;
// gx_lslots all of them. Leaf.
gx_layout:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_BUF_MGRP]        // start[]
        ADR_L   x11, gx_list
        ADR_L   x12, gx_bx
        ADR_L   x13, gx_nsel
        ldr     x13, [x13]
        mov     x14, #0                         // i
        mov     x15, #0                         // slot
1:      cmp     x14, x13
        b.hs    2f
        ldr     w16, [x11, x14, lsl #2]         // e
        ldr     w17, [x10, x16, lsl #2]         // its first pair
        add     x16, x16, #1
        ldr     w16, [x10, x16, lsl #2]
        sub     w16, w16, w17                   // its pairs
        add     w8, w16, #3
        and     w8, w8, #~3                     // its slots
        stp     w15, w16, [x12]
        stp     w8, w17, [x12, #8]
        add     x12, x12, #BX_SZ
        ADR_L   x7, gx_gexp                     // its groups'
        lsr     x6, x15, #2
        add     x7, x7, x6, lsl #1
        lsr     x6, x8, #2
5:      cbz     x6, 6f
        strh    w14, [x7], #2
        sub     x6, x6, #1
        b       5b
6:      add     x15, x15, x8
        add     x14, x14, #1
        b       1b
2:      ADR_L   x9, gx_lslots
        str     x15, [x9]
        ADR_L   x9, gx_nb
        ldr     x9, [x9]
        ADR_L   x10, gx_bfirst
        ADR_L   x11, gx_bbase
        ADR_L   x12, gx_bx
        mov     x13, #0
3:      cmp     x13, x9
        b.hs    4f
        ldr     w14, [x10, x13, lsl #2]         // the batch's first expert:
        lsl     x14, x14, #4                    // its first slot
        ldr     w14, [x12, x14]
        str     w14, [x11, x13, lsl #2]
        add     x13, x13, #1
        b       3b
4:      ret

// uint64 gx_list_base(void) -> the list of pairs of buf_mgrp (after start
// [experts + 1] and the cursors [experts], 16-byte aligned, as
// moe_layer_batch lays it out). Leaf.
gx_list_base:
        ADR_L   x9, g_ctx
        ldr     x0, [x9, #CTX_BUF_MGRP]
        ldr     x9, [x9, #CTX_N_EXP]
        add     x0, x0, x9, lsl #3
        add     x0, x0, #(4 + 15)
        and     x0, x0, #~15
        ret

// void gx_tile_item(uint64 arg x0 = b | part << 32, uint64 i x1, uint64
// thread x2): an item of the threads: chunk i % gx_ipe of expert i / gx_ipe
// of batch b, part GXK_GU (its gate/up: G4K of 2 exp_dim rows of dim) or
// GXK_DN (its down: G4K or G5K of dim rows of exp_dim): gx_tc tiles of 64 rows
// (fewer at the end) made by gx_tiles into slot b & 1 (expert k of the batch
// at k * (gate/up + down tile bytes), down after gate/up) from the repacked
// copy that the CPU's kernels read (the file's offsets plus g_mm_delta), then
// out of the CPU's caches
gx_tile_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mrs     x23, cntvct_el0
        mov     w19, w0                         // b
        lsr     x20, x0, #32                    // part
        ADR_L   x9, gx_ipe_gu
        ldr     x9, [x9, x20, lsl #3]
        udiv    x10, x1, x9                     // k: the expert in the batch
        msub    x11, x10, x9, x1                // its chunk
        ADR_L   x9, gx_tc_gu
        ldr     x12, [x9, x20, lsl #3]          // tiles a chunk
        mul     x13, x11, x12                   // the first tile, T0
        ADR_L   x9, g_ctx
        ldr     x14, [x9, #CTX_DIM]
        ldr     x15, [x9, #CTX_EXP_DIM]
        mov     x21, #0                         // G5K
        cmp     x20, #GXK_DN
        b.eq    1f
        lsl     x16, x15, #1                    // gate/up: M = 2 exp_dim, K = dim
        mov     x22, x14
        b       2f
1:      mov     x16, x14                        // down: M = dim, K = exp_dim
        mov     x22, x15
        ADR_L   x9, gx_g5k
        ldr     x21, [x9]
2:      lsr     x16, x16, #6                    // its tiles from T0 on, a chunk
        sub     x16, x16, x13                   // at most
        cmp     x16, x12
        csel    x16, x16, x12, lo
        ADR_L   x9, gx_bfirst                   // e
        ldr     w17, [x9, x19, lsl #2]
        add     x17, x17, x10
        ADR_L   x9, gx_list
        ldr     w17, [x9, x17, lsl #2]
        ADR_L   x9, gx_entry                    // the source: e's matrix in the
        ldr     x9, [x9]                        // repacked copy, from row 64 T0
        ldr     x5, [x9, #MOE_TAB_GU]
        ldr     x6, [x9, #MOE_TAB_DOWN]
        cmp     x20, #GXK_DN
        csel    x5, x6, x5, eq
        ADR_L   x9, gx_src_gu
        ldr     x6, [x9, x20, lsl #3]
        madd    x5, x17, x6, x5
        ADR_L   x9, g_ctx
        ldr     x6, [x9, #CTX_MMAP_BASE]
        add     x5, x5, x6
        ADR_L   x9, g_mm_delta
        ldr     x6, [x9]
        add     x5, x5, x6
        ADR_L   x9, gx_rb_gu
        ldr     x6, [x9, x20, lsl #3]
        lsl     x7, x13, #6
        madd    x0, x7, x6, x5                  // src
        ADR_L   x9, gx_mem                      // the destination: slot b & 1,
        ldr     x6, [x9, #(8 * GXM_RING)]       // expert k, the part, tile T0
        and     x7, x19, #1
        ldr     x8, =GX_SLOT_BYTES
        madd    x6, x7, x8, x6
        ADR_L   x9, gx_gu_bytes
        ldp     x7, x8, [x9]
        cmp     x20, #GXK_DN
        csel    x9, x7, xzr, eq
        add     x6, x6, x9
        add     x7, x7, x8
        madd    x6, x10, x7, x6
        ADR_L   x9, gx_tb_gu
        ldr     x7, [x9, x20, lsl #3]
        madd    x1, x13, x7, x6                 // dst
        mul     x24, x16, x7                    // its bytes
        mov     x20, x1
        lsl     x2, x16, #6                     // the chunk's rows
        mov     x3, x22
        mov     x4, x21
        bl      gx_tiles
        mov     x0, x20
        mov     x1, x24
        bl      gpu_cache_clean
        mrs     x0, cntvct_el0
        sub     x0, x0, x23
        bl      gx_ticks_ns
        ADR_L   x9, gx_st                       // the counts, of all the threads
        add     x10, x9, #GXS_COPY
        stadd   x0, [x10]
        add     x10, x9, #GXS_BYTES
        stadd   x24, [x10]
        ADR_L   x9, gx_ly
        add     x10, x9, #GXY_COPY
        stadd   x0, [x10]
        add     x10, x9, #GXY_BYTES
        stadd   x24, [x10]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void gx_rows_item(uint64 k x0): a job of the pool (gpux_select): expert k
// of the layer's choice, its slots of gx_act (gx_bx): the quantized rows of
// its pairs' tokens (buf_mq8, moe_q8_item's: int8 [dim], f32 xs [dim / 32],
// xf [dim / 32]) in groups of 4 slots of 6 dim bytes, each group then its
// scale table (gx_table), the padding slots repeating its last row; then out
// of the CPU's caches. With the scatter form also its slots' entries of the
// row table (t n_used + j of the slot's pair, the padding the last pair's),
// cleaned, and its pairs' rows of buf_my cleaned: CPUs wrote them in earlier
// layers, and no dirty line of them may be evicted over the GPU's outputs.
gx_rows_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x9, gx_bx
        add     x9, x9, x0, lsl #4
        ldp     w19, w20, [x9]                  // first slot, pairs
        ldp     w21, w22, [x9, #8]              // slots, first pair
        bl      gx_list_base
        mov     x23, x0
        ADR_L   x9, g_ctx
        ldr     x24, [x9, #CTX_BUF_MQ8]
        ldr     x28, [x9, #CTX_DIM]
        add     x28, x28, x28, lsl #1           // 6 dim: a group
        lsl     x28, x28, #1
        ADR_L   x9, gx_act_row
        ldr     x25, [x9]                       // a row: dim * 5/4
        ADR_L   x9, gx_mem
        ldr     x26, [x9, #(8 * GXM_ACT)]
        mov     x27, #0                         // q
1:      cmp     x27, x21
        b.hs    3f
        sub     x9, x20, #1                     // past its pairs: the last again
        cmp     x27, x9
        csel    x9, x27, x9, ls
        add     x9, x9, x22
        ldr     w9, [x23, x9, lsl #2]           // t << 4 | j
        lsr     x9, x9, #4
        madd    x1, x9, x25, x24                // the token's row
        add     x10, x19, x27                   // the slot
        lsr     x11, x10, #2
        madd    x0, x11, x28, x26               // its group
        and     x10, x10, #3
        madd    x0, x10, x25, x0
        mov     x2, x25
        bl      gx_copy64
        add     x10, x19, x27                   // a group done: its table
        and     x11, x10, #3
        cmp     x11, #3
        b.ne    2f
        lsr     x10, x10, #2
        madd    x0, x10, x28, x26
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_DIM]
        bl      gx_table
2:      add     x27, x27, #1
        b       1b
3:      lsr     x10, x19, #2                    // out of the CPU's caches
        madd    x0, x10, x28, x26
        lsr     x1, x21, #2
        mul     x1, x1, x28
        bl      gpu_cache_clean
        ADR_L   x9, gx_lsc
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_mem                      // the row table
        ldr     x26, [x9, #(8 * GXM_ROWS)]
        ADR_L   x9, g_ctx
        ldr     x24, [x9, #CTX_N_USED]
        mov     x27, #0
4:      cmp     x27, x21
        b.hs    5f
        sub     x9, x20, #1
        cmp     x27, x9
        csel    x9, x27, x9, ls
        add     x9, x9, x22
        ldr     w9, [x23, x9, lsl #2]           // t << 4 | j
        lsr     x10, x9, #4
        and     x9, x9, #15
        madd    x9, x10, x24, x9
        add     x10, x19, x27
        str     w9, [x26, x10, lsl #2]
        add     x27, x27, #1
        b       4b
5:      add     x0, x26, x19, lsl #2
        lsl     x1, x21, #2
        bl      gpu_cache_clean
        ADR_L   x9, g_ctx                       // its pairs' rows of buf_my
        ldr     x25, [x9, #CTX_BUF_MY]
        ldr     x28, [x9, #CTX_DIM]
        lsl     x28, x28, #2
        mov     x27, #0
6:      cmp     x27, x20
        b.hs    9f
        add     x9, x22, x27
        ldr     w9, [x23, x9, lsl #2]
        lsr     x10, x9, #4
        and     x9, x9, #15
        madd    x9, x10, x24, x9
        madd    x0, x9, x28, x25
        mov     x1, x28
        bl      gpu_cache_clean
        add     x27, x27, #1
        b       6b
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void gx_table(void *group x0, uint64 K x1): the group's scale table at
// + 5 K, after its 4 rows (row q at + q * 5K/4: int8 [K], xs [K/32], xf
// [K/32]): per sub-block s, 32 bytes: xs, xf of rows 0, 1, 2, 3 (f32 pairs),
// the same bits. Leaf.
gx_table:
        add     x9, x1, x1, lsr #2              // a row
        add     x10, x0, x9, lsl #2             // the table
        lsr     x11, x1, #5                     // sub-blocks
        add     x14, x0, x1                     // row 0's xs
        mov     x12, #0                         // s
1:      cmp     x12, x11
        b.hs    3f
        mov     x13, #0                         // q
2:      madd    x15, x13, x9, x14
        ldr     w16, [x15, x12, lsl #2]         // xs[s]
        add     x15, x15, x1, lsr #3
        ldr     w17, [x15, x12, lsl #2]         // xf[s]
        stp     w16, w17, [x10], #8
        add     x13, x13, #1
        cmp     x13, #4
        b.lo    2b
        add     x12, x12, #1
        b       1b
3:      ret

// void gx_sw_item(uint64 b x0, uint64 g x1, uint64 thread x2): an item of the
// threads, SwiGLU without swq8: group g of batch b's slots. The GPU's gate/up
// outputs of its 4 slots (gx_gu, 2 exp_dim f32 a slot, the gate's first)
// are dropped from the caches and only read: silu_mul works on the thread's
// copy of a gate row (gx_silu_buf; the GPU writes gx_gu again for the next
// batch, so no line of it may be dirty in a CPU's cache). quantize_core then
// writes the slot's row of gx_dn (as moe_silu_item does for the threads), a
// padding slot takes its expert's last row (in this group, made before it),
// then the group's scale table; the group out of the caches. Timed apart:
// silu_mul (GXS_SILU), the rest (GXS_QUANT), by the virtual counter.
gx_sw_item:
        stp     x29, x30, [sp, #-128]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     xzr, xzr, [sp, #96]             // ticks: silu, the rest
        mov     x19, x0                         // b
        mov     x20, x1                         // g
        ADR_L   x9, gx_silu_buf                 // the thread's copy of a gate
        mov     x10, #(4 * Q8_MAX_K)
        madd    x21, x2, x10, x9
        ADR_L   x9, g_ctx
        ldr     x22, [x9, #CTX_EXP_DIM]         // E
        ADR_L   x9, gx_bbase
        ldr     w23, [x9, x19, lsl #2]          // the batch's first slot
        add     x9, x23, x20, lsl #2            // the group's expert
        lsr     x9, x9, #2
        ADR_L   x10, gx_gexp
        ldrh    w9, [x10, x9, lsl #1]
        ADR_L   x10, gx_bx
        add     x24, x10, x9, lsl #4
        ADR_L   x9, gx_mem
        ldr     x25, [x9, #(8 * GXM_GU)]
        lsl     x26, x22, #3                    // a slot's gate/up outputs
        lsl     x9, x20, #2
        madd    x0, x9, x26, x25                // the group's, from memory
        lsl     x1, x26, #2
        bl      gpu_cache_inval
        mov     x27, #0                         // s
1:      cmp     x27, #4
        b.hs    5f
        mrs     x9, cntvct_el0
        str     x9, [sp, #112]
        add     x28, x27, x20, lsl #2           // p: the slot in the batch
        ldp     w10, w11, [x24]                 // the expert's first slot, pairs
        add     x9, x23, x28
        sub     x9, x9, x10
        cmp     x9, x11
        b.hs    3f                              // past its pairs: padding
        madd    x1, x28, x26, x25               // its gate, copied
        mov     x0, x21
        lsl     x2, x22, #2
        bl      gx_copy64
        madd    x1, x28, x26, x25
        add     x1, x1, x22, lsl #2             // its up
        mov     x0, x21
        mov     x2, x22
        bl      silu_mul
        mrs     x9, cntvct_el0
        ldr     x10, [sp, #112]
        str     x9, [sp, #112]
        sub     x9, x9, x10
        ldr     x10, [sp, #96]
        add     x10, x10, x9
        str     x10, [sp, #96]
        mov     x0, x28
        bl      gx_dn_slot                      // x2: its row of gx_dn
        mov     x0, x21
        mov     x1, x22
        add     x3, x2, x22
        add     x5, x3, x22, lsr #3
        bl      quantize_core
        b       4f
3:      ldp     w10, w11, [x24]                 // padding: the last row again
        add     x0, x10, x11
        sub     x0, x0, #1
        sub     x0, x0, x23
        bl      gx_dn_slot
        mov     x1, x2
        mov     x0, x28
        bl      gx_dn_slot
        mov     x0, x2
        ADR_L   x9, gx_dn_row
        ldr     x2, [x9]
        bl      gx_copy64
4:      mrs     x9, cntvct_el0
        ldr     x10, [sp, #112]
        sub     x9, x9, x10
        ldr     x10, [sp, #104]
        add     x10, x10, x9
        str     x10, [sp, #104]
        add     x27, x27, #1
        b       1b
5:      mrs     x9, cntvct_el0                  // its table, then out of the caches
        str     x9, [sp, #112]
        lsl     x0, x20, #2
        bl      gx_dn_slot
        mov     x0, x2
        mov     x1, x22
        bl      gx_table
        lsl     x0, x20, #2
        bl      gx_dn_slot
        mov     x0, x2
        add     x1, x22, x22, lsl #1
        lsl     x1, x1, #1
        bl      gpu_cache_clean
        mrs     x9, cntvct_el0
        ldr     x10, [sp, #112]
        sub     x9, x9, x10
        ldr     x10, [sp, #104]
        add     x10, x10, x9
        str     x10, [sp, #104]
        ldr     x0, [sp, #96]                   // ticks to ns: the prompt's, the
        bl      gx_ticks_ns                     // layer's counts
        ADR_L   x9, gx_st
        add     x10, x9, #GXS_SILU
        stadd   x0, [x10]
        ADR_L   x9, gx_ly
        add     x10, x9, #GXY_SILU
        stadd   x0, [x10]
        ldr     x0, [sp, #104]
        bl      gx_ticks_ns
        ADR_L   x9, gx_st
        add     x10, x9, #GXS_QUANT
        stadd   x0, [x10]
        ADR_L   x9, gx_ly
        add     x10, x9, #GXY_QUANT
        stadd   x0, [x10]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret

// void *gx_dn_slot(uint64 p x0) -> x2: the row of slot p of the batch in
// gx_dn: groups of 4 slots of 6 exp_dim bytes, rows of exp_dim * 5/4. Leaf;
// clobbers x9-x12 only.
gx_dn_slot:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_EXP_DIM]
        add     x11, x10, x10, lsr #2           // a row
        add     x10, x10, x10, lsl #1
        lsl     x10, x10, #1                    // a group
        ADR_L   x9, gx_mem
        ldr     x9, [x9, #(8 * GXM_DN)]
        lsr     x12, x0, #2
        madd    x9, x12, x10, x9
        and     x12, x0, #3
        madd    x2, x12, x11, x9
        ret

// void gx_inv_item(uint64 b x0, uint64 g x1, uint64 thread x2): an item of
// the threads with the scatter form: the rows of buf_my that the GPU wrote
// for the pairs of group g of batch b's slots, out of the CPUs' caches
// (DC CIVAC: none of their lines is dirty, so stale ones are dropped) before
// moe_acc_item reads them. A padding slot wrote its expert's last pair's row
// again, which its own slot drops.
gx_inv_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mrs     x23, cntvct_el0
        ADR_L   x9, gx_bbase
        ldr     w10, [x9, x0, lsl #2]
        add     x19, x10, x1, lsl #2            // the group's first slot
        lsr     x10, x19, #2
        ADR_L   x9, gx_gexp
        ldrh    w10, [x9, x10, lsl #1]
        ADR_L   x9, gx_bx
        add     x20, x9, x10, lsl #4            // its expert
        bl      gx_list_base
        mov     x21, x0
        ADR_L   x9, g_ctx
        ldr     x22, [x9, #CTX_DIM]
        lsl     x22, x22, #2                    // a row
        mov     x24, #0                         // s
1:      cmp     x24, #4
        b.hs    3f
        ldp     w9, w10, [x20]                  // first slot, pairs
        add     x11, x19, x24
        sub     x11, x11, x9                    // q
        cmp     x11, x10
        b.hs    2f
        ldr     w12, [x20, #BX_P0]
        add     x12, x12, x11
        ldr     w12, [x21, x12, lsl #2]         // t << 4 | j
        lsr     x13, x12, #4
        and     x12, x12, #15
        ADR_L   x9, g_ctx
        ldr     x14, [x9, #CTX_N_USED]
        madd    x13, x13, x14, x12
        ldr     x0, [x9, #CTX_BUF_MY]
        madd    x0, x13, x22, x0
        mov     x1, x22
        bl      gpu_cache_inval
2:      add     x24, x24, #1
        b       1b
3:      mrs     x0, cntvct_el0
        sub     x0, x0, x23
        bl      gx_ticks_ns
        ADR_L   x9, gx_st
        add     x10, x9, #GXS_INV
        stadd   x0, [x10]
        ADR_L   x9, gx_ly
        add     x10, x9, #GXY_INV
        stadd   x0, [x10]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 gx_ticks_ns(uint64 ticks x0) -> ns: virtual counter ticks at
// CNTFRQ_EL0. Leaf.
gx_ticks_ns:
        ldr     x9, =1000000000
        mul     x0, x0, x9
        mrs     x9, cntfrq_el0
        udiv    x0, x0, x9
        ret

// uint64 gx_build_work(uint64 b x0, uint64 kind x1) -> its entries, a
// multiple of 4: the work list of batch b's dispatch of kind (gx_wgu or
// gx_wdn), an entry per warp (KERNELS.md section 6): per expert of the
// batch, per 64-row tile of its matrix, per group of 4 of its slots, 16
// bytes: u32 the tile's offset in the slot, the group's first slot, 4 (its
// slots), the tile's first row; then entries of 0 slots up to a multiple of
// 4 (the last workgroup); then out of the CPU's caches
gx_build_work:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x20, x1
        ADR_L   x9, gx_bbase                    // the batch's first slot
        ldr     w23, [x9, x0, lsl #2]
        ADR_L   x9, gx_bfirst
        ldr     w10, [x9, x0, lsl #2]
        add     x24, x10, #0                    // its first expert
        add     x11, x0, #1
        ldr     w11, [x9, x11, lsl #2]
        sub     x10, x11, x10                   // experts
        ADR_L   x9, g_ctx
        ldr     x12, [x9, #CTX_DIM]
        ldr     x13, [x9, #CTX_EXP_DIM]
        ADR_L   x9, gx_gu_bytes
        ldp     x14, x15, [x9]
        add     x15, x14, x15                   // an expert's tile bytes
        mov     x16, #48
        cmp     x20, #GXK_DN
        b.eq    1f
        lsr     x17, x13, #5                    // gate/up: 2 exp_dim / 64 tiles
        mul     x6, x16, x12                    // of 48 dim bytes
        mov     x7, #0                          // from the expert's start
        ADR_L   x9, gx_mem
        ldr     x19, [x9, #(8 * GXM_WGU)]
        b       2f
1:      lsr     x17, x12, #6                    // down: dim / 64 tiles
        ADR_L   x9, gx_g5k
        ldr     x9, [x9]
        mov     x6, #56
        cmp     x9, #0
        csel    x6, x16, x6, eq
        mul     x6, x6, x13                     // of 48 (G5K 56) exp_dim bytes
        mov     x7, x14                         // after gate/up
        ADR_L   x9, gx_mem
        ldr     x19, [x9, #(8 * GXM_WDN)]
2:      mov     x21, x19                        // the next entry
        ADR_L   x9, gx_bx
        add     x9, x9, x24, lsl #4
        mov     x22, #0                         // k
3:      cmp     x22, x10
        b.hs    7f
        ldr     w11, [x9, #BX_FIRST]            // its first slot in the batch
        sub     x11, x11, x23
        ldr     w12, [x9, #BX_NP]
        madd    x13, x22, x15, x7               // the expert's tiles
        mov     x14, #0                         // T
4:      cmp     x14, x17
        b.hs    6f
        madd    x0, x14, x6, x13                // the tile
        lsl     x3, x14, #6                     // its first row
        mov     x16, #0                         // a group of 4 slots
5:      cmp     x16, x12
        b.hs    51f
        add     x1, x11, x16
        mov     x2, #4
        stp     w0, w1, [x21]
        stp     w2, w3, [x21, #8]
        add     x21, x21, #16
        add     x16, x16, #4
        b       5b
51:     add     x14, x14, #1
        b       4b
6:      add     x9, x9, #BX_SZ
        add     x22, x22, #1
        b       3b
7:      sub     x20, x21, x19                   // the last workgroup's padding
        tst     x20, #(3 << 4)
        b.eq    8f
        stp     xzr, xzr, [x21], #16
        b       7b
8:      mov     x0, x19
        mov     x1, x20
        bl      gpu_cache_clean
        lsr     x0, x20, #4
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// int64 gx_submit(uint64 b x0, uint64 mask x1) -> the job's seq, or -errno:
// one submission of batch b's dispatches of mask (GXB_GU, GXB_SW, GXB_DN, in
// that order; gx_emit each): REQ_RESOURCE, the dispatches, then the caches
// cleaned (the GPU's writes in memory), the WAIT for it, the completion.
// Without the kernels the job is its completion alone, an empty dispatch.
gx_submit:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        bl      gpu_cs_begin
        ADR_L   x9, gx_kernel
        ldr     x9, [x9]
        cbz     x9, 8f
        ldr     x0, =((CS_REQ_RESOURCE << 56) | 1)
        bl      gpu_cs_emit
        movz    x0, #(CS_SET_SB_ENTRY << 8), lsl #48 // endpoint 0, other 0
        bl      gpu_cs_emit
        tbz     x20, #0, 1f                     // GXB_GU
        mov     x0, #GXK_GU
        mov     x1, x19
        bl      gx_emit
1:      tbz     x20, #1, 2f                     // GXB_SW
        mov     x0, #GXK_SW
        mov     x1, x19
        bl      gx_emit
2:      tbz     x20, #2, 3f                     // GXB_DN
        mov     x0, #GXK_DN
        mov     x1, x19
        bl      gx_emit
3:      mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
8:      bl      gpu_cs_tail
        mov     x19, x0
        bl      gpu_submit
        tbnz    x0, #63, 9f
        mov     x0, x19
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_emit(uint64 kind x0, uint64 b x1): batch b's dispatch of kind into
// the command stream: the caches cleaned and invalidated (so a shader core
// reads no line of an earlier batch's, and sees the dispatch before), its
// FAU table, SRT 0, FAU, SPD, TSD, workgroups of 64 along x, RUN_COMPUTE
// (task increment 4), the WAIT for it.
// - GXK_GU, GXK_DN (KERNELS.md section 6): its work list; u0 the outputs, u1
//   the slot, u2 the rows, u3 the work list, u4 M | entries << 32, u5 the
//   masks, u6 2 records, u7 64; a workgroup per 4 entries. Down's kernel is
//   the layer's (gx_kdn): the scatter form (section 13) takes u0 = buf_my at
//   its GPU address, u8 = the batch's row table.
// - GXK_SW (section 12): u0 gx_gu, u1 gx_dn, u2 the batch's slots, u3-u15
//   the constants; ceil(slots * gx_sw_tps / 64) workgroups.
gx_emit:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0                         // kind
        mov     x20, x1                         // b
        ADR_L   x9, gx_mem
        ldr     x22, [x9, #(8 * GXM_DESC)]
        mov     x10, #0x80
        madd    x23, x19, x10, x22
        add     x23, x23, #GXD_FAU              // its FAU table
        cmp     x19, #GXK_SW
        b.eq    .Lge_sw
        mov     x0, x20
        mov     x1, x19
        bl      gx_build_work
        mov     x21, x0                         // entries
        ADR_L   x9, gx_mem
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_DIM]
        ldr     x12, [x10, #CTX_EXP_DIM]
        ADR_L   x14, gx_bbase                   // the batch's first slot
        ldr     w14, [x14, x20, lsl #2]
        cmp     x19, #GXK_DN
        b.eq    1f
        ldr     x13, [x9, #(8 * GXM_GU)]        // gate/up: the batch's rows in
        ldr     x15, [x9, #(8 * GXM_ACT)]       // the layer's (6 dim a group of 4)
        add     x7, x11, x11, lsl #1
        lsl     x7, x7, #1
        lsr     x14, x14, #2
        madd    x15, x14, x7, x15
        ldr     x16, [x9, #(8 * GXM_WGU)]
        lsl     x17, x12, #1                    // M = 2 exp_dim
        mov     x6, #3072                       // G4K
        mov     x24, #GXN_GU
        mov     x5, #8
        b       2f
1:      ADR_L   x10, gx_kdn                     // down: the layer's kernel
        ldr     x24, [x10]
        ADR_L   x10, gx_lsc
        ldr     x10, [x10]
        cbz     x10, 11f
        ADR_L   x13, gx_my_gpu                  // the scatter form: buf_my, the
        ldr     x13, [x13]                      // batch's row table
        ldr     x5, [x9, #(8 * GXM_ROWS)]
        add     x5, x5, x14, lsl #2
        str     x5, [x23, #64]
        mov     x5, #9
        b       12f
11:     ldr     x13, [x9, #(8 * GXM_OUT)]       // its outputs in the layer's
        lsl     x7, x11, #2
        madd    x13, x14, x7, x13
        mov     x5, #8
12:     ldr     x15, [x9, #(8 * GXM_DN)]
        ldr     x16, [x9, #(8 * GXM_WDN)]
        mov     x17, x11                        // M = dim
        ADR_L   x10, gx_g5k
        ldr     x10, [x10]
        mov     x6, #3072
        mov     x7, #3584
        cmp     x10, #0
        csel    x6, x6, x7, eq
2:      ldr     x14, [x9, #(8 * GXM_RING)]      // the slot
        and     x10, x20, #1
        ldr     x7, =GX_SLOT_BYTES
        madd    x14, x10, x7, x14
        stp     x13, x14, [x23]                 // u0, u1
        stp     x15, x16, [x23, #16]            // u2, u3
        orr     x17, x17, x21, lsl #32
        ldr     x7, =0x101010100F0F0F0F
        stp     x17, x7, [x23, #32]             // u4, u5
        mov     x7, #64
        stp     x6, x7, [x23, #48]              // u6, u7
        lsr     x21, x21, #2                    // a workgroup per 4 entries
        b       .Lge_cs
.Lge_sw:
        ADR_L   x9, gx_mem
        ldr     x10, [x9, #(8 * GXM_GU)]
        ldr     x11, [x9, #(8 * GXM_DN)]
        stp     x10, x11, [x23]                 // u0, u1
        ADR_L   x9, gx_bslots
        ldr     w12, [x9, x20, lsl #2]
        str     x12, [x23, #16]                 // u2: the slots
        ADR_L   x9, gx_sw_fau                   // u3-u15
        add     x10, x23, #24
        mov     x11, #13
3:      ldr     x13, [x9], #8
        str     x13, [x10], #8
        subs    x11, x11, #1
        b.ne    3b
        ADR_L   x9, gx_sw_tps
        ldr     x9, [x9]
        mul     x21, x12, x9
        add     x21, x21, #(GX_WG - 1)
        lsr     x21, x21, #6
        mov     x24, #GXN_SW
        mov     x5, #16
.Lge_cs:
        mov     x19, x5                         // FAU entries
        dsb     sy
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV_ALL)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        mov     x0, #CSR_SRT
        mov     x1, #0
        bl      gpu_cs_move64
        mov     x0, #CSR_FAU                    // FAU: the table | entries << 56
        lsl     x1, x19, #56
        add     x1, x1, x23
        bl      gpu_cs_move64
        mov     x0, #CSR_SPD
        add     x1, x22, #GXD_SPD
        add     x1, x1, x24, lsl #6
        bl      gpu_cs_move64
        mov     x0, #CSR_TSD
        add     x1, x22, #GXD_TSD
        bl      gpu_cs_move64
        mov     x0, #CSR_GAO
        mov     x1, #0
        bl      gpu_cs_move32
        mov     x0, #CSR_WG_SIZE                // 64 x 1 x 1, no merging
        mov     x1, #(GX_WG - 1)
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
        orr     x0, x0, #GX_TASK                // task increment, axis x
        bl      gpu_cs_emit
        bl      gpu_cs_wait_all
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// int64 gx_gpu_wait(uint64 seq x0) -> 0 or -errno: gpu_wait, its time in
// the prompt's and the layer's counts
gx_gpu_wait:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        bl      sys_clock_ns
        mov     x20, x0
        mov     x0, x19
        ldr     x1, =GX_WAIT_NS
        bl      gpu_wait
        mov     x19, x0
        bl      sys_clock_ns
        sub     x0, x0, x20
        ADR_L   x9, gx_st
        ldr     x10, [x9, #GXS_GPU]
        add     x10, x10, x0
        str     x10, [x9, #GXS_GPU]
        ADR_L   x9, gx_ly
        ldr     x10, [x9, #GXY_GPU]
        add     x10, x10, x0
        str     x10, [x9, #GXY_GPU]
        mov     x0, x19
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_merge_item(uint64 k x0): a job of the pool (gpux_wait): expert k
// of the layer's choice, the down outputs of its real slots (gx_out: per
// slot of the layer dim f32) into buf_my[t][j] of their pairs, for
// moe_acc_item
gx_merge_item:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x9, gx_bx
        add     x9, x9, x0, lsl #4
        ldp     w19, w20, [x9]                  // first slot, pairs
        ldp     w21, w22, [x9, #8]              // slots, first pair
        bl      gx_list_base
        mov     x23, x0
        ADR_L   x25, g_ctx
        ldr     x24, [x25, #CTX_DIM]
        lsl     x24, x24, #2                    // an output row
        ADR_L   x9, gx_mem
        ldr     x26, [x9, #(8 * GXM_OUT)]
        madd    x26, x19, x24, x26              // its first slot's
        mov     x0, x26
        mul     x1, x21, x24
        bl      gpu_cache_inval
        mov     x19, #0                         // q
1:      cmp     x19, x20
        b.hs    9f
        add     x9, x22, x19
        ldr     w9, [x23, x9, lsl #2]           // t << 4 | j
        lsr     x10, x9, #4
        and     x11, x9, #15
        ldr     x12, [x25, #CTX_N_USED]
        madd    x10, x10, x12, x11
        ldr     x0, [x25, #CTX_BUF_MY]
        madd    x0, x10, x24, x0                // buf_my[t][j]
        madd    x1, x19, x24, x26               // its slot's output
        mov     x2, x24
        bl      gx_copy64
        add     x19, x19, #1
        b       1b
9:      ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void gx_save_item(uint64 k x0): a job of the pool (gpux_wait, --gpu-check
// with the scatter form): expert k's outputs, which the GPU wrote into
// buf_my[t][j] (dropped from the caches since), copied into its slots of
// gx_out for gpux_check before the threads write those rows again. The GPU
// does not write gx_out in that layer; gpux_check cleans what this wrote.
gx_save_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x9, gx_bx
        add     x9, x9, x0, lsl #4
        ldp     w19, w20, [x9]                  // first slot, pairs
        ldr     w22, [x9, #BX_P0]               // first pair
        bl      gx_list_base
        mov     x23, x0
        ADR_L   x24, g_ctx
        ldr     x21, [x24, #CTX_DIM]
        lsl     x21, x21, #2                    // a row
        ADR_L   x9, gx_mem
        ldr     x9, [x9, #(8 * GXM_OUT)]
        madd    x19, x19, x21, x9               // its first slot's in gx_out
1:      cbz     x20, 9f
        ldr     w9, [x23, x22, lsl #2]          // t << 4 | j
        lsr     x10, x9, #4
        and     x11, x9, #15
        ldr     x12, [x24, #CTX_N_USED]
        madd    x10, x10, x12, x11
        ldr     x1, [x24, #CTX_BUF_MY]
        madd    x1, x10, x21, x1
        mov     x0, x19
        mov     x2, x21
        bl      gx_copy64
        add     x19, x19, x21
        add     x22, x22, #1
        sub     x20, x20, #1
        b       1b
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void gx_copy64(void *dst x0, const void *src x1, uint64 bytes x2): bytes a
// multiple of 64. Leaf; clobbers x0-x2, v0-v3 only.
gx_copy64:
        cbz     x2, 2f
1:      ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        stp     q0, q1, [x0], #32
        stp     q2, q3, [x0], #32
        subs    x2, x2, #64
        b.hi    1b
2:      ret

        .ltorg

        .section .rodata
gxm_nomoe:      .asciz "[asm-llm] gpu    : the model has no experts, --gpu does nothing\n"
gxm_norepack:   .asciz "[asm-llm] gpu    : the weights are not repacked (--norepack), --gpu does nothing\n"
gxm_dims:       .asciz "[asm-llm] gpu    : the experts' matrices are not of whole 64-row tiles, --gpu does nothing\n"
gxm_off:        .asciz "[asm-llm] gpu    : off, the experts stay on the CPU\n"
gxm_fail:       .asciz "[asm-llm] gpu    : a dispatch failed: its layer's experts and the rest of the run on the CPU\n"
gxm_nocpu:      .asciz "[asm-llm] gpu    : --gpu-cpus: CPU "
gxm_nocpu2:     .asciz " is not in the taskset mask\n"
gxm_nocpus:     .asciz "[asm-llm] gpu    : no CPU of --gpu-cpus in the taskset mask: the default ones\n"
gxm_noimp:      .asciz "[asm-llm] gpu    : buf_my could not be mapped on the GPU: the outputs by the merge for this prompt\n"
gxm_imp:        .asciz "[asm-llm] gpu    : buf_my mapped on the GPU, "
gxm_imp2:       .asciz " MiB in "
gxm_ms:         .asciz " ms\n"
gxm_knone:      .asciz "[asm-llm] gpu    : kernel missing or not for this model: "
gxm_cpu:        .asciz "[asm-llm] gpu    : threads on CPU"
gxm_a55:        .asciz " (A55)"
gxm_a76:        .asciz " (A76)"
gxm_own:        .asciz ", their own; weight ring 2 x 32 MiB, "
gxm_shared:     .asciz ", one shared with the pool; weight ring 2 x 32 MiB, "
gxm_kib:        .asciz " KiB of buffers for "
gxm_slots:      .asciz " pair slots a batch, "
gxm_share:      .asciz "% of a layer's pairs; "
gxm_kfrom:      .asciz "kernels from "
gxm_swg:        .asciz "; SwiGLU on the GPU"
gxm_swc:        .asciz "; SwiGLU on the threads"
gxm_scg:        .asciz ", the outputs written into buf_my\n"
gxm_scm:        .asciz ", the outputs merged by the pool\n"
gxm_sp:         .asciz " "
gxm_nl:         .asciz "\n"
gxm_stub:       .asciz "no kernels: empty dispatches, those experts on the CPU\n"
gxs_kdir_def:   .asciz "build/shaders"
gxs_kgu:        .asciz "mm_q4k_gu"
gxs_kdn4:       .asciz "mm_q4k_dn"
gxs_kdn5:       .asciz "mm_q5k_dn"
gxs_kdn4s:      .asciz "mm_q4k_dn_sc"
gxs_kdn5s:      .asciz "mm_q5k_dn_sc"
gxs_ksw:        .asciz "swq8"
gxs_q4k:        .asciz "q4k"
gxs_q5k:        .asciz "q5k"
gxs_meta:       .asciz ".meta"
gxs_bin:        .asciz ".bin"
gxs_mtype:      .asciz "meta type"
gxs_mk:         .asciz "meta K"
gxs_mwork:      .asciz "meta work"
gxs_warp:       .asciz "warp"
gxs_mout:       .asciz "meta out"
gxs_slots:      .asciz "slots"
gxs_scatter:    .asciz "scatter"
gxs_me:         .asciz "meta E"
gxs_mtps:       .asciz "meta threads_per_slot"
gxs_spd0:       .asciz "spd_word0"
gxs_preload:    .asciz "preload_mask"
gxr_s0:         .asciz "[asm-llm] gpu    : "
gxr_s1:         .asciz " layers, "
gxr_s2:         .asciz " experts ("
gxr_s3:         .asciz " pairs) in "
gxr_s4b:        .asciz " batches ("
gxr_s4c:        .asciz " with SwiGLU on the GPU, "
gxr_s4d:        .asciz " into buf_my); tiles "
gxr_t1:         .asciz " MiB, "
gxr_t2:         .asciz " ms (the threads' sum), jobs "
gxr_r1:         .asciz " ms; rows "
gxr_s5:         .asciz " MiB in "
gxr_r2:         .asciz " ms (pool); SwiGLU "
gxr_r3:         .asciz " ms, requantization "
gxr_r3b:        .asciz " ms; out of the caches "
gxr_r4:         .asciz " ms; the GPU "
gxr_r5:         .asciz " ms; merge "
gxr_r6:         .asciz " ms (pool); the threads' experts "
gxr_s9:         .asciz " ms, waited "
gxr_s10:        .asciz " ms\n"
gxr_c0:         .asciz "[asm-llm] gpu check l="
gxr_c1:         .asciz ": "
gxr_c2:         .asciz " of "
gxr_c3:         .asciz " values differ; the first: batch "
gxr_c4:         .asciz ", expert "
gxr_c5:         .asciz ", slot "
gxr_c6:         .asciz " (token "
gxr_c7:         .asciz ", choice "
gxr_c8:         .asciz "), element "
gxr_c9:         .asciz " values equal\n"
gxr_c_gpu:      .asciz ": GPU "
gxr_c_cpu:      .asciz ", CPU "
gxr_l0:         .asciz "[asm-llm] gpu l="
gxr_l1:         .asciz ": "
gxr_l2:         .asciz " experts, "
gxr_l3:         .asciz " pairs, "
gxr_l4:         .asciz " slots, "
gxr_l5:         .asciz " batches; tiles "
        .balign 8
gx_knames:      .quad gxs_kgu, gxs_kdn4, gxs_kdn5, gxs_kdn4s, gxs_kdn5s, gxs_ksw
gx_ktypes:      .quad gxs_q4k, gxs_q4k, gxs_q5k, gxs_q4k, gxs_q5k, 0
// swq8's u3-u15 (KERNELS.md section 12: the CPU's expf_consts and q8_consts,
// and those of the division), low word first
gx_sw_fau:      .quad 0x3fb8aa3b42aeac50        // 87.33654 (-exp_lo) | log2e
                .quad 0xb95e80833f318000        // ln2_hi | ln2_lo
                .quad 0x3c0888893ab60b61        // c6 | c5
                .quad 0x3e2aaaab3d2aaaab        // c4 | c3
                .quad 0x3fb4b4b53ef0f0f1        // 8/17 | 24/17
                .quad 0x3c0102043f000000        // 0.5 | f32(1/127)
                .quad 0x7180000042fe0000        // 127.0 | 2^100
                .quad 0x0d8000000d800000        // 2^-100 | its bits
                .quad 0x7f800000000000ff        // 0xFF | +inf
                .quad 0x00000000007fffff        // the mantissa mask
                .quad 0xffffff810000007f        // 127 | -127
                .quad 0x00ff00000000ff00        // 0xFF00 | 0xFF0000
                .quad 0x3f0000013fffffff        // 2 - 2^-23 | its reciprocal, rounded
// gx_fields tables: label, kind (0 number, 1 ms, 2 MiB, 3 label alone), index
gxr_prompt:     .quad gxr_s0, 0, GXS_L / 8      // the prompt's counts (gx_st)
                .quad gxr_s1, 0, GXS_E / 8
                .quad gxr_s2, 0, GXS_P / 8
                .quad gxr_s3, 0, GXS_B / 8
                .quad gxr_s4b, 0, GXS_SWB / 8
                .quad gxr_s4c, 0, GXS_SCB / 8
                .quad gxr_s4d, 2, GXS_BYTES / 8
                .quad gxr_t1, 1, GXS_COPY / 8
                .quad gxr_t2, 1, GXS_PAR / 8
                .quad gxr_r1, 2, GXS_RBYTES / 8
                .quad gxr_s5, 1, GXS_ROWS / 8
                .quad gxr_r2, 1, GXS_SILU / 8
                .quad gxr_r3, 1, GXS_QUANT / 8
                .quad gxr_r3b, 1, GXS_INV / 8
                .quad gxr_r4, 1, GXS_GPU / 8
                .quad gxr_r5, 2, GXS_MBYTES / 8
                .quad gxr_s5, 1, GXS_MERGE / 8
                .quad gxr_r6, 1, GXS_CPU / 8
                .quad gxr_s9, 1, GXS_WAIT / 8
                .quad gxr_s10, 3, 0
                .quad 0, 0, 0
gxr_layer:      .quad gxr_l0, 0, 0              // a layer's (gx_lv: layer,
                .quad gxr_l1, 0, 1              // experts, pairs, batches, slots,
                .quad gxr_l2, 0, 2              // tile bytes, ns, the jobs' ns,
                .quad gxr_l3, 0, 4              // rows bytes, ns, SwiGLU,
                .quad gxr_l4, 0, 3              // quantization, out of the caches,
                .quad gxr_l5, 2, 5              // the GPU, merge bytes, ns, the
                .quad gxr_t1, 1, 6              // threads' experts, waited)
                .quad gxr_t2, 1, 7
                .quad gxr_r1, 2, 8
                .quad gxr_s5, 1, 9
                .quad gxr_r2, 1, 10
                .quad gxr_r3, 1, 11
                .quad gxr_r3b, 1, 12
                .quad gxr_r4, 1, 13
                .quad gxr_r5, 2, 14
                .quad gxr_s5, 1, 15
                .quad gxr_r6, 1, 16
                .quad gxr_s9, 1, 17
                .quad gxr_s10, 3, 0
                .quad 0, 0, 0
gxr_chk_ne:     .quad gxr_c0, 0, 0              // gx_cv: layer, differing, values,
                .quad gxr_c1, 0, 1              // batch, slot, expert, token,
                .quad gxr_c2, 0, 2              // choice, element
                .quad gxr_c3, 0, 3
                .quad gxr_c4, 0, 5
                .quad gxr_c5, 0, 4
                .quad gxr_c6, 0, 6
                .quad gxr_c7, 0, 7
                .quad gxr_c8, 0, 8
                .quad 0, 0, 0
gxr_chk_eq:     .quad gxr_c0, 0, 0
                .quad gxr_c1, 0, 2
                .quad gxr_c9, 3, 0
                .quad 0, 0, 0
gx_1e6:         .double 1000000.0
gx_mib:         .double 1048576.0

        .data
        .balign 8
gx_share:       .quad GX_SHARE_DEF              // --gpu-share
gx_kdir:        .quad gxs_kdir_def              // --gpu-kernels

        .bss
        .balign 8
gx_on:          .skip 8                         // 1: the GPU takes experts of the prompt
gx_up:          .skip 8                         // 1: the threads and the context are up
gx_kernel:      .skip 8                         // 1: the kernels are loaded
gx_verbose:     .skip 8                         // 1: a line per layer (--gpu-layers)
gx_nosw:        .skip 8                         // --gpu-swiglu-cpu
gx_nosc:        .skip 8                         // --gpu-merge
gx_ncpus_req:   .skip 8                         // --gpu-cpus: how many, which
gx_cpus_req:    .skip GX_THREADS_MAX
gx_tcpu:        .skip GX_THREADS_MAX            // the threads' CPUs (tp_cpu_list index)
gx_nt:          .skip 8                         // the threads: the GPU thread, helpers
gx_nhelp:       .skip 8
gx_tid:         .skip 8
gx_quit:        .skip 8
gx_pquit:       .skip 8                         // the helpers end
gx_status:      .skip 8                         // the last job's GX_*
gx_layer:       .skip 8                         // the job: layer, tokens, entry
gx_n:           .skip 8
gx_entry:       .skip 8
gx_gu_bytes:    .skip 8                         // an expert's gate/up tile bytes,
gx_dn_bytes:    .skip 8                         // then down's
gx_src_gu:      .skip 8                         // the CPU's bytes of them
gx_src_dn:      .skip 8
gx_rb_gu:       .skip 8                         // the CPU's bytes of a row of them
gx_rb_dn:       .skip 8
gx_tb_gu:       .skip 8                         // a tile's bytes
gx_tb_dn:       .skip 8
gx_tc_gu:       .skip 8                         // tiles an item of the threads
gx_tc_dn:       .skip 8
gx_ipe_gu:      .skip 8                         // items an expert
gx_ipe_dn:      .skip 8
gx_g5k:         .skip 8                         // 1: down is Q5_K (G5K)
gx_kdn:         .skip 8                         // the layer's down kernel (GXN_*)
gx_lsw:         .skip 8                         // 1: the layer's SwiGLU by swq8
gx_lsc:         .skip 8                         // 1: its outputs into buf_my (scatter)
gx_sw_tps:      .skip 8                         // swq8's threads a slot
gx_act_row:     .skip 8                         // dim * 5/4
gx_dn_row:      .skip 8                         // exp_dim * 5/4
gx_nb:          .skip 8                         // batches of the job
gx_nsel:        .skip 8                         // its experts
gx_lslots:      .skip 8                         // the layer's slots (gx_layout)
gx_imp:         .skip 8 * 3                     // buf_my imported: lo, hi, lo's GPU address
gx_imp_bad:     .skip 8 * 2                     // the range that failed
gx_my_gpu:      .skip 8                         // buf_my's GPU address (the layer's)
gx_check:       .skip 8                         // --gpu-check
gx_chk_pending: .skip 8                         // 1: gx_out holds outputs to check
gx_chk:         .skip 8 * 10                    // differing, compared, the first
gx_cv:          .skip 8 * 9                     // gpux_check's line
gx_lpairs:      .skip 8                         // the layer's pairs on the GPU
gx_t_sel:       .skip 8                         // when the job went out
gx_mem:         .skip 8 * GXM_N                 // the GPU memory (CPU = GPU address)
gx_size:        .skip 8 * GXM_N
gx_kgpu:        .skip 8 * GXN_N                 // the kernels' code (GPU), 0: none
gx_st:          .skip 8 * GXS_N
gx_ly:          .skip 8 * GXY_N                 // the layer's (the GPU's threads)
gx_lv:          .skip 8 * 20                    // the layer's line
gx_pnseg:       .skip 8                         // the next job of the threads: its
gx_pseg:        .skip 24 * GX_SEGS_MAX          // segments (fn, arg, items)
gx_gen:         .skip 4                         // futex words: the job's generation,
gx_done:        .skip 4                         // the last one done, the last one
gx_rows_done:   .skip 4                         // whose rows are there, helpers gone
gx_hexit:       .skip 4
        .balign 64                              // the threads' job, a line each:
gx_pclaim:      .skip 64                        // items << 32 | next item (u64),
gx_pdone:       .skip 64                        // items done (u32), the job's
gx_pjob:        .skip 64                        // generation (u32)
        .balign 4
gx_bfirst:      .skip 4 * (GX_MAX_BATCH + 1)    // each batch's first expert in gx_list
gx_bslots:      .skip 4 * GX_MAX_BATCH          // its slots
gx_bbase:       .skip 4 * GX_MAX_BATCH          // its first slot in the layer's
gx_list:        .skip 4 * MOE_MAX_EXP           // the experts, batch after batch
gx_gexp:        .skip 2 * (GX_LAYER_SLOTS / 4)  // u16 per group of 4 slots: its expert
gx_sel:         .skip MOE_MAX_EXP               // u8 per expert: 0 the CPU's, 1 + batch
        .balign 16
gx_bx:          .skip BX_SZ * MOE_MAX_EXP       // the layer's experts (gx_layout)
gx_pathbuf:     .skip 256
gx_silu_buf:    .skip GX_THREADS_MAX * 4 * Q8_MAX_K // a gate row's copy, per thread
gx_meta:        .skip GX_META_MAX
