// ============================================================================
// gpux.s — the prompt's experts on the RK3588's Mali-G610 (--gpu), beside the
// threads' (the plan: GPU-DESIGN.md; the kernels' interface: shaders/KERNELS.md)
//
// gpux_init (after tp_init) opens one GPU context for the run (gpu.s: one
// compute queue group and its queue), allocates GPU memory for a weight ring
// of two slots and the buffers of a batch of pair slots, loads the kernels of
// --gpu-kernels (mm_q4k_gu, mm_q4k_dn, mm_q5k_dn, their scatter forms
// mm_q4k_dn_sc and mm_q5k_dn_sc, swq8, mm_iq4_gu; each checked against its
// .meta) and starts the GPU thread and its helpers, each on a CPU of its own
// (--gpu-cpus; by default cpu0-2 where the pool leaves them). Per layer of the
// prompt, moe_layer_batch calls gpux_select after its counting sort: the
// experts with the most tokens go to the GPU until gx_share percent of the
// layer's pairs, in batches whose tiles fit a slot, and the job goes to the
// GPU thread. With its helpers it makes batch 0's tiles (gxtile.s: gate/up
// G4K for Q4_K, G8 for IQ4_XS; down G4K, or G5K for Q5_K) from the CPU's
// repacked rows into slot 0 while the pool writes the pairs' quantized rows
// (moe_q8_item's, in groups of 4 slots with their scale tables, each
// expert's slots padded to a multiple of 4). Then, per batch, one
// submission: gate/up (mm_q4k_gu, or mm_iq4_gu for IQ4_XS), SwiGLU and its
// quantization (swq8), down (mm_q*_dn_sc) writing each pair's output into
// buf_my[t][j] itself (buf_my's rows of the prompt imported into the GPU's
// address space, kept for the prompt). The next batch's submission is queued
// behind it as soon as its tiles are made in the other slot, so the GPU runs
// the batches back to back; when one is done the threads make the tiles of
// the one after the next in its slot and drop its output rows from the CPUs'
// caches. Each submission stores the GPU's timestamps and cycle counts
// around its dispatches (STORE_STATE), and the GPU thread samples devfreq's
// clock (read-only), for --gpu-layers and gpux_report.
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
//
// The router's logits (mvb_k2048, with or without the experts' kernels; the
// layers' routers in BF16 rows, q4_rows_bf16): gpux_init makes the B16T tiles
// of every layer's router once (gx_rinit). In a prompt (gpux_rbegin) its
// rows of buf_mbxb are imported for the GPU (a second import, pinned for
// writing as buf_my's: a read-only pin of rows not written yet would pin the
// zero page), and after the MLP mixer of each pass q35_prefill posts a job of
// the GPU thread (gpux_rpost): mvb writes the pass's logits [token][expert]
// into gx_rlog while the CPUs and the NPU go on with the shared expert and
// the next pass.
// moe_layer_batch then waits for the layer's jobs (gpux_rwait) and makes the
// same choices and weights from those logits (moe_rsel_item), which have the
// bits of moe_dot4_a16; else (no kernel, few tokens, a failure) the CPU's
// router as before. q4_mean_item cleans the rows the GPU reads. A layer whose
// logits come back all zero turns the router back to the CPU for the run.
//
// PLE's key and value projections (mvb_k2048 too; the PLE layer's rows in
// BF16, q4_ple_bf16): gpux_init makes the B16T tiles of both matrices once
// (gx_pinit). They depend only on the prompt's token IDs, so from a prompt's
// start (gpux_pbegin) the GPU thread computes them in chunks of gx_pchunk
// tokens whenever it has no other job (gx_pstep): its helpers make e of the
// chunk's tokens (q4_e, only when their n-gram rows are in memory, so that the
// GPU thread never waits for the eMMC), then mvb writes the chunk's keys and
// values [token][(HC + 1) dim] into gx_pout, while the helpers make the next
// chunk's e. The PLE layer's passes take their tokens' keys and values from
// there (gpux_pple, from q4_pf_ple; q4_pg_item cleans and invalidates the
// rows), waiting for a chunk in flight; the tokens the GPU has not reached
// when it is stuck (rows not in memory), or past gx_prows, are the CPU's, as
// before. A chunk whose first token's outputs come back all +0 turns PLE back
// to the CPU for the run.
// ============================================================================
        .include "constants.s"
        .include "gpu_defs.s"

        .equ GX_SLOT_BYTES,   (32 << 20)        // a slot of the weight ring
        .ifndef GX_SLOTS_MAX                    // (tests: --defsym for small batches)
        .equ GX_SLOTS_MAX,    4096              // pair slots a batch (padded)
        .endif
        .ifndef GX_BATCH0_SLOTS                 // the first batch's at most: its
        .equ GX_BATCH0_SLOTS, 1024              // tiles are made before the GPU
        .endif                                  // starts
        .if GX_BATCH0_SLOTS > GX_SLOTS_MAX
        .equ GX_B0,           GX_SLOTS_MAX
        .else
        .equ GX_B0,           GX_BATCH0_SLOTS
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
        .equ GX_SHARE_DEF,    GX_SHARE_AUTO     // % of a layer's pairs (--gpu-share)
        .equ GX_AS_ALL,       (100 * 256)       // auto (gx_adapt): 1/256 percent;
        .equ GX_AS_DEF,       (62 * 256)        // the first layer's,
        .equ GX_AS_MIN,       (10 * 256)        // the least, the most,
        .equ GX_AS_MAX,       (95 * 256)
        .equ GX_AS_STEP,      (10 * 256)        // the most from layer to layer
        .equ GX_THREADS_MAX,  8                 // the GPU thread and its helpers
        .equ GX_SEGS_MAX,     4                 // segments of a job of the threads
        .equ GX_IMPORT_MAX,   (1 << 30)         // bytes of buf_my imported at most
        .equ GX_WARM_ENTRIES, 4096              // the warm-up's work list (--gpu-warm)
        .equ GX_STACK,        65536
        .equ GX_WAIT_NS,      2000000000
        .equ GX_TASK,         4                 // task increment: Mesa's rule at
        .equ GX_WG,           64                // .regs 64 for workgroups of 64
        .equ GX_KERNEL_MAX,   65536             // bytes of a kernel's code
        .equ GX_META_MAX,     4096
        .equ GXK_GU,          0                 // a dispatch's kind (FAU table):
        .equ GXK_DN,          1                 // gate/up, down, swq8; for the
        .equ GXK_SW,          2                 // tiles, the part of a slot
        .equ GXK_WARM,        3                 // the warm-up (gate/up's kernel)
        .equ GXK_RT,          4                 // the router's logits (mvb)
        .equ GXK_AT,          5                 // the attention's scores (aqk)
        .equ GXK_PLE,         6                 // PLE's keys and values (mvb)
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
        .equ GXM_WARM,        8                 // the warm-up's work list
        .equ GXM_DESC,        9                 // TSD, SPDs, FAU tables (uncached)
        .equ GXM_N,           10
        // the work lists and the FAU tables are in two sets, by the batch's
        // parity: a batch is queued while the one before runs
        // the descriptor page
        .equ GXD_TSD,         0x000
        .equ GXD_SPD,         0x040             // + 0x40 per kernel
        .equ GXD_FAU,         0x280             // + 0x80 per kind (16 entries), + 0x180
        .equ GXD_FAUW,        0x580             // per set; the warm-up's, the
        .equ GXD_FAUR,        0x600             // router's, the attention's,
        .equ GXD_FAUA,        0x640             // PLE's
        .equ GXD_FAUP,        0x680
        // the GPU's timestamps and cycle counts of a submission (STORE_STATE),
        // in the event page before the sync objects, a set per batch parity:
        // u64 ticks, u64 cycles at its start, before and after gate/up,
        // SwiGLU and down (in that order), at its end
        .equ GXT_BASE,        256
        .equ GXT_SET,         128
        .equ GXT_START,       0
        .equ GXT_END,         112
        .equ GXT_RBASE,       (GXT_BASE + 2 * GXT_SET) // the router's set (its
                                                // dispatch at 16)
        .equ GXT_ABASE,       (GXT_BASE + 3 * GXT_SET) // the attention's set
        .equ GXT_PBASE,       (GXT_BASE + 4 * GXT_SET) // PLE's set
        // the router's logits (mvb): a job of the GPU thread's queue per pass
        .equ GX_RQ_MAX,       256               // jobs posted, not yet done (a power of 2)
        .equ GX_RLOG_MAX,     16384             // tokens of a prompt whose logits fit
        .equ GX_RMIN,         MAX_BATCH         // fewer tokens: the CPU's router
        .equ GX_RFAU,         6                 // mvb's FAU entries
        .ifndef GX_RORDER                       // the router's work list: 1 per 4
        .equ GX_RORDER,       1                 // tiles token after token (GPU
        .endif                                  // window 9: 2.7 times faster than 0,
                                                // tile after tile)
        // the attention's scores (aqk): a job of the same queue per head group
        // of a pass (its layer word with GX_RQ_ATT)
        .equ GX_RQ_ATT,       0x80000000
        .equ GX_AMIN,         16                // a pass of fewer tokens: the CPU's
        .equ GX_AFAU,         6                 // aqk's FAU entries
        .equ GX_AGMAX,        16                // head groups (of 4) at most
        .equ GX_ASMAX,        4096              // positions on the GPU at most (K' and
                                                // the scores grow with them: Qwen4's
                                                // QSA budget is 2048)
        .ifndef GX_ABAND                        // the work list: per band of
        .equ GX_ABAND,        16                // GX_ABAND tokens block after block
        .endif                                  // (a job is one head group: 16 of its
                                                // tokens read per block the q and K'
                                                // of GPU window 10's fastest order,
                                                // band8 over both groups of a kv head)
        // PLE's keys and values (mvb): chunks of the GPU thread
        .ifndef GX_PMAX
        .equ GX_PMAX,         2048              // tokens of a prompt whose outputs fit
        .endif
        .equ GX_PCHUNK_DEF,   32                // tokens a chunk (--gpu-ple)
        .equ GX_PCHUNK_MAX,   64                // (bits of gx_pemask)
        .equ GX_PNAP_NS,      2000000           // stuck: the next try after 2 ms
        .equ GXP_NONE,        0                 // gx_pstep: no chunk to make,
        .equ GXP_AGAIN,       1                 // one made (or given up): again,
        .equ GXP_STUCK,       2                 // its rows not in memory: later
        .equ GXPS_STUCK,      1                 // gx_pstate: the GPU thread's last
        .equ GXPS_FAIL,       2                 // try found rows not in memory; a
        .equ GXPS_ZERO,       4                 // dispatch failed; outputs all +0
        .equ GXPL_BUSY,       0                 // gx_ply: the prompt's chunks (the GPU
        .equ GXPL_CH,         8                 // thread): busy ticks, chunks, tokens,
        .equ GXPL_TOK,        16                // e ns (wall), the steps' ticks
        .equ GXPL_E,          24
        .equ GXPL_WALL,       32
        .equ GX_PCLR,         14                // gpux_pbegin clears gx_ply (5), gx_pwt,
                                                // gx_pgot, gx_pchk (7)
        // the kernels
        .equ GXN_GU,          0                 // mm_q4k_gu: G4K, K = dim
        .equ GXN_DN4,         1                 // mm_q4k_dn: G4K, K = exp_dim
        .equ GXN_DN5,         2                 // mm_q5k_dn: G5K, K = exp_dim
        .equ GXN_DN4S,        3                 // mm_q4k_dn_sc: the same into buf_my
        .equ GXN_DN5S,        4                 // mm_q5k_dn_sc
        .equ GXN_SW,          5                 // swq8: E = exp_dim
        .equ GXN_GU8,         6                 // mm_iq4_gu: G8 (IQ4_XS), K = dim
        .equ GXN_MVB,         7                 // mvb_k2048: the router (B16T), K = dim
        .equ GXN_AQK,         8                 // aqk_d256: the attention's scores, D = head_dim
        .equ GXN_N,           9
        .if GXD_SPD + 0x40 * GXN_N > GXD_FAU
        .error "the kernels' SPDs overlap the FAU tables"
        .endif
        .if GXD_FAU + 2 * 0x180 > GXD_FAUW
        .error "the FAU tables overlap the warm-up's"
        .endif
        .if GXD_FAUR + 8 * GX_RFAU > GXD_FAUA
        .error "the router's FAU table overlaps the attention's"
        .endif
        .if GXD_FAUA + 8 * GX_AFAU > GXD_FAUP
        .error "the attention's FAU table overlaps PLE's"
        .endif
        .if GXD_FAUP + 8 * GX_RFAU > 4096
        .error "PLE's FAU table is past the descriptor page"
        .endif
        .if GXT_PBASE + GXT_SET > EVT_SYNC
        .error "PLE's timestamps reach the sync objects"
        .endif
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
        .equ GXS_BGU,         152               // ns the GPU ran gate/up (its timestamps),
        .equ GXS_BSW,         160               // SwiGLU,
        .equ GXS_BDN,         168               // down
        .equ GXS_CYC,         176               // the GPU's cycles in them
        .equ GXS_SUBS,        184               // ns from each submission's start to its end
        .equ GXS_SPAN,        192               // ns from a layer's first start to its last end
        .equ GXS_WALL,        200               // ns of the GPU thread's jobs
        .equ GXS_FIRST,       208               // ns from a job's start to its first submission
        .equ GXS_FMIN,        216               // devfreq's clock, MHz: the least, the
        .equ GXS_FMAX,        224               // greatest seen
        .equ GXS_WN,          232               // the warm-up: submissions, ns,
        .equ GXS_WMS,         240               // devfreq at its start, at its end
        .equ GXS_WF0,         248
        .equ GXS_WF1,         256
        .equ GXS_BUSY,        264               // gpux_report: the busy time,
        .equ GXS_MHZ,         272               // cycles per microsecond, idle
        .equ GXS_IDLE,        280               // between the submissions
        .equ GXS_RBUSY,       288               // the router: ns the GPU ran mvb,
        .equ GXS_RSUBS,       296               // its submissions, ns of the GPU
        .equ GXS_RWALL,       304               // thread's jobs, ns the main thread
        .equ GXS_RWAIT,       312               // waited for them
        .equ GXS_ABUSY,       320               // the attention: ns the GPU ran aqk,
        .equ GXS_ASUBS,       328               // its submissions, ns of the GPU
        .equ GXS_AWALL,       336               // thread's jobs, ns the pool's items
        .equ GXS_AWAIT,       344               // waited for them (their sum)
        .equ GXS_PTOK,        352               // PLE: tokens of the GPU's, of the
        .equ GXS_PN,          360               // prompt, chunks, ns the GPU ran
        .equ GXS_PCH,         368               // them, ns of the GPU thread in
        .equ GXS_PBUSY,       376               // them, of the helpers making e
        .equ GXS_PWALL,       384               // (wall), ns the main thread
        .equ GXS_PE,          392               // waited (gpux_pfin)
        .equ GXS_PWAIT,       400
        .equ GXS_N,           51
        // gx_ly: the layer's counts of the GPU thread and its helpers
        .equ GXY_BYTES,       0                 // tile bytes
        .equ GXY_COPY,        8                 // ns making tiles (sum)
        .equ GXY_PAR,         16                // ns in jobs of the threads
        .equ GXY_SILU,        24                // ns of SwiGLU (sum)
        .equ GXY_QUANT,       32                // ns of its quantization (sum)
        .equ GXY_INV,         40                // ns dropping outputs from the caches
        .equ GXY_GPU,         48                // ns waiting for the GPU
        .equ GXY_BGU,         56                // as GXS_BGU .. GXS_FIRST, the layer's
        .equ GXY_BSW,         64
        .equ GXY_BDN,         72
        .equ GXY_CYC,         80
        .equ GXY_SUBS,        88
        .equ GXY_SPAN,        96
        .equ GXY_WALL,        104
        .equ GXY_FIRST,       112
        .equ GXY_F0,          120               // devfreq, MHz: at the job's start,
        .equ GXY_FMIN,        128               // the least, the greatest
        .equ GXY_FMAX,        136
        .equ GXY_N,           18
        // gx_lt: the layer's GPU timestamps (ticks) and the GPU thread's clock
        .equ GXL_CYC,         3                 // (quads; 0-2: busy per dispatch)
        .equ GXL_SUBS,        4
        .equ GXL_FIRST,       5                 // the first submission's start, the
        .equ GXL_LAST,        6                 // last one's end
        .equ GXL_T0,          7                 // the job's start, its first
        .equ GXL_SUB1,        8                 // submission (counter ticks)
        .equ GXL_N,           9

        .text
        .global gpux_init, gpux_select, gpux_wait, gpux_report, gpux_close
        .global gpux_unpin
        .global gpux_pbegin, gpux_pple, gpux_pcheck, gpux_pfin, gx_pchunk
        .global gx_on, gx_share, gx_sel, gx_kdir, gx_verbose, gx_parse_cpus
        .global gx_word_is
        .global gx_min, gx_none, gpux_hold, gpux_free, gx_tcpu, gx_nt
        .global gpux_check, gx_check, gx_nosw, gx_nosc, gx_warm_ms
        .global gpux_rbegin, gpux_rpost, gpux_rwait, gpux_rcheck, gpux_rend
        .global gx_ract, gx_rlog
        .global gpux_abegin, gpux_apre, gpux_apost, gpux_apass_end, gpux_alayer, gpux_aend
        .global gx_aput_token, gx_await_group, gx_agmode, gx_asc, gx_aS, gx_noat, gx_achk
        .global gpux_amode
        .global gx_stop, gx_gen, gx_path, gx_meta_find, gx_num, gx_pathbuf  // (gxdnh.s)
        .global gx_meta, gx_ticks_ns
        .global gx_pick_cpus, gx_ncpus_req, gx_sw_fau   // (gxdirect.s)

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
        lsl     x9, x9, #4                      // workgroup); two sets of whole
        add     x9, x9, #63                     // lines
        and     x9, x9, #~63
        ADR_L   x11, gx_wsz_gu
        str     x9, [x11]
        lsl     x9, x9, #1
        str     x9, [x22, #(8 * GXM_WGU)]
        lsr     x9, x20, #6                     // down: dim / 64 tiles
        mul     x9, x9, x10
        add     x9, x9, #3
        lsl     x9, x9, #4
        add     x9, x9, #63
        and     x9, x9, #~63
        ADR_L   x11, gx_wsz_dn
        str     x9, [x11]
        lsl     x9, x9, #1
        str     x9, [x22, #(8 * GXM_WDN)]
        ldr     x9, =((GX_WARM_ENTRIES + 4) * 16)
        str     x9, [x22, #(8 * GXM_WARM)]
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
        bl      gx_warm_build
        ADR_L   x0, gxs_freq                    // devfreq's clock, read-only
        bl      sys_open_ro
        ADR_L   x9, gx_freq_fd
        str     x0, [x9]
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
        cmp     x1, #GX_SHARE_AUTO
        b.eq    711f
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxm_share
        b       712f
711:    ADR_L   x1, gxm_shauto
712:    bl      write_cstr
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
        bl      gx_rinit                        // the router's logits (mvb)
        bl      gx_ainit                        // the attention's scores (aqk)
        bl      gx_dinit                        // DeltaNet's heads (dnh: gxdnh.s)
        bl      gx_pinit                        // PLE's keys and values (mvb)
        b       .Lgi_ret
8:      ADR_L   x0, gxm_stub
        bl      gx_msg
        bl      gx_rinit
        bl      gx_pinit
        bl      gx_ainit
        bl      gx_dinit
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
// gx_kernel = 1 if mm_q4k_gu is, else none of the experts' is kept (a
// message). A missing down kernel keeps its layers on the CPU, a missing
// scatter form the merge, a missing swq8 SwiGLU on the threads, a missing
// mm_iq4_gu the layers with IQ4_XS gate/up on the CPU. The router's (mvb)
// and the attention's (aqk) come last, with or without the experts' (missing:
// the router, the attention's scores on the CPU). DIR: gx_kdir.
gx_load_kernels:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, #0
1:      cmp     x19, #GXN_MVB                   // the experts' kernels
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
        b       7f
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
7:      mov     x19, #GXN_MVB                   // the router's, the attention's
71:     mov     x0, x19
        bl      gx_load_kernel
        cbnz    x0, 72f
        mov     x0, #2
        ADR_L   x1, gxm_knone
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, gx_pathbuf
        bl      write_cstr
        ADR_L   x0, gxm_nl
        bl      gx_msg
72:     add     x19, x19, #1
        cmp     x19, #GXN_N
        b.lo    71b
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 gx_load_kernel(uint64 i x0) -> 1 if kernel i is loaded (gx_kgpu[i]
// its code's GPU address, its SPD at GXD_SPD + 0x40 i), else 0 (gx_pathbuf:
// the file at fault). A matmul's meta must say its type (q4k, q5k; iq4 for
// mm_iq4_gu, the G8 tiles), its K (dim for gate/up, exp_dim for down), a
// work-list entry per warp and its output (scatter for the _sc forms; slots,
// or nothing, for the others); swq8's its E (exp_dim) and its threads a slot
// (gx_sw_tps); mvb's a work-list entry per warp, its K (dim) and its tiles'
// bytes (64 K); aqk's a work-list entry per warp, its D (head_dim), 4 heads
// and 8 positions an entry.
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
        cmp     x19, #GXN_MVB
        b.eq    .Lglk_mvb
        cmp     x19, #GXN_AQK
        b.eq    .Lglk_aqk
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
        cmp     x19, #GXN_GU                    // (gate/up: mm_q4k_gu, mm_iq4_gu)
        ccmp    x19, #GXN_GU8, #4, ne
        csel    x10, x10, x11, eq
        cmp     x0, x10
        b.ne    8f
        ADR_L   x0, gxs_mout                    // its output
        bl      gx_meta_find
        cmp     x19, #GXN_DN4S
        ccmp    x19, #GXN_DN5S, #4, ne
        b.eq    2f
        cbz     x0, 3f
        ADR_L   x1, gxs_slots
        bl      gx_word_is
        cbz     x0, 8f
        b       3f
2:      cbz     x0, 8f
        ADR_L   x1, gxs_scatter
        bl      gx_word_is
        cbz     x0, 8f
        b       3f
.Lglk_mvb:                                      // mvb: a work-list entry per
        ADR_L   x0, gxs_mwork                   // warp, K = dim, B16T tiles of
        bl      gx_meta_find                    // 64 K bytes (KERNELS.md 15)
        cbz     x0, 8f
        ADR_L   x1, gxs_warp
        bl      gx_word_is
        cbz     x0, 8f
        ADR_L   x0, gxs_mk
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        cmp     x0, x10
        b.ne    8f
        ADR_L   x0, gxs_mtileb
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        cmp     x0, x10, lsl #6
        b.ne    8f
        b       3f
.Lglk_aqk:                                      // aqk: a work-list entry per
        ADR_L   x0, gxs_mwork                   // warp, D = head_dim, 4 heads
        bl      gx_meta_find                    // and 8 positions an entry
        cbz     x0, 8f                          // (KERNELS.md 16)
        ADR_L   x1, gxs_warp
        bl      gx_word_is
        cbz     x0, 8f
        ADR_L   x0, gxs_md
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_HEAD_DIM]
        cmp     x0, x10
        b.ne    8f
        ADR_L   x0, gxs_mheads
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        cmp     x0, #4
        b.ne    8f
        ADR_L   x0, gxs_mpos
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        cmp     x0, #8
        b.ne    8f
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
// A layer goes to the GPU when its gate/up is Q4_K (G4K tiles, mm_q4k_gu) or
// IQ4_XS (G8, mm_iq4_gu) and its down Q4_K or Q5_K (with the kernels: those
// loaded for it; the scatter form when buf_my's rows of the n tokens are
// mapped on the GPU, gx_import). Its experts with the most pairs (at least
// GX_MIN_TOKENS, their slots padded to a multiple of 4 at most GX_SLOTS_MAX)
// go until gx_share percent of the layer's pairs, into batches of at most
// GX_SLOTS_MAX slots and GX_EXP_MAX experts whose tiles fit a slot,
// GX_MAX_BATCH at most; gx_sel[e] = 1 + its batch. The job then goes to the
// GPU thread (gx_gen), and the pool writes the rows (and the row table) of
// every batch.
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
        cmp     w23, #2                         // gate/up Q4_K or IQ4_XS, down
        b.eq    30f                             // Q4_K or Q5_K
        cmp     w23, #3
        b.ne    .Lgs_none
30:     cmp     w24, #2
        b.eq    3f
        cmp     w24, #4
        b.ne    .Lgs_none
3:      cmp     w23, #3                         // gate/up: G8 for IQ4_XS
        cset    x9, eq                          // (mm_iq4_gu), else G4K
        ADR_L   x10, gx_g8                      // (mm_q4k_gu)
        str     x9, [x10]
        mov     x10, #GXN_GU
        mov     x11, #GXN_GU8
        csel    x10, x11, x10, eq
        ADR_L   x11, gx_kgu
        str     x10, [x11]
        cmp     w24, #4                         // G5K for Q5_K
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
        ADR_L   x9, gx_kgpu                     // gate/up's kernel (without
        ADR_L   x10, gx_kgu                     // mm_iq4_gu the IQ4_XS layers
        ldr     x10, [x10]                      // stay on the threads)
        ldr     x10, [x9, x10, lsl #3]
        cbz     x10, .Lgs_none
        ldr     x10, [x9, #(8 * GXN_SW)]        // SwiGLU on the GPU (swq8),
        ADR_L   x11, gx_nosw                    // unless --gpu-swiglu-cpu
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
        ldr     x9, [x21, #CTX_DIM]             // a tile's bytes (64 rows): 48 K
        ldr     x10, [x21, #CTX_EXP_DIM]        // (G5K 56 K, G8 72 K); gate/up
        mov     x15, #48                        // K = dim, down K = exp_dim
        mov     x16, #72
        ADR_L   x14, gx_g8
        ldr     x14, [x14]
        cmp     x14, #0
        csel    x11, x15, x16, eq
        mul     x11, x11, x9
        mov     x16, #56
        ADR_L   x14, gx_g5k
        ldr     x14, [x14]
        cmp     x14, #0
        csel    x16, x15, x16, eq
        mul     x16, x16, x10
        ADR_L   x15, gx_tb_gu
        stp     x11, x16, [x15]                 // gx_tb_gu, gx_tb_dn
        lsr     x12, x10, #5                    // an expert's: gate/up 2 exp_dim
        mul     x12, x12, x11                   // / 64 tiles (G4K 1.5 dim exp_dim,
        lsr     x13, x9, #6                     // G8 2.25), down dim / 64 (G4K
        mul     x13, x13, x16                   // 0.75 dim exp_dim, G5K 0.875)
        ADR_L   x15, gx_gu_bytes
        stp     x12, x13, [x15]                 // gx_gu_bytes, gx_dn_bytes
        add     x25, x12, x13                   // x25 = an expert's tile bytes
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
        mov     x10, #100
        cmp     x9, #GX_SHARE_AUTO              // auto: 1/256 percent (gx_adapt)
        b.ne    33f
        ADR_L   x9, gx_g8
        ldr     x9, [x9]
        ADR_L   x10, gx_as
        ldr     x9, [x10, x9, lsl #3]
        mov     x10, #GX_AS_ALL
33:     mul     x22, x22, x9
        udiv    x22, x22, x10                   // x22 = the GPU's share of them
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
        add     x9, x19, x15                    // its slots: GX_SLOTS_MAX a batch,
        mov     x12, #GX_SLOTS_MAX              // GX_B0 the first (its tiles come
        mov     x13, #GX_B0                     // before the GPU starts); an empty
        cmp     x24, #0                         // batch takes it anyway
        csel    x12, x13, x12, eq
        cmp     x19, #0
        csel    x12, x12, x9, ne
        cmp     x9, x12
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
        lsl     x10, x9, #8                     // (a layer's: kind 0)
        ADR_L   x11, gx_job
        str     x10, [x11]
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
        mrs     x10, cntvct_el0
        ADR_L   x9, gx_t0v
        str     x10, [x9]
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
        bl      gx_warm_post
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
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mrs     x9, cntvct_el0
        str     x9, [sp, #48]                   // the threads' end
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
        ldr     x0, [sp, #48]
        bl      gx_adapt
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
        ADR_L   x9, gx_lv                       // the GPU's times
        ADR_L   x10, gx_ly
        ldp     x11, x12, [x10, #GXY_BGU]
        ldr     x13, [x10, #GXY_BDN]
        stp     x11, x12, [x9, #(8 * 19)]
        str     x13, [x9, #(8 * 21)]
        add     x11, x11, x12
        add     x11, x11, x13
        str     x11, [x9, #(8 * 18)]            // busy
        ldr     x12, [x10, #GXY_CYC]            // MHz: cycles per microsecond
        mov     x13, #1000
        udiv    x11, x11, x13
        udiv    x12, x12, x11
        cmp     x11, #0
        csel    x12, xzr, x12, eq
        str     x12, [x9, #(8 * 22)]
        ldp     x11, x12, [x10, #GXY_SUBS]      // the submissions, the span:
        str     x11, [x9, #(8 * 23)]            // idle between them
        subs    x12, x12, x11
        csel    x12, xzr, x12, lo
        str     x12, [x9, #(8 * 24)]
        ldp     x11, x12, [x10, #GXY_WALL]
        stp     x11, x12, [x9, #(8 * 25)]
        ldp     x11, x12, [x10, #GXY_F0]
        ldr     x13, [x10, #GXY_FMAX]
        stp     x11, x12, [x9, #(8 * 27)]
        str     x13, [x9, #(8 * 29)]
        ADR_L   x0, gxr_layer2
        mov     x1, x9
        bl      gx_fields
        ADR_L   x0, gxr_layer3                  // the router's (gx_lv 30-32,
        ADR_L   x9, gx_rk                       // gpux_rwait), with it on the GPU
        ldr     x9, [x9]
        ADR_L   x10, gxr_lend
        cmp     x9, #0
        csel    x0, x0, x10, ne
        ADR_L   x1, gx_lv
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
        ldp     x29, x30, [sp], #64
        ret

// void gx_adapt(uint64 end x0): --gpu-share auto: the share of the next layer
// of this kind (gate/up in G4K, in G8: gx_as) from this one's times, C of the
// threads for their experts (up to `end`, ticks) and G of the GPU for its
// (gx_tend), both from when the rows were there. With times in proportion to
// the pairs, a share S percent higher by (C - G) / (C / (100 - S) + G / S)
// has both end together. Half of that at a time, as the layers differ, and at
// most GX_AS_STEP. The outputs do not depend on the share. Leaf.
gx_adapt:
        ADR_L   x9, gx_share
        ldr     x9, [x9]
        cmp     x9, #GX_SHARE_AUTO
        b.ne    9f
        ADR_L   x9, gx_t0v
        ldp     x10, x11, [x9]                  // from, the GPU's end
        sub     x12, x0, x10                    // C
        sub     x13, x11, x10                   // G
        cmp     x12, #1
        csinc   x12, x12, xzr, gt
        cmp     x13, #1
        csinc   x13, x13, xzr, gt
        ADR_L   x9, gx_g8
        ldr     x9, [x9]
        ADR_L   x10, gx_as
        add     x10, x10, x9, lsl #3
        ldr     x11, [x10]                      // S, in 1/256 percent
        mov     x14, #GX_AS_ALL
        sub     x14, x14, x11
        lsl     x15, x12, #8
        udiv    x14, x15, x14                   // 256 C / (100 - S)
        lsl     x15, x13, #8
        udiv    x15, x15, x11                   // 256 G / S
        add     x14, x14, x15
        add     x14, x14, #1
        sub     x12, x12, x13
        lsl     x12, x12, #7                    // half of 256 (C - G)
        sdiv    x12, x12, x14
        mov     x13, #GX_AS_STEP
        cmp     x12, x13
        csel    x12, x12, x13, lt
        cmn     x12, x13
        csneg   x12, x12, x13, gt
        add     x11, x11, x12
        mov     x13, #GX_AS_MIN
        cmp     x11, x13
        csel    x11, x11, x13, gt
        mov     x13, #GX_AS_MAX
        cmp     x11, x13
        csel    x11, x11, x13, lt
        str     x11, [x10]
9:      ret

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
// thread's waits; then a line of the GPU's own times (its timestamps: busy
// per kernel, its clock from its cycles, idle between the submissions), the
// GPU thread's, devfreq's clock and the warm-up, PLE's chunks and the
// router's; then the counts from zero
gpux_report:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, gx_st
        ldr     x10, [x9, #GXS_L]
        ldr     x11, [x9, #GXS_RSUBS]
        orr     x10, x10, x11
        ldr     x11, [x9, #GXS_PN]
        orr     x10, x10, x11
        ldr     x11, [x9, #GXS_ASUBS]
        orr     x10, x10, x11
        cbz     x10, 9f
        ADR_L   x0, gxr_prompt
        ADR_L   x1, gx_st
        bl      gx_fields
        ADR_L   x9, gx_st                       // the GPU's times: busy, MHz,
        ldp     x10, x11, [x9, #GXS_BGU]        // idle between the submissions
        ldr     x12, [x9, #GXS_BDN]
        add     x10, x10, x11
        add     x10, x10, x12
        str     x10, [x9, #GXS_BUSY]
        mov     x13, #1000
        udiv    x10, x10, x13
        ldr     x11, [x9, #GXS_CYC]
        udiv    x11, x11, x10
        cmp     x10, #0
        csel    x11, xzr, x11, eq
        str     x11, [x9, #GXS_MHZ]
        ldp     x10, x11, [x9, #GXS_SUBS]
        subs    x11, x11, x10
        csel    x11, xzr, x11, lo
        str     x11, [x9, #GXS_IDLE]
        ADR_L   x0, gxr_prompt2
        ADR_L   x1, gx_st
        bl      gx_fields
        ADR_L   x9, gx_st                       // PLE's, with it on the GPU
        ldr     x9, [x9, #GXS_PN]
        cbz     x9, 2f
        ADR_L   x0, gxr_prompt5
        ADR_L   x1, gx_st
        bl      gx_fields
2:      ADR_L   x0, gxr_prompt3                 // the router's, with it on the
        ADR_L   x9, gx_rk                       // GPU
        ldr     x9, [x9]
        ADR_L   x10, gxr_lend
        cmp     x9, #0
        csel    x0, x0, x10, ne
        ADR_L   x1, gx_st
        bl      gx_fields
        ADR_L   x9, gx_st                       // the attention's, with a pass of
        ldr     x9, [x9, #GXS_ASUBS]            // it on the GPU
        cbz     x9, 2f
        ADR_L   x0, gxr_prompt4
        ADR_L   x1, gx_st
        bl      gx_fields
2:      ADR_L   x9, gx_st
        mov     x10, #0
1:      str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #GXS_N
        b.lo    1b
9:      ADR_L   x9, gx_warmed                   // the next prompt may warm up
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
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

// void gx_stop(void): DeltaNet's heads back on the CPU (gx_dsave: the state
// of the GPU's heads into the slots when a layer's passes are under way),
// gx_on = 0, and the router, the attention's scores and PLE back on the CPU
// (gx_rk, gx_ract, gx_ak, gx_aact, gx_pact: nothing more is posted, PLE's
// passes ask the GPU for nothing; gx_stop comes between passes, after their
// jobs); the GPU thread acknowledges gx_quit
// (after its helpers have ended) and ends; the context closes (gpu_close: the
// queue and the group terminated, so the GPU writes nothing more, then the
// imports of buf_my and buf_mbxb released, their pages cleaned before:
// gx_imp_clean, gx_rimp_clean; the memory, the device)
gx_stop:
        stp     x29, x30, [sp, #-16]!
        bl      gx_dsave                        // DeltaNet's GPU heads (gxdnh.s)
        ADR_L   x9, gx_on
        str     xzr, [x9]
        ADR_L   x9, gx_rk
        str     xzr, [x9]
        ADR_L   x9, gx_ract
        str     xzr, [x9]
        ADR_L   x9, gx_ak                       // the attention's scores too: no
        str     xzr, [x9]                       // pass posts a job after this
        ADR_L   x9, gx_aact
        str     xzr, [x9]
        ADR_L   x9, gx_pact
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
        bl      gx_rimp_clean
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
// for a job (gx_gen), runs the router's jobs posted so far (gx_rq_drain),
// then the job of that generation if any (a layer's: gx_run_layer, then
// gx_status; a warm-up: gx_warm_run), publishes gx_done, and waits again.
// While no generation waits it makes PLE's chunks of the prompt (gx_pstep)
// one after the other; when the rows of the next one are not in memory, it
// waits for a job at most GX_PNAP_NS, then tries again.
// gx_job holds the job's generation << 8 | kind in one word: a warm-up
// overtaken by a layer's job before the thread saw it is skipped; a
// generation without a job is the router's alone (gpux_rpost) or gx_idle's.
// With gx_quit its helpers end first (gx_pquit, gx_hexit), then it
// acknowledges (gx_done) and exits.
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
        mov     w0, w19                         // no job: a chunk of PLE, if any
        bl      gx_pstep
        cmp     x0, #GXP_AGAIN
        b.eq    1b
        cmp     x0, #GXP_STUCK                  // stuck: wake up for the next try
        ADR_L   x3, gx_pnap
        csel    x3, x3, xzr, eq
        ADR_L   x0, gx_gen
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w19
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      mov     w19, w9
        ADR_L   x9, gx_quit
        ldr     x9, [x9]
        cbnz    x9, 3f
        bl      gx_rq_drain                     // the router's jobs, in order
        bl      gx_dq_drain                     // DeltaNet's heads' (gxdnh.s)
        ADR_L   x9, gx_job                      // this generation's job, else a
        ldr     x10, [x9]                       // newer one came, else none
        lsr     x11, x10, #8
        cmp     w11, w19
        b.eq    21f
        ADR_L   x0, gx_gen
        ldar    w9, [x0]
        cmp     w9, w19
        b.ne    2b
        b       23f
21:     tst     x10, #0xff
        b.eq    22f
        mov     w0, w19                         // a warm-up
        bl      gx_warm_run
        b       23f
22:     mov     w0, w19
        bl      gx_run_layer
        ADR_L   x9, gx_status
        str     x0, [x9]
        mrs     x10, cntvct_el0
        ADR_L   x9, gx_t0v
        str     x10, [x9, #8]                   // gx_tend
23:     ADR_L   x0, gx_done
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

// uint64 gx_par(void) -> ns: the job of gx_pseg's segments on the GPU thread
// (thread 0) and its helpers: each claims the next item (gx_pclaim: items <<
// 32 | next, so a late claim of a job before cannot take this job's items),
// runs fn(arg, i, thread) and counts it (gx_pdone); an item cleans what the
// GPU reads before its count is released. Returns when all are done, the
// segments emptied; its time in the counts (GXS_PAR, GXY_PAR), but for PLE's
// e (gx_pmode: gx_pstep counts it).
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
2:      mov     x0, #0
        cbz     x20, 9f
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
        ADR_L   x9, gx_pmode
        ldr     x9, [x9]
        cbnz    x9, 9f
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
// With swq8, batch b is one submission (gate/up, SwiGLU, down), queued as
// soon as its tiles are made: batch 1's behind batch 0's, and when batch b
// is done (its times collected: gx_ts_collect), the threads make b + 2's
// tiles in its slot and drop its output rows from the caches while the GPU
// runs b + 1; then b + 2's submission is queued behind it. Without swq8: b's
// gate/up (meanwhile b + 1's gate/up tiles), SwiGLU on the threads, b's down
// (meanwhile b + 1's down tiles). The outputs are in buf_my (the scatter
// form) or in gx_out for the merge (gpux_wait). The layer's times
// (gx_layer_end) whatever the outcome.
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
        ADR_L   x9, gx_lt
        mov     x10, #0
11:     str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #GXL_N
        b.lo    11b
        mrs     x10, cntvct_el0
        str     x10, [x9, #(8 * GXL_T0)]
        bl      gx_fnote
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
        cbz     x24, 5f
        mov     x0, #0                          // swq8: batch 0, then batch 1 as
        bl      gx_submit_all                   // soon as its tiles are made
        tbnz    x0, #63, 9f
        cmp     x22, #1
        b.ls    4f
        mov     x0, #1
        mov     x1, #GXK_GU
        bl      gx_seg_tiles
        mov     x0, #1
        mov     x1, #GXK_DN
        bl      gx_seg_tiles
        bl      gx_par
        mov     x0, #1
        bl      gx_submit_all
        tbnz    x0, #63, 9f
4:      cmp     x19, x22                        // batch b done (b + 1 runs): its
        b.hs    8f                              // times, b + 2's tiles in its slot,
        and     x9, x19, #1                     // its outputs out of the caches,
        ADR_L   x10, gx_seq                     // b + 2 queued
        ldr     x0, [x10, x9, lsl #3]
        bl      gx_gpu_wait
        tbnz    x0, #63, 9f
        mov     x0, x19
        bl      gx_ts_collect
        add     x0, x19, #2
        cmp     x0, x22
        b.hs    41f
        mov     x1, #GXK_GU
        bl      gx_seg_tiles
        add     x0, x19, #2
        mov     x1, #GXK_DN
        bl      gx_seg_tiles
41:     mov     x0, x19
        bl      gx_seg_inv
        bl      gx_par
        add     x0, x19, #2
        cmp     x0, x22
        b.hs    42f
        bl      gx_submit_all
        tbnz    x0, #63, 9f
42:     add     x19, x19, #1
        b       4b
5:      cmp     x19, x22                        // without swq8
        b.hs    7f
        mov     x0, x19                         // gate/up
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
        mov     x0, x19
        bl      gx_ts_collect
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
        mov     x0, x19
        bl      gx_ts_collect
        add     x19, x19, #1
        b       5b
7:      sub     x0, x22, #1                     // the last batch's outputs
        bl      gx_seg_inv
        bl      gx_par
8:      cmp     x23, #0
        mov     x0, #GX_STUB
        mov     x1, #GX_OK
        csel    x19, x0, x1, eq
        b       10f
9:      mov     x19, #GX_FAIL
10:     bl      gx_layer_end
        mov     x0, x19
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// int64 gx_submit_all(uint64 b x0) -> its seq (also in gx_seq[b & 1]), or
// -errno: batch b's submission of gate/up, swq8 and down
gx_submit_all:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        mov     x1, #(GXB_GU | GXB_SW | GXB_DN)
        bl      gx_submit
        tbnz    x0, #63, 1f
        and     x9, x19, #1
        ADR_L   x10, gx_seq
        str     x0, [x10, x9, lsl #3]
1:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_ts_collect(uint64 b x0): after batch b's submission is done, its
// GPU timestamps and cycle counts (STORE_STATE into set b & 1 of the event
// page) into the layer's (gx_lt, ticks): each dispatch's busy time, their
// cycles, the submission's span, the layer's first start and last end.
// Nothing when they are missing (no kernels).
gx_ts_collect:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, gpu_st
        ldr     x19, [x9, #GS_EVT_CPU]
        and     x10, x0, #1
        add     x19, x19, #GXT_BASE
        add     x19, x19, x10, lsl #7
        mov     x0, x19                         // (its mapping may be cached)
        mov     x1, #GXT_SET
        bl      gpu_cache_inval
        ldr     x10, [x19, #GXT_START]
        cbz     x10, 9f
        ldr     x11, [x19, #GXT_END]
        cbz     x11, 9f
        ADR_L   x20, gx_lt
        mov     x12, #0                         // gate/up, SwiGLU, down
1:      cmp     x12, #3
        b.hs    3f
        add     x13, x19, x12, lsl #5
        ldp     x14, x15, [x13, #16]            // its start: ticks, cycles
        ldp     x16, x17, [x13, #32]            // its end
        cbz     x14, 2f
        cbz     x16, 2f
        sub     x16, x16, x14
        ldr     x14, [x20, x12, lsl #3]
        add     x14, x14, x16
        str     x14, [x20, x12, lsl #3]
        sub     x17, x17, x15
        ldr     x14, [x20, #(8 * GXL_CYC)]
        add     x14, x14, x17
        str     x14, [x20, #(8 * GXL_CYC)]
2:      add     x12, x12, #1
        b       1b
3:      sub     x12, x11, x10
        ldr     x14, [x20, #(8 * GXL_SUBS)]
        add     x14, x14, x12
        str     x14, [x20, #(8 * GXL_SUBS)]
        ldr     x14, [x20, #(8 * GXL_FIRST)]
        cbnz    x14, 4f
        str     x10, [x20, #(8 * GXL_FIRST)]
4:      str     x11, [x20, #(8 * GXL_LAST)]
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_layer_end(void): the layer's GPU times (gx_lt: ticks at CNTFRQ_EL0,
// the GPU's timestamps' rate too) in gx_ly as ns, and added to the prompt's
// (gx_st); the GPU thread's time for the job and to its first submission;
// devfreq's least and greatest of the layer into the prompt's
gx_layer_end:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        bl      gx_fnote
        ADR_L   x19, gx_lt
        ADR_L   x20, gx_ly
        ADR_L   x21, gx_st
        mov     x22, #0
1:      cmp     x22, #3                         // busy: gate/up, SwiGLU, down
        b.hs    2f
        ldr     x0, [x19, x22, lsl #3]
        bl      gx_ticks_ns
        add     x9, x20, #GXY_BGU
        str     x0, [x9, x22, lsl #3]
        add     x9, x21, #GXS_BGU
        ldr     x10, [x9, x22, lsl #3]
        add     x10, x10, x0
        str     x10, [x9, x22, lsl #3]
        add     x22, x22, #1
        b       1b
2:      ldr     x0, [x19, #(8 * GXL_CYC)]       // cycles
        str     x0, [x20, #GXY_CYC]
        ldr     x10, [x21, #GXS_CYC]
        add     x10, x10, x0
        str     x10, [x21, #GXS_CYC]
        ldr     x0, [x19, #(8 * GXL_SUBS)]      // the submissions' spans
        bl      gx_ticks_ns
        str     x0, [x20, #GXY_SUBS]
        ldr     x10, [x21, #GXS_SUBS]
        add     x10, x10, x0
        str     x10, [x21, #GXS_SUBS]
        ldp     x9, x10, [x19, #(8 * GXL_FIRST)] // the first start to the last end
        sub     x0, x10, x9
        cmp     x9, #0
        csel    x0, xzr, x0, eq
        bl      gx_ticks_ns
        str     x0, [x20, #GXY_SPAN]
        ldr     x10, [x21, #GXS_SPAN]
        add     x10, x10, x0
        str     x10, [x21, #GXS_SPAN]
        mrs     x0, cntvct_el0                  // the GPU thread: the job
        ldr     x9, [x19, #(8 * GXL_T0)]
        sub     x0, x0, x9
        bl      gx_ticks_ns
        str     x0, [x20, #GXY_WALL]
        ldr     x10, [x21, #GXS_WALL]
        add     x10, x10, x0
        str     x10, [x21, #GXS_WALL]
        ldp     x9, x10, [x19, #(8 * GXL_T0)]   // up to its first submission
        sub     x0, x10, x9
        cmp     x10, #0
        csel    x0, xzr, x0, eq
        bl      gx_ticks_ns
        str     x0, [x20, #GXY_FIRST]
        ldr     x10, [x21, #GXS_FIRST]
        add     x10, x10, x0
        str     x10, [x21, #GXS_FIRST]
        ldp     x9, x10, [x20, #GXY_FMIN]       // devfreq over the prompt
        ldp     x11, x12, [x21, #GXS_FMIN]
        cbz     x9, 4f
        cbz     x11, 3f
        cmp     x9, x11
        b.hs    4f
3:      mov     x11, x9
4:      cmp     x10, x12
        csel    x12, x10, x12, hi
        stp     x11, x12, [x21, #GXS_FMIN]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 gx_freq(void) -> the GPU's clock by devfreq (cur_freq of
// gx_freq_fd, read-only), MHz; 0 when it cannot be read
gx_freq:
        ADR_L   x9, gx_freq_fd
        ldr     x0, [x9]
        tbnz    x0, #63, 8f
        ADR_L   x1, gx_freq_buf
        mov     x2, #31
        mov     x3, #0
        mov     x8, #SYS_pread64
        svc     #0
        cmp     x0, #0
        b.le    8f
        ADR_L   x1, gx_freq_buf
        mov     x2, #0                          // Hz
        mov     x3, #10
1:      cbz     x0, 2f
        ldrb    w4, [x1], #1
        sub     w4, w4, #'0'
        cmp     w4, #9
        b.hi    2f
        madd    x2, x2, x3, x4
        sub     x0, x0, #1
        b       1b
2:      ldr     x3, =1000000
        udiv    x0, x2, x3
        ret
8:      mov     x0, #0
        ret

// void gx_fnote(void): a sample of devfreq's clock into the layer's first,
// least and greatest (gx_ly)
gx_fnote:
        stp     x29, x30, [sp, #-16]!
        bl      gx_freq
        cbz     x0, 9f
        ADR_L   x9, gx_ly
        ldr     x10, [x9, #GXY_F0]
        cbnz    x10, 1f
        str     x0, [x9, #GXY_F0]
1:      ldr     x10, [x9, #GXY_FMIN]
        cbz     x10, 2f
        cmp     x0, x10
        b.hs    3f
2:      str     x0, [x9, #GXY_FMIN]
3:      ldr     x10, [x9, #GXY_FMAX]
        cmp     x0, x10
        b.ls    9f
        str     x0, [x9, #GXY_FMAX]
9:      ldp     x29, x30, [sp], #16
        ret

// void gx_warm_post(void): --gpu-warm MS, from gpux_select of a layer the GPU
// does not take: when no layer of this prompt went to the GPU yet and the
// next one may (its gate/up Q4_K, or IQ4_XS with mm_iq4_gu loaded; its down
// Q4_K or Q5_K), the GPU thread keeps the GPU busy (mm_q4k_gu's kernel)
// until that layer's job comes or MS ms have passed (a warm-up:
// gx_warm_run), so that devfreq's clock is up by then. Once a prompt
// (gx_warmed; gpux_report clears it).
gx_warm_post:
        ADR_L   x9, gx_warm_ms
        ldr     x10, [x9]
        cbz     x10, 9f
        ADR_L   x9, gx_kernel
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_warmed
        ldr     x11, [x9]
        cbnz    x11, 9f
        ADR_L   x9, gx_st
        ldr     x11, [x9, #GXS_L]
        cbnz    x11, 9f
        ADR_L   x9, g_ctx
        ADR_L   x11, gx_layer
        ldr     x11, [x11]
        add     x11, x11, #1                    // the next layer
        ldr     x12, [x9, #CTX_N_LAYERS]
        cmp     x11, x12
        b.hs    9f
        ldr     x12, [x9, #CTX_MOE_TAB]
        add     x12, x12, x11, lsl #5
        ldr     w13, [x12, #MOE_TAB_TGU]
        ldr     w14, [x12, #MOE_TAB_TDOWN]
        cmp     w13, #2
        b.eq    2f
        cmp     w13, #3                         // IQ4_XS: with its kernel
        b.ne    9f
        ADR_L   x9, gx_kgpu
        ldr     x9, [x9, #(8 * GXN_GU8)]
        cbz     x9, 9f
2:      cmp     w14, #2
        b.eq    1f
        cmp     w14, #4
        b.ne    9f
1:      stp     x29, x30, [sp, #-32]!
        str     x10, [sp, #16]
        ADR_L   x9, gx_warmed
        mov     x11, #1
        str     x11, [x9]
        bl      sys_clock_ns
        ldr     x10, [sp, #16]
        ldr     x11, =1000000
        madd    x0, x10, x11, x0
        ADR_L   x9, gx_warm_until
        str     x0, [x9]
        ADR_L   x0, gx_gen                      // the warm-up to the GPU thread
        ldr     w9, [x0]
        add     w9, w9, #1
        lsl     x10, x9, #8
        orr     x10, x10, #1
        ADR_L   x11, gx_job
        str     x10, [x11]
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        ldp     x29, x30, [sp], #32
9:      ret

// void gx_warm_run(uint32 gen w0): the warm-up: gate/up's kernel over the
// warm-up's work list (gx_warm_build), a submission at a time, until
// gx_warm_until or a newer job (gx_gen); its submissions, time and devfreq
// before and after in the prompt's counts. A failure ends it (the next
// layer's job then finds the queue's state).
gx_warm_run:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     w19, w0
        mrs     x21, cntvct_el0
        mov     x20, #0                         // submissions
        bl      gx_freq
        ADR_L   x9, gx_st
        str     x0, [x9, #GXS_WF0]
1:      ADR_L   x0, gx_gen
        ldar    w9, [x0]
        cmp     w9, w19
        b.ne    8f
        bl      sys_clock_ns
        ADR_L   x9, gx_warm_until
        ldr     x9, [x9]
        cmp     x0, x9
        b.hs    8f
        bl      gpu_cs_begin
        ldr     x0, =((CS_REQ_RESOURCE << 56) | 1)
        bl      gpu_cs_emit
        movz    x0, #(CS_SET_SB_ENTRY << 8), lsl #48
        bl      gpu_cs_emit
        mov     x0, #GXK_WARM
        mov     x1, #0
        bl      gx_emit
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        bl      gpu_cs_tail
        mov     x22, x0
        bl      gpu_submit
        tbnz    x0, #63, 8f
        mov     x0, x22
        ldr     x1, =GX_WAIT_NS
        bl      gpu_wait
        tbnz    x0, #63, 8f
        add     x20, x20, #1
        b       1b
8:      bl      gx_freq
        ADR_L   x9, gx_st
        str     x0, [x9, #GXS_WF1]
        ldr     x10, [x9, #GXS_WN]
        add     x10, x10, x20
        str     x10, [x9, #GXS_WN]
        mrs     x0, cntvct_el0
        sub     x0, x0, x21
        bl      gx_ticks_ns
        ADR_L   x9, gx_st
        ldr     x10, [x9, #GXS_WMS]
        add     x10, x10, x0
        str     x10, [x9, #GXS_WMS]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gx_warm_build(void): the warm-up's work list (gx_warm_n entries, a
// multiple of 4): the gate/up tiles of slot 0's first expert, each over
// groups of 4 slots, ordered as a batch's (its outputs go into gx_gu, its
// rows come from gx_act, whatever they hold). Leaf but for the cleaning.
gx_warm_build:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        ldr     x11, [x9, #CTX_EXP_DIM]
        lsr     x12, x11, #5                    // tiles: 2 exp_dim / 64
        mov     x13, #48
        mul     x13, x13, x10                   // a tile's bytes
        mov     x14, #GX_WARM_ENTRIES
        udiv    x14, x14, x12                   // groups a tile
        mov     x15, #(GX_SLOTS_MAX / 4)
        cmp     x14, x15
        csel    x14, x14, x15, ls
        ADR_L   x9, gx_mem
        ldr     x16, [x9, #(8 * GXM_WARM)]
        mov     x17, x16
        mov     x6, #0                          // T
1:      cmp     x6, x12
        b.hs    4f
        mul     x0, x6, x13
        lsl     x3, x6, #6
        mov     x7, #0                          // g
2:      cmp     x7, x14
        b.hs    3f
        lsl     x1, x7, #2
        mov     x2, #4
        stp     w0, w1, [x17]
        stp     w2, w3, [x17, #8]
        add     x17, x17, #16
        add     x7, x7, #1
        b       2b
3:      add     x6, x6, #1
        b       1b
4:      sub     x9, x17, x16                    // to a multiple of 4 entries
        tst     x9, #(3 << 4)
        b.eq    5f
        stp     xzr, xzr, [x17], #16
        b       4b
5:      lsr     x9, x9, #4
        ADR_L   x10, gx_warm_n
        str     x9, [x10]
        mov     x0, x16
        sub     x1, x17, x16
        b       gpu_cache_clean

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
// of batch b, part GXK_GU (its gate/up: G4K, or G8 for IQ4_XS, of 2 exp_dim
// rows of dim) or GXK_DN (its down: G4K or G5K of dim rows of exp_dim): gx_tc
// tiles of 64 rows (fewer at the end) made by gx_tiles (gx_tiles8 for G8)
// into slot b & 1 (expert k of the batch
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
        cmp     x20, #GXK_DN                    // x21: the layout, 0 G4K, 1 G5K,
        b.eq    1f                              // 2 G8
        lsl     x16, x15, #1                    // gate/up: M = 2 exp_dim, K = dim
        mov     x22, x14
        ADR_L   x9, gx_g8
        ldr     x21, [x9]
        lsl     x21, x21, #1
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
        tbnz    x21, #1, 3f
        bl      gx_tiles
        b       4f
3:      bl      gx_tiles8
4:      mov     x0, x20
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

// uint64 gx_build_work(uint64 b x0, uint64 kind x1) -> x0 its entries, a
// multiple of 4, x1 its address: the work list of batch b's dispatch of kind
// (gx_wgu or gx_wdn, the set of b's parity), an entry per warp (KERNELS.md
// section 6): per expert of the batch, per 64-row tile of its matrix, per
// group of 4 of its slots, 16 bytes: u32 the tile's offset in the slot, the
// group's first slot, 4 (its slots), the tile's first row; then entries of 0
// slots up to a multiple of 4 (the last workgroup); then out of the CPU's
// caches
gx_build_work:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x20, x1
        and     x8, x0, #1                      // the set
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
        ADR_L   x9, gx_tb_gu                    // a tile's bytes, gate/up's and
        ldp     x6, x16, [x9]                   // down's (gpux_select)
        cmp     x20, #GXK_DN
        b.eq    1f
        lsr     x17, x13, #5                    // gate/up: 2 exp_dim / 64 tiles
        mov     x7, #0                          // from the expert's start
        ADR_L   x9, gx_mem
        ldr     x19, [x9, #(8 * GXM_WGU)]
        ADR_L   x9, gx_wsz_gu
        ldr     x9, [x9]
        madd    x19, x8, x9, x19
        b       2f
1:      lsr     x17, x12, #6                    // down: dim / 64 tiles
        mov     x6, x16
        mov     x7, x14                         // after gate/up
        ADR_L   x9, gx_mem
        ldr     x19, [x9, #(8 * GXM_WDN)]
        ADR_L   x9, gx_wsz_dn
        ldr     x9, [x9]
        madd    x19, x8, x9, x19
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
        mov     x1, x19
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// int64 gx_submit(uint64 b x0, uint64 mask x1) -> the job's seq, or -errno:
// one submission of batch b's dispatches of mask (GXB_GU, GXB_SW, GXB_DN, in
// that order; gx_emit each): REQ_RESOURCE, the GPU's timestamp and cycle
// count (set b & 1 of the event page, cleared first), the dispatches with
// theirs, the caches cleaned (the GPU's writes in memory) and the WAIT for
// it, the timestamp and cycle count, the completion. Without the kernels the
// job is its completion alone, an empty dispatch. Devfreq sampled; the
// layer's first submission's time noted.
gx_submit:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADR_L   x9, gx_lt
        ldr     x10, [x9, #(8 * GXL_SUB1)]
        cbnz    x10, 1f
        mrs     x10, cntvct_el0
        str     x10, [x9, #(8 * GXL_SUB1)]
1:      bl      gx_fnote
        bl      gpu_cs_begin
        ADR_L   x9, gx_kernel
        ldr     x9, [x9]
        cbz     x9, 8f
        ADR_L   x9, gpu_st                      // its timestamps' set, cleared
        ldr     x21, [x9, #GS_EVT_CPU]
        ldr     x22, [x9, #GS_EVT_GPU]
        and     x10, x19, #1
        lsl     x10, x10, #7
        add     x10, x10, #GXT_BASE
        add     x21, x21, x10
        add     x22, x22, x10
        mov     x9, #0
2:      str     xzr, [x21, x9]
        add     x9, x9, #8
        cmp     x9, #GXT_SET
        b.lo    2b
        mov     x0, x21
        mov     x1, #GXT_SET
        bl      gpu_cache_clean
        ldr     x0, =((CS_REQ_RESOURCE << 56) | 1)
        bl      gpu_cs_emit
        movz    x0, #(CS_SET_SB_ENTRY << 8), lsl #48 // endpoint 0, other 0
        bl      gpu_cs_emit
        mov     x0, #CSR_DATA                   // the set's GPU address
        mov     x1, x22
        bl      gpu_cs_move48
        mov     x0, #GXT_START
        bl      gx_cs_stamp
        tbz     x20, #0, 3f                     // GXB_GU
        mov     x0, #GXK_GU
        mov     x1, x19
        bl      gx_emit
3:      tbz     x20, #1, 4f                     // GXB_SW
        mov     x0, #GXK_SW
        mov     x1, x19
        bl      gx_emit
4:      tbz     x20, #2, 5f                     // GXB_DN
        mov     x0, #GXK_DN
        mov     x1, x19
        bl      gx_emit
5:      mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        mov     x0, #GXT_END
        bl      gx_cs_stamp
8:      bl      gpu_cs_tail
        mov     x19, x0
        bl      gpu_submit
        tbnz    x0, #63, 9f
        mov     x0, x19
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gx_cs_stamp(uint64 offset x0): STORE_STATE of the GPU's timestamp to
// [r44:r45 + offset], of its cycle counter to [r44:r45 + offset + 8]
// (synchronous: no wait mask)
gx_cs_stamp:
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

// void gx_emit(uint64 kind x0, uint64 b x1): batch b's dispatch of kind into
// the command stream: the caches cleaned and invalidated (so a shader core
// reads no line of an earlier batch's, and sees the dispatch before), its
// FAU table (the set of b's parity), SRT 0, FAU, SPD, TSD, workgroups of 64
// along x, the GPU's timestamp and cycle count, RUN_COMPUTE (task increment
// 4), the WAIT for it, the timestamp and cycle count again (in gx_submit's
// set: gate/up's at 16, SwiGLU's at 48, down's at 80).
// - GXK_GU, GXK_DN (KERNELS.md section 6): its work list; u0 the outputs, u1
//   the slot, u2 the rows, u3 the work list, u4 M | entries << 32, u5 the
//   masks, u6 2 records, u7 64; a workgroup per 4 entries. Down's kernel is
//   the layer's (gx_kdn): the scatter form (section 13) takes u0 = buf_my at
//   its GPU address, u8 = the batch's row table.
// - GXK_SW (section 12): u0 gx_gu, u1 gx_dn, u2 the batch's slots, u3-u15
//   the constants; ceil(slots * gx_sw_tps / 64) workgroups.
// - GXK_WARM: gate/up's kernel over the warm-up's work list (b unused), its
//   own FAU table, no timestamps.
// - GXK_RT: mvb over the router's work list of b entries (gx_run_router
//   wrote it and the FAU table at GXD_FAUR), its timestamps at 16 of the
//   router's set.
// - GXK_PLE: the same over a chunk of PLE's (gx_pstep: GXD_FAUP, PLE's set).
// - GXK_AT: aqk over the attention's work list of b entries (gx_run_attn
//   wrote it and the FAU table at GXD_FAUA), its timestamps at 16 of the
//   attention's set.
gx_emit:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x19, x0                         // kind
        mov     x20, x1                         // b
        ADR_L   x9, gx_mem
        ldr     x22, [x9, #(8 * GXM_DESC)]
        cmp     x19, #GXK_WARM
        b.eq    .Lge_warm
        cmp     x19, #GXK_RT
        b.eq    .Lge_rt
        cmp     x19, #GXK_AT
        b.eq    .Lge_at
        cmp     x19, #GXK_PLE
        b.eq    .Lge_ple
        and     x10, x20, #1                    // its FAU table
        mov     x11, #0x180
        mul     x10, x10, x11
        mov     x11, #0x80
        madd    x23, x19, x11, x10
        add     x23, x23, x22
        add     x23, x23, #GXD_FAU
        mov     x25, #16                        // its timestamps
        cmp     x19, #GXK_SW
        mov     x9, #48
        csel    x25, x9, x25, eq
        cmp     x19, #GXK_DN
        mov     x9, #80
        csel    x25, x9, x25, eq
        cmp     x19, #GXK_SW
        b.eq    .Lge_sw
        mov     x0, x20
        mov     x1, x19
        bl      gx_build_work
        mov     x21, x0                         // entries
        str     x1, [sp, #72]                   // the list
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
        ldr     x16, [sp, #72]
        lsl     x17, x12, #1                    // M = 2 exp_dim
        ADR_L   x10, gx_kgu                     // the layer's kernel: mm_q4k_gu
        ldr     x24, [x10]                      // (G4K: 2 records, 3072 bytes)
        mov     x6, #3072                       // or mm_iq4_gu (G8: 4608)
        mov     x7, #4608
        cmp     x24, #GXN_GU8
        csel    x6, x7, x6, eq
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
        ldr     x16, [sp, #72]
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
        b       .Lge_cs
.Lge_warm:
        mov     x25, #-1                        // no timestamps
        add     x23, x22, #GXD_FAUW
        ADR_L   x9, gx_mem
        ldr     x13, [x9, #(8 * GXM_GU)]        // u0 gx_gu, u1 slot 0, u2 the
        ldr     x14, [x9, #(8 * GXM_RING)]      // layer's rows, u3 its list
        stp     x13, x14, [x23]
        ldr     x15, [x9, #(8 * GXM_ACT)]
        ldr     x16, [x9, #(8 * GXM_WARM)]
        stp     x15, x16, [x23, #16]
        ADR_L   x10, g_ctx
        ldr     x17, [x10, #CTX_EXP_DIM]
        lsl     x17, x17, #1                    // M = 2 exp_dim
        ADR_L   x10, gx_warm_n
        ldr     x21, [x10]
        orr     x17, x17, x21, lsl #32
        ldr     x7, =0x101010100F0F0F0F
        stp     x17, x7, [x23, #32]
        mov     x6, #3072
        mov     x7, #64
        stp     x6, x7, [x23, #48]
        lsr     x21, x21, #2
        mov     x24, #GXN_GU
        mov     x5, #8
        b       .Lge_cs
.Lge_rt:
        add     x23, x22, #GXD_FAUR             // its table (gx_run_router wrote it)
        b       6f
.Lge_ple:
        add     x23, x22, #GXD_FAUP             // PLE's (gx_pstep wrote it)
6:      mov     x25, #16                        // its timestamps (the set's)
        add     x21, x20, #3                    // a workgroup per 4 entries (a warp
        lsr     x21, x21, #2                    // past them exits at once)
        mov     x24, #GXN_MVB
        mov     x5, #GX_RFAU
        b       .Lge_cs
.Lge_at:
        add     x23, x22, #GXD_FAUA             // its table (gx_run_attn wrote it)
        mov     x25, #16                        // its timestamps (the attention's set)
        add     x21, x20, #3                    // a workgroup per 4 entries (a warp
        lsr     x21, x21, #2                    // past them exits at once)
        mov     x24, #GXN_AQK
        mov     x5, #GX_AFAU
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
        tbnz    x25, #63, 4f
        mov     x0, x25
        bl      gx_cs_stamp
4:      movz    x0, #(CS_RUN_COMPUTE << 8), lsl #48
        orr     x0, x0, #GX_TASK                // task increment, axis x
        bl      gpu_cs_emit
        bl      gpu_cs_wait_all
        tbnz    x25, #63, 5f
        add     x0, x25, #16
        bl      gx_cs_stamp
5:      ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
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

// --- the router's logits (mvb) ----------------------------------------------

// void gx_rinit(void): at the end of gpux_init, with the context and the
// threads up: the router's logits go to the GPU (gx_rk = 1) when mvb_k2048 is
// loaded (K = dim), the experts are whole tiles of 32 rows and every layer's
// router is in BF16 rows (q4_r16, R16_ROUTER). Its GPU memory, outside
// gx_mem: the B16T tiles of every layer's router (gx_rt, KERNELS.md section
// 15, made by the pool: gx_rt_item) and the logits [token][expert] of up to
// gx_rrows tokens with the work list of a pass after them (gx_rlog, gx_rwl);
// the CPU's logits for --gpu-check in memory of their own (gx_rchk_buf, 4
// rows more). A message once mvb is loaded.
gx_rinit:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x9, gx_kgpu
        ldr     x9, [x9, #(8 * GXN_MVB)]
        cbz     x9, .Lri_ret                    // no kernel: nothing to say
        ADR_L   x19, g_ctx
        ldr     x20, [x19, #CTX_N_EXP]
        cbz     x20, .Lri_no
        tst     x20, #31
        b.ne    .Lri_no
        ldr     x21, [x19, #CTX_N_LAYERS]
        cmp     x21, #Q4R16_MAX
        b.hi    .Lri_no
        mov     x22, #0
1:      cmp     x22, x21                        // every layer's router in BF16
        b.hs    2f
        R16     x9, x22, R16_ROUTER, x10
        cbz     x9, .Lri_no
        add     x22, x22, #1
        b       1b
2:      ldr     x22, [x19, #CTX_DIM]
        lsl     x9, x22, #6                     // a tile: 32 rows of dim BF16
        lsr     x10, x20, #5                    // tiles a layer
        mul     x11, x9, x10                    // a layer's bytes
        ADR_L   x12, gx_rtb
        stp     x9, x10, [x12]                  // gx_rtb, gx_rtl
        str     x11, [x12, #16]                 // gx_rlb
        mul     x23, x11, x21                   // the tiles' bytes
        ldr     x9, [x19, #CTX_MAX_SEQ]         // the logits' tokens
        ldr     x10, =GX_RLOG_MAX
        cmp     x9, x10
        csel    x9, x9, x10, lo
        ADR_L   x12, gx_rrows
        str     x9, [x12]
        lsl     x10, x20, #2                    // a token's logits
        mul     x24, x9, x10                    // theirs
        lsr     x10, x20, #5                    // the work list: tiles x
        mov     x11, #(NPU_BATCH * 16)          // NPU_BATCH tokens, 16 bytes
        mul     x10, x10, x11                   // an entry
        add     x22, x24, x10                   // logits and work list
        add     x9, x23, #4095                  // so much more GPU memory
        and     x9, x9, #~4095
        add     x10, x22, #4095
        and     x10, x10, #~4095
        add     x9, x9, x10
        ADR_L   x10, gpu_alloc_limit
        ldr     x11, [x10]
        add     x11, x11, x9
        str     x11, [x10]
        mov     x0, x23                         // CPU-cached: written by the
        ldr     x1, =GMEM_DATA_CACHED           // pool, then DC CVAC
        bl      gpu_alloc
        cbz     x0, .Lri_mem
        ADR_L   x9, gx_rt
        str     x0, [x9]
        mov     x0, x22                         // CPU-cached: the GPU writes the
        ldr     x1, =GMEM_DATA_CACHED           // logits, the CPU reads them
        bl      gpu_alloc                       // after DC CIVAC
        cbz     x0, .Lri_mem
        ADR_L   x9, gx_rlog
        str     x0, [x9]
        add     x0, x0, x24
        ADR_L   x9, gx_rwl
        str     x0, [x9]
        ADR_L   x9, gx_rrows                    // the CPU's for --gpu-check (any
        ldr     x0, [x9]                        // request of --serve may ask)
        add     x0, x0, #4
        lsl     x9, x20, #2
        mul     x0, x0, x9
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    .Lri_mem
        ADR_L   x9, gx_rchk_buf
        str     x0, [x9]
        ADR_L   x0, gx_rt_item                  // the tiles, a job of the pool
        ADR_L   x9, gx_rtl
        ldr     x1, [x9]
        mul     x1, x1, x21
        bl      tp_for
        mov     x9, #1
        ADR_L   x10, gx_rk
        str     x9, [x10]
        mov     x0, #2
        ADR_L   x1, gxm_rk1
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_rrows
        ldr     x1, [x9]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxm_rk2
        bl      write_cstr
        ucvtf   d0, x23
        ADR_L   x9, gx_mib
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        ADR_L   x0, gxm_rk3
        bl      gx_msg
        b       .Lri_ret
.Lri_mem:
        ADR_L   x0, gxm_rkmem
        bl      gx_msg
        b       .Lri_ret
.Lri_no:
        ADR_L   x0, gxm_rkno
        bl      gx_msg
.Lri_ret:
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void gx_rt_item(uint64 i x0): a job of the pool (gx_rinit): tile i % gx_rtl
// of layer i / gx_rtl's router (rows 32 T .. 32 T + 31) in B16T (KERNELS.md
// section 15): per 16 values k = 16 c .., 1 KiB of four planes of 256 bytes,
// lane L's 16 bytes in each: row 2 L's k = 16 c .. 16 c + 7, then 16 c + 8
// .. 16 c + 15, then row 2 L + 1's the same (the BF16 values as they are);
// then out of the caches (gx_b16t, also PLE's: gx_pt_item). Leaf but for the
// cleaning.
gx_rt_item:
        ADR_L   x9, gx_rtl
        ldr     x9, [x9]
        udiv    x10, x0, x9                     // the layer
        msub    x11, x10, x9, x0                // T
        R16     x12, x10, R16_ROUTER, x13       // its BF16 rows
        ADR_L   x9, g_ctx
        ldr     x14, [x9, #CTX_DIM]
        lsl     x15, x14, #6                    // a tile's bytes, 32 rows'
        madd    x1, x11, x15, x12               // its first row
        ADR_L   x9, gx_rt
        ldr     x9, [x9]
        madd    x2, x0, x15, x9                 // the tile
// gx_b16t: the tile x2 of the 32 BF16 rows of x14 = dim values from x1 (x15 =
// 64 dim, its bytes)
gx_b16t:
        mov     x7, x2
        lsr     x8, x14, #4                     // values / 16
        lsl     x16, x14, #2                    // two rows' bytes
        mov     x3, #0                          // c
1:      cmp     x3, x8
        b.hs    4f
        mov     x4, #0                          // L
2:      madd    x5, x4, x16, x1                 // row 2 L
        add     x5, x5, x3, lsl #5              // from k = 16 c
        ldp     q0, q1, [x5]
        add     x5, x5, x14, lsl #1             // row 2 L + 1
        ldp     q2, q3, [x5]
        add     x6, x2, x4, lsl #4              // lane L's bytes of each plane
        str     q0, [x6]
        str     q1, [x6, #256]
        str     q2, [x6, #512]
        str     q3, [x6, #768]
        add     x4, x4, #1
        cmp     x4, #16
        b.lo    2b
        add     x2, x2, #1024
        add     x3, x3, #1
        b       1b
4:      mov     x0, x7
        mov     x1, x15
        b       gpu_cache_clean

// void gpux_hold(uint64 n x9, uint64 out x0): q35_prefill, before the GPU's
// parts are asked: a prompt of fewer than gx_min tokens to run (--gpu-min), of
// a request without the GPU (gx_none, --serve's flags bit 10), or that is
// faster without it (out), leaves it out: gx_on is 0 until gpux_free, at its
// end (its experts one by one: mx_open). gd_few: the first two keep a prompt from
// --gpu-direct too. Leaves, x9-x11.
gpux_hold:
        ADR_L   x10, gx_min
        ldr     x10, [x10]
        cmp     x9, x10
        cset    x10, lo
        ADR_L   x11, gx_none
        ldr     x11, [x11]
        orr     x10, x10, x11
        ADR_L   x11, gd_few
        str     x10, [x11]
        ADR_L   x10, gx_on
        ldr     x11, [x10]
        cbz     x11, 9f
        cbnz    x0, 1f
        ADR_L   x11, gx_min
        ldr     x11, [x11]
        cmp     x9, x11
        b.lo    1f
        ADR_L   x11, gx_none
        ldr     x11, [x11]
        cbz     x11, 9f
1:      str     xzr, [x10]
        ADR_L   x10, gx_held
        mov     x11, #1
        str     x11, [x10]
9:      ret
gpux_free:
        ADR_L   x10, gx_held
        ldr     x11, [x10]
        cbz     x11, 9f
        str     xzr, [x10]
        ADR_L   x10, gx_on
        str     x11, [x10]
9:      ret

// void gpux_rbegin(uint64 start x0, uint64 n x1): q35_prefill, before its
// layers: whether the router's logits of this prompt's tokens start .. n - 1
// go to the GPU (gx_ract): with the router there (gx_rk, gx_on), from
// GX_RMIN tokens (fewer are faster on the CPU) to gx_rrows, and their rows
// of buf_mbxb mapped on the GPU (gx_rimport, once the GPU thread is idle:
// gx_idle). The layer's count of tokens posted from zero.
gpux_rbegin:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, gx_ract
        str     xzr, [x9]
        ADR_L   x9, gx_rk
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_on
        ldr     x9, [x9]
        cbz     x9, 9f
        mov     x19, x0                         // start
        sub     x20, x1, x0                     // the tokens
        cmp     x20, #GX_RMIN
        b.lo    9f
        ADR_L   x9, gx_rrows
        ldr     x9, [x9]
        cmp     x20, x9
        b.hi    9f
        bl      gx_idle
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        lsl     x10, x10, #2                    // a row
        ldr     x0, [x9, #CTX_BUF_MBXB]         // (not moved by q35_shift now)
        madd    x0, x19, x10, x0                // row start
        mul     x1, x20, x10
        bl      gx_rimport
        cbz     x0, 9f
        ADR_L   x9, gx_rstart
        str     x19, [x9]
        ADR_L   x9, gx_rl_layer
        mov     x10, #-1
        stp     x10, xzr, [x9]                  // gx_rl_layer, gx_rl_tokens
        mov     x9, #1
        ADR_L   x10, gx_ract
        str     x9, [x10]
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gpux_rend(void): the end of q35_prefill: no router job after it (each
// layer waited for its own: gpux_rwait), and no chunk of PLE (gpux_pfin
// ended them with the PLE layer). Leaf.
gpux_rend:
        ADR_L   x9, gx_ract
        str     xzr, [x9]
        ADR_L   x9, gx_pact
        str     xzr, [x9]
        ret

// void gx_idle(void): the GPU thread idle and acknowledged: a generation
// without a job (it ends a warm-up; the router's queue is empty here), then
// its gx_done. The main thread, before an import. Leaf.
gx_idle:
        ADR_L   x9, gx_up
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x0, gx_gen
        ldr     w9, [x0]
        add     w9, w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
1:      ADR_L   x9, gx_gen
        ldr     w10, [x9]
        ADR_L   x0, gx_done
        ldar    w9, [x0]
        cmp     w9, w10
        b.eq    9f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w9
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
9:      ret

// uint64 gx_rimport(void *lo x0, uint64 bytes x1) -> 1 when lo .. lo + bytes
// (buf_mbxb's rows of the prompt: gpux_rbegin) are in the GPU's address space
// (import slot 1; buf_my's is slot 0): gx_rx_gpu = the GPU's address of lo.
// As gx_import does for buf_my: the import that holds them is kept, else they
// are imported in its place from lo's page, after the old one is dropped
// (gx_rimp_drop); a range that failed is not tried again, nor one above
// GX_IMPORT_MAX bytes. Writable by the GPU, as buf_my's, though it only reads
// them: kbase pins such pages with FOLL_WRITE, which gives each page the
// process has not written yet a page of its own. A read-only import pins the
// zero page for them, and the CPU's writes in the prompt's passes then go to
// copies the GPU never sees (GPU window 76: every logit +0). The main thread,
// with the GPU's threads idle; slot 0 chosen again after.
gx_rimport:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0                         // lo
        mov     x20, x1                         // bytes
        add     x21, x19, x20                   // hi
        ADR_L   x9, gx_rimp                     // inside the live import?
        ldp     x10, x11, [x9]
        cbz     x10, 1f
        cmp     x19, x10
        b.lo    1f
        cmp     x21, x11
        b.ls    8f
1:      ADR_L   x9, gx_rimp_bad                 // a range that failed
        ldp     x10, x11, [x9]
        cmp     x19, x10
        ccmp    x21, x11, #0, eq
        b.eq    9f
        ldr     x9, =GX_IMPORT_MAX
        cmp     x20, x9
        b.hi    7f
        bl      sys_clock_ns
        mov     x22, x0
        bl      gx_rimp_drop                    // the old one
        mov     x0, #1
        bl      gpu_import_slot
        and     x0, x19, #~4095                 // from lo's page on
        sub     x1, x21, x0
        bl      gpu_import_rw                   // pinned for writing (above)
        tbnz    x0, #63, 6f
        bl      gpu_import_mmap
        cbz     x0, 6f
        ADR_L   x10, gx_rimp                    // the GPU's address of that page
        str     x0, [x10, #16]
        bl      gpu_import_map
        tbnz    x0, #63, 6f
        mov     x0, #0
        bl      gpu_import_slot
        ADR_L   x9, gx_rimp
        and     x10, x19, #~4095
        stp     x10, x21, [x9]
        ADR_L   x9, gx_verbose                  // --gpu-layers: what it cost
        ldr     x9, [x9]
        cbz     x9, 8f
        mov     x0, #2
        ADR_L   x1, gxm_rimp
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
8:      ADR_L   x9, gx_rimp
        ldp     x10, x11, [x9]
        ldr     x12, [x9, #16]
        sub     x13, x19, x10
        add     x12, x12, x13
        ADR_L   x9, gx_rx_gpu
        str     x12, [x9]
        mov     x0, #1
        b       10f
6:      bl      gpu_import_drop                 // slot 1, whatever stage it reached
        mov     x0, #0
        bl      gpu_import_slot
7:      ADR_L   x9, gx_rimp_bad
        stp     x19, x21, [x9]
        ADR_L   x0, gxm_rnoimp
        bl      gx_msg
9:      mov     x0, #0
10:     ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gx_rimp_drop(void): the live import of buf_mbxb (slot 1), if any,
// dropped, its pages cleaned first (gx_rimp_clean), while the GPU runs nothing
gx_rimp_drop:
        stp     x29, x30, [sp, #-16]!
        bl      gx_rimp_clean
        cbz     x0, 9f
        mov     x0, #1
        bl      gpu_import_slot
        bl      gpu_import_drop
        mov     x0, #0
        bl      gpu_import_slot
9:      ldp     x29, x30, [sp], #16
        ret

// void gpux_unpin(void): both imports dropped, before pages of buf_my and
// buf_mbxb go back to the system (main.s: rows_back): the GPU would keep the old
// ones. A warm-up that still runs is ended first. The main thread, between two
// prompts.
gpux_unpin:
        stp     x29, x30, [sp, #-16]!
        bl      gx_idle
        bl      gx_rimp_drop
        bl      gx_imp_drop
        ldp     x29, x30, [sp], #16
        ret

// uint64 gx_rimp_clean(void) -> 1 if an import of buf_mbxb was live: its
// whole pages cleaned and gx_rimp cleared, for its release, as gx_imp_clean
// does for buf_my's (the release invalidates them in the CPUs' caches, and the
// CPUs' writes in them, buf_mbxb's rows past the prompt's and those of its
// neighbours in the edge pages, would be lost). No thread writes them
// meanwhile.
gx_rimp_clean:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, gx_rimp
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

// void gpux_rpost(uint64 l x0, uint64 pos0 x1, uint64 B x2): q35_prefill,
// after the MLP mixer of a pass: layer l's router logits of its B tokens from
// pos0 (their rows of buf_mbxb, which q4_mean_item cleaned) as a job of the
// GPU thread's queue (gx_rq: layer, B, the pass's first row in the prompt),
// behind those posted before it (when the queue is full, after one is done);
// a new generation wakes the thread. The layer's tokens counted for
// gpux_rwait; a pass larger than the work list (NPU_BATCH tokens; none is)
// is not posted, so that layer's router stays on the CPU. Nothing unless
// gpux_rbegin chose the GPU for this prompt. Leaf.
gpux_rpost:
        ADR_L   x9, gx_ract
        ldr     x9, [x9]
        cbz     x9, 9f
        cmp     x2, #NPU_BATCH
        b.hi    9f
        mov     x15, x0                         // l
        mov     x17, x2                         // B
        ADR_L   x9, gx_rl_layer                 // the layer's tokens so far; at
        ldp     x10, x11, [x9]                  // its first job, where its jobs
        cmp     x10, x15                        // start in the queue
        b.eq    0f
        mov     x11, #0
        ADR_L   x12, gx_rq_post
        ldr     w12, [x12]
        str     x12, [x9, #16]                  // gx_rl_first
0:      add     x11, x11, x17
        stp     x15, x11, [x9]
        ADR_L   x9, gx_rstart
        ldr     x9, [x9]
        sub     x16, x1, x9                     // the pass's first row
        ADR_L   x10, gx_rq_post
        ldr     w11, [x10]                      // posted (this thread's count)
1:      ADR_L   x0, gx_rq_done                  // room in the queue
        ldar    w12, [x0]
        sub     w13, w11, w12
        cmp     w13, #GX_RQ_MAX
        b.lo    2f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w12
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      ADR_L   x12, gx_rq
        and     w13, w11, #(GX_RQ_MAX - 1)
        add     x12, x12, x13, lsl #4
        stp     w15, w17, [x12]                 // layer, B
        str     w16, [x12, #8]                  // the first row
        add     w11, w11, #1
        stlr    w11, [x10]                      // after the entry
        ADR_L   x0, gx_gen                      // the GPU thread woken
        ldr     w9, [x0]
        add     w9, w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
9:      ret

// uint64 gpux_rwait(uint64 l x0, uint64 n x1) -> 1 when the GPU's router
// logits of layer l's n tokens are in gx_rlog (moe_layer_batch then makes its
// choices from them: moe_rsel_item), else 0, the CPU's router: no job in
// this prompt, not every token's, a failure, or --gpu-check (gpux_rcheck
// compares after moe_router_item). Waits for every job of the queue; the
// layer's counts (the GPU's busy time and submissions from gx_rly, the
// wait) into gx_lv 30-32 for --gpu-layers and into the prompt's. A failed job
// turns the GPU off for the rest of the run (gx_stop). A self-check: when the
// logits of a job's first token are all +0 (gx_rzero), which no router of
// real weights and input gives, the GPU did not see the weights or the input
// (GPU window 76: a read-only import), and the router stays on the CPU for
// the rest of the run (a message; with --gpu-check the layer is still
// compared).
gpux_rwait:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADR_L   x9, gx_lv
        stp     xzr, xzr, [x9, #(8 * 30)]
        str     xzr, [x9, #(8 * 32)]
        ADR_L   x9, gx_ract
        ldr     x9, [x9]
        cbz     x9, .Lrw_no
        bl      sys_clock_ns
        mov     x21, x0
1:      ADR_L   x0, gx_rq_done                  // every job done
        ldar    w9, [x0]
        ADR_L   x10, gx_rq_post
        ldr     w10, [x10]
        cmp     w9, w10
        b.eq    2f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w9
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      bl      sys_clock_ns
        sub     x21, x0, x21                    // waited
        ADR_L   x22, gx_rly                     // the layer's jobs, ticks to ns
        ldr     x0, [x22]                       // the GPU busy
        bl      gx_ticks_ns
        ldr     x10, [x22, #24]                 // submissions
        ADR_L   x9, gx_lv
        str     x0, [x9, #(8 * 30)]
        str     x10, [x9, #(8 * 31)]
        str     x21, [x9, #(8 * 32)]
        ADR_L   x9, gx_st
        ldr     x11, [x9, #GXS_RBUSY]
        add     x11, x11, x0
        str     x11, [x9, #GXS_RBUSY]
        ldr     x11, [x9, #GXS_RSUBS]
        add     x11, x11, x10
        str     x11, [x9, #GXS_RSUBS]
        ldr     x11, [x9, #GXS_RWAIT]
        add     x11, x11, x21
        str     x11, [x9, #GXS_RWAIT]
        ldr     x0, [x22, #8]                   // the GPU thread's time
        bl      gx_ticks_ns
        ADR_L   x9, gx_st
        ldr     x11, [x9, #GXS_RWALL]
        add     x11, x11, x0
        str     x11, [x9, #GXS_RWALL]
        stp     xzr, xzr, [x22]
        stp     xzr, xzr, [x22, #16]
        ADR_L   x9, gx_rl_layer                 // all of the layer's tokens?
        ldp     x10, x11, [x9]
        mov     x12, #-1
        stp     x12, xzr, [x9]                  // the next layer's from zero
        ADR_L   x9, gx_rq_fail
        ldr     x9, [x9]
        cbnz    x9, .Lrw_fail
        cmp     x10, x19
        b.ne    .Lrw_no
        cmp     x11, x20
        b.ne    .Lrw_no
        bl      gx_rzero                        // a job's logits all +0?
        mov     x21, x0
        cbz     x21, 31f
        ADR_L   x9, gx_rk                       // then the router on the CPU
        str     xzr, [x9]                       // from now
        ADR_L   x9, gx_ract
        str     xzr, [x9]
        ADR_L   x9, gx_cv
        sub     x10, x21, #1
        stp     x19, x10, [x9]
        ADR_L   x0, gxr_rzero
        mov     x1, x9
        bl      gx_fields
31:     ADR_L   x9, gx_check                    // --gpu-check: the CPU chooses,
        ldr     x9, [x9]                        // gpux_rcheck compares
        cbz     x9, 3f
        ADR_L   x9, gx_rchk
        stp     x19, x20, [x9]
        mov     x10, #1
        str     x10, [x9, #16]
        b       .Lrw_no
3:      cbnz    x21, .Lrw_no
        mov     x0, #1
        b       .Lrw_ret
.Lrw_fail:
        ADR_L   x0, gxm_rfail
        bl      gx_msg
        bl      gx_stop
.Lrw_no:
        mov     x0, #0
.Lrw_ret:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 gx_rzero(void) -> 0, or 1 + the first row of the layer's first job
// (gx_rl_first .. gx_rq_post; the attention's jobs among them, GX_RQ_ATT,
// skipped) whose first token's logits (out of the CPUs' caches first) are all
// +0: gpux_rwait's self-check, after every job is done.
gx_rzero:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x9, gx_rl_first
        ldr     w19, [x9]                       // the layer's first job
        ADR_L   x9, gx_rq_post
        ldr     w20, [x9]
        ADR_L   x9, g_ctx
        ldr     x21, [x9, #CTX_N_EXP]
        lsl     x21, x21, #2                    // a row's bytes
1:      cmp     w19, w20
        b.eq    8f
        ADR_L   x9, gx_rq
        and     w10, w19, #(GX_RQ_MAX - 1)
        add     x9, x9, x10, lsl #4
        ldr     w10, [x9]                       // an attention job: not the
        tbnz    w10, #31, 6f                    // router's
        ldr     w22, [x9, #8]                   // its first row
        ADR_L   x9, gx_rlog
        ldr     x9, [x9]
        madd    x0, x22, x21, x9
        mov     x1, x21
        bl      gpu_cache_inval
        ADR_L   x9, gx_rlog
        ldr     x9, [x9]
        madd    x0, x22, x21, x9
        mov     x1, x21
        movi    v0.16b, #0
2:      ldp     q1, q2, [x0], #32
        orr     v0.16b, v0.16b, v1.16b
        orr     v0.16b, v0.16b, v2.16b
        subs    x1, x1, #32
        b.ne    2b
        fmov    x9, d0
        mov     x10, v0.d[1]
        orr     x9, x9, x10
        cbz     x9, 7f
6:      add     w19, w19, #1
        b       1b
7:      add     x0, x22, #1
        b       9f
8:      mov     x0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gpux_rcheck(void): --gpu-check, after moe_router_item chose from the
// CPU's logits: those of gx_rchk's layer and n tokens again (gx_rchk_item, a
// job of the pool, into gx_rchk_buf) against the GPU's (gx_rlog, out of the
// caches first), bit for bit: "[asm-llm] gpu check router l=L: N values
// equal", or "D of N values differ; the first: token t, expert e: GPU 0x..,
// CPU 0x..". The run goes on with the CPU's choices. Nothing pending: none.
gpux_rcheck:
        ADR_L   x9, gx_rchk
        ldr     x10, [x9, #16]
        cbnz    x10, 1f
        ret
1:      str     xzr, [x9, #16]
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x0, gx_rchk_item
        ldr     x1, [x9, #8]                    // n
        add     x1, x1, #3
        lsr     x1, x1, #2
        bl      tp_for
        ADR_L   x9, gx_rchk
        ldp     x19, x20, [x9]                  // the layer, n
        ADR_L   x9, g_ctx
        ldr     x21, [x9, #CTX_N_EXP]
        mul     x22, x20, x21                   // the values
        ADR_L   x9, gx_rlog
        ldr     x23, [x9]
        mov     x0, x23
        lsl     x1, x22, #2
        bl      gpu_cache_inval
        ADR_L   x9, gx_rchk_buf
        ldr     x24, [x9]
        ADR_L   x9, gx_chk                      // gpux_check's words: the count,
        str     xzr, [x9]                       // the first: index, both words
        mov     x10, #0                         // i
2:      cmp     x10, x22
        b.hs    4f
        ldr     w11, [x23, x10, lsl #2]
        ldr     w12, [x24, x10, lsl #2]
        cmp     w11, w12
        b.eq    3f
        ldr     x13, [x9]
        add     x13, x13, #1
        str     x13, [x9]
        cmp     x13, #1
        b.ne    3f
        stp     x10, x11, [x9, #16]
        str     x12, [x9, #32]
3:      add     x10, x10, #1
        b       2b
4:      ADR_L   x11, gx_cv                      // gx_fields' values: layer, D, N,
        ldr     x10, [x9]                       // token, expert
        stp     x19, x10, [x11]
        str     x22, [x11, #16]
        ldr     x12, [x9, #16]
        udiv    x13, x12, x21
        msub    x14, x13, x21, x12
        stp     x13, x14, [x11, #24]
        ADR_L   x0, gxr_rchk_eq
        cbz     x10, 5f
        ADR_L   x0, gxr_rchk_ne
5:      mov     x1, x11
        bl      gx_fields
        ADR_L   x9, gx_chk                      // and the two words, in hex
        ldr     x10, [x9]
        cbz     x10, 6f
        mov     x0, #2
        ADR_L   x1, gxr_c_gpu
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_chk
        ldr     x1, [x9, #24]
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, gxr_c_cpu
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_chk
        ldr     x1, [x9, #32]
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, gxm_nl
        bl      write_cstr
6:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void gx_rchk_item(uint64 g x0): a job of the pool (gpux_rcheck): tokens
// 4 g .. 4 g + 3 (fewer in the last group) of gx_rchk's layer, their router
// logits as moe_router_item computes them (moe_dot4_a16 on the layer's BF16
// rows and the tokens' rows of buf_mbxb, from the prompt's start) into their
// rows of gx_rchk_buf; past the n tokens the last one's again, into the 4
// rows more that it has
gx_rchk_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        lsl     x20, x0, #2                     // t0
        ADR_L   x9, gx_rchk
        ldp     x21, x22, [x9]                  // the layer, n
        sub     x22, x22, x20
        cmp     x22, #4
        mov     x9, #4
        csel    x22, x22, x9, lo                // tokens of the group
        ldr     x23, [x19, #CTX_DIM]
        mul     x24, x20, x23
        ldr     x9, [x19, #CTX_BUF_MBXB]
        add     x24, x9, x24, lsl #2            // the first token's row
        lsl     x26, x23, #2                    // a row's bytes
        R16     x25, x21, R16_ROUTER, x9        // the layer's BF16 rows
        ldr     x27, [x19, #CTX_N_EXP]
        lsl     x28, x27, #2                    // a token's logits
        ADR_L   x9, gx_rchk_buf
        ldr     x9, [x9]
        madd    x20, x20, x28, x9               // the group's first row of them
        mov     x21, #0                         // expert
1:      mul     x0, x21, x23
        add     x0, x25, x0, lsl #1             // its row
        mov     x1, x24                         // the rows of the four, the last
        sub     x9, x22, #1                     // one again past the group
        cmp     x9, #1
        csinc   x10, x9, xzr, lo
        madd    x2, x10, x26, x24
        cmp     x9, #2
        mov     x10, #2
        csel    x10, x9, x10, lo
        madd    x3, x10, x26, x24
        cmp     x9, #3
        mov     x10, #3
        csel    x10, x9, x10, lo
        madd    x4, x10, x26, x24
        mov     x5, x23
        add     x6, x20, x21, lsl #2
        mov     x7, x28
        bl      moe_dot4_a16
        add     x21, x21, #1
        cmp     x21, x27
        b.lo    1b
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void gx_rq_drain(void): the GPU thread runs the jobs posted so far in order
// (the router's: gx_run_router; the attention's, GX_RQ_ATT in the layer's
// word: gx_run_attn) and counts each one done (gx_rq_done, a futex word for
// gpux_rwait, gpux_rpost and the pool's items in gx_await_group: every waiter
// woken). After a failure (gx_rq_fail: 1 a router job's, 2 an attention
// job's) the rest are only counted.
gx_rq_drain:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
1:      ADR_L   x9, gx_rq_done
        ldr     w19, [x9]                       // this thread's count
        ADR_L   x9, gx_rq_post
        ldar    w10, [x9]
        cmp     w19, w10
        b.eq    9f
        ADR_L   x9, gx_rq_fail
        ldr     x9, [x9]
        cbnz    x9, 2f
        ADR_L   x0, gx_rq
        and     w9, w19, #(GX_RQ_MAX - 1)
        add     x0, x0, x9, lsl #4
        ldr     w20, [x0]
        tbnz    w20, #31, 11f                   // GX_RQ_ATT
        bl      gx_run_router
        b       12f
11:     bl      gx_run_attn
12:     tbz     x0, #63, 2f
        ADR_L   x9, gx_rq_fail                  // 1: the router's, 2: the
        mov     x10, #1                         // attention's
        tst     w20, #GX_RQ_ATT
        cinc    x10, x10, ne
        str     x10, [x9]
2:      add     w19, w19, #1
        ADR_L   x0, gx_rq_done
        stlr    w19, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #0x7fffffff
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// int64 gx_run_router(const uint32 *job x0) -> 0, or -1 when its submission
// or its wait failed: the GPU thread runs a job of the router's queue
// (layer l, B tokens from row r of the prompt) by mvb over the layer's B16T
// tiles (KERNELS.md section 15). Its work list (gx_rwl, an entry per warp:
// per tile T, per token t of the pass, 16 bytes: u32 the tile's offset in the
// layer's tiles, t, its output row r + t, the tile's first row 32 T; per group
// of 4 tiles token after token, so that the 4 warps of a workgroup share the
// token's x, which in GPU window 9 took 2.56 ms a pass of 256 tokens against
// 7.04 ms tile after tile, with each tile's tokens in turn (GX_RORDER = 0,
// which re-reads x), then out of the caches; its FAU table (GXD_FAUR: u0 the
// logits, u1 the layer's tiles, u2 the pass's first row of buf_mbxb at the
// import's GPU address, u3 a row's bytes, u4 the work list, u5 M = experts |
// entries << 32); one submission (REQ_RESOURCE, the router's timestamps
// cleared, the dispatch by gx_emit, the caches cleaned so the logits are in
// memory, the completion) and its wait. Its times into gx_rly (busy and the
// thread's ticks, cycles, submissions).
gx_run_router:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mrs     x23, cntvct_el0
        ldp     w19, w20, [x0]                  // l, B
        ldr     w21, [x0, #8]                   // r
        ADR_L   x9, gx_rwl
        ldr     x22, [x9]
        mov     x10, x22
        ADR_L   x9, gx_rtb
        ldp     x12, x11, [x9]                  // a tile's bytes, tiles a layer
        .if GX_RORDER == 0
        mov     x13, #0                         // T
1:      cmp     x13, x11
        b.hs    3f
        mul     x14, x13, x12                   // its offset
        lsl     x15, x13, #5                    // its first row
        mov     x16, #0                         // t
2:      cmp     x16, x20
        b.hs    21f
        add     x17, x21, x16                   // the output row
        stp     w14, w16, [x10]
        stp     w17, w15, [x10, #8]
        add     x10, x10, #16
        add     x16, x16, #1
        b       2b
21:     add     x13, x13, #1
        b       1b
        .else
        mov     x7, #0                          // the group's first tile
1:      cmp     x7, x11
        b.hs    3f
        mov     x16, #0                         // t
2:      cmp     x16, x20
        b.hs    22f
        add     x17, x21, x16                   // the output row
        mov     x13, x7                         // T
21:     add     x9, x7, #4
        cmp     x13, x9
        ccmp    x13, x11, #2, lo                // T < group's end and < tiles
        b.hs    23f
        mul     x14, x13, x12
        lsl     x15, x13, #5
        stp     w14, w16, [x10]
        stp     w17, w15, [x10, #8]
        add     x10, x10, #16
        add     x13, x13, #1
        b       21b
23:     add     x16, x16, #1
        b       2b
22:     add     x7, x7, #4
        b       1b
        .endif
3:      sub     x24, x10, x22                   // its bytes
        mov     x0, x22
        mov     x1, x24
        bl      gpu_cache_clean
        lsr     x24, x24, #4                    // entries (8 B)
        ADR_L   x9, gx_mem                      // the FAU table (uncached)
        ldr     x9, [x9, #(8 * GXM_DESC)]
        add     x9, x9, #GXD_FAUR
        ADR_L   x10, gx_rlog
        ldr     x10, [x10]
        ADR_L   x11, gx_rt
        ldr     x11, [x11]
        ADR_L   x12, gx_rlb
        ldr     x12, [x12]
        madd    x11, x19, x12, x11
        stp     x10, x11, [x9]                  // u0, u1
        ADR_L   x10, g_ctx
        ldr     x12, [x10, #CTX_DIM]
        lsl     x12, x12, #2
        ldr     x13, [x10, #CTX_N_EXP]
        ADR_L   x10, gx_rx_gpu
        ldr     x10, [x10]
        madd    x10, x21, x12, x10
        stp     x10, x12, [x9, #16]             // u2, u3
        orr     x13, x13, x24, lsl #32
        stp     x22, x13, [x9, #32]             // u4, u5
        bl      gpu_cs_begin
        ADR_L   x9, gpu_st                      // the router's timestamps,
        ldr     x25, [x9, #GS_EVT_CPU]          // cleared
        ldr     x26, [x9, #GS_EVT_GPU]
        add     x25, x25, #GXT_RBASE
        add     x26, x26, #GXT_RBASE
        mov     x9, #0
4:      str     xzr, [x25, x9]
        add     x9, x9, #8
        cmp     x9, #GXT_SET
        b.lo    4b
        mov     x0, x25
        mov     x1, #GXT_SET
        bl      gpu_cache_clean
        ldr     x0, =((CS_REQ_RESOURCE << 56) | 1)
        bl      gpu_cs_emit
        movz    x0, #(CS_SET_SB_ENTRY << 8), lsl #48 // endpoint 0, other 0
        bl      gpu_cs_emit
        mov     x0, #CSR_DATA                   // the set's GPU address
        mov     x1, x26
        bl      gpu_cs_move48
        mov     x0, #GXT_START
        bl      gx_cs_stamp
        mov     x0, #GXK_RT
        mov     x1, x24
        bl      gx_emit
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        mov     x0, #GXT_END
        bl      gx_cs_stamp
        bl      gpu_cs_tail
        mov     x19, x0                         // its seq
        bl      gpu_submit
        tbnz    x0, #63, 8f
        mov     x0, x19
        ldr     x1, =GX_WAIT_NS
        bl      gpu_wait
        tbnz    x0, #63, 8f
        mov     x0, x25                         // its times (the mapping may be
        mov     x1, #GXT_SET                    // cached)
        bl      gpu_cache_inval
        ADR_L   x9, gx_rly
        ldr     x10, [x25, #16]                 // the dispatch: before, after
        ldr     x11, [x25, #32]
        cbz     x10, 5f
        cbz     x11, 5f
        sub     x11, x11, x10
        ldr     x12, [x9]
        add     x12, x12, x11
        str     x12, [x9]
        ldr     x10, [x25, #24]                 // its cycles
        ldr     x11, [x25, #40]
        sub     x11, x11, x10
        ldr     x12, [x9, #16]
        add     x12, x12, x11
        str     x12, [x9, #16]
5:      ldr     x12, [x9, #24]                  // a submission more
        add     x12, x12, #1
        str     x12, [x9, #24]
        mrs     x10, cntvct_el0                 // the thread's time for it
        sub     x10, x10, x23
        ldr     x12, [x9, #8]
        add     x12, x12, x10
        str     x12, [x9, #8]
        mov     x0, #0
        b       9f
8:      mov     x0, #-1
9:      ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// --- the prompt attention's scores (aqk: KERNELS.md section 16) ---------------

// void gx_ainit(void): gpux_init, after gx_rinit: the scores of the prompt's
// attention go to the GPU (gx_ak = 1) when aqk_d256 is loaded (its D the head
// size: gx_load_kernel), the model is a q35 hybrid (v6, v7) with attention
// layers whose query heads make groups of 4 within a kv head (n_heads and
// n_heads / n_kv_heads multiples of 4, at most GX_AGMAX groups) and the
// memory is there. Its GPU memory (outside gx_mem), CPU-cached, one
// allocation in four parts:
// - K': each attention layer's K rows in the lanes' order (KERNELS.md 16),
//   per kv head gx_aS rows: max_seq in whole blocks of 8, at most GX_ASMAX
//   and with QSA's indexer its budget (passes past it take the CPU's sparse
//   attention; past GX_ASMAX the CPU's dense one);
//   written by qa_item (gx_aput_token), and at a prompt's start from the
//   cache (gx_akfill_item), then cleaned;
// - Qmix of a pass's tokens (qa_item: gx_aput_token), cleaned;
// - the scores [token][head][gx_aS] of a pass: written by the GPU alone, read
//   by the pool's items after DC CIVAC (ap_gsc);
// - the work list of a job (the GPU thread: gx_run_attn).
// With an f16 cache whose attention attnh.s computes: none of it. A message once
// aqk is loaded.
gx_ainit:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x9, gx_kgpu
        ldr     x9, [x9, #(8 * GXN_AQK)]
        cbz     x9, .Lai_ret                    // no kernel: nothing to say
        ADR_L   x9, ah_on                       // attnh.s has the attention: the
        ldr     x9, [x9]                        // same bits as in decode
        cbnz    x9, .Lai_half
        ADR_L   x19, g_ctx
        ldr     x9, [x19, #CTX_IS_HYB]          // q35_prefill's attention layers
        cbz     x9, .Lai_no
        ldr     x20, [x19, #CTX_N_HEADS]
        ldr     x21, [x19, #CTX_N_KV_HEADS]
        cbz     x21, .Lai_no
        tst     x20, #3                         // groups of 4 query heads, at most
        b.ne    .Lai_no                         // GX_AGMAX, each within a kv head
        lsr     x9, x20, #2
        cmp     x9, #GX_AGMAX
        b.hi    .Lai_no
        udiv    x9, x20, x21
        msub    x10, x9, x21, x20
        cbnz    x10, .Lai_no
        tst     x9, #3
        b.ne    .Lai_no
        ldr     x22, [x19, #CTX_HEAD_DIM]       // D
        lsl     x26, x22, #2                    // a K' or q row's bytes, 4 D
        ldr     x23, [x19, #CTX_MAX_SEQ]        // S: the positions, whole blocks
        add     x23, x23, #7                    // of 8
        and     x23, x23, #~7
        ldr     x9, [x19, #CTX_IS_Q4]           // with QSA's indexer at most its
        cbz     x9, 1f                          // budget
        ldr     x9, [x19, #CTX_Q4F]
        tbz     x9, #2, 1f                      // (Q4F_QSA)
        ldr     x10, [x19, #CTX_MMAP_BASE]
        ldr     w10, [x10, #(HDR7_QSA + 8)]
        add     x10, x10, #7
        and     x10, x10, #~7
        cmp     x23, x10
        csel    x23, x23, x10, ls
1:      mov     x10, #GX_ASMAX                  // at most GX_ASMAX
        cmp     x23, x10
        csel    x23, x23, x10, ls
        cbz     x23, .Lai_no
        mul     x24, x21, x23                   // a layer's K': n_kv S rows
        mul     x24, x24, x26
        ldr     x10, [x19, #CTX_N_LAYERS]
        cmp     x10, #MAX_LAYERS
        b.hi    .Lai_no
        ldr     x11, [x19, #CTX_LAYERS_PTR]
        ADR_L   x12, gx_akoff
        mov     x13, #0                         // the layer
        mov     x25, #0                         // K' bytes so far
2:      cmp     x13, x10
        b.hs    3f
        add     x14, x11, x13, lsl #7
        ldr     x14, [x14, #D_KIND]
        mov     x15, #-1                        // DeltaNet: none
        cbz     x14, 21f
        mov     x15, x25
        add     x25, x25, x24
21:     str     x15, [x12, x13, lsl #3]
        add     x13, x13, #1
        b       2b
3:      cbz     x25, .Lai_no                    // no attention layer
        ADR_L   x9, g_batch_cap                 // Qmix of a pass: B_cap n_heads
        ldr     x27, [x9]                       // rows of D floats
        mul     x24, x27, x20
        mul     x24, x24, x26
        mul     x28, x27, x20                   // the scores: B_cap n_heads rows
        mul     x28, x28, x23                   // of S floats
        lsl     x28, x28, #2
        lsr     x9, x23, #3                     // a job's work list (one head
        mul     x27, x27, x9                    // group): B_cap S / 8 entries at
        add     x27, x27, #4                    // most, 16 bytes each
        lsl     x27, x27, #4
        add     x27, x27, #63
        and     x27, x27, #~63
        add     x25, x25, #4095                 // so much more GPU memory, in
        and     x25, x25, #~4095                // one allocation (gpu.s keeps at
        add     x24, x24, #4095                 // most GPU_MAX_ALLOCS, 24, and the
        and     x24, x24, #~4095                // queue's, the experts' and the
        add     x28, x28, #4095                 // router's take 23)
        and     x28, x28, #~4095
        add     x27, x27, #4095
        and     x27, x27, #~4095
        add     x9, x25, x24
        add     x9, x9, x28
        add     x9, x9, x27
        ADR_L   x10, gpu_alloc_limit
        ldr     x11, [x10]
        add     x11, x11, x9
        str     x11, [x10]
        mov     x0, x9                          // CPU-cached: the pool writes K'
        ldr     x1, =GMEM_DATA_CACHED           // and Qmix, then DC CVAC; the GPU
        bl      gpu_alloc                       // writes the scores, the pool reads
        cbz     x0, .Lai_mem                    // them after DC CIVAC (SAME_VA)
        ADR_L   x9, gx_akp                      // K', Qmix, the scores, the work
        str     x0, [x9]                        // list
        add     x0, x0, x25
        ADR_L   x9, gx_aqm
        str     x0, [x9]
        add     x0, x0, x24
        ADR_L   x9, gx_asc
        str     x0, [x9]
        add     x0, x0, x28
        ADR_L   x9, gx_awl
        str     x0, [x9]
        ADR_L   x9, gx_aS
        str     x23, [x9]
        mov     x9, #1
        ADR_L   x10, gx_ak
        str     x9, [x10]
        mov     x0, #2
        ADR_L   x1, gxm_ak1
        bl      write_cstr
        mov     x0, #2
        mov     x1, x23
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxm_ak2
        bl      write_cstr
        ucvtf   d0, x25
        ADR_L   x9, gx_mib
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, gxm_ak3
        bl      write_cstr
        ucvtf   d0, x28
        ADR_L   x9, gx_mib
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        ADR_L   x0, gxm_rk3
        bl      gx_msg
        b       .Lai_ret
.Lai_mem:
        ADR_L   x0, gxm_akmem
        bl      gx_msg
        b       .Lai_ret
.Lai_half:
        ADR_L   x0, gxm_akh
        bl      gx_msg
        b       .Lai_ret
.Lai_no:
        ADR_L   x0, gxm_akno
        bl      gx_msg
.Lai_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void gpux_abegin(uint64 start x0, uint64 n x1): q35_prefill, before its
// layers: whether the scores of this prompt's dense passes go to the GPU
// (gx_aact): with them there (gx_ak, gx_on), without --gpu-attn-cpu
// (gx_noat), from GX_AMIN tokens and a start below gx_aS. qa_item writes the
// K' rows of the prompt's positions (gx_aput_token); those of the positions
// before start (a prompt that extends the last one: --serve's snapshots) come
// from the cache first, whatever wrote them (gx_akfill_item, a job of the
// pool). The layers' counts from zero.
gpux_abegin:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, gx_aact
        str     xzr, [x9]
        ADR_L   x9, gx_ahad
        str     xzr, [x9]
        ADR_L   x9, gx_ak
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_on
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_noat
        ldr     x9, [x9]
        cbnz    x9, 9f
        sub     x9, x1, x0
        cmp     x9, #GX_AMIN
        b.lo    9f
        mov     x19, x0                         // start
        ADR_L   x9, gx_aS
        ldr     x10, [x9]
        cmp     x19, x10
        b.hs    9f
        cbz     x19, 1f
        ADR_L   x9, gx_afill                    // the K' rows 0 .. start - 1:
        str     x19, [x9]                       // an item per layer, kv head and
        add     x9, x19, #63                    // 64 positions
        lsr     x9, x9, #6
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_N_LAYERS]
        ldr     x12, [x10, #CTX_N_KV_HEADS]
        mul     x11, x11, x12
        mul     x1, x11, x9
        ADR_L   x0, gx_akfill_item
        bl      tp_for
1:      mov     x9, #1
        ADR_L   x10, gx_aact
        str     x9, [x10]
        ADR_L   x9, gx_aly
        stp     xzr, xzr, [x9]
        stp     xzr, xzr, [x9, #16]
        ADR_L   x9, gx_await_t
        str     xzr, [x9]
        ADR_L   x9, gx_achk
        mov     x10, #0
2:      str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #7
        b.lo    2b
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_akfill_item(uint64 i x0): a job of the pool (gpux_abegin): the K'
// rows of positions 64 c .. 64 c + 63 below gx_afill of kv head v of layer l
// (i = (l n_kv + v) chunks + c), if an attention layer, from its rows in the
// cache (f32, or f16 widened exactly with --kv f16, as ap_cvt widens them for
// the CPU's kernels), then out of the caches
gx_akfill_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x9, gx_afill
        ldr     x19, [x9]                       // the rows
        add     x10, x19, #63
        lsr     x10, x10, #6                    // chunks
        udiv    x11, x0, x10
        msub    x12, x11, x10, x0               // c
        ADR_L   x9, g_ctx
        ldr     x13, [x9, #CTX_N_KV_HEADS]
        udiv    x14, x11, x13                   // l
        msub    x15, x14, x13, x11              // v
        ADR_L   x16, gx_akoff
        ldr     x16, [x16, x14, lsl #3]
        tbnz    x16, #63, 9f                    // not an attention layer
        ldr     x20, [x9, #CTX_HEAD_DIM]        // D
        lsl     x21, x20, #2                    // a K' row's bytes
        ADR_L   x17, g_kv16
        ldr     x28, [x17]                      // 1: f16 rows
        lsr     x22, x21, x28                   // a cache row's bytes
        ldr     x23, [x9, #CTX_MAX_SEQ]
        ADR_L   x24, g_kv_off
        ldr     x24, [x24, x14, lsl #3]
        ldr     x25, [x9, #CTX_BUF_K_CACHE]
        add     x24, x25, x24                   // the layer's K rows
        mul     x25, x15, x23                   // kv head v's first row
        lsl     x26, x12, #6                    // the first position
        add     x25, x25, x26
        madd    x24, x25, x22, x24              // its row in the cache
        ADR_L   x9, gx_aS
        ldr     x10, [x9]
        madd    x25, x15, x10, x26              // its K' row: v S + p
        ADR_L   x9, gx_akp
        ldr     x9, [x9]
        add     x9, x9, x16
        madd    x25, x25, x21, x9
        mov     x27, x25                        // (to clean after)
        mov     x10, #64
        sub     x11, x19, x26
        cmp     x11, x10
        csel    x26, x11, x10, lo               // the chunk's rows
        mul     x19, x26, x21                   // their bytes
1:      mov     x0, x24
        mov     x1, x25
        mov     x2, x20
        cbnz    x28, 2f
        bl      aqk_kput
        b       3f
2:      bl      aqk_kput_h
3:      add     x24, x24, x22
        add     x25, x25, x21
        subs    x26, x26, #1
        b.ne    1b
        mov     x0, x27
        mov     x1, x19
        bl      gpu_cache_clean
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void gpux_apre(uint64 l x0, uint64 pos0 x1, uint64 B x2, float *dnb x3,
// uint64 row x4): q35_prefill, before qa_item of an attention layer's pass
// (its rows of buf_dnb at dnb, row bytes apart): whether qa_item writes the
// pass's K' rows (gx_akcur: the layer's K', for positions below gx_aS) and
// its Qmix (gx_apass: the pass's scores go to the GPU: at least GX_AMIN
// tokens, all of them below gx_aS). Leaf.
gpux_apre:
        ADR_L   x9, gx_akcur
        str     xzr, [x9]
        ADR_L   x9, gx_apass
        str     xzr, [x9]
        ADR_L   x9, gx_aact
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_akoff
        ldr     x10, [x9, x0, lsl #3]
        tbnz    x10, #63, 9f
        ADR_L   x9, gx_aS
        ldr     x11, [x9]
        cmp     x1, x11
        b.hs    9f
        ADR_L   x9, gx_akp
        ldr     x9, [x9]
        add     x10, x9, x10
        ADR_L   x9, gx_akcur
        str     x10, [x9]
        ADR_L   x9, gx_apos0
        stp     x1, x2, [x9]                    // gx_apos0, gx_aB
        stp     x3, x4, [x9, #16]               // gx_adnb, gx_arow
        str     x0, [x9, #32]                   // gx_alayer
        cmp     x2, #GX_AMIN
        b.lo    9f
        add     x12, x1, x2
        cmp     x12, x11
        b.hi    9f
        mov     x12, #1
        ADR_L   x9, gx_apass
        str     x12, [x9]
9:      ret

// void gx_aput_token(uint64 t x0): qa_item, after token t's K and V went into
// the cache (the pool): with gx_akcur, the K' rows of its position (below
// gx_aS) for each kv head, from the cache rows kv_store just wrote (f16
// widened exactly with --kv f16); with gx_apass, the Qmix of its query heads
// (after QK-norm and RoPE, in its row of buf_dnb, where attn_pair_item reads
// them); each out of the caches (DC CVAC) for the GPU
gx_aput_token:
        ADR_L   x9, gx_akcur
        ldr     x9, [x9]
        cbnz    x9, 1f
        ret
1:      stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0                         // t
        ADR_L   x21, g_ctx
        ldr     x22, [x21, #CTX_HEAD_DIM]       // D
        lsl     x23, x22, #2                    // a K' or q row's bytes
        ADR_L   x9, gx_apos0
        ldr     x24, [x9]
        add     x24, x24, x19                   // its position
        ADR_L   x9, gx_aS
        ldr     x25, [x9]
        cmp     x24, x25
        b.hs    5f
        ADR_L   x9, g_kv16
        ldr     x26, [x9]                       // 1: f16 rows
        lsr     x27, x23, x26                   // a cache row's bytes
        ldr     x10, [x21, #CTX_MAX_SEQ]
        mul     x10, x10, x27
        str     x10, [sp, #96]                  // a kv head's rows in the cache
        mul     x10, x25, x23
        str     x10, [sp, #104]                 // a kv head's K' rows
        ldr     x9, [x21, #CTX_BUF_K_CACHE]
        ADR_L   x10, tp_kv_base
        ldr     x10, [x10]
        add     x9, x9, x10
        madd    x28, x24, x27, x9               // kv head 0's row at the position
        ADR_L   x9, gx_akcur
        ldr     x9, [x9]
        madd    x20, x24, x23, x9               // its K' row
        ldr     x24, [x21, #CTX_N_KV_HEADS]     // kv heads to go
2:      mov     x0, x28
        mov     x1, x20
        mov     x2, x22
        cbnz    x26, 3f
        bl      aqk_kput
        b       4f
3:      bl      aqk_kput_h
4:      mov     x0, x20
        mov     x1, x23
        bl      gpu_cache_clean
        ldr     x9, [sp, #96]
        add     x28, x28, x9
        ldr     x9, [sp, #104]
        add     x20, x20, x9
        subs    x24, x24, #1
        b.ne    2b
5:      ADR_L   x9, gx_apass                    // Qmix: a group of 4 heads at
        ldr     x9, [x9]                        // a time
        cbz     x9, 8f
        ADR_L   x9, gx_adnb
        ldp     x10, x11, [x9]                  // buf_dnb's rows, their bytes
        madd    x28, x19, x11, x10              // the token's q: n_heads rows
        ldr     x24, [x21, #CTX_N_HEADS]
        mul     x9, x24, x23                    // its Qmix: n_heads rows
        ADR_L   x10, gx_aqm
        ldr     x10, [x10]
        madd    x20, x19, x9, x10
        stp     x20, x9, [sp, #96]              // (to clean after)
        lsr     x24, x24, #2                    // head groups
6:      mov     x0, x28
        mov     x1, x20
        mov     x2, x22
        bl      aqk_qput
        add     x28, x28, x23, lsl #2           // 4 heads' rows
        add     x20, x20, x23, lsl #2
        subs    x24, x24, #1
        b.ne    6b
        ldp     x0, x1, [sp, #96]
        bl      gpu_cache_clean
8:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// The copies in the lanes' order of aqk (KERNELS.md section 16): in block m
// (64 values) lane L's 16 bytes hold value 64 m + 16 w + L of its row, w =
// 0..3. For lanes 4 a .. 4 a + 3 those are 4 vectors v_w = row[64 m + 16 w +
// 4 a .. + 3], and ST4 {v_0 .. v_3} writes them interleaved, the 64 bytes of
// the 4 lanes; so a block is 4 times 4 loads and an ST4, no arithmetic.
// void aqk_kput(const float *k x0, float *dst x1, uint64 D x2): K' of a row
// of D values (a multiple of 64). Leaf, clobbers x0-x3, v0-v3.
aqk_kput:
1:      mov     x3, #0                          // 16 a: 16 bytes apart
2:      ldr     q0, [x0, x3]
        add     x3, x3, #64
        ldr     q1, [x0, x3]
        add     x3, x3, #64
        ldr     q2, [x0, x3]
        add     x3, x3, #64
        ldr     q3, [x0, x3]
        sub     x3, x3, #176                    // the next a
        st4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x1], #64
        cmp     x3, #64
        b.lo    2b
        add     x0, x0, #256                    // the next block
        subs    x2, x2, #64
        b.hi    1b
        ret

// void aqk_kput_h(const f16 *k x0, float *dst x1, uint64 D x2): the same of a
// row of D f16 values, widened exactly (fcvtl). Leaf, clobbers x0-x3, v0-v3.
aqk_kput_h:
1:      mov     x3, #0                          // 8 a: 4 halves apart
2:      ldr     d0, [x0, x3]
        add     x3, x3, #32
        ldr     d1, [x0, x3]
        add     x3, x3, #32
        ldr     d2, [x0, x3]
        add     x3, x3, #32
        ldr     d3, [x0, x3]
        sub     x3, x3, #88                     // the next a
        fcvtl   v0.4s, v0.4h
        fcvtl   v1.4s, v1.4h
        fcvtl   v2.4s, v2.4h
        fcvtl   v3.4s, v3.4h
        st4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x1], #64
        cmp     x3, #32
        b.lo    2b
        add     x0, x0, #128                    // the next block
        subs    x2, x2, #64
        b.hi    1b
        ret

// void aqk_qput(const float *q x0, float *dst x1, uint64 D x2): Qmix of a
// group of 4 heads, their rows of D values one after the other at q: mix s,
// block m, lanes 4 a .. 4 a + 3 take head a ^ s; 4 D floats at dst. Leaf,
// clobbers x0-x7, v0-v3.
aqk_qput:
        lsl     x4, x2, #2                      // a head's row
        mov     x5, #0                          // s
1:      mov     x6, #0                          // 256 m
2:      mov     x7, #0                          // a
3:      eor     x3, x7, x5                      // the head a ^ s
        madd    x3, x3, x4, x0
        add     x3, x3, x6
        add     x3, x3, x7, lsl #4
        ldr     q0, [x3]
        ldr     q1, [x3, #64]
        ldr     q2, [x3, #128]
        ldr     q3, [x3, #192]
        st4     {v0.4s, v1.4s, v2.4s, v3.4s}, [x1], #64
        add     x7, x7, #1
        cmp     x7, #4
        b.lo    3b
        add     x6, x6, #256
        cmp     x6, x4
        b.lo    2b
        add     x5, x5, #1
        cmp     x5, #4
        b.lo    1b
        ret

// uint64 gpux_apost(void) -> 1 when this pass's scores went to the GPU
// (gx_apass): a job of the GPU thread's queue per head group g, (layer |
// GX_RQ_ATT, B, pos0, g), behind those posted before it; gx_aq_base is the
// count posted before the first, so an item of group g waits for count
// gx_aq_base + g + 1 done (gx_await_group). The main thread, once qa_item
// wrote and cleaned the pass's K' rows and Qmix.
gpux_apost:
        ADR_L   x9, gx_apass
        ldr     x9, [x9]
        cbnz    x9, 1f
        mov     x0, #0
        ret
1:      stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, gx_rq_post
        ldr     w10, [x9]
        ADR_L   x9, gx_aq_base
        str     x10, [x9]
        ADR_L   x9, g_ctx
        ldr     x19, [x9, #CTX_N_HEADS]
        lsr     x19, x19, #2                    // G
        ADR_L   x9, gx_ag
        str     x19, [x9]
        ADR_L   x9, gx_azero
        stp     xzr, xzr, [x9]                  // (GX_AGMAX bytes)
        mov     x20, #0                         // g
2:      ADR_L   x9, gx_apos0
        ldp     x2, x1, [x9]                    // pos0, B
        ldr     x0, [x9, #32]                   // l
        orr     x0, x0, #GX_RQ_ATT
        mov     x3, x20
        bl      gx_rq_push
        add     x20, x20, #1
        cmp     x20, x19
        b.lo    2b
        mov     x9, #1
        ADR_L   x10, gx_apost_flag
        str     x9, [x10]
        ADR_L   x10, gx_ahad
        str     x9, [x10]
        mov     x0, #1
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_rq_push(uint32 w0 x0, w1 x1, w2 x2, w3 x3): a job into the GPU
// thread's queue (gx_rq, 16 bytes), behind those posted before it (when the
// queue is full, after one is done), and the thread woken (a generation
// without a job). The main thread. Leaf.
gx_rq_push:
        mov     x15, x0
        mov     x16, x1
        mov     x17, x2
        mov     x14, x3
        ADR_L   x10, gx_rq_post
        ldr     w11, [x10]                      // posted (this thread's count)
1:      ADR_L   x0, gx_rq_done                  // room in the queue
        ldar    w12, [x0]
        sub     w13, w11, w12
        cmp     w13, #GX_RQ_MAX
        b.lo    2f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w12
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      ADR_L   x12, gx_rq
        and     w13, w11, #(GX_RQ_MAX - 1)
        add     x12, x12, x13, lsl #4
        stp     w15, w16, [x12]
        stp     w17, w14, [x12, #8]
        add     w11, w11, #1
        ADR_L   x10, gx_rq_post
        stlr    w11, [x10]                      // after the entry
        ADR_L   x0, gx_gen                      // the GPU thread woken
        ldr     w9, [x0]
        add     w9, w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        ret

// void gpux_amode(void): q35_prefill, before a pass's attention items:
// gx_agmode = 1 when the pass's scores went to the GPU (attn_pair_item takes
// them: ap_gsc), 2 with --gpu-check (it computes its own and compares), else
// 0. Leaf.
gpux_amode:
        ADR_L   x9, gx_apost_flag
        ldr     x10, [x9]
        cbz     x10, 1f
        ADR_L   x9, gx_check
        ldr     x11, [x9]
        cmp     x11, #0
        cinc    x10, x10, ne
1:      ADR_L   x9, gx_agmode
        str     x10, [x9]
        ret

// uint64 gx_await_group(uint64 g x0) -> 1 when the GPU's scores of head group
// g of this pass are in gx_asc, else 0 (a failed job, or scores all +0: the
// CPU's then): an item of attn_pair_item (the pool) waits for its group's
// job, count gx_aq_base + g + 1 of gx_rq_done (whose waiters the GPU thread
// wakes all), and adds the wait to gx_await_t. Leaf.
gx_await_group:
        mov     x15, x0
        mrs     x14, cntvct_el0
        ADR_L   x9, gx_aq_base
        ldr     w13, [x9]
        add     w13, w13, w15
        add     w13, w13, #1                    // the count it waits for
1:      ADR_L   x0, gx_rq_done
        ldar    w9, [x0]
        sub     w10, w9, w13
        tbz     w10, #31, 2f                    // done (a signed difference)
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w9
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      mrs     x9, cntvct_el0
        sub     x9, x9, x14
        ADR_L   x10, gx_await_t
        stadd   x9, [x10]
        ADR_L   x9, gx_rq_fail
        ldr     x9, [x9]
        cbnz    x9, 8f
        ADR_L   x9, gx_azero
        ldrb    w9, [x9, x15]
        cbnz    w9, 8f
        mov     x0, #1
        ret
8:      mov     x0, #0
        ret

// void gpux_apass_end(void): q35_prefill, after the attention of a pass whose
// scores went to the GPU (gx_apost_flag; else nothing): every job of the pass
// done (its items waited for theirs); a failed one (or a router job before
// them: its message then): a message, the GPU off for the rest of the run
// (gx_stop); a group's scores all +0 (gx_azero): a
// message, the attention's scores on the CPU for the rest of the run (its
// items took the CPU's already). gx_agmode back to 0.
gpux_apass_end:
        ADR_L   x9, gx_agmode
        str     xzr, [x9]
        ADR_L   x9, gx_apost_flag
        ldr     x10, [x9]
        cbnz    x10, 1f
        ret
1:      str     xzr, [x9]
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, gx_aq_base                  // every job of the pass done
        ldr     w19, [x9]
        ADR_L   x9, gx_ag
        ldr     x10, [x9]
        add     w19, w19, w10
2:      ADR_L   x0, gx_rq_done
        ldar    w9, [x0]
        sub     w10, w9, w19
        tbz     w10, #31, 3f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w9
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       2b
3:      ADR_L   x9, gx_rq_fail
        ldr     x9, [x9]
        cbz     x9, 4f
        ADR_L   x0, gxm_afail                   // an attention job's, or a
        cmp     x9, #2                          // router job's before them
        b.eq    31f
        ADR_L   x0, gxm_rfail
31:     bl      gx_msg
        ADR_L   x9, gx_aact
        str     xzr, [x9]
        bl      gx_stop
        b       9f
4:      ADR_L   x9, gx_ag                       // a group all +0?
        ldr     x10, [x9]
        ADR_L   x11, gx_azero
        mov     x12, #0
5:      cmp     x12, x10
        b.hs    9f
        ldrb    w13, [x11, x12]
        cbnz    w13, 6f
        add     x12, x12, #1
        b       5b
6:      ADR_L   x9, gx_ak                       // then the attention on the CPU
        str     xzr, [x9]                       // from now
        ADR_L   x9, gx_aact
        str     xzr, [x9]
        ADR_L   x9, gx_cv
        ADR_L   x10, gx_alayer
        ldr     x10, [x10]
        stp     x10, x12, [x9]                  // the layer, the head group
        ADR_L   x0, gxr_azero
        mov     x1, x9
        bl      gx_fields
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gpux_alayer(uint64 l x0): q35_prefill, before layer l's experts: with
// passes of it on the GPU (gx_ahad), the layer's counts (the GPU's busy time
// and submissions from gx_aly, the GPU thread's time, the items' waits) into
// the prompt's; "[asm-llm] gpu l=L: attention: ..." with --gpu-layers; with
// --gpu-check "[asm-llm] gpu check attn l=L: N values equal", or "D of N
// values differ; the first seen: token t, head h, key p: GPU 0x.., CPU 0x..".
gpux_alayer:
        ADR_L   x9, gx_ahad
        ldr     x10, [x9]
        cbnz    x10, 1f
        ret
1:      str     xzr, [x9]
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0                         // l
        ADR_L   x20, gx_aly
        ldr     x0, [x20]                       // the GPU busy
        bl      gx_ticks_ns
        mov     x21, x0
        ldr     x0, [x20, #8]                   // the GPU thread's time
        bl      gx_ticks_ns
        mov     x22, x0
        ADR_L   x9, gx_await_t
        ldr     x0, [x9]
        str     xzr, [x9]
        bl      gx_ticks_ns                     // the items' waits (their sum)
        ADR_L   x9, gx_alv                      // the line: layer, busy,
        ldr     x10, [x20, #24]                 // submissions, waited, the GPU
        stp     x19, x21, [x9]                  // thread
        stp     x10, x0, [x9, #16]
        str     x22, [x9, #32]
        ADR_L   x11, gx_st
        ldr     x12, [x11, #GXS_ABUSY]
        add     x12, x12, x21
        str     x12, [x11, #GXS_ABUSY]
        ldr     x12, [x11, #GXS_ASUBS]
        add     x12, x12, x10
        str     x12, [x11, #GXS_ASUBS]
        ldr     x12, [x11, #GXS_AWALL]
        add     x12, x12, x22
        str     x12, [x11, #GXS_AWALL]
        ldr     x12, [x11, #GXS_AWAIT]
        add     x12, x12, x0
        str     x12, [x11, #GXS_AWAIT]
        stp     xzr, xzr, [x20]
        stp     xzr, xzr, [x20, #16]
        ADR_L   x9, gx_verbose
        ldr     x9, [x9]
        cbz     x9, 2f
        ADR_L   x0, gxr_alayer
        ADR_L   x1, gx_alv
        bl      gx_fields
2:      ADR_L   x9, gx_achk                     // --gpu-check's counts
        ldr     x10, [x9, #8]                   // compared
        cbz     x10, 9f
        ADR_L   x11, gx_cv                      // layer, differing, compared,
        ldr     x12, [x9]                       // token, head, key
        stp     x19, x12, [x11]
        str     x10, [x11, #16]
        ldp     x13, x14, [x9, #16]
        stp     x13, x14, [x11, #24]
        ldr     x13, [x9, #32]
        str     x13, [x11, #40]
        ADR_L   x0, gxr_achk_eq
        cbz     x12, 3f
        ADR_L   x0, gxr_achk_ne
3:      mov     x1, x11
        bl      gx_fields
        ADR_L   x9, gx_achk
        ldr     x10, [x9]
        cbz     x10, 4f
        mov     x0, #2                          // the two words, in hex
        ADR_L   x1, gxr_c_gpu
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_achk
        ldr     x1, [x9, #40]
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, gxr_c_cpu
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_achk
        ldr     x1, [x9, #48]
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, gxm_nl
        bl      write_cstr
4:      ADR_L   x9, gx_achk                     // from zero for the next layer
        mov     x10, #0
5:      str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #7
        b.lo    5b
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gpux_aend(void): the end of q35_prefill: no attention job after it
// (each pass waited for its own). Leaf.
gpux_aend:
        ADR_L   x9, gx_aact
        str     xzr, [x9]
        ADR_L   x9, gx_akcur
        str     xzr, [x9]
        ADR_L   x9, gx_apass
        str     xzr, [x9]
        ret

// int64 gx_run_attn(const uint32 *job x0) -> 0, or -1 when its submission or
// its wait failed: the GPU thread runs a job of the attention (layer l, B
// tokens of the pass from position pos0, head group g) by aqk over the pass's
// Qmix and the layer's K' rows (KERNELS.md section 16). Its work list (gx_awl,
// an entry per warp: per band of GX_ABAND tokens, per block j of 8 positions
// up to the band's last token's, per token t of the band whose own positions
// reach the block: u32 the Qmix offset t n_heads 4 D, the K' offset 8 j 4 D,
// the output index t n_heads S + 8 j, 0) is group 0's: the other groups' are
// those plus offsets that the FAU's bases take (g 16 D for Qmix, kv head v =
// g / (G / n_kv)'s v S 4 D for K', 4 g S floats for the scores), so a list
// serves every group and layer of a pass at (pos0, B): made by the first job
// at another (pos0, B) (gx_awl_key), then out of the caches. Its FAU table
// (GXD_FAUA: u0 the scores, u1 Qmix, u2 the layer's K', each with the group's
// offset, u3 the work list, u4 S | entries << 32, u5 tp_scale's bits); one
// submission as the router's (REQ_RESOURCE, its own set
// of timestamps cleared, the dispatch by gx_emit, the caches cleaned so the
// scores are in memory, the completion) and its wait. Then a self-check: when
// the pass's first token's scores of the group's 4 heads (out of the caches
// first) are all +0, which no real q and K give, the GPU did not see its
// input: gx_azero[g] = 1 (the group's items take the CPU's scores, and
// gpux_apass_end turns the attention back to the CPU). Its times into gx_aly
// (busy and the thread's ticks, cycles, submissions).
gx_run_attn:
        stp     x29, x30, [sp, #-128]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mrs     x9, cntvct_el0
        str     x9, [sp, #96]                   // the job's start
        ldp     w19, w20, [x0]                  // l | GX_RQ_ATT, B
        ldp     w21, w22, [x0, #8]              // pos0, g
        and     w19, w19, #0x7fffffff
        ADR_L   x9, g_ctx
        ldr     x23, [x9, #CTX_N_HEADS]
        ldr     x10, [x9, #CTX_N_KV_HEADS]
        ldr     x11, [x9, #CTX_HEAD_DIM]
        lsl     x24, x11, #2                    // 4 D
        lsr     x12, x23, #2                    // G
        udiv    x12, x12, x10                   // groups a kv head
        udiv    x12, x22, x12                   // v
        ADR_L   x9, gx_aS
        ldr     x25, [x9]                       // S
        str     x25, [sp, #104]
        mul     x13, x12, x25                   // v S
        str     x13, [sp, #112]                 // (for the FAU)
        ADR_L   x9, gx_awl
        ldr     x26, [x9]                       // the list
        mov     x27, x26
        orr     x14, x20, x21, lsl #32          // made for this (pos0, B) already?
        ADR_L   x9, gx_awl_key
        ldp     x15, x16, [x9]                  // its key, its entries
        cmp     x15, x14
        b.ne    1f
        mov     x28, x16
        b       .Lra_fau
1:      str     x14, [x9]
        mov     x28, #0                         // b0
.Lra_band:
        cmp     x28, x20
        b.hs    .Lra_done
        add     x9, x28, #GX_ABAND
        cmp     x9, x20
        csel    x17, x9, x20, lo                // b1
        add     x10, x21, x17
        sub     x10, x10, #1
        lsr     x10, x10, #3                    // the band's last block
        mov     x11, #0                         // j
.Lra_blk:
        cmp     x11, x10
        b.hi    .Lra_next
        mov     x12, x28                        // t
.Lra_tok:
        cmp     x12, x17
        b.hs    .Lra_blk_next
        add     x14, x21, x12                   // its position
        cmp     x11, x14, lsr #3
        b.hi    .Lra_tok_next                   // a block past it
        mul     x14, x12, x23                   // Qmix: t n_heads 4 D
        mul     x14, x14, x24
        lsl     x15, x11, #3                    // K': 8 j 4 D
        mul     x15, x15, x24
        mul     x16, x12, x23                   // out: t n_heads S + 8 j
        mul     x16, x16, x25
        add     x16, x16, x11, lsl #3
        stp     w14, w15, [x26]
        stp     w16, wzr, [x26, #8]
        add     x26, x26, #16
.Lra_tok_next:
        add     x12, x12, #1
        b       .Lra_tok
.Lra_blk_next:
        add     x11, x11, #1
        b       .Lra_blk
.Lra_next:
        add     x28, x28, #GX_ABAND
        b       .Lra_band
.Lra_done:
        sub     x28, x26, x27                   // its bytes
        mov     x0, x27
        mov     x1, x28
        bl      gpu_cache_clean
        lsr     x28, x28, #4                    // entries
        ADR_L   x9, gx_awl_key
        str     x28, [x9, #8]
.Lra_fau:
        ldr     x13, [sp, #112]                 // v S
        ADR_L   x9, gx_mem                      // the FAU table (uncached)
        ldr     x9, [x9, #(8 * GXM_DESC)]
        add     x9, x9, #GXD_FAUA
        ADR_L   x10, gx_asc                     // u0: + 4 g S floats
        ldr     x10, [x10]
        mul     x11, x22, x25
        add     x10, x10, x11, lsl #4
        ADR_L   x11, gx_aqm                     // u1: + g 16 D
        ldr     x11, [x11]
        lsl     x12, x22, #2
        madd    x11, x12, x24, x11
        stp     x10, x11, [x9]
        ADR_L   x10, gx_akoff                   // u2: the layer's K' + v S 4 D
        ldr     x10, [x10, x19, lsl #3]
        ADR_L   x11, gx_akp
        ldr     x11, [x11]
        add     x10, x10, x11
        madd    x10, x13, x24, x10
        stp     x10, x27, [x9, #16]             // u2, u3
        orr     x10, x25, x28, lsl #32
        ADR_L   x11, tp_scale
        ldr     w11, [x11]
        stp     x10, x11, [x9, #32]             // u4, u5
        bl      gpu_cs_begin
        ADR_L   x9, gpu_st                      // the attention's timestamps,
        ldr     x25, [x9, #GS_EVT_CPU]          // cleared
        ldr     x26, [x9, #GS_EVT_GPU]
        add     x25, x25, #GXT_ABASE
        add     x26, x26, #GXT_ABASE
        mov     x9, #0
4:      str     xzr, [x25, x9]
        add     x9, x9, #8
        cmp     x9, #GXT_SET
        b.lo    4b
        mov     x0, x25
        mov     x1, #GXT_SET
        bl      gpu_cache_clean
        ldr     x0, =((CS_REQ_RESOURCE << 56) | 1)
        bl      gpu_cs_emit
        movz    x0, #(CS_SET_SB_ENTRY << 8), lsl #48 // endpoint 0, other 0
        bl      gpu_cs_emit
        mov     x0, #CSR_DATA                   // the set's GPU address
        mov     x1, x26
        bl      gpu_cs_move48
        mov     x0, #GXT_START
        bl      gx_cs_stamp
        mov     x0, #GXK_AT
        mov     x1, x28
        bl      gx_emit
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        mov     x0, #GXT_END
        bl      gx_cs_stamp
        bl      gpu_cs_tail
        mov     x27, x0                         // its seq
        bl      gpu_submit
        tbnz    x0, #63, 8f
        mov     x0, x27
        ldr     x1, =GX_WAIT_NS
        bl      gpu_wait
        tbnz    x0, #63, 8f
        mov     x0, x25                         // its times (the mapping may be
        mov     x1, #GXT_SET                    // cached)
        bl      gpu_cache_inval
        ADR_L   x9, gx_aly
        ldr     x10, [x25, #16]                 // the dispatch: before, after
        ldr     x11, [x25, #32]
        cbz     x10, 5f
        cbz     x11, 5f
        sub     x11, x11, x10
        ldr     x12, [x9]
        add     x12, x12, x11
        str     x12, [x9]
        ldr     x10, [x25, #24]                 // its cycles
        ldr     x11, [x25, #40]
        sub     x11, x11, x10
        ldr     x12, [x9, #16]
        add     x12, x12, x11
        str     x12, [x9, #16]
5:      ldr     x12, [x9, #24]                  // a submission more
        add     x12, x12, #1
        str     x12, [x9, #24]
        ldr     x25, [sp, #104]                 // S
        mul     x9, x22, x25                    // the self-check: rows 4 g .. 4 g
        lsl     x9, x9, #4                      // + 3 of the pass's first token,
        ADR_L   x10, gx_asc                     // its pos0 + 1 scores each
        ldr     x10, [x10]
        add     x26, x10, x9
        add     x27, x21, #1
        lsl     x27, x27, #2                    // their bytes
        mov     x28, #0                         // the OR of them
        mov     x23, #4                         // rows to go
6:      mov     x0, x26
        mov     x1, x27
        bl      gpu_cache_inval
        mov     x9, #0
61:     ldr     w10, [x26, x9]
        orr     x28, x28, x10
        add     x9, x9, #4
        cmp     x9, x27
        b.lo    61b
        add     x26, x26, x25, lsl #2           // the next head's row
        subs    x23, x23, #1
        b.ne    6b
        cbnz    x28, 7f
        ADR_L   x9, gx_azero
        mov     w10, #1
        strb    w10, [x9, x22]
7:      mrs     x10, cntvct_el0                 // the thread's time for it
        ldr     x11, [sp, #96]
        sub     x10, x10, x11
        ADR_L   x9, gx_aly
        ldr     x12, [x9, #8]
        add     x12, x12, x10
        str     x12, [x9, #8]
        mov     x0, #0
        b       9f
8:      mov     x0, #-1
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret

// --- PLE's keys and values (mvb) ---------------------------------------------

// void gx_pinit(void): at the end of gpux_init, after gx_rinit: PLE's key and
// value projections go to the GPU (gx_pk = 1) when mvb_k2048 is loaded (K =
// dim), the PLE layer's rows are BF16 (q4_pkv16) and --gpu-ple is not 0.
// Its GPU memory, outside gx_mem (gpu_alloc_limit raised by it): the B16T
// tiles of both matrices, the keys' HC dim rows then the value's dim (gx_pt,
// made by the pool: gx_pt_item), and one buffer of two slots of
// GX_PCHUNK_MAX rows of e (gx_pe), the work list of a chunk (gx_pwl) and the
// outputs [token][(HC + 1) dim] f32 of up to gx_prows = min(max_seq,
// GX_PMAX) tokens (gx_pout). A message once mvb is loaded and PLE's rows are
// BF16.
gx_pinit:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x9, gx_kgpu
        ldr     x9, [x9, #(8 * GXN_MVB)]
        cbz     x9, .Lpi_ret                    // no kernel: nothing to say
        ADR_L   x9, gx_pchunk
        ldr     x9, [x9]
        cbz     x9, .Lpi_ret                    // --gpu-ple 0
        bl      q4_pkv16
        cbz     x0, .Lpi_ret                    // no PLE, or its rows F32
        ADR_L   x9, gx_pk16
        stp     x0, x1, [x9]                    // gx_pk16, gx_pv16
        ADR_L   x19, g_ctx
        ldr     x20, [x19, #CTX_DIM]
        add     x21, x20, x20, lsl #2           // M: (HC + 1) dim rows
        mul     x22, x21, x20
        lsl     x22, x22, #1                    // the tiles' bytes
        ldr     x9, [x19, #CTX_MAX_SEQ]         // the outputs' tokens
        ldr     x10, =GX_PMAX
        cmp     x9, x10
        csel    x9, x9, x10, lo
        ADR_L   x10, gx_prows
        str     x9, [x10]
        lsl     x10, x21, #2                    // a token's outputs
        mul     x23, x9, x10                    // theirs
        mov     x10, #(2 * GX_PCHUNK_MAX * 4)   // e: two slots of rows
        mul     x24, x10, x20
        lsr     x10, x21, #5                    // the work list: tiles x
        mov     x11, #(GX_PCHUNK_MAX * 16)      // GX_PCHUNK_MAX tokens, 16 bytes
        mul     x25, x10, x11                   // an entry
        add     x26, x24, x25
        add     x26, x26, x23                   // e, work list, outputs
        add     x9, x22, #4095                  // so much more GPU memory
        and     x9, x9, #~4095
        add     x10, x26, #4095
        and     x10, x10, #~4095
        add     x9, x9, x10
        ADR_L   x10, gpu_alloc_limit
        ldr     x11, [x10]
        add     x11, x11, x9
        str     x11, [x10]
        mov     x0, x22                         // CPU-cached: written by the
        ldr     x1, =GMEM_DATA_CACHED           // pool, then DC CVAC
        bl      gpu_alloc
        cbz     x0, .Lpi_mem
        ADR_L   x9, gx_pt
        str     x0, [x9]
        mov     x0, x26                         // CPU-cached: e and the work list
        ldr     x1, =GMEM_DATA_CACHED           // written by the GPU's threads
        bl      gpu_alloc                       // (then DC CVAC), the outputs by
        cbz     x0, .Lpi_mem                    // the GPU (read after DC CIVAC)
        ADR_L   x9, gx_pe
        str     x0, [x9]
        add     x0, x0, x24
        ADR_L   x9, gx_pwl
        str     x0, [x9]
        add     x0, x0, x25
        ADR_L   x9, gx_pout
        str     x0, [x9]
        ADR_L   x9, gx_pwl_c                    // no work list made yet
        str     xzr, [x9]
        ADR_L   x0, gx_pt_item                  // the tiles, a job of the pool
        lsr     x1, x21, #5
        bl      tp_for
        mov     x9, #1
        ADR_L   x10, gx_pk
        str     x9, [x10]
        mov     x0, #2
        ADR_L   x1, gxm_pk1
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_pchunk
        ldr     x1, [x9]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxm_pk2
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_prows
        ldr     x1, [x9]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxm_pk3
        bl      write_cstr
        ucvtf   d0, x22
        ADR_L   x9, gx_mib
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, gxm_pk4
        bl      write_cstr
        ucvtf   d0, x23
        ADR_L   x9, gx_mib
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        ADR_L   x0, gxm_rk3
        bl      gx_msg
        b       .Lpi_ret
.Lpi_mem:
        ADR_L   x0, gxm_pkmem
        bl      gx_msg
.Lpi_ret:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void gx_pt_item(uint64 T x0): a job of the pool (gx_pinit): tile T of PLE's
// matrices, the keys' HC dim rows (tiles 0 .. HC dim / 32 - 1) then the
// value's dim, in B16T as gx_rt_item makes the router's
gx_pt_item:
        ADR_L   x9, g_ctx
        ldr     x14, [x9, #CTX_DIM]
        lsl     x15, x14, #6                    // a tile's bytes, 32 rows'
        lsr     x10, x14, #3                    // the keys' tiles: HC dim / 32
        ADR_L   x9, gx_pk16
        ldp     x11, x12, [x9]                  // the keys' rows, the value's
        subs    x13, x0, x10                    // past the keys': the value's
        csel    x11, x12, x11, hs
        csel    x13, x13, x0, hs
        madd    x1, x13, x15, x11               // its first row
        ADR_L   x9, gx_pt
        ldr     x9, [x9]
        madd    x2, x0, x15, x9                 // the tile
        b       gx_b16t

// void gpux_pbegin(const uint32 *toks x0, uint64 start x1, uint64 n x2):
// q35_prefill, before its layers (after gpux_rbegin): whether PLE's keys and
// values of this prompt's tokens start .. n - 1 go to the GPU (gx_pact):
// with them there (gx_pk, gx_on), from GX_RMIN tokens (fewer are left to the
// CPU, as the router's). The GPU's are the first gx_prows (to gx_pend), the
// rest the CPU's. Once the GPU thread is idle (gx_idle: no step of an
// earlier prompt's is left), the state from zero, then a generation without
// a job wakes it; from then on it makes chunks whenever no job waits
// (gx_pstep).
gpux_pbegin:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x9, gx_pact
        str     xzr, [x9]
        ADR_L   x9, gx_pk
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_on
        ldr     x9, [x9]
        cbz     x9, 9f
        sub     x10, x2, x1
        cmp     x10, #GX_RMIN
        b.lo    9f
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        bl      gx_idle
        ADR_L   x9, gx_prows                    // the GPU's end
        ldr     x9, [x9]
        add     x9, x20, x9
        cmp     x21, x9
        csel    x9, x21, x9, lo
        ADR_L   x10, gx_ptoks
        stp     x19, x20, [x10]                 // gx_ptoks, gx_pstart
        sub     x11, x21, x20
        stp     x9, x11, [x10, #16]             // gx_pend, gx_pn
        ADR_L   x10, gx_pnext
        stp     w20, w20, [x10]                 // gx_pnext, gx_pready
        stp     wzr, wzr, [x10, #8]             // gx_pfly, gx_pstate
        mov     x11, #-1                        // no slot of e holds a token
        ADR_L   x10, gx_petag
        stp     x11, x11, [x10]
        ADR_L   x10, gx_ply                     // the counts from zero (gx_ply,
        mov     x11, #0                         // gx_pwt, gx_pgot, gx_pchk)
1:      str     xzr, [x10, x11, lsl #3]
        add     x11, x11, #1
        cmp     x11, #GX_PCLR
        b.lo    1b
        mov     x9, #1
        ADR_L   x10, gx_pact
        str     x9, [x10]
        ADR_L   x0, gx_gen                      // the GPU thread woken
        ldr     w9, [x0]
        add     w9, w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 gx_pstep(uint32 gen w0) -> GXP_NONE (no chunk to make), GXP_AGAIN
// (one was made, or given up: call again), GXP_STUCK (the n-gram rows of the
// next one are not all in memory: try again later): the GPU thread, while no
// generation newer than gen waits, makes a chunk of PLE: up to gx_pchunk
// tokens from gx_pnext (a to b), until gx_pend.
// - e of its tokens (gx_pe_par: gx_pe_item on the GPU thread and its helpers)
//   into a slot of gx_pe, unless the slot holds them already (made ahead);
//   a token whose rows are not in memory is left for a later try, and the
//   chunk waits for it (gx_pstate's GXPS_STUCK, the main thread woken: it
//   may take those tokens for the CPU);
// - the claim: gx_pnext from a to b (CAS), against the main thread's, which
//   moves it past the tokens it takes (gpux_pple); gx_pfly = b while it runs;
// - its work list (gx_pwork, when the size changes) and FAU table at GXD_FAUP:
//   u0 the outputs of token a (gx_pout's row a - gx_pstart), u1 the tiles,
//   u2 the slot, u3 a row of e's bytes, u4 the work list, u5 M = (HC + 1) dim
//   | entries << 32;
// - one submission, as the router's (REQ_RESOURCE, PLE's timestamps, the
//   dispatch by gx_emit, the caches cleaned so the outputs are in memory,
//   the completion); while the GPU runs it, e of the next chunk into the
//   other slot (unless a job waits); its wait;
// - a self-check: token a's outputs (out of the caches first) all +0 mean
//   that the GPU did not see e or the tiles (GXPS_ZERO, gx_pz = a);
// - its counts (gx_ply), then gx_pfly = 0, gx_pready = b (release), gx_pseq
//   bumped and the main thread woken (gx_pwake).
// A failed submission or wait sets GXPS_FAIL. The main thread acts on both.
gx_pstep:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     w19, w0                         // the generation seen
        mov     x0, #GXP_NONE
        ADR_L   x9, gx_pact
        ldr     x9, [x9]
        cbz     x9, .Lps_ret
        ADR_L   x9, gx_pstate
        ldr     w9, [x9]
        tst     w9, #(GXPS_FAIL | GXPS_ZERO)
        b.ne    .Lps_ret
        ADR_L   x9, gx_pnext
        ldar    w20, [x9]                       // a
        ADR_L   x9, gx_pend
        ldr     x10, [x9]
        cmp     x20, x10
        b.hs    .Lps_ret
        mrs     x28, cntvct_el0                 // the step's start
        sub     x10, x10, x20
        ADR_L   x9, gx_pchunk
        ldr     x11, [x9]
        cmp     x10, x11
        csel    x21, x10, x11, lo               // c
        add     x22, x20, x21                   // b
        ADR_L   x9, gx_petag                    // its slot of e: the one made
        ldp     x10, x11, [x9]                  // ahead for a, else slot 0 from
        mov     x23, #0                         // nothing
        cmp     x10, x20
        b.eq    1f
        mov     x23, #1
        cmp     x11, x20
        b.eq    1f
        mov     x23, #0
        str     x20, [x9]
        ADR_L   x9, gx_pemask
        str     xzr, [x9]
1:      ADR_L   x9, gx_pstate                   // a new try
        ldr     w10, [x9]
        bic     w10, w10, #GXPS_STUCK
        str     w10, [x9]
        mov     x0, x23                         // e of the chunk's tokens not made
        mov     x1, x21
        bl      gx_pe_par
        mov     x27, x0                         // e's ns
        ADR_L   x9, gx_pemask
        ldr     x10, [x9, x23, lsl #3]
        mov     x11, #-1                        // c bits
        neg     x12, x21
        lsr     x11, x11, x12
        cmp     x10, x11
        b.ne    .Lps_stuck
        ADR_L   x9, gx_gen                      // a job came meanwhile: it first
        ldar    w10, [x9]                       // (e stays in its slot)
        cmp     w10, w19
        b.ne    .Lps_again
        ADR_L   x9, gx_pnext                    // the claim
        mov     w10, w20
        casal   w10, w22, [x9]
        cmp     w10, w20
        b.ne    .Lps_again                      // the main thread took them
        ADR_L   x9, gx_pfly
        stlr    w22, [x9]
        ADR_L   x9, gx_pwl_c                    // the work list, for c tokens
        ldr     x10, [x9]
        cmp     x10, x21
        b.eq    2f
        str     x21, [x9]
        mov     x0, x21
        bl      gx_pwork
2:      ADR_L   x9, gx_mem                      // the FAU table (uncached)
        ldr     x9, [x9, #(8 * GXM_DESC)]
        add     x9, x9, #GXD_FAUP
        ADR_L   x10, g_ctx
        ldr     x10, [x10, #CTX_DIM]
        add     x11, x10, x10, lsl #2           // M
        ADR_L   x12, gx_pstart
        ldr     x12, [x12]
        sub     x12, x20, x12                   // a's row of the outputs
        mul     x12, x12, x11
        ADR_L   x13, gx_pout
        ldr     x13, [x13]
        add     x12, x13, x12, lsl #2
        ADR_L   x13, gx_pt
        ldr     x13, [x13]
        stp     x12, x13, [x9]                  // u0, u1
        ADR_L   x12, gx_pe
        ldr     x12, [x12]
        mov     x13, #(GX_PCHUNK_MAX * 4)       // a slot: GX_PCHUNK_MAX rows
        mul     x13, x13, x10
        madd    x12, x23, x13, x12
        lsl     x13, x10, #2                    // a row's bytes
        stp     x12, x13, [x9, #16]             // u2, u3
        lsr     x12, x11, #5                    // tiles x c entries
        mul     x24, x12, x21
        ADR_L   x12, gx_pwl
        ldr     x12, [x12]
        orr     x13, x11, x24, lsl #32
        stp     x12, x13, [x9, #32]             // u4, u5
        bl      gpu_cs_begin
        ADR_L   x9, gpu_st                      // PLE's timestamps, cleared
        ldr     x25, [x9, #GS_EVT_CPU]
        ldr     x26, [x9, #GS_EVT_GPU]
        add     x25, x25, #GXT_PBASE
        add     x26, x26, #GXT_PBASE
        mov     x9, #0
3:      str     xzr, [x25, x9]
        add     x9, x9, #8
        cmp     x9, #GXT_SET
        b.lo    3b
        mov     x0, x25
        mov     x1, #GXT_SET
        bl      gpu_cache_clean
        ldr     x0, =((CS_REQ_RESOURCE << 56) | 1)
        bl      gpu_cs_emit
        movz    x0, #(CS_SET_SB_ENTRY << 8), lsl #48 // endpoint 0, other 0
        bl      gpu_cs_emit
        mov     x0, #CSR_DATA                   // the set's GPU address
        mov     x1, x26
        bl      gpu_cs_move48
        mov     x0, #GXT_START
        bl      gx_cs_stamp
        mov     x0, #GXK_PLE
        mov     x1, x24
        bl      gx_emit
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        mov     x0, #GXT_END
        bl      gx_cs_stamp
        bl      gpu_cs_tail
        mov     x24, x0                         // its seq
        bl      gpu_submit
        tbnz    x0, #63, .Lps_fail
        ADR_L   x9, gx_pend                     // meanwhile e of the next chunk
        ldr     x10, [x9]                       // into the other slot, unless
        cmp     x22, x10                        // a job waits
        b.hs    4f
        ADR_L   x9, gx_gen
        ldar    w11, [x9]
        cmp     w11, w19
        b.ne    4f
        eor     x12, x23, #1
        ADR_L   x9, gx_petag
        str     x22, [x9, x12, lsl #3]
        ADR_L   x9, gx_pemask
        str     xzr, [x9, x12, lsl #3]
        sub     x10, x10, x22
        ADR_L   x9, gx_pchunk
        ldr     x11, [x9]
        cmp     x10, x11
        csel    x1, x10, x11, lo
        mov     x0, x12
        bl      gx_pe_par
        add     x27, x27, x0
4:      mov     x0, x24                         // the wait
        ldr     x1, =GX_WAIT_NS
        bl      gpu_wait
        tbnz    x0, #63, .Lps_fail
        mov     x0, x25                         // its times (the mapping may be
        mov     x1, #GXT_SET                    // cached)
        bl      gpu_cache_inval
        ADR_L   x9, gx_ply
        ldr     x10, [x25, #16]                 // the dispatch: before, after
        ldr     x11, [x25, #32]
        cbz     x10, 5f
        cbz     x11, 5f
        sub     x11, x11, x10
        ldr     x12, [x9, #GXPL_BUSY]
        add     x12, x12, x11
        str     x12, [x9, #GXPL_BUSY]
5:      ADR_L   x9, g_ctx                       // the self-check: token a's
        ldr     x10, [x9, #CTX_DIM]             // outputs all +0?
        add     x10, x10, x10, lsl #2
        lsl     x26, x10, #2                    // a row's bytes
        ADR_L   x9, gx_pstart
        ldr     x9, [x9]
        sub     x9, x20, x9
        ADR_L   x10, gx_pout
        ldr     x10, [x10]
        madd    x24, x9, x26, x10
        mov     x0, x24
        mov     x1, x26
        bl      gpu_cache_inval
        movi    v0.16b, #0
6:      ldp     q1, q2, [x24], #32
        orr     v0.16b, v0.16b, v1.16b
        orr     v0.16b, v0.16b, v2.16b
        subs    x26, x26, #32
        b.ne    6b
        fmov    x9, d0
        mov     x10, v0.d[1]
        orr     x9, x9, x10
        cbz     x9, .Lps_zero
        ADR_L   x9, gx_ply                      // its counts
        ldp     x10, x11, [x9, #GXPL_CH]        // chunks, tokens
        add     x10, x10, #1
        add     x11, x11, x21
        stp     x10, x11, [x9, #GXPL_CH]
        ldr     x10, [x9, #GXPL_E]              // e's ns
        add     x10, x10, x27
        str     x10, [x9, #GXPL_E]
        mrs     x10, cntvct_el0                 // the step's ticks
        sub     x10, x10, x28
        ldr     x11, [x9, #GXPL_WALL]
        add     x11, x11, x10
        str     x11, [x9, #GXPL_WALL]
        ADR_L   x9, gx_pready                   // after its outputs and counts,
        stlr    w22, [x9]                       // then nothing in flight (a
        ADR_L   x9, gx_pfly                     // reader of gx_pfly = 0 sees
        stlr    wzr, [x9]                       // this gx_pready)
        bl      gx_pwake
.Lps_again:
        mov     x0, #GXP_AGAIN
        b       .Lps_ret
.Lps_stuck:
        ADR_L   x9, gx_pstate
        ldr     w10, [x9]
        orr     w10, w10, #GXPS_STUCK
        str     w10, [x9]
        bl      gx_pwake
        mov     x0, #GXP_STUCK
        b       .Lps_ret
.Lps_zero:
        ADR_L   x9, gx_pz
        str     x20, [x9]
        mov     w11, #GXPS_ZERO
        b       7f
.Lps_fail:
        mov     w11, #GXPS_FAIL
7:      ADR_L   x9, gx_pstate
        ldr     w10, [x9]
        orr     w10, w10, w11
        str     w10, [x9]
        ADR_L   x9, gx_pfly
        stlr    wzr, [x9]
        bl      gx_pwake
        mov     x0, #GXP_NONE
.Lps_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void gx_pwake(void): gx_pseq + 1 (release: what the GPU thread wrote
// before it is seen with it; only that thread writes it), the main thread
// woken (gpux_pple waits on it)
gx_pwake:
        ADR_L   x0, gx_pseq
        ldr     w9, [x0]
        add     w9, w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        ret

// uint64 gx_pe_par(uint64 slot x0, uint64 c x1) -> ns: e of the c tokens
// from gx_petag[slot] into the slot (gx_pe_item), a job of the GPU thread and
// its helpers (gx_par, its time not the experts')
gx_pe_par:
        stp     x29, x30, [sp, #-16]!
        mov     x2, x1
        mov     x1, x0
        ADR_L   x0, gx_pe_item
        bl      gx_seg_add
        ADR_L   x9, gx_pmode
        mov     x10, #1
        str     x10, [x9]
        bl      gx_par
        ADR_L   x9, gx_pmode
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret

// void gx_pe_item(uint64 slot x0, uint64 i x1, uint64 thread x2): an item of
// gx_pe_par: unless bit i of gx_pemask[slot] says it is made, e of position
// p = gx_petag[slot] + i (q4_ctx_at, q4_e: the CPU's code, so its bits) into
// row i of the slot, then out of the caches and the bit set; but only when
// the pages of its 16 n-gram rows are all in memory (mincore; an error
// counts as in memory), so that the GPU's threads never wait for the eMMC
// (the prompt's prefetch thread asked for them, q4_pf_ple_prefetch)
gx_pe_item:
        stp     x29, x30, [sp, #-208]!          // [sp, #64]: token, E1, E2,
        stp     x19, x20, [sp, #16]             // [sp, #76]: mincore's vector,
        stp     x21, x22, [sp, #32]             // [sp, #80]: the 16 rows
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        ADR_L   x9, gx_pemask
        ldr     x10, [x9, x19, lsl #3]
        lsr     x10, x10, x20
        tbnz    x10, #0, 9f                     // made before
        ADR_L   x9, gx_petag
        ldr     x1, [x9, x19, lsl #3]
        add     x1, x1, x20                     // p
        ADR_L   x9, gx_ptoks
        ldr     x0, [x9]
        bl      q4_ctx_at
        stp     w0, w1, [sp, #64]
        str     w2, [sp, #72]
        add     x3, sp, #80
        bl      q4_e_rows
        ADR_L   x9, g_ctx
        ldr     x21, [x9, #CTX_PLE_TAB]
        mov     x22, #0
1:      add     x9, sp, #80                     // row x22's bytes: their pages
        ldr     x0, [x9, x22, lsl #3]           // in memory?
        mov     x10, #72
        madd    x0, x0, x10, x21
        and     x23, x0, #4095
        add     x23, x23, #72                   // their span from the first page
        and     x0, x0, #~4095
        mov     x1, x23
        add     x2, sp, #76
        strh    wzr, [x2]
        mov     x8, #SYS_mincore
        svc     #0
        tbnz    x0, #63, 2f                     // an error: as if in memory
        ldrb    w9, [sp, #76]
        tbz     w9, #0, 9f
        cmp     x23, #4096                      // the second page
        b.ls    2f
        ldrb    w9, [sp, #77]
        tbz     w9, #0, 9f
2:      add     x22, x22, #1
        cmp     x22, #16
        b.lo    1b
        ADR_L   x9, g_ctx                       // row i of the slot
        ldr     x10, [x9, #CTX_DIM]
        mov     x11, #GX_PCHUNK_MAX
        madd    x11, x19, x11, x20
        mul     x11, x11, x10
        ADR_L   x9, gx_pe
        ldr     x9, [x9]
        add     x21, x9, x11, lsl #2
        ldp     w0, w1, [sp, #64]
        ldr     w2, [sp, #72]
        mov     x3, x21
        bl      q4_e
        mov     x0, x21                         // out of the caches
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_DIM]
        lsl     x1, x1, #2
        bl      gpu_cache_clean
        mov     x9, #1                          // made
        lsl     x9, x9, x20
        ADR_L   x10, gx_pemask
        add     x10, x10, x19, lsl #3
        ldsetal x9, x9, [x10]
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #208
        ret

// void gx_pwork(uint64 c x0): the work list of a chunk of c tokens (gx_pwl),
// an entry per warp (KERNELS.md section 15), tile after tile: per tile T of
// gx_pt (the keys', then the value's), per token t < c, 16 bytes: u32 T's
// offset, t (its row of e), t (its row of the chunk's outputs), T's first
// row 32 T; the 16 warps of a task then share their tile (GPU window 9: PLE's
// keys 8192 rows x 64 tokens in 18.3 ms so, 20.0 in the group4 order); then
// out of the caches. Leaf but for the cleaning.
gx_pwork:
        ADR_L   x9, g_ctx
        ldr     x10, [x9, #CTX_DIM]
        add     x11, x10, x10, lsl #2           // M
        lsr     x11, x11, #5                    // tiles
        lsl     x12, x10, #6                    // a tile's bytes
        ADR_L   x9, gx_pwl
        ldr     x9, [x9]
        mov     x13, x9
        mov     x14, #0                         // T
1:      cmp     x14, x11
        b.hs    3f
        mul     x15, x14, x12                   // its offset
        lsl     x16, x14, #5                    // its first row
        mov     x17, #0                         // t
2:      stp     w15, w17, [x13]
        stp     w17, w16, [x13, #8]
        add     x13, x13, #16
        add     x17, x17, #1
        cmp     x17, x0
        b.lo    2b
        add     x14, x14, #1
        b       1b
3:      mov     x0, x9
        sub     x1, x13, x9
        b       gpu_cache_clean

// (x0, x1) gpux_pple(uint64 p0 x0, uint64 B x1): q4_pf_ple, per pass of
// positions p0 .. p0 + B - 1: x0 = g, the pass's first g tokens whose keys
// and values the GPU made (x1: the row of p0 in gx_pout; a row is (HC + 1)
// dim f32, the HC keys then the value), the others to the CPU. Up to
// gx_pend, it waits while a chunk of the GPU's is in flight (gx_pfly) or
// about to be (e being made); when the GPU thread has nothing in flight and
// is stuck (GXPS_STUCK: the n-gram rows of its next chunk not in memory), it
// takes the rest of the pass for the CPU (gx_pnext moved past it, CAS) and
// the GPU goes on from there. A failed dispatch: a message, the GPU off for
// the rest of the run (gx_stop); a chunk whose outputs came back all +0: a
// message, PLE on the CPU for the rest of the run (gx_pk = 0); the pass on
// the CPU either way. Nothing without gx_pact. Its waits and the GPU's
// tokens counted (gx_pwt, gx_pgot).
gpux_pple:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0                         // p0
        mov     x22, #0                         // g
        ADR_L   x9, gx_pact
        ldr     x9, [x9]
        cbz     x9, .Lpp_ret
        add     x20, x0, x1
        ADR_L   x9, gx_pend
        ldr     x9, [x9]
        cmp     x20, x9
        csel    x20, x20, x9, ls                // e: the pass's end on the GPU
        cmp     x20, x19
        b.ls    .Lpp_ret
        bl      sys_clock_ns
        mov     x21, x0
1:      ADR_L   x9, gx_pseq
        ldar    w12, [x9]                       // the state of this count
        ADR_L   x9, gx_pstate
        ldr     w10, [x9]
        tst     w10, #(GXPS_FAIL | GXPS_ZERO)
        b.ne    .Lpp_bad
        ADR_L   x9, gx_pfly                     // (before gx_pready: none in
        ldar    w15, [x9]                       // flight means its last is seen)
        ADR_L   x9, gx_pready
        ldar    w11, [x9]
        cmp     x11, x20
        b.hs    3f                              // done to e
        cbnz    w15, 2f                         // a chunk in flight
        tbz     w10, #0, 2f                     // not stuck: a chunk soon
        ADR_L   x9, gx_pnext                    // stuck, nothing in flight: the
        ldar    w13, [x9]                       // rest of the pass to the CPU
        cmp     x13, x20
        b.hs    2f
        mov     w14, w13
        casal   w14, w20, [x9]
        cmp     w14, w13
        b.ne    1b                              // the GPU took a chunk meanwhile
        b       3f
2:      ADR_L   x0, gx_pseq                     // until the next count
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w12
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
3:      ADR_L   x9, gx_pready                   // g = done - p0 in 0 .. e - p0
        ldar    w11, [x9]
        subs    x22, x11, x19
        csel    x22, xzr, x22, lo
        sub     x10, x20, x19
        cmp     x22, x10
        csel    x22, x22, x10, lo
        bl      sys_clock_ns
        sub     x0, x0, x21
        ADR_L   x9, gx_pwt
        ldp     x10, x11, [x9]                  // gx_pwt, gx_pgot
        add     x10, x10, x0
        add     x11, x11, x22
        stp     x10, x11, [x9]
        b       .Lpp_ret
.Lpp_bad:
        ADR_L   x9, gx_pact                     // the pass and the rest on the CPU
        str     xzr, [x9]
        tbz     w10, #2, 4f                     // GXPS_ZERO
        ADR_L   x9, gx_pk
        str     xzr, [x9]
        ADR_L   x0, gxr_pzero
        ADR_L   x1, gx_pz
        bl      gx_fields
        b       .Lpp_ret
4:      ADR_L   x0, gxm_pfail
        bl      gx_msg
        bl      gx_stop
.Lpp_ret:
        mov     x0, x22
        mov     x1, #0
        cbz     x22, 9f
        ADR_L   x9, gx_pstart                   // the row of p0
        ldr     x9, [x9]
        sub     x9, x19, x9
        ADR_L   x10, g_ctx
        ldr     x10, [x10, #CTX_DIM]
        add     x10, x10, x10, lsl #2
        lsl     x10, x10, #2
        ADR_L   x11, gx_pout
        ldr     x11, [x11]
        madd    x1, x9, x10, x11
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gpux_pcheck(uint64 p0 x0, uint64 g x1, const float *keys x2, const
// float *vals x3): --gpu-check, q4_pf_ple after the CPU's keys and values of
// its pass from p0 (keys: HC dim floats a token, values: dim): those of its
// first g tokens against the GPU's (gx_pout, out of the caches first), bit
// for bit; in gx_pchk the count of those that differ, of the words compared
// and the first that differs: its token, row, the GPU's and the CPU's words
// (gpux_pfin prints them)
gpux_pcheck:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        ADR_L   x9, g_ctx
        ldr     x23, [x9, #CTX_DIM]
        lsl     x24, x23, #2                    // HC dim: the keys of a token
        add     x25, x24, x23                   // M
        ADR_L   x9, gx_pstart                   // the GPU's row of p0
        ldr     x9, [x9]
        sub     x9, x19, x9
        mul     x9, x9, x25
        ADR_L   x10, gx_pout
        ldr     x10, [x10]
        add     x26, x10, x9, lsl #2
        mov     x27, #0                         // t
1:      cmp     x27, x20
        b.hs    9f
        mov     x0, x26
        lsl     x1, x25, #2
        bl      gpu_cache_inval
        ADR_L   x9, gx_pchk
        mov     x10, #0                         // j
2:      cmp     x10, x24                        // the CPU's word: a key, else
        b.hs    3f                              // the value
        mul     x11, x27, x24
        add     x11, x11, x10
        ldr     w12, [x21, x11, lsl #2]
        b       4f
3:      mul     x11, x27, x23
        add     x11, x11, x10
        sub     x11, x11, x24
        ldr     w12, [x22, x11, lsl #2]
4:      ldr     w13, [x26, x10, lsl #2]
        cmp     w12, w13
        b.eq    5f
        ldr     x14, [x9, #8]
        add     x14, x14, #1
        str     x14, [x9, #8]
        cmp     x14, #1
        b.ne    5f
        add     x15, x19, x27
        stp     x15, x10, [x9, #24]             // the first: token, row,
        stp     x13, x12, [x9, #40]             // the GPU's word, the CPU's
5:      add     x10, x10, #1
        cmp     x10, x25
        b.lo    2b
        ldr     x14, [x9, #16]                  // words compared
        add     x14, x14, x25
        str     x14, [x9, #16]
        add     x26, x26, x25, lsl #2
        add     x27, x27, #1
        b       1b
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void gpux_pfin(uint64 l x0): q35_prefill after the last pass's PLE of its
// layer l: the GPU makes no more chunks of the prompt (gx_pnext = gx_pend;
// none was in flight, gpux_pple waited for those of its passes); with
// --gpu-check a line, "[asm-llm] gpu check ple l=L: N values equal" or "D of
// N values differ; the first: token t, row r: GPU 0x.., CPU 0x.." (r: a row
// of the HC keys, then the value's); with --gpu-layers a line on the GPU's
// share: its tokens of the prompt's, its chunks, its busy time, the GPU
// thread's time in them and the helpers' in e, the main thread's waits; all
// of them also in the prompt's counts for gpux_report.
gpux_pfin:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADR_L   x9, gx_pact
        ldr     x10, [x9]
        cbz     x10, 9f
        str     xzr, [x9]
        ADR_L   x9, gx_pend
        ldr     x10, [x9]
        ADR_L   x9, gx_pnext
        stlr    w10, [x9]
        ADR_L   x20, gx_pv                      // gx_fields' values: layer, the
        ADR_L   x9, gx_pgot                     // GPU's tokens, the prompt's,
        ldr     x10, [x9]                       // chunks, busy, the GPU thread,
        stp     x19, x10, [x20]                 // e, waited
        ADR_L   x9, gx_pn
        ldr     x10, [x9]
        ADR_L   x9, gx_ply
        ldr     x11, [x9, #GXPL_CH]
        stp     x10, x11, [x20, #16]
        ldr     x0, [x9, #GXPL_BUSY]
        bl      gx_ticks_ns
        str     x0, [x20, #32]
        ADR_L   x9, gx_ply
        ldr     x0, [x9, #GXPL_WALL]
        bl      gx_ticks_ns
        str     x0, [x20, #40]
        ADR_L   x9, gx_ply
        ldr     x10, [x9, #GXPL_E]
        ADR_L   x9, gx_pwt
        ldr     x11, [x9]
        stp     x10, x11, [x20, #48]
        ADR_L   x9, gx_st                       // the prompt's
        mov     x10, #0
1:      add     x11, x9, x10, lsl #3
        ldr     x12, [x11, #GXS_PTOK]
        add     x13, x10, #1
        ldr     x13, [x20, x13, lsl #3]
        add     x12, x12, x13
        str     x12, [x11, #GXS_PTOK]
        add     x10, x10, #1
        cmp     x10, #7
        b.lo    1b
        ADR_L   x9, gx_check                    // --gpu-check: its line
        ldr     x9, [x9]
        cbz     x9, 3f
        ADR_L   x9, gx_pchk
        ldp     x10, x11, [x9, #8]              // (gx_pchk 0: the line's layer)
        str     x19, [x9]
        ADR_L   x0, gxr_pchk_eq
        cbz     x10, 2f
        ADR_L   x0, gxr_pchk_ne
2:      mov     x1, x9
        bl      gx_fields
        ADR_L   x9, gx_pchk
        ldr     x10, [x9, #8]
        cbz     x10, 3f
        mov     x0, #2
        ADR_L   x1, gxr_c_gpu
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_pchk
        ldr     x1, [x9, #40]
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, gxr_c_cpu
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_pchk
        ldr     x1, [x9, #48]
        mov     x2, #8
        bl      gpu_write_hex
        ADR_L   x0, gxm_nl
        bl      gx_msg
3:      ADR_L   x9, gx_verbose                  // --gpu-layers: its line
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x0, gxr_pl
        mov     x1, x20
        bl      gx_fields
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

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
gxm_shauto:     .asciz "its share of a layer's pairs by the last one's times; "
gxm_kfrom:      .asciz "kernels from "
gxm_swg:        .asciz "; SwiGLU on the GPU"
gxm_swc:        .asciz "; SwiGLU on the threads"
gxm_scg:        .asciz ", the outputs written into buf_my\n"
gxm_scm:        .asciz ", the outputs merged by the pool\n"
gxm_sp:         .asciz " "
gxm_nl:         .asciz "\n"
gxm_stub:       .asciz "no kernels: empty dispatches, those experts on the CPU\n"
gxm_rk1:        .asciz "[asm-llm] gpu    : the router's logits on the GPU (mvb_k2048), of up to "
gxm_rk2:        .asciz " tokens a prompt; its tiles "
gxm_rk3:        .asciz " MiB\n"
gxm_rkno:       .asciz "[asm-llm] gpu    : mvb_k2048 loaded, but the routers are not BF16 rows of whole 32-row tiles: the router on the CPU\n"
gxm_rkmem:      .asciz "[asm-llm] gpu    : no GPU memory for the router's tiles: the router on the CPU\n"
gxm_rnoimp:     .asciz "[asm-llm] gpu    : buf_mbxb could not be mapped on the GPU: the router on the CPU for this prompt\n"
gxm_rimp:       .asciz "[asm-llm] gpu    : buf_mbxb mapped on the GPU, "
gxm_rfail:      .asciz "[asm-llm] gpu    : a router dispatch failed: its layer's router and the rest of the run on the CPU\n"
gxr_rz0:        .asciz "[asm-llm] gpu    : ERROR: the router's logits of layer "
gxr_rz1:        .asciz " came back all zero (row "
gxr_rz2:        .asciz "): the GPU did not see its input; the router on the CPU for the rest of the run\n"
gxm_pk1:        .asciz "[asm-llm] gpu    : PLE's keys and values on the GPU (mvb_k2048) in chunks of "
gxm_pk2:        .asciz " tokens, of up to "
gxm_pk3:        .asciz " tokens a prompt; their tiles "
gxm_pk4:        .asciz " MiB, outputs "
gxm_pkmem:      .asciz "[asm-llm] gpu    : no GPU memory for PLE's tiles: PLE on the CPU\n"
gxm_pfail:      .asciz "[asm-llm] gpu    : a dispatch of PLE's failed: PLE and the rest of the run on the CPU\n"
gxr_pz0:        .asciz "[asm-llm] gpu    : ERROR: PLE's keys and values came back all zero (token "
gxr_pz1:        .asciz "): the GPU did not see its input; PLE on the CPU for the rest of the run\n"
gxr_pc0:        .asciz "[asm-llm] gpu check ple l="
gxr_pc1:        .asciz ", row "
gxr_pl0:        .asciz "[asm-llm] gpu ple l="
gxr_pl1:        .asciz " tokens on the GPU in "
gxr_pl2:        .asciz " chunks, busy "
gxr_pl3:        .asciz " ms (the GPU thread "
gxr_pl4:        .asciz " ms, e "
gxr_pl5:        .asciz " ms), waited "
gxr_pl6:        .asciz " ms"
gxr_pr4:        .asciz "; ple: "
gxm_ak1:        .asciz "[asm-llm] gpu    : the attention's scores on the GPU (aqk_d256), rows of up to "
gxm_ak2:        .asciz " positions; K' "
gxm_ak3:        .asciz " MiB, scores "
gxm_akno:       .asciz "[asm-llm] gpu    : aqk_d256 loaded, but the model has no attention layers whose query heads make groups of 4 within a kv head: the attention on the CPU\n"
gxm_akh:        .asciz "[asm-llm] gpu    : an f16 cache: the attention on the CPU, in half precision\n"
gxm_akmem:      .asciz "[asm-llm] gpu    : no GPU memory for the attention's scores: the attention on the CPU\n"
gxm_afail:      .asciz "[asm-llm] gpu    : an attention dispatch failed: its pass's scores and the rest of the run on the CPU\n"
gxr_az0:        .asciz "[asm-llm] gpu    : ERROR: the attention's scores of layer "
gxr_az1:        .asciz " came back all zero (head group "
gxr_az2:        .asciz "): the GPU did not see its input; the attention on the CPU for the rest of the run\n"
gxr_al1:        .asciz ": attention: the GPU busy "
gxr_al2:        .asciz " submissions (the GPU thread "
gxr_al3:        .asciz " ms), the pool waited "
gxr_ap0:        .asciz "[asm-llm] gpu    : attention: the GPU busy "
gxr_ac0:        .asciz "[asm-llm] gpu check attn l="
gxr_ac1:        .asciz " values differ; the first seen: token "
gxr_ac2:        .asciz ", head "
gxr_ac3:        .asciz ", key "
gxs_kdir_def:   .asciz "build/shaders"
gxs_kgu:        .asciz "mm_q4k_gu"
gxs_kdn4:       .asciz "mm_q4k_dn"
gxs_kdn5:       .asciz "mm_q5k_dn"
gxs_kdn4s:      .asciz "mm_q4k_dn_sc"
gxs_kdn5s:      .asciz "mm_q5k_dn_sc"
gxs_ksw:        .asciz "swq8"
gxs_kgu8:       .asciz "mm_iq4_gu"
gxs_kmvb:       .asciz "mvb_k2048"
gxs_kaqk:       .asciz "aqk_d256"
gxs_q4k:        .asciz "q4k"
gxs_q5k:        .asciz "q5k"
gxs_iq4:        .asciz "iq4"
gxs_meta:       .asciz ".meta"
gxs_bin:        .asciz ".bin"
gxs_mtype:      .asciz "meta type"
gxs_mk:         .asciz "meta K"
gxs_mwork:      .asciz "meta work"
gxs_mtileb:     .asciz "meta tile_bytes"
gxs_md:         .asciz "meta D"
gxs_mheads:     .asciz "meta heads"
gxs_mpos:       .asciz "meta positions"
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
gxr_rc0:        .asciz "[asm-llm] gpu check router l="
gxr_rc1:        .asciz " values differ; the first: token "
gxr_rc2:        .asciz ", expert "
gxr_lr0:        .asciz "; router: the GPU busy "
gxr_lr1:        .asciz " ms in "
gxr_lr2:        .asciz " submissions, waited "
gxr_lr3:        .asciz " ms\n"
gxr_pr2:        .asciz " submissions (the GPU thread "
gxr_pr3:        .asciz " ms), waited "
gxr_l0:         .asciz "[asm-llm] gpu l="
gxr_l1:         .asciz ": "
gxr_l2:         .asciz " experts, "
gxr_l3:         .asciz " pairs, "
gxr_l4:         .asciz " slots, "
gxr_l5:         .asciz " batches; tiles "
gxr_g0:         .asciz "[asm-llm] gpu    : the GPU busy "
gxr_g1:         .asciz " ms (gate/up "
gxr_g2:         .asciz " ms, SwiGLU "
gxr_g3:         .asciz " ms, down "
gxr_g4:         .asciz " ms) at "
gxr_g5:         .asciz " MHz; its submissions "
gxr_g6:         .asciz " ms, idle between them "
gxr_g7:         .asciz " ms; the GPU thread "
gxr_g8:         .asciz " ms, to the first submissions "
gxr_g8l:        .asciz " ms, to the first submission "
gxr_g9:         .asciz " ms; devfreq "
gxr_g10:        .asciz " MHz (least "
gxr_g11:        .asciz ", greatest "
gxr_g12:        .asciz ")"
gxr_g13:        .asciz " ms; devfreq least "
gxr_g14:        .asciz " MHz; warm-up "
gxr_g15:        .asciz " submissions in "
gxr_g16:        .asciz " ms, devfreq "
gxr_g17:        .asciz " then "
gxr_g18:        .asciz " MHz"
gxr_gl0:        .asciz "[asm-llm] gpu l="
gxr_gl1:        .asciz ": the GPU busy "
gxs_freq:       .asciz "/sys/class/devfreq/fb000000.gpu/cur_freq"
        .balign 8
gx_knames:      .quad gxs_kgu, gxs_kdn4, gxs_kdn5, gxs_kdn4s, gxs_kdn5s, gxs_ksw
                .quad gxs_kgu8, gxs_kmvb, gxs_kaqk
gx_ktypes:      .quad gxs_q4k, gxs_q4k, gxs_q5k, gxs_q4k, gxs_q5k, 0, gxs_iq4, 0, 0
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
gxr_prompt2:    .quad gxr_g0, 1, GXS_BUSY / 8   // the prompt's GPU times (gx_st)
                .quad gxr_g1, 1, GXS_BGU / 8
                .quad gxr_g2, 1, GXS_BSW / 8
                .quad gxr_g3, 1, GXS_BDN / 8
                .quad gxr_g4, 0, GXS_MHZ / 8
                .quad gxr_g5, 1, GXS_SUBS / 8
                .quad gxr_g6, 1, GXS_IDLE / 8
                .quad gxr_g7, 1, GXS_WALL / 8
                .quad gxr_g8, 1, GXS_FIRST / 8
                .quad gxr_g13, 0, GXS_FMIN / 8
                .quad gxr_g11, 0, GXS_FMAX / 8
                .quad gxr_g14, 0, GXS_WN / 8
                .quad gxr_g15, 1, GXS_WMS / 8
                .quad gxr_g16, 0, GXS_WF0 / 8
                .quad gxr_g17, 0, GXS_WF1 / 8
                .quad gxr_g18, 3, 0
                .quad 0, 0, 0
gxr_layer2:     .quad gxr_gl0, 0, 0             // a layer's GPU times (gx_lv 18-29:
                .quad gxr_gl1, 1, 18            // busy, gate/up, SwiGLU, down, MHz,
                .quad gxr_g1, 1, 19             // the submissions, idle between,
                .quad gxr_g2, 1, 20             // the GPU thread, to the first
                .quad gxr_g3, 1, 21             // submission, devfreq first,
                .quad gxr_g4, 0, 22             // least, greatest)
                .quad gxr_g5, 1, 23
                .quad gxr_g6, 1, 24
                .quad gxr_g7, 1, 25
                .quad gxr_g8l, 1, 26
                .quad gxr_g9, 0, 27
                .quad gxr_g10, 0, 28
                .quad gxr_g11, 0, 29
                .quad gxr_g12, 3, 0
                .quad 0, 0, 0
gxr_layer3:     .quad gxr_lr0, 1, 30            // a layer's router (gx_lv 30-32:
                .quad gxr_lr1, 0, 31            // the GPU's busy time, its
                .quad gxr_lr2, 1, 32            // submissions, the main thread's
                .quad gxr_lr3, 3, 0             // wait)
                .quad 0, 0, 0
gxr_prompt3:    .quad gxr_lr0, 1, GXS_RBUSY / 8 // the prompt's router (gx_st)
                .quad gxr_lr1, 0, GXS_RSUBS / 8
                .quad gxr_pr2, 1, GXS_RWALL / 8
                .quad gxr_pr3, 1, GXS_RWAIT / 8
                .quad gxr_lr3, 3, 0
                .quad 0, 0, 0
gxr_lend:       .quad gxm_nl, 3, 0              // a line's end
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
gxr_rchk_ne:    .quad gxr_rc0, 0, 0             // gx_cv: layer, differing, values,
                .quad gxr_c1, 0, 1              // token, expert
                .quad gxr_c2, 0, 2
                .quad gxr_rc1, 0, 3
                .quad gxr_rc2, 0, 4
                .quad 0, 0, 0
gxr_rchk_eq:    .quad gxr_rc0, 0, 0
                .quad gxr_c1, 0, 2
                .quad gxr_c9, 3, 0
                .quad 0, 0, 0
gxr_rzero:      .quad gxr_rz0, 0, 0             // gx_cv: layer, row
                .quad gxr_rz1, 0, 1
                .quad gxr_rz2, 3, 0
                .quad 0, 0, 0
gxr_azero:      .quad gxr_az0, 0, 0             // gx_cv: layer, head group
                .quad gxr_az1, 0, 1
                .quad gxr_az2, 3, 0
                .quad 0, 0, 0
gxr_alayer:     .quad gxr_l0, 0, 0              // a layer's attention (gx_alv:
                .quad gxr_al1, 1, 1             // layer, the GPU's busy time, its
                .quad gxr_lr1, 0, 2             // submissions, the items' waits,
                .quad gxr_al2, 1, 4             // the GPU thread's time)
                .quad gxr_al3, 1, 3
                .quad gxr_lr3, 3, 0
                .quad 0, 0, 0
gxr_prompt4:    .quad gxr_ap0, 1, GXS_ABUSY / 8 // the prompt's attention (gx_st)
                .quad gxr_lr1, 0, GXS_ASUBS / 8
                .quad gxr_al2, 1, GXS_AWALL / 8
                .quad gxr_al3, 1, GXS_AWAIT / 8
                .quad gxr_lr3, 3, 0
                .quad 0, 0, 0
gxr_achk_ne:    .quad gxr_ac0, 0, 0             // gx_cv: layer, differing, compared,
                .quad gxr_c1, 0, 1              // token, head, key
                .quad gxr_c2, 0, 2
                .quad gxr_ac1, 0, 3
                .quad gxr_ac2, 0, 4
                .quad gxr_ac3, 0, 5
                .quad 0, 0, 0
gxr_achk_eq:    .quad gxr_ac0, 0, 0
                .quad gxr_c1, 0, 2
                .quad gxr_c9, 3, 0
                .quad 0, 0, 0
gxr_pzero:      .quad gxr_pz0, 0, 0             // gx_pz: the token
                .quad gxr_pz1, 3, 0
                .quad 0, 0, 0
gxr_pchk_ne:    .quad gxr_pc0, 0, 0             // gx_pchk: layer, differing,
                .quad gxr_c1, 0, 1              // values, token, row
                .quad gxr_c2, 0, 2
                .quad gxr_rc1, 0, 3
                .quad gxr_pc1, 0, 4
                .quad 0, 0, 0
gxr_pchk_eq:    .quad gxr_pc0, 0, 0
                .quad gxr_c1, 0, 2
                .quad gxr_c9, 3, 0
                .quad 0, 0, 0
gxr_pl:         .quad gxr_pl0, 0, 0             // gx_pv: layer, the GPU's tokens,
                .quad gxr_c1, 0, 1              // the prompt's, chunks, busy,
                .quad gxr_c2, 0, 2              // the GPU thread, e, waited
                .quad gxr_pl1, 0, 3
                .quad gxr_pl2, 1, 4
                .quad gxr_pl3, 1, 5
                .quad gxr_pl4, 1, 6
                .quad gxr_pl5, 1, 7
                .quad gxr_s10, 3, 0
                .quad 0, 0, 0
gxr_prompt5:    .quad gxr_pr4, 0, GXS_PTOK / 8  // the prompt's PLE (gx_st)
                .quad gxr_c2, 0, GXS_PN / 8
                .quad gxr_pl1, 0, GXS_PCH / 8
                .quad gxr_pl2, 1, GXS_PBUSY / 8
                .quad gxr_pl3, 1, GXS_PWALL / 8
                .quad gxr_pl4, 1, GXS_PE / 8
                .quad gxr_pl5, 1, GXS_PWAIT / 8
                .quad gxr_pl6, 3, 0
                .quad 0, 0, 0
gx_pnap:        .quad 0, GX_PNAP_NS             // the GPU thread's wait when stuck
gx_1e6:         .double 1000000.0
gx_mib:         .double 1048576.0

        .data
        .balign 8
gx_share:       .quad GX_SHARE_DEF              // --gpu-share
gx_as:          .quad GX_AS_DEF, GX_AS_DEF      // auto: the next layer's, 1/256 percent
gx_min:         .quad GPU_MIN_HYB               // --gpu-min
gx_pchunk:      .quad GX_PCHUNK_DEF             // --gpu-ple: tokens a chunk (0: PLE on the CPU)
gx_kdir:        .quad gxs_kdir_def              // --gpu-kernels
gx_freq_fd:     .quad -1                        // devfreq's cur_freq, read-only

        .bss
        .balign 8
gx_on:          .skip 8                         // 1: the GPU takes experts of the prompt
gx_held:        .skip 8                         // 1: but not of this one (gpux_hold)
gx_none:        .skip 8                         // 1: nor of any of this request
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
gx_g8:          .skip 8                         // 1: gate/up is IQ4_XS (G8)
gx_kgu:         .skip 8                         // the layer's gate/up kernel (GXN_*)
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
gx_t0v:         .skip 8                         // --gpu-share auto: when its rows were
gx_tend:        .skip 8                         // there, the GPU's end (ticks)
gx_mem:         .skip 8 * GXM_N                 // the GPU memory (CPU = GPU address)
gx_size:        .skip 8 * GXM_N
gx_kgpu:        .skip 8 * GXN_N                 // the kernels' code (GPU), 0: none
gx_st:          .skip 8 * GXS_N
gx_ly:          .skip 8 * GXY_N                 // the layer's (the GPU's threads)
gx_lv:          .skip 8 * 34                    // the layer's lines
gx_lt:          .skip 8 * GXL_N                 // its GPU timestamps (the GPU thread)
gx_seq:         .skip 8 * 2                     // the batches' submissions, by parity
gx_job:         .skip 8                         // the job: generation << 8 | kind
gx_wsz_gu:      .skip 8                         // a set of the work lists: bytes
gx_wsz_dn:      .skip 8
gx_warm_ms:     .skip 8                         // --gpu-warm
gx_warmed:      .skip 8                         // 1: this prompt's warm-up posted
gx_warm_until:  .skip 8                         // its end, ns
gx_warm_n:      .skip 8                         // its work list's entries
gx_freq_buf:    .skip 32
gx_rk:          .skip 8                         // 1: the router's logits on the GPU (mvb)
gx_ract:        .skip 8                         // 1: this prompt's (gpux_rbegin)
gx_rt:          .skip 8                         // the routers' B16T tiles (GPU memory)
gx_rtb:         .skip 8                         // a tile's bytes (32 rows), tiles a
gx_rtl:         .skip 8                         // layer, a layer's tile bytes
gx_rlb:         .skip 8
gx_rlog:        .skip 8                         // the logits [token][expert] (GPU memory)
gx_rwl:         .skip 8                         // the work list after them
gx_rrows:       .skip 8                         // tokens the logits hold
gx_rchk_buf:    .skip 8                         // the CPU's logits (--gpu-check)
gx_rstart:      .skip 8                         // the prompt's first position
gx_rx_gpu:      .skip 8                         // the GPU's address of its first row of buf_mbxb
gx_rimp:        .skip 8 * 3                     // buf_mbxb imported (slot 1): lo, hi, GPU address
gx_rimp_bad:    .skip 8 * 2                     // the range that failed
gx_rl_layer:    .skip 8                         // the layer posted (-1: none yet), its
gx_rl_tokens:   .skip 8                         // tokens so far, its first job
gx_rl_first:    .skip 8                         // (a count of gx_rq_post)
gx_rchk:        .skip 8 * 3                     // --gpu-check: layer, n, pending
gx_rq_fail:     .skip 8                         // 1: a job of the queue failed
gx_rly:         .skip 8 * 4                     // the layer's jobs: busy and wall ticks,
                                                // cycles, submissions (the GPU thread)
gx_pk:          .skip 8                         // 1: PLE's keys and values on the GPU (gx_pinit)
gx_pact:        .skip 8                         // 1: this prompt's (gpux_pbegin .. gpux_pfin)
gx_pk16:        .skip 8                         // the keys' BF16 rows, the value's
gx_pv16:        .skip 8                         // (q4_pkv16)
gx_pt:          .skip 8                         // their B16T tiles (GPU memory)
gx_pe:          .skip 8                         // e: two slots of GX_PCHUNK_MAX rows (GPU
gx_pwl:         .skip 8                         // memory), then the work list of a chunk,
gx_pout:        .skip 8                         // then the outputs [token][(HC + 1) dim]
gx_prows:       .skip 8                         // tokens the outputs hold
gx_pwl_c:       .skip 8                         // the tokens the work list is for (0: none)
gx_ptoks:       .skip 8                         // the prompt's IDs, its first position, the
gx_pstart:      .skip 8                         // GPU's end, the prompt's tokens
gx_pend:        .skip 8                         // (gpux_pbegin)
gx_pn:          .skip 8
gx_petag:       .skip 8 * 2                     // per slot of e: its first position (-1:
gx_pemask:      .skip 8 * 2                     // none), its tokens made (a bit each)
gx_pz:          .skip 8                         // the token of a chunk of all +0 outputs
gx_pmode:       .skip 8                         // 1: gx_par's time is PLE's e
gx_ply:         .skip 8 * 5                     // the prompt's chunks (GXPL_*)
gx_pwt:         .skip 8                         // ns gpux_pple waited, tokens it gave the
gx_pgot:        .skip 8                         // GPU
gx_pchk:        .skip 8 * 7                     // --gpu-check: layer, differing, compared,
                                                // the first: token, row, both words
gx_pv:          .skip 8 * 8                     // gpux_pfin's line
gx_ak:          .skip 8                         // 1: the attention's scores on the GPU (aqk)
gx_aact:        .skip 8                         // 1: this prompt's (gpux_abegin)
gx_noat:        .skip 8                         // --gpu-attn-cpu (or a request's)
gx_aS:          .skip 8                         // positions a K' and a score row hold (S)
gx_akp:         .skip 8                         // the attention layers' K' (GPU memory)
gx_aqm:         .skip 8                         // Qmix of a pass
gx_asc:         .skip 8                         // the scores of a pass [token][head][S]
gx_awl:         .skip 8                         // a job's work list
gx_akcur:       .skip 8                         // qa_item: the layer's K' (0: none)
gx_apass:       .skip 8                         // 1: the pass's scores to the GPU (Qmix)
gx_apos0:       .skip 8                         // the pass: pos0, B, buf_dnb's rows,
gx_aB:          .skip 8                         // their bytes, the layer (gpux_apre)
gx_adnb:        .skip 8
gx_arow:        .skip 8
gx_alayer:      .skip 8
gx_afill:       .skip 8                         // gx_akfill_item: the rows to fill
gx_awl_key:     .skip 8 * 2                     // the work list's B | pos0 << 32, its entries
gx_aq_base:     .skip 8                         // gx_rq_post before the pass's first job
gx_ag:          .skip 8                         // the pass's jobs (head groups)
gx_apost_flag:  .skip 8                         // 1: the pass's jobs posted
gx_agmode:      .skip 8                         // attn_pair_item: 1 the GPU's scores,
                                                // 2 compared (--gpu-check), 0 the CPU's
gx_ahad:        .skip 8                         // 1: the layer had a pass on the GPU
gx_await_t:     .skip 8                         // the items' waits (ticks, their sum)
gx_aly:         .skip 8 * 4                     // the layer's jobs: busy and wall ticks,
                                                // cycles, submissions (the GPU thread)
gx_alv:         .skip 8 * 5                     // the layer's line
gx_achk:        .skip 8 * 7                     // --gpu-check: differing, compared, the
                                                // first seen: token, head, key, words
gx_akoff:       .skip 8 * MAX_LAYERS            // each layer's K' offset (-1: none)
gx_azero:       .skip GX_AGMAX                  // 1: group g's scores came back all +0
gx_pnseg:       .skip 8                         // the next job of the threads: its
gx_pseg:        .skip 24 * GX_SEGS_MAX          // segments (fn, arg, items)
gx_gen:         .skip 4                         // futex words: the job's generation,
gx_done:        .skip 4                         // the last one done, the last one
gx_rows_done:   .skip 4                         // whose rows are there, helpers gone
gx_hexit:       .skip 4
gx_rq_post:     .skip 4                         // the router's queue: jobs posted
gx_rq_done:     .skip 4                         // (the main thread), done (the GPU thread)
gx_pnext:       .skip 4                         // PLE: the next position the GPU may take
gx_pready:      .skip 4                         // (CAS: the GPU thread, the main thread),
gx_pfly:        .skip 4                         // the end of its last chunk done (release),
gx_pstate:      .skip 4                         // of the one in flight (0: none), GXPS_*,
gx_pseq:        .skip 4                         // a futex word bumped at each change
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
gx_rq:          .skip 16 * GX_RQ_MAX            // the router's jobs: layer, B, first row;
                                                // the attention's: layer | GX_RQ_ATT, B,
                                                // pos0, head group
gx_pathbuf:     .skip 256
gx_silu_buf:    .skip GX_THREADS_MAX * 4 * Q8_MAX_K // a gate row's copy, per thread
gx_meta:        .skip GX_META_MAX
