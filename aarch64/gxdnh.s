// ============================================================================
// gxdnh.s — Gated DeltaNet's heads of the prompt on the RK3588's Mali-G610
// (--gpu, the dnh kernel: shaders/KERNELS.md section 17), beside the pool's
//
// In each pass of a DeltaNet layer (q35_prefill) the value heads j0..31 run on
// the GPU (dnh, with the bits of dn_head_core before its gated norm) while the
// pool runs heads 0..j0-1 (dnb_head_item), j0 = 32 - G, G = --gpu-dnh (16:
// GPU window 11 gave 11.8 ms for the 32 heads of a pass of 256 tokens, about
// what the four A76 take). The GPU thread runs the job (gx_dq_drain from its
// loop): one submission of one dispatch.
//
// The GPU's memory (gx_dm, CPU-cached, SAME_VA, ours alone): the kernel's
// descriptors and timestamps; per token the gate records (decay, beta, kq of
// the head's key head), the rows (buf_dnb's layout: q and k of the 16 key
// heads, v of the GPU's heads) and o before the gated norm; three state
// buffers of G heads: X0, X1 and Z (zero, never written). The state of the
// GPU's heads lives on the GPU only while its layer's passes run: the first
// pass reads Z (a prompt from position 0, whose slots q35_prefill zeroed) or
// X0 (a copy of the slots: --serve's prompt that extends the last one), each
// pass writes the other buffer of X0, X1 (so a failed pass leaves its input
// whole), and after the layer's last pass (gx_dlend) the pool copies the
// state back into the layer's slots, where decode, the snapshots and the next
// prompt find it.
//
// Coherence (GPU-DESIGN.md): what the GPU reads (descriptors, gate records,
// rows, the states copied in) is cleaned by the core that wrote it (DC CVAC)
// before the job is posted; what it writes (o, X0, X1, its timestamps) no CPU
// writes, and its readers clean and invalidate it (DC CIVAC) after the job and
// before any load.
//
// The pool's steps for the GPU's heads: before the job, per token, kq of the
// 16 key heads in dn_head_core's order and the copies (gx_dprep_item); after
// it, per token, o of the GPU's heads into buf_batt and dn_gnorm, the gated
// norm as dn_head_core ends (gx_dgn_item). So every output is the pool's bits.
//
// With --gpu-check the pool runs every head as without the GPU, and each pass
// compares the GPU's o (gated by the pool into gx_dchk_buf) and its state with
// the pool's, a line per layer; the run goes on with the pool's. A failed job
// puts the pass's GPU heads on the pool from their state before it and turns
// the GPU off (gx_stop), as a failed dispatch of the experts does; a job whose
// first token's o is all +0 (the GPU saw no input) does the same for
// DeltaNet's heads alone, with a message.
// ============================================================================
        .include "constants.s"
        .include "gpu_defs.s"

        .equ GXD_MIN,       MAX_BATCH           // fewer tokens in a prompt: the pool
        .equ GXD_HEADS_DEF, 16                  // the GPU's value heads (--gpu-dnh)
        .equ GXD_NKH,       16                  // the shapes dnh.bin is built for
        .equ GXD_NVH,       32
        .equ GXD_ROW,       49152               // a row of buf_dnb: q, k, v, z heads
        .equ GXD_QROW,      16384               // a token's o (a row of buf_batt)
        .equ GXD_HB,        65536               // a head's state
        .equ GXD_FAUN,      9                   // the kernel's FAU entries
        .equ GXD_WAIT_NS,   2000000000
        .equ GXD_META_MAX,  4096                // gx_meta's size (gpux.s)
        // gx_dm: the GPU buffer, in this order
        .equ GXDM_SPD,      0                   // the kernel's SPD (32 bytes)
        .equ GXDM_TSD,      64                  // the TSD (32 bytes)
        .equ GXDM_FAU,      128                 // the FAU table (9 entries)
        .equ GXDM_TS,       256                 // u64 timestamp, cycles: at the start,
                                                // before and after the dispatch, at the
                                                // end (16 bytes each)
        .equ GXDM_GATES,    4096                // [NPU_BATCH][32] x 16: decay, beta, kq, 0
        .equ GXDM_ROWS,     (GXDM_GATES + NPU_BATCH * GXD_NVH * 16)
        .equ GXDM_O,        (GXDM_ROWS + NPU_BATCH * GXD_ROW)
        .equ GXDM_ST,       (GXDM_O + NPU_BATCH * GXD_QROW) // X0, X1, Z: G heads each
        .if (GXDM_ROWS & 4095) || (GXDM_O & 4095) || (GXDM_ST & 4095)
        .error "gx_dm's parts must start on pages"
        .endif
        // gx_dly (the layer's), gx_dsum (the prompt's): counts
        .equ GXDC_PASS,     0                   // passes
        .equ GXDC_TOK,      8                   // their tokens
        .equ GXDC_BUSY,     16                  // ticks the GPU ran dnh (its timestamps)
        .equ GXDC_CYC,      24                  // its cycles meanwhile
        .equ GXDC_THR,      32                  // ticks of the GPU thread's jobs
        .equ GXDC_WAIT,     40                  // ns the main thread waited for them
        .equ GXDC_PREP,     48                  // ns of the prep (the pool)
        .equ GXDC_NORM,     56                  // ns of the GPU's heads' norm (the pool)
        .equ GXDC_COPY,     64                  // ns of the state's copies (in, back)
        .equ GXDC_CPU,      72                  // ns of the pool's heads
        .equ GXDC_N,        10
        // gx_dchk: the layer's --gpu-check
        .equ GXDK_N,        0                   // values compared
        .equ GXDK_D,        8                   // of them different
        .equ GXDK_PASS,     16                  // the first difference: its pass,
        .equ GXDK_KIND,     24                  // 0 o, 1 the state,
        .equ GXDK_A,        32                  // token | head, head | word,
        .equ GXDK_B,        40
        .equ GXDK_C,        48                  // value (o)
        .equ GXDK_GPU,      56                  // the two words
        .equ GXDK_CPU,      64
        .equ GXDK_SZ,       72

        .text
        .global gx_dinit, gx_dbegin, gx_dheads, gx_dlend, gx_dend, gx_dq_drain
        .global gx_dact
        .global gx_dsave, gx_dsync
        .global gx_dnh, gx_dnh_set

// void gx_dinit(void): gpux_init, after gx_rinit: when the model's DeltaNet
// has dnh.bin's shapes (v6, v7: 16 key heads and 32 value heads, so rows of
// 48 KiB) and --gpu-dnh asks for 1..32 heads, the kernel from gx_kdir
// (gx_dload) and the GPU buffer (gx_dm: its SPD and TSD written and cleaned),
// the memory --gpu-check compares in (gx_dchk_buf), gx_dk = 1 and a message.
// Else nothing: the pool runs every head, as before (a missing kernel or one
// not for this model is said, as for the others).
gx_dinit:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, g_ctx
        ldr     x9, [x19, #CTX_IS_HYB]
        cbz     x9, .Ldi_ret
        ldr     x9, [x19, #CTX_NKH]
        cmp     x9, #GXD_NKH
        b.ne    .Ldi_ret
        ldr     x9, [x19, #CTX_NVH]
        cmp     x9, #GXD_NVH
        b.ne    .Ldi_ret
        ADR_L   x9, gx_dnh
        ldr     x20, [x9]                       // G
        cbz     x20, .Ldi_ret
        cmp     x20, #GXD_NVH
        b.hi    .Ldi_ret
        ldr     x21, [x19, #CTX_N_LAYERS]       // a DeltaNet layer at all?
        ldr     x22, [x19, #CTX_LAYERS_PTR]
        mov     x9, #0
1:      cmp     x9, x21
        b.hs    .Ldi_ret
        add     x10, x22, x9, lsl #7
        ldr     x10, [x10, #D_KIND]
        cbz     x10, 2f
        add     x9, x9, #1
        b       1b
2:      bl      gx_dload                        // the kernel
        cbz     x0, .Ldi_nok
        mov     x21, x0                         // its code's GPU address
        mov     x22, x1                         // SPD word 0 | preload << 32
        mov     x9, #3                          // the buffer: 3 x G heads of state
        mul     x9, x9, x20
        lsl     x9, x9, #16
        ldr     x10, =GXDM_ST
        add     x23, x9, x10
        ADR_L   x9, gpu_alloc_limit             // so much more GPU memory
        ldr     x10, [x9]
        add     x10, x10, x23
        str     x10, [x9]
        mov     x0, x23                         // CPU-cached: the CPU writes and
        ldr     x1, =GMEM_DATA_CACHED           // cleans what the GPU reads, and
        bl      gpu_alloc                       // reads after DC CIVAC what it writes
        cbz     x0, .Ldi_mem
        ADR_L   x9, gx_dm
        str     x0, [x9]
        mov     x24, x0
        stp     x22, x21, [x24, #GXDM_SPD]      // the SPD: word 0, preload; the code
        stp     xzr, xzr, [x24, #(GXDM_SPD + 16)]
        mov     x10, #0x1F                      // the TSD: no TLS, no workgroup
        lsl     x10, x10, #32                   // memory (as gpux.s's)
        mov     x11, #0x10000000
        lsl     x11, x11, #32
        stp     x10, x11, [x24, #GXDM_TSD]
        stp     xzr, xzr, [x24, #(GXDM_TSD + 16)]
        mov     x0, x24
        mov     x1, #4096
        bl      gpu_cache_clean
        mov     x0, #NPU_BATCH                  // --gpu-check's (any request of
        mul     x0, x0, x20                     // --serve may ask)
        lsl     x0, x0, #9
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    .Ldi_mem
        ADR_L   x9, gx_dchk_buf
        str     x0, [x9]
        ADR_L   x9, gx_dG
        str     x20, [x9]
        mov     x9, #1
        ADR_L   x10, gx_dk
        str     x9, [x10]
        mov     x0, #2                          // "DeltaNet's heads j0-31 of each pass
        ADR_L   x1, gxdm_k1                     // on the GPU (dnh), its buffers N MiB"
        bl      write_cstr
        mov     x0, #2
        mov     x1, #GXD_NVH
        sub     x1, x1, x20
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_k2
        bl      write_cstr
        ucvtf   d0, x23
        ADR_L   x9, gxd_mib
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, gxdm_k3
        bl      write_cstr
        b       .Ldi_ret
.Ldi_nok:
        mov     x0, #2
        ADR_L   x1, gxdm_knone
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, gx_pathbuf
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, gxdm_nl
        bl      write_cstr
        b       .Ldi_ret
.Ldi_mem:
        mov     x0, #2
        ADR_L   x1, gxdm_mem
        bl      write_cstr
.Ldi_ret:
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 gx_dload(void) -> x0 the GPU address of dnh's code (0: missing or not
// for this model; gx_pathbuf the file at fault), x1 its SPD's first word |
// preload mask << 32. Its meta (gx_kdir/dnh.meta) must say spd_word0,
// preload_mask and the shapes the engine feeds: meta nkh 16, nvh 32, row 49152,
// qrow 16384; the code (dnh.bin, a multiple of 8 bytes, at most 64 KiB) goes
// into executable memory, ALIGN(size + 16, 128) with zeros after it (the
// shader core prefetches), gpu_alloc_limit raised by it.
gx_dload:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x0, gxds_name
        ADR_L   x1, gxds_meta
        bl      gx_path
        ADR_L   x0, gx_pathbuf
        bl      sys_open_ro
        tbnz    x0, #63, 8f
        mov     x20, x0
        ADR_L   x1, gx_meta
        mov     x2, #(GXD_META_MAX - 1)
        bl      sys_read_all
        mov     x21, x0
        mov     x0, x20
        bl      sys_close
        cbz     x21, 8f
        tbnz    x21, #63, 8f
        ADR_L   x9, gx_meta
        strb    wzr, [x9, x21]
        ADR_L   x19, gxd_shapes                 // the shapes: key, value
1:      ldr     x0, [x19]
        cbz     x0, 2f
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        ldr     x9, [x19, #8]
        cmp     x0, x9
        b.ne    8f
        add     x19, x19, #16
        b       1b
2:      ADR_L   x0, gxds_spd0                   // SPD word 0, preload mask
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        mov     x22, x0
        ADR_L   x0, gxds_preload
        bl      gx_meta_find
        cbz     x0, 8f
        bl      gx_num
        cbz     x1, 8f
        orr     x22, x22, x0, lsl #32
        ADR_L   x0, gxds_name                   // the code
        ADR_L   x1, gxds_bin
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
        mov     x9, #65536
        cmp     x21, x9
        b.hi    7f
        add     x19, x21, #(16 + 127)           // ALIGN(size + 16, 128), zeros after
        and     x19, x19, #~127
        add     x9, x19, #4095                  // its pages more GPU memory
        and     x9, x9, #~4095
        ADR_L   x10, gpu_alloc_limit
        ldr     x11, [x10]
        add     x11, x11, x9
        str     x11, [x10]
        mov     x0, x19
        ldr     x1, =GMEM_EXEC
        bl      gpu_alloc
        cbz     x0, 7f
        mov     x23, x0                         // CPU address
        mov     x24, x1                         // GPU address
        mov     x2, x19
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
        mov     x0, x24
        mov     x1, x22
        b       9f
7:      mov     x0, x20
        bl      sys_close
8:      mov     x0, #0
        mov     x1, #0
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void gx_dbegin(uint64 start x0, uint64 n x1): q35_prefill, before its
// layers: whether the GPU takes the heads j0..31 of this prompt's passes
// (gx_dact): with the kernel (gx_dk) and the GPU on, from GXD_MIN tokens, and
// not for --mtp-spec's or --lookup's passes (dn_delta, qp_g1: their
// heads keep their own slots). The prompt's counts from zero. Leaf.
gx_dbegin:
        ADR_L   x9, gx_dact
        str     xzr, [x9]
        ADR_L   x9, gx_dk
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_on
        ldr     x9, [x9]
        cbz     x9, 9f
        sub     x10, x1, x0
        cmp     x10, #GXD_MIN
        b.lo    9f
        ADR_L   x9, dn_delta
        ldr     x9, [x9]
        cbnz    x9, 9f
        ADR_L   x9, qp_g1
        ldr     x9, [x9]
        cbnz    x9, 9f
        ADR_L   x9, gx_dstart
        str     x0, [x9]
        ADR_L   x9, gx_dl
        mov     x10, #-1
        str     x10, [x9]
        ADR_L   x9, gx_dsum
        mov     x10, #0
1:      str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #GXDC_N
        b.lo    1b
        ADR_L   x9, gx_dnl
        str     xzr, [x9]
        mov     x9, #1
        ADR_L   x10, gx_dact
        str     x9, [x10]
        ADR_L   x10, gx_dused
        str     x9, [x10]
9:      ret

// void gx_dheads(uint64 l x0, uint64 B x1): q35_prefill, in a pass of B tokens
// of DeltaNet layer l, after the convolution and the L2 norms (buf_dnb's rows)
// and the gates (qp_gates): the value heads. Without the GPU in this prompt
// (gx_dact; the GPU off) the pool runs all of them (dnb_head_item), as
// before. Otherwise:
// - the layer's first pass: its state from Z (position 0), or the slots
//   copied into X0 (gx_din_item); later passes from the buffer the pass
//   before wrote; each pass writes the other one of X0 and X1;
// - the prep, a job of the pool (gx_dprep_item; MPROF 17 after it);
// - the job to the GPU thread (gx_dpost_job: dnh over heads j0..31);
// - the pool's heads 0..j0-1 meanwhile (all 32 with --gpu-check);
// - the wait (gx_dwait_job); a failed job: the GPU's heads of this pass on the
//   pool from their state before it (gx_drecover) and the GPU off for the run
//   (gx_stop); a first token whose o is all +0 (gx_dzero: the GPU saw no
//   input): the same, with a message, for DeltaNet's heads alone;
// - the GPU's heads' o through the gated norm into buf_batt (gx_dgn_item), or
//   with --gpu-check into gx_dchk_buf, compared with the pool's (gx_dcompare).
gx_dheads:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0                         // l
        mov     x20, x1                         // B
        ADR_L   x21, g_ctx
        ADR_L   x9, gx_dact
        ldr     x9, [x9]
        cbz     x9, .Ldh_cpu
        ADR_L   x9, gx_on                       // off since the last layer (a failure
        ldr     x9, [x9]                        // of the experts or the router): the
        cbz     x9, .Ldh_off                    // pool from here
        ADR_L   x9, gx_dG
        ldr     x22, [x9]                       // G
        ldr     x23, [x21, #CTX_NVH]
        sub     x23, x23, x22                   // j0
        ADR_L   x9, gx_dB
        stp     x20, x23, [x9]                  // gx_dB, gx_dj0: the items'
        ADR_L   x9, g_dn_off                    // the layer's slots
        ldr     x10, [x9, x19, lsl #3]
        ldr     x9, [x21, #CTX_BUF_DN]
        add     x10, x10, x9
        ADR_L   x9, gx_dsl
        str     x10, [x9]
        ldr     x9, [x21, #CTX_LAYERS_PTR]      // its gated norm's weight
        add     x9, x9, x19, lsl #7
        ldr     x10, [x9, #D_QN]
        ldr     x9, [x21, #CTX_MMAP_BASE]
        add     x10, x10, x9
        ADR_L   x9, gx_dw
        str     x10, [x9]
        ADR_L   x9, gx_dl                       // the layer's first pass?
        ldr     x10, [x9]
        cmp     x10, x19
        b.eq    1f
        str     x19, [x9]
        ADR_L   x9, gx_dp
        str     xzr, [x9]
        ADR_L   x9, gx_dly
        mov     x10, #0
11:     str     xzr, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #GXDC_N
        b.lo    11b
        ADR_L   x9, gx_dchk
        mov     x10, #0
12:     str     xzr, [x9, x10]
        add     x10, x10, #8
        cmp     x10, #GXDK_SZ
        b.lo    12b
        mov     x24, #2                         // in: Z (position 0: zero slots)
        ADR_L   x9, gx_dstart
        ldr     x9, [x9]
        cbz     x9, 2f
        bl      sys_clock_ns                    // else the slots into X0
        mov     x26, x0
        ADR_L   x0, gx_din_item
        mov     x1, x22
        bl      tp_for
        bl      sys_clock_ns
        sub     x0, x0, x26
        ADR_L   x9, gx_dly
        ldr     x10, [x9, #GXDC_COPY]
        add     x10, x10, x0
        str     x10, [x9, #GXDC_COPY]
        mov     x24, #0                         // in: X0
        b       2f
1:      ADR_L   x9, gx_dlast                    // in: what the pass before wrote
        ldr     x24, [x9]
2:      cmp     x24, #1                         // out: the other of X0, X1
        cset    x25, ne
        bl      sys_clock_ns                    // the prep (the pool)
        mov     x26, x0
        ADR_L   x0, gx_dprep_item
        mov     x1, x20
        bl      tp_for
        MPROF   17
        bl      sys_clock_ns
        sub     x0, x0, x26
        ADR_L   x9, gx_dly
        ldr     x10, [x9, #GXDC_PREP]
        add     x10, x10, x0
        str     x10, [x9, #GXDC_PREP]
        ADR_L   x9, gx_djob                     // the job
        stp     x19, x20, [x9]                  // l, B
        stp     x24, x25, [x9, #16]             // in, out
        stp     x22, x23, [x9, #32]             // G, j0
        bl      gx_dpost_job
        bl      sys_clock_ns                    // the pool's heads meanwhile
        mov     x26, x0
        ADR_L   x0, dnb_head_item
        mov     x1, x23                         // 0 .. j0 - 1
        ADR_L   x9, gx_check
        ldr     x9, [x9]
        cbz     x9, 3f
        ldr     x1, [x21, #CTX_NVH]             // --gpu-check: all of them
3:      bl      tp_for
        bl      sys_clock_ns
        sub     x0, x0, x26
        ADR_L   x9, gx_dly
        ldr     x10, [x9, #GXDC_CPU]
        add     x10, x10, x0
        str     x10, [x9, #GXDC_CPU]
        bl      sys_clock_ns                    // the wait
        mov     x26, x0
        bl      gx_dwait_job
        mov     x27, x0
        bl      sys_clock_ns
        sub     x0, x0, x26
        ADR_L   x9, gx_dly
        ldr     x10, [x9, #GXDC_WAIT]
        add     x10, x10, x0
        str     x10, [x9, #GXDC_WAIT]
        ldr     x10, [x9, #GXDC_PASS]
        add     x10, x10, #1
        str     x10, [x9, #GXDC_PASS]
        ldr     x10, [x9, #GXDC_TOK]
        add     x10, x10, x20
        str     x10, [x9, #GXDC_TOK]
        tbnz    x27, #63, .Ldh_fail
        bl      gx_dzero                        // the self-check
        cbnz    x0, .Ldh_zero
        bl      sys_clock_ns                    // the GPU's heads' gated norm
        mov     x26, x0
        ADR_L   x9, gx_check
        ldr     x27, [x9]
        ADR_L   x9, gx_dnorm_dst                // 0: into buf_batt, 1: --gpu-check's
        str     x27, [x9]
        ADR_L   x0, gx_dgn_item
        mov     x1, x20
        bl      tp_for
        bl      sys_clock_ns
        sub     x0, x0, x26
        ADR_L   x9, gx_dly
        ldr     x10, [x9, #GXDC_NORM]
        add     x10, x10, x0
        str     x10, [x9, #GXDC_NORM]
        cbz     x27, 4f
        mov     x0, x25                         // --gpu-check: against the pool's
        bl      gx_dcompare
4:      ADR_L   x9, gx_dlast
        str     x25, [x9]
        ADR_L   x9, gx_dp
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        b       .Ldh_ret
.Ldh_fail:
        mov     x0, #2
        ADR_L   x1, gxdm_fail
        bl      write_cstr
        mov     x0, x24
        bl      gx_drecover
        bl      gx_dfold
        ADR_L   x9, gx_dk                       // DeltaNet's heads on the pool, and
        str     xzr, [x9]                       // the GPU off, for the rest of the
        ADR_L   x9, gx_dact                     // run
        str     xzr, [x9]
        bl      gx_stop
        b       .Ldh_ret
.Ldh_zero:
        mov     x0, #2                          // "ERROR: DeltaNet's o of layer L came
        ADR_L   x1, gxdm_z1                     // back all zero (pass P): ..."
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_z2
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_dp
        ldr     x1, [x9]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_z3
        bl      write_cstr
        mov     x0, x24
        bl      gx_drecover
        bl      gx_dfold
        ADR_L   x9, gx_dk                       // DeltaNet's heads on the pool for the
        str     xzr, [x9]                       // rest of the run
        ADR_L   x9, gx_dact
        str     xzr, [x9]
        b       .Ldh_ret
.Ldh_off:
        ADR_L   x9, gx_dact
        str     xzr, [x9]
.Ldh_cpu:
        ADR_L   x0, dnb_head_item
        ldr     x1, [x21, #CTX_NVH]
        bl      tp_for
.Ldh_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void gx_drecover(uint64 in x0): after a failed job or the self-check, the
// GPU's heads of the pass on the pool from their state before it: that state
// (buffer in: X0, X1; Z needs nothing, the slots are zero) back into the
// slots (gx_dback_item), then those heads' pass (gx_dcpu_item). With
// --gpu-check the pool ran them all already.
gx_drecover:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADR_L   x9, gx_check
        ldr     x9, [x9]
        cbnz    x9, 9f
        cmp     x19, #2
        b.eq    1f
        mov     x0, x19
        bl      gx_dbuf
        ADR_L   x9, gx_dsrc
        str     x0, [x9]
        ADR_L   x0, gx_dback_item
        ADR_L   x9, gx_dG
        ldr     x1, [x9]
        bl      tp_for
1:      ADR_L   x0, gx_dcpu_item
        ADR_L   x9, gx_dG
        ldr     x1, [x9]
        bl      tp_for
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_dsave(void): gx_stop, before the GPU's memory goes (gpu_close):
// DeltaNet's heads on the pool from here, and when a layer's passes are under
// way with its GPU heads' state in gx_dm (the GPU turned off between two of
// them by another job's failure), that state back into the layer's slots
// first, so that its next passes run on from it. No job of ours is under way:
// the main thread waits for each in gx_dheads, and a failed one turned
// gx_dact off before its gx_stop.
gx_dsave:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, gx_dact
        ldr     x10, [x9]
        cbz     x10, 9f
        str     xzr, [x9]
        ADR_L   x9, gx_dl
        ldr     x10, [x9]
        tbnz    x10, #63, 9f                    // no layer under way (-1, -2)
        mov     x11, #-2
        str     x11, [x9]
        ADR_L   x9, gx_dp
        ldr     x10, [x9]
        cbz     x10, 8f                         // none of its passes done: the
        ADR_L   x9, gx_check                    // slots hold the state; with
        ldr     x9, [x9]                        // --gpu-check the pool's are the
        cbnz    x9, 8f                          // run's
        ADR_L   x9, gx_dlast
        ldr     x0, [x9]
        bl      gx_dbuf
        ADR_L   x9, gx_dsrc
        str     x0, [x9]
        ADR_L   x0, gx_dback_item
        ADR_L   x9, gx_dG
        ldr     x1, [x9]
        bl      tp_for
8:      bl      gx_dfold
9:      ldp     x29, x30, [sp], #16
        ret

// void *gx_dbuf(uint64 k x0) -> state buffer k (0 X0, 1 X1, 2 Z) of gx_dm,
// head j0's state at its start. Leaf.
gx_dbuf:
        ADR_L   x9, gx_dG
        ldr     x10, [x9]
        lsl     x10, x10, #16                   // G heads
        ADR_L   x9, gx_dm
        ldr     x9, [x9]
        ldr     x11, =GXDM_ST
        add     x9, x9, x11
        madd    x0, x0, x10, x9
        ret

// uint64 gx_dzero(void) -> 1 if the GPU's o of the pass's first token is all
// +0 for the GPU's heads (out of the CPUs' caches first): no DeltaNet head of
// real weights and input gives that, so the GPU did not see the rows, the
// gates or its code (the router's self-check, GPU window 76)
gx_dzero:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, gx_dm
        ldr     x19, [x9]
        ldr     x10, =GXDM_O
        add     x19, x19, x10
        ADR_L   x9, gx_dj0
        ldr     x10, [x9]
        add     x19, x19, x10, lsl #9           // token 0, head j0
        ADR_L   x9, gx_dG
        ldr     x20, [x9]
        lsl     x20, x20, #9                    // G heads' bytes
        mov     x0, x19
        mov     x1, x20
        bl      gpu_cache_inval
        movi    v0.16b, #0
1:      ldp     q1, q2, [x19], #32
        orr     v0.16b, v0.16b, v1.16b
        orr     v0.16b, v0.16b, v2.16b
        subs    x20, x20, #32
        b.ne    1b
        fmov    x9, d0
        mov     x10, v0.d[1]
        orr     x9, x9, x10
        cmp     x9, #0
        cset    x0, eq
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_dsync(uint64 l x0): after a pass of layer l: when the GPU ran its
// heads, their state back into the layer's slots (gx_dback_item, from what
// the last pass wrote; not with --gpu-check, where the pool's are the run's).
// The GPU's next pass goes on from its own.
gx_dsync:
        stp     x29, x30, [sp, #-32]!
        str     x20, [sp, #16]
        ADR_L   x9, gx_dact
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_dl
        ldr     x9, [x9]
        cmp     x9, x0
        b.ne    9f
        ADR_L   x9, gx_check
        ldr     x9, [x9]
        cbnz    x9, 9f
        bl      sys_clock_ns
        mov     x20, x0
        ADR_L   x9, gx_dlast
        ldr     x0, [x9]
        bl      gx_dbuf
        ADR_L   x9, gx_dsrc
        str     x0, [x9]
        ADR_L   x0, gx_dback_item
        ADR_L   x9, gx_dG
        ldr     x1, [x9]
        bl      tp_for
        bl      sys_clock_ns
        sub     x0, x0, x20
        ADR_L   x9, gx_dly
        ldr     x10, [x9, #GXDC_COPY]
        add     x10, x10, x0
        str     x10, [x9, #GXDC_COPY]
9:      ldr     x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_dlend(uint64 l x0): q35_prefill, after layer l's passes (before its
// experts): when the GPU ran its heads, their state back (gx_dsync), the
// layer's counts into the prompt's, its line with --gpu-layers, its
// --gpu-check line
gx_dlend:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADR_L   x9, gx_dact
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, gx_dl
        ldr     x10, [x9]
        cmp     x10, x19
        b.ne    9f
        bl      gx_dsync                        // (x0 = l)
        mov     x10, #-2                        // done
        ADR_L   x9, gx_dl
        str     x10, [x9]
        bl      gx_dfold                        // into the prompt's counts
        ADR_L   x9, gx_verbose
        ldr     x9, [x9]
        cbz     x9, 3f
        mov     x0, #2                          // "gpu dnh l=L: "
        ADR_L   x1, gxdm_l1
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_l2
        bl      write_cstr
        ADR_L   x0, gx_dly
        bl      gx_dcounts
3:      ADR_L   x9, gx_check
        ldr     x9, [x9]
        cbz     x9, 9f
        mov     x0, x19
        bl      gx_dchk_line
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_dfold(void): the layer's counts into the prompt's, a layer more.
// Leaf.
gx_dfold:
        ADR_L   x9, gx_dly
        ADR_L   x10, gx_dsum
        mov     x11, #0
1:      ldr     x12, [x9, x11, lsl #3]
        ldr     x13, [x10, x11, lsl #3]
        add     x13, x13, x12
        str     x13, [x10, x11, lsl #3]
        add     x11, x11, #1
        cmp     x11, #GXDC_N
        b.lo    1b
        ADR_L   x9, gx_dnl
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        ret

// void gx_dend(void): q35_prefill, at its end: the prompt's line when the GPU
// ran DeltaNet's heads in it ("DeltaNet's heads j0-31 on the GPU in L layers:
// ..."), then no more of them. Leaf but for the printing.
gx_dend:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, gx_dact
        str     xzr, [x9]
        ADR_L   x9, gx_dused
        ldr     x10, [x9]
        cbz     x10, 9f
        str     xzr, [x9]
        mov     x0, #2
        ADR_L   x1, gxdm_p1
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_dG
        ldr     x9, [x9]
        mov     x1, #GXD_NVH
        sub     x1, x1, x9
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_p2
        bl      write_cstr
        mov     x0, #2
        ADR_L   x9, gx_dnl
        ldr     x1, [x9]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_p3
        bl      write_cstr
        ADR_L   x0, gx_dsum
        bl      gx_dcounts
9:      ldp     x29, x30, [sp], #16
        ret

// void gx_dcounts(const uint64 *c x0): "P passes, T tokens: the GPU busy X ms
// at Y MHz, its thread Z ms; waited W ms; the pool's heads V ms, prep U ms,
// norm S ms, state copies R ms" and a newline, from counts GXDC_*
gx_dcounts:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x0, #2
        ldr     x1, [x19, #GXDC_PASS]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_c1
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19, #GXDC_TOK]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_c2
        bl      write_cstr
        ldr     x0, [x19, #GXDC_BUSY]           // busy, ticks to ns
        bl      gx_ticks_ns
        mov     x20, x0
        bl      gx_dms
        mov     x0, #2
        ADR_L   x1, gxdm_c3
        bl      write_cstr
        mov     x0, #2                          // cycles per microsecond of it
        ldr     x1, [x19, #GXDC_CYC]
        mov     x9, #1000
        mul     x1, x1, x9
        cmp     x20, #0
        csinc   x9, x20, xzr, ne
        udiv    x1, x1, x9
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_c4
        bl      write_cstr
        ldr     x0, [x19, #GXDC_THR]
        bl      gx_ticks_ns
        bl      gx_dms
        mov     x0, #2
        ADR_L   x1, gxdm_c5
        bl      write_cstr
        ldr     x0, [x19, #GXDC_WAIT]
        bl      gx_dms
        mov     x0, #2
        ADR_L   x1, gxdm_c6
        bl      write_cstr
        ldr     x0, [x19, #GXDC_CPU]
        bl      gx_dms
        mov     x0, #2
        ADR_L   x1, gxdm_c7
        bl      write_cstr
        ldr     x0, [x19, #GXDC_PREP]
        bl      gx_dms
        mov     x0, #2
        ADR_L   x1, gxdm_c8
        bl      write_cstr
        ldr     x0, [x19, #GXDC_NORM]
        bl      gx_dms
        mov     x0, #2
        ADR_L   x1, gxdm_c9
        bl      write_cstr
        ldr     x0, [x19, #GXDC_COPY]
        bl      gx_dms
        mov     x0, #2
        ADR_L   x1, gxdm_c10
        bl      write_cstr
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_dms(uint64 ns x0): ns / 1e6, two decimals, on stderr
gx_dms:
        ucvtf   d0, x0
        ADR_L   x9, gxd_1e6
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        b       write_f64_2dp

// void gx_dchk_line(uint64 l x0): --gpu-check, at the end of layer l's
// passes: "[asm-llm] gpu check dnh l=L: N values equal", or "D of N values
// differ; the first: pass P, o of token t, head j, value c: GPU 0x.., CPU
// 0x.." (or "the state of head j, word w"), from gx_dchk
gx_dchk_line:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADR_L   x20, gx_dchk
        mov     x0, #2
        ADR_L   x1, gxdm_k_l
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_k_c
        bl      write_cstr
        ldr     x9, [x20, #GXDK_D]
        cbnz    x9, 1f
        mov     x0, #2
        ldr     x1, [x20, #GXDK_N]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_k_eq
        bl      write_cstr
        b       9f
1:      mov     x0, #2
        mov     x1, x9
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_k_of
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #GXDK_N]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_k_ne
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #GXDK_PASS]
        bl      write_u64
        ldr     x9, [x20, #GXDK_KIND]
        cbnz    x9, 2f
        mov     x0, #2                          // o of token t, head j, value c
        ADR_L   x1, gxdm_k_o1
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #GXDK_A]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_k_o2
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #GXDK_B]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_k_o3
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #GXDK_C]
        bl      write_u64
        b       3f
2:      mov     x0, #2                          // the state of head j, word w
        ADR_L   x1, gxdm_k_s1
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #GXDK_A]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, gxdm_k_s2
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #GXDK_B]
        bl      write_u64
3:      mov     x0, #2
        ADR_L   x1, gxdm_k_gpu
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #GXDK_GPU]
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, gxdm_k_cpu
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, #GXDK_CPU]
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, gxdm_nl
        bl      write_cstr
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_dcompare(uint64 out x0): --gpu-check, after a pass: the GPU's o of
// heads j0..31, gated by the pool into gx_dchk_buf, against the pool's in
// buf_batt, and the GPU's state after the pass (buffer out, out of the
// caches first) against the slots, word for word; the counts and the first
// difference into gx_dchk
gx_dcompare:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        ADR_L   x20, gx_dchk
        ADR_L   x9, gx_dG
        ldr     x21, [x9]                       // G
        ADR_L   x9, gx_dj0
        ldr     x22, [x9]                       // j0
        ADR_L   x9, gx_dB
        ldr     x23, [x9]                       // B
        ADR_L   x9, g_ctx
        ldr     x24, [x9, #CTX_BUF_BATT]
        ldr     x25, [x9, #CTX_Q_DIM]
        lsl     x25, x25, #2                    // a row of buf_batt
        ADR_L   x9, gx_dchk_buf
        ldr     x26, [x9]
        mov     x27, #0                         // t
1:      cmp     x27, x23
        b.hs    5f
        mov     x28, x22                        // j
2:      cmp     x28, #GXD_NVH
        b.hs    4f
        mul     x9, x27, x21                    // the GPU's (gated): (t G + j - j0) 128
        add     x9, x9, x28
        sub     x9, x9, x22
        add     x9, x26, x9, lsl #9
        madd    x10, x27, x25, x24              // the pool's: row t, head j
        add     x10, x10, x28, lsl #9
        mov     x11, #0                         // c
3:      ldr     w12, [x9, x11, lsl #2]
        ldr     w13, [x10, x11, lsl #2]
        cmp     w12, w13
        b.eq    31f
        ldr     x14, [x20, #GXDK_D]
        add     x14, x14, #1
        str     x14, [x20, #GXDK_D]
        cmp     x14, #1
        b.ne    31f
        ADR_L   x15, gx_dp
        ldr     x15, [x15]
        stp     x15, xzr, [x20, #GXDK_PASS]     // kind 0: o
        stp     x27, x28, [x20, #GXDK_A]
        str     x11, [x20, #GXDK_C]
        stp     x12, x13, [x20, #GXDK_GPU]
31:     add     x11, x11, #1
        cmp     x11, #128
        b.lo    3b
        add     x28, x28, #1
        b       2b
4:      add     x27, x27, #1
        b       1b
5:      lsl     x9, x23, #7                     // N += B G 128
        mul     x9, x9, x21
        ldr     x10, [x20, #GXDK_N]
        add     x10, x10, x9
        str     x10, [x20, #GXDK_N]
        mov     x0, x19                         // the state: the GPU's out of the
        bl      gx_dbuf                         // caches
        mov     x26, x0
        lsl     x1, x21, #16
        bl      gpu_cache_inval
        ADR_L   x9, gx_dsl
        ldr     x24, [x9]
        add     x24, x24, x22, lsl #16          // the slots of head j0
        lsl     x23, x21, #14                   // G 16384 words
        mov     x27, #0                         // word
6:      cmp     x27, x23
        b.hs    8f
        ldr     w12, [x26, x27, lsl #2]
        ldr     w13, [x24, x27, lsl #2]
        cmp     w12, w13
        b.eq    7f
        ldr     x14, [x20, #GXDK_D]
        add     x14, x14, #1
        str     x14, [x20, #GXDK_D]
        cmp     x14, #1
        b.ne    7f
        ADR_L   x15, gx_dp
        ldr     x15, [x15]
        mov     x16, #1                         // kind 1: the state
        stp     x15, x16, [x20, #GXDK_PASS]
        lsr     x9, x27, #14                    // head j0 + w / 16384, word % 16384
        add     x9, x9, x22
        and     x10, x27, #16383
        stp     x9, x10, [x20, #GXDK_A]
        stp     x12, x13, [x20, #GXDK_GPU]
7:      add     x27, x27, #1
        b       6b
8:      ldr     x10, [x20, #GXDK_N]
        add     x10, x10, x23
        str     x10, [x20, #GXDK_N]
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// --- the pool's items ----------------------------------------------------------

// void gx_dprep_item(uint64 t x0): token t of the pass for the GPU: its q and
// k (the 16 key heads, after the norms) and the GPU's heads' v from its row of
// buf_dnb into its row of gx_dm (the same offsets), kq of each key head in
// dn_head_core's order (dn_kq), and the gate records of heads j0..31 (decay,
// beta from qp_gates, kq of key head j mod 16, 0); then out of the caches
gx_dprep_item:
        stp     x29, x30, [sp, #-112]!          // 64 bytes of kq at sp + 48
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0                         // t
        ADR_L   x9, g_ctx
        ldr     x20, [x9, #CTX_BUF_DNB]
        mov     x10, #GXD_ROW
        madd    x20, x19, x10, x20              // the row of buf_dnb
        ADR_L   x9, gx_dm
        ldr     x21, [x9]
        ldr     x11, =GXDM_ROWS
        add     x21, x21, x11
        madd    x21, x19, x10, x21              // the GPU's
        ADR_L   x9, gx_dj0
        ldr     x22, [x9]                       // j0
        mov     x0, x20                         // q, k
        mov     x1, x21
        mov     x2, #(2 * GXD_NKH * 512)
        bl      gx_dcopy
        add     x0, x20, #(2 * GXD_NKH * 512)   // v of heads j0..31
        add     x0, x0, x22, lsl #9
        add     x1, x21, #(2 * GXD_NKH * 512)
        add     x1, x1, x22, lsl #9
        mov     x2, #GXD_NVH
        sub     x2, x2, x22
        lsl     x2, x2, #9
        bl      gx_dcopy
        mov     x0, x21
        mov     x1, #(2 * GXD_NKH * 512)
        bl      gpu_cache_clean
        add     x0, x21, #(2 * GXD_NKH * 512)
        add     x0, x0, x22, lsl #9
        mov     x1, #GXD_NVH
        sub     x1, x1, x22
        lsl     x1, x1, #9
        bl      gpu_cache_clean
        mov     x21, #0                         // kq of key head h
1:      add     x2, x20, x21, lsl #9            // q
        add     x3, x2, #(GXD_NKH * 512)        // k
        bl      dn_kq
        add     x9, sp, #48
        str     s0, [x9, x21, lsl #2]
        add     x21, x21, #1
        cmp     x21, #GXD_NKH
        b.lo    1b
        ADR_L   x9, qp_gates                    // beta [64], decay [64] a token
        add     x9, x9, x19, lsl #9
        ADR_L   x10, gx_dm
        ldr     x10, [x10]
        add     x10, x10, #GXDM_GATES
        add     x10, x10, x19, lsl #9           // the token's 32 records
        mov     x11, x22                        // j
2:      cmp     x11, #GXD_NVH
        b.hs    3f
        add     x12, x9, x11, lsl #2
        ldr     s0, [x12, #256]                 // decay
        ldr     s1, [x12]                       // beta
        and     x13, x11, #(GXD_NKH - 1)
        add     x14, sp, #48
        ldr     s2, [x14, x13, lsl #2]          // kq of its key head
        add     x15, x10, x11, lsl #4
        stp     s0, s1, [x15]
        str     s2, [x15, #8]
        str     wzr, [x15, #12]
        add     x11, x11, #1
        b       2b
3:      add     x0, x10, x22, lsl #4
        mov     x1, #GXD_NVH
        sub     x1, x1, x22
        lsl     x1, x1, #4
        bl      gpu_cache_clean
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// void gx_dgn_item(uint64 t x0): token t after the job: the GPU's o of heads
// j0..31 out of the caches, each into its place (buf_batt's row t at 512 j, or
// with gx_dnorm_dst gx_dchk_buf's at 512 (t G + j - j0)), then dn_gnorm there
// with z of head j (its row of buf_dnb) and the layer's weight: the gated norm
// as dn_head_core ends
gx_dgn_item:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0                         // t
        ADR_L   x9, gx_dj0
        ldr     x20, [x9]                       // j
        ADR_L   x9, g_ctx
        ldr     x21, [x9, #CTX_BUF_DNB]
        mov     x10, #GXD_ROW
        madd    x21, x19, x10, x21
        add     x21, x21, #((2 * GXD_NKH + GXD_NVH) * 512) // z of head 0
        ADR_L   x9, gx_dm
        ldr     x22, [x9]
        ldr     x10, =GXDM_O
        add     x22, x22, x10
        add     x22, x22, x19, lsl #14          // the token's o
        ADR_L   x9, gx_dnorm_dst
        ldr     x9, [x9]
        cbnz    x9, 1f
        ADR_L   x9, g_ctx
        ldr     x23, [x9, #CTX_BUF_BATT]
        ldr     x10, [x9, #CTX_Q_DIM]
        mul     x10, x10, x19
        add     x23, x23, x10, lsl #2           // buf_batt's row: head j at 512 j
        b       2f
1:      ADR_L   x9, gx_dchk_buf
        ldr     x23, [x9]
        ADR_L   x9, gx_dG
        ldr     x10, [x9]
        mul     x10, x10, x19
        add     x23, x23, x10, lsl #9
        sub     x23, x23, x20, lsl #9           // so that head j is at 512 j
2:      add     x0, x22, x20, lsl #9            // the GPU's o of heads j0..31
        mov     x1, #GXD_NVH
        sub     x1, x1, x20
        lsl     x1, x1, #9
        bl      gpu_cache_inval
3:      add     x0, x22, x20, lsl #9
        add     x24, x23, x20, lsl #9
        mov     x1, x24
        mov     x2, #512
        bl      gx_dcopy
        mov     x6, x24                         // o, in place
        add     x12, x21, x20, lsl #9           // z
        ADR_L   x9, gx_dw
        ldr     x13, [x9]
        bl      dn_gnorm
        add     x20, x20, #1
        cmp     x20, #GXD_NVH
        b.lo    3b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void gx_din_item(uint64 i x0): head j0 + i's state from the layer's slots
// into X0, then out of the caches (a prompt that extends the last one)
gx_din_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0                         // i
        mov     x0, #0
        bl      gx_dbuf
        add     x20, x0, x19, lsl #16           // its place in X0
        ADR_L   x9, gx_dj0
        ldr     x10, [x9]
        add     x10, x10, x19
        ADR_L   x9, gx_dsl
        ldr     x0, [x9]
        add     x0, x0, x10, lsl #16            // its slot
        mov     x1, x20
        mov     x2, #GXD_HB
        bl      gx_dcopy
        mov     x0, x20
        mov     x1, #GXD_HB
        bl      gpu_cache_clean
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_dback_item(uint64 i x0): head j0 + i's state from the GPU's buffer
// gx_dsrc (out of the caches first) into the layer's slots
gx_dback_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, gx_dsrc
        ldr     x19, [x9]
        add     x19, x19, x0, lsl #16           // its place in the buffer
        ADR_L   x9, gx_dj0
        ldr     x10, [x9]
        add     x10, x10, x0
        ADR_L   x9, gx_dsl
        ldr     x20, [x9]
        add     x20, x20, x10, lsl #16          // its slot
        mov     x0, x19
        mov     x1, #GXD_HB
        bl      gpu_cache_inval
        mov     x0, x19
        mov     x1, x20
        mov     x2, #GXD_HB
        bl      gx_dcopy
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gx_dcpu_item(uint64 i x0): head j0 + i's pass on the pool
// (dnb_head_item), after a failed job
gx_dcpu_item:
        ADR_L   x9, gx_dj0
        ldr     x10, [x9]
        add     x0, x0, x10
        b       dnb_head_item

// float dn_kq(const float *q x2, const float *k x3) -> s0: k . q as
// dn_head_core computes it (fmla into v0 for i = 8 m + l, into v1 for i =
// 8 m + 4 + l, m = 0..15, from +0; fadd, faddp, faddp). Leaf, x10, v0, v1,
// v16, v17.
dn_kq:
        movi    v0.4s, #0
        movi    v1.4s, #0
        mov     x10, #0
1:      ldr     q16, [x3, x10]
        ldr     q17, [x2, x10]
        fmla    v0.4s, v16.4s, v17.4s
        add     x10, x10, #16
        ldr     q16, [x3, x10]
        ldr     q17, [x2, x10]
        fmla    v1.4s, v16.4s, v17.4s
        add     x10, x10, #16
        cmp     x10, #512
        b.lo    1b
        fadd    v0.4s, v0.4s, v1.4s
        faddp   v0.4s, v0.4s, v0.4s
        faddp   s0, v0.2s
        ret

// void gx_dcopy(const void *src x0, void *dst x1, uint64 bytes x2): a
// multiple of 64 bytes. Leaf, v0-v3.
gx_dcopy:
1:      ldp     q0, q1, [x0], #32
        ldp     q2, q3, [x0], #32
        stp     q0, q1, [x1], #32
        stp     q2, q3, [x1], #32
        subs    x2, x2, #64
        b.hi    1b
        ret

// --- the job: the main thread posts, the GPU thread runs ------------------------

// void gx_dpost_job(void): gx_djob to the GPU thread (gx_dpost, after the
// job's words; a new generation wakes it). Leaf.
gx_dpost_job:
        ADR_L   x9, gx_dpost
        ldr     w10, [x9]
        add     w10, w10, #1
        stlr    w10, [x9]
        ADR_L   x0, gx_gen
        ldr     w9, [x0]
        add     w9, w9, #1
        stlr    w9, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        ret

// int64 gx_dwait_job(void) -> the job's result (0, or -1: its submission or
// wait failed), once the GPU thread has run it (gx_ddone). Leaf.
gx_dwait_job:
1:      ADR_L   x0, gx_ddone
        ldar    w9, [x0]
        ADR_L   x10, gx_dpost
        ldr     w10, [x10]
        cmp     w9, w10
        b.eq    2f
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w9
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       1b
2:      ADR_L   x9, gx_dres
        ldr     x0, [x9]
        ret

// void gx_dq_drain(void): the GPU thread, after the router's jobs: the posted
// dnh job, if any (gx_drun), its result into gx_dres, then gx_ddone (a futex
// word for gx_dwait_job)
gx_dq_drain:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x9, gx_dpost
        ldar    w19, [x9]
        ADR_L   x9, gx_ddone
        ldr     w10, [x9]
        cmp     w19, w10
        b.eq    9f
        bl      gx_drun
        ADR_L   x9, gx_dres
        str     x0, [x9]
        ADR_L   x0, gx_ddone
        stlr    w19, [x0]
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// int64 gx_drun(void) -> 0, or -1 when the submission or its wait failed: the
// GPU thread runs gx_djob (layer l, B tokens, state buffers in and out, G
// heads from j0): dnh's FAU table (u0 out and u1 in at head 0, so that head j
// is at 64 KiB j; u2 the rows, u3 the gates, u4 o; u5 B | j0 << 32; u6 64 G |
// 8192 << 32; u7, u8 the lane thresholds: KERNELS.md section 17) and its
// timestamps' place, cleaned; one submission: REQ_RESOURCE, the timestamps,
// the GPU's caches cleaned and invalidated, the dispatch (16 G workgroups of
// 64, task increment 4), the caches cleaned so o and the state are in memory,
// the completion; then the wait. Its times into gx_dly (busy, cycles, the
// thread's ticks).
gx_drun:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mrs     x26, cntvct_el0
        ADR_L   x9, gx_djob
        ldp     x19, x20, [x9]                  // l, B
        ldp     x21, x22, [x9, #16]             // in, out
        ldp     x23, x24, [x9, #32]             // G, j0
        ADR_L   x9, gx_dm
        ldr     x25, [x9]
        mov     x0, x22                         // u0: out at head 0 (gx_dbuf
        bl      gx_dbuf                         // clobbers x9-x11)
        sub     x10, x0, x24, lsl #16
        str     x10, [x25, #GXDM_FAU]
        mov     x0, x21                         // u1: in
        bl      gx_dbuf
        sub     x11, x0, x24, lsl #16
        str     x11, [x25, #(GXDM_FAU + 8)]
        ldr     x10, =GXDM_ROWS                 // u2, u3
        add     x10, x25, x10
        add     x11, x25, #GXDM_GATES
        stp     x10, x11, [x25, #(GXDM_FAU + 16)]
        ldr     x10, =GXDM_O                    // u4, u5
        add     x10, x25, x10
        orr     x11, x20, x24, lsl #32
        stp     x10, x11, [x25, #(GXDM_FAU + 32)]
        lsl     x10, x23, #6                    // u6, u7
        mov     x12, #(GXD_NKH * 512)
        orr     x10, x10, x12, lsl #32
        mov     x11, #14
        mov     x12, #12
        orr     x11, x11, x12, lsl #32
        stp     x10, x11, [x25, #(GXDM_FAU + 48)]
        mov     x10, #8                         // u8
        mov     x12, #2
        orr     x10, x10, x12, lsl #32
        str     x10, [x25, #(GXDM_FAU + 64)]
        stp     xzr, xzr, [x25, #GXDM_TS]       // the timestamps cleared
        stp     xzr, xzr, [x25, #(GXDM_TS + 16)]
        stp     xzr, xzr, [x25, #(GXDM_TS + 32)]
        stp     xzr, xzr, [x25, #(GXDM_TS + 48)]
        add     x0, x25, #GXDM_FAU
        mov     x1, #(GXDM_TS + 64 - GXDM_FAU)
        bl      gpu_cache_clean
        bl      gpu_cs_begin
        ldr     x0, =((CS_REQ_RESOURCE << 56) | 1)
        bl      gpu_cs_emit
        movz    x0, #(CS_SET_SB_ENTRY << 8), lsl #48 // endpoint 0, other 0
        bl      gpu_cs_emit
        mov     x0, #CSR_DATA                   // the timestamps' GPU address
        add     x1, x25, #GXDM_TS
        bl      gpu_cs_move48
        mov     x0, #0
        bl      gx_dstamp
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
        mov     x0, #CSR_FAU                    // the table | entries << 56
        add     x1, x25, #GXDM_FAU
        mov     x9, #GXD_FAUN
        orr     x1, x1, x9, lsl #56
        bl      gpu_cs_move64
        mov     x0, #CSR_SPD
        add     x1, x25, #GXDM_SPD
        bl      gpu_cs_move64
        mov     x0, #CSR_TSD
        add     x1, x25, #GXDM_TSD
        bl      gpu_cs_move64
        mov     x0, #CSR_GAO
        mov     x1, #0
        bl      gpu_cs_move32
        mov     x0, #CSR_WG_SIZE                // 64 x 1 x 1, no merging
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
        mov     x0, #CSR_JOB_SIZE               // 16 G workgroups: 64 warps a head
        lsl     x1, x23, #4
        bl      gpu_cs_move32
        mov     x0, #(CSR_JOB_SIZE + 1)
        mov     x1, #1
        bl      gpu_cs_move32
        mov     x0, #(CSR_JOB_SIZE + 2)
        mov     x1, #1
        bl      gpu_cs_move32
        mov     x0, #16
        bl      gx_dstamp
        movz    x0, #(CS_RUN_COMPUTE << 8), lsl #48
        orr     x0, x0, #4                      // task increment 4, axis x
        bl      gpu_cs_emit
        bl      gpu_cs_wait_all
        mov     x0, #32
        bl      gx_dstamp
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        mov     x0, #48
        bl      gx_dstamp
        bl      gpu_cs_tail
        mov     x19, x0                         // its seq
        bl      gpu_submit
        tbnz    x0, #63, 8f
        mov     x0, x19
        ldr     x1, =GXD_WAIT_NS
        bl      gpu_wait
        tbnz    x0, #63, 8f
        add     x0, x25, #GXDM_TS               // its times
        mov     x1, #64
        bl      gpu_cache_inval
        ADR_L   x9, gx_dly
        ldp     x10, x11, [x25, #(GXDM_TS + 16)] // before: ticks, cycles
        ldp     x12, x13, [x25, #(GXDM_TS + 32)] // after
        cbz     x10, 5f
        cbz     x12, 5f
        sub     x12, x12, x10
        ldr     x14, [x9, #GXDC_BUSY]
        add     x14, x14, x12
        str     x14, [x9, #GXDC_BUSY]
        sub     x13, x13, x11
        ldr     x14, [x9, #GXDC_CYC]
        add     x14, x14, x13
        str     x14, [x9, #GXDC_CYC]
5:      mrs     x10, cntvct_el0                 // the thread's time
        sub     x10, x10, x26
        ldr     x14, [x9, #GXDC_THR]
        add     x14, x14, x10
        str     x14, [x9, #GXDC_THR]
        mov     x0, #0
        b       9f
8:      mov     x0, #-1
9:      ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void gx_dstamp(uint64 offset x0): STORE_STATE of the GPU's timestamp to
// [r44:r45 + offset], of its cycle counter to [+ offset + 8] (synchronous)
gx_dstamp:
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

        .ltorg

        .section .rodata
gxds_name:      .asciz "dnh"
gxds_meta:      .asciz ".meta"
gxds_bin:       .asciz ".bin"
gxds_spd0:      .asciz "spd_word0"
gxds_preload:   .asciz "preload_mask"
gxds_mnkh:      .asciz "meta nkh"
gxds_mnvh:      .asciz "meta nvh"
gxds_mrow:      .asciz "meta row"
gxds_mqrow:     .asciz "meta qrow"
gxdm_k1:        .asciz "[asm-llm] gpu    : DeltaNet's heads "
gxdm_k2:        .asciz "-31 of each pass on the GPU (dnh); its buffers "
gxdm_k3:        .asciz " MiB\n"
gxdm_knone:     .asciz "[asm-llm] gpu    : kernel missing or not for this model: "
gxdm_mem:       .asciz "[asm-llm] gpu    : no GPU memory for dnh: DeltaNet's heads on the CPU\n"
gxdm_fail:      .asciz "[asm-llm] gpu    : a dnh dispatch failed: its pass's heads and the rest of the run on the CPU\n"
gxdm_z1:        .asciz "[asm-llm] gpu    : ERROR: DeltaNet's o of layer "
gxdm_z2:        .asciz " came back all zero (pass "
gxdm_z3:        .asciz "): its heads on the CPU from here\n"
gxdm_l1:        .asciz "[asm-llm] gpu dnh l="
gxdm_l2:        .asciz ": "
gxdm_p1:        .asciz "[asm-llm] gpu    : DeltaNet's heads "
gxdm_p2:        .asciz "-31 on the GPU in "
gxdm_p3:        .asciz " layers, "
gxdm_c1:        .asciz " passes, "
gxdm_c2:        .asciz " tokens: the GPU busy "
gxdm_c3:        .asciz " ms at "
gxdm_c4:        .asciz " MHz, its thread "
gxdm_c5:        .asciz " ms; waited "
gxdm_c6:        .asciz " ms; the pool's heads "
gxdm_c7:        .asciz " ms, prep "
gxdm_c8:        .asciz " ms, norm "
gxdm_c9:        .asciz " ms, state copies "
gxdm_c10:       .asciz " ms\n"
gxdm_k_l:       .asciz "[asm-llm] gpu check dnh l="
gxdm_k_c:       .asciz ": "
gxdm_k_eq:      .asciz " values equal\n"
gxdm_k_of:      .asciz " of "
gxdm_k_ne:      .asciz " values differ; the first: pass "
gxdm_k_o1:      .asciz ", o of token "
gxdm_k_o2:      .asciz ", head "
gxdm_k_o3:      .asciz ", value "
gxdm_k_s1:      .asciz ", the state of head "
gxdm_k_s2:      .asciz ", word "
gxdm_k_gpu:     .asciz ": GPU "
gxdm_k_cpu:     .asciz ", CPU "
gxdm_nl:        .asciz "\n"
        .balign 8
gxd_shapes:     .quad gxds_mnkh, GXD_NKH, gxds_mnvh, GXD_NVH, gxds_mrow, GXD_ROW
                .quad gxds_mqrow, GXD_QROW, 0
gxd_1e6:        .double 1000000.0
gxd_mib:        .double 1048576.0

        .data
        .balign 8
gx_dnh:         .quad GXD_HEADS_DEF             // --gpu-dnh: the GPU's heads of a pass
gx_dnh_set:     .quad 0                         // 1: given

        .bss
        .balign 8
gx_dk:          .skip 8                         // 1: dnh loaded, the model fits (the run)
gx_dG:          .skip 8                         // the GPU's heads G
gx_dact:        .skip 8                         // 1: this prompt's heads j0..31 on the GPU
gx_dused:       .skip 8                         // 1: so far in this prompt (its line)
gx_dstart:      .skip 8                         // the prompt's first position
gx_dl:          .skip 8                         // the layer whose passes run (-1 none, -2 done)
gx_dp:          .skip 8                         // its passes so far
gx_dlast:       .skip 8                         // the buffer its last pass wrote (0, 1)
gx_dm:          .skip 8                         // the GPU buffer (SAME_VA)
gx_dchk_buf:    .skip 8                         // --gpu-check's gated o of the GPU
gx_dsl:         .skip 8                         // the layer's slots
gx_dw:          .skip 8                         // its gated norm's weight
gx_dsrc:        .skip 8                         // gx_dback_item's source
gx_dnorm_dst:   .skip 8                         // gx_dgn_item: 0 buf_batt, 1 gx_dchk_buf
gx_dB:          .skip 8                         // the pass's tokens, j0 (the items')
gx_dj0:         .skip 8
gx_dnl:         .skip 8                         // the prompt's layers
gx_dres:        .skip 8                         // the job's result
gx_djob:        .skip 48                        // l, B, in, out, G, j0
gx_dpost:       .skip 4                         // futex words: jobs posted, done
gx_ddone:       .skip 4
gx_dly:         .skip 8 * GXDC_N                // the layer's counts
gx_dsum:        .skip 8 * GXDC_N                // the prompt's
gx_dchk:        .skip GXDK_SZ                   // the layer's --gpu-check
