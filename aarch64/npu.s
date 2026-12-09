// ============================================================================
// npu.s — the RK3588 NPU for the batched prompt (AArch64, zero libc)
//
// With --npu the four matmuls of a prompt pass (fused Q/K/V, O, fused gate/up,
// down) run on the three cores of the NPU in fp16: Y[B, N] = X[B, K] · W[N, K]^T
// with fp32 sums and fp32 outputs, through the vendor rknpu driver (DRM
// render node, ioctls of the vendor kernel 6.1). Generation stays on the CPU.
//
// - Weights: the Q8_0 projections become fp16 once, at start, in the layout
//   of the convolution unit: groups of 16 output rows; in a group, for each
//   block of 32 input channels, the 16 rows of 32 fp16 values (1 KiB). One
//   driver buffer per layer: the NPU sees about 3.9 GiB of device addresses
//   and the driver aligns a buffer to its size rounded up to a power of two,
//   so 28 layers of 101 MiB (Qwen3-1.7B) fit where one 2.8 GiB buffer does not.
// - A pass of B tokens is cut into tiles of Mt tokens: the fp16 features of a
//   tile stay in the data banks of the convolution buffer (12 banks of
//   32 KiB) while the weights stream through the other banks, one group of
//   16 rows (32 K bytes) at a time, so each tile reads all the weights. Where
//   that leaves fewer than 64 tokens per tile, K is split in 2 or 4 parts and
//   the CPU adds the parts' outputs (npu_kind). The features of a tile are 8
//   channels per 16 bytes, one plane of Mt rows per 8 channels; the outputs
//   4 channels per 16 bytes, one plane of Mt rows per 4 channels.
// - The N outputs are split in three parts at multiples of 32, one per core;
//   each core runs its tasks as one chain (each task's register list ends with
//   the address and size of the next one), and one SUBMIT ioctl starts the
//   three chains and returns when all are done.
// - The CPU items of the pass read and write this layout themselves
//   (npu_scatter / npu_gather, transformer.s): the norms write the next input,
//   SwiGLU reads gate and up and writes the input of down, qkv_item reads its
//   head, the residual adds the outputs of O and down.
// - Buffers of a pass are cacheable pages: the threads clean the input's lines
//   before a job and drop the outputs' lines after it (npu_cm); the register
//   lists and the task table are uncached.
// Register names follow the register map of Mesa's Rocket driver (MIT); the
// values of a matmul task were checked on the hardware against exact sums.
// ============================================================================
        .include "constants.s"

        .equ SYS_ioctl,         29
        .equ O_RDWR_CLOEXEC,    0x80002
        .equ MAP_SHARED,        1

        // rknpu ioctls: DRM_IOWR(0x40 + n, struct) with the structs of 6.1
        .equ NPU_IOC_SUBMIT,    0xc0686441      // rknpu_submit, 104 bytes
        .equ NPU_IOC_MEM_CREATE, 0xc0306442     // rknpu_mem_create, 48
        .equ NPU_IOC_MEM_MAP,   0xc0106443      // rknpu_mem_map, 16
        .equ NPU_IOC_MEM_SYNC,  0xc0206445      // rknpu_mem_sync, 32
        .equ DRM_IOC_VERSION,   0xc0406400      // drm_version, 64

        .equ NPU_MEM_PAGES,     3               // NON_CONTIGUOUS | CACHEABLE
        .equ NPU_MEM_UNCACHED,  0               // contiguous, mapped uncached
        .equ NPU_MEM_KMAP,      8               // and mapped in the kernel (task table)
        .equ NPU_SYNC_TO_DEV,   1               // MEM_SYNC: clean (the weights, once)
        .equ NPU_JOB_FLAGS,     5               // PC mode | ping-pong (blocking)
        .equ NPU_TASK_OPS,      108             // 64-bit ops of a task's register list
        .equ NPU_TASK_BODY,     104             // without the 4 ops of the PC tail
        .equ NPU_TASK_STRIDE,   1024            // bytes between register lists
        .equ NPU_CHAIN_AMOUNT,  53              // (body + 4 + 1) / 2 - 1, as the driver
                                                // sets it for the first task

        // buffer descriptors
        .equ NB_PTR,    0
        .equ NB_OBJ,    8
        .equ NB_DMA,    16
        .equ NB_SIZE,   24
        .equ NB_HANDLE, 32
        .equ NB_SZ,     40
        .equ NB_IN,     0                       // inputs of a pass
        .equ NB_OUT,    40                      // outputs of a pass
        .equ NB_RC,     80                      // register lists
        .equ NB_TASK,   120                     // task table

        // the four matmuls
        .equ NK_K,      0
        .equ NK_N,      8
        .equ NK_N0,     16                      // first row of core 0, 1, 2
        .equ NK_NCH,    40                      // rows of core 0, 1, 2
        .equ NK_MT,     64                      // tokens of a full tile
        .equ NK_KOFF,   72                      // weight offset in a layer's block
        .equ NK_PROJ,   80                      // projection of the first rows (g_proj_off)
        .equ NK_SPLIT,  88                      // s: K in s parts of K' channels
        .equ NK_KP,     96                      // K'
        .equ NK_SZ,     112
        .equ NPU_GOOD_TILE, 64                  // K is split until a tile has this many tokens

        // targets of the register list ops (block | 1)
        .equ T_PC,      0x0101
        .equ T_CNA,     0x0201
        .equ T_CORE,    0x0801
        .equ T_DPU,     0x1001

        // --defsym NPU_PROF=1: time of each phase of npu_mm_run per matmul and
        // of the steps of the batched pass, printed by npu_prof_print after the
        // prompt (for tuning, not in the release build)
        .macro PROF slot
        .ifdef NPU_PROF
        bl      sys_clock_ns
        ADR_L   x9, npu_prof
        ldr     x10, [sp, #(MM_SZ - 8)]       // matmul index * 48
        add     x9, x9, x10
        ldr     x10, [sp, #(MM_SZ - 16)]      // previous stamp
        sub     x11, x0, x10
        ldr     x10, [x9, #(\slot * 8)]
        add     x10, x10, x11
        str     x10, [x9, #(\slot * 8)]
        str     x0, [sp, #(MM_SZ - 16)]
        .endif
        .endm

        .text
        .global npu_init, npu_mm_in, npu_mm_run, npu_pack_rows, npu_gather
        .global npu_scatter, npu_gather4, npu_scatter4, g_npu_on, fb_npu
        .ifdef NPU_PROF
        .global npu_prof_print, npu_prof_mark
        .endif

// int npu_open(void) -> 0 and npu_fd = the render node of the rknpu driver,
// else -1
npu_open:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        mov     x19, #28                // renderD128 .. renderD135
1:      cmp     x19, #36
        b.hs    8f
        ADR_L   x1, npu_path
        mov     x2, #10
        udiv    x3, x19, x2
        msub    x4, x3, x2, x19
        add     w3, w3, #'0'
        add     w4, w4, #'0'
        strb    w3, [x1, #17]
        strb    w4, [x1, #18]
        mov     x0, #AT_FDCWD
        ldr     x2, =O_RDWR_CLOEXEC
        mov     x3, #0
        SYSCALL SYS_openat
        tbnz    x0, #63, 7f
        mov     x20, x0
        add     x2, sp, #32             // struct drm_version, name into sp + 96
        stp     xzr, xzr, [x2]
        stp     xzr, xzr, [x2, #16]
        stp     xzr, xzr, [x2, #32]
        stp     xzr, xzr, [x2, #48]
        stp     xzr, xzr, [sp, #96]
        mov     x3, #15
        add     x4, sp, #96
        stp     x3, x4, [x2, #16]       // name_len, name
        ldr     x1, =DRM_IOC_VERSION
        SYSCALL SYS_ioctl
        cbnz    x0, 6f
        ldr     x3, [sp, #48]           // name_len
        cmp     x3, #5
        b.ne    6f
        ldr     w3, [sp, #96]
        ldr     w4, =0x706e6b72         // "rknp"
        cmp     w3, w4
        b.ne    6f
        ldrb    w3, [sp, #100]
        cmp     w3, #'u'
        b.ne    6f
        ADR_L   x1, npu_fd
        str     x20, [x1]
        mov     x0, #0
        b       9f
6:      mov     x0, x20
        bl      sys_close
7:      add     x19, x19, #1
        b       1b
8:      mov     x0, #-1
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// int npu_alloc(uint64 size x0, uint32 flags x1, desc *d x2) -> 0, else an
// error: a driver buffer, mapped into the process, its device address < 4 GiB
npu_alloc:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x2
        stp     xzr, xzr, [sp, #48]     // struct rknpu_mem_create
        stp     xzr, xzr, [sp, #64]
        stp     xzr, xzr, [sp, #80]
        str     w1, [sp, #52]           // flags
        str     x19, [sp, #56]          // size
        ADR_L   x9, npu_fd
        ldr     x0, [x9]
        ldr     x1, =NPU_IOC_MEM_CREATE
        add     x2, sp, #48
        SYSCALL SYS_ioctl
        cbnz    x0, 9f
        ldr     w21, [sp, #48]          // handle
        ldr     x9, [sp, #64]
        str     x9, [x20, #NB_OBJ]
        ldr     x9, [sp, #72]
        str     x9, [x20, #NB_DMA]
        str     x19, [x20, #NB_SIZE]
        str     x21, [x20, #NB_HANDLE]
        add     x9, x9, x19             // device addresses are 32-bit fields
        mov     x0, #-1
        mov     x10, #1
        lsl     x10, x10, #32
        cmp     x9, x10
        b.hi    9f
        str     w21, [sp, #48]          // struct rknpu_mem_map
        str     wzr, [sp, #52]
        str     xzr, [sp, #56]
        ADR_L   x9, npu_fd
        ldr     x0, [x9]
        ldr     x1, =NPU_IOC_MEM_MAP
        add     x2, sp, #48
        SYSCALL SYS_ioctl
        cbnz    x0, 9f
        mov     x0, #0
        mov     x1, x19
        mov     x2, #PROT_RW
        mov     x3, #MAP_SHARED
        ADR_L   x9, npu_fd
        ldr     x4, [x9]
        ldr     x5, [sp, #56]           // fake offset of the buffer
        SYSCALL SYS_mmap
        cmn     x0, #4096
        b.hi    9f
        str     x0, [x20, #NB_PTR]
        mov     x0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void npu_sync(desc *d x0, uint64 offset x1, uint64 size x2, uint32 dir x3):
// clean (to the device) or invalidate (from the device) a cacheable range
npu_sync:
        sub     sp, sp, #32
        str     w3, [sp]
        str     wzr, [sp, #4]
        ldr     x9, [x0, #NB_OBJ]
        str     x9, [sp, #8]
        stp     x1, x2, [sp, #16]
        ADR_L   x9, npu_fd
        ldr     x0, [x9]
        ldr     x1, =NPU_IOC_MEM_SYNC
        mov     x2, sp
        SYSCALL SYS_ioctl
        add     sp, sp, #32
        ret

// int npu_kind(entry x0, uint64 K x1, uint64 N x2, uint64 proj x3) -> 0, or 1
// when the sizes do not fit. N in three parts at multiples of 32, one per
// core. K in s = 1, 2 or 4 parts of K' = K / s channels (the CPU adds the
// outputs of the parts), the fewest that give a tile of NPU_GOOD_TILE tokens:
// a tile's fp16 features fill the data banks, the 12 banks of 32 KiB but
// those of a group of 16 weight rows of K' (each pass over the weights
// serves one tile, so small tiles make the NPU wait for memory).
npu_kind:
        str     x1, [x0, #NK_K]
        str     x2, [x0, #NK_N]
        str     x3, [x0, #NK_PROJ]
        orr     x4, x1, x2
        tst     x4, #31
        b.ne    9f
        mov     x4, #3
        udiv    x5, x2, x4
        add     x5, x5, #31
        and     x5, x5, #~31            // rows of cores 0 and 1
        add     x6, x5, x5
        subs    x7, x2, x6              // rows of core 2
        b.le    9f
        str     xzr, [x0, #NK_N0]
        stp     x5, x6, [x0, #(NK_N0 + 8)]
        stp     x5, x5, [x0, #NK_NCH]
        str     x7, [x0, #(NK_NCH + 16)]
        mov     x8, #1                  // s
1:      udiv    x9, x1, x8              // K'
        add     x4, x9, #1023
        lsr     x4, x4, #10             // weight banks: 16 rows of K' fp16
        mov     x5, #0
        mov     x6, #12
        subs    x6, x6, x4
        b.le    2f
        lsl     x5, x6, #14             // data banks * 32768 / 2 bytes
        udiv    x5, x5, x9
        and     x5, x5, #~3             // Mt
        cmp     x5, #NPU_GOOD_TILE
        b.hs    4f
2:      cmp     x8, #4                  // the most parts: take what fits
        b.hs    3f
        lsl     x10, x8, #1
        udiv    x11, x1, x10
        tst     x11, #31                // K' stays a multiple of 32
        b.ne    3f
        mov     x8, x10
        b       1b
3:      cmp     x5, #8
        b.lo    9f
4:      mov     x6, #512
        cmp     x5, x6
        csel    x5, x5, x6, ls
        str     x5, [x0, #NK_MT]
        str     x8, [x0, #NK_SPLIT]
        str     x9, [x0, #NK_KP]
        mov     x0, #0
        ret
9:      mov     x0, #1
        ret

// int npu_init(void) -> 0 when the NPU takes the batched prompt's matmuls,
// else 1 (no rknpu device), 2 (not Qwen3 with Q8_0 projections, or sizes
// the tiles do not fit) or 3 (driver buffers). Prints the outcome. After
// model_init and tp_init: the fp16 weights are made by the thread pool.
npu_init:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x19, g_ctx
        mov     x0, #2
        ldr     x1, [x19, #CTX_IS_LFM2]
        cbnz    x1, .Lni_fail
        ADR_L   x1, g_q4_on
        ldr     w1, [x1]
        cbnz    w1, .Lni_fail
        ldr     x1, [x19, #CTX_HEAD_DIM] // the batched attention by pairs of
        cmp     x1, #128                // query heads (attn_pair_item), whose
        b.ne    .Lni_fail               // outputs stay f32 for the NPU
        ldr     x1, [x19, #CTX_N_HEADS]
        ldr     x2, [x19, #CTX_N_KV_HEADS]
        udiv    x1, x1, x2
        tbnz    x1, #0, .Lni_fail
        bl      npu_open
        mov     x1, x0
        mov     x0, #1
        cbnz    x1, .Lni_fail
        ADR_L   x20, npu_kinds
        mov     x0, x20                 // fused Q/K/V: K = dim
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_Q_DIM]
        ldr     x3, [x19, #CTX_KV_DIM]
        add     x2, x2, x3, lsl #1
        mov     x3, #0
        bl      npu_kind
        mov     x21, x0
        add     x0, x20, #NK_SZ         // O: K = q_dim
        ldr     x1, [x19, #CTX_Q_DIM]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #3
        bl      npu_kind
        orr     x21, x21, x0
        add     x0, x20, #(2 * NK_SZ)   // fused gate/up
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        lsl     x2, x2, #1
        mov     x3, #4
        bl      npu_kind
        orr     x21, x21, x0
        add     x0, x20, #(3 * NK_SZ)   // down: K = hidden_dim
        ldr     x1, [x19, #CTX_HIDDEN_DIM]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #6
        bl      npu_kind
        orr     x21, x21, x0
        mov     x0, #2
        cbnz    x21, .Lni_fail
        // a layer's block of weights; for a pass of NPU_BATCH tokens the most
        // input bytes, output bytes (s copies) and tasks of the four matmuls
        mov     x21, #0                 // offset of the matmul in the block
        mov     x22, #0                 // input bytes
        mov     x23, #0                 // output bytes
        mov     x25, #0                 // tasks
        mov     x26, #0                 // matmul
1:      mov     x9, #NK_SZ
        madd    x9, x26, x9, x20
        str     x21, [x9, #NK_KOFF]
        ldp     x1, x2, [x9, #NK_K]
        mul     x3, x1, x2
        add     x21, x21, x3, lsl #1
        ldr     x3, [x9, #NK_MT]
        ldr     x4, [x9, #NK_SPLIT]
        mov     x5, #NPU_BATCH
        add     x6, x5, x3
        sub     x6, x6, #1
        udiv    x6, x6, x3              // tiles
        add     x7, x5, x6, lsl #2      // rows with the padding of the tiles
        mul     x10, x7, x1
        lsl     x10, x10, #1
        cmp     x10, x22
        csel    x22, x10, x22, hi
        mul     x10, x7, x2
        mul     x10, x10, x4
        lsl     x10, x10, #2
        cmp     x10, x23
        csel    x23, x10, x23, hi
        mul     x10, x6, x4
        add     x10, x10, x10, lsl #1   // three cores
        cmp     x10, x25
        csel    x25, x10, x25, hi
        add     x26, x26, #1
        cmp     x26, #4
        b.lo    1b
        // buffers: those of a pass, then one per layer for the weights
        mov     x0, x22
        mov     x1, #NPU_MEM_PAGES
        ADR_L   x2, npu_bufs + NB_IN
        bl      npu_alloc
        cbnz    x0, .Lni_buf
        mov     x0, x23
        mov     x1, #NPU_MEM_PAGES
        ADR_L   x2, npu_bufs + NB_OUT
        bl      npu_alloc
        cbnz    x0, .Lni_buf
        lsl     x0, x25, #10            // NPU_TASK_STRIDE
        mov     x1, #NPU_MEM_UNCACHED
        ADR_L   x2, npu_bufs + NB_RC
        bl      npu_alloc
        cbnz    x0, .Lni_buf
        mov     x0, #40
        mul     x0, x0, x25
        add     x0, x0, #64
        mov     x1, #NPU_MEM_KMAP
        ADR_L   x2, npu_bufs + NB_TASK
        bl      npu_alloc
        cbnz    x0, .Lni_buf
        mov     x22, #0
5:      ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x22, x0
        b.hs    6f
        ADR_L   x2, npu_wbufs
        mov     x9, #NB_SZ
        madd    x2, x22, x9, x2
        mov     x0, x21
        mov     x1, #NPU_MEM_PAGES
        bl      npu_alloc
        cbnz    x0, .Lni_buf
        add     x22, x22, #1
        b       5b
6:
        // fp16 weights: every layer, every matmul, one item per 16 rows
        bl      sys_clock_ns
        mov     x27, x0
        mov     x22, #0                 // layer
2:      ldr     x0, [x19, #CTX_N_LAYERS]
        cmp     x22, x0
        b.hs    4f
        mov     x23, #0                 // matmul
3:      mov     x9, #NK_SZ
        madd    x24, x23, x9, x20
        ldr     x1, [x19, #CTX_LAYER_STRIDE]
        ldr     x2, [x19, #CTX_LAYERS_PTR]
        madd    x1, x22, x1, x2
        ldr     x3, [x24, #NK_PROJ]
        ADR_L   x9, g_proj_off
        ldr     x3, [x9, x3, lsl #3]
        add     x1, x1, x3              // its Q8_0 rows
        ADR_L   x9, npu_wbufs
        mov     x10, #NB_SZ
        madd    x9, x22, x10, x9
        ldr     x2, [x9, #NB_PTR]
        ldr     x3, [x24, #NK_KOFF]
        add     x2, x2, x3              // its fp16 block
        ldr     x3, [x24, #NK_K]
        ADR_L   x9, npu_cv
        stp     x1, x3, [x9]
        ldr     x3, [x24, #NK_N]
        stp     x2, x3, [x9, #16]
        ldr     x3, [x24, #NK_KP]
        str     x3, [x9, #32]
        ADR_L   x0, npu_conv_item
        ldr     x1, [x24, #NK_N]
        lsr     x1, x1, #4
        bl      tp_for
        add     x23, x23, #1
        cmp     x23, #4
        b.lo    3b
        ADR_L   x0, npu_wbufs           // the layer's weights to memory
        mov     x9, #NB_SZ
        madd    x0, x22, x9, x0
        mov     x1, #0
        mov     x2, x21
        mov     x3, #NPU_SYNC_TO_DEV
        bl      npu_sync
        add     x22, x22, #1
        b       2b
4:      ldr     x0, [x19, #CTX_N_LAYERS]
        mul     x28, x0, x21
        bl      sys_clock_ns
        sub     x27, x0, x27
        mov     x0, #2
        ADR_L   x1, msg_npu_on
        bl      write_cstr
        mov     x0, #2
        lsr     x1, x28, #20
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_npu_mb
        bl      write_cstr
        ucvtf   d0, x27
        ldr     d1, =0x412e848000000000 // 1e6
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, msg_npu_ms
        bl      write_cstr
        ADR_L   x9, g_npu_on
        mov     x0, #1
        str     x0, [x9]
        mov     x0, #0
        b       .Lni_ret
.Lni_buf:
        mov     x0, #3
.Lni_fail:
        mov     x19, x0
        mov     x0, #2
        ADR_L   x1, msg_npu_off
        bl      write_cstr
        ADR_L   x1, msg_npu_why1
        cmp     x19, #2
        b.lo    1f
        ADR_L   x1, msg_npu_why2
        b.eq    1f
        ADR_L   x1, msg_npu_why3
1:      mov     x0, #2
        bl      write_cstr
        mov     x0, x19
.Lni_ret:
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// void npu_conv_item(uint64 g x0): rows 16 g .. 16 g + 15 of the matmul in
// npu_cv (Q8_0 rows: K int8, then K / 32 fp16 scales) into fp16 group g of
// each part of K' channels: part j at j * N * K' * 2, in it row 16 g + r at
// 16 g * K' * 2 + 64 r, block b of 32 channels at 1024 b. The products
// q * scale are rounded once to fp16 (FP16 SCVTF and FMUL), as an fp32
// product rounded to fp16 would be.
npu_conv_item:
        ADR_L   x9, npu_cv
        ldp     x1, x2, [x9]            // Q8_0 rows, K
        ldp     x3, x15, [x9, #16]      // fp16 block, N
        ldr     x16, [x9, #32]          // K'
        add     x4, x2, x2, lsr #4      // Q8_0 row stride
        lsl     x5, x0, #4
        madd    x1, x5, x4, x1          // row 16 g
        mul     x5, x5, x16
        add     x3, x3, x5, lsl #1      // group g of part 0
        mul     x15, x15, x16
        lsl     x15, x15, #1            // bytes of a part
        lsr     x17, x16, #5            // blocks of a part
        mov     x6, #0                  // row r of the group
1:      madd    x12, x6, x4, x1         // its int8
        add     x13, x12, x2            // its scales
        add     x8, x3, x6, lsl #6      // its 64 bytes in block 0 of part 0
        udiv    x10, x2, x16            // parts
2:      mov     x14, x8
        mov     x7, x17
3:      ldr     h6, [x13], #2
        ldp     q0, q1, [x12], #32
        sxtl    v2.8h, v0.8b
        sxtl2   v3.8h, v0.16b
        sxtl    v4.8h, v1.8b
        sxtl2   v5.8h, v1.16b
        scvtf   v2.8h, v2.8h
        scvtf   v3.8h, v3.8h
        scvtf   v4.8h, v4.8h
        scvtf   v5.8h, v5.8h
        fmul    v2.8h, v2.8h, v6.h[0]
        fmul    v3.8h, v3.8h, v6.h[0]
        fmul    v4.8h, v4.8h, v6.h[0]
        fmul    v5.8h, v5.8h, v6.h[0]
        stp     q2, q3, [x14]
        stp     q4, q5, [x14, #32]
        add     x14, x14, #1024
        subs    x7, x7, #1
        b.ne    3b
        add     x8, x8, x15             // the next part
        subs    x10, x10, #1
        b.ne    2b
        add     x6, x6, #1
        cmp     x6, #16
        b.lo    1b
        ret

// void npu_cm(uint64 base x0, uint64 size x1, uint64 op x2): cache maintenance
// of a pass buffer by the thread pool, 64 KiB per item, instead of MEM_SYNC
// (which the driver runs on one core): op 0 cleans the lines the CPU wrote
// before the NPU reads them, op 1 cleans and invalidates (the lines are clean,
// so it drops them) after the NPU wrote, both to the point of coherency. Linux
// lets EL0 do this (SCTLR_EL1.UCI). Each item ends with a DSB.
npu_cm:
        ADR_L   x9, npu_cmj
        add     x1, x0, x1
        stp     x0, x1, [x9]
        str     x2, [x9, #16]
        sub     x1, x1, x0
        mov     x10, #0xffff
        add     x1, x1, x10
        lsr     x1, x1, #16
        ADR_L   x0, npu_cm_item
        b       tp_for
npu_cm_item:
        ADR_L   x9, npu_cmj
        ldp     x1, x2, [x9]            // start, end
        ldr     x3, [x9, #16]
        add     x1, x1, x0, lsl #16
        add     x4, x1, #0x10000
        cmp     x4, x2
        csel    x4, x4, x2, lo
        cbnz    x3, 2f
1:      dc      cvac, x1
        add     x1, x1, #64
        cmp     x1, x4
        b.lo    1b
        dsb     sy
        ret
2:      dc      civac, x1
        add     x1, x1, #64
        cmp     x1, x4
        b.lo    2b
        dsb     sy
        ret

// void npu_scatter(uint64 t x0, const float *src x1, uint64 p0 x2, uint64 np x3):
// planes p0 .. p0 + np - 1 (8 channels each) of token t in the input of the
// next matmul (npk: K, Mt, buffer) = fp16 of src[0 .. 8 np). Leaf.
npu_scatter:
        ADR_L   x9, npk
        ldp     x4, x5, [x9, #16]       // K, Mt
        ldr     x6, [x9, #32]           // input buffer
        udiv    x10, x0, x5             // tile
        msub    x11, x10, x5, x0        // row in the tile
        mul     x12, x5, x4
        mul     x12, x12, x10
        add     x6, x6, x12, lsl #1
        add     x6, x6, x11, lsl #4
        lsl     x12, x5, #4             // plane stride Mt * 16
        madd    x6, x2, x12, x6
1:      ldp     q0, q1, [x1], #32
        fcvtn   v0.4h, v0.4s
        fcvtn2  v0.8h, v1.4s
        str     q0, [x6]
        add     x6, x6, x12
        subs    x3, x3, #1
        b.ne    1b
        ret

// void npu_gather(uint64 t x0, uint64 p0 x1, uint64 np x2, float *dst x3,
// uint64 add x4): planes p0 .. p0 + np - 1 (4 channels each) of token t in
// the outputs of the last matmul (npu_up), with K in parts the sum of the
// parts' copies in order, into dst[0 .. 4 np), or added to it (add = 1, as
// dst + sum). The planes of a tile follow each other across the three cores'
// rows. Leaf.
npu_gather:
        ADR_L   x9, npu_up
        ldp     x5, x6, [x9]            // output buffer, Mt
        ldp     x7, x8, [x9, #16]       // N, parts
        ldr     x15, [x9, #32]          // bytes of a part's copy
        udiv    x10, x0, x6             // tile
        msub    x11, x10, x6, x0        // row in the tile
        mul     x12, x6, x7
        mul     x12, x12, x10
        add     x5, x5, x12, lsl #2
        add     x5, x5, x11, lsl #4
        lsl     x12, x6, #4             // plane stride
        madd    x5, x1, x12, x5         // plane p0
1:      ldr     q0, [x5]
        add     x13, x5, x15
        sub     x14, x8, #1
        cbz     x14, 3f
2:      ldr     q1, [x13]
        fadd    v0.4s, v0.4s, v1.4s
        add     x13, x13, x15
        subs    x14, x14, #1
        b.ne    2b
3:      cbz     x4, 4f
        ldr     q1, [x3]
        fadd    v0.4s, v1.4s, v0.4s
4:      str     q0, [x3], #16
        add     x5, x5, x12
        subs    x2, x2, #1
        b.ne    1b
        ret

// void npu_gather4(uint64 t0 x0, uint64 p0 x1, uint64 np x2, float *dst x3,
// uint64 dst_stride x4, uint64 add x5): npu_gather for tokens t0 .. t0 + 3 (t0
// a multiple of 4, all four in the pass): the 16-byte pieces of the four rows
// fill one 64-byte line of each plane, so one core reads each line once.
// Token i into dst + i * dst_stride. Leaf.
npu_gather4:
        ADR_L   x9, npu_up
        ldp     x6, x7, [x9]            // output buffer, Mt
        ldp     x8, x10, [x9, #16]      // N, parts
        ldr     x15, [x9, #32]          // bytes of a part's copy
        udiv    x11, x0, x7             // tile
        msub    x12, x11, x7, x0        // row in the tile (multiple of 4)
        mul     x13, x7, x8
        mul     x13, x13, x11
        add     x6, x6, x13, lsl #2
        add     x6, x6, x12, lsl #4
        lsl     x13, x7, #4             // plane stride
        madd    x6, x1, x13, x6         // plane p0, rows of the four tokens
        add     x11, x3, x4             // dst of tokens 1, 2, 3
        add     x12, x11, x4
        add     x14, x12, x4
1:      ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
        add     x16, x6, x15
        sub     x17, x10, #1
        cbz     x17, 3f
2:      ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x16]
        fadd    v0.4s, v0.4s, v4.4s
        fadd    v1.4s, v1.4s, v5.4s
        fadd    v2.4s, v2.4s, v6.4s
        fadd    v3.4s, v3.4s, v7.4s
        add     x16, x16, x15
        subs    x17, x17, #1
        b.ne    2b
3:      cbz     x5, 4f
        ldr     q4, [x3]
        ldr     q5, [x11]
        ldr     q6, [x12]
        ldr     q7, [x14]
        fadd    v0.4s, v4.4s, v0.4s
        fadd    v1.4s, v5.4s, v1.4s
        fadd    v2.4s, v6.4s, v2.4s
        fadd    v3.4s, v7.4s, v3.4s
4:      str     q0, [x3], #16
        str     q1, [x11], #16
        str     q2, [x12], #16
        str     q3, [x14], #16
        add     x6, x6, x13
        subs    x2, x2, #1
        b.ne    1b
        ret

// void npu_scatter4(uint64 t0 x0, const float *src x1, uint64 src_stride x2,
// uint64 p0 x3, uint64 np x4): npu_scatter for tokens t0 .. t0 + 3 (t0 a
// multiple of 4, all four in the pass), token i from src + i * src_stride:
// one 64-byte line per plane. Leaf.
npu_scatter4:
        ADR_L   x9, npk
        ldp     x5, x6, [x9, #16]       // K, Mt
        ldr     x7, [x9, #32]           // input buffer
        udiv    x10, x0, x6             // tile
        msub    x11, x10, x6, x0        // row in the tile
        mul     x12, x6, x5
        mul     x12, x12, x10
        add     x7, x7, x12, lsl #1
        add     x7, x7, x11, lsl #4
        lsl     x12, x6, #4             // plane stride
        madd    x7, x3, x12, x7
        add     x13, x1, x2             // src of tokens 1, 2, 3
        add     x14, x13, x2
        add     x15, x14, x2
1:      ldp     q16, q17, [x1], #32
        ldp     q18, q19, [x13], #32
        ldp     q20, q21, [x14], #32
        ldp     q22, q23, [x15], #32
        fcvtn   v0.4h, v16.4s
        fcvtn2  v0.8h, v17.4s
        fcvtn   v1.4h, v18.4s
        fcvtn2  v1.8h, v19.4s
        fcvtn   v2.4h, v20.4s
        fcvtn2  v2.8h, v21.4s
        fcvtn   v3.4h, v22.4s
        fcvtn2  v3.8h, v23.4s
        st1     {v0.8h, v1.8h, v2.8h, v3.8h}, [x7]
        add     x7, x7, x12
        subs    x4, x4, #1
        b.ne    1b
        ret

// void npu_pack_item(uint64 t x0): token t's fp32 row of K at npk.src +
// t * npk.stride into the input of the next matmul
npu_pack_item:
        ADR_L   x9, npk
        ldp     x1, x2, [x9]            // rows, row stride
        ldr     x3, [x9, #16]           // K
        madd    x1, x0, x2, x1
        mov     x2, #0
        lsr     x3, x3, #3
        b       npu_scatter

// void npu_task(uint64 *ops x0, uint64 Mt x1, uint64 K x2, uint64 N x3,
// uint32 in x4, uint32 w x5, uint32 out x6): the register list of one task,
// fp16 features [Mt][K] at in, fp16 weights of N rows at w, fp32 outputs at
// out, from the template with the fields of the sizes. Leaf.
        .macro PATCH idx, r
        ldr     x16, [x0, #(\idx * 8)]
        orr     x16, x16, \r, lsl #16
        str     x16, [x0, #(\idx * 8)]
        .endm
npu_task:
        ADR_L   x9, npu_template
        mov     x10, x0
        mov     x11, #(NPU_TASK_OPS / 4)
1:      ldp     q0, q1, [x9], #32
        stp     q0, q1, [x10], #32
        subs    x11, x11, #1
        b.ne    1b
        add     x9, x1, #1
        lsl     x9, x9, #4
        PATCH   2, x9                   // CNA_CONV_CON2: feature grains Mt + 1
        mov     x9, #0x10000
        orr     x9, x9, x1
        PATCH   4, x9                   // CNA_DATA_SIZE0: width 1, height Mt
        PATCH   26, x9                  // CNA_FC_DATA_SIZE0: the same for the DMA
        sub     x9, x2, #1
        lsl     x9, x9, #16
        orr     x9, x9, x2
        PATCH   5, x9                   // CNA_DATA_SIZE1: channels K (real K - 1)
        PATCH   7, x1                   // CNA_DATA_SIZE3: Mt output atomics
        mul     x9, x2, x3
        lsl     x9, x9, #1
        PATCH   8, x9                   // CNA_WEIGHT_SIZE0: weight bytes
        lsl     x9, x2, #1
        PATCH   9, x9                   // CNA_WEIGHT_SIZE1: bytes of a row
        mov     x9, #0x01010000
        orr     x9, x9, x3
        PATCH   10, x9                  // CNA_WEIGHT_SIZE2: 1 x 1, N kernels
        mul     x9, x1, x2
        mov     x10, #0x3fff
        add     x9, x9, x10
        lsr     x9, x9, #14             // data banks: Mt * K * 2 bytes
        mov     x10, #12
        sub     x10, x10, x9
        orr     x9, x9, x10, lsl #4
        PATCH   11, x9                  // CNA_CBUF_CON0: weight | data banks
        lsr     x9, x2, #5
        PATCH   12, x9                  // CNA_CBUF_CON1: 64-byte entries of a row
        PATCH   21, x4                  // CNA_FEATURE_DATA_ADDR
        sub     x9, x1, #4
        PATCH   25, x9                  // CNA_DMA_CON2: surface stride
        PATCH   27, x2                  // CNA_FC_DATA_SIZE1: channels
        PATCH   30, x5                  // CNA_DCOMP_ADDR0: weights
        sub     x9, x1, #1
        lsl     x10, x9, #16
        PATCH   50, x10                 // CORE_DATAOUT_SIZE_0: height Mt - 1
        PATCH   70, x10                 // DPU_WDMA_SIZE_1
        PATCH   60, x9                  // DPU_DATA_CUBE_HEIGHT
        sub     x9, x3, #1
        PATCH   51, x9                  // CORE_DATAOUT_SIZE_1: N - 1 channels
        PATCH   69, x9                  // DPU_WDMA_SIZE_0
        orr     x9, x9, x9, lsl #16
        PATCH   62, x9                  // DPU_DATA_CUBE_CHANNEL
        PATCH   57, x6                  // DPU_DST_BASE_ADDR
        lsl     x9, x1, #4
        PATCH   58, x9                  // DPU_DST_SURF_STRIDE: a plane, Mt * 16 bytes
        lsl     x9, x1, #6
        PATCH   90, x9                  // DPU_SURFACE_ADD
        ret

// void npu_mm_in(uint64 m x0, uint64 B x1): a pass of B tokens through
// matmul m (0 Q/K/V, 1 O, 2 gate/up, 3 down): its tiles, and npk for the
// items that write its input (npu_scatter)
npu_mm_in:
        ADR_L   x9, npu_kinds
        mov     x10, #NK_SZ
        madd    x2, x0, x10, x9
        ldr     x3, [x2, #NK_MT]
        add     x4, x1, x3
        sub     x4, x4, #1
        udiv    x4, x4, x3              // tiles
        add     x5, x1, x4
        sub     x5, x5, #1
        udiv    x5, x5, x4
        add     x5, x5, #3
        and     x5, x5, #~3             // Mt: tiles of nearly equal size
        ADR_L   x9, npu_st
        stp     x2, x1, [x9]            // matmul, B
        stp     x4, x5, [x9, #16]       // tiles, Mt
        ldr     x6, [x2, #NK_SPLIT]
        ldr     x7, [x2, #NK_KP]
        stp     x6, x7, [x9, #32]       // parts, K'
        ldr     x8, [x2, #NK_N]
        mul     x10, x4, x5
        mul     x10, x10, x8
        lsl     x10, x10, #2
        stp     x10, x0, [x9, #48]      // bytes of a part's outputs, m
        ADR_L   x9, npk
        ldr     x10, [x2, #NK_K]
        stp     x10, x5, [x9, #16]      // K, Mt
        ADR_L   x11, npu_bufs
        ldr     x11, [x11, #(NB_IN + NB_PTR)]
        str     x11, [x9, #32]
        ret

// void npu_pack_rows(const float *rows x0, uint64 stride x1): the input of
// the pass from fp32 rows (one item per token)
npu_pack_rows:
        ADR_L   x9, npk
        stp     x0, x1, [x9]
        ADR_L   x0, npu_pack_item
        ADR_L   x9, npu_st
        ldr     x1, [x9, #8]
        b       tp_for

// int npu_mm_run(uint64 layer x0) -> 0, else the ioctl's error: the matmul
// of npu_mm_in on its input, weights of the layer; then npu_up describes the
// outputs for npu_gather. Tasks: core c, part j of K, tile t at index
// (c * s + j) * tiles + t; part j reads the planes of its K' channels and
// writes its own copy of the outputs.
        .equ MM_SUB,    112                     // struct rknpu_submit (104 bytes)
        .equ MM_SZ,     256                     // + 4 words for NPU_PROF
npu_mm_run:
        stp     x29, x30, [sp, #-MM_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x20, x0                 // x20 = layer
        ADR_L   x9, npu_st
        ldr     x19, [x9]               // x19 = the matmul
        ldp     x23, x24, [x9, #16]     // x23 = tiles, x24 = Mt
        ldp     x21, x22, [x19, #NK_K]  // x21 = K, x22 = N
        .ifdef NPU_PROF
        ldr     x10, [x9, #56]
        mov     x11, #48
        mul     x10, x10, x11
        str     x10, [sp, #(MM_SZ - 8)]
        bl      sys_clock_ns
        str     x0, [sp, #(MM_SZ - 16)]
        .endif
        ADR_L   x28, npu_bufs
        ldr     x0, [x28, #(NB_IN + NB_PTR)]
        mul     x1, x23, x24
        mul     x1, x1, x21
        lsl     x1, x1, #1
        mov     x2, #0                  // clean the input
        bl      npu_cm
        PROF    1
        ADR_L   x10, npu_wbufs          // weights of the matmul in this layer
        mov     x9, #NB_SZ
        madd    x10, x20, x9, x10
        ldr     x10, [x10, #NB_DMA]
        ldr     x9, [x19, #NK_KOFF]
        add     x9, x10, x9
        str     x9, [sp, #96]
        mov     x25, #0                 // c
        mov     x27, #0                 // task index
1:      add     x9, x19, x25, lsl #3
        ldr     x10, [x9, #NK_N0]
        str     x10, [sp, #104]         // first row of core c
        mov     x26, #0                 // j
2:      mov     x20, #0                 // t (the layer is not needed any more)
3:      ldr     x0, [x28, #(NB_RC + NB_PTR)]
        add     x0, x0, x27, lsl #10
        mov     x1, x24
        ldr     x2, [x19, #NK_KP]
        add     x9, x19, x25, lsl #3
        ldr     x3, [x9, #NK_NCH]
        mul     x4, x20, x21            // features: tile t, planes of part j
        madd    x4, x26, x2, x4
        mul     x4, x4, x24
        ldr     x9, [x28, #(NB_IN + NB_DMA)]
        add     x4, x9, x4, lsl #1
        ldr     x10, [sp, #104]
        mul     x5, x26, x22            // weights: part j, rows of core c
        add     x5, x5, x10
        mul     x5, x5, x2
        ldr     x9, [sp, #96]
        add     x5, x9, x5, lsl #1
        mul     x6, x20, x22            // outputs: (t * N + n0) * Mt in part j
        add     x6, x6, x10
        mul     x6, x6, x24
        ADR_L   x9, npu_st
        ldr     x9, [x9, #48]
        mul     x9, x9, x26
        add     x6, x9, x6, lsl #2
        ldr     x9, [x28, #(NB_OUT + NB_DMA)]
        add     x6, x9, x6
        bl      npu_task
        ldr     x9, [x28, #(NB_RC + NB_DMA)]
        add     x9, x9, x27, lsl #10    // this list
        add     x10, x20, #1            // the last task of the core: no chain
        cmp     x10, x23
        b.lo    4f
        ldr     x11, [x19, #NK_SPLIT]
        add     x10, x26, #1
        cmp     x10, x11
        b.hs    5f
4:      ldr     x0, [x28, #(NB_RC + NB_PTR)]
        add     x0, x0, x27, lsl #10
        add     x10, x9, #NPU_TASK_STRIDE
        lsl     x10, x10, #16
        movk    x10, #0x0010            // PC_BASE_ADDRESS: the next list
        movk    x10, #T_PC, lsl #48
        str     x10, [x0, #(104 * 8)]
        movz    x10, #0x0014            // PC_REGISTER_AMOUNTS: its size
        movk    x10, #NPU_CHAIN_AMOUNT, lsl #16
        movk    x10, #T_PC, lsl #48
        str     x10, [x0, #(105 * 8)]
5:      ldr     x0, [x28, #(NB_TASK + NB_PTR)]
        mov     x10, #40                // struct rknpu_task
        madd    x0, x27, x10, x0
        stp     wzr, wzr, [x0]          // flags, op_idx
        mov     w10, #0xd               // enable_mask: PC, CNA, DPU
        mov     w11, #0x300             // int_mask: the end of the DPU
        stp     w10, w11, [x0, #8]
        mov     w10, #0x1ffff           // int_clear, int_status
        stp     w10, wzr, [x0, #16]
        mov     w10, #NPU_TASK_BODY     // regcfg_amount, regcfg_offset
        stp     w10, wzr, [x0, #24]
        str     x9, [x0, #32]           // regcmd_addr
        add     x27, x27, #1
        add     x20, x20, #1
        cmp     x20, x23
        b.lo    3b
        add     x26, x26, #1
        ldr     x11, [x19, #NK_SPLIT]
        cmp     x26, x11
        b.lo    2b
        add     x25, x25, #1
        cmp     x25, #3
        b.lo    1b
        // one submit: the three chains of s * tiles tasks
        ldr     x11, [x19, #NK_SPLIT]
        mul     x11, x11, x23           // tasks of a core
        add     x0, sp, #MM_SUB
        stp     xzr, xzr, [x0]
        stp     xzr, xzr, [x0, #16]
        stp     xzr, xzr, [x0, #32]
        stp     xzr, xzr, [x0, #48]
        stp     xzr, xzr, [x0, #64]
        stp     xzr, xzr, [x0, #80]
        str     xzr, [x0, #96]
        mov     w9, #NPU_JOB_FLAGS
        mov     w10, #6000              // ms
        stp     w9, w10, [x0]
        add     w9, w11, w11, lsl #1
        str     w9, [x0, #12]           // task_number
        ldr     x9, [x28, #(NB_TASK + NB_OBJ)]
        str     x9, [x0, #24]           // task_obj_addr
        mov     w9, #7
        mov     w10, #-1
        stp     w9, w10, [x0, #56]      // core_mask, fence_fd
        str     wzr, [x0, #80]          // subcore_task[2 + c]: the tasks of core c
        str     w11, [x0, #84]
        str     w11, [x0, #88]
        str     w11, [x0, #92]
        add     w9, w11, w11
        str     w9, [x0, #96]
        str     w11, [x0, #100]
        .ifdef NPU_PROF
        str     x0, [sp, #(MM_SZ - 24)]
        PROF    2
        ldr     x0, [sp, #(MM_SZ - 24)]
        .endif
        dsb     sy                      // the uncached lists are written
        mov     x2, x0
        ADR_L   x9, npu_fd
        ldr     x0, [x9]
        ldr     x1, =NPU_IOC_SUBMIT
        SYSCALL SYS_ioctl
        cbnz    x0, 9f
        PROF    3
        ADR_L   x9, npu_st
        ldr     x1, [x9, #48]
        ldr     x10, [x19, #NK_SPLIT]
        mul     x1, x1, x10
        ldr     x0, [x28, #(NB_OUT + NB_PTR)]
        mov     x2, #1                  // drop the stale lines of the outputs
        bl      npu_cm
        PROF    4
        ADR_L   x9, npu_up              // the outputs for npu_gather
        ldr     x10, [x28, #(NB_OUT + NB_PTR)]
        stp     x10, x24, [x9]          // buffer, Mt
        ldr     x10, [x19, #NK_SPLIT]
        stp     x22, x10, [x9, #16]     // N, parts
        ADR_L   x10, npu_st
        ldr     x10, [x10, #48]
        str     x10, [x9, #32]          // bytes of a part's copy
        mov     x0, #0
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #MM_SZ
        ret
        .ltorg

        .ifdef NPU_PROF
// void npu_prof_mark(uint64 slot x0): the time since the last mark into
// npu_profc[slot] (keeps x0-x7 except x0; the batched pass calls it)
npu_prof_mark:
        stp     x29, x30, [sp, #-80]!
        stp     x1, x2, [sp, #16]
        stp     x3, x4, [sp, #32]
        stp     x5, x6, [sp, #48]
        stp     x7, x19, [sp, #64]
        mov     x19, x0
        bl      sys_clock_ns
        ADR_L   x9, npu_profc
        ldr     x10, [x9, #64]          // last mark
        str     x0, [x9, #64]
        cbz     x10, 1f
        sub     x11, x0, x10
        ldr     x12, [x9, x19, lsl #3]
        add     x12, x12, x11
        str     x12, [x9, x19, lsl #3]
1:      ldp     x7, x19, [sp, #64]
        ldp     x5, x6, [sp, #48]
        ldp     x3, x4, [sp, #32]
        ldp     x1, x2, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
// void npu_prof_print(void): ms of pack, sync in, lists, NPU, sync out,
// unpack for each matmul to stderr
npu_prof_print:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, #0
1:      mov     x0, #2
        ADR_L   x1, msg_prof
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_u64
        mov     x20, #0
2:      mov     x0, #2
        ADR_L   x1, msg_prof_sep
        bl      write_cstr
        ADR_L   x9, npu_prof
        mov     x10, #48
        madd    x9, x19, x10, x9
        ldr     x0, [x9, x20, lsl #3]
        ucvtf   d0, x0
        ldr     d1, =0x412e848000000000 // 1e6
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        add     x20, x20, #1
        cmp     x20, #6
        b.lo    2b
        mov     x0, #2
        ADR_L   x1, msg_prof_nl
        bl      write_cstr
        add     x19, x19, #1
        cmp     x19, #4
        b.lo    1b
        mov     x0, #2
        ADR_L   x1, msg_profc
        bl      write_cstr
        mov     x20, #0
3:      mov     x0, #2
        ADR_L   x1, msg_prof_sep
        bl      write_cstr
        ADR_L   x9, npu_profc
        ldr     x0, [x9, x20, lsl #3]
        ucvtf   d0, x0
        ldr     d1, =0x412e848000000000
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        add     x20, x20, #1
        cmp     x20, #8
        b.lo    3b
        mov     x0, #2
        ADR_L   x1, msg_profc_nl
        bl      write_cstr
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .ltorg
        .endif

        .section .rodata
        .ifdef NPU_PROF
msg_prof:     .asciz "[npu prof] matmul "
msg_prof_sep: .asciz " "
msg_prof_nl:  .asciz " ms (-, sync in, lists, NPU, sync out, -)\n"
msg_profc:    .asciz "[npu prof] pass"
msg_profc_nl: .asciz " ms (norms, npu runs, qkv, attention, pack O, silu, other, -)\n"
        .endif
        .balign 16
// register list of a matmul task, fp16 in, fp32 out; the fields of the sizes
// and addresses are zero here (npu_task); ops 104 and 105 chain the next task
        .macro RC tgt, reg, val=0
        .quad   (\tgt << 48) | ((\val) << 16) | \reg
        .endm
npu_template:
        RC      T_DPU, 0x4004, 0x0e             // DPU_S_POINTER: ping-pong
        RC      T_CNA, 0x100c, 0x120            // CNA_CONV_CON1: fp16 in, fp16 processing
        RC      T_CNA, 0x1010                   // CNA_CONV_CON2 (feature grains)
        RC      T_CNA, 0x1014, 0x09             // CNA_CONV_CON3: stride 1 x 1
        RC      T_CNA, 0x1020                   // CNA_DATA_SIZE0
        RC      T_CNA, 0x1024                   // CNA_DATA_SIZE1
        RC      T_CNA, 0x1028, 0x01             // CNA_DATA_SIZE2: output width 1
        RC      T_CNA, 0x102c                   // CNA_DATA_SIZE3
        RC      T_CNA, 0x1030                   // CNA_WEIGHT_SIZE0
        RC      T_CNA, 0x1034                   // CNA_WEIGHT_SIZE1
        RC      T_CNA, 0x1038                   // CNA_WEIGHT_SIZE2
        RC      T_CNA, 0x1040                   // CNA_CBUF_CON0
        RC      T_CNA, 0x1044                   // CNA_CBUF_CON1
        RC      T_CNA, 0x104c, 0x0b             // CNA_CVT_CON0: bypass, signed
        RC      T_CNA, 0x1050, 0x10000          // CNA_CVT_CON1..4: scale 1
        RC      T_CNA, 0x1054, 0x10000
        RC      T_CNA, 0x1058, 0x10000
        RC      T_CNA, 0x105c, 0x10000
        RC      T_CNA, 0x1060                   // CNA_FC_CON0
        RC      T_CNA, 0x1064                   // CNA_FC_CON1
        RC      T_CNA, 0x1068                   // CNA_PAD_CON0
        RC      T_CNA, 0x1070                   // CNA_FEATURE_DATA_ADDR
        RC      T_CNA, 0x1074                   // CNA_FC_CON2
        RC      T_CNA, 0x1078, 0x000f000f       // CNA_DMA_CON0: bursts of 16
        RC      T_CNA, 0x107c, 0x04             // CNA_DMA_CON1: line stride
        RC      T_CNA, 0x1080                   // CNA_DMA_CON2
        RC      T_CNA, 0x1084                   // CNA_FC_DATA_SIZE0
        RC      T_CNA, 0x1088                   // CNA_FC_DATA_SIZE1
        RC      T_CNA, 0x1100                   // CNA_DCOMP_CTRL
        RC      T_CNA, 0x1104                   // CNA_DCOMP_REGNUM
        RC      T_CNA, 0x1110                   // CNA_DCOMP_ADDR0
        .irp    r, 0x1140, 0x1144, 0x1148, 0x114c, 0x1150, 0x1154, 0x1158, 0x115c, 0x1160, 0x1164, 0x1168, 0x116c, 0x1170, 0x1174, 0x1178, 0x117c
        RC      T_CNA, \r                       // CNA_DCOMP_AMOUNT0..15
        .endr
        RC      T_CNA, 0x1180                   // CNA_CVT_CON5
        RC      T_CNA, 0x1184                   // CNA_PAD_CON1
        RC      T_CORE, 0x3010, 0x201           // CORE_MISC_CFG: fp16 processing
        RC      T_CORE, 0x3014                  // CORE_DATAOUT_SIZE_0
        RC      T_CORE, 0x3018                  // CORE_DATAOUT_SIZE_1
        RC      T_CORE, 0x301c                  // CORE_CLIP_TRUNCATE
        RC      T_CORE, 0x3030
        RC      T_DPU, 0x400c, 0x1e4            // DPU_FEATURE_MODE_CFG: burst 16, out mode 2
        RC      T_DPU, 0x4010, 0xa8000002       // DPU_DATA_FORMAT: fp32 out, fp16 in
        RC      T_DPU, 0x4014                   // DPU_OFFSET_PEND
        RC      T_DPU, 0x4020                   // DPU_DST_BASE_ADDR
        RC      T_DPU, 0x4024                   // DPU_DST_SURF_STRIDE
        RC      T_DPU, 0x4030                   // DPU_DATA_CUBE_WIDTH: 1
        RC      T_DPU, 0x4034                   // DPU_DATA_CUBE_HEIGHT
        RC      T_DPU, 0x4038                   // DPU_DATA_CUBE_NOTCH_ADDR
        RC      T_DPU, 0x403c                   // DPU_DATA_CUBE_CHANNEL
        RC      T_DPU, 0x4040, 0x53             // DPU_BS_CFG: bias / scale bypassed
        RC      T_DPU, 0x4044                   // DPU_BS_ALU_CFG
        RC      T_DPU, 0x4048                   // DPU_BS_MUL_CFG
        RC      T_DPU, 0x404c                   // DPU_BS_RELUX_CMP_VALUE
        RC      T_DPU, 0x4050, 0x36e            // DPU_BS_OW_CFG: fp32 elements
        RC      T_DPU, 0x4054                   // DPU_BS_OW_OP
        RC      T_DPU, 0x4058                   // DPU_WDMA_SIZE_0
        RC      T_DPU, 0x405c                   // DPU_WDMA_SIZE_1
        RC      T_DPU, 0x4060, 0x53             // DPU_BN_CFG: bypassed
        RC      T_DPU, 0x4064                   // DPU_BN_ALU_CFG
        RC      T_DPU, 0x4068                   // DPU_BN_MUL_CFG
        RC      T_DPU, 0x406c                   // DPU_BN_RELUX_CMP_VALUE
        RC      T_DPU, 0x4070, 0x383            // DPU_EW_CFG: bypassed
        RC      T_DPU, 0x4074                   // DPU_EW_CVT_OFFSET_VALUE
        RC      T_DPU, 0x4078, 0x01             // DPU_EW_CVT_SCALE_VALUE
        RC      T_DPU, 0x407c                   // DPU_EW_RELUX_CMP_VALUE
        RC      T_DPU, 0x4080                   // DPU_OUT_CVT_OFFSET
        RC      T_DPU, 0x4084, 0x01             // DPU_OUT_CVT_SCALE: 1, fp32 kept
        RC      T_DPU, 0x4088                   // DPU_OUT_CVT_SHIFT
        .irp    r, 0x4090, 0x4094, 0x4098, 0x409c, 0x40a0, 0x40a4, 0x40a8, 0x40ac
        RC      T_DPU, \r                       // DPU_EW_OP_VALUE_0..7
        .endr
        RC      T_DPU, 0x40c0                   // DPU_SURFACE_ADD
        RC      T_DPU, 0x40c4
        .irp    r, 0x4100, 0x4104, 0x4108, 0x410c, 0x4110, 0x4114, 0x4118, 0x411c, 0x4120, 0x4124, 0x4128, 0x412c
        RC      T_DPU, \r                       // DPU_LUT_*: unused
        .endr
        .quad   0                               // 104: PC_BASE_ADDRESS of a next task
        RC      T_PC, 0x0014                    // 105: PC_REGISTER_AMOUNTS of it
        .quad   0x0041000000000000              // 106: required before the enable
        .quad   (0x0081 << 48) | (0x0d << 16) | 0x0008  // 107: PC_OPERATION_ENABLE
npu_template_end:
        .if     (npu_template_end - npu_template) != NPU_TASK_OPS * 8
        .error  "npu_template: wrong number of ops"
        .endif

msg_npu_on:  .asciz "[asm-llm] npu    : prompt matmuls on the NPU (fp16), weights "
msg_npu_mb:  .asciz " MiB in "
msg_npu_ms:  .asciz " ms\n"
msg_npu_off: .asciz "[asm-llm] npu    : off ("
msg_npu_why1: .asciz "no rknpu device)\n"
msg_npu_why2: .asciz "Qwen3 with Q8_0 projections only)\n"
msg_npu_why3: .asciz "driver buffers)\n"

        .data
npu_path: .asciz "/dev/dri/renderD128"

        .bss
        .balign 64
npu_bufs:  .skip 4 * NB_SZ
npu_wbufs: .skip MAX_LAYERS * NB_SZ      // weights, one buffer per layer
        .balign 8
npu_kinds: .skip 4 * NK_SZ
npu_fd:    .skip 8
npk:       .skip 40                     // input of the pass: rows, stride (npu_pack_rows),
                                        // K, Mt, input buffer
npu_up:    .skip 40                     // outputs of the last matmul: buffer, Mt, N, parts,
                                        // bytes of a part's copy
npu_st:    .skip 64                     // the pass (npu_mm_in): matmul, B, tiles, Mt,
                                        // parts, K', bytes of a part's outputs, m
npu_cmj:   .skip 24                     // npu_cm: start, end, op
npu_cv:    .skip 40                     // conversion job: Q8_0 rows, K, fp16 block, N, K'
g_npu_on:  .skip 8                      // the NPU takes the prompt's matmuls
fb_npu:    .skip 8                      // this prompt pass runs them on the NPU
        .ifdef NPU_PROF
npu_prof:  .skip 4 * 48
npu_profc: .skip 9 * 8
        .endif
