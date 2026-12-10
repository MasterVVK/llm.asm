// ============================================================================
// npu.s — the RK3588 NPU for the batched prompt (AArch64, zero libc)
//
// With --npu the four matmuls of a prompt pass (fused Q/K/V, O, fused gate/up,
// down) run on the three cores of the NPU in fp16: Y[B, N] = X[B, K] · W[N, K]^T
// with fp32 sums and fp16 outputs, through the vendor rknpu driver (DRM
// render node, ioctls of the vendor kernel 6.1). Generation stays on the CPU.
//
// - Weights: the Q8_0, Q4_0 or Q4_K projections become fp16 once, at start,
//   in the layout of the convolution unit: groups of 16 output rows; in a
//   group, for each block of 32 input channels, the 16 rows of 32 fp16 values
//   (1 KiB). One buffer per layer. The NPU addresses 32 bits, a little under
//   4 GiB per IOMMU domain: the layers fill the domains in order (Qwen3-4B:
//   three), each domain has its own buffers of a pass, and a job names the
//   domain of its layer (the driver switches). Domain 0 takes its layers from
//   the system dma-heap when it opens (root): large blocks of pages, which the
//   IOMMU maps quickly, at addresses aligned to the buffer rounded up to a
//   power of two. The other domains (an imported buffer is unmapped in domain
//   0) take the driver's pages at unaligned addresses: the IOMMU maps those
//   one page at a time, so a layer of Qwen3-4B takes about 0.1 s.
// - A pass of B tokens is cut into tiles of Mt tokens: the fp16 features of a
//   tile stay in the data banks of the convolution buffer (12 banks of
//   32 KiB) while the weights stream through the other banks, one group of
//   16 rows (32 K bytes) at a time, so each tile reads all the weights. Where
//   that leaves fewer than 128 tokens per tile (half a pass of 256), K is
//   split in 2, 4, 8 or 16 parts (npu_kind), and the DPU of each part after
//   the first adds the outputs so far, read back by its RDMA, to its sums
//   before it writes them over them (npu_task): one copy of the outputs, as
//   without parts. The features of a tile and its outputs are 8 fp16
//   channels per 16 bytes, one plane of Mt rows per 8 channels: half the
//   bytes of fp32 outputs, which the NPU writes and the threads read. The
//   largest outputs, 8100-14500 in Qwen3-0.6B to 4B whatever the prompt, are
//   those of down in the first layers; one beyond 65504 becomes inf, and then
//   main.s runs the prompt again on the CPU.
// - The N outputs are split in three parts at multiples of 32, one per core;
//   each core runs its tasks as one chain (each task's register list ends with
//   the address and size of the next one), and one SUBMIT ioctl starts the
//   three chains and returns when all are done. A helper thread makes that
//   blocking call (npu_kick), so the pool works meanwhile: a pass of 32 tokens
//   or more runs as two halves in two slots (buffers, register lists, state),
//   the NPU on a matmul of one while the threads run a CPU step of the other
//   (transformer.s, .Lfb_pipe).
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
        .equ DRM_IOC_VERSION,   0xc0406400      // drm_version, 64
        .equ DRM_IOC_PRIME_FD_TO_HANDLE, 0xc00c642e // drm_prime_handle, 12
        .equ NPU_IOC_HEAP_ALLOC, 0xc0184800     // dma_heap_allocation_data, 24

        .equ NPU_MEM_PAGES,     0x403           // NON_CONTIGUOUS | CACHEABLE |
                                                // IOMMU_LIMIT_IOVA_ALIGNMENT
        .equ NPU_MEM_UNCACHED,  0               // contiguous, mapped uncached
        .equ NPU_MEM_KMAP,      8               // and mapped in the kernel (task table)
        .equ NPU_JOB_FLAGS,     5               // PC mode | ping-pong (blocking)
        .equ NPU_TASK_OPS,      126             // 64-bit ops of a task's register list
        .equ NPU_TASK_BODY,     122             // without the 4 ops of the PC tail
        .equ NPU_TASK_STRIDE,   1024            // bytes between register lists
        .equ NPU_CHAIN_AMOUNT,  62              // (body + 4 + 1) / 2 - 1, as the driver
                                                // sets it for the first task
        .equ NPU_OP_EW_CFG,     75              // ops of the template: DPU_EW_CFG,
        .equ NPU_OP_RDMA,       104             // the 18 of the DPU RDMA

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
        .equ NB_DSZ,    160                     // the four of an IOMMU domain
        .equ NPU_MAX_DOM, 16                    // domains of the driver
        .equ NPU_DOM_MIB, 4032                  // device addresses of a domain
                                                // (21 buffers of 192 MiB fit)
        .equ NPU_MEM_SPARE, 1024                // MiB left to the system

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
        .equ NPU_GOOD_TILE, 128                 // K is split until a tile has this many
                                                // tokens: half a pass in one tile
        .equ NPU_GOOD_TILE_A55, 64              // the same with only A55 in the pool

        // targets of the register list ops (block | 1)
        .equ T_PC,      0x0101
        .equ T_CNA,     0x0201
        .equ T_CORE,    0x0801
        .equ T_DPU,     0x1001
        .equ T_RDMA,    0x2001                  // DPU RDMA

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
        .global npu_mm_submit, npu_mm_wait, npu_mm_post, npu_use, npu_hok, npu_pipe_ok
        .global npu_finite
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

// int npu_alloc(uint64 size x0, uint32 flags x1, desc *d x2, uint32 domain x3)
// -> 0, else an error: a driver buffer in an IOMMU domain, mapped into the
// process, its device address < 4 GiB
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
        str     w3, [sp, #88]           // iommu_domain_id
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

// int npu_heap_alloc(uint64 size x0, desc *d x1) -> 0, else an error: a
// buffer of the system dma-heap (pages in large blocks, so the IOMMU maps it
// quickly), imported into the driver in its current IOMMU domain, mapped
// into the process (cacheable), its device address < 4 GiB
npu_heap_alloc:
        stp     x29, x30, [sp, #-128]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        str     x19, [sp, #48]          // struct dma_heap_allocation_data: len,
        ldr     x9, =O_RDWR_CLOEXEC     // fd, fd_flags, heap_flags
        stp     wzr, w9, [sp, #56]
        str     xzr, [sp, #64]
        ADR_L   x9, npu_heap_fd
        ldr     x0, [x9]
        ldr     x1, =NPU_IOC_HEAP_ALLOC
        add     x2, sp, #48
        SYSCALL SYS_ioctl
        cbnz    x0, 9f
        ldr     w21, [sp, #56]          // the dma-buf
        stp     wzr, wzr, [sp, #72]     // struct drm_prime_handle: handle, flags, fd
        str     w21, [sp, #80]
        ADR_L   x9, npu_fd
        ldr     x0, [x9]
        ldr     x1, =DRM_IOC_PRIME_FD_TO_HANDLE
        add     x2, sp, #72
        SYSCALL SYS_ioctl
        cbnz    x0, 8f
        ldr     w22, [sp, #72]          // handle
        add     x2, sp, #80             // MEM_CREATE of the handle: its addresses
        stp     xzr, xzr, [x2]
        stp     xzr, xzr, [x2, #16]
        stp     xzr, xzr, [x2, #32]
        str     w22, [x2]
        ADR_L   x9, npu_fd
        ldr     x0, [x9]
        ldr     x1, =NPU_IOC_MEM_CREATE
        SYSCALL SYS_ioctl
        cbnz    x0, 8f
        ldr     x9, [sp, #96]
        str     x9, [x20, #NB_OBJ]
        ldr     x9, [sp, #104]
        str     x9, [x20, #NB_DMA]
        str     x19, [x20, #NB_SIZE]
        str     x22, [x20, #NB_HANDLE]
        add     x9, x9, x19
        mov     x10, #1
        lsl     x10, x10, #32
        cmp     x9, x10
        mov     x0, #-1
        b.hi    8f
        mov     x0, #0
        mov     x1, x19
        mov     x2, #PROT_RW
        mov     x3, #MAP_SHARED
        mov     x4, x21
        mov     x5, #0
        SYSCALL SYS_mmap
        cmn     x0, #4096
        b.hi    8f
        str     x0, [x20, #NB_PTR]
        mov     x0, #0
8:      mov     x19, x0                 // the mapping and the import keep the
        mov     x0, x21                 // dma-buf
        bl      sys_close
        mov     x0, x19
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #128
        ret

// int npu_kind(entry x0, uint64 K x1, uint64 N x2, uint64 proj x3, uint64 tile
// x4) -> 0, or 1 when the sizes do not fit. N in three parts at multiples of
// 32, one per core. K in s = 1, 2, 4, 8 or 16 parts of K' = K / s channels
// (each part adds its sums to the outputs of those before it, npu_task), the
// fewest that give a tile of the given tokens: a tile's fp16 features fill the
// data banks, the 12 banks of 32 KiB but the weight banks (each pass over the
// weights serves one tile, so small tiles make the NPU wait for memory, while
// each part adds work). The weights stream through their banks as a ring, one
// group of 16 rows of K' at a time, e = K' / 32 KiB: with w banks a task hangs
// unless e <= 32 (w - 1), or the e - 32 (w - 1) KiB of the group in its last
// bank divide 32 (1, 2, 4, 8, 16 or 32 KiB; about 200 shapes on the hardware).
// w is the fewest banks that allow it, and npu_task gives the weights all
// banks a tile leaves, never fewer.
npu_kind:
        mov     x12, x4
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
        lsr     x10, x9, #5             // e: KiB of 16 weight rows of K' fp16
        add     x4, x10, #31
        lsr     x4, x4, #5              // weight banks w: at least the group,
        sub     x11, x4, #1
        sub     x11, x10, x11, lsl #5   // whose KiB in its last bank must
        sub     x10, x11, #1            // divide the bank's 32, or one bank
        tst     x11, x10                // more (the weight banks hang the NPU
        cinc    x4, x4, ne              // otherwise, results/npu-prompt.txt)
        mov     x5, #0
        mov     x6, #12
        subs    x6, x6, x4
        b.le    2f
        lsl     x5, x6, #14             // data banks * 32768 / 2 bytes
        udiv    x5, x5, x9
        and     x5, x5, #~3             // Mt
        cmp     x5, x12
        b.hs    4f
2:      cmp     x8, #16                 // the most parts: take what fits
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

// int npu_init(uint64 B x0) -> 0 when the NPU takes the batched prompt's
// matmuls, else 1 (no rknpu device), 2 (not Qwen3, or sizes the tiles do not
// fit), 3 (driver buffers) or 4 (the fp16 weights and NPU_MEM_SPARE exceed the
// available memory). B: the tokens of the prompt's largest pass; K is split
// for tiles of NPU_GOOD_TILE tokens, or of B where that is fewer (a short
// prompt fits one tile anyway, and the parts only add work), or of its first
// half where the pass runs as two halves. With only A55 cores in the pool the
// memory clock stays low (the DDR governor), and the NPU's reads of the
// parts' sums cost more there than a second pass over the weights: tiles of
// NPU_GOOD_TILE_A55. Prints the outcome. After model_init and tp_init: the
// fp16 weights are made by the thread pool.
npu_init:
        stp     x29, x30, [sp, #-112]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADR_L   x9, tp_big_count        // A76 cores in the pool
        ldr     x9, [x9]
        cmp     x9, #0
        mov     x9, #NPU_GOOD_TILE
        mov     x10, #NPU_GOOD_TILE_A55
        csel    x9, x9, x10, ne
        add     x22, x0, #3
        and     x22, x22, #~3
        cmp     x22, x9
        csel    x22, x22, x9, lo        // x22 = tokens of a tile (npu_kind)
        str     x0, [sp, #96]           // B
        ADR_L   x19, g_ctx
        mov     x0, #2
        ldr     x1, [x19, #CTX_IS_LFM2]
        cbnz    x1, .Lni_fail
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
.Lni_kinds:
        mov     x0, x20                 // fused Q/K/V: K = dim
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_Q_DIM]
        ldr     x3, [x19, #CTX_KV_DIM]
        add     x2, x2, x3, lsl #1
        mov     x3, #0
        mov     x4, x22
        bl      npu_kind
        mov     x21, x0
        add     x0, x20, #NK_SZ         // O: K = q_dim
        ldr     x1, [x19, #CTX_Q_DIM]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #3
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        add     x0, x20, #(2 * NK_SZ)   // fused gate/up
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_HIDDEN_DIM]
        lsl     x2, x2, #1
        mov     x3, #4
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        add     x0, x20, #(3 * NK_SZ)   // down: K = hidden_dim
        ldr     x1, [x19, #CTX_HIDDEN_DIM]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #6
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        mov     x0, #2
        cbnz    x21, .Lni_fail
        ldr     x0, [sp, #96]           // a pass that runs as two halves
        cmp     x0, #(2 * NPU_MIN_B)    // (transformer.s: npu_pipe_ok with
        b.lo    .Lni_tiled              // these tiles) needs tiles of its
        bl      npu_pipe_ok             // first half only: K split for those,
        cbz     x0, .Lni_tiled          // in fewer parts
        ldr     x0, [sp, #96]
        add     x0, x0, #1
        lsr     x0, x0, #1
        add     x0, x0, #3
        and     x0, x0, #~3             // n0
        cmp     x0, x22
        b.hs    .Lni_tiled
        mov     x22, x0
        b       .Lni_kinds
.Lni_tiled:
        // a layer's block of weights; for a pass of NPU_BATCH tokens the most
        // input bytes, output bytes and tasks of the four matmuls
        mov     x21, #0                 // offset of the matmul in the block
        mov     x26, #0                 // matmul
1:      mov     x9, #NK_SZ
        madd    x9, x26, x9, x20
        str     x21, [x9, #NK_KOFF]
        ldp     x1, x2, [x9, #NK_K]
        mul     x3, x1, x2
        add     x21, x21, x3, lsl #1
        add     x26, x26, #1
        cmp     x26, #4
        b.lo    1b
        // buffers: per IOMMU domain those of a pass in two slots (NPU_BATCH
        // tokens, and NPU_BATCH / 2 for the second half of a pipelined pass);
        // the layers' weights fill the domains in order. First the memory:
        // the weights are pinned
        mov     x0, #NPU_BATCH
        ADR_L   x1, npu_io
        bl      npu_sizes
        mov     x0, #(NPU_BATCH / 2)
        ADR_L   x1, npu_io + 32
        bl      npu_sizes
        ldr     x0, [x19, #CTX_N_LAYERS]
        mul     x28, x0, x21            // weight bytes
        bl      npu_mem_avail
        cbz     x0, 1f                  // unknown: no check
        mov     x1, #NPU_MEM_SPARE
        add     x1, x28, x1, lsl #20
        cmp     x1, x0
        mov     x0, #4
        b.hi    .Lni_fail
1:      bl      sys_clock_ns
        mov     x27, x0
        mov     x9, #NPU_DOM_MIB        // layers per domain: the driver's
        lsl     x9, x9, #20             // buffers are unaligned, so the domain's
        ADR_L   x10, npu_io             // addresses but those of the pass
        ldp     x11, x12, [x10]         // buffers of the two slots
        sub     x9, x9, x11
        sub     x9, x9, x12
        ldp     x11, x12, [x10, #32]
        sub     x9, x9, x11
        sub     x9, x9, x12
        udiv    x26, x9, x21            // x26 = layers per domain
        .ifdef NPU_DOM_LAYERS           // (test builds: fewer layers per domain)
        mov     x9, #NPU_DOM_LAYERS
        cmp     x26, x9
        csel    x26, x9, x26, hi
        .endif
        cbz     x26, .Lni_buf
        // domain 0 from the system dma-heap (root) when it opens: its pages
        // come in large blocks, which the IOMMU maps far faster than the
        // driver's single pages; an imported buffer is mapped in the current
        // domain but unmapped in domain 0 (the driver), so only domain 0.
        // Its addresses are aligned to the size rounded up to a power of two:
        // 2^(32 - log2 of that) slots but the top one (the pass buffers) and
        // the bottom one (address 0)
        ADR_L   x1, npu_heap_path
        mov     x0, #AT_FDCWD
        ldr     x2, =O_RDWR_CLOEXEC
        mov     x3, #0
        SYSCALL SYS_openat
        ADR_L   x9, npu_heap_fd
        str     x0, [x9]
        mov     x22, x26                // x22 = layers in domain 0
        tbnz    x0, #63, 12f
        sub     x9, x21, #1
        clz     x9, x9
        sub     x9, x9, #32
        cmp     x9, #2
        b.lt    11f
        mov     x22, #1
        lsl     x22, x22, x9
        sub     x22, x22, #2
        .ifdef NPU_DOM_LAYERS
        mov     x9, #NPU_DOM_LAYERS
        cmp     x22, x9
        csel    x22, x9, x22, hi
        .endif
        b       12f
11:     bl      npu_heap_close          // a layer of 1 GiB or more: no heap
12:
        ldr     x25, [x19, #CTX_N_LAYERS] // x25 = pending layers, in order
        ADR_L   x9, npu_wa_list
        mov     x10, #0
2:      strb    w10, [x9, x10]
        add     x10, x10, #1
        cmp     x10, x25
        b.lo    2b
        mov     x24, #0                 // domain
3:      cmp     x24, #NPU_MAX_DOM
        b.hs    .Lni_buf
        mov     x0, x24
        bl      npu_dom_open
        cbnz    x0, .Lni_buf
        cmp     x24, #0                 // the domain's layers, by the threads
        csel    x23, x22, x26, eq
        cmp     x25, x23
        csel    x23, x25, x23, ls
        ADR_L   x9, npu_wa
        stp     x24, x21, [x9]
        ADR_L   x0, npu_walloc_item
        mov     x1, x23
        bl      tp_for
        bl      npu_heap_close          // the other domains: the driver's pages
        ADR_L   x9, npu_wa_list         // those the driver refused stay
        ADR_L   x10, npu_ldom           // pending, in order
        mov     x11, #0                 // read
        mov     x12, #0                 // write
        mov     x13, #0                 // allocated in this domain
4:      cmp     x11, x25
        b.hs    6f
        ldrb    w14, [x9, x11]
        cmp     x11, x23
        b.hs    5f                      // not tried yet
        ldrb    w15, [x10, x14]
        cmp     w15, #0xff
        b.eq    5f
        add     x13, x13, #1
        b       7f
5:      strb    w14, [x9, x12]
        add     x12, x12, #1
7:      add     x11, x11, #1
        b       4b
6:      cbz     x13, .Lni_buf           // not even one layer in a new domain
        mov     x25, x12
        add     x24, x24, #1
        cbnz    x25, 3b
        ADR_L   x9, npu_ndom
        str     x24, [x9]
        // fp16 weights: every layer, every matmul, one item per 16 rows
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
        ldr     x4, [x9, x3, lsl #3]
        add     x1, x1, x4              // its rows in the file
        ADR_L   x9, g_wt
        ldr     w5, [x9, x3, lsl #2]    // their type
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
        stp     x3, x5, [x9, #32]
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
        ldr     x0, [x0, #NB_PTR]
        mov     x1, x21
        mov     x2, #0                  // clean
        bl      npu_cm
        add     x22, x22, #1
        b       2b
4:      bl      sys_clock_ns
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
        ADR_L   x9, npu_ndom
        ldr     x22, [x9]
        cmp     x22, #2
        b.lo    41f
        mov     x0, #2
        ADR_L   x1, msg_npu_dom1
        bl      write_cstr
        mov     x0, #2
        mov     x1, x22
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_npu_dom2
        bl      write_cstr
41:     mov     x0, #2
        ADR_L   x1, msg_npu_in
        bl      write_cstr
        ucvtf   d0, x27
        ldr     d1, =0x412e848000000000 // 1e6
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, msg_npu_ms
        bl      write_cstr
        bl      npu_helper_start
        ADR_L   x9, g_npu_on
        mov     x0, #1
        str     x0, [x9]
        mov     x0, #0
        b       .Lni_ret
.Lni_buf:
        mov     x0, #3
.Lni_fail:
        mov     x19, x0
        bl      npu_release
        mov     x0, #2
        ADR_L   x1, msg_npu_off
        bl      write_cstr
        ADR_L   x1, msg_npu_why1
        cmp     x19, #2
        b.lo    1f
        ADR_L   x1, msg_npu_why2
        b.eq    1f
        ADR_L   x1, msg_npu_why3
        cmp     x19, #3
        b.eq    1f
        ADR_L   x1, msg_npu_why4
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

// void npu_sizes(uint64 B x0, uint64 *io x1): the bytes of the buffers of a
// pass of B tokens, for the four matmuls the most: input, outputs, register
// lists, task table. Leaf.
npu_sizes:
        ADR_L   x9, npu_kinds
        mov     x2, #0                  // input bytes
        mov     x3, #0                  // output bytes
        mov     x4, #0                  // tasks
        mov     x5, #4
1:      ldp     x10, x11, [x9, #NK_K]   // K, N
        ldr     x12, [x9, #NK_MT]
        ldr     x13, [x9, #NK_SPLIT]
        add     x14, x0, x12
        sub     x14, x14, #1
        udiv    x14, x14, x12           // tiles
        add     x15, x0, x14, lsl #2    // rows with the padding of the tiles
        mul     x16, x15, x10
        lsl     x16, x16, #1
        cmp     x16, x2
        csel    x2, x16, x2, hi
        mul     x16, x15, x11
        lsl     x16, x16, #1
        cmp     x16, x3
        csel    x3, x16, x3, hi
        mul     x16, x14, x13
        add     x16, x16, x16, lsl #1   // three cores
        cmp     x16, x4
        csel    x4, x16, x4, hi
        add     x9, x9, #NK_SZ
        subs    x5, x5, #1
        b.ne    1b
        lsl     x10, x4, #10            // register lists: NPU_TASK_STRIDE
        mov     x11, #40                // task table: struct rknpu_task
        mul     x11, x11, x4
        add     x11, x11, #64
        stp     x2, x3, [x1]
        stp     x10, x11, [x1, #16]
        ret

// int npu_dom_open(uint64 d x0) -> 0, else an error: the buffers of a pass
// in both slots (sizes in npu_io) in IOMMU domain d, at npu_bufs +
// (2 d + slot) * NB_DSZ
npu_dom_open:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        ADR_L   x20, npu_bufs
        mov     x9, #(2 * NB_DSZ)
        madd    x20, x19, x9, x20
        ADR_L   x21, npu_io
        mov     x22, #0                 // NB_IN, NB_OUT, NB_RC, NB_TASK of slot
1:      ldr     x0, [x21, x22, lsl #3]  // 0, then of slot 1
        mov     x1, #NPU_MEM_PAGES
        and     x9, x22, #3
        cmp     x9, #2
        mov     x9, #NPU_MEM_UNCACHED
        csel    x1, x9, x1, eq
        mov     x9, #NPU_MEM_KMAP
        csel    x1, x9, x1, hi
        mov     x9, #NB_SZ
        madd    x2, x22, x9, x20
        mov     x3, x19
        bl      npu_alloc
        cbnz    x0, 9f
        add     x22, x22, #1
        cmp     x22, #8
        b.lo    1b
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void npu_walloc_item(uint64 i x0): the weight buffer of pending layer i
// (npu_wa_list) in IOMMU domain npu_wa (domain, bytes): from the dma-heap
// when it is open (the domain is the current one), else from the driver;
// npu_ldom of the layer is the domain, or 0xff when that failed
npu_walloc_item:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, npu_wa_list
        ldrb    w19, [x9, x0]           // layer
        ADR_L   x9, npu_wa
        ldp     x20, x0, [x9]           // domain, bytes
        ADR_L   x2, npu_wbufs
        mov     x9, #NB_SZ
        madd    x2, x19, x9, x2
        ADR_L   x9, npu_heap_fd
        ldr     x9, [x9]
        tbnz    x9, #63, 1f
        mov     x1, x2
        bl      npu_heap_alloc
        b       2f
1:      mov     x1, #NPU_MEM_PAGES
        mov     x3, x20
        bl      npu_alloc
2:      cmp     x0, #0
        mov     x9, #0xff
        csel    x20, x20, x9, eq
        ADR_L   x9, npu_ldom
        strb    w20, [x9, x19]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void npu_release(void): after a failed npu_init, the buffers unmapped and
// the device closed (which frees them)
npu_release:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, npu_bufs           // npu_wbufs follows it
        mov     x20, #(NPU_MAX_DOM * 8 + MAX_LAYERS)
1:      ldr     x0, [x19, #NB_PTR]
        cbz     x0, 2f
        ldr     x1, [x19, #NB_SIZE]
        bl      sys_munmap
        str     xzr, [x19, #NB_PTR]
2:      add     x19, x19, #NB_SZ
        subs    x20, x20, #1
        b.ne    1b
        ADR_L   x19, npu_fd
        ldr     x0, [x19]
        cbz     x0, 3f
        bl      sys_close
        str     xzr, [x19]
3:      bl      npu_heap_close
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void npu_heap_close(void): the dma-heap closed, if open (its buffers stay)
npu_heap_close:
        ADR_L   x9, npu_heap_fd
        ldr     x0, [x9]
        tbnz    x0, #63, 1f
        mov     x10, #-1
        str     x10, [x9]
        b       sys_close
1:      ret

// uint64 npu_mem_avail(void) -> MemAvailable of /proc/meminfo in bytes, 0
// when it cannot be read
npu_mem_avail:
        sub     sp, sp, #560
        stp     x29, x30, [sp]
        stp     x19, x20, [sp, #16]
        mov     x20, #0
        ADR_L   x0, npu_meminfo
        bl      sys_open_ro
        tbnz    x0, #63, 9f
        mov     x19, x0
        add     x1, sp, #32
        mov     x2, #511
        bl      sys_read_all
        add     x9, sp, #32
        strb    wzr, [x9, x0]           // a NUL after the text
        mov     x20, x0
        mov     x0, x19
        bl      sys_close
        add     x9, sp, #32             // "MemAvail" as a little-endian word
        ldr     x11, =0x6c696176416d654d
        mov     x10, #0
1:      add     x12, x10, #16
        cmp     x12, x20
        b.hs    8f
        ldr     x12, [x9, x10]
        cmp     x12, x11
        b.eq    2f
        add     x10, x10, #1
        b       1b
2:      add     x0, x9, x10
        add     x0, x0, #13             // past "MemAvailable:"
3:      ldrb    w1, [x0]
        cmp     w1, #' '
        b.ne    4f
        add     x0, x0, #1
        b       3b
4:      bl      parse_u64
        lsl     x20, x0, #10            // kB
        b       9f
8:      mov     x20, #0
9:      mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp]
        add     sp, sp, #560
        ret

// void npu_conv_item(uint64 g x0): rows 16 g .. 16 g + 15 of the matmul in
// npu_cv into fp16 group g of each part of K' channels: part j at
// j * N * K' * 2, in it row 16 g + r at 16 g * K' * 2 + 64 r, block b of 32
// channels at 1024 b. Q8_0 rows (K int8, then K / 32 fp16 scales): the
// products q * scale are rounded once to fp16 (FP16 SCVTF and FMUL), as an
// fp32 product rounded to fp16 would be. Q4_0 / Q4_K: npu_conv_q4.
npu_conv_item:
        ADR_L   x9, npu_cv
        ldp     x1, x2, [x9]            // rows, K
        ldp     x3, x15, [x9, #16]      // fp16 block, N
        ldp     x16, x9, [x9, #32]      // K', weight type
        cbnz    x9, npu_conv_q4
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

// npu_conv_q4: npu_conv_item for Q4_0 (x9 = 1) and Q4_K (x9 = 2) rows of
// K / 2 packed bytes (byte i of group g of 32: weight 64 g + i in its low,
// 64 g + 32 + i in its high nibble), then K / 16 bytes: Q4_0 one fp16 scale
// per 32 weights, w = (c - 8) * d, rounded once to fp16 as Q8_0; Q4_K one
// 16-byte header per 256 (fp16 d, fp16 dmin, 8 bytes of the low bits of sc_j
// and m_j, a word of their high bits: scripts/export_weights.py),
// w = d * sc_j * q - dmin * m_j in fp32 (exact products), rounded once to
// fp16. Registers as npu_conv_item; one block of 32 weights at a time.
npu_conv_q4:
        stp     x19, x20, [sp, #-32]!
        stp     x21, x22, [sp, #16]
        lsr     x4, x2, #1
        add     x4, x4, x2, lsr #4      // row stride
        lsl     x5, x0, #4
        madd    x1, x5, x4, x1          // row 16 g
        mul     x5, x5, x16
        add     x3, x3, x5, lsl #1      // group g of part 0
        mul     x15, x15, x16
        lsl     x15, x15, #1            // bytes of a part
        lsr     x17, x16, #5            // blocks of a part
        udiv    x10, x2, x16            // parts
        movi    v7.16b, #0x0F
        movi    v31.16b, #8
        mov     x6, #0                  // row r of the group
1:      madd    x12, x6, x4, x1         // its packed bytes
        add     x13, x12, x2, lsr #1    // its scales or headers
        add     x8, x3, x6, lsl #6      // its 64 bytes in block 0 of part 0
        mov     x11, #0                 // block b of the row
        mov     x5, x10                 // parts left
2:      mov     x14, x8
        mov     x7, x17
3:      lsr     x0, x11, #1             // packed group b / 2
        add     x0, x12, x0, lsl #5
        ldp     q0, q1, [x0]
        tbnz    x11, #0, 4f
        and     v0.16b, v0.16b, v7.16b  // even block: the low nibbles
        and     v1.16b, v1.16b, v7.16b
        b       5f
4:      ushr    v0.16b, v0.16b, #4      // odd block: the high nibbles
        ushr    v1.16b, v1.16b, #4
5:      cmp     x9, #2
        b.eq    6f
        ldr     h6, [x13, x11, lsl #1]  // Q4_0: d
        sub     v0.16b, v0.16b, v31.16b // c - 8
        sub     v1.16b, v1.16b, v31.16b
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
        b       7f
6:      lsr     x19, x11, #3            // Q4_K: header of super-block b / 8,
        add     x19, x13, x19, lsl #4   // sub-block j = b % 8
        and     x20, x11, #7
        add     x0, x19, x20
        ldrb    w21, [x0, #4]           // (sc_j & 15) | (m_j & 15) << 4
        ldr     w22, [x19, #12]         // sc_j >> 4 at 2 j, m_j >> 4 at 16 + 2 j
        lsl     w20, w20, #1
        lsr     w22, w22, w20
        and     w0, w21, #15
        ubfiz   w20, w22, #4, #2
        orr     w0, w0, w20             // sc_j
        lsr     w21, w21, #4
        ubfx    w20, w22, #16, #2
        orr     w21, w21, w20, lsl #4   // m_j
        ldr     h16, [x19]
        ldr     h17, [x19, #2]
        fcvt    s16, h16
        fcvt    s17, h17
        ucvtf   s18, w0
        ucvtf   s19, w21
        fmul    s18, s18, s16           // S = d * sc_j
        fmul    s19, s19, s17           // M = dmin * m_j
        dup     v19.4s, v19.s[0]
        uxtl    v2.8h, v0.8b
        uxtl2   v3.8h, v0.16b
        uxtl    v4.8h, v1.8b
        uxtl2   v5.8h, v1.16b
        uxtl    v20.4s, v2.4h
        uxtl2   v21.4s, v2.8h
        uxtl    v22.4s, v3.4h
        uxtl2   v23.4s, v3.8h
        uxtl    v24.4s, v4.4h
        uxtl2   v25.4s, v4.8h
        uxtl    v26.4s, v5.4h
        uxtl2   v27.4s, v5.8h
        .irp    v, v20, v21, v22, v23, v24, v25, v26, v27
        ucvtf   \v\().4s, \v\().4s
        fmul    \v\().4s, \v\().4s, v18.s[0]
        fsub    \v\().4s, \v\().4s, v19.4s
        .endr
        fcvtn   v2.4h, v20.4s
        fcvtn2  v2.8h, v21.4s
        fcvtn   v3.4h, v22.4s
        fcvtn2  v3.8h, v23.4s
        fcvtn   v4.4h, v24.4s
        fcvtn2  v4.8h, v25.4s
        fcvtn   v5.4h, v26.4s
        fcvtn2  v5.8h, v27.4s
7:      stp     q2, q3, [x14]
        stp     q4, q5, [x14, #32]
        add     x14, x14, #1024
        add     x11, x11, #1
        subs    x7, x7, #1
        b.ne    3b
        add     x8, x8, x15             // the next part
        subs    x5, x5, #1
        b.ne    2b
        add     x6, x6, #1
        cmp     x6, #16
        b.lo    1b
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #32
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
// uint64 add x4): channels 4 p0 .. 4 (p0 + np) - 1 (p0 and np even: fp16
// planes of 8 channels) of token t in the outputs of the last matmul
// (npu_up) into dst[0 .. 4 np) in fp32, or added to it (add = 1, as dst +
// output). The planes of a tile follow each other across the three cores'
// rows. Leaf.
npu_gather:
        ADR_L   x9, npu_up
        ldp     x5, x6, [x9]            // output buffer, Mt
        ldr     x7, [x9, #16]           // N
        udiv    x10, x0, x6             // tile
        msub    x11, x10, x6, x0        // row in the tile
        mul     x12, x6, x7
        mul     x12, x12, x10
        add     x5, x5, x12, lsl #1
        add     x5, x5, x11, lsl #4
        lsl     x12, x6, #4             // plane stride
        lsr     x1, x1, #1
        lsr     x2, x2, #1
        madd    x5, x1, x12, x5         // plane p0 / 2
1:      ldr     q2, [x5]
        fcvtl   v0.4s, v2.4h
        fcvtl2  v1.4s, v2.8h
        cbz     x4, 4f
        ldp     q3, q4, [x3]
        fadd    v0.4s, v3.4s, v0.4s
        fadd    v1.4s, v4.4s, v1.4s
4:      stp     q0, q1, [x3], #32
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
        ldr     x8, [x9, #16]           // N
        udiv    x11, x0, x7             // tile
        msub    x12, x11, x7, x0        // row in the tile (multiple of 4)
        mul     x13, x7, x8
        mul     x13, x13, x11
        add     x6, x6, x13, lsl #1
        add     x6, x6, x12, lsl #4
        lsl     x13, x7, #4             // plane stride
        lsr     x1, x1, #1
        lsr     x2, x2, #1
        madd    x6, x1, x13, x6         // plane p0 / 2, rows of the four tokens
        add     x11, x3, x4             // dst of tokens 1, 2, 3
        add     x12, x11, x4
        add     x14, x12, x4
1:      ld1     {v16.8h, v17.8h, v18.8h, v19.8h}, [x6]
        fcvtl   v0.4s, v16.4h
        fcvtl2  v1.4s, v16.8h
        fcvtl   v2.4s, v17.4h
        fcvtl2  v3.4s, v17.8h
        fcvtl   v4.4s, v18.4h
        fcvtl2  v5.4s, v18.8h
        fcvtl   v6.4s, v19.4h
        fcvtl2  v7.4s, v19.8h
        cbz     x5, 4f
        ldp     q20, q21, [x3]
        ldp     q22, q23, [x11]
        ldp     q24, q25, [x12]
        ldp     q26, q27, [x14]
        fadd    v0.4s, v20.4s, v0.4s
        fadd    v1.4s, v21.4s, v1.4s
        fadd    v2.4s, v22.4s, v2.4s
        fadd    v3.4s, v23.4s, v3.4s
        fadd    v4.4s, v24.4s, v4.4s
        fadd    v5.4s, v25.4s, v5.4s
        fadd    v6.4s, v26.4s, v6.4s
        fadd    v7.4s, v27.4s, v7.4s
4:      stp     q0, q1, [x3], #32
        stp     q2, q3, [x11], #32
        stp     q4, q5, [x12], #32
        stp     q6, q7, [x14], #32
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

// int npu_finite(const float *x x0, uint64 n x1) -> 1 when x[0 .. n) are all
// finite, else 0 (n a multiple of 4): the logits after a prompt on the NPU.
// Its fp16 outputs become inf beyond 65504 (the DPU rounds them so), and NaN
// downstream, which attention carries to the last token. Leaf.
npu_finite:
        movi    v2.4s, #0
        mvni    v3.4s, #0x80, lsl #24   // 0x7fffffff
        movi    v4.4s, #0x7f, lsl #24
        orr     v4.4s, #0x80, lsl #16   // 0x7f800000: inf
1:      ldr     q0, [x0], #16
        and     v0.16b, v0.16b, v3.16b
        cmhs    v0.4s, v0.4s, v4.4s     // |x| inf or NaN
        orr     v2.16b, v2.16b, v0.16b
        subs    x1, x1, #4
        b.hi    1b
        umaxv   s2, v2.4s
        fmov    w0, s2
        cmp     w0, #0
        cset    x0, eq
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
// uint32 in x4, uint32 w x5, uint32 out x6, uint64 ew x7): the register list
// of one task, fp16 features [Mt][K] at in, fp16 weights of N rows at w, fp16
// outputs at out, from the template with the fields of the sizes. With ew = 1
// the DPU adds the fp16 values at out (the sums of the parts of K before this
// one) to the task's sums before it rounds them to fp16 and writes them there:
// the EW unit's operand, read by the DPU RDMA, its MRDMA taking the even
// planes and its ERDMA the odd ones (one alone reads 16 channels per row).
// Leaf.
        .macro PATCH idx, r
        ldr     x16, [x0, #((\idx) * 8)]
        orr     x16, x16, \r, lsl #16
        str     x16, [x0, #((\idx) * 8)]
        .endm
        .macro SETOP idx, tgt, reg, val
        movz    x16, #\reg
        movk    x16, #((\val) & 0xffff), lsl #16
        movk    x16, #(((\val) >> 16) & 0xffff), lsl #32
        movk    x16, #\tgt, lsl #48
        str     x16, [x0, #((\idx) * 8)]
        .endm
npu_task:
        ADR_L   x9, npu_template
        mov     x10, x0
        mov     x11, #(NPU_TASK_OPS / 2)
1:      ldr     q0, [x9], #16
        str     q0, [x10], #16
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
        lsl     x9, x1, #5
        PATCH   90, x9                  // DPU_SURFACE_ADD: 2 Mt (fp16 outputs)
        sub     x9, x1, #1
        PATCH   NPU_OP_RDMA+2, x9       // RDMA_DATA_CUBE_HEIGHT: Mt - 1
        sub     x9, x3, #1
        PATCH   NPU_OP_RDMA+3, x9       // RDMA_DATA_CUBE_CHANNEL: N - 1
        cbz     x7, 9f
        SETOP   NPU_OP_EW_CFG, T_DPU, 0x4070, 0x908202c0 // DPU_EW_CFG: add the
                                        // operand (fp16, per element, from memory)
        PATCH   NPU_OP_RDMA+4, x6       // RDMA_SRC_BASE_ADDR: MRDMA, even planes
        add     x9, x6, x1, lsl #4
        PATCH   NPU_OP_RDMA+10, x9      // RDMA_EW_BASE_ADDR: ERDMA, odd planes
        SETOP   NPU_OP_RDMA+9, T_RDMA, 0x5034, 0x40000008 // RDMA_ERDMA_CFG: per
                                        // element, 16-bit
        SETOP   NPU_OP_RDMA+12, T_RDMA, 0x5044, 0x17d40 // RDMA_FEATURE_MODE_CFG:
                                        // fp16, bursts of 16, MRDMA and ERDMA
                                        // combined
        lsl     x9, x1, #4
        PATCH   NPU_OP_RDMA+11, x9      // RDMA_EW_SURF_STRIDE: a plane
        PATCH   NPU_OP_RDMA+14, x9      // RDMA_SURF_NOTCH: past the ERDMA's plane
        PATCH   NPU_OP_RDMA+17, x9      // RDMA_EW_SURF_NOTCH: past the MRDMA's
9:      ret

// void npu_mm_in(uint64 m x0, uint64 B x1, uint64 layer x2, uint64 slot x3):
// a pass of B tokens through matmul m (0 Q/K/V, 1 O, 2 gate/up, 3 down) of a
// layer, in slot 0 or 1 (a pipelined pass runs its two halves in the two
// slots; slot 1 holds NPU_BATCH / 2 tokens): its tiles in npu_st_s, and the
// layout of its input, the slot's input buffer in the layer's IOMMU domain,
// in npk_s and npk for the items that write it (npu_scatter)
npu_mm_in:
        ADR_L   x9, npu_ldom
        ldrb    w12, [x9, x2]
        add     x12, x3, x12, lsl #1    // domain * 2 + slot
        mov     x9, #NB_DSZ
        ADR_L   x13, npu_bufs
        madd    x12, x12, x9, x13       // the slot's buffers in the domain
        ADR_L   x9, npu_kinds
        mov     x10, #NK_SZ
        madd    x2, x0, x10, x9
        ldr     x14, [x2, #NK_MT]
        add     x4, x1, x14
        sub     x4, x4, #1
        udiv    x4, x4, x14             // tiles
        add     x5, x1, x4
        sub     x5, x5, #1
        udiv    x5, x5, x4
        add     x5, x5, #3
        and     x5, x5, #~3             // Mt: tiles of nearly equal size
        ADR_L   x9, npu_st_s
        add     x9, x9, x3, lsl #6
        stp     x2, x1, [x9]            // matmul, B
        stp     x4, x5, [x9, #16]       // tiles, Mt
        ldr     x6, [x2, #NK_SPLIT]
        ldr     x7, [x2, #NK_KP]
        stp     x6, x7, [x9, #32]       // parts, K'
        ldr     x8, [x2, #NK_N]
        mul     x10, x4, x5
        mul     x10, x10, x8
        lsl     x10, x10, #1
        stp     x10, x0, [x9, #48]      // bytes of the outputs, m
        ldr     x10, [x2, #NK_K]
        ldr     x11, [x12, #(NB_IN + NB_PTR)]
        ADR_L   x9, npk_s
        mov     x13, #40
        madd    x9, x3, x13, x9
        stp     x10, x5, [x9, #16]      // K, Mt
        str     x11, [x9, #32]          // input buffer
        ADR_L   x9, npk
        stp     x10, x5, [x9, #16]
        str     x11, [x9, #32]
        ret

// int npu_pipe_ok(uint64 B x0) -> 1 when a pass of B tokens gains from
// running as two halves (n0 = B / 2 rounded up to 4 tokens, as
// transformer.s): the NPU reads a matmul's weights once per tile, and halves
// of a pass that fits in few tiles read them more often. Up to 35 % more
// reads pay off, since a CPU step of the other half runs meanwhile
// (Qwen3-1.7B, 227 tokens: +33 %, 15 % faster); more do not (Qwen3-0.6B, 100
// tokens: +76 %, slower; 34 tokens: twice the reads). Leaf.
npu_pipe_ok:
        add     x1, x0, #1
        lsr     x1, x1, #1
        add     x1, x1, #3
        and     x1, x1, #~3             // n0
        subs    x2, x0, x1              // n1
        b.ls    8f
        ADR_L   x9, npu_kinds
        mov     x3, #0                  // reads of the pass in one piece
        mov     x4, #0                  // of the two halves
        mov     x5, #4
1:      ldp     x10, x11, [x9, #NK_K]
        mul     x10, x10, x11           // weights
        ldr     x12, [x9, #NK_MT]
        sub     x13, x12, #1
        add     x14, x0, x13
        udiv    x14, x14, x12           // tiles of B
        madd    x3, x14, x10, x3
        add     x14, x1, x13
        udiv    x14, x14, x12
        add     x15, x2, x13
        udiv    x15, x15, x12
        add     x14, x14, x15           // tiles of n0, n1
        madd    x4, x14, x10, x4
        add     x9, x9, #NK_SZ
        subs    x5, x5, #1
        b.ne    1b
        mov     x10, #20
        mul     x4, x4, x10
        mov     x10, #27
        mul     x3, x3, x10
        cmp     x4, x3
        cset    x0, ls
        ret
8:      mov     x0, #0
        ret

// void npu_use(uint64 slot x0): npk and npu_up of a slot for the items: the
// input of its next matmul (npu_mm_in) and the outputs of its last one
// (npu_mm_submit). Leaf.
npu_use:
        mov     x9, #40
        ADR_L   x10, npk_s
        madd    x10, x0, x9, x10
        ADR_L   x11, npk
        ldp     x12, x13, [x10]
        ldp     x14, x15, [x10, #16]
        ldr     x16, [x10, #32]
        stp     x12, x13, [x11]
        stp     x14, x15, [x11, #16]
        str     x16, [x11, #32]
        ADR_L   x10, npu_up_s
        add     x10, x10, x0, lsl #5
        ADR_L   x11, npu_up
        ldp     x12, x13, [x10]
        ldp     x14, x15, [x10, #16]
        stp     x12, x13, [x11]
        stp     x14, x15, [x11, #16]
        ret

// void npu_pack_rows(const float *rows x0, uint64 stride x1, uint64 n x2):
// the input of the pass from n fp32 rows (one item per token)
npu_pack_rows:
        ADR_L   x9, npk
        stp     x0, x1, [x9]
        ADR_L   x0, npu_pack_item
        mov     x1, x2
        b       tp_for

// int npu_mm_submit(uint64 layer x0, uint64 slot x1) -> 0: the matmul of
// npu_mm_in in the slot, on its input (cleaned to memory first), weights of
// the layer, in the layer's IOMMU domain, started (npu_kick): the helper
// thread waits for it, and npu_mm_wait for the helper. npu_up_s of the slot
// describes its outputs. Tasks: core c, part j of K, tile t at index
// (c * s + j) * tiles + t; part j reads the planes of its K' channels, part 0
// writes the outputs and each later part adds its sums to them (the chain of
// a core runs the parts in order).
        .equ MM_ST,     112                     // the slot's npu_st_s
        .equ MM_SLOT,   120
        .equ MM_DOM,    128                     // the domain
        .equ MM_SZ,     160                     // + 3 words for NPU_PROF
npu_mm_submit:
        stp     x29, x30, [sp, #-MM_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x20, x0                 // x20 = layer
        str     x1, [sp, #MM_SLOT]
        ADR_L   x9, npu_st_s
        add     x9, x9, x1, lsl #6
        str     x9, [sp, #MM_ST]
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
        ADR_L   x9, npu_ldom
        ldrb    w10, [x9, x20]
        str     x10, [sp, #MM_DOM]
        ldr     x11, [sp, #MM_SLOT]
        add     x10, x11, x10, lsl #1
        ADR_L   x28, npu_bufs           // x28 = the slot's buffers in the domain
        mov     x9, #NB_DSZ
        madd    x28, x10, x9, x28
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
        mul     x6, x20, x22            // outputs: (t * N + n0) * Mt, the same
        add     x6, x6, x10             // for every part
        mul     x6, x6, x24
        ldr     x9, [x28, #(NB_OUT + NB_DMA)]
        add     x6, x9, x6, lsl #1
        cmp     x26, #0
        cset    x7, ne                  // part j > 0 adds to them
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
        str     x10, [x0, #(NPU_TASK_BODY * 8)]
        movz    x10, #0x0014            // PC_REGISTER_AMOUNTS: its size
        movk    x10, #NPU_CHAIN_AMOUNT, lsl #16
        movk    x10, #T_PC, lsl #48
        str     x10, [x0, #((NPU_TASK_BODY + 1) * 8)]
5:      ldr     x0, [x28, #(NB_TASK + NB_PTR)]
        mov     x10, #40                // struct rknpu_task
        madd    x0, x27, x10, x0
        stp     wzr, wzr, [x0]          // flags, op_idx
        mov     w10, #0x1d              // enable_mask: PC, CNA, DPU, DPU RDMA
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
        ldr     x0, [sp, #MM_SLOT]
        mov     x9, #112
        ADR_L   x10, npu_sub
        madd    x0, x0, x9, x10         // the slot's struct rknpu_submit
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
        ldr     x9, [sp, #MM_DOM]
        str     w9, [x0, #32]           // iommu_domain_id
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
        mov     x27, x0
        ADR_L   x9, npu_up_s            // the outputs, for npu_gather once
        ldr     x10, [sp, #MM_SLOT]     // the job is done
        add     x9, x9, x10, lsl #5
        ldr     x10, [x28, #(NB_OUT + NB_PTR)]
        stp     x10, x24, [x9]          // buffer, Mt
        ldr     x10, [sp, #MM_ST]
        ldr     x10, [x10, #48]
        stp     x22, x10, [x9, #16]     // N, bytes of the outputs
        PROF    2
        ldr     x0, [sp, #MM_SLOT]
        mov     x1, x27
        bl      npu_kick
        mov     x0, #0
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #MM_SZ
        ret

// void npu_kick(uint64 slot x0, struct rknpu_submit *s x1): the job to the
// helper thread (npu_hreq), or the blocking submit here without one; either
// way npu_hdone reaches npu_hgen when the job is done, its result in npu_hres
npu_kick:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, npu_hslot
        str     x0, [x9]
        ADR_L   x9, npu_hsub
        str     x1, [x9]
        ADR_L   x9, npu_hgen
        ldr     w10, [x9]
        add     w10, w10, #1
        str     w10, [x9]
        dsb     sy                      // the uncached lists are written
        ADR_L   x9, npu_hok
        ldr     x9, [x9]
        cbz     x9, 1f
        ADR_L   x0, npu_hreq
        stlr    w10, [x0]               // after the job's struct
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        SYSCALL SYS_futex
        b       9f
1:      mov     x2, x1
        ADR_L   x9, npu_fd
        ldr     x0, [x9]
        ldr     x1, =NPU_IOC_SUBMIT
        SYSCALL SYS_ioctl
        ADR_L   x9, npu_hres
        str     x0, [x9]
        ADR_L   x9, npu_hgen
        ldr     w10, [x9]
        ADR_L   x9, npu_hdone
        str     w10, [x9]
9:      ldp     x29, x30, [sp], #16
        ret

// int npu_mm_wait(void) -> 0, else the ioctl's error: the job of the last
// npu_mm_submit done (asleep on npu_hdone meanwhile, which the helper wakes)
npu_mm_wait:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        .ifdef NPU_PROF
        bl      sys_clock_ns
        str     x0, [sp, #-16]!
        .endif
        ADR_L   x9, npu_hgen
        ldr     w19, [x9]
        ADR_L   x20, npu_hdone
1:      ldar    w2, [x20]
        cmp     w2, w19
        b.eq    2f
        mov     x0, x20
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     x3, #0
        SYSCALL SYS_futex               // returns at once if it changed
        b       1b
2:
        .ifdef NPU_PROF
        bl      sys_clock_ns
        ldr     x1, [sp], #16
        sub     x0, x0, x1
        ADR_L   x9, npu_profw
        ldr     x1, [x9]
        add     x1, x1, x0
        str     x1, [x9]
        .endif
        ADR_L   x9, npu_hres
        ldr     x0, [x9]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void npu_mm_post(uint64 slot x0): the outputs of the slot's last job
// dropped from the caches (npu_cm) before the items read them
npu_mm_post:
        ADR_L   x9, npu_up_s
        add     x9, x9, x0, lsl #5
        ldr     x0, [x9]                // buffer
        ldr     x1, [x9, #24]           // bytes of the outputs
        mov     x2, #1
        b       npu_cm

// int npu_mm_run(uint64 layer x0) -> 0, else the ioctl's error: the matmul
// of npu_mm_in in slot 0, waited for; then npu_up describes its outputs (and
// npk the slot's last input)
npu_mm_run:
        stp     x29, x30, [sp, #-32]!
        mov     x1, #0
        bl      npu_mm_submit
        bl      npu_mm_wait
        cbnz    x0, 9f
        .ifdef NPU_PROF
        bl      sys_clock_ns
        str     x0, [sp, #16]
        .endif
        mov     x0, #0
        bl      npu_mm_post
        .ifdef NPU_PROF
        bl      sys_clock_ns
        ldr     x1, [sp, #16]
        sub     x0, x0, x1
        ADR_L   x9, npu_st_s
        ldr     x10, [x9, #56]          // m
        mov     x11, #48
        ADR_L   x9, npu_prof
        madd    x9, x10, x11, x9
        ldr     x1, [x9, #32]           // sync out
        add     x1, x1, x0
        str     x1, [x9, #32]
        .endif
        mov     x0, #0
        bl      npu_use
        mov     x0, #0
9:      ldp     x29, x30, [sp], #32
        ret

// npu_helper_start(): the helper thread that runs the blocking submits
// (npu_helper_main), so that the pool works while the NPU does. It keeps the
// CPU of the main thread (the clone's mask), where it only wakes to start a
// job and when one ends. Without it (no stack or clone) npu_kick submits on
// the caller's thread, and passes are not pipelined (npu_hok = 0).
        .equ NPU_HELPER_STACK, 65536
npu_helper_start:
        stp     x29, x30, [sp, #-16]!
        mov     x0, #NPU_HELPER_STACK
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    9f
        add     x1, x0, #NPU_HELPER_STACK
        ldr     x0, =CLONE_THREAD_FLAGS
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_clone
        svc     #0
        cbz     x0, npu_helper_main     // the new thread, on its own stack
        tbnz    x0, #63, 9f
        ADR_L   x9, npu_hok
        mov     x10, #1
        str     x10, [x9]
9:      ldp     x29, x30, [sp], #16
        ret

// The helper: asleep on npu_hreq until npu_kick raises it, then the submit
// ioctl (the driver returns when the NPU is done), its result to npu_hres,
// npu_hdone = the job, and a wake for the main thread
npu_helper_main:
        mov     w19, #0                 // the last job it ran
        ADR_L   x20, npu_hreq
1:      ldar    w0, [x20]
        cmp     w0, w19
        b.ne    2f
        mov     x0, x20
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w19
        mov     x3, #0
        SYSCALL SYS_futex
        b       1b
2:      mov     w19, w0
        ADR_L   x9, npu_fd
        ldr     x0, [x9]
        ldr     x1, =NPU_IOC_SUBMIT
        ADR_L   x9, npu_hsub
        ldr     x2, [x9]
        SYSCALL SYS_ioctl
        ADR_L   x9, npu_hres
        str     x0, [x9]
        ADR_L   x0, npu_hdone
        stlr    w19, [x0]               // after the result
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        SYSCALL SYS_futex
        b       1b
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
        mov     x0, #2
        ADR_L   x1, msg_profw
        bl      write_cstr
        ADR_L   x9, npu_profw
        ldr     x0, [x9]
        ucvtf   d0, x0
        ldr     d1, =0x412e848000000000
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, msg_profw_nl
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
msg_prof_nl:  .asciz " ms (-, sync in, lists, -, sync out, -)\n"
msg_profc:    .asciz "[npu prof] pass"
msg_profc_nl: .asciz " ms (norms, npu runs, qkv, attention, pack O, silu, other, -)\n"
msg_profw:    .asciz "[npu prof] the main thread waited for the NPU "
msg_profw_nl: .asciz " ms\n"
        .endif
        .balign 16
// register list of a matmul task, fp16 in, fp32 sums, fp16 out (the values of
// rk3588-npu's fp16 output); the fields of the sizes and addresses are zero
// here (npu_task). The DPU RDMA is enabled but idle: npu_task turns on its
// operand reads and the EW add for the parts of K after the first (the
// fields as Mesa's Rocket sets them for an int8 add, checked on the hardware
// for fp16 in place). Ops 122 and 123 chain the next task.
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
        RC      T_DPU, 0x4010, 0x48000002       // DPU_DATA_FORMAT: fp16 out, fp16 in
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
        RC      T_DPU, 0x4050, 0x126            // DPU_BS_OW_CFG: fp16 elements
        RC      T_DPU, 0x4054                   // DPU_BS_OW_OP
        RC      T_DPU, 0x4058                   // DPU_WDMA_SIZE_0
        RC      T_DPU, 0x405c                   // DPU_WDMA_SIZE_1
        RC      T_DPU, 0x4060, 0x53             // DPU_BN_CFG: bypassed
        RC      T_DPU, 0x4064                   // DPU_BN_ALU_CFG
        RC      T_DPU, 0x4068                   // DPU_BN_MUL_CFG
        RC      T_DPU, 0x406c                   // DPU_BN_RELUX_CMP_VALUE
npu_t_ewcfg:
        RC      T_DPU, 0x4070, 0x383            // DPU_EW_CFG: bypassed
        RC      T_DPU, 0x4074                   // DPU_EW_CVT_OFFSET_VALUE
        RC      T_DPU, 0x4078, 0x01             // DPU_EW_CVT_SCALE_VALUE
        RC      T_DPU, 0x407c                   // DPU_EW_RELUX_CMP_VALUE
        RC      T_DPU, 0x4080                   // DPU_OUT_CVT_OFFSET
        RC      T_DPU, 0x4084, 0x10001          // DPU_OUT_CVT_SCALE: 1, to fp16
        RC      T_DPU, 0x4088                   // DPU_OUT_CVT_SHIFT
        .irp    r, 0x4090, 0x4094, 0x4098, 0x409c, 0x40a0, 0x40a4, 0x40a8, 0x40ac
        RC      T_DPU, \r                       // DPU_EW_OP_VALUE_0..7
        .endr
        RC      T_DPU, 0x40c0                   // DPU_SURFACE_ADD
        RC      T_DPU, 0x40c4
        .irp    r, 0x4100, 0x4104, 0x4108, 0x410c, 0x4110, 0x4114, 0x4118, 0x411c, 0x4120, 0x4124, 0x4128, 0x412c
        RC      T_DPU, \r                       // DPU_LUT_*: unused
        .endr
npu_t_rdma:
        RC      T_RDMA, 0x5004, 0x0e            // RDMA_S_POINTER: ping-pong
        RC      T_RDMA, 0x500c                  // RDMA_DATA_CUBE_WIDTH: 1
        RC      T_RDMA, 0x5010                  // RDMA_DATA_CUBE_HEIGHT
        RC      T_RDMA, 0x5014                  // RDMA_DATA_CUBE_CHANNEL
        RC      T_RDMA, 0x5018                  // RDMA_SRC_BASE_ADDR
        RC      T_RDMA, 0x501c                  // RDMA_BRDMA_CFG: no bias
        RC      T_RDMA, 0x5020                  // RDMA_BS_BASE_ADDR
        RC      T_RDMA, 0x5028                  // RDMA_NRDMA_CFG
        RC      T_RDMA, 0x502c                  // RDMA_BN_BASE_ADDR
        RC      T_RDMA, 0x5034, 0x01            // RDMA_ERDMA_CFG: disabled
        RC      T_RDMA, 0x5038                  // RDMA_EW_BASE_ADDR
        RC      T_RDMA, 0x5040                  // RDMA_EW_SURF_STRIDE
        RC      T_RDMA, 0x5044, 0x17850         // RDMA_FEATURE_MODE_CFG: fp16, bursts
                                                // of 16, MRDMA disabled
        RC      T_RDMA, 0x5048                  // RDMA_SRC_DMA_CFG
        RC      T_RDMA, 0x504c                  // RDMA_SURF_NOTCH
        RC      T_RDMA, 0x5064                  // RDMA_PAD_CFG
        RC      T_RDMA, 0x5068, 0x01010101      // RDMA_WEIGHT: the four reads alike
        RC      T_RDMA, 0x506c                  // RDMA_EW_SURF_NOTCH
        .quad   0                               // 122: PC_BASE_ADDRESS of a next task
        RC      T_PC, 0x0014                    // 123: PC_REGISTER_AMOUNTS of it
        .quad   0x0041000000000000              // 124: required before the enable
        .quad   (0x0081 << 48) | (0x1d << 16) | 0x0008  // 125: PC_OPERATION_ENABLE:
                                                // as enable_mask (an EW task hangs
                                                // without 0x10, the DPU RDMA)
npu_template_end:
        .if     (npu_template_end - npu_template) != NPU_TASK_OPS * 8
        .error  "npu_template: wrong number of ops"
        .endif
        .if     (npu_t_ewcfg - npu_template) != NPU_OP_EW_CFG * 8
        .error  "npu_template: DPU_EW_CFG moved"
        .endif
        .if     (npu_t_rdma - npu_template) != NPU_OP_RDMA * 8
        .error  "npu_template: the DPU RDMA ops moved"
        .endif
        .if     NPU_TASK_BODY + 4 != NPU_TASK_OPS || NPU_TASK_OPS * 8 > NPU_TASK_STRIDE
        .error  "npu_template: the PC tail or the list stride"
        .endif

msg_npu_on:  .asciz "[asm-llm] npu    : prompt matmuls on the NPU (fp16), weights "
msg_npu_mb:  .asciz " MiB"
msg_npu_dom1: .asciz " ("
msg_npu_dom2: .asciz " IOMMU domains)"
msg_npu_in:  .asciz " in "
msg_npu_ms:  .asciz " ms\n"
msg_npu_off: .asciz "[asm-llm] npu    : off ("
msg_npu_why1: .asciz "no rknpu device)\n"
msg_npu_why2: .asciz "Qwen3 models only)\n"
msg_npu_why3: .asciz "driver buffers)\n"
msg_npu_why4: .asciz "not enough free memory for the fp16 weights)\n"
npu_meminfo: .asciz "/proc/meminfo"

npu_heap_path: .asciz "/dev/dma_heap/system"

        .data
npu_path: .asciz "/dev/dri/renderD128"
        .balign 8
npu_heap_fd: .quad -1                   // the system dma-heap while npu_init runs

        .bss
        .balign 64
npu_bufs:  .skip NPU_MAX_DOM * 2 * NB_DSZ // the buffers of a pass, per domain
                                        // and slot
npu_wbufs: .skip MAX_LAYERS * NB_SZ      // weights, one buffer per layer (follows
                                        // npu_bufs: npu_release)
        .balign 8
npu_kinds: .skip 4 * NK_SZ
npu_io:    .skip 64                     // sizes of the buffers of slot 0, 1 (as NB_IN ..)
npu_ndom:  .skip 8                      // domains in use
npu_ldom:  .skip MAX_LAYERS             // domain of each layer
npu_wa_list: .skip MAX_LAYERS           // layers without weight buffers yet
        .balign 8
npu_wa:    .skip 16                     // npu_walloc_item: domain, bytes
npu_fd:    .skip 8
npk:       .skip 40                     // input of the pass for the items: rows, stride
                                        // (npu_pack_rows), K, Mt, input buffer
npu_up:    .skip 32                     // outputs for the items: buffer, Mt, N, bytes
npk_s:     .skip 2 * 40                 // per slot: npk of its next matmul
npu_up_s:  .skip 2 * 32                 // npu_up of its last matmul
npu_st_s:  .skip 2 * 64                 // its pass (npu_mm_in): matmul, B, tiles, Mt,
                                        // parts, K', bytes of the outputs, m
npu_sub:   .skip 2 * 112                // its struct rknpu_submit
npu_hsub:  .skip 8                      // the helper's job: struct, slot, result,
npu_hslot: .skip 8                      // generation of the last kick (main thread)
npu_hres:  .skip 8
npu_hgen:  .skip 8
npu_hok:   .skip 8                      // the helper thread runs
        .balign 64
npu_hreq:  .skip 64                     // generation kicked (futex word of the helper)
npu_hdone: .skip 64                     // generation done (futex word of the main thread)
npu_cmj:   .skip 24                     // npu_cm: start, end, op
npu_cv:    .skip 48                     // conversion job: rows, K, fp16 block, N, K', type
g_npu_on:  .skip 8                      // the NPU takes the prompt's matmuls
fb_npu:    .skip 8                      // this prompt pass runs them on the NPU
        .ifdef NPU_PROF
npu_prof:  .skip 4 * 48
npu_profc: .skip 9 * 8
npu_profw: .skip 8                      // time the main thread waited for the NPU
        .endif
