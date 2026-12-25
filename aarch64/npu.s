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
//   16 rows (32 K bytes) at a time, so each tile reads all the weights. The
//   NPU refills a weight bank only when every group in it is done, so the
//   weights need enough banks to run at full speed (npu_wbanks). Where that
//   leaves fewer than 128 tokens per tile (half a pass of 256), K is split
//   in up to 16 parts, the last one shorter (npu_kind), and the DPU of each
//   part after the first adds the outputs so far, read back by its RDMA, to
//   its sums before it writes them over them (npu_task): one copy of the
//   outputs, as without parts. The features of a tile and its outputs are 8
//   fp16 channels per 16 bytes, one plane of Mt rows per 8 channels, which
//   the tasks describe as an image of 4 lines of Mt / 4 pixels (as a column
//   of Mt the output unit writes rows of 16 bytes, about 1.2-1.4 times
//   slower): half the bytes of fp32 outputs, which the threads read. The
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
//   head, the residual adds the outputs of O and down. Their fp32 rows stay
//   on the stack of the thread, not in the buffers of the CPU path, whose
//   lines would go to memory and back.
// - Buffers of a pass are cacheable pages: the threads clean the input's lines
//   before a job and drop the outputs' lines after it (npu_cm), and drop all
//   their lines once at start (npu_init); the register lists and the task
//   table are uncached.
// - The attention of the pass runs there too (npa_*), when the prompt fits
//   (npa_setup): two jobs per half between Q/K/V and O. QK^T scores, per kv
//   head: its K rows (positions as pixels of an image of 4 lines, 16 planes
//   of 8 dimensions) times the q rows of its G query heads (G * Mq kernels),
//   fp32 scores out, 4 tokens per 16 bytes, in tasks of up to NPA_PT
//   positions. The threads take the softmax of each token over its positions
//   and write the fp16 probabilities as weights. P V, per kv head: V^T (128
//   dimensions as pixels, a plane per 8 positions) times them, in parts of
//   NPA_KP positions from position 0 added up by the EW unit, fp16 O^T out,
//   which the threads turn into the input of O. Each layer's block keeps its
//   K and V of the prompt in these layouts after its weights: qkv_item writes
//   them (and the q rows of the half) next to the f32 cache that generation
//   reads. A short pass in one piece keeps its attention on the threads
//   (npa_pass).
// - A model with experts (moe_prefill) has two matmuls a layer there, Q/K/V
//   and O (npu_nmm), and the attention; its experts stay on the threads. Its
//   passes run in one piece, layer by layer, each layer's from position 0
//   (npa_rewind).
// - Qwen3.5/3.6 (.asmbin v6, q35_prefill) has four: the fused input
//   projection (that of a DeltaNet layer, or of an attention layer: a fifth
//   kind in the same place of the layer's block), the output projection, and
//   the shared expert's gate/up and down, taken from each layer's
//   descriptor. DeltaNet, the attention (heads of 256: npa_setup keeps it on
//   the threads) and the experts stay on the threads; its passes run in one
//   piece. Qwen4 (v7) runs those four and the down and up matmuls of the
//   mixers of its streams, the attention's and the MLP's (kinds 5 to 8, in
//   the layer's block after 3; down has lr + HC = 260 rows, rounded up to 288
//   with zero rows, NK_NR). The threads pack the rows of the mixers, of the
//   fused projection and of gate/up into the inputs and unpack the outputs of
//   O and of the mixers (q35_prefill, q35_mixn); the mixers' norms, silu and
//   gated means stay on the threads. The rows of the experts' router follow
//   those of gate/up in the same matmul, which has the router's input
//   (npu_nrt); the threads choose the experts from its logits (moe.s:
//   moe_nsel_item). PLE's keys and values (v7, one layer) are a matmul of
//   their own, whose weights stay in a block that no layer has (npu_ple).
// - Their prompt runs layer by layer, every pass of a layer before the next,
//   so only the layers whose blocks fit --npu-mem (NPU_MEM_DEF MiB without
//   it) and the memory keep blocks of their own (npu_nres) and the others
//   take turns in two more (the ring): each prompt converts each of those
//   layers again while the layer before it runs, by the side threads (the
//   A55 that a pool on the A76 leaves) and by the pool where it waits for the
//   NPU, the rest before its first matmul (npu_ring_open). The pinned memory
//   drops from a block per layer to two, the cost is that conversion. It reads
//   the rows in the copies that the threads use for generation (npu_conv_r4),
//   not in the file, whose pages the model does without once it is loaded.
// Register names follow the register map of Mesa's Rocket driver (MIT); the
// values of a matmul task were checked on the hardware against exact sums.
// ============================================================================
        .include "constants.s"
        .if     DESC_SZ != 128
        .error  "npu_init addresses the v6 descriptors with lsl #7"
        .endif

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
        .equ NPU_MEM_LEAST,     0x40000         // bytes of a buffer (npu_alloc)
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
        .equ NB_ATT,    160                     // attention: Q, O^T, P, scores
        .equ NB_DSZ,    200                     // the five of a slot in a domain
        .equ NB_N,      5
        .equ NPU_MAX_DOM, 16                    // domains of the driver
        .equ NPU_DOM_MIB, 4032                  // device addresses of a domain
                                                // (21 buffers of 192 MiB fit)
        .equ NPU_MEM_SPARE, 1024                // MiB left to the system (and to
                                                // the GPU: --gpu-direct, 250; 410
                                                // when a prompt fills 65536 rows)
        .equ NPU_MEM_DEF, 2048                  // v6, v7: MiB of fp16 weights pinned by
                                                // default (--npu-mem), the rest a ring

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
        .equ NK_KL,     104                     // K of the last part: K - (s - 1) K'
        .equ NK_NR,     112                     // rows in the file (zeros after them)
        .equ NK_KC,     120                     // copies of the outputs: 1, or 3: the
                                                // cores share the parts of K
        .equ NK_SZ,     128
        .macro  NK_TAB t, layer, t2             // the table that splits a layer's matmuls
        ADR_L   \t, npu_nres
        ldr     \t2, [\t]
        cmp     \layer, \t2
        ADR_L   \t, npu_kinds
        ADR_L   \t2, npu_kinds_r
        csel    \t, \t2, \t, hs
        .endm
        .equ NPU_ZROW,  17408                   // a zero Q8_0 row of K <= 16384
        .equ NPU_GOOD_TILE, 128                 // K is split until a tile has this many
                                                // tokens: half a pass in one tile
        .equ NPU_GOOD_TILE_A55, 64              // the same with only A55 in the pool
        .equ NPU_KC_SH, 4                       // K of 16 N and more: the cores share
                                                // the parts of K, not the rows
        .equ NPU_TASK_COST, 90000               // a core's task, npu_kind_cost: 6 us
        .equ NPU_M_RT,  10                      // npu_conv_rec: the router's rows
        .equ NPU_T_R8,  5                       // its types: Q8_0 rows in the copy of
                                                // 4-row groups; WT_Q6_0, WT_Q5_0: in
                                                // 6 or 5 bits (npu_conv_r4)
        .equ NPU_NK,    10                      // entries of npu_kinds, the last one
                                                // for PLE (NPU_M_PLE)

        // the attention (npa_*): a half of a pass in a slot
        .equ NPA_PT,    1024                    // positions of a QK^T task, at most
        .equ NPA_KP,    1024                    // positions of a part of P V (npa_half)
        .equ NPA_MIN_WORK, 40000                // a pass in one piece below: its
                                                // attention on the threads (npa_pass)
        .if     NPA_PT != 1024 || NPA_KP != 1024
        .error  "npa_setup and npa_half divide by NPA_PT and NPA_KP with shifts"
        .endif
        .equ NG_N,      0                       // tokens of the half
        .equ NG_T0,     8                       // its first token in the pass
        .equ NG_A0,     16                      // its first position
        .equ NG_MQ,     24                      // tokens rounded up to 16
        .equ NG_NK,     32                      // kernels per kv head: G * Mq
        .equ NG_NPAD,   40                      // positions it attends to, up to 32
        .equ NG_NT,     48                      // QK^T tasks per kv head
        .equ NG_PT,     56                      // their positions (the last fewer)
        .equ NG_NP,     64                      // parts of P V per kv head
        .equ NG_KP,     72                      // their positions (the last fewer)
        .equ NG_SZ,     80
        .equ NC_QW,     80                      // npa_cur: the slot's Q weights,
        .equ NC_OT,     88                      // O^T, P weights and scores, and the
        .equ NC_PW,     96                      // layer's K and V features (CPU
        .equ NC_S,      104                     // addresses)
        .equ NC_KF,     112
        .equ NC_VF,     120
        .equ NC_SZ,     128
        .equ NT_W,      0                       // npa_task: an image of W x H pixels
        .equ NT_H,      8
        .equ NT_K,      16                      // channels
        .equ NT_N,      24                      // kernels
        .equ NT_IN,     32                      // features, their plane stride
        .equ NT_FS,     40
        .equ NT_WT,     48                      // weights
        .equ NT_OUT,    56                      // outputs, their plane stride
        .equ NT_OS,     64
        .equ NT_EW,     72                      // 1: add the fp16 outputs there
        .equ NT_F32,    80                      // 1: fp32 outputs
        .equ NT_SZ,     88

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

        // npa_smax_item: one step of EXP (constants.s) on v<a>, with EXP's
        // bits wherever x <= 0, the only inputs that count there (the lanes
        // past their positions are masked after): no clamping; y = x log2e
        // rounds to even as frintn does in (y + 1.5 2^23) - 1.5 2^23, and the
        // low bits of that sum, shifted into the exponent and added to the
        // bits of 1.0, make 2^k; the polynomial's constants come from memory
        // (x15: c5, c4, c3, c2, 1.0 by 16 bytes), so that the vector pipes
        // only compute. Constants: v19 lo, v20 log2e, ln2 hi, ln2 lo, c6 (by
        // element), v21 1.5 2^23, v25 1.0. Temporaries: mask m, 2^k t, k /
        // polynomial k, q.
        .macro  NEXP_STEP a, m, t, k, q, s
        .if \s == 0
        fcmge   v\m\().4s, v\a\().4s, v19.4s
        .elseif \s == 1
        fmul    v\k\().4s, v\a\().4s, v20.s[0]
        .elseif \s == 2
        fadd    v\t\().4s, v\k\().4s, v21.4s
        .elseif \s == 3
        fsub    v\k\().4s, v\t\().4s, v21.4s
        .elseif \s == 4
        fmls    v\a\().4s, v\k\().4s, v20.s[1]
        .elseif \s == 5
        shl     v\t\().4s, v\t\().4s, #23
        .elseif \s == 6
        fmls    v\a\().4s, v\k\().4s, v20.s[2]
        .elseif \s == 7
        add     v\t\().4s, v\t\().4s, v25.4s
        .elseif \s == 8
        ldr     q\k, [x15]
        .elseif \s == 9
        fmla    v\k\().4s, v\a\().4s, v20.s[3]
        .elseif \s == 10
        ldr     q\q, [x15, #16]
        .elseif \s == 11
        fmla    v\q\().4s, v\k\().4s, v\a\().4s
        .elseif \s == 12
        ldr     q\k, [x15, #32]
        .elseif \s == 13
        fmla    v\k\().4s, v\q\().4s, v\a\().4s
        .elseif \s == 14
        ldr     q\q, [x15, #48]
        .elseif \s == 15
        fmla    v\q\().4s, v\k\().4s, v\a\().4s
        .elseif \s == 16
        ldr     q\k, [x15, #64]
        .elseif \s == 17
        fmla    v\k\().4s, v\q\().4s, v\a\().4s
        .elseif \s == 18
        ldr     q\q, [x15, #64]
        .elseif \s == 19
        fmla    v\q\().4s, v\k\().4s, v\a\().4s
        .elseif \s == 20
        fmul    v\a\().4s, v\q\().4s, v\t\().4s
        .else
        and     v\a\().16b, v\a\().16b, v\m\().16b
        .endif
        .endm

        // four vectors step by step: v0, v5, v10, v15
        .macro  NEXP4
        .irp    s, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21
        NEXP_STEP 0, 1, 2, 3, 4, \s
        NEXP_STEP 5, 6, 7, 8, 9, \s
        NEXP_STEP 10, 11, 12, 13, 14, \s
        NEXP_STEP 15, 26, 27, 28, 29, \s
        .endr
        .endm

        .macro  NEXP1
        .irp    s, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21
        NEXP_STEP 0, 1, 2, 3, 4, \s
        .endr
        .endm

        // npa_smax_item: e of 8 positions (x12, 4 tokens each) times 1 / sum
        // (v31) into fp16, transposed: the 8 of token 0, 1, 2, 3 into v<r0>,
        // v<r1>, v<r2>, v<r3> (v0-v11 clobbered)
        .macro  PBLK8 r0, r1, r2, r3
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x12], #64
        ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x12], #64
        fmul    v0.4s, v0.4s, v31.4s
        fmul    v1.4s, v1.4s, v31.4s
        fmul    v2.4s, v2.4s, v31.4s
        fmul    v3.4s, v3.4s, v31.4s
        fmul    v4.4s, v4.4s, v31.4s
        fmul    v5.4s, v5.4s, v31.4s
        fmul    v6.4s, v6.4s, v31.4s
        fmul    v7.4s, v7.4s, v31.4s
        fcvtn   v8.4h, v0.4s            // positions q, q + 1: 4 tokens each
        fcvtn2  v8.8h, v1.4s
        fcvtn   v9.4h, v2.4s
        fcvtn2  v9.8h, v3.4s
        fcvtn   v10.4h, v4.4s
        fcvtn2  v10.8h, v5.4s
        fcvtn   v11.4h, v6.4s
        fcvtn2  v11.8h, v7.4s
        uzp1    v0.8h, v8.8h, v9.8h     // tokens 0, 2 of q .. q + 3
        uzp2    v1.8h, v8.8h, v9.8h     // tokens 1, 3
        uzp1    v2.8h, v10.8h, v11.8h   // q + 4 .. q + 7
        uzp2    v3.8h, v10.8h, v11.8h
        uzp1    v\r0\().8h, v0.8h, v2.8h
        uzp1    v\r1\().8h, v1.8h, v3.8h
        uzp2    v\r2\().8h, v0.8h, v2.8h
        uzp2    v\r3\().8h, v1.8h, v3.8h
        .endm

        .text
        .global npu_ring_lay
        .global npu_copies
        .global npu_ring, npu_ring_bg
        .global npu_init, npu_mm_in, npu_mm_run, npu_pack_rows, npu_gather
        .global npu_scatter, npu_gather4, npu_scatter4, g_npu_on, fb_npu
        .global npu_mm_go, npu_mm_end, npu_lines4
        .global npu_mm_submit, npu_mm_wait, npu_mm_post, npu_use, npu_hok, npu_pipe_ok
        .global npu_finite, npu_prompt_save, npu_prompt_reset, npa_rewind
        .global npa_pass, npa_half, npa_use, npa_head, npa_qk_submit, npa_pv_submit
        .global npa_smax, npa_out, npa_act, npa_wr, npa_head_rows
        .global npu_mem_cap, npu_mem_avail, npu_mem0, npu_nrt, npu_ple
        .global npu_nxb, npu_xj_new, npu_xj_add, npu_xj_go, npu_hgen, npu_hdone, npu_hres
        .ifdef NPU_PROF
        .global npu_prof_print, npu_prof_mark
        .endif
        .ifdef MOE_PROF
        .global npu_ring_ns, npu_rcnt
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
// process, its device address < 4 GiB. Of NPU_MEM_LEAST bytes at least: when a
// buffer of up to 128 KiB is freed, the kernel keeps its device addresses in a
// cache of the CPU (iova.c); wherever they lie, they cut the 4 GiB of the
// domain for the processes after this one, whose large buffers may not empty
// those caches (IOMMU_LIMIT_IOVA_ALIGNMENT: "failed to allocate IOVA")
npu_alloc:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x9, #NPU_MEM_LEAST
        cmp     x0, x9
        csel    x19, x0, x9, hs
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
// 32, one per core. K in s parts (s = 1 .. 16) of K' = ceil(K / s) channels
// rounded up to 32, the last part K - (s - 1) K' (each part adds its sums to
// the outputs of those before it, npu_task): the fewest that give a tile of
// the given tokens, else the largest tile. A tile's fp16 features fill the
// data banks, the 12 banks of 32 KiB but the weight banks (each pass over the
// weights serves one tile, so small tiles make the NPU wait for memory, while
// each part adds work). The weights stream through their banks as a ring, one
// group of 16 rows of K' at a time, e = K' / 32 KiB, and the NPU refills a
// bank only when every group in it is done: with too few banks a task hangs
// (a group waits for a bank that it holds itself), with a few more it runs
// but waits for each refill (up to half the speed). npu_wbanks holds the
// fewest banks at full speed for e = 1 .. 128 (a model of the ring that
// gives both the hangs and the measured speeds, results/npu-prompt.txt);
// npu_task gives the weights all banks a tile leaves, never fewer.
npu_kind:
        mov     x12, x4
        str     x1, [x0, #NK_K]
        str     x2, [x0, #NK_N]
        str     x2, [x0, #NK_NR]
        str     x3, [x0, #NK_PROJ]
        orr     x4, x1, x2
        tst     x4, #31
        b.ne    9f
        mov     x4, #3
        lsl     x5, x2, #NPU_KC_SH
        cmp     x1, x5
        b.lo    7f
        str     xzr, [x0, #NK_N0]       // few rows of many channels: all of
        stp     xzr, xzr, [x0, #(NK_N0 + 8)] // them on each core, for its parts
        stp     x2, x2, [x0, #NK_NCH]
        str     x2, [x0, #(NK_NCH + 16)]
        mov     x17, x4
        b       8f
7:      udiv    x5, x2, x4
        add     x5, x5, #31
        and     x5, x5, #~31            // rows of cores 0 and 1
        add     x6, x5, x5
        subs    x7, x2, x6              // rows of core 2
        b.le    9f
        str     xzr, [x0, #NK_N0]
        stp     x5, x6, [x0, #(NK_N0 + 8)]
        stp     x5, x5, [x0, #NK_NCH]
        str     x7, [x0, #(NK_NCH + 16)]
        mov     x17, #1
8:      str     x17, [x0, #NK_KC]
        ADR_L   x13, npu_wbanks
        mov     x8, #0                  // s
        mov     x14, #0                 // the largest tile so far, its s, K'
        mov     x15, #0
        mov     x16, #0
1:      add     x8, x8, x17             // (as many parts on each core)
        cmp     x8, #16
        b.hi    3f
        add     x9, x1, x8
        sub     x9, x9, #1
        udiv    x9, x9, x8
        add     x9, x9, #31
        and     x9, x9, #~31            // K'
        sub     x10, x8, #1
        mul     x10, x10, x9
        cmp     x10, x1
        b.hs    1b                      // no last part
        lsr     x10, x9, #5             // e: KiB of 16 weight rows of K' fp16
        cmp     x10, #128
        b.hi    1b
        sub     x10, x10, #1
        ldrb    w4, [x13, x10]          // weight banks w
        mov     x6, #12
        subs    x6, x6, x4
        b.le    1b
        lsl     x5, x6, #14             // data banks * 32768 / 2 bytes
        udiv    x5, x5, x9
        and     x5, x5, #~3             // Mt
        cmp     x5, x14
        b.ls    2f
        mov     x14, x5
        mov     x15, x8
        mov     x16, x9
2:      cmp     x5, x12
        b.lo    1b
        b       4f
3:      mov     x5, x14
        mov     x8, x15
        mov     x9, x16
        cmp     x5, #8
        b.lo    9f
4:      mov     x6, #512
        cmp     x5, x6
        csel    x5, x5, x6, ls
        str     x5, [x0, #NK_MT]
        str     x8, [x0, #NK_SPLIT]
        str     x9, [x0, #NK_KP]
        sub     x10, x8, #1
        msub    x10, x10, x9, x1
        str     x10, [x0, #NK_KL]
        mov     x0, #0
        ret
9:      mov     x0, #1
        ret

// uint64 npu_kind_cost(entry x0, uint64 B x1) -> x0: the time that the NPU
// takes for a pass of B tokens through a matmul with this split, in steps of
// 1/15 ns, in which it moves one value. The input, once for each core that
// reads it all; then the longer of the memory's part, the weights once a tile
// and the outputs once for a core's first part of K and twice for each part
// after it, and the products', 1536 a ns, with 3/4 of the outputs; and 6 us a
// task of a core. Fitted to the driver's times of 90 splits of Qwen4's matmuls,
// 34 to 256 tokens: 7% rms, 22% at most (results/npu-prompt.txt). Leaf.
npu_kind_cost:
        ldp     x9, x10, [x0, #NK_K]    // K, N
        ldr     x11, [x0, #NK_MT]
        add     x12, x1, x11
        sub     x12, x12, #1
        udiv    x12, x12, x11           // tiles
        ldr     x13, [x0, #NK_KC]
        ldr     x14, [x0, #NK_SPLIT]
        lsl     x15, x14, #1
        sub     x15, x15, x13           // 2 s - 1; of three copies 2 s - 3
        mul     x16, x10, x1
        mul     x15, x16, x15           // the outputs' values
        mul     x16, x16, x9
        add     x16, x16, x16, lsl #2
        add     x16, x15, x16, lsr #9   // the products' 15 / 1536
        sub     x16, x16, x15, lsr #2
        mul     x17, x9, x10
        madd    x17, x17, x12, x15
        cmp     x16, x17
        csel    x16, x16, x17, hi
        mul     x9, x9, x1              // the input: three cores read all of
        add     x17, x9, x9, lsl #1     // it, or each its own third
        mov     x15, #3
        udiv    x15, x14, x15
        cmp     x13, #1
        csel    x9, x17, x9, eq
        csel    x14, x14, x15, eq       // a core's parts
        mul     x14, x14, x12
        mov     x17, #(NPU_TASK_COST & 0xffff)
        movk    x17, #(NPU_TASK_COST >> 16), lsl #16
        madd    x14, x14, x17, x9
        add     x0, x14, x16
        ret

// int npu_kind_b(entry x0, uint64 K x1, uint64 N x2, uint64 proj x3, uint64 B
// x4) -> 0, or 1: npu_kind for passes of B tokens: of the splits for one to
// four tiles the fastest by npu_kind_cost
npu_kind_b:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        mov     x23, x4
        mov     x24, #0                 // tiles aimed at
        mov     x25, #-1                // the lowest cost so far, its tiles
        mov     x26, #0
1:      add     x24, x24, #1
        cmp     x24, #4
        b.hi    2f
        bl      3f
        cbnz    x0, 9f
        mov     x0, x19
        mov     x1, x23
        bl      npu_kind_cost
        cmp     x0, x25
        b.hs    1b
        mov     x25, x0
        mov     x26, x24
        b       1b
2:      mov     x24, x26
        bl      3f
9:      ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
3:      add     x4, x23, x24            // npu_kind for x24 tiles
        sub     x4, x4, #1
        udiv    x4, x4, x24
        add     x4, x4, #3
        and     x4, x4, #~3
        mov     x0, x19
        mov     x1, x20
        mov     x2, x21
        mov     x3, x22
        b       npu_kind

// void npu_ring_lay(uint64 B x0): the split of K in the layers of the ring for
// a prompt with passes of up to B tokens (npu_kind_b): each prompt converts
// them, while the layers with blocks of their own keep npu_init's split, made
// for passes of any size. It depends on B alone: a part's sums are rounded to
// fp16, so with the split of the prompt before it the same prompt would give
// other logits. Where the rows of a matmul lie otherwise than before, the
// blocks hold no layer any more (the first layers are then converted while
// the prompt waits). Before its first matmul.
npu_ring_lay:
        ADR_L   x9, npu_ring
        ldr     x9, [x9]
        cbnz    x9, 1f
        ret
1:      stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x23, x0
        ADR_L   x19, npu_kinds_r
        mov     x21, #0                 // matmul
        mov     x22, #0                 // another split
2:      ADR_L   x20, npu_kinds_t
        ldp     x1, x2, [x19, #NK_K]
        ldr     x3, [x19, #NK_PROJ]
        mov     x4, x23
        mov     x0, x20
        bl      npu_kind_b
        cbnz    x0, 8f
        ldr     x9, [x19, #NK_KOFF]     // what npu_kind does not know
        str     x9, [x20, #NK_KOFF]
        ldr     x9, [x19, #NK_NR]
        str     x9, [x20, #NK_NR]
        .irp    o, NK_KP, NK_SPLIT, NK_KL, NK_KC // the same rows in each part?
        ldr     x9, [x19, #\o]
        ldr     x10, [x20, #\o]
        cmp     x9, x10
        b.ne    6f
        .endr
        b       4f
6:      cbnz    x22, 4f                 // the first that moves: a list open
        mov     x22, #1                 // for this prompt ends
        ADR_L   x9, npu_rj
        ldr     x9, [x9]
        cmn     x9, #1
        b.eq    3f
        mov     x0, #0
        bl      npu_ring_close
3:      mov     x9, #-1
        ADR_L   x10, npu_rl
        stp     x9, x9, [x10]
4:      mov     x9, #0
5:      ldr     q0, [x20, x9]
        str     q0, [x19, x9]
        add     x9, x9, #16
        cmp     x9, #NK_SZ
        b.lo    5b
8:      add     x19, x19, #NK_SZ
        add     x21, x21, #1
        ADR_L   x9, npu_nmm
        ldr     x9, [x9]
        cmp     x21, x9
        b.lo    2b
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// int npu_init(uint64 B x0, uint64 n x1) -> 0 when the NPU takes the batched
// prompt's matmuls, else 1 (no rknpu device), 2 (not Qwen3, v6 or v7, or sizes
// the tiles do not fit), 3 (driver buffers) or 4 (the fp16 weights and
// NPU_MEM_SPARE exceed the available memory). n: the prompt's tokens, whose
// attention runs there too when its buffers fit the memory (npa_setup). B:
// the tokens of the prompt's largest pass; K is split
// for tiles of NPU_GOOD_TILE tokens, or of B where that is fewer (a short
// prompt fits one tile anyway, and the parts only add work), or of its first
// half where the pass runs as two halves. With only A55 cores in the pool the
// memory clock stays low (the DDR governor), and the NPU's reads of the
// parts' sums cost more there than a second pass over the weights: tiles of
// NPU_GOOD_TILE_A55. Prints the outcome. After model_init and tp_init: the
// fp16 weights are made by the thread pool.
npu_init:
        stp     x29, x30, [sp, #-144]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     x1, [sp, #104]          // n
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
        b.eq    1f                      // outputs stay f32 for the NPU: heads
        ldr     x2, [x19, #CTX_IS_HYB]  // of 128, or of 256 in v6
        cmp     x1, #256
        ccmp    x2, #0, #4, eq
        b.eq    .Lni_fail
1:      ldr     x1, [x19, #CTX_N_HEADS]
        ldr     x2, [x19, #CTX_N_KV_HEADS]
        udiv    x1, x1, x2
        tbnz    x1, #0, .Lni_fail
        bl      npu_open
        mov     x1, x0
        mov     x0, #1
        cbnz    x1, .Lni_fail
        ldr     x0, [x19, #CTX_IS_MOE]  // matmuls of a layer: Q/K/V, O, gate/up
        ldr     x2, [x19, #CTX_IS_HYB]  // and down, or with experts Q/K/V and O
        cmp     x0, #0                  // (the experts stay on the threads); v6:
        ccmp    x2, #0, #0, ne          // the fused projection, O, the shared
        mov     x0, #2                  // expert's gate/up and down
        mov     x1, #4
        csel    x0, x0, x1, eq
        ldr     x2, [x19, #CTX_IS_Q4]   // v7: and the down and up of the
        cmp     x2, #0                  // streams' mixers, of the attention
        mov     x1, #9                  // and of the MLP (5 .. 8, after 4)
        csel    x0, x1, x0, ne
        ADR_L   x9, npu_nmm
        str     x0, [x9]
        ADR_L   x20, npu_kinds
.Lni_kinds:
        ldr     x9, [x19, #CTX_IS_HYB]
        cbnz    x9, .Lni_kinds6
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
        ADR_L   x9, npu_nmm
        ldr     x9, [x9]
        cmp     x9, #4
        b.lo    1f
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
1:
.Lni_kok:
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
        // input bytes, output bytes and tasks of its matmuls (npu_nmm)
        mov     x21, #0                 // offset of the matmul in the block
        mov     x26, #0                 // matmul
1:      mov     x9, #NK_SZ
        madd    x9, x26, x9, x20
        cmp     x26, #4                 // v7: 4 runs in 0's place (below)
        b.eq    .Lni_lay_next
        str     x21, [x9, #NK_KOFF]
        ldp     x1, x2, [x9, #NK_K]
        mul     x3, x1, x2
        add     x21, x21, x3, lsl #1
.Lni_lay_next:
        add     x26, x26, #1
        ADR_L   x9, npu_nmm
        ldr     x9, [x9]
        cmp     x26, x9
        b.lo    1b
        ldr     x9, [x19, #CTX_IS_HYB]  // v6: the fused projection of an
        cbz     x9, .Lni_koff           // attention layer where a DeltaNet
        ldr     x10, [x20, #NK_KOFF]    // layer's is (it has no more rows:
        str     x10, [x20, #(4 * NK_SZ + NK_KOFF)] // .Lni_kinds6)
.Lni_koff:
        mov     x9, x20                 // the ring's layers: the same at first
        ADR_L   x10, npu_kinds_r
        mov     x11, #(NPU_NK * NK_SZ)
1:      ldp     q0, q1, [x9], #32
        stp     q0, q1, [x10], #32
        subs    x11, x11, #32
        b.ne    1b
        // buffers: per IOMMU domain those of a pass in two slots (NPU_BATCH
        // tokens, and NPU_BATCH / 2 for the second half of a pipelined pass);
        // the layers' weights fill the domains in order. First the memory:
        // the weights are pinned
        mov     x0, #NPU_BATCH
        ADR_L   x1, npu_io
        bl      npu_sizes
        mov     x0, #(NPU_BATCH / 2)
        ADR_L   x1, npu_io + (NB_N * 8)
        bl      npu_sizes
        // the attention: the tokens slot 0 holds (the pass, or its first half
        // when it runs as two) and slot 1 (the second half)
        ldr     x0, [sp, #96]           // B
        add     x9, x0, #1
        lsr     x9, x9, #1
        add     x9, x9, #3
        and     x9, x9, #~3             // n0
        add     x9, x9, #15
        and     x9, x9, #~15
        str     x9, [sp, #120]          // a half
        add     x9, x0, #15
        and     x9, x9, #~15
        str     x9, [sp, #112]          // the pass
        cmp     x0, #(2 * NPU_MIN_B)
        b.lo    1f
        bl      npu_pipe_ok
        cbz     x0, 1f
        ldr     x9, [sp, #120]
        str     x9, [sp, #112]
1:      ldr     x0, [sp, #104]          // n
        mov     x1, x21
        ldp     x2, x3, [sp, #112]
        bl      npa_setup
        str     x0, [sp, #112]          // the K and V of a layer
        add     x21, x21, x0
        // blocks of weights: one per layer, or in v6 and v7 (one piece per
        // pass, layer by layer: q35_prefill) as many as --npu-mem
        // (NPU_MEM_DEF MiB without it) and the memory leave, at least two
2:      ldr     x0, [x19, #CTX_N_LAYERS]
        str     x0, [sp, #128]
        ldr     x9, [x19, #CTX_IS_HYB]
        cbz     x9, 21f
        ADR_L   x9, npu_mem_cap         // MiB + 1, 0: NPU_MEM_DEF
        ldr     x9, [x9]
        mov     x10, #(NPU_MEM_DEF + 1)
        cmp     x9, #0
        csel    x9, x10, x9, eq
        sub     x9, x9, #1
        lsl     x9, x9, #20
        udiv    x9, x9, x21
        cmp     x9, #2
        mov     x10, #2
        csel    x9, x9, x10, hs
        cmp     x9, x0
        csel    x9, x9, x0, lo
        str     x9, [sp, #128]
21:     ldr     x0, [sp, #128]
        mul     x28, x0, x21            // weight bytes (and K and V)
        ADR_L   x9, npu_mem0            // (read at the start, main.s)
        ldr     x0, [x9]
        cbz     x0, 1f                  // unknown: no check
        mov     x1, #NPU_MEM_SPARE
        add     x1, x28, x1, lsl #20
        ADR_L   x9, npu_io              // the slots' attention buffers in each
        ldr     x10, [x9, #(4 * 8)]     // domain: about one per 3 GiB of
        ldr     x11, [x9, #(9 * 8)]     // weights, and one
        add     x10, x10, x11
        lsr     x11, x28, #30
        mov     x12, #3
        udiv    x11, x11, x12
        madd    x1, x11, x10, x1
        add     x1, x1, x10
        cmp     x1, x0
        b.ls    1f
        ldr     x9, [x19, #CTX_IS_HYB]  // too much: v6 and v7 one block fewer,
        cbz     x9, 22f                 // down to two
        ldr     x9, [sp, #128]
        cmp     x9, #2
        b.ls    22f
        sub     x9, x9, #1
        str     x9, [sp, #128]
        b       21b
22:     ADR_L   x9, npa_on              // too much: the attention stays on the
        ldr     x10, [x9]               // CPU, or the NPU is off
        mov     x0, #4
        cbz     x10, .Lni_fail
        str     xzr, [x9]
        ldr     x10, [sp, #112]
        sub     x21, x21, x10
        str     xzr, [sp, #112]
        ADR_L   x9, npu_io
        str     xzr, [x9, #(4 * 8)]
        str     xzr, [x9, #(9 * 8)]
        b       2b
1:      cbz     x0, 13f                 // PLE's block too, else its matmuls stay
        ADR_L   x9, npu_ple             // on the CPU
        ldr     x10, [x9]
        add     x1, x1, x10
        cmp     x1, x0
        b.ls    14f
        str     xzr, [x9]
        sub     x1, x1, x10
14:     ADR_L   x9, npu_nx              // and the experts' (npux.s), or that
        ldr     x10, [x9]               // without places for weights converted
        add     x1, x1, x10             // ahead, or none
        cmp     x1, x0
        b.ls    13f
        sub     x1, x1, x10
        bl      nx_fewer
        add     x1, x1, x10
        cmp     x1, x0
        csel    x10, x10, xzr, ls
        ADR_L   x9, npu_nx
        str     x10, [x9]
13:     bl      sys_clock_ns
        mov     x27, x0
        mov     x9, #NPU_DOM_MIB        // layers per domain: the driver's
        lsl     x9, x9, #20             // buffers are unaligned, so the domain's
        ADR_L   x10, npu_io             // addresses but those of the pass
        mov     x11, #0                 // buffers of the two slots
3:      ldr     x12, [x10, x11, lsl #3]
        sub     x9, x9, x12
        add     x11, x11, #1
        cmp     x11, #(2 * NB_N)
        b.lo    3b
        ADR_L   x10, npu_ple
        ldr     x10, [x10]
        sub     x9, x9, x10
        ADR_L   x10, npu_nx
        ldr     x10, [x10]
        sub     x9, x9, x10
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
        ldr     x25, [sp, #128]         // x25 = pending layers (blocks), in order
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
        cbnz    x24, 31f                // PLE's block, in domain 0 beside the
        bl      npu_ple_alloc           // buffers of a pass, and the experts'
        bl      npu_nx_alloc
31:     cmp     x24, #0                 // the domain's layers, by the threads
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
        // v6, v7 with fewer blocks than layers: the layers from the count of
        // blocks on use the last two blocks in turn (npu_ring), their
        // npu_wbufs and npu_ldom copies of those (npu_release skips them)
        ldr     x9, [sp, #128]          // blocks
        ldr     x10, [x19, #CTX_N_LAYERS]
        sub     x11, x9, #2
        cmp     x9, x10
        csel    x11, x10, x11, hs       // the layers that keep their block
        ADR_L   x12, npu_nres
        str     x11, [x12]
        b.hs    7f
        ADR_L   x12, npu_ring
        mov     x13, #1
        str     x13, [x12]
        ADR_L   x13, npu_bg             // the side threads' work between jobs
        ADR_L   x12, tp_n_side
        ldr     x12, [x12]
        cmp     x12, #0
        csel    x13, x13, xzr, ne
        ADR_L   x12, tp_side_bg
        str     x13, [x12]
        mov     x13, #-1
        ADR_L   x12, npu_rl             // no layer in either block yet, no list
        stp     x13, x13, [x12]
        ADR_L   x12, npu_rj
        str     x13, [x12]
        mov     x12, x9                 // layer
5:      cmp     x12, x10
        b.hs    7f
        sub     x13, x12, x11
        and     x13, x13, #1
        add     x13, x13, x11           // its block
        ADR_L   x14, npu_wbufs
        mov     x15, #NB_SZ
        madd    x16, x13, x15, x14
        madd    x17, x12, x15, x14
        ldp     x0, x1, [x16]
        stp     x0, x1, [x17]
        ldp     x0, x1, [x16, #16]
        stp     x0, x1, [x17, #16]
        ldr     x0, [x16, #32]
        str     x0, [x17, #32]
        ADR_L   x14, npu_ldom
        ldrb    w0, [x14, x13]
        strb    w0, [x14, x12]
        add     x12, x12, #1
        b       5b
7:
        // fp16 weights: every layer, every matmul, one item per 16 rows; of the
        // ring's layers the first two, one a block, or, without copies of the
        // rows in memory, all of them: the page cache then has the rows that
        // each prompt converts again (and the blocks the last two layers)
        mov     x22, #0                 // layer
2:      ldr     x0, [x19, #CTX_N_LAYERS]
        ADR_L   x9, g_mm_delta
        ldr     x9, [x9]
        cbz     x9, 21f
        ADR_L   x9, npu_nres
        ldr     x9, [x9]
        add     x9, x9, #2
        cmp     x9, x0
        csel    x0, x9, x0, lo
21:     cmp     x22, x0
        b.hs    4f
        mov     x23, #0                 // matmul
3:      cmp     x23, #4                 // v7: 4 runs in 0's place
        b.eq    .Lni_cv_next
        mov     x0, x22
        mov     x1, x23
        bl      npu_conv_mm
.Lni_cv_next:
        add     x23, x23, #1
        ADR_L   x9, npu_nmm
        ldr     x9, [x9]
        cmp     x23, x9
        b.lo    3b
        ADR_L   x9, npu_nrt             // the router's rows
        ldr     x9, [x9]
        cbz     x9, 31f
        mov     x0, x22
        mov     x1, #NPU_M_RT
        bl      npu_conv_mm
31:     ADR_L   x0, npu_wbufs           // the layer's weights to memory
        mov     x9, #NB_SZ
        madd    x0, x22, x9, x0
        ldr     x0, [x0, #NB_PTR]
        mov     x1, x21
        mov     x2, #0                  // clean
        bl      npu_cm
        ADR_L   x9, npu_nres            // a layer of the ring: its block
        ldr     x9, [x9]                // holds it now
        subs    x10, x22, x9
        b.lo    6f
        and     x10, x10, #1
        ADR_L   x9, npu_rl
        str     x22, [x9, x10, lsl #3]
6:      add     x22, x22, #1
        b       2b
4:      bl      npu_ple_conv            // PLE's rows
        ldr     x0, [x19, #CTX_IS_MOE]  // experts: the file's pages that the
        cbz     x0, 44f                 // conversion read out of this process
        ADR_L   x9, g_mm_delta          // again, as after model_init, but
        ldr     x9, [x9]                // without copies in memory, when the
        cbz     x9, 44f                 // ring and the threads read them
        ldr     x0, [x19, #CTX_MMAP_BASE]
        ldr     x1, [x19, #CTX_MMAP_SIZE]
        mov     x2, #MADV_DONTNEED
        bl      sys_madvise
44:     bl      sys_clock_ns
        sub     x27, x0, x27
        mov     x0, #2
        ADR_L   x1, msg_npu_on
        bl      write_cstr
        ADR_L   x9, npa_on
        ldr     x9, [x9]
        cbz     x9, 42f
        mov     x0, #2
        ADR_L   x1, msg_npu_att
        bl      write_cstr
42:     mov     x0, #2
        ADR_L   x1, msg_npu_on2
        bl      write_cstr
        ldr     x0, [x19, #CTX_N_LAYERS] // the weights (without K and V)
        ldr     x1, [sp, #112]
        sub     x1, x21, x1
        mul     x1, x0, x1
        mov     x0, #2
        lsr     x1, x1, #20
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
        ADR_L   x9, npu_ring            // the ring: the layers that keep their
        ldr     x9, [x9]                // blocks, the others, the bytes pinned
        cbz     x9, 43f
        mov     x0, #2
        ADR_L   x1, msg_npu_r1
        bl      write_cstr
        ADR_L   x9, npu_nres
        ldr     x1, [x9]
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_npu_r2
        bl      write_cstr
        ADR_L   x9, npu_nres
        ldr     x9, [x9]
        ldr     x1, [x19, #CTX_N_LAYERS]
        sub     x1, x1, x9
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_npu_r3
        bl      write_cstr
        ADR_L   x9, npu_ple
        ldr     x9, [x9]
        add     x1, x28, x9
        ADR_L   x9, npu_nx
        ldr     x9, [x9]
        add     x1, x1, x9
        lsr     x1, x1, #20
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_npu_r4
        bl      write_cstr
43:     mov     x22, #0                 // the lines of the pass buffers out of
        ADR_L   x9, npu_ndom            // the caches before the first job: a
        ldr     x23, [x9]               // dirty one left since their pages were
        lsl     x23, x23, #1            // allocated could reach memory over
        mov     x9, #NB_N               // what the NPU writes there (about 1 %
        mul     x23, x23, x9            // of runs on one core: another layer 0)
5:      cmp     x22, x23
        b.hs    6f
        ADR_L   x9, npu_bufs
        mov     x10, #NB_SZ
        madd    x9, x22, x10, x9
        ldr     x0, [x9, #NB_PTR]
        ldr     x1, [x9, #NB_SIZE]
        add     x22, x22, #1
        cbz     x0, 5b
        cbz     x1, 5b
        mov     x2, #1                  // clean and invalidate
        bl      npu_cm
        b       5b
6:      ADR_L   x9, npu_nx              // and those of npux.s's block
        ldr     x1, [x9]
        cbz     x1, 7f
        ADR_L   x9, npu_nxb
        ldr     x0, [x9, #NB_PTR]
        mov     x2, #1
        bl      npu_cm
7:      bl      npu_helper_start
        ADR_L   x9, g_npu_on
        mov     x0, #1
        str     x0, [x9]
        mov     x0, #0
        b       .Lni_ret
.Lni_kinds6:
        // v6, the matmuls of a layer from its descriptor's offsets (NK_PROJ):
        // 0 the fused projection of a DeltaNet layer (q, k, v, z), 1 the
        // output projection, 2 the shared expert's gate/up (and the router's
        // rows: npu_nrt), 3 its down, and
        // 4 the fused projection of an attention layer (q, k, v, gate), which
        // takes the place of 0 in the layer's block: no more rows than it
        mov     x0, x20
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_NKH]
        ldr     x3, [x19, #CTX_NVH]
        add     x2, x2, x3
        lsl     x2, x2, #8
        mov     x3, #D_PROJ
        mov     x4, x22
        bl      npu_kind
        mov     x21, x0
        add     x0, x20, #NK_SZ
        ldr     x1, [x19, #CTX_Q_DIM]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #D_O
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        add     x0, x20, #(2 * NK_SZ)
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_SH_DIM]
        ldr     x9, [x19, #CTX_N_EXP]   // and after them the router's rows
        tst     x9, #31
        csel    x9, x9, xzr, eq
        ADR_L   x10, npu_nrt
        str     x9, [x10]
        add     x2, x9, x2, lsl #1
        mov     x3, #D_SHGU
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        add     x0, x20, #(3 * NK_SZ)
        ldr     x1, [x19, #CTX_SH_DIM]
        ldr     x2, [x19, #CTX_DIM]
        mov     x3, #D_SHD
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        add     x0, x20, #(4 * NK_SZ)
        ldr     x1, [x19, #CTX_DIM]
        ldr     x2, [x19, #CTX_Q_DIM]
        ldr     x3, [x19, #CTX_KV_DIM]
        add     x2, x2, x3
        lsl     x2, x2, #1
        mov     x3, #D_PROJ
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        ldr     x9, [x20, #NK_N]        // rows of 4 <= rows of 0
        ldr     x10, [x20, #(4 * NK_SZ + NK_N)]
        cmp     x10, x9
        cinc    x21, x21, hi
        ldr     x9, [x19, #CTX_IS_Q4]
        cbz     x9, .Lni_kok
        // v7, the mixers of the streams (q35_mixn), from the v7 descriptor's
        // offsets: 5 the attention mixer's down and inject rows (K = HC dim,
        // N = lr + HC rounded up to 32, zero rows after those of the file:
        // NK_NR), 6 its up (K = lr, N = HC dim), 7 and 8 the MLP mixer's
        ldr     x9, [x19, #CTX_DIM]
        lsl     x9, x9, #2              // HC dim (HC = 4)
        mov     x10, #(NPU_ZROW / 17 * 16)
        cmp     x9, x10                 // npu_zrow holds a row of K = HC dim
        cinc    x21, x21, hi
        add     x0, x20, #(5 * NK_SZ)
        mov     x1, x9
        ldr     x2, [x19, #CTX_HC_LR]
        add     x2, x2, #(HC + 31)
        and     x2, x2, #~31
        mov     x3, #D7_ADI
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        add     x0, x20, #(6 * NK_SZ)
        ldr     x1, [x19, #CTX_HC_LR]
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        mov     x3, #D7_AUP
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        add     x0, x20, #(7 * NK_SZ)
        ldr     x1, [x19, #CTX_DIM]
        lsl     x1, x1, #2
        ldr     x2, [x19, #CTX_HC_LR]
        add     x2, x2, #(HC + 31)
        and     x2, x2, #~31
        mov     x3, #D7_FDI
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        add     x0, x20, #(8 * NK_SZ)
        ldr     x1, [x19, #CTX_HC_LR]
        ldr     x2, [x19, #CTX_DIM]
        lsl     x2, x2, #2
        mov     x3, #D7_FUP
        mov     x4, x22
        bl      npu_kind
        orr     x21, x21, x0
        ldr     x9, [x19, #CTX_HC_LR]   // the rows of down and inject
        add     x9, x9, #HC
        str     x9, [x20, #(5 * NK_SZ + NK_NR)]
        str     x9, [x20, #(7 * NK_SZ + NK_NR)]
        // PLE's keys and values, whose input is the same: K = dim, N = (HC + 1)
        // dim (npu_ple: the bytes of the block of its own)
        ADR_L   x9, npu_ple
        str     xzr, [x9]
        bl      nx_bytes                // the experts' block (npux.s)
        ADR_L   x9, npu_nx
        str     x0, [x9]
        ldr     x9, [x19, #CTX_Q4F]
        tbz     x9, #1, .Lni_kok        // Q4F_PLE
        add     x0, x20, #(NPU_M_PLE * NK_SZ)
        ldr     x1, [x19, #CTX_DIM]
        add     x2, x1, x1, lsl #2
        mov     x3, #0
        mov     x4, x22
        bl      npu_kind
        cbnz    x0, .Lni_kok
        ldr     x9, [x20, #(NPU_M_PLE * NK_SZ + NK_K)]
        ldr     x10, [x20, #(NPU_M_PLE * NK_SZ + NK_N)]
        mul     x9, x9, x10
        lsl     x9, x9, #1
        ADR_L   x10, npu_ple
        str     x9, [x10]
        b       .Lni_kok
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
        ldp     x29, x30, [sp], #144
        ret

// void npu_sizes(uint64 B x0, uint64 *io x1): the bytes of the buffers of a
// pass of B tokens, for the matmuls of a layer (npu_nmm) and PLE's the most:
// input, outputs, register lists, task table. Leaf.
npu_sizes:
        ADR_L   x9, npu_kinds
        mov     x2, #0                  // input bytes
        mov     x3, #0                  // output bytes
        mov     x4, #0                  // tasks
        ADR_L   x5, npu_nmm
        ldr     x5, [x5]
        ADR_L   x10, npu_ple            // (in v7 its entry follows theirs)
        ldr     x10, [x10]
        cmp     x10, #0
        cinc    x5, x5, ne
1:      ldp     x10, x11, [x9, #NK_K]   // K, N
        ldr     x12, [x9, #NK_MT]
        ldr     x13, [x9, #NK_SPLIT]
        add     x14, x0, x12
        sub     x14, x14, #1
        udiv    x14, x14, x12           // tiles
        cmp     x14, #4                 // (npu_kind_b may take up to four)
        mov     x15, #4
        csel    x15, x14, x15, hi
        add     x15, x0, x15, lsl #2    // rows with the padding of the tiles
        mul     x16, x15, x10
        lsl     x16, x16, #1
        cmp     x16, x2
        csel    x2, x16, x2, hi
        ldr     x6, [x9, #NK_KC]
        mul     x16, x15, x11
        lsl     x16, x16, #1
        mul     x16, x16, x6
        cmp     x16, x3
        csel    x3, x16, x3, hi
        mul     x16, x14, x13
        add     x16, x16, x16, lsl #1   // three cores (or that share them)
        cmp     x16, x4
        csel    x4, x16, x4, hi
        add     x9, x9, #NK_SZ
        subs    x5, x5, #1
        b.ne    1b
        mov     x10, #(16 * 3 * 4)      // (npu_kind_b: up to 16 parts, four tiles)
        cmp     x4, x10
        csel    x4, x4, x10, hs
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
        mov     x22, #0                 // NB_IN, NB_OUT, NB_RC, NB_TASK, NB_ATT
1:      ldr     x0, [x21, x22, lsl #3]  // of slot 0, then of slot 1
        cbz     x0, 2f                  // (no attention buffers)
        mov     x9, #NB_N
        udiv    x10, x22, x9
        msub    x10, x10, x9, x22       // which
        mov     x1, #NPU_MEM_PAGES
        cmp     x10, #2
        mov     x9, #NPU_MEM_UNCACHED
        csel    x1, x9, x1, eq
        mov     x9, #NPU_MEM_KMAP
        cmp     x10, #3
        csel    x1, x9, x1, eq
        mov     x9, #NB_SZ
        madd    x2, x22, x9, x20
        mov     x3, x19
        bl      npu_alloc
        cbnz    x0, 9f
2:      add     x22, x22, #1
        cmp     x22, #(2 * NB_N)
        b.lo    1b
        mov     x0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void npu_ple_alloc(void): the block of PLE's weights (npu_ple bytes) in IOMMU
// domain 0, the current one, from the dma-heap when it is open, else from the
// driver; without it npu_ple = 0
npu_ple_alloc:
        ADR_L   x9, npu_ple
        ldr     x0, [x9]
        cbz     x0, 9f
        stp     x29, x30, [sp, #-16]!
        ADR_L   x2, npu_wbufs + (NPU_L_PLE * NB_SZ)
        ADR_L   x9, npu_heap_fd
        ldr     x9, [x9]
        tbnz    x9, #63, 1f
        mov     x1, x2
        bl      npu_heap_alloc
        b       2f
1:      mov     x1, #NPU_MEM_PAGES
        mov     x3, #0
        bl      npu_alloc
2:      cbz     x0, 3f
        ADR_L   x9, npu_ple
        str     xzr, [x9]
3:      ldp     x29, x30, [sp], #16
9:      ret

// void npu_nx_alloc(void): the block of npux.s (npu_nx bytes) as PLE's, and the
// register lists and the task table of its jobs; without them npu_nx = 0
npu_nx_alloc:
        ADR_L   x9, npu_nx
        ldr     x0, [x9]
        cbz     x0, 9f
        stp     x29, x30, [sp, #-16]!
        ADR_L   x2, npu_nxb
        ADR_L   x9, npu_heap_fd
        ldr     x9, [x9]
        tbnz    x9, #63, 1f
        mov     x1, x2
        bl      npu_heap_alloc
        b       2f
1:      mov     x1, #NPU_MEM_PAGES
        mov     x3, #0
        bl      npu_alloc
2:      cbnz    x0, 3f
        mov     x0, #(3 * NPU_XT * NPU_TASK_STRIDE)
        mov     x1, #NPU_MEM_UNCACHED
        ADR_L   x2, npu_nxb + NB_SZ
        mov     x3, #0
        bl      npu_alloc
        cbnz    x0, 3f
        mov     x0, #(3 * NPU_XT * 40 + 64)
        mov     x1, #NPU_MEM_KMAP
        ADR_L   x2, npu_nxb + 2 * NB_SZ
        mov     x3, #0
        bl      npu_alloc
        cbnz    x0, 3f
        ADR_L   x9, tp_n_side           // the side threads' work between jobs
        ldr     x9, [x9]
        cbz     x9, 21f
        ADR_L   x9, npu_bg
        ADR_L   x10, tp_side_bg
        str     x9, [x10]
21:     mov     x0, #1
        b       4f
3:      ADR_L   x9, npu_nx
        str     xzr, [x9]
        mov     x0, #0
4:      bl      nx_init
        ldp     x29, x30, [sp], #16
9:      ret

// void npu_ple_conv(void): PLE's key rows (HC dim) and after them its value
// rows (dim) into that block in fp16, by the pool, from their BF16 rows
// (q4_pkv16) or else the F32 ones of the file
npu_ple_conv:
        ADR_L   x9, npu_ple
        ldr     x9, [x9]
        cbnz    x9, 1f
        ret
1:      stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        bl      q4_pkv16
        mov     x19, x0                 // the keys' rows, the values', the type
        mov     x20, x1
        mov     x21, #3
        ADR_L   x9, g_ctx
        cbnz    x0, 2f
        ldr     x10, [x9, #CTX_MMAP_BASE]
        ldr     w11, [x10, #HDR7_PLE]
        ldr     x12, [x9, #CTX_DESC7]
        add     x12, x12, x11, lsl #7
        ldr     x19, [x12, #D7_PK]
        add     x19, x19, x10
        ldr     x20, [x12, #D7_PV]
        add     x20, x20, x10
        mov     x21, #4
2:      ldr     x22, [x9, #CTX_DIM]
        ADR_L   x10, npu_kinds + (NPU_M_PLE * NK_SZ)
        ADR_L   x11, npu_cv
        ldp     x12, x13, [x10, #NK_K]
        stp     x19, x12, [x11]
        ADR_L   x14, npu_wbufs + (NPU_L_PLE * NB_SZ)
        ldr     x14, [x14, #NB_PTR]
        stp     x14, x13, [x11, #16]
        ldr     x12, [x10, #NK_KP]
        stp     x12, x21, [x11, #32]
        ldr     x12, [x10, #NK_KL]
        stp     x12, x13, [x11, #48]
        str     xzr, [x11, #64]
        ADR_L   x0, npu_conv_gitem
        lsr     x1, x22, #2             // HC dim rows (HC = 4), 16 a group
        bl      tp_for
        ADR_L   x11, npu_cv             // the values' rows as if the matmul's
        lsl     x12, x22, #2            // row 0 came HC dim rows before them
        mul     x12, x12, x22
        sub     x13, x21, #2            // (2 bytes a value, or 4)
        lsl     x12, x12, x13
        sub     x12, x20, x12
        str     x12, [x11]
        lsr     x12, x22, #2
        str     x12, [x11, #64]
        ADR_L   x0, npu_conv_gitem
        lsr     x1, x22, #4
        bl      tp_for
        ldp     x21, x22, [sp, #32]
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
        ADR_L   x9, npu_ring            // the ring's copies of the last two
        ldr     x10, [x9]               // blocks are not mapped again
        cbz     x10, 4f
        str     xzr, [x9]
        ADR_L   x9, npu_nres
        ldr     x10, [x9]
        add     x10, x10, #2
        ADR_L   x11, g_ctx
        ldr     x11, [x11, #CTX_N_LAYERS]
        ADR_L   x12, npu_wbufs
        mov     x13, #NB_SZ
5:      cmp     x10, x11
        b.hs    4f
        madd    x14, x10, x13, x12
        str     xzr, [x14, #NB_PTR]
        add     x10, x10, #1
        b       5b
4:      ADR_L   x19, npu_ple
        str     xzr, [x19]
        mov     x0, #0
        bl      nx_init
        ADR_L   x19, npu_bufs           // npu_wbufs follows it
        mov     x20, #(NPU_MAX_DOM * 2 * NB_N + MAX_LAYERS + 1 + 3)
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

// uint64 npu_prompt_save(void) -> npa_on: after npu_init, the state each
// prompt of --serve starts from (main.s): the prompt's attention on the NPU
// or on the threads. Leaf.
npu_prompt_save:
        ADR_L   x9, npa_on
        ldr     x0, [x9]
        ADR_L   x9, npa_on0
        str     x0, [x9]
        mov     x10, #1                 // there may be a next prompt
        ADR_L   x9, npu_rnext           // (npu_ring_ready)
        str     x10, [x9]
        ret

// void npu_prompt_reset(void): a new prompt of --serve from position 0: the
// NPU's K and V layouts empty, and its attention as after npu_init (npa_pass
// keeps it on the threads for the rest of a prompt that does not fit the
// layouts or the slots). Leaf.
npu_prompt_reset:
        ADR_L   x9, npa_on0
        ldr     x0, [x9]
        ADR_L   x9, npa_on
        str     x0, [x9]
        ADR_L   x9, npa_pos
        str     xzr, [x9]
        ret

// void npa_rewind(void): the next pass at position 0 again, into the K and V
// layouts of another layer: the prompt of a model with experts runs layer by
// layer, each layer's passes from position 0 (moe_prefill). Leaf.
npa_rewind:
        ADR_L   x9, npa_pos
        str     xzr, [x9]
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

// void npu_conv_item(uint64 g x0, const uint64 *rec x1): rows 16 g .. 16 g + 15
// of the matmul in rec (npu_conv_rec; zeros for those past its rows in the
// file) into fp16 group g of each part of K' channels (the last one of
// K_l = K - (s - 1) K'): part j at j * N * K' * 2, in it row 16 g + r at
// 16 g * K_j * 2 + 64 r, block b of 32 channels at 1024 b. Q8_0 rows (K
// int8, then K / 32 fp16 scales): the products q * scale are rounded once
// to fp16 (FP16 SCVTF and FMUL), as an fp32 product rounded to fp16 would
// be; then the group's lines are cleaned to memory, while the core still
// has them (the ring relies on that). Q4_0 / Q4_K: npu_conv_q4. The copies
// in memory of a v6 or v7 file's rows: npu_conv_r4.
npu_conv_item:
        mov     x9, x1
        ldp     x1, x2, [x9]            // rows, K
        ldp     x3, x15, [x9, #16]      // fp16 block, N
        ldp     x16, x10, [x9, #32]     // K', weight type
        cmp     x10, #NPU_T_R8
        b.hs    npu_conv_r4
        cbnz    x10, npu_conv_q4
        add     x4, x2, x2, lsr #4      // Q8_0 row stride
        lsl     x5, x0, #4
        madd    x1, x5, x4, x1          // row 16 g
        mul     x12, x5, x16
        add     x3, x3, x12, lsl #1     // group g of part 0
        ldp     x9, x12, [x9, #48]      // K_l; rows in the file, of them in
        sub     x5, x12, x5             // this group (zero rows after those: a
        mul     x15, x15, x16           // padded N, NK_NR)
        lsl     x15, x15, #1            // bytes of a part
        lsr     x17, x16, #5            // blocks of a part
        sub     x11, x16, x9
        mul     x0, x0, x11
        lsl     x0, x0, #5              // group g of the last part: 16 g (K' - K_l)
        lsr     x11, x9, #5             // * 2 bytes before where part 0's would be;
        mov     x6, #0                  // K_l / 32 blocks
1:      madd    x12, x6, x4, x1         // row r of the group: its int8
        add     x13, x12, x2            // its scales
        cmp     x6, x5
        b.lt    4f
        ADR_L   x12, npu_zrow           // past the file's rows: zeros
        add     x13, x12, x2
4:      add     x8, x3, x6, lsl #6      // its 64 bytes in block 0 of part 0
        add     x10, x2, x16
        sub     x10, x10, #1
        udiv    x10, x10, x16           // parts
2:      mov     x14, x8
        mov     x7, x17
        cmp     x10, #1
        b.ne    3f
        sub     x14, x8, x0             // the last part
        mov     x7, x11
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
.Lnc_clean:
        add     x10, x2, x16            // the group's lines to memory, part
        sub     x10, x10, #1            // by part: 16 lines a block of 32
        udiv    x10, x10, x16           // channels
        mov     x8, x3
5:      mov     x14, x8
        mov     x7, x17
        cmp     x10, #1
        b.ne    6f
        sub     x14, x8, x0             // the last part
        mov     x7, x11
6:      lsl     x7, x7, #4
7:      dc      cvac, x14
        add     x14, x14, #64
        subs    x7, x7, #1
        b.ne    7b
        add     x8, x8, x15
        subs    x10, x10, #1
        b.ne    5b
        dsb     sy
        ret

// npu_conv_r4: npu_conv_item (x9 = rec, x10 = the type) for the copies in
// memory that the threads read, groups of 4 rows: repack_q8_0_4x4 (matmul.s),
// repack_q6_0_4x4 and repack_q5_0_4x4 (matmulq60.s), K % 64 == 0. Their codes
// and scales are those of the file's rows, and so is every fp16 value. The
// code vectors c0 .. c7 of a block (4 codes of each row in one) come out of 6
// or 5 bits as 4 c or 8 c. v4 has the fp16 number 1.5 * 2^n whose last bit is
// worth 1, 1/4 or 1/8: such a code added to its bits gives that number + c,
// and FSUB leaves c, exactly.
        .macro  R4TRN d0, d1, d2, d3, c0, c1, c2, c3 // 16 weights of rows 0..3
        trn1    v16.4s, v\c0\().4s, v\c1\().4s
        trn2    v17.4s, v\c0\().4s, v\c1\().4s
        trn1    v18.4s, v\c2\().4s, v\c3\().4s
        trn2    v19.4s, v\c2\().4s, v\c3\().4s
        trn1    v\d0\().2d, v16.2d, v18.2d
        trn1    v\d1\().2d, v17.2d, v19.2d
        trn2    v\d2\().2d, v16.2d, v18.2d
        trn2    v\d3\().2d, v17.2d, v19.2d
        .endm

        .macro  R4ROW r, a, b           // row r's 32 weights of a block, a line
        saddw   v16.8h, v4.8h, v\a\().8b // written whole: in halves, with those
        saddw2  v17.8h, v4.8h, v\a\().16b // of other lines between, the core
        saddw   v18.8h, v4.8h, v\b\().8b // reads each line from memory first
        saddw2  v19.8h, v4.8h, v\b\().16b // (four A76: 8 GB/s instead of 12)
        .irp    v, v16.8h, v17.8h, v18.8h, v19.8h
        fsub    \v, \v, v4.8h
        .endr
        .irp    v, v16.8h, v17.8h, v18.8h, v19.8h
        fmul    \v, \v, v6.h[\r]
        .endr
        stp     q16, q17, [x14, #(64 * \r)]
        stp     q18, q19, [x14, #(64 * \r + 32)]
        .endm

        .macro  R4BLK name, fb          // the pairs of blocks of 4 rows: their
\name:  ldr     d7, [x1, #8]            // 8 scales, then the first block's codes
        ldr     d6, [x1], #16           // and the second's
        mov     x20, #2
2:      .if     \fb == 0
        ldp     q24, q25, [x1], #32
        ldp     q26, q27, [x1], #32
        ldp     q28, q29, [x1], #32
        ldp     q30, q31, [x1], #32
        .elseif \fb == 2
        ldp     q24, q25, [x1], #32     // 48 bytes: c0 .. c2 in bits 2-7, c3's
        ldr     q26, [x1], #16          // in their bits 0-1, the high ones first
        ldp     q28, q29, [x1], #32
        ldr     q30, [x1], #16
        shl     v27.16b, v24.16b, #6
        shl     v0.16b, v25.16b, #6
        shl     v1.16b, v26.16b, #6
        shl     v31.16b, v28.16b, #6
        shl     v2.16b, v29.16b, #6
        shl     v3.16b, v30.16b, #6
        sri     v27.16b, v0.16b, #2
        sri     v31.16b, v2.16b, #2
        sri     v27.16b, v1.16b, #4
        sri     v31.16b, v3.16b, #4
        .irp    c, v24.16b, v25.16b, v26.16b, v28.16b, v29.16b, v30.16b
        and     \c, \c, v5.16b
        .endr
        .else
        ldp     q24, q25, [x1], #32     // 80 bytes: c0 .. c4 in bits 3-7, in
        ldp     q26, q27, [x1], #32     // their bits 0-2 those of c5 .. c7
        ldr     q28, [x1], #16          // (repack_q5_0_4x4)
        shl     v29.16b, v24.16b, #5
        shl     v0.16b, v25.16b, #6
        shl     v30.16b, v26.16b, #5
        shl     v1.16b, v27.16b, #6
        shl     v31.16b, v28.16b, #5
        shl     v2.16b, v25.16b, #5
        shl     v3.16b, v27.16b, #5
        sri     v29.16b, v0.16b, #3
        sri     v30.16b, v1.16b, #3
        sri     v31.16b, v2.16b, #3
        sri     v31.16b, v3.16b, #4
        .irp    c, v24.16b, v25.16b, v26.16b, v27.16b, v28.16b, v31.16b
        and     \c, \c, v5.16b
        .endr
        .endif
        R4TRN   20, 21, 22, 23, 24, 25, 26, 27
        R4TRN   24, 25, 26, 27, 28, 29, 30, 31
        R4ROW   0, 20, 24
        R4ROW   1, 21, 25
        R4ROW   2, 22, 26
        R4ROW   3, 23, 27
        mov     v6.16b, v7.16b
        add     x14, x14, #1024         // the next block's place
        subs    x7, x7, #1
        b.ne    3f
        add     x8, x8, x15             // the next part, or the last one
        subs    x13, x13, #1
        mov     x14, x8
        mov     x7, x17
        cmp     x13, #1
        b.ne    3f
        sub     x14, x8, x0
        mov     x7, x11
3:      subs    x20, x20, #1
        b.ne    2b
        subs    x5, x5, #1
        b.ne    \name
        b       .Lnr_next
        .endm

npu_conv_r4:
        stp     x19, x20, [sp, #-32]!
        str     x21, [sp, #16]
        ldp     x9, x12, [x9, #48]      // K_l; rows in the file
        lsl     x5, x0, #4
        sub     x19, x12, x5            // of them from this group on
        mov     x4, #17                 // K / 4 times this: the bytes of 4 rows
        mov     x13, #13
        mov     x14, #11
        cmp     x10, #WT_Q6_0
        csel    x4, x4, x13, lo
        csel    x4, x4, x14, ls
        movi    v4.8h, #0x66, lsl #8    // 1.5 * 2^10
        b.lo    1f
        movi    v4.8h, #0x5E, lsl #8    // 1.5 * 2^8
        movi    v5.16b, #0xFC
        b.eq    1f
        movi    v4.8h, #0x5A, lsl #8    // 1.5 * 2^7
        movi    v5.16b, #0xF8
1:      lsr     x13, x2, #2
        mul     x4, x4, x13
        lsl     x13, x0, #2
        madd    x1, x13, x4, x1         // rows 16 g ..
        mul     x12, x5, x16
        add     x3, x3, x12, lsl #1     // group g of part 0
        mul     x15, x15, x16
        lsl     x15, x15, #1            // bytes of a part
        lsr     x17, x16, #5            // blocks of a part
        sub     x11, x16, x9
        mul     x0, x0, x11
        lsl     x0, x0, #5              // (npu_conv_item)
        lsr     x11, x9, #5
        add     x21, x2, x16
        sub     x21, x21, #1
        udiv    x21, x21, x16           // parts
        mov     x6, #0                  // 4 rows of the group
.Lnr_rows:
        add     x8, x3, x6, lsl #8      // their 256 bytes in block 0 of part 0
        mov     x13, x21                // parts left
        mov     x14, x8                 // the block's place, blocks left in the
        mov     x7, x17                 // part
        cmp     x13, #1
        b.ne    1f
        sub     x14, x8, x0             // the last part
        mov     x7, x11
1:      lsr     x5, x2, #6              // pairs of blocks
        cmp     x19, x6, lsl #2
        b.le    .Lnr_zero
        cmp     x10, #WT_Q6_0
        b.lo    .Lnr_q8
        b.eq    .Lnr_q6
        R4BLK   .Lnr_q5, 3
        R4BLK   .Lnr_q6, 2
        R4BLK   .Lnr_q8, 0
.Lnr_zero:                              // past the file's rows
        movi    v0.16b, #0
2:      .irp    o, 0, 32, 64, 96, 128, 160, 192, 224
        stp     q0, q0, [x14, #\o]
        .endr
        add     x14, x14, #1024
        subs    x7, x7, #1
        b.ne    2b
        add     x8, x8, x15
        mov     x14, x8
        mov     x7, x17
        subs    x13, x13, #1
        b.eq    .Lnr_next
        cmp     x13, #1
        b.ne    2b
        sub     x14, x8, x0
        mov     x7, x11
        b       2b
.Lnr_next:
        add     x6, x6, #1
        cmp     x6, #4
        b.lo    .Lnr_rows
        ldr     x21, [sp, #16]
        ldp     x19, x20, [sp], #32
        b       .Lnc_clean

// void npu_conv_gitem(uint64 i x0): npu_conv_item of group i of those in npu_cv
npu_conv_gitem:
        ADR_L   x1, npu_cv
        ldr     x9, [x1, #64]
        add     x0, x0, x9
        b       npu_conv_item

// npu_conv_f: npu_conv_item (x9 = rec, x10 = the type) for rows of K values in
// BF16 (type 3) or F32 (4), rounded to fp16
npu_conv_f:
        sub     x7, x10, #2
        lsl     x4, x2, x7              // row stride
        lsl     x5, x0, #4
        madd    x1, x5, x4, x1          // row 16 g
        mul     x12, x5, x16
        add     x3, x3, x12, lsl #1     // group g of part 0
        ldr     x9, [x9, #48]           // K_l
        mul     x15, x15, x16
        lsl     x15, x15, #1            // bytes of a part
        lsr     x17, x16, #5            // blocks of a part
        sub     x11, x16, x9
        mul     x0, x0, x11
        lsl     x0, x0, #5              // (npu_conv_item)
        lsr     x11, x9, #5
        mov     x9, x10
        mov     x6, #0
1:      madd    x12, x6, x4, x1         // row r of the group
        add     x8, x3, x6, lsl #6      // its 64 bytes in block 0 of part 0
        add     x10, x2, x16
        sub     x10, x10, #1
        udiv    x10, x10, x16           // parts
2:      mov     x14, x8
        mov     x7, x17
        cmp     x10, #1
        b.ne    3f
        sub     x14, x8, x0             // the last part
        mov     x7, x11
3:      tbz     x9, #0, 4f
        ldp     q0, q1, [x12], #32      // 32 values in BF16
        ldp     q2, q3, [x12], #32
        shll    v16.4s, v0.4h, #16
        shll2   v17.4s, v0.8h, #16
        shll    v18.4s, v1.4h, #16
        shll2   v19.4s, v1.8h, #16
        shll    v20.4s, v2.4h, #16
        shll2   v21.4s, v2.8h, #16
        shll    v22.4s, v3.4h, #16
        shll2   v23.4s, v3.8h, #16
        b       5f
4:      ldp     q16, q17, [x12], #32    // or F32
        ldp     q18, q19, [x12], #32
        ldp     q20, q21, [x12], #32
        ldp     q22, q23, [x12], #32
5:      fcvtn   v0.4h, v16.4s
        fcvtn   v1.4h, v18.4s
        fcvtn   v2.4h, v20.4s
        fcvtn   v3.4h, v22.4s
        fcvtn2  v0.8h, v17.4s
        fcvtn2  v1.8h, v19.4s
        fcvtn2  v2.8h, v21.4s
        fcvtn2  v3.8h, v23.4s
        stp     q0, q1, [x14]
        stp     q2, q3, [x14, #32]
        add     x14, x14, #1024
        subs    x7, x7, #1
        b.ne    3b
        add     x8, x8, x15             // the next part
        subs    x10, x10, #1
        b.ne    2b
        add     x6, x6, #1
        cmp     x6, #16
        b.lo    1b
        b       .Lnc_clean

// npu_conv_q4: npu_conv_item (x9 = rec) for Q4_0 (type 1) and Q4_K (2) rows of
// K / 2 packed bytes (byte i of group g of 32: weight 64 g + i in its low,
// 64 g + 32 + i in its high nibble), then K / 16 bytes: Q4_0 one fp16 scale
// per 32 weights, w = (c - 8) * d, rounded once to fp16 as Q8_0; Q4_K one
// 16-byte header per 256 (fp16 d, fp16 dmin, 8 bytes of the low bits of sc_j
// and m_j, a word of their high bits: scripts/export_weights.py),
// w = d * sc_j * q - dmin * m_j in fp32 (exact products), rounded once to
// fp16. Registers as npu_conv_item; one block of 32 weights at a time.
npu_conv_q4:
        cmp     x10, #3
        b.hs    npu_conv_f
        stp     x19, x20, [sp, #-48]!
        stp     x21, x22, [sp, #16]
        stp     x23, x24, [sp, #32]
        ldp     x24, x9, [x9, #40]      // the type; K_l
        sub     x23, x16, x9
        mul     x23, x23, x0
        lsl     x23, x23, #5            // the last part's offset (npu_conv_item)
        lsr     x9, x9, #5
        lsr     x4, x2, #1
        add     x4, x4, x2, lsr #4      // row stride
        lsl     x5, x0, #4
        madd    x1, x5, x4, x1          // row 16 g
        mul     x5, x5, x16
        add     x3, x3, x5, lsl #1      // group g of part 0
        mul     x15, x15, x16
        lsl     x15, x15, #1            // bytes of a part
        lsr     x17, x16, #5            // blocks of a part
        add     x10, x2, x16
        sub     x10, x10, #1
        udiv    x10, x10, x16           // parts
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
        cmp     x5, #1
        b.ne    3f
        sub     x14, x8, x23            // the last part
        mov     x7, x9
3:      lsr     x0, x11, #1             // packed group b / 2
        add     x0, x12, x0, lsl #5
        ldp     q0, q1, [x0]
        tbnz    x11, #0, 4f
        and     v0.16b, v0.16b, v7.16b  // even block: the low nibbles
        and     v1.16b, v1.16b, v7.16b
        b       5f
4:      ushr    v0.16b, v0.16b, #4      // odd block: the high nibbles
        ushr    v1.16b, v1.16b, #4
5:      cmp     x24, #2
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
        ldp     x23, x24, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #48
        ret

// (x0, x1) npu_conv_rec(uint64 layer x0, uint64 m x1, uint64 *rec x2): the
// record of npu_conv_item for matmul m of the layer (not 4, the fused
// projection of an attention layer in v6 and v7: 0 of such a layer is that):
// its rows (v6 and v7: their copy in memory, which the threads read, when there
// is one, else the file's), K, its fp16 place in the layer's block (npu_wbufs), N,
// K', type, K of the last part, rows in the file; -> x0 its groups of 16 rows,
// x1 the first of them. m = NPU_M_RT: the router's rows in matmul 2, which
// without them has those before; their address is that of the matmul's row 0,
// were all its rows such as theirs. Leaf.
npu_conv_rec:
        ADR_L   x10, g_ctx
        NK_TAB  x11, x0, x9
        ADR_L   x13, npu_nrt
        ldr     x13, [x13]
        cmp     x1, #NPU_M_RT
        b.eq    4f
        mov     x9, #NK_SZ
        madd    x12, x1, x9, x11        // the matmul
        ldr     x9, [x10, #CTX_IS_HYB]
        cbnz    x9, 1f
        ldr     x3, [x10, #CTX_LAYER_STRIDE]
        ldr     x4, [x10, #CTX_LAYERS_PTR]
        madd    x5, x0, x3, x4
        ldr     x3, [x12, #NK_PROJ]
        ADR_L   x9, g_proj_off
        ldr     x4, [x9, x3, lsl #3]
        add     x5, x5, x4              // its rows in the file
        ADR_L   x9, g_wt
        ldr     w6, [x9, x3, lsl #2]    // their type
        b       3f
1:      ldr     x3, [x10, #CTX_LAYERS_PTR] // v6: the layer's descriptor; the
        add     x3, x3, x0, lsl #7      // fused projection of an attention
        ldr     x4, [x3, #D_KIND]       // layer is matmul 4; the rows at the
        cmp     x1, #0                  // descriptor's offset in the file, Q8_0
        ccmp    x4, #0, #4, eq
        add     x9, x11, #(4 * NK_SZ)
        csel    x12, x9, x12, ne
        cmp     x1, #5                  // v7: the mixers' rows at their v7
        b.lo    2f                      // descriptor's offsets
        ldr     x3, [x10, #CTX_DESC7]
        add     x3, x3, x0, lsl #7
2:      ldr     x4, [x12, #NK_PROJ]
        ldr     x4, [x3, x4]
        ldr     x5, [x10, #CTX_MMAP_BASE]
        add     x5, x5, x4
        mov     w6, #0
        ADR_L   x9, g_mm_delta          // the copy that the threads read holds
        ldr     x9, [x9]                // the same values in memory; without one
        cbz     x9, 3f                  // the file's rows
        add     x5, x5, x9
        ADR_L   x9, npu_wti
        ldrb    w4, [x9, x1]
        ADR_L   x9, g_wt
        ldr     w4, [x9, x4, lsl #2]    // 6 or 5 bits, or 0: Q8_0
        mov     w6, #NPU_T_R8
        cmp     w4, #0
        csel    w6, w4, w6, ne
3:      ADR_L   x9, npu_wbufs
        mov     x3, #NB_SZ
        madd    x9, x0, x3, x9
        ldr     x0, [x9, #NB_PTR]
        ldr     x3, [x12, #NK_KOFF]
        add     x0, x0, x3              // its fp16 place
        ldp     x3, x4, [x12, #NK_K]
        stp     x5, x3, [x2]
        stp     x0, x4, [x2, #16]
        ldr     x3, [x12, #NK_KP]
        stp     x3, x6, [x2, #32]
        ldr     x3, [x12, #NK_KL]
        ldr     x5, [x12, #NK_NR]
        stp     x3, x5, [x2, #48]
        cmp     x1, #2
        ccmp    x1, #NPU_M_RT, #4, ne
        csel    x13, x13, xzr, eq       // the router's rows among them
        sub     x4, x4, x13
        lsr     x4, x4, #4
        lsr     x13, x13, #4
        cmp     x1, #NPU_M_RT
        csel    x0, x13, x4, eq
        csel    x1, x4, xzr, eq
        ret
4:      add     x12, x11, #(2 * NK_SZ)
        ldr     x3, [x10, #CTX_LAYERS_PTR]
        add     x3, x3, x0, lsl #7
        ldr     x5, [x3, #D_ROUTER]
        ldr     x4, [x10, #CTX_MMAP_BASE]
        add     x5, x5, x4              // its rows, F32
        R16     x3, x0, R16_ROUTER, x9  // or their BF16 copy
        cmp     x3, #0
        csel    x5, x5, x3, eq
        mov     w6, #4                  // the type
        cset    w9, ne
        sub     w6, w6, w9
        ldp     x3, x4, [x12, #NK_K]
        sub     x4, x4, x13
        mul     x4, x4, x3              // the values of the rows before them
        sub     w9, w6, #2              // 4 bytes each, or 2
        lsl     x4, x4, x9
        sub     x5, x5, x4
        b       3b

// void npu_conv_mm(uint64 layer x0, uint64 m x1): the fp16 weights of matmul m
// of the layer into its block by the thread pool, one item per group of 16
// rows. The Q8_0 items clean their lines to memory, Q4 ones (dense models: no
// ring) leave that to the caller.
npu_conv_mm:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x2, npu_cv
        bl      npu_conv_rec
        ADR_L   x9, npu_cv
        str     x1, [x9, #64]           // the first group
        mov     x1, x0
        ADR_L   x0, npu_conv_gitem
        bl      tp_for
        ldp     x29, x30, [sp], #16
        ret

// The ring (v6, v7, npu_ring): layers npu_nres and on have no blocks of their
// own but take turns in the last two, npu_nres + (l - npu_nres) % 2, which
// npu_rl says the layer of (-1: none, or one being converted). The prompt
// runs layer by layer, all passes of a layer before the next, so each prompt
// converts each such layer once, while the layer before runs: with that one's
// first matmul the block of the layer before it is free, and the conversion
// opens as a list (npu_ring_open) of groups of 16 rows, one matmul after the
// other. Threads claim them (npu_ring_take) while they have nothing else to
// do:
// - the side threads (threads.s: the A55 beside a pool on A76), between the
//   jobs open to them (npu_bg), and in the experts' (npux.s: nx_work);
// - the pool while it waits for the NPU (npu_ring_chunk, in npu_mm_end): all
//   the time without side threads, with them only as much as the layers before
//   were short of (npu_rq): its threads slow the NPU's own reads down more
//   than the side threads do;
// - all of them, for the rest, before the layer's first matmul
//   (npu_ring_ready, from npu_mm_submit).
// With --serve the last layer's list is the ring's first layer, for the next
// prompt.
        .ifndef NPU_RCHUNK
        .equ NPU_RCHUNK, 1 << 18                // bytes of fp16 weights a claim
        .endif                                  // of a pool's thread
        .equ NPU_RSIDE, 1 << 16                 // of a side thread
        .ifndef RING_SKIP
        .equ RING_SKIP, (1 << 0) | (1 << 4)     // matmuls in whose waits the pool
        .endif                                  // converts nothing (the fused
                                                // projections: they read the most
                                                // bytes a second)
        .equ RM_FIRST,  0                       // npu_rm: the item of group 0,
        .equ RM_END,    8                       // the item after its last,
        .equ RM_REC,    16                      // its record (npu_conv_rec)
        .equ RM_SZ,     80
        .equ RM_N,      10

// uint64 npu_ring_take(uint64 bytes x0) -> 1 when it converted, 0 when no item
// of the open list is left: the next items of it, about `bytes` of fp16
// weights of one matmul, at least one item. Any thread, at any time: the claim
// word holds the list's number, items and next item, and a list's records
// stay until all its items are done.
npu_ring_take:
        .ifdef MOE_PROF                 // x1: its counter in npu_rcnt
        str     x1, [sp, #-16]!
        .endif
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x9, npu_rclaim
        ldar    x2, [x9]
1:      and     x3, x2, #0xFFFFFF       // the next item
        ubfx    x4, x2, #24, #24        // items
        cmp     x3, x4
        b.hs    8f
        ADR_L   x1, npu_rm
2:      ldp     x5, x6, [x1]            // its matmul (the last entry ends
        cmp     x3, x6                  // nowhere)
        b.lo    3f
        add     x1, x1, #RM_SZ
        b       2b
3:      ldr     x7, [x1, #(RM_REC + 8)] // items: 32 K bytes each
        lsl     x7, x7, #5
        udiv    x7, x0, x7
        cmp     x7, #1
        csinc   x7, x7, xzr, hs
        add     x8, x3, x7
        cmp     x8, x6
        csel    x8, x8, x6, lo
        sub     x22, x8, x3
        add     x11, x2, x22
        mov     x12, x2
        casal   x12, x11, [x9]
        cmp     x12, x2
        mov     x2, x12
        b.ne    1b
        sub     x19, x3, x5             // the matmul's groups
        sub     x20, x8, x5
        add     x21, x1, #RM_REC
4:      mov     x0, x19
        mov     x1, x21
        bl      npu_conv_item
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    4b
        .ifdef MOE_PROF
        ldr     x10, [sp, #48]
        ADR_L   x9, npu_rcnt
        add     x9, x9, x10
        ldadd   x22, x10, [x9]
        .endif
        ADR_L   x9, npu_rdone
        ldaddal x22, x10, [x9]          // after the lines (npu_conv_item's DSB)
        mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        .ifdef MOE_PROF
        add     sp, sp, #16
        .endif
        ret

// uint64 npu_bg(void): what a side thread does between jobs (tp_side_bg): the
// weights of experts to come (npux.s), then the ring's
npu_bg:
        stp     x29, x30, [sp, #-16]!
        bl      nx_ahead
        ldp     x29, x30, [sp], #16
        cbz     x0, npu_ring_bg
        ret
// uint64 npu_ring_bg(void): the ring's part of it, 0 when no item is left
npu_ring_bg:
        mov     x0, #NPU_RSIDE
        .ifdef MOE_PROF
        mov     x1, #0
        .endif
        b       npu_ring_take

// void npu_ring_citem(uint64 i x0): one claim of a thread of the pool;
// npu_ring_aitem: all it gets, counted in npu_rtk
npu_ring_citem:
        mov     x0, #NPU_RCHUNK
        .ifdef MOE_PROF
        mov     x1, #8
        .endif
        b       npu_ring_take
npu_ring_aitem:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, #0
1:      mov     x0, #NPU_RCHUNK
        .ifdef MOE_PROF
        mov     x1, #16
        .endif
        bl      npu_ring_take
        add     x19, x19, x0
        cbnz    x0, 1b
        ADR_L   x9, npu_rtk
        ldadd   x19, x10, [x9]
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void npu_ring_open(uint64 layer x0): the conversion of a layer of the ring
// into its block, which no job uses any more, as the open list (none is open)
npu_ring_open:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        ADR_L   x9, npu_nres
        ldr     x9, [x9]
        sub     x10, x19, x9
        and     x10, x10, #1
        mov     x11, #-1                // its block no layer's until it is done
        ADR_L   x9, npu_rl
        str     x11, [x9, x10, lsl #3]
        ADR_L   x21, npu_rm
        mov     x20, #0                 // matmul
        mov     x22, #0                 // items
1:      cmp     x20, #4                 // (4: in 0's place)
        b.eq    2f
        mov     x0, x19
        mov     x1, x20
        add     x2, x21, #RM_REC
        bl      npu_conv_rec
        add     x9, x22, x0
        sub     x10, x22, x1            // (the item of its group 0)
        stp     x10, x9, [x21], #RM_SZ
        mov     x22, x9
2:      add     x20, x20, #1
        ADR_L   x9, npu_nmm
        ldr     x9, [x9]
        cmp     x20, x9
        b.lo    1b
        cmp     x20, #NPU_M_RT          // and the router's rows
        b.hi    3f
        mov     x20, #NPU_M_RT
        ADR_L   x9, npu_nrt
        ldr     x9, [x9]
        cbnz    x9, 1b
3:
        mov     x9, #-1                 // the entry that ends nowhere
        stp     x22, x9, [x21]
        ADR_L   x9, npu_rj
        str     x19, [x9]
        ADR_L   x9, npu_rdone
        str     xzr, [x9]
        ADR_L   x9, npu_rtaken
        str     xzr, [x9]
        ADR_L   x9, npu_rclaim
        ldr     x10, [x9]
        lsr     x10, x10, #48
        add     x10, x10, #1            // the list's number
        lsl     x10, x10, #48
        orr     x10, x10, x22, lsl #24
        stlr    x10, [x9]
        ADR_L   x9, tp_side_bg
        ldr     x9, [x9]
        cbz     x9, 9f
        bl      tp_side_kick
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void npu_ring_close(uint64 keep x0): the open list ends. keep = 1: with the
// rest of its items done by the pool, the layer is in its block; keep = 0:
// without (a prompt that ended early), only those claimed are waited for
npu_ring_close:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x20, x0
        ADR_L   x9, npu_rclaim
        ldar    x10, [x9]
        and     x11, x10, #0xFFFFFF
        ubfx    x19, x10, #24, #24      // items to wait for
        cbz     x20, 2f
        ADR_L   x9, npu_rtk
        str     xzr, [x9]
        cmp     x11, x19
        b.hs    1f
        ADR_L   x0, npu_ring_aitem
        ADR_L   x9, tp_n_threads
        ldr     x1, [x9]
        bl      tp_for
1:      ADR_L   x9, npu_rtk             // the claims the pool had to make here:
        ldr     x10, [x9]               // so many more in the waits of the
        ADR_L   x9, npu_rq              // layers to come, or, none, an eighth
        ldr     x11, [x9]               // less
        lsr     x12, x11, #3
        sub     x12, x11, x12
        cmp     x12, x11
        cset    x13, eq
        cmp     x11, #0
        csel    x13, x13, xzr, ne
        sub     x12, x12, x13
        add     x11, x11, x10
        cmp     x10, #0
        csel    x11, x11, x12, ne
        str     x11, [x9]
        b       4f
2:      bic     x12, x10, #0xFFFFFF     // no more claims
        orr     x12, x12, x19
        mov     x13, x10
        casal   x13, x12, [x9]
        cmp     x13, x10
        mov     x10, x13
        and     x11, x10, #0xFFFFFF
        b.ne    2b
        cmp     x11, x19
        csel    x19, x11, x19, lo
4:      ADR_L   x9, npu_rdone
5:      ldaxr   x10, [x9]
        cmp     x10, x19
        b.hs    6f
        .ifdef NOWFE
        yield
        .else
        wfe                             // an item's LDADD
        .endif
        b       5b
6:      clrex
        ADR_L   x9, npu_rj
        ldr     x10, [x9]
        mov     x11, #-1
        str     x11, [x9]
        cbz     x20, 9f
        ADR_L   x9, npu_nres
        ldr     x9, [x9]
        sub     x11, x10, x9
        and     x11, x11, #1
        ADR_L   x9, npu_rl
        str     x10, [x9, x11, lsl #3]
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void npu_ring_ready(uint64 layer x0): before a matmul of the layer runs: a
// layer of the ring in its block (what the time of the layer before left),
// and the list of the layer after it open, when that one is of the ring (the
// block of the layer before is free now); after the last layer, with --serve,
// the ring's first one, for the next prompt, when it is not in the last one's
// block. Nothing for PLE's matmul.
npu_ring_ready:
        ADR_L   x9, npu_ring
        ldr     x9, [x9]
        cmp     x0, #NPU_L_PLE
        ccmp    x9, #0, #4, ne
        b.ne    1f
        ret
1:      stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADR_L   x9, npu_nres
        ldr     x20, [x9]
        subs    x10, x19, x20
        b.lo    3f
        and     x10, x10, #1
        ADR_L   x9, npu_rl
        ldr     x9, [x9, x10, lsl #3]
        cmp     x9, x19
        b.eq    3f                      // in its block
        .ifdef MOE_PROF
        bl      sys_clock_ns
        str     x0, [sp, #32]
        .endif
        ADR_L   x9, npu_rj
        ldr     x9, [x9]
        cmp     x9, x19
        b.eq    2f
        cmn     x9, #1
        b.eq    11f
        mov     x0, #0                  // another's list, of a prompt that ended
        bl      npu_ring_close
11:     mov     x0, x19
        bl      npu_ring_open
2:      mov     x0, #1
        bl      npu_ring_close
        .ifdef MOE_PROF
        bl      sys_clock_ns
        ldr     x1, [sp, #32]
        sub     x0, x0, x1
        ADR_L   x9, npu_ring_ns         // conversion: all, before a matmul
        ldp     x1, x2, [x9]
        add     x1, x1, x0
        add     x2, x2, x0
        stp     x1, x2, [x9]
        .endif
3:      add     x0, x19, #1             // the layer after it
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_N_LAYERS]
        cmp     x0, x9
        b.lo    4f
        ADR_L   x9, npu_rnext
        ldr     x9, [x9]
        cbz     x9, 9f                  // no prompt after this one
        sub     x10, x19, x20
        tbz     x10, #0, 9f             // the last one is in block 0
        mov     x0, x20
4:      subs    x10, x0, x20
        b.lo    9f                      // not of the ring
        and     x10, x10, #1
        ADR_L   x9, npu_rl
        ldr     x9, [x9, x10, lsl #3]
        cmp     x9, x0
        b.eq    9f                      // in its block
        ADR_L   x9, npu_rj
        ldr     x9, [x9]
        cmp     x9, x0
        b.eq    9f                      // open
        cmn     x9, #1
        b.eq    5f
        mov     x20, x0
        mov     x0, #0
        bl      npu_ring_close
        mov     x0, x20
5:      bl      npu_ring_open
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 npu_ring_chunk(void) -> 1 when it converted, else 0: while the NPU
// runs the last job (npu_mm_end), a claim for each thread of the pool, as long
// as the open list has items left and, with side threads, no more than
// npu_rq says. Nothing during a job of a RING_SKIP matmul.
npu_ring_chunk:
        ADR_L   x9, npu_ring
        ldr     x9, [x9]
        cbz     x9, 8f
        ADR_L   x9, npu_ml
        ldr     x10, [x9, #8]           // the job's matmul
        mov     x11, #RING_SKIP
        lsr     x11, x11, x10
        tbnz    x11, #0, 8f
        ADR_L   x9, npu_rclaim
        ldr     x10, [x9]
        and     x11, x10, #0xFFFFFF
        ubfx    x12, x10, #24, #24
        cmp     x11, x12
        b.hs    8f
        ADR_L   x9, tp_n_threads
        ldr     x1, [x9]
        ADR_L   x9, tp_side_bg
        ldr     x9, [x9]
        cbz     x9, 1f
        ADR_L   x9, npu_rtaken          // claims made in the waits of this list
        ldr     x10, [x9]
        ADR_L   x11, npu_rq
        ldr     x11, [x11]
        cmp     x10, x11
        b.hs    8f
        add     x10, x10, x1
        str     x10, [x9]
1:      stp     x29, x30, [sp, #-32]!
        .ifdef MOE_PROF
        str     x1, [sp, #16]
        bl      sys_clock_ns
        ldr     x1, [sp, #16]
        str     x0, [sp, #16]
        .endif
        ADR_L   x0, npu_ring_citem
        bl      tp_for
        .ifdef MOE_PROF
        bl      sys_clock_ns
        ldr     x1, [sp, #16]
        sub     x0, x0, x1
        ADR_L   x9, npu_ring_ns
        ldr     x1, [x9]
        add     x1, x1, x0
        str     x1, [x9]
        .endif
        ldp     x29, x30, [sp], #32
        mov     x0, #1
        ret
8:      mov     x0, #0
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
        lsl     x15, x13, #2            // the line 4 planes on, prefetched
        add     x11, x3, x4             // dst of tokens 1, 2, 3
        add     x12, x11, x4
        add     x14, x12, x4
1:      prfm    pldl1keep, [x6, x15]    // (planes are Mt * 16 bytes apart)
        ld1     {v16.8h, v17.8h, v18.8h, v19.8h}, [x6]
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

// uint64 npu_copies(void): 0, or from one of the three copies of the last
// matmul's outputs to the next in planes of 4 values, npu_gather's p0: the
// outputs are the sums of the copies (one from each core, npu_kind). Leaf,
// x0 and x9 only.
npu_copies:
        ADR_L   x9, npu_up
        ldr     w0, [x9, #28]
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

        .global npk

// (x0, x1, x2, x3, x4) npu_lines4(uint64 t0 x0): for tokens t0 .. t0 + 3 (t0 a
// multiple of 4, all four in the pass) the 64-byte line of plane 0 in the
// outputs of the last matmul (npu_up) and the bytes between its planes, then
// the same in the input of the next matmul (npk): the addresses of
// npu_gather4 and npu_scatter4, for an item that reads and writes the planes
// itself (q4_meang); and the tokens from t0 whose lines follow in both, to the
// end of a tile. Leaf.
npu_lines4:
        ADR_L   x9, npu_up
        ldp     x10, x11, [x9]          // output buffer, Mt
        ldr     x12, [x9, #16]          // N
        udiv    x13, x0, x11            // tile
        msub    x14, x13, x11, x0       // row in the tile (multiple of 4)
        sub     x4, x11, x14            // tokens left in it
        mul     x15, x11, x12
        mul     x15, x15, x13
        add     x10, x10, x15, lsl #1
        add     x10, x10, x14, lsl #4
        lsl     x11, x11, #4            // plane stride
        ADR_L   x9, npk
        ldp     x12, x13, [x9, #16]     // K, Mt
        ldr     x2, [x9, #32]           // input buffer
        udiv    x14, x0, x13
        msub    x15, x14, x13, x0
        mul     x16, x13, x12
        mul     x16, x16, x14
        add     x2, x2, x16, lsl #1
        add     x2, x2, x15, lsl #4
        sub     x14, x13, x15
        cmp     x14, x4
        csel    x4, x14, x4, lo
        lsl     x3, x13, #4
        mov     x0, x10
        mov     x1, x11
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
// outputs at out: npa_task with the Mt tokens as an image of 4 lines of Mt /
// 4 pixels (Mt a multiple of 4), planes of Mt * 16 bytes. With ew = 1 the DPU
// adds the fp16 values at out (the sums of the parts of K before this one)
// to the task's sums before it rounds them to fp16 and writes them there:
// the EW unit's operand, read by the DPU RDMA, its MRDMA taking the even
// planes and its ERDMA the odd ones (one alone reads 16 channels per row).
        .macro SETOP idx, tgt, reg, val
        movz    x16, #\reg
        movk    x16, #((\val) & 0xffff), lsl #16
        movk    x16, #(((\val) >> 16) & 0xffff), lsl #32
        movk    x16, #\tgt, lsl #48
        str     x16, [x0, #((\idx) * 8)]
        .endm
npu_task:
        stp     x29, x30, [sp, #-112]!
        lsr     x9, x1, #2              // W, H
        mov     x10, #4
        stp     x9, x10, [sp, #(16 + NT_W)]
        stp     x2, x3, [sp, #(16 + NT_K)]
        lsl     x9, x1, #4              // planes of Mt * 16 bytes
        stp     x4, x9, [sp, #(16 + NT_IN)]
        stp     x5, x6, [sp, #(16 + NT_WT)]
        stp     x9, x7, [sp, #(16 + NT_OS)]
        str     xzr, [sp, #(16 + NT_F32)]
        add     x1, sp, #16
        bl      npa_task
        ldp     x29, x30, [sp], #112
        ret

// void npu_mm_in(uint64 m x0, uint64 B x1, uint64 layer x2, uint64 slot x3):
// a pass of B tokens through matmul m (0 Q/K/V, 1 O, 2 gate/up, 3 down) of a
// layer (or PLE's: NPU_M_PLE of NPU_L_PLE), in slot 0 or 1 (a pipelined pass
// runs its two halves in the two slots; slot 1 holds NPU_BATCH / 2 tokens):
// its tiles in npu_st_s, and the layout of its input, the slot's input buffer
// in the layer's IOMMU domain, in npk_s and npk for the items that write it
// (npu_scatter)
npu_mm_in:
        ADR_L   x9, npu_ldom
        ldrb    w12, [x9, x2]
        add     x12, x3, x12, lsl #1    // domain * 2 + slot
        mov     x9, #NB_DSZ
        ADR_L   x13, npu_bufs
        madd    x12, x12, x9, x13       // the slot's buffers in the domain
        NK_TAB  x9, x2, x10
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
        ldr     x8, [x2, #NK_KC]
        mul     x10, x10, x8
        stp     x10, x0, [x9, #48]      // bytes of the outputs (all copies), m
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
// tokens: +76 %, slower; 34 tokens: twice the reads). A model with experts
// runs its passes in one piece (moe_prefill, q35_prefill): 0. Leaf.
npu_pipe_ok:
        ADR_L   x9, npu_nmm
        ldr     x9, [x9]
        cmp     x9, #4
        b.ne    8f
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_IS_HYB]
        cbnz    x9, 8f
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
// (c * s + j) * tiles + t; part j reads the planes of its K' channels (the
// last part K_l), part 0 writes the outputs and each later part adds its
// sums to them (the chain of a core runs the parts in order).
        .equ MM_ST,     112                     // the slot's npu_st_s
        .equ MM_SLOT,   120
        .equ MM_DOM,    128                     // the domain
        .equ MM_J0,     136                     // the core's first part, its end
        .equ MM_J1,     144
        .equ MM_SZ,     176                     // + 3 words for NPU_PROF
npu_mm_submit:
        stp     x29, x30, [sp, #-MM_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x20, x0                 // x20 = layer
        str     x1, [sp, #MM_SLOT]
        bl      npu_ring_ready          // its weights in its block (the ring)
        ldr     x1, [sp, #MM_SLOT]
        ADR_L   x9, npu_st_s
        add     x9, x9, x1, lsl #6
        str     x9, [sp, #MM_ST]
        ldr     x19, [x9]               // x19 = the matmul
        ldr     x10, [x9, #56]          // the job's layer and m (npu_ring_chunk)
        ADR_L   x11, npu_ml
        stp     x20, x10, [x11]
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
        ldr     x9, [x19, #NK_SPLIT]    // its parts of K: all, or its third
        ldr     x11, [x19, #NK_KC]
        udiv    x9, x9, x11
        mul     x26, x9, x25
        cmp     x11, #1
        csel    x26, xzr, x26, eq       // j
        add     x9, x26, x9
        stp     x26, x9, [sp, #MM_J0]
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
        mul     x5, x26, x22            // weights: part j at j N K', the rows
        mul     x5, x5, x2              // of core c in it (K_l channels each in
        ldr     x9, [x19, #NK_SPLIT]    // the last part)
        sub     x9, x9, #1
        cmp     x26, x9
        b.lo    31f
        ldr     x2, [x19, #NK_KL]
31:     ldr     x10, [sp, #104]
        madd    x5, x10, x2, x5
        ldr     x9, [sp, #96]
        add     x5, x9, x5, lsl #1
        mul     x6, x20, x22            // outputs: (t * N + n0) * Mt, the same
        add     x6, x6, x10             // for every part
        ldr     x9, [x19, #NK_KC]
        cmp     x9, #1
        b.eq    32f
        mul     x9, x23, x22            // a copy of them for each core
        madd    x6, x9, x25, x6
32:     mul     x6, x6, x24
        ldr     x9, [x28, #(NB_OUT + NB_DMA)]
        add     x6, x9, x6, lsl #1
        ldr     x9, [sp, #MM_J0]
        cmp     x26, x9
        cset    x7, ne                  // a part after the first adds to them
        bl      npu_task
        ldr     x9, [x28, #(NB_RC + NB_DMA)]
        add     x9, x9, x27, lsl #10    // this list
        add     x10, x20, #1            // the last task of the core: no chain
        cmp     x10, x23
        b.lo    4f
        ldr     x11, [sp, #MM_J1]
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
        ldr     x11, [sp, #MM_J1]
        cmp     x26, x11
        b.lo    2b
        add     x25, x25, #1
        cmp     x25, #3
        b.lo    1b
        // one submit: the three chains of s * tiles tasks
        ldr     x11, [x19, #NK_SPLIT]
        ldr     x9, [x19, #NK_KC]
        udiv    x11, x11, x9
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
        ldr     x11, [x19, #NK_KC]
        cmp     x11, #1
        b.eq    6f
        mul     x11, x23, x22           // three copies: from one to the next in
        orr     x10, x10, x11, lsl #30  // npu_gather's planes of 4 (tiles * N / 4)
6:      stp     x22, x10, [x9, #16]     // N, bytes of the outputs | that << 32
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

// The jobs of npux.s, whose tasks need not be alike: npu_xj_new, then
// npu_xj_add for each task, those of a core in the order they run, one at
// least on each core and at most NPU_XT, then npu_xj_go.
// void npu_xj_new(void): a job without tasks. Leaf.
npu_xj_new:
        ADR_L   x9, npu_xn
        stp     xzr, xzr, [x9]
        str     xzr, [x9, #16]
        ret

// void npu_xj_add(uint64 core x0, uint64 Mt x1, uint64 K x2, uint64 N x3,
// uint32 in x4, uint32 w x5, uint32 out x6, uint64 ew x7): one more task of a
// core (npu_task)
npu_xj_add:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, npu_xn
        ldr     x20, [x9, x0, lsl #3]   // the core's tasks before it
        add     x10, x20, #1
        str     x10, [x9, x0, lsl #3]
        mov     x10, #NPU_XT
        madd    x19, x0, x10, x20       // its index
        ADR_L   x9, npu_nxb + NB_SZ
        ldr     x0, [x9, #NB_PTR]
        add     x0, x0, x19, lsl #10
        bl      npu_task
        ADR_L   x9, npu_nxb + NB_SZ
        ldr     x0, [x9, #NB_PTR]
        add     x0, x0, x19, lsl #10    // its register list
        ldr     x9, [x9, #NB_DMA]
        add     x9, x9, x19, lsl #10    // for the NPU
        cbz     x20, 1f
        lsl     x10, x9, #16            // the task before it goes on with it
        movk    x10, #0x0010            // (PC_BASE_ADDRESS, PC_REGISTER_AMOUNTS:
        movk    x10, #T_PC, lsl #48     // npu_mm_submit)
        movz    x11, #0x0014
        movk    x11, #NPU_CHAIN_AMOUNT, lsl #16
        movk    x11, #T_PC, lsl #48
        sub     x12, x0, #NPU_TASK_STRIDE
        str     x10, [x12, #(NPU_TASK_BODY * 8)]
        str     x11, [x12, #((NPU_TASK_BODY + 1) * 8)]
1:      ADR_L   x11, npu_nxb + 2 * NB_SZ
        ldr     x0, [x11, #NB_PTR]
        mov     x10, #40                // struct rknpu_task (npu_mm_submit)
        madd    x0, x19, x10, x0
        stp     wzr, wzr, [x0]
        mov     w10, #0x1d
        mov     w11, #0x300
        stp     w10, w11, [x0, #8]
        mov     w10, #0x1ffff
        stp     w10, wzr, [x0, #16]
        mov     w10, #NPU_TASK_BODY
        stp     w10, wzr, [x0, #24]
        str     x9, [x0, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void npu_xj_go(void): the job to the NPU, in domain 0 (npu_kick: npu_hdone
// reaches npu_hgen when it is done, its result in npu_hres)
npu_xj_go:
        ADR_L   x9, npu_xn
        ldp     x10, x11, [x9]
        ldr     x12, [x9, #16]
        ADR_L   x1, npu_xsub
        .irp    o, 0, 16, 32, 48, 64, 80
        stp     xzr, xzr, [x1, #\o]
        .endr
        str     xzr, [x1, #96]
        mov     w9, #NPU_JOB_FLAGS
        mov     w13, #6000              // ms
        stp     w9, w13, [x1]
        add     w9, w10, w11
        add     w9, w9, w12
        str     w9, [x1, #12]           // task_number
        ADR_L   x9, npu_nxb + 2 * NB_SZ
        ldr     x9, [x9, #NB_OBJ]
        str     x9, [x1, #24]           // task_obj_addr
        mov     w9, #7
        mov     w13, #-1
        stp     w9, w13, [x1, #56]      // core_mask, fence_fd
        stp     wzr, w10, [x1, #80]     // subcore_task[2 + c]: the first, how many
        mov     w9, #NPU_XT
        stp     w9, w11, [x1, #88]
        lsl     w9, w9, #1
        stp     w9, w12, [x1, #96]
        mov     x0, #0
        b       npu_kick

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
        ldr     w1, [x9, #24]           // bytes of the outputs
        mov     x2, #1
        b       npu_cm

// int npu_mm_run(uint64 layer x0) -> 0, else the ioctl's error: the matmul
// of npu_mm_in in slot 0, waited for; then npu_up describes its outputs (and
// npk the slot's last input). Its two halves for a caller whose threads have
// work that needs neither the matmul's input buffer nor its outputs:
// npu_mm_go (the start), then that work, then npu_mm_end (the wait, and
// while the job runs the ring's conversions: npu_ring_chunk).
npu_mm_run:
        stp     x29, x30, [sp, #-16]!
        bl      npu_mm_go
        bl      npu_mm_end
        ldp     x29, x30, [sp], #16
        ret

// void npu_mm_go(uint64 layer x0): npu_mm_run's start
npu_mm_go:
        stp     x29, x30, [sp, #-16]!
        mov     x1, #0
        bl      npu_mm_submit
        ldp     x29, x30, [sp], #16
        ret

// int npu_mm_end(void) -> 0, else the ioctl's error: npu_mm_run's wait
npu_mm_end:
        stp     x29, x30, [sp, #-32]!
1:      ADR_L   x9, npu_hgen            // while the job runs: the ring's
        ldr     w10, [x9]               // conversions, a chunk at a time
        ADR_L   x9, npu_hdone
        ldar    w11, [x9]
        cmp     w10, w11
        b.eq    2f
        bl      npu_ring_chunk
        cbnz    x0, 1b
        bl      me_chunk                // or the GPU's next groups (early.s)
        cbnz    x0, 1b
2:      bl      npu_mm_wait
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

// ---------------------------------------------------------------------------
// The attention of a pass on the NPU (npa_*). A half of the pass in slot s:
// tokens t < n from token t0 of the pass at positions a0 + t (a0 = pos0 +
// t0), each attending to positions 0 .. a0 + t. Per kv head (G query heads
// each): QK^T, the threads' softmax, P V; buffers of the slot (npu_io
// NB_ATT, offsets npa_off): Q weights at 0 ([G Mq / 16][4][16][32] fp16 per
// kv head), O^T ([G Mq / 8][128][8] fp16), P weights (per part of P V
// [G Mq / 16][K' / 32][16][32] fp16), scores ([G Mq / 4][Npad][4] fp32); per
// layer after its weights: K features ([16][Pcap][8] fp16 per kv head), then
// V^T features ([Pcap / 8][128][8]).
// ---------------------------------------------------------------------------

// uint64 npa_setup(uint64 n x0, uint64 w x1, uint64 m0 x2, uint64 m1 x3) ->
// the bytes of the K and V layouts of a layer, which its block keeps after
// its w bytes of weights, or 0: the prompt's attention stays on the CPU. n:
// the prompt's tokens; m0, m1: the tokens slot 0 and slot 1 hold (multiples
// of 16). Into npu_io: the size of each slot's attention buffer, and
// register lists and task tables for the attention jobs where those of the
// matmuls are fewer. A job needs a task on each core: three kv heads or
// more; the layouts hold heads of 128 values. Leaf.
npa_setup:
        ADR_L   x9, npa_on
        str     xzr, [x9]
        mov     x10, #NPU_MAX_PROMPT
        cmp     x0, x10
        b.hi    8f
        ADR_L   x10, g_ctx
        ldr     x11, [x10, #CTX_HEAD_DIM]
        cmp     x11, #128
        b.ne    8f
        ldr     x11, [x10, #CTX_N_HEADS]
        ldr     x12, [x10, #CTX_N_KV_HEADS]
        cmp     x12, #3
        b.lo    8f
        add     x4, x0, #31
        and     x4, x4, #~31            // x4 = Pcap
        ADR_L   x10, npa_pcap
        str     x4, [x10]
        ADR_L   x10, npa_kvoff
        str     x1, [x10]
        ADR_L   x10, npa_mq
        stp     x2, x3, [x10]
        add     x5, x4, #(NPA_PT - 1)   // an attention job: per kv head the tasks
        lsr     x5, x5, #10             // of NPA_PT (= NPA_KP) positions
        mul     x5, x5, x12
        lsl     x6, x5, #10             // bytes of their register lists
        mov     x7, #40
        mul     x7, x7, x5
        add     x7, x7, #64             // of their task table
        ADR_L   x13, npa_off
        ADR_L   x14, npu_io
        mov     x16, #0                 // slot
1:      cmp     x16, #0
        csel    x15, x2, x3, eq         // its tokens
        mul     x8, x11, x15
        lsl     x8, x8, #8              // Q weights, and O^T: n_heads m 256
        mul     x9, x8, x4
        lsr     x9, x9, #7              // P weights: n_heads m Pcap 2
        str     x8, [x13]               // offsets of O^T,
        lsl     x10, x8, #1
        str     x10, [x13, #8]          // of P,
        add     x10, x10, x9
        str     x10, [x13, #16]         // of the scores
        add     x10, x10, x9, lsl #1    // (n_heads m Pcap 4)
        str     x10, [x14, #(4 * 8)]    // the slot's NB_ATT
        ldr     x10, [x14, #(2 * 8)]
        cmp     x10, x6
        csel    x10, x10, x6, hs
        str     x10, [x14, #(2 * 8)]    // NB_RC
        ldr     x10, [x14, #(3 * 8)]
        cmp     x10, x7
        csel    x10, x10, x7, hs
        str     x10, [x14, #(3 * 8)]    // NB_TASK
        add     x13, x13, #32
        add     x14, x14, #(NB_N * 8)
        add     x16, x16, #1
        cmp     x16, #2
        b.lo    1b
        ADR_L   x9, npa_on
        mov     x10, #1
        str     x10, [x9]
        mul     x0, x12, x4
        lsl     x0, x0, #9              // K and V: 2 n_kv Pcap 256
        ret
8:      mov     x0, #0
        ret

// void npa_pass(uint64 pos0 x0, uint64 B x1, uint64 halves x2): whether the
// pass of B tokens at pos0 writes its K and V into the NPU's layouts (npa_wr)
// and runs its attention there (npa_act): the layouts when they hold every
// position before it and its tokens fit the slots (as two halves when halves
// = 1), else the prompt's attention stays on the CPU from here on; the
// attention when the pass runs as two halves, or its work B (2 pos0 + B)
// n_heads (twice the scores) reaches NPA_MIN_WORK: below, the two jobs of
// a layer cost more than the threads' attention (a short prompt in one
// piece). Leaf.
npa_pass:
        ADR_L   x9, npa_act
        str     xzr, [x9]
        ADR_L   x17, npa_wr
        str     xzr, [x17]
        ADR_L   x10, npa_on
        ldr     x11, [x10]
        cbz     x11, 9f
        ADR_L   x12, npa_pos
        ldr     x13, [x12]
        cmp     x13, x0
        b.ne    8f
        add     x13, x0, x1
        ADR_L   x14, npa_pcap
        ldr     x14, [x14]
        cmp     x13, x14
        b.hi    8f
        ADR_L   x14, npa_mq
        ldp     x15, x16, [x14]
        mov     x3, x1                  // slot 0: the pass
        cbz     x2, 1f
        add     x3, x1, #1              // or its first half n0,
        lsr     x3, x3, #1
        add     x3, x3, #3
        and     x3, x3, #~3
        sub     x4, x1, x3              // and n1 in slot 1
        add     x4, x4, #15
        and     x4, x4, #~15
        cmp     x4, x16
        b.hi    8f
1:      add     x3, x3, #15
        and     x3, x3, #~15
        cmp     x3, x15
        b.hi    8f
        str     x13, [x12]              // the positions after the pass
        mov     x11, #1
        str     x11, [x17]
        cbnz    x2, 2f
        add     x3, x0, x0
        add     x3, x3, x1
        mul     x3, x3, x1
        ADR_L   x4, g_ctx
        ldr     x4, [x4, #CTX_N_HEADS]
        mul     x3, x3, x4
        mov     x4, #NPA_MIN_WORK
        cmp     x3, x4
        b.lo    9f
2:      str     x11, [x9]
        ret
8:      str     xzr, [x10]
9:      ret

// void npa_half(uint64 slot x0): the half of the pass in the slot (tp_ab_b
// tokens from fb_t0, at tp_pos + fb_t0) into npa_g: its kernels, the
// positions it attends to and their tasks. Leaf.
npa_half:
        ADR_L   x9, npa_g
        mov     x10, #NG_SZ
        madd    x9, x0, x10, x9
        ADR_L   x10, tp_ab_b
        ldr     x1, [x10]               // n
        ADR_L   x10, fb_t0
        ldr     x2, [x10]               // t0
        ADR_L   x10, tp_pos
        ldr     x3, [x10]
        add     x3, x3, x2              // a0
        stp     x1, x2, [x9, #NG_N]
        str     x3, [x9, #NG_A0]
        add     x4, x1, #15
        and     x4, x4, #~15            // Mq
        ADR_L   x10, tp_gqa
        ldr     w5, [x10]
        mul     x5, x5, x4              // NK
        stp     x4, x5, [x9, #NG_MQ]
        add     x6, x3, x1
        add     x6, x6, #31
        and     x6, x6, #~31            // Npad
        str     x6, [x9, #NG_NPAD]
        add     x7, x6, #(NPA_PT - 1)
        mov     x10, #NPA_PT
        udiv    x7, x7, x10             // QK^T tasks of nearly equal positions,
        add     x8, x6, x7              // multiples of 16 (4 lines of a multiple
        sub     x8, x8, #1              // of 4 pixels)
        udiv    x8, x8, x7
        add     x8, x8, #15
        and     x8, x8, #~15
        stp     x7, x8, [x9, #NG_NT]
        add     x7, x6, #(NPA_KP - 1)   // parts of P V: of NPA_KP positions
        lsr     x7, x7, #10             // from 0, the last one fewer (the sums
        mov     x8, #NPA_KP             // of a token then do not depend on the
        stp     x7, x8, [x9, #NG_NP]    // passes of the prompt)
        ret

// void npa_use(uint64 layer x0, uint64 slot x1): npa_cur for the items of
// the half in the slot: its npa_g, the CPU addresses of the slot's attention
// buffers in the layer's IOMMU domain and of the layer's K and V features.
// Leaf.
npa_use:
        ADR_L   x9, npa_g
        mov     x10, #NG_SZ
        madd    x9, x1, x10, x9
        ADR_L   x10, npa_cur
        ldp     q0, q1, [x9]
        stp     q0, q1, [x10]
        ldp     q0, q1, [x9, #32]
        stp     q0, q1, [x10, #32]
        ldr     q0, [x9, #64]
        str     q0, [x10, #64]
        ADR_L   x9, npu_ldom
        ldrb    w11, [x9, x0]
        add     x11, x1, x11, lsl #1    // domain * 2 + slot
        mov     x9, #NB_DSZ
        ADR_L   x12, npu_bufs
        madd    x12, x11, x9, x12
        ldr     x12, [x12, #(NB_ATT + NB_PTR)]
        ADR_L   x13, npa_off
        add     x13, x13, x1, lsl #5
        ldp     x14, x15, [x13]         // O^T, P
        ldr     x16, [x13, #16]         // scores
        add     x14, x12, x14
        add     x15, x12, x15
        add     x16, x12, x16
        stp     x12, x14, [x10, #NC_QW]
        stp     x15, x16, [x10, #NC_PW]
        ADR_L   x9, npu_wbufs
        mov     x11, #NB_SZ
        madd    x9, x0, x11, x9
        ldr     x9, [x9, #NB_PTR]
        ADR_L   x11, npa_kvoff
        ldr     x11, [x11]
        add     x9, x9, x11             // K features
        ADR_L   x11, g_ctx
        ldr     x11, [x11, #CTX_N_KV_HEADS]
        ADR_L   x12, npa_pcap
        ldr     x12, [x12]
        mul     x11, x11, x12
        add     x11, x9, x11, lsl #8    // V features
        stp     x9, x11, [x10, #NC_KF]
        ret

// void npa_head(uint64 i x0): head i of the fused Q/K/V rows (q, then k, then
// v heads) of the half's tokens (npa_cur), as qkv_item leaves them in
// buf_bqkv, into the NPU's layouts in fp16: a q head into the Q weights of
// its kv head (kernel g Mq + t, g = i mod G), a k head into the K features at
// the tokens' positions (16 planes of 8 dimensions), a v head into the V^T
// features (a plane per 8 positions, 8 positions per dimension). The lines it
// wrote are cleaned to memory for the NPU. npa_head_rows(i x0, const float
// *rows x1, uint64 stride x2): the same from rows elsewhere (the half's first
// token at rows, stride bytes per token). Leaf.
npa_head:
        ADR_L   x15, g_ctx
        ADR_L   x16, npa_cur
        ldr     x1, [x15, #CTX_BUF_BQKV]
        add     x1, x1, x0, lsl #9      // head i (128 f32)
        ADR_L   x9, g_mm_m4
        ldr     x2, [x9]                // bytes per token
        ldr     x9, [x16, #NG_T0]
        madd    x1, x9, x2, x1          // of the half's first token
npa_head_rows:
        ADR_L   x15, g_ctx
        ADR_L   x16, npa_cur
        ldr     x3, [x16, #NG_N]        // its tokens
        ADR_L   x9, npa_pcap
        ldr     x4, [x9]                // Pcap
        ldr     x5, [x15, #CTX_N_HEADS]
        subs    x6, x0, x5
        b.lo    .Lnh_q
        ldr     x7, [x15, #CTX_N_KV_HEADS]
        subs    x8, x6, x7
        b.hs    .Lnh_v
        ldr     x9, [x16, #NC_KF]       // k head x6: its 16 planes of Pcap * 16
        mul     x10, x6, x4             // bytes, at the half's first position
        add     x9, x9, x10, lsl #8
        ldr     x10, [x16, #NG_A0]
        add     x9, x9, x10, lsl #4
        lsl     x11, x4, #4             // plane stride
        mov     x12, x9
        mov     x13, x3
1:      mov     x14, x1
        mov     x15, x12
        .rept   4
        ldp     q0, q1, [x14], #32
        ldp     q2, q3, [x14], #32
        ldp     q4, q5, [x14], #32
        ldp     q6, q7, [x14], #32
        fcvtn   v16.4h, v0.4s
        fcvtn2  v16.8h, v1.4s
        fcvtn   v17.4h, v2.4s
        fcvtn2  v17.8h, v3.4s
        fcvtn   v18.4h, v4.4s
        fcvtn2  v18.8h, v5.4s
        fcvtn   v19.4h, v6.4s
        fcvtn2  v19.8h, v7.4s
        str     q16, [x15]
        add     x15, x15, x11
        str     q17, [x15]
        add     x15, x15, x11
        str     q18, [x15]
        add     x15, x15, x11
        str     q19, [x15]
        add     x15, x15, x11
        .endr
        add     x1, x1, x2
        add     x12, x12, #16
        subs    x13, x13, #1
        b.ne    1b
        mov     x13, #16                // clean n * 16 bytes of each plane
        lsl     x14, x3, #4
2:      add     x15, x9, x14
        bic     x12, x9, #63
3:      dc      cvac, x12
        add     x12, x12, #64
        cmp     x12, x15
        b.lo    3b
        add     x9, x9, x11
        subs    x13, x13, #1
        b.ne    2b
        b       .Lnh_done
.Lnh_v: ldr     x9, [x16, #NC_VF]       // v head x8: its Pcap / 8 planes of
        mul     x10, x8, x4             // 2 KiB
        add     x9, x9, x10, lsl #8
        ldr     x10, [x16, #NG_A0]
        mov     x13, #16                // dimension stride
        mov     x14, x3
        mov     x15, x10                // position
1:      lsr     x11, x15, #3
        add     x11, x9, x11, lsl #11   // its plane
        and     x12, x15, #7
        add     x11, x11, x12, lsl #1   // its lane in dimension 0
        .irp    r, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        ldp     q0, q1, [x1, #((\r - 16) * 32)]
        fcvtn   v\r\().4h, v0.4s
        fcvtn2  v\r\().8h, v1.4s
        .endr
        .irp    r, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        .irp    l, 0, 1, 2, 3, 4, 5, 6, 7
        st1     {v\r\().h}[\l], [x11], x13
        .endr
        .endr
        add     x1, x1, x2
        add     x15, x15, #1
        subs    x14, x14, #1
        b.ne    1b
        lsr     x11, x10, #3            // clean its planes a0 / 8 ..
        add     x11, x9, x11, lsl #11
        add     x12, x10, x3            // (a0 + n - 1) / 8
        sub     x12, x12, #1
        lsr     x12, x12, #3
        add     x12, x12, #1
        add     x12, x9, x12, lsl #11
2:      dc      cvac, x11
        add     x11, x11, #64
        cmp     x11, x12
        b.lo    2b
        b       .Lnh_done
.Lnh_q: ADR_L   x9, tp_gqa              // q head x0 of kv head x0 / G
        ldr     w9, [x9]
        udiv    x10, x0, x9
        msub    x11, x10, x9, x0        // g
        ldr     x12, [x16, #NG_MQ]
        ldr     x13, [x16, #NG_NK]
        mul     x10, x10, x13
        madd    x10, x11, x12, x10      // kernel of token 0: kv NK + g Mq
        ldr     x9, [x16, #NC_QW]
        add     x9, x9, x10, lsl #8     // its group of 16 (4 KiB)
        mov     x13, #0                 // t
1:      lsr     x10, x13, #4
        add     x10, x9, x10, lsl #12   // group of token t
        and     x11, x13, #15
        add     x10, x10, x11, lsl #6   // its row
        mov     x14, x1
        .irp    b, 0, 1, 2, 3           // blocks of 32 dimensions, 1 KiB apart
        ldp     q0, q1, [x14], #32
        ldp     q2, q3, [x14], #32
        ldp     q4, q5, [x14], #32
        ldp     q6, q7, [x14], #32
        fcvtn   v16.4h, v0.4s
        fcvtn2  v16.8h, v1.4s
        fcvtn   v17.4h, v2.4s
        fcvtn2  v17.8h, v3.4s
        fcvtn   v18.4h, v4.4s
        fcvtn2  v18.8h, v5.4s
        fcvtn   v19.4h, v6.4s
        fcvtn2  v19.8h, v7.4s
        add     x15, x10, #(\b * 1024)
        stp     q16, q17, [x15]
        stp     q18, q19, [x15, #32]
        .endr
        add     x1, x1, x2
        add     x13, x13, #1
        cmp     x13, x3
        b.lo    1b
        add     x12, x3, #15            // clean its groups
        lsr     x12, x12, #4
        add     x12, x9, x12, lsl #12
2:      dc      cvac, x9
        add     x9, x9, #64
        cmp     x9, x12
        b.lo    2b
.Lnh_done:
        dsb     sy
        ret

// void npa_task(uint64 *ops x0, const uint64 *p x1): the register list of one
// task from the template (the attention's tasks and npu_task's), its features
// an image of W x H pixels: p = W, H, K channels, N kernels, features and
// their plane stride, weights, outputs and their plane stride, ew (the DPU
// adds the fp16 outputs there, as npu_task), fp32 outputs. The CNA's surface
// stride counts past the first 4 lines of a plane, and DPU_SURFACE_ADD
// follows the outputs' plane stride (both checked on the hardware,
// results/npu-prompt.txt). Leaf.
        .macro SETR idx, tgt, reg, r
        lsl     x16, \r, #16
        movk    x16, #\reg
        movk    x16, #\tgt, lsl #48
        str     x16, [x0, #((\idx) * 8)]
        .endm
npa_task:
        ADR_L   x9, npu_template
        mov     x10, x0
        mov     x11, #(NPU_TASK_OPS / 2)
1:      ldr     q0, [x9], #16
        str     q0, [x10], #16
        subs    x11, x11, #1
        b.ne    1b
        ldp     x2, x3, [x1, #NT_W]     // W, H
        ldp     x4, x5, [x1, #NT_K]     // K, N
        mul     x6, x2, x3              // pixels
        add     x9, x3, #1
        lsl     x9, x9, #4
        SETR    2, T_CNA, 0x1010, x9    // CNA_CONV_CON2: feature grains H + 1
        orr     x9, x3, x2, lsl #16
        SETR    4, T_CNA, 0x1020, x9    // CNA_DATA_SIZE0: width W, height H
        SETR    26, T_CNA, 0x1084, x9   // CNA_FC_DATA_SIZE0
        sub     x9, x4, #1
        orr     x9, x4, x9, lsl #16
        SETR    5, T_CNA, 0x1024, x9    // CNA_DATA_SIZE1: K channels
        SETR    6, T_CNA, 0x1028, x2    // CNA_DATA_SIZE2: output width
        SETR    7, T_CNA, 0x102c, x6    // CNA_DATA_SIZE3: output atomics
        mul     x9, x4, x5
        lsl     x9, x9, #1
        SETR    8, T_CNA, 0x1030, x9    // CNA_WEIGHT_SIZE0: weight bytes
        lsl     x9, x4, #1
        SETR    9, T_CNA, 0x1034, x9    // CNA_WEIGHT_SIZE1: bytes of a kernel
        mov     x9, #0x01010000
        orr     x9, x9, x5
        SETR    10, T_CNA, 0x1038, x9   // CNA_WEIGHT_SIZE2: 1 x 1, N kernels
        mul     x9, x6, x4
        mov     x10, #0x3fff
        add     x9, x9, x10
        lsr     x9, x9, #14             // data banks: pixels * K * 2 bytes
        mov     x10, #12
        sub     x10, x10, x9
        orr     x9, x9, x10, lsl #4
        SETR    11, T_CNA, 0x1040, x9   // CNA_CBUF_CON0: weight | data banks
        lsr     x9, x4, #5
        mul     x9, x9, x2
        SETR    12, T_CNA, 0x1044, x9   // CNA_CBUF_CON1: 64-byte entries of a line
        ldr     x9, [x1, #NT_IN]
        SETR    21, T_CNA, 0x1070, x9   // CNA_FEATURE_DATA_ADDR
        lsl     x9, x2, #2
        SETR    24, T_CNA, 0x107c, x9   // CNA_DMA_CON1: line stride, 4 W
        ldr     x10, [x1, #NT_FS]
        lsr     x10, x10, #4
        sub     x10, x10, x9
        SETR    25, T_CNA, 0x1080, x10  // CNA_DMA_CON2: surface stride
        SETR    27, T_CNA, 0x1088, x4   // CNA_FC_DATA_SIZE1: channels
        ldr     x9, [x1, #NT_WT]
        SETR    30, T_CNA, 0x1110, x9   // CNA_DCOMP_ADDR0: weights
        sub     x9, x3, #1
        sub     x10, x2, #1
        orr     x11, x10, x9, lsl #16
        SETR    50, T_CORE, 0x3014, x11 // CORE_DATAOUT_SIZE_0
        SETR    70, T_DPU, 0x405c, x11  // DPU_WDMA_SIZE_1
        SETR    59, T_DPU, 0x4030, x10  // DPU_DATA_CUBE_WIDTH
        SETR    60, T_DPU, 0x4034, x9   // DPU_DATA_CUBE_HEIGHT
        SETR    NPU_OP_RDMA+1, T_RDMA, 0x500c, x10 // RDMA_DATA_CUBE_WIDTH
        SETR    NPU_OP_RDMA+2, T_RDMA, 0x5010, x9  // RDMA_DATA_CUBE_HEIGHT
        sub     x9, x5, #1
        SETR    51, T_CORE, 0x3018, x9  // CORE_DATAOUT_SIZE_1: N - 1 channels
        SETR    69, T_DPU, 0x4058, x9   // DPU_WDMA_SIZE_0
        SETR    NPU_OP_RDMA+3, T_RDMA, 0x5014, x9  // RDMA_DATA_CUBE_CHANNEL
        orr     x9, x9, x9, lsl #16
        SETR    62, T_DPU, 0x403c, x9   // DPU_DATA_CUBE_CHANNEL
        ldr     x9, [x1, #NT_OUT]
        SETR    57, T_DPU, 0x4020, x9   // DPU_DST_BASE_ADDR
        ldr     x10, [x1, #NT_OS]
        SETR    58, T_DPU, 0x4024, x10  // DPU_DST_SURF_STRIDE
        ldr     x11, [x1, #NT_F32]
        lsl     x12, x10, #1            // DPU_SURFACE_ADD: 2 (fp16) or 4 (fp32)
        lsl     x13, x10, #2            // times the plane stride in 16 bytes,
        cmp     x11, #0                 // in its field at bit 4
        csel    x12, x13, x12, ne
        SETR    90, T_DPU, 0x40c0, x12
        cbz     x11, 2f
        SETOP   55, T_DPU, 0x4010, 0xa8000002 // DPU_DATA_FORMAT: fp32 out, fp16 in
        SETOP   67, T_DPU, 0x4050, 0x36e      // DPU_BS_OW_CFG: fp32 elements
        SETOP   80, T_DPU, 0x4084, 0x01       // DPU_OUT_CVT_SCALE: 1, fp32 kept
2:      ldr     x11, [x1, #NT_EW]
        cbz     x11, 9f
        SETOP   NPU_OP_EW_CFG, T_DPU, 0x4070, 0x908202c0 // as npu_task
        SETR    NPU_OP_RDMA+4, T_RDMA, 0x5018, x9  // MRDMA: even planes
        add     x12, x9, x10
        SETR    NPU_OP_RDMA+10, T_RDMA, 0x5038, x12 // ERDMA: odd planes
        SETOP   NPU_OP_RDMA+9, T_RDMA, 0x5034, 0x40000008
        SETOP   NPU_OP_RDMA+12, T_RDMA, 0x5044, 0x17d40
        SETR    NPU_OP_RDMA+11, T_RDMA, 0x5040, x10 // RDMA_EW_SURF_STRIDE
        SETR    NPU_OP_RDMA+14, T_RDMA, 0x504c, x10 // RDMA_SURF_NOTCH
        SETR    NPU_OP_RDMA+17, T_RDMA, 0x506c, x10 // RDMA_EW_SURF_NOTCH
9:      ret

// int npa_qk_submit(uint64 layer x0, uint64 slot x1) -> 0 (npa_pv_submit the
// same): the scores job (the P V job) of the half in the slot (npa_g), in
// the layer's IOMMU domain, started as npu_mm_submit starts a matmul
// (npu_kick, npu_mm_wait); npu_up_s of the slot then describes the scores
// (O^T) for npu_mm_post. Kv head j runs on core j mod 3, its tasks in order
// (each part of P V after the first adds to the outputs of those before).
// Tasks: QK^T of positions p0 .. p0 + P' of kv head j: features its K rows
// there, weights its G q heads' rows, fp32 scores into the planes there;
// part of P V of positions c0 .. c0 + K': features V^T planes c0 / 8 ..,
// weights its P block, fp16 O^T.
        .equ NS_P,      96                      // npa_task's parameters
        .equ NS_DOM,    184
        .equ NS_C0,     192                     // first task of core 0, 1, 2
        .equ NS_SZ,     224
npa_qk_submit:
        mov     x2, #0
        b       npa_submit
npa_pv_submit:
        mov     x2, #1
npa_submit:
        stp     x29, x30, [sp, #-NS_SZ]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x20, x0                 // layer
        mov     x21, x1                 // slot
        mov     x22, x2                 // 0 scores, 1 P V
        ADR_L   x19, npa_g
        mov     x9, #NG_SZ
        madd    x19, x21, x9, x19       // x19 = the half
        ADR_L   x9, npu_ldom
        ldrb    w10, [x9, x20]
        str     x10, [sp, #NS_DOM]
        add     x10, x21, x10, lsl #1
        mov     x9, #NB_DSZ
        ADR_L   x28, npu_bufs
        madd    x28, x10, x9, x28       // x28 = the slot's buffers in the domain
        ldr     x24, [x28, #(NB_ATT + NB_DMA)] // x24 = its attention buffer
        ADR_L   x9, npu_wbufs
        mov     x10, #NB_SZ
        madd    x9, x20, x10, x9
        ldr     x25, [x9, #NB_DMA]
        ADR_L   x9, npa_kvoff
        ldr     x9, [x9]
        add     x25, x25, x9            // x25 = the layer's K features,
        cbz     x22, 1f
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_N_KV_HEADS]
        ADR_L   x10, npa_pcap
        ldr     x10, [x10]
        mul     x9, x9, x10
        add     x25, x25, x9, lsl #8    // or V features
1:      mov     x27, #0                 // x27 = task
        mov     x23, #0                 // x23 = core
2:      add     x9, sp, #NS_C0
        str     x27, [x9, x23, lsl #3]
        mov     x20, x23                // x20 = kv head
3:      ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_N_KV_HEADS]
        cmp     x20, x9
        b.hs    6f
        mov     x26, #0                 // x26 = its task
4:      ldr     x9, [x19, #NG_NT]
        ldr     x10, [x19, #NG_NP]
        cmp     x22, #0
        csel    x9, x9, x10, eq
        cmp     x26, x9
        b.hs    5f
        ldr     x11, [x19, #NG_NPAD]
        ldr     x14, [x19, #NG_NK]
        ADR_L   x15, npa_pcap
        ldr     x15, [x15]
        mul     x16, x20, x15
        lsl     x16, x16, #8            // kv * Pcap * 256: its K or V^T
        ADR_L   x17, npa_off
        add     x17, x17, x21, lsl #5
        cbnz    x22, 41f
        ldr     x9, [x19, #NG_PT]       // QK^T: positions p0 .. p0 + P'
        mul     x10, x26, x9
        sub     x12, x11, x10
        cmp     x12, x9
        csel    x12, x12, x9, lo
        lsr     x13, x12, #2            // 4 lines of P' / 4 pixels
        mov     x9, #4
        stp     x13, x9, [sp, #(NS_P + NT_W)]
        mov     x13, #128               // head_dim channels, NK kernels
        stp     x13, x14, [sp, #(NS_P + NT_K)]
        add     x16, x16, x10, lsl #4
        add     x16, x25, x16           // its K rows from p0
        lsl     x15, x15, #4            // planes of Pcap * 16 bytes
        stp     x16, x15, [sp, #(NS_P + NT_IN)]
        mul     x16, x20, x14
        add     x16, x24, x16, lsl #8   // its Q weights
        str     x16, [sp, #(NS_P + NT_WT)]
        ldr     x15, [x17, #16]
        add     x15, x24, x15           // the scores,
        mul     x16, x20, x14
        mul     x16, x16, x11
        add     x15, x15, x16, lsl #2   // its planes of Npad * 16 bytes
        add     x15, x15, x10, lsl #4   // from p0
        lsl     x16, x11, #4
        stp     x15, x16, [sp, #(NS_P + NT_OUT)]
        mov     x15, #1
        stp     xzr, x15, [sp, #(NS_P + NT_EW)] // fp32
        b       42f
41:     ldr     x9, [x19, #NG_KP]       // P V: positions c0 .. c0 + K'
        mul     x10, x26, x9
        sub     x12, x11, x10
        cmp     x12, x9
        csel    x12, x12, x9, lo
        mov     x13, #32                // 128 dimensions in 4 lines
        mov     x9, #4
        stp     x13, x9, [sp, #(NS_P + NT_W)]
        stp     x12, x14, [sp, #(NS_P + NT_K)] // K' channels, NK kernels
        add     x16, x16, x10, lsl #8   // V^T planes from c0 / 8 (2 KiB each)
        add     x16, x25, x16
        mov     x15, #2048
        stp     x16, x15, [sp, #(NS_P + NT_IN)]
        ldr     x15, [x17, #8]
        add     x15, x24, x15           // P weights:
        mul     x16, x20, x14
        mul     x16, x16, x11
        add     x15, x15, x16, lsl #1   // its block of NK * Npad * 2 bytes,
        mul     x16, x14, x10
        add     x15, x15, x16, lsl #1   // the part from c0 (NK * c0 * 2)
        str     x15, [sp, #(NS_P + NT_WT)]
        ldr     x15, [x17]
        add     x15, x24, x15           // O^T,
        mul     x16, x20, x14
        add     x15, x15, x16, lsl #8   // its NK * 256 bytes
        mov     x16, #2048
        stp     x15, x16, [sp, #(NS_P + NT_OUT)]
        cmp     x26, #0
        cset    x15, ne                 // the parts after the first add
        stp     x15, xzr, [sp, #(NS_P + NT_EW)] // fp16
42:     ldr     x0, [x28, #(NB_RC + NB_PTR)]
        add     x0, x0, x27, lsl #10
        add     x1, sp, #NS_P
        bl      npa_task
        ldr     x9, [x28, #(NB_RC + NB_DMA)]
        add     x9, x9, x27, lsl #10    // this list
        ldr     x0, [x28, #(NB_TASK + NB_PTR)]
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
        add     x10, sp, #NS_C0         // the core's task before chains to it
        ldr     x10, [x10, x23, lsl #3]
        cmp     x27, x10
        b.eq    43f
        ldr     x0, [x28, #(NB_RC + NB_PTR)]
        sub     x10, x27, #1
        add     x0, x0, x10, lsl #10
        lsl     x10, x9, #16
        movk    x10, #0x0010            // PC_BASE_ADDRESS: this list
        movk    x10, #T_PC, lsl #48
        str     x10, [x0, #(NPU_TASK_BODY * 8)]
        movz    x10, #0x0014            // PC_REGISTER_AMOUNTS: its size
        movk    x10, #NPU_CHAIN_AMOUNT, lsl #16
        movk    x10, #T_PC, lsl #48
        str     x10, [x0, #((NPU_TASK_BODY + 1) * 8)]
43:     add     x27, x27, #1
        add     x26, x26, #1
        b       4b
5:      add     x20, x20, #3
        b       3b
6:      add     x23, x23, #1
        cmp     x23, #3
        b.lo    2b
        ADR_L   x9, npu_sub             // one submit: the three chains
        mov     x10, #112
        madd    x20, x21, x10, x9       // x20 = the slot's struct rknpu_submit
        stp     xzr, xzr, [x20]
        stp     xzr, xzr, [x20, #16]
        stp     xzr, xzr, [x20, #32]
        stp     xzr, xzr, [x20, #48]
        stp     xzr, xzr, [x20, #64]
        stp     xzr, xzr, [x20, #80]
        str     xzr, [x20, #96]
        mov     w9, #NPU_JOB_FLAGS
        mov     w10, #6000              // ms
        stp     w9, w10, [x20]
        str     w27, [x20, #12]         // task_number
        ldr     x9, [x28, #(NB_TASK + NB_OBJ)]
        str     x9, [x20, #24]          // task_obj_addr
        ldr     x9, [sp, #NS_DOM]
        str     w9, [x20, #32]          // iommu_domain_id
        mov     w9, #7
        mov     w10, #-1
        stp     w9, w10, [x20, #56]     // core_mask, fence_fd
        add     x11, sp, #NS_C0         // subcore_task[2 + c]: core c's tasks
        ldp     x12, x13, [x11]
        ldr     x14, [x11, #16]
        sub     x15, x13, x12
        stp     w12, w15, [x20, #80]
        sub     x15, x14, x13
        stp     w13, w15, [x20, #88]
        sub     x15, x27, x14
        stp     w14, w15, [x20, #96]
        ADR_L   x9, npu_up_s            // its outputs, for npu_mm_post
        add     x9, x9, x21, lsl #5
        ldr     x10, [x28, #(NB_ATT + NB_PTR)]
        ADR_L   x11, npa_off
        add     x11, x11, x21, lsl #5
        ldr     x14, [x19, #NG_NK]
        ADR_L   x15, g_ctx
        ldr     x15, [x15, #CTX_N_KV_HEADS]
        mul     x14, x14, x15           // kernels of all kv heads
        cbnz    x22, 7f
        ldr     x12, [x11, #16]         // scores: NK n_kv Npad 4 bytes
        ldr     x13, [x19, #NG_NPAD]
        mul     x14, x14, x13
        lsl     x14, x14, #2
        b       8f
7:      ldr     x12, [x11]              // O^T: NK n_kv 256 bytes
        lsl     x14, x14, #8
8:      add     x10, x10, x12
        stp     x10, xzr, [x9]
        stp     xzr, x14, [x9, #16]
        mov     x0, x21
        mov     x1, x20
        bl      npu_kick
        mov     x0, #0
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #NS_SZ
        ret

// void npa_smax(uint64 layer x0, uint64 slot x1): the softmax items of the
// half in the slot (after npu_mm_post of its scores job): its P weights
npa_smax:
        stp     x29, x30, [sp, #-16]!
        bl      npa_use
        ADR_L   x9, npa_cur
        ldr     x1, [x9, #NG_N]
        add     x1, x1, #3
        lsr     x1, x1, #2
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_N_HEADS]
        mul     x1, x1, x9
        ADR_L   x0, npa_smax_item
        bl      tp_for
        ldp     x29, x30, [sp], #16
        ret

// void npa_out(uint64 layer x0, uint64 slot x1): O^T of the half in the slot
// (after npu_mm_post of its P V job) into the input of O there (npu_mm_in)
npa_out:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        bl      npa_use
        mov     x0, #1                  // O: K = q_dim, its tiles of the half
        ADR_L   x9, npa_cur
        ldr     x1, [x9, #NG_N]
        mov     x2, x19
        mov     x3, x20
        bl      npu_mm_in
        ADR_L   x9, npa_cur
        ldr     x1, [x9, #NG_N]
        add     x1, x1, #7
        lsr     x1, x1, #3
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_N_HEADS]
        mul     x1, x1, x9
        ADR_L   x0, npa_tr_item
        bl      tp_for
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void npa_smax_item(uint64 i x0): the softmax of four tokens of a head of
// the half (npa_cur; item = head * groups of 4 + group): their scores, one
// plane of 4 lanes per position, scaled by tp_scale; lane l counts positions
// 0 .. L0 + l - 1, L0 = a0 + 4 group + 1 (at most Npad). Max per lane, then
// exp(scale (s - max)) (NEXP4: the bits of EXP, four positions at a time)
// into a copy on the stack (the threads write nothing into the scores, which
// the NPU writes) and its sum per lane, position by position from 0, so that
// a token's sum does not depend on its lane (the masked lanes add zeros) nor
// on the passes of the prompt; then the probabilities in fp16, 32 positions
// of the four tokens at a time, into their rows of the P weights of the part
// of P V, zero past each token's positions: each row's 64 bytes written as
// one line, then the four lines cleaned for the NPU (a clean right behind
// its line's store would hold up an A55). Leaf.
npa_smax_item:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     x29, sp
        ADR_L   x19, npa_cur
        ldr     x1, [x19, #NG_N]
        add     x1, x1, #3
        lsr     x1, x1, #2              // groups of 4 tokens
        udiv    x2, x0, x1              // head h
        msub    x3, x2, x1, x0          // group
        ADR_L   x9, tp_gqa
        ldr     w4, [x9]
        udiv    x5, x2, x4              // kv head
        msub    x6, x5, x4, x2          // g
        ldr     x7, [x19, #NG_MQ]
        mul     x6, x6, x7
        add     x20, x6, x3, lsl #2     // x20 = k0: kernel of the first token
        ldr     x8, [x19, #NG_NK]
        ldr     x22, [x19, #NG_NPAD]    // x22 = Npad
        madd    x21, x5, x8, x20
        mul     x21, x21, x22
        ldr     x9, [x19, #NC_S]
        add     x21, x9, x21, lsl #2    // x21 = the plane: 4 tokens per position
        ldr     x9, [x19, #NG_A0]
        add     x23, x9, x3, lsl #2
        add     x23, x23, #1            // x23 = L0
        add     x24, x23, #3
        cmp     x24, x22
        csel    x24, x24, x22, ls       // x24 = L3 (at most Npad)
        mul     x10, x5, x8
        mul     x10, x10, x22
        ldr     x9, [x19, #NC_PW]
        add     x25, x9, x10, lsl #1    // x25 = the P weights of the kv head
        lsl     x9, x22, #4
        add     x9, x9, #80             // [x29 - 80, x29): the constants of
        sub     sp, sp, x9              // NEXP_STEP
        mov     x26, sp                 // x26 = e: Npad * 16 bytes
        // the max per lane
        mvni    v16.4s, #0x7f, msl #16  // -inf
        mov     v17.16b, v16.16b
        mov     v18.16b, v16.16b
        mov     v19.16b, v16.16b
        mov     v20.16b, v16.16b
        mov     x9, x21
        mov     x10, #0                 // position
1:      add     x12, x10, #4
        cmp     x12, x23
        b.hi    2f
        ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x9], #64
        fmax    v16.4s, v16.4s, v0.4s
        fmax    v17.4s, v17.4s, v1.4s
        fmax    v18.4s, v18.4s, v2.4s
        fmax    v19.4s, v19.4s, v3.4s
        mov     x10, x12
        b       1b
2:      cmp     x10, x23
        b.hs    3f
        ldr     q0, [x9], #16
        fmax    v16.4s, v16.4s, v0.4s
        add     x10, x10, #1
        b       2b
3:      ADR_L   x14, npa_masks          // L0 .. L3 - 1: lanes 1-3, 2-3, 3
4:      cmp     x10, x24
        b.hs    5f
        ldr     q0, [x9], #16
        ldr     q1, [x14], #16
        bif     v0.16b, v20.16b, v1.16b
        fmax    v16.4s, v16.4s, v0.4s
        add     x10, x10, #1
        b       4b
5:      fmax    v16.4s, v16.4s, v17.4s
        fmax    v18.4s, v18.4s, v19.4s
        fmax    v16.4s, v16.4s, v18.4s  // v16 = max
        // e = exp(scale (s - max)) (NEXP_STEP: EXP's bits), their sums
        ADR_L   x9, expf_consts
        ld1r    {v19.4s}, [x9]          // lo
        ldr     q20, [x9, #8]           // log2e, ln2 hi, ln2 lo, c6
        add     x10, x9, #24
        ld1r    {v0.4s}, [x10], #4      // c5
        ld1r    {v1.4s}, [x10], #4      // c4
        ld1r    {v2.4s}, [x10], #4      // c3
        ld1r    {v3.4s}, [x10], #4      // c2
        ld1r    {v25.4s}, [x10]         // 1.0
        movz    w11, #0x4b40, lsl #16
        dup     v21.4s, w11             // 1.5 2^23
        sub     x15, x29, #80
        stp     q0, q1, [x15]
        stp     q2, q3, [x15, #32]
        str     q25, [x15, #64]
        ADR_L   x12, tp_scale
        ld1r    {v17.4s}, [x12]
        movi    v18.4s, #0              // the sums, position by position
        mov     x9, x21
        mov     x12, x26
        mov     x10, #0
        lsl     x16, x22, #6            // the plane of item i + 4 (the next
6:      add     x13, x10, #4            // claim of a thread, mostly) into L2
        cmp     x13, x23
        b.hi    7f
        ldp     q0, q5, [x9]
        ldp     q10, q15, [x9, #32]
        prfm    pldl2keep, [x9, x16]
        add     x9, x9, #64
        fsub    v0.4s, v0.4s, v16.4s
        fsub    v5.4s, v5.4s, v16.4s
        fsub    v10.4s, v10.4s, v16.4s
        fsub    v15.4s, v15.4s, v16.4s
        fmul    v0.4s, v0.4s, v17.4s
        fmul    v5.4s, v5.4s, v17.4s
        fmul    v10.4s, v10.4s, v17.4s
        fmul    v15.4s, v15.4s, v17.4s
        NEXP4
        fadd    v18.4s, v18.4s, v0.4s
        fadd    v18.4s, v18.4s, v5.4s
        fadd    v18.4s, v18.4s, v10.4s
        fadd    v18.4s, v18.4s, v15.4s
        stp     q0, q5, [x12]
        stp     q10, q15, [x12, #32]
        add     x12, x12, #64
        mov     x10, x13
        b       6b
7:      cmp     x10, x23                // the rest of all four lanes, then the
        b.hs    8f                      // masked ones
        ldr     q0, [x9], #16
        fsub    v0.4s, v0.4s, v16.4s
        fmul    v0.4s, v0.4s, v17.4s
        NEXP1
        fadd    v18.4s, v18.4s, v0.4s
        str     q0, [x12], #16
        add     x10, x10, #1
        b       7b
8:      ADR_L   x14, npa_masks
17:     cmp     x10, x24
        b.hs    9f
        ldr     q0, [x9], #16
        ldr     q30, [x14], #16
        fsub    v0.4s, v0.4s, v16.4s
        fmul    v0.4s, v0.4s, v17.4s
        NEXP1
        and     v0.16b, v0.16b, v30.16b
        fadd    v18.4s, v18.4s, v0.4s
        str     q0, [x12], #16
        add     x10, x10, #1
        b       17b
9:      add     x13, x24, #31           // zeros to the end of the 32 positions
        and     x13, x13, #~31
        movi    v0.4s, #0
10:     cmp     x10, x13
        b.hs    11f
        str     q0, [x12], #16
        add     x10, x10, #1
        b       10b
11:     fmov    v19.4s, #1.0
        fdiv    v31.4s, v19.4s, v18.4s  // 1 / sum per token
        // P: 32 positions at a time into rows k0 .. k0 + 3 of the 16 of group
        // k0 / 16 in the block of the part: part j = p0 / Kp at j NK Kp 2
        // bytes, its block (p0 - j Kp) / 32 at 1 KiB in the group of 16 Kj
        // 2 bytes
        ldr     x13, [x19, #NG_KP]
        ldr     x14, [x19, #NG_NP]
        ldr     x8, [x19, #NG_NK]
        mov     x10, #0                 // p0
        mov     x12, x26
12:     cmp     x10, x22
        b.hs    19f
        udiv    x15, x10, x13           // j
        msub    x16, x15, x13, x10      // c
        sub     x17, x14, #1
        mul     x11, x17, x13
        sub     x11, x22, x11           // the last part's K'
        cmp     x15, x17
        csel    x11, x13, x11, lo       // Kj
        mul     x3, x15, x8
        mul     x3, x3, x13             // j NK Kp
        lsr     x4, x20, #4
        mul     x4, x4, x11
        add     x3, x3, x4, lsl #4      // + (k0 / 16) Kj 16
        lsr     x4, x16, #5
        add     x3, x3, x4, lsl #9      // + (c / 32) 512
        and     x4, x20, #15
        add     x3, x3, x4, lsl #5      // + (k0 mod 16) 32
        add     x3, x25, x3, lsl #1
        cmp     x10, x24
        b.hs    15f
        PBLK8   12, 16, 20, 24          // 8 positions at a time: the pieces
        PBLK8   13, 17, 21, 25          // of rows 0 .. 3, then each row's line
        PBLK8   14, 18, 22, 26          // whole and out of the cache
        PBLK8   15, 19, 23, 27
        st1     {v12.8h, v13.8h, v14.8h, v15.8h}, [x3]
        add     x4, x3, #64
        st1     {v16.8h, v17.8h, v18.8h, v19.8h}, [x4]
        add     x4, x3, #128
        st1     {v20.8h, v21.8h, v22.8h, v23.8h}, [x4]
        add     x4, x3, #192
        st1     {v24.8h, v25.8h, v26.8h, v27.8h}, [x4]
        b       16f
15:     movi    v0.4s, #0               // past every token's positions
        stp     q0, q0, [x3]
        stp     q0, q0, [x3, #32]
        stp     q0, q0, [x3, #64]
        stp     q0, q0, [x3, #96]
        stp     q0, q0, [x3, #128]
        stp     q0, q0, [x3, #160]
        stp     q0, q0, [x3, #192]
        stp     q0, q0, [x3, #224]
16:     dc      cvac, x3
        add     x4, x3, #64
        dc      cvac, x4
        add     x4, x3, #128
        dc      cvac, x4
        add     x4, x3, #192
        dc      cvac, x4
        add     x10, x10, #32
        b       12b
19:     dsb     sy
        mov     sp, x29
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// void npa_tr_item(uint64 i x0): O^T of eight tokens of a head (item = head
// * groups of 8 + group; a plane of O^T: 8 tokens per dimension) into the
// input of O (npk: K = q_dim, Mt, buffer): planes 16 h .. 16 h + 15, the
// row of each token, 8 dimensions per 16 bytes; tokens of the half only.
// npu_mm_submit cleans the input. Leaf.
npa_tr_item:
        sub     sp, sp, #(8 * 16 + 64)  // [0..128): the eight rows, [128..192):
        ADR_L   x9, npa_cur             // their destinations
        ldr     x1, [x9, #NG_N]
        add     x2, x1, #7
        lsr     x2, x2, #3              // groups of 8 tokens
        udiv    x3, x0, x2              // head h
        msub    x4, x3, x2, x0          // group
        ADR_L   x10, tp_gqa
        ldr     w10, [x10]
        udiv    x5, x3, x10             // kv head
        msub    x6, x5, x10, x3         // g
        ldr     x7, [x9, #NG_MQ]
        mul     x6, x6, x7
        add     x6, x6, x4, lsl #3      // k0
        ldr     x7, [x9, #NG_NK]
        madd    x6, x5, x7, x6          // kv NK + k0
        ldr     x8, [x9, #NC_OT]
        add     x8, x8, x6, lsl #8      // its plane: 128 dimensions x 8 tokens
        lsl     x4, x4, #3              // t0 of the group
        sub     x11, x1, x4
        cmp     x11, #8
        mov     x12, #8
        csel    x11, x11, x12, lo       // tokens in it
        ADR_L   x9, npk
        ldp     x12, x13, [x9, #16]     // K, Mt
        ldr     x14, [x9, #32]          // input buffer
        lsl     x15, x13, #4            // plane stride Mt * 16
        mul     x16, x15, x3
        lsl     x16, x16, #4            // planes of head h: 16 h * Mt * 16
        add     x14, x14, x16
        mov     x16, #0
1:      add     x17, x4, x16            // token t: tile t / Mt, row t mod Mt
        udiv    x9, x17, x13
        msub    x10, x9, x13, x17
        mul     x9, x9, x13
        mul     x9, x9, x12
        add     x9, x14, x9, lsl #1
        add     x9, x9, x10, lsl #4
        add     x10, sp, #128
        str     x9, [x10, x16, lsl #3]
        add     x16, x16, #1
        cmp     x16, x11
        b.lo    1b
        mov     x16, #16                // 16 blocks of 8 dimensions
2:      ld1     {v0.8h, v1.8h, v2.8h, v3.8h}, [x8], #64
        ld1     {v4.8h, v5.8h, v6.8h, v7.8h}, [x8], #64
        trn1    v8.8h, v0.8h, v1.8h     // 8 x 8 transpose: rows of dimensions
        trn2    v9.8h, v0.8h, v1.8h     // -> rows of tokens
        trn1    v10.8h, v2.8h, v3.8h
        trn2    v11.8h, v2.8h, v3.8h
        trn1    v12.8h, v4.8h, v5.8h
        trn2    v13.8h, v4.8h, v5.8h
        trn1    v14.8h, v6.8h, v7.8h
        trn2    v15.8h, v6.8h, v7.8h
        trn1    v16.4s, v8.4s, v10.4s
        trn2    v18.4s, v8.4s, v10.4s
        trn1    v17.4s, v9.4s, v11.4s
        trn2    v19.4s, v9.4s, v11.4s
        trn1    v20.4s, v12.4s, v14.4s
        trn2    v22.4s, v12.4s, v14.4s
        trn1    v21.4s, v13.4s, v15.4s
        trn2    v23.4s, v13.4s, v15.4s
        trn1    v0.2d, v16.2d, v20.2d
        trn1    v1.2d, v17.2d, v21.2d
        trn1    v2.2d, v18.2d, v22.2d
        trn1    v3.2d, v19.2d, v23.2d
        trn2    v4.2d, v16.2d, v20.2d
        trn2    v5.2d, v17.2d, v21.2d
        trn2    v6.2d, v18.2d, v22.2d
        trn2    v7.2d, v19.2d, v23.2d
        st1     {v0.8h, v1.8h, v2.8h, v3.8h}, [sp]
        add     x9, sp, #64
        st1     {v4.8h, v5.8h, v6.8h, v7.8h}, [x9]
        mov     x17, #0
3:      ldr     q0, [sp, x17, lsl #4]
        add     x10, sp, #128
        ldr     x9, [x10, x17, lsl #3]
        str     q0, [x9]
        add     x9, x9, x15             // the next plane
        str     x9, [x10, x17, lsl #3]
        add     x17, x17, #1
        cmp     x17, x11
        b.lo    3b
        subs    x16, x16, #1
        b.ne    2b
        add     sp, sp, #(8 * 16 + 64)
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
        cmp     x19, #5                 // the 5th: v6's fused projection of
        b.lo    1b                      // an attention layer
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
npu_t_dsize2:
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
npu_t_dma1:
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
npu_t_format:
        RC      T_DPU, 0x4010, 0x48000002       // DPU_DATA_FORMAT: fp16 out, fp16 in
        RC      T_DPU, 0x4014                   // DPU_OFFSET_PEND
        RC      T_DPU, 0x4020                   // DPU_DST_BASE_ADDR
        RC      T_DPU, 0x4024                   // DPU_DST_SURF_STRIDE
npu_t_width:
        RC      T_DPU, 0x4030                   // DPU_DATA_CUBE_WIDTH: 1
        RC      T_DPU, 0x4034                   // DPU_DATA_CUBE_HEIGHT
        RC      T_DPU, 0x4038                   // DPU_DATA_CUBE_NOTCH_ADDR
        RC      T_DPU, 0x403c                   // DPU_DATA_CUBE_CHANNEL
        RC      T_DPU, 0x4040, 0x53             // DPU_BS_CFG: bias / scale bypassed
        RC      T_DPU, 0x4044                   // DPU_BS_ALU_CFG
        RC      T_DPU, 0x4048                   // DPU_BS_MUL_CFG
        RC      T_DPU, 0x404c                   // DPU_BS_RELUX_CMP_VALUE
npu_t_owcfg:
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
npu_t_cvtscale:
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
        .if     (npu_t_dsize2 - npu_template) != 6 * 8 || (npu_t_dma1 - npu_template) != 24 * 8
        .error  "npu_template: the CNA ops of npa_task moved"
        .endif
        .if     (npu_t_format - npu_template) != 55 * 8 || (npu_t_width - npu_template) != 59 * 8
        .error  "npu_template: the DPU ops of npa_task moved"
        .endif
        .if     (npu_t_owcfg - npu_template) != 67 * 8 || (npu_t_cvtscale - npu_template) != 80 * 8
        .error  "npu_template: the DPU output ops of npa_task moved"
        .endif

msg_npu_on:  .asciz "[asm-llm] npu    : prompt matmuls"
msg_npu_att: .asciz " and attention"
msg_npu_on2: .asciz " on the NPU (fp16), weights "
msg_npu_mb:  .asciz " MiB"
msg_npu_dom1: .asciz " ("
msg_npu_dom2: .asciz " IOMMU domains)"
msg_npu_in:  .asciz " in "
msg_npu_ms:  .asciz " ms\n"
msg_npu_r1:  .asciz "[asm-llm] npu    : layers with their own fp16 weights "
msg_npu_r2:  .asciz ", taking turns in two buffers (converted for each prompt) "
msg_npu_r3:  .asciz "; pinned "
msg_npu_r4:  .asciz " MiB\n"
msg_npu_off: .asciz "[asm-llm] npu    : off ("
msg_npu_why1: .asciz "no rknpu device)\n"
msg_npu_why2: .asciz "Qwen3 models only)\n"
msg_npu_why3: .asciz "driver buffers)\n"
msg_npu_why4: .asciz "not enough free memory for the fp16 weights)\n"
npu_meminfo: .asciz "/proc/meminfo"
        .balign 16
npa_masks: .word 0, -1, -1, -1          // the lanes still counting at L0, L0 + 1,
        .word   0, 0, -1, -1            // L0 + 2 (npa_smax_item)
        .word   0, 0, 0, -1

npu_wbanks:                             // npu_kind: weight banks for groups of
        .byte   2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 2  // e 1 .. 16
        .byte   3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2  // e 17 .. 32
        .byte   3, 3, 3, 3, 4, 4, 4, 3, 4, 4, 4, 4, 4, 4, 4, 4  // e 33 .. 48
        .byte   4, 4, 4, 4, 4, 4, 5, 4, 5, 5, 5, 5, 5, 5, 5, 4  // e 49 .. 64
        .byte   5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 5  // e 65 .. 80
        .byte   6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 6, 7, 7, 7, 6  // e 81 .. 96
        .byte   7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 8, 8, 8, 7  // e 97 .. 112
        .byte   8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8  // e 113 .. 128

npu_heap_path: .asciz "/dev/dma_heap/system"
npu_wti: .byte  WTI_PROJ, WTI_O, WTI_SH, WTI_SH, WTI_PROJ // g_wt's entry of a
        .byte   WTI_MIX, WTI_MIX, WTI_MIX, WTI_MIX // matmul's rows (npu_conv_rec)

        .data
npu_path: .asciz "/dev/dri/renderD128"
        .balign 8
npu_heap_fd: .quad -1                   // the system dma-heap while npu_init runs

        .bss
        .balign 64
npu_bufs:  .skip NPU_MAX_DOM * 2 * NB_DSZ // the buffers of a pass, per domain
                                        // and slot
npu_wbufs: .skip (MAX_LAYERS + 1) * NB_SZ // weights, one buffer per layer, and PLE's
                                        // (follows npu_bufs: npu_release)
npu_nxb:   .skip 3 * NB_SZ                 // npux.s: its block, its jobs' register
                                        // lists, their task table (follows it)
        .balign 8
npu_kinds: .skip NPU_NK * NK_SZ        // the 5th: v6, the 6th to 9th: v7 (.Lni_kinds6),
                                        // the 10th: PLE
npu_kinds_r: .skip NPU_NK * NK_SZ      // those of the ring's layers (npu_ring_lay)
npu_kinds_t: .skip NK_SZ
npu_nmm:   .skip 8                      // matmuls of a layer there: 4, 2 with experts (v5),
                                        // 9 in v7 (4 not in the block: 0's place)
npu_io:    .skip 2 * NB_N * 8           // sizes of the buffers of slot 0, 1 (as NB_IN ..)
npu_ndom:  .skip 8                      // domains in use
npu_ldom:  .skip MAX_LAYERS + 1         // domain of each layer, 0 of PLE's block
npu_wa_list: .skip MAX_LAYERS           // layers without weight buffers yet
        .balign 8
npu_wa:    .skip 16                     // npu_walloc_item: domain, bytes
npu_fd:    .skip 8
npk:       .skip 40                     // input of the pass for the items: rows, stride
                                        // (npu_pack_rows), K, Mt, input buffer
npu_up:    .skip 32                     // outputs for the items: buffer, Mt, N, bytes
                                        // (32 bits) and npu_copies (32 bits)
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
npu_cv:    .skip 72                     // npu_conv_mm's record, its first group (npu_conv_rec)
npu_nrt:   .skip 8                      // the router's rows in matmul 2 (0: none)
npu_nx:    .skip 8                      // bytes of npux.s's block (0: none)
npu_xn:    .skip 24                     // its job's tasks on each core
npu_xsub:  .skip 112                    // the job's struct rknpu_submit
npu_ple:   .skip 8                      // bytes of PLE's weights here (0: on the CPU)
npu_zrow:  .skip NPU_ZROW               // zeros: the rows past a matmul's in the file
npu_mem_cap: .skip 8                    // --npu-mem: MiB + 1 (0: none)
npu_mem0: .skip 8                       // MemAvailable at the start (main.s)
npu_ring:  .skip 8                      // layers take turns in the last two blocks
npu_nres:  .skip 8                      // layers with blocks of their own
npu_rnext: .skip 8                      // 1: --serve, other prompts may follow
npu_rl:    .skip 16                     // the layer in each of the two (-1: none)
npu_rj:    .skip 8                      // the layer of the open list (-1: none)
npu_rtk:   .skip 8                      // npu_ring_aitem: the claims
npu_rq:    .skip 8                      // the pool's claims in the waits of a layer
npu_rtaken: .skip 8                     // of this one so far
npu_rm:    .skip (RM_N + 1) * RM_SZ     // the list's matmuls
        .balign 64
npu_rclaim: .skip 64                    // its number << 48, items << 24, next item
npu_rdone: .skip 64                     // items done
npu_ml:    .skip 16                     // the last job's layer and matmul
        .ifdef MOE_PROF
npu_ring_ns: .skip 16                   // conversion ns: all, before a matmul
npu_rcnt:  .skip 24                     // groups of 16 rows converted: by the side
                                        // threads, in the waits, before a matmul
        .endif
g_npu_on:  .skip 8                      // the NPU takes the prompt's matmuls
npa_on:    .skip 8                      // and the attention of this prompt
npa_on0:   .skip 8                      // as after npu_init (--serve)
npa_act:   .skip 8                      // of this pass
npa_wr:    .skip 8                      // its K and V into the NPU's layouts
npa_pos:   .skip 8                      // positions in the NPU's K and V so far
npa_pcap:  .skip 8                      // positions they hold (a multiple of 32)
npa_kvoff: .skip 8                      // offset of K in a layer's block
npa_mq:    .skip 16                     // tokens slot 0, 1 hold
npa_off:   .skip 64                     // per slot: offsets of O^T, P, scores
npa_g:     .skip 2 * NG_SZ              // per slot: its half
        .balign 16
npa_cur:   .skip NC_SZ                  // the half the items work on
fb_npu:    .skip 8                      // this prompt pass runs them on the NPU
        .ifdef NPU_PROF
npu_prof:  .skip NPU_NK * 48
npu_profc: .skip 9 * 8
npu_profw: .skip 8                      // time the main thread waited for the NPU
        .endif
