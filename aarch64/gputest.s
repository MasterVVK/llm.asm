// ============================================================================
// gputest.s — board test of gpu.s, the kbase CSF client for the RK3588's
// Mali-G610 (AArch64, zero libc). Build: aarch64/build_gpu.sh.
//
//   gputest [--dev PATH] probe
//       interface version, driver version, GPU properties, CSF global
//       interface, LATEST_FLUSH; then one buffer of each kind (uncached,
//       CPU-cached, executable) is allocated, mapped, written, read back and
//       freed. Submits nothing to the GPU.
//   gputest [--dev PATH] cs [COUNT]
//       COUNT (default 3, at most 100000) jobs of command stream instructions
//       only: MOVE48 and MOVE32, STORE_MULTIPLE of a register into the sync
//       object's page, WAIT, then the completion (SYNC_SET32 of the job's
//       sequence number). Each job is 64 bytes of the 64 KiB ring, so a
//       COUNT above 1024 wraps it. Prints the sync value, the stored word and
//       the time from submission to the wake-up for the first 4 jobs, the
//       last one and any that fails; then the latencies' min, mean and max.
//   gputest [--dev PATH] hello SHADER.bin [key=value ...]
//       runs a raw Valhall shader (see "hello" below) over n threads and
//       prints the output buffer.
//   gputest dump
//       no device: prints the command streams of "cs" and "hello" and the
//       descriptors of "hello", built with fixed fake addresses, so that their
//       encodings can be checked offline.
// Exit status: 0 success, 1 failure (each failed ioctl or mmap is printed as
// "gpu: <what> failed: errno N (NAME)" on stderr), 2 usage.
//
// hello: the shader and its parameters
// - SHADER.bin: raw little-endian 64-bit Valhall (v10) instruction words, at
//   most 64 KiB, a multiple of 8 bytes. It is copied to offset 0 of
//   executable GPU memory (128-byte aligned) and zero-padded to
//   ALIGN(size + 16, 128) bytes; the last instruction must carry .end.
// - n=N         threads (default 64, at most 1048576)
// - wg=W        threads of a workgroup, along x (default 1, at most 1024);
//               jobs = ceil(n / W) workgroups along x
// - regs=32|64  register allocation of the shader program descriptor
//               (default 32: then only r0-r15 and r48-r63 exist)
// - preload=M   16-bit mask of r48..r63 preloaded (bit i = r(48 + i);
//               default 0x1000 = r60). Compute preloads: r55 local id x |
//               y << 16, r56 local id z, r57-r59 workgroup id x, y, z,
//               r60-r62 global id x, y, z.
// - merge=0|1   "allow merging workgroups" in WG_SIZE (default 1 when
//               wg = 1, else 0)
// - stride=S    output bytes per thread, a multiple of 4 (default 4, at most
//               256): the output buffer holds jobs * W * S bytes, then 64
//               guard words; all of it is filled with 0xDEADBEEF first
// - u1=V u2=V u3=V  64-bit uniforms in place of the defaults below
// - srt=0|1     pass a resource table (default 0: SRT_0 = 0): one entry,
//               whose two buffer descriptors are the output and the input
// - cached=0|1  CPU-cached output and input buffers with explicit cache
//               maintenance (default 0: uncached CPU mappings)
// - check=gid|none  gid (the default when stride = 4) passes when out[i] == i
//               for i < n; either way the guard words must stay untouched
// - show=K      output words printed (default 16)
// - save=PATH   write the output data (jobs * W * S bytes) to PATH
// - in=BYTES    size of the input buffer, rounded up to 4 KiB (default
//               jobs * W * 4 bytes); every word i holds i. All the GPU memory of
//               the run (4 KiB sync page, 64 KiB ring, the code, a page of
//               descriptors, the output and the input buffers, each in whole
//               pages) must stay within 64 MiB: checked before the device is
//               opened
// Uniforms (FAU, 4 entries of 64 bits): u0 = GPU address of the output
// buffer; u1 = GPU address of the input buffer; u2.w0 = n; u3 = 0 — u1..u3
// unless given. Thread storage: no TLS, no workgroup memory.
// ============================================================================
        .include "constants.s"
        .include "gpu_defs.s"

        .equ SHADER_MAX,        65536
        .equ HELLO_N_MAX,       1048576
        .equ GUARD_WORDS,       64
        .equ POISON,            0xDEADBEEF
        .equ CS_MAGIC,          0x600D0000      // + job index, stored by "cs"
        .equ WAIT_NS,           2000000000      // 2 s per job
        .equ CS_JOBS_MAX,       100000          // "cs": 64 bytes of ring a job, so
        .equ CS_JOBS_SHOWN,     4               // 1025 and up wrap the ring
        .equ HELLO_FIXED_BYTES, (4096 + CS_RING_SIZE + 4096) // sync, ring, descriptors
        // descriptor area of "hello" (one page)
        .equ D_FAU,             0x00            // 4 x u64
        .equ D_TSD,             0x40            // 32 bytes, align 64
        .equ D_SPD,             0x80            // 32 bytes, align 32
        .equ D_SRT,             0xC0            // 4 entries of 16 bytes, align 64
        .equ D_BD,              0x100           // 2 buffer descriptors of 32 bytes
        .equ D_SIZE,            0x140
        .equ FAU_COUNT,         4
        // fake addresses of "dump"
        .equ FAKE_EVT,          0x7f0000003000
        .equ FAKE_DESC,         0x7f0000001000
        .equ FAKE_EXEC,         0x800000000000
        .equ FAKE_OUT,          0x7f0000010000
        .equ FAKE_IN,           0x7f0000020000
// hello parameters (hp) and values (hv)
        .equ HP_N,              0
        .equ HP_WG,             8
        .equ HP_REGS,           16
        .equ HP_PRELOAD,        24
        .equ HP_MERGE,          32
        .equ HP_SRT,            40
        .equ HP_CACHED,         48
        .equ HP_CHECK,          56
        .equ HP_SHOW,           64
        .equ HP_STRIDE,         72
        .equ HP_U1,             80
        .equ HP_U2,             88
        .equ HP_U3,             96
        .equ HP_UGIVEN,         104             // bit 1 << k: uk given
        .equ HP_SAVE,           112             // path or 0
        .equ HP_IN,             120             // in=BYTES, 0 = jobs * W * 4
        .equ HP_SIZE,           128
        .equ HV_JOBS,           0
        .equ HV_THREADS,        8
        .equ HV_OUT_BYTES,      16
        .equ HV_IN_BYTES,       24
        .equ HV_CODE_BYTES,     32
        .equ HV_EXEC_BYTES,     40
        .equ HV_EXEC_CPU,       48
        .equ HV_EXEC_GPU,       56
        .equ HV_DESC_CPU,       64
        .equ HV_DESC_GPU,       72
        .equ HV_OUT_CPU,        80
        .equ HV_OUT_GPU,        88
        .equ HV_IN_CPU,         96
        .equ HV_IN_GPU,         104
        .equ HV_OUT_DATA,       112             // threads * stride
        .equ HV_SIZE,           120

        .text
        .global _start

_start:
        ldr     x19, [sp]               // argc
        add     x20, sp, #8             // argv
        cmp     x19, #3
        b.lo    1f
        ldr     x0, [x20, #8]
        ADR_L   x1, s_opt_dev
        bl      str_eq
        cbz     x0, 1f
        ldr     x0, [x20, #16]
        bl      gpu_set_dev
        sub     x19, x19, #2
        add     x20, x20, #16
1:      cmp     x19, #2
        b.lo    usage
        ldr     x21, [x20, #8]          // the command
        mov     x0, x21
        ADR_L   x1, s_cmd_probe
        bl      str_eq
        cbnz    x0, cmd_probe
        mov     x0, x21
        ADR_L   x1, s_cmd_cs
        bl      str_eq
        cbnz    x0, cmd_cs
        mov     x0, x21
        ADR_L   x1, s_cmd_hello
        bl      str_eq
        cbnz    x0, cmd_hello
        mov     x0, x21
        ADR_L   x1, s_cmd_dump
        bl      str_eq
        cbnz    x0, cmd_dump
usage:
        mov     x0, #2
        ADR_L   x1, s_usage
        bl      write_cstr
        mov     x0, #2
        bl      sys_exit_group

// noreturn finish(uint64 ok x0): gpu_close, "<cmd>: OK" or "<cmd>: FAILED",
// exit 0 or 1 (x21 = the command's name)
finish:
        mov     x22, x0
        bl      gpu_close
        mov     x0, #1
        mov     x1, x21
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_ok
        ADR_L   x2, s_failed
        cmp     x22, #0
        csel    x1, x1, x2, ne
        bl      write_cstr
        cmp     x22, #0
        cset    x0, eq
        bl      sys_exit_group

// --- probe ---------------------------------------------------------------------

cmd_probe:
        bl      gpu_open
        tbnz    x0, #63, 9f
        bl      gpu_info
        mov     x23, #1                 // all good so far
        ldr     x0, =GMEM_DATA
        ADR_L   x1, s_k_data
        bl      probe_alloc
        and     x23, x23, x0
        ldr     x0, =GMEM_DATA_CACHED
        ADR_L   x1, s_k_cached
        bl      probe_alloc
        and     x23, x23, x0
        ldr     x0, =GMEM_EXEC
        ADR_L   x1, s_k_exec
        bl      probe_alloc
        and     x23, x23, x0
        mov     x0, x23
        b       finish
9:      mov     x0, #0
        b       finish

// uint64 probe_alloc(uint64 flags x0, const char *kind x1) -> 1 if a
// two-page buffer of these flags maps, keeps what was written and frees
probe_alloc:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        mov     x20, x1
        mov     x0, #8192
        mov     x1, x19
        bl      gpu_alloc
        cbz     x0, 8f
        mov     x21, x0                 // CPU
        mov     x22, x1                 // GPU
        mov     x23, x2                 // flags returned
        mov     x0, #1
        ADR_L   x1, s_p_alloc
        bl      write_cstr
        mov     x0, #1
        mov     x1, x20
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_p_cpu
        bl      write_cstr
        mov     x0, #1
        mov     x1, x21
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_p_gpu
        bl      write_cstr
        mov     x0, #1
        mov     x1, x22
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_p_flags
        bl      write_cstr
        mov     x0, #1
        mov     x1, x23
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        ldr     x9, =0x9E3779B97F4A7C15 // a pattern: i * golden + i
        mov     x10, #0
1:      mul     x11, x10, x9
        add     x11, x11, x10
        str     x11, [x21, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #1024
        b.lo    1b
        tst     x23, #BM_CACHED_CPU
        b.eq    2f
        mov     x0, x21
        mov     x1, #8192
        bl      gpu_cache_clean
        mov     x0, x21
        mov     x1, #8192
        bl      gpu_cache_inval
2:      dsb     sy
        ldr     x9, =0x9E3779B97F4A7C15
        mov     x10, #0
        mov     x24, #1
3:      mul     x11, x10, x9
        add     x11, x11, x10
        ldr     x12, [x21, x10, lsl #3]
        cmp     x11, x12
        csel    x24, x24, xzr, eq
        add     x10, x10, #1
        cmp     x10, #1024
        b.lo    3b
        ADR_L   x1, s_p_rw_ok
        ADR_L   x2, s_p_rw_bad
        cmp     x24, #0
        csel    x1, x1, x2, ne
        mov     x0, #1
        bl      write_cstr
        tst     x19, #BM_GPU_EX         // executable: the EXEC_VA zone, 2^47 and up
        b.eq    4f
        lsr     x9, x22, #47
        cmp     x9, #1
        ADR_L   x1, s_p_exec_ok
        ADR_L   x2, s_p_exec_bad
        csel    x1, x1, x2, eq
        mov     x0, #1
        bl      write_cstr
4:      mov     x0, x21
        bl      gpu_free
        cmp     x0, #0
        csel    x24, x24, xzr, eq
        mov     x0, x24
        b       9f
8:      mov     x0, #0
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// --- cs: jobs of command stream instructions only ----------------------------

// void cs_build(uint64 i x0): stage job i (without its completion)
cs_build:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        bl      gpu_cs_begin
        ADR_L   x9, gpu_st
        mov     x0, #CSR_SYNC_ADDR
        ldr     x1, [x9, #GS_EVT_GPU]
        bl      gpu_cs_move48
        mov     x0, #CSR_DATA
        ldr     x1, =CS_MAGIC
        add     x1, x1, x19
        bl      gpu_cs_move32
        // STORE_MULTIPLE: r44 (mask 1) at [r40 + 16]
        ldr     x0, =((CS_STORE_MULTIPLE << 56) | (CSR_DATA << 48) | (CSR_SYNC_ADDR << 40) | (1 << 16) | 16)
        bl      gpu_cs_emit
        bl      gpu_cs_wait_all
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

cmd_cs:
        mov     x22, #3                 // jobs
        cmp     x19, #3
        b.lo    1f
        ldr     x0, [x20, #16]
        bl      parse_num
        cbz     x1, usage
        cbz     x0, usage
        ldr     x9, =CS_JOBS_MAX
        cmp     x0, x9
        b.hi    usage
        mov     x22, x0
1:      mov     x28, #-1                // latencies: min, max, sum (ns)
        str     xzr, [sp, #-32]!
        str     xzr, [sp, #8]
        bl      gpu_open
        tbnz    x0, #63, 8f
        bl      gpu_queue_init
        tbnz    x0, #63, 8f
        mov     x23, #0                 // job index
2:      cmp     x23, x22
        b.hs    7f
        mov     x0, x23
        bl      cs_build
        bl      gpu_cs_tail
        mov     x24, x0                 // seq
        bl      sys_clock_ns
        mov     x25, x0
        bl      gpu_submit
        tbnz    x0, #63, 8f
        mov     x0, x24
        ldr     x1, =WAIT_NS
        bl      gpu_wait
        mov     x26, x0
        bl      sys_clock_ns
        sub     x25, x0, x25            // ns
        cmp     x25, x28
        csel    x28, x25, x28, lo
        ldp     x9, x10, [sp]
        cmp     x25, x9
        csel    x9, x25, x9, hi
        add     x10, x10, x25
        stp     x9, x10, [sp]
        ADR_L   x9, gpu_st
        ldr     x27, [x9, #GS_EVT_CPU]
        ldr     x10, [x9, #GS_EVT_CACHED]
        cbz     x10, 3f
        mov     x0, x27
        mov     x1, #32
        bl      gpu_cache_inval
3:      cmp     x23, #CS_JOBS_SHOWN     // the first jobs, the last one, any failure
        b.lo    31f
        add     x9, x23, #1
        cmp     x9, x22
        b.eq    31f
        tbnz    x26, #63, 31f
        ldr     w9, [x27]
        cmp     x9, x24
        b.ne    31f
        ldr     w9, [x27, #16]
        ldr     x10, =CS_MAGIC
        add     x10, x10, x23
        cmp     w9, w10
        b.eq    32f
31:     mov     x0, #1                  // cs job i: sync S (want W), store 0x.. (want 0x..), T us
        ADR_L   x1, s_c_job
        bl      write_cstr
        mov     x0, #1
        mov     x1, x23
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_c_sync
        bl      write_cstr
        mov     x0, #1
        ldr     w1, [x27]
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_c_want
        bl      write_cstr
        mov     x0, #1
        mov     x1, x24
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_c_store
        bl      write_cstr
        mov     x0, #1
        ldr     w1, [x27, #16]
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_c_want_hex
        bl      write_cstr
        mov     x0, #1
        ldr     x1, =CS_MAGIC
        add     x1, x1, x23
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_c_time
        bl      write_cstr
        mov     x0, #1
        mov     x9, #1000
        udiv    x1, x25, x9
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_c_us
        bl      write_cstr
32:     tbnz    x26, #63, 8f            // the wait failed (printed)
        ldr     w9, [x27]
        cmp     x9, x24
        b.ne    8f
        ldr     w9, [x27, #16]
        ldr     x10, =CS_MAGIC
        add     x10, x10, x23
        cmp     x9, x10
        b.ne    8f
        add     x23, x23, #1
        b       2b
7:      mov     x0, #1                  // jobs, latency min / mean / max
        ADR_L   x1, s_c_sum
        bl      write_cstr
        mov     x0, #1
        mov     x1, x22
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_c_min
        bl      write_cstr
        mov     x0, #1
        mov     x9, #1000
        udiv    x1, x28, x9
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_c_mean
        bl      write_cstr
        ldr     x9, [sp, #8]
        udiv    x9, x9, x22
        mov     x10, #1000
        udiv    x1, x9, x10
        mov     x0, #1
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_c_max
        bl      write_cstr
        ldr     x9, [sp]
        mov     x10, #1000
        udiv    x1, x9, x10
        mov     x0, #1
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_c_us
        bl      write_cstr
        mov     x0, #1
        b       finish
8:      mov     x0, #0
        b       finish

// --- hello: a raw shader over n threads -------------------------------------------

// void hello_build(void): the descriptors at hv_desc_cpu (GPU address
// hv_desc_gpu) and the staged command stream of the dispatch (without its
// completion), from hp_* and hv_*
hello_build:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, hv
        ADR_L   x20, hp
        ldr     x21, [x19, #HV_DESC_CPU]
        ldr     x22, [x19, #HV_DESC_GPU]
        mov     x0, x21
        mov     x1, #D_SIZE
        bl      gpu_zero_g
        // FAU: u0 out, u1 in, u2.w0 n, u3 0
        ldr     x13, [x20, #HP_UGIVEN]  // u1..u3: given, else in, n, 0
        ldr     x9, [x19, #HV_OUT_GPU]
        ldr     x10, [x19, #HV_IN_GPU]
        ldr     x11, [x20, #HP_U1]
        tst     x13, #2
        csel    x10, x11, x10, ne
        stp     x9, x10, [x21, #D_FAU]
        ldr     x9, [x20, #HP_N]
        ldr     x11, [x20, #HP_U2]
        tst     x13, #4
        csel    x9, x11, x9, ne
        ldr     x10, [x20, #HP_U3]
        tst     x13, #8
        csel    x10, x10, xzr, ne
        stp     x9, x10, [x21, #(D_FAU + 16)]
        // TSD: no TLS (packed address mode), no workgroup memory
        mov     x9, #0x1F               // WLS instances = log2(0x80000000)
        lsl     x9, x9, #32
        str     x9, [x21, #D_TSD]
        mov     x9, #0x10000000         // TLS address mode packed (word 3)
        lsl     x9, x9, #32
        str     x9, [x21, #(D_TSD + 8)]
        // SPD: shader, compute, register allocation; preload; binary
        mov     x9, #0x18
        ldr     x10, [x20, #HP_REGS]
        cmp     x10, #32
        mov     x10, #0x80000000        // 2 << 30: 32 registers per thread
        csel    x10, x10, xzr, eq
        orr     x9, x9, x10
        ldr     x10, [x20, #HP_PRELOAD]
        orr     x9, x9, x10, lsl #32
        ldr     x10, [x19, #HV_EXEC_GPU]
        stp     x9, x10, [x21, #D_SPD]
        // SRT entry 0 -> the two buffer descriptors; descriptors
        add     x9, x22, #D_BD
        and     x9, x9, #0x00ffffffffffffff
        orr     x9, x9, #(1 << 56)      // contains descriptors
        mov     x10, #64                // bytes of the descriptors
        stp     x9, x10, [x21, #D_SRT]
        ldr     x9, [x19, #HV_OUT_BYTES]
        lsl     x9, x9, #32
        add     x9, x9, #0x19           // type buffer (9), simple (1 << 4)
        ldr     x10, [x19, #HV_OUT_GPU]
        stp     x9, x10, [x21, #D_BD]
        ldr     x9, [x19, #HV_IN_BYTES]
        lsl     x9, x9, #32
        add     x9, x9, #0x19
        ldr     x10, [x19, #HV_IN_GPU]
        stp     x9, x10, [x21, #(D_BD + 32)]
        dsb     sy                      // the descriptors before the job
        // the command stream
        bl      gpu_cs_begin
        ldr     x0, =((CS_REQ_RESOURCE << 56) | 1)
        bl      gpu_cs_emit
        movz    x0, #(CS_SET_SB_ENTRY << 8), lsl #48 // endpoint 0, other 0
        bl      gpu_cs_emit
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV_ALL)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        mov     x1, #0                  // SRT_0: table | 4 entries, or 0
        ldr     x9, [x20, #HP_SRT]
        cbz     x9, 1f
        add     x1, x22, #(D_SRT + 4)
1:      mov     x0, #CSR_SRT
        bl      gpu_cs_move64
        mov     x0, #CSR_FAU            // FAU_0: pointer | count << 56
        mov     x1, #FAU_COUNT
        lsl     x1, x1, #56
        add     x1, x1, x22
        bl      gpu_cs_move64
        mov     x0, #CSR_SPD
        add     x1, x22, #D_SPD
        bl      gpu_cs_move64
        mov     x0, #CSR_TSD
        add     x1, x22, #D_TSD
        bl      gpu_cs_move64
        mov     x0, #CSR_GAO
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x1, [x20, #HP_WG]       // WG_SIZE: x - 1, y - 1 = 0, z - 1 = 0
        sub     x1, x1, #1
        ldr     x9, [x20, #HP_MERGE]
        orr     x1, x1, x9, lsl #31
        mov     x0, #CSR_WG_SIZE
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
        ldr     x1, [x19, #HV_JOBS]
        bl      gpu_cs_move32
        mov     x0, #(CSR_JOB_SIZE + 1)
        mov     x1, #1
        bl      gpu_cs_move32
        mov     x0, #(CSR_JOB_SIZE + 2)
        mov     x1, #1
        bl      gpu_cs_move32
        ldr     x0, =((CS_RUN_COMPUTE << 56) | 1) // task increment 1, axis x
        bl      gpu_cs_emit
        bl      gpu_cs_wait_all
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void gpu_zero_g(void *p x0, uint64 len x1): len a multiple of 8. Leaf.
gpu_zero_g:
        cbz     x1, 2f
1:      str     xzr, [x0], #8
        subs    x1, x1, #8
        b.hi    1b
2:      ret

// void hello_defaults(void): hp_* as documented above
hello_defaults:
        ADR_L   x9, hp
        mov     x10, #64
        str     x10, [x9, #HP_N]
        mov     x10, #1
        str     x10, [x9, #HP_WG]
        str     xzr, [x9, #HP_SRT]
        mov     x10, #-1                // check: gid when stride = 4
        str     x10, [x9, #HP_CHECK]
        mov     x10, #4
        str     x10, [x9, #HP_STRIDE]
        stp     xzr, xzr, [x9, #HP_U1]
        stp     xzr, xzr, [x9, #HP_U3]  // u3, given
        str     xzr, [x9, #HP_SAVE]
        str     xzr, [x9, #HP_IN]
        mov     x10, #32
        str     x10, [x9, #HP_REGS]
        mov     x10, #0x1000
        str     x10, [x9, #HP_PRELOAD]
        mov     x10, #-1                // merge: decided by wg
        str     x10, [x9, #HP_MERGE]
        str     xzr, [x9, #HP_CACHED]
        mov     x10, #16
        str     x10, [x9, #HP_SHOW]
        ret

// uint64 hello_args(char **argv x0, uint64 count x1) -> 1 if every key=value
// is known and in range; then jobs, merge and the buffer sizes in hv
hello_args:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADR_L   x21, hp
1:      cbz     x20, 5f
        ldr     x22, [x19], #8
        sub     x20, x20, #1
        mov     x0, x22                 // save=PATH
        ADR_L   x1, s_key_save
        bl      kv_value
        cbz     x0, 12f
        ldrb    w9, [x0]
        cbz     w9, 9f
        str     x0, [x21, #HP_SAVE]
        b       1b
12:     mov     x0, x22                 // check=gid|none: a word
        ADR_L   x1, s_key_check
        bl      kv_value
        cbz     x0, 2f
        mov     x22, x0
        ADR_L   x1, s_gid
        bl      str_eq
        cbnz    x0, 11f
        mov     x0, x22
        ADR_L   x1, s_none
        bl      str_eq
        cbz     x0, 9f
        str     xzr, [x21, #HP_CHECK]
        b       1b
11:     mov     x9, #1
        str     x9, [x21, #HP_CHECK]
        b       1b
2:      ADR_L   x9, hello_keys          // numeric keys: key, offset, min, max, bit
3:      ldr     x1, [x9]
        cbz     x1, 9f                  // unknown key
        stp     x9, xzr, [sp, #-16]!
        mov     x0, x22
        bl      kv_value
        ldp     x9, xzr, [sp], #16
        cbnz    x0, 4f
        add     x9, x9, #40
        b       3b
4:      stp     x9, xzr, [sp, #-16]!
        bl      parse_num
        ldp     x9, xzr, [sp], #16
        cbz     x1, 9f
        ldp     x10, x11, [x9, #8]      // offset, min
        ldr     x12, [x9, #24]          // max
        cmp     x0, x11
        b.lo    9f
        cmp     x0, x12
        b.hi    9f
        str     x0, [x21, x10]
        ldr     x13, [x9, #32]          // uk given
        ldr     x14, [x21, #HP_UGIVEN]
        orr     x14, x14, x13
        str     x14, [x21, #HP_UGIVEN]
        b       1b
5:      ldr     x9, [x21, #HP_STRIDE]   // stride: a multiple of 4
        tst     x9, #3
        b.ne    9f
        ldr     x10, [x21, #HP_CHECK]   // check: gid needs stride 4
        cmp     x9, #4
        cset    x11, eq
        tbz     x10, #63, 51f
        str     x11, [x21, #HP_CHECK]
        b       52f
51:     cbz     x10, 52f
        cbz     x11, 9f
52:     ldr     x9, [x21, #HP_REGS]     // regs: 32 or 64
        cmp     x9, #32
        b.eq    6f
        cmp     x9, #64
        b.ne    9f
6:      ADR_L   x22, hv
        ldr     x9, [x21, #HP_N]
        ldr     x10, [x21, #HP_WG]
        add     x11, x9, x10
        sub     x11, x11, #1
        udiv    x11, x11, x10           // jobs
        str     x11, [x22, #HV_JOBS]
        mul     x12, x11, x10           // threads
        str     x12, [x22, #HV_THREADS]
        ldr     x13, [x21, #HP_STRIDE]
        mul     x13, x13, x12
        str     x13, [x22, #HV_OUT_DATA]
        add     x13, x13, #(GUARD_WORDS * 4)
        str     x13, [x22, #HV_OUT_BYTES]
        ldr     x13, [x21, #HP_IN]      // in=BYTES rounded up to 4 KiB, else a
        add     x13, x13, #4095         // word per thread
        and     x13, x13, #~4095
        lsl     x14, x12, #2
        cmp     x13, #0
        csel    x13, x13, x14, ne
        str     x13, [x22, #HV_IN_BYTES]
        ldr     x9, [x21, #HP_MERGE]
        tbz     x9, #63, 7f             // given
        cmp     x10, #1
        cset    x9, eq
        str     x9, [x21, #HP_MERGE]
7:      ldr     x9, [x21, #HP_SHOW]     // at most the words written
        ldr     x10, [x22, #HV_OUT_DATA]
        lsr     x10, x10, #2
        cmp     x9, x10
        csel    x9, x9, x10, ls
        str     x9, [x21, #HP_SHOW]
        mov     x0, #1
        b       10f
9:      mov     x0, #0
10:     ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

cmd_hello:
        cmp     x19, #3
        b.lo    usage
        bl      hello_defaults
        add     x0, x20, #24            // key=value arguments
        sub     x1, x19, #3
        bl      hello_args
        cbz     x0, usage
        ldr     x0, [x20, #16]          // the shader file
        bl      read_shader
        cbz     x0, 8f
        bl      hello_print_params
        bl      hello_fits
        cbz     x0, 8f
        bl      gpu_open
        tbnz    x0, #63, 8f
        bl      gpu_queue_init
        tbnz    x0, #63, 8f
        ADR_L   x19, hv
        ADR_L   x20, hp
        ldr     x22, [x19, #HV_CODE_BYTES] // executable memory: the code, zeros
        add     x0, x22, #(16 + 127)
        and     x0, x0, #~127
        str     x0, [x19, #HV_EXEC_BYTES]
        ldr     x1, =GMEM_EXEC
        bl      gpu_alloc
        cbz     x0, 8f
        str     x0, [x19, #HV_EXEC_CPU]
        str     x1, [x19, #HV_EXEC_GPU]
        ldr     x1, [x19, #HV_EXEC_BYTES]
        bl      gpu_zero_g
        ldr     x0, [x19, #HV_EXEC_CPU]
        ADR_L   x1, shader_buf
        mov     x2, #0
1:      ldr     x9, [x1, x2]
        str     x9, [x0, x2]
        add     x2, x2, #8
        cmp     x2, x22
        b.lo    1b
        dsb     sy
        mov     x0, #4096               // descriptors
        ldr     x1, =GMEM_DATA
        bl      gpu_alloc
        cbz     x0, 8f
        str     x0, [x19, #HV_DESC_CPU]
        str     x1, [x19, #HV_DESC_GPU]
        ldr     x27, =GMEM_DATA         // the data buffers: uncached or cached
        ldr     x9, =GMEM_DATA_CACHED
        ldr     x10, [x20, #HP_CACHED]
        cmp     x10, #0
        csel    x27, x27, x9, eq
        ldr     x0, [x19, #HV_OUT_BYTES]
        mov     x1, x27
        bl      gpu_alloc
        cbz     x0, 8f
        str     x0, [x19, #HV_OUT_CPU]
        str     x1, [x19, #HV_OUT_GPU]
        ldr     x0, [x19, #HV_IN_BYTES]
        mov     x1, x27
        bl      gpu_alloc
        cbz     x0, 8f
        str     x0, [x19, #HV_IN_CPU]
        str     x1, [x19, #HV_IN_GPU]
        ldr     x0, [x19, #HV_OUT_CPU]  // out: poison; in: in[i] = i
        ldr     x1, [x19, #HV_OUT_BYTES]
        ldr     w9, =POISON
2:      subs    x1, x1, #4
        str     w9, [x0, x1]
        b.hi    2b
        ldr     x0, [x19, #HV_IN_CPU]
        ldr     x1, [x19, #HV_IN_BYTES]
        lsr     x1, x1, #2
3:      subs    x1, x1, #1
        str     w1, [x0, x1, lsl #2]
        b.hi    3b
        ldr     x9, [x20, #HP_CACHED]
        cbz     x9, 4f
        ldr     x0, [x19, #HV_OUT_CPU]
        ldr     x1, [x19, #HV_OUT_BYTES]
        bl      gpu_cache_clean
        ldr     x0, [x19, #HV_IN_CPU]
        ldr     x1, [x19, #HV_IN_BYTES]
        bl      gpu_cache_clean
4:      dsb     sy
        mov     x0, #1                  // where things are
        ADR_L   x1, s_h_where
        bl      write_cstr
        mov     x0, #1
        ldr     x1, [x19, #HV_EXEC_GPU]
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_h_desc
        bl      write_cstr
        mov     x0, #1
        ldr     x1, [x19, #HV_DESC_GPU]
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_h_out
        bl      write_cstr
        mov     x0, #1
        ldr     x1, [x19, #HV_OUT_GPU]
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        bl      hello_build
        bl      gpu_cs_tail
        mov     x24, x0
        bl      sys_clock_ns
        mov     x25, x0
        bl      gpu_submit
        tbnz    x0, #63, 8f
        mov     x0, x24
        ldr     x1, =WAIT_NS
        bl      gpu_wait
        mov     x26, x0
        bl      sys_clock_ns
        sub     x25, x0, x25
        mov     x0, #1
        ADR_L   x1, s_h_time
        bl      write_cstr
        mov     x0, #1
        mov     x9, #1000
        udiv    x1, x25, x9
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_c_us
        bl      write_cstr
        tbnz    x26, #63, 8f
        ldr     x9, [x20, #HP_CACHED]
        cbz     x9, 5f
        ldr     x0, [x19, #HV_OUT_CPU]
        ldr     x1, [x19, #HV_OUT_BYTES]
        bl      gpu_cache_inval
5:      bl      hello_report
        mov     x23, x0
        ldr     x0, [x20, #HP_SAVE]     // save=PATH: the data, raw
        cbz     x0, 6f
        bl      sys_open_wr
        tbnz    x0, #63, 61f
        mov     x24, x0
        ldr     x1, [x19, #HV_OUT_CPU]
        ldr     x2, [x19, #HV_OUT_DATA]
        bl      sys_write_all
        mov     x0, x24
        bl      sys_close
        mov     x0, #1
        ADR_L   x1, s_h_saved
        bl      write_cstr
        mov     x0, #1
        ldr     x1, [x20, #HP_SAVE]
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        b       6f
61:     mov     x1, x0
        ADR_L   x0, s_h_save_fail
        bl      gpu_err
        mov     x23, #0
6:      mov     x0, x23
        b       finish
8:      mov     x0, #0
        b       finish

// uint64 hello_fits(void) -> 1 if the GPU memory of the run (sync object,
// ring, code, descriptors, output and input buffers, each in whole pages)
// stays within GPU_ALLOC_LIMIT, else 0 with a message
hello_fits:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x9, hv
        ldr     x10, [x9, #HV_CODE_BYTES]
        add     x10, x10, #(16 + 127)   // code: ALIGN(size + 16, 128)
        and     x10, x10, #~127
        ldr     x11, [x9, #HV_OUT_BYTES]
        ldr     x12, [x9, #HV_IN_BYTES]
        ldr     x19, =HELLO_FIXED_BYTES
        add     x10, x10, #4095
        and     x10, x10, #~4095
        add     x19, x19, x10
        add     x11, x11, #4095
        and     x11, x11, #~4095
        add     x19, x19, x11
        add     x12, x12, #4095
        and     x12, x12, #~4095
        add     x19, x19, x12
        mov     x9, #GPU_ALLOC_LIMIT
        cmp     x19, x9
        b.ls    1f
        mov     x0, #2
        ADR_L   x1, s_h_big
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, s_h_big2
        bl      write_cstr
        mov     x0, #0
        b       2f
1:      ADR_L   x0, s_h_gpu_bytes
        mov     x1, x19
        mov     x2, #1
        bl      gpu_kv
        mov     x0, #1
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 read_shader(const char *path x0) -> 1 if read into shader_buf
// (HV_CODE_BYTES set), else 0 (printed)
read_shader:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        bl      sys_open_ro
        mov     x20, x0
        tbnz    x0, #63, 7f
        bl      sys_fstat_size
        mov     x21, x0
        tbnz    x0, #63, 6f
        cbz     x21, 5f
        tst     x21, #7
        b.ne    5f
        mov     x9, #SHADER_MAX
        cmp     x21, x9
        b.hi    5f
        mov     x0, x20
        ADR_L   x1, shader_buf
        mov     x2, x21
        bl      sys_read_all
        mov     x22, x0
        mov     x0, x20
        bl      sys_close
        cmp     x22, x21
        b.ne    4f
        ADR_L   x9, hv
        str     x21, [x9, #HV_CODE_BYTES]
        mov     x0, #1
        b       9f
4:      ADR_L   x0, s_r_short
        b       8f
5:      mov     x0, x20
        bl      sys_close
        ADR_L   x0, s_r_size
        b       8f
6:      mov     x0, x20
        bl      sys_close
7:      ADR_L   x0, s_r_open
8:      mov     x20, x0
        mov     x0, #2
        ADR_L   x1, s_r_head
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_cstr
        mov     x0, #2
        mov     x1, x20
        bl      write_cstr
        mov     x0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void hello_print_params(void)
hello_print_params:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, hp
        ADR_L   x20, hv
        ADR_L   x0, s_h_code
        ldr     x1, [x20, #HV_CODE_BYTES]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_h_n
        ldr     x1, [x19, #HP_N]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_h_wg
        ldr     x1, [x19, #HP_WG]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_h_jobs
        ldr     x1, [x20, #HV_JOBS]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_h_regs
        ldr     x1, [x19, #HP_REGS]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_h_preload
        ldr     x1, [x19, #HP_PRELOAD]
        mov     x2, #0
        bl      gpu_kv
        ADR_L   x0, s_h_merge
        ldr     x1, [x19, #HP_MERGE]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_h_srt
        ldr     x1, [x19, #HP_SRT]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_h_cached
        ldr     x1, [x19, #HP_CACHED]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_h_in
        ldr     x1, [x20, #HV_IN_BYTES]
        mov     x2, #1
        bl      gpu_kv
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 hello_report(void) -> 1 if the check passes: the first show words,
// then how many of the n words are i, are untouched, are other, and whether
// the guard words after the threads are untouched
hello_report:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, hv
        ADR_L   x20, hp
        ldr     x21, [x19, #HV_OUT_CPU]
        ldr     x22, [x20, #HP_SHOW]
        mov     x23, #0
1:      cmp     x23, x22                // out[i..i+3]: words
        b.hs    3f
        tst     x23, #3
        b.ne    2f
        cbz     x23, 11f
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
11:     mov     x0, #1
        ADR_L   x1, s_h_out_row
        bl      write_cstr
        mov     x0, #1
        mov     x1, x23
        mov     x2, #4
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_colon
        bl      write_cstr
2:      mov     x0, #1
        ADR_L   x1, s_space
        bl      write_cstr
        mov     x0, #1
        ldr     w1, [x21, x23, lsl #2]
        mov     x2, #8
        bl      gpu_write_hex
        add     x23, x23, #1
        b       1b
3:      cbz     x22, 31f
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
31:     ldr     x9, [x20, #HP_STRIDE]   // counts over the n words (stride 4)
        mov     x22, #0
        cmp     x9, #4
        b.ne    32f
        ldr     x22, [x20, #HP_N]
32:
        ldr     w26, =POISON
        mov     x23, #0                 // i
        mov     x24, #0                 // == i
        mov     x25, #0                 // untouched
4:      cmp     x23, x22
        b.hs    5f
        ldr     w9, [x21, x23, lsl #2]
        cmp     w9, w23
        cinc    x24, x24, eq
        cmp     w9, w26
        cinc    x25, x25, eq
        add     x23, x23, #1
        b       4b
5:      ldr     x9, [x19, #HV_OUT_DATA] // guard words after the data
        lsr     x9, x9, #2
        add     x10, x9, #GUARD_WORDS
        mov     x11, #1
6:      cmp     x9, x10
        b.hs    7f
        ldr     w12, [x21, x9, lsl #2]
        cmp     w12, w26
        csel    x11, x11, xzr, eq
        add     x9, x9, #1
        b       6b
7:      mov     x26, x11
        ldr     x9, [x20, #HP_STRIDE]
        cmp     x9, #4
        b.ne    71f
        ADR_L   x0, s_h_match
        mov     x1, x24
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_h_untouched
        mov     x1, x25
        mov     x2, #1
        bl      gpu_kv
        sub     x1, x22, x24
        sub     x1, x1, x25
        ADR_L   x0, s_h_other
        mov     x2, #1
        bl      gpu_kv
71:     mov     x0, #1
        ADR_L   x1, s_h_guard_ok
        ADR_L   x2, s_h_guard_bad
        cmp     x26, #0
        csel    x1, x1, x2, ne
        bl      write_cstr
        ldr     x9, [x20, #HP_CHECK]
        mov     x0, x26                 // check=none: the guard intact
        cbz     x9, 8f
        cmp     x24, x22
        cset    x0, eq
        and     x0, x0, x26
8:      ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// --- dump: the encodings, no device ------------------------------------------------

cmd_dump:
        ADR_L   x19, gpu_st
        ldr     x9, =FAKE_EVT
        str     x9, [x19, #GS_EVT_GPU]
        mov     x9, #0xff
        str     x9, [x19, #GS_SB_MASK]
        str     xzr, [x19, #GS_SEQ]
        mov     x0, #1
        ADR_L   x1, s_d_cs
        bl      write_cstr
        mov     x0, #0
        bl      cs_build
        bl      gpu_cs_tail
        bl      gpu_cs_dump
        bl      hello_defaults
        mov     x0, #0
        mov     x1, #0
        bl      hello_args
        ADR_L   x20, hv
        ADR_L   x9, dump_desc
        str     x9, [x20, #HV_DESC_CPU]
        ldr     x9, =FAKE_DESC
        str     x9, [x20, #HV_DESC_GPU]
        ldr     x9, =FAKE_EXEC
        str     x9, [x20, #HV_EXEC_GPU]
        ldr     x9, =FAKE_OUT
        str     x9, [x20, #HV_OUT_GPU]
        ldr     x9, =FAKE_IN
        str     x9, [x20, #HV_IN_GPU]
        mov     x0, #1
        ADR_L   x1, s_d_hello
        bl      write_cstr
        bl      hello_build
        bl      gpu_cs_tail
        bl      gpu_cs_dump
        mov     x0, #1
        ADR_L   x1, s_d_desc
        bl      write_cstr
        ADR_L   x21, dump_desc
        mov     x22, #0
1:      mov     x0, #1
        mov     x1, x22
        mov     x2, #4
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_space
        bl      write_cstr
        mov     x0, #1
        ldr     x1, [x21, x22]
        mov     x2, #16
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        add     x22, x22, #8
        cmp     x22, #D_SIZE
        b.lo    1b
        mov     x0, #0
        bl      sys_exit_group

// --- helpers ------------------------------------------------------------------------

// const char *kv_value(const char *arg x0, const char *key x1) -> the text
// after "key=" in arg, or 0. Leaf.
kv_value:
1:      ldrb    w9, [x1], #1
        cbz     w9, 2f
        ldrb    w10, [x0], #1
        cmp     w9, w10
        b.eq    1b
        mov     x0, #0
        ret
2:      ldrb    w10, [x0], #1
        cmp     w10, #'='
        b.ne    3f
        ret
3:      mov     x0, #0
        ret

// uint64 parse_num(const char *s x0) -> x0 value, x1 1 if s is a whole
// decimal or 0x-hex number. Leaf.
parse_num:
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
1:      ldrb    w9, [x0], #1            // hex digits
        cbz     w9, 6f
        sub     w10, w9, #'0'
        cmp     w10, #9
        b.ls    2f
        orr     w10, w9, #0x20
        sub     w10, w10, #'a'
        cmp     w10, #5
        b.hi    7f
        add     w10, w10, #10
2:      lsl     x2, x2, #4
        add     x2, x2, x10
        mov     x1, #1
        b       1b
3:      mov     x11, #10
4:      ldrb    w9, [x0], #1            // decimal digits
        cbz     w9, 6f
        sub     w10, w9, #'0'
        cmp     w10, #9
        b.hi    7f
        madd    x2, x2, x11, x10
        mov     x1, #1
        b       4b
6:      mov     x0, x2
        ret
7:      mov     x0, #0
        mov     x1, #0
        ret

        .ltorg

// --- data ------------------------------------------------------------------------------


        .section .rodata
        .balign 8
// numeric keys of hello: name, offset in hp, min, max
hello_keys:
        .quad s_key_n, HP_N, 1, HELLO_N_MAX, 0
        .quad s_key_wg, HP_WG, 1, 1024, 0
        .quad s_key_regs, HP_REGS, 32, 64, 0
        .quad s_key_preload, HP_PRELOAD, 0, 0xffff, 0
        .quad s_key_merge, HP_MERGE, 0, 1, 0
        .quad s_key_srt, HP_SRT, 0, 1, 0
        .quad s_key_cached, HP_CACHED, 0, 1, 0
        .quad s_key_show, HP_SHOW, 0, 4096, 0
        .quad s_key_stride, HP_STRIDE, 4, 256, 0
        .quad s_key_u1, HP_U1, 0, -1, 2
        .quad s_key_u2, HP_U2, 0, -1, 4
        .quad s_key_u3, HP_U3, 0, -1, 8
        .quad s_key_in, HP_IN, 4, GPU_ALLOC_LIMIT, 0
        .quad 0, 0, 0, 0, 0

s_opt_dev:      .asciz "--dev"
s_cmd_probe:    .asciz "probe"
s_cmd_cs:       .asciz "cs"
s_cmd_hello:    .asciz "hello"
s_cmd_dump:     .asciz "dump"
s_usage:        .ascii "usage: gputest [--dev PATH] probe\n"
                .ascii "       gputest [--dev PATH] cs [COUNT]\n"
                .ascii "       gputest [--dev PATH] hello SHADER.bin [n=N] [wg=W] [regs=32|64]\n"
                .ascii "               [preload=MASK] [merge=0|1] [srt=0|1] [cached=0|1]\n"
                .ascii "               [check=gid|none] [show=K] [stride=S] [u1=V] [u2=V]\n"
                .ascii "               [u3=V] [in=BYTES] [save=PATH]\n"
                .asciz "       gputest dump\n"
s_ok:           .asciz ": OK\n"
s_failed:       .asciz ": FAILED\n"
s_nl:           .asciz "\n"
s_space:        .asciz " "
s_colon:        .asciz ":"
s_k_data:       .asciz "uncached"
s_k_cached:     .asciz "cached"
s_k_exec:       .asciz "executable"
s_p_alloc:      .asciz "alloc "
s_p_cpu:        .asciz ": cpu "
s_p_gpu:        .asciz ", gpu "
s_p_flags:      .asciz ", flags "
s_p_rw_ok:      .asciz "  write/read back: ok\n"
s_p_rw_bad:     .asciz "  write/read back: MISMATCH\n"
s_p_exec_ok:    .asciz "  in the EXEC_VA zone (2^47 and up): ok\n"
s_p_exec_bad:   .asciz "  NOT in the EXEC_VA zone\n"
s_c_job:        .asciz "cs job "
s_c_sync:       .asciz ": sync "
s_c_want:       .asciz " (want "
s_c_store:      .asciz "), store "
s_c_want_hex:   .asciz " (want "
s_c_time:       .asciz "), "
s_c_us:         .asciz " us\n"
s_c_sum:        .asciz "cs: jobs "
s_c_min:        .asciz ", latency min "
s_c_mean:       .asciz " / mean "
s_c_max:        .asciz " / max "
s_key_n:        .asciz "n"
s_key_wg:       .asciz "wg"
s_key_regs:     .asciz "regs"
s_key_preload:  .asciz "preload"
s_key_merge:    .asciz "merge"
s_key_srt:      .asciz "srt"
s_key_cached:   .asciz "cached"
s_key_show:     .asciz "show"
s_key_check:    .asciz "check"
s_key_save:     .asciz "save"
s_key_stride:   .asciz "stride"
s_key_u1:       .asciz "u1"
s_key_u2:       .asciz "u2"
s_key_u3:       .asciz "u3"
s_key_in:       .asciz "in"
s_h_in:         .asciz "hello: input bytes "
s_h_gpu_bytes:  .asciz "hello: GPU memory in all "
s_h_big:        .asciz "gputest: hello needs "
s_h_big2:       .asciz " bytes of GPU memory in all, over the limit of 67108864 (64 MiB)\n"
s_h_saved:      .asciz "hello: output data saved to "
s_h_save_fail:  .asciz "hello: save=PATH (open)"
s_gid:          .asciz "gid"
s_none:         .asciz "none"
s_r_head:       .asciz "gputest: shader "
s_r_open:       .asciz ": cannot open or stat it\n"
s_r_size:       .asciz ": size must be 8 to 65536 bytes, a multiple of 8\n"
s_r_short:      .asciz ": short read\n"
s_h_code:       .asciz "hello: shader bytes "
s_h_n:          .asciz "hello: n "
s_h_wg:         .asciz "hello: wg "
s_h_jobs:       .asciz "hello: jobs "
s_h_regs:       .asciz "hello: regs "
s_h_preload:    .asciz "hello: preload "
s_h_merge:      .asciz "hello: merge "
s_h_srt:        .asciz "hello: srt "
s_h_cached:     .asciz "hello: cached "
s_h_where:      .asciz "hello: code at "
s_h_desc:       .asciz ", descriptors at "
s_h_out:        .asciz ", output at "
s_h_time:       .asciz "hello: submit to wake-up: "
s_h_out_row:    .asciz "out "
s_h_match:      .asciz "hello: words equal to their index: "
s_h_untouched:  .asciz "hello: words untouched (0xdeadbeef): "
s_h_other:      .asciz "hello: other words: "
s_h_guard_ok:   .asciz "hello: guard words after the threads: untouched\n"
s_h_guard_bad:  .asciz "hello: guard words after the threads: WRITTEN\n"
s_d_cs:         .asciz "cs job 0:\n"
s_d_hello:      .asciz "hello (defaults):\n"
s_d_desc:       .asciz "hello descriptors:\n"

        .bss
        .balign 64
hp:             .skip HP_SIZE
        .balign 64
hv:             .skip HV_SIZE
        .balign 64
dump_desc:      .skip D_SIZE
        .balign 64
shader_buf:     .skip SHADER_MAX
