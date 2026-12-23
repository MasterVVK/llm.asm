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
//   gputest [--dev PATH] import MB [REPS] [rdonly=0|1] [thp=0|1]
//       the cost of making existing memory visible to the GPU. A source of MB
//       MiB (at most 1024) of anonymous memory, 4 KiB pages unless thp=1
//       (MADV_NOHUGEPAGE / MADV_HUGEPAGE), word i = i, made read-only with
//       rdonly=1 (as weights mapped from a file would be). First the copy
//       alternative: the source in 4 MiB pieces into a 64 MiB CPU-cached kbase
//       buffer used as a ring, one thread, each piece then cleaned out of the
//       CPU caches; GB/s of the copy, the clean and both. Then REPS (default 3,
//       at most 20) times, each phase timed: MEM_IMPORT (USER_BUFFER,
//       read-only for the GPU), mmap of its cookie, STICKY_RESOURCE_MAP (pins
//       and maps on the GPU), a check job (LOAD_MULTIPLE of 16 bytes at 16
//       points of the import, from its start to its end, copied by
//       STORE_MULTIPLE next to the sync object and compared with the source),
//       STICKY_RESOURCE_UNMAP (the pages stay pinned), the map, the check and
//       the unmap again (no pinning now: what keeping weights pinned costs),
//       munmap of the alias (unpins). Prints ms and ms per GiB per rep and
//       their means. At most MB MiB pinned at a time, and 64 MiB of kbase
//       memory besides.
//   gputest [--dev PATH] kq SHADER.bin wgs=N out=BYTES [key=value ...]
//       a kernel test: the shader over wgs workgroups (see "kq" below), its
//       buffers loaded from files, its output compared with a file word for
//       word.
//   gputest [--dev PATH] dq DQ.bin TILE.bin [key=value ...]
//       the expert kernel on the CPU's packed weights over imported memory,
//       beside the tile kernel and checked against it and the CPU's: gpudq.s.
//   gputest dump
//       no device: prints the command streams of "cs", "hello" and the
//       import check and the descriptors of "hello", built with fixed fake
//       addresses, so that their encodings can be checked offline.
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
// - task=K      workgroups per task of RUN_COMPUTE (its task increment, along
//               x; default 1, at most 16383). 0 takes Mesa's rule (panvk):
//               the threads a core holds at this register allocation,
//               min(max threads, registers per core / regs), shared by the
//               core's task slots, in whole workgroups; at least 1, at most
//               ceil(jobs / cores)
// - repeat=R    dispatches of the same job, one after the other (default 1,
//               at most 10000), with the same descriptors and buffers; the
//               output is poisoned once, before the first, and checked after
//               the last
// Uniforms (FAU, 4 entries of 64 bits): u0 = GPU address of the output
// buffer; u1 = GPU address of the input buffer; u2.w0 = n; u3 = 0 — u1..u3
// unless given. Thread storage: no TLS, no workgroup memory.
// kq: a kernel and its buffers as files
// (the syntax of aarch64/shaders/KERNELS.md section 11)
// - SHADER.bin as for hello; workgroups of wg threads along x (default 64),
//   wgs of them (one dispatch, x only); regs (default 64), preload (default
//   0x0280), merge, task (default 0: Mesa's rule), repeat, cached (the output
//   CPU-cached, with explicit cache maintenance; default 0) and show (output
//   words printed, default 0) as for hello. SRT 0, no TLS, no workgroup
//   memory.
// - inD=FILE (D = 0..7; section 11 uses in0..in3): a buffer holding the
//   file at a page-aligned address, read-only for the GPU, written once and
//   cleaned out of the CPU's caches.
// - out=BYTES: the output buffer, a multiple of 4, filled with 0xDEADBEEF
//   and followed by 64 guard words of 0xDEADBEEF that must stay untouched.
// - fau=E,E,..: the FAU entries (at most 16, 64 bits each), in order. E is
//   out or inD (that buffer's GPU address), either one +OFFSET, or a number
//   (decimal, or 0x hex up to 64 bits). Without fau= the FAU is empty.
// - expect=FILE: out bytes compared with the output 32-bit word for word:
//   "kq: output matches FILE (N words)", or "kq: D of N words differ" and
//   up to 8 lines "word I: got 0x.. expected 0x..", and the run fails. The
//   guard words are checked either way. save=PATH writes the output.
// - All the GPU memory (4 KiB sync page, 64 KiB ring, the code, a page of
//   descriptors, the buffers) stays within 64 MiB: checked before the device
//   is opened.
// Timing, per dispatch: "submit to wake-up: N us" (the CPU's view), then the
// GPU's: STORE_STATE of the system timestamp and of the GPU's cycle counter
// right before RUN_COMPUTE and right after the WAIT for it, into the sync
// object's page, printed as microseconds (timestamp ticks at CNTFRQ_EL0's
// rate, which kbase also takes for the GPU's timestamp), ticks, cycles and
// cycles per microsecond (MHz). With repeat above 1 the lines start with
// "run N:". The GPU's devfreq cur_freq (RK3588: fb000000.gpu) is read,
// read-only, before the first dispatch and after the last.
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
        .equ HELLO_REPEAT_MAX,  10000
        .equ TASK_INCR_MAX,     16383           // 14 bits of RUN_COMPUTE
        .equ TS_AREA,           64              // the sync page: timestamp, cycles
                                                // before the dispatch, the same after
        .equ CS_STATE_TIMESTAMP, 0              // STORE_STATE: the system timestamp
        .equ CS_STATE_CYCLES,   1               // and the GPU's cycle counter
        .equ CSR_TS_ADDR,       44              // r44:r45 = the sync page + TS_AREA
        // "import"
        .equ IMPORT_MB_MAX,     1024
        .equ IMPORT_REPS_MAX,   20
        .equ IMP_PHASES,        9               // timed phases of a rep
        .equ COPY_RING_BYTES,   (64 << 20)      // the CPU-cached kbase buffer
        .equ COPY_CHUNK,        (4 << 20)
        .equ CHECK_POINTS,      16              // 16 bytes read at each
        .equ CHECK_RESULT,      256             // their copy: sync page + 256
        .equ SYS_mprotect,      226
        .equ MADV_NOHUGEPAGE,   15
        .equ FAKE_ALIAS,        0x7f2000000000
        .equ IC_DST,            40              // r40:r41 where the check copies to
        .equ IC_SRC,            42              // r42:r43 the point it reads
        .equ IC_DATA,           44              // r44..r47 its 16 bytes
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
        .equ HP_TASK,           128             // task=K, 0 = Mesa's rule
        .equ HP_REPEAT,         136             // repeat=R
        .equ HP_KWGS,           144             // kq: workgroups
        .equ HP_KOUT,           152             // the output's bytes
        .equ HP_KEXP,           160             // expect=FILE or 0
        .equ HP_KFAU,           168             // the text of fau= or 0
        .equ HP_KIN,            176             // in0..in7: paths or 0
        .equ KQ_INS,            8
        .equ HP_SIZE,           (HP_KIN + 8 * KQ_INS)
        .equ KQ_FAU_MAX,        16
        .equ KQ_OUT,            KQ_INS          // kq_buf: in0..in7, then out
        .equ KB_CPU,            0               // kq_buf: CPU, GPU address,
        .equ KB_GPU,            8               // bytes, the file's descriptor
        .equ KB_BYTES,          16
        .equ KB_FD,             24
        .equ KB_SZ,             32
        .equ D_KFAU,            0x400           // kq: the FAU table
        .equ GMEM_IN_CACHED,    0x01007         // kq's inputs: CPU-cached, GPU reads
        .equ KQ_DIFF_SHOWN,     8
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
        ADR_L   x9, g_cmd               // its name heads the lines of runs
        str     x21, [x9]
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
        mov     x0, x21
        ADR_L   x1, s_cmd_import
        bl      str_eq
        cbnz    x0, cmd_import
        mov     x0, x21
        ADR_L   x1, s_cmd_kq
        bl      str_eq
        cbnz    x0, cmd_kq
        mov     x0, x21
        ADR_L   x1, s_cmd_dq
        bl      str_eq
        cbnz    x0, cmd_dq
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
        mov     x0, x24
        bl      gpu_sync_off
        ADR_L   x9, gpu_st
        ldr     x27, [x9, #GS_EVT_CPU]
        add     x21, x27, x0            // its sync object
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
        ldr     w9, [x21]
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
        ldr     w1, [x21]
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
        ldr     w9, [x21]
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
        mov     x0, #0                  // SRT_0: table | 4 entries, or 0
        ldr     x9, [x20, #HP_SRT]
        cbz     x9, 1f
        add     x0, x22, #(D_SRT + 4)
1:      mov     x1, #FAU_COUNT          // FAU_0: pointer | count << 56
        lsl     x1, x1, #56
        add     x1, x1, x22
        add     x2, x22, #D_SPD
        add     x3, x22, #D_TSD
        ldr     x4, [x20, #HP_WG]       // WG_SIZE: x - 1, y - 1 = 0, z - 1 = 0
        sub     x4, x4, #1
        ldr     x9, [x20, #HP_MERGE]
        orr     x4, x4, x9, lsl #31
        ldr     x5, [x19, #HV_JOBS]
        ldr     x6, [x20, #HP_TASK]
        bl      disp_emit
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void disp_emit(uint64 srt x0, uint64 fau x1, uint64 spd x2, uint64 tsd x3,
// uint64 wg_size x4, uint64 jobs x5, uint64 task x6): the staged command
// stream of one dispatch along x (without its completion): REQ_RESOURCE, the
// GPU caches cleaned and invalidated, SRT_0, FAU_0 (pointer | count << 56),
// SPD, TSD, GAO 0, WG_SIZE, the job offset 0 and size (jobs, 1, 1), the
// timestamp and cycle counter, RUN_COMPUTE (task increment, 0 taken as 1),
// the WAIT for it, the timestamp and cycle counter again, the caches cleaned
disp_emit:
        stp     x29, x30, [sp, #-80]!
        stp     x0, x1, [sp, #16]
        stp     x2, x3, [sp, #32]
        stp     x4, x5, [sp, #48]
        str     x6, [sp, #64]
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
        mov     x0, #CSR_SRT
        ldr     x1, [sp, #16]
        bl      gpu_cs_move64
        mov     x0, #CSR_FAU
        ldr     x1, [sp, #24]
        bl      gpu_cs_move64
        mov     x0, #CSR_SPD
        ldr     x1, [sp, #32]
        bl      gpu_cs_move64
        mov     x0, #CSR_TSD
        ldr     x1, [sp, #40]
        bl      gpu_cs_move64
        mov     x0, #CSR_GAO
        mov     x1, #0
        bl      gpu_cs_move32
        mov     x0, #CSR_WG_SIZE
        ldr     x1, [sp, #48]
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
        ldr     x1, [sp, #56]
        bl      gpu_cs_move32
        mov     x0, #(CSR_JOB_SIZE + 1)
        mov     x1, #1
        bl      gpu_cs_move32
        mov     x0, #(CSR_JOB_SIZE + 2)
        mov     x1, #1
        bl      gpu_cs_move32
        mov     x0, #CSR_TS_ADDR        // the GPU's timestamp and cycle counter
        ADR_L   x9, gpu_st              // before the dispatch and after it is
        ldr     x1, [x9, #GS_EVT_GPU]   // done (synchronous STORE_STATEs: no
        add     x1, x1, #TS_AREA        // wait mask, no signal)
        bl      gpu_cs_move48
        mov     x0, #0
        bl      hello_ts_pair
        ldr     x1, [sp, #64]           // RUN_COMPUTE: task increment, axis x
        cmp     x1, #0
        csinc   x1, x1, xzr, ne
        movz    x0, #(CS_RUN_COMPUTE << 8), lsl #48
        orr     x0, x0, x1
        bl      gpu_cs_emit
        bl      gpu_cs_wait_all
        mov     x0, #16
        bl      hello_ts_pair
        mov     x0, #CSR_FLUSH_ID
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        ldp     x29, x30, [sp], #80
        ret

// void hello_ts_pair(uint64 offset x0): STORE_STATE of the timestamp to
// [r44:r45 + offset], of the cycle counter to [r44:r45 + offset + 8]
hello_ts_pair:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        ldr     x0, =((CS_STORE_STATE << 56) | (CSR_TS_ADDR << 40) | (CS_STATE_TIMESTAMP << 32))
        orr     x0, x0, x19
        bl      gpu_cs_emit
        ldr     x0, =((CS_STORE_STATE << 56) | (CSR_TS_ADDR << 40) | (CS_STATE_CYCLES << 32))
        add     x0, x0, x19
        add     x0, x0, #8
        bl      gpu_cs_emit
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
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
        mov     x10, #1
        str     x10, [x9, #HP_TASK]
        str     x10, [x9, #HP_REPEAT]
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
        bl      load_code
        cbz     x0, 8f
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
        bl      put_pre                 // where things are
        mov     x0, #1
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
        ldr     x9, [x20, #HP_TASK]     // task=0: Mesa's rule
        cbnz    x9, 41f
        bl      hello_task_rule
41:     ADR_L   x0, hello_build
        bl      run_series
        cbz     x0, 8f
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

// uint64 run_series(void (*build)(void) x0) -> 1 if every run completed:
// the timestamps' rate, the GPU's clock, hp's repeat runs of the job that
// build stages (hello_run), the GPU's clock again
run_series:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, g_build
        str     x0, [x9]
        bl      put_pre                 // what the timestamps count in
        mov     x0, #1
        ADR_L   x1, s_h_cntfrq
        bl      write_cstr
        mov     x0, #1
        mrs     x1, cntfrq_el0
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_h_hz
        bl      write_cstr
        ADR_L   x0, s_h_before
        bl      hello_freq
        mov     x19, #0                 // the runs: the same job each time
1:      add     x19, x19, #1
        mov     x0, x19
        bl      hello_run
        cbz     x0, 9f
        ADR_L   x9, hp
        ldr     x9, [x9, #HP_REPEAT]
        cmp     x19, x9
        b.lo    1b
        ADR_L   x0, s_h_after
        bl      hello_freq
        mov     x0, #1
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void put_pre(void): "<command>: " on stdout
put_pre:
        stp     x29, x30, [sp, #-16]!
        mov     x0, #1
        ADR_L   x1, g_cmd
        ldr     x1, [x1]
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_colon_sp
        bl      write_cstr
        ldp     x29, x30, [sp], #16
        ret

// uint64 hello_run(uint64 run x0) -> 1 if the job completed: builds the job
// (g_build), submits it, waits, and prints the time from submission to the
// wake-up and what the GPU's timestamp and cycle counter say about it
hello_run:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     d8, [sp, #64]
        mov     x19, x0
        ADR_L   x9, gpu_st              // the four words: all ones until written
        ldr     x20, [x9, #GS_EVT_CPU]
        add     x20, x20, #TS_AREA
        mov     x10, #-1
        stp     x10, x10, [x20]
        stp     x10, x10, [x20, #16]
        dsb     sy
        ldr     x10, [x9, #GS_EVT_CACHED]
        cbz     x10, 1f
        mov     x0, x20
        mov     x1, #32
        bl      gpu_cache_clean
1:      ADR_L   x9, g_build         // the command's job
        ldr     x9, [x9]
        blr     x9
        bl      gpu_cs_tail
        mov     x21, x0                 // seq
        bl      sys_clock_ns
        mov     x22, x0
        bl      gpu_submit
        tbnz    x0, #63, 8f
        mov     x0, x21
        ldr     x1, =WAIT_NS
        bl      gpu_wait
        mov     x23, x0
        bl      sys_clock_ns
        sub     x22, x0, x22
        mov     x0, x19
        bl      hello_run_prefix
        mov     x0, #1
        ADR_L   x1, s_h_time
        bl      write_cstr
        mov     x0, #1
        mov     x9, #1000
        udiv    x1, x22, x9
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_c_us
        bl      write_cstr
        tbnz    x23, #63, 8f
        ADR_L   x9, gpu_st
        ldr     x10, [x9, #GS_EVT_CACHED]
        cbz     x10, 2f
        mov     x0, x20
        mov     x1, #32
        bl      gpu_cache_inval
2:      mov     x0, x19
        bl      hello_run_prefix
        mov     x0, #1
        ADR_L   x1, s_h_gpu
        bl      write_cstr
        ldp     x21, x22, [x20]         // timestamp, cycles before
        ldp     x23, x24, [x20, #16]    // and after
        cmn     x21, #1                 // any still all ones: not written
        ccmn    x22, #1, #4, ne
        ccmn    x23, #1, #4, ne
        ccmn    x24, #1, #4, ne
        b.ne    3f
        mov     x0, #1
        ADR_L   x1, s_h_ts_none
        bl      write_cstr
        b       7f
3:      sub     x21, x23, x21           // ticks
        sub     x22, x24, x22           // cycles
        mrs     x23, cntfrq_el0
        ucvtf   d0, x21                 // us = ticks * 1e6 / CNTFRQ_EL0
        ADR_L   x9, d_1e6
        ldr     d1, [x9]
        fmul    d0, d0, d1
        ucvtf   d1, x23
        fdiv    d0, d0, d1
        fmov    d8, d0
        mov     x0, #1
        bl      write_f64_2dp
        mov     x0, #1
        ADR_L   x1, s_h_us_ticks
        bl      write_cstr
        mov     x0, #1
        mov     x1, x21
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_h_ticks_cyc
        bl      write_cstr
        mov     x0, #1
        mov     x1, x22
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_h_cycles
        bl      write_cstr
        cbz     x22, 4f                 // MHz = cycles / us
        cbz     x21, 5f
        ucvtf   d0, x22
        fdiv    d0, d0, d8
        mov     x0, #1
        bl      write_f64_2dp
        mov     x0, #1
        ADR_L   x1, s_h_mhz
        bl      write_cstr
        b       7f
4:      mov     x0, #1
        ADR_L   x1, s_h_cc_off
        bl      write_cstr
        b       7f
5:      mov     x0, #1
        ADR_L   x1, s_h_mhz_na
        bl      write_cstr
7:      mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      ldr     d8, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void hello_run_prefix(uint64 run x0): "<command>: ", then "run N: " when
// repeat is above 1
hello_run_prefix:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        bl      put_pre
        ADR_L   x9, hp
        ldr     x9, [x9, #HP_REPEAT]
        cmp     x9, #1
        b.ls    1f
        mov     x0, #1
        ADR_L   x1, s_h_run
        bl      write_cstr
        mov     x0, #1
        mov     x1, x19
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_colon_sp
        bl      write_cstr
1:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void hello_task_rule(void): hp task = Mesa's choice of workgroups per task
// (panvk's calculate_task_axis_and_increment, axis x): the threads a core
// holds at this register allocation, min(max threads, registers per core /
// regs), shared by its task slots, in whole workgroups, at least 1 and at
// most the workgroups each core gets, ceil(jobs / cores)
hello_task_rule:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x0, #GP_MAX_THREADS
        bl      gpu_prop
        mov     x19, x0
        mov     x0, #GP_MAX_REGISTERS
        bl      gpu_prop
        mov     x20, x0
        mov     x0, #GP_MAX_TASK_QUEUE
        bl      gpu_prop
        mov     x21, x0
        mov     x0, #GP_SHADER_PRESENT
        bl      gpu_prop
        fmov    d0, x0                  // cores
        cnt     v0.8b, v0.8b
        addv    b0, v0.8b
        fmov    w22, s0
        ADR_L   x9, hp
        ldr     x10, [x9, #HP_REGS]
        udiv    x11, x20, x10           // threads by registers
        cmp     x19, #0                 // the smaller of the two that are known
        csel    x12, x11, x19, eq
        cmp     x11, #0
        csel    x11, x12, x11, eq
        cmp     x11, x12
        csel    x11, x11, x12, lo
        cmp     x21, #1                 // task slots, at least 1
        csinc   x13, x21, xzr, hs
        add     x11, x11, x13           // threads per task, rounded up
        sub     x11, x11, #1
        udiv    x11, x11, x13
        ldr     x10, [x9, #HP_WG]
        udiv    x23, x11, x10           // workgroups per task
        cmp     x22, #1
        csinc   x13, x22, xzr, hs
        ADR_L   x10, hv
        ldr     x10, [x10, #HV_JOBS]
        add     x10, x10, x13           // at most the workgroups of a core
        sub     x10, x10, #1
        udiv    x10, x10, x13
        cmp     x23, x10
        csel    x23, x23, x10, ls
        mov     x10, #TASK_INCR_MAX
        cmp     x23, x10
        csel    x23, x23, x10, ls
        cmp     x23, #1
        csinc   x23, x23, xzr, hs
        str     x23, [x9, #HP_TASK]
        bl      put_pre                 // task increment K (max threads T,
        mov     x0, #1                  // registers R, task slots Q, cores C)
        ADR_L   x1, s_h_rule
        bl      write_cstr
        mov     x0, #1
        mov     x1, x23
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_h_rule_t
        bl      write_cstr
        mov     x0, #1
        mov     x1, x19
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_h_rule_r
        bl      write_cstr
        mov     x0, #1
        mov     x1, x20
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_h_rule_q
        bl      write_cstr
        mov     x0, #1
        mov     x1, x21
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_h_rule_c
        bl      write_cstr
        mov     x0, #1
        mov     x1, x22
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_h_rule_end
        bl      write_cstr
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void hello_freq(const char *when x0): "<command>: GPU clock (devfreq) WHEN: "
// and the text of the GPU's devfreq cur_freq, read-only; a missing file is
// only reported
hello_freq:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        bl      put_pre
        mov     x0, #1
        ADR_L   x1, s_h_freq
        bl      write_cstr
        mov     x0, #1
        mov     x1, x19
        bl      write_cstr
        ADR_L   x0, s_freq_path
        bl      sys_open_ro
        tbnz    x0, #63, 3f
        mov     x20, x0
        ADR_L   x1, freq_buf
        mov     x2, #31
        bl      sys_read_all
        mov     x19, x0                 // bytes, 0 on an error
        mov     x0, x20
        bl      sys_close
        cbz     x19, 3f
        ADR_L   x9, freq_buf
2:      cbz     x19, 21f                // drop the trailing newline
        sub     x10, x19, #1
        ldrb    w11, [x9, x10]
        cmp     w11, #10                // newline
        b.ne    21f
        mov     x19, x10
        b       2b
21:     strb    wzr, [x9, x19]
        mov     x0, #1
        ADR_L   x1, freq_buf
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_h_hz
        bl      write_cstr
        b       9f
3:      mov     x0, #1
        ADR_L   x1, s_h_freq_none
        bl      write_cstr
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 load_code(void) -> 1 when done (else 0, printed): the shader of
// shader_buf into executable memory (ALIGN(size + 16, 128) bytes, zeros after
// the code; hv's EXEC_*), and a page of descriptors (hv's DESC_*)
load_code:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, hv
        ldr     x20, [x19, #HV_CODE_BYTES]
        add     x0, x20, #(16 + 127)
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
        cmp     x2, x20
        b.lo    1b
        dsb     sy
        mov     x0, #4096               // descriptors
        ldr     x1, =GMEM_DATA
        bl      gpu_alloc
        cbz     x0, 8f
        str     x0, [x19, #HV_DESC_CPU]
        str     x1, [x19, #HV_DESC_GPU]
        mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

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
        ADR_L   x0, s_h_task
        ldr     x1, [x19, #HP_TASK]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_h_repeat
        ldr     x1, [x19, #HP_REPEAT]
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

// --- import: making existing memory visible to the GPU -------------------------

// void import_check_build(uint64 alias x0, uint64 bytes x1): stage a job
// (without its completion) that reads 16 bytes at CHECK_POINTS points of the
// import, from its first 16 bytes to its last 16, and copies them next to the
// sync object (CHECK_RESULT). The command stream reads them itself with
// LOAD_MULTIPLE, through the GPU's MMU and L2 like a shader would, and writes
// them with STORE_MULTIPLE: no shader needed. Both are asynchronous (the
// "other" scoreboard entry): a WAIT follows each before its registers are
// used or reused. Only the scratch registers r40..r47.
import_check_build:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        sub     x20, x1, #16            // the last point
        bl      gpu_cs_begin
        movz    x0, #(CS_SET_SB_ENTRY << 8), lsl #48 // endpoint 0, other 0
        bl      gpu_cs_emit
        mov     x0, #CSR_FLUSH_ID       // clean and invalidate the GPU caches
        mov     x1, #0
        bl      gpu_cs_move32
        ldr     x0, =((CS_FLUSH_CACHE2 << 56) | (CSR_FLUSH_ID << 40) | CS_FLUSH_CLEAN_INV_ALL)
        bl      gpu_cs_emit
        ldr     x0, =((CS_WAIT << 56) | (1 << 16))
        bl      gpu_cs_emit
        ADR_L   x9, gpu_st
        ldr     x1, [x9, #GS_EVT_GPU]
        add     x1, x1, #CHECK_RESULT
        mov     x0, #IC_DST
        bl      gpu_cs_move48
        mov     x21, #0
1:      mul     x1, x20, x21            // point k: (bytes - 16) * k / 15, 16-aligned
        mov     x9, #(CHECK_POINTS - 1)
        udiv    x1, x1, x9
        and     x1, x1, #~15
        add     x1, x1, x19
        mov     x0, #IC_SRC
        bl      gpu_cs_move48
        ldr     x0, =((CS_LOAD_MULTIPLE << 56) | (IC_DATA << 48) | (IC_SRC << 40) | (0xF << 16))
        bl      gpu_cs_emit
        bl      gpu_cs_wait_all
        ldr     x0, =((CS_STORE_MULTIPLE << 56) | (IC_DATA << 48) | (IC_DST << 40) | (0xF << 16))
        add     x0, x0, x21, lsl #4     // at the destination + 16 k
        bl      gpu_cs_emit
        bl      gpu_cs_wait_all
        add     x21, x21, #1
        cmp     x21, #CHECK_POINTS
        b.lo    1b
        mov     x0, #CSR_FLUSH_ID       // the copy out of the GPU caches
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

// uint64 import_check_words(uint64 bytes x0) -> words of the job's copy that
// hold their index in the source (4 * CHECK_POINTS when all do). Leaf.
import_check_words:
        ADR_L   x9, gpu_st
        ldr     x10, [x9, #GS_EVT_CPU]
        add     x10, x10, #CHECK_RESULT
        sub     x11, x0, #16
        mov     x12, #0                 // k
        mov     x0, #0
1:      mul     x13, x11, x12
        mov     x14, #(CHECK_POINTS - 1)
        udiv    x13, x13, x14
        and     x13, x13, #~15
        lsr     x13, x13, #2            // the index of its first word
        mov     x14, #0
2:      ldr     w15, [x10], #4
        add     x16, x13, x14
        cmp     w15, w16
        cinc    x0, x0, eq
        add     x14, x14, #1
        cmp     x14, #4
        b.lo    2b
        add     x12, x12, #1
        cmp     x12, #CHECK_POINTS
        b.lo    1b
        ret

// void fill_index(uint32 *p x0, uint64 bytes x1): p[i] = i; bytes a multiple
// of 64. Leaf.
fill_index:
        ADR_L   x9, idx0123
        ldr     q0, [x9]
        movi    v4.4s, #4
        add     v1.4s, v0.4s, v4.4s
        add     v2.4s, v1.4s, v4.4s
        add     v3.4s, v2.4s, v4.4s
        movi    v4.4s, #16
1:      stp     q0, q1, [x0], #32
        stp     q2, q3, [x0], #32
        add     v0.4s, v0.4s, v4.4s
        add     v1.4s, v1.4s, v4.4s
        add     v2.4s, v2.4s, v4.4s
        add     v3.4s, v3.4s, v4.4s
        subs    x1, x1, #64
        b.hi    1b
        ret

// void copy64(void *dst x0, const void *src x1, uint64 bytes x2): bytes a
// multiple of 64. Leaf.
copy64:
1:      ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        stp     q0, q1, [x0], #32
        stp     q2, q3, [x0], #32
        subs    x2, x2, #64
        b.hi    1b
        ret

// void put_ms(uint64 ns x0): ns / 1e6 with two decimals, on stdout
put_ms:
        scvtf   d0, x0
        ADR_L   x9, d_1e6
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #1
        b       write_f64_2dp

// void put_ms_gib(uint64 ns x0): the ms per GiB of the import's size
put_ms_gib:
        scvtf   d0, x0
        ADR_L   x9, d_1e6
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        ADR_L   x9, imp_mb
        ldr     x9, [x9]
        scvtf   d1, x9
        ADR_L   x9, d_1024
        ldr     d2, [x9]
        fdiv    d1, d2, d1
        fmul    d0, d0, d1
        mov     x0, #1
        b       write_f64_2dp

// void put_gbs(uint64 bytes x0, uint64 ns x1): bytes / ns, in GB/s
put_gbs:
        scvtf   d0, x0
        scvtf   d1, x1
        fdiv    d0, d0, d1
        mov     x0, #1
        b       write_f64_2dp

// void put_phases(uint64 *ns x0, uint64 per_gib x1): "import A, mmap B, ...,
// free (unpin) I ms", the IMP_PHASES times (per GiB of the import's size if
// per_gib)
put_phases:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, #0
1:      mov     x0, #1
        ADR_L   x1, phase_names
        ldr     x1, [x1, x21, lsl #3]
        bl      write_cstr
        ldr     x0, [x19, x21, lsl #3]
        cbz     x20, 2f
        bl      put_ms_gib
        b       3f
2:      bl      put_ms
3:      add     x21, x21, #1
        cmp     x21, #IMP_PHASES
        b.lo    1b
        mov     x0, #1
        ADR_L   x1, s_i_ms
        bl      write_cstr
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 import_copy(void) -> 1 if the copy alternative ran: the source, in
// COPY_CHUNK pieces, into a COPY_RING_BYTES CPU-cached kbase buffer used as a
// ring (written once beforehand, so that its first-touch faults are not
// timed), each piece then cleaned out of the CPU caches (gpu_cache_clean), as
// the GPU would need it; the two timed apart
import_copy:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ldr     x0, =COPY_RING_BYTES
        ldr     x1, =GMEM_DATA_CACHED
        bl      gpu_alloc
        cbz     x0, 8f
        mov     x19, x0                 // the ring
        mov     x20, x2                 // its flags
        ldr     x1, =COPY_RING_BYTES
        bl      gpu_zero_g
        mov     x0, #1
        ADR_L   x1, s_i_ring
        bl      write_cstr
        mov     x0, #1
        mov     x1, x20
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        ADR_L   x9, imp_src
        ldr     x20, [x9]               // source
        ADR_L   x9, imp_bytes
        ldr     x21, [x9]               // bytes
        mov     x23, #0                 // offset
        mov     x24, #0                 // copy ns
        mov     x25, #0                 // clean ns
1:      cmp     x23, x21
        b.hs    2f
        sub     x22, x21, x23           // this piece: min(COPY_CHUNK, what is left)
        ldr     x9, =COPY_CHUNK
        cmp     x22, x9
        csel    x22, x22, x9, lo
        ldr     x9, =(COPY_RING_BYTES - 1)
        and     x26, x23, x9
        add     x26, x26, x19           // where in the ring
        mov     x27, x23                // the last piece's offset
        bl      sys_clock_ns
        mov     x28, x0
        mov     x0, x26
        add     x1, x20, x23
        mov     x2, x22
        bl      copy64
        bl      sys_clock_ns
        sub     x9, x0, x28
        add     x24, x24, x9
        mov     x28, x0
        mov     x0, x26
        mov     x1, x22
        bl      gpu_cache_clean
        bl      sys_clock_ns
        sub     x9, x0, x28
        add     x25, x25, x9
        add     x23, x23, x22
        b       1b
2:      ldr     w9, [x26]               // the last piece starts with its index
        lsr     x10, x27, #2
        cmp     w9, w10
        b.ne    7f
        mov     x0, #1                  // copy: MB MiB in pieces: copy, clean, both
        ADR_L   x1, s_i_copy
        bl      write_cstr
        mov     x0, #1
        ADR_L   x9, imp_mb
        ldr     x1, [x9]
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_i_copy2
        bl      write_cstr
        mov     x0, x24
        bl      put_ms
        mov     x0, #1
        ADR_L   x1, s_i_ms_eq
        bl      write_cstr
        mov     x0, x21
        mov     x1, x24
        bl      put_gbs
        mov     x0, #1
        ADR_L   x1, s_i_clean
        bl      write_cstr
        mov     x0, x25
        bl      put_ms
        mov     x0, #1
        ADR_L   x1, s_i_ms_eq
        bl      write_cstr
        mov     x0, x21
        mov     x1, x25
        bl      put_gbs
        mov     x0, #1
        ADR_L   x1, s_i_both
        bl      write_cstr
        mov     x0, x21
        add     x1, x24, x25
        bl      put_gbs
        mov     x0, #1
        ADR_L   x1, s_i_gbs_nl
        bl      write_cstr
        mov     x0, x19
        bl      gpu_free
        cmp     x0, #0
        cset    x0, eq
        b       9f
7:      mov     x0, #2
        ADR_L   x1, s_i_copy_bad
        bl      write_cstr
        mov     x0, x19
        bl      gpu_free
8:      mov     x0, #0
9:      ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// int64 import_check_run(void) -> x0 the words of the check job that came
// back right (0 to 4 * CHECK_POINTS), or -1 if the job failed; x1 its time
// from submission to the wake-up (ns)
import_check_run:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x9, gpu_st              // poison where its words go
        ldr     x10, [x9, #GS_EVT_CPU]
        add     x10, x10, #CHECK_RESULT
        ldr     w11, =POISON
        mov     x12, #(4 * CHECK_POINTS)
1:      str     w11, [x10], #4
        subs    x12, x12, #1
        b.ne    1b
        dsb     sy
        ldr     x10, [x9, #GS_EVT_CACHED]
        cbz     x10, 2f
        ldr     x0, [x9, #GS_EVT_CPU]
        add     x0, x0, #CHECK_RESULT
        mov     x1, #(16 * CHECK_POINTS)
        bl      gpu_cache_clean
2:      ADR_L   x9, gpu_st
        ldr     x0, [x9, #GS_IMP_ALIAS]
        ldr     x1, [x9, #GS_IMP_BYTES]
        bl      import_check_build
        bl      gpu_cs_tail
        mov     x19, x0                 // seq
        bl      sys_clock_ns
        mov     x20, x0
        bl      gpu_submit
        tbnz    x0, #63, 8f
        mov     x0, x19
        ldr     x1, =WAIT_NS
        bl      gpu_wait
        mov     x21, x0
        bl      sys_clock_ns
        sub     x20, x0, x20
        tbnz    x21, #63, 8f
        ADR_L   x9, gpu_st
        ldr     x10, [x9, #GS_EVT_CACHED]
        cbz     x10, 3f
        ldr     x0, [x9, #GS_EVT_CPU]
        add     x0, x0, #CHECK_RESULT
        mov     x1, #(16 * CHECK_POINTS)
        bl      gpu_cache_inval
3:      ADR_L   x9, gpu_st
        ldr     x0, [x9, #GS_IMP_BYTES]
        bl      import_check_words
        b       9f
8:      mov     x0, #-1
        mov     x20, #0
9:      mov     x1, x20
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 import_rep(uint64 rep x0) -> 1 if every phase worked and both checks
// read what the source holds. The phases, each timed into imp_t (and added to
// imp_sum): MEM_IMPORT, mmap of the cookie, STICKY_RESOURCE_MAP (pins, maps),
// the check job, STICKY_RESOURCE_UNMAP (the pages stay pinned), the map again
// (no pinning now), the check again, the unmap again, munmap of the alias
// (unpins). On a failure the import is left as it is: gpu_close releases it
// after the queue and its group are gone, so that no job can still read it.
import_rep:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        ADR_L   x20, imp_t
        mov     x22, #0                 // words right: the first check
        mov     x23, #0                 // and the second
        bl      sys_clock_ns
        mov     x21, x0
        ADR_L   x9, imp_src
        ldr     x0, [x9]
        ADR_L   x9, imp_bytes
        ldr     x1, [x9]
        bl      gpu_import
        tbnz    x0, #63, 8f
        bl      sys_clock_ns
        sub     x9, x0, x21
        str     x9, [x20]               // 0 import
        ADR_L   x9, gpu_st              // whole pages: as many bytes as the
        ldr     x1, [x9, #GS_IMP_BYTES] // source, which is whole MiB
        ADR_L   x9, imp_bytes
        ldr     x9, [x9]
        cmp     x1, x9
        b.eq    1f
        mov     x0, #2
        ADR_L   x1, s_i_size
        bl      write_cstr
        b       8f
1:      bl      sys_clock_ns
        mov     x21, x0
        bl      gpu_import_mmap
        cbz     x0, 8f
        bl      sys_clock_ns
        sub     x9, x0, x21
        str     x9, [x20, #8]           // 1 mmap
        mov     x21, x0
        bl      gpu_import_map
        tbnz    x0, #63, 8f
        bl      sys_clock_ns
        sub     x9, x0, x21
        str     x9, [x20, #16]          // 2 map (pin)
        bl      import_check_run
        tbnz    x0, #63, 8f
        mov     x22, x0
        str     x1, [x20, #24]          // 3 check
        bl      sys_clock_ns
        mov     x21, x0
        bl      gpu_import_unmap
        tbnz    x0, #63, 8f
        bl      sys_clock_ns
        sub     x9, x0, x21
        str     x9, [x20, #32]          // 4 unmap
        mov     x21, x0
        bl      gpu_import_map
        tbnz    x0, #63, 8f
        bl      sys_clock_ns
        sub     x9, x0, x21
        str     x9, [x20, #40]          // 5 map again
        bl      import_check_run
        tbnz    x0, #63, 8f
        mov     x23, x0
        str     x1, [x20, #48]          // 6 check again
        bl      sys_clock_ns
        mov     x21, x0
        bl      gpu_import_unmap
        tbnz    x0, #63, 8f
        bl      sys_clock_ns
        sub     x9, x0, x21
        str     x9, [x20, #56]          // 7 unmap again
        mov     x21, x0
        bl      gpu_import_free
        tbnz    x0, #63, 8f
        bl      sys_clock_ns
        sub     x9, x0, x21
        str     x9, [x20, #64]          // 8 free (unpin)
        ADR_L   x9, imp_sum
        mov     x10, #0
4:      ldr     x11, [x20, x10, lsl #3]
        ldr     x12, [x9, x10, lsl #3]
        add     x12, x12, x11
        str     x12, [x9, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #IMP_PHASES
        b.lo    4b
        mov     x0, #1                  // import rep R: phases; words
        ADR_L   x1, s_i_rep
        bl      write_cstr
        mov     x0, #1
        mov     x1, x19
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_colon_sp
        bl      write_cstr
        mov     x0, x20
        mov     x1, #0
        bl      put_phases
        mov     x0, #1
        ADR_L   x1, s_i_words
        bl      write_cstr
        mov     x0, #1
        mov     x1, x22
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_i_words2
        bl      write_cstr
        mov     x0, #1
        mov     x1, x23
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_i_words3
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_i_rep
        bl      write_cstr
        mov     x0, #1
        mov     x1, x19
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_i_per_gib
        bl      write_cstr
        mov     x0, x20
        mov     x1, #1
        bl      put_phases
        mov     x9, #(4 * CHECK_POINTS)
        cmp     x22, x9
        ccmp    x23, x9, #0, eq
        cset    x0, eq
        b       9f
8:      mov     x0, #0
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// import MB [REPS] [rdonly=0|1] [thp=0|1]
cmd_import:
        cmp     x19, #3
        b.lo    usage
        ldr     x0, [x20, #16]          // MB
        bl      parse_num
        cbz     x1, usage
        cbz     x0, usage
        cmp     x0, #IMPORT_MB_MAX
        b.hi    usage
        ADR_L   x9, imp_mb
        str     x0, [x9]
        lsl     x0, x0, #20
        ADR_L   x9, imp_bytes
        str     x0, [x9]
        mov     x22, #3                 // reps
        mov     x23, #0                 // rdonly
        mov     x24, #0                 // thp
        add     x25, x20, #24           // the other arguments
        sub     x26, x19, #3
1:      cbz     x26, 4f
        ldr     x27, [x25], #8
        sub     x26, x26, #1
        mov     x0, x27
        ADR_L   x1, s_key_rdonly
        bl      kv_value
        cbz     x0, 2f
        bl      parse_num
        cbz     x1, usage
        cmp     x0, #1
        b.hi    usage
        mov     x23, x0
        b       1b
2:      mov     x0, x27
        ADR_L   x1, s_key_thp
        bl      kv_value
        cbz     x0, 3f
        bl      parse_num
        cbz     x1, usage
        cmp     x0, #1
        b.hi    usage
        mov     x24, x0
        b       1b
3:      mov     x0, x27                 // REPS
        bl      parse_num
        cbz     x1, usage
        cbz     x0, usage
        cmp     x0, #IMPORT_REPS_MAX
        b.hi    usage
        mov     x22, x0
        b       1b
4:      ADR_L   x9, imp_bytes           // the source: anonymous, touched
        ldr     x0, [x9]
        bl      sys_mmap_anon
        cmn     x0, #4095
        b.hs    .Limp_nomem
        ADR_L   x9, imp_src
        str     x0, [x9]
        mov     x25, x0
        ADR_L   x9, imp_bytes           // 4 KiB pages unless thp=1, as file-backed
        ldr     x1, [x9]                // weights would have
        mov     x2, #MADV_NOHUGEPAGE
        mov     x3, #MADV_HUGEPAGE
        cmp     x24, #0
        csel    x2, x2, x3, eq
        bl      sys_madvise
        tbz     x0, #63, 5f
        mov     x0, #2
        ADR_L   x1, s_i_madvise
        bl      write_cstr
5:      bl      sys_clock_ns
        mov     x26, x0
        mov     x0, x25
        ADR_L   x9, imp_bytes
        ldr     x1, [x9]
        bl      fill_index
        bl      sys_clock_ns
        sub     x26, x0, x26
        cbz     x23, 6f                 // rdonly=1: the source read-only
        mov     x0, x25
        ADR_L   x9, imp_bytes
        ldr     x1, [x9]
        mov     x2, #PROT_READ
        SYSCALL SYS_mprotect
        tbz     x0, #63, 6f
        mov     x1, x0
        ADR_L   x0, s_i_mprotect
        bl      gpu_err
        b       .Limp_fail
6:      mov     x0, #1                  // source: MB MiB, pages, filled in, rdonly
        ADR_L   x1, s_i_src
        bl      write_cstr
        mov     x0, #1
        ADR_L   x9, imp_mb
        ldr     x1, [x9]
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_i_src_4k
        ADR_L   x2, s_i_src_thp
        cmp     x24, #0
        csel    x1, x1, x2, eq
        bl      write_cstr
        mov     x0, x26
        bl      put_ms
        mov     x0, #1
        ADR_L   x1, s_i_src_ro
        bl      write_cstr
        mov     x0, #1
        mov     x1, x23
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        bl      gpu_open
        tbnz    x0, #63, .Limp_fail
        bl      import_copy             // before the queue: 64 MiB of kbase memory
        cbz     x0, .Limp_fail          // with nothing else
        bl      gpu_queue_init
        tbnz    x0, #63, .Limp_fail
        mov     x23, #1
7:      cmp     x23, x22
        b.hi    8f
        mov     x0, x23
        bl      import_rep
        cbz     x0, .Limp_fail
        add     x23, x23, #1
        b       7b
8:      ADR_L   x19, imp_sum            // the means
        mov     x10, #0
81:     ldr     x11, [x19, x10, lsl #3]
        udiv    x11, x11, x22
        str     x11, [x19, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #IMP_PHASES
        b.lo    81b
        mov     x0, #1
        ADR_L   x1, s_i_mean
        bl      write_cstr
        mov     x0, #1
        mov     x1, x22
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_i_mean2
        bl      write_cstr
        mov     x0, x19
        mov     x1, #0
        bl      put_phases
        mov     x0, #1
        ADR_L   x1, s_i_mean_gib
        bl      write_cstr
        mov     x0, x19
        mov     x1, #1
        bl      put_phases
        mov     x0, #1                  // from nothing to mapped and back: import,
        ADR_L   x1, s_i_cycle           // mmap, map, unmap, free, per GiB
        bl      write_cstr
        ldp     x9, x10, [x19]
        add     x0, x9, x10
        ldr     x9, [x19, #16]
        add     x0, x0, x9
        ldr     x9, [x19, #32]
        add     x0, x0, x9
        ldr     x9, [x19, #64]
        add     x0, x0, x9
        bl      put_ms_gib
        mov     x0, #1
        ADR_L   x1, s_i_ms_gib
        bl      write_cstr
        mov     x0, #1                  // kept pinned: the map and unmap again
        ADR_L   x1, s_i_pinned
        bl      write_cstr
        ldr     x9, [x19, #40]
        ldr     x10, [x19, #56]
        add     x0, x9, x10
        bl      put_ms_gib
        mov     x0, #1
        ADR_L   x1, s_i_ms_gib
        bl      write_cstr
        bl      import_unmap_src
        mov     x0, #1
        b       finish
.Limp_nomem:
        mov     x1, x0
        ADR_L   x0, s_i_src_mmap
        bl      gpu_err
        mov     x0, #0
        b       finish
.Limp_fail:
        bl      gpu_close               // the import and the queue go first
        bl      import_unmap_src
        mov     x0, #0
        b       finish

// void import_unmap_src(void): munmap of the source
import_unmap_src:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, imp_src
        ldr     x0, [x9]
        cbz     x0, 1f
        str     xzr, [x9]
        ADR_L   x9, imp_bytes
        ldr     x1, [x9]
        bl      sys_munmap
1:      ldp     x29, x30, [sp], #16
        ret

// --- kq: a kernel test from files ----------------------------------------------

// kq SHADER.bin key=value ...
cmd_kq:
        cmp     x19, #3
        b.lo    usage
        bl      kq_defaults
        add     x0, x20, #24
        sub     x1, x19, #3
        bl      kq_args
        cbz     x0, usage
        bl      kq_fau_parse
        cbz     x0, usage
        ldr     x0, [x20, #16]          // the shader file
        bl      read_shader
        cbz     x0, 8f
        bl      kq_open_inputs
        cbz     x0, 8f
        bl      kq_print_params
        bl      kq_fits
        cbz     x0, 8f
        bl      gpu_open
        tbnz    x0, #63, 8f
        bl      gpu_queue_init
        tbnz    x0, #63, 8f
        bl      load_code
        cbz     x0, 8f
        bl      kq_load
        cbz     x0, 8f
        ADR_L   x19, hv
        ADR_L   x20, hp
        bl      put_pre                 // where things are
        mov     x0, #1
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
        ADR_L   x9, kq_buf
        ldr     x1, [x9, #(KQ_OUT * KB_SZ + KB_GPU)]
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        ldr     x9, [x20, #HP_KWGS]     // task=0: Mesa's rule over wgs jobs
        str     x9, [x19, #HV_JOBS]
        ldr     x9, [x20, #HP_TASK]
        cbnz    x9, 1f
        bl      hello_task_rule
1:      ADR_L   x0, kq_build
        bl      run_series
        cbz     x0, 8f
        ADR_L   x22, kq_buf
        add     x22, x22, #(KQ_OUT * KB_SZ)
        ldr     x9, [x20, #HP_CACHED]
        cbz     x9, 2f
        ldr     x0, [x22, #KB_CPU]
        ldr     x1, [x22, #KB_BYTES]
        bl      gpu_cache_inval
2:      bl      kq_check
        mov     x23, x0
        ldr     x0, [x20, #HP_SAVE]     // save=PATH: the output, raw
        cbz     x0, 6f
        bl      sys_open_wr
        tbnz    x0, #63, 5f
        mov     x24, x0
        ldr     x1, [x22, #KB_CPU]
        ldr     x2, [x20, #HP_KOUT]
        bl      sys_write_all
        mov     x0, x24
        bl      sys_close
        bl      put_pre
        mov     x0, #1
        ADR_L   x1, s_k_saved
        bl      write_cstr
        mov     x0, #1
        ldr     x1, [x20, #HP_SAVE]
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        b       6f
5:      mov     x1, x0
        ADR_L   x0, s_k_save_fail
        bl      gpu_err
        mov     x23, #0
6:      mov     x0, x23
        b       finish
8:      mov     x0, #0
        b       finish

// void kq_defaults(void): wg 64, regs 64, preload 0x0280, task 0 (Mesa's
// rule), merge by wg, repeat 1, uncached output, show 0; wgs 1, no output,
// no files, no FAU (KERNELS.md section 11)
kq_defaults:
        stp     x29, x30, [sp, #-16]!
        bl      hello_defaults
        ADR_L   x9, hp
        mov     x10, #1
        str     x10, [x9, #HP_KWGS]
        str     xzr, [x9, #HP_KOUT]
        str     xzr, [x9, #HP_KEXP]
        str     xzr, [x9, #HP_KFAU]
        str     xzr, [x9, #HP_SHOW]
        str     xzr, [x9, #HP_TASK]
        mov     x10, #64
        str     x10, [x9, #HP_WG]
        str     x10, [x9, #HP_REGS]
        mov     x10, #0x280
        str     x10, [x9, #HP_PRELOAD]
        mov     x10, #0
1:      add     x11, x9, #HP_KIN
        str     xzr, [x11, x10, lsl #3]
        add     x10, x10, #1
        cmp     x10, #KQ_INS
        b.lo    1b
        ldp     x29, x30, [sp], #16
        ret

// uint64 kq_args(char **argv x0, uint64 count x1) -> 1 if every key=value is
// known and in range: inD=FILE, fau=, expect=, save=, and kq_keys' numbers
kq_args:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADR_L   x21, hp
1:      cbz     x20, 5f
        ldr     x22, [x19], #8
        sub     x20, x20, #1
        ldrb    w9, [x22]               // inD=FILE
        cmp     w9, #'i'
        b.ne    2f
        ldrb    w9, [x22, #1]
        cmp     w9, #'n'
        b.ne    2f
        ldrb    w9, [x22, #2]
        sub     w9, w9, #'0'
        cmp     w9, #(KQ_INS - 1)
        b.hi    2f
        ldrb    w10, [x22, #3]
        cmp     w10, #'='
        b.ne    2f
        ldrb    w10, [x22, #4]
        cbz     w10, 9f
        add     x10, x22, #4
        add     x11, x21, #HP_KIN
        str     x10, [x11, x9, lsl #3]
        b       1b
2:      mov     x0, x22                 // fau=, expect=, save=: text
        ADR_L   x1, s_key_fau
        bl      kv_value
        cbz     x0, 3f
        str     x0, [x21, #HP_KFAU]
        b       1b
3:      mov     x0, x22
        ADR_L   x1, s_key_expect
        bl      kv_value
        cbz     x0, 31f
        ldrb    w9, [x0]
        cbz     w9, 9f
        str     x0, [x21, #HP_KEXP]
        b       1b
31:     mov     x0, x22
        ADR_L   x1, s_key_save
        bl      kv_value
        cbz     x0, 4f
        ldrb    w9, [x0]
        cbz     w9, 9f
        str     x0, [x21, #HP_SAVE]
        b       1b
4:      mov     x0, x22                 // the numbers
        ADR_L   x1, kq_keys
        mov     x2, x21
        bl      kv_num
        cmp     x0, #1
        b.eq    1b
        b       9f                      // unknown or out of range
5:      ldr     x9, [x21, #HP_REGS]     // regs: 32 or 64
        cmp     x9, #32
        b.eq    6f
        cmp     x9, #64
        b.ne    9f
6:      ldr     x9, [x21, #HP_KOUT]     // out: given, a multiple of 4
        cbz     x9, 9f
        tst     x9, #3
        b.ne    9f
        ldr     x10, [x21, #HP_MERGE]   // merge: by wg unless given
        tbz     x10, #63, 7f
        ldr     x11, [x21, #HP_WG]
        cmp     x11, #1
        cset    x10, eq
        str     x10, [x21, #HP_MERGE]
7:      ldr     x10, [x21, #HP_SHOW]    // at most the output's words
        lsr     x9, x9, #2
        cmp     x10, x9
        csel    x10, x10, x9, ls
        str     x10, [x21, #HP_SHOW]
        mov     x0, #1
        b       10f
9:      mov     x0, #0
10:     ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 kv_num(const char *arg x0, const quad *table x1, void *base x2) ->
// 1 if arg is key=N of an entry of table (name, offset, min, max, 0) and N
// is in range (stored at base + offset), 2 if out of range, 0 for no key
kv_num:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
1:      ldr     x1, [x20]
        cbz     x1, 8f
        mov     x0, x19
        bl      kv_value
        cbnz    x0, 2f
        add     x20, x20, #40
        b       1b
2:      bl      parse_num
        cbz     x1, 7f
        ldp     x10, x11, [x20, #8]     // offset, min
        ldr     x12, [x20, #24]         // max
        cmp     x0, x11
        b.lo    7f
        cmp     x0, x12
        b.hi    7f
        str     x0, [x21, x10]
        mov     x0, #1
        b       9f
7:      mov     x0, #2
        b       9f
8:      mov     x0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 kq_fau_parse(void) -> 1 if fau= (if any) is a list of at most
// KQ_FAU_MAX entries, each out or inD (a given buffer) with an optional
// +OFFSET, or a number: kq_fau_kind (0 a number, 1 + D for inD, 1 + KQ_OUT
// for out) and kq_fau_val (the number or the offset), kq_nfau
kq_fau_parse:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x9, kq_nfau
        str     xzr, [x9]
        ADR_L   x9, hp
        ldr     x19, [x9, #HP_KFAU]     // the text
        mov     x20, #0                 // entries
        cbz     x19, 8f
1:      ADR_L   x21, kq_tok             // one entry into kq_tok, terminated
        mov     x22, #0
        mov     x23, #0                 // the '+' in it, or 0
2:      ldrb    w9, [x19], #1
        cmp     w9, #','
        b.eq    3f
        cbz     w9, 3f
        cmp     x22, #62
        b.hs    9f
        cmp     w9, #'+'
        add     x10, x21, x22
        csel    x23, x10, x23, eq
        strb    w9, [x21, x22]
        add     x22, x22, #1
        b       2b
3:      strb    wzr, [x21, x22]
        mov     w24, w9                 // ',' or the end
        cbz     x22, 9f
        cmp     x20, #KQ_FAU_MAX
        b.hs    9f
        mov     x22, #0                 // the offset
        cbz     x23, 4f
        strb    wzr, [x23]
        add     x0, x23, #1
        bl      parse_num
        cbz     x1, 9f
        mov     x22, x0
4:      mov     x0, x21                 // out
        ADR_L   x1, s_k_out
        bl      str_eq
        mov     x9, #(1 + KQ_OUT)
        cbnz    x0, 6f
        ldrb    w9, [x21]               // inD
        cmp     w9, #'i'
        b.ne    5f
        ldrb    w9, [x21, #1]
        cmp     w9, #'n'
        b.ne    5f
        ldrb    w9, [x21, #3]
        cbnz    w9, 5f
        ldrb    w9, [x21, #2]
        sub     w9, w9, #'0'
        cmp     w9, #(KQ_INS - 1)
        b.hi    5f
        ADR_L   x10, hp                 // a buffer that is given
        add     x10, x10, #HP_KIN
        ldr     x10, [x10, x9, lsl #3]
        cbz     x10, 9f
        add     x9, x9, #1
        b       6f
5:      cbnz    x23, 9f                 // a number (no offset)
        mov     x0, x21
        bl      parse_num
        cbz     x1, 9f
        mov     x22, x0
        mov     x9, #0
6:      ADR_L   x10, kq_fau_kind
        str     x9, [x10, x20, lsl #3]
        ADR_L   x10, kq_fau_val
        str     x22, [x10, x20, lsl #3]
        add     x20, x20, #1
        cbnz    w24, 1b
8:      ADR_L   x9, kq_nfau
        str     x20, [x9]
        mov     x0, #1
        b       10f
9:      mov     x0, #2
        ADR_L   x1, s_k_fau_bad
        bl      write_cstr
        mov     x0, #0
10:     ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// uint64 kq_open_inputs(void) -> 1 if every inD=FILE opens and is not empty
// (kq_buf: its descriptor and bytes), else 0 (printed)
kq_open_inputs:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, #0
1:      cmp     x19, #KQ_INS
        b.hs    8f
        ADR_L   x9, hp
        add     x9, x9, #HP_KIN
        ldr     x20, [x9, x19, lsl #3]
        cbz     x20, 3f
        mov     x0, x20
        bl      sys_open_ro
        tbnz    x0, #63, 7f
        mov     x21, x0
        bl      sys_fstat_size
        tbnz    x0, #63, 6f
        cbz     x0, 6f
        ADR_L   x9, kq_buf
        mov     x10, #KB_SZ
        madd    x9, x19, x10, x9
        str     x0, [x9, #KB_BYTES]
        str     x21, [x9, #KB_FD]
3:      add     x19, x19, #1
        b       1b
6:      mov     x0, x21
        bl      sys_close
7:      mov     x0, #2
        ADR_L   x1, s_k_in_bad
        bl      write_cstr
        mov     x0, #2
        mov     x1, x20
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, s_nl
        bl      write_cstr
        mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 kq_fits(void) -> 1 if the run's GPU memory (sync page, ring, code,
// descriptors, the buffers, whole pages) stays within GPU_ALLOC_LIMIT
kq_fits:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, hv
        ldr     x10, [x9, #HV_CODE_BYTES]
        add     x10, x10, #(16 + 127)
        and     x10, x10, #~127
        add     x10, x10, #4095
        and     x10, x10, #~4095
        ldr     x11, =HELLO_FIXED_BYTES
        add     x10, x10, x11
        ADR_L   x9, hp
        ldr     x11, [x9, #HP_KOUT]
        add     x11, x11, #(GUARD_WORDS * 4)
        add     x11, x11, #4095
        and     x11, x11, #~4095
        add     x10, x10, x11
        ADR_L   x9, kq_buf
        mov     x12, #0
1:      ldr     x11, [x9, #KB_BYTES]
        add     x11, x11, #4095
        and     x11, x11, #~4095
        add     x10, x10, x11
        add     x9, x9, #KB_SZ
        add     x12, x12, #1
        cmp     x12, #KQ_INS
        b.lo    1b
        mov     x0, #1
        ADR_L   x1, s_k_gpu_bytes
        bl      write_cstr
        mov     x0, #1
        mov     x1, x10
        str     x10, [sp, #-16]!
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        ldr     x10, [sp], #16
        ldr     x9, =GPU_ALLOC_LIMIT
        cmp     x10, x9
        cset    x0, ls
        b.ls    1f
        mov     x0, #2
        ADR_L   x1, s_k_toobig
        bl      write_cstr
        mov     x0, #0
1:      ldp     x29, x30, [sp], #16
        ret

// void kq_print_params(void)
kq_print_params:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, hp
        ADR_L   x20, kq_params          // label, offset in hp, decimal
1:      ldr     x0, [x20]
        cbz     x0, 2f
        ldp     x9, x2, [x20, #8]
        ldr     x1, [x19, x9]
        bl      gpu_kv
        add     x20, x20, #24
        b       1b
2:      ADR_L   x9, kq_nfau             // the FAU entries as given
        ldr     x9, [x9]
        cbz     x9, 3f
        mov     x0, #1
        ADR_L   x1, s_k_fau
        bl      write_cstr
        mov     x0, #1
        ldr     x1, [x19, #HP_KFAU]
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
3:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 kq_load(void) -> 1 when done: each input buffer (CPU-cached, read-
// only for the GPU) filled from its file and cleaned out of the CPU's
// caches; the output (CPU-cached with cached=1) and its GUARD_WORDS guard
// words all 0xDEADBEEF; the FAU table at D_KFAU of the descriptor page
kq_load:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ldr     x21, =GMEM_IN_CACHED    // the inputs' flags
        mov     x19, #0
1:      cmp     x19, #KQ_INS
        b.hs    4f
        ADR_L   x20, kq_buf
        mov     x9, #KB_SZ
        madd    x20, x19, x9, x20
        ldr     x0, [x20, #KB_BYTES]
        cbz     x0, 3f
        mov     x1, x21
        bl      gpu_alloc
        cbz     x0, 8f
        stp     x0, x1, [x20, #KB_CPU]
        ldr     x0, [x20, #KB_FD]
        ldr     x1, [x20, #KB_CPU]
        ldr     x2, [x20, #KB_BYTES]
        bl      sys_read_all
        mov     x22, x0
        ldr     x0, [x20, #KB_FD]
        bl      sys_close
        ldr     x9, [x20, #KB_BYTES]
        cmp     x22, x9
        b.ne    7f
        ldr     x0, [x20, #KB_CPU]
        ldr     x1, [x20, #KB_BYTES]
        bl      gpu_cache_clean
3:      add     x19, x19, #1
        b       1b
4:      ADR_L   x20, kq_buf             // the output and its guard words
        add     x20, x20, #(KQ_OUT * KB_SZ)
        ADR_L   x9, hp
        ldr     x0, [x9, #HP_KOUT]
        add     x0, x0, #(GUARD_WORDS * 4)
        str     x0, [x20, #KB_BYTES]
        ldr     x10, [x9, #HP_CACHED]
        ldr     x1, =GMEM_DATA
        ldr     x11, =GMEM_DATA_CACHED
        cmp     x10, #0
        csel    x1, x1, x11, eq
        bl      gpu_alloc
        cbz     x0, 8f
        stp     x0, x1, [x20, #KB_CPU]
        ldr     x1, [x20, #KB_BYTES]
        ldr     w9, =POISON
5:      subs    x1, x1, #4
        str     w9, [x0, x1]
        b.hi    5b
        ADR_L   x9, hp
        ldr     x9, [x9, #HP_CACHED]
        cbz     x9, 51f
        ldr     x0, [x20, #KB_CPU]
        ldr     x1, [x20, #KB_BYTES]
        bl      gpu_cache_clean
51:     ADR_L   x9, hv                  // the FAU table
        ldr     x19, [x9, #HV_DESC_CPU]
        add     x19, x19, #D_KFAU
        ADR_L   x9, kq_nfau
        ldr     x20, [x9]
        mov     x10, #0
6:      cmp     x10, x20
        b.hs    61f
        ADR_L   x9, kq_fau_kind
        ldr     x11, [x9, x10, lsl #3]
        ADR_L   x9, kq_fau_val
        ldr     x12, [x9, x10, lsl #3]
        cbz     x11, 62f                // a number
        sub     x11, x11, #1            // a buffer's GPU address + offset
        ADR_L   x9, kq_buf
        mov     x13, #KB_SZ
        madd    x9, x11, x13, x9
        ldr     x13, [x9, #KB_GPU]
        add     x12, x12, x13
62:     str     x12, [x19, x10, lsl #3]
        add     x10, x10, #1
        b       6b
61:     dsb     sy
        mov     x0, #1
        b       9f
7:      mov     x0, #2
        ADR_L   x1, s_k_short
        bl      write_cstr
8:      mov     x0, #0
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void kq_build(void): kq's descriptors (TSD and SPD as hello's, the FAU
// table written by kq_load) and the staged command stream of its dispatch
kq_build:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, hv
        ADR_L   x20, hp
        ldr     x21, [x19, #HV_DESC_CPU]
        ldr     x22, [x19, #HV_DESC_GPU]
        add     x0, x21, #D_TSD
        mov     x1, #(D_SPD + 32 - D_TSD)
        bl      gpu_zero_g
        mov     x9, #0x1F               // TSD: no TLS, no workgroup memory
        lsl     x9, x9, #32
        str     x9, [x21, #D_TSD]
        mov     x9, #0x10000000
        lsl     x9, x9, #32
        str     x9, [x21, #(D_TSD + 8)]
        mov     x9, #0x18               // SPD: compute, registers, preload, code
        ldr     x10, [x20, #HP_REGS]
        cmp     x10, #32
        mov     x10, #0x80000000
        csel    x10, x10, xzr, eq
        orr     x9, x9, x10
        ldr     x10, [x20, #HP_PRELOAD]
        orr     x9, x9, x10, lsl #32
        ldr     x10, [x19, #HV_EXEC_GPU]
        stp     x9, x10, [x21, #D_SPD]
        dsb     sy
        mov     x0, #0                  // no SRT
        ADR_L   x9, kq_nfau             // FAU_0: the table | entries << 56
        ldr     x9, [x9]
        mov     x1, #0
        cbz     x9, 1f
        add     x1, x22, #D_KFAU
        orr     x1, x1, x9, lsl #56
1:      add     x2, x22, #D_SPD
        add     x3, x22, #D_TSD
        ldr     x4, [x20, #HP_WG]
        sub     x4, x4, #1
        ldr     x9, [x20, #HP_MERGE]
        orr     x4, x4, x9, lsl #31
        ldr     x5, [x20, #HP_KWGS]
        ldr     x6, [x20, #HP_TASK]
        bl      disp_emit
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// uint64 kq_check(void) -> 1 if the guard words after the output are
// untouched and the output matches expect=FILE (or there is none): the
// first show words; "kq: output matches FILE (N words)", or "kq: D of N
// words differ" and up to KQ_DIFF_SHOWN lines "word I: got 0x.. expected
// 0x.."; then the guard words, as hello reports them
kq_check:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, kq_buf
        ldr     x19, [x19, #(KQ_OUT * KB_SZ + KB_CPU)]
        ADR_L   x20, hp
        ldr     x0, [x20, #HP_SHOW]
        mov     x1, x19
        bl      kq_print_words
        mov     x25, #1                 // all good so far
        ldr     x21, [x20, #HP_KEXP]
        cbz     x21, 5f
        mov     x0, x21
        bl      sys_open_ro
        tbnz    x0, #63, 7f
        mov     x22, x0
        bl      sys_fstat_size
        mov     x23, x0
        ldr     x9, [x20, #HP_KOUT]
        cmp     x23, x9
        b.ne    6f
        mov     x0, x23
        mov     x1, x22
        bl      sys_mmap_file
        mov     x24, x0
        mov     x0, x22
        bl      sys_close
        cmn     x24, #4095
        b.hs    7f
        mov     x22, #0                 // word
        mov     x26, #0                 // the words that differ
1:      cmp     x22, x23, lsr #2
        b.hs    2f
        ldr     w9, [x19, x22, lsl #2]
        ldr     w10, [x24, x22, lsl #2]
        cmp     w9, w10
        b.eq    11f
        add     x26, x26, #1
11:     add     x22, x22, #1
        b       1b
2:      cbz     x26, 3f
        bl      put_pre                 // kq: D of N words differ
        mov     x0, #1
        mov     x1, x26
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_k_of
        bl      write_cstr
        mov     x0, #1
        lsr     x1, x23, #2
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_k_differ
        bl      write_cstr
        mov     x22, #0                 // the first ones
        mov     x26, #0
21:     cmp     x22, x23, lsr #2
        b.hs    22f
        cmp     x26, #KQ_DIFF_SHOWN
        b.hs    22f
        ldr     w1, [x19, x22, lsl #2]
        ldr     w2, [x24, x22, lsl #2]
        cmp     w1, w2
        b.eq    23f
        add     x26, x26, #1
        mov     x0, x22
        bl      kq_print_diff
23:     add     x22, x22, #1
        b       21b
22:     mov     x25, #0
        b       4f
3:      bl      put_pre                 // kq: output matches FILE (N words)
        mov     x0, #1
        ADR_L   x1, s_k_match
        bl      write_cstr
        mov     x0, #1
        mov     x1, x21
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_k_match2
        bl      write_cstr
        mov     x0, #1
        lsr     x1, x23, #2
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_k_match3
        bl      write_cstr
4:      mov     x0, x24
        mov     x1, x23
        bl      sys_munmap
        b       5f
6:      mov     x0, x22
        bl      sys_close
        mov     x0, #2
        ADR_L   x1, s_k_expsize
        bl      write_cstr
        mov     x25, #0
        b       5f
7:      mov     x0, #2
        ADR_L   x1, s_k_expbad
        bl      write_cstr
        mov     x25, #0
5:      ldr     x9, [x20, #HP_KOUT]     // the guard words after the output
        lsr     x9, x9, #2
        add     x10, x9, #GUARD_WORDS
        ldr     w12, =POISON
        mov     x11, #1
8:      cmp     x9, x10
        b.hs    81f
        ldr     w13, [x19, x9, lsl #2]
        cmp     w13, w12
        csel    x11, x11, xzr, eq
        add     x9, x9, #1
        b       8b
81:     and     x25, x25, x11
        mov     x22, x11
        bl      put_pre
        mov     x0, #1
        ADR_L   x1, s_k_guard
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_k_untouched
        ADR_L   x2, s_k_touched
        cmp     x22, #0
        csel    x1, x1, x2, ne
        bl      write_cstr
        mov     x0, x25
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// void kq_print_diff(uint64 word x0, uint32 got w1, uint32 expected w2):
// "word I: got 0x.. expected 0x.."
kq_print_diff:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     w20, w1
        mov     w21, w2
        mov     x0, #1
        ADR_L   x1, s_k_word
        bl      write_cstr
        mov     x0, #1
        mov     x1, x19
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_k_got
        bl      write_cstr
        mov     x0, #1
        mov     w1, w20
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_k_want
        bl      write_cstr
        mov     x0, #1
        mov     w1, w21
        mov     x2, #8
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void kq_print_words(uint64 n x0, const uint32 *p x1): "out 0xI: w w w w"
// lines of the first n words
kq_print_words:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, #0
1:      cmp     x21, x19
        b.hs    3f
        tst     x21, #3
        b.ne    2f
        cbz     x21, 11f
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
11:     mov     x0, #1
        ADR_L   x1, s_h_out_row
        bl      write_cstr
        mov     x0, #1
        mov     x1, x21
        mov     x2, #4
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_colon
        bl      write_cstr
2:      mov     x0, #1
        ADR_L   x1, s_space
        bl      write_cstr
        mov     x0, #1
        ldr     w1, [x20, x21, lsl #2]
        mov     x2, #8
        bl      gpu_write_hex
        add     x21, x21, #1
        b       1b
3:      cbz     x19, 4f
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
4:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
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
        mov     x0, #1
        ADR_L   x1, s_d_import
        bl      write_cstr
        ldr     x0, =FAKE_ALIAS
        mov     x1, #(64 << 20)
        bl      import_check_build
        bl      gpu_cs_tail
        bl      gpu_cs_dump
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

        .include "gpudq.s"              // "dq"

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
        .quad s_key_task, HP_TASK, 0, TASK_INCR_MAX, 0
        .quad s_key_repeat, HP_REPEAT, 1, HELLO_REPEAT_MAX, 0
        .quad 0, 0, 0, 0, 0
// kq's numeric keys, the same way
kq_keys:
        .quad s_key_wgs, HP_KWGS, 1, 0xffff, 0
        .quad s_key_out, HP_KOUT, 4, GPU_ALLOC_LIMIT, 0
        .quad s_key_wg, HP_WG, 1, 1024, 0
        .quad s_key_regs, HP_REGS, 32, 64, 0
        .quad s_key_preload, HP_PRELOAD, 0, 0xffff, 0
        .quad s_key_merge, HP_MERGE, 0, 1, 0
        .quad s_key_cached, HP_CACHED, 0, 1, 0
        .quad s_key_show, HP_SHOW, 0, 4096, 0
        .quad s_key_task, HP_TASK, 0, TASK_INCR_MAX, 0
        .quad s_key_repeat, HP_REPEAT, 1, HELLO_REPEAT_MAX, 0
        .quad 0, 0, 0, 0, 0
// kq_print_params: label, offset in hp, decimal
kq_params:
        .quad s_k_p_wgs, HP_KWGS, 1
        .quad s_k_p_wg, HP_WG, 1
        .quad s_k_p_regs, HP_REGS, 1
        .quad s_k_p_preload, HP_PRELOAD, 0
        .quad s_k_p_merge, HP_MERGE, 1
        .quad s_k_p_task, HP_TASK, 1
        .quad s_k_p_repeat, HP_REPEAT, 1
        .quad s_k_p_cached, HP_CACHED, 1
        .quad s_k_p_out, HP_KOUT, 1
        .quad 0, 0, 0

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
                .ascii "               [u3=V] [in=BYTES] [save=PATH] [task=K]\n"
                .ascii "               [repeat=R]\n"
                .ascii "       gputest [--dev PATH] import MB [REPS] [rdonly=0|1] [thp=0|1]\n"
                .ascii "       gputest [--dev PATH] kq SHADER.bin wgs=N out=BYTES [in0=FILE .. in7=FILE]\n"
                .ascii "               [fau=E,E,..] [expect=FILE] [save=PATH] [regs=32|64] [wg=W]\n"
                .ascii "               [preload=MASK] [merge=0|1] [task=K] [repeat=R] [cached=0|1]\n"
                .ascii "               [show=K]\n"
                .ascii "       gputest [--dev PATH] dq DQ.bin TILE.bin [q5k=0|1] [k=K] [m=M] [mb=MB]\n"
                .ascii "               [experts=E] [slots=S] [reps=R] [burst=B] [tokens=T] [check=C]\n"
                .ascii "               [tiles=0|1] [task=K] [seed=N] [gpu=0|1] [thp=0|1] [rand=0|1]\n"
                .ascii "               [show=0|1] [dry=0|1] [save=PREFIX]\n"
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
s_h_task:       .asciz "hello: task increment (0: Mesa's rule) "
s_h_repeat:     .asciz "hello: dispatches "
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
s_h_where:      .asciz "code at "
s_h_desc:       .asciz ", descriptors at "
s_h_out:        .asciz ", output at "
s_h_time:       .asciz "submit to wake-up: "
s_h_run:        .asciz "run "
s_h_gpu:        .asciz "GPU: "
s_h_us_ticks:   .asciz " us ("
s_h_ticks_cyc:  .asciz " ticks), "
s_h_cycles:     .asciz " cycles, "
s_h_mhz:        .asciz " MHz\n"
s_h_mhz_na:     .asciz "MHz n/a\n"
s_h_cc_off:     .asciz "the cycle counter is not running\n"
s_h_ts_none:    .asciz "timestamps not written\n"
s_h_cntfrq:     .asciz "GPU timestamps counted at CNTFRQ_EL0 = "
s_h_hz:         .asciz " Hz\n"
s_h_freq:       .asciz "GPU clock (devfreq) "
s_h_before:     .asciz "before: "
s_h_after:      .asciz "after: "
s_h_freq_none:  .asciz "not readable\n"
s_h_rule:       .asciz "task increment by Mesa's rule: "
s_h_rule_t:     .asciz " (max threads "
s_h_rule_r:     .asciz ", registers per core "
s_h_rule_q:     .asciz ", task slots "
s_h_rule_c:     .asciz ", cores "
s_h_rule_end:   .asciz ")\n"
s_freq_path:    .asciz "/sys/class/devfreq/fb000000.gpu/cur_freq"
s_key_task:     .asciz "task"
s_key_repeat:   .asciz "repeat"
s_h_out_row:    .asciz "out "
s_h_match:      .asciz "hello: words equal to their index: "
s_h_untouched:  .asciz "hello: words untouched (0xdeadbeef): "
s_h_other:      .asciz "hello: other words: "
s_h_guard_ok:   .asciz "hello: guard words after the threads: untouched\n"
s_h_guard_bad:  .asciz "hello: guard words after the threads: WRITTEN\n"
s_d_cs:         .asciz "cs job 0:\n"
s_d_hello:      .asciz "hello (defaults):\n"
s_d_desc:       .asciz "hello descriptors:\n"
s_d_import:     .asciz "import check (64 MiB at a fake alias):\n"
s_cmd_import:   .asciz "import"
s_cmd_kq:       .asciz "kq"
s_cmd_dq:       .asciz "dq"
s_key_wgs:      .asciz "wgs"
s_key_out:      .asciz "out"
s_key_fau:      .asciz "fau"
s_key_expect:   .asciz "expect"
s_k_out:        .asciz "out"
s_k_fau_bad:    .asciz "gputest: kq: fau= takes up to 16 entries: out or in0..in7 (given) with +OFFSET, or numbers\n"
s_k_in_bad:     .asciz "gputest: kq: cannot open, or empty: "
s_k_toobig:     .asciz "gputest: kq: GPU memory in all above 64 MiB\n"
s_k_short:      .asciz "gputest: kq: short read of an input file\n"
s_k_p_wgs:      .asciz "kq: workgroups "
s_k_p_out:      .asciz "kq: output bytes "
s_k_p_wg:       .asciz "kq: wg "
s_k_p_regs:     .asciz "kq: regs "
s_k_p_preload:  .asciz "kq: preload "
s_k_p_merge:    .asciz "kq: merge "
s_k_p_task:     .asciz "kq: task increment (0: Mesa's rule) "
s_k_p_repeat:   .asciz "kq: dispatches "
s_k_p_cached:   .asciz "kq: cached "
s_k_gpu_bytes:  .asciz "kq: GPU memory in all "
s_k_fau:        .asciz "kq: fau "
s_k_expbad:     .asciz "gputest: kq: expect file: cannot open or map it\n"
s_k_expsize:    .asciz "gputest: kq: the expect file's size is not out's\n"
s_k_match:      .asciz "output matches "
s_k_match2:     .asciz " ("
s_k_match3:     .asciz " words)\n"
s_k_of:         .asciz " of "
s_k_differ:     .asciz " words differ\n"
s_k_guard:      .asciz "guard words after the output: "
s_k_untouched:  .asciz "untouched\n"
s_k_touched:    .asciz "TOUCHED\n"
s_k_word:       .asciz "word "
s_k_got:        .asciz ": got "
s_k_want:       .asciz " expected "
s_k_saved:      .asciz "output saved to "
s_k_save_fail:  .asciz "kq: save=PATH (open)"
s_key_rdonly:   .asciz "rdonly"
s_key_thp:      .asciz "thp"
s_colon_sp:     .asciz ": "
s_i_ms:         .asciz " ms\n"
s_i_ms_eq:      .asciz " ms = "
s_i_gbs_nl:     .asciz " GB/s\n"
s_i_ms_gib:     .asciz " ms per GiB\n"
s_i_src:        .asciz "import: source "
s_i_src_4k:     .asciz " MiB anonymous, 4 KiB pages (MADV_NOHUGEPAGE), filled in "
s_i_src_thp:    .asciz " MiB anonymous, huge pages asked (MADV_HUGEPAGE), filled in "
s_i_src_ro:     .asciz " ms, read-only "
s_i_src_mmap:   .asciz "import: mmap of the source"
s_i_madvise:    .asciz "import: madvise failed (no transparent huge pages?), going on\n"
s_i_mprotect:   .asciz "import: mprotect of the source to read-only"
s_i_ring:       .asciz "copy: 64 MiB CPU-cached kbase buffer, flags "
s_i_copy:       .asciz "copy: "
s_i_copy2:      .asciz " MiB into it in pieces of up to 4 MiB, one thread: copy "
s_i_clean:      .asciz " GB/s, cache clean "
s_i_both:       .asciz " GB/s, both "
s_i_copy_bad:   .asciz "copy: the ring does not hold what was copied\n"
s_i_size:       .asciz "import: the kernel's size of it is not the source's\n"
s_i_rep:        .asciz "import rep "
s_i_per_gib:    .asciz " per GiB: "
s_i_words:      .asciz "  the check read "
s_i_words2:     .asciz " of 64 words right, the check again "
s_i_words3:     .asciz "\n"
s_i_mean:       .asciz "import: mean of "
s_i_mean2:      .asciz " reps: "
s_i_mean_gib:   .asciz "import: mean per GiB: "
s_i_cycle:      .asciz "import: visible and back (import, mmap, map, unmap, free): "
s_i_pinned:     .asciz "import: kept pinned, map again and unmap again: "
s_ph_import:    .asciz "import "
s_ph_mmap:      .asciz ", mmap "
s_ph_map:       .asciz ", map (pin) "
s_ph_check:     .asciz ", check "
s_ph_unmap:     .asciz ", unmap "
s_ph_map2:      .asciz ", map again "
s_ph_check2:    .asciz ", check again "
s_ph_unmap2:    .asciz ", unmap again "
s_ph_free:      .asciz ", free (unpin) "
        .balign 8
phase_names:    .quad s_ph_import, s_ph_mmap, s_ph_map, s_ph_check, s_ph_unmap
                .quad s_ph_map2, s_ph_check2, s_ph_unmap2, s_ph_free
d_1e6:          .double 1000000.0
d_1024:         .double 1024.0
        .balign 16
idx0123:        .word 0, 1, 2, 3

        .bss
        .balign 8
g_cmd:          .skip 8                 // the command's name
kq_buf:         .skip KB_SZ * (KQ_INS + 1)  // in0..in7, out
kq_fau_kind:    .skip 8 * KQ_FAU_MAX
kq_fau_val:     .skip 8 * KQ_FAU_MAX
kq_nfau:        .skip 8
kq_tok:         .skip 64
g_build:        .skip 8                 // the job of hello_run (run_series)
imp_mb:         .skip 8
imp_bytes:      .skip 8
imp_src:        .skip 8
imp_t:          .skip 8 * IMP_PHASES    // the phases of a rep (ns)
imp_sum:        .skip 8 * IMP_PHASES    // their sums, then means
freq_buf:       .skip 32
        .balign 64
hp:             .skip HP_SIZE
        .balign 64
hv:             .skip HV_SIZE
        .balign 64
dump_desc:      .skip D_SIZE
        .balign 64
shader_buf:     .skip SHADER_MAX
