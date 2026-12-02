// ============================================================================
// threads.s — zero-libc clone() thread pool for the AArch64 port
//
// - Dynamic work distribution: every thread (main included) claims the next
//   chunk with an atomic LDADD, so fast A76 cores take more rows than slow
//   A55 cores instead of everyone waiting for the slowest static slice.
// - Results stay deterministic: a row (or attention head) is always computed
//   by exactly one thread with the same code, whatever thread takes it.
// - Waiting uses LDAXR + WFE: the core sleeps until another core writes the
//   watched word (or the kernel event stream ticks) instead of spinning hot.
// ============================================================================
        .include "constants.s"

        .equ JOB_KIND,    0
        .equ JOB_NCHUNKS, 4
        .equ JOB_W,       8
        .equ JOB_OUT,     16
        .equ JOB_K,       24
        .equ JOB_M,       32
        .equ JOB_ROWS,    40
        .equ JOB_STEP,    48                    // item jobs: items per claim of an A76


        .text
        .global tp_init, tp_matmul, tp_attn, tp_n_threads, g_mm_delta, tp_n_little, tp_chunk_shift, tp_batch
        .global tp_kv_base, tp_pos, tp_scale, tp_gqa
        .global tp_for, tp_for_steps, tp_pstep, tp_att_shift, tp_ab_b, tp_rows, tp_rows_pf
        .global tp_mixed

// void tp_init(uint64 n x0) — spawns n-1 workers (n clamped to [1, MAX_THREADS])
// n = 0 picks the thread count automatically: one per big core of the
// taskset mask, or one per allowed CPU when the mask has only A55 cores.
// Returns when every worker runs pinned on its CPU.
tp_init:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x20, x0
        bl      tp_build_cpu_list
        ADR_L   x1, tp_big_count
        ldr     x2, [x1]
        ADR_L   x1, tp_cpu_count
        ldr     x3, [x1]
        cbnz    x20, 4f
        cmp     x2, #0
        csel    x20, x2, x3, ne         // auto: big cores, else all allowed
4:      cmp     x20, #1
        mov     x1, #1
        csel    x20, x20, x1, ge
        cmp     x20, #MAX_THREADS
        mov     x1, #MAX_THREADS
        csel    x20, x20, x1, le
        ADR_L   x1, tp_n_threads
        str     x20, [x1]
        // Rows per work chunk (2^shift) and whether chunks are made equal
        // across the threads (tp_rows), for decode and for the prefill items:
        // - A55 only: equal chunks of up to 256 rows, which stream memory
        //   better in long runs (+23..27% on 4x A55 against 16 rows);
        // - A76 and A55 together: 16 rows, claimed freely, so the A76 take
        //   more; prefill matrix items of 8 rows, of which an A55 claims one
        //   and an A76 PF_STEP_MIX (tp_for_steps);
        // - A76 only: 16 rows on one thread, and on four for decode (32 rows
        //   for the prefill items, +1%); on two, equal chunks of up to 256
        //   rows for decode and prefill; on three, 32 rows for decode and
        //   equal chunks of up to 256 for prefill. With 16-row chunks, two
        //   A76 decoded 16% slower (results/a76-chunks.txt).
        // --chunk-shift n sets 2^n rows everywhere.
        mov     x8, #1                  // items per A76 claim in prefill matrices
        ADR_L   x1, tp_chunk_shift
        ldr     x4, [x1]
        cbz     x4, 6f
        ADR_L   x1, tp_pchunk_shift
        str     x4, [x1]
        b       5f
6:      mov     x4, #CH_SHIFT           // decode shift, equal, prefill shift, equal
        mov     x5, #0
        mov     x6, #CH_SHIFT
        mov     x7, #0
        cbnz    x2, 7f
        mov     x4, #CH_SHIFT_LITTLE    // A55 only
        mov     x5, #1
        mov     x6, #CH_SHIFT_LITTLE
        mov     x7, #1
        b       8f
7:      cmp     x20, x2
        b.ls    70f
        mov     x6, #PF_SHIFT_MIX       // some threads on A55: they take prefill
        mov     x8, #PF_STEP_MIX        // matrix items of 8 rows, the A76 32 rows
        b       8f
70:     cmp     x20, #2
        b.ne    71f
        mov     x4, #CH_SHIFT_2         // two A76
        mov     x5, #1
        mov     x6, #CH_SHIFT_2
        mov     x7, #1
        b       8f
71:     cmp     x20, #3
        b.ne    72f
        mov     x4, #CH_SHIFT_3         // three A76
        mov     x6, #PF_SHIFT_3
        mov     x7, #1
        b       8f
72:     cmp     x20, #4
        b.lo    8f                      // one A76
        mov     x6, #PF_SHIFT_4         // four A76
8:      ADR_L   x1, tp_chunk_shift
        str     x4, [x1]
        ADR_L   x1, tp_chunk_even
        str     x5, [x1]
        ADR_L   x1, tp_pchunk_shift
        str     x6, [x1]
        ADR_L   x1, tp_pchunk_even
        str     x7, [x1]
5:      ADR_L   x1, tp_pstep
        str     x8, [x1]
        ADR_L   x1, tp_big_count        // tokens per chunk of the batched
        ldr     x2, [x1]                // attention: the whole pass on one kind
        mov     x9, #ATT_TG_SHIFT       // of core; fewer when A76 and A55 work
        cmp     x2, #0                  // together, as a lone A55 chunk of a
        ccmp    x20, x2, #0, ne         // whole pass would hold up the A76
        mov     x4, #ATT_TG_SHIFT_MIX
        csel    x9, x4, x9, hi
        cset    x4, hi                  // 1: A76 and A55 together
        ADR_L   x1, tp_mixed
        str     x4, [x1]
        ADR_L   x1, tp_att_shift
        str     x9, [x1]
        ADR_L   x1, tp_big_count        // tokens per prefill pass (constants.s):
        ldr     x2, [x1]                // BATCH_A76 on one or four A76, BATCH_MIX
        mov     x3, #DEFAULT_BATCH      // on A76 and A55 together, else
        cbz     x2, 12f                 // DEFAULT_BATCH
        cmp     x20, x2
        mov     x4, #BATCH_MIX
        csel    x3, x4, x3, hi          // some threads on A55
        b.hi    12f
        cmp     x20, #2
        b.eq    12f
        cmp     x20, #3
        b.eq    12f
        mov     x3, #BATCH_A76
12:     ADR_L   x1, tp_batch
        str     x3, [x1]
        ADR_L   x1, tp_big_count        // kernel variant of the A76 threads: their
        ldr     x2, [x1]                // number, 1..4 (big cores come first in
        cmp     x20, x2                 // tp_cpu_list), as the GEMV prefetch
        csel    x2, x20, x2, lo         // that streams best depends on it
        mov     x3, #4
        cmp     x2, #4
        csel    x2, x2, x3, lo
        mov     x3, #1
        cmp     x2, #1
        csel    x2, x2, x3, hs
        ADR_L   x1, tp_big_variant
        str     x2, [x1]
        mov     x0, #0                  // main thread is tid 0
        bl      tp_pin_and_probe
        ADR_L   x1, tp_main_variant
        str     x0, [x1]
        mov     x19, #1                 // tid of the next worker
1:      cmp     x19, x20
        b.hs    3f
        mov     x0, #WORKER_STACK_SIZE
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    2f                      // mmap failed
        add     x1, x0, #WORKER_STACK_SIZE
        ldr     x0, =CLONE_THREAD_FLAGS
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_clone
        svc     #0
        cbz     x0, worker_main         // child: x19 = tid, sp = new stack
        cmp     x0, #0
        b.lt    2f
        // The new thread inherits the one-CPU mask of this thread, so it
        // could only start once this thread was preempted, about 20 ms into
        // the first job of the prompt. Move it to its own CPU now.
        mov     x1, x19
        bl      tp_pin
        add     x19, x19, #1
        b       1b
2:      ADR_L   x1, tp_n_threads        // run with the workers we got
        str     x19, [x1]
3:      ADR_L   x1, tp_n_threads        // wait until every worker is pinned
        ldr     x2, [x1]
        sub     w2, w2, #1
        ADR_L   x1, tp_ready
10:     ldaxr   w0, [x1]
        cmp     w0, w2
        b.hs    11f
        .ifdef NOWFE
        yield
        .else
        wfe
        .endif
        b       10b
11:     ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// Collect the CPUs this process may run on (taskset mask) into tp_cpu_list,
// big cores first: the main thread (tid 0) does all sequential work and must
// not land on a slow Cortex-A55. Each CPU is visited once to read its MIDR.
tp_build_cpu_list:
        stp     x29, x30, [sp, #-176]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x0, #0
        mov     x1, #128
        add     x2, sp, #48
        mov     x8, #SYS_sched_getaffinity
        svc     #0
        mov     x21, #0                 // big count
        mov     x22, #0                 // little count
        cmp     x0, #0
        b.le    4f
        ldr     x19, [sp, #48]          // first 64 CPUs
        mov     x20, #0
1:      cmp     x20, #64
        b.hs    3f
        lsr     x7, x19, x20
        tbz     x7, #0, 2f
        mov     x7, #1
        lsl     x7, x7, x20
        str     x7, [sp, #176 - 8]
        mov     x0, #0
        mov     x1, #8
        add     x2, sp, #176 - 8
        mov     x8, #SYS_sched_setaffinity
        svc     #0
        mrs     x0, midr_el1
        ubfx    x0, x0, #4, #12
        mov     x1, #MIDR_PART_A55
        cmp     x0, x1
        b.eq    5f
        ADR_L   x3, tp_cpu_list         // big core: append to the front list
        strb    w20, [x3, x21]
        add     x21, x21, #1
        b       2f
5:      ADR_L   x3, tp_little_tmp
        strb    w20, [x3, x22]
        add     x22, x22, #1
2:      add     x20, x20, #1
        b       1b
3:      ADR_L   x3, tp_cpu_list         // then the little cores
        ADR_L   x4, tp_little_tmp
        mov     x5, #0
6:      cmp     x5, x22
        b.hs    4f
        ldrb    w6, [x4, x5]
        add     x7, x21, x5
        strb    w6, [x3, x7]
        add     x5, x5, #1
        b       6b
4:      add     x0, x21, x22
        ADR_L   x3, tp_cpu_count
        str     x0, [x3]
        ADR_L   x3, tp_big_count
        str     x21, [x3]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #176
        ret

// void tp_pin(uint64 thread id x0 (0 = the calling thread), uint64 tid x1)
// Pins the thread to tp_cpu_list[tid % count]. Leaf; clobbers x0-x8.
tp_pin:
        sub     sp, sp, #16
        ADR_L   x3, tp_cpu_count
        ldr     x4, [x3]
        cbz     x4, 1f
        udiv    x5, x1, x4
        msub    x5, x5, x4, x1
        ADR_L   x3, tp_cpu_list
        ldrb    w6, [x3, x5]
        mov     x7, #1
        lsl     x7, x7, x6
        str     x7, [sp]
        mov     x1, #8
        mov     x2, sp
        mov     x8, #SYS_sched_setaffinity
        svc     #0
1:      add     sp, sp, #16
        ret

// uint64 tp_pin_and_probe(uint64 tid x0) -> kernel variant: 0 = A55, else the
// number of A76 threads, 1..4 (tp_big_variant), the index into gemv_kernels
// Pins the calling thread to tp_cpu_list[tid % count] and reads MIDR_EL1
// (Linux emulates the read for EL0 and returns the current core's value).
tp_pin_and_probe:
        stp     x29, x30, [sp, #-16]!
        mov     x1, x0
        mov     x0, #0                  // this thread
        bl      tp_pin
        ldp     x29, x30, [sp], #16
        mrs     x0, midr_el1
        ubfx    x0, x0, #4, #12         // part number
        mov     x1, #MIDR_PART_A55
        cmp     x0, x1
        mov     x0, #0
        b.eq    3f
        ADR_L   x3, tp_big_variant
        ldr     x0, [x3]
        b       2f
3:      ADR_L   x3, tp_n_little         // count A55 threads for the stats line
        mov     x4, #1
        ldadd   x4, x5, [x3]
2:      ret

// Worker: wait for a new generation, run chunks, report done, repeat.
worker_main:
        mov     x0, x19
        bl      tp_pin_and_probe
        mov     x23, x0                 // kernel variant of this core
        ADR_L   x1, tp_ready            // pinned: tp_init may return
        mov     w2, #1
        ldaddal w2, w3, [x1]
        sev
        mov     w20, #0                 // last seen generation
        ADR_L   x21, tp_gen
        ADR_L   x22, tp_done
1:      ldaxr   w0, [x21]
        cmp     w0, w20
        b.ne    2f
        .ifdef NOWFE
        yield
        .else
        wfe
        .endif
        b       1b
2:      mov     w20, w0
        mov     x0, x23
        bl      tp_run_chunks
        mov     w1, #1
        ldaddal w1, w2, [x22]           // done += 1 (release our results)
        sev
        b       1b

// Claim and run chunks of the current job until none are left.
tp_run_chunks:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x21, x0                 // kernel variant
        ADR_L   x19, tp_job
        ADR_L   x20, tp_next
        mov     w22, #1                 // chunks per claim: one, or JOB_STEP
        ldr     w7, [x19, #JOB_KIND]    // items of an item job on an A76
        cmp     w7, #4
        b.ne    1f
        cbz     x21, 1f
        ldr     w22, [x19, #JOB_STEP]
1:      ldadd   w22, w2, [x20]          // chunk index
        ldr     w3, [x19, #JOB_NCHUNKS]
        cmp     w2, w3
        b.hs    9f
        ldr     w7, [x19, #JOB_KIND]
        cmp     w7, #1
        b.eq    2f
        cmp     w7, #4
        b.eq    7f
        // matmul rows [c * rows, min((c + 1) * rows, M))
        ldr     x5, [x19, #JOB_ROWS]
        mul     x3, x2, x5              // r0
        add     x4, x3, x5
        ldr     x6, [x19, #JOB_M]
        cmp     x4, x6
        csel    x4, x4, x6, lo
        ldr     x0, [x19, #JOB_W]
        ldr     x1, [x19, #JOB_OUT]
        ldr     x2, [x19, #JOB_K]
        cmp     w7, #2
        b.eq    3f
        bl      matmul_q8_0_range
        b       1b
3:      ADR_L   x9, gemv_kernels        // the kernel variant of this core
        ldr     x9, [x9, x21, lsl #3]
        blr     x9
        b       1b
2:      mov     x0, x2                  // attention head
        bl      gqa_attn_head
        b       1b
7:      mov     x0, x2                  // item job: fn(i, kernel variant, n)
        sub     w3, w3, w2              // for items i .. i + n - 1,
        cmp     w3, w22                 // n = min(claim, items left)
        csel    w2, w3, w22, lo
        mov     x1, x21
        ldr     x9, [x19, #JOB_W]
        blr     x9
        b       1b
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// Publish the job in tp_job, run chunks on this thread, wait for workers.
tp_dispatch:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x0, tp_next
        str     wzr, [x0]
        ADR_L   x0, tp_done
        str     wzr, [x0]
        ADR_L   x0, tp_gen
        ldr     w1, [x0]
        add     w1, w1, #1
        stlr    w1, [x0]                // release job + counters, wakes waiters
        sev
        ADR_L   x0, tp_main_variant
        ldr     x0, [x0]
        bl      tp_run_chunks
        ADR_L   x1, tp_n_threads
        ldr     x19, [x1]
        sub     w19, w19, #1            // workers to wait for
        ADR_L   x1, tp_done
1:      ldaxr   w0, [x1]
        cmp     w0, w19
        b.eq    2f
        .ifdef NOWFE
        yield
        .else
        wfe
        .endif
        b       1b
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void tp_matmul(const void *W x0, const float *x x1, float *out x2, uint64 M x3, uint64 K x4)
tp_matmul:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x2
        mov     x21, x3
        mov     x22, x4
        mov     x0, x1
        mov     x1, x4
        bl      quantize_x_q8_0         // once, shared by all threads
        ADR_L   x0, tp_n_threads
        ldr     x0, [x0]
        cmp     x0, #1
        b.gt    1f
        mov     x0, x19                 // single thread: whole matrix
        mov     x1, x20
        mov     x2, x22
        mov     x3, #0
        mov     x4, x21
        ADR_L   x5, g_mm_delta
        ldr     x5, [x5]
        cbz     x5, 3f
        add     x0, x0, x5              // repacked copy of the same matrix
        ADR_L   x6, tp_main_variant
        ldr     x6, [x6]
        ADR_L   x7, gemv_kernels
        ldr     x7, [x7, x6, lsl #3]
        blr     x7
        b       2f
3:      bl      matmul_q8_0_range
        b       2f
1:      ADR_L   x0, tp_job
        ADR_L   x5, g_mm_delta
        ldr     x5, [x5]
        mov     w1, #0
        cbz     x5, 4f
        add     x19, x19, x5
        mov     w1, #2                  // 4x4 kernel on the repacked weights
4:      str     w1, [x0, #JOB_KIND]
        str     x19, [x0, #JOB_W]
        str     x20, [x0, #JOB_OUT]
        str     x22, [x0, #JOB_K]
        str     x21, [x0, #JOB_M]
        mov     x0, x21
        bl      tp_rows
        ADR_L   x2, tp_job
        str     x0, [x2, #JOB_ROWS]
        str     w1, [x2, #JOB_NCHUNKS]
        bl      tp_dispatch
2:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// tp_rows(M x0) -> rows per work chunk x0, chunks x1 of an M-row matrix for
// decode (tp_rows_pf: for the prefill items). 2^shift rows, or with equal
// chunks (tp_init): the fewest rounds of n chunks of at most 2^shift rows
// that cover M, chunks as equal as whole 4-row groups allow. M = 1536 on 4
// threads: 8 chunks of 192 rows instead of 6 of 256, of which two threads
// would run a second one while the others wait. Leaf; clobbers x9-x12.
tp_rows:
        ADR_L   x9, tp_chunk_shift
        ldr     x9, [x9]
        ADR_L   x10, tp_chunk_even
        ldr     x10, [x10]
        b       3f
tp_rows_pf:
        ADR_L   x9, tp_pchunk_shift
        ldr     x9, [x9]
        ADR_L   x10, tp_pchunk_even
        ldr     x10, [x10]
3:      cbnz    x10, 1f
        mov     x10, #1
        lsl     x10, x10, x9            // rows
        b       2f
1:      ADR_L   x10, tp_n_threads
        ldr     x10, [x10]
        lsl     x11, x10, x9            // rows of one round at most
        add     x12, x0, x11
        sub     x12, x12, #1
        udiv    x12, x12, x11           // rounds
        mul     x12, x12, x10           // chunks
        add     x10, x0, x12
        sub     x10, x10, #1
        udiv    x10, x10, x12           // ceil(M / chunks)
        add     x10, x10, #3
        and     x10, x10, #~3           // whole 4-row groups
2:      add     x1, x0, x10
        sub     x1, x1, #1
        udiv    x1, x1, x10             // chunks = ceil(M / rows)
        mov     x0, x10
        ret

// void tp_attn(uint64 n_heads x0) — attention params are in tp_kv_base/tp_pos/tp_scale/tp_gqa
tp_attn:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        ADR_L   x0, tp_n_threads
        ldr     x0, [x0]
        cmp     x0, #1
        b.gt    2f
        str     x20, [sp, #24]
        mov     x20, #0
1:      cmp     x20, x19
        b.hs    3f
        mov     x0, x20
        bl      gqa_attn_head
        add     x20, x20, #1
        b       1b
3:      ldr     x20, [sp, #24]
        b       4f
2:      ADR_L   x0, tp_job
        mov     w1, #1
        str     w1, [x0, #JOB_KIND]
        str     w19, [x0, #JOB_NCHUNKS]
        bl      tp_dispatch
4:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void tp_for(void (*fn)(uint64 i, uint64 variant, uint64 n) x0, uint64 n x1)
// fn(i, variant, 1) for every i < n, claimed dynamically by the pool; variant
// is the kernel variant of the calling thread (0 = A55, else the A76 kernel).
// fn keeps x19-x28 like any AAPCS64 callee. Every job of the batched prefill
// is such an item job (transformer.s).
// tp_for_steps(fn x0, n x1, step x2): an A76 claims step items at once and
// gets one call fn(i, variant, items) for them; an A55 claims one. Its last
// item before the end of a job then takes about as long as an A76 claim.
tp_for:
        mov     x2, #1
tp_for_steps:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        ADR_L   x0, tp_n_threads
        ldr     x0, [x0]
        cmp     x0, #1
        b.gt    2f
        mov     x21, #0
1:      cmp     x21, x20
        b.hs    3f
        mov     x0, x21
        ADR_L   x1, tp_main_variant
        ldr     x1, [x1]
        mov     x2, #1
        blr     x19
        add     x21, x21, #1
        b       1b
2:      ADR_L   x0, tp_job
        mov     w1, #4
        str     w1, [x0, #JOB_KIND]
        str     w20, [x0, #JOB_NCHUNKS]
        str     x19, [x0, #JOB_W]
        str     w2, [x0, #JOB_STEP]
        bl      tp_dispatch
3:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

        .section .rodata
        .balign 8
gemv_kernels:                           // by kernel variant: A55, then 1, 2, 3, 4+ A76 threads
        .quad   matmul_q8_0_4x4_a55, matmul_q8_0_4x4_pf1, matmul_q8_0_4x4_pf2
        .quad   matmul_q8_0_4x4_pf3, matmul_q8_0_4x4_pf
        .global batch_kernels
batch_kernels:                          // the same for the batched prefill GEMM
        .quad   matmul_q8_0_4x4b_a55, matmul_q8_0_4x4b_pf1, matmul_q8_0_4x4b_pf2
        .quad   matmul_q8_0_4x4b_pf3, matmul_q8_0_4x4b_pf

        .bss
        .balign 64
tp_n_threads: .skip 8
        .balign 64
tp_gen:     .skip 4
        .balign 64
tp_done:    .skip 4
        .balign 64
tp_next:    .skip 4
        .balign 64
tp_job:     .skip 64
tp_kv_base: .skip 8
tp_pos:     .skip 8
tp_scale:   .skip 4
tp_gqa:     .skip 4
tp_ab_b:    .skip 8                     // tokens of the batched prefill pass
        .balign 8
g_mm_delta: .skip 8                     // repacked_base - mmap_base (0 = row kernel)
tp_main_variant: .skip 8
tp_big_variant: .skip 8                 // kernel variant of the A76 threads
tp_cpu_count: .skip 8
tp_big_count: .skip 8
tp_chunk_shift: .skip 8                 // log2(rows per chunk); 0 = choose in tp_init
tp_chunk_even: .skip 8                  // 1: equal chunks of up to 2^shift rows (tp_rows)
tp_pchunk_shift: .skip 8                // the same for the prefill items
tp_pchunk_even: .skip 8
tp_n_little: .skip 8
tp_mixed:   .skip 8                     // 1: the threads run on A76 and A55 together
tp_cpu_list: .skip 64
tp_little_tmp: .skip 64
        .balign 8
tp_ready:   .skip 8                     // workers pinned and waiting (tp_init)
tp_batch:   .skip 8                     // tokens per prefill pass for this core set
tp_pstep:   .skip 8                     // items per A76 claim of a prefill matrix job
tp_att_shift: .skip 8                   // 2^n tokens per chunk of the batched attention
