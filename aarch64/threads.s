// ============================================================================
// threads.s — zero-libc clone() thread pool for the AArch64 port
//
// - Dynamic work distribution: every thread (main included) claims the next
//   chunks with an atomic compare-and-swap on tp_claim, so fast A76 cores take
//   more rows than slow A55 cores instead of everyone waiting for the slowest
//   static slice. tp_claim holds the next item (bits 0-31), the item count of
//   the job (32-55) and the items an A76 takes per claim (56-62), so a claim
//   reads them in one atomic access. Bit 63: the side threads may claim too.
// - A job ends when its items are done: each thread adds the items it ran to
//   a total in its own cache line (store-release), and the main thread waits
//   until the totals add up to the items of all jobs so far. A worker that has
//   not run since the job was published holds nothing up. A claim that lands
//   after the next job is published belongs to that job, whose parameters were
//   stored before tp_claim and stay until its items are done.
// - Results stay deterministic: a row (or attention head) is always computed
//   by exactly one thread with the same code, whatever thread takes it.
// - Workers wait for a job with LDAXR + WFE on tp_gen: the core sleeps until
//   another core writes the word (or the kernel event stream ticks, every
//   100 us). The main thread waits for the totals in WFE, woken by the SEV a
//   worker sends once its total is visible (DSB ISH first). After a bound
//   (long while there are fewer threads than CPUs in the mask, counted while
//   the thread runs; short otherwise) a thread sleeps on a futex instead, so
//   that a thread of another process can use the core: workers on tp_gen, the
//   main thread on tp_main_sleep. Each side makes its write, a barrier, then
//   reads the other side's word (Dekker).
// - Side threads (tp_side_init): one on each A55 that a pool on the A76
//   leaves. They are not of the pool, whose jobs would end with an A55's last
//   item. They do what tp_side_bg gives them (npu.s: the weights the NPU
//   needs next), help with the jobs open to them (tp_for_side: many items
//   that need the cores more than the memory) an item at a time, but with
//   none of the last ones, and sleep on a generation of their own (tp_sgen),
//   which those jobs and tp_side_kick raise.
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

        // Wait bounds in microseconds: a worker waiting for a job, the main
        // thread waiting for other threads' items. FAST: fewer threads than
        // CPUs in the mask, time while the thread runs (a step between two
        // checks longer than DESCHED_US means it did not run); BUSY: as many
        // threads as CPUs or more, wall-clock time.
        .ifndef WORKER_SPIN_FAST_US
        .equ WORKER_SPIN_FAST_US, 1000
        .endif
        .ifndef MAIN_SPIN_FAST_US
        .equ MAIN_SPIN_FAST_US,   2000
        .endif
        .ifndef WORKER_SPIN_BUSY_US
        .equ WORKER_SPIN_BUSY_US, 100
        .endif
        .ifndef MAIN_SPIN_BUSY_US
        .equ MAIN_SPIN_BUSY_US,   300
        .endif
        .ifndef DESCHED_US
        .equ DESCHED_US,          1000          // WFE returns every 100 us (event stream)
        .endif

        // x0 = items finished by all threads so far (clobbers x9-x11)
        .macro SUM_DONE
        ADR_L   x9, tp_done_arr
        ADR_L   x10, tp_n_sum
        ldr     x10, [x10]
        mov     x0, #0
91:     ldr     x11, [x9], #64
        add     x0, x0, x11
        subs    x10, x10, #1
        b.ne    91b
        .endm


        .text
        .global tp_init, tp_matmul, tp_attn, tp_n_threads, g_mm_delta, tp_n_little, tp_chunk_shift, tp_batch
        .global tp_big_count
        .global tp_kv_base, tp_pos, tp_scale, tp_gqa
        .global tp_for, tp_for_steps, tp_pstep, tp_att_shift, tp_ab_b, tp_rows, tp_rows_pf
        .global tp_mixed, tp_main_variant, g_ktab, gemv_kernels, tp_little_off
        .global tp_pin, tp_cpu_list, tp_cpu_count       // gpux.s: the GPU thread
        .global tp_side_init, tp_for_side, tp_side_kick, tp_n_side, tp_side_bg, tp_n_sum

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
        mov     x3, #DEFAULT_BATCH      // on A76 and A55 together, BATCH_Q4 on
        cbz     x2, 12f                 // A76 alone with Q4_0 or Q4_K gate/up
        cmp     x20, x2                 // weights, else DEFAULT_BATCH (the
        mov     x4, #BATCH_MIX          // model is loaded before tp_init)
        csel    x3, x4, x3, hi          // some threads on A55
        b.hi    12f
        ADR_L   x1, g_wt
        ldr     w1, [x1, #16]           // weight type of gate (projection 4)
        cmp     w1, #0                  // Q4_0 or Q4_K
        mov     x3, #BATCH_Q4
        b.ne    12f
        mov     x3, #DEFAULT_BATCH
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
3:      ADR_L   x1, tp_n_threads
        ldr     x2, [x1]
        ADR_L   x1, tp_n_sum            // (tp_side_init adds the side threads)
        str     x2, [x1]
        mrs     x2, cntfrq_el0          // wait bounds in counter ticks, by the
        mov     x3, #16960              // threads we got (workers read them at
        movk    x3, #15, lsl #16        // every check; until then they wait in
        udiv    x2, x2, x3              // WFE); 1,000,000: ticks per us
        cmp     x2, #1
        csinc   x2, x2, xzr, hs         // at least 1
        ADR_L   x1, tp_n_threads
        ldr     x6, [x1]
        ADR_L   x1, tp_cpu_count
        ldr     x3, [x1]
        cmp     x6, x3
        b.hs    13f
        mov     x3, #WORKER_SPIN_FAST_US
        mul     x3, x3, x2
        mov     x4, #MAIN_SPIN_FAST_US
        mul     x4, x4, x2
        mov     x5, #DESCHED_US
        mul     x5, x5, x2
        b       14f
13:     mov     x3, #WORKER_SPIN_BUSY_US
        mul     x3, x3, x2
        mov     x4, #MAIN_SPIN_BUSY_US
        mul     x4, x4, x2
        mov     x5, #-1                 // every step counts
14:     ADR_L   x1, tp_desched
        str     x5, [x1]
        ADR_L   x1, tp_spin_main
        str     x4, [x1]
        ADR_L   x1, tp_spin_worker
        str     x3, [x1]
        ADR_L   x1, tp_n_threads        // wait until every worker is pinned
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

// Worker: wait for a new generation, run chunks, repeat. The wait is LDAXR +
// WFE up to the bound, then a futex sleep on tp_gen.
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
        ADR_L   x22, tp_done_arr
        add     x22, x22, x19, lsl #6   // this worker's total
        ADR_L   x26, tp_waiters
1:      mrs     x24, cntvct_el0         // counter at the last check
        mov     x25, #0                 // ticks waited
2:      ldaxr   w0, [x21]
        cmp     w0, w20
        b.ne    5f
        .ifdef NOWFE
        yield
        .else
        wfe
        .endif
        mrs     x1, cntvct_el0
        sub     x2, x1, x24
        mov     x24, x1
        ADR_L   x3, tp_desched
        ldr     x3, [x3]
        cmp     x2, x3
        b.hs    2b                      // did not run meanwhile: not waiting time
        add     x25, x25, x2
        ADR_L   x3, tp_spin_worker
        ldr     x3, [x3]
        cmp     x25, x3
        b.lo    2b
        mov     w1, #1
        ldaddal w1, w2, [x26]           // waiters += 1
        dmb     ish                     // before the read of tp_gen
        ldr     w0, [x21]
        cmp     w0, w20
        b.ne    4f
        mov     x0, x21
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w20
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
4:      mov     w1, #-1
        ldaddal w1, w2, [x26]
        b       1b
5:      mov     w20, w0
        mov     x0, x23
        mov     x1, x22
        bl      tp_run_chunks
        b       1b

// tp_run_chunks(kernel variant x0, this thread's total x1): claim chunks of
// the current job until none are left, then add the number run to the total
// (store-release) and wake the main thread if it sleeps. All claims of one
// call belong to one job: it cannot end before this call adds its items.
tp_run_chunks:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x21, x0                 // kernel variant
        mov     x23, x1                 // this thread's total
        mov     x24, #0                 // items run
        cbnz    x21, 11f                // an A55 while tp_little_off: no items
        ADR_L   x9, tp_little_off       // (generation, which reads memory, on
        ldr     x9, [x9]                // the A76 alone)
        cbnz    x9, 10f
11:     ADR_L   x19, tp_job
        ADR_L   x20, tp_claim
        ldr     x2, [x20]
1:      ubfx    x3, x2, #32, #24        // item count
        mov     w4, w2                  // next item
        cmp     x4, x3
        b.hs    9f
        ubfx    x5, x2, #56, #7         // items per A76 claim
        cmp     x21, #0
        csinc   x5, x5, xzr, ne         // an A55 takes one
        sub     x6, x3, x4
        cmp     x5, x6
        csel    x5, x5, x6, lo          // n = min(claim, items left)
        add     x7, x2, x5
        mov     x8, x2
        casal   x8, x7, [x20]           // acquire: the job's parameters
        cmp     x8, x2
        mov     x2, x8
        b.ne    1b                      // another thread claimed first
        add     x24, x24, x5
        mov     x22, x5                 // items of this claim
        ldr     w7, [x19, #JOB_KIND]
        cmp     w7, #1
        b.eq    2f
        cmp     w7, #4
        b.eq    7f
        // matmul rows [c * rows, min((c + 1) * rows, M))
        ldr     x5, [x19, #JOB_ROWS]
        mul     x3, x4, x5              // r0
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
        b       8f
3:      ADR_L   x9, gemv_kernels        // the kernel variant of this core,
        ADR_L   x10, g_ktab             // in the table of the job's weight type
        ldr     x10, [x10]
        add     x9, x9, x10
        ldr     x9, [x9, x21, lsl #3]
        blr     x9
        b       8f
2:      mov     x0, x4                  // attention head
        bl      gqa_attn_head
        b       8f
7:      mov     x0, x4                  // item job: fn(i, kernel variant, n)
        mov     x1, x21                 // for items i .. i + n - 1
        mov     x2, x22
        ldr     x9, [x19, #JOB_W]
        blr     x9
8:      ldr     x2, [x20]
        b       1b
9:      cbz     x24, 10f
        ldr     x0, [x23]
        add     x0, x0, x24
        stlr    x0, [x23]               // after this thread's results
        dsb     ish                     // visible before the SEV and before
        sev                             // the read of tp_main_sleep; the SEV
                                        // wakes a main thread in WFE
        ADR_L   x1, tp_main_sleep
        ldr     w2, [x1]
        cbz     w2, 10f
        str     wzr, [x1]
        mov     x0, x1
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x8, #SYS_futex
        svc     #0
10:     ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// Publish the job in tp_job, run chunks on this thread, wait until the totals
// of all threads reach the items of all jobs so far.
tp_dispatch:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        .ifdef MOE_PROF
        mrs     x9, cntvct_el0          // tp_prof: the start of the job
        ADR_L   x10, tp_prof
        str     x9, [x10, #24]
        .endif
        ADR_L   x0, tp_job
        ldr     w1, [x0, #JOB_NCHUNKS]
        mov     x3, #1                  // items per A76 claim
        ldr     w2, [x0, #JOB_KIND]
        cmp     w2, #4
        b.ne    1f
        ldr     w3, [x0, #JOB_STEP]
        cmp     w3, #1
        csinc   w3, w3, wzr, hs         // 1 .. 127: a claim size of 0 would
        mov     w4, #127                // claim nothing for ever
        cmp     w3, w4
        csel    w3, w3, w4, ls
1:      ADR_L   x4, tp_expected
        ldr     x19, [x4]
        add     x19, x19, x1            // the totals once this job is done
        str     x19, [x4]
        lsl     x5, x3, #56
        orr     x5, x5, x1, lsl #32     // next item 0; chunk count below 2^24
        ADR_L   x22, tp_side            // open to the side threads (bit 63)?
        ldr     x22, [x22]
        cmp     x22, #0
        cset    x4, ne
        orr     x5, x5, x4, lsl #63
        ADR_L   x0, tp_claim
        stlr    x5, [x0]                // after the job's parameters
        ADR_L   x0, tp_gen
        ldr     w1, [x0]
        add     w1, w1, #1
        stlr    w1, [x0]                // wakes workers in WFE on tp_gen
        sev
        dmb     ish                     // before the read of tp_waiters
        ADR_L   x0, tp_waiters
        ldr     w1, [x0]
        cbz     w1, 2f
        ADR_L   x0, tp_gen
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #0x7fffffff
        mov     x8, #SYS_futex
        svc     #0
2:      cbz     x22, 21f
        bl      tp_side_kick
21:     ADR_L   x0, tp_main_variant
        ldr     x0, [x0]
        ADR_L   x1, tp_done_arr         // the main thread's total
        bl      tp_run_chunks
        mrs     x20, cntvct_el0         // counter at the last check
        .ifdef MOE_PROF
        ADR_L   x10, tp_prof            // the main thread's part of the job,
        ldp     x11, x12, [x10]         // the jobs
        ldr     x13, [x10, #24]
        sub     x13, x20, x13
        add     x11, x11, x13
        add     x12, x12, #1
        stp     x11, x12, [x10]
        str     x20, [x10, #24]         // the end of its part
        .endif
        mov     x21, #0                 // ticks waited
3:      SUM_DONE
        cmp     x0, x19
        b.hs    8f
        .ifdef NOWFE
        yield
        .else
        wfe                             // a worker's SEV after its total
        .endif
        mrs     x1, cntvct_el0
        sub     x2, x1, x20
        mov     x20, x1
        ADR_L   x3, tp_desched
        ldr     x3, [x3]
        cmp     x2, x3
        b.hs    3b                      // did not run meanwhile
        add     x21, x21, x2
        ADR_L   x3, tp_spin_main
        ldr     x3, [x3]
        cmp     x21, x3
        b.lo    3b
        ADR_L   x22, tp_main_sleep
4:      mov     w1, #1
        swpal   w1, w2, [x22]           // may sleep
        dmb     ish                     // before the read of the totals
        SUM_DONE
        cmp     x0, x19
        b.hs    7f
        mov     x0, x22
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     x2, #1
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
        b       4b
7:      str     wzr, [x22]
8:      dmb     ishld                   // other threads' results after their totals
        .ifdef MOE_PROF
        mrs     x9, cntvct_el0          // the wait for the other threads
        ADR_L   x10, tp_prof
        ldp     x11, x12, [x10, #16]
        sub     x9, x9, x12
        add     x11, x11, x9
        str     x11, [x10, #16]
        .endif
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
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
        ADR_L   x8, g_ktab
        ldr     x8, [x8]
        add     x7, x7, x8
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
        ADR_L   x9, tp_chunk_even       // claimed chunks (16 rows): rows of at
        ldr     x9, [x9]                // most 256 values in chunks of 64, so a
        cbnz    x9, 75f                 // claim streams more than 4 KB; matrices
        cmp     x22, #256               // of at most 512 rows in chunks of 4, so
        b.hi    76f                     // the threads finish together (Qwen4's
        mov     x0, #64                 // mixers: up 8192 x 256, down 260 x
        b       77f                     // 8192)
76:     cmp     x21, #512
        b.hi    75f
        mov     x0, #4
77:     add     x1, x21, x0             // chunks = ceil(M / rows)
        sub     x1, x1, #1
        udiv    x1, x1, x0
75:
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
        cmp     x0, #1                  // one thread, or one item: here
        ccmp    x20, #1, #0, gt
        b.hi    2f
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

// void tp_for_side(fn x0, uint64 n x1, uint64 min x2): tp_for, open to the
// side threads (variant 0): each takes an item at a time as long as min or
// more are left (min > 0; an A55 takes about as long as three or four A76
// items for one, and the job ends with its last item)
tp_for_side:
        ADR_L   x9, tp_n_side
        ldr     x9, [x9]
        cbz     x9, tp_for
        cmp     x1, x2
        b.lo    tp_for
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, tp_side
        str     x2, [x9]
        bl      tp_for
        ADR_L   x9, tp_side
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret

// void tp_side_kick(void): the side threads look for work: a new tp_sgen, and
// those asleep are woken. x0-x3, x8.
tp_side_kick:
        ADR_L   x0, tp_sgen
        ldr     w1, [x0]
        add     w1, w1, #1
        stlr    w1, [x0]
        sev
        dmb     ish                     // before the read of tp_swaiters
        ADR_L   x1, tp_swaiters
        ldr     w1, [x1]
        cbz     w1, 1f
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #0x7fffffff
        mov     x8, #SYS_futex
        svc     #0
1:      ret

// uint64 tp_side_init(int64 want x0, const uint8 *skip x1, uint64 nskip x2)
// -> x0: the side threads started: want of them (at most SIDE_MAX), or with
// want < 0 one for each A55 of the mask that the pool leaves, but for the
// nskip CPUs (indices of tp_cpu_list) in skip: those of the GPU's threads.
// None for a pool that runs on an A55 itself. After tp_init.
        .equ SIDE_MAX, 8
tp_side_init:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x19, #0                 // side threads so far
        ADR_L   x9, tp_n_threads
        ldr     x23, [x9]               // the next CPU of the list
        ADR_L   x9, tp_big_count
        ldr     x10, [x9]
        ADR_L   x9, tp_cpu_count
        ldr     x24, [x9]
        cbz     x20, 9f
        tbz     x20, #63, 1f
        cmp     x23, x10                // a pool on A55 too
        b.hi    9f
        mov     x23, x10                // the A55 come after the A76
1:      cmp     x19, #SIDE_MAX
        b.hs    8f
        tbz     x20, #63, 3f
        cmp     x23, x24
        b.hs    8f
        b       31f
3:      cmp     x19, x20                // as many as asked for
        b.hs    8f
31:     mov     x9, #0
2:      cmp     x9, x22                 // one of the GPU's threads'?
        b.hs    4f
        ldrb    w10, [x21, x9]
        add     x9, x9, #1
        cmp     x10, x23
        b.ne    2b
        add     x23, x23, #1
        b       1b
4:      mov     x0, #WORKER_STACK_SIZE
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    8f
        add     x1, x0, #WORKER_STACK_SIZE
        ldr     x0, =CLONE_THREAD_FLAGS
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        mov     x8, #SYS_clone
        svc     #0
        cbz     x0, side_main           // child: x19 = its number, x23 = its CPU
        cmp     x0, #0
        b.lt    8f
        mov     x1, x23
        bl      tp_pin
        add     x19, x19, #1
        add     x23, x23, #1
        b       1b
8:      ADR_L   x9, tp_n_threads
        ldr     x9, [x9]
        add     x9, x9, x19
        ADR_L   x10, tp_n_sum
        str     x9, [x10]
        ADR_L   x10, tp_n_side
        str     x19, [x10]
9:      mov     x0, x19
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .ltorg

// A side thread: waits as a worker does, but on tp_sgen, and calls tp_side_bg
// (-> x0 != 0 when it did something) as long as it has something to do
side_main:
        mov     x0, #0
        mov     x1, x23
        bl      tp_pin
        ADR_L   x22, tp_done_arr
        ADR_L   x9, tp_n_threads
        ldr     x9, [x9]
        add     x9, x9, x19
        add     x22, x22, x9, lsl #6    // this thread's total
        mov     w20, #0                 // last seen generation
        ADR_L   x21, tp_sgen
        ADR_L   x26, tp_swaiters
1:      mrs     x24, cntvct_el0         // counter at the last check
        mov     x25, #0                 // ticks waited
2:      ldar    w0, [x21]
        cmp     w0, w20
        b.ne    5f
        ADR_L   x9, tp_side_bg
        ldr     x9, [x9]
        cbz     x9, 3f
        blr     x9
        cbnz    x0, 1b
3:      ldaxr   w0, [x21]
        cmp     w0, w20
        b.ne    5f
        .ifdef NOWFE
        yield
        .else
        wfe
        .endif
        mrs     x1, cntvct_el0
        sub     x2, x1, x24
        mov     x24, x1
        ADR_L   x3, tp_desched
        ldr     x3, [x3]
        cmp     x2, x3
        b.hs    2b
        add     x25, x25, x2
        ADR_L   x3, tp_spin_worker
        ldr     x3, [x3]
        cmp     x25, x3
        b.lo    2b
        mov     w1, #1
        ldaddal w1, w2, [x26]           // waiters += 1
        dmb     ish                     // before the read of tp_sgen
        ldr     w0, [x21]
        cmp     w0, w20
        b.ne    4f
        mov     x0, x21
        mov     x1, #FUTEX_WAIT_PRIVATE
        mov     w2, w20
        mov     x3, #0
        mov     x8, #SYS_futex
        svc     #0
4:      mov     w1, #-1
        ldaddal w1, w2, [x26]
        b       1b
5:      mov     w20, w0
        bl      side_items
        b       1b

// side_items: a side thread's part of a job open to them (x22 = its total):
// an item at a time while tp_side of them or more are left, then its total and
// the main thread woken as in tp_run_chunks
side_items:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x23, x24, [sp, #32]
        mov     x24, #0                 // items run
        ADR_L   x19, tp_job
        ADR_L   x20, tp_claim
        ADR_L   x23, tp_side
1:      ldar    x2, [x20]               // before tp_side
        tbz     x2, #63, 9f             // not for the side threads
        ubfx    x3, x2, #32, #24
        subs    x5, x3, w2, uxtw        // items left
        b.ls    9f
        ldr     x6, [x23]
        cmp     x5, x6
        b.lo    9f
        add     x7, x2, #1
        mov     x8, x2
        casal   x8, x7, [x20]           // acquire: the job's parameters
        cmp     x8, x2
        b.ne    1b
        add     x24, x24, #1
        mov     w0, w2
        mov     x1, #0
        mov     x2, #1
        ldr     x9, [x19, #JOB_W]
        blr     x9
        b       1b
9:      cbz     x24, 10f
        ldr     x0, [x22]
        add     x0, x0, x24
        stlr    x0, [x22]               // after this thread's results
        dsb     ish
        sev
        ADR_L   x1, tp_main_sleep
        ldr     w2, [x1]
        cbz     w2, 10f
        str     wzr, [x1]
        mov     x0, x1
        mov     x1, #FUTEX_WAKE_PRIVATE
        mov     x2, #1
        mov     x8, #SYS_futex
        svc     #0
10:     ldp     x23, x24, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

        .section .rodata
        .balign 8
gemv_kernels:                           // by kernel variant: A55, then 1, 2, 3, 4+ A76 threads;
        .quad   matmul_q8_0_4x4_a55, matmul_q8_0_4x4_pf1, matmul_q8_0_4x4_pf2
        .quad   matmul_q8_0_4x4_pf3, matmul_q8_0_4x4_pf
        .quad   matmul_q4_0_4x4_a55, matmul_q4_0_4x4_pf1, matmul_q4_0_4x4_pf2
        .quad   matmul_q4_0_4x4_pf3, matmul_q4_0_4x4_pf     // g_ktab = 40: Q4_0
        .quad   matmul_q4k_4x4_a55, matmul_q4k_4x4_pf1, matmul_q4k_4x4_pf2
        .quad   matmul_q4k_4x4_pf3, matmul_q4k_4x4_pf       // g_ktab = 80: Q4_K
        .quad   matmul_iq4xs_4x4_a55, matmul_iq4xs_4x4_pf1, matmul_iq4xs_4x4_pf2
        .quad   matmul_iq4xs_4x4_pf3, matmul_iq4xs_4x4_pf   // g_ktab = 120: IQ4_XS
        .quad   matmul_q5k_4x4_a55, matmul_q5k_4x4_pf1, matmul_q5k_4x4_pf2
        .quad   matmul_q5k_4x4_pf3, matmul_q5k_4x4_pf       // g_ktab = 160: Q5_K
        .quad   matmul_q6k_4x4_a55, matmul_q6k_4x4_pf1, matmul_q6k_4x4_pf2
        .quad   matmul_q6k_4x4_pf3, matmul_q6k_4x4_pf       // g_ktab = 200: Q6_K (the LM head)
        .quad   matmul_q6_0_4x4_a55, matmul_q6_0_4x4_pf1, matmul_q6_0_4x4_pf2
        .quad   matmul_q6_0_4x4_pf3, matmul_q6_0_4x4_pf     // g_ktab = 240: Q6_0 (v7's dense rows)
        .quad   matmul_q5_0_4x4_a55, matmul_q5_0_4x4_pf1, matmul_q5_0_4x4_pf2
        .quad   matmul_q5_0_4x4_pf3, matmul_q5_0_4x4_pf     // g_ktab = 280: Q5_0 (the same)
        .quad   matmul_q6k_file, matmul_q6k_file, matmul_q6k_file
        .quad   matmul_q6k_file, matmul_q6k_file            // KT_LMH_FILE: the LM head's, not copied
        .global batch_kernels
batch_kernels:                          // the same for the batched prefill GEMM
        .quad   matmul_q8_0_4x4b_a55, matmul_q8_0_4x4n_pf1, matmul_q8_0_4x4n_pf2
        .quad   matmul_q8_0_4x4n_pf3, matmul_q8_0_4x4n_pf
        .quad   matmul_q4_0_4x4b_a55, matmul_q4_0_4x4b_u1, matmul_q4_0_4x4b_u2
        .quad   matmul_q4_0_4x4b_u3, matmul_q4_0_4x4b_u
        .quad   matmul_q4k_4x4b_a55, matmul_q4k_4x4b_u1, matmul_q4k_4x4b_u2
        .quad   matmul_q4k_4x4b_u3, matmul_q4k_4x4b_u
        .quad   matmul_iq4xs_4x4b_a55, matmul_iq4xs_4x4b_u1, matmul_iq4xs_4x4b_u2
        .quad   matmul_iq4xs_4x4b_u3, matmul_iq4xs_4x4b_u
        .quad   matmul_q5k_4x4b_a55, matmul_q5k_4x4b_u1, matmul_q5k_4x4b_u2
        .quad   matmul_q5k_4x4b_u3, matmul_q5k_4x4b_u
        .quad   matmul_q6k_4x4b_none, matmul_q6k_4x4b_none, matmul_q6k_4x4b_none
        .quad   matmul_q6k_4x4b_none, matmul_q6k_4x4b_none  // Q6_K: the GEMV only
        .quad   matmul_q6_0_4x4b_a55, matmul_q6_0_4x4b_pf1, matmul_q6_0_4x4b_pf2
        .quad   matmul_q6_0_4x4b_pf3, matmul_q6_0_4x4b_pf
        .quad   matmul_q5_0_4x4b_a55, matmul_q5_0_4x4b_pf1, matmul_q5_0_4x4b_pf2
        .quad   matmul_q5_0_4x4b_pf3, matmul_q5_0_4x4b_pf

        .bss
        .balign 64
tp_n_threads: .skip 8
        .ifdef MOE_PROF
        .global tp_prof
tp_prof:    .skip 32                    // ticks of the main thread's part of the jobs, jobs,
                                        // ticks waited after its part, the job's start
        .endif
tp_spin_worker: .skip 8                 // wait bounds in counter ticks
tp_spin_main: .skip 8
tp_desched: .skip 8
tp_n_sum:   .skip 8                     // the threads whose totals count: the pool's, the side ones
tp_n_side:  .skip 8                     // side threads
tp_side:    .skip 8                     // the next job is open to them while so many items are left
tp_side_bg: .skip 8                     // uint64 (*)(void): their work between jobs (0: none)
        .balign 64
tp_expected: .skip 8                    // chunks of all jobs published so far (main thread)
        .balign 64
tp_sgen:    .skip 4                     // tp_gen and tp_waiters of the side threads
        .balign 64
tp_swaiters: .skip 4
        .balign 64
tp_gen:     .skip 4                     // job generation, futex word of sleeping workers
        .balign 64
tp_claim:   .skip 8                     // A76 claim size | item count | next item
        .balign 64
tp_waiters: .skip 4                     // workers asleep or about to sleep
tp_main_sleep: .skip 4                  // 1 while the main thread may sleep (futex word)
        .balign 64
tp_done_arr: .skip (MAX_THREADS + SIDE_MAX) * 64        // items finished by each thread, a line each
        .balign 64
tp_job:     .skip 64
tp_kv_base: .skip 8
tp_pos:     .skip 8
tp_scale:   .skip 4
tp_gqa:     .skip 4
tp_ab_b:    .skip 8                     // tokens of the batched prefill pass
        .balign 8
g_mm_delta: .skip 8                     // repacked_base - mmap_base (0 = row kernel)
g_ktab:   .skip 8                       // weight type of the next job: byte offset of its
                                        // kernels in gemv_kernels / batch_kernels (0 Q8_0,
                                        // 40 Q4_0, 80 Q4_K); the main thread sets it
                                        // before it publishes the job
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
tp_little_off: .skip 8                  // 1: the A55 threads take no items (main.s:
                                        // generation on a mixed pool)
tp_cpu_list: .skip 64
tp_little_tmp: .skip 64
        .balign 8
tp_ready:   .skip 8                     // workers pinned and waiting (tp_init)
tp_batch:   .skip 8                     // tokens per prefill pass for this core set
tp_pstep:   .skip 8                     // items per A76 claim of a prefill matrix job
tp_att_shift: .skip 8                   // 2^n tokens per chunk of the batched attention
