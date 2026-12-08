; ============================================================================
; threads.asm — Zero-libc Linux clone() + futex() thread pool (FAST_Q8=1)
;
; Architecture:
;   - Spawns (n_threads - 1) workers via raw SYS_clone (CLONE_VM|CLONE_FS|
;     CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD) with private mmap stacks.
;   - A job is a number of items: blocks of GEMV rows, attention heads or the
;     items of tp_for. tp_claim holds the item count in its high dword and the
;     next item in its low dword. Every thread, the main one too, claims
;     items with one LOCK XADD each until the index reaches the count, then
;     adds the number of items it ran to the running total in its own cache
;     line (tp_done_arr). The job is done when the totals of all threads sum
;     to the items of all jobs so far: a worker that has not run since the job
;     was published holds nothing up, so a pool with more threads than free
;     cores does not wait for every thread to get a time slice (upstream
;     issues #9 and #10).
;   - A claim after the last item reads the count from the same atomic word
;     and runs nothing. If the next job is published by then, the claim
;     belongs to that job: its parameters were stored before tp_claim, and
;     they stay until all of its items are finished.
;   - Waiting threads spin with PAUSE for a bounded time, then sleep on a
;     futex: workers on tp_gen, the main thread on tp_main_sleep. With fewer
;     threads than CPUs in the affinity mask the bounds are long and count
;     only while the thread runs (a TSC step longer than DESCHED_US between
;     two checks means it was descheduled), so the pool hardly ever sleeps
;     during a run. With as many threads as CPUs or more, they are short and
;     count wall-clock time, so that waiting threads give their cores to the
;     threads that still hold items. Publishing a job (LOCK INC tp_gen) wakes
;     sleeping workers; a worker that adds its items while the main thread
;     sleeps clears tp_main_sleep and wakes it. Both sides make a locked
;     write before they read the other side's word (Dekker).
;   - Every item is computed by one thread with the same code, so results are
;     bit-identical for every thread count.
;   - Built with -DTP_STATS, tp_shutdown prints how often the threads called
;     FUTEX_WAIT.
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif
%if FAST_Q8 == 0
%error "FAST_Q8=0 (FP32-activation path) is not ported to AVX1 / Ivy Bridge; build with FAST_Q8=1"
%endif

; Spin bounds in microseconds: a worker waiting for a new job, the main thread
; waiting for the items of other threads. FAST: fewer threads than CPUs, time
; while running; BUSY: as many threads as CPUs or more, wall-clock time.
%ifndef WORKER_SPIN_FAST_US
%define WORKER_SPIN_FAST_US 1000
%endif
%ifndef MAIN_SPIN_FAST_US
%define MAIN_SPIN_FAST_US   2000
%endif
%ifndef WORKER_SPIN_BUSY_US
%define WORKER_SPIN_BUSY_US 100
%endif
%ifndef MAIN_SPIN_BUSY_US
%define MAIN_SPIN_BUSY_US   300
%endif
%ifndef DESCHED_US
%define DESCHED_US          50      ; a longer step between two TSC checks is not spin time
%endif
%define SYS_sched_getaffinity 204

extern sys_mmap_anon
extern sys_clock_ns
extern matmul_q8_0_range
extern quantize_x_q8_0
extern gqa_attn_range
%ifdef TP_STATS
extern write_cstr
extern write_u64
%endif

section .text

global tp_init
global tp_affinity_cpus
global tp_shutdown
global tp_matmul_q8_0
global tp_gqa_attn
global tp_for
global tp_n_threads

; rax = TSC (clobbers rdx)
%macro READ_TSC 0
    rdtsc
    shl     rdx, 32
    or      rax, rdx
%endmacro

; rax = items finished by all threads so far (clobbers rcx, rdx)
%macro SUM_DONE 0
    xor     eax, eax
    lea     rdx, [rel tp_done_arr]
    mov     rcx, [rel tp_n_threads]
%%lp:
    add     rax, [rdx]
    add     rdx, 64
    dec     rcx
    jnz     %%lp
%endmacro

; ----------------------------------------------------------------------------
; void tp_init(uint64 n_threads)
; rdi = requested total thread count (clamped to [1, MAX_THREADS])
; ----------------------------------------------------------------------------
tp_init:
    push    rbx
    push    r12
    push    r13

    cmp     rdi, 1
    jge     .chk_max
    mov     rdi, 1
.chk_max:
    cmp     rdi, MAX_THREADS
    jle     .store_n
    mov     rdi, MAX_THREADS
.store_n:
    mov     [rel tp_n_threads], rdi
    mov     dword [rel tp_gen], 0
    mov     dword [rel tp_stop], 0
    mov     dword [rel tp_waiters], 0
    mov     dword [rel tp_main_sleep], 0
    mov     qword [rel tp_expected], 0
    mov     qword [rel tp_claim], 0     ; item count 0: nothing to claim
    lea     rax, [rel tp_done_arr]
    xor     ecx, ecx
.clr_lp:
    mov     qword [rax + rcx], 0
    add     ecx, 64
    cmp     ecx, MAX_THREADS * 64
    jb      .clr_lp

    cmp     rdi, 1
    jle     .done
    mov     r12, rdi                    ; total threads
    call    tp_tsc_per_us
    mov     r13, rax

    mov     rbx, 1                      ; worker tid = 1 .. n_threads - 1
.spawn_lp:
    cmp     rbx, r12
    jae     .set_bounds

    mov     rdi, WORKER_STACK_SIZE
    call    sys_mmap_anon
    test    rax, rax
    js      .spawn_fail

    lea     rsi, [rax + WORKER_STACK_SIZE - 16]
    mov     [rsi], rbx                  ; pass tid on worker's own stack

    mov     edi, CLONE_THREAD_FLAGS
    xor     edx, edx
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_clone
    syscall

    test    rax, rax
    jz      .worker_entry
    js      .spawn_fail

    inc     rbx
    jmp     .spawn_lp

.spawn_fail:
    mov     [rel tp_n_threads], rbx
.set_bounds:
    ; Wait bounds by the threads we got against the CPUs in the affinity mask
    ; (0 if the call fails: treated as busy). Workers that already wait read
    ; them at their next wait.
    call    tp_affinity_cpus
    cmp     [rel tp_n_threads], rax
    jb      .spin_fast
    imul    rcx, r13, WORKER_SPIN_BUSY_US
    mov     [rel tp_spin_worker], rcx
    imul    rcx, r13, MAIN_SPIN_BUSY_US
    mov     [rel tp_spin_main], rcx
    mov     qword [rel tp_desched], -1  ; every step counts
    jmp     .done
.spin_fast:
    imul    rcx, r13, WORKER_SPIN_FAST_US
    mov     [rel tp_spin_worker], rcx
    imul    rcx, r13, MAIN_SPIN_FAST_US
    mov     [rel tp_spin_main], rcx
    imul    rcx, r13, DESCHED_US
    mov     [rel tp_desched], rcx
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Worker thread entrypoint (runs on its own private mmap stack)
; ----------------------------------------------------------------------------
.worker_entry:
    pop     r12                         ; r12 = worker tid (1 .. n_threads-1)
    and     rsp, -16
    xor     r13d, r13d                  ; r13d = generation of the last job seen

.worker_wait:
    READ_TSC
    mov     r14, rax                    ; TSC at the last check
    xor     r15d, r15d                  ; ticks spun
.spin_lp:
    mov     ecx, 64
.spin_in:
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .got_job
    pause
    dec     ecx
    jnz     .spin_in
    READ_TSC
    mov     rdx, rax
    sub     rdx, r14
    mov     r14, rax
    cmp     rdx, [rel tp_desched]
    jae     .spin_lp                    ; descheduled meanwhile: not spin time
    add     r15, rdx
    cmp     r15, [rel tp_spin_worker]
    jb      .spin_lp

    lock inc dword [rel tp_waiters]
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .unwait

%ifdef TP_STATS
    lock inc qword [rel tp_st_wsleep]
%endif
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAIT_PRIVATE
    mov     edx, r13d
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall

.unwait:
    lock dec dword [rel tp_waiters]
    jmp     .worker_wait

.got_job:
    cmp     dword [rel tp_stop], 0
    jne     .worker_exit
    mov     r13d, eax                   ; latch the generation
    mov     rdi, r12
    shl     rdi, 6
    lea     rax, [rel tp_done_arr]
    add     rdi, rax                    ; this worker's total
    call    tp_run_chunks
    jmp     .worker_wait

.worker_exit:
    xor     edi, edi
    mov     eax, SYS_exit
    syscall
    hlt

; ----------------------------------------------------------------------------
; rax = CPUs in the affinity mask of the calling thread, 0 if the call fails
; (clobbers rcx, rdx, rsi, rdi, r8, r11)
; ----------------------------------------------------------------------------
tp_affinity_cpus:
    sub     rsp, 128
    xor     edi, edi
    mov     esi, 128
    mov     rdx, rsp
    mov     eax, SYS_sched_getaffinity
    syscall
    xor     ecx, ecx
    test    rax, rax
    jle     .done
    shr     eax, 3                      ; 64-bit words of the mask
    xor     edx, edx
.lp:
    popcnt  r8, [rsp + rdx * 8]
    add     rcx, r8
    inc     edx
    cmp     edx, eax
    jb      .lp
.done:
    add     rsp, 128
    mov     rax, rcx
    ret

; ----------------------------------------------------------------------------
; rax = TSC ticks per microsecond: the smallest ratio of three 0.5 ms windows
; of CLOCK_MONOTONIC. Being descheduled between a clock read and the TSC read
; next to it only makes a window's ratio larger.
; ----------------------------------------------------------------------------
tp_tsc_per_us:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r15, -1                     ; smallest ratio so far
    mov     r14d, 3
.win:
    READ_TSC
    mov     rbx, rax                    ; before the first clock read
    call    sys_clock_ns
    mov     r12, rax
.wait:
    call    sys_clock_ns
    mov     r13, rax
    sub     rax, r12
    cmp     rax, 500000
    jb      .wait
    READ_TSC                            ; after the last clock read
    sub     rax, rbx
    imul    rax, rax, 1000
    mov     rcx, r13
    sub     rcx, r12
    xor     edx, edx
    div     rcx
    cmp     rax, r15
    cmovb   r15, rax
    dec     r14d
    jnz     .win
    mov     rax, r15
    cmp     rax, 1
    adc     rax, 0                      ; at least 1
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; tp_run_chunks(rdi = this thread's total in tp_done_arr): claim items of the
; published job with LOCK XADD until the count is reached, then add the number
; run to the total; if the main thread sleeps, wake it. GEMV jobs:
; 2^tp_chunk_shift rows per item, 2^tp_tail_shift in the last round (items
; from tp_head_items on); attention (tp_mode 0, tp_K 0): one head;
; tp_for jobs (tp_mode 1): item i runs tp_fn(i). All claims of one call
; belong to one job: it cannot end before this call adds its items.
; ----------------------------------------------------------------------------
tp_run_chunks:
    push    rbx
    push    r12
    push    r13
    mov     r13, rdi
    xor     ebx, ebx                    ; items run
.rc_lp:
    mov     eax, 1
    lock xadd qword [rel tp_claim], rax
    mov     rcx, rax
    shr     rcx, 32                     ; item count of the job
    cmp     eax, ecx
    jae     .rc_done
    inc     ebx
    mov     r12d, eax                   ; item index
    cmp     qword [rel tp_K], 0
    je      .rc_noGEMV
    movzx   ecx, byte [rel tp_chunk_shift]
    movzx   eax, word [rel tp_head_items]
    mov     r8, r12
    sub     r8, rax
    jae     .rc_tail
    mov     r8, r12
    shl     r8, cl                      ; r0
    jmp     .rc_rows
.rc_tail:                               ; an item of the last round
    shl     rax, cl                     ; the rows before it
    movzx   ecx, byte [rel tp_tail_shift]
    shl     r8, cl
    add     r8, rax
.rc_rows:
    mov     r9d, 1
    shl     r9, cl
    add     r9, r8                      ; r1 = min(r0 + rows, M)
    cmp     r9, [rel tp_M]
    cmova   r9, [rel tp_M]
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
    call    matmul_q8_0_range
    jmp     .rc_lp
.rc_noGEMV:
    cmp     dword [rel tp_mode], 0
    jne     .rc_item
    mov     rcx, r12                    ; h0
    lea     r8, [r12 + 1]               ; h1
    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    call    gqa_attn_range
    jmp     .rc_lp
.rc_item:
    mov     rdi, r12
    call    [rel tp_fn]
    jmp     .rc_lp

.rc_done:
    test    ebx, ebx
    jz      .rc_ret
    mov     rax, [r13]
    add     rax, rbx
    xchg    [r13], rax                  ; new total; locked, so before the read below
    cmp     dword [rel tp_main_sleep], 0
    je      .rc_ret
    mov     dword [rel tp_main_sleep], 0
    lea     rdi, [rel tp_main_sleep]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, 1
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
.rc_ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; tp_dispatch: publish the job whose parameters are stored (r9 = item count,
; below 2^31), run items on this thread and return when every item is
; finished.
; ----------------------------------------------------------------------------
tp_dispatch:
    push    rbx
    push    r12
    push    r13
    mov     r12, [rel tp_expected]
    add     r12, r9                     ; items of all jobs once this one is done
    mov     [rel tp_expected], r12
    mov     rax, r9
    shl     rax, 32                     ; next item 0
    mov     [rel tp_claim], rax         ; after the parameters (TSO)
    lock inc dword [rel tp_gen]
    cmp     dword [rel tp_waiters], 0
    je      .run
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
.run:
    lea     rdi, [rel tp_done_arr]      ; the main thread's total
    call    tp_run_chunks

    READ_TSC
    mov     r13, rax                    ; TSC at the last check
    xor     ebx, ebx                    ; ticks spun
.w_spin:
    mov     r8d, 16
.w_in:
    SUM_DONE
    cmp     rax, r12
    je      .finished
    pause
    dec     r8d
    jnz     .w_in
    READ_TSC
    mov     rdx, rax
    sub     rdx, r13
    mov     r13, rax
    cmp     rdx, [rel tp_desched]
    jae     .w_spin                     ; descheduled meanwhile: not spin time
    add     rbx, rdx
    cmp     rbx, [rel tp_spin_main]
    jb      .w_spin
.w_sleep:
    mov     eax, 1
    xchg    [rel tp_main_sleep], eax
    SUM_DONE
    cmp     rax, r12
    je      .woken
%ifdef TP_STATS
    inc     qword [rel tp_st_msleep]
%endif
    lea     rdi, [rel tp_main_sleep]
    mov     esi, FUTEX_WAIT_PRIVATE
    mov     edx, 1
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
    jmp     .w_sleep
.woken:
    mov     dword [rel tp_main_sleep], 0
.finished:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void tp_shutdown(void)
; ----------------------------------------------------------------------------
tp_shutdown:
%ifdef TP_STATS
    sub     rsp, 8                      ; 16-byte aligned calls
    mov     edi, 2
    lea     rsi, [rel tp_st_msg1]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel tp_st_wsleep]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel tp_st_msg2]
    call    write_cstr
    mov     edi, 2
    mov     rsi, [rel tp_st_msleep]
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel tp_st_msg3]
    call    write_cstr
    add     rsp, 8
%endif
    cmp     qword [rel tp_n_threads], 1
    jle     .ret
    mov     dword [rel tp_stop], 1
    lock inc dword [rel tp_gen]
    lea     rdi, [rel tp_gen]
    mov     esi, FUTEX_WAKE_PRIVATE
    mov     edx, FUTEX_WAKE_ALL
    xor     r10d, r10d
    xor     r8d, r8d
    xor     r9d, r9d
    mov     eax, SYS_futex
    syscall
.ret:
    ret

; ----------------------------------------------------------------------------
; void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
; rdi = W, rsi = x (f32), rdx = out (f32), rcx = M, r8 = K
; ----------------------------------------------------------------------------
tp_matmul_q8_0:
    ; Quantize input vector x[0..K-1] to Q8_0 ONCE for all threads
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    r8
    mov     rdi, rsi                    ; x
    mov     rsi, r8                     ; K
    call    quantize_x_q8_0
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi

    cmp     qword [rel tp_n_threads], 1
    jle     .single_thread

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     [rel tp_K], r8
    mov     dword [rel tp_mode], 0
    ; Rows per item: the largest power of two up to M / (4 * threads), at
    ; least 16 and at most 256. A thread starts each item without its first
    ; rows prefetched, so items of 16 rows (9 KB of Q4_0, 17 KB of Q8_0 for
    ; Qwen3-0.6B) lost up to 10% of decode to these waits; about four items
    ; per thread still balance threads slowed by other work. The last round,
    ; one item per thread, is cut into items of a quarter of that (at least
    ; 16 rows): while the last items of a job run, the threads that have
    ; none left wait, about half an item each, and a job lasts only about
    ; four items per thread (Qwen3-0.6B on 4 threads: items of 256 rows,
    ; about 45 us each). The new fields keep the job parameters in the cache
    ; line of tp_gen.
    mov     r9, rcx
    mov     rax, rcx
    mov     r10, [rel tp_n_threads]
    shl     r10, 2
    xor     edx, edx
    div     r10
    mov     ecx, 4
    cmp     rax, 16
    jb      .chunk_ok
    bsr     rcx, rax
    cmp     ecx, 8
    jbe     .chunk_ok
    mov     ecx, 8
.chunk_ok:
    mov     [rel tp_chunk_shift], cl
    lea     edx, [rcx - 2]              ; rows of the last round: a quarter,
    cmp     edx, 4                      ; at least 16
    jge     .tail_ok
    mov     edx, 4
.tail_ok:
    mov     [rel tp_tail_shift], dl
    mov     rax, [rel tp_n_threads]
    shl     rax, cl                     ; rows of one round
    mov     r10, r9
    sub     r10, rax                    ; the rows before the last round,
    jg      .head_ok                    ; in whole items
    xor     r10d, r10d
.head_ok:
    shr     r10, cl
    mov     eax, 0xFFFF                 ; a word (Qwen3's LM head: 9496); the
    cmp     r10, rax                    ; rows past 2^16 items would go to
    cmova   r10, rax                    ; the last round
    mov     [rel tp_head_items], r10w
    mov     r11, r10                    ; those items
    shl     r10, cl
    mov     rax, r9
    sub     rax, r10                    ; rows of the last round
    mov     ecx, edx
    mov     edx, 1
    shl     rdx, cl
    lea     rax, [rax + rdx - 1]
    shr     rax, cl
    lea     r9, [r11 + rax]             ; items = whole items + those of the round
    jmp     tp_dispatch

.single_thread:
    mov     r9,  rcx                    ; r1 = M
    mov     rcx, r8                     ; K
    xor     r8d, r8d                    ; r0 = 0
    jmp     matmul_q8_0_range

; ----------------------------------------------------------------------------
; void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                  uint64 n_heads)
; Dispatches GQA attention across the thread pool, one head per item.
; ----------------------------------------------------------------------------
tp_gqa_attn:
    cmp     qword [rel tp_n_threads], 1
    jle     .attn_single
    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     qword [rel tp_K], 0         ; K == 0 -> gqa_attn_range job
    mov     dword [rel tp_mode], 0
    mov     r9, rcx                     ; items = heads
    jmp     tp_dispatch

.attn_single:
    mov     r8, rcx                     ; h1 = n_heads
    xor     ecx, ecx                    ; h0 = 0
    jmp     gqa_attn_range

; ----------------------------------------------------------------------------
; void tp_for(void (*fn)(uint64), uint64 n)
; Runs fn(i) for every i < n, items claimed dynamically by the pool; fn must
; keep the SysV callee-saved registers. Most jobs of the batched prefill and
; the attention of decode are such item jobs; other head shapes fall back to
; tp_gqa_attn (transformer.asm).
; ----------------------------------------------------------------------------
tp_for:
    cmp     qword [rel tp_n_threads], 1
    jle     .for_single
    mov     [rel tp_fn], rdi
    mov     [rel tp_M], rsi
    mov     qword [rel tp_K], 0         ; no GEMV ...
    mov     dword [rel tp_mode], 1      ; ... but an item job
    mov     r9, rsi                     ; items = n
    jmp     tp_dispatch

.for_single:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     [rsp], rdi                  ; fn
    mov     rbx, rsi
    xor     r12d, r12d
.for_lp:
    cmp     r12, rbx
    jae     .for_done
    mov     rdi, r12
    call    [rsp]
    inc     r12
    jmp     .for_lp
.for_done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

%ifdef TP_STATS
section .rodata
tp_st_msg1: db "[pool] FUTEX_WAIT calls: workers ", 0
tp_st_msg2: db ", main thread ", 0
tp_st_msg3: db 10, 0
section .bss
tp_st_wsleep: resq 1
tp_st_msleep: resq 1
%endif

section .bss
alignb 64
; Job parameters, written by the main thread before tp_claim; the workers spin
; on tp_gen in the same cache line.
tp_gen:         resd 1                  ; job generation, futex word of sleeping workers
tp_stop:        resd 1
tp_mode:        resd 1                  ; 0 = GEMV / attention heads, 1 = tp_fn(i) items
tp_chunk_shift: resb 1                  ; log2(rows per GEMV item)
tp_tail_shift:  resb 1                  ; log2(rows per item of the last round)
tp_head_items:  resw 1                  ; items before the last round
tp_W:           resq 1
tp_x:           resq 1
tp_out:         resq 1
tp_M:           resq 1
tp_K:           resq 1
tp_fn:          resq 1                  ; item function of a tp_for job

alignb 64
tp_claim:       resq 1                  ; [63:32] item count, [31:0] next item
                resb 56

alignb 64
tp_waiters:     resd 1                  ; workers asleep or about to sleep on tp_gen
tp_main_sleep:  resd 1                  ; 1 while the main thread may sleep (futex word)
                resb 56

alignb 64
tp_n_threads:   resq 1
tp_spin_worker: resq 1                  ; spin budgets in TSC ticks
tp_spin_main:   resq 1
tp_desched:     resq 1                  ; TSC step that means the thread was descheduled
tp_expected:    resq 1                  ; items of all jobs published so far

alignb 64
; Items finished by each thread so far (main = 0), one cache line per thread.
tp_done_arr:    resb MAX_THREADS * 64
