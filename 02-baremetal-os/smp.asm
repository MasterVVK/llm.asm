; ============================================================================
; os/smp.asm — Bare-Metal SMP Engine (ACPI MADT + Local APIC INIT-SIPI-SIPI
;              + 16->32->64 Trampoline + Lock-Free Spin-Barrier Matmul Pool)
;
; 100% pure x86-64 NASM assembly. Zero OS, zero futex, zero libc.
; Produces bit-for-bit identical matmul_q8_0 outputs across 1..64 cores and
; matches Phase 1 Linux threads.asm partitioning identically.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "os_constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif

extern pml4_table
extern gdt64_ptr
extern idt64_ptr
extern enable_avx_fpu
extern pit_delay_us
extern timer_ns
extern g_tsc_mhz
extern matmul_q8_0_range
%if FAST_Q8
extern quantize_x_q8_0
extern gqa_attn_range
%endif

section .text

global smp_init
global idle_init
global idle_tick_hlt
global tp_shutdown
global tp_matmul_q8_0
%if FAST_Q8
global tp_gqa_attn
global tp_for
global tp_n_threads
%endif
global g_smp_total_cpus
global g_smp_online_cpus
global g_smp_apic_base

; ----------------------------------------------------------------------------
; uint64 smp_init(uint64 max_threads in rdi; 0 = use all detected CPUs)
; Discovers APs via ACPI MADT (with broadcast fallback if no MADT), copies the
; 16-bit Real Mode trampoline to 0x8000, sends INIT-SIPI-SIPI via Local APIC
; MMIO, waits for all APs to enable Long Mode + AVX2/FMA and join the
; lock-free spin-barrier pool.
; Returns number of active cores (including BSP).
; ----------------------------------------------------------------------------
smp_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     r12, rdi                    ; requested max_threads (0 = all)

    ; Initialize thread pool state
    mov     qword [rel tp_n_threads], 1
    mov     dword [rel tp_gen], 0
    mov     dword [rel tp_stop], 0
    mov     dword [rel smp_next_tid], 1
    mov     dword [rel g_smp_online_cpus], 1
    mov     dword [rel g_smp_total_cpus], 1
    mov     dword [rel tp_sleepers], 0
    mov     rax, [rel g_tsc_mhz]
    imul    rax, rax, IDLE_SPIN_US
    mov     [rel tp_spin_tsc], rax      ; TSC ticks an AP spins without work

    ; Zero completion array & ap_started bitmap
    lea     rdi, [rel tp_done_arr]
    xor     eax, eax
    mov     ecx, (OS_MAX_CPUS * 64) / 4
    rep     stosd

    lea     rdi, [rel ap_started]
    mov     ecx, 256 / 4
    rep     stosd

    ; Read Local APIC base address from IA32_APIC_BASE MSR (0x1B)
    mov     ecx, 0x1B
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    and     rax, ~0xFFF
    test    rax, rax
    jnz     .have_apic_base
    mov     rax, APIC_DEFAULT_BASE
.have_apic_base:
    mov     [rel g_smp_apic_base], rax
    mov     r13, rax                    ; r13 = apic_base

    ; Software-enable Local APIC (SVR bit 8 = 0x100, spurious vector 0xFF)
    mov     eax, [r13 + APIC_REG_SVR]
    or      eax, 0x1FF
    mov     [r13 + APIC_REG_SVR], eax

    ; Read BSP Local APIC ID
    mov     eax, [r13 + APIC_REG_ID]
    shr     eax, 24
    mov     [rel bsp_apic_id], al
    movzx   rcx, al
    lea     rdx, [rel ap_started]
    mov     byte [rdx + rcx], 1

    ; If caller explicitly requested 1 thread, skip waking APs!
    cmp     r12, 1
    je      .discover_only

    ; Discover CPUs from ACPI MADT
    call    acpi_discover_madt          ; eax = 1 if MADT found, 0 if not
    mov     r14d, eax                   ; r14d = madt_found
    call    ioapic_probe_default
    jmp     .check_wake

.discover_only:
    call    acpi_discover_madt
    call    ioapic_probe_default
    jmp     .done

.check_wake:
    ; Copy 16-bit->32-bit->64-bit AP trampoline to 0x8000
    call    install_trampoline

    test    r14d, r14d
    jz      .wake_broadcast             ; UEFI/no-MADT fallback

    ; MADT found: check how many APs to wake
    mov     r15d, [rel n_ap_ids]
    test    r15d, r15d
    jz      .done                       ; Single-core system (-smp 1) -> 0 ms delay!

    ; Clamp n_to_wake if max_threads > 0
    test    r12, r12
    jz      .chk_cap
    lea     rax, [r12 - 1]
    cmp     r15, rax
    jbe     .chk_cap
    mov     r15, rax
.chk_cap:
    cmp     r15, OS_MAX_CPUS - 1
    jbe     .do_targeted_init
    mov     r15, OS_MAX_CPUS - 1

.do_targeted_init:
    ; Step 1: Send INIT IPI to all target APs
    xor     ebx, ebx
.init_lp:
    cmp     rbx, r15
    jae     .init_delay
    lea     rax, [rel ap_apic_ids]
    movzx   edi, byte [rax + rbx]
    mov     esi, 0x00004500             ; INIT, Level=Assert, Edge
    call    apic_send_ipi
    inc     rbx
    jmp     .init_lp

.init_delay:
    ; Step 2: 10 ms delay (Intel MP spec)
    mov     rdi, 10000
    call    pit_delay_us

    ; Step 3: Send 1st SIPI (vector = 0x08 -> physical 0x8000) to all target APs
    xor     ebx, ebx
.sipi1_lp:
    cmp     rbx, r15
    jae     .sipi1_delay
    lea     rax, [rel ap_apic_ids]
    movzx   edi, byte [rax + rbx]
    mov     esi, 0x00004600 | TRAMP_VECTOR
    call    apic_send_ipi
    inc     rbx
    jmp     .sipi1_lp

.sipi1_delay:
    ; Step 4: 200 us delay
    mov     rdi, 200
    call    pit_delay_us

    ; Step 5: Send 2nd SIPI ONLY to APs that have not yet checked in
    xor     ebx, ebx
.sipi2_lp:
    cmp     rbx, r15
    jae     .wait_aps
    lea     rax, [rel ap_apic_ids]
    movzx   edi, byte [rax + rbx]
    lea     rcx, [rel ap_started]
    cmp     byte [rcx + rdi], 0
    jne     .sipi2_next
    mov     esi, 0x00004600 | TRAMP_VECTOR
    call    apic_send_ipi
.sipi2_next:
    inc     rbx
    jmp     .sipi2_lp

.wait_aps:
    ; Step 6: Wait until g_smp_online_cpus == r15 + 1 (or 150 ms timeout)
    lea     rbp, [r15 + 1]
    call    timer_ns
    mov     r14, rax
    add     r14, 150000000              ; 150 ms deadline
.wait_lp:
    mov     eax, [rel g_smp_online_cpus]
    cmp     rax, rbp
    jae     .online_ready
    call    timer_ns
    cmp     rax, r14
    jae     .online_ready
    pause
    jmp     .wait_lp

; Fallback when ACPI MADT is unavailable (e.g. UEFI Multiboot 1 without BIOS RSDP):
; Uses Local APIC "All Excluding Self" shorthand INIT + SIPI.
.wake_broadcast:
    mov     dword [r13 + APIC_REG_ESR], 0
    mov     dword [r13 + APIC_REG_ICR_HI], 0
    mov     dword [r13 + APIC_REG_ICR_LO], 0x000C4500 ; All Excl Self, INIT Assert
    call    apic_wait_icr

    mov     rdi, 10000
    call    pit_delay_us

    mov     dword [r13 + APIC_REG_ESR], 0
    mov     dword [r13 + APIC_REG_ICR_HI], 0
    mov     dword [r13 + APIC_REG_ICR_LO], 0x000C4600 | TRAMP_VECTOR
    call    apic_wait_icr

    ; Wait 25 ms for APs to boot and check in
    mov     rdi, 25000
    call    pit_delay_us

    mov     eax, [rel g_smp_online_cpus]
    mov     [rel g_smp_total_cpus], eax

.online_ready:
    ; Finalize active worker count (clamp to requested max_threads if set)
    mov     eax, [rel g_smp_online_cpus]
    test    r12, r12
    jz      .set_tp_cnt
    cmp     rax, r12
    jbe     .set_tp_cnt
    mov     rax, r12
.set_tp_cnt:
    cmp     rax, OS_MAX_CPUS
    jbe     .store_tp_cnt
    mov     rax, OS_MAX_CPUS
.store_tp_cnt:
    mov     [rel tp_n_threads], rax

.done:
    mov     rax, [rel tp_n_threads]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal: wait for APIC ICR Delivery Status bit (bit 12) to clear
; Assumes r13 = apic_base.
; ----------------------------------------------------------------------------
apic_wait_icr:
    mov     ecx, 1000000
.lp:
    mov     eax, [r13 + APIC_REG_ICR_LO]
    test    eax, (1 << 12)
    jz      .ok
    pause
    dec     ecx
    jnz     .lp
.ok:
    ret

; ----------------------------------------------------------------------------
; Internal: apic_send_ipi(uint8 dest_apic_id in dil, uint32 icr_lo in esi)
; Assumes r13 = apic_base.
; ----------------------------------------------------------------------------
apic_send_ipi:
    mov     dword [r13 + APIC_REG_ESR], 0
    movzx   eax, dil
    shl     eax, 24
    mov     [r13 + APIC_REG_ICR_HI], eax
    mov     [r13 + APIC_REG_ICR_LO], esi
    jmp     apic_wait_icr

; ----------------------------------------------------------------------------
; Internal: Copy 16->32->64 trampoline to 0x8000 and populate mailbox fields
; ----------------------------------------------------------------------------
install_trampoline:
    lea     rsi, [rel ap_trampoline_start]
    mov     rdi, TRAMP_BASE
    mov     rcx, ap_trampoline_end - ap_trampoline_start
    rep     movsb

    lea     rax, [rel pml4_table]
    mov     dword [abs TRAMP_PML4], eax

    lea     rax, [rel ap_entry64]
    mov     qword [abs TRAMP_ENTRY64], rax
    mfence
    ret

; ----------------------------------------------------------------------------
; Internal: Discover ACPI RSDP -> RSDT/XSDT -> MADT ("APIC") -> ap_apic_ids[]
; Returns eax = 1 if MADT found and parsed, 0 otherwise.
; ----------------------------------------------------------------------------
acpi_discover_madt:
    push    rbx
    push    rbp
    push    r12
    push    r13
    mov     dword [rel n_ap_ids], 0
    mov     dword [rel g_smp_total_cpus], 1
    mov     qword [rel g_ioapic_base], 0
    mov     dword [rel n_ioapics], 0
    mov     dword [rel irq1_gsi], 1         ; ISA IRQs map to the same GSI
    mov     dword [rel irq4_gsi], 4         ; unless the MADT overrides them
    mov     dword [rel irq1_flags], 0
    mov     dword [rel irq4_flags], 0

    ; 1. Scan EBDA (BDA 0x40E << 4, 1 KiB)
    movzx   rdi, word [abs 0x40E]
    shl     rdi, 4
    cmp     rdi, 0x80000
    jb      .scan_bios
    cmp     rdi, 0xA0000
    jae     .scan_bios
    mov     rsi, 1024
    call    find_rsdp_in_range
    test    rax, rax
    jnz     .have_rsdp

.scan_bios:
    ; 2. Scan BIOS ROM area 0xE0000 .. 0xFFFFF (128 KiB)
    mov     rdi, 0x000E0000
    mov     rsi, 0x00020000
    call    find_rsdp_in_range
    test    rax, rax
    jz      .not_found

.have_rsdp:
    mov     rbx, rax                    ; rbx = RSDP ptr
    ; Check ACPI revision >= 2 and valid 32-bit-accessible XSDT
    cmp     byte [rbx + 15], 2
    jb      .use_rsdt
    mov     r12, [rbx + 24]             ; XSDT phys addr
    test    r12, r12
    jz      .use_rsdt
    mov     rax, 0xF0000000
    cmp     r12, rax
    jae     .use_rsdt

    ; Scan XSDT (8-byte entries starting at +36)
    mov     ebp, [r12 + 4]              ; XSDT length
    cmp     ebp, 36
    jb      .use_rsdt
    sub     ebp, 36
    shr     ebp, 3                      ; entry count
    xor     ecx, ecx
.xsdt_lp:
    cmp     ecx, ebp
    jae     .use_rsdt
    mov     rax, [r12 + 36 + rcx*8]
    test    rax, rax
    jz      .xsdt_next
    mov     rdx, 0xF0000000
    cmp     rax, rdx
    jae     .xsdt_next
    cmp     dword [rax], 0x43495041     ; "APIC"
    je      .parse_madt
.xsdt_next:
    inc     ecx
    jmp     .xsdt_lp

.use_rsdt:
    mov     r12d, [rbx + 16]            ; RSDT phys addr (32-bit)
    test    r12, r12
    jz      .not_found
    mov     rax, 0xF0000000
    cmp     r12, rax
    jae     .not_found

    mov     ebp, [r12 + 4]              ; RSDT length
    cmp     ebp, 36
    jb      .not_found
    sub     ebp, 36
    shr     ebp, 2                      ; entry count
    xor     ecx, ecx
.rsdt_lp:
    cmp     ecx, ebp
    jae     .not_found
    mov     eax, [r12 + 36 + rcx*4]
    test    eax, eax
    jz      .rsdt_next
    cmp     eax, 0xF0000000
    jae     .rsdt_next
    cmp     dword [rax], 0x43495041     ; "APIC"
    je      .parse_madt
.rsdt_next:
    inc     ecx
    jmp     .rsdt_lp

.parse_madt:
    ; rax = MADT ("APIC") table pointer
    mov     dword [rel g_smp_total_cpus], 0
    mov     ebx, [rax + 4]              ; MADT total length
    lea     rbp, [rax + rbx]            ; end ptr
    lea     r12, [rax + 44]             ; first entry (after 36B SDT + 8B MADT hdr)
    movzx   r13d, byte [rel bsp_apic_id]

.madt_lp:
    lea     rax, [r12 + 2]
    cmp     rax, rbp
    ja      .madt_done
    movzx   ecx, byte [r12 + 0]         ; entry type
    movzx   edx, byte [r12 + 1]         ; entry length
    cmp     edx, 2
    jb      .madt_done
    lea     rax, [r12 + rdx]
    cmp     rax, rbp
    ja      .madt_done

    cmp     ecx, 0                      ; Type 0: Processor Local APIC
    je      .madt_lapic
    cmp     ecx, 9                      ; Type 9: Processor Local x2APIC
    je      .madt_x2apic
    cmp     ecx, 1                      ; Type 1: I/O APIC
    je      .madt_ioapic
    cmp     ecx, 2                      ; Type 2: Interrupt Source Override
    je      .madt_iso
    jmp     .madt_next

    ; Every I/O APIC is masked here, before the APs start; the one of GSI 0..
    ; (the ISA IRQs) and the overrides of IRQ 1 and 4 (PS/2 keyboard, COM1)
    ; are kept for idle_init
.madt_ioapic:
    cmp     edx, 12
    jb      .madt_next
    mov     edi, [r12 + 4]              ; I/O APIC address
    call    ioapic_mask_all             ; before any core enables interrupts
    inc     dword [rel n_ioapics]
    cmp     dword [r12 + 8], 0          ; GSI base
    jne     .madt_next
    mov     [rel g_ioapic_base], rdi
    jmp     .madt_next

.madt_iso:
    cmp     edx, 10
    jb      .madt_next
    cmp     byte [r12 + 2], 0           ; bus 0 = ISA
    jne     .madt_next
    mov     eax, [r12 + 4]              ; GSI
    movzx   ecx, word [r12 + 8]         ; MPS INTI flags
    cmp     byte [r12 + 3], 1           ; source IRQ
    jne     .madt_iso4
    mov     [rel irq1_gsi], eax
    mov     [rel irq1_flags], ecx
    jmp     .madt_next
.madt_iso4:
    cmp     byte [r12 + 3], 4
    jne     .madt_next
    mov     [rel irq4_gsi], eax
    mov     [rel irq4_flags], ecx
    jmp     .madt_next

.madt_lapic:
    cmp     edx, 8
    jb      .madt_next
    mov     eax, [r12 + 4]              ; flags (bit 0 = enabled, bit 1 = online capable)
    test    eax, 3
    jz      .madt_next
    movzx   eax, byte [r12 + 3]         ; APIC ID
    jmp     .madt_record_cpu

.madt_x2apic:
    cmp     edx, 16
    jb      .madt_next
    mov     eax, [r12 + 8]              ; flags
    test    eax, 3
    jz      .madt_next
    mov     eax, [r12 + 4]              ; x2APIC ID
    cmp     eax, 255
    ja      .madt_next

.madt_record_cpu:
    inc     dword [rel g_smp_total_cpus]
    cmp     eax, r13d                   ; skip BSP
    je      .madt_next
    mov     ecx, [rel n_ap_ids]
    cmp     ecx, OS_MAX_CPUS - 1
    jae     .madt_next
    lea     r8, [rel ap_apic_ids]
    mov     [r8 + rcx], al
    inc     ecx
    mov     [rel n_ap_ids], ecx

.madt_next:
    add     r12, rdx
    jmp     .madt_lp

.madt_done:
    cmp     dword [rel g_smp_total_cpus], 0
    jne     .madt_ok
    mov     dword [rel g_smp_total_cpus], 1
.madt_ok:
    mov     eax, 1
    jmp     .ret

.not_found:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Internal: find_rsdp_in_range(uint64 start in rdi, uint64 len in rsi) -> rax or 0
find_rsdp_in_range:
    mov     r8, 0x2052545020445352      ; "RSD PTR " little-endian
    lea     r9, [rdi + rsi]
.lp:
    cmp     rdi, r9
    jae     .none
    cmp     [rdi], r8
    jne     .next
    ; Verify 20-byte RSDP checksum
    xor     ecx, ecx
    xor     eax, eax
.chk:
    add     al, [rdi + rcx]
    inc     ecx
    cmp     ecx, 20
    jb      .chk
    test    al, al
    jnz     .next
    mov     rax, rdi
    ret
.next:
    add     rdi, 16
    jmp     .lp
.none:
    xor     eax, eax
    ret

; ============================================================================
; 64-bit AP Worker Entrypoint (jumped to from 0x8000 trampoline)
; ============================================================================
ap_entry64:
    ; Atomically claim unique worker tid = 1, 2, 3, ...
    mov     eax, 1
    lock xadd dword [rel smp_next_tid], eax
    mov     r12d, eax                   ; r12 = my worker tid
    cmp     r12, OS_MAX_CPUS
    jae     .ap_halt

    ; Assign private 32 KiB 16-byte-aligned stack
    mov     rax, r12
    shl     rax, 15                     ; tid * 32768
    lea     rsp, [rel ap_stacks]
    add     rsp, rax
    add     rsp, AP_STACK_SIZE          ; top of stack (16B aligned)

    ; Switch to kernel's permanent GDT & exception IDT
    lgdt    [rel gdt64_ptr]
    mov     ax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     fs, ax
    mov     gs, ax
    lidt    [rel idt64_ptr]

    ; Clean RFLAGS
    push    0
    popfq

    ; Enable SSE / AVX / AVX2 / FMA / MXCSR identically to BSP!
    call    enable_avx_fpu

    ; Software-enable own Local APIC (it accepts the wake IPI only then) and
    ; record own APIC ID in ap_started[] and announce online
    mov     rax, [rel g_smp_apic_base]
    mov     ecx, [rax + APIC_REG_SVR]
    or      ecx, 0x1FF
    mov     [rax + APIC_REG_SVR], ecx
    mov     eax, [rax + APIC_REG_ID]
    shr     eax, 24
    lea     rcx, [rel ap_started]
    mov     byte [rcx + rax], 1
    lock inc dword [rel g_smp_online_cpus]

    ; Enter lock-free spin-barrier matmul worker loop (identical math to Phase 1!)
    xor     r13d, r13d                  ; my_gen = 0
.worker_wait:
    ; Spin on tp_gen for IDLE_SPIN_US, then sleep in hlt until a job comes
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    add     rax, [rel tp_spin_tsc]
    mov     r14, rax                    ; end of the spin (TSC)
.spin:
    mov     ecx, 64                     ; look at the TSC every 64 pauses
.spin64:
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .got_job
    pause
    dec     ecx
    jnz     .spin64
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, r14
    jb      .spin
    ; Count self as sleeping, then look at tp_gen once more: the locked
    ; increment orders the two, and the BSP reads tp_sleepers after its locked
    ; increment of tp_gen, so either this AP sees the new job or the BSP sees
    ; the sleeper and sends the IPI. An IPI that comes before the hlt stays
    ; pending (IF = 0) and ends the hlt right after STI.
    lock inc dword [rel tp_sleepers]
    mov     eax, [rel tp_gen]
    cmp     eax, r13d
    jne     .awake
    sti
    hlt
    cli
.awake:
    lock dec dword [rel tp_sleepers]
    jmp     .worker_wait

.got_job:
    cmp     dword [rel tp_stop], 0
    jne     .ap_halt
    mov     r13d, eax                   ; latch new generation

    ; Only participate if tid < tp_n_threads
    mov     r8, [rel tp_n_threads]
    cmp     r12, r8
    jae     .job_done
%if FAST_Q8
    cmp     qword [rel tp_K], -1        ; item job of tp_for
    jne     .static_slice
    call    tp_run_items
    jmp     .job_done
.static_slice:
%endif

    ; Deterministic balanced row/head slice [r0, r1) for tid = r12
    mov     rcx, [rel tp_M]
%if FAST_Q8
    lea     r9, [r8 - 1]                ; N - 1
    mov     rax, rcx
    imul    rax, r12
    add     rax, r9
    xor     edx, edx
    div     r8
    mov     r14, rax                    ; r0

    lea     rax, [r12 + 1]
    cmp     rax, r8
    je      .last_slice
    imul    rax, rcx
    add     rax, r9
    xor     edx, edx
    div     r8
    mov     r15, rax                    ; r1
    jmp     .run_slice
%else
    mov     r9, rcx
    shr     r9, 2                       ; blocks4 = M / 4

    mov     rax, r9
    imul    rax, r12
    xor     edx, edx
    div     r8
    shl     rax, 2
    mov     r14, rax                    ; r0

    lea     rax, [r12 + 1]
    cmp     rax, r8
    je      .last_slice
    imul    rax, r9
    xor     edx, edx
    div     r8
    shl     rax, 2
    mov     r15, rax                    ; r1
    jmp     .run_slice
%endif
.last_slice:
    mov     r15, rcx                    ; r1 = M

.run_slice:
    cmp     r15, r14
    jle     .job_done

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
%if FAST_Q8
    test    rcx, rcx
    jz      .run_attn
%endif
    mov     r8,  r14                    ; r0
    mov     r9,  r15                    ; r1
    call    matmul_q8_0_range
    jmp     .job_done
%if FAST_Q8
.run_attn:
    mov     rcx, r14                    ; h0
    mov     r8,  r15                    ; h1
    call    gqa_attn_range
%endif

.job_done:
    ; Lock-free TSO release store to this core's private 64B cache line
    lea     rax, [rel tp_done_arr]
    mov     rcx, r12
    shl     rcx, 6                      ; tid * 64
    mov     [rax + rcx], r13d
    jmp     .worker_wait

.ap_halt:
    cli
    hlt
    jmp     .ap_halt

; ----------------------------------------------------------------------------
; void tp_shutdown(void) — halts all AP workers cleanly
; ----------------------------------------------------------------------------
tp_shutdown:
    cmp     dword [rel g_smp_online_cpus], 1
    jle     .ret
    mov     dword [rel tp_stop], 1
    lock inc dword [rel tp_gen]
    cmp     dword [rel tp_sleepers], 0
    je      .ret
    call    tp_wake_aps
.ret:
    ret

; ----------------------------------------------------------------------------
; tp_wake_aps: fixed IPI with WAKE_VECTOR to all CPUs but self. Sleeping APs
; leave their hlt; spinning ones keep it pending for their next hlt, which then
; ends at once. Clobbers rax.
; ----------------------------------------------------------------------------
tp_wake_aps:
    mov     rax, [rel g_smp_apic_base]
.busy:
    test    dword [rax + APIC_REG_ICR_LO], 0x1000   ; previous IPI still pending
    jz      .send
    pause
    jmp     .busy
.send:
    mov     dword [rax + APIC_REG_ICR_HI], 0
    mov     dword [rax + APIC_REG_ICR_LO], 0x000C4000 | WAKE_VECTOR ; all excl. self, fixed
    ret

; ----------------------------------------------------------------------------
; void idle_init(void) — BSP, after smp_init: lets the BSP sleep in hlt while
; it waits for input (idle_tick_hlt). The legacy PIC and the LINT0 line it
; drives are masked, and so is every I/O APIC entry but those of COM1 and the
; PS/2 keyboard (ioapic_route_console), so only WAKE_VECTOR can come. The
; LAPIC timer is counted against the TSC and kept as a one-shot timer on
; WAKE_VECTOR: IDLE_TICK_US when the BSP has to poll, IDLE_SAFE_TICKS times
; that when the input IRQs wake it. Without a counting timer idle_tick_hlt
; stays a pause.
; ----------------------------------------------------------------------------
idle_init:
    push    rbx
    push    r12
    push    r13
    mov     al, 0xFF
    out     0xA1, al                    ; mask the slave and the master 8259
    out     0x21, al
    mov     ecx, 0x1B                   ; IA32_APIC_BASE
    rdmsr
    test    eax, 1 << 11                ; Local APIC enabled?
    jz      .done                       ; no: idle_tick_hlt stays a pause
    mov     eax, 6
    cpuid
    mov     r13d, eax                   ; bit 2 ARAT: the timer runs while halted
    call    ioapic_route_console
    mov     ebx, eax                    ; 1 = COM1 or PS/2 wake the BSP
    mov     rsi, [rel g_smp_apic_base]
    or      dword [rsi + APIC_REG_LVT_LINT0], 0x10000
    mov     dword [rsi + APIC_REG_TPR], 0 ; accept every vector
    mov     dword [rsi + APIC_REG_TIMER_DIV], 0x0B ; divide by 1
    mov     dword [rsi + APIC_REG_LVT_TIMER], 0x10000 | WAKE_VECTOR ; masked
    mov     r12, [rel g_tsc_mhz]
    imul    r12, r12, IDLE_TICK_US      ; TSC ticks in IDLE_TICK_US
    mov     dword [rsi + APIC_REG_TIMER_INIT], 0xFFFFFFFF
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     rcx, rax                    ; TSC at the start of the count
    lea     r8, [rax + r12]
.count:
    pause
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    cmp     rax, r8
    jb      .count
    mov     r9d, [rsi + APIC_REG_TIMER_CUR]
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, rcx
    mov     r8, rax                     ; TSC ticks of the count (>= r12)
    mov     dword [rsi + APIC_REG_TIMER_INIT], 0
    mov     dword [rsi + APIC_REG_LVT_TIMER], WAKE_VECTOR ; one-shot
    test    r9d, r9d                    ; ran down to 0, or reads as 0
    jz      .done
    not     r9d                         ; LAPIC ticks counted
    test    r9d, r9d
    jz      .done                       ; the timer did not count
    mov     eax, r9d
    mul     r12
    div     r8                          ; to IDLE_TICK_US, also if the count
                                        ; was stretched (SMI, preempted vCPU)
    test    ebx, ebx
    jnz     .safe
    test    r13d, 1 << 2                ; the timer alone wakes the BSP only
    jz      .done                       ; if it runs while halted (ARAT)
    jmp     .store
.safe:
    imul    rax, rax, IDLE_SAFE_TICKS   ; input interrupts: only a safety tick
    mov     ecx, 0xFFFFFFFF
    cmp     rax, rcx
    cmova   rax, rcx
.store:
    mov     [rel g_idle_ticks], eax     ; 0 keeps the pause
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; ioapic_route_console -> eax = 1 if IRQ 4 (COM1) or IRQ 1 (PS/2 keyboard)
; now raises WAKE_VECTOR on the BSP. Every I/O APIC is masked already, before
; the APs start (acpi_discover_madt, ioapic_probe_default), so no interrupt of
; the firmware can reach a core in hlt (one left latched only ends a hlt
; early, boot.asm); this unmasks the two entries. Routes only an
; edge-triggered IRQ: a level-triggered one would be raised again after the
; EOI until the device is read, before the core gets back to its CLI.
; COM1 gets the receive interrupt at one byte in the FIFO and OUT2.
; ----------------------------------------------------------------------------
ioapic_route_console:
    push    rbx
    xor     ebx, ebx                    ; routed
    mov     rdi, [rel g_ioapic_base]
    test    rdi, rdi
    jz      .done
    mov     dword [rdi], 1              ; IOAPICVER
    mov     r8d, [rdi + 0x10]
    shr     r8d, 16
    and     r8d, 0xFF                   ; index of the last redirection entry
    mov     eax, [rel irq4_gsi]
    mov     edx, [rel irq4_flags]
    call    .route
    jc      .kbd
    mov     dx, COM1_FCR
    mov     al, 0x01                    ; FIFO on, receive interrupt at 1 byte
    out     dx, al
    mov     dx, COM1_MCR
    mov     al, 0x0B                    ; DTR + RTS + OUT2 (gates the IRQ line)
    out     dx, al
    mov     dx, COM1_IER
    mov     al, 0x01                    ; received data available
    out     dx, al
    mov     ebx, 1
.kbd:
    mov     eax, [rel irq1_gsi]
    mov     edx, [rel irq1_flags]
    call    .route
    jc      .done
    mov     ebx, 1
.done:
    mov     eax, ebx
    pop     rbx
    ret
; .route: GSI eax with MPS INTI flags edx to WAKE_VECTOR on the BSP; CF = 1
; when the GSI is past the last entry or level-triggered
.route:
    cmp     eax, r8d
    ja      .no
    mov     ecx, edx
    and     ecx, 0x0C
    cmp     ecx, 0x0C                   ; trigger mode 11 = level
    je      .no
    lea     ecx, [rax*2 + 0x11]         ; high dword: destination APIC ID
    mov     [rdi], ecx
    movzx   ecx, byte [rel bsp_apic_id]
    shl     ecx, 24
    mov     [rdi + 0x10], ecx
    lea     ecx, [rax*2 + 0x10]
    mov     [rdi], ecx
    mov     ecx, WAKE_VECTOR            ; fixed, physical, edge, unmasked
    and     edx, 3
    cmp     edx, 3                      ; polarity 11 = active low
    jne     .high
    or      ecx, 1 << 13
.high:
    mov     [rdi + 0x10], ecx
    clc
    ret
.no:
    stc
    ret

; ioapic_probe_default: no I/O APIC in the MADT (or no MADT): mask the one at
; the usual address if its version register looks like one. Clobbers eax,
; ecx, rdi.
ioapic_probe_default:
    cmp     dword [rel n_ioapics], 0
    jne     .ret
    mov     edi, IOAPIC_DEFAULT_BASE
    mov     dword [rdi], 1              ; IOAPICVER
    mov     eax, [rdi + 0x10]
    movzx   ecx, al                     ; version 0x1X or 0x2X
    sub     ecx, 0x10
    cmp     ecx, 0x1F
    ja      .ret
    shr     eax, 16
    and     eax, 0xFF                   ; index of the last entry
    jz      .ret
    cmp     eax, 0xEF
    ja      .ret
    jmp     ioapic_mask_all
.ret:
    ret

; ioapic_mask_all: mask every redirection entry of the I/O APIC at rdi;
; eax = index of its last entry. Clobbers ecx.
ioapic_mask_all:
    mov     dword [rdi], 1              ; IOAPICVER
    mov     ecx, [rdi + 0x10]
    shr     ecx, 16
    and     ecx, 0xFF
    push    rcx
.lp:
    lea     eax, [rcx*2 + 0x10]
    mov     [rdi], eax
    mov     dword [rdi + 0x10], 0x10000 ; masked
    dec     ecx
    jns     .lp
    pop     rax
    ret

; ----------------------------------------------------------------------------
; void idle_tick_hlt(void) — BSP with nothing to do: sleep in hlt until an
; input IRQ or the LAPIC timer (a pause without the timer).
; Clobbers rax, rcx.
; ----------------------------------------------------------------------------
idle_tick_hlt:
    mov     ecx, [rel g_idle_ticks]
    test    ecx, ecx
    jz      .pause
    mov     rax, [rel g_smp_apic_base]
    mov     [rax + APIC_REG_TIMER_INIT], ecx
    sti
    hlt
    cli
    ret
.pause:
    pause
    ret

; ----------------------------------------------------------------------------
; void tp_matmul_q8_0(const void *W, const float *x, float *out, uint64 M, uint64 K)
; Exact same ABI and 4-row-aligned partitioning as Phase 1 src/threads.asm!
; ----------------------------------------------------------------------------
tp_matmul_q8_0:
%if FAST_Q8
    ; Quantize input vector x[0..K-1] to Q8_0 ONCE before waking AP cores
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
%endif
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .single_thread

    push    rbx
    push    r12
    sub     rsp, 8                      ; 16B aligned
    mov     rbx, rax                    ; n_threads

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     [rel tp_K], r8

    ; Full memory barrier + broadcast new generation to all spinning APs
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d                        ; r12d = new_gen
    cmp     dword [rel tp_sleepers], 0
    je      .awake
    call    tp_wake_aps
.awake:

.run_bsp_slice:
    ; Run BSP's own slice (tid = 0)
    mov     rax, [rel tp_M]
%if FAST_Q8
    lea     rax, [rax + rbx - 1]
    xor     edx, edx
    div     rbx                         ; r1 for tid = 0: ceil(M / N)
%else
    shr     rax, 2                      ; blocks4
    xor     edx, edx
    div     rbx
    shl     rax, 2                      ; r1 for tid = 0
%endif
    test    rax, rax
    jz      .wait_workers

    mov     rdi, [rel tp_W]
    mov     rsi, [rel tp_x]
    mov     rdx, [rel tp_out]
    mov     rcx, [rel tp_K]
%if FAST_Q8
    test    rcx, rcx
    jz      .bsp_attn
%endif
    xor     r8d, r8d                    ; r0 = 0
    mov     r9,  rax                    ; r1
    call    matmul_q8_0_range
    jmp     .wait_workers
%if FAST_Q8
.bsp_attn:
    xor     ecx, ecx                    ; h0 = 0
    mov     r8,  rax                    ; h1
    call    gqa_attn_range
%endif

.wait_workers:
    ; Spin-wait for each worker tid = 1 .. n_threads - 1
    lea     rdi, [rel tp_done_arr]
    mov     rcx, 1
.wait_tid:
    cmp     rcx, rbx
    jae     .all_done
    mov     rdx, rcx
    shl     rdx, 6
.spin_tid:
    cmp     dword [rdi + rdx], r12d
    je      .next_tid
    pause
    jmp     .spin_tid
.next_tid:
    inc     rcx
    jmp     .wait_tid

.all_done:
    lfence
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

.single_thread:
    mov     r9,  rcx                    ; r1 = M
    mov     rcx, r8                     ; K
    xor     r8d, r8d                    ; r0 = 0
    jmp     matmul_q8_0_range

%if FAST_Q8
; ----------------------------------------------------------------------------
; void tp_gqa_attn(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                  uint64 n_heads)
; Dispatches GQA attention across SMP AP cores (tp_K = 0 signals attn job).
; ----------------------------------------------------------------------------
tp_gqa_attn:
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .attn_single

    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rax

    mov     [rel tp_W], rdi
    mov     [rel tp_x], rsi
    mov     [rel tp_out], rdx
    mov     [rel tp_M], rcx
    mov     qword [rel tp_K], 0

    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d
    cmp     dword [rel tp_sleepers], 0
    je      .awake
    call    tp_wake_aps
.awake:
    jmp     tp_matmul_q8_0.run_bsp_slice

.attn_single:
    mov     r8, rcx                     ; h1 = n_heads
    xor     ecx, ecx                    ; h0 = 0
    jmp     gqa_attn_range

; ----------------------------------------------------------------------------
; void tp_for(void (*fn)(uint64), uint64 n)
; Runs fn(i) for every i < n on all cores, items claimed with LOCK XADD, as
; tp_for of the Linux pool does; fn keeps the SysV callee-saved registers.
; Every job of the batched prefill and the attention of decode are such item
; jobs (transformer.asm).
; tp_K = -1 marks the job for the workers.
; ----------------------------------------------------------------------------
tp_for:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rax, [rel tp_n_threads]
    cmp     rax, 1
    jle     .for_single
    mov     rbx, rax
    mov     [rel tp_W], rdi             ; fn
    mov     [rel tp_M], rsi             ; n
    mov     qword [rel tp_K], -1
    mov     dword [rel tp_next], 0
    mov     r12d, 1
    lock xadd dword [rel tp_gen], r12d
    inc     r12d
    cmp     dword [rel tp_sleepers], 0
    je      .awake
    call    tp_wake_aps
.awake:
    call    tp_run_items
    jmp     tp_matmul_q8_0.wait_workers
.for_single:
    mov     [rsp], rdi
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

; tp_run_items: claim the items of the published tp_for job until none remain
tp_run_items:
    push    rbx
.lp:
    mov     eax, 1
    lock xadd dword [rel tp_next], eax
    cmp     rax, [rel tp_M]
    jae     .done
    mov     rdi, rax
    call    [rel tp_W]
    jmp     .lp
.done:
    pop     rbx
    ret
%endif

; ============================================================================
; Position-Independent 16-bit -> 32-bit -> 64-bit AP Trampoline (copied to 0x8000)
; ZERO relocations inside this block — all offsets evaluated at assembly time!
; ============================================================================
section .rodata
align 16
ap_trampoline_start:
bits 16
default abs
    cli
    cld
    xor     ax, ax
    mov     ds, ax
    mov     es, ax
    mov     ss, ax

    ; Load self-contained trampoline GDT (selectors match kernel's 0x08 / 0x10!)
    o32 lgdt [TRAMP_BASE + (tramp_gdtr - ap_trampoline_start)]

    ; Enable Protected Mode (CR0.PE = 1)
    mov     eax, cr0
    or      eax, 1
    mov     cr0, eax

    ; Far jump to 32-bit Protected Mode (selector 0x18 = 32-bit code)
    jmp     dword 0x18:(TRAMP_BASE + (ap_pm32 - ap_trampoline_start))

align 4
bits 32
ap_pm32:
    mov     ax, 0x20                    ; 32-bit data selector
    mov     ds, ax
    mov     es, ax
    mov     ss, ax

    ; Load BSP's 4-level PML4 page table
    mov     eax, [TRAMP_PML4]
    mov     cr3, eax

    ; Enable PAE (CR4.PAE = bit 5)
    mov     eax, cr4
    or      eax, (1 << 5)
    mov     cr4, eax

    ; Enable Long Mode (IA32_EFER.LME = bit 8)
    mov     ecx, 0xC0000080
    rdmsr
    or      eax, (1 << 8)
    wrmsr

    ; Enable Paging (CR0.PG = bit 31)
    mov     eax, cr0
    or      eax, 0x80000000
    mov     cr0, eax

    ; Far jump to 64-bit Long Mode (selector 0x08 = 64-bit code, matching gdt64!)
    jmp     0x08:(TRAMP_BASE + (ap_lm64 - ap_trampoline_start))

align 8
bits 64
ap_lm64:
    mov     ax, 0x10                    ; 64-bit data selector (matching gdt64!)
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    mov     fs, ax
    mov     gs, ax

    mov     eax, TRAMP_ENTRY64          ; zero-extended to 64-bit 0x8F88
    mov     rax, [rax]                  ; load 64-bit ap_entry64
    jmp     rax

align 8
tramp_gdt:
    dq 0x0000000000000000               ; 0x00: Null
    dq 0x00AF9A000000FFFF               ; 0x08: 64-bit Code (L=1)
    dq 0x00CF92000000FFFF               ; 0x10: 64-bit Data
    dq 0x00CF9A000000FFFF               ; 0x18: 32-bit Code (D=1)
    dq 0x00CF92000000FFFF               ; 0x20: 32-bit Data
tramp_gdt_end:

tramp_gdtr:
    dw tramp_gdt_end - tramp_gdt - 1
    dd TRAMP_BASE + (tramp_gdt - ap_trampoline_start)
ap_trampoline_end:

; Restore default rel for any trailing code
bits 64
default rel

; ============================================================================
; SMP & Spin-Barrier State (.bss — 0 bytes in ELF file)
; ============================================================================
section .bss
alignb 64
tp_gen:            resd 1
tp_stop:           resd 1
tp_n_threads:      resq 1
tp_W:              resq 1
tp_x:              resq 1
tp_out:            resq 1
tp_M:              resq 1
tp_K:              resq 1

alignb 64
tp_done_arr:       resb OS_MAX_CPUS * 64

alignb 64
tp_next:           resd 1               ; next item of a tp_for job (own cache line)
alignb 64
tp_sleepers:       resd 1               ; APs in hlt (own cache line)
alignb 64
tp_spin_tsc:       resq 1               ; TSC ticks an AP spins before hlt
g_idle_ticks:      resd 1               ; LAPIC timer ticks of one idle hlt (0 = no timer)
g_ioapic_base:     resq 1               ; I/O APIC of the ISA IRQs (0 = none in the MADT)
n_ioapics:         resd 1               ; I/O APICs in the MADT, all masked
irq1_gsi:          resd 1
irq4_gsi:          resd 1
irq1_flags:        resd 1
irq4_flags:        resd 1

alignb 64
g_smp_apic_base:   resq 1
g_smp_total_cpus:  resd 1
g_smp_online_cpus: resd 1
smp_next_tid:      resd 1
n_ap_ids:          resd 1
bsp_apic_id:       resb 1
ap_apic_ids:       resb OS_MAX_CPUS
ap_started:        resb 256

alignb 64
ap_stacks:         resb OS_MAX_CPUS * AP_STACK_SIZE
