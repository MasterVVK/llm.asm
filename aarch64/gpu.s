// ============================================================================
// gpu.s — a client of the Mali kbase driver (CSF, interface UK 1.31) for the
// RK3588's Mali-G610 (AArch64, zero libc)
//
// The vendor kernel's /dev/mali0 is driven directly, without the vendor's
// user-space library:
// - gpu_open: open the node, VERSION_CHECK (UK 1.31), SET_FLAGS (creates the
//   context), map the tracking page, read the GPU properties (key/value
//   stream of GET_GPUPROPS) and the CSF global interface (CSG and CS counts,
//   CS registers and scoreboard slots), map the USER page (LATEST_FLUSH).
// - gpu_alloc: MEM_ALLOC then mmap of the returned cookie. A 64-bit process
//   gets SAME_VA memory, whose GPU address is its CPU address; executable
//   memory sits in the EXEC_VA zone (2^47 and up) and is mapped by its GPU
//   address as the mmap offset. The GPU is not coherent with the CPU caches:
//   see GMEM_* in gpu_defs.s and gpu_cache_clean / gpu_cache_inval. All our
//   allocations together stay under gpu_alloc_limit (GPU_ALLOC_LIMIT unless
//   the caller sets another before allocating).
// - gpu_queue_init: the event page with the sync objects (CSF event memory,
//   uncached on both sides), the ring (GPU-uncached, as panthor maps its
//   rings), a compute-only queue group, its queue: QUEUE_REGISTER,
//   QUEUE_BIND to CSI 0, one mmap of the three user I/O pages (doorbell,
//   input page with CS_INSERT, output page with CS_EXTRACT and CS_ACTIVE).
// - gpu_cs_*: instructions staged in memory; gpu_cs_tail appends the
//   completion (SYNC_SET32 of a sequence number into its sync object, system
//   scope, with error propagation, then ERROR_BARRIER); gpu_submit copies
//   them into the ring at CS_INSERT (a byte offset that only grows; the ring
//   index is the offset modulo its size), NOP-padded to 64 bytes, publishes
//   CS_INSERT, rings the doorbell and issues QUEUE_KICK (the doorbell only
//   reaches the hardware while the group is resident on a CSG slot).
// - gpu_wait: the job's sync object is checked, then ppoll on the device until the
//   deadline (the firmware's SYNC_UPDATE interrupt wakes it); each
//   notification is read and the errors of the queue group are printed.
// - gpu_import*: existing user memory made visible to the GPU. MEM_IMPORT of a
//   USER_BUFFER (read-only for the GPU) returns a cookie; its mmap reserves a
//   CPU range whose address becomes the memory's GPU address (an alias; the
//   GPU does not see it at the user's address). STICKY_RESOURCE_MAP pins the
//   pages (pin_user_pages), cleans them out of the CPU caches and maps them on
//   the GPU; STICKY_RESOURCE_UNMAP unmaps them from the GPU, but they stay
//   pinned until the munmap of the alias frees the import (gpu_import_free).
//   gpu_import (MEM_IMPORT), gpu_import_mmap, gpu_import_map,
//   gpu_import_unmap and gpu_import_free are separate calls so that each
//   phase can be timed; gpu_import_drop undoes whatever stage was reached.
//   Many imports can be live, one per slot (GS_IMP_SLOTS): gpu_import_slot
//   chooses the one those calls work on (slot 0 unless chosen).
// - gpu_close: the canonical teardown, whatever stage was reached: unmap the
//   I/O pages (unbinds the queue), QUEUE_TERMINATE, GROUP_TERMINATE, release
//   an import (unmap, then munmap), unmap and free the buffers, unmap the USER
//   and tracking pages, close. A queue is never bound twice and its I/O pages
//   are mapped once.
// Each ioctl and mmap is checked; a failure is printed as "gpu: <what>
// failed: errno N (NAME)" on stderr.
// Interface numbers and layouts: gpu_defs.s.
// ============================================================================
        .include "constants.s"
        .include "gpu_defs.s"

        .equ PROPBUF_SIZE,      4096            // GET_GPUPROPS buffer
        .equ GLB_MAX_GROUPS,    64
        .equ GLB_MAX_STREAMS,   256

// IMP_SLOT rd: rd = gpu_st plus the chosen import slot's offset, so that
// [rd, #GS_IMP_*] are that slot's fields (gpu_import_slot). Clobbers x16.
        .macro IMP_SLOT rd
        adrp    \rd, gpu_imp_sel
        ldr     x16, [\rd, :lo12:gpu_imp_sel]
        adrp    \rd, gpu_st
        add     \rd, \rd, :lo12:gpu_st
        add     \rd, \rd, x16, lsl #5
        .endm

        .text
        .global gpu_set_dev, gpu_open, gpu_info, gpu_prop, gpu_alloc, gpu_free
        .global gpu_queue_init, gpu_cs_begin, gpu_cs_emit, gpu_cs_move32
        .global gpu_cs_move48, gpu_cs_move64, gpu_cs_wait_all, gpu_cs_tail
        .global gpu_cs_dump, gpu_submit, gpu_wait, gpu_close, gpu_cache_clean
        .global gpu_sync_off
        .global gpu_cache_inval, gpu_write_hex, gpu_kv, gpu_err, gpu_st
        .global gpu_import, gpu_import_mmap, gpu_import_map, gpu_import_unmap
        .global gpu_import_free, gpu_import_drop, gpu_alloc_limit, gpu_import_rw
        .global gpu_import_slot

// void gpu_set_dev(const char *path x0): the node gpu_open opens (default
// /dev/mali0)
gpu_set_dev:
        ADR_L   x9, gpu_st
        str     x0, [x9, #GS_DEV]
        ret

// --- the device's system calls ---------------------------------------------
// Weak, so that a test build can link a fake driver in their place; the
// calls clobber what a function call may (x0-x18).
        .weak   gpu_sys_openat, gpu_sys_ioctl, gpu_sys_mmap, gpu_sys_munmap
        .weak   gpu_sys_close, gpu_sys_ppoll, gpu_sys_read
gpu_sys_openat:
        SYSCALL SYS_openat
        ret
gpu_sys_ioctl:
        SYSCALL SYS_ioctl
        ret
gpu_sys_mmap:
        SYSCALL SYS_mmap
        ret
gpu_sys_munmap:
        SYSCALL SYS_munmap
        ret
gpu_sys_close:
        SYSCALL SYS_close
        ret
gpu_sys_ppoll:
        SYSCALL SYS_ppoll
        ret
gpu_sys_read:
        SYSCALL SYS_read
        ret

// --- printing -----------------------------------------------------------------

// void gpu_write_hex(int fd x0, uint64 v x1, uint64 digits x2): "0x" and v in
// hex, zero-padded to digits (0: as few as needed, at most 16)
gpu_write_hex:
        stp     x29, x30, [sp, #-48]!
        cmp     x2, #16
        mov     x3, #16
        csel    x2, x2, x3, ls
        add     x4, sp, #48             // the text grows down from sp + 48
        mov     x5, x4
        mov     x6, #0
1:      and     x7, x1, #0xf
        add     x8, x7, #'0'
        add     x3, x7, #('a' - 10)
        cmp     x7, #10
        csel    x7, x8, x3, lo
        strb    w7, [x5, #-1]!
        lsr     x1, x1, #4
        add     x6, x6, #1
        cbnz    x1, 1b
        cmp     x6, x2
        b.lo    1b
        mov     w7, #'x'
        strb    w7, [x5, #-1]!
        mov     w7, #'0'
        strb    w7, [x5, #-1]!
        mov     x1, x5
        sub     x2, x4, x5
        bl      sys_write_all
        ldp     x29, x30, [sp], #48
        ret

// void gpu_kv(const char *label x0, uint64 v x1, uint64 dec x2): label, then v
// in decimal (dec != 0) or hex, then a newline, on stdout
gpu_kv:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x0, #1
        mov     x1, x19
        bl      write_cstr
        mov     x0, #1
        mov     x1, x20
        cbz     x21, 1f
        bl      write_u64
        b       2f
1:      mov     x2, #0
        bl      gpu_write_hex
2:      mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// const char *gpu_errname(uint64 errno x0) -> " (NAME)" or 0. Leaf.
gpu_errname:
        ADR_L   x9, errno_tab
1:      ldp     x10, x11, [x9], #16
        cbz     x10, 2f
        cmp     x10, x0
        b.ne    1b
        mov     x0, x11
        ret
2:      mov     x0, #0
        ret

// int64 gpu_err(const char *what x0, int64 err x1) -> err: prints "gpu: what
// failed: errno N (NAME)" on stderr
gpu_err:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        mov     x0, #2
        ADR_L   x1, s_gpu
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, s_failed
        bl      write_cstr
        mov     x0, #2
        neg     x1, x20
        bl      write_u64
        neg     x0, x20
        bl      gpu_errname
        cbz     x0, 1f
        mov     x1, x0
        mov     x0, #2
        bl      write_cstr
1:      mov     x0, #2
        ADR_L   x1, s_nl
        bl      write_cstr
        mov     x0, x20
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// --- checked syscalls ---------------------------------------------------------

// int64 gpu_ioctl(uint64 request x0, void *arg x1, const char *what x2) ->
// the kernel's result (>= 0) or -errno (printed)
gpu_ioctl:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x2
        mov     x2, x1
        mov     x1, x0
        ADR_L   x9, gpu_st
        ldr     x0, [x9, #GS_FD]
        bl      gpu_sys_ioctl
        tbz     x0, #63, 1f
        mov     x1, x0
        mov     x0, x19
        bl      gpu_err
1:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void *gpu_mmap(uint64 len x0, uint64 prot x1, uint64 offset x2, const char
// *what x3) -> address or -errno (printed): MAP_SHARED of the device
gpu_mmap:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x3
        mov     x5, x2
        mov     x2, x1
        mov     x1, x0
        mov     x0, #0
        mov     x3, #MAP_SHARED
        ADR_L   x9, gpu_st
        ldr     x4, [x9, #GS_FD]
        bl      gpu_sys_mmap
        cmn     x0, #4095               // -4095 .. -1: an error
        b.lo    1f
        mov     x1, x0
        mov     x0, x19
        bl      gpu_err
1:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// int64 gpu_munmap(void *p x0, uint64 len x1, const char *what x2) -> 0 or
// -errno (printed)
gpu_munmap:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x2
        bl      gpu_sys_munmap
        tbz     x0, #63, 1f
        mov     x1, x0
        mov     x0, x19
        bl      gpu_err
1:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gpu_zero(void *p x0, uint64 len x1): len a multiple of 8. Leaf.
gpu_zero:
        cbz     x1, 2f
1:      str     xzr, [x0], #8
        subs    x1, x1, #8
        b.hi    1b
2:      ret

// void gpu_set_flag(uint64 bit x0) / gpu_clear_flag: GS_FLAGS. Leaves.
gpu_set_flag:
        ADR_L   x9, gpu_st
        ldr     x10, [x9, #GS_FLAGS]
        orr     x10, x10, x0
        str     x10, [x9, #GS_FLAGS]
        ret
gpu_clear_flag:
        ADR_L   x9, gpu_st
        ldr     x10, [x9, #GS_FLAGS]
        bic     x10, x10, x0
        str     x10, [x9, #GS_FLAGS]
        ret

// --- open -----------------------------------------------------------------------

// int64 gpu_open(void) -> 0 or -errno (printed). Whatever succeeded before a
// failure is undone by gpu_close.
gpu_open:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, gpu_st
        ADR_L   x20, gpu_ioc
        ldr     x21, [x19, #GS_DEV]
        cbnz    x21, 1f
        ADR_L   x21, s_dev
        str     x21, [x19, #GS_DEV]
1:      mov     x0, #AT_FDCWD
        mov     x1, x21
        ldr     x2, =O_RDWR_CLOEXEC
        mov     x3, #0
        bl      gpu_sys_openat
        tbz     x0, #63, 2f
        mov     x22, x0
        mov     x0, #2
        ADR_L   x1, s_gpu_dev
        bl      write_cstr
        mov     x0, #2
        mov     x1, x21
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, s_nl
        bl      write_cstr
        ADR_L   x0, s_open
        mov     x1, x22
        bl      gpu_err
        b       .Lgo_ret
2:      str     x0, [x19, #GS_FD]
        mov     x0, #GSF_OPEN
        bl      gpu_set_flag
        // VERSION_CHECK: the kernel answers min(its minor, ours)
        mov     w9, #UK_MAJOR
        strh    w9, [x20]
        mov     w9, #UK_MINOR
        strh    w9, [x20, #2]
        ldr     x0, =KB_VERSION_CHECK
        mov     x1, x20
        ADR_L   x2, s_version
        bl      gpu_ioctl
        tbnz    x0, #63, .Lgo_ret
        ldrh    w9, [x20]
        ldrh    w10, [x20, #2]
        str     x10, [x19, #GS_UK_MINOR]
        cmp     w9, #UK_MAJOR
        b.eq    3f
        ADR_L   x0, s_version_major
        mov     x1, #-71                // EPROTO
        bl      gpu_err
        b       .Lgo_ret
3:      str     wzr, [x20]              // SET_FLAGS 0: creates the context
        ldr     x0, =KB_SET_FLAGS
        mov     x1, x20
        ADR_L   x2, s_set_flags
        bl      gpu_ioctl
        tbnz    x0, #63, .Lgo_ret
        mov     x0, #4096               // the tracking page, as the vendor library maps it
        mov     x1, #PROT_NONE
        mov     x2, #MH_TRACKING
        ADR_L   x3, s_mmap_tracking
        bl      gpu_mmap
        cmn     x0, #4095
        b.hs    .Lgo_ret
        str     x0, [x19, #GS_TRACK]
        mov     x0, #GSF_TRACK
        bl      gpu_set_flag
        bl      gpu_read_props
        tbnz    x0, #63, .Lgo_ret
        bl      gpu_read_glb
        tbnz    x0, #63, .Lgo_ret
        mov     x0, #4096               // the USER page: LATEST_FLUSH
        mov     x1, #PROT_READ
        ldr     x2, =MH_USER_REG
        ADR_L   x3, s_mmap_user
        bl      gpu_mmap
        cmn     x0, #4095
        b.hs    .Lgo_ret
        str     x0, [x19, #GS_USER]
        mov     x0, #GSF_USER
        bl      gpu_set_flag
        mov     x0, #0
.Lgo_ret:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// int64 gpu_read_props(void) -> 0 or -errno: GET_GPUPROPS (size, then data)
// into GS_PROPS / GS_PRESENT. Each entry: u32 key = id << 2 | size code
// (0..3: 1, 2, 4, 8 bytes), then the little-endian value, unaligned.
gpu_read_props:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, gpu_st
        ADR_L   x20, gpu_ioc
        stp     xzr, xzr, [x20]
        ldr     x0, =KB_GET_GPUPROPS
        mov     x1, x20
        ADR_L   x2, s_props
        bl      gpu_ioctl
        tbnz    x0, #63, 9f
        cbz     x0, 8f
        cmp     x0, #PROPBUF_SIZE
        b.hi    8f
        mov     x21, x0
        ADR_L   x22, gpu_propbuf
        str     x22, [x20]
        str     w21, [x20, #8]
        str     wzr, [x20, #12]
        ldr     x0, =KB_GET_GPUPROPS
        mov     x1, x20
        ADR_L   x2, s_props
        bl      gpu_ioctl
        tbnz    x0, #63, 9f
        cmp     x0, x21
        csel    x21, x0, x21, lo
        mov     x9, x22                 // p
        add     x10, x22, x21           // end
        add     x11, x19, #GS_PROPS
        add     x12, x19, #GS_PRESENT
1:      add     x13, x9, #4
        cmp     x13, x10
        b.hi    7f
        ldr     w14, [x9]
        mov     x9, x13
        and     x15, x14, #3
        lsr     x14, x14, #2            // id
        mov     x16, #1
        lsl     x16, x16, x15           // bytes of the value
        add     x13, x9, x16
        cmp     x13, x10
        b.hi    7f
        cmp     x15, #1
        b.hi    3f
        b.eq    2f
        ldrb    w17, [x9]
        b       5f
2:      ldrh    w17, [x9]
        b       5f
3:      cmp     x15, #2
        b.ne    4f
        ldr     w17, [x9]
        b       5f
4:      ldr     x17, [x9]
5:      mov     x9, x13
        cmp     x14, #GP_MAX_ID
        b.hs    1b
        str     x17, [x11, x14, lsl #3]
        lsr     x15, x14, #6
        mov     x16, #1
        lsl     x16, x16, x14           // lsl uses id mod 64
        ldr     x13, [x12, x15, lsl #3]
        orr     x13, x13, x16
        str     x13, [x12, x15, lsl #3]
        b       1b
7:      mov     x0, #0
        b       9f
8:      ADR_L   x0, s_props_size
        mov     x1, #-22                // EINVAL
        bl      gpu_err
9:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// int64 gpu_read_glb(void) -> 0 or -errno: CS_GET_GLB_IFACE (counts, then the
// arrays); CSG 0 and CS 0 describe them all (as the kernel assumes)
gpu_read_glb:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, gpu_st
        ADR_L   x20, gpu_ioc
        stp     xzr, xzr, [x20]
        str     xzr, [x20, #16]
        ldr     x0, =KB_CS_GET_GLB_IFACE
        mov     x1, x20
        ADR_L   x2, s_glb
        bl      gpu_ioctl
        tbnz    x0, #63, 9f
        ldr     w9, [x20, #GLB_OUT_VERSION]
        str     w9, [x19, #GS_GLB_VERSION]
        ldr     w9, [x20, #GLB_OUT_FEATURES]
        str     w9, [x19, #GS_GLB_FEATURES]
        ldr     w9, [x20, #GLB_OUT_GROUP_NUM]
        str     w9, [x19, #GS_GROUP_NUM]
        ldr     w10, [x20, #GLB_OUT_STREAM_NUM]
        str     w10, [x19, #GS_STREAM_NUM]
        cbz     w9, 8f
        cbz     w10, 8f
        mov     w11, #GLB_MAX_GROUPS
        cmp     w9, w11
        csel    w9, w9, w11, lo
        mov     w11, #GLB_MAX_STREAMS
        cmp     w10, w11
        csel    w10, w10, w11, lo
        str     w9, [x20, #GLB_IN_MAX_GROUPS]
        str     w10, [x20, #GLB_IN_MAX_STREAMS]
        ADR_L   x11, gpu_glb_groups
        str     x11, [x20, #GLB_IN_GROUPS_PTR]
        ADR_L   x11, gpu_glb_streams
        str     x11, [x20, #GLB_IN_STREAMS_PTR]
        ldr     x0, =KB_CS_GET_GLB_IFACE
        mov     x1, x20
        ADR_L   x2, s_glb
        bl      gpu_ioctl
        tbnz    x0, #63, 9f
        ADR_L   x11, gpu_glb_groups
        ldp     w12, w13, [x11]         // CSG 0: features, streams
        ldr     w14, [x11, #8]          // suspend buffer size
        str     w12, [x19, #GS_CSG_FEATURES]
        str     w13, [x19, #GS_CSG_STREAMS]
        str     w14, [x19, #GS_CSG_SUSPEND]
        ADR_L   x11, gpu_glb_streams
        ldr     w12, [x11]              // CS 0: features
        str     w12, [x19, #GS_CS_FEATURES]
        and     w13, w12, #0xff
        add     w13, w13, #1            // registers
        str     w13, [x19, #GS_CS_REGS]
        ubfx    w14, w12, #8, #8        // scoreboard slots
        str     w14, [x19, #GS_SB_COUNT]
        cmp     w14, #0
        mov     w15, #8
        csel    w15, w14, w15, ne
        cmp     w15, #16
        mov     w16, #16
        csel    w15, w15, w16, ls
        mov     w16, #1
        lsl     w16, w16, w15
        sub     w16, w16, #1
        str     w16, [x19, #GS_SB_MASK]
        cmp     w13, #CS_REGS_NEEDED    // ours are r40..r47
        b.lo    7f
        tbz     w12, #16, 6f            // the compute iterator
        mov     x0, #0
        b       9f
6:      ADR_L   x0, s_glb_compute
        mov     x1, #-19                // ENODEV
        bl      gpu_err
        b       9f
7:      ADR_L   x0, s_glb_regs
        mov     x1, #-19
        bl      gpu_err
        b       9f
8:      ADR_L   x0, s_glb_empty
        mov     x1, #-19
        bl      gpu_err
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 gpu_prop(uint64 id x0) -> x0 value, x1 1 if the kernel reported it.
// Leaf.
gpu_prop:
        cmp     x0, #GP_MAX_ID
        b.hs    1f
        ADR_L   x9, gpu_st
        add     x10, x9, #GS_PRESENT
        lsr     x11, x0, #6
        ldr     x11, [x10, x11, lsl #3]
        lsr     x11, x11, x0
        and     x1, x11, #1
        add     x10, x9, #GS_PROPS
        ldr     x0, [x10, x0, lsl #3]
        ret
1:      mov     x0, #0
        mov     x1, #0
        ret

// uint64 gpu_popcount(uint64 x0) -> bits set. Leaf.
gpu_popcount:
        fmov    d0, x0
        cnt     v0.8b, v0.8b
        addv    b0, v0.8b
        fmov    w0, s0
        ret

// void gpu_info(void): the interface, the driver's version, the properties
// of prop_tab, the derived core count, core id range and VA bits, the CSF
// global interface, LATEST_FLUSH, on stdout
gpu_info:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, gpu_st
        ADR_L   x0, s_i_uk
        ldr     x1, [x19, #GS_UK_MINOR]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x20, gpu_ioc            // GET_DDK_VERSION into gpu_note
        ADR_L   x21, gpu_note
        stp     xzr, xzr, [x21]
        stp     xzr, xzr, [x21, #16]
        stp     xzr, xzr, [x21, #32]
        stp     xzr, xzr, [x21, #48]
        str     x21, [x20]
        mov     x9, #(NOTE_SIZE - 1)
        str     x9, [x20, #8]           // size, padding 0
        ldr     x0, =KB_GET_DDK_VERSION
        mov     x1, x20
        ADR_L   x2, s_ddk
        bl      gpu_ioctl
        tbnz    x0, #63, 1f
        mov     x0, #1
        ADR_L   x1, s_i_ddk
        bl      write_cstr
        mov     x0, #1
        mov     x1, x21
        bl      write_cstr
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
1:      ADR_L   x20, prop_tab
2:      ldp     x0, x21, [x20], #24     // id, label
        cbz     x21, 3f
        bl      gpu_prop
        cbz     x1, 2b
        mov     x1, x0
        mov     x0, x21
        ldur    x2, [x20, #-8]          // decimal?
        bl      gpu_kv
        b       2b
3:      mov     x0, #GP_SHADER_PRESENT
        bl      gpu_prop
        mov     x21, x0
        bl      gpu_popcount
        mov     x1, x0
        ADR_L   x0, s_i_cores
        mov     x2, #1
        bl      gpu_kv
        clz     x9, x21
        mov     x10, #64
        sub     x1, x10, x9
        ADR_L   x0, s_i_core_range
        mov     x2, #1
        bl      gpu_kv
        mov     x0, #GP_MMU_FEATURES
        bl      gpu_prop
        and     x1, x0, #0xff
        ADR_L   x0, s_i_va_bits
        mov     x2, #1
        bl      gpu_kv
        mov     x0, #GP_THREAD_FEATURES
        bl      gpu_prop
        lsr     x1, x0, #24
        and     x1, x1, #0xff
        ADR_L   x0, s_i_tasks
        mov     x2, #1
        bl      gpu_kv
        ldr     w21, [x19, #GS_GLB_VERSION]
        mov     x0, #1                  // CSF interface version: major.minor.patch
        ADR_L   x1, s_i_glb_version
        bl      write_cstr
        mov     x0, #1
        lsr     x1, x21, #24
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_dot
        bl      write_cstr
        mov     x0, #1
        ubfx    x1, x21, #16, #8
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_dot
        bl      write_cstr
        mov     x0, #1
        and     x1, x21, #0xffff
        bl      write_u64
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        ADR_L   x0, s_i_glb_features
        ldr     w1, [x19, #GS_GLB_FEATURES]
        mov     x2, #0
        bl      gpu_kv
        ADR_L   x0, s_i_groups
        ldr     w1, [x19, #GS_GROUP_NUM]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_i_streams
        ldr     w1, [x19, #GS_STREAM_NUM]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_i_csg_features
        ldr     w1, [x19, #GS_CSG_FEATURES]
        mov     x2, #0
        bl      gpu_kv
        ADR_L   x0, s_i_csg_streams
        ldr     w1, [x19, #GS_CSG_STREAMS]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_i_csg_suspend
        ldr     w1, [x19, #GS_CSG_SUSPEND]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_i_cs_features
        ldr     w1, [x19, #GS_CS_FEATURES]
        mov     x2, #0
        bl      gpu_kv
        ADR_L   x0, s_i_cs_regs
        ldr     w1, [x19, #GS_CS_REGS]
        mov     x2, #1
        bl      gpu_kv
        ADR_L   x0, s_i_sb
        ldr     w1, [x19, #GS_SB_COUNT]
        mov     x2, #1
        bl      gpu_kv
        ldr     x9, [x19, #GS_FLAGS]
        tbz     x9, #2, 4f              // GSF_USER
        ldr     x9, [x19, #GS_USER]
        ldr     w1, [x9, #USER_LATEST_FLUSH]
        ADR_L   x0, s_i_flush
        mov     x2, #0
        bl      gpu_kv
4:      ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// --- memory ---------------------------------------------------------------------

// void *gpu_alloc(uint64 bytes x0, uint64 flags x1) -> x0 CPU address (0 on
// failure, printed), x1 GPU address, x2 the flags the kernel returned (its
// BM_CACHED_CPU says whether the CPU mapping is cached)
gpu_alloc:
        stp     x29, x30, [sp, #-80]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        ADR_L   x19, gpu_st
        add     x20, x0, #4095
        lsr     x20, x20, #12           // pages
        cmp     x20, #0
        csinc   x20, x20, xzr, ne       // at least one
        mov     x21, x1
        lsl     x22, x20, #12           // bytes
        ldr     x9, [x19, #GS_TOTAL]
        add     x9, x9, x22
        ADR_L   x10, gpu_alloc_limit
        ldr     x10, [x10]
        cmp     x9, x10
        b.hi    .Lga_limit
        ldr     x9, [x19, #GS_NALLOC]
        cmp     x9, #GPU_MAX_ALLOCS
        b.hs    .Lga_limit
        ADR_L   x23, gpu_ioc
        stp     x20, x20, [x23]         // va_pages, commit_pages
        stp     xzr, x21, [x23, #16]    // extension, flags
        ldr     x0, =KB_MEM_ALLOC
        mov     x1, x23
        ADR_L   x2, s_mem_alloc
        bl      gpu_ioctl
        tbnz    x0, #63, .Lga_fail
        ldp     x24, x25, [x23]         // flags out, cookie or GPU address
        mov     x0, x22
        mov     x1, #PROT_RW
        mov     x2, x25
        ADR_L   x3, s_mmap_mem
        bl      gpu_mmap
        cmn     x0, #4095
        b.hs    .Lga_unwind
        mov     x26, x0
        tst     x24, #BM_SAME_VA
        csel    x25, x26, x25, ne       // SAME_VA: the GPU address is the CPU's
        ldr     x9, [x19, #GS_NALLOC]
        add     x10, x19, #GS_ALLOCS
        add     x10, x10, x9, lsl #5
        stp     x26, x25, [x10, #AL_CPU]
        stp     x22, x24, [x10, #AL_SIZE]
        add     x9, x9, #1
        str     x9, [x19, #GS_NALLOC]
        ldr     x9, [x19, #GS_TOTAL]
        add     x9, x9, x22
        str     x9, [x19, #GS_TOTAL]
        mov     x0, x26
        mov     x1, x25
        mov     x2, x24
        b       .Lga_ret
.Lga_unwind:                            // the region whose mapping failed
        ADR_L   x9, gpu_ioc
        str     x25, [x9]
        ldr     x0, =KB_MEM_FREE
        mov     x1, x9
        ADR_L   x2, s_mem_free
        bl      gpu_ioctl
        b       .Lga_fail
.Lga_limit:
        ADR_L   x0, s_alloc_limit
        mov     x1, #-12                // ENOMEM
        bl      gpu_err
.Lga_fail:
        mov     x0, #0
        mov     x1, #0
        mov     x2, #0
.Lga_ret:
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret

// int64 gpu_free(void *cpu x0) -> 0 or -errno: munmap (which frees a SAME_VA
// region), MEM_FREE for the others (executable memory)
gpu_free:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, gpu_st
        ldr     x9, [x19, #GS_NALLOC]
        add     x10, x19, #GS_ALLOCS
        mov     x11, #0
1:      cmp     x11, x9
        b.hs    8f
        add     x20, x10, x11, lsl #5
        ldr     x12, [x20, #AL_CPU]
        cmp     x12, x0
        b.eq    2f
        add     x11, x11, #1
        b       1b
2:      ldp     x21, x22, [x20, #AL_CPU] // CPU, GPU address
        ldp     x23, x24, [x20, #AL_SIZE] // bytes, flags
        mov     x0, x21
        mov     x1, x23
        ADR_L   x2, s_munmap_mem
        bl      gpu_munmap
        mov     x21, x0                 // the first error
        tst     x24, #BM_SAME_VA
        b.ne    3f
        ADR_L   x9, gpu_ioc
        str     x22, [x9]
        ldr     x0, =KB_MEM_FREE
        mov     x1, x9
        ADR_L   x2, s_mem_free
        bl      gpu_ioctl
        cmp     x21, #0
        csel    x21, x0, x21, eq
3:      ldr     x9, [x19, #GS_NALLOC]   // the last entry takes this one's place
        sub     x9, x9, #1
        str     x9, [x19, #GS_NALLOC]
        add     x10, x19, #GS_ALLOCS
        add     x10, x10, x9, lsl #5
        ldp     x11, x12, [x10]
        ldp     x13, x14, [x10, #16]
        stp     x11, x12, [x20]
        stp     x13, x14, [x20, #16]
        ldr     x9, [x19, #GS_TOTAL]
        sub     x9, x9, x23
        str     x9, [x19, #GS_TOTAL]
        mov     x0, x21
        b       9f
8:      ADR_L   x0, s_free_unknown
        mov     x1, #-22
        bl      gpu_err
9:      ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void gpu_cache_clean(void *p x0, uint64 len x1): DC CVAC over the lines,
// then DSB — what the CPU wrote into a cached buffer reaches memory before
// the GPU reads it. Leaf.
gpu_cache_clean:
        mrs     x9, ctr_el0
        ubfx    x9, x9, #16, #4         // DminLine: log2 of words
        mov     x10, #4
        lsl     x10, x10, x9            // line bytes
        add     x1, x0, x1
        sub     x11, x10, #1
        bic     x0, x0, x11
1:      cmp     x0, x1
        b.hs    2f
        dc      cvac, x0
        add     x0, x0, x10
        b       1b
2:      dsb     sy
        ret

// void gpu_cache_inval(void *p x0, uint64 len x1): DC CIVAC (EL0 may not
// invalidate without cleaning) over the lines, then DSB — after the GPU
// wrote a cached buffer and before the CPU reads it. Leaf.
gpu_cache_inval:
        mrs     x9, ctr_el0
        ubfx    x9, x9, #16, #4
        mov     x10, #4
        lsl     x10, x10, x9
        add     x1, x0, x1
        sub     x11, x10, #1
        bic     x0, x0, x11
        dsb     sy
1:      cmp     x0, x1
        b.hs    2f
        dc      civac, x0
        add     x0, x0, x10
        b       1b
2:      dsb     sy
        ret

// --- existing memory (import) ------------------------------------------------

// void gpu_import_slot(uint64 slot x0): the import slot (below GS_IMP_SLOTS)
// that the gpu_import* calls work on from now. Leaf.
gpu_import_slot:
        ADR_L   x9, gpu_imp_sel
        str     x0, [x9]
        ret

// int64 gpu_import(void *p x0, uint64 len x1) -> 0 or -errno (printed):
// MEM_IMPORT of p .. p + len as a USER_BUFFER, read-only for the GPU. The
// kernel touches the pages (they must exist) but pins nothing; it returns a
// cookie and the size in whole pages (GS_IMP_BYTES). One import at a time
// per slot (gpu_import_slot). gpu_import_rw: the same, writable by the GPU
// too.
gpu_import_rw:
        ldr     x2, =GMEM_IMPORT_RW
        b       1f
gpu_import:
        ldr     x2, =GMEM_IMPORT_RO
1:      stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        IMP_SLOT x19
        ADR_L   x20, gpu_ioc
        ldr     x9, [x19, #GS_IMP_STATE]
        cbnz    x9, 2f
        stp     x0, x1, [x20, #64]      // struct base_mem_import_user_buffer
        str     x2, [x20]               // flags
        add     x9, x20, #64
        str     x9, [x20, #8]           // phandle
        mov     x9, #IMPORT_USER_BUFFER // type, padding 0
        str     x9, [x20, #16]
        ldr     x0, =KB_MEM_IMPORT
        mov     x1, x20
        ADR_L   x2, s_mem_import
        bl      gpu_ioctl
        tbnz    x0, #63, 3f
        ldp     x9, x10, [x20]          // flags out, cookie
        ldr     x11, [x20, #16]         // va_pages
        lsl     x11, x11, #12
        str     x11, [x19, #GS_IMP_BYTES]
        str     x10, [x19, #GS_IMP_COOKIE]
        mov     x12, #IMP_COOKIE
        str     x12, [x19, #GS_IMP_STATE]
        tst     x9, #BM_NEED_MMAP       // a 64-bit process always gets a cookie
        mov     x0, #0
        b.ne    3f
        ADR_L   x0, s_import_nocookie
        mov     x1, #-22
        bl      gpu_err
        str     x0, [sp, #-16]!
        bl      gpu_import_drop
        ldr     x0, [sp], #16
        b       3f
2:      ADR_L   x0, s_import_busy
        mov     x1, #-16
        bl      gpu_err
3:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void *gpu_import_mmap(void) -> the alias (0 on failure, printed): mmap of
// the import's cookie (PROT_READ, exactly its size). The CPU range it reserves
// is the memory's GPU address.
gpu_import_mmap:
        stp     x29, x30, [sp, #-16]!
        IMP_SLOT x9
        ldr     x10, [x9, #GS_IMP_STATE]
        cmp     x10, #IMP_COOKIE
        b.ne    1f
        ldr     x0, [x9, #GS_IMP_BYTES]
        mov     x1, #PROT_READ
        ldr     x2, [x9, #GS_IMP_COOKIE]
        ADR_L   x3, s_mmap_import
        bl      gpu_mmap
        cmn     x0, #4095
        b.hs    2f
        IMP_SLOT x9
        str     x0, [x9, #GS_IMP_ALIAS]
        mov     x10, #IMP_ALIAS
        str     x10, [x9, #GS_IMP_STATE]
        b       3f
1:      ADR_L   x0, s_import_state
        mov     x1, #-22
        bl      gpu_err
2:      mov     x0, #0
3:      ldp     x29, x30, [sp], #16
        ret

// int64 gpu_import_sticky(uint64 request x0, const char *what x1) -> 0 or
// -errno: STICKY_RESOURCE_MAP or _UNMAP of the import's alias
gpu_import_sticky:
        stp     x29, x30, [sp, #-16]!
        mov     x2, x1
        IMP_SLOT x9
        ADR_L   x10, gpu_ioc
        ldr     x11, [x9, #GS_IMP_ALIAS]
        str     x11, [x10, #64]         // the array of one GPU address
        mov     x11, #1
        str     x11, [x10]              // count
        add     x11, x10, #64
        str     x11, [x10, #8]          // address of the array
        mov     x1, x10
        bl      gpu_ioctl
        ldp     x29, x30, [sp], #16
        ret

// int64 gpu_import_map(void) -> 0 or -errno: pin the import's pages, clean
// them out of the CPU caches and map them on the GPU
gpu_import_map:
        stp     x29, x30, [sp, #-16]!
        IMP_SLOT x9
        ldr     x10, [x9, #GS_IMP_STATE]
        cmp     x10, #IMP_ALIAS
        b.ne    1f
        ldr     x0, =KB_STICKY_MAP
        ADR_L   x1, s_sticky_map
        bl      gpu_import_sticky
        tbnz    x0, #63, 2f
        IMP_SLOT x9
        mov     x10, #IMP_MAPPED
        str     x10, [x9, #GS_IMP_STATE]
        b       2f
1:      ADR_L   x0, s_import_state
        mov     x1, #-22
        bl      gpu_err
2:      ldp     x29, x30, [sp], #16
        ret

// int64 gpu_import_unmap(void) -> 0 or -errno: unmap the import from the GPU;
// its pages stay pinned until gpu_import_free
gpu_import_unmap:
        stp     x29, x30, [sp, #-16]!
        IMP_SLOT x9
        ldr     x10, [x9, #GS_IMP_STATE]
        cmp     x10, #IMP_MAPPED
        b.ne    1f
        ldr     x0, =KB_STICKY_UNMAP
        ADR_L   x1, s_sticky_unmap
        bl      gpu_import_sticky
        tbnz    x0, #63, 2f
        IMP_SLOT x9
        mov     x10, #IMP_ALIAS
        str     x10, [x9, #GS_IMP_STATE]
        b       2f
1:      ADR_L   x0, s_import_state
        mov     x1, #-22
        bl      gpu_err
2:      ldp     x29, x30, [sp], #16
        ret

// int64 gpu_import_free(void) -> 0 or -errno: munmap of the alias, which
// frees the import and unpins its pages (after gpu_import_unmap)
gpu_import_free:
        stp     x29, x30, [sp, #-16]!
        IMP_SLOT x9
        ldr     x10, [x9, #GS_IMP_STATE]
        cmp     x10, #IMP_ALIAS
        b.ne    1f
        str     xzr, [x9, #GS_IMP_STATE]
        ldr     x0, [x9, #GS_IMP_ALIAS]
        ldr     x1, [x9, #GS_IMP_BYTES]
        ADR_L   x2, s_munmap_import
        bl      gpu_munmap
        b       2f
1:      ADR_L   x0, s_import_state
        mov     x1, #-22
        bl      gpu_err
2:      ldp     x29, x30, [sp], #16
        ret

// void gpu_import_drop(void): whatever stage the import reached, undo it:
// unmap from the GPU, munmap the alias, or MEM_FREE a cookie never mapped
gpu_import_drop:
        stp     x29, x30, [sp, #-16]!
        IMP_SLOT x9
        ldr     x10, [x9, #GS_IMP_STATE]
        cmp     x10, #IMP_MAPPED
        b.ne    1f
        bl      gpu_import_unmap
        IMP_SLOT x9                     // even if that failed, the munmap frees it
        mov     x10, #IMP_ALIAS
        str     x10, [x9, #GS_IMP_STATE]
1:      cmp     x10, #IMP_ALIAS
        b.ne    2f
        bl      gpu_import_free
        b       3f
2:      cmp     x10, #IMP_COOKIE
        b.ne    3f
        str     xzr, [x9, #GS_IMP_STATE]
        ADR_L   x0, gpu_ioc
        ldr     x10, [x9, #GS_IMP_COOKIE]
        str     x10, [x0]
        mov     x1, x0
        ldr     x0, =KB_MEM_FREE
        ADR_L   x2, s_mem_free
        bl      gpu_ioctl
3:      ldp     x29, x30, [sp], #16
        ret

// --- the queue --------------------------------------------------------------------

// int64 gpu_queue_init(void) -> 0 or -errno: the event page, the ring, a
// compute-only queue group, its queue (register, bind to CSI 0, map its I/O
// pages once)
gpu_queue_init:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, gpu_st
        ADR_L   x20, gpu_ioc
        mov     x0, #4096
        ldr     x1, =GMEM_EVENT
        bl      gpu_alloc
        cbz     x0, .Lqi_nomem
        str     x0, [x19, #GS_EVT_CPU]
        str     x1, [x19, #GS_EVT_GPU]
        and     x2, x2, #BM_CACHED_CPU
        str     x2, [x19, #GS_EVT_CACHED]
        stp     xzr, xzr, [x0]          // the words that gputest's cs test
        stp     xzr, xzr, [x0, #16]     // stores
        cbz     x2, 1f
        mov     x1, #32
        bl      gpu_cache_clean
1:      dsb     sy
        mov     x0, #CS_RING_SIZE
        ldr     x1, =GMEM_RING
        bl      gpu_alloc
        cbz     x0, .Lqi_nomem
        str     x0, [x19, #GS_RING_CPU]
        str     x1, [x19, #GS_RING_GPU]
        mov     x0, x20                 // the group: compute endpoints only
        mov     x1, #GC_SIZE
        bl      gpu_zero
        mov     x9, #-1                 // the kernel ANDs this with the cores present
        str     x9, [x20, #GC_COMPUTE_MASK]
        mov     w9, #1
        strb    w9, [x20, #GC_CS_MIN]
        strb    w9, [x20, #GC_PRIORITY] // medium
        strb    w9, [x20, #GC_FAULT_REPORT]
        mov     x0, #GP_SHADER_PRESENT
        bl      gpu_prop
        bl      gpu_popcount
        cmp     x0, #0
        mov     x9, #4
        csel    x0, x0, x9, ne
        strb    w0, [x20, #GC_COMPUTE_MAX]
        ldr     x0, =KB_CS_GROUP_CREATE
        mov     x1, x20
        ADR_L   x2, s_group_create
        bl      gpu_ioctl
        tbnz    x0, #63, .Lqi_ret
        ldrb    w9, [x20, #GC_OUT_HANDLE]
        str     x9, [x19, #GS_GROUP]
        mov     x0, #GSF_GROUP
        bl      gpu_set_flag
        ldr     x9, [x19, #GS_RING_GPU] // QUEUE_REGISTER: the ring, priority 1
        str     x9, [x20]
        mov     x9, #CS_RING_SIZE
        str     w9, [x20, #8]
        mov     w9, #1
        str     w9, [x20, #12]
        ldr     x0, =KB_CS_QUEUE_REGISTER
        mov     x1, x20
        ADR_L   x2, s_queue_register
        bl      gpu_ioctl
        tbnz    x0, #63, .Lqi_ret
        mov     x0, #GSF_QUEUE
        bl      gpu_set_flag
        ldr     x9, [x19, #GS_RING_GPU] // QUEUE_BIND: the group, CSI 0
        str     x9, [x20]
        ldr     x9, [x19, #GS_GROUP]
        str     x9, [x20, #8]
        ldr     x0, =KB_CS_QUEUE_BIND
        mov     x1, x20
        ADR_L   x2, s_queue_bind
        bl      gpu_ioctl
        tbnz    x0, #63, .Lqi_ret
        ldr     x2, [x20]               // mmap_handle of the I/O pages
        mov     x0, #IO_PAGES_SIZE
        mov     x1, #PROT_RW
        ADR_L   x3, s_mmap_io
        bl      gpu_mmap
        cmn     x0, #4095
        b.hs    .Lqi_ret
        str     x0, [x19, #GS_IO]
        mov     x0, #GSF_IO
        bl      gpu_set_flag
        ldr     x9, [x19, #GS_IO]
        str     xzr, [x9, #IO_INSERT]
        str     xzr, [x9, #IO_EXTRACT_INIT]
        dsb     st
        str     xzr, [x19, #GS_INSERT]
        str     xzr, [x19, #GS_SEQ]
        mov     x0, #0
        b       .Lqi_ret
.Lqi_nomem:
        mov     x0, #-12
.Lqi_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// --- the command stream ----------------------------------------------------

// void gpu_cs_begin(void): no instruction staged. Leaf.
gpu_cs_begin:
        ADR_L   x9, gpu_st
        str     xzr, [x9, #GS_CS_N]
        ret

// void gpu_cs_emit(uint64 instr x0): stage one instruction (beyond
// CS_STAGE_MAX only counted, and gpu_submit refuses). Leaf.
gpu_cs_emit:
        ADR_L   x9, gpu_st
        ldr     x10, [x9, #GS_CS_N]
        cmp     x10, #CS_STAGE_MAX
        b.hs    1f
        ADR_L   x11, gpu_cs_buf
        str     x0, [x11, x10, lsl #3]
1:      add     x10, x10, #1
        str     x10, [x9, #GS_CS_N]
        ret

// void gpu_cs_move32(uint64 reg x0, uint64 imm x1): MOVE32 reg = imm (low 32)
gpu_cs_move32:
        mov     w1, w1
        orr     x1, x1, x0, lsl #48
        movz    x0, #(CS_MOVE32 << 8), lsl #48
        orr     x0, x0, x1
        b       gpu_cs_emit

// void gpu_cs_move48(uint64 reg x0, uint64 imm x1): MOVE48 reg:reg+1 = imm,
// reg even, imm below 2^48
gpu_cs_move48:
        and     x1, x1, #0xffffffffffff
        orr     x1, x1, x0, lsl #48
        movz    x0, #(CS_MOVE48 << 8), lsl #48
        orr     x0, x0, x1
        b       gpu_cs_emit

// void gpu_cs_move64(uint64 reg x0, uint64 imm x1): MOVE48, or two MOVE32
// when imm needs more than 48 bits
gpu_cs_move64:
        lsr     x9, x1, #48
        cbz     x9, gpu_cs_move48
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        bl      gpu_cs_move32
        ldp     x0, x1, [sp, #16]
        add     x0, x0, #1
        lsr     x1, x1, #32
        bl      gpu_cs_move32
        ldp     x29, x30, [sp], #32
        ret

// void gpu_cs_wait_all(void): WAIT on every scoreboard slot of the stream
gpu_cs_wait_all:
        ADR_L   x9, gpu_st
        ldr     w0, [x9, #GS_SB_MASK]
        lsl     x0, x0, #16
        movz    x9, #(CS_WAIT << 8), lsl #48
        orr     x0, x0, x9
        b       gpu_cs_emit

// uint64 gpu_sync_off(uint64 seq x0) -> where the sync object of job seq lies in
// the event page. The last EVT_NSYNC jobs have one each: with one for all, the
// end of a job that went well would write over the error of the one before it,
// which nobody has read yet. Leaf, x0 only.
gpu_sync_off:
        and     x0, x0, #(EVT_NSYNC - 1)
        lsl     x0, x0, #EVT_SYNC_LOG
        add     x0, x0, #EVT_SYNC
        ret

// uint64 gpu_cs_tail(void) -> seq: MOVE48 r40 = the job's sync object, MOVE32
// r42 = ++seq, SYNC_SET32 (system scope, error propagation) [r40] = r42,
// ERROR_BARRIER; the object starts as seq - 1 without an error. The job is
// done when gpu_wait sees seq; the work before must end in a WAIT on what it
// started.
gpu_cs_tail:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, gpu_st
        ldr     x19, [x9, #GS_SEQ]
        add     x19, x19, #1
        str     x19, [x9, #GS_SEQ]
        mov     x0, x19
        bl      gpu_sync_off
        mov     x20, x0
        ldr     x0, [x9, #GS_EVT_CPU]
        cbz     x0, 1f                  // no device (gputest dump)
        add     x0, x0, x20
        sub     w10, w19, #1            // u32 value; u32 error = 0
        str     x10, [x0]
        ldr     x10, [x9, #GS_EVT_CACHED]
        cbz     x10, 1f
        mov     x1, #8
        bl      gpu_cache_clean
1:      ADR_L   x9, gpu_st
        mov     x0, #CSR_SYNC_ADDR
        ldr     x1, [x9, #GS_EVT_GPU]
        add     x1, x1, x20
        bl      gpu_cs_move48
        mov     x0, #CSR_SYNC_VAL
        mov     x1, x19
        bl      gpu_cs_move32
        ldr     x0, =((CS_SYNC_SET32 << 56) | (CSR_SYNC_ADDR << 40) | (CSR_SYNC_VAL << 32) | 1)
        bl      gpu_cs_emit
        movz    x0, #(CS_ERROR_BARRIER << 8), lsl #48
        bl      gpu_cs_emit
        mov     x0, x19
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void gpu_cs_dump(void): the staged instructions as "0xOFFS 0xWORD" lines
// on stdout
gpu_cs_dump:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ADR_L   x9, gpu_st
        ldr     x19, [x9, #GS_CS_N]
        cmp     x19, #CS_STAGE_MAX
        mov     x9, #CS_STAGE_MAX
        csel    x19, x19, x9, ls
        ADR_L   x20, gpu_cs_buf
        mov     x21, #0
1:      cmp     x21, x19
        b.hs    2f
        mov     x0, #1
        lsl     x1, x21, #3
        mov     x2, #4
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_space
        bl      write_cstr
        mov     x0, #1
        ldr     x1, [x20, x21, lsl #3]
        mov     x2, #16
        bl      gpu_write_hex
        mov     x0, #1
        ADR_L   x1, s_nl
        bl      write_cstr
        add     x21, x21, #1
        b       1b
2:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// int64 gpu_submit(void) -> 0 or -errno: the staged instructions into the
// ring at CS_INSERT, NOP-padded to 64 bytes; CS_INSERT published after them,
// the doorbell rung after it, then QUEUE_KICK (the kernel puts the group on a
// CSG slot if it is not resident, and rings the doorbell if it is)
gpu_submit:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, gpu_st
        ldr     x9, [x19, #GS_FLAGS]
        tbz     x9, #5, .Lsb_noq        // GSF_IO
        ldr     x10, [x19, #GS_CS_N]
        cmp     x10, #CS_STAGE_MAX
        b.hi    .Lsb_big
        ADR_L   x11, gpu_cs_buf
1:      tst     x10, #7
        b.eq    2f
        str     xzr, [x11, x10, lsl #3] // NOP
        add     x10, x10, #1
        b       1b
2:      str     x10, [x19, #GS_CS_N]
        cbz     x10, .Lsb_zero
        lsl     x12, x10, #3            // bytes
        ldr     x13, [x19, #GS_INSERT]
        ldr     x14, [x19, #GS_IO]
        ldr     x15, [x14, #IO_EXTRACT]
        sub     x16, x13, x15           // in flight
        add     x16, x16, x12
        mov     x17, #CS_RING_SIZE
        cmp     x16, x17
        b.hi    .Lsb_full
        ldr     x16, [x19, #GS_RING_CPU]
        sub     x17, x17, #1
        mov     x9, #0
3:      add     x15, x13, x9, lsl #3
        and     x15, x15, x17
        ldr     x0, [x11, x9, lsl #3]
        str     x0, [x16, x15]
        add     x9, x9, #1
        cmp     x9, x10
        b.lo    3b
        dsb     st                      // the instructions before CS_INSERT
        add     x13, x13, x12
        str     x13, [x19, #GS_INSERT]
        str     x13, [x14, #IO_INSERT]
        dsb     st                      // CS_INSERT before the doorbell
        mov     w9, #1
        str     w9, [x14, #IO_DOORBELL]
        ADR_L   x20, gpu_ioc
        ldr     x9, [x19, #GS_RING_GPU]
        str     x9, [x20]
        ldr     x0, =KB_CS_QUEUE_KICK
        mov     x1, x20
        ADR_L   x2, s_queue_kick
        bl      gpu_ioctl
        tbnz    x0, #63, .Lsb_ret
.Lsb_zero:
        mov     x0, #0
        b       .Lsb_ret
.Lsb_noq:
        ADR_L   x0, s_submit_noq
        mov     x1, #-19
        bl      gpu_err
        b       .Lsb_ret
.Lsb_big:
        ADR_L   x0, s_submit_big
        mov     x1, #-7                 // E2BIG
        bl      gpu_err
        b       .Lsb_ret
.Lsb_full:
        ADR_L   x0, s_submit_full
        mov     x1, #-16                // EBUSY
        bl      gpu_err
.Lsb_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// int64 gpu_wait(uint64 seq x0, uint64 timeout_ns x1) -> 0, -ETIMEDOUT or
// -EIO: until the job's sync object reaches seq. Between checks it blocks in ppoll
// on the device (the firmware's SYNC_UPDATE interrupt and the errors wake
// it) and reads the notifications; an error of the queue group is printed
// and ends the wait, as does an error in the sync object.
gpu_wait:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        ADR_L   x19, gpu_st             // [sp, #64]: pollfd, [sp, #80]: timespec
        mov     x20, x0
        mov     x21, x1
        bl      sys_clock_ns
        add     x21, x0, x21            // deadline
        mov     x23, #0                 // errors notified
        mov     x0, x20
        bl      gpu_sync_off
        ldr     x22, [x19, #GS_EVT_CPU]
        add     x22, x22, x0            // the job's sync object
.Lw_loop:
        ldr     x9, [x19, #GS_EVT_CACHED]
        cbz     x9, 1f
        mov     x0, x22
        mov     x1, #8
        bl      gpu_cache_inval
1:      ldr     x9, [x22]               // the value and its error at once
        sub     w10, w9, w20            // reached when value - seq >= 0 (s32)
        tbz     w10, #31, .Lw_done
        cbnz    x23, .Lw_err
        bl      sys_clock_ns
        subs    x9, x21, x0
        b.le    .Lw_timeout
        ldr     x10, =1000000000
        udiv    x11, x9, x10
        msub    x12, x11, x10, x9
        stp     x11, x12, [sp, #80]
        ldr     x9, [x19, #GS_FD]
        str     w9, [sp, #64]
        mov     w9, #POLLIN
        strh    w9, [sp, #68]
        strh    wzr, [sp, #70]
        add     x0, sp, #64
        mov     x1, #1
        add     x2, sp, #80
        mov     x3, #0
        mov     x4, #8
        bl      gpu_sys_ppoll
        cmn     x0, #4                  // EINTR
        b.eq    .Lw_loop
        tbnz    x0, #63, .Lw_pollerr
        cbz     x0, .Lw_loop
        ldrh    w9, [sp, #70]
        tst     w9, #0x38               // POLLERR, POLLHUP, POLLNVAL
        b.ne    .Lw_pollbad
        tbz     w9, #0, .Lw_loop
        bl      gpu_drain
        add     x23, x23, x0
        b       .Lw_loop
.Lw_done:
        lsr     x24, x9, #32            // the sync object's error
        mov     x0, #0
        cbz     w24, .Lw_ret
        mov     x0, #2
        ADR_L   x1, s_sync_error
        bl      write_cstr
        mov     x0, #2
        mov     x1, x24
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, s_nl
        bl      write_cstr
.Lw_err:
        mov     x0, #-5                 // EIO
        b       .Lw_ret
.Lw_timeout:
        mov     x0, #2
        ADR_L   x1, s_timeout
        bl      write_cstr
        mov     x0, #2
        mov     x1, x20
        bl      write_u64
        mov     x0, #2                  // the sync object, CS_INSERT, CS_EXTRACT,
        ADR_L   x1, s_t_value           // CS_ACTIVE
        bl      write_cstr
        mov     x0, #2
        ldr     w1, [x22]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, s_t_error
        bl      write_cstr
        mov     x0, #2
        ldr     w1, [x22, #4]
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, s_t_insert
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19, #GS_INSERT]
        bl      write_u64
        ldr     x24, [x19, #GS_IO]
        ldr     x9, [x19, #GS_FLAGS]
        tbz     x9, #5, 2f              // no I/O pages
        mov     x0, #2
        ADR_L   x1, s_t_extract
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x24, #IO_EXTRACT]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, s_t_active
        bl      write_cstr
        mov     x0, #2
        ldr     w1, [x24, #IO_ACTIVE]
        bl      write_u64
2:      mov     x0, #2
        ADR_L   x1, s_nl
        bl      write_cstr
        mov     x0, #-110               // ETIMEDOUT
        b       .Lw_ret
.Lw_pollbad:
        mov     x0, #-5
.Lw_pollerr:
        mov     x1, x0
        ADR_L   x0, s_ppoll
        bl      gpu_err
.Lw_ret:
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret

// uint64 gpu_drain(void) -> errors: read the notifications while the device
// polls readable (16 reads at most) and print the errors among them. read()
// never blocks: with nothing pending it returns an empty event.
gpu_drain:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADR_L   x19, gpu_st             // [sp, #48]: pollfd; timespec in gpu_ioc
        mov     x20, #0
        mov     x21, #16
1:      ldr     x0, [x19, #GS_FD]
        ADR_L   x1, gpu_note
        mov     x2, #NOTE_SIZE
        bl      gpu_sys_read
        tbz     x0, #63, 2f
        mov     x1, x0
        ADR_L   x0, s_read_note
        bl      gpu_err
        b       9f
2:      cmp     x0, #NOTE_SIZE
        b.ne    9f
        ADR_L   x22, gpu_note
        ldrb    w9, [x22, #NOTE_TYPE]
        cmp     w9, #1
        b.ne    3f
        add     x20, x20, #1
        bl      gpu_print_note
3:      subs    x21, x21, #1
        b.eq    9f
        ldr     x9, [x19, #GS_FD]       // more? ppoll with a zero timeout
        str     w9, [sp, #48]
        mov     w9, #POLLIN
        strh    w9, [sp, #52]
        strh    wzr, [sp, #54]
        ADR_L   x2, gpu_ioc
        stp     xzr, xzr, [x2]
        add     x0, sp, #48
        mov     x1, #1
        mov     x3, #0
        mov     x4, #8
        bl      gpu_sys_ppoll
        cmp     x0, #1
        b.ne    9f
        ldrh    w9, [sp, #54]
        tbnz    w9, #0, 1b
9:      mov     x0, x20
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// void gpu_print_note(void): the queue group error in gpu_note, on stderr:
// its kind, group, status (the exception code in its low byte, named when
// known), sideband (a fault's GPU address) and CSI
gpu_print_note:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, gpu_note
        mov     x0, #2
        ADR_L   x1, s_n_head
        bl      write_cstr
        ldrb    w9, [x19, #NOTE_ERR_TYPE]
        cmp     w9, #4
        mov     w10, #5
        csel    w9, w9, w10, ls
        ADR_L   x10, note_kinds
        ldr     x1, [x10, x9, lsl #3]
        mov     x0, #2
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, s_n_group
        bl      write_cstr
        mov     x0, #2
        ldrb    w1, [x19, #NOTE_HANDLE]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, s_n_status
        bl      write_cstr
        mov     x0, #2
        ldr     w1, [x19, #NOTE_STATUS]
        mov     x2, #8
        bl      gpu_write_hex
        ldrb    w0, [x19, #NOTE_STATUS]
        bl      gpu_exc_name
        cbz     x0, 1f
        mov     x1, x0
        mov     x0, #2
        bl      write_cstr
1:      mov     x0, #2
        ADR_L   x1, s_n_sideband
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x19, #NOTE_SIDEBAND]
        mov     x2, #0
        bl      gpu_write_hex
        mov     x0, #2
        ADR_L   x1, s_n_csi
        bl      write_cstr
        mov     x0, #2
        ldrb    w1, [x19, #NOTE_CSI]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, s_nl
        bl      write_cstr
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// const char *gpu_exc_name(uint64 code x0) -> " (NAME)" or 0: exception codes
// of CS faults and fatals and of the MMU. Leaf.
gpu_exc_name:
        ADR_L   x9, exc_tab
1:      ldp     x10, x11, [x9], #24     // first, last, name
        cbz     x11, 2f
        cmp     x0, x10
        b.lo    1b
        cmp     x0, x11
        b.hi    1b
        ldur    x0, [x9, #-8]
        ret
2:      mov     x0, #0
        ret

// --- teardown ---------------------------------------------------------------------

// void gpu_close(void): the canonical order, from whatever stage was reached:
// unmap the I/O pages (unbinds the queue), QUEUE_TERMINATE, GROUP_TERMINATE,
// the buffers (last allocated first), the USER and tracking pages, close.
// Failures are printed and the teardown goes on.
gpu_close:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x19, gpu_st
        ldr     x20, [x19, #GS_FLAGS]
        tbz     x20, #5, 1f             // GSF_IO
        ldr     x0, [x19, #GS_IO]
        mov     x1, #IO_PAGES_SIZE
        ADR_L   x2, s_munmap_io
        bl      gpu_munmap
        mov     x0, #GSF_IO
        bl      gpu_clear_flag
1:      tbz     x20, #4, 2f             // GSF_QUEUE
        ADR_L   x9, gpu_ioc
        ldr     x10, [x19, #GS_RING_GPU]
        str     x10, [x9]
        ldr     x0, =KB_CS_QUEUE_TERMINATE
        mov     x1, x9
        ADR_L   x2, s_queue_term
        bl      gpu_ioctl
        mov     x0, #GSF_QUEUE
        bl      gpu_clear_flag
2:      tbz     x20, #3, 22f            // GSF_GROUP
        ADR_L   x9, gpu_ioc
        ldr     x10, [x19, #GS_GROUP]
        str     x10, [x9]               // handle, then zero padding
        ldr     x0, =KB_CS_GROUP_TERMINATE
        mov     x1, x9
        ADR_L   x2, s_group_term
        bl      gpu_ioctl
        mov     x0, #GSF_GROUP
        bl      gpu_clear_flag
22:     mov     x0, #(GS_IMP_SLOTS - 1) // the imports: unmap, munmap
221:    str     x0, [sp, #-16]!
        bl      gpu_import_slot
        bl      gpu_import_drop
        ldr     x0, [sp], #16
        subs    x0, x0, #1
        b.hs    221b
        mov     x0, #0
        bl      gpu_import_slot
3:      ldr     x9, [x19, #GS_NALLOC]
        cbz     x9, 4f
        sub     x9, x9, #1
        add     x10, x19, #GS_ALLOCS
        add     x10, x10, x9, lsl #5
        ldr     x0, [x10, #AL_CPU]
        bl      gpu_free
        b       3b
4:      tbz     x20, #2, 5f             // GSF_USER
        ldr     x0, [x19, #GS_USER]
        mov     x1, #4096
        ADR_L   x2, s_munmap_user
        bl      gpu_munmap
        mov     x0, #GSF_USER
        bl      gpu_clear_flag
5:      tbz     x20, #1, 6f             // GSF_TRACK
        ldr     x0, [x19, #GS_TRACK]
        mov     x1, #4096
        ADR_L   x2, s_munmap_tracking
        bl      gpu_munmap
        mov     x0, #GSF_TRACK
        bl      gpu_clear_flag
6:      tbz     x20, #0, 7f             // GSF_OPEN
        ldr     x0, [x19, #GS_FD]
        bl      gpu_sys_close
        tbz     x0, #63, 61f
        mov     x1, x0
        ADR_L   x0, s_close
        bl      gpu_err
61:     mov     x0, #GSF_OPEN
        bl      gpu_clear_flag
7:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .ltorg

// --- data ---------------------------------------------------------------------------

        .section .rodata
        .balign 8
// GET_GPUPROPS entries gpu_info prints: id, label, decimal (else hex)
prop_tab:
        .quad GP_PRODUCT_ID, s_p_product, 0
        .quad GP_GPU_ID, s_p_gpu_id, 0
        .quad GP_MAJOR_REVISION, s_p_major, 1
        .quad GP_MINOR_REVISION, s_p_minor, 1
        .quad GP_FREQ_KHZ_MAX, s_p_freq, 1
        .quad GP_SHADER_PRESENT, s_p_shader, 0
        .quad GP_NUM_EXEC_ENGINES, s_p_engines, 1
        .quad GP_L2_LOG2_LINE, s_p_l2_line, 1
        .quad GP_L2_LOG2_SIZE, s_p_l2_size, 1
        .quad GP_L2_SLICES, s_p_l2_slices, 1
        .quad GP_MAX_THREADS, s_p_threads, 1
        .quad GP_MAX_WG_SIZE, s_p_wg, 1
        .quad GP_MAX_REGISTERS, s_p_regs, 1
        .quad GP_MAX_TASK_QUEUE, s_p_task_queue, 1
        .quad GP_THREAD_FEATURES, s_p_thread_features, 0
        .quad GP_TLS_ALLOC, s_p_tls, 1
        .quad GP_MMU_FEATURES, s_p_mmu, 0
        .quad GP_COHERENCY_MODE, s_p_coherency, 1
        .quad 0, 0, 0
errno_tab:
        .quad 1, e_perm, 2, e_noent, 5, e_io, 6, e_nxio, 7, e_2big, 9, e_badf
        .quad 12, e_nomem, 13, e_acces, 14, e_fault, 16, e_busy, 19, e_nodev
        .quad 22, e_inval, 25, e_notty, 28, e_nospc, 38, e_nosys, 62, e_time
        .quad 71, e_proto, 110, e_timedout
        .quad 0, 0
// exception codes (first, last, name)
exc_tab:
        .quad 0x05, 0x05, x_kaboom
        .quad 0x0F, 0x0F, x_terminated
        .quad 0x40, 0x40, x_config
        .quad 0x41, 0x41, x_unrecoverable
        .quad 0x44, 0x44, x_endpoint
        .quad 0x48, 0x48, x_bus
        .quad 0x49, 0x49, x_invalid_instr
        .quad 0x4A, 0x4A, x_call_stack
        .quad 0x4B, 0x4B, x_inherit
        .quad 0x50, 0x50, x_invalid_pc
        .quad 0x51, 0x51, x_invalid_enc
        .quad 0x55, 0x55, x_barrier
        .quad 0x58, 0x58, x_data_invalid
        .quad 0x59, 0x59, x_tile_range
        .quad 0x5A, 0x5A, x_addr_range
        .quad 0x5B, 0x5B, x_imprecise
        .quad 0x68, 0x68, x_fw_internal
        .quad 0x69, 0x69, x_eviction
        .quad 0xC0, 0xC7, x_translation
        .quad 0xC8, 0xCF, x_permission
        .quad 0xD8, 0xDF, x_access_flag
        .quad 0xE0, 0xE7, x_address_size
        .quad 0xE8, 0xEF, x_mem_attr
        .quad 0, 0, 0
note_kinds:
        .quad k_group_fatal, k_queue_fatal, k_timeout, k_tiler_oom, k_queue_fault
        .quad k_unknown

s_dev:          .asciz "/dev/mali0"
s_gpu:          .asciz "gpu: "
s_gpu_dev:      .asciz "gpu: device "
s_failed:       .asciz " failed: errno "
s_nl:           .asciz "\n"
s_space:        .asciz " "
s_dot:          .asciz "."
s_open:         .asciz "open"
s_close:        .asciz "close"
s_version:      .asciz "VERSION_CHECK"
s_version_major: .asciz "VERSION_CHECK (kernel interface major is not 1)"
s_set_flags:    .asciz "SET_FLAGS"
s_mmap_tracking: .asciz "mmap of the tracking page"
s_mmap_user:    .asciz "mmap of the USER page"
s_mmap_mem:     .asciz "mmap of GPU memory"
s_mmap_io:      .asciz "mmap of the queue's I/O pages"
s_munmap_io:    .asciz "munmap of the queue's I/O pages"
s_munmap_mem:   .asciz "munmap of GPU memory"
s_munmap_user:  .asciz "munmap of the USER page"
s_munmap_tracking: .asciz "munmap of the tracking page"
s_props:        .asciz "GET_GPUPROPS"
s_props_size:   .asciz "GET_GPUPROPS (size out of range)"
s_glb:          .asciz "CS_GET_GLB_IFACE"
s_glb_empty:    .asciz "CS_GET_GLB_IFACE (no CSG or CS)"
s_glb_regs:     .asciz "CS_GET_GLB_IFACE (fewer than 48 CS registers)"
s_glb_compute:  .asciz "CS_GET_GLB_IFACE (CS 0 has no compute iterator)"
s_ddk:          .asciz "GET_DDK_VERSION"
s_mem_alloc:    .asciz "MEM_ALLOC"
s_mem_free:     .asciz "MEM_FREE"
s_mem_import:   .asciz "MEM_IMPORT (user buffer)"
s_mmap_import:  .asciz "mmap of the import's cookie"
s_munmap_import: .asciz "munmap of the import's alias"
s_sticky_map:   .asciz "STICKY_RESOURCE_MAP (pin and map the import)"
s_sticky_unmap: .asciz "STICKY_RESOURCE_UNMAP"
s_import_busy:  .asciz "MEM_IMPORT (an import is still live)"
s_import_nocookie: .asciz "MEM_IMPORT (no cookie to mmap)"
s_import_state: .asciz "import call out of order"
s_alloc_limit:  .asciz "MEM_ALLOC (over the limit of bytes or of buffers)"
s_free_unknown: .asciz "free (not one of our buffers)"
s_group_create: .asciz "CS_QUEUE_GROUP_CREATE"
s_group_term:   .asciz "CS_QUEUE_GROUP_TERMINATE"
s_queue_register: .asciz "CS_QUEUE_REGISTER"
s_queue_bind:   .asciz "CS_QUEUE_BIND"
s_queue_kick:   .asciz "CS_QUEUE_KICK"
s_queue_term:   .asciz "CS_QUEUE_TERMINATE"
s_submit_noq:   .asciz "submit (no queue)"
s_submit_big:   .asciz "submit (more than 512 instructions)"
s_submit_full:  .asciz "submit (ring full)"
s_ppoll:        .asciz "ppoll on the device"
s_read_note:    .asciz "read of a notification"
s_sync_error:   .asciz "gpu: the job ended with an error in its sync object: "
s_timeout:      .asciz "gpu: timeout waiting for job "
s_t_value:      .asciz ": sync value "
s_t_error:      .asciz ", sync error "
s_t_insert:     .asciz ", CS_INSERT "
s_t_extract:    .asciz ", CS_EXTRACT "
s_t_active:     .asciz ", CS_ACTIVE "
s_n_head:       .asciz "gpu: queue group error: "
s_n_group:      .asciz ", group "
s_n_status:     .asciz ", status "
s_n_sideband:   .asciz ", sideband "
s_n_csi:        .asciz ", csi "
k_group_fatal:  .asciz "fatal (group)"
k_queue_fatal:  .asciz "fatal (queue)"
k_timeout:      .asciz "progress timeout"
k_tiler_oom:    .asciz "tiler heap out of memory"
k_queue_fault:  .asciz "fault (queue)"
k_unknown:      .asciz "unknown kind"
x_kaboom:       .asciz " (KABOOM)"
x_terminated:   .asciz " (CS_RESOURCE_TERMINATED)"
x_config:       .asciz " (CS_CONFIG_FAULT)"
x_unrecoverable: .asciz " (CS_UNRECOVERABLE)"
x_endpoint:     .asciz " (CS_ENDPOINT_FAULT)"
x_bus:          .asciz " (CS_BUS_FAULT)"
x_invalid_instr: .asciz " (CS_INVALID_INSTRUCTION)"
x_call_stack:   .asciz " (CS_CALL_STACK_OVERFLOW)"
x_inherit:      .asciz " (CS_INHERIT_FAULT)"
x_invalid_pc:   .asciz " (INSTR_INVALID_PC)"
x_invalid_enc:  .asciz " (INSTR_INVALID_ENC)"
x_barrier:      .asciz " (INSTR_BARRIER_FAULT)"
x_data_invalid: .asciz " (DATA_INVALID_FAULT)"
x_tile_range:   .asciz " (TILE_RANGE_FAULT)"
x_addr_range:   .asciz " (ADDR_RANGE_FAULT)"
x_imprecise:    .asciz " (IMPRECISE_FAULT)"
x_fw_internal:  .asciz " (FIRMWARE_INTERNAL_ERROR)"
x_eviction:     .asciz " (RESOURCE_EVICTION_TIMEOUT)"
x_translation:  .asciz " (TRANSLATION_FAULT)"
x_permission:   .asciz " (PERMISSION_FAULT)"
x_access_flag:  .asciz " (ACCESS_FLAG_FAULT)"
x_address_size: .asciz " (ADDRESS_SIZE_FAULT)"
x_mem_attr:     .asciz " (MEMORY_ATTRIBUTE_FAULT)"
e_perm:         .asciz " (EPERM)"
e_noent:        .asciz " (ENOENT)"
e_io:           .asciz " (EIO)"
e_nxio:         .asciz " (ENXIO)"
e_2big:         .asciz " (E2BIG)"
e_badf:         .asciz " (EBADF)"
e_nomem:        .asciz " (ENOMEM)"
e_acces:        .asciz " (EACCES)"
e_fault:        .asciz " (EFAULT)"
e_busy:         .asciz " (EBUSY)"
e_nodev:        .asciz " (ENODEV)"
e_inval:        .asciz " (EINVAL)"
e_notty:        .asciz " (ENOTTY)"
e_nospc:        .asciz " (ENOSPC)"
e_nosys:        .asciz " (ENOSYS)"
e_time:         .asciz " (ETIME)"
e_proto:        .asciz " (EPROTO)"
e_timedout:     .asciz " (ETIMEDOUT)"
s_i_uk:         .asciz "kbase interface: UK 1."
s_i_ddk:        .asciz "kbase driver: "
s_i_cores:      .asciz "  shader cores: "
s_i_core_range: .asciz "  core id range: "
s_i_va_bits:    .asciz "  GPU VA bits: "
s_i_tasks:      .asciz "  tasks per core: "
s_i_glb_version: .asciz "CSF interface: "
s_i_glb_features: .asciz "  features: "
s_i_groups:     .asciz "  CSGs: "
s_i_streams:    .asciz "  CSs in all: "
s_i_csg_features: .asciz "  CSG 0 features: "
s_i_csg_streams: .asciz "  CSG 0 CSs: "
s_i_csg_suspend: .asciz "  CSG 0 suspend buffer: "
s_i_cs_features: .asciz "  CS 0 features: "
s_i_cs_regs:    .asciz "  CS registers: "
s_i_sb:         .asciz "  scoreboard slots: "
s_i_flush:      .asciz "LATEST_FLUSH: "
s_p_product:    .asciz "  product id: "
s_p_gpu_id:     .asciz "  GPU id: "
s_p_major:      .asciz "  major revision: "
s_p_minor:      .asciz "  minor revision: "
s_p_freq:       .asciz "  max frequency (kHz): "
s_p_shader:     .asciz "  shader present: "
s_p_engines:    .asciz "  execution engines: "
s_p_l2_line:    .asciz "  L2 log2 line: "
s_p_l2_size:    .asciz "  L2 log2 size: "
s_p_l2_slices:  .asciz "  L2 slices: "
s_p_threads:    .asciz "  max threads per core: "
s_p_wg:         .asciz "  max workgroup size: "
s_p_regs:       .asciz "  registers per core: "
s_p_task_queue: .asciz "  task queue: "
s_p_thread_features: .asciz "  thread features: "
s_p_tls:        .asciz "  TLS threads: "
s_p_mmu:        .asciz "  MMU features: "
s_p_coherency:  .asciz "  coherency mode (31 = none): "

        .data
        .balign 8
gpu_alloc_limit: .quad GPU_ALLOC_LIMIT   // bytes of GPU memory at most

        .bss
        .balign 64
gpu_st:         .skip GS_SIZE
gpu_imp_sel:    .skip 8                 // the import slot of gpu_import*
        .balign 64
gpu_ioc:        .skip 128               // ioctl arguments
gpu_note:       .skip NOTE_SIZE         // a notification (or the DDK version)
gpu_cs_buf:     .skip 8 * (CS_STAGE_MAX + 8)
gpu_glb_groups: .skip 16 * GLB_MAX_GROUPS
gpu_glb_streams: .skip 8 * GLB_MAX_STREAMS
        .balign 16
gpu_propbuf:    .skip PROPBUF_SIZE
