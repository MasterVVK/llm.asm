// ============================================================================
// gpu_defs.s — constants of the Mali kbase interface (CSF, UK 1.31) shared by
// gpu.s and gputest.s (AArch64, GNU as)
//
// The ioctl numbers, struct offsets and flags re-express the public UAPI of
// the vendor kbase driver (mali_kbase_ioctl.h, csf/mali_kbase_csf_ioctl.h,
// csf/mali_base_csf_kernel.h, mali_base_common_kernel.h); the command stream
// encodings and descriptor layouts follow Mesa's genxml v10.xml (MIT).
// ioctl number = dir << 30 | size << 16 | 0x80 << 8 | nr.
// ============================================================================

        .equ SYS_ioctl,         29
        .equ O_RDWR_CLOEXEC,    0x80002
        .equ MAP_SHARED,        1
        .equ PROT_NONE,         0
        .equ POLLIN,            1

// --- ioctls -----------------------------------------------------------------
        .equ KB_VERSION_CHECK,  0xC0048034      // nr 52, {u16 major, u16 minor}
        .equ KB_SET_FLAGS,      0x40048001      // nr 1,  {u32 create_flags}
        .equ KB_GET_GPUPROPS,   0x40108003      // nr 3,  {u64 buffer, u32 size, u32 flags}
        .equ KB_MEM_ALLOC,      0xC0208005      // nr 5,  in {va_pages, commit_pages,
                                                //  extension, flags}, out {flags, gpu_va}
        .equ KB_MEM_FREE,       0x40088007      // nr 7,  {u64 gpu_addr}
        .equ KB_GET_DDK_VERSION, 0x4010800D     // nr 13, {u64 buffer, u32 size, u32 pad}
        .equ KB_MEM_IMPORT,     0xC0188016      // nr 22, in {flags, phandle, u32 type,
                                                //  u32 padding}, out {flags, gpu_va
                                                //  (a cookie to mmap), va_pages}
        .equ KB_STICKY_MAP,     0x4010801D      // nr 29, {u64 count, u64 address of an
                                                //  array of count u64 GPU addresses}
        .equ KB_STICKY_UNMAP,   0x4010801E      // nr 30, the same
        .equ KB_CS_QUEUE_REGISTER, 0x40108024   // nr 36, {u64 va, u32 size, u8 prio, pad}
        .equ KB_CS_QUEUE_KICK,  0x40088025      // nr 37, {u64 va}
        .equ KB_CS_QUEUE_BIND,  0xC0108027      // nr 39, in {u64 va, u8 group, u8 csi},
                                                //  out {u64 mmap_handle}
        .equ KB_CS_QUEUE_TERMINATE, 0x40088029  // nr 41, {u64 va}
        .equ KB_CS_GROUP_TERMINATE, 0x4008802B  // nr 43, {u8 handle, pad[7]}
        .equ KB_CS_GET_GLB_IFACE, 0xC0188033    // nr 51, see GLB_*
        .equ KB_CS_GROUP_CREATE, 0xC070803A     // nr 58, 112 bytes, see GC_*

        .equ UK_MAJOR,          1
        .equ UK_MINOR,          31

// --- union kbase_ioctl_cs_queue_group_create (112 bytes) ---------------------
        .equ GC_TILER_MASK,     0
        .equ GC_FRAGMENT_MASK,  8
        .equ GC_COMPUTE_MASK,   16
        .equ GC_CS_MIN,         24
        .equ GC_PRIORITY,       25              // 0 high, 1 medium, 2 low, 3 realtime
        .equ GC_TILER_MAX,      26
        .equ GC_FRAGMENT_MAX,   27
        .equ GC_COMPUTE_MAX,    28
        .equ GC_CSI_HANDLERS,   29
        .equ GC_RESERVED,       30              // must be 0
        .equ GC_FAULT_REPORT,   31              // cs_fault_report_enable
        .equ GC_DVS_BUF,        32
        .equ GC_SIZE,           112
        .equ GC_OUT_HANDLE,     0               // u8
        .equ GC_OUT_UID,        4               // u32

// --- union kbase_ioctl_cs_get_glb_iface (24 bytes) ---------------------------
        .equ GLB_IN_MAX_GROUPS, 0
        .equ GLB_IN_MAX_STREAMS, 4
        .equ GLB_IN_GROUPS_PTR, 8               // basep_cs_group_control[]: 16 bytes,
        .equ GLB_IN_STREAMS_PTR, 16             // {features, stream_num, suspend_size, pad}
        .equ GLB_OUT_VERSION,   0               // basep_cs_stream_control[]: 8 bytes,
        .equ GLB_OUT_FEATURES,  4               // {features, pad}
        .equ GLB_OUT_GROUP_NUM, 8
        .equ GLB_OUT_PRFCNT,    12
        .equ GLB_OUT_STREAM_NUM, 16
        .equ GLB_OUT_INSTR,     20

// --- mmap offsets of special handles -----------------------------------------
        .equ MH_TRACKING,       0x3000          // BASE_MEM_MAP_TRACKING_HANDLE, 1 page
        .equ MH_USER_REG,       0x2F000         // BASEP_MEM_CSF_USER_REG_PAGE_HANDLE
        .equ USER_LATEST_FLUSH, 0               // u32 in the USER page

// --- base_mem_alloc_flags -------------------------------------------------------
        .equ BM_CPU_RD,         0x1
        .equ BM_CPU_WR,         0x2
        .equ BM_GPU_RD,         0x4
        .equ BM_GPU_WR,         0x8
        .equ BM_GPU_EX,         0x10
        .equ BM_CACHED_CPU,     0x1000
        .equ BM_SAME_VA,        0x2000
        .equ BM_NEED_MMAP,      0x4000          // returned: mmap the cookie
        .equ BM_CSF_EVENT,      0x80000
        .equ BM_UNCACHED_GPU,   0x200000
        // The GPU of the RK3588 is not coherent with the CPU caches. Without
        // BM_CACHED_CPU the CPU maps a buffer write-combined (uncached), so it
        // needs no cache maintenance; with it, gpu_cache_clean before the GPU
        // reads what the CPU wrote and gpu_cache_inval before the CPU reads
        // what the GPU wrote. A 64-bit process gets SAME_VA (GPU VA = CPU VA)
        // for everything but executable memory, which lives at 2^47 and up.
        .equ GMEM_DATA,         0x0000F         // CPU and GPU read/write, CPU uncached
        .equ GMEM_DATA_CACHED,  0x0100F         // the same, CPU cached
        .equ GMEM_RING,         0x200007        // CPU writes, GPU reads uncached
        .equ GMEM_EVENT,        0x8000F         // sync objects: uncached on both sides
        .equ GMEM_EXEC,         0x00017         // shader code (EXEC_VA zone)
        // Existing user memory (MEM_IMPORT of a USER_BUFFER): read by the CPU
        // and the GPU only, so its pages are pinned without FOLL_WRITE and a
        // read-only mapping works; the kernel requires CACHED_CPU. Address and
        // length must be multiples of the cache line (64 bytes). Only for
        // memory already written: a page of anonymous memory that the process
        // has not written yet is pinned as the zero page, and the process's
        // later writes go to a copy of its own that the GPU never sees.
        .equ GMEM_IMPORT_RO,    0x01005
        // The same, writable by the GPU too (pinned with FOLL_WRITE, so each
        // page is the process's own): a buffer the GPU writes and the CPU
        // reads after it (gpux.s: buf_my), or one the CPU writes after the
        // import (gpux.s: buf_mbxb for the router).
        .equ GMEM_IMPORT_RW,    0x0100D
        .equ IMPORT_USER_BUFFER, 3
        .equ GPU_ALLOC_LIMIT,   (64 << 20)      // total of our allocations
        .equ GPU_MAX_ALLOCS,    32              // gpux.s: 28 with every kernel (10 buffers,
                                                // 9 kernels, the router's 2, the attention's,
                                                // dnh's 2, PLE's 2, the sync page and ring)

// --- struct base_csf_notification (64 bytes, read() of the device) -----------
        .equ NOTE_TYPE,         0               // 0 event, 1 queue group error, 2 dump
        .equ NOTE_HANDLE,       8
        .equ NOTE_ERR_TYPE,     16              // 0 group fatal, 1 queue fatal,
        .equ NOTE_SIDEBAND,     24              // 2 timeout, 3 tiler OOM, 4 queue fault
        .equ NOTE_STATUS,       32              // low byte = exception type
        .equ NOTE_CSI,          36
        .equ NOTE_SIZE,         64

// --- user I/O pages of a bound queue (3 pages) --------------------------------
        .equ IO_DOORBELL,       0x0000          // write 1 (u32) to ring
        .equ IO_INSERT,         0x1000          // u64, written by us
        .equ IO_EXTRACT_INIT,   0x1008
        .equ IO_EXTRACT,        0x2000          // u64, written by the firmware
        .equ IO_ACTIVE,         0x2008          // u32
        .equ IO_PAGES_SIZE,     0x3000

// --- command stream: opcodes in bits 63..56 (Mesa genxml v10.xml) -------------
        .equ CS_NOP,            0
        .equ CS_MOVE48,         1               // imm 47..0, dst pair 55..48
        .equ CS_MOVE32,         2               // imm 31..0, dst 55..48
        .equ CS_WAIT,           3               // wait mask 31..16
        .equ CS_RUN_COMPUTE,    4               // incr 13..0, axis 15..14, selects 47..40
        .equ CS_LOAD_MULTIPLE,  20              // offset 15..0, mask 31..16, addr 47..40,
                                                // base register 55..48: mask bit i loads
                                                // register base + i from addr + offset + 4 i
        .equ CS_STORE_MULTIPLE, 21              // the same fields, the other way
        .equ CS_SET_SB_ENTRY,   23              // endpoint 3..0, other 7..4
        .equ CS_REQ_RESOURCE,   34              // compute = bit 0
        .equ CS_FLUSH_CACHE2,   36              // L2 3..0, LSC 7..4, other 11..8, wait
                                                // 31..16, flush id reg 47..40, signal 51..48
        .equ CS_SYNC_SET32,     38              // err propagate bit 0, scope 2..1 (0 =
                                                // system), wait 31..16, data 39..32,
                                                // addr 47..40, signal 51..48
        .equ CS_STORE_STATE,    40              // offset 15..0, wait 31..16, state
                                                // 39..32 (0 timestamp, 1 cycle count),
                                                // addr 47..40, signal 51..48: stores
                                                // the 64-bit state at addr + offset
        .equ CS_ERROR_BARRIER,  47
        .equ CS_FLUSH_CLEAN_INV_ALL, 0x233      // L2 and LSC clean+invalidate, other inv.
        .equ CS_FLUSH_CLEAN_INV, 0x033          // L2 and LSC clean+invalidate

// Registers of RUN_COMPUTE (COMPUTE SR): SRT_0 r0:r1, FAU_0 r8:r9, SPD_0
// r16:r17, TSD_0 r24:r25, GLOBAL_ATTRIBUTE_OFFSET r32, WG_SIZE r33,
// JOB_OFFSET r34..r36, JOB_SIZE r37..r39. Ours above them:
        .equ CSR_SRT,           0
        .equ CSR_FAU,           8
        .equ CSR_SPD,           16
        .equ CSR_TSD,           24
        .equ CSR_GAO,           32
        .equ CSR_WG_SIZE,       33
        .equ CSR_JOB_OFFSET,    34
        .equ CSR_JOB_SIZE,      37
        .equ CSR_SYNC_ADDR,     40              // pair
        .equ CSR_SYNC_VAL,      42
        .equ CSR_DATA,          44
        .equ CSR_FLUSH_ID,      46
        .equ CS_REGS_NEEDED,    48

        .equ CS_RING_SIZE,      65536           // power of two
        .equ CS_STAGE_MAX,      512             // instructions of one submission

// --- GPU properties (KBASE_GPUPROP_*) ----------------------------------------
        .equ GP_PRODUCT_ID,     1
        .equ GP_MINOR_REVISION, 3
        .equ GP_MAJOR_REVISION, 4
        .equ GP_FREQ_KHZ_MAX,   6
        .equ GP_L2_LOG2_LINE,   13
        .equ GP_L2_LOG2_SIZE,   14
        .equ GP_L2_SLICES,      15
        .equ GP_MAX_THREADS,    18
        .equ GP_MAX_WG_SIZE,    19
        .equ GP_MAX_REGISTERS,  21
        .equ GP_MAX_TASK_QUEUE, 22
        .equ GP_SHADER_PRESENT, 25
        .equ GP_MMU_FEATURES,   32
        .equ GP_GPU_ID,         55
        .equ GP_THREAD_FEATURES, 59
        .equ GP_COHERENCY_MODE, 60
        .equ GP_NUM_EXEC_ENGINES, 82
        .equ GP_TLS_ALLOC,      84
        .equ GP_MAX_ID,         128

// --- state of gpu.s (gpu_st) ----------------------------------------------
        .equ GS_FD,             0
        .equ GS_FLAGS,          8               // GSF_*
        .equ GS_DEV,            16              // device path, 0 = /dev/mali0
        .equ GS_UK_MINOR,       24
        .equ GS_TRACK,          32              // tracking page
        .equ GS_USER,           40              // USER page (LATEST_FLUSH)
        .equ GS_GROUP,          48              // queue group handle
        .equ GS_GLB_VERSION,    56              // u32 fields of the GLB interface
        .equ GS_GLB_FEATURES,   60
        .equ GS_GROUP_NUM,      64
        .equ GS_STREAM_NUM,     68
        .equ GS_CSG_FEATURES,   72
        .equ EVT_SYNC,          0xC00           // in the event page: the sync objects
        .equ EVT_NSYNC,         16              // (u32 value, u32 error) of the last
        .equ EVT_SYNC_LOG,      6               // jobs, one a job, 64 bytes apart
        .equ GS_CSG_STREAMS,    76
        .equ GS_CSG_SUSPEND,    80
        .equ GS_CS_FEATURES,    84
        .equ GS_CS_REGS,        88
        .equ GS_SB_COUNT,       92
        .equ GS_SB_MASK,        96
        .equ GS_RING_CPU,       104
        .equ GS_RING_GPU,       112
        .equ GS_INSERT,         120             // u64, grows monotonically
        .equ GS_IO,             128             // user I/O pages
        .equ GS_EVT_CPU,        136             // the event page: times and tests at
                                                // its start, sync objects from EVT_SYNC
        .equ GS_EVT_GPU,        144
        .equ GS_EVT_CACHED,     152
        .equ GS_SEQ,            160
        .equ GS_TOTAL,          168             // bytes of our allocations
        .equ GS_NALLOC,         176
        .equ GS_CS_N,           184             // instructions staged
        .equ GS_PRESENT,        192             // 2 x u64: properties seen
        .equ GS_PROPS,          208             // GP_MAX_ID x u64
        .equ GS_ALLOCS,         (GS_PROPS + 8 * GP_MAX_ID) // GPU_MAX_ALLOCS x 32
        .equ GS_IMP_ALIAS,      (GS_ALLOCS + 32 * GPU_MAX_ALLOCS) // the import:
        .equ GS_IMP_BYTES,      (GS_IMP_ALIAS + 8)  // alias (its GPU address), bytes,
        .equ GS_IMP_COOKIE,     (GS_IMP_ALIAS + 16) // cookie, state (IMP_*); the
        .equ GS_IMP_STATE,      (GS_IMP_ALIAS + 24) // slot gpu_import_slot chose
        .equ GS_IMP_SLOTS,      520                 // is 32 bytes on per slot
                                                    // (8 a layer: gxdirect.s)
        .equ GS_SIZE,           (GS_IMP_ALIAS + 32 * GS_IMP_SLOTS)
        .equ IMP_NONE,          0
        .equ IMP_COOKIE,        1               // imported, cookie not mapped
        .equ IMP_ALIAS,         2               // the alias mapped, pages not pinned
        .equ IMP_MAPPED,        3               // pinned and mapped on the GPU
        .equ AL_CPU,            0
        .equ AL_GPU,            8
        .equ AL_SIZE,           16
        .equ AL_FLAGS,          24
        .equ GSF_OPEN,          1
        .equ GSF_TRACK,         2
        .equ GSF_USER,          4
        .equ GSF_GROUP,         8
        .equ GSF_QUEUE,         16
        .equ GSF_IO,            32
