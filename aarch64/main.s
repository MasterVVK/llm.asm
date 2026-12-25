// ============================================================================
// main.s — _start, CLI and generation loop of the AArch64 port (zero libc)
// Output and stats lines match the x86-64 asm-llm, so the same scripts work.
// ============================================================================
        .include "constants.s"

        .equ O_MODEL,   0
        .equ O_PROMPT,  8
        .equ O_MAX_TOK, 16
        .equ O_THREADS, 24
        .equ O_CTX,     32
        .equ O_THINK,   40
        .equ O_RAW,     48
        .equ O_PRINT,   56
        .equ O_DUMP,    64
        .equ O_HP,      72
        .equ O_T0,      80
        .equ O_T1,      88
        .equ O_T2,      96
        .equ O_T3,      104
        .equ O_NOREPACK, 112
        .equ O_BATCH,   120
        .equ O_TOKENS,  128
        .equ O_TOKENIZE, 136
        .equ O_MERGE,   144
        .equ O_NPU,     152
        .equ O_CAP,     160
        .equ O_SERVE,   168
        .equ O_NPUANY,  176
        .equ O_PLE,     184             // v7: the n-gram table's file (--ple)
        .equ O_START,   192             // --serve, v6 and v7: the prompt runs from here
        .equ O_MTP,     200             // v7: Qwen4's MTP file (--mtp)
        .equ O_MTPS,    208             // 1: drafts of the MTP block counted (--mtp-stats)
        .equ O_MTPSPEC, 216             // 1: decode with its drafts (--mtp-spec)
        .equ O_MTPPQ,   224             // the draft head's PQ file (--mtp-pq)
        .equ O_MTPXRMS, 232             // the drafts' head input RMS out (--mtp-xrms)
        .equ O_MTPDRAFT, 240            // --mtp-spec: drafts a pass at most (--mtp-draft)
        .equ O_MTPGATE, 248             // their threshold, f32 | 1 << 32 (--mtp-gate)
        .equ O_MTPFIRST, 256            // the first draft's at least, f32 (--mtp-first, 0.4; 0: any)
        .equ O_GPU,     264             // 1: the prompt's experts partly on the GPU (--gpu)
        .equ O_HOLD,    272             // the file the prompt waits for (--hold)
        .equ O_LOOKUP,  280             // v7: drafts a pass from the text so far (--lookup)
        .equ O_LOOKMIN, 288             // their shortest match (--lookup-min)
        .equ O_LOOKFIRST, 296           // 1: before the MTP block's (--lookup-first)
        .equ O_HEADPQ,  304             // the trunk head's second PQ layer (--head-pq)
        .equ O_HEADLOG, 312             // the heads' inputs out (--head-log)
        .equ O_NPUMIN,  320             // v6, v7: shorter prompts on the CPU (--npu-min)
        .equ O_SIDE,    328             // side threads (--side; < 0: by the CPUs)
        .equ O_SMP,     336             // --temp and the others: SMP_* (sample.s)
        .equ O_SEEDED,  368             // 1: --seed was given
        .equ O_KEEP,    376             // f32 --keep-script (script.s; 0: off)
        .equ O_TALKS,   384             // --talks (talks.s; 0: one)
        .equ O_GPUDIR,  392             // 1: --gpu-direct
        .equ O_SIZE,    400
        .equ SPEC_GATE_DEF, 0x3f4ccccd  // 0.8f: --mtp-gate's default
        .equ SPEC_FIRST_DEF, 0x3ecccccd // 0.4f: --mtp-first's default
        .equ SMP_TOPK_DEF, 20           // --top-k's and --top-p's defaults (with
        .equ SMP_TOPP_DEF, 0x3f733333   // --temp): what Qwen's authors advise, 0.95f
        .equ LK_NMAX,   16              // --lookup: the longest match it looks for
        .equ LK_MIN_DEF, 2              // --lookup-min's default (without --lookup-first)

        .equ SRV_TEXT_MAX, 0x100000             // bytes of a request's text
        .equ SRV_MAGIC, 0x31514552              // "REQ1": a request's first bytes
        .equ SRV_SNAP_MIN, 64                   // a snapshot inside a prompt saves the
                                                // next ones at least these tokens
        .equ SRV_TALK,  19                      // that of a talk's number
        .equ SRV_FILE,  20                      // that of a file that the prompt may begin
        .equ SRV_SAVE,  21                      // with, and with it: that is to be written
        .equ SRV_ONE,   22                      // that of a prompt read in parts of so many
                                                // tokens, one a request
        .equ SRV_FLAGS, 23                      // the bits of the flags that are in use
        .equ SRV_OUT,   4096                    // a token frame: ID, length, bytes
        .equ ROWS_KEPT, 512                     // rows_back: these tokens' rows stay


        .text
        .global _start, srv_entries, srv_save_slot, rows_free_ab, srv_same

        .macro FLAG sym, target
        mov     x0, x22
        ADR_L   x1, \sym
        bl      str_eq
        cbnz    x0, \target
        .endm

        .macro NEXT_ARG dst
        add     x21, x21, #1
        cmp     x21, x19
        b.hs    .Lusage
        ldr     \dst, [x20, x21, lsl #3]
        .endm

        .macro NEXT_DEC                 // the next one, a decimal, into s0
        NEXT_ARG x0
        bl      parse_dec
        cbnz    x0, .Lbad_num
        .endm

        .macro NEXT_INT                 // the next one, digits alone, into x0
        NEXT_ARG x0
        bl      parse_int
        cbnz    x1, .Lbad_num
        .endm

        .macro ERR msg
        mov     x0, #2
        ADR_L   x1, \msg
        bl      write_cstr
        mov     x0, #1
        b       sys_exit_group
        .endm

        .macro  SURE_ON t, no           // the trunk's heads by the PQ scores
        ADR_L   \t, sure_on             // (--head-pq: mtp_sure_heads)? else
        ldr     \t, [\t]               // to \no, as when the tokens are chosen
        cbz     \t, \no                 // in a way that needs all logits (smp_set)
        ADR_L   \t, sure_off
        ldr     \t, [\t]
        cbnz    \t, \no
        ADR_L   \t, smp_whole
        ldr     \t, [\t]
        cbnz    \t, \no
        .endm
        .macro  SPEC_T0                 // --mtp-spec: the counter now (spec_t0)
        mrs     x9, cntvct_el0
        ADR_L   x10, spec_t0
        str     x9, [x10]
        .endm
        .macro  SPEC_T1 slot            // the ticks since SPEC_T0 into spec_t[slot]:
        mrs     x9, cntvct_el0          // 0 passes, 1 the trunk's heads, 2 the MTP
        ADR_L   x10, spec_t0            // block's steps, 3 snapshots, 4 restores
        ldr     x11, [x10]              // (x0 kept)
        sub     x9, x9, x11
        ADR_L   x10, spec_t
        ldr     x11, [x10, #(8 * \slot)]
        add     x11, x11, x9
        str     x11, [x10, #(8 * \slot)]
        .endm
        .macro  SPEC_EMIT               // --mtp-spec: x27 out as the decode
        ldr     x0, [x24, #O_MAX_TOK]   // loop does (an end at -n, at the end
        mov     x21, #1                 // tokens and at the client's stop of
        cmp     x28, x0                 // --serve: 8f)
        b.hs    8f
        mov     x21, #0
        ldr     x0, [x25, #CTX_EOS_1]
        cmp     x27, x0
        b.eq    8f
        ldr     x0, [x25, #CTX_EOS_2]
        cmp     x27, x0
        b.eq    8f
        ldr     x0, [x25, #CTX_BUF_GEN]
        str     w27, [x0, x28, lsl #2]
        add     x28, x28, #1
        mov     w0, w27
        ldr     x1, [x24, #O_SERVE]
        cbnz    x1, 97f
        bl      tok_write_stdout
        b       98f
97:     bl      srv_emit
        bl      srv_stopped
        mov     x21, #3
        cbnz    x0, 8f
98:
        .endm

_start:
        ldr     x19, [sp]               // argc
        add     x20, sp, #8             // argv
        mov     x29, #0
        ADR_L   x24, opts
        ADR_L   x0, def_prompt
        str     x0, [x24, #O_PROMPT]
        mov     x0, #128
        str     x0, [x24, #O_MAX_TOK]
        mov     x0, #NPU_MIN_HYB
        str     x0, [x24, #O_NPUMIN]
        mov     x0, #-1
        str     x0, [x24, #O_SIDE]
        movz    w0, #(SPEC_FIRST_DEF & 0xffff)
        movk    w0, #(SPEC_FIRST_DEF >> 16), lsl #16
        str     x0, [x24, #O_MTPFIRST]
        str     xzr, [x24, #O_THREADS]  // 0 = auto (big cores of the taskset mask)
        str     xzr, [x24, #O_BATCH]   // 0 = by the core set (tp_batch)
        mov     x0, #2048
        str     x0, [x24, #O_CTX]
        mov     x0, #1
        str     x0, [x24, #O_HP]        // 2 MiB pages for the repacked weights
        mov     w0, #SMP_TOPK_DEF
        str     w0, [x24, #(O_SMP + SMP_TOPK)]
        movz    w0, #(SMP_TOPP_DEF & 0xffff)
        movk    w0, #(SMP_TOPP_DEF >> 16), lsl #16
        str     w0, [x24, #(O_SMP + SMP_TOPP)]
        mov     x21, #1
.Larg:  cmp     x21, x19
        b.hs    .Largs_done
        ldr     x22, [x20, x21, lsl #3]
        FLAG    flg_m, .Lopt_m
        FLAG    flg_p, .Lopt_p
        FLAG    flg_n, .Lopt_n
        FLAG    flg_t, .Lopt_t
        FLAG    flg_c, .Lopt_c
        FLAG    flg_think, .Lopt_think
        FLAG    flg_raw, .Lopt_raw
        FLAG    flg_print, .Lopt_print
        FLAG    flg_dump, .Lopt_dump
        FLAG    flg_hp, .Lopt_hp
        FLAG    flg_nohp, .Lopt_nohp
        FLAG    flg_norepack, .Lopt_norepack
        FLAG    flg_chunk, .Lopt_chunk
        FLAG    flg_batch, .Lopt_batch
        FLAG    flg_tokens, .Lopt_tokens
        FLAG    flg_tokenize, .Lopt_tokenize
        FLAG    flg_kv, .Lopt_kv
        FLAG    flg_npu, .Lopt_npu
        FLAG    flg_npuany, .Lopt_npuany
        FLAG    flg_npumem, .Lopt_npumem
        FLAG    flg_npumin, .Lopt_npumin
        FLAG    flg_side, .Lopt_side
        FLAG    flg_gpu, .Lopt_gpu
        FLAG    flg_gpudir, .Lopt_gpudir
        FLAG    flg_gpuahead, .Lopt_gpuahead
        FLAG    flg_gpushare, .Lopt_gpushare
        FLAG    flg_gpumin, .Lopt_gpumin
        FLAG    flg_gpucpu, .Lopt_gpucpu
        FLAG    flg_gpucpus, .Lopt_gpucpus
        FLAG    flg_gpuswcpu, .Lopt_gpuswcpu
        FLAG    flg_gpuattcpu, .Lopt_gpuattcpu
        FLAG    flg_gpumerge, .Lopt_gpumerge
        FLAG    flg_gpuwarm, .Lopt_gpuwarm
        FLAG    flg_gpukern, .Lopt_gpukern
        FLAG    flg_gpulayers, .Lopt_gpulayers
        FLAG    flg_gpucheck, .Lopt_gpucheck
        FLAG    flg_gpudnh, .Lopt_gpudnh
        FLAG    flg_gpuple, .Lopt_gpuple
        FLAG    flg_hold, .Lopt_hold
        FLAG    flg_rest, .Lopt_rest
        FLAG    flg_serve, .Lopt_serve
        FLAG    flg_ple, .Lopt_ple
        FLAG    flg_ovl, .Lopt_ovl
        FLAG    flg_mtp, .Lopt_mtp
        FLAG    flg_mtps, .Lopt_mtps
        FLAG    flg_mtpspec, .Lopt_mtpspec
        FLAG    flg_mtppq, .Lopt_mtppq
        FLAG    flg_headpq, .Lopt_headpq
        FLAG    flg_mtpxrms, .Lopt_mtpxrms
        FLAG    flg_headlog, .Lopt_headlog
        FLAG    flg_mtpdraft, .Lopt_mtpdraft
        FLAG    flg_mtpgate, .Lopt_mtpgate
        FLAG    flg_mtpfirst, .Lopt_mtpfirst
        FLAG    flg_lookup, .Lopt_lookup
        FLAG    flg_lookmin, .Lopt_lookmin
        FLAG    flg_lookfirst, .Lopt_lookfirst
        FLAG    flg_temp, .Lopt_temp
        FLAG    flg_topk, .Lopt_topk
        FLAG    flg_topp, .Lopt_topp
        FLAG    flg_minp, .Lopt_minp
        FLAG    flg_pres, .Lopt_pres
        FLAG    flg_freq, .Lopt_freq
        FLAG    flg_seed, .Lopt_seed
        FLAG    flg_keep, .Lopt_keep
        FLAG    flg_talks, .Lopt_talks
        b       .Lusage
.Lopt_m: NEXT_ARG x0
        str     x0, [x24, #O_MODEL]
        b       .Lnext
.Lopt_p: NEXT_ARG x0
        str     x0, [x24, #O_PROMPT]
        b       .Lnext
.Lopt_n: NEXT_ARG x0
        bl      parse_u64
        str     x0, [x24, #O_MAX_TOK]
        b       .Lnext
.Lopt_t: NEXT_ARG x0
        bl      parse_u64
        str     x0, [x24, #O_THREADS]
        b       .Lnext
.Lopt_c: NEXT_ARG x0
        bl      parse_u64
        str     x0, [x24, #O_CTX]
        b       .Lnext
.Lopt_think:
        mov     x0, #1
        str     x0, [x24, #O_THINK]
        b       .Lnext
.Lopt_raw:
        mov     x0, #1
        str     x0, [x24, #O_RAW]
        b       .Lnext
.Lopt_print:
        mov     x0, #1
        str     x0, [x24, #O_PRINT]
        b       .Lnext
.Lopt_hp:
        mov     x0, #1
        str     x0, [x24, #O_HP]
        b       .Lnext
.Lopt_chunk: NEXT_ARG x0
        bl      parse_u64
        ADR_L   x1, tp_chunk_shift
        str     x0, [x1]
        b       .Lnext
.Lopt_batch: NEXT_ARG x0                 // capped once the pass buffers are known
        bl      parse_u64
        str     x0, [x24, #O_BATCH]
        b       .Lnext
.Lopt_npu:
        mov     x0, #1
        str     x0, [x24, #O_NPU]
        ADR_L   x1, g_batch_cap         // passes of up to NPU_BATCH tokens
        mov     x0, #NPU_BATCH
        str     x0, [x1]
        b       .Lnext
.Lopt_npuany:
        mov     x0, #1
        str     x0, [x24, #O_NPUANY]
        b       .Lnext
.Lopt_npumem: NEXT_ARG x0                // npu.s: MiB + 1
        bl      parse_u64
        add     x0, x0, #1
        ADR_L   x1, npu_mem_cap
        str     x0, [x1]
        b       .Lnext
.Lopt_rest: NEXT_INT                    // rest.s: at more than so many degrees
        sub     x1, x0, #30             // (30 to 110)
        cmp     x1, #80
        b.hi    2f
        bl      rest_init
        cbz     x0, 1f
        b       .Lnext
1:      ERR     msg_err_rest
2:      ERR     msg_err_restc
.Lopt_side: NEXT_ARG x0
        bl      parse_u64
        str     x0, [x24, #O_SIDE]
        b       .Lnext
.Lopt_npumin: NEXT_ARG x0
        bl      parse_u64
        str     x0, [x24, #O_NPUMIN]
        b       .Lnext
.Lopt_gpu:
        mov     x0, #1
        str     x0, [x24, #O_GPU]
        b       .Lnext
.Lopt_gpudir:
        mov     x0, #1
        str     x0, [x24, #O_GPUDIR]
        b       .Lnext
.Lopt_gpuahead:                         // gxdirect.s: long prompts' experts on
        mov     x0, #1                  // the GPU while their passes run
        ADR_L   x1, gd_aopt
        str     x0, [x1]
        b       .Lnext
.Lopt_gpushare: NEXT_ARG x0              // gpux.s: percent of a layer's pairs,
        ADR_L   x1, str_auto            // or "auto"
        bl      gx_word_is
        mov     x1, x0
        mov     x0, #GX_SHARE_AUTO
        cbnz    x1, 1f
        ldr     x0, [x20, x21, lsl #3]
        bl      parse_u64
        cmp     x0, #100
        b.hi    .Lusage
1:      ADR_L   x1, gx_share
        str     x0, [x1]
        b       .Lnext
.Lopt_gpumin: NEXT_ARG x0                // gpux.s: shorter prompts without it
        bl      parse_u64
        ADR_L   x1, gx_min
        str     x0, [x1]
        b       .Lnext
.Lopt_gpucpu:                           // gpux.s: the GPU thread's CPU, or
.Lopt_gpucpus: NEXT_ARG x0              // its helpers' too (a list)
        bl      gx_parse_cpus
        cbz     x0, .Lusage
        b       .Lnext
.Lopt_gpuswcpu:                         // gpux.s: SwiGLU on the threads, not swq8
        mov     x0, #1
        ADR_L   x1, gx_nosw
        str     x0, [x1]
        b       .Lnext
.Lopt_gpuattcpu:                        // gpux.s: the attention's scores on the threads
        mov     x0, #1
        ADR_L   x1, gx_noat
        str     x0, [x1]
        b       .Lnext
.Lopt_gpumerge:                         // gpux.s: down into gx_out, then the merge
        mov     x0, #1
        ADR_L   x1, gx_nosc
        str     x0, [x1]
        b       .Lnext
.Lopt_gpuwarm: NEXT_ARG x0               // gpux.s: ms of warm-up before the
        bl      parse_u64               // prompt's first GPU layer
        ADR_L   x1, gx_warm_ms
        str     x0, [x1]
        b       .Lnext
.Lopt_gpukern: NEXT_ARG x0               // gpux.s: the kernels' directory
        ADR_L   x1, gx_kdir
        str     x0, [x1]
        b       .Lnext
.Lopt_gpulayers:                        // gpux.s: a line per layer
        mov     x0, #1
        ADR_L   x1, gx_verbose
        str     x0, [x1]
        b       .Lnext
.Lopt_gpucheck:                         // gpux.s: the GPU's outputs against the CPU's
        mov     x0, #1
        ADR_L   x1, gx_check
        str     x0, [x1]
        b       .Lnext
.Lopt_gpudnh: NEXT_ARG x0               // gxdnh.s: DeltaNet's value heads of a
        bl      parse_u64               // pass on the GPU (0: none)
        cmp     x0, #32
        b.hi    .Lusage
        ADR_L   x1, gx_dnh_set
        mov     x2, #1
        str     x2, [x1]
        ADR_L   x1, gx_dnh
        str     x0, [x1]
        b       .Lnext
.Lopt_gpuple: NEXT_ARG x0                // gpux.s: PLE's chunks of tokens on the
        bl      parse_u64               // GPU, at most 64 (gx_pemask's bits);
        cmp     x0, #64                 // 0: PLE on the CPU
        b.hi    .Lusage
        ADR_L   x1, gx_pchunk
        str     x0, [x1]
        b       .Lnext
.Lopt_hold: NEXT_ARG x0                  // hold_wait: the prompt after this file
        str     x0, [x24, #O_HOLD]
        b       .Lnext
.Lopt_serve:
        mov     x0, #1
        str     x0, [x24, #O_SERVE]
        b       .Lnext
.Lopt_ple: NEXT_ARG x0
        str     x0, [x24, #O_PLE]
        b       .Lnext
.Lopt_ovl: NEXT_ARG x0                  // model_init: ovl_map
        ADR_L   x1, g_ovl_path
        str     x0, [x1]
        b       .Lnext
.Lopt_mtp: NEXT_ARG x0
        str     x0, [x24, #O_MTP]
        b       .Lnext
.Lopt_mtps:
        mov     x0, #1
        str     x0, [x24, #O_MTPS]
        b       .Lnext
.Lopt_mtpspec:
        mov     x0, #1
        str     x0, [x24, #O_MTPSPEC]
        b       .Lnext
.Lopt_mtppq: NEXT_ARG x0
        str     x0, [x24, #O_MTPPQ]
        b       .Lnext
.Lopt_headpq: NEXT_ARG x0
        str     x0, [x24, #O_HEADPQ]
        b       .Lnext
.Lopt_mtpxrms: NEXT_ARG x0
        str     x0, [x24, #O_MTPXRMS]
        b       .Lnext
.Lopt_headlog: NEXT_ARG x0
        str     x0, [x24, #O_HEADLOG]
        b       .Lnext
.Lopt_mtpdraft: NEXT_ARG x0
        bl      parse_u64
        str     x0, [x24, #O_MTPDRAFT]
        b       .Lnext
.Lopt_mtpgate: NEXT_DEC
        fmov    w0, s0
        orr     x0, x0, #(1 << 32)
        str     x0, [x24, #O_MTPGATE]
        b       .Lnext
.Lopt_mtpfirst: NEXT_DEC
        fmov    w0, s0
        str     x0, [x24, #O_MTPFIRST]
        b       .Lnext
.Lopt_temp: NEXT_DEC
        str     s0, [x24, #(O_SMP + SMP_TEMP)]
        b       .Lnext
.Lopt_topk: NEXT_INT
        str     w0, [x24, #(O_SMP + SMP_TOPK)]
        b       .Lnext
.Lopt_topp: NEXT_DEC
        str     s0, [x24, #(O_SMP + SMP_TOPP)]
        b       .Lnext
.Lopt_minp: NEXT_DEC
        str     s0, [x24, #(O_SMP + SMP_MINP)]
        b       .Lnext
.Lopt_pres: NEXT_DEC
        str     s0, [x24, #(O_SMP + SMP_PRES)]
        b       .Lnext
.Lopt_freq: NEXT_DEC
        str     s0, [x24, #(O_SMP + SMP_FREQ)]
        b       .Lnext
.Lopt_seed: NEXT_INT
        str     x0, [x24, #(O_SMP + SMP_SEED)]
        mov     x0, #1
        str     x0, [x24, #O_SEEDED]
        b       .Lnext
.Lopt_keep: NEXT_DEC
        fcmp    s0, #0.0
        b.mi    .Lbad_num
        str     s0, [x24, #O_KEEP]
        b       .Lnext
.Lopt_lookup: NEXT_ARG x0
        bl      parse_u64
        str     x0, [x24, #O_LOOKUP]
        b       .Lnext
.Lopt_lookmin: NEXT_ARG x0
        bl      parse_u64
        str     x0, [x24, #O_LOOKMIN]
        b       .Lnext
.Lopt_lookfirst:
        mov     x0, #1
        str     x0, [x24, #O_LOOKFIRST]
        b       .Lnext
.Lopt_nohp:
        str     xzr, [x24, #O_HP]
        b       .Lnext
.Lopt_norepack:
        mov     x0, #1
        str     x0, [x24, #O_NOREPACK]
        b       .Lnext
.Lopt_tokens: NEXT_ARG x0
        str     x0, [x24, #O_TOKENS]
        b       .Lnext
.Lopt_tokenize:
        mov     x0, #1
        str     x0, [x24, #O_TOKENIZE]
        b       .Lnext
.Lopt_talks: NEXT_INT                   // --talks <n>
        sub     x9, x0, #1
        cmp     x9, #TALKS_MAX
        b.hs    .Lbad_num
        str     x0, [x24, #O_TALKS]
        b       .Lnext
.Lopt_kv: NEXT_ARG x22               // --kv f16 | f32
        mov     x0, x22
        ADR_L   x1, val_f16
        bl      str_eq
        ADR_L   x1, g_kv16
        str     x0, [x1]
        cbnz    x0, .Lnext
        FLAG    val_f32, .Lnext
        b       .Lusage
.Lopt_dump: NEXT_ARG x0
        str     x0, [x24, #O_DUMP]
.Lnext: add     x21, x21, #1
        b       .Larg
.Lusage:
        mov     x0, #2
        ADR_L   x1, msg_usage
        bl      write_cstr
        mov     x0, #2
        b       sys_exit_group

.Lbad_num:                              // the argument at x21 is no number
        mov     x0, #2
        ADR_L   x1, msg_err_num
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x20, x21, lsl #3]
        bl      write_cstr
        ERR     msg_nl0

.Largs_done:
        ldr     x0, [x24, #O_MODEL]
        cbz     x0, .Lusage
        bl      sys_clock_ns
        str     x0, [x24, #O_T0]
        ldr     x9, [x24, #O_SEEDED]    // no --seed: from the clock
        cbnz    x9, 1f
        str     x0, [x24, #(O_SMP + SMP_SEED)]
1:      ldr     x0, [x24, #O_MODEL]
        ldr     x1, [x24, #O_CTX]
        ldr     x2, [x24, #O_HP]
        ldr     x3, [x24, #O_NOREPACK]
        eor     x3, x3, #1
        ldr     x4, [x24, #O_TOKENIZE]  // --tokenize: no weights needed, no
        cmp     x4, #0                  // repack (2)
        mov     x4, #2
        csel    x3, x4, x3, ne
        ldr     x9, [x24, #O_TOKENIZE]  // the MTP block (model_init: mtp_open),
        cbnz    x9, 2f                  // not for --tokenize
        ldr     x9, [x24, #O_MTP]
        ADR_L   x10, g_mtp_path
        str     x9, [x10]
        ldr     x9, [x24, #O_HEADPQ]    // with --head-pq a copy of the LM head
        ldr     x10, [x24, #O_MTPSPEC]  // only after its file, if at all
        ldr     x11, [x24, #O_LOOKUP]   // (lmh_settle; decode without drafts
        orr     x10, x10, x11           // reads the whole head)
        cmp     x9, #0
        ccmp    x10, #0, #4, ne
        cset    x9, ne
        ADR_L   x10, g_lmh_late
        str     x9, [x10]
2:      bl      model_init
        cmp     x0, #0
        b.ge    1f
        cmn     x0, #5
        b.ne    11f
        ERR     msg_err_ovl
11:     ERR     msg_err_model
1:      ADR_L   x9, g_ctx               // v7 with PLE: its n-gram table
        ldr     x9, [x9, #CTX_Q4F]
        tbz     x9, #1, 2f              // Q4F_PLE
        ldr     x0, [x24, #O_PLE]
        cbnz    x0, 3f
        ERR     msg_err_ple
3:      bl      q4_ple_open
        cbz     x0, 4f
        ERR     msg_err_ple
4:      ldr     x0, [x24, #O_TOKENIZE]  // the PLE projections in BF16 (no
        cbnz    x0, 2f                  // weights for --tokenize)
        bl      q4_ple_bf16
        bl      q4_rows_bf16            // the routers', the indexer's
2:      ADR_L   x9, mtp_on              // with the MTP block only:
        ldr     x9, [x9]
        cbz     x9, .Lhpq_idle
        ldr     x0, [x24, #O_MTPPQ]     // --mtp-pq: the draft head's PQ file
        cbz     x0, 5f
        mov     x1, #0
        bl      mtp_pq_open
        cbz     x0, 5f
        ERR     msg_err_pq
5:      ldr     x0, [x24, #O_HEADPQ]    // --head-pq: its second layer, or the
        cbz     x0, 3f                  // file for both heads. Without drafts
        ldr     x9, [x24, #O_MTPSPEC]   // (or their statistics) every token
        ldr     x10, [x24, #O_LOOKUP]   // reads the whole head: no need of it
        orr     x9, x9, x10
        ldr     x10, [x24, #O_MTPS]
        orr     x9, x9, x10
        cbnz    x9, 7f
.Lhpq_idle:
        ldr     x0, [x24, #O_HEADPQ]
        cbz     x0, 3f
        mov     x0, #2
        ADR_L   x1, msg_hpq_idle
        bl      write_cstr
        b       3f
7:      mov     x1, #1
        bl      mtp_pq_open
        cbz     x0, 3f
        ERR     msg_err_hpq
3:      bl      lmh_settle
        ldr     x0, [x24, #O_MTPXRMS]   // --mtp-xrms
        cbz     x0, 6f
        bl      mtp_xrms_init
        cbz     x0, 6f
        ERR     msg_err_xrms
6:      ldr     x0, [x24, #O_HEADLOG]   // --head-log
        cbz     x0, 4f
        bl      mtp_log_open
        cbz     x0, 4f
        ERR     msg_err_hlog
4:      ldr     s0, [x24, #O_KEEP]      // --keep-script
        fcmp    s0, #0.0
        b.le    .Lno_keep
        bl      scr_open
        cbz     x0, 1f
        ERR     msg_err_keep
1:      mov     x0, #2
        ADR_L   x1, msg_keep1
        bl      write_cstr
        ldr     s0, [x24, #O_KEEP]
        fcvt    d0, s0
        mov     x0, #2
        bl      write_f64_3dp
        mov     x0, #2
        ADR_L   x1, msg_keep2
        bl      write_cstr
.Lno_keep:
        add     x0, x24, #O_SMP         // how the tokens are drawn (sample.s)
        bl      smp_set
        bl      smp_report
        bl      sys_clock_ns
        ldr     x1, [x24, #O_T0]
        sub     x0, x0, x1
        ucvtf   d0, x0
        ADR_L   x9, d_1e6
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        ADR_L   x1, msg_load
        bl      write_cstr
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, msg_ms_nl
        bl      write_cstr
        ldr     x0, [x24, #O_THREADS]
        bl      tp_init
        bl      npu_mem_avail           // what npu_init divides, read before the
        ADR_L   x9, npu_mem0            // GPU takes its part: what the NPU gets
        str     x0, [x9]                // must not hang on the GPU
        ldr     x0, [x24, #O_GPU]       // --gpu: the GPU's context and thread, on
        cbz     x0, .Lgpu_direct        // a CPU the pool leaves
        bl      gpux_init
.Lgpu_direct:
        ldr     x9, [x24, #O_GPUDIR]    // --gpu-direct: one more worker for the
        cbz     x9, .Lgpu_ready         // experts (gxdirect.s), not with --gpu
        ldr     x0, [x24, #O_GPU]
        bl      gd_init
.Lgpu_ready:
        ADR_L   x25, g_ctx
        ldr     x0, [x24, #O_NPU]       // --npu, a model with experts: side
        ldr     x1, [x25, #CTX_IS_MOE]  // threads on the A55 that the pool and
        cmp     x0, #0                  // the GPU's threads leave
        ccmp    x1, #0, #4, ne
        b.eq    .Lside_ready
        ldr     x0, [x24, #O_SIDE]
        ADR_L   x1, gx_tcpu
        ADR_L   x9, gx_nt
        ldr     x2, [x9]
        bl      tp_side_init
        ADR_L   x9, gd_up               // --gpu-direct whose thread was given the
        ldr     x9, [x9]                // only CPU a side thread could have
        cmp     x9, #0                  // (--gpu-cpus): they share it, for
        ccmp    x0, #0, #0, ne          // without side threads the NPU would get
        b.ne    1f                      // other experts (npux.s: nx_bytes)
        ldr     x0, [x24, #O_SIDE]
        ADR_L   x1, gx_tcpu
        mov     x2, #0
        bl      tp_side_init
1:      bl      gd_sides                // (--gpu-direct: too many of them?)
.Lside_ready:
        ldr     x0, [x24, #O_SERVE]
        cbnz    x0, .Lsrv_init
        ldr     x0, [x24, #O_TOKENS]
        cbnz    x0, 30f
        ldr     x0, [x24, #O_PROMPT]
        ldr     x1, [x25, #CTX_BUF_PROMPT]
        mov     x2, #MAX_PROMPT_TOKENS
        ldr     x3, [x24, #O_RAW]
        ldr     x4, [x24, #O_THINK]
        bl      tok_build_chat_prompt
        b       31f
30:     bl      parse_tokens
31:     mov     x23, x0                 // n_prompt
        cbnz    x23, 2f
        ERR     msg_err_prompt
2:      ldr     x0, [x24, #O_TOKENIZE]
        cbz     x0, 32f
        ADR_L   x0, msg_empty           // --tokenize: the IDs to stdout, no model run
        ldr     x1, [x25, #CTX_BUF_PROMPT]
        mov     x2, x23
        mov     x3, #1
        bl      write_tok_csv
        mov     x0, #0
        b       sys_exit_group
32:     ldr     x0, [x25, #CTX_MAX_SEQ]
        cmp     x23, x0
        csel    x23, x23, x0, ls
        ldr     x0, [x24, #O_PRINT]
        cbz     x0, 3f
        ADR_L   x0, msg_ptoks
        ldr     x1, [x25, #CTX_BUF_PROMPT]
        mov     x2, x23
        mov     x3, #2
        bl      write_tok_csv
3:
.Lnpu_setup:
        mov     x0, #MAX_BATCH
        str     x0, [x24, #O_CAP]
        ldr     x0, [x24, #O_NPU]
        cbnz    x0, 37f
        ldr     x0, [x25, #CTX_IS_MOE]  // experts: the prompt layer by layer
        cbz     x0, 34f                 // (moe_prefill, q35_prefill in v6), on
32:     ldr     x0, [x24, #O_BATCH]     // the CPU in passes of MAX_BATCH
        cbnz    x0, 34f                 // tokens; --batch 1: token by token
        mov     x0, #MAX_BATCH
        str     x0, [x24, #O_BATCH]
        b       34f
37:     ldr     x0, [x25, #CTX_IS_HYB]  // --npu: v6 and v7, a prompt shorter than
        cbz     x0, 371f                // --npu-min runs on the CPU
        ldr     x0, [x24, #O_NPUANY]
        cbnz    x0, 371f
        ldr     x0, [x24, #O_NPUMIN]
        cmp     x23, x0
        b.lo    32b
371:    ldr     x0, [x24, #O_BATCH]     // --npu: the prompt's matmuls on the NPU,
        cmp     x0, #0                  // NPU_BATCH tokens per pass by default;
        mov     x1, #NPU_BATCH          // its largest pass sets how finely K is
        csel    x0, x1, x0, eq          // split (npu_init): the first of the
        cmp     x0, x1                  // passes of equal size below
        csel    x0, x0, x1, ls
        ldr     x1, [x24, #O_NPUANY]    // --npu-any, --serve: the split of a full
        cbnz    x1, 35f                 // pass, the attention of a prompt up to
        add     x2, x23, x0             // the KV length
        sub     x2, x2, #1
        udiv    x2, x2, x0              // passes
        add     x0, x23, x2
        sub     x0, x0, #1
        udiv    x0, x0, x2              // tokens of the first
        mov     x1, x23                 // and of the prompt (its attention)
        b       36f
35:     ldr     x1, [x25, #CTX_MAX_SEQ]
        mov     x2, #NPU_MAX_PROMPT
        cmp     x1, x2
        csel    x1, x1, x2, ls
36:     bl      npu_init
        cbz     x0, 31f
        ldr     x0, [x25, #CTX_IS_MOE]  // no NPU: experts as without --npu
        cbnz    x0, 32b
        b       34f
31:     mov     x0, #NPU_BATCH
        str     x0, [x24, #O_CAP]
        ldr     x1, [x24, #O_BATCH]
        cbnz    x1, 34f
        str     x0, [x24, #O_BATCH]
34:     ldr     x0, [x24, #O_BATCH]     // tokens per pass: unless --batch, the
        cbnz    x0, 33f                 // choice of tp_init, and a last pass of
        ADR_L   x1, tp_batch            // up to BATCH_MERGE tokens joins the
        ldr     x0, [x1]                // one before
        str     x0, [x24, #O_BATCH]
        mov     x0, #BATCH_MERGE
        str     x0, [x24, #O_MERGE]
33:     ldr     x0, [x24, #O_BATCH]     // at most the pass buffers
        ldr     x1, [x24, #O_CAP]
        cmp     x0, x1
        csel    x0, x0, x1, ls
        str     x0, [x24, #O_BATCH]
        ldr     x0, [x24, #O_SERVE]
        cbnz    x0, .Lsrv_ready
        ldr     x0, [x24, #O_HOLD]      // --hold: the prompt once the file exists
        cbz     x0, .Lprefill
        bl      hold_wait
        // ---------------- prefill ----------------
.Lprefill:
        ADR_L   x9, tp_little_off       // the prompt on every thread of the pool
        str     xzr, [x9]
        bl      sys_clock_ns
        str     x0, [x24, #O_T0]
.Lprompt:
39:     bl      gd_count0               // (--gpu-direct: its report's counts)
        mov     x26, #0
        ldr     x0, [x24, #O_START]     // --serve: the last prompt once more: the
        cmp     x0, x23                 // state after it is in place (srv_same),
        b.ne    390f                    // there is nothing to run
        bl      pr_nologits
        mov     x26, x23
        b       5f
390:    ldr     x0, [x24, #O_BATCH]     // batched when the weights are repacked
        cmp     x0, #1
        b.ls    4f
        ldr     x0, [x25, #CTX_IS_HYB]  // v6, v7: q35_prefill, of a long prompt
        cbz     x0, 44f                 // the last part
391:    bl      pr_part
        cbz     x0, 392f
        ldr     x0, [x24, #O_SERVE]     // --serve: asked to stop between two
        cbz     x0, 391b                // parts, or to read only one, it ends the
        ADR_L   x9, srv_most            // prompt here: one token more, for its
        ldr     x9, [x9]                // logits, then srv_stopped reads the byte
        cbnz    x9, 393f
        bl      srv_waits
        cbz     x0, 391b
393:    ldr     x23, [x24, #O_START]
        add     x23, x23, #1
        ADR_L   x9, srv_cut
        str     x23, [x9]
        mov     x10, #1                 // (as after a part of a question: the
        ADR_L   x9, srv_part            // next one leaves SLOT_PREV)
        str     x10, [x9]
        ADR_L   x9, q35_cut             // (no snapshot after it: the one at the
        ldp     x10, x11, [x9]          // end of the common tokens is left by the
        cmp     x10, x23                // part that gets there: srv_reuse)
        b.lo    391b
        str     xzr, [x9, #8]
        cbz     x11, 391b
        ADR_L   x9, srv_wslot
        ldr     x9, [x9]
        cmp     x9, #SLOT_PREV
        b.ne    391b
        ADR_L   x9, srv_later
        str     x10, [x9]
        b       391b
392:    bl      pr_nologits             // its next token by the codes, or none?
        cmp     x0, #0
        cset    x2, eq                  // else the logits
        ldr     x0, [x25, #CTX_BUF_PROMPT]
        mov     x1, x23
        ldr     x3, [x24, #O_BATCH]     // passes on the NPU: at most these
        ldr     x4, [x24, #O_START]     // from a snapshot's position (--serve)
        bl      q35_prefill
        mov     x26, x23
        b       5f
44:     ldr     x0, [x25, #CTX_IS_MOE]  // experts: layer by layer
        cbz     x0, 38f
        ldr     x0, [x25, #CTX_BUF_PROMPT]
        mov     x1, x23
        mov     x2, #1
        ldr     x3, [x24, #O_BATCH]     // passes on the NPU: at most these
        bl      moe_prefill
        mov     x26, x23
        b       5f
38:
        ADR_L   x0, g_mm_delta
        ldr     x0, [x0]
        cbz     x0, 4f
40:     cmp     x26, x23
        b.hs    5f
        sub     x1, x23, x26
        ADR_L   x9, g_npu_on            // NPU: the rest in passes of equal size
        ldr     x9, [x9]                // (no small last pass for the tiles)
        cbz     x9, 41f
        ldr     x0, [x24, #O_BATCH]
        add     x2, x1, x0
        sub     x2, x2, #1
        udiv    x2, x2, x0
        add     x1, x1, x2
        sub     x1, x1, #1
        udiv    x1, x1, x2
        b       42f
41:     ldr     x0, [x24, #O_BATCH]
        ldr     x2, [x24, #O_MERGE]
        add     x2, x2, x0
        ldr     x3, [x24, #O_CAP]
        cmp     x2, x3
        csel    x2, x2, x3, ls
        cmp     x1, x2
        csel    x1, x1, x0, ls          // tokens in this pass: the rest if it fits
42:     mov     x27, x1
        ldr     x0, [x25, #CTX_BUF_PROMPT]
        add     x0, x0, x26, lsl #2
        mov     x2, x26                 // pos0
        add     x3, x26, x1
        cmp     x3, x23
        cset    x3, eq                  // logits only after the last pass
        bl      transformer_forward_batch
        add     x26, x26, x27
        b       40b
4:      cmp     x26, x23
        b.hs    5f
        ADR_L   x9, q35_cut             // --serve: a snapshot inside the prompt
        ldp     x9, x1, [x9]
        cbz     x1, 45f
        cmp     x9, x26
        b.ne    45f
        mov     x0, #0
        bl      q35_snap
45:     ldr     x0, [x25, #CTX_BUF_PROMPT]
        ldr     w0, [x0, x26, lsl #2]
        mov     x1, x26
        add     x2, x26, #1
        cmp     x2, x23
        cset    x2, eq                  // logits only for the last prompt token
        bl      transformer_forward
        ADR_L   x9, mtp_on              // the MTP block reads each prompt
        ldr     x9, [x9]                // token's streams (buf_mh, as after
        cbz     x9, 46f                 // q35_prefill)
        ldr     x0, [x25, #CTX_BUF_MH]
        ldr     x2, [x25, #CTX_DIM]
        lsl     x2, x2, #4
        madd    x0, x26, x2, x0
        ldr     x1, [x25, #CTX_BUF_H]
        bl      mtp_copy
46:     add     x26, x26, #1
        b       4b
5:      ADR_L   x9, g_npu_on            // the NPU's fp16 outputs became inf
        ldr     x9, [x9]                // (beyond 65504) when the logits, or
        cbz     x9, 59f                 // the last token's streams, are not
        ldr     x0, [x25, #CTX_BUF_LOGITS] // finite: the prompt again on the
        ldr     x1, [x25, #CTX_VOCAB_SIZE] // CPU
        ADR_L   x9, pr_how
        ldr     x9, [x9]
        cbz     x9, 51f
        ldr     x0, [x25, #CTX_BUF_MH]
        ldr     x1, [x25, #CTX_DIM]
        lsl     x1, x1, #2              // HC dim values
        sub     x9, x23, #1
        mul     x9, x9, x1
        add     x0, x0, x9, lsl #2
51:     bl      npu_finite
        cbnz    x0, 59f
        ADR_L   x9, g_npu_on
        str     xzr, [x9]
        str     xzr, [x24, #O_START]    // from position 0 (the state is not
        ADR_L   x9, srv_kept            // that of the start any more), and in
        str     xzr, [x9]               // the CPU's passes (its buffers hold
        ADR_L   x9, mtp_from            // MAX_BATCH tokens)
        str     xzr, [x9]
        ADR_L   x9, srv_most            // (in one go to where this part ends: the
        str     xzr, [x9]               // next request is back on the NPU)
        ADR_L   x1, tp_batch
        ldr     x0, [x1]
        str     x0, [x24, #O_BATCH]
        mov     x0, #BATCH_MERGE
        str     x0, [x24, #O_MERGE]
        mov     x0, #MAX_BATCH
        str     x0, [x24, #O_CAP]
        mov     x0, #2
        ADR_L   x1, msg_npu_inf
        bl      write_cstr
        b       39b
59:     ldr     x0, [x24, #O_SERVE]     // --serve, v6 and v7: the state the
        cbz     x0, 58f                 // prompt leaves for the positions after
        ldr     x0, [x25, #CTX_IS_HYB]  // it, and its tokens (srv_snapshot)
        cbz     x0, 58f
        bl      srv_snapshot
58:     ADR_L   x9, smp_from            // the answer begins here: for the
        ldr     x10, [x25, #CTX_BUF_PROMPT] // penalties (sample.s), of whose
        stp     x23, x10, [x9]          // tokens there is none yet, and for
        mov     x0, x23                 // --keep-script
        bl      scr_start
        ADR_L   x9, pr_how              // the first token by the codes
        ldr     x9, [x9]
        cbz     x9, 581f
        mov     x0, x23
        mov     x1, #1
        ADR_L   x2, mtp_dr
        bl      mtp_sure_heads
581:    bl      sys_clock_ns
        str     x0, [x24, #O_T1]
        ldr     x0, [x24, #O_GPU]       // --gpu: what the GPU took of the prompt
        cbz     x0, .Lgpu_reported
        bl      gpux_report
.Lgpu_reported:
        bl      gd_report               // --gpu-direct: the same
        .ifdef NPU_PROF
        bl      npu_prof_print
        .endif
        ldr     x0, [x24, #O_DUMP]
        cbz     x0, 6f
        bl      sys_open_wr
        cmp     x0, #0
        b.lt    6f
        mov     x27, x0
        ldr     x1, [x25, #CTX_BUF_LOGITS]
        ldr     x2, [x25, #CTX_VOCAB_SIZE]
        lsl     x2, x2, #2
        bl      sys_write_all
        mov     x0, x27
        bl      sys_close
6:      ADR_L   x9, hn_tok
        ldr     x0, [x9]
        ADR_L   x9, pr_how
        ldr     x9, [x9]
        cbnz    x9, 64f
        ldr     x0, [x25, #CTX_BUF_LOGITS]
        mov     x1, x23
        bl      pick_token
64:     mov     x27, x0                 // next token
        mov     x28, #0                 // n_gen
        mov     x26, x23                // pos
        bl      lk_setup                // --lookup: its drafts a pass (lk_n)
        // Each --serve request has its own draft counts and stage timings.
        ADR_L   x9, mtp_drafts
        str     xzr, [x9]
        ADR_L   x9, mtp_hits
        str     xzr, [x9]
        ADR_L   x9, spec_nodr
        str     xzr, [x9]
        ADR_L   x9, sure_n
        str     xzr, [x9]
        ADR_L   x9, sure_two
        stp     xzr, xzr, [x9]          // (and sure_full)
        ADR_L   x9, hq_nx
        stp     xzr, xzr, [x9]          // (and hq_nr, hq_ng, hq_nw)
        stp     xzr, xzr, [x9, #16]
        ADR_L   x9, spec_t
        stp     xzr, xzr, [x9]
        stp     xzr, xzr, [x9, #16]
        str     xzr, [x9, #32]
        ADR_L   x9, mtp_from            // the first entry the MTP block lacks
        ldr     x10, [x9]
        ADR_L   x9, spec_next
        str     x10, [x9]
        ldr     x0, [x24, #O_MTPSPEC]   // spec_mtp: the MTP block drafts in the
        ADR_L   x9, mtp_on              // spec loop
        ldr     x9, [x9]
        cmp     x0, #0
        csel    x9, x9, xzr, ne
        ADR_L   x10, spec_mtp
        str     x9, [x10]
        ADR_L   x10, lk_n               // that loop (or --lookup's): the first
        ldr     x10, [x10]              // token out now, before the block's
        orr     x9, x9, x10             // entries of the prompt and the first
        cbz     x9, 65f                 // drafts
        bl      spec_bufs
        cbz     x0, 65f
        ADR_L   x9, g_npu_on
        str     xzr, [x9]
        ldr     x9, [x25, #CTX_BUF_PROMPT]
        str     w27, [x9, x26, lsl #2]  // at n_prompt
        bl      sys_clock_ns            // decoding's time starts here
        str     x0, [x24, #O_T2]
        SPEC_EMIT
        ldr     x0, [x24, #O_MAX_TOK]   // -n 1: no drafts for it
        mov     x21, #1
        cmp     x28, x0
        b.hs    8f
65:     ldr     x0, [x24, #O_MTPS]      // --mtp-stats, --mtp-spec: the MTP
        ldr     x9, [x24, #O_MTPSPEC]   // block's entries of the prompt, then its
        orr     x0, x0, x9              // first draft (the next token's next;
        cbz     x0, 60f                 // with --mtp-draft the next drafts)
        ADR_L   x9, mtp_on
        ldr     x9, [x9]
        cbz     x9, 60f
        ldr     x9, [x24, #O_MTPSPEC]
        cbz     x9, 591f
        bl      spec_setup
591:    ldr     x0, [x25, #CTX_BUF_PROMPT]
        ADR_L   x9, mtp_from            // (--serve: from the last position of
        ldr     x1, [x9]                // the prefix taken over, whose entry
        sub     x2, x23, #1             // the last request made with its own
                                        // next token, or the first it lacks)
        bl      mtp_prefill
        ADR_L   x9, spec_next           // (with the last token's, made below)
        str     x23, [x9]
        ldr     x9, [x24, #O_MTPSPEC]
        cbz     x9, .Lfirst_draft
        ldr     x9, [x24, #O_MAX_TOK]
        cmp     x9, #2                  // first token and at most one decode
        b.hi    .Lfirst_draft
        ADR_L   x9, spec_nd
        str     xzr, [x9]
        ADR_L   x9, mtp_csteps
        str     xzr, [x9]
        ADR_L   x9, spec_next           // (not the last token's)
        sub     x10, x23, #1
        str     x10, [x9]
        b       60f
.Lfirst_draft:
        ldr     x0, [x25, #CTX_BUF_H]
        ldr     x1, [x25, #CTX_BUF_MH]
        ldr     x2, [x25, #CTX_DIM]
        lsl     x2, x2, #4
        sub     x9, x23, #1
        madd    x1, x9, x2, x1
        bl      mtp_copy
        ldr     x9, [x25, #CTX_BUF_PROMPT]      // the first token at n_prompt
        add     x9, x9, x23, lsl #2             // (as the loop below stores it),
        str     w27, [x9]                       // its n-gram rows asked for
        ldur    w1, [x9, #-4]
        mov     w2, w1
        cmp     x23, #2
        b.lo    601f
        ldur    w2, [x9, #-8]
601:    mov     w0, w27
        bl      q4_ple_ask
        mov     w0, w27
        sub     x1, x23, #1
        bl      mtp_draft_tok
        ADR_L   x9, mtp_draft
        str     x0, [x9]
        ldr     x9, [x24, #O_MTPSPEC]
        cbz     x9, 60f
        sub     x0, x23, #1
        ldr     x1, [x24, #O_MAX_TOK]
        sub     x1, x1, #2              // first token and the pass's bonus
        bl      spec_chain_n
60:     ADR_L   x9, spec_mtp            // --lookup: lk_first, its drafts before
        ldr     x9, [x9]                // the block's (without the block, or
        ADR_L   x10, lk_src             // with --lookup-first), else only where
        str     xzr, [x10]              // the block has none; lk_min; its first
        ADR_L   x10, lk_n               // drafts, from the text up to the first
        ldr     x10, [x10]              // token at n_prompt (without the block
        cbz     x10, 62f                // the sets of slots first)
        ldr     x11, [x24, #O_LOOKFIRST]
        cmp     x9, #0
        csinc   x11, x11, xzr, ne
        ADR_L   x10, lk_first
        str     x11, [x10]
        ldr     x10, [x24, #O_LOOKMIN]  // the shortest match: --lookup-min, else
        cbnz    x10, 63f                // LK_MIN_DEF, and with --lookup-first
        mov     x10, #LK_MIN_DEF        // before the MTP block one more than
        cbz     x9, 63f                 // its drafts a pass (the lookup's then
        cbz     x11, 63f                // as many as its, or more)
        ADR_L   x11, spec_dmax
        ldr     x10, [x11]
        add     x10, x10, #1
63:     cmp     x10, #1
        csinc   x10, x10, xzr, hs       // 1 .. LK_NMAX
        mov     x11, #LK_NMAX
        cmp     x10, x11
        csel    x10, x10, x11, ls
        ADR_L   x11, lk_min
        str     x10, [x11]
        cbnz    x9, 61f
        bl      spec_setup
        ADR_L   x9, spec_nd
        str     xzr, [x9]
61:     ADR_L   x9, lk_first            // (after the block, where it has no
        ldr     x9, [x9]                // drafts)
        ADR_L   x10, spec_nd
        ldr     x10, [x10]
        cmp     x10, #0
        ccmp    x9, #0, #0, ne
        b.eq    62f
        ldr     x9, [x25, #CTX_BUF_PROMPT]
        str     w27, [x9, x23, lsl #2]
        add     x0, x23, #1
        bl      lk_drafts
62:
        // ---------------- decode ----------------
        ADR_L   x9, tp_mixed            // generation reads memory: on a pool of
        ldr     x9, [x9]                // A76 and A55 the A55 threads sit it out
        ADR_L   x10, tp_little_off      // (they took each token longer than the
        str     x9, [x10]               // A76 alone)
        cbnz    x28, .Ltimed
        bl      sys_clock_ns
        str     x0, [x24, #O_T2]
.Ltimed:
        .ifdef MOE_PROF
        ADR_L   x9, tp_prof             // the pool's jobs of generation only
        stp     xzr, xzr, [x9]
        str     xzr, [x9, #16]
        ADR_L   x9, tokp_n              // the times of its tokens
        str     xzr, [x9]
        bl      tok_prof_mark
        .endif
        // --mtp-spec: decode in passes of the trunk over
        // one confirmed token at P (x26) and up to four drafts at P+1...
        // The trunk's DeltaNet states end each pass after the confirmed token;
        // the updates of the drafts taken are done in the next one, or before
        // anything else reads the states (dn_pend: dnp_head_item, dnp_layer,
        // q35_dn_flush), the convolution's history after each draft but the
        // last in a set of slots of its own (spec_dn, dn_dlt, dn_hsrc). So the
        // snapshot (spec_snap, past the first set's bytes) holds only the rest
        // of the state. Drafts refused after taken ones rewrote ring slots that
        // the kept positions' next ones read: those come back from the
        // snapshot (q35_snap_slots), PLE's context is
        // set again (q4_ple_ctx). The MTP block's entries follow the kept
        // positions (spec_next: the first one not made; the chain's entries of
        // the drafts taken stay, mtp_csteps).
        // --lookup: drafts from the text so far (lk_drafts: the tokens after
        // the latest earlier occurrence of its last LK_NMAX .. lk_min tokens).
        // With the MTP block they fill the passes it leaves without drafts
        // (its first draft below --mtp-first); with --lookup-first, or without
        // the block, they come first (lk_first) and the block's entries wait
        // until it drafts again (mtp_draft_from makes them from spec_next on).
        ldr     x9, [x25, #CTX_BUF_PROMPT] // pick_token: the answer's tokens by
        ldr     x10, [x25, #CTX_BUF_GEN]   // position (with drafts all of the
        sub     x10, x10, x23, lsl #2      // text's are in buf_prompt)
        cmp     x28, #0
        csel    x9, x9, x10, ne
        ADR_L   x10, smp_from
        str     x9, [x10, #8]
        cbz     x28, 7f                 // (its first token is out)
80:     ldr     x0, [x24, #O_MAX_TOK]   // -n reached: no pass after it
        mov     x21, #1
        cmp     x28, x0
        b.hs    8f
        add     x11, x26, #1            // the context full (its last position
        ldr     x12, [x25, #CTX_MAX_SEQ] // takes a pass without drafts)
        mov     x21, #2
        cmp     x11, x12
        b.hi    8f
        ADR_L   x13, spec_nd            // drafts past the context dropped
        ldr     x14, [x13]
        add     x9, x11, x14
        cmp     x9, x12
        b.ls    801f
        sub     x14, x12, x11
        str     x14, [x13]
801:    ADR_L   x9, spec_nd             // no drafts (--mtp-first): the
        ldr     x9, [x9]                // pending tokens on the trunk's own
        cbz     x9, 88f                 // state, nothing to undo
        SPEC_T0
        mov     x0, #0
        bl      spec_snapshot
        SPEC_T1 3
        SPEC_T0
        ADR_L   x9, spec_nd
        ldr     x13, [x9]
        add     x11, x26, #1            // first draft
        ldr     x12, [x25, #CTX_BUF_PROMPT]
        ADR_L   x14, mtp_dr
        mov     x15, #0
811:    ldr     x9, [x14, x15, lsl #3]
        add     x16, x11, x15
        str     w9, [x12, x16, lsl #2]
        add     x15, x15, #1
        cmp     x15, x13
        b.lo    811b
        ldr     x9, [x25, #CTX_BUF_DN]  // set i: the history of DeltaNet's
        ADR_L   x14, spec_dn            // convolution after the pass's draft
        ADR_L   x15, dn_dlt             // i + 1
        mov     x16, #0
812:    ldr     x17, [x14, x16, lsl #3]
        sub     x17, x17, x9
        str     x17, [x15, x16, lsl #3]
        add     x16, x16, #1
        cmp     x16, x13
        b.lo    812b
        ldr     x17, [x15]
        ADR_L   x14, dn_delta
        str     x17, [x14]
        mov     x17, #1                 // the attention of its tokens as decode's
        ADR_L   x14, qp_g1              // (attn_kv_pass, attn_h_pass)
        str     x17, [x14]
        mov     x0, x12
        add     x1, x11, x13            // P + 1 + nd
        mov     x2, #0
        sub     x3, x1, x26             // 1 + nd
        mov     x4, x26
        bl      q35_prefill
        ADR_L   x9, dn_delta
        str     xzr, [x9]
        ADR_L   x9, dn_pend             // done in the pass
        str     xzr, [x9]
        ADR_L   x9, dn_hsrc
        str     xzr, [x9]
        ADR_L   x9, qp_g1
        str     xzr, [x9]
        SPEC_T1 0
        SPEC_T0
        add     x0, x26, #1             // Q6_K computes all heads in one sweep
        ADR_L   x9, spec_nd
        ldr     x1, [x9]
        SURE_ON x9, 85f                 // --head-pq: by the scores, up to the
        add     x1, x1, #1              // first draft refused (mtp_sure_heads)
        ADR_L   x2, mtp_dr
        bl      mtp_sure_heads
        mov     x9, #1
        b       84f
85:     cmp     x1, #1
        b.ne    82f
        ADR_L   x9, g_lmh_wt
        ldr     w9, [x9]
        cmp     w9, #5
        b.ne    83f
        bl      mtp_trunk_next2
        ADR_L   x9, hn_tok
        stp     x0, x1, [x9]
        mov     x9, #1
        b       84f
82:     add     x1, x1, #1
        bl      mtp_trunk_nextn
        mov     x9, #1
        b       84f
83:     bl      mtp_trunk_next
        ADR_L   x9, hn_tok
        str     x0, [x9]
        mov     x9, #0
84:     ADR_L   x10, spec_h2
        str     x9, [x10]
        SPEC_T1 1
        ADR_L   x9, spec_nd             // a: the drafts taken (the first ones
        ldr     x13, [x9]               // up to a refused one)
        ADR_L   x14, mtp_dr
        ADR_L   x15, hn_tok
        mov     x16, #0
85:     cmp     x16, x13
        b.hs    86f
        ldr     x9, [x14, x16, lsl #3]
        ldr     x10, [x15, x16, lsl #3]
        cmp     x9, x10
        b.ne    86f
        add     x16, x16, #1
        b       85b
86:     ADR_L   x9, spec_a
        str     x16, [x9]
        ADR_L   x11, mtp_drafts         // the drafts and those taken (--lookup's
        ADR_L   x12, mtp_hits           // apart, and its passes)
        ADR_L   x9, lk_src
        ldr     x9, [x9]
        cbz     x9, 861f
        ADR_L   x11, lk_np
        ldr     x12, [x11]
        add     x12, x12, #1
        str     x12, [x11]
        ADR_L   x11, lk_nd
        ADR_L   x12, lk_na
861:    ldr     x9, [x11]
        add     x9, x9, x13
        str     x9, [x11]
        ldr     x9, [x12]
        add     x9, x9, x16
        str     x9, [x12]
        cbz     x16, 87f
        ADR_L   x9, spec_h2             // taken; with nd 1 and no Q6_K head the
        ldr     x9, [x9]                // trunk's token after the draft by its
        cbnz    x9, 87f                 // own head
        SPEC_T0
        add     x0, x26, #2
        bl      mtp_trunk_next
        ADR_L   x9, hn_tok
        str     x0, [x9, #8]
        SPEC_T1 1
87:     ADR_L   x9, spec_ph
        mov     x10, #1
        str     x10, [x9]
        ADR_L   x9, spec_i              // out: the a drafts, the trunk's token
        str     xzr, [x9]               // after them
871:    ADR_L   x9, spec_i
        ldr     x10, [x9]
        ADR_L   x11, hn_tok
        ldr     x27, [x11, x10, lsl #3]
        SPEC_EMIT
        ADR_L   x9, spec_i
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        ADR_L   x11, spec_a
        ldr     x11, [x11]
        cmp     x10, x11
        b.ls    871b
        ADR_L   x9, spec_a
        ldr     x0, [x9]
        bl      spec_settle
872:    ADR_L   x9, spec_ph
        str     xzr, [x9]
        ADR_L   x9, spec_c              // the trunk's token after c pending at
        ldr     x17, [x9]               // c + 1; the MTP block's entries up to
        ADR_L   x9, spec_a              // c, the last one drafting, and the
        ldr     x16, [x9]               // drafts after it
        ADR_L   x11, hn_tok
        ldr     x11, [x11, x16, lsl #3]
        ldr     x12, [x25, #CTX_BUF_PROMPT]
        add     x13, x17, #1
        str     w11, [x12, x13, lsl #2]
        SPEC_T0
        add     x12, x12, x17, lsl #2   // its n-gram rows asked for now, before
        ldp     w1, w0, [x12]           // the drafts after it (c is not the
        mov     w2, w1                  // first token)
        cbz     x17, 877f
        ldur    w2, [x12, #-4]
877:    bl      q4_ple_ask
        ADR_L   x9, spec_c
        ldr     x17, [x9]
        ADR_L   x9, spec_a
        ldr     x16, [x9]
        ldr     x9, [x24, #O_MAX_TOK]
        sub     x9, x9, x28
        cmp     x9, #1                  // one token left: decode it directly
        b.ls    875f
        ADR_L   x9, spec_next
        ldr     x1, [x9]
        ADR_L   x9, mtp_csteps          // (the entries the last chain made
        ldr     x9, [x9]                // for the drafts taken stay:
        cmp     x9, x16                 // spec_next + min(a, its steps))
        csel    x9, x9, x16, ls
        add     x1, x1, x9
        ADR_L   x9, spec_next
        str     x1, [x9]
        ADR_L   x9, lk_first            // --lookup first: its drafts after
        ldr     x9, [x9]                // c + 1 (the MTP block's entries
        cbz     x9, 876f                // wait)
        add     x0, x17, #2
        bl      lk_drafts
        cbnz    x0, 874f
876:    ADR_L   x9, lk_src              // else the MTP block's, or none
        str     xzr, [x9]
        ADR_L   x9, spec_mtp
        ldr     x9, [x9]
        cbz     x9, 875f
        ldr     x0, [x25, #CTX_BUF_PROMPT]
        ADR_L   x9, spec_next
        ldr     x1, [x9]
        ADR_L   x9, spec_c
        ldr     x2, [x9]
        bl      mtp_draft_from
        ADR_L   x9, mtp_draft
        str     x0, [x9]
        ADR_L   x9, spec_c
        ldr     x0, [x9]
        ldr     x1, [x24, #O_MAX_TOK]
        sub     x1, x1, x28
        sub     x1, x1, #1              // one trunk token after the drafts
        bl      spec_chain_n
        ADR_L   x9, spec_c              // its entries up to c made
        ldr     x9, [x9]
        add     x9, x9, #1
        ADR_L   x10, spec_next
        str     x9, [x10]
        ADR_L   x9, spec_nd             // no drafts of the block (its first
        ldr     x9, [x9]                // below --mtp-first): --lookup's
        ADR_L   x10, lk_first           // after it, if not tried first
        ldr     x10, [x10]
        orr     x9, x9, x10
        cbnz    x9, 874f
        ADR_L   x9, spec_c
        ldr     x0, [x9]
        add     x0, x0, #2
        bl      lk_drafts
        b       874f
875:    ADR_L   x9, spec_nd
        str     xzr, [x9]
874:    SPEC_T1 2
        ADR_L   x9, spec_c              // P = c + 1, one token pending
        ldr     x26, [x9]
        add     x26, x26, #1
        b       80b
88:     // No draft: run the confirmed token through the decode path.
        SPEC_T0
        ldr     x9, [x25, #CTX_BUF_PROMPT]      // token at P
        ldr     w0, [x9, x26, lsl #2]           // transformer_forward (the state
        SURE_ON x9, 89f                         // and logits of the pass bit for
        mov     x10, #1                         // bit, at decode's speed; with
        ADR_L   x9, tf_nohead                   // --head-pq without the head), its
        str     x10, [x9]                       // streams into P's row of buf_mh
89:     mov     x1, x26
        mov     x2, #1
        bl      transformer_forward
        ADR_L   x9, tf_nohead
        str     xzr, [x9]
        ADR_L   x9, dn_pend                     // done in dn_step
        str     xzr, [x9]
        ADR_L   x9, dn_hsrc
        str     xzr, [x9]
        ldr     x0, [x25, #CTX_BUF_MH]          // (the MTP block's entries)
        ldr     x2, [x25, #CTX_DIM]
        lsl     x2, x2, #4
        madd    x0, x26, x2, x0
        ldr     x1, [x25, #CTX_BUF_H]
        bl      mtp_copy
        SPEC_T1 0
        SPEC_T0
        SURE_ON x9, 891f
        add     x0, x26, #1
        mov     x1, #1
        ADR_L   x2, mtp_dr
        bl      mtp_sure_heads
        b       892f
891:    ldr     x0, [x25, #CTX_BUF_LOGITS]
        add     x1, x26, #1
        bl      pick_token
        ADR_L   x9, hn_tok
        str     x0, [x9]
892:    SPEC_T1 1
        ADR_L   x9, spec_nodr
        ldr     x10, [x9]
        add     x10, x10, #1
        str     x10, [x9]
        ADR_L   x9, hn_tok
        ldr     x27, [x9]
        ADR_L   x9, spec_ph
        mov     x10, #2
        str     x10, [x9]
        SPEC_EMIT
        ADR_L   x9, spec_a
        str     xzr, [x9]
        ADR_L   x9, spec_c
        str     x26, [x9]
        b       872b
7:      ldr     x0, [x24, #O_MAX_TOK]   // x21: why it stops (the end frame of
        mov     x21, #1                 // --serve)
        cmp     x28, x0
        b.hs    8f
        mov     x21, #0
        ldr     x0, [x25, #CTX_EOS_1]
        cmp     x27, x0
        b.eq    8f
        ldr     x0, [x25, #CTX_EOS_2]
        cmp     x27, x0
        b.eq    8f
        ldr     x0, [x25, #CTX_BUF_GEN]
        str     w27, [x0, x28, lsl #2]
        add     x28, x28, #1
        mov     w0, w27
        ldr     x1, [x24, #O_SERVE]
        cbnz    x1, 72f
        bl      tok_write_stdout
        b       73f
72:     bl      srv_emit
        bl      srv_stopped
        mov     x21, #3
        cbnz    x0, 8f
73:     ldr     x0, [x24, #O_MAX_TOK]
        mov     x21, #1
        cmp     x28, x0
        b.hs    8f
        ldr     x0, [x25, #CTX_MAX_SEQ]
        mov     x21, #2
        cmp     x26, x0
        b.hs    8f
        mov     w0, w27
        mov     x1, x26
        mov     x2, #1
        bl      transformer_forward
        add     x26, x26, #1
        ldr     x0, [x25, #CTX_BUF_LOGITS]
        mov     x1, x26
        bl      pick_token
        mov     x27, x0
        ldr     x0, [x24, #O_MTPS]      // --mtp-stats: the last draft against
        cbz     x0, 75f                 // this token, then the MTP block at
        ADR_L   x9, mtp_on              // the position just run (its streams
        ldr     x9, [x9]                // in buf_h) and the draft of the
        cbz     x9, 75f                 // token after this one
        ADR_L   x9, mtp_draft
        ldr     x10, [x9]
        ADR_L   x11, mtp_drafts
        ldr     x12, [x11]
        add     x12, x12, #1
        str     x12, [x11]
        cmp     x10, x27
        b.ne    74f
        ADR_L   x11, mtp_hits
        ldr     x12, [x11]
        add     x12, x12, #1
        str     x12, [x11]
74:     mov     w0, w27
        sub     x1, x26, #1
        bl      mtp_draft_tok
        ADR_L   x9, mtp_draft
        str     x0, [x9]
75:
        .ifdef MOE_PROF
        bl      tok_prof_mark
        .endif
        b       7b
8:      bl      sys_clock_ns
        str     x0, [x24, #O_T3]
        .ifdef MOE_PROF
        mov     x0, #9                  // the phases of generation
        mov     x1, #6
        bl      moe_prof_print
        mov     x0, #24                 // v6, v7: the steps before the experts
        mov     x1, #8                  // (v7: and PLE)
        bl      moe_prof_print
        mov     x0, #32                 // v7: QSA past its budget; with an f16
        mov     x1, #6                  // cache the picks and the attention
        bl      moe_prof_print
        mov     x0, #40                 // v7: the mixers' steps, the gate before O
        mov     x1, #7
        bl      moe_prof_print
        bl      tp_prof_print           // the pool's jobs
        bl      tok_prof_print          // and the ms of each token
        .endif
        ldr     x0, [x24, #O_SERVE]     // --serve: the state as after the tokens
        cbz     x0, .Lno_live           // run, for a prompt that goes on from
        bl      srv_live                // them
.Lno_live:
        bl      q35_dn_flush            // what --mtp-spec's last pass owes the
        ldr     x0, [x24, #O_SERVE]     // states
        cbnz    x0, .Lmtp_report
        mov     x0, #1
        ADR_L   x1, msg_nl
        mov     x2, #1
        bl      sys_write_all
        ldr     x0, [x24, #O_PRINT]
        cbz     x0, 9f
        ADR_L   x0, msg_gtoks
        ldr     x1, [x25, #CTX_BUF_GEN]
        mov     x2, x28
        mov     x3, #2
        bl      write_tok_csv
9:      // ---------------- stats (stderr) ----------------
        ADR_L   x1, msg_prefill
        mov     x2, x23
        ldr     x3, [x24, #O_T0]
        ldr     x4, [x24, #O_T1]
        mov     x5, x23
        bl      write_stat
        ADR_L   x1, msg_tps_end
        mov     x0, #2
        bl      write_cstr
        ADR_L   x1, msg_decode
        mov     x2, x28
        ldr     x3, [x24, #O_T2]
        ldr     x4, [x24, #O_T3]
        subs    x5, x28, #1             // exact number of decode forward passes
        csel    x5, x5, x28, gt
        bl      write_stat
        mov     x0, #2
        ADR_L   x1, msg_tps_thr
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, tp_n_threads
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_little
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, tp_n_little
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_close_nl
        bl      write_cstr
.Lmtp_report:
        ldr     x0, [x24, #O_MTPS]      // --mtp-stats (not for a part of a
        ADR_L   x9, srv_part            // question)
        ldr     x9, [x9]
        cmp     x9, #0
        csel    x0, x0, xzr, eq
        cbz     x0, 76f
        ADR_L   x9, mtp_on
        ldr     x9, [x9]
        cbz     x9, 76f
        mov     x0, #2
        ADR_L   x1, msg_mtp1
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, mtp_drafts
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_mtp2
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, mtp_hits
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_mtp3
        bl      write_cstr
        ADR_L   x9, spec_nodr           // confidence gate or output budget
        ldr     x9, [x9]
        cbz     x9, 75f
        mov     x0, #2
        ADR_L   x1, msg_mtp1
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, spec_nodr
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_mtp6
        bl      write_cstr
75:     ldr     x0, [x24, #O_MTPSPEC]   // --mtp-spec: where the time went
        cbz     x0, 76f
        ADR_L   x9, sure_n              // the trunk's heads by the PQ scores
        ldr     x9, [x9]
        cbz     x9, 751f
        mov     x0, #2
        ADR_L   x1, msg_mtp1
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, sure_n
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_sure1
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, sure_two
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_sure3
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, sure_full
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_sure2
        bl      write_cstr
751:    ADR_L   x9, hq_nx               // both heads by the short codes
        ldr     x9, [x9]
        cbz     x9, 753f
        mov     x0, #2
        ADR_L   x1, msg_mtp1
        bl      write_cstr
        mov     x22, #0
752:    mov     x0, #2                  // hq_nx, hq_nr, hq_ng, hq_nw
        ADR_L   x1, hq_nx
        ldr     x1, [x1, x22, lsl #3]
        bl      write_u64
        ADR_L   x1, msg_hq
        ldrsw   x9, [x1, x22, lsl #2]
        add     x1, x1, x9
        mov     x0, #2
        bl      write_cstr
        add     x22, x22, #1
        cmp     x22, #4
        b.lo    752b
753:
        mov     x0, #2
        ADR_L   x1, msg_mtp4
        bl      write_cstr
        mov     x22, #0
77:     ADR_L   x9, spec_t
        ldr     x0, [x9, x22, lsl #3]
        mov     x1, #1000
        mul     x0, x0, x1
        mrs     x1, cntfrq_el0
        udiv    x1, x0, x1
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_mtp5
        add     x1, x1, x22, lsl #4
        bl      write_cstr
        add     x22, x22, #1
        cmp     x22, #5
        b.lo    77b
76:     ldr     x0, [x24, #O_SERVE]
        cbnz    x0, .Lsrv_done
        bl      mtp_xrms_write          // --mtp-xrms
        bl      lk_report               // --lookup: its passes and drafts
        bl      rest_report             // --rest: how many, how long
        ldr     x0, [x24, #O_GPU]       // --gpu: the thread ends, the context
        cbz     x0, .Lgpu_closed        // closes
        bl      gpux_close
.Lgpu_closed:
        bl      gd_close                // --gpu-direct: the same
        mov     x0, #0
        b       sys_exit_group

        // ---------------- --serve ----------------
        // One process for many prompts: the model, the thread pool and the
        // NPU's fp16 weights are made once (npu_init as with --npu-any: K
        // split for a full pass, the NPU's K and V for a prompt up to the KV
        // length); then each request read from stdin runs from position 0
        // through the prefill and decode above, its tokens streamed to
        // stdout, until stdin closes. In v6 and v7 only what follows the
        // furthest state there is of an earlier prompt (srv_reuse), of one
        // conversation or of several (--talks: talks.s), whose numbers the
        // end frames give. Frames of little-endian u32 (fields
        // in the order given; scripts/serve.py):
        //   request  "REQ1", text bytes, max tokens (0: MAX_GEN_TOKENS),
        //            flags, the text: chat template applied, special
        //            tokens as text (tok_encode_bpe takes them out); flags
        //            bit 16: the text is the prompt's token IDs instead
        //            (u32 each); bit 15: this request's GPU share (bits 0-7,
        //            percent, at most 100, or 255: auto), --gpu-check (bit
        //            8) and --gpu-attn-cpu (bit 9), else those given at start
        //            (so 0: the text, as at start), and with bit 11 the trunk's
        //            tokens by the whole head in spite of --head-pq; bit 10:
        //            v6 and v7, without the GPU in spite of --gpu and
        //            --gpu-direct (the tokens of an engine without it, unless
        //            the kept text it goes on from was read with --gpu or
        //            --gpu-ahead); bit 12:
        //            v6 and v7, the prompt on the CPU in spite of --npu;
        //            bit 13: v6 and v7, the text begins with a u32 k: the
        //            prompt is the first k tokens of the last prompt and its
        //            answer (an end token not among them), then the text's;
        //            bit 19 with it: after the k comes the number of the talk
        //            whose tokens they are; bit 14: v6 and v7, from position 0
        //            whatever states are
        //            there; bit 17: before the text (not in its bytes) come
        //            SMP_SZ bytes, how its tokens are drawn (constants.s:
        //            SMP_*), else as given at start; bit 18: v6 and v7, the
        //            start of a question that is still being typed (with 1 as
        //            the most tokens): it is run for the longer one that comes
        //            next, and the state before the question stays for one that
        //            was changed; bit 20: v6 and v7, the text begins with a file's
        //            name (before what bits 13 and 19 put there): a u32, its bytes
        //            with the 0 at its end, then these. The file has the state after
        //            a text: a prompt that begins with that text starts from it when
        //            no talk has one as far on (tkfile.s); bit 21 with it: nothing
        //            is run, the state after the text's tokens, which a talk has,
        //            goes into the file, which is there and empty, with no more MiB
        //            than the field of the most tokens says (0: any); bit 22: v6
        //            and v7, the text begins with a u32 n (after a file's name,
        //            before what bits 13 and 19 put there): when there are more than
        //            n + n / 8 of its tokens to run, and more than n + 1, the prompt
        //            ends after n of them, RUN_TOKENS at most, as if it was stopped
        //            there (stop 4): sent again (without bit 14) it goes on, and in
        //            between the board can cool down. Of a text that goes on from a
        //            talk's first k tokens the part may end before those: then it is
        //            sent whole, or from the tokens that the talk has now (error 4).
        //            An engine with --batch 1 reads all of it at once
        //   ready    0xfffffffc (0xfffffffd: frames without what the talks
        //            hold), vocabulary, KV length, NPU, the prompt's
        //            attention on the NPU, threads (bits 0-7), SRV_FLAGS, the
        //            flags' bits it knows (bits 8-15), and the talks it can
        //            keep (from bit 16 on; v1 to v5: 0), the bytes of a
        //            token's rows and of a snapshot: once, after start
        //   token    ID, byte count, the bytes (maybe part of a character)
        //   end      0xffffffff, stop (0 end token, 1 max tokens, 2 KV
        //            cache full, 3 stopped, 4 stopped while the prompt was
        //            read, no token came, 5 the file is written; from bit 8 on
        //            the ms of its rests, --rest), prompt tokens (4: those run),
        //            generated tokens, prefill and decode ns (u64 each), NPU in
        //            the prompt (bit 0), what became of the file of flags bit 20
        //            (bits 1 and 2: 0 none was named, 1 the prompt began with it, 2
        //            memory had as much, 3 it is not fit: stderr says why) and the
        //            talk's number (from bit 8 on; v1 to v5: 0),
        //            the tokens at its start that were not run, as a state
        //            after them was there; the talks that are kept now, their
        //            tokens, their snapshots, and how many had to go for this
        //            prompt
        //   error    0xfffffffe, code (1 no tokens, 2 more than the KV cache
        //            holds, 3 text over SRV_TEXT_MAX bytes, 4 no k tokens to go
        //            on from or no such talk or state, or a file's name that is
        //            none, 5 a flag it does not know, 6 the file cannot be written,
        //            7 it would have more than so many MiB), prompt tokens, 0
        // A byte written to stdin during decode stops it after that token, one
        // during a long prompt of v6 and v7 after the part that runs (pr_part;
        // any byte but 'R': one that comes after the end is skipped).
.Lsrv_init:
        mov     x0, #1
        str     x0, [x24, #O_NPUANY]
        mov     x23, #0
        b       .Lnpu_setup
.Lsrv_ready:
        ldr     x0, [x24, #O_MTPS]      // does a state have the MTP block's entries
        ldr     x1, [x24, #O_MTPSPEC]   // (tkfile.s: tf_ident)?
        orr     x0, x0, x1
        ADR_L   x9, tf_drafts
        str     x0, [x9]
        ldr     x0, [x25, #CTX_IS_HYB]  // v6, v7: the embedding's rows into the
        cbz     x0, 1f                  // page cache, behind the requests
        bl      emb_warm
1:      ADR_L   x9, gx_share            // the GPU's settings given at start
        ldr     x0, [x9]
        ADR_L   x9, gx_check
        ldr     x1, [x9]
        ADR_L   x9, srv_gpu0
        stp     x0, x1, [x9]
        ADR_L   x10, gx_noat
        ldr     x0, [x10]
        str     x0, [x9, #16]
        ldr     x0, [x25, #CTX_IS_HYB]  // v6, v7: the snapshots of the state and
        cbz     x0, 1f                  // the tokens whose rows the KV cache
        ldr     x0, [x24, #O_TALKS]     // has, for each talk
        cmp     x0, #0
        cinc    x0, x0, eq
        bl      talk_init
1:      ADR_L   x9, srv_save            // the state each prompt starts from
        ldr     x0, [x24, #O_BATCH]
        ldr     x1, [x24, #O_MERGE]
        stp     x0, x1, [x9]
        ldr     x0, [x24, #O_CAP]
        ADR_L   x10, g_npu_on
        ldr     x1, [x10]
        stp     x0, x1, [x9, #16]
        mov     x0, #0
        cbz     x1, 1f
        bl      npu_prompt_save         // x0: the attention on the NPU
1:      ADR_L   x9, srv_rec
        movn    w10, #3
        ldr     x11, [x25, #CTX_VOCAB_SIZE]
        stp     w10, w11, [x9]
        ldr     x11, [x25, #CTX_MAX_SEQ]
        ADR_L   x12, g_npu_on
        ldr     x12, [x12]
        stp     w11, w12, [x9, #8]
        ADR_L   x12, tp_n_threads
        ldr     x12, [x12]
        mov     w13, #(SRV_FLAGS << 8)
        orr     w12, w12, w13
        ADR_L   x13, tk_n
        ldr     x13, [x13]
        orr     w12, w12, w13, lsl #16
        stp     w0, w12, [x9, #16]
        ADR_L   x12, tk_cost
        ldr     x11, [x12]
        ldr     x12, [x12, #16]
        stp     w11, w12, [x9, #24]
        mov     x0, #1
        mov     x1, x9
        mov     x2, #32
        bl      sys_write_all
.Lsrv_loop:
        mov     x0, #0                  // up to the 'R' of a header (a stop
        ADR_L   x1, srv_hdr             // byte that came after the end is
        mov     x2, #1                  // dropped here)
        bl      sys_read_all
        cmp     x0, #1
        b.ne    .Lsrv_exit              // stdin closed
        ADR_L   x9, srv_hdr
        ldrb    w10, [x9]
        cmp     w10, #'R'
        b.ne    .Lsrv_loop
        mov     x0, #0
        add     x1, x9, #1
        mov     x2, #15
        bl      sys_read_all
        cmp     x0, #15
        b.ne    .Lsrv_exit
        bl      rest_start
        ADR_L   x9, srv_hdr
        ldr     w10, [x9]
        movz    w11, #(SRV_MAGIC & 0xffff)
        movk    w11, #(SRV_MAGIC >> 16), lsl #16
        cmp     w10, w11
        b.ne    .Lsrv_exit              // out of step with the client
        ldr     w19, [x9, #4]           // text bytes
        ldr     w10, [x9, #12]          // flags
        mov     x23, #0
        lsr     w11, w10, #SRV_FLAGS    // one of a later client: what it asks
        cbz     w11, 1f                 // for is not known (the settings of
        ubfx    x11, x10, #17, #1       // bit 17 come before the text)
        mov     x12, #SMP_SZ
        madd    x19, x11, x12, x19
        mov     x21, #5
        b       .Lsrv_drain
1:
        ADR_L   x11, srv_gpu0
        ldp     x12, x13, [x11]
        ldr     x15, [x11, #16]
        tbz     w10, #15, 1f            // this request's GPU share and check,
        and     w12, w10, #0xff         // the attention's scores on the CPU
        mov     w14, #100               // (255: auto)
        cmp     w12, #GX_SHARE_AUTO
        ccmp    w12, w14, #0, ne
        csel    w12, w12, w14, ls
        ubfx    w13, w10, #8, #1
        ubfx    w15, w10, #9, #1
1:      ubfx    w11, w10, #10, #1       // the prompt without the GPU
        ADR_L   x14, gx_none
        str     x11, [x14]
        ubfx    w11, w10, #11, #1       // --head-pq unless bit 11 with it
        and     w11, w11, w10, lsr #15
        ADR_L   x14, sure_off
        str     x11, [x14]
        ADR_L   x11, gx_share
        str     x12, [x11]
        ADR_L   x11, gx_check
        str     x13, [x11]
        ADR_L   x11, gx_noat
        str     x15, [x11]
        ubfx    w10, w10, #16, #1       // the text as token IDs
        ADR_L   x11, srv_ids
        str     x10, [x11]
        ldr     w0, [x9, #12]           // how its tokens are drawn
        tbz     w0, #17, 11f
        mov     x0, #0
        ADR_L   x1, srv_smp
        mov     x2, #SMP_SZ
        bl      sys_read_all
        cmp     x0, #SMP_SZ
        b.ne    .Lsrv_exit
        ADR_L   x0, srv_smp
        b       12f
11:     add     x0, x24, #O_SMP
12:     bl      smp_set
        ADR_L   x9, srv_hdr
        ldr     w0, [x9, #8]            // max tokens
        mov     x1, #MAX_GEN_TOKENS
        cmp     x0, #0
        csel    x0, x1, x0, eq
        cmp     x0, x1
        csel    x0, x0, x1, ls
        str     x0, [x24, #O_MAX_TOK]
        mov     x21, #3
        mov     x0, #SRV_TEXT_MAX
        cmp     x19, x0
        b.hi    .Lsrv_drain
        mov     x0, #0
        ADR_L   x1, srv_text
        mov     x2, x19
        bl      sys_read_all
        cmp     x0, x19
        b.ne    .Lsrv_exit
        bl      srv_front               // x20: the tokens before the text's,
        mov     x20, x0                 // x22: its first byte
        mov     x1, #4
        tbnz    x20, #63, .Lsrv_err
        ADR_L   x9, srv_ids
        ldr     x9, [x9]
        cbnz    x9, .Lsrv_ids
        mov     x0, x22
        mov     x1, x19
        ldr     x2, [x25, #CTX_BUF_PROMPT]
        add     x2, x2, x20, lsl #2
        mov     x3, #MAX_PROMPT_TOKENS
        sub     x3, x3, x20
        bl      tok_encode_bpe
        mov     x1, #1
        cbz     x0, .Lsrv_err           // no tokens
        add     x23, x0, x20
        mov     x1, #2
        ADR_L   x9, tok_full            // cut short, or no position left to
        ldr     x9, [x9]                // generate in
        cbnz    x9, .Lsrv_err
.Lsrv_have:
        ldr     x0, [x25, #CTX_MAX_SEQ]
        cmp     x23, x0
        b.hs    .Lsrv_err
        ADR_L   x9, tp_little_off       // the prompt on every thread of the pool
        str     xzr, [x9]
        bl      sys_clock_ns
        str     x0, [x24, #O_T0]
        ADR_L   x9, srv_hdr             // flags bit 21: no prompt to run
        ldr     w10, [x9, #12]
        tbnz    w10, #SRV_SAVE, .Lsrv_save
        bl      pr_nologits             // (may all of them need no run? Only
        ldr     x9, [x24, #O_MTPSPEC]   // the loop of --mtp-spec keeps the last
        cmp     x9, #0                  // token's streams for its next one)
        csel    x0, x0, xzr, ne
        ADR_L   x9, srv_same
        str     x0, [x9]
        ADR_L   x9, srv_hdr             // its talk; O_START: the tokens that
        ldr     w0, [x9, #12]           // need no run, q35_cut: a snapshot
        ldr     x1, [x24, #O_MAX_TOK]   // inside the prompt
        bl      talk_pick
        bl      srv_reuse
        ldr     x0, [x24, #O_START]
        ADR_L   x9, srv_kept
        str     x0, [x9]
        ADR_L   x9, srv_cut
        str     xzr, [x9]
        ADR_L   x9, srv_save            // the state after start: the passes, the
        ldp     x0, x1, [x9]            // NPU and its attention (a prompt with
        str     x0, [x24, #O_BATCH]     // outputs beyond fp16 ran on the CPU,
        str     x1, [x24, #O_MERGE]     // one that outgrew the NPU's slots kept
        ldp     x0, x1, [x9, #16]       // its attention on the threads)
        str     x0, [x24, #O_CAP]
        ldr     x9, [x25, #CTX_IS_HYB]  // v6, v7: less than --npu-min tokens to
        cbz     x9, 1f                  // run, or flags bit 12: on the CPU
        ldr     x9, [x24, #O_START]
        sub     x9, x23, x9
        ldr     x10, [x24, #O_NPUMIN]
        cmp     x9, x10
        csel    x1, xzr, x1, lo
        ADR_L   x9, srv_hdr
        ldr     w9, [x9, #12]
        tst     w9, #(1 << 12)
        csel    x1, xzr, x1, ne
1:      ADR_L   x9, g_npu_on
        str     x1, [x9]
        cbz     x1, .Lprompt
        bl      npu_prompt_reset
        b       .Lprompt
.Lsrv_save:
        ldr     w0, [x9, #8]            // MiB at most
        ADR_L   x9, tk_gone             // (no talk goes for it)
        str     xzr, [x9]
        bl      tf_save
        mov     x1, x0
        cbnz    x0, .Lsrv_err
        bl      sys_clock_ns
        str     x0, [x24, #O_T1]
        stp     x0, x0, [x24, #O_T2]    // (and O_T3)
        mov     x28, #0
        mov     x21, #5
        ADR_L   x9, srv_kept
        str     x23, [x9]
        ADR_L   x9, srv_cut
        str     xzr, [x9]
        ADR_L   x9, g_npu_on
        str     xzr, [x9]
        b       .Lsrv_done
.Lsrv_ids:                              // token IDs (u32 each): code 1 when none,
        lsr     x23, x19, #2            // a part of one or one outside the
        mov     x1, #1                  // vocabulary
        tst     x19, #3
        b.ne    .Lsrv_err
        cbz     x23, .Lsrv_err
        add     x9, x23, x20            // (with those before more than the
        cmp     x9, #MAX_PROMPT_TOKENS  // buffer holds)
        b.hi    .Lsrv_long
        mov     x10, x22
        ldr     x11, [x25, #CTX_BUF_PROMPT]
        add     x11, x11, x20, lsl #2
        ldr     x12, [x25, #CTX_VOCAB_SIZE]
        mov     x13, #0
1:      ldr     w14, [x10, x13, lsl #2]
        cmp     x14, x12
        b.hs    .Lsrv_err
        str     w14, [x11, x13, lsl #2]
        add     x13, x13, #1
        cmp     x13, x23
        b.lo    1b
        add     x23, x23, x20
        mov     x1, #2                  // (code 2 past the KV cache)
        b       .Lsrv_have
.Lsrv_long:
        add     x23, x23, x20
        mov     x1, #2
        b       .Lsrv_err
.Lsrv_drain:                            // a text over SRV_TEXT_MAX, or of a
        mov     x2, #SRV_TEXT_MAX       // request not known: read and dropped
        cmp     x19, x2
        csel    x20, x19, x2, lo
        sub     x19, x19, x20
        mov     x0, #0
        ADR_L   x1, srv_text
        mov     x2, x20
        bl      sys_read_all
        cmp     x0, x20
        b.ne    .Lsrv_exit
        cbnz    x19, .Lsrv_drain
        mov     x1, x21
.Lsrv_err:
        ADR_L   x9, srv_rec
        movn    w10, #1
        stp     w10, w1, [x9]
        stp     w23, wzr, [x9, #8]
        mov     x0, #1
        mov     x1, x9
        mov     x2, #16
        bl      sys_write_all
        b       .Lsrv_loop
.Lsrv_done:
        bl      rest_ms                 // the rests of this request
        mov     x12, #0xffffff
        cmp     x0, x12
        csel    x12, x0, x12, lo
        ADR_L   x9, srv_cut
        ldr     x9, [x9]
        mov     x10, #4
        cmp     x9, #0
        csel    x21, x21, x10, eq
        ADR_L   x9, srv_rec
        movn    w10, #0
        orr     w12, w21, w12, lsl #8
        stp     w10, w12, [x9]
        csel    w10, w28, wzr, eq
        stp     w23, w10, [x9, #8]
        ldp     x0, x1, [x24, #O_T0]    // O_T0, O_T1
        sub     x0, x1, x0
        ldp     x1, x2, [x24, #O_T2]    // O_T2, O_T3
        sub     x1, x2, x1
        stp     x0, x1, [x9, #16]
        ADR_L   x10, g_npu_on
        ldr     x10, [x10]
        ADR_L   x11, tf_did             // what became of the file and the talk's
        ldr     x11, [x11]              // number beside it
        orr     w10, w10, w11, lsl #1
        ADR_L   x11, tk_here
        ldr     x11, [x11, #TK_NO]
        orr     w10, w10, w11, lsl #8
        ADR_L   x11, srv_kept
        ldr     x11, [x11]
        stp     w10, w11, [x9, #32]
        bl      talk_held
        ADR_L   x9, srv_rec
        stp     w0, w1, [x9, #40]
        stp     w2, w3, [x9, #48]
        mov     x0, #1
        mov     x1, x9
        mov     x2, #56
        bl      sys_write_all
        cmp     x21, #5                 // (nothing was run)
        b.eq    .Lsrv_loop
        bl      srv_trim
        b       .Lsrv_loop
.Lsrv_exit:
        bl      rest_report
        ldr     x0, [x24, #O_GPU]
        cbz     x0, .Lsrv_gpu_closed
        bl      gpux_close
.Lsrv_gpu_closed:
        bl      gd_close
        mov     x0, #0
        b       sys_exit_group

// void srv_reuse(void): --serve, v6 and v7, in the talk that talk_pick has put in
// place: O_START = the tokens at the start of this prompt (n = x23 of them in
// CTX_BUF_PROMPT) that need no run, mtp_from
// the first entry the MTP block makes. The rows of the KV cache, QSA's block
// keys and the MTP block's entries stay valid for the tokens this prompt has in
// common with those run last (srv_toks); so of the states after no more tokens
// than those (and less than n) the one after the most is taken. With srv_same it
// may be the one after all n, when the same prompt comes again: a client that did
// not wait for the answer, or wants another one. Nothing is run then, as the next
// token's scores come from the last one's streams, which are kept beside each
// state (rows_back, tk_rows), and the snapshots stay as they are.
//   the state in place, after the last answer (srv_live): it goes into
//     SLOT_PREV as well, for a prompt that takes another turn from there;
//   SLOT_LAST, after the last prompt: it becomes SLOT_PREV;
//   SLOT_PREV, before the last prompt;
//   SLOT_SYS, before the first turn of a user.
// Snapshots after more tokens are gone. A prompt may leave one on its way
// (q35_cut, its slot in srv_wslot; srv_snapshot counts it when the prompt is
// done): before its first turn of a user into SLOT_SYS (the next chat's start;
// also when the text before it came in parts, by prompts of its own), or, when
// it starts from none of them or from SLOT_SYS or SLOT_PREV and leaves the
// tokens in common SRV_SNAP_MIN or more after the start, at the last multiple of
// 16 of them into SLOT_PREV (prompts of one beginning; one that is read in parts
// in the part that gets there: srv_later). Flags bit 14: from position 0, and no
// snapshots. While a question is being typed (flags bit 18: this prompt is a part
// of it, srv_part: the last one was) SLOT_PREV stays what it was before the first
// part, unless it has none. x23-x25 as in main.
srv_reuse:
        stp     x29, x30, [sp, #-64]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x20, #0                 // the start
        ADR_L   x9, srv_hdr
        ldr     w10, [x9, #12]
        ubfx    x10, x10, #SRV_PART, #1
        ADR_L   x9, srv_part
        ldr     x22, [x9]               // x22: bit 0 the last one was a part,
        str     x10, [x9]               // bit 1 this one is
        orr     x22, x22, x10, lsl #1
        ADR_L   x9, mtp_from
        str     xzr, [x9]
        ADR_L   x9, q35_cut
        stp     xzr, xzr, [x9]
        ADR_L   x9, srv_later
        ldr     x10, [x9]
        str     xzr, [x9]
        str     x10, [sp, #48]
        ADR_L   x9, srv_live_n          // (the state in place is this prompt's
        ldr     x15, [x9]               // from now on)
        str     xzr, [x9]
        ADR_L   x9, srv_toks
        ldr     x11, [x9]
        cbz     x11, 9f                 // v1 .. v5, or no memory
        mov     x19, #0                 // the tokens in common
        ADR_L   x9, srv_hdr             // flags bit 14: from position 0
        ldr     w9, [x9, #12]
        tbz     w9, #14, 10f
        bl      srv_forget
        b       9f
10:     ADR_L   x9, srv_slot
        ldr     x10, [x9, #(SLOT_LAST * 16 + 8)]
        cmp     x15, x10
        csel    x14, x15, x10, hi       // the tokens whose rows are there (in a
        ldr     x10, [x9, #(SLOT_PREV * 16 + 8)] // new talk: up to the state that
        cmp     x14, x10                // it begins with)
        csel    x14, x14, x10, hi
        ldr     x10, [x9, #(SLOT_SYS * 16 + 8)]
        cmp     x14, x10
        csel    x14, x14, x10, hi
        cmp     x14, x23
        csel    x14, x14, x23, lo
        ldr     x12, [x25, #CTX_BUF_PROMPT]
1:      cmp     x19, x14
        b.hs    2f
        ldr     w16, [x11, x19, lsl #2]
        ldr     w17, [x12, x19, lsl #2]
        cmp     w16, w17
        b.ne    2f
        add     x19, x19, #1
        b       1b
2:      cbz     x15, 3f
        cmp     x19, x15
        ccmp    x23, x15, #0, hs
        b.ls    3f
        mov     x20, x15                // the state in place
        ADR_L   x9, srv_mfrom
        ldr     x10, [x9]
        ADR_L   x9, mtp_from
        str     x10, [x9]
        tbnz    x22, #0, 21f
        mov     x0, #SLOT_PREV
        mov     x1, x20
        bl      srv_save_slot
21:     bl      srv_forget
        orr     x22, x22, #4            // bit 2: it goes on from the last
        b       6f                      // prompt
3:      ADR_L   x9, srv_same            // or the snapshot after the most tokens
        ldr     x14, [x9]
        add     x14, x14, x23
        ADR_L   x9, srv_slot
        mov     x21, #SRV_SLOTS
        mov     x13, #0
4:      add     x10, x9, x13, lsl #4
        ldr     x10, [x10, #8]
        cmp     x10, x19                // of no more than the ones in common,
        ccmp    x14, x10, #0, ls        // less than n (or n: srv_same)
        b.ls    5f
        cmp     x10, x20
        csel    x20, x10, x20, hi
        csel    x21, x13, x21, hi
5:      add     x13, x13, #1
        cmp     x13, #SRV_SLOTS
        b.lo    4b
        bl      srv_forget
        cbz     x20, 6f
        ADR_L   x9, srv_mfrom           // (the entry of its last position has
        ldr     x9, [x9]                // the next token; an answer that ended
        sub     x10, x20, #1            // with its first token left the
        cmp     x9, x10                 // prompt's out)
        csel    x10, x9, x10, lo
        ldr     x9, [x24, #O_MTPSPEC]   // (its indexer's raw keys of the block
        cmp     x9, #0                  // are those of later positions by now:
        and     x9, x10, #~(QSA_B - 1)  // the snapshot has the trunk's only;
        csel    x10, x9, x10, ne        // without --mtp-spec an answer leaves
        ADR_L   x9, mtp_from            // no rows of the streams for more)
        str     x10, [x9]
        ADR_L   x9, srv_slot
        add     x9, x9, x21, lsl #4
        ldr     x1, [x9]
        mov     x0, #1
        bl      q35_snap
        cmp     x20, x23                // the last prompt once more: SLOT_PREV
        b.ne    55f                     // stays, no snapshot inside
        orr     x22, x22, #4
        b       9f
55:     cmp     x21, #SLOT_LAST
        b.ne    6f
        orr     x22, x22, #4
        ADR_L   x9, srv_slot            // SLOT_LAST's buffer is SLOT_PREV's now
        ldp     x12, x13, [x9, #(SLOT_PREV * 16)]
        cbz     x13, 61f                // (while a question is being typed when
        tbnz    x22, #0, 6f             // that has none: a talk gives up one of two)
61:     ldp     x10, x11, [x9, #(SLOT_LAST * 16)]
        stp     x10, x11, [x9, #(SLOT_PREV * 16)]
        stp     x12, xzr, [x9, #(SLOT_LAST * 16)]
6:      ADR_L   x9, g_chat              // a snapshot before the first turn of a
        ldr     w10, [x9]               // user (<|im_start|>user)?
        ldr     w11, [x9, #16]
        ldr     x12, [x25, #CTX_BUF_PROMPT]
        sub     x14, x23, #1
        mov     x13, #SRV_SNAP_MIN
        mov     x15, #0
7:      cmp     x15, x14
        b.hs    8f
        add     x16, x12, x15, lsl #2
        ldp     w16, w17, [x16]
        cmp     w16, w10
        ccmp    w17, w11, #0, eq
        b.eq    71f
        add     x15, x15, #1
        b       7b
71:     mov     x16, #SLOT_SYS
        cmp     x15, x13                // SRV_SNAP_MIN tokens or more, after the
        ccmp    x15, x20, #0, hs        // start
        b.hi    81f
        b.ne    8f                      // (at the start: the state in place is
        ADR_L   x9, srv_slot            // the one)
        ldr     x10, [x9, #(SLOT_SYS * 16 + 8)]
        cmp     x10, x15
        b.eq    8f
        mov     x0, #SLOT_SYS
        mov     x1, x20
        bl      srv_save_slot
8:      cbz     x22, 82f
        ldr     x15, [sp, #48]          // the rest of a prompt whose snapshot
        mov     x16, #SLOT_PREV         // comes further on?
        cmp     x22, #5
        ccmp    x15, x20, #0, eq
        b.lo    9f
        b.eq    83f
        cmp     x15, x23
        b.lo    81f
        b       9f
83:     mov     x0, x16                 // (at its start: the state in place)
        mov     x1, x20
        bl      srv_save_slot
        b       9f
82:     ADR_L   x9, tk_common           // (a new talk: with any other one)
        ldr     x9, [x9]
        cmp     x19, x9
        csel    x19, x19, x9, hi
        mov     x13, #SRV_SNAP_MIN      // or at the end of the common ones, if
        mov     x16, #SLOT_PREV         // it does not end there?
        and     x15, x19, #~15
        add     x13, x13, x20
        cmp     x15, x13
        ccmp    x23, x19, #0, hs
        b.ls    9f
81:     ADR_L   x9, srv_wslot
        str     x16, [x9]
        ADR_L   x9, srv_slot
        add     x9, x9, x16, lsl #4
        str     xzr, [x9, #8]           // (none there while it is written)
        ldr     x10, [x9]
        ADR_L   x9, q35_cut
        stp     x15, x10, [x9]
9:      str     x20, [x24, #O_START]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// srv_forget: the snapshots after more than x19 tokens are gone. Leaf; x9, x10,
// x13.
srv_forget:
        ADR_L   x9, srv_slot
        mov     x13, #SRV_SLOTS
1:      ldr     x10, [x9, #8]
        cmp     x10, x19
        csel    x10, x10, xzr, ls
        str     x10, [x9, #8]
        add     x9, x9, #16
        subs    x13, x13, #1
        b.ne    1b
        ret

// void srv_save_slot(uint64 slot x0, uint64 tokens x1): the state in place, after
// that many tokens, into srv_slot[slot]
srv_save_slot:
        ADR_L   x9, srv_slot
        add     x9, x9, x0, lsl #4
        str     x1, [x9, #8]
        ldr     x1, [x9]
        mov     x0, #0
        b       q35_snap

// uint64 srv_front(void) -> x0: with flags bit SRV_FILE the file's name from the
// front of the text into tf_path (else 0), with SRV_ONE the most tokens of a part
// after it into srv_most (else 0). Then with bit 13 the first k tokens of the
// last prompt and its answer (with bit SRV_TALK of the talk whose number comes next)
// into CTX_BUF_PROMPT and k, the text's first u32; without it 0. -1: there are fewer,
// no such talk, or no such name. x22 = the text and x19 its bytes, without all that.
srv_front:
        stp     x29, x30, [sp, #-32]!
        stp     x20, x21, [sp, #16]
        ADR_L   x22, srv_text
        ADR_L   x9, srv_hdr
        ldr     w20, [x9, #12]
        ADR_L   x9, tf_did
        str     xzr, [x9]
        ADR_L   x10, srv_most
        str     xzr, [x10]
        ADR_L   x9, tf_path
        str     xzr, [x9]
        tbz     w20, #SRV_FILE, 3f
        cmp     x19, #4
        b.lo    8f
        ldr     w10, [x22], #4          // its bytes, the last one a 0
        sub     x19, x19, #4
        sub     x11, x10, #1
        cmp     x11, x19
        b.hs    8f
        ldrb    w12, [x22, x11]
        cbnz    w12, 8f
        str     x22, [x9]
        add     x22, x22, x10
        sub     x19, x19, x10
3:      tbz     w20, #SRV_ONE, 4f
        cmp     x19, #4
        b.lo    8f
        ldr     w10, [x22], #4
        sub     x19, x19, #4
        mov     w11, #RUN_TOKENS
        cmp     w10, w11
        csel    w10, w10, w11, lo
        ADR_L   x9, srv_most
        str     x10, [x9]
4:      mov     x0, #0
        tbz     w20, #13, 9f
        ADR_L   x0, tk_here
        cmp     x19, #4
        b.lo    8f
        ldr     w21, [x22], #4
        sub     x19, x19, #4
        tbz     w20, #SRV_TALK, 1f
        cmp     x19, #4
        b.lo    8f
        ldr     w0, [x22], #4
        sub     x19, x19, #4
        bl      talk_find
        cbz     x0, 8f
1:      ldr     x10, [x0, #TK_TOKS]     // (0: no memory for them)
        ldr     x12, [x0, #TK_ALL]
        cbz     x10, 8f
        cbz     x21, 8f
        cmp     x21, x12
        b.hi    8f
        ldr     x11, [x25, #CTX_BUF_PROMPT]
        mov     x0, #0
2:      ldr     w13, [x10, x0, lsl #2]
        str     w13, [x11, x0, lsl #2]
        add     x0, x0, #1
        cmp     x0, x21
        b.lo    2b
        b       9f
8:      mov     x0, #-1
9:      ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// void srv_live(void): --serve, v6 and v7, at the end of an answer: the state
// in place as after srv_live_n tokens, the last prompt's and all of the
// answer's that were run (a stop can come among the tokens of a pass with
// drafts: the later drafts are undone), and the answer's tokens after the
// prompt's in srv_toks. A prompt that goes on from them starts there
// (srv_reuse). What the pass owes DeltaNet's states is left to q35_dn_flush.
// x23-x28 as in main.
srv_live:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x9, srv_live_n
        str     xzr, [x9]
        ADR_L   x9, spec_ph
        ldr     x10, [x9]
        str     xzr, [x9]
        ADR_L   x9, srv_toks
        ldr     x9, [x9]
        cbz     x9, 9f                  // v1 .. v5
        mov     x19, x26                // between passes, or without them
        cbz     x10, 2f
        add     x19, x26, #1            // after the pass's confirmed token
        cmp     x10, #1
        b.ne    2f
        ADR_L   x9, spec_i              // and its drafts that went out
        ldr     x0, [x9]
        add     x19, x19, x0
        ADR_L   x9, mtp_csteps          // (whose entries the chain made)
        ldr     x9, [x9]
        cmp     x9, x0
        csel    x9, x9, x0, ls
        ADR_L   x10, spec_next
        ldr     x11, [x10]
        add     x11, x11, x9
        str     x11, [x10]
        bl      spec_settle
2:      sub     x12, x19, #1            // the MTP block's entries: the last one
        ADR_L   x9, spec_mtp            // again, with its next token, or from
        ldr     x9, [x9]                // the first one not made
        cbz     x9, 3f
        ADR_L   x9, spec_next
        ldr     x9, [x9]
        cmp     x9, x12
        csel    x12, x9, x12, lo
        b       4f
3:      ADR_L   x9, mtp_on              // --mtp-stats: that position's streams
        ldr     x9, [x9]                // are only in buf_h
        cbz     x9, 4f
        ldr     x0, [x25, #CTX_BUF_MH]
        ldr     x2, [x25, #CTX_DIM]
        lsl     x2, x2, #4
        madd    x0, x12, x2, x0
        ldr     x1, [x25, #CTX_BUF_H]
        bl      mtp_copy
        sub     x12, x19, #1
4:      ADR_L   x9, srv_mfrom
        str     x12, [x9]
        ADR_L   x9, srv_cut             // the prompt's tokens and all that went
        ldr     x9, [x9]                // out (but the one of a stop between
        cmp     x9, #0                  // the prompt's parts, which nobody has)
        csel    x14, x28, xzr, eq
        add     x10, x23, x14
        cmp     x10, #MAX_PROMPT_TOKENS
        b.hi    9f
        cmp     x19, x10
        b.hi    9f
        ADR_L   x9, srv_all_n
        str     x10, [x9]
        ADR_L   x9, srv_live_n
        str     x19, [x9]
        ADR_L   x9, srv_toks
        ldr     x10, [x9]
        add     x10, x10, x23, lsl #2
        ldr     x11, [x25, #CTX_BUF_GEN]
        mov     x12, #0
5:      cmp     x12, x14
        b.hs    9f
        ldr     w13, [x11, x12, lsl #2]
        str     w13, [x10, x12, lsl #2]
        add     x12, x12, #1
        b       5b
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 pr_part(void) -> x0: v6 and v7, before a prompt's run: when more than
// RUN_MAX of its tokens are left (from O_START), the next RUN_TOKENS are run, with
// the MTP block's entries of them, their rows go back (rows_back), the rest starts
// after them, and x0 = 1; else 0. So a prompt of any length needs the rows of some
// RUN_TOKENS tokens beside the KV cache. With flags bit SRV_ONE srv_most tokens in
// the place of RUN_TOKENS, when more than 9/8 of them (and one more than them) are
// left. x23-x25 as in main.
pr_part:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x0, #0
        ADR_L   x9, g_hlog_fd           // (--head-log: one run, which logs the
        ldr     x9, [x9]                // head's input of every token)
        cbnz    x9, 9f
        ADR_L   x9, srv_most
        ldr     x11, [x9]
        add     x10, x11, x11, lsr #3
        add     x12, x11, #1            // (the part ends with one token more)
        cmp     x10, x12
        csel    x10, x10, x12, hs
        cmp     x11, #0
        mov     x12, #RUN_MAX
        csel    x10, x10, x12, ne
        mov     x12, #RUN_TOKENS
        csel    x11, x11, x12, ne
        ldr     x4, [x24, #O_START]
        sub     x9, x23, x4
        cmp     x9, x10
        b.ls    9f
        add     x19, x4, x11            // the part's end
        ldr     x0, [x25, #CTX_BUF_PROMPT]
        mov     x1, x19
        mov     x2, #0                  // no logits
        ldr     x3, [x24, #O_BATCH]
        bl      q35_prefill
        str     x19, [x24, #O_START]
        ADR_L   x9, q35_cut             // a snapshot at that very place (one
        ldp     x9, x1, [x9]            // before it q35_prefill took)
        cmp     x9, x19
        ccmp    x1, #0, #4, eq
        b.eq    1f
        mov     x0, #0
        bl      q35_snap
1:      ADR_L   x20, g_npu_on
        ldr     x21, [x20]
        ldr     x0, [x24, #O_MTPS]
        ldr     x9, [x24, #O_MTPSPEC]
        orr     x0, x0, x9
        ADR_L   x9, mtp_on
        ldr     x9, [x9]
        cmp     x0, #0
        ccmp    x9, #0, #4, ne
        b.eq    2f
        str     xzr, [x20]              // (on the CPU)
        ldr     x0, [x25, #CTX_BUF_PROMPT]
        ADR_L   x9, mtp_from
        ldr     x1, [x9]
        str     x19, [x9]
        mov     x2, x19
        bl      mtp_prefill
        str     x21, [x20]
2:      bl      rows_back
        cbz     x21, 3f
        bl      npu_prompt_reset
3:      mov     x0, #1
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void srv_trim(void): --serve, v6 and v7, once a request is answered: rows_back,
// after the MTP block's entries up to the state in place that are missing (a
// request for one token makes none). x23-x28 as in main.
srv_trim:
        stp     x29, x30, [sp, #-16]!
        ldr     x9, [x25, #CTX_IS_HYB]
        cbz     x9, 9f
        add     x9, x23, x28            // the prompt's and the answer's rows
        cmp     x9, #ROWS_KEPT
        b.ls    9f
        ADR_L   x9, srv_live_n
        ldr     x0, [x9]                // (no state in place kept: the prompt's)
        cmp     x0, #0
        csel    x0, x0, x23, ne
        bl      srv_entries
        bl      rows_back
9:      ldp     x29, x30, [sp], #16
        ret

// void srv_entries(uint64 n x0): --serve, v7 when the MTP block drafts: its
// entries of the first n tokens of srv_toks (a state's) that are missing, but the
// last one's, which waits for the next token
srv_entries:
        cbz     x0, 1f
        sub     x2, x0, #1
        ADR_L   x9, srv_toks
        ldr     x0, [x9]
        ADR_L   x9, spec_mtp
        ldr     x9, [x9]
        cmp     x0, #0
        ccmp    x9, #0, #4, ne
        b.eq    1f
        ADR_L   x9, srv_mfrom
        ldr     x1, [x9]
        cmp     x1, x2
        b.hs    1f
        str     x2, [x9]
        ADR_L   x9, g_npu_on
        str     xzr, [x9]
        ADR_L   x9, tp_little_off       // (on every thread of the pool)
        str     xzr, [x9]
        b       mtp_prefill
1:      ret

// void rows_back(void): v6 and v7: the rows of the prompt's per-token buffers
// from ROWS_KEPT on go back to the system. They are indexed by position (but
// buf_mq8's: q35_q8rows) and take over 110 KiB a token (the residual, the
// experts' inputs and outputs, the streams), so those of a long text, read in
// parts or in turns that each go on
// from the last one, would all stay beside the KV cache. The next run writes
// rows of its own. Of the ones before its start only the MTP block reads any,
// for the entries that it makes again there (mtp_from): of the streams the rows
// of the last block (QSA_B tokens) before each state a prompt can start from
// stay: the one in place, the snapshots, and the one that a stop between two
// parts leaves (a token after O_START). x24, x25 as in main.
rows_back:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        ldr     x9, [x25, #CTX_IS_MOE]
        cbz     x9, 9f
        ldr     x0, [x24, #O_GPU]
        cbz     x0, 2f
        bl      gpux_unpin
2:      ldr     x19, [x25, #CTX_DIM]
        lsl     x19, x19, #2
        .irp    f, MBX, MBXB
        ldr     x0, [x25, #CTX_BUF_\f]
        mov     x1, x19
        bl      rows_free
        .endr
        ldr     x0, [x25, #CTX_BUF_MY]
        ldr     x1, [x25, #CTX_N_USED]
        mul     x1, x1, x19
        bl      rows_free
        ADR_L   x9, gd_mq8              // (--gpu-direct: in the GPU's memory,
        ldr     x9, [x9]                // which stays)
        cbnz    x9, 7f
        ldr     x0, [x25, #CTX_BUF_MQ8]
        lsr     x1, x19, #2
        add     x1, x1, x1, lsr #2      // a quantized row: dim * 5 / 4
        bl      rows_free
7:      ldr     x9, [x25, #CTX_IS_Q4]
        cbz     x9, 9f
        mov     x19, #ROWS_KEPT         // the streams: from x19 up to the next
3:      ldr     x20, [x25, #CTX_MAX_SEQ] // rows that stay, x20 .. x21 - 1
        mov     x21, x20
        ADR_L   x9, q35_cut             // (a snapshot not counted yet)
        ldp     x13, x14, [x9]
        cmp     x14, #0
        csel    x13, x13, xzr, ne
        ldr     x14, [x24, #O_START]
        add     x14, x14, #1
        ADR_L   x9, srv_live_n
        ldr     x10, [x9]
        ADR_L   x9, srv_slot
        mov     x11, #-1
4:      cbz     x10, 5f                 // (after no tokens: no state there)
        sub     x12, x10, #1
        and     x12, x12, #~(QSA_B - 1)
        cmp     x10, x19
        ccmp    x12, x20, #2, hi
        csel    x20, x12, x20, lo
        csel    x21, x10, x21, lo
5:      add     x11, x11, #1            // the slots', then x13 and x14
        cmp     x11, #(SRV_SLOTS + 1)
        b.hi    6f
        mov     x10, x14
        b.eq    4b
        cmp     x11, #SRV_SLOTS
        mov     x10, x13
        b.eq    4b
        add     x12, x9, x11, lsl #4
        ldr     x10, [x12, #8]
        b       4b
6:      ldr     x0, [x25, #CTX_BUF_MH]
        ldr     x1, [x25, #CTX_DIM]
        lsl     x1, x1, #4
        mov     x2, x19
        mov     x3, x20
        bl      rows_free_ab
        mov     x19, x21
        ldr     x9, [x25, #CTX_MAX_SEQ]
        cmp     x19, x9
        b.lo    3b
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// void rows_free(void *rows x0, uint64 bytes x1): the whole pages of the rows,
// of that many bytes each, from ROWS_KEPT on (rows_free_ab: from x2 to x3 - 1)
// back to the system: they read as zeros then. x25 as in main.
rows_free:
        mov     x2, #ROWS_KEPT
        ldr     x3, [x25, #CTX_MAX_SEQ]
rows_free_ab:
        madd    x9, x2, x1, x0
        madd    x10, x3, x1, x0
        add     x9, x9, #4095
        and     x0, x9, #~4095
        and     x10, x10, #~4095
        subs    x1, x10, x0
        b.ls    1f
        mov     x2, #MADV_DONTNEED
        b       sys_madvise
1:      ret

// uint64 pr_nologits(void) -> x0: whether the prompt runs without logits, and
// pr_how: 1 when its next token comes from the codes of --head-pq (v7, decode
// with drafts; not with --dump-logits or --head-log, nor for a request that
// asks for the whole head). Leaf, x9, x10. x24, x25 as in main.
pr_nologits:
        mov     x0, #0
        ldr     x9, [x25, #CTX_IS_Q4]
        cbz     x9, 2f
        SURE_ON x9, 2f
        ldr     x9, [x24, #O_DUMP]
        ADR_L   x10, g_hlog_fd
        ldr     x10, [x10]
        orr     x9, x9, x10
        cbnz    x9, 2f
        mov     x0, #1
2:      ADR_L   x9, pr_how
        str     x0, [x9]
        ret

// uint64 spec_bufs(void) -> x0: the buffers of --mtp-spec's loop, once (--serve
// comes for each request): the drafts' records for DeltaNet's states and the
// snapshot, whose first g_dn_bytes are the other DeltaNet slots; 0: no memory
spec_bufs:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, spec_snap
        ldr     x0, [x9]
        cbnz    x0, 9f
        bl      dnr_bytes
        ldr     x10, [x25, #CTX_N_LAYERS]
        mul     x0, x0, x10
        mov     x10, #SPEC_BMAX
        mul     x0, x0, x10
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    8f
        ADR_L   x9, dn_rbuf
        str     x0, [x9]
        bl      q35_snap_bytes
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    8f
        ADR_L   x9, spec_snap
        str     x0, [x9]
        ADR_L   x9, spec_dn
        str     x0, [x9]
        b       9f
8:      mov     x0, #0
9:      ldp     x29, x30, [sp], #16
        ret

// void spec_settle(uint64 a x0): after a --mtp-spec pass with drafts from
// position x26, the state as after the first a of them: spec_c the last
// position kept; those a owed to DeltaNet's states (done in the next pass or by
// q35_dn_flush); with later drafts, their positions' ring slots back from the
// snapshot and PLE's context as after spec_c.
spec_settle:
        stp     x29, x30, [sp, #-16]!
        mov     x16, x0
        add     x17, x26, x16
        ADR_L   x9, spec_c
        str     x17, [x9]
        cbz     x16, 1f
        ADR_L   x9, dn_pend
        str     x16, [x9]
        sub     x11, x16, #1
        ADR_L   x9, dn_dlt
        ldr     x12, [x9, x11, lsl #3]
        ADR_L   x9, dn_hsrc
        str     x12, [x9]
1:      ADR_L   x9, spec_nd
        ldr     x13, [x9]
        cmp     x16, x13
        b.hs    2f
        SPEC_T0                         // (x9, x10)
        ADR_L   x9, spec_snap
        ldr     x0, [x9]
        ADR_L   x9, g_dn_bytes
        ldr     x9, [x9]
        add     x0, x0, x9
        add     x1, x17, #1             // c + 1 .. P + nd
        add     x2, x26, x13
        bl      q35_snap_slots
        ldr     x0, [x25, #CTX_BUF_PROMPT]
        ADR_L   x9, spec_c
        ldr     x1, [x9]
        add     x1, x1, #1
        bl      q4_ple_ctx
        SPEC_T1 4
2:      ldp     x29, x30, [sp], #16
        ret

// void spec_snapshot(int restore x0): --mtp-spec's snapshot of the state but
// DeltaNet's slots (q35_snap with snp_nodn), past spec_dn's slots in spec_snap
spec_snapshot:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, snp_nodn
        mov     x10, #1
        str     x10, [x9]
        ADR_L   x1, spec_snap
        ldr     x1, [x1]
        ADR_L   x9, g_dn_bytes
        ldr     x9, [x9]
        add     x1, x1, x9
        bl      q35_snap
        ADR_L   x9, snp_nodn
        str     xzr, [x9]
        ldp     x29, x30, [sp], #16
        ret

// void spec_setup(void): --mtp-spec's drafts a pass (--mtp-draft, 1 ..
// SPEC_DMAX; 1 without a Q6_K LM head, whose two-x GEMV mtp_trunk_nextn
// needs) and their threshold (--mtp-gate, default 0.8), the drafts'
// probabilities without --mtp-pq when they are compared with it (mtp_wantp),
// the sets of DeltaNet slots for the histories after the first drafts (once;
// as many as the MTP block's drafts or --lookup's, lk_n, need)
spec_setup:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        ADR_L   x9, opts
        ldr     x19, [x9, #O_MTPDRAFT]
        cmp     x19, #1
        csinc   x19, x19, xzr, hs               // at least 1
        mov     x10, #SPEC_DMAX
        cmp     x19, x10
        csel    x19, x19, x10, ls
        ADR_L   x10, g_lmh_wt
        ldr     w10, [x10]
        cmp     w10, #5
        mov     x10, #1
        csel    x19, x19, x10, eq
        ldr     x10, [x9, #O_MTPGATE]
        mov     w11, #(SPEC_GATE_DEF & 0xffff)
        movk    w11, #(SPEC_GATE_DEF >> 16), lsl #16
        tst     x10, #(1 << 32)
        csel    w10, w10, w11, ne
        ADR_L   x11, spec_gate
        str     w10, [x11]
        fmov    s0, w10
        cmp     x19, #1                         // the probabilities: with more
        cset    x11, hi                         // drafts and a threshold, or with
        fcmp    s0, #0.0                        // --mtp-first
        csel    x11, x11, xzr, gt
        ldr     w10, [x9, #O_MTPFIRST]
        ADR_L   x12, spec_gate1
        str     w10, [x12]
        fmov    s0, w10
        fcmp    s0, #0.0
        csinc   x11, x11, xzr, le
        ADR_L   x12, mtp_wantp
        str     x11, [x12]
        ADR_L   x9, spec_dmax                   // the MTP block's drafts (the
        str     x19, [x9]                       // sets for them and --lookup's)
        ADR_L   x9, lk_n
        ldr     x9, [x9]
        cmp     x19, x9
        csel    x19, x19, x9, hs
        mov     x20, #1                         // the sets 1 .. dmax - 1 (once)
1:      cmp     x20, x19
        b.hs    3f
        ADR_L   x9, spec_dn
        ldr     x0, [x9, x20, lsl #3]
        cbnz    x0, 2f
        ADR_L   x9, g_dn_bytes
        ldr     x0, [x9]
        bl      sys_mmap_anon
        cmn     x0, #4096
        b.hi    4f
        ADR_L   x9, spec_dn
        str     x0, [x9, x20, lsl #3]
2:      add     x20, x20, #1
        b       1b
4:      mov     x19, x20                        // no memory: fewer drafts
3:      ADR_L   x9, spec_dmax                   // either at most the sets
        ldr     x10, [x9]
        cmp     x10, x19
        csel    x10, x10, x19, ls
        str     x10, [x9]
        ADR_L   x9, lk_n
        ldr     x10, [x9]
        cmp     x10, x19
        csel    x10, x10, x19, ls
        str     x10, [x9]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// spec_chain_n(b x0, draft budget x1 >= 1): extend the draft at b+2
// within the output budget, context and spec_dmax.
spec_chain_n:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, spec_gate1                  // --mtp-first: a first draft below
        ldr     s1, [x9]                        // it, no drafts (a pass of the
        fcmp    s1, #0.0                        // pending tokens alone)
        b.le    7f
        ADR_L   x9, mtp_prob
        ldr     s0, [x9]
        fcmp    s0, s1
        b.ge    7f
        ADR_L   x9, mtp_csteps
        str     xzr, [x9]
        mov     x0, #0
        b       8f
7:      ADR_L   x9, spec_dmax
        ldr     x2, [x9]
        cmp     x2, x1
        csel    x2, x2, x1, ls
        ADR_L   x9, g_ctx
        ldr     x9, [x9, #CTX_MAX_SEQ]
        subs    x9, x9, x0                      // max_seq - b, or 0
        csel    x9, x9, xzr, hi
        cmp     x2, x9
        csel    x2, x2, x9, ls
        cmp     x2, #1
        csinc   x2, x2, xzr, hs                 // at least 1
        mov     x1, x2
        ADR_L   x9, spec_gate
        ldr     s0, [x9]
        bl      mtp_chain
8:      ADR_L   x9, spec_nd
        str     x0, [x9]
        ldp     x29, x30, [sp], #16
        ret

// void lk_setup(void): --lookup's drafts a pass, lk_n: 1 .. SPEC_DMAX (1
// without a Q6_K LM head, as --mtp-draft), 0 without --lookup or for a model
// other than v7 (the spec loop's passes are q35_prefill's with Qwen4's
// mixers and heads). Leaf.
lk_setup:
        ADR_L   x9, opts
        ldr     x10, [x9, #O_LOOKUP]
        ADR_L   x11, g_ctx
        ldr     x11, [x11, #CTX_IS_Q4]
        cmp     x11, #0
        csel    x10, x10, xzr, ne
        mov     x11, #SPEC_DMAX
        cmp     x10, x11
        csel    x10, x10, x11, ls
        cbz     x10, 1f
        ADR_L   x11, g_lmh_wt
        ldr     w11, [x11]
        cmp     w11, #5
        mov     x11, #1
        csel    x10, x10, x11, eq
1:      ADR_L   x11, lk_n
        str     x10, [x11]
        ret

// uint64 lk_drafts(uint64 L x0) -> x0: --lookup's drafts of positions
// L .. from the latest earlier occurrence of the longest n-gram that
// ends at L - 1 (LK_NMAX down to lk_min tokens), and the tokens after it
// there, as many as the match has tokens less one (at least one: a longer
// match is a surer copy; offline, on the greedy text of three edits, a RAG
// answer, a summary and six chats, that kept the edits' gain of lk_n drafts
// from any match and took most refused passes off the summary and chats),
// up to lk_n, all of them known.
// Found: they go into mtp_dr and spec_nd, lk_src 1, no chain entries
// (mtp_csteps 0); x0 their count. None: 0, lk_src 0. Leaf.
lk_drafts:
        ADR_L   x9, lk_src
        str     xzr, [x9]
        ADR_L   x9, lk_n
        ldr     x10, [x9]
        cbz     x10, 9f
        cmp     x0, #2
        b.lo    9f
        ADR_L   x9, g_ctx
        ldr     x2, [x9, #CTX_BUF_PROMPT]
        sub     x3, x0, #1                      // the n-gram's last position
        ldr     w4, [x2, x3, lsl #2]            // and token
        mov     x5, #0                          // the longest match so far and
        mov     x6, #0                          // the end j of its occurrence
        sub     x7, x0, #2                      // j: L - 2 down to 0
2:      ldr     w8, [x2, x7, lsl #2]
        cmp     w8, w4
        b.ne    5f
        mov     x11, #1                         // tokens matched, backwards
3:      cmp     x11, #LK_NMAX
        b.hs    4f
        cmp     x11, x7                         // (position j - x11 >= 0)
        b.hi    4f
        sub     x12, x7, x11
        ldr     w13, [x2, x12, lsl #2]
        sub     x12, x3, x11
        ldr     w14, [x2, x12, lsl #2]
        cmp     w13, w14
        b.ne    4f
        add     x11, x11, #1
        b       3b
4:      cmp     x11, x5                         // longer: the latest of its
        b.ls    5f                              // length (j goes down)
        mov     x5, x11
        mov     x6, x7
        cmp     x5, #LK_NMAX
        b.hs    6f
5:      subs    x7, x7, #1
        b.hs    2b
6:      ADR_L   x9, lk_min
        ldr     x9, [x9]
        cmp     x5, x9
        b.lo    9f
        add     x6, x6, #1                      // the tokens after it, known
        sub     x11, x0, x6                     // ones (L - j - 1 >= 1), as
        cmp     x10, x11                        // many as the match has
        csel    x10, x10, x11, ls               // tokens less one, at least 1
        sub     x11, x5, #1
        cmp     x11, #1
        csinc   x11, x11, xzr, hs
        cmp     x10, x11
        csel    x10, x10, x11, ls
        ADR_L   x12, mtp_dr
        mov     x13, #0
7:      ldr     w14, [x2, x6, lsl #2]
        str     x14, [x12, x13, lsl #3]
        add     x6, x6, #1
        add     x13, x13, #1
        cmp     x13, x10
        b.lo    7b
        ADR_L   x9, spec_nd
        str     x10, [x9]
        ADR_L   x9, mtp_csteps
        str     xzr, [x9]
        ADR_L   x9, lk_src
        mov     x11, #1
        str     x11, [x9]
        mov     x0, x10
        ret
9:      mov     x0, #0
        ret

// void lk_report(void): with --lookup, its passes, drafts and the drafts
// taken, the passes without drafts, and (unless --mtp-stats printed them
// for --mtp-spec) the times of the spec loop's parts
lk_report:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        ADR_L   x9, lk_n
        ldr     x9, [x9]
        cbz     x9, 9f
        mov     x0, #2
        ADR_L   x1, msg_lk1
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, lk_np
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_lk2
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, lk_nd
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_mtp2
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, lk_na
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_lk3
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, spec_nodr
        ldr     x1, [x1]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_lk4
        bl      write_cstr
        ADR_L   x9, opts
        ldr     x9, [x9, #O_MTPS]
        ADR_L   x10, spec_mtp
        ldr     x10, [x10]
        and     x9, x9, x10
        cbnz    x9, 9f
        mov     x0, #2
        ADR_L   x1, msg_lk5
        bl      write_cstr
        mov     x19, #0
1:      ADR_L   x9, spec_t
        ldr     x0, [x9, x19, lsl #3]
        mov     x1, #1000
        mul     x0, x0, x1
        mrs     x1, cntfrq_el0
        udiv    x1, x0, x1
        mov     x0, #2
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_mtp5
        add     x1, x1, x19, lsl #4
        bl      write_cstr
        add     x19, x19, #1
        cmp     x19, #5
        b.lo    1b
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 parse_int(const char *s x0) -> x0: an integer, digits alone; x1: 0, or
// 1 when the string is none
parse_int:
        mov     x2, x0
        mov     x0, #0
        mov     x5, #10
        ldrb    w3, [x2], #1
1:      sub     w3, w3, #'0'
        cmp     w3, #9
        b.hi    2f
        madd    x0, x0, x5, x3
        ldrb    w3, [x2], #1
        cbnz    w3, 1b
        mov     x1, #0
        ret
2:      mov     x1, #1
        ret

// uint64 parse_dec(const char *s x0) -> s0: a decimal such as 0.8, .75, -1 or
// 1e-3; x0: 0, or 1 when the string is none
parse_dec:
        mov     x1, #0                          // its first digits as an integer
        mov     x2, #0                          // the power of ten to go with it
        mov     x3, #0                          // 1: past the point
        mov     x6, #0                          // the digits it has
        mov     x5, #10
        ldrb    w8, [x0]
        cmp     w8, #'-'
        cinc    x0, x0, eq
1:      ldrb    w4, [x0], #1
        cmp     w4, #'.'
        b.ne    2f
        cbnz    x3, 9f
        mov     x3, #1
        b       1b
2:      sub     w9, w4, #'0'
        cmp     w9, #9
        b.hi    4f
        add     x6, x6, #1
        lsr     x10, x1, #59                    // no room for another: only its
        cbnz    x10, 3f                         // place counts
        madd    x1, x1, x5, x9
        sub     x2, x2, x3
        b       1b
3:      add     x2, x2, #1
        sub     x2, x2, x3
        b       1b
4:      cbz     x6, 9f
        orr     w9, w4, #0x20
        cmp     w9, #'e'
        b.ne    6f
        ldrb    w7, [x0]                        // the exponent, its sign
        cmp     w7, #'-'
        mov     w9, #'+'
        ccmp    w7, w9, #4, ne
        cinc    x0, x0, eq
        mov     x10, #0
        ldrb    w4, [x0], #1
        sub     w9, w4, #'0'
        cmp     w9, #9
        b.hi    9f
5:      madd    x10, x10, x5, x9
        mov     x11, #999                       // (as good as infinite)
        cmp     x10, x11
        csel    x10, x10, x11, lo
        ldrb    w4, [x0], #1
        sub     w9, w4, #'0'
        cmp     w9, #9
        b.ls    5b
        cmp     w7, #'-'
        cneg    x10, x10, eq
        add     x2, x2, x10
6:      cbnz    w4, 9f                          // something after it
        ucvtf   d0, x1
        cbz     x1, 8f
        fmov    d1, #1.0                        // 10 ^ |x2|
        fmov    d2, #10.0
        cmp     x2, #0
        cneg    x9, x2, lt
7:      cbz     x9, 75f
        fmul    d1, d1, d2
        sub     x9, x9, #1
        b       7b
75:     fmul    d2, d0, d1
        fdiv    d0, d0, d1
        cmp     x2, #0
        fcsel   d0, d2, d0, ge
8:      fneg    d1, d0
        cmp     w8, #'-'
        fcsel   d0, d1, d0, eq
        fcvt    s0, d0
        mov     x0, #0
        ret
9:      mov     x0, #1
        ret

// void smp_report(void): with --temp or a penalty, the settings to stderr. x24
// as in main.
smp_report:
        ADR_L   x9, smp_on
        ldr     x9, [x9]
        cbz     x9, 9f
        stp     x29, x30, [sp, #-16]!
        .macro  SMP_SAY msg, off        // the message, then the f32 at \off
        mov     x0, #2
        ADR_L   x1, \msg
        bl      write_cstr
        ldr     s0, [x24, #(O_SMP + \off)]
        fcvt    d0, s0
        mov     x0, #2
        bl      write_f64_3dp
        .endm
        SMP_SAY msg_smp1, SMP_TEMP
        mov     x0, #2
        ADR_L   x1, msg_smp2
        bl      write_cstr
        mov     x0, #2
        ldr     w1, [x24, #(O_SMP + SMP_TOPK)]  // (0 or more: SMP_KMAX)
        mov     w9, #SMP_KMAX
        sub     w10, w1, #1
        cmp     w10, w9
        csel    w1, w1, w9, lo
        bl      write_u64
        SMP_SAY msg_smp3, SMP_TOPP
        SMP_SAY msg_smp4, SMP_MINP
        SMP_SAY msg_smp5, SMP_PRES
        SMP_SAY msg_smp6, SMP_FREQ
        mov     x0, #2
        ADR_L   x1, msg_smp7
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [x24, #(O_SMP + SMP_SEED)]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_nl
        mov     x2, #1
        bl      sys_write_all
        ldp     x29, x30, [sp], #16
9:      ret

// void srv_snapshot(void): --serve, v6 and v7: the state after a prompt (x23
// tokens) into SLOT_LAST, its tokens into srv_toks; the snapshot that it left on
// its way (q35_cut) is one from now on
srv_snapshot:
        stp     x29, x30, [sp, #-16]!
        ADR_L   x9, srv_toks
        ldr     x9, [x9]
        cbz     x9, 9f
        ADR_L   x9, q35_cut
        ldp     x10, x11, [x9]
        cbz     x11, 2f
        str     xzr, [x9, #8]
        ADR_L   x9, srv_wslot
        ldr     x11, [x9]
        ADR_L   x9, srv_slot
        add     x9, x9, x11, lsl #4
        str     x10, [x9, #8]
2:      ADR_L   x9, srv_all_n
        str     x23, [x9]
        mov     x0, #SLOT_LAST
        mov     x1, x23
        bl      srv_save_slot
        ADR_L   x9, srv_toks
        ldr     x0, [x9]
        ldr     x1, [x25, #CTX_BUF_PROMPT]
        mov     x2, #0
1:      cmp     x2, x23
        b.hs    9f
        ldr     w3, [x1, x2, lsl #2]
        str     w3, [x0, x2, lsl #2]
        add     x2, x2, #1
        b       1b
9:      ldp     x29, x30, [sp], #16
        ret

// void srv_emit(uint32 token w0): a token frame of --serve to stdout in one
// write: the ID, the byte count and the bytes; none of a prompt that was stopped
srv_emit:
        ADR_L   x9, srv_cut
        ldr     x9, [x9]
        cbz     x9, 1f
        ret
1:      stp     x29, x30, [sp, #-16]!
        ADR_L   x9, g_ctx
        mov     w0, w0
        ADR_L   x3, srv_out
        mov     x2, #0
        ldr     x10, [x9, #CTX_VOCAB_SIZE]
        cmp     x0, x10
        b.hs    2f
        ldr     x10, [x9, #CTX_TOK_OFFS_PTR]
        add     x10, x10, x0, lsl #2
        ldp     w11, w12, [x10]         // start, end
        sub     x2, x12, x11
        mov     x4, #(SRV_OUT - 8)      // (no token is that long)
        cmp     x2, x4
        csel    x2, x2, x4, ls
        ldr     x1, [x9, #CTX_TOK_BYTES_PTR]
        add     x1, x1, x11
        mov     x5, #0
1:      cmp     x5, x2
        b.hs    2f
        ldrb    w6, [x1, x5]
        add     x7, x3, x5
        strb    w6, [x7, #8]
        add     x5, x5, #1
        b       1b
2:      stp     w0, w2, [x3]
        mov     x0, #1
        mov     x1, x3
        add     x2, x2, #8
        bl      sys_write_all
        ldp     x29, x30, [sp], #16
        ret

// uint64 srv_waits(void) -> 1 when a byte waits on stdin, or its end; 0 else
srv_waits:
        stp     x29, x30, [sp, #-32]!
        str     xzr, [sp, #16]          // struct pollfd: fd 0, POLLIN
        mov     w0, #1
        strh    w0, [sp, #20]
        add     x0, sp, #16
        mov     x1, #1
        ADR_L   x2, srv_ts0             // timeout 0
        mov     x3, #0
        mov     x4, #0
        SYSCALL SYS_ppoll
        cmp     x0, #1
        cset    x0, eq
        ldp     x29, x30, [sp], #32
        ret

// uint64 srv_stopped(void) -> 1 when a byte came on stdin during decode (the
// client left, or a stop string of serve.py came out), which is read, or when the
// prompt was stopped (srv_cut); 0 else
srv_stopped:
        stp     x29, x30, [sp, #-16]!
        bl      srv_waits
        cbz     x0, 8f
        mov     x0, #0
        ADR_L   x1, srv_byte            // (0 bytes at EOF: stopped as well)
        mov     x2, #1
        SYSCALL SYS_read
        mov     x0, #1
        b       9f
8:      ADR_L   x9, srv_cut
        ldr     x9, [x9]
        cmp     x9, #0
        cset    x0, ne
9:      ldp     x29, x30, [sp], #16
        ret

// void hold_wait(const char *path x0): --hold, after the load and every setup
// before the prompt (its time starts after): "[asm-llm] hold   : PATH" on
// stderr, then a look every 20 ms until PATH exists, so that a script can let
// the board cool down and set it up between the load and the prompt; after
// HOLD_MAX looks (10 minutes) the run ends with an error
        .equ HOLD_MAX, 30000
hold_wait:
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x0, #2
        ADR_L   x1, msg_hold
        bl      write_cstr
        mov     x0, #2
        mov     x1, x19
        bl      write_cstr
        mov     x0, #2
        ADR_L   x1, msg_hold_nl
        bl      write_cstr
        mov     x20, #HOLD_MAX
1:      mov     x0, #AT_FDCWD
        mov     x1, x19
        mov     x2, #0                  // F_OK
        SYSCALL SYS_faccessat
        cbz     x0, 9f
        subs    x20, x20, #1
        b.eq    8f
        mov     x0, #0                  // no descriptors: a 20 ms sleep
        mov     x1, #0
        ADR_L   x2, hold_ts
        mov     x3, #0
        mov     x4, #0
        SYSCALL SYS_ppoll
        b       1b
8:      ERR     msg_err_hold
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// uint64 parse_tokens(const char *csv x0) — comma-separated token IDs into
// buf_prompt, at most MAX_PROMPT_TOKENS; 0 if an ID is outside the vocabulary
parse_tokens:
        ADR_L   x9, g_ctx
        ldr     x1, [x9, #CTX_BUF_PROMPT]
        ldr     x5, [x9, #CTX_VOCAB_SIZE]
        mov     x4, #0                  // count
        mov     x3, #10
1:      ldrb    w2, [x0]
        cbz     w2, 8f
        cmp     x4, #MAX_PROMPT_TOKENS
        b.hs    8f
        mov     x6, #0
2:      ldrb    w2, [x0]
        sub     w2, w2, #'0'
        cmp     w2, #9
        b.hi    3f
        madd    x6, x6, x3, x2
        add     x0, x0, #1
        b       2b
3:      cmp     x6, x5
        b.hs    9f
        str     w6, [x1, x4, lsl #2]
        add     x4, x4, #1
        ldrb    w2, [x0]
        cbz     w2, 8f
        add     x0, x0, #1              // separator
        b       1b
8:      mov     x0, x4
        ret
9:      mov     x0, #0
        ret

// write_stat(label x1, count x2, t_start x3, t_end x4, passes x5):
// "<label><count> tok in <ms> ms (<passes*1e9/dt>" to stderr
write_stat:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        sub     x19, x4, x3
        cmp     x19, #0
        csinc   x19, x19, xzr, gt       // dt >= 1 ns
        mov     x20, x5
        str     x2, [sp, #32]
        mov     x0, #2
        bl      write_cstr
        mov     x0, #2
        ldr     x1, [sp, #32]
        bl      write_u64
        mov     x0, #2
        ADR_L   x1, msg_in
        bl      write_cstr
        ucvtf   d0, x19
        ADR_L   x9, d_1e6
        ldr     d1, [x9]
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        mov     x0, #2
        ADR_L   x1, msg_ms_open
        bl      write_cstr
        ucvtf   d0, x20
        ADR_L   x9, d_1e9
        ldr     d1, [x9]
        fmul    d0, d0, d1
        ucvtf   d1, x19
        fdiv    d0, d0, d1
        mov     x0, #2
        bl      write_f64_2dp
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// write_tok_csv(label x0, const uint32 *toks x1, uint64 n x2, int fd x3)
write_tok_csv:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x1
        mov     x20, x2
        mov     x22, x3
        mov     x1, x0
        mov     x0, x22
        bl      write_cstr
        mov     x21, #0
1:      cmp     x21, x20
        b.hs    3f
        cbz     x21, 2f
        mov     x0, x22
        ADR_L   x1, msg_comma
        mov     x2, #1
        bl      sys_write_all
2:      mov     x0, x22
        ldr     w1, [x19, x21, lsl #2]
        bl      write_u64
        add     x21, x21, #1
        b       1b
3:      mov     x0, x22
        ADR_L   x1, msg_nl
        mov     x2, #1
        bl      sys_write_all
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

        .section .rodata
        .balign 8
d_1e6:  .double 1.0e6
d_1e9:  .double 1.0e9
flg_m:  .asciz "-m"
flg_p:  .asciz "-p"
flg_n:  .asciz "-n"
flg_t:  .asciz "-t"
flg_c:  .asciz "-c"
flg_think: .asciz "--think"
flg_raw: .asciz "--raw"
flg_print: .asciz "--print-tokens"
flg_dump: .asciz "--dump-logits"
flg_hp: .asciz "--hugepages"
flg_norepack: .asciz "--norepack"
flg_nohp: .asciz "--nohugepages"
flg_chunk: .asciz "--chunk-shift"
flg_batch: .asciz "--batch"
flg_tokens: .asciz "--tokens"
flg_tokenize: .asciz "--tokenize"
flg_kv: .asciz "--kv"
flg_npu: .asciz "--npu"
flg_npuany: .asciz "--npu-any"
flg_npumem: .asciz "--npu-mem"
flg_npumin: .asciz "--npu-min"
flg_side: .asciz "--side"
flg_gpu: .asciz "--gpu"
flg_gpudir: .asciz "--gpu-direct"
flg_gpuahead: .asciz "--gpu-ahead"
flg_gpushare: .asciz "--gpu-share"
str_auto:   .asciz "auto"
flg_gpumin: .asciz "--gpu-min"
flg_gpucpu: .asciz "--gpu-cpu"
flg_gpucpus: .asciz "--gpu-cpus"
flg_gpuswcpu: .asciz "--gpu-swiglu-cpu"
flg_gpumerge: .asciz "--gpu-merge"
flg_gpuattcpu: .asciz "--gpu-attn-cpu"
flg_gpuwarm: .asciz "--gpu-warm"
flg_gpukern: .asciz "--gpu-kernels"
flg_gpulayers: .asciz "--gpu-layers"
flg_gpucheck: .asciz "--gpu-check"
flg_gpudnh: .asciz "--gpu-dnh"
flg_gpuple: .asciz "--gpu-ple"
flg_hold: .asciz "--hold"
flg_rest: .asciz "--rest"
flg_serve: .asciz "--serve"
flg_ple: .asciz "--ple"
flg_ovl: .asciz "--overlay"
flg_mtp: .asciz "--mtp"
flg_mtps: .asciz "--mtp-stats"
flg_mtpspec: .asciz "--mtp-spec"
flg_mtppq: .asciz "--mtp-pq"
flg_headpq: .asciz "--head-pq"
flg_mtpxrms: .asciz "--mtp-xrms"
flg_headlog: .asciz "--head-log"
flg_mtpdraft: .asciz "--mtp-draft"
flg_mtpgate: .asciz "--mtp-gate"
flg_mtpfirst: .asciz "--mtp-first"
flg_lookup: .asciz "--lookup"
flg_lookmin: .asciz "--lookup-min"
flg_lookfirst: .asciz "--lookup-first"
flg_temp:  .asciz "--temp"
flg_topk:  .asciz "--top-k"
flg_topp:  .asciz "--top-p"
flg_minp:  .asciz "--min-p"
flg_pres:  .asciz "--presence-penalty"
flg_freq:  .asciz "--frequency-penalty"
flg_seed:  .asciz "--seed"
flg_keep:  .asciz "--keep-script"
flg_talks: .asciz "--talks"
msg_mtp1: .asciz "[asm-llm] mtp    : "
msg_mtp2: .asciz " drafts, "
msg_mtp3: .asciz " of them the trunk's next token\n"
msg_mtp6: .asciz " passes without drafts\n"
msg_sure1: .asciz " of the trunk's heads by the PQ scores, "
msg_sure3: .asciz " with the second layer, "
msg_sure2: .asciz " then in full\n"
msg_mtp4: .asciz "[asm-llm] mtp    : ms in "
msg_smp1: .asciz "[asm-llm] tokens : temperature "
msg_err_num: .asciz "error: not a number: "
msg_err_rest: .asciz "error: --rest: no sensor can be read (/sys/class/thermal/thermal_zone*/temp)\n"
msg_err_restc: .asciz "error: --rest: 30 to 110 degrees Celsius\n"
msg_nl0:  .asciz "\n"
msg_smp2: .asciz ", top-k "
msg_smp3: .asciz ", top-p "
msg_smp4: .asciz ", min-p "
msg_smp5: .asciz ", penalties "
msg_smp6: .asciz " and "
msg_smp7: .asciz ", seed "
msg_keep1: .asciz "[asm-llm] script : in Cyrillic text words in other letters count "
msg_keep2: .asciz " less\n"
msg_lk1:  .asciz "[asm-llm] lookup : "
msg_lk2:  .asciz " passes with its drafts, "
msg_lk3:  .asciz " of them the trunk's next token, "
msg_lk4:  .asciz " passes without drafts\n"
msg_lk5:  .asciz "[asm-llm] lookup : ms in "
        .balign 16
msg_mtp5: .asciz " passes, \0\0\0\0\0\0"
        .asciz " heads, \0\0\0\0\0\0\0"
        .asciz " drafts, \0\0\0\0\0\0"
        .asciz " snapshots, \0\0\0"
        .asciz " restores\n\0\0\0\0\0"
val_f16: .asciz "f16"
val_f32: .asciz "f32"
msg_empty: .asciz ""
msg_little: .asciz ", a55="
msg_load: .asciz "[asm-llm] load   : "
msg_ms_nl: .asciz " ms\n"
def_prompt: .asciz "Hello!"
msg_nl: .ascii "\n"
msg_comma: .ascii ","
msg_ptoks: .asciz "PROMPT_TOKENS:"
msg_gtoks: .asciz "GEN_TOKENS:"
msg_prefill: .asciz "[asm-llm] prefill: "
msg_npu_inf: .asciz "[asm-llm] npu    : outputs beyond fp16, the prompt again on the CPU\n"
msg_decode: .asciz "[asm-llm] decode : "
msg_in: .asciz " tok in "
msg_ms_open: .asciz " ms ("
msg_tps_end: .asciz " tok/s)\n"
msg_tps_thr: .asciz " tok/s, threads="
msg_close_nl: .asciz ")\n"
msg_err_model: .asciz "error: failed to load the model (.asmbin v2 / v4 or ALF2)\n"
msg_err_prompt: .asciz "error: empty prompt or invalid token ID\n"
msg_hold: .asciz "[asm-llm] hold   : "
msg_hold_nl: .asciz "\n"
msg_err_hold: .asciz "error: --hold: the file did not appear in 10 minutes\n"
        .balign 8
hold_ts: .quad 0, 20000000              // 20 ms (hold_wait)
msg_err_ovl: .asciz "error: cannot use the --overlay file: not readable, or not made from this model file (scripts/make_overlay.py)\n"
msg_err_ple: .asciz "error: the model needs its n-gram table (--ple <file>, the GGUF it was converted with)\n"
msg_err_pq: .asciz "error: cannot use the --mtp-pq file\n"
msg_err_keep: .asciz "error: no memory for --keep-script\n"
msg_hpq_idle: .ascii "[asm-llm] mtp    : --head-pq needs --mtp and passes with "
        .asciz "drafts (--mtp-spec, --lookup): not read\n"
msg_err_hpq: .asciz "error: cannot use the --head-pq file (a second layer: made with --after of the --mtp-pq file?)\n"
msg_hq1:    .asciz " heads by the short codes: "
msg_hq2:    .asciz " rows scored in full, "
msg_hq3:    .asciz " exact, "
msg_hq4:    .asciz " whole heads\n"
        .balign 4
msg_hq:     .word msg_hq1 - msg_hq, msg_hq2 - msg_hq, msg_hq3 - msg_hq, msg_hq4 - msg_hq
msg_err_xrms: .asciz "error: --mtp-xrms: the model's dim is above 4096\n"
msg_err_hlog: .asciz "error: cannot write the --head-log file, or not a Qwen4 model with its MTP block (--mtp)\n"
msg_usage:
        .ascii "asm-llm (pure AArch64 NEON+SDOT Qwen3 Q8_0 / Q4_0 / Q4_K, LFM2-700M Q8_0, zero libc)\n"
        .ascii "Usage: asm-llm -m <model.asmbin or LFM2 ALF2 .bin> [options]\n"
        .ascii "  -p <prompt>          Prompt text (default: Hello!)\n"
        .ascii "  -n <max_tokens>      Max generated tokens (default: 128)\n"
        .ascii "  -t <threads>         Threads (default: one per big core of the taskset mask)\n"
        .ascii "  -c <ctx_len>         KV cache length (default: 2048)\n"
        .ascii "  --kv <f32|f16>       KV cache element type (default f32; f16 halves it, and Qwen4's attention computes in f16)\n"
        .ascii "  --think | --raw      Qwen3 reasoning mode | no chat template\n"
        .ascii "  --tokens <csv>       Pass exact comma-separated token IDs\n"
        .ascii "  --tokenize           Print the prompt token IDs to stdout and exit\n"
        .ascii "  --print-tokens       Print PROMPT_TOKENS/GEN_TOKENS to stderr\n"
        .ascii "  --dump-logits <path> Dump float32 logits after prefill\n"
        .ascii "  --nohugepages        Do not request 2 MiB pages (default: on)\n"
        .ascii "  --hugepages          (default) 2 MiB pages; with --norepack copies the file\n"
        .ascii "  --norepack           Row-major kernel instead of 4-row interleaved (Q8_0 only)\n"
        .ascii "  --chunk-shift <n>    Rows per work chunk = 2^n (default: by core type and thread count)\n"
        .ascii "  --batch <n>          Prompt tokens per weight pass (default 24 on one or four A76 and on A76 with A55, 32 for Q4_0 on A76 alone and for models with experts, else 16; 1 = per token)\n"
        .ascii "  --rest <C>           Rest for some ms between two layers whenever the board's hottest sensor shows more than C\n"
        .ascii "                       degrees Celsius (30 to 110), until it is a little lower: a long prompt or answer then slows\n"
        .ascii "                       down instead of heating the board on; what is computed stays the same (default: no rests)\n"
        .ascii "  --side <n>           With --npu and experts: threads beside those of -t that convert weights for the NPU and help\n"
        .ascii "                       with the experts of long prompts (default: one on each A55 of the taskset mask that -t and\n"
        .ascii "                       --gpu leave; 0: none)\n"
        .ascii "  --npu                Prompt matmuls on the RK3588 NPU in fp16 (Qwen3; passes of 256 tokens)\n"
        .ascii "  --npu-any            NPU layout for any prompt up to the KV length (as --serve)\n"
        .ascii "  --npu-mem <MiB>      Qwen3.6/Qwen4: at most this much fp16 weights pinned for the NPU (default 2048, at least\n"
        .ascii "                       two layers); the other layers take turns in two buffers, converted again for each prompt\n"
        .ascii "  --npu-min <n>        Qwen3.6/Qwen4 with --npu: prompts of fewer tokens on the CPU (default 34)\n"
        .ascii "  --gpu                The prompt's experts with the most tokens on the Mali-G610 (Q4_K or IQ4_XS gate/up, Q4_K\n"
        .ascii "                       or Q5_K down; without the kernels empty dispatches run and those experts stay on the CPU)\n"
        .ascii "  --gpu-direct         The Mali-G610 as one more worker for the prompt's experts (Q4_K gate/up, Q4_K or Q5_K\n"
        .ascii "                       down), their weights read where the threads read them, and with --kv f16 for Qwen4's\n"
        .ascii "                       attention; beside --npu too, not with --gpu; it computes what the threads would have,\n"
        .ascii "                       so the tokens are those of a run without it (its kernels: --gpu-kernels, without asc\n"
        .ascii "                       and avl the attention is left to the threads; its thread shares an A55 with a side\n"
        .ascii "                       thread, or has the first of --gpu-cpus alone)\n"
        .ascii "  --gpu-ahead          With --gpu-direct and --npu: in prompts of more tokens than a pass on the NPU (256) the\n"
        .ascii "                       GPU gets all the experts it has kernels for, and starts while the passes run: faster,\n"
        .ascii "                       but in int8 where a run without it has the NPU's fp16, so the tokens may be others\n"
        .ascii "  --gpu-share <pct>    With --gpu: the GPU's percent of each layer's (token, expert) pairs (default auto: by the\n"
        .ascii "                       last layer's times; none in a Qwen4 prompt on the NPU, which is faster without the GPU,\n"
        .ascii "                       unless --gpu-dnh or --gpu-check is given)\n"
        .ascii "  --gpu-min <n>        With --gpu or --gpu-direct: Qwen3.6/Qwen4 prompts of fewer tokens without the GPU (default 128)\n"
        .ascii "  --gpu-cpus <list>    With --gpu: the CPUs of the GPU thread (the first) and of its helpers, which make the\n"
        .ascii "                       weight tiles together (e.g. 0-2 or 0,1,2; default: those of cpu0-2 in the taskset mask\n"
        .ascii "                       that the threads leave, else the first CPU they leave); --gpu-cpu <n> is one CPU\n"
        .ascii "  --gpu-swiglu-cpu     With --gpu: SwiGLU between gate/up and down on those CPUs, not by the swq8 kernel\n"
        .ascii "  --gpu-attn-cpu       With --gpu: the prompt attention's scores on the threads, not by the aqk kernel (Qwen4 with\n"
        .ascii "                       --kv f16: always)\n"
        .ascii "  --gpu-merge          With --gpu: down's outputs into GPU memory and then into buf_my by the threads, not\n"
        .ascii "                       written by the scatter kernels into buf_my\n"
        .ascii "  --gpu-warm <ms>      With --gpu: from the layer before a prompt's first GPU layer, keep the GPU busy for up\n"
        .ascii "                       to <ms> ms or until that layer's experts come, so that its clock is up (default 0: off)\n"
        .ascii "  --gpu-kernels <dir>  With --gpu: the kernels' .bin and .meta files (default build/shaders)\n"
        .ascii "  --gpu-layers         With --gpu: a line per layer (tiles, rows, GPU and CPU times, waits)\n"
        .ascii "  --gpu-check          With --gpu: the GPU's experts again on the CPU, compared bit for bit per layer\n"
        .ascii "                       (the first difference printed); the run goes on with the CPU's\n"
        .ascii "  --gpu-dnh <n>        With --gpu: DeltaNet's last <n> value heads of each pass of the prompt on the GPU\n"
        .ascii "                       (the dnh kernel), the others on the threads meanwhile (default 16, with\n"
        .ascii "                       --npu none; 0: none)\n"
        .ascii "  --gpu-ple <n>        With --gpu: Qwen4's PLE keys and values of the prompt on the GPU from its start, in\n"
        .ascii "                       chunks of <n> tokens (default 32, at most 64; 0: on the CPU)\n"
        .ascii "  --hold <file>        Before the prompt (after the load), wait until <file> exists (at most 10 minutes)\n"
        .ascii "  --serve              Many prompts in one process: requests on stdin, tokens on stdout (scripts/serve.py)\n"
        .ascii "  --talks <n>          With --serve (.asmbin v6, v7): n conversations that take turns, none read again (1-16; 1)\n"
        .ascii "  --overlay <file>     Pages over the model file's, e.g. its dense weights in 6 bits (scripts/make_overlay.py)\n"
        .ascii "  --ple <file>         Qwen4 (.asmbin v7): the GGUF with the n-gram table (per_layer_token_embd)\n"
        .ascii "  --mtp <file>         Qwen4: its MTP block (scripts/export_gguf_q4_mtp.py) as one more layer\n"
        .ascii "  --mtp-stats          With --mtp: draft each next token's next and count the drafts the trunk confirms\n"
        .ascii "  --mtp-spec           With --mtp: decode that checks each draft in one pass with the token before it\n"
        .ascii "  --mtp-pq <file>      With --mtp: the drafts' LM head by product quantization (scripts/export_head_pq.py):\n"
        .ascii "                       scores of all rows from 4-bit codes, exact logits for the best 256 (Q6_K heads)\n"
        .ascii "  --head-pq <file>     With --mtp-spec and --mtp-pq: the trunk's tokens from these scores and a second layer of\n"
        .ascii "                       them (scripts/export_head_pq.py --after), by the whole head only without a clear margin\n"
        .ascii "                       A file of scripts/export_head_fast.py: both the trunk's tokens and the drafts, no\n"
        .ascii "                       --mtp-pq; one token in about 50 thousand is not the whole head's; no copy of the LM head\n"
        .ascii "                       in memory (397 MiB of Qwen4)\n"
        .ascii "  --mtp-xrms <file>    With --mtp: the RMS of each dimension of the drafts' head input, f32, at the end\n"
        .ascii "  --head-log <file>    With --mtp: the LM head's inputs, after each token of a prompt and of each head in decode,\n"
        .ascii "                       for scripts/export_head_fast.py: a u32 (0: the trunk's, 1: a draft's), then dim f32\n"
        .ascii "  --mtp-draft <n>      With --mtp-spec: up to n drafts a pass (1-4, default 1; more need a Q6_K LM head)\n"
        .ascii "  --mtp-gate <p>       With --mtp-draft: a further draft while the product of their probabilities is at least p (0.8)\n"
        .ascii "  --mtp-first <p>      With --mtp-spec: no drafts after a first draft of a probability below p (0.4; 0: always drafts)\n"
        .ascii "  --lookup <n>         Qwen4: decode that checks up to n drafts a pass (1-4) from the text so far: after the\n"
        .ascii "                       latest earlier occurrence of its last 16 tokens (or fewer, down to --lookup-min), the tokens\n"
        .ascii "                       that followed, one fewer than the match has; with --mtp-spec in the passes the MTP block\n"
        .ascii "                       leaves without drafts (its first draft below --mtp-first)\n"
        .ascii "  --lookup-first       With --lookup and --mtp-spec: its drafts first, the MTP block's where the text has no match\n"
        .ascii "  --temp <t>           Draw the tokens from the model's distribution at temperature <t> (default 0: the largest\n"
        .ascii "                       logit); the drafts of --mtp-spec and --lookup are checked against the tokens drawn\n"
        .ascii "  --top-k <k>          With --temp: from the <k> largest logits (default 20; 0: 256, the most)\n"
        .ascii "  --top-p <p>          With --temp: from the fewest of them whose probabilities add up to <p> (default 0.95; 1: all)\n"
        .ascii "  --min-p <p>          With --temp: from those at least <p> times as likely as the likeliest (default 0)\n"
        .ascii "  --seed <n>           With --temp: the same number draws the same text (default: from the clock)\n"
        .ascii "  --presence-penalty <a>\n"
        .ascii "  --frequency-penalty <a>  Off the logits of the tokens that the answer holds already: once, and each time (0)\n"
        .ascii "  --keep-script <b>    In an answer in Cyrillic: <b> off the logits of words in other letters that the text before\n"
        .ascii "                       does not hold (names in capitals, numbers, code and formulas apart; default 0, off)\n"
        .asciz "  --lookup-min <m>     With --lookup: the shortest match that drafts (1-16; default 2, with --lookup-first --mtp-draft + 1)\n"

        .bss
        .balign 8
opts:   .skip   O_SIZE
spec_next: .skip 8                      // first MTP entry not made
spec_snap: .skip 8                      // the snapshot's buffer
spec_dn:  .skip 8                       // DeltaNet's slots for a pass's drafts,
spec_dn1: .skip 8                       // a set each (only the history in them
spec_dn2: .skip 8                       // is used: no memory for the rest)
spec_dn3: .skip 8
        .if     SPEC_DMAX > 4
        .error  "spec_dn: a set per draft"
        .endif
spec_nd:  .skip 8                       // drafts of the next pass (mtp_dr)
spec_a:   .skip 8                       // the drafts the trunk took
spec_c:   .skip 8                       // the last position kept
spec_i:   .skip 8                       // tokens out of a pass
spec_dmax: .skip 8                      // --mtp-draft (1 .. SPEC_DMAX)
spec_gate: .skip 8                      // --mtp-gate (f32)
spec_gate1: .skip 8                     // --mtp-first (f32; 0: off)
spec_h2:  .skip 8                       // 1: hn_tok holds the trunk's token after the last draft
spec_nodr: .skip 8                      // passes without drafts
spec_t0:  .skip 8                       // SPEC_T0's counter, the ticks of the
spec_t:   .skip 40                      // parts (SPEC_T1)
spec_mtp: .skip 8                       // 1: the MTP block drafts in the spec loop
lk_n:     .skip 8                       // --lookup: drafts a pass (0: off), the
lk_min:   .skip 8                       // shortest match, 1: before the MTP
lk_first: .skip 8                       // block's, 1: the pass's drafts are
lk_src:   .skip 8                       // its own; the passes with its drafts,
lk_np:    .skip 8                       // the drafts and those taken
lk_nd:    .skip 8
lk_na:    .skip 8
srv_save: .skip 32                      // --serve: O_BATCH, O_MERGE, O_CAP, g_npu_on
srv_hdr:  .skip 16                      // a request's header
srv_gpu0: .skip 24                      // gx_share, gx_check, gx_noat given at start
srv_ids:  .skip 8                       // 1: the request's text is token IDs
srv_rec:  .skip 64                      // ready, end and error frames
srv_ts0:  .skip 16                      // timeout 0 of srv_stopped
srv_byte: .skip 8
srv_cut:  .skip 8                       // stopped between its parts: its tokens
srv_wslot: .skip 8                      // the slot of q35_cut's snapshot
srv_kept: .skip 8                       // the tokens at its start not run
srv_same: .skip 8                       // 1: that may be all of them (srv_reuse)
srv_most: .skip 8                       // tokens that this prompt runs a request (0: all)
mtp_from: .skip 8                       // the first MTP entry a prompt makes
pr_how:   .skip 8                       // 1: the prompt ran without logits
spec_ph:  .skip 8                       // --mtp-spec: 0 between two passes, 1
                                        // the tokens of a pass with drafts go
                                        // out, 2 that of one without
srv_out:  .skip SRV_OUT                 // a token frame
srv_text: .skip SRV_TEXT_MAX            // a request's text
        .balign 8
srv_smp:  .skip SMP_SZ                  // how its tokens are drawn (flags bit 17)
