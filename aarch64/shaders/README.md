# Mali-G610 compute shaders (Valhall v10)

Hand-written shaders for the GPU of the RK3588 (Mali-G610 MP4, Valhall arch 10),
for a driver that talks to the kernel directly (no libmali, no Mesa at run
time). The sources are assembled offline by `scripts/valhall_asm.py`. The
probes and the expert kernel `mm_qk` have run on the board (`mm_qk` with the
CPU kernels' bits); `swq8` and `mm_qk`'s scatter form have been checked in the
emulator, against the CPU's steps, so far. So has `mm_iq4_gu` (IQ4_XS gate/up
on G8 tiles, `KERNELS.md` section 14), which has not run on the board yet.

| File | Purpose |
|---|---|
| `hello.vasm` | every invocation writes its global id: `out[i] = i` |
| `probe_idpadd.vasm` | IDPADD (int8 dot product) throughput |
| `probe_mix.vasm` | the issue model: FMA, CVT and SFU pipes, single issue (7 variants) |
| `probe_clper.vasm` | cost of CLPER (cross-lane permute), as a warp-uniform rotate |
| `probe_ls.vasm` | load bandwidth of LOAD.i128, .i64 or .i32 (`WIDTH`), coalesced / broadcast / strided |
| `probe_kmix.vasm` | the instruction and load mix of a Q4_K kernel with 2 rows x 4 tokens per thread, llama.cpp rows or 16-row interleaved codes |
| `probe_kmix44.vasm` | the same with 4 rows x 4 tokens per thread, the codes loaded once, and the CPU kernels' float steps |
| `mm_qk.vasm` | the prompt's expert matmul on G4K / G5K / G8 weights (`KERNELS.md`), bit-identical to the CPU's Q4_K / Q5_K / IQ4_XS batch kernels (`-DTYPE=iq4`: IQ4_XS gate/up, `KERNELS.md` section 14); `-DOUT=scatter` writes each slot's row where a table says (`KERNELS.md` section 13) |
| `swq8.vasm` | SwiGLU and its int8 quantization between gate/up and down, the bytes of the CPU's `silu_mul` and `quantize_core` (`KERNELS.md` section 12) |
| `mvb.vasm` | BF16 weight rows x f32 activation rows with the bits of the CPU's `moe_dot4_a16` and `moe_dot4_bf16`: the router's logits, PLE's projections (`KERNELS.md` section 15); checked in the emulator and against the CPU's code, not yet run on the board |
| `aqk.vasm` | the prompt attention's scores q · K with the bits of the CPU's `ap_scores` and `ap_scores4`: a lane per FMA chain, the DOT4SUM adds as lane exchanges (`KERNELS.md` section 16); `-DXCH=rot16` builds the exchanges from whole-warp rotations only; on the board (GPU window 10) `aqk_d256` gave the CPU's bits at about 121 G FMA/s; `gpux.s` runs it for the prompt's attention |
| `dnh.vasm` | Gated DeltaNet's heads over a prompt pass, the state in registers, with the bits of the CPU's `dn_head_core` before its gated norm (`KERNELS.md` section 17); `-DVARIANT=csel` (`dnh`) or `reload` (`dnh_rl`); the CPU's bits on the board (GPU window 11: 11.8 ms a pass of 256 tokens, 32 heads), half of the heads in the engine (`gxdnh.s`) |
| `common.vinc` | clock reads and the probe record (included by the probes) |
| `shaders.txt` | the variants to build: name, source, `-D` options |
| `build.sh` | builds every variant into `build/shaders/` |

## Build and test

```
aarch64/shaders/build.sh                       # build/shaders/NAME.{bin,meta,lst,mesa}
python3 -I scripts/valhall_test.py             # offline tests, about 2 minutes
python3 -I scripts/valhall_qk.py --type q5k    # one kernel check (KERNELS.md)
python3 -I scripts/valhall_qk.py --type iq4 --extreme   # IQ4_XS on G8, edge values
python3 -I scripts/valhall_qk.py --scatter     # the scatter form
python3 -I scripts/valhall_swq8.py             # swq8 against the CPU's steps
python3 -I scripts/valhall_mvb.py --edge       # mvb against the CPU's steps, edge values
python3 -I scripts/valhall_mvb.py --cpu-check --as AS --ld LD [--run qemu-aarch64]   # those steps against moe.s
python3 -I scripts/valhall_aqk.py --edge       # aqk against the CPU's steps, edge values
python3 -I scripts/valhall_aqk.py --cpu-check --as AS --ld LD [--run qemu-aarch64]   # those steps against transformer.s
python3 -I scripts/valhall_dnh.py --tokens 13 --heads 1 --wgs 0 [--edge] [--variant reload]   # dnh against the CPU's steps
python3 -I scripts/valhall_dnh.py --cpu-check --as AS --ld LD [--run qemu-aarch64]   # those steps against q35.s
python3 -I scripts/valhall_mesa_check.py --mesa MESA --wheels WHEELS
```

- `valhall_test.py` checks the encodings of all supported instruction forms
  (`tests/valhall_encodings.txt`), rejects 16 programs with known mistakes,
  runs every variant in the emulator (`scripts/valhall_emu.py`) and compares
  the results with Python models of the shaders.
- `valhall_mesa_check.py` compares every instruction (all forms and all
  shaders) with Mesa's assembler and C disassembler. It runs them in
  `docker run --network none` with a Mesa tree mounted read-only.
- The bit fields come from Arm's ISA description in Mesa (see Sources).

## What the driver sets up for a dispatch

These are the same for every shader here. The per-shader values are in the
table below and in `NAME.meta`.

- **Code**: the bytes of `NAME.bin`, copied to a GPU-executable buffer whose
  address is 128-byte aligned. The size is already a multiple of 128 and
  zero-padded past the end, because the shader core prefetches.
- **SPD** (shader program descriptor, 32 bytes, 32-byte aligned):
  - word 0 = `spd_word0`: 0x80000018 for 32 registers per thread,
    0x00000018 for 64 (type 8 = shader, stage 1 = compute, bits 31:30 =
    register allocation);
  - word 1 = `preload_mask` (bit i preloads r(48+i); bit 12 = r60 = global id x);
  - words 2-3 = GPU address of the code;
  - words 4-7 = 0.
- **TSD** (local storage descriptor, 32 bytes, 64-byte aligned):
  `{0, 0x1F, 0, 0x10000000, 0, 0, 0, 0}`, that is no workgroup memory
  (WLS instances = log2 0x80000000) and no thread-local storage (packed TLS
  address mode, as Mesa's test runner and `gputest` set it); `tls_bytes 0`,
  `wls_bytes 0`.
- **FAU**: an array of `fau_words` 64-bit values, 16-byte aligned. The
  compute FAU register gets `address | (fau_words << 56)`. Slot N is `uN` in
  the shader; `uN.w0` and `uN.w1` are its low and high 32 bits.
- **Resource table**: none (`srt_entries 0`); buffers are passed as raw GPU
  addresses in FAU.
- **Workgroup size register**: `(x-1) | (y-1) << 10 | (z-1) << 20`. Merging
  workgroups (bit 31) is allowed, since none of these shaders uses barriers or
  workgroup memory. Job offset 0, job size = grid.
- **Occupancy**:
  - The G610 runs at most 4 tasks per core (`tasks per core` in the GPU
    properties). A task of one 64-thread workgroup therefore leaves a core
    with 16 warps.
  - Each warp issues at most one instruction every ~8 cycles (FMA, CVT) or
    ~10 (IDPADD). So a fetch unit needs about 10 resident warps, and a core
    about 40, to issue every cycle.
  - Use Mesa's task increment: threads per core / 4 / threads per workgroup,
    i.e. 8 workgroups of 64 at `.regs 32` and 4 at `.regs 64`. With task
    increment 1, use workgroups of 512 (`.regs 32`) or 256 (`.regs 64`).
    `gputest hello` takes the increment as `task=K`; `task=0` applies Mesa's
    rule and prints the K it chose.

| Shader | regs | spd_word0 | preload | WG | FAU (64-bit slots) | Buffers |
|---|---|---|---|---|---|---|
| hello | 32 | 0x80000018 | 0x1000 (r60) | 16x1x1 (any size works) | u0 = out | out: 4 bytes per invocation, prefilled with a pattern (`gputest`: 0xDEADBEEF) |
| probe_idpadd, probe_mix_*, probe_clper* | 32 | 0x80000018 | 0x1000 | 64x1x1 (a multiple of 16) | u0 = out, u1.w0 = iterations | out: 48 bytes per invocation |
| probe_ls_* | 64 | 0x00000018 | 0x1000 | 64x1x1 (a multiple of 16) | u0 = out, u1 = src, u2 = iterations \| mask << 32, u3 = lane_stride \| warp_stride << 32 | out: 48 bytes per invocation; src: mask + 1 + 15 * lane_stride + 8 * STEP bytes, 16-byte aligned |
| probe_kmix_* | 64 | 0x00000018 | 0x1000 | 256x1x1 (a multiple of 16) | u0 = out, u1 = base, u2 = iterations \| mask << 32, u3 = lane_stride \| activation offset << 32 | see the header of `probe_kmix.vasm` |
| probe_kmix44 | 64 | 0x00000018 | 0x1000 | 256x1x1 (a multiple of 16) | u0 = out, u1 = base, u2 = iterations \| mask << 32, u3 = 2047 \| activation offset << 32 | see the header of `probe_kmix44.vasm` |
| mm_q4k_gu, mm_q4k_dn, mm_q5k_dn (and `_sc`), mm_iq4_gu | 64 | 0x00000018 | 0x0280 (r55, r57) | 64x1x1, a workgroup per 4 work-list entries | u0-u7 (`_sc`: u0-u8; mm_iq4_gu does not read u5, u6), `KERNELS.md` sections 6, 13 and 14 | `KERNELS.md` sections 2-5 and 14 |
| swq8 | 64 | 0x00000018 | 0x1000 | 64x1x1, `ceil(slots * B / 64)` workgroups | u0 = gate/up outputs, u1 = grouped rows, u2 = slots, u3-u15 constants (`KERNELS.md` section 12) | in: `8E` bytes per slot; out: `6E` bytes per group of 4 slots |
| mvb_k2048 | 64 | 0x00000018 | 0x0280 (r55, r57) | 64x1x1, a workgroup per 4 work-list entries | u0 = out, u1 = tiles, u2 = x, u3 = x row stride, u4 = work list, u5 = M \| entries << 32 (`KERNELS.md` section 15) | B16T tiles (`64 K` bytes per 32 rows), f32 x rows, 32 floats out per entry |
| aqk_d256, aqk_d256_r16 | 64 | 0x00000018 | 0x0280 (r55, r57) | 64x1x1, a workgroup per 4 work-list entries | u0 = out, u1 = Qmix, u2 = K', u3 = work list, u4 = S \| entries << 32, u5 = scale (`KERNELS.md` section 16) | Qmix (4 D floats per token and head group), K' rows (D floats), 32 scores out per entry |
| dnh, dnh_rl | 64 | 0x00000018 | 0x0280 (r55, r57) | 64x1x1, 16 workgroups per value head | u0 = state out, u1 = state in, u2 = rows of buf_dnb, u3 = gates, u4 = o, u5 = T \| j0 << 32, u6 = 64 heads \| 8192 << 32, u7, u8 = lane thresholds (`KERNELS.md` section 17) | the state: 64 KiB per value head; rows 48 KiB per token; gates 16 bytes per token and head; o 16 KiB per token |

For `probe_ls_*`:
- STEP is 256 for coalesced and 16 for broadcast and strided.
- mask + 1 (the footprint) is a power of two and a multiple of 8 * STEP.
- lane_stride is 16 (coalesced), 0 (broadcast) or a row size such as 1152
  (strided, as in Q4_K); warp_stride is a multiple of 8 * STEP.

All buffers must be readable and writable by the GPU and readable by the CPU
after the job (with the cache maintenance the driver does).

With `gputest-arm64 hello` (aarch64/gputest.s), u1 defaults to its input
buffer: `n * 4` bytes holding word i = i. probe_ls can read it as its source
region, which limits the footprint to `mask + 1 + 15 * lane_stride + 8 * STEP
<= 4 * n`. That is enough for L1-sized runs. The 256 KiB (L2) and 64 MiB (DRAM)
runs need a larger source buffer than `gputest` allocates today.

## Metadata (`NAME.meta`)

Each line is a key followed by its value; `#` starts a comment line.

```
name probe_idpadd          code_bytes 640          regs 32
spd_word0 0x80000018       preload_mask 0x1000     wg_size 64 1 1
fau_words 2                fau 0 out <text>        fau 1 params <text>
tls_bytes 0  wls_bytes 0  srt_entries 0  uses_barrier 0  uses_clper 0  uses_gclk 1
meta <free text from the source>
```

(Shown three keys per line here; the file has one key per line.)

## The probe record

Each invocation writes 48 bytes at `out + gid * 48`:

| Offset | Type | Field |
|---|---|---|
| +0 | u64 | GPU cycle counter at the start |
| +8 | u64 | GPU cycle counter at the end |
| +16 | u64 | system timestamp at the start |
| +24 | u64 | system timestamp at the end |
| +32 | u32 | checksum |
| +36 | u32 | `core_id` |
| +40 | u32 | `warp_id.w0` |
| +44 | u32 | gid |

The checksum proves that the work was done with the expected values; the
formulas are in `scripts/valhall_test.py` (`probe_mix_expected`,
`probe_clper_expected`, `probe_ls_expected`). For probe_idpadd it is
`8 * iterations * 4 * 38 mod 2^32`.

The clocks come from `LD_GCLK`:
- The cycle counter runs and counts GPU cycles, so per-cycle rates do not
  depend on DVFS.
- Under kbase CSF the system timestamp reads 0: kbase starts "the cycle
  counter and system timestamp propagation" (`GPU_COMMAND_CYCLE_COUNT_START`)
  only on its job-manager paths. For the time of a dispatch, `gputest hello`
  prints the command stream's `STORE_STATE` timestamps around it ("GPU: X
  us"). With `repeat=R` it runs the same job R times: the last run is the
  measurement, the earlier ones warm the clock up.
- Time of a dispatch = max(end) − min(start) over all records.
- Group the records by `core_id` to see how the work was spread over the
  cores.

Expected values (from the plan, on 4 cores):

- **probe_idpadd**: 64 IDPADD per cycle per core if IDPADD issues once per
  cycle per lane (2048 int8 GOPS at 1 GHz). A public vkpeak run with libmali
  measured 92 % of that. IDPADD per cycle = 32 * iterations * invocations /
  cycles; expect about 64 * cores (34 instructions per iteration, 32 of them
  IDPADD).
- **probe_mix_***: cycles per operation per fetch unit, that is cycles * 4 * cores
  / (invocations / 16 * 32 * iterations). The loop adds 2 instructions per 32
  operations, so pure FMA or CVT gives about 1.06 rather than 1:

  | Variant | Expected cycles per operation |
  |---|---|
  | fma, cvt | 1 |
  | fma_cvt | 1 (0.5 would mean dual issue) |
  | fma_sfu4 | 1 |
  | fma_sfu2 | 2 |
  | sfu, imul | 4 |

- **probe_clper**: 4 cycles per operation if CLPER runs at the SFU rate;
  **probe_clper_fma**: 2.
- **probe_ls_***: bytes delivered = 128 * iterations * invocations. Run each
  mode with footprints of 8 KiB (L1), 256 KiB (L2) and 64 MiB (DRAM), and once
  with the CPU loaded.

## First board window

Everything below has been checked offline (emulator, Mesa cross-check); none
of it has run on the GPU. Build with `aarch64/shaders/build.sh` and
`aarch64/build_gpu.sh`. Record the GPU frequency and the SoC temperature with
each run. Keep every job well under the driver's progress timeout (about 1.3 s
at 1 GHz); the iteration counts below aim at roughly 50 ms on four cores.

```
G=build/gputest-arm64; S=build/shaders
# 1. plumbing: code, SPD, preload r60, FAU, workgroup size, job size
$G hello $S/hello.bin n=16 wg=16            # out[i] == i, guard words untouched
$G hello $S/hello.bin n=1024 wg=16
$G hello $S/hello.bin n=64                  # wg=1: 64 workgroups of one thread
# 2. probes: 4096 invocations of 64-thread workgroups, 48-byte records
P="n=4096 wg=64 stride=48 check=none"
$G hello $S/probe_idpadd.bin $P u1=1 save=idpadd1.out          # checksums 1216; clocks running?
$G hello $S/probe_idpadd.bin $P u1=100000 save=idpadd.out
$G hello $S/probe_mix_fma.bin $P u1=100000 save=mix_fma.out    # also cvt, fma_cvt, fma_sfu4
$G hello $S/probe_mix_fma_sfu2.bin $P u1=50000 save=mix_fma_sfu2.out
$G hello $S/probe_mix_sfu.bin $P u1=25000 save=mix_sfu.out     # also imul
$G hello $S/probe_clper.bin $P u1=25000 save=clper.out
$G hello $S/probe_clper_fma.bin $P u1=50000 save=clper_fma.out
# 3. LOAD.i128 from L1 (8 KiB footprint, gputest's input buffer as the source);
#    these need regs=64: u2 = iterations | mask << 32, u3 = lane_stride | warp_stride << 32
$G hello $S/probe_ls_coalesced.bin $P regs=64 u2=0x00001fff00004e20 u3=0x0000080000000010 save=ls_c.out
$G hello $S/probe_ls_broadcast.bin $P regs=64 u2=0x00001fff00004e20 u3=0x0000008000000000 save=ls_b.out
$G hello $S/probe_ls_strided.bin n=8192 wg=64 stride=48 check=none regs=64 \
    u2=0x00001fff00001388 u3=0x0000008000000480 save=ls_s.out      # 1152-byte rows, 5000 iterations
```

Then, on any machine with the repository:

```
python3 -I scripts/valhall_probe_report.py idpadd.out build/shaders/probe_idpadd.meta --u1 100000
python3 -I scripts/valhall_probe_report.py mix_sfu.out build/shaders/probe_mix_sfu.meta --u1 25000
python3 -I scripts/valhall_probe_report.py ls_s.out build/shaders/probe_ls_strided.meta \
    --u2 0x00001fff00001388 --u3 0x0000008000000480 --log window.log --step ls_s
```

The report checks every checksum against the Python model and prints the
cycle totals and resident warps per core, the effective clock and the rate
next to the model's prediction. `--u1`/`--u2`/`--u3` are the uniforms as given
to gputest. The time is `--wall-us`, or the step's last run in a window log
(`--log`, `--step`): the GPU's `STORE_STATE` time when it was written, else
"submit to wake-up".

The results decide whether the planned Q4_K/Q5_K kernels go ahead (Gate 1).
The L2 and DRAM footprints and the runs with the CPU loaded come once the
driver can allocate a large source buffer.

## Writing shaders

The assembler's docstring lists the syntax and directives. The rules that
matter most:

- **Wait before the consumer.** A wait in an instruction's flow field takes
  effect after that instruction. A register written by LOAD or LD_GCLK must
  be waited for on an earlier instruction than the first one that reads or
  writes it.
- **`.reconverge`** on the last instruction of every block that branches or
  falls into a join point, for example the instruction before a loop label.
- **`.end`** on the last instruction.
- **`.regs 32`** gives r0-r15 and r48-r63 only, and twice the threads of
  `.regs 64`.
- **FAU limits.** One instruction reads at most one 64-bit uniform slot and at
  most two 32-bit words of uniforms and hardware immediates. A 64-bit operand
  from the upper word of a uniform (Arm's widen `w1`) is reserved in Mesa's
  description: pass a full 64-bit uniform instead.
- **SFU rate.** On v10 shifts, AND/OR/XOR, MUX, IMUL and CLPER run on the SFU
  at a quarter of the rate. IDPADD and FMA run on the FMA pipe; IADD, MKVEC and
  conversions on CVT (so `MKVEC.v2i16 r, 0x0.h0, w.h1` widens a BF16 at the full
  rate where a shift or an AND would take four issue slots). The listing's static model counts them per block.
- **CLPER's lane index is warp-uniform.** The hardware takes one index for the
  whole warp (Mesa lowers to CLPER only when the index is warp-invariant); with
  a per-lane index the board gave every lane the same value. So CLPER does
  broadcasts, rotations and xor/shift exchanges, not per-lane table lookups.
  The emulator rejects an index that differs between lanes.

## Sources

The instruction fields (`scripts/valhall_isa_v10.py`) are generated from
Arm's machine-generated ISA description in Mesa,
`src/panfrost/compiler/kraid/isa-v9-v14.xml` (Copyright (C) 2026 Arm Ltd.,
MIT). The special FAU indices come from Mesa's
`src/panfrost/compiler/bifrost/valhall/ISA.xml` (Copyright (C) 2021 Collabora
Ltd., (C) 2026 Arm Ltd., MIT). Both are from Mesa commit 11bcc14cfe63. The
syntax follows Mesa's Valhall assembler, which is used only as a reference and
for the cross-check; the code here is our own.
