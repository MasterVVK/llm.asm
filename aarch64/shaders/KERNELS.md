# GPU expert kernels: interface

This is the contract between the GPU kernels for the prompt's mixture-of-experts
matmuls (Q4_K gate/up, Q5_K down) and the engine code that feeds them
(`aarch64/gpux.s`: weight ring, activation rows, dispatches). The kernels' aim
is to give **the same bits as the CPU's batch kernels** (`matmul_q4k_4x4b_*`,
`matmul_q5k_4x4b_*` in `aarch64/matmulq4.s`), so a layer's output does not
depend on which experts ran on the GPU.

Terms: `K` is the input length of a matrix and `M` its number of rows. The
gate/up matrix of an expert has `M = 2 * exp_dim` rows (the gate's first) of
`K = dim`; the down matrix has `M = dim` rows of `K = exp_dim`. A *pair* is one
(token, chosen expert); a batch's pairs are numbered from 0 in the order of
`gx_copy_act` (expert after expert, each expert's pairs by token). A
*sub-block* is 32 consecutive weights of a row (`k = 32 s .. 32 s + 31`), a
*super-block* 256.

## 1. What is computed

For pair `p` and row `i` of its expert's matrix, the CPU computes, starting
from `acc = +0.0` and going through the sub-blocks `s = 0, 1, ..., K/32 - 1` in
this order:

```
isum = sum over k in sub-block s of q[i][k] * x[p][k]       int32, exact
Sj   = fmul(f32(sc[i][s]), f32(d[i][s / 8]))                 per row and sub-block
Mj   = fmul(f32(m[i][s]),  f32(dmin[i][s / 8]))
t    = fmul(Sj, xs[p][s])
acc  = fma(f32(isum), t, acc)                                 one rounding
acc  = fma(-Mj, xf[p][s], acc)                                one rounding
out[p][i] = acc
```

- `q` is the 4-bit code (Q4_K, 0..15) or 5-bit code (Q5_K, 0..31) of the weight.
- `sc` and `m` are the 6-bit scale and min of the sub-block.
- `d` and `dmin` are the super-block's fp16 factors. Every weight is
  `d * sc * q - dmin * m`.
- `x[p]` holds the int8 activations of the pair's row. They are quantized by
  the CPU, once per layer for gate/up (`moe_q8_item`) and after SwiGLU for down
  (`gx_swiglu`).
- `xs[p][s]` is the block scale (`max|x| / 127`).
- `xf[p][s]` is `fmul(f32(sum of the block's int8), xs)`, the "Q4_K sums" of
  `quantize_core`.

These are the batch kernel's steps:
- `Sj` and `Mj` are `Q4K_SM2` (`ucvtf`, `fmul`), kept in its stack table.
- Then `Q4KB_TOK` per token and sub-block: `fmul` Sj by the scale, `fmla` the
  converted int32 sum, `fmls` Mj times the sum of x.

The GEMV kernels (`matmul_q4k_4x4_*`, one token) do the same steps in the same
order per sub-block, so their outputs have the same bits.

**The GPU can match these bits exactly.** Every step has an exact Valhall
counterpart, with the same rounding and in the same order.

| CPU step | GPU instruction |
|---|---|
| `sdot` int32 sums | `IDPADD.v4s8`: exact; codes ≤ 31 fit the signed bytes |
| `scvtf` | `S32_TO_F32`: exact, since \|isum\| < 2^24 (Q4_K ≤ 32·15·127, Q5_K ≤ 32·31·127) |
| `fmul` | `FMA.f32 a, b, -0.0`: one rounding, and `x + (-0) = x` for every x |
| `fmla` / `fmls` | `FMA.f32` / `FMA.f32` with the product's operand negated: fused, one rounding |

Both sides keep subnormals:
- the shader program descriptor's flush-to-zero mode is 0 ("preserve
  subnormals", bits 17-18 of word 0; also no NaN/Inf suppression);
- the engine never sets `FPCR.FZ`.

Both use round-to-nearest-even.

So the conditions are:
1. the sub-blocks are taken in increasing `s` by one thread per (pair, row);
2. `Sj` and `Mj` are formed as above (the CPU repack thread may form them,
   with the same `fmul`; §2);
3. nothing is reassociated.

No step needs a different order on the GPU.

## 2. Weights: the G4K layout (Q4_K)

A matrix is cut into tiles of 64 rows; `M` must be a multiple of 64 (otherwise
the expert stays on the CPU). A tile is processed by one warp: lane `L` (0..15)
owns rows `64 T + 4 L .. 64 T + 4 L + 3`. These are exactly the CPU repack's
4-row group `16 T + L`, so one lane's data comes from one group of
`repack_q4k_4x4`.

A tile is `K/32` sub-block records of 1536 bytes in increasing `s` (tile size
`48 K` bytes; the matrix `0.75 M K` bytes, 6 bits per weight against Q4_K's
4.5). A record holds, at the given offsets, 16 bytes per lane at `+ 16 L`:

| Offset | Lane `L`'s 16 bytes |
|---|---|
| +0 | codes, half 0, rows `4L`, `4L+1` (8 bytes each) |
| +256 | codes, half 0, rows `4L+2`, `4L+3` |
| +512 | codes, half 1, rows `4L`, `4L+1` |
| +768 | codes, half 1, rows `4L+2`, `4L+3` |
| +1024 | f32 `Sj` of rows `4L .. 4L+3` |
| +1280 | f32 `Mj` of rows `4L .. 4L+3` |

Half `h` covers weights `32 s + 16 h .. + 15`. Its 8 code bytes per row hold,
in byte `4 w + b` (w = 0, 1; b = 0..3):

```
low nibble  = q[32 s + 16 h + 8 w + b]
high nibble = q[32 s + 16 h + 8 w + 4 + b]
```

So the 32-bit word `w` holds 8 consecutive weights, and its two unpacked halves
(`& 0x0F0F0F0F`, per-byte `>> 4`) meet two consecutive words of activations as
they lie.

`Sj` and `Mj` are the batch kernel's table entries for that row and
sub-block: `fmul(f32(sc), f32(d))` and `fmul(f32(m), f32(dmin))`, f32 bits.

The gate/up matrix's rows are in the CPU's order (gate rows `0 .. exp_dim - 1`,
then up), so its tiles are too. An expert's two matrices lie in the ring slot
at the offsets of its `gx_tab` entry: gate/up (`2 exp_dim / 64` tiles of G4K),
then down (`dim / 64` tiles of G4K, or of G5K for Q5_K).

**Making it from the CPU repack** (what `gx_copy_expert` reads): per 4-row group
(one lane) and super-block, the 576 source bytes give 8 records' lane pieces
(8 × 6 × 16 bytes).

- Headers (64 bytes): `Q4K_DECODE` and `Q4K_SM2` as in the batch kernel → for
  sub-blocks `j = 0..7` of the super-block, Sj of rows 0..3 (16 bytes) and Mj
  of rows 0..3 (16 bytes). These are the batch kernel's stack table, 32 bytes
  per sub-block, written to +1024 and +1280.
- Codes (4 block pairs × 128 bytes): pair `g` holds 8 k-groups of 16 bytes, each
  rows 0..3 × 4 bytes. Row `r`'s packed group is the 32 bytes `c[4 kg + b] =
  kgroup[kg][4 r + b]`.
  - Sub-block `2g` has codes `q[j] = c[j] & 15`, sub-block `2g + 1` has
    `q[j] = c[j] >> 4` (j = 0..31).
  - For one sub-block's 32 code bytes `q[0..31]`, the 16 G4K bytes of the row
    are `out[4 n + b] = q[8 n + b] | q[8 n + 4 + b] << 4` (n = 0..3; n = 2h + w).
    Bytes 0-7 go to half 0, 8-15 to half 1.
  - On NEON that is one `UZP1` / `UZP2` of the 4-byte words (even and odd words
    of q) and an `SLI #4`.

## 3. Weights: the G5K layout (Q5_K, down)

G4K of the low 4 bits of the codes, plus a fifth-bit word per row and
sub-block:

- the record is 1792 bytes: the 1536 of G4K, then at +1536 lane `L`'s 16 bytes,
  one u32 `F` for each of rows `4L .. 4L+3`;
- bit `8 b + 2 n + l` of `F` (b = 0..3, n = 2h + w = 0..3, l = 0, 1) is the fifth
  bit of weight `32 s + 8 n + 4 l + b`;
- tile `56 K` bytes, 7 bits per weight against Q5_K's 5.5.

With that order one shift-and-mask brings the fifth bits of code word `n` to
bit 4 of each byte, ready to add to the unpacked nibbles:

```
lo5 = (code & 0x0F0F0F0F) + ((F << (4 - 2 n)) & 0x10101010)    (>> when 2 n > 4)
hi5 = ((code >> 4) & 0x0F0F0F0F) + ((F << (3 - 2 n)) & 0x10101010)
```

That is 4 SFU and 2 CVT operations per code word, against Q4_K's 2 SFU. The
source is `repack_q5k_4x4`: per pair `H0`, `H1` after the 128 bytes of
k-groups, with the fifth bit of code byte `j = 4 kg + b` of the pair at bit `2k`
(first sub-block) and `2k + 1` of byte b of part `P = kg / 4`, `k = kg % 4`. It
is a bit permutation into `F`; Sj and Mj come from the same headers as Q4_K.

## 4. Inputs: groups of 4 rows with their scale table

The rows are `moe_q8_item`'s as they are:
- per pair slot `5K/4` bytes: int8 `x[K]`, then f32 `xs[K/32]`, then f32
  `xf[K/32]`;
- `gx_act` for gate/up (`K = dim`), `gx_dn` for down (`K = exp_dim`, written by
  `gx_swiglu`);
- the kernel reads only their int8.

The slots are grouped by 4, and each group's 4 rows are followed by its
**scale table**: for each sub-block `s`, 32 bytes with `xs`, `xf` of the
group's slots `4g`, `4g+1`, `4g+2`, `4g+3` (f32 pairs).
- A group is `4 * 5K/4 + K = 6 K` bytes.
- Slot `p`'s row starts at `(p / 4) * 6K + (p % 4) * 5K/4`.
- The table is written with the rows, from the same `xs`, `xf` bits: by
  `gx_copy_act` for gate/up, by `gx_swiglu` for down.

**Why a table.** A load instruction costs the LS unit 4 cycles per core
whatever its width (window 4: LOAD.i128, .i64 and .i32 all ran at 0.249 per
cycle per core). Reading `xs`, `xf` from the rows would take 8 loads per
sub-block for 4 tokens; the table takes 2, out of 16 in all. Putting it after
the group's rows lets the kernel reach it from the rows' pointer with an
immediate offset, which saves the registers of a third pointer.

**Padding.** Each expert's pair slots are padded to a multiple of 4:
- the padding slots get a copy of the expert's last row (and of its table
  entries);
- the kernel computes and stores all 4 slots of a group;
- `gx_swiglu` and `gx_merge` skip the padding slots;
- `gx_tab`'s first pair and pairs, and every buffer indexed by pair, count
  padded slots: at most `GX_PAIRS_MAX` + 3 per expert of a batch.

## 5. Outputs

f32, written (not added), for every slot including the padding:
- gate/up: `gx_gu[p][i]`, `2 exp_dim` per slot, the gate's first;
- down: `gx_out[p][i]`, `dim` per slot.

`p` is the slot, `i` the row of the matrix. A warp writes 256 contiguous bytes
per token (rows `64 T .. 64 T + 63`).

## 6. Dispatch

One dispatch per batch and matrix kind (gate/up, then down), launched as
`gputest`'s `hello`:
- the kernel `mm_qk.vasm`, assembled per matrix kind with `-DTYPE=q4k|q5k
  -DK=...`: `shaders.txt` builds `mm_q4k_gu` (K = 2048), `mm_q4k_dn` and
  `mm_q5k_dn` (K = 512);
- `.regs 64`, flush-to-zero mode 0: SPD word 0 = `0x00000018`;
- preloads r55 (local id; warp = id >> 4) and r57 (workgroup id): SPD word 1 =
  `0x0280`;
- workgroups of 64 threads (4 warps);
- task increment 4, Mesa's rule at `.regs 64` (1024 threads per core);
- one workgroup per entry of the work list.

**Work list** (built by the CPU with `gx_tab`): 16 bytes per **warp**, the
workgroup `g` taking entries `4g .. 4g + 3`:

| Field | Content |
|---|---|
| u32 `tile` | byte offset of the 64-row tile in the ring slot |
| u32 `slot0` | the warp's first slot, a multiple of 4 |
| u32 `slots` | 4, or 0 for the padding that fills the last workgroup |
| u32 `row0` | `64 T`, the tile's first row in the matrix |

- A warp does 4 slots of one tile; an entry with 0 slots exits at once.
- Order: by expert, then by tile, then by slot, so the warps that share a tile
  are consecutive. With 4 workgroups per task, 16 consecutive warps run on one
  core and share its L1 (§8).
- Window 5 had an entry per workgroup with up to 16 slots: 20 % of its warps
  sat idle in partly filled workgroups (§8).

**Uniforms** (FAU, 8 entries of 64 bits):

| Entry | Content |
|---|---|
| u0 | output base (`gx_gu` or `gx_out`) |
| u1 | ring slot base |
| u2 | rows base (`gx_act` or `gx_dn`, grouped as in §4) |
| u3 | work list base |
| u4 | `M` (the output row stride, in floats) `\|` number of entries `<< 32` |
| u5 | `0x0F0F0F0F \| 0x10101010 << 32` (the unpacking masks) |
| u6 | weight bytes per loop iteration: 3072 (G4K) or 3584 (G5K) |
| u7 | 64 (the rows' bytes per loop iteration) |

u6 and u7 are read as 64-bit operands. Arm's encoding of the upper word of a
64-bit uniform (widen `w1`) is reserved in Mesa's description, so the kernel
does not use it.

Everything is a plain buffer, with no resource table. The CPU writes the work
list and the rows, and cleans them from its caches before the dispatch, as
`gx_copy_act` does now.

## 7. The kernel (`mm_qk.vasm`)

Per thread: 4 rows × 4 tokens, all 64 registers:

| Registers | Use |
|---|---|
| r0-r15 | f32 accumulators (slot t, row r in `r(4t + r)`: a slot's 4 rows are one `STORE.i128`) |
| r16-r31 | int32 sums of the sub-block |
| r32-r35 | the codes of a row pair |
| r36-r51 | the int8 of a half, for the 4 slots |
| r52, r53 | the unpacked codes; the fifth bits (Q5_K) |
| r54 | the loop counter |
| r55 | the output offset `(pair0 + 4w) * M + row0` |
| r56:r57, r58:r59 | the weight pointer, the rows' pointer |
| r60-r63 | `F` of the 4 rows (Q5_K) |

During the float steps, the code and activation registers hold Sj, Mj (8) and
the 4 slots' `xs`, `xf` (8).

Per sub-block, per half:
1. `LOAD.i128` the codes of rows 0-1 (for Q5_K, first the 4 rows' `F`);
2. 4 × `LOAD.i128` (broadcast) the 16 int8 of each slot;
3. per row and code word: the low nibbles (`& 0x0F0F0F0F`), 4 `IDPADD`, the
   high nibbles (per-byte `>> 4`), 4 `IDPADD` (Q5_K: each plus its fifth bits,
   `(F << s) & 0x10101010`);
4. the same with the codes of rows 2-3, loaded now (a second wait).

Then the loads of Sj, Mj (2) and of the table (2), and the float steps of §1
per row and slot. The loop takes 2 sub-blocks per iteration (532
instructions for Q4_K, 662 for Q5_K).

Per sub-block, from the assembler's listing:

| | Q4_K | Q5_K |
|---|---|---|
| `IDPADD` | 128 | 128 |
| load instructions | 16 (codes 4, int8 8, Sj and Mj 2, table 2) | 17 (and `F`) |
| issue slots (fma / cvt / sfu / msg) | 243 (176 / 19 / 32 / 16) | 308 (176 / 51 / 64 / 17) |
| cycles per core: issue, LS | 61, 64 | 77, 68 |

## 8. Blocking and the expected rate

**Measured** (windows 3-4, GPU at 1006 MHz, L2 256 KiB):
- loads: one load instruction per 4 cycles per core at any width
  (64 B/cycle/core into registers with LOAD.i128 in L1, 47.8 in L2);
- DRAM: 15.7 GB/s;
- the 4 × 4 probe: 22.3 lanes/cycle/core in L2 (715 GOPS), 75 % of its static
  bound (max of 277 issue slots / 4 and 17 loads × 4 = 69 cycles per
  sub-block, measured 92).

**Blocking.** One expert's gate/up in G4K is `0.75 * 1024 * 2048` = 1.5 MiB
(Qwen3.6, Qwen4: dim 2048, exp_dim 512). It does not fit L2, but one 64-row
tile does: `48 K` = 96 KiB at K = 2048, and 24 KiB for down (K = 512).
- The workgroups of one tile cover all of its expert's slots: 2 for
  t ≈ 28 slots, 4 for 64.
- In the work-list order they are consecutive, so Mesa's task increment of 4
  puts them in one task, on one core, running together.
- So the tile's records come from DRAM once: the first warp to reach a record
  misses, and the other warps of the core hit L1 or L2 within a few records.
- The cores work on different tiles, so DRAM sees each expert's weights once
  per dispatch. Its slots' rows (t × 2.5 KiB) stay in L2 across its tiles.

**Rate.**
- In L2: max(61, 64) = 64 cycles per sub-block, which at the probe's 75 %
  becomes about 85 cycles. 128 × 16 lanes / 85 = 24 lanes/cycle/core: about
  0.77 TOPS at 1 GHz.
- Q5_K adds 32 SFU and 32 CVT operations and one load per sub-block (77 issue
  cycles): about 0.64 TOPS.
- DRAM is not the limit at t ≈ 28: `2 t / 0.75` = 75 operations per weight
  byte, times 15.7 GB/s, gives 1.17 TOPS.

**Measured** (windows 5 and 6: 16 experts of Qwen4's shapes, 429 pairs in 448
slots, at 1000 MHz; every output the CPU kernels' bits):

| Case | Window 5: a workgroup per tile | Window 6: an entry per warp |
|---|---|---|
| gate/up Q4_K, 1024 × 2048 | 3.005 ms, 0.599 TOPS, 105 cycles | 2.391 ms, **0.753 TOPS**, 83 cycles |
| down Q4_K, 2048 × 512 | 1.525 ms, 0.590 TOPS, 106 cycles | 1.230 ms, **0.731 TOPS**, 86 cycles |
| down Q5_K, 2048 × 512 | 1.864 ms, 0.483 TOPS, 130 cycles | 1.505 ms, **0.598 TOPS**, 105 cycles |

TOPS count the pairs; cycles are a core's per active warp and sub-block.

- Window 5 sat at the model's low end. The workgroups held 4 warps for up to
  16 slots, so with 20-36 pairs per expert only 80 % of the warps had work.
  Per active warp the kernel ran at the probe's efficiency: 85 / 0.8 = 106
  cycles (Q4_K), 103 / 0.8 = 129 (Q5_K).
- One warp alone takes about 2,800 cycles per sub-block (the small cases): 243
  instructions at a warp's issue interval of about 8.4 cycles, plus five waits
  for loads. So a core needs more than 40 busy warps, and the per-tile
  workgroups left it about 51 of its 64.
- Entries per warp remove the idle warps: 1.24-1.26 times faster, at the
  model's high end (85 and 103 cycles).
- Loading the codes of rows 2-3 with those of rows 0-1 (Q4_K, one wait per
  half instead of two) measured 2-3 % slower, so the kernel does not do it.

**Feeding.** For an expert of Qwen3.6 at t ≈ 28:
- source 1.69 MiB in Q4_K, 2.25 MiB in G4K;
- the GPU needs `28 * 2 * (1024 * 2048 + 2048 * 512)` = 176 M operations,
  0.24 ms at window 6's rates (0.75 TOPS for gate/up, 0.73 for Q4_K down);
- the copy and repack thread needs about that long on an A76 (9-11 GB/s of
  source plus the repack), and 3 times as long on an A55.

So:
- the thread should run on an A76;
- at t ≈ 28 the copy is about as slow as the GPU;
- the GPU pays off from a few tens of slots per expert;
- if the copy becomes the limit, the header-decoding variant of §10 writes
  16-22 % fewer bytes for 8-10 % more GPU time.

**Clock.** The governor takes about 0.27 s of continuous load to go from
300 MHz to 1 GHz (window 3). A prompt that starts the GPU cold loses about
0.18 s; a short dummy dispatch at the start of the prompt (during the first
layer's attention) hides it.

**Against the CPU.**
- The GPU's measured rate is 0.75 TOPS for Q4_K gate/up, 0.73 for Q4_K down
  and 0.60 for Q5_K down (window 6). That is 1.6-2.1 times the CPU kernels'
  0.366.
- With the share balanced, CPU and GPU would do the expert matmuls of a long
  prompt about 2-2.5 times faster than the CPU alone.

## 9. Validation

`scripts/valhall_qk.py` checks the whole chain offline:
- random asm Q4_K / Q5_K rows;
- the CPU repack of them (a model of `repack_q4k_4x4`, `repack_q5k_4x4`);
- the G4K / G5K tiles made from that repack (decoded back to the same codes);
- activations quantized as `quantize_core` does;
- a NumPy reference of §1, with an exactly rounded f32 FMA (the emulator's
  `fma32`);
- `mm_qk` in the emulator on a batch (rows, tables, padding, work list),
  compared with the reference bit for bit.

Bit-identical so far:
- Q4_K: K = 256, 512, 2048; M = 64-192; 1-4 experts of 1-33 slots;
- Q5_K: K = 256, 512, 1024; the same shapes;
- `scripts/valhall_test.py` runs the three built variants this way;
- the Mesa cross-check passes on all their instructions.

On the board: the engine's logits with and without `--gpu`.

## 10. Alternatives not taken

- **Decode the headers on the GPU** instead of storing the Sj, Mj records. Per
  row and sub-block, the tile would hold sc and m as bytes; `d`, `dmin` would
  come per iteration.
  - The GPU forms Sj, Mj as the CPU does (2 byte extracts, 2 U32_TO_F32,
    2 F16_TO_F32, 2 multiplications per row): bit-exact, about 32 more issue
    slots per sub-block (Q4_K 243 → 275, Q5_K 308 → 340), and one load fewer
    (2 per iteration instead of 4).
  - At Qwen4's shapes that is about +8 % GPU time for Q4_K and +10 % for Q5_K.
  - Written bytes per expert (gate/up Q4_K + down Q5_K) fall from 2.49 MB to
    2.10 MB (`d`, `dmin` per iteration), or 1.95 MB if a loop iteration
    covered a whole super-block. With the 1.90 MB read, the copy moves 9-12 %
    fewer bytes.
  - Estimate at t ≈ 28 (window 6): the GPU takes about 0.24 ms per expert, the copy about 0.22 ms on an A76 at memcpy speed plus
    the repack's arithmetic.
    - On an A76 the two balance, and the variant is a wash.
    - With the copier about 3 times slower (an A55), it saves 10-13 % of the
      time per expert.
  - A second copy thread, or an A76, does more for feeding. So the variant
    waits for the measured repack speed: build it if the copy takes more than
    about 1.25 times the GPU's time per expert.
- **Read the CPU repack as it is** (no repack, possibly a zero-copy import):
  - a lane's loads touch 16 cache lines (16 cycles each, as for the native
    layout of window 3);
  - both sub-blocks of a pair are live at once, so 4 rows × 2 tokens at most;
  - about 0.45 TOPS.

## 11. Test mode: `gputest kq` (proposal)

A generic mode to run one kernel alone on files, before the engine
integration:

```
gputest [--dev PATH] kq SHADER.bin wgs=N fau=E0,E1,... [key=value ...]
```

| Key | Meaning |
|---|---|
| `SHADER.bin` | raw instruction words, as for `hello` |
| `wgs=N` | workgroups along x (the jobs of RUN_COMPUTE) |
| `wg=W` | threads per workgroup along x (default 64) |
| `regs=32\|64` | the SPD's register allocation (default 64); flush-to-zero mode 0, no NaN/Inf suppression: word 0 = `0x00000018` (64) or `0x80000018` (32) |
| `preload=MASK` | SPD word 1 (default `0x0280`: r55, r57) |
| `task=K` | task increment, 0 = Mesa's rule (default 0) |
| `in0=FILE` .. `in3=FILE` | input buffers, each the file's bytes at a page-aligned GPU address; written once before the first dispatch and cleaned from the CPU's caches; read-only for the GPU |
| `out=BYTES` | the output buffer, filled with 0xDEADBEEF before the first dispatch and followed by 64 guard words that must stay untouched |
| `fau=E0,E1,...` | the FAU entries, 64 bits each, at most 16 |
| `expect=FILE` | compared word by word with the output after the last dispatch |
| `save=PATH` | the output bytes, written after the last dispatch |
| `repeat=R` | as for `hello`: R dispatches, "run K:" lines, the GPU's timestamps and cycles per dispatch, devfreq before and after |

**FAU entries.** Each `E` is one of:
- `out`;
- `inK` (the GPU address of that buffer);
- `inK+OFF` (plus a byte offset);
- a 64-bit number (`0x...` or decimal).

**Expect check.** On a match it prints `kq: output matches FILE (N words)`.
Otherwise `kq: D of N words differ`, then up to 8 lines `word I: got 0x...
expected 0x...`, and exit status 1. The guard words are checked as for
`hello`.

**Memory.** Inputs, output and the fixed buffers must stay within 64 MiB, as
for `hello`.

For `mm_qk`, with the files of `scripts/valhall_qk.py --write CASE`
(`CASE.txt` holds `entries`, `out_bytes`, `u4`, `u6`):

```
gputest kq mm_q4k_gu.bin wgs=ENTRIES wg=64 regs=64 preload=0x0280 task=4 repeat=R \
    in0=CASE.slot in1=CASE.rows in2=CASE.work out=OUT_BYTES expect=CASE.expect \
    fau=out,in0,in1,in2,U4,0x101010100f0f0f0f,U6,64
```

`CASE.expect` holds the CPU kernels' bits for every slot, the padding
included.

