# GPU expert kernels: interface

This is the contract between the GPU kernels for the prompt's mixture-of-experts
matmuls (Q4_K or IQ4_XS gate/up, Q4_K or Q5_K down) and the engine code that
feeds them (`aarch64/gpux.s`: weight ring, activation rows, dispatches). The
kernels' aim is to give **the same bits as the CPU's batch kernels**
(`matmul_q4k_4x4b_*`, `matmul_q5k_4x4b_*` in `aarch64/matmulq4.s`,
`matmul_iq4xs_4x4b_*` in `aarch64/matmuliq.s`: §14), so a layer's output does
not depend on which experts ran on the GPU. Two more pieces keep a batch on the GPU
from gate/up to the outputs: SwiGLU with its int8 quantization between the two
matmuls (`swq8`, §12, the bytes of the CPU's `silu_mul` and `quantize_core`) and
a form of the matmul that writes each slot's output row where a table says, such
as `buf_my[t][j]` (§13). Outside the experts, `mvb` (§15) multiplies BF16 weight
rows by f32 activation rows with the bits of `moe_dot4_a16` and `moe_dot4_bf16`:
the router's logits and PLE's key and value projections. `aqk` (§16) computes the
prompt attention's scores q · K with the bits of `ap_scores` and `ap_scores4`.
`dnh` (§17) runs Gated DeltaNet's heads of a prompt pass with the bits of `dn_head_core`.
`asc` and `avl` (§19) are the scores and the sums over V of its half-precision attention,
with the bits of `ah_tiles` and `ah_vals`.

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
  (`gx_swiglu`, or `swq8` on the GPU: §12).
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
  `gx_swiglu`, or by `swq8`: §12);
- the kernel reads only their int8.

The slots are grouped by 4, and each group's 4 rows are followed by its
**scale table**: for each sub-block `s`, 32 bytes with `xs`, `xf` of the
group's slots `4g`, `4g+1`, `4g+2`, `4g+3` (f32 pairs).
- A group is `4 * 5K/4 + K = 6 K` bytes.
- Slot `p`'s row starts at `(p / 4) * 6K + (p % 4) * 5K/4`.
- The table is written with the rows, from the same `xs`, `xf` bits: by
  `gx_copy_act` for gate/up, by `gx_swiglu` or `swq8` for down.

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
- `gx_swiglu` and `gx_merge` skip the padding slots; `swq8` does them too (their
  gate/up outputs are copies, so their rows come out as copies);
- `gx_tab`'s first pair and pairs, and every buffer indexed by pair, count
  padded slots: at most `GX_PAIRS_MAX` + 3 per expert of a batch.

## 5. Outputs

f32, written (not added), for every slot including the padding:
- gate/up: `gx_gu[p][i]`, `2 exp_dim` per slot, the gate's first;
- down: `gx_out[p][i]`, `dim` per slot.

`p` is the slot, `i` the row of the matrix. A warp writes 256 contiguous bytes
per token (rows `64 T .. 64 T + 63`). The scatter form (§13) writes slot `p`'s
row to row `rowtab[p]` of the output instead.

## 6. Dispatch

One dispatch per batch and matrix kind (gate/up, then down), launched as
`gputest`'s `hello`:
- the kernel `mm_qk.vasm`, assembled per matrix kind with `-DTYPE=q4k|q5k|iq4
  -DK=...`: `shaders.txt` builds `mm_q4k_gu` (K = 2048), `mm_q4k_dn` and
  `mm_q5k_dn` (K = 512), the scatter forms `mm_q4k_dn_sc`, `mm_q5k_dn_sc`
  (`-DOUT=scatter`, §13), and `mm_iq4_gu` (K = 2048, IQ4_XS gate/up on G8
  tiles, §14);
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

The scatter form adds u8, its row table (§13). `mm_iq4_gu` reads neither u5
nor u6 (§14), so its dispatch can pass `mm_q4k_gu`'s table as it is.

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
- the scatter forms (`--scatter`): each pair at its own row of a larger output,
  the padding slots at their expert's last pair's row, the other rows untouched;
- `scripts/valhall_test.py` runs the built variants this way;
- the Mesa cross-check passes on all their instructions.

IQ4_XS (`--type iq4`, §14) adds the model of `repack_iq4xs_4x4`, G8 and the
IQ4_XS batch kernel, with edge values (`--extreme`).

`scripts/valhall_swq8.py` checks `swq8` the same way (§12).

On the board: every kernel's output against the CPU's bits with `gputest kq`
(windows 5-7), and the engine's logits with and without `--gpu`.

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

## 11. Test mode: `gputest kq`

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
| `in0=FILE` .. `in7=FILE` | input buffers, each the file's bytes at a page-aligned GPU address; written once before the first dispatch and cleaned from the CPU's caches; read-only for the GPU |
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
(`CASE.txt` holds `wgs` (a quarter of the work list's entries), `out_bytes`,
`u4`, `u6` and the whole `fau` list):

```
gputest kq mm_q4k_gu.bin wgs=WGS wg=64 regs=64 preload=0x0280 task=4 repeat=R \
    in0=CASE.slot in1=CASE.rows in2=CASE.work out=OUT_BYTES expect=CASE.expect \
    fau=out,in0,in1,in2,U4,0x101010100f0f0f0f,U6,64
```

`CASE.expect` holds the CPU kernels' bits for every slot, the padding
included.

`mm_iq4_gu` (§14), with `valhall_qk.py --type iq4 --write CASE`, takes the same
command with its own binary; `CASE.txt` gives U6 = 3072, `mm_q4k_gu`'s value,
which it does not read.

The scatter form (§13), with `valhall_qk.py --scatter --write CASE`: the row
table is `CASE.rowtab` (in3, u8), and `CASE.expect` is the larger output, with
0xDEADBEEF in the rows that no pair has:

```
gputest kq mm_q4k_dn_sc.bin wgs=WGS wg=64 regs=64 preload=0x0280 task=4 repeat=R \
    in0=CASE.slot in1=CASE.rows in2=CASE.work in3=CASE.rowtab out=OUT_BYTES \
    expect=CASE.expect fau=out,in0,in1,in2,U4,0x101010100f0f0f0f,U6,64,in3
```

`swq8` (§12), with `scripts/valhall_swq8.py --write CASE` (`CASE.in`: the
gate/up outputs; `CASE.txt` holds `wgs`, `out_bytes` and the `fau` list):

```
gputest kq swq8.bin wgs=WGS wg=64 regs=64 preload=0x1000 task=0 repeat=R \
    in0=CASE.in out=OUT_BYTES expect=CASE.expect fau=in0,out,SLOTS,U3,...,U15
```

`mvb` (§15), with `scripts/valhall_mvb.py --write CASE` (`CASE.tiles`, `CASE.x`,
`CASE.work`; `CASE.txt` holds `wgs`, `out_bytes`, `xstride`, `u5` and the `fau` list):

```
gputest kq mvb_k2048.bin wgs=WGS wg=64 regs=64 preload=0x0280 task=4 repeat=R \
    in0=CASE.tiles in1=CASE.x in2=CASE.work out=OUT_BYTES expect=CASE.expect \
    fau=out,in0,in1,XSTRIDE,in2,U5
```

`aqk` (§16), with `scripts/valhall_aqk.py --write CASE` (`CASE.qmix`, `CASE.krows`, `CASE.work`;
`CASE.txt` holds `wgs`, `out_bytes`, `u4`, `u5` and the `fau` list):

```
gputest kq aqk_d256.bin wgs=WGS wg=64 regs=64 preload=0x0280 task=4 repeat=R \
    in0=CASE.qmix in1=CASE.krows in2=CASE.work out=OUT_BYTES expect=CASE.expect \
    fau=out,in0,in1,in2,U4,U5
```


## 12. SwiGLU and its quantization (`swq8.vasm`)

Between gate/up and down, the CPU (`gx_swiglu`) takes each slot `p` and each of
its `E = exp_dim` values, gate `g = gu[p][i]` and up `u = gu[p][E + i]`, through
`silu_mul` (`aarch64/math.s`, with `EXP1` of `constants.s`):

```
a   = -|g|;  m = (a >= exp_lo)                       exp_lo = -87.33654
a   = min(max(a, exp_lo), exp_hi)
k   = frintn(fmul(a, log2e));  ki = fcvtzs(k)
a   = fmls(a, k, ln2_hi);  a = fmls(a, k, ln2_lo)
p   = c5 + c6 a;  q = c4 + p a;  p = c3 + q a          fmla, one rounding each
q   = 0.5 + p a;  p = 1 + q a;  q = 1 + p a
e   = fmul(q, 2^ki), or 0 where not m                  exp(-|g|)
num = g < 0 ? e : 1
v   = fmul(fdiv(fmul(num, g), e + 1), u)
```

and then `quantize_core` (`aarch64/matmul.s`) per block of 32 values:

```
amax = max |v|;  xs = fmul(amax, f32(1/127))
inv  = amax > 0 ? fdiv(127, amax) : 0                  +inf when 127 / amax overflows
q    = max(sat8(fcvtns(fmul(v, inv))), -127)           fcvtns: NaN -> 0
xf   = fmul(scvtf(sum of q), xs)
```

into the slot's row of the grouped rows (§4 with `K = E`) and its table entries.

**The GPU gives the same bits.** Step by step:

| CPU | GPU |
|---|---|
| `fmul`, `fmla`, `fmls` | `FMA.f32` (a product: `-0.0` as the addend; `fmls`: a negated operand) |
| the clamp of `a` | left out: below the limit it changes nothing, and past it the result is masked |
| the mask `a >= exp_lo` | the bits of \|g\| above `0x42AEAC50` (87.33654), an unsigned compare, give `e = 0` |
| `frintn`, `fcvtzs` | `F32_TO_S32` (round mode 0: to nearest even), and `S32_TO_F32` back (exact) |
| `2^ki` | `(ki + 127) << 23` |
| `cmlt`, `bsl` for `num` | `CSEL.s32.lt` on the bits of g: -0 selects e too, which is exp(0) = 1, the CPU's 1 |
| `fadd e, 1` | `FADD.f32` |
| `fdiv` | Valhall has no fp32 divide: the FMA recipe below, correctly rounded, so the same bits |
| `fabs`, `fmaxv` | an unsigned max of the bits with the sign cleared |
| `fdiv(127, amax)` | the same recipe on amax's mantissa `m` in [1, 2), the exponent by integer adds; +inf where the CPU's quotient overflows (amax below 3.73e-37, just under 2^-121, or subnormal), 0 for amax = 0 |
| `fcvtns`, `sqxtn` twice, `smax -127` | `F32_TO_S32` (to nearest even), then a clamp to [-127, 127] |
| `scvtf` of the sum | `IADD`, then `S32_TO_F32` (exact) |

**Division.** `fdiv(a, b)` with `b = 1 + e` in [1, 2], or `b = m`:

```
y  = 24/17 - 8/17 b                                  relative error below 1/17
y  = y + y (1 - b y)                                 4 times, in FMAs
y  = 0x3F000001 if b = 0x3FFFFFFF (2 - 2^-23)        the one b Newton misses
q0 = a y;  r = a - b q0 (exact);  q = q0 + r y       Markstein's correction
```

- Over all 2^23 + 1 values of b in [1, 2], 4 Newton steps give the correctly
  rounded 1/b except at b = 2 - 2^-23. There 1/b lies 2^-49 above the midpoint
  between 0.5 and the next float, so Newton stays at 0.5, and a numerator that
  is a power of two came out one ulp low (in silu: g = 2^-23 and
  -(2^-23 + 2^-46), whose 1 + e is that b). One `CSEL` sets that y.
- With y = RN(1/b), Markstein's correction gives the correctly rounded
  quotient for every numerator whose residual `a - b q0` is exact, which holds
  for |a| >= 2^-102. Checked as well: every b with two random a (16.8 M pairs);
  25 M pairs whose quotient lies next to a midpoint between two floats; every
  significand of a for b = 2 - 2^-23; `127 / m` for every m in [1, 2).
- Numerators below 2^-100 are scaled by 2^100 first and the quotient by
  2^-100 after. That product does not round twice: such quotients need
  |g| < 2^-125, where e = 1 and b = 2.
- A zero numerator keeps its sign (the quotient is the numerator).

`silu(g) * up` by these steps against the CPU's, bit-identical: 63 M pairs
(normal, the tiny range -90..-60, any bits, subnormal, around ±87.3365) and
every float g with 2^-27 <= |g| < 2^-21 (100 M, around the b above).

**Assumed of the hardware, and checked on the board by window 7's small
cases.**
- `F32_TO_S32` rounds to nearest even (Mesa: round mode 0 is `rte`) and, like
  `fcvtns`, saturates, with NaN giving 0. Only degenerate blocks (0 < amax <
  3.73e-37, where inv = +inf: a nonzero value becomes ±127, a zero becomes NaN,
  then 0) depend on the saturation and the NaN rule. If the board disagrees,
  two `CSEL`s per value (on the bits of `v * inv`) remove the dependence.
- Subnormals are kept (flush-to-zero mode 0), as on the CPU (`FPCR.FZ` clear).

**Layout.** One thread per slot and block of 32 values.
- Thread `t` does block `b = t & (B - 1)` of slot `p = t >> log2 B`, where `B`
  is `E/32` rounded up to a power of two (16 at E = 512, 32 at E = 768).
- A thread past the last block (when `E/32` is not a power of two) or past the
  last slot does that last one again and stores the same bytes.
- It reads its 128 bytes of gate and of up one 64-byte line at a time (4
  `LOAD.i128` back to back), so each line is read once.
- It writes the block's 32 int8 (two `STORE.i128`), xs and xf in the row, and the
  block's (xs, xf) entry for its slot in the group's table.

Every byte of the grouped rows is written, the padding slots' included.

**Launch.** Assembled with `-DE=exp_dim` (a multiple of 256); `shaders.txt`
builds `swq8` with E = 512.
- `.regs 64`, flush-to-zero mode 0: SPD word 0 = `0x00000018`;
- preload r60 (global id x): word 1 = `0x1000`;
- workgroups of 64 threads, `ceil(slots * B / 64)` of them; task increment by
  Mesa's rule.

| Entry | Content |
|---|---|
| u0 | the gate/up outputs of the batch (`gx_gu`: f32 `[slots][2E]`, the gate's first) |
| u1 | the grouped rows (`gx_dn`, §4 with K = E): `slots / 4 * 6E` bytes |
| u2 | `slots` (a multiple of 4) |
| u3 | 87.33654's bits \| log2e `<< 32`: `0x3fb8aa3b42aeac50` |
| u4 | ln2_hi \| ln2_lo: `0xb95e80833f318000` |
| u5 | c6 \| c5: `0x3c0888893ab60b61` |
| u6 | c4 \| c3: `0x3e2aaaab3d2aaaab` |
| u7 | 8/17 \| 24/17: `0x3fb4b4b53ef0f0f1` |
| u8 | 0.5 \| f32(1/127): `0x3c0102043f000000` |
| u9 | 127.0 \| 2^100: `0x7180000042fe0000` |
| u10 | 2^-100 \| the same bits: `0x0d8000000d800000` |
| u11 | 0xFF \| +inf: `0x7f800000000000ff` |
| u12 | 0x007FFFFF: `0x00000000007fffff` |
| u13 | 127 \| -127: `0xffffff810000007f` |
| u14 | 0xFF00 \| 0xFF0000: `0x00ff00000000ff00` |
| u15 | 0x3FFFFFFF \| 0x3F000001: `0x3f0000013fffffff` |

The constants are the CPU's (`expf_consts`, `q8_consts`) and those of the
division; `valhall_swq8.fau(slots)` gives u2-u15. With 16 entries the FAU is
full (`gputest kq` takes at most 16).

**In the engine.** One submission per batch: gate/up, then `swq8`, then down.
- Between two of them: WAIT for the RUN_COMPUTE before, then the caches cleaned
  and invalidated as in step 2 of the command stream (`GPU-DESIGN.md`).
  `swq8` must not read an earlier batch's `gx_gu` lines from a shader core's
  cache, and down must see `swq8`'s rows.
- The GPU thread then waits once per batch, and SwiGLU leaves the CPU
  (`gx_kswiglu`): no core touches `gx_gu` at all.

**Cost.** At E = 512 a warp is one slot.
- From the listing: 1,603 issue cycles per warp (910 FMA, 496 CVT, 176 SFU, 21
  messages). That is 401 core cycles at the full rate, about 534 at the 75 %
  the probes reached.
- The 16 loads touch 16 lines each, about 256 LS cycles, under that bound.
- DRAM: 8E bytes read and 1.5E written per slot (4 KiB and 768 B at E = 512).

At 1 GHz and 15.7 GB/s:

| Case | Slots | Compute | DRAM | Expected |
|---|---|---|---|---|
| window 6's gate/up outputs | 448 | 60 µs | 139 µs | 0.14 ms |
| a batch | 1,024 | 137 µs | 317 µs | 0.32 ms |
| a layer of the 886-token prompt, half of it on the GPU | about 3,600 | 0.48 ms | 1.1 ms | 1.1 ms |

So the kernel is DRAM-bound, at about 0.3 µs per slot.

**Not fused into `mm_q4k_gu`.** At its end a thread has 39 free registers,
enough for the arithmetic, but it does not hold the data:
- a warp holds 64 consecutive rows of one matrix (gate or up) for 4 slots, but
  a SwiGLU value needs gate row i and up row E + i, which are in different
  tiles, so in different warps;
- the quantization needs the max and the sum over 32 consecutive rows, which
  are 8 lanes.

Fusing would need:
- gate/up tiles that interleave 32 gate and 32 up rows (a change to the
  engine's tile maker and work list);
- a lane exchange (CLPER, at the SFU's quarter rate) and 8-lane reductions for
  the max and the sum;
- the kernel writing int8 rows instead of f32.

It would save the f32 gate/up round trip: 4 KiB per slot written and read
again, whose reading is most of the separate kernel's 1.1 ms per layer at
that prompt. But the SwiGLU work moves into gate/up rather than going away:
8 values per lane and tile plus the lane exchanges, about 3.5 % more work
there, which is 1.5-2 ms per layer. So the separate kernel stays; fusing is
worth another look only if DRAM becomes the limit.

## 13. Scatter output (`-DOUT=scatter`)

`mm_qk.vasm` with `-DOUT=scatter` (`mm_q4k_dn_sc`, `mm_q5k_dn_sc`) writes slot
`p`'s output row to row `rowtab[p]` of the output: `out + (rowtab[p] * M + i) *
4`. The contiguous form (the default, `-DOUT=slots`) is unchanged, and so are
its builds.

| Entry | Content |
|---|---|
| u0 | the output base, for the engine `buf_my` (rows of `dim` f32: M = dim) |
| u1-u7 | as in §6 |
| u8 | the row table: a u32 per slot of the dispatch, indexed as the slots of the work list, 16-byte aligned |

- For the engine, `rowtab[p] = t * n_used + j` of the slot's pair `(t, j)`,
  relative to the `buf_my` passed as u0 (`q35_shift` moves the base, not the
  table).
- A padding slot gets the row of its expert's last pair. Its output has that
  pair's bits and the same warp writes both, so the row gets the same bytes
  twice.
- Rows that no slot names are not touched.

The warp loads its 4 slots' entries with one `LOAD.i128` (slot0 is a multiple
of 4). It stores each slot's 4 rows at `out + 16 * (rowtab[p] * M/4 + row0/4 +
lane)`.
- A 32-bit offset in 16-byte units reaches 64 GiB: rowtab below 8 Mi rows at
  M = 2048.
- r55 keeps `p0 << 16 | row0 / 64` through the loop: fewer than 65,536 slots
  per dispatch, M below 4 Mi rows.

Cost: 12 more instructions per warp and tile, outside the loop (the program
grows from 532 to 544 instructions; a warp runs about 4,000 per tile at
K = 512, so +0.3 %), and the same stores: the contiguous form's time.

**Caches, with `buf_my` in CPU-cached GPU memory.** Unlike `gx_out`, `buf_my`
is also written by CPUs: the rows of the CPU's pairs.
- Before the dispatch, no CPU cache may hold a dirty line of a row that the GPU
  writes. A row of this layer's GPU pairs may have been a CPU pair's row in an
  earlier layer, written by a CPU and still dirty; evicted after the GPU's
  store, it would bring the old bytes back. So either the cores clean the
  `buf_my` rows they write (DC CVAC, as for memory the GPU reads), or the rows
  of the GPU's pairs are cleaned before the dispatch.
- After the wait, DC CIVAC over those rows before `moe_acc_item` reads them, as
  for `gx_out` now; with no dirty line left, that only drops stale ones.
- A row is `dim * 4` bytes (8 KiB), so rows of CPU and GPU pairs never share a
  cache line.

Then `gx_merge_item` and its copies go (`gx_scatter`).

## 14. IQ4_XS gate/up: the G8 layout (`-DTYPE=iq4`)

Qwen4-35B-A3B's first 8 MoE layers have IQ4_XS gate/up experts; down is Q5_K
in all 40 layers. `mm_qk.vasm` with `-DTYPE=iq4` (`mm_iq4_gu`, K = dim) runs
those gate/up matrices from an int8 tile layout, G8, with the CPU's bits. Their
down matrices take the G5K path as before (`mm_q5k_dn`).

**What the CPU computes** (`matmul_iq4xs_4x4b_*` in `aarch64/matmuliq.s`). Per
pair `p` and row `i`, from `acc = +0.0`, through the sub-blocks `s = 0, 1, ...`
in this order:

```
Sj   = fmul(f32(sc[i][s]), f32(d[i][s / 8]))      IQ4X_S2: sxtl and scvtf of sc, fcvtl of d
isum = sum over k in sub-block s of kv[q[i][k]] * x[p][k]      int32, exact (TBL, then SDOT)
t    = fmul(Sj, xs[p][s])
acc  = fma(f32(isum), t, acc)                       fmla
out[p][i] = acc
```

- `kv` is the IQ4_NL grid {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13,
  25, 38, 53, 69, 89, 113} (`iq4_kv`); `sc = ls - 32` is a signed 6-bit scale
  (-32..31).
- There is no minimum term, so `xf` is not read.
- `|isum| <= 32 * 127 * 127 = 516,128 < 2^24`, so `S32_TO_F32` is exact. `Sj`
  is exact too (at most 5 + 11 significant bits), but the tile maker forms it
  with the CPU's `fmul` anyway.
- The rules of §1 hold: `FMA.f32 a, b, -0.0` for `fmul`, `FMA.f32` for
  `fmla`, subnormals kept, round to nearest even. The A76 forms
  (`matmul_iq4xs_4x4b_u*`) and the GEMV take the same steps in the same order.

**G8** (gate/up only). Tiles of 64 rows (`M % 64 == 0`, otherwise the expert
stays on the CPU); lane `L` owns rows `64 T + 4 L .. 64 T + 4 L + 3`, the CPU
repack's 4-row group `16 T + L`, as in G4K. A tile is `K/32` records of 2304
bytes in increasing `s`: `72 K` bytes a tile, `1.125 M K` bytes a matrix (9 bits
per weight against IQ4_XS's 4.5 in the asm rows). A record holds 9 chunks of
256 bytes, lane `L`'s 16 bytes at `+ 16 L` of each:

| Offset | Lane `L`'s 16 bytes |
|---|---|
| `+256 (4h + r)`, h = 0, 1; r = 0..3 | the int8 `kv[q]` of row `4L + r`, `k = 32 s + 16 h .. + 15`, in k order |
| +2048 | f32 `Sj` of rows `4L .. 4L+3` |

So half `h` of row `r` is one 16-byte load. Its 4 words meet the 4 words of
that half's activations as they lie (int8, contiguous per slot, as for Q4_K):
the int8 weights go to `IDPADD` as they are, with no unpack.

**Making it from the CPU repack** (`repack_iq4xs_4x4`; the engine's
`gx_tiles8`). Per 4-row group and super-block, 576 source bytes:
- a 64-byte header: `sc_j` of rows 0..3 as signed bytes `[j][r]` (`j < 4`,
  then `j >= 4`), fp16 `d` of rows 0..3, zeros;
- the 4 rows' codes as `repack_q4k_4x4` lays them (§2): sub-block `2g` is the
  low nibbles of pair `g`, `2g + 1` the high ones.

They give 8 records' lane pieces (1152 bytes):
- per sub-block, the 4 rows' 32 codes looked up in `kv` (`TBL`), 16 bytes per
  row and half;
- `Sj` of the 4 rows by `IQ4X_S2`'s steps (`sxtl`, `scvtf`, `fcvtl`, `fmul`).

`scripts/valhall_qk.py` models it (`cpu_repack_iq4`, `gpu_tiles_iq4`; and
`tile_values_iq4` reads a tile back). Per expert of Qwen4 (1024 × 2048), the
tile maker reads 1.125 MiB of repack and writes 2.25 MiB of G8 (G4K: 1.5 MiB).

**The kernel's interface is `mm_q4k_gu`'s** (§4-§6): the same buffers, work
list (`.meta work warp`), dispatch, 4 rows × 4 slots per thread, inputs,
outputs and padding. Two differences:
- the metadata says `type iq4` and `record 2304`;
- u5 and u6 are not read. There is nothing to unpack, and the weight step (2
  records, 4608 bytes) is the program's own constant (r52). So a dispatch can
  pass `mm_q4k_gu`'s FAU as it is.

**The kernel.** Per sub-block, per half:
1. `LOAD.i128` row 0's 16 int8 (r32-r35), the 16 int8 of each of the 4 slots
   (broadcast, r36-r51) and row 1's 16 int8 (r60-r63); wait for the first two.
2. Row 0: 16 `IDPADD` (4 words × 4 slots); the last one waits for row 1.
3. Row 2 into r32-r35, then row 1's 16 `IDPADD` (the last waits for row 2).
   Row 3 into r60-r63, then row 2's (the last waits for row 3), then row 3's.
   In half 1, `Sj` goes into r32-r35 before row 3's `IDPADD`.

Then the 2 loads of the scale table (only `xs` is used) and, per row and
slot, `S32_TO_F32`, `t = FMA(Sj, xs, -0.0)` and `acc = FMA(f32(isum), t, acc)`.
Two sub-blocks per iteration; the program has 443 instructions (3,584 bytes).

Registers: those of §7, except
- r32-r35 and r60-r63 hold a row's 16 int8 (rows 0, 2 and rows 1, 3), then
  r32-r35 holds `Sj`;
- r52 holds the weight step;
- there is no `Mj`.

That is 63 of the 64 registers, so the occupancy is `mm_q4k_gu`'s (1024 threads
per core).

Per sub-block, from the assembler's listings:

| | `mm_q4k_gu` | `mm_iq4_gu` |
|---|---|---|
| `IDPADD` | 128 | 128 |
| load instructions | 16 (codes 4, int8 8, Sj and Mj 2, table 2) | 19 (weights 8, int8 8, Sj 1, table 2) |
| issue slots (fma / cvt / sfu / msg) | 243 (176 / 19 / 32 / 16) | 198 (160 / 19 / 0 / 19) |
| cycles per core: issue, LS | 61, 64 | 50, 76 |
| waits | 5 | 9 |

**Measured on the board** (GPU window 8, `gputest kq`, the GPU at about 1000
MHz): every output of the three cases was the CPU's bits word for word, the
edge case's 94 subnormal words included. Window 6's shapes (16 experts, 429
pairs in 448 slots, 1024 × 2048): `mm_iq4_gu` 2.517 ms and, run again, 2.561 ms,
that is **0.715 and 0.703 TOPS**; `mm_q4k_gu` on its own case in the same window
2.393 ms (0.752 TOPS, as in window 6). So the int8 weights cost about 5-7%
against Q4_K, less than the estimates below.

**Expected rate.** These estimates were made before the board ran it.
- Without the nibble unpack the issue slots fall by 45 per sub-block. But the
  int8 weights take twice the loads (8 instead of 4), and LS rises from 64 to
  76 cycles per sub-block. So the kernel is bound by the loads, not the issue.
- At `mm_q4k_gu`'s measured ratio of time to static bound (83 / 64 = 1.30,
  window 6), 76 cycles become about 99 per active warp and sub-block:
  0.753 × 83 / 99 = about **0.63 TOPS**. `valhall_qk.py`'s model (the bound
  over 75 %) gives 101 cycles, 0.62 TOPS.
- Weights from L2 rather than L1 (47.8 bytes per cycle instead of 64) make the
  9 coalesced loads 48 cycles instead of 36, the bound 88. Q4_K's bound by
  that count is 72, which it reached at 87 %; at 87 % the 88 give about 101
  cycles, so the estimate holds.
- If a kernel bound by the loads alone ran nearer its bound (the issue has a
  third to spare), the rate could reach about 0.70 TOPS (85 %).
- DRAM: G8 is 1.125 bytes per weight. At t ≈ 27 slots per expert that is
  `2 t / 1.125` = 48 operations per byte, times 15.7 GB/s: 0.75 TOPS. This is
  close to the compute rate, so DRAM may slow the dispatch further (on window
  6's case 2.4 ms of DRAM against 2.9 ms of compute).
- A tile is 144 KiB at K = 2048 (G4K: 96 KiB). As in §8, its weights come
  from DRAM once only while the warps that share it stay within a few records
  of each other; the records are 1.5 times larger, so L1 and L2 hold fewer.

So on window 6's case (16 experts, 429 pairs in 448 slots, 1024 × 2048), the
estimate was about 2.9 ms at 1000 MHz (2.6-3.3 ms), against `mm_q4k_gu`'s
measured 2.391 ms; the board took 2.52-2.56 ms.

**Validation, offline.** `scripts/valhall_qk.py --type iq4` (§9) checks the
whole chain:
- random asm IQ4_XS rows;
- their CPU repack, and the G8 tiles made from it (read back to the same int8
  weights and `Sj` bits);
- activations quantized as `quantize_core`;
- `reference_iq4`, the batch kernel's steps with an exactly rounded FMA;
- `mm_iq4_gu` in the emulator, compared with it bit for bit.

Bit-identical so far:
- K = 256, 512, 1024, 2048; M = 64-192 and 1024; 1-16 experts of 1-36 slots;
- edge values (`--extreme`): `kv` -127 and 113, blocks whose int8 are all
  ±127, scales -32 and 31, fp16 `d` subnormal, huge and zero of either sign;
  per case hundreds to thousands of subnormal `t = Sj * xs`, tens of subnormal
  outputs, outputs up to 1e33;
- u5 = u6 = 0 (they are not read);
- `scripts/valhall_test.py` runs 8 such cases;
- the board package's three cases (the real one with all 448 workgroups),
  emulated from the built binary and compared with their expected files word
  for word;
- the Mesa cross-check passes on all 443 instructions.

The checks catch mistakes: the float steps in another order (`f32(isum) *
Sj` first), a wrong offset of `Sj` or of a row, each give differing outputs; a
missing reset of the int sums is rejected by the assembler.

**On the board**, `gputest kq` (§11) with `valhall_qk.py --type iq4 --write`
files, in this order:
1. a small case of typical values;
2. a small case of edge values, which checks that the GPU's FMAs keep
   subnormals as the CPU does;
3. window 6's shapes, A/B against `mm_q4k_gu` on window 6's own case.

## 15. BF16 rows times f32 rows (`mvb.vasm`): the router, PLE's projections

`mvb` is not an expert kernel. It multiplies a matrix of BF16 rows by f32 activation
rows, with the bits of the CPU's `moe_dot4_a16` and `moe_dot4_bf16`
(`aarch64/moe.s`). It is meant for two jobs of Qwen4's prompt:
- the MoE router: 256 rows of K = 2048 per layer (`q4_r16`, from
  `q4_rows_bf16`) against the `buf_mbxb` rows of a pass (up to 256 tokens);
- PLE's projections: keys 8192 × 2048 and values 2048 × 2048 (the BF16 rows of
  `q4_ple_bf16`) against e, the PLE input of each token.

### What the CPU computes

For a token's f32 row `x` and a BF16 row `b`, both functions compute `moe_dot(x, w)`:

```
w[k]   = f32 bits (b[k] << 16)                                  SHLL #16: exact
acc[j] = +0.0                                                   j = 4 q + l = 0..15
for c = 0, 1, ..., K/16 - 1:
    acc[j] = fma(w[16 c + j], x[16 c + j], acc[j])              fmla: one rounding
s[l]   = (acc[l] + acc[4 + l]) + (acc[8 + l] + acc[12 + l])     l = 0..3: fadd, fadd, fadd
out    = (s[0] + s[1]) + (s[2] + s[3])                          faddp, faddp
```

- There are 16 chains: chain `j` sits in lane `l` of register `v(q)` and takes
  `k = 16 c + j` in increasing `c`, from +0.
- `DOT4SUM` makes the 15 adds in this association. Inside one operation the order
  of the operands does not matter: `a * b`, `fma(a, b, c)` and `a + b` are
  commutative in IEEE arithmetic, zeros' signs included.
- In `moe_dot4_a16` (the router) the BF16 row is the router's and the four f32
  rows are four tokens'. In `moe_dot4_bf16` (`q4_bmm`, so PLE) the f32 row is the
  token's and the four BF16 rows are the matrix's. The products and sums are the
  same.
- `moe_dot4` and `moe_dot` (F32 rows) take the same steps. `q4_rows_bf16` and
  `q4_ple_bf16` keep BF16 rows only when every value is exactly a BF16, so the
  GPU's outputs equal the CPU's whichever path the CPU takes.

The GPU takes the same steps:
- `MKVEC.v2i16 r, 0x0.h0, w.h0` (or `.h1`) puts a BF16 half of a word above 16 zero
  bits, which is its f32 exactly. MKVEC runs on the CVT unit at the full rate (Arm's
  description and Mesa's cost model), like IADD.
- `FMA.f32` stands for `fmla` (§1) and `FADD.f32` for `fadd` and `faddp`.
- Subnormals are kept on both sides (flush-to-zero mode 0, `FPCR.FZ` clear), and both
  round to nearest even.

So the outputs are the CPU's bits for any finite weights and activations whose sums
stay finite. NaNs are not covered: their payloads (and the NaN of `inf - inf`) are
not checked against the CPU. Finite inputs make no NaN unless a sum overflows.

### Weights: the B16T layout

A matrix is cut into tiles of 32 rows. `M` must be a multiple of 32: the router
has 256 rows, PLE 8192 and 2048, the indexer's keys 128. A warp does a tile, and its
lane `L` owns the tile's rows `2 L` (row A) and `2 L + 1` (row B).

A tile is `K/16` steps of 1024 bytes, one step per 16 k, so `64 K` bytes (128 KiB
at K = 2048). Step `c` (`k = 16 c .. 16 c + 15`) is at `+ 1024 c` and holds 4 planes
of 256 bytes. Lane `L`'s 16 bytes of plane `p` lie at `+ 256 p + 16 L`: the 8 BF16
of one row, in k order.

| Plane | Lane `L`'s 8 BF16 |
|---|---|
| 0 | row `2 L`, `k = 16 c + 0 .. 7` |
| 1 | row `2 L`, `k = 16 c + 8 .. 15` |
| 2 | row `2 L + 1`, `k = 16 c + 0 .. 7` |
| 3 | row `2 L + 1`, `k = 16 c + 8 .. 15` |

So a plane is one coalesced `LOAD.i128`. Its word `w` holds `k = 2 w` in the low
half and `2 w + 1` in the high half (little-endian BF16 pairs).

**Making it** from BF16 rows `[M][K]` (`q4_r16`'s router rows, PLE's rows): tile
`T`, step `c`, plane `p`, lane `L` is a copy of the 16 bytes at
`2 (16 c + 8 (p & 1))` of row `32 T + 2 L + (p >> 1)`. There is no arithmetic.
`scripts/valhall_mvb.py` models it (`b16t_tiles`, and `tile_rows` reads it back).
Sizes:
- the routers: 1 MiB per layer, 40 MiB for 40 layers;
- PLE: 32 MiB of keys and 8 MiB of values.

### Interface

**Launch.** `mvb.vasm` is assembled with `-DK=...` (a multiple of 64); `shaders.txt`
builds `mvb_k2048`.
- `.regs 64`, flush-to-zero mode 0: SPD word 0 = `0x00000018`;
- preloads r55 (local id) and r57 (workgroup id): word 1 = `0x0280`;
- workgroups of 64 threads (4 warps), `ceil(entries / 4)` of them;
- task increment 4 (Mesa's rule at `.regs 64`).

**Uniforms** (FAU, 6 entries of 64 bits):

| Entry | Content |
|---|---|
| u0 | output base: f32 |
| u1 | tiles base (B16T) |
| u2 | x base: f32 rows of `K` values |
| u3 | x's row stride in bytes (read as u3.w0) |
| u4 | work list base |
| u5 | `M` (the output's row stride in floats) `\|` entries `<< 32` |

**Work list**: 16 bytes per warp, four u32:

| Field | Content |
|---|---|
| `tile` | byte offset of the 32-row tile from u1 (tile `T` of a matrix: `64 K T` from its tile 0) |
| `token` | the row of x: its `K` floats at `u2 + token * u3` |
| `orow` | the output row |
| `row0` | the tile's first row in the matrix (`32 T`) |

- Warp `w` of workgroup `g` takes entry `4 g + w`. A warp whose entry is past the list
  (`>= u5.w1`) exits at once, so the list needs no padding.
- The warp writes `out[orow * M + row0 + i] = moe_dot(x[token], W[row0 + i])` for
  `i = 0 .. 31`: 32 contiguous floats, written (not added). Lane `L` writes rows
  `row0 + 2 L` and `+ 1` as one 8-byte store. Nothing else of the output is
  touched.
- Alignment: u1 + `tile`, u2, u3 and u4 multiples of 16; u0 a multiple of 8; `M`
  and `row0` even.
- 32-bit fields and products: `tile`, `token * u3` and `orow * M + row0 + 31` must be
  below 2^32.
- Any order of the entries gives the same outputs. In the order **tile, then
  token**, the 16 warps of a task (4 workgroups) share their tile in L1, as in
  `mm_qk` (§6). In the order **`group4`** (per group of 4 tiles, token after token,
  a workgroup being the 4 tiles of one token), the 4 warps of a workgroup share
  the token's x. Which order is faster is a question for the board: the `gputest`
  package has both work lists for the router's and PLE's cases.

**In the engine** (`gpux.s`, GPU-DESIGN.md):
- **router of a pass** (`gx_run_router`): u1 = the layer's 8 tiles, u2 = the pass's
  `buf_mbxb` rows (u3 = 4 dim), u0 = the logits (`M` = n_exp = 256), and an entry
  `(64 K T, t, r + t, 32 T)` for each tile T = 0..7 and token t of the pass (r: its
  first row of the prompt), in the `group4` order;
- **PLE's keys and values of a chunk** (`gx_pstep`), both in one dispatch: the
  tiles of both in one buffer (the keys' 256, then the values' 64), `M` = 10240
  (a token's 4 keys, then its value), u0 = the chunk's first token's outputs,
  u2 = e of its tokens (u3 = 4 dim), and an entry `(64 K T, t, t, 32 T)` for each
  tile T = 0..319 (`row0` = 8192 + 32 (T - 256) for the values) and token t of
  the chunk, in the tile order.
- **Caches**, as for the experts:
  - the tiles, x and the work list are cleaned from the CPU's caches (DC CVAC)
    before the dispatch;
  - the outputs are invalidated (DC CIVAC) after the wait, before a CPU reads them;
  - no CPU core writes a line of the output buffer (the rule of window 65, §13).

### The kernel (`mvb.vasm`)

A thread does 2 rows × 1 token with all 64 registers:

| Registers | Use |
|---|---|
| r0-r15, r16-r31 | the 16 chains of row A, of row B (`acc[j]` in `r(j)`, `r(16 + j)`) |
| r32-r39, r40-r47 | x of the even halves, of the odd halves (8 floats each) |
| r48-r51, r52-r55 | the 8 BF16 of row A, of row B in a half |
| r56 | 32 (the unit of the pointer steps) |
| r57 | the widened weight (MKVEC's result) |
| r58:r59, r60:r61 | the weights (tile + 16 lane), the token's x |
| r62 | the lane's first output (`orow * M + row0 + 2 L`) |
| r63 | iterations left |

The loop takes 4 steps (64 k) per iteration, and each step two halves of 8 k. Per
half `h`:
1. two coalesced `LOAD.i128` of the tile: planes `h & 1` and `2 + (h & 1)`, the 8 BF16
   of row A and of row B (slot 0);
2. two broadcast `LOAD.i128` of the next half's 8 x, in the other x registers (slot 1
   or 2), so that they stay in flight during this half; half 0 loads its own x too;
3. a wait for slot 0 and this half's x slot;
4. for `k = 0 .. 7`: `MKVEC` of row A's BF16 and `FMA` into `acc[8 (h & 1) + k]`, then
   the same for row B.

After the loop come the 15 `FADD` of `DOT4SUM` per row, in the CPU's association, and
one `STORE.i64`. The program has 378 instructions (3,072 bytes).

From the listing:

| Per 16 k and warp | |
|---|---|
| FMA (lanes) | 32 (512) |
| MKVEC | 32 |
| loads | 8: 4 weights (coalesced), 4 x (broadcast) |
| issue slots (fma / cvt / msg), the loop's overhead included | 73.5 (32 / 33.5 / 8) |
| cycles per core: issue, LS | 18.4, 32 |
| waits | 2 |

### Measured on the board

GPU window 9 (`gputest kq`, about 1000 MHz): every output of every case was the CPU's
bits word for word, the edge case's subnormals, signed zeros, scattered rows and idle
warp included. Per dispatch:
- a router pass (256 rows × 256 tokens): **2.56 ms in the `group4` order** (52 G FMA/s),
  7.04 ms in the tile order (8.35 ms when run again at the end): the tile order's x
  re-reads cost far more than estimated below, so the router takes the `group4` order;
- PLE's keys (8192 rows × 64 tokens): **18.3 ms in the tile order** (59 G FMA/s), 20.0 ms
  in the `group4` order.

### Expected rate (the estimates made before the board ran it)

- The loads bound it: 8 loads at 4 cycles (§4, §8) make 32 cycles per warp and 16 k,
  while the issue needs 18.4. That is 512 FMA lanes per 32 cycles: **16 FMA lanes per
  cycle per core**, 64 G FMA/s on 4 cores at 1 GHz.
- At the 75-87 % of its static bound that `mm_qk` reached (§8, §14), that gives
  **48-56 G FMA/s**.
- Per job:
  - a router pass (256 rows × 256 tokens × 2048) is 134 M FMA: 2.4-2.8 ms (the bound
    2.1 ms);
  - PLE's keys for 64 tokens (8192 × 2048) are 1.07 G FMA: 19-22 ms (the bound
    16.8 ms);
  - the 886-token prompt's PLE (18.6 G FMA) takes 0.33-0.39 s, and its routers (40
    layers, 18.6 G FMA) the same. On the CPU they take about 0.70 s and 0.40-0.45 s,
    estimated from window 75's profile (PLE's slot 750 ms and the router's 492 ms,
    each with other work).
- DRAM does not bound it but takes a good share:
  - each warp reads its token's x once: 64 bytes per 16 k, 0.125 bytes per FMA,
    6.25 GB/s at 50 G FMA/s when every x line comes from DRAM;
  - in the tile order, a router pass reads its 2 MiB of x once per tile, 16 MiB in
    all: 1.1 ms of the 15.7 GB/s against 2.4 ms of compute;
  - the weights (2 bytes each) come from DRAM once per dispatch when the warps that
    share a tile stay close together: 1 MiB per router pass, 32 MiB for the keys;
  - the `group4` order reads x once per 4 tiles.
- The issue has 40 % to spare, so the kernel's time depends on the loads alone.
  If the board finds it bound by something else, a third row per lane would not fit
  the 64 registers with 16 chains per output (48 accumulators, 12 weight registers,
  8 x registers).

### Validation

`scripts/valhall_mvb.py` checks it offline:
- `reference`: the CPU's steps above, with the emulator's exactly rounded `fma32`
  and f32 adds;
- `--cpu-check`: that reference against the real `moe_dot4_a16` and `moe_dot4_bf16`.
  Their text is taken from `aarch64/moe.s` into a small static harness, assembled
  with any AArch64 `as` and `ld`, and run natively or under QEMU;
- `b16t_tiles` and `tile_rows`: the tiles read back to the rows;
- the kernel in the emulator on a work list, compared with the reference bit for bit:
  every owned word, and every other word left at 0xDEADBEEF. The lists cover both
  orders, output rows apart from the tokens (a larger output in no order), x rows
  with padding between them, and entries that do not fill the last workgroup;
- `--write CASE` for `gputest kq`.

Edge values (`--edge`) mix, per row and per token:
- subnormal BF16 weights (alone or among normal ones);
- subnormal x;
- zeros of both signs, and outputs of -0 (every product a tiny negative that
  rounds to -0);
- huge BF16 weights (to 2^100) and x (to 2^24), tiny BF16 weights (to 2^-125) and
  tiny x;
- integers, whose exact products make rounding ties in the chains;
- rows whose second half negates the first, against tokens whose second half
  repeats the first: catastrophic cancellations, whose remainder depends on every
  rounding of the order.

Bit-identical so far:
- **the reference against the CPU's code** (`--cpu-check`, QEMU 6.2, K = 2048):
  1,024 outputs of each function from typical values and 1,024 from edge values.
  The edge ones include 77 subnormal outputs, 116 of +0, 28 of -0, and outputs up
  to 1e33;
- **the kernel against the reference** (`scripts/valhall_test.py` runs five cases):
  - K = 64, 128, 256 and 2048 (`mvb_k2048` itself);
  - 32-160 rows, 1-8 tokens, typical and edge values;
  - both orders, scattered output rows, x rows padded by 16 and 64 bytes, idle warps
    in the last workgroup;
- the board package's cases, run from the built binary in the emulator as `gputest`
  launches them:
  - the small, edge and router cases over all their workgroups;
  - the PLE keys' over every 8th workgroup, which covers all 256 tiles;
- **Mesa**: the cross-check passes on all 378 instructions and the three MKVEC
  forms of `tests/valhall_encodings.txt`.

The checks catch mistakes. Each of these gives differing outputs, by an ulp or more:
- the last adds as `((s0 + s1) + s2) + s3`;
- the first adds as `(acc[l] + acc[8 + l]) + (acc[4 + l] + acc[12 + l])`;
- the steps of an iteration taken in the order 1, 0, 3, 2.

Swapping the chains of lanes `l` and `l ^ 1` (for every `q`) changes nothing:
`(s1 + s0) + (s3 + s2)` is the same sum, a symmetry of `DOT4SUM`, not a mistake.

**On the board**: `gputest kq` (§11) with the files of `valhall_mvb.py --write`.
`gputest5-arm64` takes it as it is: 3 inputs, 6 FAU entries, at most 4,096
workgroups, and at most 35 MiB of GPU memory (the PLE keys' case).

```
gputest kq mvb_k2048.bin wgs=WGS wg=64 regs=64 preload=0x0280 task=4 repeat=R \
    in0=CASE.tiles in1=CASE.x in2=CASE.work out=OUT_BYTES expect=CASE.expect \
    fau=out,in0,in1,XSTRIDE,in2,U5
```

`CASE.txt` gives `wgs`, `out_bytes`, `xstride` (`4 K`, or more with `--xpad`), `u5`
and the whole `fau` list. `CASE.expect` holds the CPU's bits for every output
(`[rows][M]`; with `--scatter`, 0xDEADBEEF in the rows that no token has).

## 16. Attention scores (`aqk.vasm`): q · K of the prompt

`aqk` computes the scores of the prompt's attention, `fmul(q_h · K[p], scale)` for every
token of a pass, query head h and position p up to the token's own, with the bits of the CPU's
`ap_scores` and `ap_scores4` (`aarch64/transformer.s`). It is meant for Qwen4's 10 attention
layers (16 query heads over 2 kv heads of 256 values), where the scores are half of the
attention's time on the threads (the softmax 6.5 %, the sum over V 44 %). The softmax and the
sum over V stay on the CPU and take the scores as their input.

### What the CPU computes

`attn_pair_item` computes each score with `ap_scores4` (tiles of 2 tokens × 2 heads × 4
positions) or `ap_scores` (2 heads × 2 positions); both take `dot_f32`'s steps:

```
acc[c] = +0.0                                                   c = 4 a + l = 0..15
for i = 0, 1, ..., D/16 - 1:
    acc[c] = fma(q[16 i + c], K[p][16 i + c], acc[c])           fmla: one rounding
s[l]   = (acc[l] + acc[4 + l]) + (acc[8 + l] + acc[12 + l])     l = 0..3: fadd, fadd, fadd
dot    = (s[0] + s[1]) + (s[2] + s[3])                          faddp, faddp
score  = fmul(dot, scale)                                       tp_scale = fdiv(1, fsqrt(D))
```

`ap_scores4` keeps the four columns a of a 64-byte step apart and adds them as `(a0 + a1) +
(a2 + a3)`: the same chains and the same adds (`scripts/valhall_aqk.py --cpu-check` runs both
paths). q is the token's head after QK-norm and RoPE (the rows of `buf_dnb`), K the cache's
f32 row (or the f16 row widened exactly, as `ap_cvt` does). At Qwen4's D = 256 the scale is
1/16; with D = 128 it is `0x3DB504F3`, which rounds, so the kernel multiplies too.

### The copies: K' and Qmix

The kernel gives each lane one of the 16 chains: lane L keeps chain L of 32 scores (4 heads × 8
positions), one register per score, so a load brings 4 steps of one chain and is used by 4 or 8
FMAs. That needs q and K in the lanes' order. The CPU writes these copies (on NEON one `ST4` per
64 bytes):

- **K'**, per position, D floats: in block m (`d = 64 m .. 64 m + 63`), lane L's 16 bytes at
  `+ 256 m + 16 L` hold `K[p][64 m + 16 w + L]` for w = 0..3, the steps `i = 4 m .. 4 m + 3` of
  chain L.
- **Qmix**, per token and head group g (heads `4 g .. 4 g + 3`), 4 D floats: 4 *mixes* s of D
  floats; in mix s the same layout as K' with the values of head `4 g + ((L >> 2) ^ s)` in lane L.
  A mix holds every head in 4 of the lanes, and every (head, lane) is in exactly one mix.

So every load of the kernel is one `LOAD.i128` of 256 contiguous bytes, 4 cache lines.
`scripts/valhall_aqk.py` makes them (`kprime`, `qmix`) and reads them back (`kprime_rows`,
`qmix_rows`).

### Why the lanes' sums are the CPU's

Accumulator (s, j) of lane L is chain L of the score (head `4 g + ((L >> 2) ^ s)`, position
`p0 + j`). Then lanes L and L ^ 4 hold the same score in mixes s and s ^ 1, and L, L ^ 8 in s
and s ^ 2, so DOT4SUM's first two adds are exchanges with no select:

1. xor 4: `R[s] = acc[s] + CLPER.xor(acc[s ^ 1], 4)` for s = 0, 2 is `c_L + c_(L^4)`: `c_l +
   c_(4+l)` or `c_(8+l) + c_(12+l)`, in some order of the two operands, which an IEEE add does not
   see.
2. xor 8: `T = R[0] + CLPER.xor(R[2], 8)` is `s_l` (l = L & 3) of head `4 g + (L >> 2)`.
3. xor 1: for positions 2i and 2i + 1, a lane keeps one and sends the other by its bit 0
   (2 `CSEL`), and adds the partner's: `s0 + s1` or `s2 + s3`.
4. xor 2: the same by bit 1 for positions 4v + (L & 1) and + 2: `(s0 + s1) + (s2 + s3)`.

Each add takes exactly the two partial sums the CPU adds. Lane L then holds the score (head
`4 g + (L >> 2)`, position `p0 + 4 v + (L & 3)`) in register v = 0 or 1; `FMA(x, scale, -0.0)`
is the `fmul`. The chains start with `FMA(q, K, 0x0)`, the CPU's `movi 0` and `fmla`, so a
score whose products are all -0 is +0 on both sides.

### Interface

**Launch.** `aqk.vasm` is assembled with `-DD=...` (a multiple of 64); `shaders.txt` builds
`aqk_d256` and `aqk_d256_r16` (`-DXCH=rot16`, below).
- `.regs 64`, flush-to-zero mode 0: SPD word 0 = `0x00000018`;
- preloads r55 and r57: word 1 = `0x0280`;
- workgroups of 64 threads, `ceil(entries / 4)` of them, task increment 4.

| Entry | Content |
|---|---|
| u0 | output base: f32 scores, a row of S floats per (token, head) |
| u1 | Qmix base |
| u2 | K' base |
| u3 | work list base |
| u4 | S (the output's row stride in floats) `\|` entries `<< 32` |
| u5 | the scale's f32 bits (w0) |

**Work list**: 16 bytes per warp, four u32: the byte offset of the head group's Qmix from u1,
the byte offset of K' row p0 from u2, the output index of (head `4 g`, position p0), and 0.
- Warp w of workgroup g takes entry `4 g + w`; an entry past the list exits at once.
- The warp writes `out[ooff + k S + j]` for k = 0..3, j = 0..7 (two 4-byte stores of 4 rows ×
  16 bytes), nothing else.
- Alignment: u1 + qoff and u2 + koff multiples of 16 (the copies are), u0 a multiple of 4.
- `koff` names 8 consecutive K' rows: a block may read rows past the last position (the K'
  buffer holds whole blocks), and the scores of those positions land in the row past the
  token's own, where the softmax does not read.
- Any order gives the same outputs. `scripts/valhall_aqk.py` makes `tok` (token after token),
  `bandN` (per kv head, per band of N tokens, block after block, the band's tokens and groups in
  each block, so the band's q stays in L2 while the K rows stream) and `rand`.

### The kernel (`aqk.vasm`)

| Registers | Use |
|---|---|
| r0-r31 | accumulator (s, j) in `r(4 j + s)` |
| r32-r47 | the 4 mixes of q, 4 steps of the lane's chain each |
| r48-r51, r52-r55 | K' rows, two buffers (slots 1 and 2), one row in flight while the other is used |
| r56:r57, r58:r59 | Qmix + qoff + 16 lane, K' + koff + 16 lane |
| r60, r62 | the lane; its output index `ooff + (lane >> 2) S + (lane & 3)` |

Per block of 64 d: 4 loads of q (slot 0) and 8 of K' (slots 1, 2 in turn), 128 FMA. Then the
30 CLPER, 30 FADD and 12 CSEL of the sums, 2 FMA and 2 stores. From the listing, per entry (32
scores, 8192 FMA lanes):

| | `aqk_d256` | `aqk_d256_r16` |
|---|---|---|
| instructions | 661 | 707 |
| issue slots (fma / cvt / sfu / msg) | 659 (544 / 28 / 36 / 51) | 705 (544 / 51 / 59 / 51) |
| cycles per core: issue, LS | 165, 204 | 176, 204 |

**`-DXCH=rot16`.** The board has run CLPER only as a rotation of the whole warp (`probe_clper`).
`aqk_d256_r16` makes each xor exchange from those: L ^ m is L + m where bit m of L is clear and
L - m where it is set, so two rotations (by m and 16 - m) and a CSEL by the lane's bit (xor 8
is the rotation by 8). Same bits, about 7 % more issue, the same LS bound.

### Rate

**On the board** (GPU window 10, `gputest kq` with the cases of `valhall_aqk.py --write`): `aqk_d256`,
the CLPER xor form, gave the CPU's bits in every case, so `aqk_d256_r16` was not needed. Qwen4's
last pass of 886 tokens took 5.79 ms in the order `band8`, 5.87-6.00 ms in `band16` and 23.9 ms
token after token; the last pass of 2048 tokens 16.7 ms in `band8` and in `band16`, 140 ms token
after token: about 121 G FMA/s, against about 42 G FMA/s of the threads on the four A76.

**Estimates** before the window:

- The loads bound it: 51 messages of 4 cycles, 204 cycles per entry and core, while the issue
  needs 165. That is 8192 / 204 = **40 FMA lanes per cycle per core** (`mvb`: 16), 161 G FMA/s on
  4 cores at 1 GHz; at the 75-87 % of the bound that `mm_qk` and `mvb` reached, 120-140 G FMA/s.
  The threads compute the scores at about 42 G FMA/s on the four A76 (window 75's profile).
- Per dispatch at 1 GHz: Qwen4's last pass of 886 tokens in 4 passes of 222 (86,472 entries,
  708 M FMA lanes) 4.4 ms at the bound, 5.1-5.9 ms expected; the last pass of 2048 tokens in
  passes of 256 (246,272 entries) 12.6 ms, 14.4-16.7 ms.
- DRAM: per kv head and band of N tokens the K' rows are read once. For the 886 pass, N = 8
  makes about 46 MB of K' reads, 3.6 MB of Qmix and 12.6 MB of scores, close to the 15.7 GB/s
  at 5 ms; N = 16 about 40 MB, if a band's 128 KiB of q stays in L2. Token after token reads K'
  again for every token. The board's package has all three orders.
- Blocks of 8 positions do 0.6 % more work than the causal rows need at 886 tokens.

### In the engine

`gpux.s` runs `aqk_d256` for the prompt's attention layers (`aarch64/GPU-DESIGN.md`, "The
attention's scores"): `qa_item` writes each token's K' rows and Qmix on NEON (`aqk_kput`,
`aqk_qput`: per 64 values 4 times 4 loads and an `ST4`), and the GPU thread runs a dispatch per
head group of a pass. A dispatch is one group, so its list takes bands of 16 tokens: per block
the same 16 entries, the same 64 KiB of q and the same K' rows as `band8` over both groups of a kv
head. The pool's items copy the scores into their own rows before the softmax.

### Validation

`scripts/valhall_aqk.py` checks it offline:
- `scores` (the reference): the CPU's steps above with the emulator's exactly rounded `fma32`
  and f32 adds;
- `--cpu-check`: that reference against the real `ap_scores`, `ap_scores4`, `ap_scores_256` and
  `ap_scores4_256` (their text from `aarch64/transformer.s` in a small static harness, run under
  QEMU or natively), on both of `attn_pair_item`'s paths: bit-identical on 113,664 scores of D =
  256 and 128, typical and edge values (thousands of subnormal scores, +0 and -0, up to 1e30),
  scales 1/sqrt(D) and 0.3;
- the kernel in the emulator against the reference, every owned word and every other word left
  at 0xDEADBEEF: D = 64, 128, 256 (`aqk_d256` and `aqk_d256_r16` themselves), 4-16 heads over 1-2
  kv heads, typical and edge values (subnormal q and K, zeros of both signs, scores of -0 and of
  +0 from all -0 products, huge and tiny values, integer ties, cancellations), padded output
  rows, all orders, idle warps; `scripts/valhall_test.py` runs six cases on each build;
- **Mesa**: the cross-check passes on all instructions, the CLPER xor forms included.

The checks catch mistakes; each of these gives other bits: the xor 8 stage before xor 4, the
last adds as `(s0 + s2) + (s1 + s3)`, the steps of a block in the order 1, 0, 3, 2, keep and send
swapped, two mixes swapped, the `fmul` as an FMA with +0, chains started from -0. Against the
CPU's code, a model with unfused multiply-adds, with the pairs `(l, 8 + l)` first or with
sequential last adds fails every comparison.

**On the board**: `gputest kq` (§11) with the files of `valhall_aqk.py --write`
(`CASE.qmix`, `CASE.krows`, `CASE.work`; `CASE.txt` holds `wgs`, `out_bytes`, `u4`, `u5` and the
`fau` list):

```
gputest kq aqk_d256.bin wgs=WGS wg=64 regs=64 preload=0x0280 task=4 repeat=R \
    in0=CASE.qmix in1=CASE.krows in2=CASE.work out=OUT_BYTES expect=CASE.expect \
    fau=out,in0,in1,in2,U4,U5
```

## 17. Gated DeltaNet's heads (`dnh.vasm`)

`dnh` runs the recurrent part of Gated DeltaNet for the prompt: per value head, the
tokens of a pass in turn, the state S (128 × 128 f32) updated by each, with the bits of
the CPU's `dn_head_core` (`aarch64/q35.s`) before its gated norm. On the CPU these heads
take 1.33 s of the 886-token prompt (window 75's dnhead: 32 heads × 886 tokens × 30
DeltaNet layers on four A76, 6.24 µs per head-token and core). GPU window 11 measured it
at about the four A76's rate, so the engine splits each pass's heads between the GPU and
the threads (`gxdnh.s`, GPU-DESIGN.md "DeltaNet's heads").

### What the CPU computes

`dnb_head_item` (q35.s) runs value head j over the pass's tokens in turn with key head
`j mod 16` (Qwen3.6 and Qwen4: 16 key heads, 32 value heads of 128). Per token,
`dn_head_core` with q, k (the key head's, after the L2 norms), v, decay and beta:

```
kq      = k . q: fmla into v0 (i = 8 m + l) and v1 (i = 8 m + 4 + l), m = 0..15, from +0;
          fadd v0, v0, v1; faddp; faddp
stk[c]  = chain over i = 0, 1, ..., 127 of fma(S[i][c], k[i], .) from +0       (fmla)
stq[c]  = the same with q[i]
delta   = fmul(fma(-stk, decay, v), beta)                                       (fmls, fmul)
o       = fma(delta, kq, fmul(stq, decay))                                      (fmul, fmla)
S[i][c] = fma(delta[c], k[i], fmul(S[i][c], decay))                             (fmul, fmla)
```

then the gated norm: the sum of o² in kq's order, × 1/128, + eps, `fsqrt`, `1 / it`
(`fdiv`), the gate silu(z) (v6) or sigmoid(z) (v7) by EXP1 and an IEEE division, and
((o r) w) g. The state lives in the layer's slots, 64 KiB per value head: four blocks of
32 columns, each its 128 rows of 32 f32 (`[c >> 5][i][c & 31]`).

`dnh` does everything above but kq and the gated norm: kq comes in with the gates (the
CPU computes it per key head in the order above), and o goes out before the norm, which
needs all 128 values of a head (64 warps of the GPU) and `fsqrt`.

### The kernel

A warp holds two columns of one head, `c = 2 p` and `2 p + 1`, its state in registers for
the whole pass: lane `L = 2 s + col` keeps rows `16 s .. 16 s + 15` (segment s = 0..7) of
column `2 p + col`, and the k and q rows of its segment. A head is 64 warps; a column is
independent of every other, so no barrier and no workgroup memory are needed, and any warp
order gives the same bits.

- **The chains.** A column's chain runs through its 8 segments in order, one step of 16
  FMAs each; between steps the partial sums move one segment on (`CLPER` rotate by 14 of
  16: lane L takes lane L − 2). The k chain and the q chain are pipelined: at step n =
  0..8 segment s does the k chain if n = s and the q chain if n = s + 1. So 9 steps of 16
  FMAs give both chains where 8 steps of 32 would without the pipeline.
- **The multipliers.** Step n uses register group A (n even) or B (n odd), the same in
  every lane, so a lane keeps k in A and q in B if its segment is even, the other way
  round if it is odd. Both come from one address: in a row of buf_dnb the k heads are
  `16 × 512` bytes after the q heads, and B's address is A's with that bit flipped
  (rows are 48 KiB, a multiple of 16 KiB).
- **delta and o.** After step 7 the segment-7 lanes hold stk (delta), after step 8 stq
  (o). delta reaches all lanes by rotations by 2, 4 and 8 lanes, each with a select
  (`CSEL` by lane). o is collected over 8 tokens: each token rotates a register by 2
  lanes and puts o into segment 7's lanes, so after 8 tokens lane s holds token 8u + s,
  and each lane stores one word per 8 tokens. A pass whose length is not a multiple of 8
  starts with the short group; the lanes without a token there skip the store.
- **The update** needs each lane's k: `VARIANT=csel` (`dnh`) selects A or B per row by
  the segment's parity (16 `CSEL` per token); `VARIANT=reload` (`dnh_rl`) loads k again
  into B after step 7, so A is free after step 8 and the next token's A is loaded then.
- Only rotations by a constant (the lane op window 4 checked on the board), selects and
  FMAs: `FMA.f32 a, b, -0` is fmul, `FMA.f32 x, a.neg, b, c` is fmls.

| Per warp and token (from the listing) | dnh | dnh_rl |
|---|---|---|
| FMA (chains 144, update 32, delta and o 4) | 180 | 180 |
| CVT (selects, addresses, offsets, the loop) | 35 + 1 | 25 + 1 |
| SFU (8 + 4 CLPER, the address flip, the group test) | 14 | 15 |
| loads (k, q: 8; v, the gates: 2; dnh_rl's k again: 4) | 10 | 14 |
| issue slots, with an eighth of the group's store | 240.75 | 235.75 |

### Interface

**Launch.** `dnh.vasm`, `-DVARIANT=csel|reload` (shapes `-DNKH=16 -DNVH=32 -DROW=49152
-DQROW=16384`, the only ones the shifts support); `shaders.txt` builds `dnh` and `dnh_rl`.
- `.regs 64`, flush-to-zero mode 0: SPD word 0 = `0x00000018`; preloads r55, r57: word 1
  = `0x0280`;
- workgroups of 64 threads, `16 × heads` of them (warp w = 4 g + (local id >> 4): value
  head `j0 + (w >> 6)`, columns `2 (w & 63)` and `+ 1`; warps past `64 × heads` exit);
- task increment 4 (Mesa's rule at `.regs 64`: 64 warps a core, one head).

**Uniforms** (FAU, 9 entries of 64 bits):

| Entry | Content |
|---|---|
| u0 | the state after the pass (the slots' layout, head j at 64 KiB j) |
| u1 | the state before it (u0 = u1 works: each warp reads its own words first) |
| u2 | the pass's rows of buf_dnb: 48 KiB a token, q, k, v, z heads of 512 bytes |
| u3 | the gates: 16 bytes per token and value head, `[t][32]`: decay, beta, kq, 0 |
| u4 | o before the norm: 16 KiB a token, head j at 512 j (buf_batt's rows) |
| u5 | tokens T `\|` j0 `<< 32` |
| u6 | `64 × heads` `\|` `8192 << 32` (the k heads' offset in a row) |
| u7, u8 | `14 \| 12 << 32`, `8 \| 2 << 32` (lane thresholds of the selects) |

- Writes: the state of heads j0 .. j0 + heads − 1 and their o words of every token;
  nothing else.
- Alignment: u2 and u3 multiples of 16, u0, u1 and u4 of 4. Offsets are 32-bit: T × 48
  KiB and T × 16 KiB must stay below 2^31.
- T may be any number, 0 included (the state is copied).

**In the engine** (`gxdnh.s`): heads 16-31 of each pass on the GPU, 0-15 on the threads
meanwhile. The threads write the GPU's rows (q, k and those heads' v, in buf_dnb's
layout), the gate records with kq per key head, clean them, and after the job run the gated
norm of the GPU's heads on their o. The GPU's state lives in GPU memory for a layer's
passes only (u0 and u1 alternate between two buffers; the first pass reads a zero one or
the slots' copy) and goes back into the slots after the layer's last pass.

### Expected rate (estimates)

- Issue: 240.75 slots per warp and token (dnh), 64 warps a head, 4 slots per cycle and
  core (window 3): 3,852 cycles per head-token and core, **3.85 µs at 1 GHz** (dnh_rl
  3.77), if the issue stays full. The other kernels reached 75-87 % of their static
  bounds: 4.4-5.1 µs.
- The A76 take 6.24 µs per head-token and core, about 5.6-5.9 of them for the steps dnh
  does (kq and the norm are 5-10 % of `dn_head_core`'s instructions). So the GPU should be
  1.1-1.6 times as fast as an A76, four cores against four.
- Loads: 10.1 (dnh) and 14.1 (dnh_rl) per warp and token at 4 cycles each, 67 % and
  96 % of the issue time: dnh_rl may be bound by both.
- Latency: a warp alone needs about 2,000 cycles per token (241 instructions at the
  8.4 cycles a warp waits between issues, dependent FMAs included: window 3) plus 9
  CLPER latencies; its fetch unit needs 16 × 241 = 3,852 cycles for its 16 warps. So the
  issue, not the chains' latency, should bound it, unless a CLPER takes more than about
  200 cycles.
- Split with the pool (about 60 % of the heads on the GPU, the pool paying kq and the
  norm of the GPU's heads), dnhead would take about 0.55-0.65 s instead of 1.33 s, before
  the integration's own costs.

### Measured on the board

GPU window 11 (`gputest kq`, about 1000 MHz): both builds gave the CPU's bits in every case
(small, edge, pass, tail, half), so LOAD.i96, ICMP_OR.s32, LSHIFT_XOR and CSEL.ge work as
emulated. Per dispatch:

| Case | dnh | dnh_rl |
|---|---|---|
| a pass: 32 heads × 256 tokens | 11.8 ms (11.8 again at the end) | 16.1 ms |
| the prompt's last pass: 32 heads × 118 tokens | 5.7 ms | 7.3 ms |
| half of the heads: 16 × 256 tokens | 5.9 ms | 8.1 ms |

- dnh: 5.76 µs per head-token and core on a whole pass (the A76: 6.24 with kq and the norm),
  67 % of the issue bound (7.89 ms); linear in the heads (half: 5.9 ms).
- dnh_rl, its loads at 96 % of the issue time, is bound by both: 48 % of its bound. The
  engine takes dnh.

### Validation

`scripts/valhall_dnh.py`:
- `heads_pass`, `head_step`, `dot8`, `gated_norm`: the CPU's steps with the emulator's
  exactly rounded `fma32`;
- `--cpu-check`: those steps against `dn_head_core` itself and its text cut before the
  gated norm (o before the norm and kq), taken from q35.s into a static harness,
  assembled with any AArch64 `as` and `ld`, run under QEMU: one head over a pass at a
  time, the state carried, as `dnb_head_item` runs them;
- the kernel in the emulator on a pass (the state, the rows, the gates), all workgroups
  or a list of them: every word the emulated warps own is the model's bits, every other
  word and the guard words stay 0xDEADBEEF;
- `--write CASE` for `gputest kq`.

Edge values (`--edge`): subnormal states, zeros of both signs in the state, q, k and v,
states with rows from 2^-60 to 2^40; decay 1, 0.5, 2^-100, a subnormal and 0; beta 1, 0
and a subnormal; small integers in k and q (rounding ties); v equal to decay S^T k where
that is exact, so that delta is +0 or −0; v times 2^40.

Bit-identical so far:
- **the model against the CPU's code** (QEMU 6.2): 8 heads × 24 tokens of typical and of
  edge values, silu and sigmoid gates: o before the norm, kq, the gated output (49,152
  values each) and the state after the pass (262,144 values); the edge outputs include
  826 subnormal, 1,561 +0 and 380 −0 values of o;
- **the kernel against the model** (`scripts/valhall_test.py`, both variants): 13
  tokens (a first group of 5, then 8), 11, 1 and 0 tokens; heads 0, 1-2, 5, 30 and 2;
  typical and edge values, the latter with subnormal and signed-zero outputs in the
  emulated warps' words;
- the board package's cases from the built binaries (the package's `emu.txt`);
- **Mesa**: the cross-check passes on all instructions of both variants.

The checks catch mistakes. Each of these gave differing outputs: a step's 16 rows in
reverse order; the q chain of segment 0 not restarted from +0; o as `fma(stq, decay,
delta kq)`; delta's fmul as an FMA with +0 (signed zeros); a wrong threshold in delta's
broadcast; the update with the decay applied after the product.

## 18. Experts from the CPU's own rows (`mm_dq.vasm`, `xq8.vasm`, `swq8.vasm -DROWS`)

`mm_qk` (§3–§7) reads tiles, which someone has to make from the model's rows before each
batch: at 2.4–2.7 GB/s on an A76 that takes longer than the kernel does for an expert of a
few tokens. `mm_dq` reads the experts' rows where they lie in the CPU's packed copy of the
model (`repack_q4k_4x4`, `repack_q5k_4x4`), which the engine imports into the GPU's address
space once. Nothing is converted, and the memory for tiles is not needed. With it the GPU is
one more worker for a prompt's groups of up to 32 (token, expert) pairs (`--gpu-direct`,
`aarch64/gxdirect.s`). A batch of it runs four kernels, one after the other (its groups are of
one type of down):

| Kernel | Does | Reads | Writes |
|---|---|---|---|
| `xq8_dq4` | gathers the slots' rows of x | the tokens' quantized rows (`buf_mq8`), a table: which token a slot has | gate/up's rows |
| `dq4_gu` | gate and up, Q4_K, 1024 × 2048 | the packed weights, those rows, the work list | f32 `[slots][1024]` |
| `swq8_dq4`, `swq8_dq5` | SwiGLU and its quantization (§12) | gate/up's outputs | down's rows |
| `dq4_dn`, `dq5_dn` | down, Q4_K or Q5_K, 2048 × 512 | the packed weights, those rows, the work list | the slots' outputs, f32 |

The layouts of the weights, of the rows and of the work list, and the launch constants, are in
the kernels' own headers. `dq4_dn_sc` and `dq5_dn_sc` scatter their outputs as §13 does (the
engine does not use them), `dq4_gu_nt` is `dq4_gu` without TOUCH.

### The CPU's bits

The sums of a sub-block are integers, so their order is free: two lanes take the even and the
odd k-groups of a pair of sub-blocks for four slots, swap the halves that the other one goes on
with (`CLPER` xor 1), and each does the float steps of two slots in the order of the CPU's batch
kernels. The rows differ from those kernels' own only in their layout. So which worker runs a
group changes no value.

### A line for each quad

The first form of the kernel took 210 cycles of a core for the work that is 75 of
instructions. The load/store unit serves a quad of lanes at a time, one line of 64 bytes a
cycle: a warp whose quads each touch four lines pays 16 cycles for a load that costs 4 when a
quad stays on one line (`probe_ls`, measured: 4.8 cycles with 0 or 16 bytes between a quad's
lanes, 8.0 with 32, 16.0 with 64). The rows' layout follows from that. In mode 2 (16 rows × 8
slots a warp) a quad's lanes read the four quarters of a line of x, and the codes and headers of
one group of rows are one line a quad too; in mode 1 (32 rows × 4 slots, for a block with at most
4 slots in use) two. `scripts/valhall_cost.py` counts a kernel's lines this way, beside its
instructions:

| Cycles of a core, from the emulated instructions and lines | |
|---|---|
| `dq4_gu`, 16 rows × 64 weights × 8 slots | 75.1 |
| `dq4_dn`, the same | 77.0 |
| `dq5_dn`, the same | 95.0 |
| `xq8_dq4`, 8 slots | 2304 |
| `swq8_dq4`, `swq8_dq5`, 4 slots | 1604 |

### Measured on the board

`gputest dq` (one matrix of 64 experts a batch, 1000 MHz, the CPU idle), the rate in 10⁹
operations a second, two for each weight and token; beside it the tile kernel on the same
experts, whose tiles were made before:

| Slots an expert | gate/up Q4_K | its tiles | down Q4_K | its tiles | down Q5_K | its tiles |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 171 | 164 | 190 | 157 | 151 | 125 |
| 8 | 398 | 425 | 437 | 391 | 353 | 324 |
| 12 | 598 | 698 | 587 | 617 | 448 | 508 |
| 16 | 652 | 773 | 617 | 737 | 474 | 612 |
| 32 | 658 | 789 | 626 | 780 | 482 | 632 |

- One A76 with the engine's own kernels: 48–80 for gate/up, 41–77 for down.
- Below about 8 slots an expert's weights set the time, not the sums: 4 slots take 1.16 times
  as long as 8.
- At 328 MHz `dq4_gu` does 211 with 8 slots; beside four busy A76 186, and the A76 lose
  nothing. At 1000 MHz it does 354 beside them, and they lose 47 %: both live on the same DRAM.
- `swq8_dq4` takes 5 % longer than the form for tiles (905,000 against 865,000 cycles for 4096
  slots).
- 64 MiB of weights are imported and pinned in 53–69 ms (24–26 with huge pages).

In the engine, beside the threads and the NPU, a batch of n blocks of 8 slots in g groups took
about 270 + 60 n + 90 g µs at 1000 MHz, all four kernels together (the medians of least squares
over the batches of 28 prompts). A group's weights are 1.8 MB, so half of the time of a full group
of 32 pairs goes with its size and a quarter with having to read them.

Groups of one expert that are neighbours in a batch therefore share a part of the work list: for
each 32 rows of a matrix it names all their blocks of slots one after the other, so that only the
first of them reads these weights from DRAM and the others find them in the GPU's cache. The
engine orders the groups that it hands over during the passes (`--gpu-ahead`) by expert for this.
Together with groups of one and two pairs for the GPU after the passes, that took prompts of 556,
886 and 1750 tokens with `--gpu-ahead` from 4.77, 7.23 and 13.81 s to 4.64, 7.14 and 13.67 s
(medians of three, beside the NPU and four A76, no raised clock).

### Validation

- `scripts/valhall_dq.py`: random rows packed by the model of the CPU's repack (§9), edge values
  (`--extreme`), experts of 1–12 slots, both modes, against the NumPy reference of the CPU's
  kernels, bit for bit; every buffer ends at memory that is not there, so a load past an end
  stops the run. `--saved` runs the kernel on the buffers that `gputest dq` made with the
  engine's own code, against the engine's own outputs.
- `scripts/valhall_xq8.py`: the gathered rows against `gx_split8`'s bytes; `valhall_swq8.py
  --rows`: SwiGLU's rows in this layout. `scripts/valhall_test.py` runs all of them on the built
  variants.
- `scripts/valhall_mesa_check.py`: every instruction encoded as Mesa's assembler does.
- On the board: `gputest kq` on small batches of the variants of `mm_dq`, also with edge values,
  and on 4096 slots of SwiGLU, every output equal; in a test build of the engine the threads
  computed 23,845 of the GPU's groups again, every output equal (`--gpu-check` is for `--gpu`,
  with `--gpu-direct` it compares nothing).

## 19. Half-precision attention: scores and sums over V (`asc.vasm`, `avl.vasm`)

With an fp16 cache Qwen4's attention runs in fp16 sums that are cut short where they would
round too much (`aarch64/attnh.s`): each token of a group of 32 has up to 512 blocks of 4 rows
that its query picked, and its own last block. Two of the five stages are most of the work: the
scores q · K of those rows, and the sums of the rows of V times their weights. They are arithmetic
in registers, not a stream from the memory (the 32 tokens share most rows), which is what the GPU
has to offer: 128 fp16 FMA lanes a cycle and core. `aarch64/gxattn.s` gives it both, and the
threads keep the picks, the softmax and its corrections.

| | `asc` | `avl` |
|---|---|---|
| Does | scores of a token's rows, 8 query heads for a head of K | outputs of 4 heads of a token |
| Sums | 8 fp16 sums a score, 32 products each, added in pairs in fp16 and at the end in fp32 | fp16 sums of up to 32 blocks, into fp32 where a block's flag says so |
| A warp | 4 blocks × 4 rows × 8 heads | 4 heads × 128 outputs, all blocks |
| Warps a token | 8 | 8 |
| Reads | K, q, a list of the token's blocks | V, weights, the same blocks with flags, norms |

The layouts and the launch constants are in the kernels' headers.

### The CPU's bits

A score of `ah_tiles` is eight sums, one for each eighth of the values, and `faddp` adds them:
(c0 + c1) + (c2 + c3) and (c4 + c5) + (c6 + c7) in fp16, those two in fp32, times the scale.
A lane of `asc` has two of the eight sums (a register of two fp16) for each of 4 rows and 8 heads,
and the four lanes of a quad add theirs in that order by `CLPER` xor 1 and xor 2. An addition's
operands may change places, its order may not. In `avl` a head's fp16 sum goes into its fp32 sum
after the blocks that the CPU's softmax marked, and starts again from +0: the flag is in the
block's entry of the list, so the GPU decides nothing.

### Lines

The load/store unit takes a line of 64 bytes for each quad of lanes at a time (§18), and here it,
not the FMAs, sets the bound. The CPU's rows would give a lane of `asc` 4 bytes of every 16: a
load of 16 bytes a lane would touch four lines. So the engine keeps K, and writes the queries, with
every 64-byte line transposed as 4 × 4 pairs of fp16 (one `st4`): a lane's 16 bytes are then its two
sums' values of four steps, and a quad stays on one line. `avl` reads V as it is: 16 bytes a lane
are 8 outputs of a row.

The tokens of a group have about the same blocks. Their warps are resident at once and go through
their lists at the same pace, so a line of K or V that the first of them brings from the memory is
in the cache for the others.

| Cycles of a core, from the emulated instructions and lines | Load/store | FMAs and the rest |
|---|---:|---:|
| `asc`, 4 blocks of a token × 8 heads | 396 | 336 |
| `avl`, a block of a token × 4 heads × 128 outputs | 26 | 25.5 |

For a token with 512 blocks that is about 101,000 and 106,000 cycles of a core, or 25 and 27 µs of
the four cores at 1000 MHz.

### Validation

- `scripts/valhall_asc.py`, `scripts/valhall_avl.py`: random keys, queries, values and weights with
  subnormals and signed zeros, every token with blocks of its own, against NumPy models of the CPU's
  steps with fused fp16 products, bit for bit; nothing written outside the outputs.
- `scripts/valhall_mesa_check.py`: every instruction encoded as Mesa's assembler does.
