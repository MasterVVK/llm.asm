# The prompt's experts on the Mali-G610 (`--gpu`)

`gpux.s` runs part of each layer's experts on the GPU, while the threads run the rest. The kernels are `mm_qk` (`shaders/KERNELS.md`): Q4_K gate/up, and Q4_K or Q5_K down. They give the CPU batch kernels' bits, so the logits do not depend on which experts ran on the GPU.

Without `--gpu` nothing runs differently. Without the kernels, the dispatches are empty jobs and those experts run on the threads.

## Where it plugs in

`moe_layer_batch` (`moe.s`) runs one layer's experts for all the tokens of a prompt. Both `moe_prefill` (v5) and `q35_prefill` (v6, v7) call it once per layer.

After the router and the counting sort, `gpux_select` picks the GPU's experts. The loop over experts then skips them, and after the loop `gpux_wait` reports whether the GPU's outputs are in `buf_my`. If they are not (no kernels, or a failure), a second pass of the loop runs those experts on the threads. Then `moe_acc_item` adds every token's outputs in its order of choice, as before.

Decode (`moe_ffn`) and the passes of up to 5 tokens (`moe_few`) do not change.

## Start (`gpux_init`, after `tp_init`)

`gpux_init` opens one GPU context for the run (`gpu_open`), with one compute queue group and its queue (`gpu_queue_init`). The context lasts for the run, including every request of `--serve`.

It allocates the GPU memory, about 160 MiB for Qwen3.6 or Qwen4 (`gpu_alloc_limit` set to exactly that):

| Buffer | Contents |
|---|---|
| ring | 2 slots × 32 MiB of tiles |
| gate/up rows, down outputs | a whole layer's: 8192 pair slots, 24 + 64 MiB |
| gate/up outputs, down rows | a batch's: 1024 slots |
| work lists | one per kind |
| descriptors | one uncached page: TSD, an SPD per kernel, a FAU table per kind |

It loads the kernels from `--gpu-kernels` (default `build/shaders`):
- `mm_q4k_gu` (K = dim), `mm_q4k_dn`, `mm_q5k_dn` (K = exp_dim);
- each is used only if its `.meta` says its type, its K and `meta work warp`;
- its SPD takes `spd_word0` and `preload_mask` from the meta.

If `mm_q4k_gu` is missing, none is used. If a down kernel is missing, its layers stay on the threads.

Last, it starts the GPU thread on its own CPU:
- `--gpu-cpu N`, or else the first CPU of the taskset mask that the pool leaves;
- with the pool on the four A76 and `taskset -c 0,4-7`, that is cpu0, an A55;
- `-t 3` with `--gpu-cpu 7` puts it on an A76.

## Which experts (`gpux_select`)

A layer goes to the GPU if:
- its gate/up is Q4_K;
- its down is Q4_K or Q5_K;
- its matrices are whole 64-row tiles.

Qwen4's IQ4_XS layers and Qwen3-30B's Q8_0 down layers stay on the threads.

Its experts with the most pairs then go to the GPU until `--gpu-share` percent of the layer's pairs (default 50; the GPU's 0.6 / 0.48 TOPS against the threads' 0.37 balance near 55–60 % before the copy). Each expert:
- needs at least 8 tokens;
- has its slots padded to a multiple of 4.

They form batches of at most 1024 slots and 128 experts whose tiles fit a slot (Qwen3.6, Qwen4: 2.25–2.375 MiB an expert, so 13–14), at most 16 batches and 8192 slots a layer.

## Who does what, and double buffering

The next layer's experts are only known after its router, which needs this layer's output. So the two slots alternate between the batches of one layer.

The GPU thread (on the A55 by default) does only what has to sit between the dispatches:
1. It makes batch 0's tiles.
2. For each batch b, it dispatches b's gate/up.
3. While the GPU runs it, the thread makes batch b + 1's gate/up tiles in the other slot.
4. Then SwiGLU and its quantization, and b's down dispatch; meanwhile the thread makes b + 1's down tiles.

The other slot was batch b − 1's, whose dispatches are done.

SwiGLU has a hook (`gx_kswiglu`) for a GPU kernel to take its place.

The pool does the rest, on the main thread's call:
- **The rows of every batch.** These are a job right after the choice (`gx_rows_item`, an item per expert), while the GPU thread makes batch 0's tiles; then `gx_rows_done` lets it dispatch.
- **The outputs.** These go into `buf_my` as a job after the wait (`gx_merge_item`). A scatter-output kernel could write `buf_my` itself: the hook is `gx_scatter`, and `buf_my` would then have to be GPU memory.

## The GPU thread's work

**Tiles** (`gxtile.s`, NEON). G4K/G5K come straight from the repacked copy that the CPU kernels read: the file's offsets plus `g_mm_delta`. Per 4-row group and super-block:
- the headers are decoded as `Q4K_DECODE` does;
- `Sj` and `Mj` are computed as `Q4K_SM2` does;
- for the codes: `LD4` of the 4-byte words, then `UZP1` / `UZP2` / `SLI #4` per row and sub-block;
- for G5K, the fifth bits are compressed into `F`.

A matrix's source is read once and in order, and the tiles are cleaned out of the CPU's caches.

**Rows** (the pool). `moe_q8_item`'s quantized rows are copied in groups of 4 slots, each group followed by its scale table (xs, xf per sub-block). The padding slots repeat their expert's last row. Each batch's dispatch takes its own part of the layer's rows.

**SwiGLU.** It runs on the gate/up outputs: `silu_mul`, then `quantize_core` into the same grouped layout, then the tables.

**Work lists.** One 16-byte entry per warp, ordered by expert, then tile, then group of 4 slots: tile offset, first slot, 4, first row. Entries of 0 slots pad the list to a multiple of 4.

**Dispatch.** The FAU table holds u0–u7 of KERNELS.md §6. The command stream is:
1. REQ_RESOURCE;
2. caches cleaned and invalidated;
3. SRT 0, FAU, SPD, TSD;
4. workgroups of 64 along x, one per 4 entries;
5. RUN_COMPUTE with task increment 4;
6. WAIT, caches cleaned;
7. SYNC_SET32 completion.

**Merge** (the pool). The outputs of the real slots are copied into `buf_my[t][j]`. `moe_acc_item` adds them in each token's order of choice.

## Coherence

The GPU is not coherent with the CPUs' caches, and the rule has two halves.

**Memory the GPU reads** (tiles, rows, work lists) is cleaned by the core that wrote it: DC CVAC over exactly what it wrote, then DSB, before the release that leads to the dispatch. The pool's rows job cleans before its done count; then come the main thread's `stlr` and the GPU thread's `ldar`.

**Memory the GPU writes** (`gx_gu`, `gx_out`) is never written by a CPU. Its readers clean and invalidate it (DC CIVAC, the only invalidation EL0 has) after the GPU's completion and before any load. Since no line of it is ever dirty, that only drops stale lines, in every core's cache.

The second half matters. SwiGLU once ran `silu_mul` in place on `gx_gu`, and the dirty lines it left in the caches were cleaned over the GPU's outputs for the next batch.
- In window 64, the GPU thread's own streaming of rows and outputs had evicted those lines in time.
- In window 65, rows and outputs had moved to the pool, and the logits differed.

SwiGLU now works on a private copy of each gate row.

## Failures and teardown

- **Failed dispatch or wait.** Any failure (a fault, or no completion within 2 s): that layer's GPU experts run on the threads, the thread ends, the context closes (`gpu_close`), and the GPU stays off for the rest of the run.
- **Failed start.** If `gpux_init` fails, the run is the CPU's alone.
- **End of the run.** `gpux_close` runs at the end of the run and of `--serve`.

## Calibration

`gpux_report` prints, after each prompt:
- layers, experts, pairs and batches;
- tile MiB and the time to make them;
- the pool's rows job (MiB, ms);
- SwiGLU and its quantization;
- the GPU thread's waits for the GPU;
- the pool's merge (MiB, ms);
- the threads' expert time;
- the main thread's wait.

`--gpu-layers` prints the same per layer. The share is right when the main thread barely waits and the GPU thread waits on the GPU rather than on its tiles.

`--gpu-check` keeps each layer's GPU outputs, lets the threads compute those experts again (the second pass), and compares the two bit for bit. It prints one line per layer:
- either "N values equal";
- or "D of N values differ", with the first difference: batch, expert, slot, token, choice, element and both words.

The run then goes on with the threads' outputs, so a single window can find where a difference starts.

## Checked offline

Under QEMU:
- `gx_tiles` gives `gpu_tiles(cpu_repack(rows))` of `scripts/valhall_qk.py` bit for bit for Q4_K and Q5_K, Qwen's shapes included.
- A 3-layer random `.asmbin` v5 was used, with Q4_K, Q5_K and Q8_0 down and 16 experts of 256, behind a fake kbase that runs KERNELS.md §1. These are test-only, not in the repository. On it:
  - the first slot the engine filled equals `gpu_tiles` of its expert, made from the model file;
  - the real `mm_qk`, assembled for K = 256 in `scripts/valhall_emu.py`, gives on the engine's buffers the fake's outputs bit for bit, for gate/up G4K, down G4K and down G5K;
  - the engine's logits and tokens are those of the commit before, at shares 30, 50 and 100, in batches of 64 slots (4–6 a layer), with a failing or a hanging dispatch, without kernels, without a device, and without `--gpu`.
