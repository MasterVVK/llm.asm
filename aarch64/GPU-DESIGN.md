# The prompt's experts on the Mali-G610 (`--gpu`)

`gpux.s` runs part of each layer's experts on the GPU, while the threads run the rest. The kernels are in `shaders/KERNELS.md`: `mm_qk` (Q4_K gate/up, Q4_K or Q5_K down; its scatter form writes each output row where a table says) and `swq8` (SwiGLU and its int8 quantization). They give the CPU's bits, so the logits do not depend on which experts ran on the GPU.

Without `--gpu` nothing runs differently. Without the kernels, the dispatches are empty jobs and those experts run on the threads.

## Where it plugs in

`moe_layer_batch` (`moe.s`) runs one layer's experts for all the tokens of a prompt. Both `moe_prefill` (v5) and `q35_prefill` (v6, v7) call it once per layer.

After the router and the counting sort, `gpux_select` picks the GPU's experts. The loop over experts then skips them, and after the loop `gpux_wait` reports whether the GPU's outputs are in `buf_my`. If they are not (no kernels, a failure, `--gpu-check`), a second pass of the loop runs those experts on the threads. Then `moe_acc_item` adds every token's outputs in its order of choice, as before.

Decode (`moe_ffn`) and the passes of up to 5 tokens (`moe_few`) do not change.

## Start (`gpux_init`, after `tp_init`)

`gpux_init` opens one GPU context for the run (`gpu_open`), with one compute queue group and its queue (`gpu_queue_init`). The context lasts for the run, including every request of `--serve`.

It allocates the GPU memory, about 175 MiB for Qwen3.6 or Qwen4 (`gpu_alloc_limit` set to exactly that):

| Buffer | Contents |
|---|---|
| ring | 2 slots × 32 MiB of tiles |
| gate/up rows, down outputs | a whole layer's: 8192 pair slots, 24 + 64 MiB (the outputs only for the merge and `--gpu-check`) |
| row table | a whole layer's: a u32 per slot (the scatter form) |
| gate/up outputs, down rows | a batch's: 4096 slots |
| work lists | one per kind, in two sets (by the batch's parity) |
| warm-up work list | `--gpu-warm` |
| descriptors | one uncached page: TSD, an SPD per kernel, a FAU table of 16 entries per kind and set |

It loads the kernels from `--gpu-kernels` (default `build/shaders`), each only if its `.meta` fits the model:
- `mm_q4k_gu` (K = dim), `mm_q4k_dn`, `mm_q5k_dn` (K = exp_dim): the type, K and `meta work warp`;
- `mm_q4k_dn_sc`, `mm_q5k_dn_sc`: the same and `meta out scatter`;
- `swq8`: `meta E` = exp_dim and its `meta threads_per_slot`;
- each SPD takes `spd_word0` and `preload_mask` from the meta.

If `mm_q4k_gu` is missing, none is used. A missing down kernel keeps its layers on the threads, a missing scatter form leaves the merge, a missing `swq8` SwiGLU on the threads.

Last, it starts the GPU thread and its helpers, each pinned to a CPU of its own:
- `--gpu-cpus LIST` (`0-2` or `0,1,2`): the GPU thread on the first, a helper on each other one; `--gpu-cpu N` is a list of one;
- by default cpu0, cpu1 and cpu2, those the taskset mask has and the pool leaves: with the pool on the four A76, three A55;
- else the first CPU the pool leaves, or the last one, shared (as before).

With `taskset -c 0,4-7` that is cpu0 alone; `taskset -c 0-2,4-7` (or none) gives the three.

## Which experts (`gpux_select`)

A layer goes to the GPU if:
- its gate/up is Q4_K;
- its down is Q4_K or Q5_K;
- its matrices are whole 64-row tiles.

Qwen4's IQ4_XS layers and Qwen3-30B's Q8_0 down layers stay on the threads.

Its experts with the most pairs then go to the GPU until `--gpu-share` percent of the layer's pairs (default 50). Each expert:
- needs at least 8 tokens;
- has its slots padded to a multiple of 4.

They form batches whose tiles fit a slot (Qwen3.6, Qwen4: 2.25–2.375 MiB an expert, so 13–14) of at most 4096 slots and 128 experts, at most 16 batches and 8192 slots a layer. The first batch takes at most 1024 slots: its tiles are made before the GPU starts, and while it runs the next one's are made.

The layer's path:
- SwiGLU by `swq8` when it is loaded, unless `--gpu-swiglu-cpu`;
- down by the scatter form into `buf_my` when it is loaded and `buf_my` is mapped on the GPU, unless `--gpu-merge`; else into `gx_out`, then the merge.

## `buf_my` on the GPU

The scatter form writes `buf_my[t][j]` itself. `buf_my` is the engine's memory, so its rows of the prompt are imported into the GPU's address space (`gx_import`):
- MEM_IMPORT of the user buffer, writable by the GPU (`gpu_import_rw`);
- the mmap of its cookie reserves the alias whose address is the GPU's (`gpu_import_mmap`);
- STICKY_RESOURCE_MAP pins the pages and maps them (`gpu_import_map`).

The import is kept while it holds the layer's rows, so once per prompt. A prompt whose rows lie outside it (`--serve`, or `q35_shift`'s base) gets its own; the old one is dropped first. At most 1 GiB is imported. If the import fails, that prompt's outputs go by the merge.

Releasing an import invalidates its pages in the CPUs' caches. Dirty lines there would be lost: `buf_my`'s and its neighbours' in the edge pages. So its pages are cleaned first (`gx_imp_clean`), while no thread writes them.

## Who does what, and double buffering

The next layer's experts are only known after its router, which needs this layer's output. So the two slots alternate between the batches of one layer.

**The GPU thread and its helpers.** The GPU thread submits and waits. Between those, it runs jobs on itself and its helpers (`gx_par`): a job is up to three segments of items, which the threads claim from a shared counter (items << 32 | next), and the last one done wakes the GPU thread. Items:
- tiles: per expert, chunks of tiles of about 256 KiB (`gx_tile_item`);
- SwiGLU without `swq8`: per group of 4 slots (`gx_sw_item`);
- the scatter form's outputs out of the caches: per group of 4 slots (`gx_inv_item`).

Each item cleans what the GPU will read before it counts itself done.

**Per layer.**
1. The threads make batch 0's tiles; the pool writes the rows of every batch meanwhile.
2. For each batch b, one submission: gate/up, then `swq8`, then down. Between two dispatches: the WAIT for the one before, then the GPU's caches cleaned and invalidated.
3. Batch 0 is submitted, the threads make batch 1's tiles in the other slot, and batch 1 is queued behind batch 0: the GPU runs the batches back to back, with no round trip through the CPU between them.
4. When batch b is done (batch b + 1 runs), the threads make batch b + 2's tiles in its slot and drop its output rows from the caches; then batch b + 2 is queued.

The work lists and FAU tables of the two queued batches are in two sets, by their parity; the GPU's intermediate buffers (`gx_gu`, `gx_dn`) are used in turn, since a queue runs its submissions in order.

Without `swq8`: b's gate/up (meanwhile b + 1's gate/up tiles), SwiGLU on the threads, b's down (meanwhile b + 1's down tiles).

**The pool**, on the main thread's call:
- **The rows of every batch.** A job right after the choice (`gx_rows_item`, an item per expert). With the scatter form also the row table and the cleaning of the pairs' rows of `buf_my`. Then `gx_rows_done` lets the GPU thread submit.
- **The merge**, without the scatter form: the outputs into `buf_my` after the wait (`gx_merge_item`).

## The work

**Tiles** (`gxtile.s`, NEON). G4K/G5K come straight from the repacked copy that the CPU kernels read: the file's offsets plus `g_mm_delta`. Per 4-row group and super-block:
- the headers are decoded as `Q4K_DECODE` does;
- `Sj` and `Mj` are computed as `Q4K_SM2` does;
- for the codes: `LD4` of the 4-byte words, then `UZP1` / `UZP2` / `SLI #4` per row and sub-block;
- for G5K, the fifth bits are compressed into `F`.

An item reads its rows of the source once and in order.

**Rows** (the pool). `moe_q8_item`'s quantized rows are copied in groups of 4 slots, each group followed by its scale table (xs, xf per sub-block). The padding slots repeat their expert's last row.

**SwiGLU.** `swq8` (KERNELS.md §12), or on the threads: `silu_mul` on a copy of the gate, then `quantize_core` into the same grouped layout, then the tables.

**Work lists.** One 16-byte entry per warp, ordered by expert, then tile, then group of 4 slots: tile offset, first slot, 4, first row. Entries of 0 slots pad the list to a multiple of 4.

**Row table.** A u32 per slot: `t · n_used + j` of its pair; a padding slot takes its expert's last pair's row (KERNELS.md §13).

**Command stream** of a batch:
1. REQ_RESOURCE; STORE_STATE of the GPU's timestamp and cycle counter;
2. per dispatch: the caches cleaned and invalidated, the WAIT for it; SRT 0, its FAU table, SPD, TSD; its workgroups of 64 along x; the timestamp and cycle counter; RUN_COMPUTE with task increment 4; the WAIT for it; the timestamp and cycle counter;
3. the caches cleaned, the WAIT for it; the timestamp and cycle counter;
4. SYNC_SET32 completion.

The STORE_STATEs are synchronous (no wait mask) and go into the event page after the sync object, a set per batch parity; the GPU thread reads them after the batch's completion (`gx_ts_collect`).

## Coherence

The GPU is not coherent with the CPUs' caches, and the rule has two halves.

**Memory the GPU reads** (tiles, rows, work lists, the row table) is cleaned by the core that wrote it: DC CVAC over exactly what it wrote, then DSB, before the release that leads to the dispatch.

**Memory the GPU writes** has no dirty line in a CPU's cache while it does, and its readers clean and invalidate it (DC CIVAC, the only invalidation EL0 has) after the GPU's completion and before any load:
- `gx_gu` and `gx_out` are never written by a CPU;
- `buf_my` is: the threads write the rows of the CPU's pairs, and the second pass those of the GPU's. Rows are 8 KiB, so they share no line. The rows job cleans the rows of the GPU's pairs before the dispatch (CPUs wrote them in earlier layers), and after it the helpers clean and invalidate them before `moe_acc_item` reads them.

The second half matters. SwiGLU once ran `silu_mul` in place on `gx_gu`, and the dirty lines it left in the caches were cleaned over the GPU's outputs for the next batch.
- In window 64, the GPU thread's own streaming of rows and outputs had evicted those lines in time.
- In window 65, rows and outputs had moved to the pool, and the logits differed.

## Failures and teardown

- **Failed dispatch or wait.** Any failure (a fault, or no completion within 2 s): that layer's GPU experts run on the threads, the threads end, and the context closes. `gpu_close` terminates the queue and the group before it releases the import, so the GPU writes nothing into `buf_my` after; the import's pages are cleaned before. The GPU stays off for the rest of the run.
- **Failed start.** If `gpux_init` fails, the run is the CPU's alone.
- **End of the run.** `gpux_close` runs at the end of the run and of `--serve`.

## Calibration

`gpux_report` prints two lines after each prompt. The first one has:
- layers, experts, pairs, batches, and of these with SwiGLU on the GPU and into `buf_my`;
- tile MiB and the threads' time making them (a sum over the threads), and the GPU thread's time in jobs of the threads (wall);
- the pool's rows job (MiB, ms);
- SwiGLU and its quantization on the threads (sums);
- the output rows dropped from the caches (a sum);
- the GPU thread's waits for the GPU;
- the pool's merge (MiB, ms);
- the threads' expert time;
- the main thread's wait.

The second one has the GPU's own times, from its timestamps and cycle counter:
- busy per kernel (gate/up, SwiGLU, down), and its clock: cycles per microsecond of busy time;
- its submissions' time from start to end, and the idle time between them within each layer;
- the GPU thread's time for its jobs, and from each job's start to its first submission;
- devfreq's clock (`/sys/class/devfreq/fb000000.gpu/cur_freq`, read only), sampled by the GPU thread at each job's start and end and at each submission: the least and the greatest;
- the warm-up, if any: submissions, time, devfreq before and after.

`--gpu-layers` prints both per layer (devfreq: the job's first sample, least, greatest), and the import's size and time. The share is right when the main thread barely waits and the GPU thread waits on the GPU rather than on its jobs. A layer whose GPU busy time is far below the GPU thread's waits had the GPU idle; a clock well below devfreq's greatest means it ran slowly.

`--gpu-warm MS` (off by default) is for a slow first layer: in the layer before a prompt's first GPU layer, the GPU thread keeps the GPU busy with gate/up's kernel over a work list of its own until that layer's job comes, or MS ms. Neither clocks nor governors are touched.

`--gpu-check` keeps each layer's GPU outputs (with the scatter form, copied from `buf_my` into `gx_out` by the pool), lets the threads compute those experts again (the second pass), and compares the two bit for bit. It prints one line per layer:
- either "N values equal";
- or "D of N values differ", with the first difference: batch, expert, slot, token, choice, element and both words.

The run then goes on with the threads' outputs, so a single window can find where a difference starts.

## Checked offline

Under QEMU:
- `gx_tiles` gives `gpu_tiles(cpu_repack(rows))` of `scripts/valhall_qk.py` bit for bit for Q4_K and Q5_K, Qwen's shapes included.
- A 3-layer random `.asmbin` v5 was used, with Q4_K, Q5_K and Q8_0 down and 16 experts of 256, behind a fake kbase that runs KERNELS.md §1, `swq8` with the CPU's own steps and the scatter form through the import's alias. These are test-only, not in the repository. On it:
  - the real `mm_qk`, its scatter form and `swq8`, assembled for K = E = 256 in `scripts/valhall_emu.py`, give on the engine's buffers the fake's outputs bit for bit (gate/up G4K, down G4K and G5K, padding slots included), and the engine's `swq8` constants are `valhall_swq8.fau`'s;
  - the engine's logits and tokens are those of the commit before: at shares 30–100; with one thread or three or four; in batches of 64 slots (4–6 a layer) with one tile an item; with the job run only at the wait (so a slot written too early would show); with `--gpu-swiglu-cpu`, `--gpu-merge`, without the new kernels, with a failing import; with `--gpu-check` (equal) and a flipped output (found); with a failing or a hanging dispatch; without kernels, without a device, and without `--gpu`;
  - three `--serve` prompts import, import again and reuse `buf_my` with the same tokens;
  - with the fake running each queued submission only when its wait comes, a build that made batch b + 2's tiles before batch b was done gives other logits, the engine the same ones (in batches of 64 slots, and of 32 then 128);
  - `--gpu-warm` before a first GPU layer that is not layer 0 changes nothing in the logits.
