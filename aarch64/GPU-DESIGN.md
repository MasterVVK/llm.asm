# The prompt's experts on the Mali-G610 (`--gpu`)

`gpux.s` runs part of each layer's experts on the GPU, while the threads run the rest. The kernels are in `shaders/KERNELS.md`: `mm_qk` (Q4_K gate/up, Q4_K or Q5_K down; its scatter form writes each output row where a table says; as `mm_iq4_gu`, IQ4_XS gate/up on G8 tiles) and `swq8` (SwiGLU and its int8 quantization). They give the CPU's bits, so the logits do not depend on which experts ran on the GPU.

With Qwen4 the GPU also computes the router's logits, pass by pass during the prompt (`mvb_k2048`, KERNELS.md section 15: the layers' BF16 router rows times the experts' input rows, with the bits of `moe_dot4_a16`). See "The router's logits" below. And it computes the scores of the prompt's attention, pass by pass (`aqk_d256`, KERNELS.md section 16: q · K with the bits of `ap_scores`); the softmax and the sum over V stay on the threads. See "The attention's scores" below. With the same kernel it computes PLE's keys and values from the prompt's start, in chunks, while it has nothing else to do (the bits of `moe_dot4_bf16`). See "PLE's keys and values" below.

With Qwen3.6 and Qwen4 it also runs half of DeltaNet's value heads in each pass of the prompt (`dnh`, KERNELS.md section 17, `gxdnh.s`), while the threads run the other half. See "DeltaNet's heads" below.

Without `--gpu` nothing runs differently. Without the kernels, the dispatches are empty jobs and those experts run on the threads; without `mvb_k2048` the router and PLE run on the threads, as before; without `aqk_d256` (or with `--gpu-attn-cpu`) the attention's scores; without `dnh` (or with `--gpu-dnh 0`) DeltaNet's heads.

## Where it plugs in

`moe_layer_batch` (`moe.s`) runs one layer's experts for all the tokens of a prompt. Both `moe_prefill` (v5) and `q35_prefill` (v6, v7) call it once per layer.

After the router and the counting sort, `gpux_select` picks the GPU's experts. The loop over experts then skips them, and after the loop `gpux_wait` reports whether the GPU's outputs are in `buf_my`. If they are not (no kernels, a failure, `--gpu-check`), a second pass of the loop runs those experts on the threads. Then `moe_acc_item` adds every token's outputs in its order of choice, as before.

Before the router's items, `gpux_rwait` says whether the GPU's logits of the layer are there (`q35_prefill` posted them after each pass's MLP mixer). If so, `moe_rsel_item` makes the choices and weights from them; else `moe_router_item` computes them on the threads, as before.

In an attention layer's pass of `q35_prefill`, `qa_item` also writes each token's K rows and q in the kernel's order, `gpux_apost` posts a job per head group after it, and the items of `attn_pair_item` wait for their group's job and take its scores for the softmax (`ap_gsc`); else they compute them, as before.

In each pass of a DeltaNet layer, `q35_prefill` calls `gx_dheads` where the heads' job of the pool was: the pool's heads alone, as before, or with the GPU's; after the layer's passes `gx_dlend` puts the GPU heads' state back into the slots (see "DeltaNet's heads").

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
| descriptors | one uncached page: TSD, an SPD per kernel, a FAU table of 16 entries per kind and set, the warm-up's, the router's, the attention's and PLE's |

With `mvb_k2048`, two more for the router (`gx_rinit`) and two for PLE (`gx_pinit`, with Qwen4's PLE rows in BF16 and `--gpu-ple` not 0), `gpu_alloc_limit` raised by them, outside that table:

| Buffer | Contents |
|---|---|
| router tiles | every layer's router in B16T tiles: 40 MiB for Qwen4 (256 × 2048 BF16 a layer) |
| router logits | [token][expert] f32 of up to min(max_seq, 16384) tokens (1 KiB a token), then the work list of a pass (8 tiles × 256 tokens × 16 bytes) |
| PLE tiles | the PLE layer's keys (8192 rows) and values (2048 rows) in B16T tiles: 40 MiB |
| PLE data | e of two chunks (2 × 64 rows of 2048 f32, 1 MiB), a chunk's work list (320 tiles × 64 tokens × 16 bytes), then the outputs [token][10240] f32 of up to min(max_seq, 2048) tokens (40 KiB a token, 80 MiB at 2048) |

With every kernel that makes 24 allocations: `GPU_MAX_ALLOCS` is 32.

With `aqk_d256`, one more allocation in four parts (`gx_ainit`, after `gx_rinit`, `gpu_alloc_limit` raised by it; one, as `gpu.s` keeps at most 24 allocations and with every kernel the queue's, the experts' and the router's take 23; S is max_seq in whole blocks of 8 positions, at most 4096 (GX_ASMAX) and the budget of QSA's indexer, 2048 for Qwen4; B the tokens of a pass, 256 with `--npu`, else 32):

| Buffer | Contents |
|---|---|
| K' | every attention layer's K rows in the kernel's order, S a kv head: 40 MiB for Qwen4 at S = 2048 (20 MiB at `-c 1024`) |
| Qmix | a pass's q in the kernel's order, B × n_heads rows of D floats: 4 MiB with `--npu` |
| scores | [token][head][S] f32 of a pass: 32 MiB at S = 2048 with `--npu` (4 MiB without) |
| work list | a job's, up to B · S / 8 entries of 16 bytes |

It loads the kernels from `--gpu-kernels` (default `build/shaders`), each only if its `.meta` fits the model:
- `mm_q4k_gu` (K = dim), `mm_q4k_dn`, `mm_q5k_dn` (K = exp_dim): the type, K and `meta work warp`;
- `mm_q4k_dn_sc`, `mm_q5k_dn_sc`: the same and `meta out scatter`;
- `mm_iq4_gu` (K = dim): `type iq4`, K and `meta work warp`;
- `swq8`: `meta E` = exp_dim and its `meta threads_per_slot`;
- `mvb_k2048` (the router's and PLE's): `meta work warp`, `meta K` = dim and `meta tile_bytes` = 64 dim;
- `aqk_d256`: `meta work warp`, `meta D` = head_dim, `meta heads 4` and `meta positions 8`;
- each SPD takes `spd_word0` and `preload_mask` from the meta.

If `mm_q4k_gu` is missing, none of the experts' kernels is used. A missing down kernel keeps its layers on the threads, a missing scatter form leaves the merge, a missing `swq8` SwiGLU on the threads, a missing `mm_iq4_gu` the layers with IQ4_XS gate/up on the threads. `mvb_k2048` and `aqk_d256` are loaded with or without the experts' kernels; missing, the router or the attention's scores stay on the threads.

Last, it starts the GPU thread and its helpers, each pinned to a CPU of its own:
- `--gpu-cpus LIST` (`0-2` or `0,1,2`): the GPU thread on the first, a helper on each other one; `--gpu-cpu N` is a list of one;
- by default cpu0, cpu1 and cpu2, those the taskset mask has and the pool leaves: with the pool on the four A76, three A55;
- else the first CPU the pool leaves, or the last one, shared (as before).

With `taskset -c 0,4-7` that is cpu0 alone; `taskset -c 0-2,4-7` (or none) gives the three.

## Which experts (`gpux_select`)

A layer goes to the GPU if:
- its gate/up is Q4_K, or IQ4_XS with `mm_iq4_gu` loaded (below; without the kernels the empty jobs take both);
- its down is Q4_K or Q5_K;
- its matrices are whole 64-row tiles.

So all 40 of Qwen4's layers qualify; Qwen3-30B's Q8_0 down layers stay on the threads.

Its experts with the most pairs then go to the GPU until `--gpu-share` percent of the layer's pairs. By default (`auto`) that share follows the times of the layers before (`gx_adapt`): with C the time of the threads' experts, G that of the GPU's, both from when the rows were there, and S the layer's share, the next layer of the kind (gate/up in G4K, or in G8) gets S plus half of (C − G) / (C / (100 − S) + G / S), by at most 10 percent. The outputs do not depend on the share, so no two runs differ but in time. Each expert:
- needs at least 8 tokens;
- has its slots padded to a multiple of 4.

They form batches whose tiles fit a slot (Qwen3.6, Qwen4: 2.25–2.375 MiB an expert, so 13–14; Qwen4's IQ4_XS layers 3.125 MiB, so 10) of at most 4096 slots and 128 experts, at most 16 batches and 8192 slots a layer. The first batch takes at most 1024 slots: its tiles are made before the GPU starts, and while it runs the next one's are made.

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

## IQ4_XS gate/up (G8)

Qwen4-35B-A3B's first 8 layers have IQ4_XS gate/up and Q5_K down. Gate/up runs on the GPU from G8 tiles (`shaders/KERNELS.md` section 14) by `mm_iq4_gu`, down by the G5K path as in the other 32 layers. Everything else is Q4_K's: the share, the batches, the rows, `swq8`, the scatter into `buf_my`, the coherence rules, `--gpu-check`, `--gpu-layers`. Three things differ, all chosen per layer by `gpux_select` (`gx_g8`, `gx_kgu`):

- **The tile maker.** `gx_tile_item` calls `gx_tiles8` for gate/up instead of `gx_tiles`.
- **The sizes.** A G8 tile of 64 rows is 72 K bytes against G4K's 48 K (`gx_tb_gu`; the work list's tile offsets follow it). An expert's gate/up is 2.25 dim exp_dim bytes instead of 1.5 (`gx_gu_bytes`): at Qwen4's shapes 2.25 MiB, and with G5K down 3.125 MiB an expert against 2.375. A ring slot of 32 MiB holds 10 of them (13 in the Q4_K layers), so a layer's 16 batches take at most 160 experts. An item of the threads is one tile (144 KiB of G8; G4K two of 96 KiB), 16 items an expert's gate/up.
- **The kernel.** Gate/up's dispatch runs `mm_iq4_gu` with u6 = 4608 (2 G8 records); the kernel reads neither u5 nor u6, the other uniforms are `mm_q4k_gu`'s.

`--gpu-warm` still warms the GPU up with `mm_q4k_gu`, and is also posted before an IQ4_XS layer that qualifies. With Qwen4 the first GPU layer of a prompt is now layer 0, so no layer of the prompt runs before it to warm up in (the warm-up used to run in layer 7, before layer 8).

**Making G8** (`gx_tiles8`, for the A55 helpers as `gx_tiles`). Per 4-row group and super-block, 576 source bytes give 8 records' lane pieces, 1152 bytes:
- the 64-byte header: `fcvtl` of the 4 rows' fp16 `d`; per block pair, `S_j` of both sub-blocks by `IQ4X_S2`'s instructions (`sxtl`, `scvtf` of the signed scales, `fmul` by `d`), the bits the CPU's batch kernel uses;
- the codes: `LD4` of the pair's 4-byte words (as for G4K), which gives each row's 32 code bytes in k order; then per sub-block `AND #15` (low nibbles) or `USHR #4` (high) and a `TBL` in the IQ4_NL grid (`iq4_kv`), one 16-byte store per row and half;
- per pair of sub-blocks 61 instructions, 18 stores of 16 bytes;
- the 4 groups whose lane pieces share 64-byte lines (lanes 4m .. 4m + 3) go together, super-block by super-block, so each line of a tile is written whole within 4.5 KiB of stores. Group by group, as `gx_tiles` goes, a group writes 16 bytes into each of 576 lines of its tile at K = 2048 (36 KiB, more than an A55's 32 KiB L1; G4K's 384 lines are 24 KiB). The source is still read once, in 4 streams.

The cost per byte, from the instructions (the A55 has not run it yet):

| per 4-row group and super-block | G4K (`gx_tiles`) | G8 (`gx_tiles8`) |
|---|---|---|
| source bytes read | 576 | 576 |
| instructions | 339 | 253 |
| bytes written (16-byte stores) | 768 (48) | 1152 (72) |
| instructions per source byte | 0.59 | 0.44 |
| instructions per byte written | 0.44 | 0.22 |

So per source byte G8 takes 25% fewer instructions but writes 1.5 times the bytes, all of them cleaned to the point of coherency after. An expert's gate/up at Qwen4's shapes reads the same 1.125 MiB and writes 2.25 MiB of G8 instead of 1.5 MiB of G4K. If the A55 is bound by its instructions, it makes an IQ4_XS expert's gate/up in about 0.75 times a Q4_K one's time; if by the writes, in up to 1.5 times. `--gpu-layers` gives both (tile MiB and ms per layer: layers 0-7 against 8-39).

## The router's logits (`mvb`)

Qwen4's routers (256 rows of 2048 a layer, in BF16 rows since `q4_rows_bf16`) cost the prompt about 0.4-0.45 s on the threads (`moe_router_item`, in MOE_PROF's slot 0). The GPU computes them pass by pass instead, while the threads and the NPU go on.

**Tiles**, once (`gx_rinit`, at the end of `gpux_init`). When `mvb_k2048` is loaded, the experts are whole tiles of 32 rows and every layer's router is in BF16 rows, the pool turns the routers into B16T tiles (`gx_rt_item`; KERNELS.md section 15):
- a tile is 32 rows, 64 K bytes (128 KiB at K = 2048), 8 a layer;
- per 16 values `k = 16 c ..`, one KiB of four planes of 256 bytes;
- lane L's 16 bytes in each plane: row 2 L's k 0-7, then its k 8-15, then row 2 L + 1's the same.

They stay for the run (40 MiB for Qwen4). Otherwise the router stays on the threads, with a message.

**Per prompt** (`gpux_rbegin`, before the layers of `q35_prefill`). The GPU takes the prompt's router when:
- the prompt runs at least 32 tokens (MAX_BATCH: fewer are faster on the threads, and `--mtp-spec`'s passes stay there) and at most the logits' 16384;
- its rows of `buf_mbxb` are in the GPU's address space. That is a second import (slot 1 of `gpu.s`; `buf_my`'s is slot 0), kept while it holds the prompt's rows, as `buf_my`'s. It is made once the GPU thread is idle (`gx_idle`, which also ends a warm-up). It is writable by the GPU, as `buf_my`'s, though `mvb` only reads it: see "Coherence" for why it must not be read-only.

**Per pass.** After the MLP mixer (`q4_pf_mix` on the threads, `q35_mixn` with the NPU) the pass's rows of `buf_mbxb` hold the experts' input. `q35_prefill` posts a job to the GPU thread's queue (`gpux_rpost`: the layer, B tokens, the pass's first row; `gx_rq`, 256 jobs, in order) and goes on with the shared expert and the next pass.

**The GPU thread** runs the queue's jobs first whenever it wakes (`gx_rq_drain`), then the job of that generation, if any (a layer's experts, a warm-up). A post is a new generation without a job, as is `gx_idle`'s. The order is natural: a layer's jobs are posted before its experts' job, which comes only after they are done. A job (`gx_run_router`):
- the work list, an entry per warp (16 bytes): per tile T, per token t of the pass: the tile's offset in the layer's tiles, t, its output row (the token's row of the prompt), the tile's first row 32 T. Per group of 4 tiles, token after token, so that a workgroup's 4 warps share the token's x: in GPU window 9 (`gputest kq`, about 1000 MHz) a pass of 256 tokens took 2.56 ms so, against 7.04 ms tile after tile (a build with `--defsym GX_RORDER=0`), which reads x again for every tile;
- the FAU table: u0 the logits, u1 the layer's tiles, u2 the pass's first row of `buf_mbxb` at the import's GPU address, u3 a row's bytes, u4 the work list, u5 M (256) | entries << 32;
- one submission, as a batch's: REQ_RESOURCE, the timestamps (a set of their own), the caches cleaned and invalidated, the dispatch (8 B warps, workgroups of 4), the caches cleaned, the completion; then the wait.

**In the expert phase** `moe_layer_batch` waits for every job (`gpux_rwait`; the last pass's ran during its shared expert). If the layer's jobs covered all its tokens, `moe_rsel_item` takes each token's logits out of the CPUs' caches (DC CIVAC), copies them onto the stack and makes the choices and weights there with `moe_router_item`'s own code. The int8 rows and the counting sort follow as before.

**Bits.** `mvb` does `moe_dot4_a16`'s steps: the BF16 widened exactly, 16 FMA chains from +0 per output (chain j takes k = 16 c + j), then `DOT4SUM`'s adds in its order. The choices come from the same logits by the same code, so everything after them is the threads' run.

**The threads' router** (`moe_router_item`) runs instead:
- without `mvb_k2048`, without the BF16 routers, without `--gpu` or a device;
- for prompts below 32 tokens or above 16384;
- when the import fails (for that prompt);
- with `--gpu-check`, which compares the two;
- for the layer of a failed router dispatch; the GPU is then off for the rest of the run, as for the experts;
- from a layer whose logits came back all zero (`gx_rzero`, below) to the end of the run.

**A self-check.** After a layer's jobs `gpux_rwait` looks at the logits of each job's first token (out of the caches first; the attention's jobs in the queue between them are skipped). A router of real weights never gives exactly +0 for all 256 experts of a token, so a job whose row is all +0 means the GPU did not see the weights or the input. Then "ERROR: the router's logits of layer L came back all zero (row R)" is printed, that layer's router runs on the threads, and so do the rest of the run's (with `--gpu-check` the layer is still compared). It costs a few KiB a layer.

## The attention's scores (`aqk`)

In Qwen4's 10 attention layers the scores, q · K of every token, query head and position up to its own, take about half of the prompt attention's time on the threads (KERNELS.md section 16). The GPU computes them pass by pass, a head group of 4 query heads at a time; the pool's items take them for the softmax and the sum over V, which stay on the threads.

**Buffers**, once (`gx_ainit`, at the end of `gpux_init`, the table above): when `aqk_d256` is loaded and the model is a q35 hybrid whose query heads make groups of 4 within a kv head (Qwen4: 16 heads over 2 kv heads, 4 groups). They are kbase's own memory, CPU-cached, not imports.

**Per prompt** (`gpux_abegin`, after `gpux_rbegin`). The GPU takes the prompt's attention when it runs at least 16 tokens (GX_AMIN) from a start below S, and not with `--gpu-attn-cpu`. A prompt that extends the last one (`--serve`'s snapshots) starts past position 0: the K' rows of the positions before it come from the KV cache first (`gx_akfill_item`, a pool job per layer, kv head and 64 positions).

**Per pass** (`gpux_apre`, before `qa_item`). After a token's K and V went into the cache, `qa_item` writes:
- its K' rows (`aqk_kput`), from the cache rows that `kv_store` just wrote, so where the GPU has the attention of an f16 cache (Qwen3.6's) the f16 values widened exactly, as `ap_cvt` gives them to the CPU's kernels; every pass of the prompt writes them, the passes left to the CPU too, for the later passes;
- when the pass's scores go to the GPU, its Qmix (`aqk_qput`), from its q rows after QK-norm and RoPE, where `attn_pair_item` reads them;
- each cleaned (DC CVAC).

A pass's scores go to the GPU when it has at least 16 tokens, all of them below S. Then `gpux_apost` posts a job per head group to the GPU thread's queue (`gx_rq`, behind the router's jobs; GX_RQ_ATT, bit 31, in the layer's word): 4 jobs a pass for Qwen4.

**A job** (`gx_run_attn`, the GPU thread):
- the work list, an entry per warp (16 bytes): per band of 16 tokens, per block j of 8 positions up to the band's last token's, per token of the band whose own positions reach the block: the token's Qmix offset, the block's K' offset, the output index, 0. A job is one head group, so a band of 16 tokens reads the same q (64 KiB) and K' rows as a band of 8 tokens over both groups of a kv head, GPU window 10's fastest order (`band8`; below). The list is group 0's: the FAU's bases take the other groups' offsets (Qmix + 16 D g floats, K' of the group's kv head, the scores + 4 S g floats), so one list serves every group and layer of a pass at the same first position and length, made by the first job (`gx_awl_key`) and cleaned;
- the FAU table: u0 the scores, u1 Qmix, u2 the layer's K', u3 the work list, u4 S | entries << 32, u5 `tp_scale`'s bits;
- one submission as the router's (REQ_RESOURCE, a set of timestamps of its own, the caches cleaned and invalidated, the dispatch of a workgroup per 4 entries, the caches cleaned, the completion), and its wait;
- the self-check (below); then the job counts as done (`gx_rq_done`), and every waiter is woken.

**The items.** While the GPU computes, `attn_pair_item`'s items go head group by head group (each group's last tokens first, as before), so the pool starts on group 0's while the GPU computes the others. An item waits for its group's job (`gx_await_group`: count `gx_aq_base + g + 1` of `gx_rq_done`, a futex). If the scores came, it skips its scores phase: before each token's softmax `ap_gsc` cleans and invalidates the token's rows of its two heads in the GPU's buffer (DC CIVAC) and copies them into its own score rows; the softmax and the sum over V run as before. `gpux_apass_end` ends the pass once every job of it is done: the next pass writes Qmix again.

**Bits.** `aqk` takes the steps of `ap_scores4` and `ap_scores`: 16 FMA chains from +0, DOT4SUM's adds in its order, the `fmul` by the scale. The softmax gets the words the threads would have computed, so everything after it is the threads' run.

**Rates.** In GPU window 10 `aqk_d256` gave the CPU's bits in every case. Qwen4's last pass of 886 tokens (222 tokens over up to 886 positions, 708 M FMA lanes) took 5.79 ms in the order `band8`, 5.87-6.00 ms in `band16` (both groups of a kv head in each) and 23.9 ms token after token; the last pass of 2048 tokens 16.7 ms in both band orders and 140 ms token after token: about 121 G FMA/s. The threads compute the scores at about 42 G FMA/s on the four A76. So the GPU computes all 4 groups of a pass, and the pool should wait only for a pass's first job: each later group comes well before the pool is done with the softmax and the sums of the group before. The board has not run the engine's path yet.

**The threads' scores** (the CPU's path) run instead:
- for Qwen4 with `--kv f16`, whose attention `attnh.s` computes on the threads in half precision (`gx_ainit` then makes none of these buffers);
- without `aqk_d256`, without `--gpu` or a device, with `--gpu-attn-cpu` (a `--serve` request: bit 9 of its flags with bit 15);
- for prompts of fewer than 16 tokens (`--mtp-spec`'s passes among them), for passes of fewer than 16 tokens (a prompt's last tokens), and past S (QSA's sparse attention, or past 4096 positions);
- with `--gpu-check`, which compares the two;
- for the pass of a failed dispatch; the GPU is then off for the rest of the run, as for the experts;
- from a head group whose scores came back all zero (`gx_azero`, below) to the end of the run.

**A self-check.** After a job the GPU thread looks at the pass's first token's scores of the group's 4 heads (out of the caches first). Real q and K never give exactly +0 for all of them, so all +0 means the GPU did not see its input: that group's items take the threads' scores, and at the pass's end "ERROR: the attention's scores of layer L came back all zero (head group g): ..." is printed and the attention stays on the threads for the rest of the run.

## DeltaNet's heads (`dnh`, `gxdnh.s`)

DeltaNet's heads (`dnb_head_item`: each of the 32 value heads over a pass's tokens in turn, its state in its slot) took 1.33 s of window 75's prompt on the four A76, 6.24 µs a head-token and core. `dnh` (KERNELS.md section 17) runs a head's pass with the bits of `dn_head_core` before its gated norm. GPU window 11 (`gputest kq`, about 1000 MHz, every output the CPU's bits) gave 11.8 ms for the 32 heads of a pass of 256 tokens, 5.76 µs a head-token and core: about the four A76's rate, and linear in the heads (16 heads: 5.9 ms). The GPU idles in that phase, so each pass splits the heads: 16-31 on the GPU, 0-15 on the threads meanwhile (`--gpu-dnh N`: the last N heads, default 16; with four threads a head is an item of 1.6 ms on an A76, so 16 each way balances).

**Start** (`gx_dinit`, the end of `gpux_init`). When the model is v6 or v7 with 16 key heads and 32 value heads of 128 (`dnh.bin`'s shapes: rows of buf_dnb of 48 KiB, `meta nkh/nvh/row/qrow`), `--gpu-dnh` is 1-32 and `dnh` loads from `--gpu-kernels`: its code (executable memory), and one buffer of GPU memory of its own, CPU-cached (19.1 MiB at 16 heads, `gpu_alloc_limit` raised by it):

| Part | Contents |
|---|---|
| descriptors | its SPD, a TSD, its FAU table (9 entries), its timestamps |
| gates | per token and value head 16 bytes: decay, beta, kq of its key head, 0 |
| rows | per token buf_dnb's row layout (48 KiB): q and k of the 16 key heads, v of the GPU's heads |
| o | per token 16 KiB (buf_batt's layout): o of the GPU's heads before the gated norm |
| states | X0, X1 and Z, G heads each: Z stays zero |

Nothing else of `gpux.s` changes: the job is posted to a mailbox of its own, which the GPU thread drains after the router's queue (`gx_dq_drain`).

**Per prompt** (`gx_dbegin`, before the layers of `q35_prefill`): the GPU takes the heads of a prompt of at least 32 tokens (MAX_BATCH), never in `--mtp-spec`'s or `--lookup`'s passes (`dn_delta`, `dn_rkeep`, `qp_g1`: their heads keep sets of slots of their own).

**Per pass** (`gx_dheads`, in place of the heads' `tp_for`):
1. the prep, a job of the pool (`gx_dprep_item`, per token): kq of each key head in `dn_head_core`'s order (`dn_kq`), the gate records of heads 16-31 (decay and beta from `qp_gates`), the token's q, k and those heads' v copied into its row of the buffer; then cleaned;
2. the job to the GPU thread: one submission, one dispatch of 16 workgroups a head; the first pass of a layer reads Z (a prompt from position 0, whose slots `q35_prefill` zeroed) or X0 (`--serve`'s prompt that extends the last one: the threads copy the slots into X0 first, `gx_din_item`); each pass writes the other one of X0 and X1, so a failed pass leaves its input whole;
3. the threads' heads 0-15 meanwhile (`dnb_head_item`);
4. the wait; then per token, a job of the pool (`gx_dgn_item`): o of heads 16-31 out of the caches into buf_batt, and the gated norm there (`dn_gnorm`: the end of `dn_head_core`, now with a label of its own; the instructions of the CPU's path are unchanged).

**Per layer** (`gx_dlend`, after the layer's passes, before its experts): the threads copy the final state of heads 16-31 back into the layer's slots (`gx_dback_item`, out of the caches first), where decode, the snapshots of `--serve` and the next prompt find it. So the GPU's state lives for one layer's passes: 3 × G × 64 KiB of GPU memory, not 30 layers' worth.

**Bits.** `dnh` gives `dn_head_core`'s o and state bit for bit (KERNELS.md section 17: the emulator, the CPU's code under QEMU, the board); kq, the gates and the gated norm are the threads' own code. So the logits do not depend on which heads ran on the GPU.

**Coherence.** What the GPU reads (descriptors, gate records, rows, the states copied in) is cleaned by the core that wrote it before the job is posted. What it writes (o, X0, X1, its timestamps) no CPU writes, and its readers clean and invalidate it (DC CIVAC) after the job and before any load: the norm items (o), the copies back (the state), the checks.

**`--gpu-check`**: the threads run all 32 heads, as without the GPU, the GPU its 16 from its own state; after each pass the GPU's o, gated by the threads into memory of its own (so what the run would use: a last-bit difference before the norm that its rounding absorbs is not seen), and its state are compared with the threads', word for word, a line per layer: "gpu check dnh l=L: N values equal", or "D of N values differ; the first: pass P, o of token t, head j, value c (or the state of head j, word w): GPU 0x.., CPU 0x..". The run goes on with the threads'.

**A self-check**, as the router's: after each job the GPU's o of the pass's first token is read (out of the caches); all +0 for the GPU's heads means it saw no rows or gates (no DeltaNet head of real weights gives that). Then "ERROR: DeltaNet's o of layer L came back all zero (pass P): its heads on the CPU from here", the pass's GPU heads on the threads from their state before it, and DeltaNet's heads on the threads for the rest of the run.

**Failures.** A failed submission or wait: the state before the pass back into the slots, the pass's GPU heads on the threads, then the GPU off for the rest of the run (`gx_stop`), as for the experts. When anything else turns the GPU off between two passes of a layer, `gx_stop` first copies the GPU heads' state of the passes so far back into the slots (`gx_dsave`, before `gpu_close` frees the memory), and the layer's next passes run all heads on the threads from there.

**Calibration.** After each prompt a line: "DeltaNet's heads 16-31 on the GPU in L layers, P passes, T tokens: the GPU busy X ms at Y MHz, its thread Z ms; waited W ms; the pool's heads V ms, prep U ms, norm S ms, state copies R ms"; with `--gpu-layers` the same per layer. MOE_PROF's dnprep slot (17) takes the prep too, dnhead (18) the rest.

## PLE's keys and values (`mvb`)

Qwen4's PLE layer (layer 1 of Qwen4-35B-A3B) projects each token's e, the 2048 values of its 16 n-gram rows, by the key rows (HC dim = 8192, one key per stream) and the value rows (dim = 2048), BF16 rows since `q4_ple_bf16`. On the threads that is `q4_bmm` (`moe_dot4_bf16`, 18.6 G FMA for 886 tokens), about 0.70 s of window 75's prompt (MOE_PROF's slot 13, 750 ms with e, the gates, the convolution and layer 0's adds). Keys and values depend only on the token IDs, so the GPU computes them from the prompt's start, with `mvb_k2048` and the bits of `moe_dot4_bf16`, in the time the passes leave it idle.

**Tiles**, once (`gx_pinit`, after `gx_rinit`). With `mvb_k2048` loaded, the PLE layer's rows in BF16 (`q4_pkv16`) and `--gpu-ple` not 0, the pool turns both matrices into B16T tiles (`gx_pt_item`, the router's tile maker `gx_b16t`): 256 tiles of the keys, then 64 of the values, 40 MiB, for the run. There is one PLE layer, so they always fit; no ring.

**Per prompt** (`gpux_pbegin`, after `gpux_rbegin`). The GPU takes PLE's keys and values from 32 tokens on (as the router), for the prompt's first min(max_seq, 2048) tokens (`gx_pend`); the rest stay the CPU's. All of a prompt's outputs are live at once (the PLE layer reads them after the GPU made them), so they cannot go through a ring either: past 2048 tokens the CPU computes them, as before. The GPU thread idle first (`gx_idle`: no step of an earlier prompt is left), the state from zero, then a generation without a job wakes it.

**The GPU thread** makes chunks (`gx_pstep`) whenever no generation waits: after the router's jobs and a layer's experts, never before them. A chunk is `--gpu-ple` tokens (default 32, at most 64) from `gx_pnext`:
1. e of its tokens, by the GPU thread and its helpers (`gx_pe_item`: `q4_ctx_at`, `q4_e`, the CPU's code), into one of two slots, each row cleaned (DC CVAC). Only for a token whose 16 n-gram rows are in memory (`mincore` of their pages): the prompt's prefetch thread asked for every row at its start (`MADV_WILLNEED`), and a cold row would make the GPU thread wait for the eMMC, and the router's and the experts' jobs behind it. A chunk waits until all its tokens' e are made: the GPU thread marks itself stuck (`GXPS_STUCK`), waits 2 ms or for a job, and tries the rest again. (`mincore` answers for a file the process may write or owns; for any other file Linux says every page is in memory, and e may then wait for the eMMC, as the plan had it.)
2. The claim: `gx_pnext` from the chunk's first position to its end (CAS); the main thread may move it too (below). `gx_pfly` = its end while it runs.
3. Its work list (`gx_pwork`, made again only when the size changes), tile after tile: per tile, the chunk's tokens, so that the 16 warps of a task share their tile (GPU window 9: PLE's keys, 8192 rows × 64 tokens, 18.3 ms so, 20.0 in the router's `group4` order). Its FAU table (`GXD_FAUP`): u0 the outputs of its first token (`gx_pout`'s row: M = 10240 floats, the 4 keys then the value), u1 the tiles, u2 the slot of e, u3 8 KiB, u4 the work list, u5 M | entries << 32. One submission as the router's: REQ_RESOURCE, timestamps of its own, the dispatch (`gx_emit`, 320 × chunk warps, the caches cleaned and invalidated first), the caches cleaned, the completion.
4. While the GPU runs it, e of the next chunk into the other slot (unless a job waits). Then the wait (2 s at most).
5. A self-check: the chunk's first token's 10240 outputs (out of the caches first) all +0 mean that the GPU did not see e or the tiles; else its counts, `gx_pready` = its end (release), `gx_pseq` bumped and the main thread woken.

**PLE's passes.** `q35_prefill` now runs PLE on its layer for each pass's tokens before the pass's mixer (`q4_pf_ple(toks, pos0 + B, pos0)`), not for all tokens before the layer's first pass. The GPU's window is then layer 0 and layer 1's passes, not layer 0 alone, and each pass needs only the chunks of its tokens. The bits are the same: a token's PLE depends on its own keys and value and on the normalized g v of the 9 positions before it (the ring), and the calls carry the ring over in order (a call with pos0 > 0 does not clear it; the last call sets the context for decode). MOE_PROF's slot 13 counts PLE as before, now a part per pass.

Per pass of 32 tokens of `q4_pf_ple`, `gpux_pple` says how many of its first tokens are the GPU's (up to `gx_pend`):
- while a chunk of the GPU's is in flight, or the GPU thread is about to take one (not stuck), it waits (futex on `gx_pseq`);
- when the GPU thread is stuck and has nothing in flight, the main thread takes the rest of the pass for the CPU (`gx_pnext` moved past it by CAS), and the GPU goes on after it;
- the GPU's tokens take their keys and values from `gx_pout`: `q4_pg_item` cleans and invalidates the token's 40 KiB (DC CIVAC), normalizes the keys out of place into `buf_bhg` (`rmsnorm` with out ≠ x gives the same words) and reads the value there;
- the others compute e, keys and values as before (`q4_pe_item` from the first CPU token, `q4_bmm` on the pass's tail).

After the PLE layer's last pass, `gpux_pfin` ends the prompt's chunks (none is in flight then) and prints the check and `--gpu-layers` lines.

**Bits.** `mvb` does `moe_dot4_bf16`'s steps (16 FMA chains from +0, `DOT4SUM`) on the same BF16 rows and the same e, which the CPU's code makes. The norms, the gates and the convolution stay on the CPU. A token's PLE is the same whichever computed its keys and values, and however the passes split.

**Other jobs first.** A chunk in flight delays a router job or a layer's experts by at most its own time: about 11 ms at 32 tokens if window 9's rate holds. That matters in layer 0 (its experts' first submission, the router's last pass); in layer 1's expert phase no chunk is left.

**Not run on the board yet.** At window 9's rate (59 G FMA/s, 64 tokens of the keys alone a dispatch) an 886-token prompt's keys and values take the GPU about 0.32 s. The time it has for them is layer 0's and layer 1's passes, about 0.34 s by window 75's profile (its slots of the passes over 40 layers, less the attention's: two DeltaNet layers), and the gaps in layer 0's experts. Chunks of 32 tokens read the tiles twice as often as chunks of 64 (40 MiB a chunk); their rate is not measured yet.

**PLE on the threads** (`q4_bmm`, as before):
- without `mvb_k2048` or the PLE layer's BF16 rows, without `--gpu` or a device, with `--gpu-ple 0`;
- for prompts below 32 tokens, and past 2048 tokens;
- for the tokens the GPU had not reached while it was stuck (rows not in memory);
- with `--gpu-check`, which compares the two;
- after a failed dispatch of PLE's ("a dispatch of PLE's failed"): the GPU off for the rest of the run (`gx_stop`), as for the router;
- after a chunk whose outputs came back all +0 ("ERROR: PLE's keys and values came back all zero (token T)"): PLE on the CPU for the rest of the run.

## The work

**Tiles** (`gxtile.s`, NEON). G4K/G5K come straight from the repacked copy that the CPU kernels read: the file's offsets plus `g_mm_delta`. Per 4-row group and super-block:
- the headers are decoded as `Q4K_DECODE` does;
- `Sj` and `Mj` are computed as `Q4K_SM2` does;
- for the codes: `LD4` of the 4-byte words, then `UZP1` / `UZP2` / `SLI #4` per row and sub-block;
- for G5K, the fifth bits are compressed into `F`.

G8 (IQ4_XS gate/up, `gx_tiles8`, above) comes from `repack_iq4xs_4x4`'s copy the same way. An item reads its rows of the source once and in order.

**Rows** (the pool). `moe_q8_item`'s quantized rows are copied in groups of 4 slots, each group followed by its scale table (xs, xf per sub-block). The padding slots repeat their expert's last row.

**SwiGLU.** `swq8` (KERNELS.md §12), or on the threads: `silu_mul` on a copy of the gate, then `quantize_core` into the same grouped layout, then the tables.

**Work lists.** One 16-byte entry per warp, ordered by expert, then tile, then group of 4 slots: tile offset, first slot, 4, first row. Entries of 0 slots pad the list to a multiple of 4.

**Row table.** A u32 per slot: `t · n_used + j` of its pair; a padding slot takes its expert's last pair's row (KERNELS.md §13).

**Command stream** of a batch:
1. REQ_RESOURCE; STORE_STATE of the GPU's timestamp and cycle counter;
2. per dispatch: the caches cleaned and invalidated, the WAIT for it; SRT 0, its FAU table, SPD, TSD; its workgroups of 64 along x; the timestamp and cycle counter; RUN_COMPUTE with task increment 4; the WAIT for it; the timestamp and cycle counter;
3. the caches cleaned, the WAIT for it; the timestamp and cycle counter;
4. SYNC_SET32 completion.

The STORE_STATEs are synchronous (no wait mask) and go into the event page before the sync objects (from 0xC00 on, one a job), a set per batch parity; the GPU thread reads them after the batch's completion (`gx_ts_collect`).

## Coherence

The GPU is not coherent with the CPUs' caches, and the rule has two halves.

**Memory the GPU reads** (tiles, rows, work lists, the row table, PLE's e) is cleaned by the core that wrote it: DC CVAC over exactly what it wrote, then DSB, before the release that leads to the dispatch. The router's input rows of `buf_mbxb` too: while the prompt's router is on the GPU, the MLP mixer's means clean what they wrote. On the threads' path that is `q4_mean_item` (a row) and `q4_means_item` (its 2 KiB of one); on the NPU's path, `q4_mean4` (the four rows of a group, in one item with their fp16 input of gate/up) and `q4_mean_item` for the last group of fewer than four tokens. Nothing writes those rows again in the layer: the shared expert after the mixer only reads them. The GPU's own caches may still hold an earlier layer's lines of them; each dispatch begins with the GPU's caches cleaned and invalidated. The attention's K' rows and Qmix too: `qa_item` cleans each token's after writing them, `gx_akfill_item` the rows it fills, the GPU thread the work list.

**Imported memory must be pinned for writing when the CPU writes it after the import.** kbase pins a user buffer's pages at STICKY_RESOURCE_MAP, with FOLL_WRITE only for a writable import. A page of the engine's anonymous memory that nothing has written yet is then, for a read-only import, the shared zero page. The CPU's later writes go to a page of the process's own that the GPU never sees, and DC CVAC cannot help. That is what GPU window 76 showed: `buf_mbxb`'s rows of the first prompt were imported read-only before its passes wrote them, `mvb` ran its full work and every logit came back +0 (`--gpu-check`: GPU 0x00000000 in all 40 layers; without it every token chose the same experts). The import is now writable (`gpu_import_rw`), which makes each page the process's own at the pin, as for `buf_my`. The attention's buffers are no imports but kbase's own memory, so this does not concern them.

**Memory the GPU writes** has no dirty line in a CPU's cache while it does, and its readers clean and invalidate it (DC CIVAC, the only invalidation EL0 has) after the GPU's completion and before any load:
- `gx_gu`, `gx_out`, the router's logits and PLE's keys and values are never written by a CPU (`moe_rsel_item` and the check DC CIVAC the logits first, and choose on a copy; `q4_pg_item`, the self-check and the check DC CIVAC a token's keys and value after its chunk's completion, which `gx_pready` publishes, and normalize the keys into `buf_bhg`);
- nor are the attention's scores: `ap_gsc` and the self-check DC CIVAC a row first, and the softmax runs on a copy in the item's own score rows;
- `buf_my` is: the threads write the rows of the CPU's pairs, and the second pass those of the GPU's. Rows are 8 KiB, so they share no line. The rows job cleans the rows of the GPU's pairs before the dispatch (CPUs wrote them in earlier layers), and after it the helpers clean and invalidate them before `moe_acc_item` reads them.

The second half matters. SwiGLU once ran `silu_mul` in place on `gx_gu`, and the dirty lines it left in the caches were cleaned over the GPU's outputs for the next batch.
- In window 64, the GPU thread's own streaming of rows and outputs had evicted those lines in time.
- In window 65, rows and outputs had moved to the pool, and the logits differed.

## Failures and teardown

- **Failed dispatch or wait.** Any failure (a fault, or no completion within 2 s): that layer's GPU experts run on the threads, the threads end, and the context closes. `gpu_close` terminates the queue and the group before it releases the imports, so the GPU writes nothing into `buf_my` after; the imports' pages are cleaned before (`buf_mbxb`'s too: the release invalidates them in the CPUs' caches). The GPU stays off for the rest of the run.
- **Failed router dispatch.** The same: the queue's later jobs only count as done, that layer's router runs on the threads, and the GPU is off for the rest of the run.
- **Failed attention dispatch.** The same: "an attention dispatch failed", the pass's items take the threads' scores, and the GPU is off for the rest of the run. When a router job fails ahead of a pass's attention jobs in the queue, those only count as done too: the pass's items take the threads' scores, and the message is the router's.
- **After any of them** `gx_stop` also turns the attention's scores off (`gx_ak`, `gx_aact`), so no later pass posts a job to the stopped thread.
- **Failed dispatch of PLE's.** The GPU thread makes no more chunks; at the PLE layer's next pass the main thread prints the message and turns the GPU off (`gx_stop`), and that pass and the rest compute their keys and values on the threads.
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
- the warm-up, if any: submissions, time, devfreq before and after;
- with PLE on the GPU: its tokens of the prompt's, its chunks, `mvb`'s busy time in them, the GPU thread's time in them and its helpers' making e (wall), the main thread's waits (`gpux_pple`);
- with the router on the GPU: `mvb`'s busy time and submissions, the GPU thread's time for those jobs, the main thread's waits for them (`gpux_rwait`).

With the attention on the GPU a third line follows: `aqk`'s busy time and submissions, the GPU thread's time for those jobs, and the pool's items' waits for them (a sum over the items, so up to the threads' count times the wall time).

`--gpu-layers` prints both per layer (devfreq: the job's first sample, least, greatest; the router's busy time, submissions and wait at the end of the second line), before them the attention's line of an attention layer ("gpu l=L: attention: the GPU busy ... ms in N submissions (the GPU thread ... ms), the pool waited ... ms"), each import's size and time, and after the PLE layer's passes a line on PLE's chunks ("gpu ple l=1: T of N tokens on the GPU in K chunks, busy ..."). All of a prompt's tokens on the GPU and a wait near 0 mean the GPU kept ahead of the PLE layer's passes. The share is right when the main thread barely waits and the GPU thread waits on the GPU rather than on its jobs. A layer whose GPU busy time is far below the GPU thread's waits had the GPU idle; a clock well below devfreq's greatest means it ran slowly.

`--gpu-warm MS` (off by default) is for a slow first layer: in the layer before a prompt's first GPU layer, the GPU thread keeps the GPU busy with gate/up's kernel over a work list of its own until that layer's job comes, or MS ms. Neither clocks nor governors are touched.

`--gpu-check` keeps each layer's GPU outputs (with the scatter form, copied from `buf_my` into `gx_out` by the pool), lets the threads compute those experts again (the second pass), and compares the two bit for bit. It prints one line per layer:
- either "N values equal";
- or "D of N values differ", with the first difference: batch, expert, slot, token, choice, element and both words.

With the router on the GPU it also computes each layer's router logits on the threads (`gx_rchk_item`, `moe_dot4_a16` as `moe_router_item` calls it) and compares them with the GPU's, a line per layer before the experts' one:
- "gpu check router l=L: N values equal";
- or "D of N values differ; the first: token t, expert e: GPU 0x.., CPU 0x..".

The choices then come from the threads' logits.

With the attention on the GPU the pool's items compute the scores as well and compare them word for word with the GPU's, a line per attention layer:
- "gpu check attn l=L: N values equal";
- or "D of N values differ; the first seen: token t, head h, key p: GPU 0x.., CPU 0x.." (t and p positions; the first difference an item found, the items running in parallel).

The softmax then takes the threads' scores.

With PLE on the GPU it computes every token's keys and values on the threads too and compares the GPU's (those of the tokens it made), one line after the PLE layer's passes:
- "gpu check ple l=L: N values equal";
- or "D of N values differ; the first: token t, row r: GPU 0x.., CPU 0x.." (r of the token's 10240 outputs: the 4 keys of 2048, then the value).

The PLE layer then goes on with the threads' keys and values.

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

The IQ4_XS path (G8), under QEMU and with test-only tools:
- `gx_tiles8` (the engine's `repack_iq4xs_4x4`, then `gx_tiles8` in one call and a tile at a time, as `gx_tile_item` calls it) against a model of G8 built from the repack's bytes, on all 2,048 IQ4_XS gate/up matrices of Qwen4-35B-A3B (layers 0-7, 256 experts each, 32,768 tiles): byte for byte. The model is checked against the asm IQ4_XS rows themselves (every int8 is `kv` of its code, every `S_j` the bits of `f32(sc) * f32(d)`), and the tiles against the spec's offsets at 20,000 random positions.
- The same against `scripts/valhall_qk.py`'s `gpu_tiles_iq4(cpu_repack_iq4(rows))`, the model the kernel is checked with: its random and edge-value rows (`--extreme`) and five of Qwen4's experts, byte for byte, the repack included.
- A 4-layer random `.asmbin` v5 (IQ4_XS gate/up with Q5_K, Q4_K and Q8_0 down, and a Q4_K + Q5_K layer; 16 experts of 256) behind the fake kbase, which also runs G8 (§14 of KERNELS.md on the engine's tiles) and fails a dispatch whose kernel does not match its tiles:
  - the logits and tokens those of the commit before: at shares 50-100; in batches of 64 slots with one tile an item; a small first batch; with `--gpu-swiglu-cpu`, `--gpu-merge`, `--batch 1`; without `mm_iq4_gu` (those layers on the threads); without kernels (empty jobs, G8 tiles made); with `--gpu-warm` before an IQ4_XS layer and before a Q4_K one;
  - `--gpu-check` equal in the IQ4_XS layers, and a flipped bit in an IQ4_XS layer's gate/up or down outputs found;
  - the real `mm_iq4_gu` (`mm_qk.vasm -DTYPE=iq4`, K = 256) in `scripts/valhall_emu.py` on the engine's buffers of two IQ4_XS layers' gate/up dispatches: the fake's outputs bit for bit (and `mm_q4k_gu` on a Q4_K layer's).
- The full Qwen4 model gives the tokens of the commit before, with and without `--gpu` (no GPU device: those experts stay on the threads).

The router's logits (`mvb`), under QEMU and with test-only tools:
- A copy of the fake kbase runs `mvb` too: KERNELS.md section 15 on the engine's tiles, work list and FAU table, the x rows only through a mapped import's alias, the outputs only into GPU memory. It also keeps two imports live, and takes each expert kernel's K or E from its test binary, so that the experts' kernels run at Qwen4's shapes as well. Since window 76 it pins a read-only import as kbase does: a page not resident at MEM_IMPORT (`mincore`) reads as zeros through the alias, whatever the CPU writes there later.
- With it the build of window 76 (a read-only import) gives what the board gave: `--gpu-check` "8704 of 8704 values differ; the first: token 0, expert 0: GPU 0x00000000" in all 4 layers; without it every token chooses the same experts, and the logits and tokens differ. The fixed build gives the logits of the commit before. The self-check fires in a test build with the read-only import put back, and when the fake reads x as zeros: the message once (layer 0), the router on the threads from there, the logits of the commit before.
- A 4-layer copy of Qwen4 (IQ4_XS gate/up, Q5_K down; BF16 routers; PLE), prompts of 34 and 215 tokens in passes of 32 (2 and 7 jobs a layer; a last pass of 2 tokens goes through `q4_means_item`):
  - the logits and tokens of the commit before: with the router alone on the GPU (the experts' dispatches empty) and with the experts too (G8 gate/up, `swq8`, the scatter into `buf_my`: both imports live); with each job run only at its wait; with `--batch 1`; without `mvb_k2048`; without a device;
  - `--gpu-check`: the router's logits equal in every layer (8,704 values a layer at 34 tokens, 55,040 at 215), and the experts' outputs too;
  - a bit flipped in one logit found by `--gpu-check`, with its token and expert (bit 30 in layer 0's first job, token 0; bit 0 in layer 1's first job; in layer 0's second job, token 32); without `--gpu-check` the logits then differ, so the GPU's are the ones used;
  - a failing kick: "a router dispatch failed", the threads' router, the same logits; a failing MEM_IMPORT or STICKY_RESOURCE_MAP of `buf_mbxb`: the threads' router for that prompt, the same logits;
  - both work-list orders.
- The real `mvb` (`mvb.vasm`, K = 2048, in `scripts/valhall_emu.py`) on the buffers of router jobs that the fake captured from the engine (the layer's tiles, the pass's rows of `buf_mbxb`, the work list, the FAU table): a whole pass of 32 tokens and the passes of 2 and 23 tokens after the first ones, whose output rows start at 32 and 192. Its outputs are the fake's bit for bit, so the threads' (`--gpu-check` found them equal), and it writes nothing else; `scripts/valhall_mvb.py`'s model on the engine's tiles read back gives the same words.
- The engine's work list of a pass of 256 tokens is the one of GPU window 9's `group4` case, byte for byte.
- The tiny models of the IQ4_XS tests (F32 routers, so the router stays on the threads) behind that fake: the logits and tokens of the commit before in the experts' variants (shares 50-100, merge, SwiGLU on the threads, `--batch 1`, `--gpu-warm`, a failing dispatch or import), and the flipped outputs found.
- The full Qwen4 model gives the tokens of the commit before (2, 36480, 518, 5534), with and without `--gpu` (no device: the router and the experts on the threads).
- With npu-overlap's mixers (the means of four tokens in one item, `q4_mean4`) and that fake: on the threads' path the checks above again (the logits of ba4d3e4, `--gpu-check` equal, the flip found). With the software NPU of npu-overlap's tests (each matmul on the threads from the fp16 planes; also its variant that runs a matmul only at its wait) on another 4-layer copy (`q4-4l-q5-q6`: IQ4_XS gate/up, Q5_K down), 300 tokens in two NPU passes of 150 (37 groups of four tokens through `q4_mean4`, the last two tokens through `q4_mean_item`): `--gpu-check` "76800 values equal" in all 4 layers, and with the GPU's logits the logits of ba4d3e4 with the same software NPU. The fake has no caches, so the cleaning of those rows rests on reading the code: every writer of the router's input listed under "Coherence" cleans what it wrote.

The attention's scores (`aqk`), under QEMU and with test-only tools:
- A copy of the fake kbase runs `aqk` too: KERNELS.md section 16 on the engine's Qmix, K' rows, work list and FAU table with the CPU's own instructions (16 `fmla` chains from +0, the adds, the `fmul`), the outputs only into GPU memory; a test binary names the kernel, beside the real `aqk_d256.meta`. It can flip a bit of a job's last entry's first score, fail a job, return all +0, or run each job only at its wait.
- A 4-layer copy of Qwen4 (its attention layer 3, the last), prompts of 34 and 215 tokens in passes of 32 (a pass of 32 on the GPU and 2 tokens on the threads; 7 passes on the GPU, the last of 23 tokens, 28 jobs):
  - the logits and tokens of the commit before: with `aqk` alone on the GPU, with the router too, and with every kernel (the experts' G8 gate/up, `swq8`, the scatter, `mvb`, `aqk`); with each job run only at its wait; with `--kv f16`; with `--batch 1` (no pass of 16 tokens); with `--gpu-attn-cpu`;
  - `--gpu-check`: the scores equal (8,448 values at 34 tokens, 371,520 at 215, with `--kv f16` too), beside the router's and the experts' checks;
  - a flipped bit found by `--gpu-check` with its token, head and key (bit 0 of token 31, head 0, key 24; bit 30 of token 31, head 4, key 24). Only the last token's scores reach this model's logits, and without the check bit 30 of one of them (token 214, head 12, key 208) changes the logits: the GPU's scores are the ones used (bit 0 of one did not);
  - scores all +0: the ERROR line once, the threads' scores, the logits of the commit before;
  - a failing attention job (the second): "an attention dispatch failed", the GPU off (the router's later jobs on the threads), the logits of the commit before; a failing router job ahead of a pass's attention jobs (layer 3's second, of the long prompt): those only counted, "a router dispatch failed", the logits of the commit before; every submission failing (the router's first): "a router dispatch failed", no attention job, the logits of the commit before (the build before `gx_stop` turned the attention off wrote K' rows into the closed context's memory and crashed);
  - `--serve`: the long prompt's first 100 tokens, then all 215 from the snapshot at 100: the logits of the commit before after each request, with f32 and f16 caches, `--gpu-check` equal (74,496 and 290,720 values); with the first request's scores on the threads (flags bit 9), so that the second's K' rows 0-99 come only from the cache (`gx_akfill_item`), the same.
- With the software NPU of npu-overlap's tests on `q4-4l-q5-q6`, 300 tokens in two NPU passes of 150 (B > 32: 8 jobs; the real `aqk_d256.meta`): `--gpu-check` "722400 values equal", and with the GPU's scores the logits of ba4d3e4 with the same software NPU, also in its variant that runs each matmul only at its wait.
- The full Qwen4 model gives the tokens of the commit before (2, 36480, 518, 5534) without `--gpu`, with it (no device), and behind the fake with `aqk` and `mvb`: 40 jobs, `--gpu-check` equal in all 10 attention layers, and the logits with the GPU's scores those with the threads' bit for bit.
- With every kernel the four buffers once were four allocations, and the fourth failed at `gpu.s`'s limit of 24 ("no GPU memory for the attention's scores"): the attention stayed on the threads, as it would have on the board. In `--serve` the router's self-check read an attention job's first position as a router job's row and fired ("came back all zero (row 132)") though `--gpu-check` found the logits equal; it skips them now.

DeltaNet's heads (`dnh`), under QEMU and with test-only tools:
- The fake kbase runs `dnh` too: on the engine's FAU table, rows, gate records and state, the instructions of `dn_head_core` before its gated norm (passes 1 and 2, copied from `q35.s`), writing o and the state only into the GPU memory the table names. It also flips a bit of a job's o or state, writes a job's o as +0, or saves a job's buffers.
- A 4-layer copy of Qwen4 (3 DeltaNet layers), prompts of 34 and 215 tokens in passes of 32 (2 and 7 jobs a layer, the last of 2 and 23 tokens): the logits and tokens of the commit before, with heads 16-31 on the GPU, 0-31 (`--gpu-dnh 32`) and 25-31 (`--gpu-dnh 7`); with each job run only at its wait; with the router and the experts on the GPU too; `--gpu-dnh 0`, `--batch 1` (no `q35_prefill`, no job), without a device, without `--gpu`.
- `--gpu-check`: equal in every layer (593,920 values a layer at 34 tokens, 2,275,328 at 215), beside the router's and the experts' checks.
- A flipped bit found by `--gpu-check`, with its pass, token, head and value: the sign of o (layer 1's first job, token 0, head 16, value 0), bit 22 of that value in layer 0's first job (128 values: the head's gated o of the token), the last bit, bit 22 and bit 30 of the state (layer 0's first job, head 16's first word). Without `--gpu-check` bit 22 of o and bit 30 of the state change the logits, so the GPU's o and state are the ones the run uses. The last bit of that o value disappears in the gated norm's rounding (neither the check nor the logits see it); the last bit and bit 22 of that state word disappear in its head's decay by the next pass (the check finds the word after the first pass, the logits do not change).
- A failing kick and a hanging job: "a dnh dispatch failed", the pass's GPU heads on the threads from the state before it, the logits of the commit before; o all +0 from layer 0's second job: the self-check's message once, the logits of the commit before.
- The GPU turned off after the first pass of a layer (a test build calls `gx_stop` there, as another job's failure would): the logits of the commit before; without `gx_dsave` they differ.
- `--serve`: a prompt of 34 tokens, then one of 74 that extends it (from position 34, the slots copied into X0): the tokens of the commit before; `--gpu-check` on the second request equal (606,208 values a layer).
- The prompt's NPU path with the software NPU of npu-overlap's tests (and its variant that runs a matmul only at its wait) on `q4-4l-q5-q6`, 42 tokens in passes of 21: the logits of the same software NPU without the GPU; `--gpu-check` "610304 values equal" in all 3 DeltaNet layers.
- The real `dnh` (GPU window 11's `dnh.bin`) in `scripts/valhall_emu.py` on two jobs the fake saved from the engine (layer 0's passes: 32 tokens from Z, then 2 tokens from the state the first wrote): the fake's o and state bit for bit, so the threads'; it writes nothing else.
- The full Qwen4 model: the tokens of the commit before (2, 36480, 518, 5534) and its logits bit for bit, without a device and with the fake's `dnh` (60 jobs in 30 layers); `--gpu-check` equal in all 30 DeltaNet layers.
- The fake has no caches, so the cleaning rests on reading the code (the list under "DeltaNet's heads", "Coherence").

PLE's keys and values (`mvb`), under QEMU and with test-only tools:
- Another copy of the fake kbase tells PLE's `mvb` jobs (M = 10240) apart from the router's: it can read their e as zeros, flip a bit of one job's first output, fail them at their wait while the router's run, or capture one job's buffers. It runs `mvb` on any work list, so PLE's dispatches as the router's: e and the outputs in GPU memory.
- The 4-layer copy of Qwen4 (`q4-4l-q5`), prompts of 34 and 215 tokens (2 and 7 chunks of 32), the router and PLE on the fake GPU (the experts on the threads), against merge-all's build: the same logits and tokens
  - with `--gpu-layers` ("34 of 34 tokens on the GPU in 2 chunks", "215 of 215 ... in 7 chunks"), with each job run only at its wait, in chunks of 7 (31 of them) and of 64 (4), and with the experts on the fake GPU as well (G8 gate/up, `swq8`, the scatter into `buf_my`: 24 GPU allocations, both imports live, every check equal);
  - `--gpu-check`: "gpu check ple l=1: 348160 values equal" (34 tokens × 10240) and 2201600 at 215 tokens;
  - with the outputs capped at 100 tokens (a test build): "100 of 215 tokens on the GPU", the rest on the threads, the 1024000 values equal;
  - with the n-gram rows of positions 40-99 never counted as in memory (a test build): "119 of 215 tokens on the GPU in 4 chunks" (0-31 and 128-214): stuck at the chunk from 32, the GPU thread left 32-127 to the passes, which took them for the threads, and went on after them; with positions 3-9 not in memory for their first 30 tries, the first chunk came after its tries again. Also with each job run only at its wait;
  - a bit flipped in the first chunk's first output (bit 30) and in the second's (bit 0): `--gpu-check` "1 of 348160 values differ; the first: token 0, row 0: GPU 0x7da9746b, CPU 0x3da9746b", and token 32 at 215 tokens; without `--gpu-check` the logits differ, so the GPU's keys are the ones used;
  - PLE's e read as zeros: "ERROR: PLE's keys and values came back all zero (token 0)", PLE on the threads, the router on the GPU; with the router's input zero too, both ERROR lines;
  - PLE's dispatches failing (the router's running): "a dispatch of PLE's failed: PLE and the rest of the run on the CPU" at layer 1; every dispatch failing: the router's message in layer 0 first; the import of `buf_mbxb` failing: the router on the threads, PLE alone on the GPU;
  - `--gpu-ple 0`: PLE on the threads, the router on the GPU; without `mvb_k2048`: both on the threads.
- The real `mvb` (`mvb.vasm`, K = 2048, in `scripts/valhall_emu.py`) on PLE jobs the fake captured from the engine (the 320 tiles, e of the chunk, the work list, the FAU table): the chunk of positions 0-31 (66 of its 2560 workgroups, keys' and values' tiles) and the chunk of positions 32 and 33 (49 of 160), whose outputs start at token 32's row. Its outputs are the fake's bit for bit (`--gpu-check` found those equal to the threads'), and it writes nothing else; `scripts/valhall_mvb.py`'s model on the engine's tiles read back gives the fake's words for every entry.
- `--serve` behind the fake kbase, four prompts in one process: 34 tokens, the same and 40 more (it runs from position 34: "40 of 40 tokens on the GPU", their outputs from the first row), 215 tokens from position 0, the 34 again: every request's tokens those of merge-all's build; with `--gpu-check` every request's keys and values equal (348160, 409600, 2201600, 348160 values).
- With npu-overlap's software NPU on `q4-4l-q5-q6`, 300 tokens in two NPU passes of 150 (PLE in two calls, 10 chunks): "300 of 300 tokens on the GPU", the logits of ba4d3e4 with the same software NPU, also with its variant that runs each matmul only at its wait; with `--gpu-check` "3072000 values equal".
- The full Qwen4 model gives the tokens of the commit before (2, 36480, 518, 5534) with and without `--gpu` (no device), and behind the fake kbase with the router and PLE on its GPU: with `--gpu-check` "348160 values equal" and the router's logits equal in all 40 layers; without it the logits of the threads' run bit for bit.
- The fake has no caches: the cleaning of e and the work lists (by their writers) and the invalidation of the outputs (by their readers) rest on reading the code, as listed under "Coherence".
