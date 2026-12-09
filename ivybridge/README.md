# llm.asm on Ivy Bridge (AVX + F16C, no AVX2/FMA)

**English** · [Русский](README.ru.md) · [简体中文](README.zh-CN.md)

A port of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) (upstream commit `48feccb`) to x86-64 CPUs without AVX2 and FMA. It needs only AVX and F16C, so it runs on Intel Ivy Bridge (2012) and newer, including the Xeon E5 v2 servers that are still common in homelabs and Proxmox clusters. Upstream then required AVX2 + FMA (Haswell or newer) and on these machines stopped with `Illegal instruction` (Linux) or `[FATAL] CPU lacks AVX2+FMA` (bare-metal OS); since 29 November 2026 it has its own AVX1 build, see [Upstream's AVX1 build](#upstreams-avx1-build).

Both upstream programs are ported: the Linux inference engine (`build/asm-llm`, 68,280 bytes) and the bootable bare-metal OS (`build/asm-llm-os.elf`, 75,288 bytes). Both also run 4-bit Q4_0 and Q4_K weights, which upstream has only for AVX2 ([Q4_0 and Q4_K weights](#q4_0-and-q4_k-weights)).

## What changed

- `shared/matmul.asm`: the INT8×INT8 kernel (`FAST_Q8=1`) runs on 128-bit integer SIMD (`vpsignb`, `vpmaddubsw`, `vpmaddwd`). Each 32-byte block is processed as two 16-byte halves whose int32 sums are added exactly before a single conversion to float. |x| of the activation vector is computed once per matmul instead of once per weight row. FMA is replaced by `vmulps` + `vaddps`. The int32→int8 packing and the embedding dequantization work on 128-bit halves.
- `shared/math.asm`: FMA is replaced by multiply + add (`MADD213SD` / `MADD213PS` macros), 2^k in `expf` is built on 128-bit halves, `argmax` keeps indices as floats, and `vbroadcastss` from a register is replaced by the `BCAST_SS` macro.
- `02-baremetal-os/boot.asm`, `kernel.asm`: the CPUID check requires XSAVE + AVX + F16C; banner and error text are updated.
- `FAST_Q8=0` (FP32 activations) is not ported; building it stops with `%error`.
- Checked with a disassembler: neither binary contains a single AVX2 or FMA instruction, and there are no legacy (non-VEX) SSE instructions, so there are no AVX–SSE transition penalties.

## Correctness

- The upstream AVX2 build, run under `qemu-x86_64 -cpu max` emulation, and this port produce **the same 64 of 64 greedy tokens** and byte-identical text on the upstream benchmark prompt. The cosine similarity of the prefill logits is 0.99970: rounding without FMA flips a few activation quantizations. Upstream itself is at 0.99965 against its FP32 reference. See `results/parity-*`. [Attention in slices of 512 positions](#attention-in-slices-of-512-positions) changed the last bits of the logits; the 64 greedy tokens stay the same.
- Upstream unit tests (`python3 scripts/test_math.py build/test_math`) pass, with every error at or below the upstream README values.
- `ivybridge/test_matmul_k.py` covers the main 4-block loop at model sizes; upstream tests use K = 64 and only reach the tail. For K = 1024 / 2048 / 3072 with FP32 and FP16 scales, the maximum relative error against an exact Q8_0×Q8_0 reference is 4e-8…1.4e-7. Activation quantization itself contributes about 1e-2.
- Output is bit-identical between 1 and 4 threads.

## Results

Hardware: a Proxmox VE 8.4 host with 2× Xeon E5-2696 v2 (Ivy Bridge-EP, 12 cores each) and DDR3-1600. Linux numbers come from a 32-vCPU Ubuntu 22.04 KVM guest on that host. Model: Qwen3-0.6B Q8_0 (`.asmbin` v2 for asm-llm, the official `Qwen3-0.6B-Q8_0.gguf` for llama.cpp). Prompt of 34 tokens and 64 generated tokens, as in the upstream table. llama.cpp: official release b12810 (`ca123ba76`, CPU backend `ivybridge`), `llama-bench -ngl 0`, flash attention `auto` (on; it was faster than off). Ranges cover two sweeps of 3 runs each (`results/linux-vm-run*.csv`), in tokens per second:

| Threads | Decode: this port | Decode: llama.cpp | Gain | Prefill: this port | Prefill: llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.9 | 7.6–8.1 | +36…44% | 14.5 | 20.9–21.9 |
| 4 | 33.7–33.9 | 25.7–26.0 | +31% | 44.3–44.6 | 72–73 |
| 8 | 47.7–49.9 | 39.1–40.0 | +22…25% | 61.5–62.1 | 143–146 |
| 16 | 51.4–54.4 | 39.9–40.9 | +29…33% | 65–69 | 200–223 |
| 24 | 49.5 | 32.2 | +54% | 63.1 | 249 |

Prefill in this table is token by token, as first measured for the port; current numbers are under [Batched prefill](#batched-prefill).

The current build against llama.cpp b12810 on the same guest at a quiet hour (December 2026, after the changes described below): 64 tokens decoded after the 34-token prompt and prefill of 34, 227 and 1732 tokens, this port / llama.cpp in tokens per second, medians of 3 runs (llama-bench: means of 3; `results/summary-2026-12.txt`):

| Threads | Decode | Prefill, 34 tokens | 227 tokens | 1732 tokens |
|---:|---:|---:|---:|---:|
| 1 | 9.4–11.5 / 7.8 | 29.8 / 21.6 | 32.0 / 21.4 | – |
| 4 | 37.7 / 24.0 | 106.6 / 75.3 | 115.0 / 78.1 | 92.8 / 61.0 |
| 8 | 54.1 / 39.0 | 210.9 / 150.5 | 225.6 / 141.9 | 174.9 / 114.4 |
| 16 | 55.9 / 39.5 | 297.6 / 245.6 | 366.2 / 223.0 | 298.1 / 200.9 |

Decode and prefill both run at 1.2–1.6 times llama.cpp's speed. One thread decodes at either about 9.5 or about 11.3 tok/s from run to run, with every build of the port; the first table was taken in the faster state.

Bare-metal OS in a diskless Proxmox VM on the same host (`results/proxmox-os-vm250.txt`): the kernel boots in 170–180 ms and the prompt appears 8 s after the VM starts. On the same prompt it decodes faster than the Linux build by 24% with 1 core, 12% with 4, 4% with 8 and 5% with 12 cores, reaching 55.4 tok/s at 12 cores.

## Batched prefill

The prompt is processed in passes of 16 tokens (`--batch n`, default 16, at most 24; `--batch 1` = one token at a time), and unless `--batch` is given a last pass of up to 8 tokens joins the one before ([A short last pass](#a-short-last-pass)). The pass kernel is a 1 row × 2 token register tile: both tokens share |w| of each 32-byte block, and each token forms x·sign(w), so `vpmaddubsw(|w|, x·sign(w))` gives exactly the int16 sums of the single-token kernel. The float part runs in 256-bit registers, one token in each 128-bit half, with the same IEEE operations as the single-token kernel. The KV cache and the logits are bit-identical to token-by-token prefill at any batch size and thread count. Threads claim 16-row chunks through an atomic counter instead of fixed slices, which helps when vCPUs share physical cores.

Kernel alone, data in L1 (`ivybridge/kbench.asm`): 6.0–6.4 cycles per row, token and 32-value block, down from 8.4–8.9, and 5.3–5.7 since the kernels are software-pipelined ([Pipelined pass kernels](#pipelined-pass-kernels)).

Attention of a pass is one pool job per layer instead of one per token: a chunk is the two query heads of one kv head for a group of up to 8 tokens of the pass, so every K and V load serves both heads and every token of the group ([Long contexts](#long-contexts)). The sums over V keep the order of the positions, each 32-value output block of both heads staying in registers over a chunk of positions instead of a load and a store of the output per position; the scores and the softmax are described in [Attention in slices of 512 positions](#attention-in-slices-of-512-positions). Passes and token-by-token prefill run the same code, so their logits are bit-identical.

Between the matrix passes, residual adds, RMSNorm and activation quantization run as pool jobs with one token per chunk, and the attention job quantizes its own outputs. QK-norm, RoPE, the KV copy and SwiGLU run inside the matrix passes, on rows the core has just computed: a Q/K/V chunk is half a head, and the chunk that completes the second half of a head runs these steps for that head; a gate/up chunk is 32 gate rows with the same 32 up rows, followed by SwiGLU and the Q8_0 block of those 32 values, which goes to a second activation buffer while the other chunks still read the first. Every step runs the single-token code, so the logits stay bit-identical. Adding the residual inside the projection chunks was slower and is not used (`results/prefill-fused.txt`).

Prefill, Qwen3-0.6B, tokens per second (5 runs; llama.cpp b12810, `llama-bench -p 34,227`, mean ± sd of 3 repetitions; `results/prefill-tiles.txt`, `results/prefill-attention.txt`, `results/prefill-steps.txt`, `results/prefill-fused.txt`):

| Threads | 34 tokens: this port | 34 tokens: llama.cpp | 227 tokens: this port | 227 tokens: llama.cpp |
|---:|---:|---:|---:|---:|
| 1 | 26.5–27.5 | 21.6 | 28.2–29.7 | 21.0 |
| 4 | 97–101 | 75 | 99–104 | 75.5 |
| 8 | 177–185 | 124 ± 19 | 188–195 | 145 |
| 16 | 230–252 | 248 ± 19 | 302–318 | 240 |

Against the previous version in alternating runs (medians of 5), running these steps inside the matrix passes adds 5–22% on the 34-token prompt at 4–16 threads (16 threads: 205 → 249 tok/s) and 0.5–5% on the 227-token one (301 → 316 at 16 threads); one thread and Qwen3-1.7B / 4B stay within ±1.3%. The per-token steps in the pool added 5–16% at 8–16 threads before that, and batched attention 3–8% on the 227-token prompt. The first batched version (one row and one token at a time, fixed slices, 8 tokens per pass) reached 20 / 70 / 125–130 / 141–183 tok/s on the 227-token prompt at 1 / 4 / 8 / 16 threads.

On the short prompt at 16 threads the port was then level with llama.cpp (249 vs 248 ± 19 tok/s); it is ahead since a short last pass joins the one before ([A short last pass](#a-short-last-pass)).

The bootable OS runs the same passes (`batch=n` on the kernel command line, default 16 with a short last pass joined as under Linux; `batch=1` = token by token): its pool claims the items of a pass through the same atomic counter. In a KVM guest with 8 vCPUs on the same host, prefill of the 20–35-token prompts of `/bench` and of a two-turn chat went from 68–70 to 180–197 tok/s for Qwen3-0.6B and from 51 to 142–152 tok/s for LFM2-700M. The prompt and generated IDs are the same as token by token, also in the second turn, which continues the KV cache (`results/os-batched-prefill.txt`, `ivybridge/qemu_check.py`).

### A short last pass

A prompt ran in passes of 16 tokens and one more pass with the rest: the 34-token prompt as 16 + 16 + 2, a 20-token one as 16 + 4. Every pass reads all the weights, so the 2-token pass read as many bytes as two decode steps and computed for two tokens. Now, unless `--batch` (`batch=` in the OS) is given, a last pass of up to 8 tokens (`BATCH_MERGE`) joins the one before, as on AArch64: 16 + 18, and one pass of 20. A pass holds up to 24 tokens instead of 16 (`MAX_BATCH`: the buffers of a pass and the two activation slot sets, 0.6 MB more .bss); the kernels already took any number of tokens, and the attention job groups of 8. A build with the larger buffers and nothing joined ran as fast as the old one, so the gain is the joined pass. The logits and IDs do not change (96 pairs of runs against the pushed build: Qwen3-0.6B Q8_0, Q4_0 and Q4_K, 1.7B, 4B and LFM2-700M, 1–32 threads, passes of 1, 7, 16 and 24 tokens, prompts of 20, 34 and 227 tokens; the OS under KVM with 8 and 16 vCPUs; `results/short-last-pass.txt`).

Prefill of short prompts, tokens per second, medians of 9 runs of each build in turn; llama.cpp b12810 in the same session (`llama-bench -p 20,34`, mean of 3 repetitions; Q4_K_M for Q4_K):

| Model, threads | Prompt | Before | After | llama.cpp |
|---|---:|---:|---:|---:|
| 0.6B Q8_0, 4 | 34 | 99.8 | 101.0 | 76.9 |
| 0.6B Q8_0, 8 | 34 | 180.2 | **192.0** | 144.7 |
| 0.6B Q8_0, 16 | 34 | 263.9 | **276.6** | 220.5 |
| 0.6B Q8_0, 24 | 34 | 290.3 | **324.7** | 228.7 |
| 0.6B Q8_0, 16 | 20 | 231.1 | **260.2** | 189.0 |
| 1.7B Q8_0, 16 | 34 | 105.3 | **110.9** | 79.2 |
| 0.6B Q4_0, 16 | 34 | 289.5 | **307.1** | 237.5 |
| 0.6B Q4_K, 16 | 34 | 305.5 | **318.7** | 203.1 |
| 4B Q4_K, 16 | 34 | 55.2 | **59.5** | 35.2 |

In two earlier sessions the 34-token prompt at 16 threads went from 254 to 289 and from 259 to 286 tok/s. The 227-token prompt, where one pass of 14 changes (13 × 16 + 19 instead of 14 × 16 + 3), stayed within the noise (−1…+3%). Passes of 24 tokens by default, with up to 32 in a pass, gained 0–7% for Qwen3-0.6B at 16–24 threads, but a build with only the larger buffers moved as much, and 4 threads, the larger models and LFM2-700M did not gain, so passes stay at 16 (`results/short-last-pass.txt`, section 6).

### Pipelined pass kernels

The pass kernels took 6.0–6.4 cycles per row, token and block, while port 0 of the core, which runs `vpmaddubsw`, `vpmaddwd` and float multiplies at one per cycle (measured: four of one kind and four of another take eight cycles), needs 4.5 of them for Q8_0 and 3.5 for Q4. Each block's float steps (convert, scale, add) waited at the end of a chain of about 30 cycles: load, sign, two integer multiplies, convert, multiply, add. The operations waiting on it filled the scheduler. Now the kernels are software-pipelined over groups of four blocks: an iteration forms the int32 sums of its group and finishes the group before it, whose sums are ready by then (`PIPE_INT`, `PIPE_FLT` in `shared/matmul.asm`). Q4_K runs half a super-block per stage and still takes the minima of a super-block off before the floats of its blocks. The operations and the order of the additions into each accumulator are those of before, so the logits keep their bits. The Q8_0 kernel alone (`ivybridge/kbench.asm`) takes 5.3–5.7 cycles instead of 6.2–6.8. The same pipelining in the decode GEMVs, which wait for memory, measured within the noise and is not used.

Prefill of the 227-token prompt, tokens per second, medians of 5 runs in turn (`results/prefill-pipeline.txt`):

| Model, threads | Before | After |
|---|---:|---:|
| 0.6B Q8_0, 1 | 28.1 | **32.2** |
| 0.6B Q8_0, 4 | 103 | **116** |
| 0.6B Q8_0, 8 | 186 | **212** |
| 0.6B Q8_0, 16 | 323 | **361** |
| 0.6B Q8_0, 16, 34-token prompt | 280 | **300** |
| 1.7B Q8_0, 8 | 67.6 | **75.6** |
| 4B Q8_0, 16 | 48.5 | **54.0** |
| 0.6B Q4_0, 4 | 115 | **126** |
| 0.6B Q4_0, 16 | 364 | 382 |
| 0.6B Q4_K, 4 | 120 | **132** |
| 0.6B Q4_K, 16 | 368 | **396** |
| 4B Q4_K, 16 | 58.3 | **62.2** |
| LFM2-700M, 8 | 147 | **167** |

Prefill gains 11–14% with Q8_0 weights, 7% on the 34-token prompt, where attention and the per-token steps weigh more, and 5–10% with Q4, whose kernels have fewer multiplies per block. Decode does not change. The logits and tokens are those of the previous build in 52 pairs of runs on 1–32 threads (Qwen3-0.6B Q8_0, Q4_0 and Q4_K, both prompts, token by token and in passes; 1.7B, 4B, LFM2-700M, f16 K and V rows, a Q4_0 embedding), and the bootable OS under KVM gives the same IDs on 8 and 16 vCPUs.

## Larger Qwen3 models

The same engine runs Qwen3-1.7B and Qwen3-4B; `scripts/export_weights.py` now reads sharded checkpoints. Decode in tokens per second on the same host, median of 3 runs, llama.cpp b12810 with the official Q8_0 GGUF:

| Model | Threads | This port | llama.cpp | Gain |
|---|---:|---:|---:|---:|
| 1.7B | 1 | 4.7 | 2.8 | +69% |
| 1.7B | 4 | 13.6 | 10.0 | +36% |
| 1.7B | 8 | 19.0 | 15.7 | +21% |
| 1.7B | 16 | 19.0 | 17.0 | +12% |
| 4B | 4 | 5.7 | 4.6 | +24% |
| 4B | 8 | 8.4 | 7.3 | +16% |
| 4B | 16 | 8.8 | 7.8 | +13% |

Prefill of the 227-token prompt in batched passes, tokens per second (median of 3; llama.cpp `llama-bench -p 227`, mean of 3; `results/prefill-tiles.txt`, `results/prefill-attention.txt`, `results/prefill-steps.txt`, `results/prefill-fused.txt`):

| Model | Threads | This port | llama.cpp | Gain |
|---|---:|---:|---:|---:|
| 1.7B | 4 | 36.3 | 26.0 | +40% |
| 1.7B | 8 | 69.8 | 48.8 | +43% |
| 1.7B | 16 | 124.1 | 71.5 | +74% |
| 4B | 4 | 14.1 | 10.2 | +38% |
| 4B | 8 | 28.0 | 19.7 | +42% |
| 4B | 16 | 50.9 | 33.1 | +54% |

`--hugepages` copies the weights into 2 MiB transparent huge pages: +8% at 4 threads for 1.7B and 4B, no gain at 8–16 threads, so it is off by default.

### Qwen3-8B

Qwen3-8B has its own LM head (`tie_word_embeddings: false`). Upstream's format stores it as a Q8_0 `vocab × dim` matrix with the embedding's row layout, 64-byte aligned after the final norm: header byte 112 holds its offset, and flag 1 (`HDR_FLAG_TIED_EMB`) is clear. `scripts/export_weights.py` now writes it the same way, also with `--quant q4_0` or `q4_k` (the LM head and the embedding stay Q8_0). For Qwen3-8B Q8_0 it writes the same 8.7 GB as upstream's exporter, byte for byte, and upstream's engine (its AVX1 build at `2e5203d`) prints the same 48 tokens from that file as this port. The engine takes the logits from this matrix instead of the embedding; the AArch64 build repacks it in place of the embedding, which a model with a separate head only reads by rows. The bootable OS has the same code, but QEMU and GRUB load its Multiboot module below 4 GiB, so the 8B files (5.2 GB with Q4_0 or Q4_K, 8.7 GB with Q8_0) do not fit there.

- Check without the 16 GB checkpoint (`tests/untied_head.py`): a copy of Qwen3-0.6B with a separate LM head whose row i is the embedding row i + 1 must give the logits of the tied model shifted by one, bit for bit. It does for Q8_0, Q4_0 and Q4_K, at 1, 4 and 16 threads, in passes of 16 tokens and token by token, on the 20- and the 227-token prompt (36 runs), while the tied files give the bits of the previous build. In the bootable OS under KVM every answer starts one token ID lower. Headers with the tied flag and an offset, with neither, with an offset below 128, not 64-byte aligned or past the end of the file, or with a Q4_0 embedding are refused.
- Qwen3-8B itself: Q8_0 gives the same bits at 4, 8 and 16 threads, in passes and token by token, Q4_0 gives the bits of its Q8_0 copy, and Q4_K the same bits at every thread count and pass size. Against PyTorch in fp32 on the dequantized weights of each file, the cosine similarity of the logits after the 20- and the 227-token prompt is 0.99977 and 0.99979 for Q8_0, 0.99971 and 0.99975 for Q4_0, 0.99971 and 0.99961 for Q4_K, with the same top token. Against the BF16 weights it is 0.99958 and 0.99965 for Q8_0; Q4_0 gives 0.94 and 0.96 there and Q4_K 0.97 and 0.98, which is the loss of the 4-bit weights themselves (PyTorch on them gives the same).

Speed on the 32-vCPU guest, tokens per second, prefill of the 227-token prompt / decode of 64 tokens, medians of 3 runs of this port with the models in turn and `llama-bench -r 3` (b12810; the official Q8_0 GGUF, and Q4_0 and Q4_K_M requantized from it for speed only), with the Q4 kernels that add the halves of a block as int16 ([Q4_0 and Q4_K weights](#q4_0-and-q4_k-weights)); other users' jobs ran on the host (load 4–19). llama.cpp's Q8_0 is from the first series, when its GGUF was still at hand (`results/qwen3-8b.txt`):

| Threads | This port Q8_0 | Q4_0 | Q4_K | llama.cpp Q8_0 | Q4_0 | Q4_K_M |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 7.45 / 3.36 | 7.75 / **4.45** | 8.24 / 4.00 | 5.37 / 2.40 | 4.76 / 3.31 | **8.27** / 3.77 |
| 8 | 14.9 / 4.73 | 15.4 / **7.62** | **16.3** / 7.32 | 10.6 / 4.01 | 9.31 / 6.03 | 15.8 / 6.41 |
| 16 | 27.1 / 5.09 | 29.1 / 8.67 | **30.7** / **8.69** | 18.5 / 4.66 | 16.5 / 7.39 | 29.0 / 7.31 |

Decode reads 4.6 GB per token with either Q4 type (3.9 GB of layers and the 0.66 GB Q8_0 LM head) instead of 8.0 GB with Q8_0; with Q4_0 it is 32–70% faster than with Q8_0, the more threads the more, 17–34% faster than llama.cpp's Q4_0 and 18–19% faster than its Q4_K_M. Q4_K decodes 6–19% faster than Q4_K_M. Prefill with Q4_0 is 4–7% faster than with Q8_0 and 1.6–1.8 times llama.cpp's Q4_0; Q4_K prefills 10–13% faster than Q8_0, level with llama.cpp's Q4_K_M at 4 threads and 3–6% faster at 8 and 16. Before the int16 sums the Q4 types prefilled at the Q8_0 speed, and Q4_K_M was 2–12% faster than this port's Q4_K in prefill and 3% faster in decode at 4 threads (the first series, in the results file).

Quality against the BF16 checkpoint, measured as for Qwen3-0.6B above but on 14 of its windows spread over the texts (7,154 tokens; `scripts/quant_quality.py --windows 14 --one-model`, which keeps one 8B model in memory):

| Weights | Qwen3-8B: perplexity | KL divergence, mean / 99th pct. | Same top token | Qwen3-0.6B: KL divergence | Same top token |
|---|---:|---:|---:|---:|---:|
| BF16 | 10.88 | – | – | – | – |
| Q8_0 | 10.89 | 0.0004 / 0.004 | 99.0% | 0.001 | 98.4% |
| Q4_K (no importance matrix) | 11.22 | 0.060 / 0.56 | 88.3% | 0.176 | 80.3% |
| Q4_0 | 11.10 | 0.067 / 0.61 | 87.5% | 0.174 | 79.8% |

The 8B model loses far less at 4 bits than Qwen3-0.6B. Perplexity puts Q4_0 slightly ahead here; the KL divergence and the top token, which compare every position with the BF16 model, put Q4_K ahead. Upstream has no importance matrix for it, so its Q4_K is exported without one; for Qwen3-0.6B the matrix brings Q4_K from 0.176 to 0.101 in KL divergence on these windows.

## LFM2-700M

The port also runs one specific [LiquidAI/LFM2-700M checkpoint](LFM2.md): ten short-convolution layers and six attention layers, with the prompt in the same batched passes and logits bit-identical to token-by-token prefill. Attention takes the three query heads of a kv head per item, in prefill and in decode (`attn_tri_item`, [Long contexts](#long-contexts)); the table below was measured before, when the batched prefill ran attention token by token. Linux CLI on the same host, tokens per second, llama.cpp b12810 with the official Q8_0 GGUF (`results/lfm2-prefill.txt`):

| Threads | Prefill, 232 tokens: this port | llama.cpp | Decode: this port | llama.cpp |
|---:|---:|---:|---:|---:|
| 1 | 21.2 | 16.2 | 10.6 | 6.6 |
| 4 | 77.9 | 58.9 | 34.2 | 25.8 |
| 8 | 154.1 | 113.1 | 45.9 | 37.4 |
| 16 | 272.0 | 195.6 | 49.1 | 39.2 |

## Long contexts

The K and V cache holds f32 rows: at 1732 positions a token of Qwen3-0.6B reads 397 MB of them next to the 633 MB of weights. Decode ran one query head per pool item (`gqa_attn_range`), with a dot-product call per K row and an axpy call per V row, so the two query heads of a kv head read its rows twice. A chunk of the prefill attention job was the two query heads of one token: it read all K and V rows of the kv head, and each of its four blocks of 32 outputs walked all the V rows again, so on long prompts every chunk fetched the rows from L3 or memory, the V rows four times. On four threads decode after 1732 tokens of context ran at half its speed after 25.

Now an item of the attention job is the query heads of one kv head for a group of up to 8 tokens of the pass (`ATT_GRP`), and decode is a group of one token. The rows are walked in chunks of 32 positions: the scores of every token of the group over a chunk while its K rows are in L1, then, after the softmax, the sums over V of every token over a chunk, the output blocks of the heads in turn, kept in the outputs between chunks. The K and V rows thus come from memory once per group instead of once per token and query head (Qwen3-4B, with four query heads per kv head, reads them once per pair of heads). The first token of a group also asks for the same cache lines of the V rows a chunk ahead (software prefetch): +2–6% in decode; when every token of the group did it, prefill lost 2%. LFM2-700M gets the same code for its three query heads of 64 values per kv head (`attn_tri_item`); its batched prefill ran attention token by token before. The scores and sums use the operations of the single-head code in the same order, so the logits stay bit-identical: token by token and in passes of 1–16 tokens, on 1–16 threads, for Qwen3-0.6B, 1.7B and 4B and LFM2-700M; the bootable OS gives the same IDs (`results/long-context.txt`); for Qwen3 the scores and the softmax have since changed their order ([Attention in slices of 512 positions](#attention-in-slices-of-512-positions)). Groups of 4 and 8 tokens measured best; with 16, the 8 items of a layer leave half of 16 threads idle.

Qwen3-0.6B, tokens per second: 64 tokens generated after prompts of 25, 227, 872 and 1732 tokens, `-c 2048`, before and after in alternating runs (median of 3); llama.cpp b12810 right after, with its defaults (flash attention on, f16 K and V; `llama-bench -n 64 -d 0,250,900,1760` and `-p 227,872,1732`):

| Threads | Context | Decode: before | after | llama.cpp | Prefill: before | after | llama.cpp |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 227 | 9.9 | 10.2 | – | 28.4 | 27.6 | – |
| 1 | 872 | 6.5 | **8.2** | – | 24.4 | **26.0** | – |
| 4 | 25 | 33.0 | 33.9 | 25.4 | – | – | – |
| 4 | 227 | 28.0 | **31.4** | 19.2 | 100.4 | **103.5** | 76.5 |
| 4 | 872 | 21.0 | **24.7** | 14.2 | 88.6 | **92.6** | 68.3 |
| 4 | 1732 | 14.3 | **20.9** | 10.7 | 71.9 | **81.9** | 60.4 |
| 8 | 25 | 49.5 | 50.0 | 39.0 | – | – | – |
| 8 | 227 | 44.1 | **47.1** | 28.5 | 193.4 | 197.2 | 145.2 |
| 8 | 872 | 32.1 | **38.2** | 21.6 | 158.7 | **178.1** | 124.8 |
| 8 | 1732 | 23.5 | **32.1** | 16.0 | 128.8 | **156.7** | 115.9 |
| 16 | 25 | 52.9 | 53.1 | 38.1 | – | – | – |
| 16 | 227 | 48.3 | 49.4 | 30.9 | 316.3 | **338.4** | 237.2 |
| 16 | 872 | 36.5 | **39.9** | 26.2 | 253.4 | **301.0** | 205.9 |
| 16 | 1732 | 27.9 | **32.3** | 21.1 | 199.4 | **264.7** | 197.7 |

Short contexts do not change. The 4-thread row after 25 tokens is the median of six alternating runs per build (three gave 34.5 → 31.8, within the spread of single runs); in these six-run checks decode after the 25- and 34-token prompts went from 33.0 to 33.9 and from 32.5 to 33.9 tok/s on four threads and stayed at 10.9 on one; prefill of the 34-token prompt on 16 threads gave 241–278 tok/s before and 238–275 after, and LFM2-700M decode after 22 tokens on four threads 31.5 → 33.2.

LFM2-700M has attention in six of its 16 layers and small rows (44 MB per token at 1800 positions). After 1800 tokens its prefill went from 72.4 to 76.8 tok/s on four threads, from 141 to 150 on eight and from 247 to 270 on 16 (llama.cpp 54.7 / 104.7 / 178.9), and decode from 27.4 to 30.3, from 39.6 to 42.1 and from 43.9 to 45.4 (llama.cpp 18.8 / 32.7 / 38.1).

The Qwen3 context is `-c` tokens, 2048 by default, up to `max_seq_len` in the header of the model file: `scripts/export_weights.py` writes 4096 by default, and with `--max-seq-len 40960`, the context of Qwen3, the export differs in that field only. A prompt holds up to 8192 tokens. After the first 512, 2048, 4000, 6000 and 8192 tokens of this repository's English documentation, the logits stay as close to those of Qwen3-0.6B in FP32 (transformers, the same token IDs) as after a short prompt: cosine 0.9993–0.9999, the same top token and the same top five (measured before [Attention in slices of 512 positions](#attention-in-slices-of-512-positions)); the AArch64 build gives 0.9998 and 0.9993 after 4000 and 8192 tokens (`results/long-context.txt`). Speed after 4000 and 8000 tokens of that text, tokens per second (mean of 2 runs, 64 tokens generated, `-c 8272`; llama.cpp `llama-bench -n 64 -d 4000,8000` and `-p 4000,8000`):

| Threads | Context | Decode | llama.cpp | Prefill | llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 4 | 4000 | **13.3** | 4.7 | **60.7** | 49.1 |
| 4 | 8000 | **8.5** | 2.8 | **42.1** | 34.8 |
| 8 | 4000 | **21.4** | 10.4 | **116.6** | 91.7 |
| 8 | 8000 | **13.6** | 4.3 | **79.6** | 69.0 |
| 16 | 4000 | **21.1** | 12.9 | **192.9** | 154.1 |
| 16 | 8000 | **12.5** | 7.6 | **128.8** | 115.6 |

After 8000 tokens a decoded token reads 1.8 GB of K and V rows and the 0.63 GB of weights: about 33 GB/s on 8 threads, the rate at which decode after a short prompt reads the weights on 16, so 16 threads add nothing here. llama.cpp reads half of those bytes (f16 K and V) and still decodes 1.6–3.2 times slower; prefill is 11–27% faster here.

### Attention in slices of 512 positions

On long prompts attention took about a third of prefill (1732 tokens on 16 threads). The score loop read the 128 values of q of both heads again for every position, as 16 registers cannot hold them: 48 loads for 32 multiplications. Every group of 8 tokens read all K and V rows of its kv head again, and the softmax searched each maximum with a scalar loop before dividing every weight. Now:

- Scores come four positions at a time for both heads (`AP_SCT` in `shared/transformer.asm`): each 8-value chunk of q is loaded once per four positions, one accumulator per score adds the 16 chunks in order, and each sum is reduced as ((l0+l1)+(l2+l3))+((l4+l5)+(l6+l7)). One position on its own (`AP_SC1`) gives the same bits. Decode uses it for every position, so it reads the K rows in order, which the hardware prefetchers follow; with tiles of four rows, decode after 1732 tokens was 6–9% slower.
- The positions of a token are split into slices of 512 (`ATT_SLICE`). Per slice, `softmax_part_avx2` (`shared/math.asm`) takes exp(score − the slice's maximum) and their sum, and the sums over V use these weights. A token with more than one slice keeps the maximum, the sum and the 256 sums of each slice in a slot; `ap_merge` scales them by exp(m_s − m), adds them in order and multiplies by 1 / the total.
- When the slices alone give two items per thread (for Qwen3-0.6B on 16 threads, from 1536 positions on), an item is one slice of the whole pass, so each K and V row comes from memory once per pass instead of once per group of 8 tokens, and a merge job (`attn_merge_item`) follows. Otherwise an item walks the slices of its group in turn and merges them itself; decode walks all slices of its token in one pass.

The slices are fixed in the positions, so a token gets the same bits in passes of any size, token by token and on any number of threads (13 configurations, 1–32 threads, f32 and f16 caches, Qwen3 0.6B to 4B; LFM2-700M does not change). The order of the additions differs from the single-head code, so the logits differ from the previous build in their last bits: the largest logit difference after the 34- to 1732-token prompts is 0.5–0.9, with the same top token (Qwen3-0.6B, 1.7B and 4B). Against the NumPy reference of the file (`scripts/verify_ref.py`) the cosine similarity of the logits is 0.99972 before and 0.99984 now after the 34-token prompt, 0.99920 and 0.99957 after 227 tokens, 0.99943 and 0.99940 after 872, and the 64 greedy tokens of the upstream benchmark prompt do not change. Prefill, tokens per second, medians of 5 runs in turn with other jobs on the host (`results/attn-slices.txt`):

| Threads | Prompt | Before | After |
|---:|---:|---:|---:|
| 8 | 227 | 218.5 | 221.5 |
| 8 | 872 | 198.1 | 202.1 |
| 8 | 1732 | 170.9 | **177.2** |
| 16 | 227 | 350.8 | 362.2 |
| 16 | 872 | 325.6 | **335.3** |
| 16 | 1732 | 272.8 | **293.8** |

Other series gave +5.6 to +8.3% for 1732 tokens on 16 threads and +3.7 to +7.8% on 8. Decode stays within 1–2%: after 1732 tokens 22.9 → 23.0 tok/s on four threads and 33.0 → 33.6 on 16. Not used: the old order of the scores with the four partial sums of a position stored between passes (no faster), groups of 16 or 24 tokens per item (half of 16 threads idle), slices of 128, 256 or 1024 positions (no better than 512), and decode split into slice items too (3–5% slower on four threads).


## f16 K and V cache

With `--kv f16` the K and V rows are kept in f16 instead of f32: half the memory (Qwen3-8B at 32,768 positions: 4.8 GB for both caches instead of 9.7 GB) and half the bytes that attention reads per token. A row is rounded to the nearest f16 (`vcvtps2ph`) when it is written. In prefill the attention items widen each chunk of 32 rows into an f32 copy on their stack (`vcvtph2ps`, exact), which every token of the group then reads with the f32 code; in decode, where the one token reads each row once, the loops widen the rows as they load them; the per-head fallback widens one row at a time. So every path still gives the same bits as the others: token by token, in passes of 1–32 tokens and on 1–16 threads, for Qwen3-0.6B Q8_0, Q4_0 and Q4_K, Qwen3-4B and LFM2-700M (50 runs). Without the option nothing changes: the logits are those of the previous build (40 runs), and the bootable OS, whose cores have 32 KiB stacks, keeps f32 rows and gives the IDs of `results/os-batched-prefill.txt` (`results/kv-f16.txt`).

Quality, the KL divergence between the logits with f16 and with f32 rows after the first 64, 128, … 1792 tokens of this README (28 points): Qwen3-0.6B Q8_0 1.2·10⁻³ on average and at most 9.9·10⁻³, the same top token at all 28 points; Qwen3-1.7B 5.3·10⁻⁴ and 2.7·10⁻³, 28 of 28; LFM2-700M 1.5·10⁻³ and 1.4·10⁻², 27 of 28. llama.cpp's own f16 rows against f32 rows on Qwen3-0.6B Q8_0 (`llama-perplexity --kl-divergence -fa off`, 6 chunks of 1024 tokens of the same README) give 1.34·10⁻³ on average and the same top token at 98.3% of the positions. Against Qwen3-0.6B in FP32 ([Long contexts](#long-contexts)) the f16 rows stay as close as the f32 ones after 512–8192 tokens: cosine 0.99938–0.99987 against 0.99926–0.99987, the same top token and top five, KL 0.00000–0.00244 against 0.00000–0.00248. The distance comes from the Q8_0 weights, not from the cache.

Speed, Qwen3-0.6B Q8_0, prefill / decode of 64 tokens after the 227-token prompt and that prompt 4 and 8 times over, `-c 2048`, the two modes in turn, medians of 3 runs; other jobs loaded the host (load average 6–17):

| Threads | Context | f32 | f16 |
|---:|---:|---:|---:|
| 4 | 227 | 102.6 / 30.9 | 105.1 / 30.5 |
| 4 | 872 | 93.9 / 25.5 | 94.6 / **27.9** |
| 4 | 1732 | 82.2 / 20.0 | 84.7 / **22.6** |
| 8 | 227 | 198.3 / 45.7 | 202.5 / 48.9 |
| 8 | 872 | 178.0 / 38.2 | 180.8 / **43.0** |
| 8 | 1732 | 155.3 / 31.3 | 161.3 / **37.5** |
| 16 | 227 | 325.8 / 50.3 | 353.8 / 52.8 |
| 16 | 872 | 305.3 / 40.4 | 316.1 / **44.9** |
| 16 | 1732 | 259.3 / 32.6 | 271.9 / **38.5** |

After 4000 and 8000 tokens of the documentation text of [Long contexts](#long-contexts), `-c 8272`, means of 2 runs:

| Threads | Context | f32 | f16 |
|---:|---:|---:|---:|
| 8 | 4000 | 112.9 / 20.6 | 117.2 / **26.3** |
| 16 | 4000 | 183.0 / 20.4 | 197.8 / **27.6** |
| 8 | 8000 | 78.9 / 13.3 | 83.9 / **18.6** |
| 16 | 8000 | 126.5 / 13.2 | 136.2 / **18.3** |

Decode gains −1…+7% after 227 tokens, 9–20% after 872 and 1732 and 28–40% after 4000 and 8000, where the K and V rows outweigh the weights (after 8000 tokens a decoded token reads 0.9 GB of them instead of 1.8 GB); prefill gains 1–9%. llama.cpp, which keeps f16 rows by default, decodes 2.4–4.3 times slower after 8000 tokens (4.3 and 7.6 tok/s above). f32 stays the default, as it keeps the bits of all earlier results.

These tables come from the first version, in which decode also widened each chunk into the copy. A decoded token reads every row once, so writing the copy and reading it back was pure overhead there; now the decode loops load the f16 rows with `vcvtph2ps` from memory. Against the copies, in turn (medians, 5 runs on 1 and 4 threads, 3 on 8 and 16; means of 2 after 4000 and 8000 tokens; the host was loaded, load average 3–22):

| Threads | Context | Decode: copies | in the loops |
|---:|---:|---:|---:|
| 1 | 1732 | 7.4 | 7.8 |
| 4 | 872 | 26.9 | **28.3** |
| 4 | 1732 | 23.1 | **25.3** |
| 8 | 1732 | 37.0 | **38.6** |
| 16 | 1732 | 36.4 | **38.5** |
| 8 | 4000 | 27.1 | **29.0** |
| 16 | 4000 | 26.8 | **30.0** |
| 8 | 8000 | 18.6 | **20.6** |
| 16 | 8000 | 18.4 | **21.2** |

After 872 tokens one, eight and sixteen threads stayed within the noise (8.8 → 8.8, 41.9 → 42.6, 43.4 → 42.2). In one session with f32 rows, decode after 4000 tokens ran at 29.2 and 30.9 tok/s with f16 rows against 20.1 and 21.2 with f32 (8 and 16 threads), and after 8000 at 20.9 and 21.1 against 14.0 and 13.1: 45–61% faster, and 2.8–4.9 times llama.cpp. The logits are those of the copies in 64 pairs of runs (Qwen3-0.6B Q8_0 and Q4_0, Qwen3-4B, LFM2-700M, both prompts, 1–16 threads, token by token and in passes of 7, with f16 and with f32 rows), and the bootable OS, which keeps f32 rows, is the same binary as before (`results/kv-f16.txt`).

## Upstream's AVX1 build

Since commit `55c63c0` (29 November 2026) upstream builds for CPUs without AVX2, FMA and F16C (`make inference AVX1=1`). Its build of `4329d9d` (7 December) runs the same Qwen3-0.6B export and generates the same 64 greedy tokens as this port on the 34-token benchmark prompt. The two engines ran on the same host one after the other, medians of 3 runs, with llama.cpp b12810 `llama-bench` right after; other jobs loaded the host (`results/upstream-avx1.txt`). Prefill / decode of 64 tokens, tokens per second (llama.cpp: `tg64` at depth 0 and 1732):

| Threads | Prompt | This port | Upstream AVX1 | llama.cpp |
|---:|---:|---:|---:|---:|
| 1 | 34 | **26.4** | 20.0 | 20.6 |
| 1 | 227 | **28.7** | 20.5 | 21.3 |
| 4 | 34 | **98.7** / 32.6 | 71.5 / 33.8 | 74.4 / 25.2 |
| 4 | 227 | **104.7** | 73.0 | 77.8 |
| 4 | 1732 | **82.4** / **20.7** | 58.6 / 19.9 | 56.6 / 7.4 |
| 8 | 34 | **179** / 51.0 | 130 / 51.2 | 145 / 38.5 |
| 8 | 227 | **199** | 136 | 132 |
| 8 | 1732 | **136** / **28.1** | 84.0 / 27.3 | 104 / 12.3 |
| 16 | 34 | **287** / 54.6 | 181 / 54.5 | 205 / 38.6 |
| 16 | 227 | **340** | 214 | 252 |
| 16 | 1732 | **228** / **29.6** | 121 / 28.4 | 159 / 19.9 |

On one thread both engines decoded at 5 to 11 tok/s from run to run while other guests loaded the host, so that row shows prefill only. On 3 December (`cb3d23c`) upstream's build prefilled the 227-token prompt at 110 tok/s on 16 threads and decoded at 35.9 tok/s after the 34-token prompt, against 333 and 53.3 for this port. Since then its pool claims rows in chunks of about M / (4 × threads) instead of one slice per thread, and its batched prefill reads every K and V row once for two query heads. It now decodes as fast as this port after a short prompt, where both read the weights as fast as the memory of this guest allows, and 3–4% slower after 1732 tokens; this port prefills 1.3–1.9 times as fast. Since then this port's prefill gained another 5–14% ([Pipelined pass kernels](#pipelined-pass-kernels)). The comparison of 3 December is in the results file.

Upstream's build needs no F16C, so it also runs on Sandy Bridge (Xeon E5 v1), which this port does not; it still refuses Q4_0 and Q4_K files. Without `-t` it picks 31 threads on this guest (the CPUs it may use, minus one) and gave 117 / 30.1 tok/s (prefill / decode) on the 34-token prompt; this port picks 16 ([Default thread count](#default-thread-count)) and gave 299 / 54.4.

## More threads than free cores

The thread pool inherited from upstream ended a job when every worker had reported back, so a worker that the kernel had not scheduled since the job was published held up all the others; idle workers also spun for 200,000 `pause` instructions before they slept. With more threads than free cores every job waited for time slices (upstream issues #9 and #10): on the 32-vCPU guest with other jobs running, 32 threads decoded at 6–14 tok/s instead of 53 at 16.

Now a job ends when its items are done. Each thread adds the items it ran to a total in its own cache line, and the main thread waits until the totals add up. A worker that wakes up late finds no items left and holds nothing up; if the next job is already published, it takes items of that one. Waiting threads spin for a bound and then sleep on a futex. With fewer threads than CPUs in the affinity mask the bounds are long (1 ms for a worker, 2 ms for the main thread) and count only while the thread runs, so a run hardly ever sleeps; with as many threads as CPUs or more they are short (100 and 300 µs of wall-clock time), so that waiting threads give their cores to the threads that still hold items. Each item is still computed by one thread with the same code: logits and tokens are bit-identical at 1–64 threads (Qwen3-0.6B and LFM2-700M), also with all bounds at 1 µs, which makes the threads sleep and wake on almost every job.

Qwen3-0.6B on the 32-vCPU guest, prefill / decode in tokens per second, medians of alternating runs (`results/thread-pool.txt`):

| Threads | 227-token prompt: before | after | 34-token prompt: before | after |
|---:|---:|---:|---:|---:|
| 16 | 331 / 50.4 | 334 / 48.8 | 254 / 53.4 | 256 / 53.2 |
| 24 | 379 / 46.2 | 390 / 47.5 | 293 / 48.9 | 288 / 50.4 |
| 32 | 98 / 6.3 | **302 / 38.3** | 41 / 11.8 | **248 / 40.8** |
| 48 | 40 / 3.8 | **278 / 34.1** | 30 / 3.8 | **198 / 36.2** |
| 2 × 24, two instances at once | 50–59 / 5.5–6.2 | **140–154 / 19.9–21.3** | – | – |

A decode matrix job was cut into items of 16 rows (64 for the LM head). A thread starts each item without its first rows prefetched, and with Qwen3-0.6B such an item is only 17 KB of Q8_0 or 9 KB of Q4_0 weights. Now an item has the largest power of two of rows up to M / (4 × threads), at least 16 and at most 256: about four items per thread, which still balance threads slowed down by other work (upstream's pool now sizes its chunks the same way). Decode of 64 tokens, tokens per second, medians of 7 runs in turn (`results/decode-items.txt`):

| Model, threads | Items of 16 rows | About four per thread |
|---|---:|---:|
| 0.6B Q8_0, 4 | 32.4 | **33.7** |
| 0.6B Q8_0, 8 | 49.7 | 50.4 |
| 0.6B Q8_0, 16 | 53.2 | 54.0 |
| 0.6B Q8_0, 24 | 50.5 | **51.9** |
| 0.6B Q4_0, 4 | 38.4 | **42.8** |
| 0.6B Q4_0, 16 | 74.3 | **76.6** |
| 0.6B Q4_K, 8 | 63.0 | **66.3** |
| 1.7B Q4_0, 8 | 28.4 | 28.6 |
| 4B Q8_0, 16 | 9.14 | 9.17 |
| LFM2-700M, 8 | 43.7 | 43.5 |

The larger models, whose rows are two to three times longer, and LFM2-700M stay within the noise. Items of 64 rows for every matrix measured about the same; items of 128 rows or about two per thread lost part of the gain at 16 threads. Each row is still computed by one thread with the same code: the logits and 64 generated tokens are those of the previous build in 64 pairs of runs on 2–32 threads (Qwen3-0.6B Q8_0, Q4_0 and Q4_K, 1.7B, 4B, LFM2-700M, f16 K and V rows). The bootable OS gives every core one slice of a decode matrix and does not change.

### Decode prefetch

A row of a decode matrix holds its codes and then its scales, which the kernels read from the row's first block on. Upstream's software prefetch ran as many bytes ahead as a row has codes (K for Q8_0, K/2 for Q4): it reached a row's scales only when that row began, so every row started with a wait for memory, and a Q4 row of K = 1024 (576 bytes) gave it 512 bytes of distance. Now the stream runs one and a half rows ahead, at least 2 KB, so the scales of the next row are on their way while the current one runs, and it stops at the last row of the item: the rows past it belong to other threads, and with 16 threads asking for them early cost 1–2% of decode. One thread streaming Q8_0 rows of K = 1024 from memory reads 6.8 GB/s instead of 6.3. Decode of 64 tokens after the 34-token prompt, tokens per second, medians of 7 runs in turn, with other jobs on the host (load 5–26; `results/decode-prefetch.txt`):

| Model, threads | Before | After |
|---|---:|---:|
| 0.6B Q8_0, 1 | 10.3 | 10.8 |
| 0.6B Q8_0, 4 | 32.0 | **34.6** |
| 0.6B Q8_0, 8 | 48.9 | 50.1 |
| 0.6B Q8_0, 16 | 51.5 | 51.2 |
| 0.6B Q4_0, 4 | 40.0 | **44.2** |
| 0.6B Q4_0, 8 | 65.1 | **69.1** |
| 0.6B Q4_0, 16 | 73.6 | 74.9 |
| 0.6B Q4_K, 8 | 63.0 | **65.8** |
| 1.7B Q4_0, 8 | 26.9 | 27.8 |
| 4B Q4_K, 8 | 11.6 | **12.1** |
| 4B Q8_0, 16 | 8.46 | 8.46 |
| LFM2-700M, 4 | 29.1 | 30.0 |

With one to eight threads, where each thread's own requests to memory are the limit, decode gains 2–11%; with 16, where the memory bus is, it stays within the noise, as do Qwen3-1.7B Q8_0 and LFM2-700M at eight threads (18.1 → 18.2, 41.5 → 41.3). In three earlier series in turn (this stream and variants of it), four threads gained 4–6% with Q8_0 and 7–10% with Q4_0. Only the prefetch changed, so the logits and tokens are those of the previous build: 52 pairs of runs on 1–32 threads (Qwen3-0.6B Q8_0, Q4_0 and Q4_K, both prompts, token by token and in passes; 1.7B, 4B, LFM2-700M, f16 K and V rows, a Q4_0 embedding), and the bootable OS under KVM gives the IDs of the previous build on 8 and 16 vCPUs.

### A finer last round

A profile of decode on 16 threads, with the TSC read around the pool's jobs, showed the matrix jobs of the layers reading the weights at 38 GB/s and the LM head, one long job, at 44 GB/s; this guest reads at most 42 GB/s, with 16–32 threads. A job of a layer lasts about four items per thread, and while its last items run, the threads that have none left wait, half an item each on average; with four threads an item has 256 rows, 278 KB of Q8_0 and about 45 µs. Now the last round of a job, one item per thread, is cut into items of a quarter of the size, at least 16 rows (`tp_head_items`, `tp_tail_shift` in `shared/threads.asm`). Decode of 64 tokens after the 34-token prompt, tokens per second, medians of 7 runs in turn (`results/decode-tail.txt`):

| Model, threads | Before | After |
|---|---:|---:|
| 0.6B Q8_0, 4 | 36.2 | **37.3** |
| 0.6B Q8_0, 8 | 51.7 | **52.8** |
| 0.6B Q8_0, 12 | 54.6 | **55.7** |
| 0.6B Q8_0, 16 | 54.7 | 55.3 |
| 1.7B Q8_0, 8 | 19.5 | **20.1** |
| 4B Q4_K, 8 | 13.0 | 13.2 |
| 0.6B Q4_0, 16 | 76.1 | **78.0** |
| LFM2-700M, 4 | 31.8 | **33.1** |

Decode gains 1–4% at 4–16 threads; in two earlier series four threads gained 4–5%. Two threads alternate between about 19.5 and 21.5 tok/s from run to run, so their median moves by up to 4% between series either way; over 23 runs per build it is 19.9 before and 20.0 after. The rows of an item are computed by the same code, so the logits and tokens are those of the previous build in 52 pairs of runs; the bootable OS gives each core one slice and does not change. Two other changes measured between −2% and +3% and are not used: idle threads prefetching the next matrix into L3, and huge pages or pages touched in advance for the K and V cache, whose first-touch faults (about 62 per token, 3–4 µs each on this guest) and TLB misses cost 1–2% of decode.

### Per-head steps in the attention items

Between the Q/K/V job and the attention job, decode ran QK-norm and RoPE of every head and the copy of the new K and V rows into the caches on the main thread alone: about 0.6 ms of an 18 ms token on 16 threads (`results/decode-tail.txt`, section 1), mostly the K/V store with its first-touch page faults and TLB misses. Now each item of the attention job (two query heads, `attn_pair_item`) first runs these steps for its own heads (`ap_decode_prep` in `shared/transformer.asm`). The first item of a kv head also normalizes and rotates the k head and stores the K and V rows; the other items of that kv head (four query heads per kv head, as in Qwen3-4B and 8B) wait for a flag the first one sets after its stores. LFM2 and other head layouts keep the old order. Decode of 64 tokens after the 34-token prompt, tokens per second, medians of 7 runs in turn (`results/decode-heads.txt`):

| Model, threads | Before | After |
|---|---:|---:|
| 0.6B Q8_0, 4 | 36.8 | **38.3** |
| 0.6B Q8_0, 8 | 53.8 | **54.6** |
| 0.6B Q8_0, 16 | 55.3 | **56.9** |
| 0.6B Q8_0, 16, after the 227-token prompt | 50.8 | **52.9** |
| 0.6B Q4_0, 16 | 77.5 | **81.6** |
| 0.6B Q4_K, 8 | 70.6 | **72.3** |
| 1.7B Q8_0, 16 | 21.3 | 21.6 |
| 4B Q8_0, 16 | 9.40 | 9.49 |
| 4B Q4_K, 8 | 13.46 | 13.52 |

Decode of the 0.6B model gains 1–5%; the larger models gain up to 1%, as these steps are a smaller part of their token. The same functions run on the same values, so the logits after a prompt read one token at a time (`--batch 1`) and the tokens are those of the previous build in 36 pairs of runs (1–32 threads, f32 and f16 caches, Qwen3 0.6B to 4B, LFM2); the bootable OS gives the same tokens on 8 and 16 vCPUs.

## Default thread count

Without `-t` the Linux build used to start 32 threads, upstream's default when the port began. It now takes every CPU of its affinity mask, but no more than 16 or half of them, whichever is larger: 8 on an 8-vCPU guest, 16 on the 32-vCPU test guest, 24 on 48 CPUs. Decode is bound by memory bandwidth well before 16 threads, and on a guest the CPUs past half of a large mask often share a core with another vCPU or with the host's other work. On the 32-vCPU guest, prefill of the 227-token prompt / decode of 64 tokens, tokens per second, medians of 3 runs (`results/default-threads.txt`):

| Threads | Qwen3-0.6B Q8_0 | Qwen3-8B Q4_0 |
|---:|---:|---:|
| 8 | 195 / 48.6 | 14.6 / 7.51 |
| 12 | 283 / 52.1 | 21.5 / 8.46 |
| 16, the new default | 331 / 51.4 | 27.4 / **8.59** |
| 20 | **365** / 51.5 | 32.4 / 8.50 |
| 24 | 346 / 46.6 | **34.3** / 8.24 |
| 32, the old default | 290 / 41.6 | 33.4 / 7.31 |

Both models decode fastest at 12–20 threads; 32 threads decode 19% (0.6B) and 15% (8B) slower than 16. Prefill keeps getting faster up to 20–24 threads, and at 16 it is 9% (0.6B) and 20% (8B) below its best. The default favours decode; for long prompts on a large model `-t 24` prefills faster (8B: 34.3 against 27.4 tok/s) and decodes 4% slower. The logits and tokens are those of the same thread count before.

## Q4_0 and Q4_K weights

On 28–30 November upstream added 4-bit weights: `.asmbin` v4 stores the seven projections of every layer as Q4_0 (blocks of 32 weights, `w = (c − 8)·d` with an fp16 `d`) or as Q4_K (super-blocks of 256 weights with a 6-bit scale and minimum per 32, `w = d·sc·q − dmin·m`), and the embedding optionally as Q4_0. Upstream's kernels for them need AVX2, and its AVX1 build refuses these files. This port runs them with AVX + F16C, and on AArch64 ([Q4_0 and Q4_K weights](../aarch64/README.md#q4_0-and-q4_k-weights)).

- Export: `scripts/export_weights.py --quant q4_0` or `--quant q4_k` (with `--embed-quant q4_0`, `--q8-keep`, `--q4-search`, `--imatrix`) runs upstream's quantization code unchanged. For Qwen3-0.6B it writes the same bytes as upstream's exporter, for Q4_0 and for Q4_K with upstream's importance matrix, so files from either exporter load in either program. Qwen3-0.6B takes 404 MiB instead of 614 MiB, 1.7B 1.06 GiB instead of 1.71, 4B 2.30 GiB instead of 3.99.
- Kernels (`shared/matmul_q4.inc`): the 4-bit codes are unsigned, so `vpmaddubsw` multiplies them with the int8 activations directly, 16 weights per instruction after one `vpand` (or `vpsrlw` and `vpand`). For Q4_0 the activation quantizer also stores, per block of 32, eight times the sums of x over the weights of each int32 lane. Subtracting them gives exactly the lanes that the Q8_0 kernel computes for the int8 weights c − 8, and the float steps that follow are the Q8_0 kernel's. A Q4_0 file therefore gives the bits of its Q8_0 copy, which `scripts/q4_to_q8.py` writes; this tests the kernels end to end. Q4_K multiplies the int32 sums by `d·sc·(x scale)` and subtracts `dmin·m·(x scale)·Σx` per 32 weights. The batched prefill decodes the super-block headers of a row once for all its tokens instead of once per pair of tokens (Q4_K prefill +8–13%). A `vpmaddubsw` sum of two products of a code and an int8 x is at most 3840 in magnitude, so the two 16-byte halves of a block are added as int16 before a single `vpmaddwd`: the int32 lanes do not change, and a block needs one `vpmaddwd` instead of two (prefill 3–12% faster, decode 0–9%, with the same bits; `results/q4-x86.txt`).
- Checks: with 1, 4, 16 and 32 threads, passes of 16 tokens and token by token, on a 20-token and a 227-token prompt, the Q8_0 logits and tokens are unchanged, Q4_0 gives the bits of its Q8_0 copy (also for Qwen3-1.7B, and with a Q4_0 embedding), and Q4_K gives the same bits at every thread count and pass size. Against PyTorch in fp32 on the same dequantized weights, the cosine similarity of the prefill logits is 0.99957 for Q4_0 and 0.99967 for Q4_K (0.99972 for Q8_0), with the same top token. The bootable OS runs the same files: under KVM with 8 vCPUs Q4_0 again equals its copy, in `/bench` and in a two-turn chat. Files with K above 16384 are now refused instead of being misread.

Quality against the BF16 checkpoint, on 55,370 tokens of text in English, Russian, Chinese and Python (documentation and scripts of this repository at fixed commits) in windows of 512 tokens. The weights of each file are dequantized into the PyTorch model, and its logits at every position are compared with those of the BF16 weights (`scripts/quant_quality.py`):

| Weights | Perplexity | KL divergence, mean / 99th pct. | Same top token |
|---|---:|---:|---:|
| BF16 | 16.02 | – | – |
| Q8_0 | 15.99 | 0.001 / 0.008 | 98.2% |
| Q4_K (importance matrix) | 16.96 | 0.097 / 0.78 | 85.3% |
| Q4_0 | 17.71 | 0.163 / 1.36 | 80.4% |

A model this small loses noticeably at 4 bits; Q4_K keeps much more than Q4_0.

Speed on the 32-vCPU guest, tokens per second, prefill of the 227-token prompt / decode of 64 tokens, medians of 5 runs of this port with the models in turn and `llama-bench -r 5` (b12810; for Qwen3-0.6B its Q4_0 and Q4_K_M quantized by its `llama-quantize` from the BF16 GGUF). Other users' jobs ran on the host during this series (load 7–25), so all numbers are lower than in the sections above; a first series at load 1–14 gave the same ratios (`results/q4-x86.txt`). Qwen3-0.6B:

| Threads | This port Q8_0 | Q4_0 | Q4_K | llama.cpp Q8_0 | Q4_0 | Q4_K_M |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 103 / 31.8 | 103 / **36.7** | 102 / 34.4 | 72.5 / 25.2 | 66.4 / 32.1 | 106 / 33.8 |
| 8 | 194 / 45.2 | 192 / **60.1** | 197 / 56.3 | 124 / 37.8 | 121 / 45.4 | 194 / 49.5 |
| 16 | 306 / 48.3 | 315 / **71.3** | 318 / 69.1 | 189 / 41.1 | 188 / 44.4 | 344 / 54.8 |

Qwen3-1.7B and 4B (llama.cpp: its default Q4_0 and Q4_K_M, requantized from the official Q8_0 GGUF, for speed only):

| Model, threads | This port Q8_0 | Q4_0 | Q4_K | llama.cpp Q8_0 | Q4_0 | Q4_K_M |
|---|---:|---:|---:|---:|---:|---:|
| 1.7B, 8 | 67.5 / 16.7 | 67.8 / **23.5** | 68.7 / 23.0 | 43.8 / 13.0 | 40.4 / 18.0 | 68.7 / 17.9 |
| 1.7B, 16 | 115 / 16.4 | 110 / 26.3 | 120 / **26.6** | 60.3 / 14.9 | 52.9 / 22.2 | 120 / 20.3 |
| 4B, 8 | 27.2 / 8.0 | 26.7 / **12.7** | 27.4 / 11.4 | 18.7 / 6.7 | 15.9 / 10.0 | 28.3 / 10.3 |
| 4B, 16 | 48.0 / 8.5 | 48.3 / **13.7** | 48.5 / 13.5 | 25.7 / 7.3 | 24.4 / 10.7 | 50.5 / 10.9 |

Decode reads half the bytes: with Q4_0 it is 15–48% faster than with Q8_0 for Qwen3-0.6B, the more threads the more (memory bandwidth is the limit), and 41–62% for 1.7B and 4B at 8–16 threads; against llama.cpp it is 14–61% faster than its Q4_0 and 2–31% (Q4_K) faster than its Q4_K_M. Prefill is compute-bound and stays at the Q8_0 speed with either Q4 type, 1.6–2.1 times llama.cpp's Q4_0; llama.cpp's Q4_K_M, whose dot product sums whole super-blocks in integers with one activation scale per 256 values (this port keeps one per 32), is level with it or up to 8% faster. llama.cpp's mixes with a Q8_0 embedding like the `.asmbin` files measured within 6% of its default ones. These tables predate the int16 sums in the kernels, which made prefill 3–12% faster; the [Qwen3-8B](#qwen3-8b) series has them.

Since 7 December the batch kernels of both types unpack the codes of a row once for all the token pairs of a pass: `vpsrlw` and `vpand` into K bytes on the stack, which every pair then loads, instead of three operations per 16 bytes for every pair (`shared/matmul_q4.inc`). The outputs keep their bits: in 41 runs per build on 1–32 threads and in passes of 1–16 tokens, a Q4_0 file still equals its Q8_0 copy, and the bootable OS under KVM gives the same tokens on 8 and 16 vCPUs. Q4_K prefill of the 227-token prompt, tokens per second, medians of 3 runs of both builds and of llama.cpp's `llama-bench -r 3` in turn, one session with a load of 4–14 from other jobs (`results/q4-unpack-x86.txt`):

| Model, threads | Before | After | llama.cpp Q4_K_M |
|---|---:|---:|---:|
| 0.6B, 4 | 112.5 | **121.4** | 107.5 |
| 0.6B, 8 | 218.7 | **229.9** | 203.0 |
| 0.6B, 16 | 381.0 | **403.4** | 361.1 |
| 1.7B, 8 | 78.1 | **83.9** | 72.9 |
| 1.7B, 16 | 138.4 | **155.4** | 135.2 |
| 4B, 8 | 31.0 | **33.1** | 29.2 |
| 4B, 16 | 57.4 | **61.0** | 54.1 |

Q4_K now prefills 12–15% faster than llama.cpp's Q4_K_M. Q4_0 gains less, 1–8%, as its kernel also subtracts the x sums of every block.

## Tokenizer

The tokenizer now does what the Hugging Face tokenizer of the model does around BPE (`shared/tokenizer.asm`; the AArch64 build runs the same algorithm). Added tokens such as `<|im_end|>`, `<think>` or the `python` token of LFM2 are taken out of the text first. The rest is cut by the pre-tokenizer pattern of `tokenizer.json` into pieces: words with their leading space, digits (one at a time for Qwen3, up to three for LFM2), punctuation and runs of whitespace. Each piece is BPE-encoded on its own. Upstream applied BPE to the whole text, so merges crossed these boundaries: in `x  y` the two spaces became one token instead of leaving the second space to the word, the digits of a long number merged across groups, and `python3` did not get the added token. The pattern is evaluated in one forward pass without a regex engine. Its Unicode classes (letter, number, whitespace) come from a 3.4 KB table, `shared/unicode_table.inc`, written by `scripts/gen_unicode_table.py`; it matches the classes of the tokenizers library on every code point.

The test corpus has 5,835 texts: paragraphs of this repository's documentation and sources in English, Russian and Chinese, random strings over letters, digits, whitespace, punctuation, combining marks, CJK and emoji, long numbers, runs of spaces and tabs, added tokens inside text, and text for the NFC normalizer of Qwen3 (decomposed paragraphs, random runs of bases and combining marks, Hangul jamo, singletons and composition exclusions; 1,456 texts that NFC changes). On every text the engine prints the IDs of `Tokenizer.encode(text)`, for Qwen3 and LFM2-700M, on x86-64 and AArch64 (`tests/tokenizer_check.py`; `--tokenize` prints the prompt IDs and exits). Before the pre-tokenizer change, the IDs differed on 1,795 of 3,793 Qwen3 texts and on 2,080 of 3,883 LFM2 texts of the first version of this corpus. The prompts of all measurements here tokenize as before, so their logits are unchanged. An 8 KB prompt now takes about 10 ms to tokenize instead of 0.45 s.

For Qwen3, whose `tokenizer.json` normalizes with NFC, the text between added tokens is normalized first, as UAX #15 defines it: canonical decomposition (Hangul algorithmically), canonical order of the combining marks, canonical composition, in one pass that keeps one starter and its marks. The data is that of the tokenizers library, which is older than the Unicode 13 of Python: 59 marks from Unicode 10–13 are starters for it, and one decomposition (U+11938) is missing. `scripts/gen_unicode_table.py` takes it from the library itself (combining classes from how it orders marks, decompositions where they expand to its NFD, compositions where its NFC composes them): 19.7 KB in the binary, next to the 3.4 KB of classes. Text below U+00C0 skips the pass, since nothing there decomposes or combines; LFM2 has no normalizer.

## The bootable OS at rest

Upstream's OS kept every core busy while it waited: the worker cores looked for the next job in a `pause` loop, and the boot core polled COM1 and the PS/2 keyboard, so a guest with 8 vCPUs held 8 host cores at the prompt. Now a worker core that has had no job for 20 ms (`IDLE_SPIN_US`) counts itself in `tp_sleepers` and sleeps in `hlt`. The boot core reads that count after it publishes a job and, when it is not zero, sends one IPI to all other cores (`tp_wake_aps`). It waits for input the same way: it polls for 20 ms after the last key, then sleeps in `hlt` until COM1 or the keyboard raises its IRQ, which the I/O APIC now routes to it, or until a one-shot LAPIC timer fires after 50 ms. The 8259 PIC and the inputs of every I/O APIC but these two are masked, and any other vector that still comes only ends a `hlt` early; without an I/O APIC in the MADT the timer fires every millisecond instead, if it runs while the core is halted (ARAT), and otherwise the boot core polls as before. Within a request the jobs follow each other by microseconds and no core sleeps, so the IDs stay the same (`results/os-idle.txt`).

In a KVM guest that itself runs in the KVM guest of the main results, QEMU took 100% of a host core per vCPU at the prompt, 800% with 8 vCPUs and 1600% with 16; now it takes 0.5–0.7% with 1, 8 or 16 vCPUs (19% with 8 when the timer alone wakes the boot core every millisecond). Commands typed over COM1 or the PS/2 keyboard are answered as fast as before, and decode keeps its speed. A request that comes after the cores fell asleep waits for them to wake: in this nested guest 8 ms with 8 vCPUs and 11 ms with 16, so prefill of the 25-token `/bench` prompt after a second at the prompt went from 194 to 183 tok/s and from 341 to 297; a build that keeps spinning for 2 s matched the old speed.

## Limitations

- Prefill (see above) is faster than llama.cpp at 1–16 threads on a 227-token prompt (+32% at 16 threads) and on the 34-token prompt (277 vs 221 tok/s at 16 threads in one session, [A short last pass](#a-short-last-pass)).
- Dense Qwen3 models (0.6B, 1.7B, 4B and 8B tested; Q8_0, Q4_0 or Q4_K weights; a separate LM head is Q8_0) and one specific [LiquidAI/LFM2-700M checkpoint](LFM2.md), which has its own model format, context limit and measurements. The architectures are hard-coded, a Qwen3 prompt holds up to 8192 tokens and the context is capped by `max_seq_len` of the export (4096 by default, see [Long contexts](#long-contexts)), and there is no GPU support or network API.
- Under Linux the default thread count follows the affinity mask ([Default thread count](#default-thread-count)). It was chosen on the 32-vCPU test guest; another machine may do better with another `-t`. More threads than free cores no longer stall the pool ([More threads than free cores](#more-threads-than-free-cores)).
- F16C is required for the FP16 block scales, so Sandy Bridge (Xeon E5 v1) is not supported; [upstream's AVX1 build](#upstreams-avx1-build) runs there.

## Reproduce

```bash
make inference os test-math          # needs nasm and binutils
python3 scripts/test_math.py build/test_math
nasm -f elf64 -DFAST_Q8=1 -Ishared/ ivybridge/test_matmul_k.asm -o build/test_matmul_k.o
ld --gc-sections -s -z noexecstack build/test_matmul_k.o build/syscalls.o build/matmul.o -o build/test_matmul_k
python3 ivybridge/test_matmul_k.py build/test_matmul_k
nasm -f elf64 -DFAST_Q8=1 -Ishared/ ivybridge/kbench.asm -o build/kbench.o
ld --gc-sections -z noexecstack build/kbench.o build/matmul.o -o build/kbench
python3 ivybridge/kbench.py build/kbench   # kernel cycles per row, token and block
# model export: see 01-qwen3-inference/README.md; 4-bit: --quant q4_0 or --quant q4_k [--imatrix upstream's scripts/imatrix/qwen3-0.6b.npz]
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q4_0.asmbin --quant q4_0
python3 scripts/q4_to_q8.py models/qwen3-0.6b-q4_0.asmbin models/q4_0-as-q8_0.asmbin   # must give the same logits
python3 scripts/export_weights.py --model-dir models/qwen3-8b-bf16 --out models/qwen3-8b-q4_0.asmbin --quant q4_0   # separate Q8_0 LM head
python3 tests/untied_head.py make models/qwen3-0.6b-bf16 models/qwen3-0.6b-untied   # LM head = the embedding shifted by a row
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-untied --out models/untied-q8_0.asmbin
build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p Hi -n 1 --dump-logits tied.bin; build/asm-llm -m models/untied-q8_0.asmbin -p Hi -n 1 --dump-logits untied.bin
python3 tests/untied_head.py check tied.bin untied.bin   # the same logits shifted by one
python3 scripts/quant_quality.py --hf-dir models/qwen3-0.6b-bf16 --text some.txt models/*.asmbin   # needs torch, transformers
python3 tests/tokenizer_check.py expect /path/to/Qwen3-0.6B/tokenizer.json build/tok-qwen3.json   # needs tokenizers
python3 tests/tokenizer_check.py run build/asm-llm models/qwen3-0.6b-q8_0.asmbin build/tok-qwen3.json -t 1 -c 16
ivybridge/bench.sh build/asm-llm models/qwen3-0.6b-q8_0.asmbin /path/to/llama-bench /path/to/Qwen3-0.6B-Q8_0.gguf "1 4 8 16" 3 out.csv
```

Bootable ISO: `make os-iso MODEL=models/qwen3-0.6b-q8_0.asmbin` (needs `grub-pc-bin grub-efi-amd64-bin mtools xorriso`). A Proxmox VE VM without disk or network:

```bash
qm create 250 --name asm-llm-os --machine pc --bios seabios --cpu host --cores 8 \
  --memory 2048 --balloon 0 --vga std --serial0 socket \
  --sata0 local:iso/asm-llm-os.iso,media=cdrom --boot order=sata0 --ostype other --onboot 0
qm start 250 && python3 ivybridge/serial_bench.py 250 3; qm stop 250
```

Attach the ISO as `sata0`. With `ide2`, as in the upstream instructions, GRUB needs about 64 s to read the 614 MiB model; with `sata0` it needs about 8 s. `serial_bench.py` runs on the Proxmox host: it waits for the `asm-llm>` prompt on the VM serial socket and runs `/bench`.

## License

MIT, as upstream. Original work © 2026 Alexey Fateev ([alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)).
