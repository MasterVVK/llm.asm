# llm.asm on AArch64 (Cortex-A76 / Cortex-A55)

**English** · [Русский](README.ru.md) · [简体中文](README.zh-CN.md)

A port of the [llm.asm](https://github.com/alesha-pro/llm.asm) Linux inference engine (Qwen3-0.6B Q8_0) to AArch64 assembly, written from scratch with GNU `as` and `ld`: no C, no libc, a 130 KB static ELF (`build/asm-llm-arm64`). It uses the same model files (`.asmbin` v2, v4 with [Q4_0 and Q4_K weights](#q4_0-and-q4_k-weights), and ALF2 for [LFM2-700M](#lfm2-700m)), chat templates, tokenizer and output format as the x86-64 build. Qwen3-30B-A3B, a mixture of experts, runs from an `.asmbin` v5 made from a GGUF ([Qwen3-30B-A3B](#qwen3-30b-a3b-a-mixture-of-experts)). Qwen3.6-35B-A3B, whose layers mix the tokens mostly with Gated DeltaNet, runs from an `.asmbin` v6 ([Qwen3.6-35B-A3B](#qwen36-35b-a3b-gated-deltanet)). Qwen4-35B-A3B, which adds hyper-connections and per-layer n-gram tables to it, runs from an `.asmbin` v7 ([Qwen4-35B-A3B](#qwen4-35b-a3b-hyper-connections-and-n-gram-tables)). With `--npu` the matrix products and the attention of the prompt run on the RK3588's NPU ([Prompt on the NPU](#prompt-on-the-npu)).

## What differs from the x86-64 code

- `sdot` (ARMv8.2 dot product) multiplies signed bytes directly, so the x86 sign trick is not needed.
- At load time the weights are repacked with 4 rows interleaved per 4-byte group, the idea behind llama.cpp's `q8_0_4x4`. One `sdot` by element then computes 4 rows, and x is loaded once per 4 rows. Each pair of blocks carries its fp16 scales in front of its quants, so the kernels read the weights as one stream ([Weights in one stream](#weights-in-one-stream)). The repacked copy keeps the file offsets. `--norepack` switches to the plain row kernel (Q8_0 only; Q4 files are always repacked).
- The GEMV and prefill kernels come in copies that differ only in software prefetch. Every thread is pinned to one CPU of the `taskset` mask and reads `MIDR_EL1`: A55 threads take the copy for the in-order core, A76 threads the copy for their number ([Decode prefetch](#decode-prefetch)). The main thread, which does all sequential work, is always placed on a big core.
- Work is distributed dynamically: threads claim chunks of rows with an LSE compare-and-swap (`casal`), so fast cores take more (16 rows; equal chunks of up to 256 rows on A55-only sets and on two A76, see [Automatic threads](#automatic-threads-and-qwen3-17b)). The result does not depend on which thread computes which row. A job ends when its chunks are done, not when every thread has reported ([Two programs on the same cores](#two-programs-on-the-same-cores)).
- Threads wait with `ldaxr` + `wfe`, and after a bound they sleep on a futex.
- The repacked weights are placed on 2 MiB transparent huge pages (`madvise`) by default; `--nohugepages` turns this off.
- Not ported: interactive chat, sampling (greedy only), the bare-metal OS and `FAST_Q8=0`.

## Correctness

- Logits and text are bit-identical on 1×A76, 4×A76, 1×A55, 4×A55 and all 8 cores.
- Against the x86-64 builds, the cosine similarity of the prefill logits is 0.99971. The two x86-64 builds differ from each other at the same level (0.99970). The first 15 of the 64 greedy tokens match the x86-64 output; then a near-tie flips: at that step four candidates lie within 0.23 of each other.
- The tokenizer runs the algorithm and the Unicode table of the x86-64 build ([Tokenizer](../ivybridge/README.md#tokenizer)) and gives the IDs of the Hugging Face tokenizer on all 5,835 texts of `tests/tokenizer_check.py` for both models, the NFC of Qwen3 included. On the board, `--norepack --nohugepages -t 1 -c 16` skips the copy of the weights for these runs.

## Results

Board: FriendlyElec CM3588 Plus (RK3588: 4× Cortex-A76 at 2.3 GHz + 4× Cortex-A55 at 1.8 GHz, 32 GB LPDDR4X), Debian 12, kernel 6.1. Qwen3-0.6B Q8_0, prompt of 34 tokens, 64 generated tokens, 3 runs. llama.cpp b12810 was built natively (`-mcpu=cortex-a76.cortex-a55`, dotprod, OpenMP) and measured with `llama-bench`. Cores were selected with `taskset`: cpu0–3 are A55, cpu4–7 are A76.

Decode in tokens per second, with the board's default DDR governor (`dmc_ondemand`) and with DDR fixed at 2400 MHz (`results/*.csv`):

| Cores | This port, default | llama.cpp, default | This port, DDR fixed | llama.cpp, DDR fixed |
|---|---:|---:|---:|---:|
| 1×A76 | 19.7 | 23.0 | 19.6 | 22.7 |
| 2×A76 | 28.0 | 31.5 | 28.1 | 31.6 |
| 4×A76 | **34.3** | 30.5 | **32.7** | 30.7 |
| 1×A55 | 3.0 | 4.8 | 4.5 | 5.7 |
| 2×A55 | 3.5 | 9.7 | 6.2 | 10.0 |
| 4×A55 | 10.3 | 16.0 | 11.0 | 16.1 |
| all 8 | 28.6 | 19.6 | 28.8 | 22.1 |

Prefill with DDR fixed, tokens per second: this port 26.8 / 37.8 / 44.6 on 1 / 2 / 4 A76, 6.1 / 8.5 / 14.8 on 1 / 2 / 4 A55, 35.5 on all 8; llama.cpp 64.4 / 125.8 / 227.7, 14.3 / 28.5 / 56.0 and 156.8.

## Findings

- **Big cores.** llama.cpp is 12–16% faster on 1–2 A76; this port is 7–12% faster on 4 A76, where memory bandwidth is the limit and lower synchronization overhead pays off. 34 tok/s on 4 A76 is the best result on the board. With the prefetch chosen by the number of A76 threads ([Decode prefetch](#decode-prefetch)) the port is now also faster on one A76 (25.7 vs 23.0 tok/s) and 35 tok/s on four; with 256-row work chunks also on two (33.6 vs 31.5 tok/s, [Automatic threads](#automatic-threads-and-qwen3-17b)). After a 1732-token prompt it decodes at 20.4 tok/s on four A76 and 14.9 on one, llama.cpp at 7.0 and 2.7 ([Long contexts](#long-contexts)).
- **Little cores.** llama.cpp was 1.3–1.6× faster on A55 with DDR fixed. With equal work chunks, 64 KB-aligned activation buffers ([A55 and the address of x](#a55-and-the-address-of-x)) the weights in one stream ([Weights in one stream](#weights-in-one-stream)) and 64-bit loads ([A55: 64-bit loads](#a55-64-bit-loads)) this port is now faster with the default governor: Qwen3-0.6B decode 7.8 / 12.4 / 20.2 vs 4.8 / 9.7 / 16.0 tok/s on 1 / 2 / 4 A55, prefill 82 vs 52 on four.
- **DDR frequency.** With the default governor, work on A55 cores alone keeps the memory at 534 MHz, while any A76 at work raises it to 2400 MHz. A55-only workloads were therefore memory-starved by default: on one A55 the first version gained 49% when DDR was fixed. The governor raises the clock once the DDR load passes 40%, which one A55 now reaches (1320–2400 MHz).
- **Mixing.** Adding A55 cores to the four A76 slowed decode down in both engines, because memory bandwidth is already saturated; so the A55 of a mixed pool now sit out generation, which then runs as on the four A76 (Qwen3-0.6B Q4_K on all 8 cores, after 227 tokens: 45.9 instead of 38.1 tok/s). Prefill gains since mixed sets run 24-token passes and give the A55 smaller items ([A76 and A55 together](#a76-and-a55-together)): with `-t 6` (two A55 left free) 327 instead of 297 tok/s on a 227-token prompt. With all 8 cores busy, single runs drop to 150–220 tok/s whenever another process takes one of the cores that every job waits for (`results/mixed-cores.txt`, `results/thread-start.txt`). A plain run uses the four A76; with all cores allowed, `-t 4` picks them too.
- **NPU.** With `--npu` the matrix products and the attention of the prompt run on the RK3588's NPU in fp16: on four A76 prompts of Qwen3-0.6B are 2.1–6.1 times faster (227 tokens: 1237–1385 instead of 283–300 tok/s, 1732 tokens: 1035–1105 instead of 182), of Qwen3-1.7B 2.5–7.2 times, of Qwen3-4B Q4_K 3.2–9.2 times (227 tokens: 265–266 instead of 35–36 tok/s, 1732 tokens: 239–242 instead of 26.3) and of Qwen3-8B Q4_K 2.9–10.7 times (227 tokens: 143–146 instead of 17.8–19.0, 1732 tokens: 148–150 instead of 14.0–14.2), with logits closer to the reference; the NPU and the CPU work at once on the two halves of a pass, the NPU adds the parts of a split product itself, its weights get the banks they need to stream at full speed, and the threads keep the softmax ([Prompt on the NPU](#prompt-on-the-npu)).
- **Server.** `--serve` keeps the model and the NPU's weights between prompts, and `scripts/serve.py` puts an OpenAI-compatible HTTP API in front of it: Qwen3-4B with `--npu` gives the first token of a 34-token prompt after 0.36–0.39 s instead of the 4.2 s of a single run, which loads the model and makes the NPU's fp16 weights first ([Server](#server)).
- **Mixture of experts.** Qwen3-30B-A3B (30.5 B parameters, 3.3 B per token) runs from its Q4_K_M GGUF, converted without loss. With `--npu` on four A76 its prompt takes 51–54 tok/s from 227 to 1732 tokens (53–59 on all eight cores), 2.8–3.0 times as fast as Ollama and 2.8–3.7 times as fast as llama.cpp, and it decodes at 6.0–10.1 tok/s, 23–46% faster than Ollama. The greedy text is llama.cpp's byte for byte ([Qwen3-30B-A3B](#qwen3-30b-a3b-a-mixture-of-experts)).
- **Gated DeltaNet.** Qwen3.6-35B-A3B (34.7 B parameters, 3 B per token; three layers in four with a linear attention, Gated DeltaNet) runs from an `.asmbin` v6 made from its GGUF. On four A76 its prompt takes 29–45 tok/s from 34 to 1739 tokens on the CPU (30–49 on all eight cores), about twice as fast as llama.cpp, and 36–63 tok/s with its projections on the NPU (36–67), 2.5–3.1 times as fast and closer to the float64 reference; it decodes at 6.2–7.3 tok/s, 1.5 times as fast as llama.cpp. The greedy text is llama.cpp's byte for byte ([Qwen3.6-35B-A3B](#qwen36-35b-a3b-gated-deltanet)).
- **Hyper-connections and n-gram tables.** Qwen4-35B-A3B (Qwen3.6's layers with a residual of four streams mixed before each block, and an n-gram table of 20.5 billion values of which each token reads 16 rows) runs from an `.asmbin` v7 made from its GGUF; the table stays in its own file. On four A76 its prompt takes 27–33 tok/s from 45 to 1750 tokens on the CPU, 2.6–3.2 times as fast as llama.cpp, and 28–47 tok/s with all its matmuls but the experts' on the NPU, 3.3–4.9 times as fast, with 2 GiB of their fp16 weights pinned and the other layers converted again for each prompt; it decodes at 4.6–6.0 tok/s, 1.55 times as fast. Its sparse attention (QSA) takes the context past 2,048 tokens: a prompt of 4,181 tokens runs at 30 tok/s (38 with the NPU) and one of 10,914 at 20.7 (27.1), and at both lengths the greedy text keeps llama.cpp's for 20 tokens of 24. Against a float64 reference on the GGUF's exact weights its first token is closer than llama.cpp's for all three prompts with the NPU (for two on the CPU), and where the two engines' greedy texts part, it keeps the reference's token ([Qwen4-35B-A3B](#qwen4-35b-a3b-hyper-connections-and-n-gram-tables)).
- **Prefill** is batched, with a register-tiled matrix kernel, one attention job per layer and the per-token steps spread over the threads: on 4×A76 this port is 45% faster than llama.cpp on a 227-token prompt (297–300 vs 206 tok/s), 34% on a 34-token one (286 vs 213) and 52% on a 1732-token one (185 vs 122, [Long prompts](#long-prompts)), on one A76 29% faster and on four A55 62–77% faster (84–94 vs 52–53; token by token, llama.cpp is 1.6–4.3× faster).

## Ollama and two OSes at once

Ollama 0.32.5 got the same Q8_0 GGUF in a private instance; its speed is taken from its own `eval_count` / `eval_duration`. On the host, decode in tokens per second, with the SoC cooled below 70 °C before every measurement (`results/three-engines-host.csv`):

| Cores | This port | llama.cpp | Ollama |
|---|---:|---:|---:|
| 1×A76 | 19.5 | 23.0 | 22.0 |
| 4×A76 | **34.2** | 29.8 | 29.0 |
| 1×A55 | 3.0 | 4.9 | 4.4 |
| 4×A55 | 10.3 | 15.8 | 13.3 |
| all 8 | 28.0 | 22.9 | 22.2 |

Two KVM guests at once (QEMU in Docker, a minimal Linux initramfs in each), one pinned to the four A76 and one to the four A55 (`vm/`, `results/vm/`). Median decode, tokens per second:

| | A76 guest | A55 guest | Sum |
|---|---:|---:|---:|
| This port, each guest alone | 34.2 | 10.0 | — |
| This port, both at once | 21.7 | 6.0 | 27.7 |
| Ollama, each guest alone | 28.0 | 12.7 | — |
| Ollama, both at once | 18.8 | 7.4 | 26.2 |

Both guests together deliver less than the A76 guest alone. Within seconds the A76 guest drops from 30 to 22 tok/s while still at full clock, because the clusters share DDR and the L3. Within a minute the SoC reaches 85 °C and throttles the A76 to 1.8–2.0 GHz and the A55 to 1.2 GHz. KVM itself costs almost nothing: 34.2 tok/s in the guest, 34.3 on the host.

## Automatic threads and Qwen3-1.7B

Without `-t` the engine starts one thread per big core of the `taskset` mask, or one per allowed CPU when the mask has only A55 cores. A plain run on the whole board therefore lands on the four A76: 34.4 tok/s instead of 28.6 with all 8 cores. Work chunks are 16 rows when any big core takes part (in prefill, A76 and A55 together take items of 8 and 32 rows, see [A76 and A55 together](#a76-and-a55-together)). On A55-only sets they are up to 256 rows long, which stream memory better (12.8 instead of 10.3 tok/s on 4×A55 against 16 rows), and every thread gets as many: the 1536-row matrices of LFM2-700M made 6 chunks for 4 threads, so two threads ran a second chunk while the other two waited. With 8 chunks of 192 rows LFM2 on 4×A55 gained 11–12% in prefill and 6% in decode, and Qwen3-0.6B on 3×A55 (1024-row matrices) 11–12% and 7% (`results/a55-chunks.txt`). On A76-only sets the best size depends on the number of threads: two A76 lost 15% in decode with 16-row chunks (Qwen3-0.6B: 33.6 instead of 28.7 tok/s with chunks of 256, LFM2-700M: 27.5 instead of 25.9) and 4–5% in prefill, so they take equal chunks of up to 256 rows; three take 32 rows for decode (+2% for Qwen3) and equal chunks of up to 256 rows for prefill (+1.5–2%); one and four keep 16 rows, where larger chunks did not pay (`results/a76-chunks.txt`), except four A76 in prefill: with 24 tokens per pass their prefill items take 32 rows (+1%, `results/batch-size.txt`). Qwen4's mixers take other chunks: rows of at most 256 values go in chunks of 64 and matrices of at most 512 rows in chunks of 4, so a claim of the up matrix (8192 rows of 256) streams more than 4 KB and the 260 rows of down end together on the four threads; up and down then took 8.1 and 8.6 ms a token instead of 11.7 and 9.2 in every run, and decode after a short prompt 154.4 ms a token instead of 158.2 by the median of three runs each (single runs' means spread by 3–4 ms). `--chunk-shift n` sets 2^n rows for experiments.

Qwen3-1.7B Q8_0, decode in tokens per second, same method as above (this port now and in its first version; prefill of the 34-token prompt now 25.1 / 98 / 27.2 tok/s and of the 227-token one 25.4 / 106 / 27.9 on 1×A76 / 4×A76 / 4×A55, `results/qwen3-1.7b.txt`, `results/attn-groups.txt`, `results/a55-loads.txt`, `results/thread-start.txt`, `results/batch-size.txt`):

| Cores | This port | first version | llama.cpp | Ollama |
|---|---:|---:|---:|---:|
| 1×A76 | **9.9** | 7.1 | 8.4 | 8.6 |
| 4×A76 | **13.0** | 11.7 | 10.8 | 11.1 |
| 4×A55 | **8.3** | 5.3 | 6.4 | 6.0 |

## Batched prefill

Same scheme as the x86-64 build, with 24 tokens per pass on one or four A76 and on A76 and A55 together, 16 elsewhere (see below). The pass kernel is a 4 row × 4 token register tile on the repacked weights: one load of a block's weights serves four tokens, and each token keeps one SDOT chain per block, so four independent chains cover the SDOT latency of the in-order A55; each half-block loads while the SDOTs of the other half run. Per token the int32 SDOT sums are exact and the float steps are those of the single-token kernel, so the logits are bit-identical to token-by-token prefill on every core set.

Kernel alone, data in L1 (`aarch64/kbench.s`), cycles per row, token and 32-value block: A76 1.73, A55 3.8 (A76 with LD1R loads of the x scales: 1.86; A55 with 128-bit loads: 6.0, see [A55: 64-bit loads](#a55-64-bit-loads); 4 × 2 tile: 1.93 and 8.1; first version: 2.35 and 11.0). On the A76, SCVTF and FCVTL take two cycles of a SIMD pipe, which bounds this kernel at about 1.56 cycles there. LD1R loaded the x scale of each token into all four lanes, and on the A76 it also takes a SIMD issue slot, four per block next to 32 SDOT and 16 other SIMD operations; plain LDR S loads and FMUL by element give the same products, and prefill gained 5–7% on the A76 cores and 1% on four A55 (`results/attn-groups.txt`). Against the 4 × 2 tile, in alternating runs, prefill gained 3–9% on the A76 cores and 13–19% on four A55 (`results/prefill-tile44.txt`). As with decode, the first pass over a row group waits for its weights from DRAM unless they are prefetched far enough ahead, and how far depends on how many A76 stream at once: the kernel has copies by that number, with two L2 prefetches per block 12 KB ahead for one thread, 6 KB for two, 4 KB for three and 3 KB for four (none on the A55; a prefetch of the next row group's scales gained 8–11% there until the scales moved into the weight stream, [Weights in one stream](#weights-in-one-stream)). That added 16–21% on one A76, 4–11% on two and 2–7% on three or four (`results/prefill-prefetch.txt`). The 16 activation slots of a pass are 16 KB plus a pad apart; with a 64-byte pad, slot t began t cache sets after slot 0, and the 16 rows of a 1536-wide pass crowded into 39 sets of the 4-way L1, to be reloaded from L2 for every row group. A 1536-byte pad spreads them over the cache: prefill +3–4% on 4×A55 and +2% for Qwen3 on one A76 (`results/prefill-slots.txt`).

Attention of a pass is one pool job per layer. A chunk is two query heads, which read the same kv head, for all tokens of the pass (8 of them when A76 and A55 share the job; before [Long prompts](#long-prompts) a group of 16, or 8 with more than two threads), and it walks the positions in chunks of 32 K or V rows (16 on an A55): the scores of every token of the group are computed on one chunk of K rows, and after softmax the sums over V on one chunk of V rows, while the chunk is in L1. Scores are computed for 2 heads × 2 tokens × 4 positions at once in the layout and reduction order of the single-token dot product, so every q and K load serves two multiply-adds (2 heads × 2 positions before, see [Long prompts](#long-prompts)). Each 32-value output block of both heads stays in registers over the positions of a chunk, and the next chunk goes on from the stored sums, so every output is accumulated over the positions in order; the logits stay bit-identical. Before, a chunk was the two heads of one token, and the 16 chunks of a head pair read the same K and V rows one after the other: on one A76 the sum over V took 81–93 cycles per position and head pair, against 48 when the same chunk ran again right away, so most of the time went into waiting for K/V rows from L2 or DRAM (on four threads, into four cores). With token groups prefill gained 2–4% on one A76 and four A55 and 4–5% on four A76. Softmax and SwiGLU now compute expf inline, two vectors at a time with the constants loaded once per call (+1–2% on one A76; `results/attn-groups.txt`).

Between the matrix passes, residual adds, RMSNorm, activation quantization and SwiGLU run as pool jobs, with one token per chunk (SwiGLU: a quarter of a token), and the attention job quantizes its own outputs. QK-norm, RoPE and the KV copy run inside the Q/K/V pass: a chunk is one head for all tokens, and the core applies these steps to the rows it has just computed. Each step runs the single-token code, so the logits stay bit-identical. Running SwiGLU inside the gate/up pass and the residual add inside the projections, as tried on x86-64, measured slower on these cores (`results/prefill-fused.txt`).

Prefill, Qwen3-0.6B, tokens per second (5 runs, each started below 65 °C; llama.cpp as above, `llama-bench -p 34,227`; `results/batch-size.txt`, `results/thread-start.txt`, `results/attn-groups.txt`, `results/prefill-prefetch.txt`, `results/prefill-slots.txt`, `results/a55-chunks.txt`, `results/a55-alignment.txt`, `results/prefill-tile44.txt`, `results/long-prompts.txt`, earlier steps in `results/prefill-tiles.txt`, `results/prefill-attention.txt`, `results/prefill-steps.txt`, `results/prefill-fused.txt`):

| Cores | 34 tokens: token by token | 34 tokens: batched | 34 tokens: llama.cpp | 227 tokens: batched | 227 tokens: llama.cpp |
|---|---:|---:|---:|---:|---:|
| 4×A76 | 49 | **285–288** | 213 | **297–300** | 206 |
| 1×A76 | 37 | **76–77** | 60 | **73–74** | 57 |
| 4×A55 | 28 | **86–94** | 53 | **84–86** | 52 |

On one A76 the 34-token prompt varies by up to 10% between runs and sessions (`results/prefill-slots.txt`, `results/thread-start.txt`). Longer prompts: [Long prompts](#long-prompts).

Against the previous version in alternating runs, QK-norm, RoPE and the KV copy inside the Q/K/V pass add 7% on 4×A76 on the 34-token prompt (182 → 195 tok/s) and 2% on the 227-token one (221 → 226); one A76 and 4×A55 stay within −1…+4%. The per-token steps in the pool before that added 9% on 4×A76 and 7% on 4×A55 on the 227-token prompt, and batched attention 8–11%. The first batched version (one 4-row group and one token at a time) reached 150 / 47 / 29.5 tok/s on the 34-token prompt and 157 / 43 / 27.8 on the 227-token one.

The workers are started after the model is loaded. The main thread pins itself to the first big core and then creates them with `clone()`, and a new thread inherits that one-CPU mask: it could only start when the scheduler preempted the main thread, which by then was running the first job of the prompt. In a profile by pool job that first job, the RMSNorm of layer 0, took 22 ms on four A76, against 9.7 ms for the other 839 RMSNorm jobs together. Now the main thread moves each new worker to its CPU at once (`sched_setaffinity` on its thread ID) and waits until all of them run pinned. The 34-token prompt gained 15% on 4×A76 (226 → 259 tok/s), 9% on two A76 and 3% on four A55, the 32-token prompt of LFM2 13% on 4×A76, the long prompts 2–4% on 4×A76; one A76 has no workers (`results/thread-start.txt`).

Every pass reads all the weights once, and the missing tokens of a group of four are computed and not stored, so a pass costs as much compute as the next multiple of 4 tokens. On four A76, which claim 16-row chunks, passes of 24 tokens were 4–5% faster than 16 on the long prompts and 32-row chunks for the prefill items added 1%; on one A76 24 tokens gained 2–3%. On two and three A76, which take equal chunks of up to 256 rows, and on four A55 with their 32 KB L1D, passes larger than 16 tokens were up to 6% slower. So a pass is 24 tokens on one or four A76 (and on A76 and A55 together, see [A76 and A55 together](#a76-and-a55-together)), 32 with Q4_0 or Q4_K weights on the A76 alone ([Q4_0 and Q4_K weights](#q4_0-and-q4_k-weights), [Q4_K prefill on the A76](#q4_k-prefill-on-the-a76)) and 16 elsewhere, and unless `--batch` is given, a rest of up to 8 tokens more than a pass goes in one pass: the 34-token prompt runs as 24 + 10 on four A76 and as 16 + 18 on two, instead of 16 + 16 + 2, and a 32-token prompt as one pass on four A76. Against the previous build, Qwen3-0.6B gained 6% on 4×A76 on the 227-token prompt (279 → 295 tok/s) and 11% on the 34-token one (259 → 286), LFM2 6% and 5% (220 → 233, 221 → 232); one A76 up to 3%, two and three A76 0–4% on the short prompts; the logits do not change. LFM2 on four A55 decodes 2–3% and prefills 1–2% slower with this build. A build with the old size of the activation arena does not, while keeping the code and .bss at their old offsets, or moving the prefill buffers out of the arena, did not help: the arena, placed next to the model file, moves with its size, another case of [A55 and the address of x](#a55-and-the-address-of-x). Qwen3-0.6B does not move (`results/batch-size.txt`).

What is left, 227-token prompt (a profile by pool job, `results/attn-groups.txt`, `results/thread-start.txt`, `results/batch-size.txt`): on one A76 the matrix passes, the Q/K/V pass included, take 2.70 s of 3.19 s, attention 0.37 s (0.50 s before the token groups, 0.83 s before batched attention), SwiGLU 0.07 s and the residual adds with RMSNorm 0.03 s; on 4×A76 0.65, 0.09, 0.02 and 0.01 s of 0.77 s. The matrix passes run at 16.4 multiply-adds per cycle on one A76, 89% of the kernel alone with data in L1. Before the Q/K/V fusion the per-token steps took 0.11 s of 1.07 s on 4×A76 (0.20 s on one thread before that) and 0.38 s of 5.4 s on 4×A55 (0.82 s); on four A76 about as long as on one, which pointed to moving token rows between cores, but 22 ms of it was the wait for the workers. The fusion removes that move for QK-norm, RoPE and the KV copy; fusing gate/up and the residual the same way did not pay off here.

## Decode prefetch

Decode streams every weight once per token, and how far ahead the GEMV kernel should prefetch depends on how many cores stream at once: a lone A76 cannot keep enough reads in flight with the prefetch tuned for four, which saturate the memory anyway. The kernel therefore has copies that differ only in software prefetch (the results are identical), and the A76 threads take the copy for their number: two L2 prefetches per 256 bytes of weights 6 KB ahead for one thread, four 3 KB ahead for two (two 2 KB ahead before [Weights in one stream](#weights-in-one-stream), +2% now), two L1 streaming prefetches 1.5 KB ahead for three, four of them 1 KB ahead for four. A55 threads take one L2 prefetch 8 KB ahead. (A prefetch of the next row group's scales added 3–10% on the A55 for a while, `results/scale-prefetch.txt`; the scales now sit in the weight stream, see [Weights in one stream](#weights-in-one-stream).) Decode of 64 tokens, tokens per second, medians of 3 alternating runs (`results/decode-prefetch.txt`; llama.cpp as in [Results](#results) and [LFM2-700M](#lfm2-700m)):

| Cores | Qwen3-0.6B: before | after | llama.cpp | LFM2-700M: before | after | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| 1×A76 | 19.6 | **25.7** | 23.0 | 16.0 | **21.6** | 19.9 |
| 2×A76 | 27.8 | 28.8 | 31.5 | 24.1 | 26.1 | – |
| 3×A76 | 32.9 | 33.6 | – | 28.1 | 29.1 | – |
| 4×A76 | 34.0 | **34.9** | 30.5 | 28.4 | **29.1** | 26.8 |
| 4×A55 | 12.8 | 14.1 | 16.0 | 11.3 | 11.6 | 15.1 |

The sweeps in that file show the trade-off: on one A76, 8 KB ahead is already too far, and on four A76 every far L2 variant costs 1–3%. On two A76 the work chunks of [Automatic threads](#automatic-threads-and-qwen3-17b) add another 17% for Qwen3 (33.6 tok/s) and 6% for LFM2 (27.5).

Decode slows down with the context: after the 227-token prompt by 9% on four A76 and 13% on one, as the f32 K and V rows (66 MB per token at about 290 positions) come from DRAM next to the weights. The matrix jobs read the weights at 24.5 GB/s on four A76, more than four plain streaming readers manage on the board (21.6 GB/s), so the A76 are at the memory limit. On A55 cores alone, decode attention now runs the paired-head code of [Batched prefill](#batched-prefill) for the one token: it reads every K and V row once for both query heads of a kv head and keeps the sums over V in registers over 128 positions, instead of a dot product and an axpy call per position and head, and the result is bit-identical. Decode of Qwen3-0.6B after the long prompt gained 13%, 19% and 9% on 1, 2 and 4 A55 (5.9 → 6.7, 9.4 → 11.2 and 17.1 → 18.5 tok/s), 1–2% after a short prompt. On the A76 the same code was 1–6% slower there and drew level only with the V rows prefetched whole (`results/decode-attention.txt`); since [Long contexts](#long-contexts) they run it too, with software prefetch.

Before the attention job of a layer, decode ran QK-norm and RoPE of every head and the copy of the new K and V rows into the caches on the main thread. As on x86-64 ([x86 notes](../ivybridge/README.md#per-head-steps-in-the-attention-items)), each item of the paired-head attention job now runs these steps for its own heads first; the first item of a kv head stores the K and V rows and sets a flag with a release store, which the other items of that kv head (Qwen3-4B, 8B) read with acquire loads. Decode of 64 tokens after the 34-token prompt, medians of 7 alternating runs (`results/decode-heads.txt`): Qwen3-0.6B Q8_0 20.9 → 21.2 tok/s on four A55, 29.3 → 29.6 on all eight cores, 36.4 → 36.6 on four A76, 27.2 → 27.3 on one; Q4_K 51.6 → 52.1 on four A76; 1.7B Q8_0 and 4B Q4_K within 0.3%. The logits and tokens are those of the previous build in 24 pairs of runs (one A76 to all eight cores, f32 and f16 caches, Qwen3 0.6B to 4B, LFM2).

## A55 and the address of x

The NFC tables of the tokenizer (20 KB of `.rodata`) moved the `.bss`, and A55 decode became 12–18% slower per core with DDR pinned at 2400 MHz; with the default governor, which picks the DDR frequency from the measured memory load, even more (two A55, LFM2: 7.0 → 3.6 tok/s). The A76 did not notice, and logits and text stayed the same. Moving the start of the `.bss` in 4 KB steps showed the cause: the A55 is slow exactly when the GEMV's x (`q8_xq`) and its block scales (`q8_xs`, 16 KB after it) lie on both sides of a 64 KB boundary of the address space. Both are now 64 KB aligned, and so are the slots of the batched prefill, whose offset in their 64 KB region moved 4×A55 prefill by 1–7% (`results/a55-alignment.txt`).

Decode of 64 tokens, tokens per second, medians of 3 alternating runs; before = the previous commit, after = with the alignment and the equal chunks of [Automatic threads](#automatic-threads-and-qwen3-17b); llama.cpp from [Results](#results) and [LFM2-700M](#lfm2-700m). With DDR pinned the SoC stays at 66–77 °C, so those runs started below 75 °C:

| Cores | Qwen3-0.6B: before | after | llama.cpp | LFM2-700M: before | after | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| 1×A55 | 2.87 | 3.38 | 4.8 | 2.18 | 2.83 | – |
| 2×A55 | 4.53 | 7.84 | 9.7 | 3.58 | 6.97 | – |
| 4×A55 | 12.3 | 14.2 | 16.0 | 9.8 | 12.2 | 15.1 |
| 1×A55, DDR pinned | 4.25 | 4.79 | 5.7 | 3.48 | 3.99 | – |
| 2×A55, DDR pinned | 7.22 | 8.12 | 10.0 | 6.01 | 7.16 | – |
| 4×A55, DDR pinned | 12.2 | 14.1 | 16.1 | 9.9 | 12.3 | – |

Before the NFC commit, decode with DDR pinned was 4.78 / 8.10 / 14.1 tok/s for Qwen3 and 3.99 / 7.11 / 11.7 for LFM2 on 1 / 2 / 4 A55. On the A76 decode stayed within ±1%. With DDR pinned, 4×A55 prefill of the long prompts went from 37 to 43 tok/s for LFM2 and from 56.7 to 58.8 for Qwen3. Later the scale prefetch and then the weights in one stream raised A55 decode further (4×A55 with the default governor: Qwen3 19.1, LFM2 16.9 tok/s).

## Weights in one stream

A repacked 4-row group used to hold all its quants and then all its fp16 scales: two streams per group, the second only 1/17 of the bytes. A decode profile on 4×A55 showed 96% of the time in the matrix kernels, every shape near 10 GB/s, with the DDR at 2400 MHz but only 26% loaded; with the scales taken from a small cached buffer instead (a test with wrong logits) decode was 16–20% faster, of which the scale bytes themselves are 6%. Each block pair now carries its 16 bytes of scales in front of its 256 bytes of quants, so both kernels read the weights in address order as one stream; a group keeps its size and offset. Scales behind the quants were tried first and made 4×A55 prefill 25% slower: that kernel read them ahead of the quants, and the A55 prefetcher only starts on misses at a fixed stride. Logits and text stay bit-identical (`results/inline-scales.txt`).

Decode of 64 tokens, tokens per second, medians of 3 alternating runs against the previous build; llama.cpp from [Results](#results) and [LFM2-700M](#lfm2-700m):

| Cores | Qwen3-0.6B: before | after | llama.cpp | LFM2-700M: before | after | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| 1×A55 | 3.48 | **6.50** | 4.8 | 3.05 | 5.65 | – |
| 2×A55 | 8.32 | **10.40** | 9.7 | 7.62 | 10.11 | – |
| 4×A55 | 14.8 | **19.1** | 16.0 | 13.2 | **16.9** | 15.1 |
| 1×A76 | 26.1 | **26.6** | 23.0 | 21.5 | **23.2** | 19.9 |
| 2×A76 | 33.7 | **34.0** | 31.5 | 27.6 | 28.8 | – |
| 4×A76 | 35.0 | **35.5** | 30.5 | 29.2 | **30.0** | 26.8 |

Prefill gained 3–6% on the A55 and up to 5% on the A76. On one A55 much of the gain is the memory clock: the default governor raises the DDR once its load passes 40%, and one A55 now gets it to 1320–2400 MHz instead of 534.

## A55: 64-bit loads

A micro-benchmark of single instructions (`results/a55-loads.txt`) showed where the A55 cores lose time. They issue one 128-bit SIMD operation per cycle, and a 64-bit load (LDR D, LDR X, LDR S) or an INS from a general register issues in the same cycle, but a 128-bit load (LDR Q, LDP, LD1 of several registers) takes two cycles per 16 bytes of its own; in the batched kernel those loads cost as much as the SDOTs. The A55 copy of the kernel therefore loads the 16 bytes of a weight k-group as LDR D + LDR X and an INS into the upper half, and x as 8-byte pairs of k-groups read through lanes 0 and 1 of the element operand: per block of the 4 × 4 tile, 49 SIMD operations carry 37 loads and 8 INS. Kernel alone with data in L1: 3.6–3.9 cycles per row, token and block instead of 6.0. The same scheme on an A76 needs 2.2 cycles instead of 1.7, so the A76 copies stay as they were.

The A55 GEMV does the same for x, the scales and 5 of the 16 weight registers of a block pair; the other 11 come as LDR Q between the SDOTs, where they cost least (7.9 instead of 10.7 cycles per row and block). With the weights coming from memory, two details mattered more than the cycle count: a first version issued two weight loads per block pair in the same cycle as the SDOT that last read the register, and decoded at half the speed (3.0 instead of 6.3 tok/s on one A55); one prefetch per cache line instead of one per block pair did the same. Logits and text stay bit-identical.

Tokens per second, medians of 3–5 alternating runs against the previous build; llama.cpp from [Results](#results) and [LFM2-700M](#lfm2-700m):

| Cores | Qwen3-0.6B prefill, 227 tokens: before | after | llama.cpp | LFM2-700M prefill, 232 tokens: before | after | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| 1×A55 | 16.2 | **21.7** | – | 11.9 | **16.9** | – |
| 2×A55 | 31.4 | **41.5** | – | 23.1 | **32.4** | – |
| 4×A55 | 61.0 | **80.7** | 52 | 45.0 | **64.1** | 44.5 |

| Cores | Qwen3-0.6B decode: before | after | llama.cpp | LFM2-700M decode: before | after | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| 1×A55 | 6.3 | **7.8** | 4.8 | 5.7 | **6.9** | – |
| 2×A55 | 10.5 | **12.4** | 9.7 | 10.3 | **11.7** | – |
| 4×A55 | 19.1 | **20.2** | 16.0 | 17.0 | **18.0** | 15.1 |

On the shorter prompts four A55 went from 60 to 84 tok/s (Qwen3-0.6B, llama.cpp 53) and from 44 to 63 (LFM2-700M, llama.cpp 43); Qwen3-1.7B from 20.5 to 28.0 on the 227-token prompt and from 7.8 to 8.3 in decode. Decode gains least on four A55, which are closer to the memory limit; the A76 results are unchanged.

## Long prompts

Attention grows with the square of the prompt length. At 1732 tokens it took half of the prefill time, on four A76 and on one (6.0 of 11.9 s and 21 of 42 s in a profile by pool job). A chunk of the attention job was two query heads of a group of 8 tokens (16 on one or two threads), and each chunk read all K and V rows of its kv head: on four A76 about 43 GB from DRAM over the 1732-token prompt. Now a chunk takes all tokens of the pass when the threads run on one kind of core, and 8 tokens when A76 and A55 share the job, as a lone A55 chunk of a whole pass would hold up the A76. Scores of two tokens at a time use a tile of 2 heads × 2 tokens × 4 positions. The single-token dot product keeps four accumulator vectors, one per 16-byte column of each 64-byte step, and adds them as (a0 + a1) + (a2 + a3); the tile computes the four columns one after the other, 16 products at a time, keeps the partial vectors on the stack and adds them in that order. One load of q or K then serves two multiply-adds instead of one, every lane sees the same operations in the same order, and the scores are bit-identical (a micro-benchmark compares them bit for bit): on an A76 49 → 42 cycles per token, position and head pair with K in L1 and 63 → 47 with K in L2, on an A55 229 → 166. In the prefill of 1732 tokens on four A76 the scores went from 64.5 to 51 cycles and the sums over V from 55 to 45. The rest of the way to 32 cycles, the multiply-adds alone, goes to zeroing the accumulators, which takes a SIMD slot (starting with an FMUL would change the sign of an exact zero), and to K and V rows from DRAM. On the A55 the next chunk of K or V rows is also prefetched into L2 while a chunk is worked on; on the A76 the same lost 1–2%. The logits do not change, also against token-by-token prefill at 872 tokens (`results/long-prompts.txt`).

Prefill, Qwen3-0.6B, tokens per second: the 227-token prompt and the same 4 and 8 times over (872 and 1732 tokens), `-c 4096`, before and after in turn; llama.cpp b12810 with its defaults (flash attention on), `llama-bench -p 227,872,1732`:

| Cores | Tokens | Before | After | llama.cpp |
|---|---:|---:|---:|---:|
| 4×A76 | 227 | 296 | **297–300** | 205 |
| 4×A76 | 872 | 228 | **239** | 162 |
| 4×A76 | 1732 | 172 | **185** | 122 |
| 1×A76 | 872 | 55.0 | **57.8** | 46.4 |
| 4×A55 | 872 | 53.7 | **59.6** | 41.3 |

Qwen3-1.7B on four A76 at 872 tokens: 96.4 → 98.4. Short prompts change by 0–3%, decode does not change. With flash attention off, llama.cpp reaches 134 / 74 / 54 tok/s on four A76.

LFM2-700M ran its attention token by token within the pass: the paired-head kernel expects heads of 128 values and an even number of query heads per kv head. On four A76, llama.cpp came within 7% of this port at 1800 tokens. Now LFM2 attention is one pool job per layer as well: a chunk is the three query heads of a kv head for the tokens of a group; the scores of a token are computed in a 3 head × 4 position tile (here columns 0 and 1 of the dot product both fit in registers), and the sums over V keep 3 heads × 16 outputs in registers. The logits do not change. Prefill of LFM2-700M, tokens per second (the 232-token prompt and the same 4 and 8 times over: 904 and 1800 tokens; llama.cpp `-p 232,880,1750`):

| Cores | Tokens | Before | After | llama.cpp |
|---|---:|---:|---:|---:|
| 4×A76 | 232 | 233 | **238** | 173 |
| 4×A76 | 904 | 203 | **229** | 169 |
| 4×A76 | 1800 | 170 | **218** | 159 |
| 1×A76 | 904 | 51.0 | **55.0** | 48.8 |
| 4×A55 | 904 | 54.8 | **62.3** | 43.5 |

## Long contexts

Decode slows down as the context grows. The K and V cache holds f32 rows: at 1732 positions every token of Qwen3-0.6B reads about 400 MB of them next to the 633 MB of weights. On the A76, decode attention ran one query head per pool item, with a dot product call per K row and an axpy call per V row, so the two query heads of a kv head read its rows twice. The attention took as long as reading the rows once at 8 GB/s on one A76 and at 16 GB/s on four, where plain streaming readers reach 19 and 22 GB/s. The paired-head code of the A55 ([Decode prefetch](#decode-prefetch)) reads every row once, but on the A76 that made no difference on four cores and cost 13% on one: it walks a chunk of V rows four times, 32 outputs at a time, and the first walk reads two cache lines of each row, 512 bytes apart. Now the A76 run that code with software prefetch into L2: the two K rows of a step 3 KB ahead, and in each of the four walks over a chunk of 16 V rows the same lines of the row one chunk ahead, so the next chunk arrives while the current one is computed. By the same measure the rows now come at 13.5 GB/s on one A76 and at 19 GB/s on four. The A55 take the prefetch of the V rows too, 16 rows ahead within their chunks of 128; that of the K rows did nothing for them. The logits and the text do not change.

Decode of Qwen3-0.6B, tokens per second: 64 tokens after prompts of 25–34, 227, 872 and 1732 tokens, `-c 4096`, before and after in turn (`results/decode-depth.txt`); llama.cpp b12810 with its defaults (flash attention on, f16 K and V), `llama-bench -n 64 -d 0,250,900,1760`:

| Cores | Context | Before | After | llama.cpp |
|---|---:|---:|---:|---:|
| 4×A76 | 34 | 36.2 | 36.0 | 31.6 |
| 4×A76 | 227 | 33.0 | **33.3** | 22.8 |
| 4×A76 | 872 | 25.6 | **26.2** | 16.3 |
| 4×A76 | 1732 | 18.8 | **20.4** | 7.0 |
| 2×A76 | 872 | 23.3 | **26.0** | – |
| 2×A76 | 1732 | 17.6 | **20.8** | – |
| 1×A76 | 25 | 26.4 | 26.2 | 23.0 |
| 1×A76 | 227 | 23.4 | **24.7** | – |
| 1×A76 | 872 | 16.1 | **19.2** | 6.2 |
| 1×A76 | 1732 | 11.4 | **14.9** | 2.7 |

The 4×A76 rows are from runs started below 65 °C. On a warmer evening the four A76 reached the 85 °C limit about five seconds into such a run, and both builds were slower after 1732 tokens (16.9 → 19.5 tok/s).

With four A76 and two A55 (`-t 6`), decode after the 872-token prompt went from 20.4 to 22.0 tok/s (since then the A55 of a mixed pool sit out generation: with the board's other services on them, their part in it made it slower, [Mixing](#findings)). Four A55 alone already ran the paired code; with the V rows prefetched they went from 13.9 to 14.7 tok/s after 872 tokens and from 10.5 to 11.3 after 1732 (llama.cpp 4.9 and 1.8), one A55 after 227 tokens from 6.6 to 7.0. LFM2-700M has six attention layers with three query heads of 64 values per kv head, so the code that takes one head at a time read every K and V row three times. Its decode now runs the code of its batched attention ([Long prompts](#long-prompts)) for the one token, with the same chunks and prefetch, and reads every row once. After 1800 tokens it decodes at 20.8 instead of 18.9 tok/s on one A76, 27.2 instead of 25.5 on two, 28.3 instead of 27.5 on four (llama.cpp 19.2) and 16.5 instead of 15.2 on four A55; after short prompts nothing changes. Its rows are small (44 MB per token at 1800 positions), so it loses less with the context than Qwen3. With A76 and A55 together (`-t 6`) LFM2 keeps the code that takes one head at a time: its eight chunks of three heads were 1–2% slower there than 24 single heads, as the chunks an A55 takes finish last.

Two things were tried and not taken. With 2 MiB pages for the arena, which holds the cache, decode gained 7% on one A76 and nothing on four, and prefill lost 4–8%: the first touch of a 2 MiB page clears all of it, and the whole cache would be resident from the first token. With L1 prefetches a shorter way ahead, one A76 reached 13.5–14.0 tok/s after 1732 tokens instead of 14.9.

## f16 K and V cache

`--kv f16` works here as on x86-64 ([f16 K and V cache](../ivybridge/README.md#f16-k-and-v-cache)): the K and V rows are kept in f16, rounded to the nearest (`fcvtn`) when written, which halves the cache and the bytes attention reads per token. In prefill the attention items widen each chunk of 32 rows (16 on an A55) into an f32 copy above their stack frame (`fcvtl`, exact; 16 KB), which every token of the group then reads with the unchanged f32 kernels; the copy prefetches the f16 rows 2 KB ahead. Decode, where the one token reads every row once, makes no copy: its kernels load the f16 rows, widen them in registers and prefetch them as the f32 kernels prefetch theirs (`ap_scores_h_pf` and `ap_values_h_pf`; for LFM2 `ap3_scores4_h_pf`, `ap3_values_h_pf` and `dot_f16`). `gqa_attn_head`, which LFM2 decode uses on A76 and A55 together, widens one row at a time. Every path still gives the bits of the others: on 4×A76, one and two A76, 4×A55 and all 8 cores, token by token on 4×A76 and 4×A55 and in passes of 7 tokens, for Qwen3-0.6B Q8_0, Q4_0 and Q4_K, Qwen3-1.7B Q8_0 and LFM2-700M on both prompts, the f16 logits are those of the first version, which copied every chunk, and without the option nothing changes (320 runs, `results/kv-f16.txt`). The divergence from f32 rows is that measured on x86-64: a mean KL divergence of 1.2·10⁻³ for Qwen3-0.6B, as for llama.cpp's own f16 rows, and the same closeness to the FP32 model.

Speed, Qwen3-0.6B Q8_0, prefill / decode of 64 tokens after the 227-token prompt 4 and 8 times over (872 and 1732 tokens), `-c 2048`, the modes and builds in turn, medians of 3 runs started below 74 °C (the idle board stayed at 70–72 °C that evening); the last column is the decode of the first version, which copied every chunk in decode too:

| Cores | Context | f32 | f16 | f16, first version |
|---|---:|---:|---:|---:|
| 4×A76 | 872 | 231 / 23.8 | 236 / **27.5** | 27.4 |
| 4×A76 | 1732 | 169 / 18.0 | 175 / **22.7** | 22.6 |
| 1×A76 | 872 | 57.6 / **19.2** | 59.7 / 18.2 | 17.6 |
| 1×A76 | 1732 | 44.7 / **14.7** | 46.9 / 14.1 | 12.8 |
| 4×A55 | 872 | 58.7 / 14.7 | 60.0 / **16.7** | 14.3 |
| 4×A55 | 1732 | 42.2 / 11.1 | 43.8 / **13.9** | 10.9 |

Prefill gains 1–5%; it keeps the copies. Decode with f16 rows is 16–26% faster than with f32 rows on four A76, which are at the memory limit, and now 13–25% faster on four A55 too; one A76 stays 4–5% behind. Widening in registers made decode 3–10% faster than the copies on one A76 and 17–27% on four A55, where one core does all the arithmetic of attention and the copy was written and read back on top of the widening; four A76 wait for memory either way and did not change. What one A76 still pays is the widening itself: in a micro-benchmark it issues one `fcvtl` every two cycles and two `fmla` per cycle, so a step of the score kernel takes 20 cycles instead of the 8 of its multiply-adds, and timing-only builds without the conversions of K, or without those of V, decoded about 11% faster there. Neither the prefetch distance (1.5–6 KB for K, 16 or 32 rows for V) nor chunks of 32 positions made a difference on one or four A76. LFM2-700M, with six attention layers and small rows, decodes after 1800 tokens at 24.9 tok/s with f16 rows on four A76 (f32 rows 23.5, the copies 24.1), at 16.1 on four A55 (15.2, 15.5) and at 20.3 on one A76 (21.0, 20.2). So f16 rows save memory everywhere and decode faster on the A76 together and on the A55; on a single A76 they cost a few percent.

## A76 and A55 together

With `-t 6` or `-t 8` on the whole board, A76 and A55 threads share every job. In a profile by pool job all 8 cores were at best 7% faster in prefill than the four A76 alone, and on the 227-token prompt slower: in passes of 16 tokens with 16-row items the A76 computed gate/up 25% slower per row and token than alone, and an A55 took 3.2 times as long as an A76 for a matrix item and 4.9 times for an attention item, so the chunks an A55 took last held up the job. Now a mixed set runs passes of 24 tokens and matrix items of 8 rows, of which an A55 claims one and an A76 four at once (`tp_for_steps`): the last item of an A55 takes about as long as one claim of an A76. The attention keeps groups of 8 tokens there. Prefill in tokens per second, before → after, 3 runs in turn (`results/mixed-cores.txt`): with `-t 6` (four A76, two A55) Qwen3-0.6B 292 → 310 on the 34-token prompt and 286 → 327 on the 227-token one, LFM2-700M 235 → 252 on the 232-token one, against 286 / 297 / 233 on the four A76 alone; with `-t 8` 285 → 293 (best run 322) and 247 → 258 on the long prompts. With all 8 cores busy, the board's own services (a monitoring agent alone takes about 40% of a core) preempt one of the threads now and then, the others wait for its chunk, and single runs drop to 150–220 tok/s; with two A55 left free the runs were steady. Decode stays faster on the four A76 alone, which a plain run uses.

## Two programs on the same cores

The pool ended a job when every worker had reported back, and a waiting thread stayed in its `wfe` loop, so as far as the scheduler could tell its CPU was busy. With another program on the same cores, a worker of this one that got no CPU held up every job: two copies of the port started at once on the board, both on the four A76 by default, each prefilled the 34-token prompt at 9–42 tok/s and decoded at 1.6–2.2 tok/s, against 286 and 36 for one copy.

Now a job ends when its chunks are done, as in the x86-64 build ([More threads than free cores](../ivybridge/README.md#more-threads-than-free-cores)). A claim reads the next chunk, the chunk count and the number of chunks an A76 takes at once from one 64-bit word and takes them with `casal`; each thread adds the chunks it ran to its own total with a store-release, and the main thread waits until the totals add up. A thread waits in `wfe` for at most 1 ms (a worker) or 2 ms (the main thread) of the time it runs, or 100 and 300 µs of wall-clock time when there are as many threads as CPUs in the mask, and then sleeps on a futex. Two copies at once now prefill at 134–157 tok/s and decode at 17.8–18.1 tok/s each, half of what one copy gets; shorter bounds gave the same. Sixteen threads on the eight cores, two per core, now decode at 22–23 tok/s instead of 0.26–0.28. One copy runs as fast as before, and logits and text are bit-identical on all 54 configurations of the earlier checks (Qwen3-0.6B, 1.7B and LFM2-700M; 1–8 threads; A76, A55 and both; passes of 1–24 tokens; prompts of 32–1800 tokens).

Qwen3-0.6B on the 34-token prompt unless noted, tokens per second, prefill / decode, medians of 3 runs in turn (1×A76 and 4×A55: 5 runs; `results/thread-pool.txt`):

| Cores | Before | After |
|---|---:|---:|
| 4×A76 | 286 / 36.1 | 285 / 36.4 |
| 4×A76, 227-token prompt | 298 / 33.4 | 298 / 33.5 |
| 1×A76 | 77.6 / 27.0 | 78.7 / 27.1 |
| 4×A55 | 89.0 / 21.4 | 88.2 / 21.9 |
| all 8, `-t 8` | 311 / 30.3 | 307 / 30.3 |
| 4×A76, LFM2-700M, 32 tokens | 231 / 30.2 | 230 / 30.1 |
| two copies at once on 4×A76, each | 13–42 / 1.6–2.2 | **134–157 / 17.8–18.1** |
| all 8, `-t 16` (two threads per core) | 3.1 / 0.28 | **197–212 / 22.5–23.2** |

## Q4_0 and Q4_K weights

The port also runs the 4-bit `.asmbin` v4 files, Q4_0 and Q4_K, with the export, the formats and the checks of the x86-64 build ([Q4_0 and Q4_K weights](../ivybridge/README.md#q4_0-and-q4_k-weights)); on the board the exporter wrote the same bytes with its own NumPy. At load time the Q4 matrices are repacked like the Q8_0 ones, four rows interleaved per 4-byte group, and each 4-row group keeps its size and offset (`aarch64/matmulq4.s`):

- Q4_0: per pair of blocks the 16 bytes of fp16 scales, then 8 vectors of 16 bytes, each a 4-byte group of 4 rows for both blocks of the pair (block A in the low nibbles, B in the high ones). The repack XORs the bytes with 0x88, which turns each code c into the 4-bit two's complement of c − 8. Then `shl #4` gives 16·(c − 8) of block A and `and #0xf0` (GEMV) or `sshr #4` (prefill) that of block B as signed bytes, one operation per 16 bytes; llama.cpp's `q4_0_4x4` kernels use the same trick. `scvtf #4` converts the 16-fold `sdot` sums exactly, so a Q4_0 file gives the bits of its Q8_0 copy here too. The A55 copy of the prefill kernel loads in 64-bit halves like the Q8_0 one: 4.0 cycles per row, token and block instead of 7.7 with 128-bit loads (Q8_0: 3.8; `aarch64/kbench_q4.s`).
- Q4_0 prefill on the A76 (`matmul_q4_0_4x4b_u`): a pass of more than 8 tokens unpacks each 4-row group once into the Q8_0 repack of a Q8_0 copy on the stack (block A as 16·(c − 8) by `shl #4`, block B by `sshr #4`, the scales as they are) and runs the Q8_0 prefill kernel on that copy for all tokens of the pass, with `scvtf #4` for block A. The bits stay those of the Q8_0 copy, and the unpacking is paid once per pass instead of once per four tokens: 1.85–1.87 cycles per row, token and block on one A76 against 2.1–2.2 in place, with 24 tokens and K from 1024 to 12288 (`aarch64/kbench_q4.s`, pf = 2). The Q8_0 kernel does not prefetch along the copy: with that prefetch it took up to 2.5 times as long there depending on where the copy ended in its page, as its prefetches past the end walked the page tables of stack pages nothing had touched yet. Instead, while it computes a group, it prefetches the next group of the matrix into L2, one line per block pair, so that group's unpacking reads L2 rather than waiting for DRAM. With Q4_0 weights the A76 alone run passes of 32 tokens. Passes of up to 8 tokens and the A55 keep the in-place kernels.
- Q4_K: per super-block 64 bytes of headers for the 4 rows, then the codes as for Q4_0 but unsigned (`and #15` / `ushr #4`). The file stores per row and super-block the fp16 d and dmin and the 6-bit scales and minima of the 8 sub-blocks, packed as upstream packs them; the repack rearranges these headers once, in the same 64 bytes: byte 4j + r of the first vector holds sc | (m >> 4) << 6 of sub-block j < 4 and row r, the second the same for j ≥ 4, the third the low four bits of m for j and j + 4, the fourth the fp16 d and dmin of the four rows. The kernels get the bytes of sc and m with six operations per super-block (`and #0x3F`, `ushr #2`, `bit`, `sri #4`) instead of seven `tbl` over four registers and `ushl` with per-byte shifts ([Q4_K decode](#q4_k-decode)). The prefill kernel does this once per 4-row group for all its passes of four tokens (prefill +12% on four A76). On the A76, passes of more than 4 tokens now go to a kernel that unpacks each group once per pass ([Q4_K prefill on the A76](#q4_k-prefill-on-the-a76)).
- Checks: on 4×A76, 1×A76, 2×A76, 4×A55 and all 8 cores with 6 or 8 threads, in passes of 16 or 24 tokens and token by token, on a 20-token and a 227-token prompt, Q8_0 is unchanged, Q4_0 gives the bits of its Q8_0 copy, and Q4_K gives the same bits on every core set and pass size. Against PyTorch in fp32 on the same dequantized weights, the cosine similarity of the prefill logits is 0.99938 for Q4_0 and 0.99946 for Q4_K (0.99939 for Q8_0); against the x86-64 build 0.9992 and 0.9996 (Q8_0: 0.9996).

Qwen3-0.6B on the CM3588, tokens per second, prefill of the 227-token prompt / decode of 64 tokens, default DDR governor, each run started below 65 °C, medians of 3 runs with the models in turn; llama.cpp b12810, `llama-bench -r 3`. Its Q4 files have the same tensor types as the `.asmbin` ones: every projection Q4, a Q8_0 embedding (`llama-quantize --pure --token-embedding-type q8_0 --output-tensor-type q8_0` from the BF16 GGUF; `results/q4-arm.txt`):

| Cores | This port Q8_0 | Q4_0 | Q4_K | llama.cpp Q8_0 | Q4_0 | Q4_K |
|---|---:|---:|---:|---:|---:|---:|
| 4×A76 | 298 / 35.9 | 243 / **51.8** | 208 / 47.6 | 205 / 32.2 | 236 / 46.4 | 139 / 44.8 |
| 1×A76 | 73.8 / 25.8 | 64.6 / **29.9** | 52.8 / 21.5 | 58.6 / 23.0 | 68.3 / 27.2 | 37.2 / 22.2 |
| 4×A55 | 84.4 / 21.2 | 83.7 / **25.0** | 40.7 / 18.9 | 52.4 / 15.8 | 63.8 / 18.8 | 35.9 / 17.2 |

Decode with Q4_0 is 44% faster than with Q8_0 on four A76, where memory is the limit, 16% on one A76 and 18% on four A55, and 12%, 10% and 33% faster than llama.cpp's Q4_0. Prefill with Q4_0 loses 19% against Q8_0 on four A76 and 12% on one (the unpacking), and is level on four A55; against llama.cpp it is 3% faster, 5% slower and 31% faster. Q4_K decodes 6% faster than llama.cpp's Q4_K on four A76 and 10% on four A55, 3% slower on one A76, and prefills 13–50% faster; with one core arithmetic is the limit, and there Q4_K decoded slower than Q8_0 (no longer: [Q4_K decode](#q4_k-decode)). llama.cpp's default mixes, whose tied embedding and output take Q4_0 or Q6_K, decode as fast as these on four A76 and 20–26% slower on one A76 and on the A55 (Q4_0 21.7 and 14.9 tok/s, Q4_K_M 16.8 and 12.8).

Qwen3-1.7B, the same measurement (llama.cpp: its default Q4_0 and Q4_K_M, requantized from the official Q8_0 GGUF, for speed only):

| Cores | This port Q8_0 | Q4_0 | Q4_K | llama.cpp Q8_0 | Q4_0 | Q4_K_M |
|---|---:|---:|---:|---:|---:|---:|
| 4×A76 | 106 / 13.0 | 84.8 / **20.8** | 69.2 / 20.3 | 73.8 / 11.6 | 92.1 / 19.0 | 49.1 / 17.1 |
| 1×A76 | 25.4 / 9.8 | 22.1 / **11.1** | 18.0 / 7.5 | 21.5 / 8.5 | 24.7 / 8.7 | 10.5 / 6.4 |
| 4×A55 | 27.9 / 8.5 | 28.5 / **9.9** | 13.1 / 6.7 | 18.9 / 6.4 | 24.0 / 6.3 | 12.4 / 5.2 |

On four A76 Q4_0 decodes Qwen3-1.7B 61% faster than Q8_0.

Prefill with Q4_0 before and after the unpacking once per pass, tokens per second, 227-token prompt, 3 runs in turn, every run started below 70 °C (`results/q4-arm.txt`, section 5; the tables above are from before):

| Cores | Qwen3-0.6B | Qwen3-1.7B | Qwen3-8B |
|---|---:|---:|---:|
| 4×A76 | 242 → **271** | 84.9 → **93.8** | 17.7 → **20.1** |
| 1×A76 | 64.4 → **70.7** | 22.0 → **24.2** | 4.64 → **5.15** |
| 2×A76 | 121 → **129** | 42.5 → 43.2 | 9.01 → 8.98 |
| 8 cores, `-t 8` | 291 → **317** | 103 → **113** | 20.7 → **22.1** |

Two A76 ran passes of 16 tokens, which share the unpacking among fewer tokens, and Qwen3-8B gained nothing there: two A76 take equal chunks of up to 256 rows, 64 groups per call, and each unpacking waited for its group from DRAM while the core computed nothing. Now the kernel prefetches the next group into L2 while it computes one, block A stays 16·(c − 8) after `shl #4` as in the in-place kernel (`scvtf #4` in the Q8_0 kernel, 16 shifts per block pair instead of 24), and with Q4_0 gate/up weights the A76 alone take passes of 32 tokens: 1–8% faster than 24 or 16 for Qwen3 0.6B–8B on one to four A76 (0.6B on four: level), while A76 with A55 keep 24, which was 3–4% faster there. Prefill with Q4_0, the build above and this one in turn, same method (`results/q4-arm.txt`, section 6):

| Cores | Qwen3-0.6B | Qwen3-1.7B | Qwen3-8B |
|---|---:|---:|---:|
| 4×A76 | 269 → **283** | 94.6 → **100.5** | 20.1 → **21.1** |
| 1×A76 | 70.6 → **73.7** | 24.3 → **25.7** | 5.16 → **5.46** |
| 2×A76 | 128 → **140** | 43.2 → **49.7** | 8.98 → **10.7** |
| 3×A76 | 194 → **203** | 67.7 → **73.2** | 14.3 → **15.9** |
| 8 cores, `-t 8` | 306 → 324 | 113 → 118 | 22.8 → 22.9 |

The prefetch alone gave Qwen3-8B 2.3% on one and four A76, 9% on two and 4% on three; block A at 16·(c − 8) another 1–3%; the passes of 32 tokens the rest. The kernel alone (`kbench_q4.s`) now takes 1.82 cycles per row, token and block against 1.87 with K = 1024 and 1.83 against 1.88 over 256 rows of K = 12288, whose next groups come from L3 or DRAM as in a model; over 16 rows of K = 4096 or 12288 it is slower, 1.92–1.96 against 1.85, as the next groups are in L2 already and their prefetches only add L2 requests. Logits and tokens are those of the previous build in 50 runs (Qwen3-0.6B Q4_0 and its Q4_0-embedding copy, Qwen3-1.7B Q4_0, Q8_0 and Q4_K as controls on every core set and in passes of 8, 9 and the default; Qwen3-8B Q4_0 on 4×A76, all 8 cores, one A76 and 4×A55).

The Q8_0 kernel that computes the copy converted the fp16 scales of each block pair with `fcvtl` in every pass of four tokens, although they are the same for all passes over a group. It now converts them once per call into an fp32 table on the stack: on one A76 it takes 1.75–1.93 cycles per row, token and block instead of 1.80–1.96 (`kbench_q4.s`), and Q4_0 prefill is 2–4% faster on one to four A76 (Qwen3-0.6B on three: 7%), with the same bits in 74 runs (`results/q8-scale-table.txt`). The same table on the Q8_0 weights in place made Qwen3-1.7B and LFM2-700M prefill 2% slower on four A76, probably because building it walks a group that still comes from DRAM, so Q8_0 keeps the conversion per pass.

### Q4_K decode

On one A76 and on the A55, Q4_K decoded slower than Q8_0 (tables above): with few cores arithmetic is the limit, not memory, and much of it went into the headers. On an A76 the GEMV took 178 cycles per super-block and 4-row group, about 60 of them in the seven 4-register `tbl` (two cycles each) and the widening of the scales. With the headers rearranged at load time (above), the scales of a pair of sub-blocks widened with one shared first step, and one SDOT chain per sub-block instead of two, it takes 137 cycles: 59 ns instead of 77.5 with the matrix in L2, 65 instead of 77 from memory.

The A55 copy is now generated: `scripts/gen_a55_kernels.py` writes `aarch64/kernels_a55.s`, whose loop takes one super-block of a 4-row group per iteration, loads everything 64 bits at a time (LDR D, LDR X, INS) and is list-scheduled for the in-order core with the issue rules and latencies measured in [A55: 64-bit loads](#a55-64-bit-loads); each register is reloaded for the next pair right after its last reader. With the matrix in L2 it takes 155 ns per super-block and group instead of 251 for the rearranged macro and 296 before. One A55 streaming from memory runs at the low DDR clock that A55 load alone keeps, and there the schedule was at first slower than the macro (314–345 ns against 283), until it also prefetched every line of the super-block two ahead with PLDL1KEEP: 192–195 ns, next to one PLDL2KEEP 8 KB ahead per pair, without which it took 288–313 ns (`results/q4-arm.txt`, section 7).

The operations and the order of the float steps are those of before, so the logits are those of the previous build, bit for bit: Qwen3-0.6B and 1.7B with Q4_K on 1, 2, 3 and 4 A76, 1, 2 and 4 A55 and all 8 cores, token by token and in passes of 5 and 7 tokens, on the 20- and the 227-token prompt, and Qwen3-0.6B with Q8_0, Q4_0 and the Q4_0 embedding as controls (67 runs per build).

Decode of 64 tokens, tokens per second, medians of 3 runs of both builds in turn (12 on all 8 cores, in two series), each run started below 65 °C, default DDR governor:

| Cores | Qwen3-0.6B Q4_K: before | after | Qwen3-1.7B Q4_K: before | after |
|---|---:|---:|---:|---:|
| 1×A76 | 21.6 | **25.1** | 7.58 | **9.01** |
| 2×A76 | 36.6 | **40.6** | 13.8 | **15.9** |
| 4×A76 | 48.0 | **49.8** | 20.2 | 20.5 |
| 1×A55 | 4.98 | **7.72** | 1.77 | **3.13** |
| 2×A55 | 10.2 | **15.0** | 3.72 | **5.96** |
| 4×A55 | 19.2 | **27.7** | 6.86 | **11.1** |
| 8 cores, `-t 8` | 43.4 | 44.2 | 16.8 | 16.4 |

Q4_K now decodes faster than llama.cpp's Q4_K on the three core sets of the comparison tables above: 25.1 against 22.2 tok/s on one A76, 49.8 against 44.8 on four and 27.7 against 17.2 on four A55 (Qwen3-0.6B, pure Q4_K with a Q8_0 embedding), and Qwen3-1.7B at 9.0 and 11.1 against 6.4 and 5.2 for its Q4_K_M. On four A55 that is also faster than Q8_0 of this port (21.2), and on one A76 level with it (25.8). Prefill gains 1–5%. All 8 cores are bound by memory in decode, and there the medians moved by +2% and −3%, inside the spread of single runs (38.6–45.1 and 15.7–17.2 tok/s).

The same script writes the A55 copy of the Q4_0 GEMV, with one block pair (144 bytes) per iteration, since K is only a multiple of 64 there, and two PLDL1KEEP and one PLDL2KEEP per pair; the 144-byte step lets two prefetches per pair reach every line. With the matrix in L2 it takes 128 ns per 256 weights of a 4-row group instead of 182 for the macro with 128-bit loads, from memory on one A55 180 instead of 208. The logits are those of the previous build (48 runs: Qwen3-0.6B, its copy with a Q4_0 embedding and Qwen3-1.7B on 1, 2 and 4 A55, all 8 cores, one and four A76, token by token and in passes, both prompts). Decode, tokens per second, medians of 3 runs in turn:

| Cores | Qwen3-0.6B Q4_0: before | after | Qwen3-1.7B Q4_0: before | after |
|---|---:|---:|---:|---:|
| 1×A55 | 7.12 | **8.15** | 2.66 | **3.61** |
| 2×A55 | 13.8 | **15.2** | 5.43 | **6.23** |
| 4×A55 | 24.8 | **27.1** | 9.88 | **11.2** |
| 8 cores, `-t 8` | 43.2 | 42.0 | 16.5 | 17.0 |

On all 8 cores both builds stay within the noise, as with Q4_K. The L1 prefetch does not help the Q8_0 GEMV of the A55 (MM4X4D in `matmul.s`): with four PLDL1KEEP per block pair, 1088 or 544 bytes ahead, decode fell from 20 to 15 tok/s on four A55 and from 8.0 to 3.0–3.9 on one. It moves three to four times as many bytes per SIMD operation as the Q4 kernels (10.5 against 3.4 and 2.5); why it lost that much was not pinned down.

### Q4_K prefill on the A55

On four A55, Q4_K prefilled at half the speed of Q4_0 and Q8_0: 40.7 against 83.7 and 84.4 tok/s in the first table of [Q4_0 and Q4_K weights](#q4_0-and-q4_k-weights). Its A55 batch kernel was the A76 macro, and each of the macro's 128-bit loads takes two cycles of its own on the A55. The script that writes the A55 GEMVs, now `scripts/gen_a55_kernels.py` with the output `aarch64/kernels_a55.s`, also writes this kernel, `matmul_q4k_4x4b_a55`. An iteration takes one super-block of a 4-row group for four tokens, loads everything 64 bits at a time and is list-scheduled under the model of the GEMVs. Each pair of sub-blocks runs in four quarters: the low codes of k-groups 0–3, the high codes of 0–3, the low codes of 4–7, then the high codes of 4–7. Four registers then hold the codes and eight hold the x of a quarter, and the sums of one sub-block are converted and scaled while those of the other are summed. The x of the four tokens is prefetched one super-block ahead. The table of S_j and M_j is built as in the macro, once per group for all passes. The model gives 485 cycles per super-block, group and four tokens, for 480 SIMD operations.

Alone, with 16 tokens on one A55, the kernel takes 1344 ns per super-block and 4-row group instead of 2900 at K = 1024 with the matrix in L2. It takes 1385 instead of 2966 over 3072 rows, 1428 instead of 3078 at K = 2048, 1522 instead of 3204 at K = 3072 and 1539 instead of 3485 at K = 6144. That is 605–690 cycles per super-block, group and four tokens rather than the model's 485. By the PMU, 40–110 of them are load stalls: from K = 2048 the x of 16 tokens no longer fits the 32 KB L1, and without the prefetch these stalls reached 140–235 cycles at K ≥ 3072. The table costs about 70 cycles per super-block and group, shared by the four passes. In the remaining lost cycles, two instructions that could have issued together did not. Pairing is not the cause: every SIMD operation pairs with LDR D, LDR X, LDR S, INS or ADD in either order (1.015 cycles per pair, measured separately). Scheduled for load latencies of 12 cycles instead of 4, the kernel was 5% slower (`results/q4-arm.txt`, section 8).

The operations and the order of the float steps are those of the macro, so the logits are those of the previous build, bit for bit. The kernel alone was compared 1512 times: 7 shapes, passes of 1 to 32 tokens. The engine was compared in 48 runs per build: Qwen3-0.6B and 1.7B with Q4_K on 1, 2, 3 and 4 A55 and all 8 cores, in passes of 5, 7, 13, 16 and 32 tokens and token by token, on both prompts, with one and four A76 as controls. Another 30 runs covered Q8_0, Q4_0 and the Q4_0 embedding.

Prefill of the 227-token prompt, tokens per second, medians of 3 runs of both builds in turn (5 on all 8 cores, 6 on the A76), each run started below 65 °C, default DDR governor:

| Cores | Qwen3-0.6B Q4_K: before | after | Qwen3-1.7B Q4_K: before | after |
|---|---:|---:|---:|---:|
| 1×A55 | 10.7 | **19.9** | 3.35 | **6.76** |
| 2×A55 | 21.1 | **38.9** | 6.67 | **13.2** |
| 4×A55 | 41.4 | **73.6** | 13.2 | **26.1** |
| 8 cores, `-t 8` | 200 | **246** | 66.7 | **86.0** |
| 4×A76 | 204 | 202 | 68.1 | 68.3 |
| 1×A76 | 53.8 | 52.9 | 18.4 | 18.1 |

On four A55, Q4_K now prefills 2.1 times as fast as llama.cpp's Q4_K: 73.6 against 35.9 tok/s for Qwen3-0.6B, and 26.1 against 12.4 for Qwen3-1.7B with its Q4_K_M. It is now 12% slower than Q4_0 there (83.7) rather than half as fast. On all 8 cores, where the A55 take part of every matrix, prefill gains 23% and 29%. Decode does not change.

The A76 kernels are the same instructions as before, yet on one A76 the new build prefills Qwen3-0.6B 1.7% slower, in each of 22 runs per build (Qwen3-1.7B: 1.8%). This comes from where they now sit: removing the A55 copy of the macro moved them 3316 bytes down. A build padded by those 3316 bytes, so that they sit at their old addresses, prefilled at 53.8 again (6 runs). Restoring only their position modulo 64 bytes made two of four runs fast, and the length of the binary's path, which moves the stack, changed nothing. The PMU puts the difference in the A76's backend stall cycles: 4.30–4.32 billion against 4.09–4.21 for the same 18.7 billion instructions. Branch mispredictions do not rise, and instruction-cache refills are as many as in the padded build. The padding is not kept, as nothing explains why the old addresses are better.

### Q4_K prefill on the A76

On the A76, Q4_K prefilled 29% slower than Q4_0: 202 against 283 tok/s for Qwen3-0.6B on four A76 (`results/q4-arm.txt`, section 9). The Q4_0 kernel unpacks each 4-row group once per pass ([Q4_0 and Q4_K weights](#q4_0-and-q4_k-weights)), while the Q4_K kernel unpacked the codes again for every four tokens: an `and #15` or `ushr #4` per 16 bytes, 8 of its 60 SIMD operations per sub-block and four tokens. Now a pass of more than 4 tokens on the A76 (`matmul_q4k_4x4b_u`) unpacks each group once into a copy on the stack, 160 bytes per sub-block: the 8 k-group vectors of its codes as bytes 0–15, then S_j and M_j of the four rows, the values the in-place kernel keeps in its table. From the copy the kernel computes four tokens at a time with 52 SIMD operations per sub-block: 4 `movi` that clear the sums, 32 `sdot` on the codes as they are, 4 `scvtf`, and per token S_j × the x scale, `fmla`, and `fmls` of M_j × the x sum, in the order of the in-place kernel. While it computes a group it prefetches the next one into L2, one line per sub-block, as the Q4_0 kernel does. The copy takes up to 80 KiB of the 256 KiB worker stack. Passes of up to 4 tokens and the A55 keep their kernels. With Q4_K weights the A76 alone now run passes of 32 tokens, as with Q4_0. Against 24 or 16 tokens, that gained 6–7% on two A76 and up to 1.5% on one, three and four.

Alone, on one A76 with 24 tokens, the kernel takes 1.92–1.98 cycles per row, token and block instead of 2.37–2.57 in place, for K from 1024 to 12288 and 16 to 256 rows. With 32 tokens it takes 1.90 instead of 2.45, with 16 tokens 2.03 instead of 2.48, with 9 tokens 2.06 instead of 2.46, and with 5–8 tokens 2.21–2.23 instead of 2.47–2.54. With 1–4 tokens both kernels are level (2.69–2.73 against 2.68–2.80), so the threshold is 4 tokens here, while the Q4_0 copy pays only from 9. Over 16 rows of K = 12288 it first took 2.39. The harness had left that matrix in heap pages with nothing written past it. The last group's prefetches of its "next group" then went to pages without page-table entries, and every one of them walked the page tables again. With 64 KiB written after the matrix it took 1.96. In the engine the next tensor lies there, written by the repack.

The outputs equal those of the in-place kernel byte for byte in 1296 comparisons: K from 256 to 16384, 4 to 128 rows, passes of 1 to 32 tokens, all four prefetch variants. The logits equal those of the previous build in 48 runs per build: Qwen3-0.6B and 1.7B with Q4_K on 1, 2, 3 and 4 A76, four A55 and all 8 cores, in passes of 8, 9, 12, 13 and 32 tokens and of the default size, on both prompts, with Q8_0 and Q4_0 as controls. Another 38 runs covered passes of 4 to 8 tokens; those of 5 or more now unpack too.

Prefill of the 227-token prompt, tokens per second, medians of 3 runs of both builds in turn (5 on all 8 cores), each run started below 65 °C, default DDR governor:

| Cores | Qwen3-0.6B Q4_K: before | after | Qwen3-1.7B Q4_K: before | after |
|---|---:|---:|---:|---:|
| 1×A76 | 52.8 | **69.4** | 18.1 | **23.9** |
| 2×A76 | 98.9 | **133.9** | 34.6 | **46.6** |
| 3×A76 | 151 | **192** | 50.5 | **68.1** |
| 4×A76 | 202 | **266** | 68.0 | **91.4** |
| 8 cores, `-t 8` | 244 | **296** | 87.7 | **108.8** |
| 4×A55 | 74.8 | 74.4 | 26.0 | 26.1 |

Q4_K now prefills Qwen3-0.6B 1.9 times as fast as llama.cpp's Q4_K: 266 against 139 tok/s on four A76 and 69.4 against 37.2 on one (first table of [Q4_0 and Q4_K weights](#q4_0-and-q4_k-weights)). Qwen3-1.7B runs 1.9 and 2.3 times as fast as llama.cpp with its Q4_K_M: 91.4 against 49.1 and 23.9 against 10.5. On one and four A76, Q4_K is now 6% behind this port's Q4_0 (73.9 and 283 tok/s in the same session), not 29%. In passes of 5 or 8 tokens (`--batch`), prefill gains 18–24% on four A76 and 27–30% on one. Q4_0 and Q8_0 prefill and Q4_K decode, measured as controls, did not move: Q4_K decode on one A76 ran at 24.8 tok/s with both builds, medians of 8 runs each.

## Qwen3-8B

The board reads the same files with a separate Q8_0 LM head as the x86-64 build ([Qwen3-8B](../ivybridge/README.md#qwen3-8b)). At load time this matrix is repacked in place of the embedding, which such a model only reads by rows (`repack_model`, `g_lmh_ptr`). With the copy of Qwen3-0.6B whose LM head is the embedding shifted by a row (`tests/untied_head.py`; the exporter wrote the same bytes on the board as on x86-64), the logits are those of the tied model shifted by one, bit for bit: for Q8_0, Q4_0 and Q4_K, on 4×A76, 4×A55, one A76 token by token, 4×A76 in passes of 7 tokens and all 8 cores, and with `--norepack` (Q8_0), on the 20- and the 227-token prompt. The tied files, Qwen3-1.7B, the Q4_0 embedding and LFM2-700M give the bits of the previous build, and faulty headers are refused as on x86-64.

Qwen3-8B itself runs on the board from the Q4_0 and Q4_K files of the x86-64 series (5.2 GB each, copied, the same md5) while the board's other services keep running. With either type the 16 tokens generated on 4×A76 after the 20- and the 227-token prompt are those of the x86-64 build. Against PyTorch in fp32 on the same dequantized weights, the cosine similarity of the logits after these prompts is 0.99968 and 0.99971 for Q4_0 and 0.99968 and 0.99965 for Q4_K (x86-64: 0.99971 / 0.99975 and 0.99971 / 0.99961), with the same top token. 4×A55, one A76 token by token and all 8 cores give the bits of 4×A76.

Speed, tokens per second, prefill of the 227-token prompt / decode of 64 tokens, medians of 3 runs; llama.cpp b12810 with its default Q4_0 and Q4_K_M mixes of the x86-64 series, `llama-bench -r 3`. That evening the idle board stayed at about 66 °C, so every run started below 70 °C instead of 65 °C, and the A76 reached 80–82 °C (`results/qwen3-8b.txt`):

| Cores | This port Q4_0 | Q4_K | llama.cpp Q4_0 | Q4_K_M |
|---|---:|---:|---:|---:|
| 4×A76 | 17.7 / **5.15** | 14.5 / 4.97 | **20.7** / 4.06 | 9.08 / 3.35 |
| 8 cores, `-t 8` | 21.0 / 3.86 | 15.6 / 3.69 | **21.7** / 2.72 | 10.1 / 2.33 |
| 4×A55 | **5.73** / **2.38** | 2.55 / 1.55 | 5.18 / 1.72 | 2.44 / 1.32 |
| 1×A76 | 4.64 / **2.64** | 3.77 / 1.76 | **5.33** / 2.18 | 2.06 / 1.56 |

Decode reads 4.6 GB per token: with Q4_0 at 5.15 tok/s on four A76 that is about 24 GB/s, 27% faster than llama.cpp's Q4_0; on four A55 it is 38% faster and on one A76 21%. Q4_K decodes 13–58% faster than llama.cpp's Q4_K_M and prefills 5–83% faster. llama.cpp's Q4_0 prefills this model faster on the A76: by 17% on four of them and 15% on one, by about 4% on all 8 cores; on four A55 this port is 11% faster. On all 8 cores both programs decode slower than on the four A76 alone. With the Q4_0 prefill that unpacks each group once per pass and prefetches the next one ([Q4_0 and Q4_K weights](#q4_0-and-q4_k-weights)) this port prefills faster than llama.cpp's Q4_0 on every core set. Both programs again in one session on 5 December, Q4_0, prefill / decode, medians of 3 runs, every run started below 70 °C (4×A55 below 74 °C; `results/qwen3-8b.txt`):

| Cores | This port | llama.cpp |
|---|---:|---:|
| 4×A76 | **21.0** / **5.14** | 20.4 / 3.97 |
| 3×A76 | **15.9** / **5.25** | 15.6 / 3.73 |
| 2×A76 | **10.7** / **4.85** | 10.4 / 3.88 |
| 1×A76 | **5.44** / **2.62** | 5.33 / 2.19 |
| 8 cores, `-t 8` | **22.9** / **3.83** | 21.0 / 2.48 |
| 4×A55 | **5.72** / **2.34** | 5.14 / 1.54 |

Prefill is 2–11% faster than llama.cpp's, decode 20–54%.

Q4_K again in one session on 7 December, after [Q4_K decode](#q4_k-decode), [Q4_K prefill on the A55](#q4_k-prefill-on-the-a55) and [Q4_K prefill on the A76](#q4_k-prefill-on-the-a76), and on three core sets the build of the first table in turn with this one. Prefill / decode, medians of 3 runs, every run started below 65 °C (`results/qwen3-8b.txt`, section 3):

| Cores | This port | Build of the first table | llama.cpp Q4_K_M |
|---|---:|---:|---:|
| 4×A76 | **19.1** / **5.31** | 14.5 / 5.23 | 9.36 / 3.52 |
| 3×A76 | **14.5** / **5.07** | — | 7.17 / 3.49 |
| 2×A76 | **9.88** / **3.89** | — | 4.83 / 2.96 |
| 1×A76 | **5.00** / **2.14** | 3.80 / 1.76 | 2.07 / 1.57 |
| 8 cores, `-t 8` | **22.1** / **3.97** | — | 10.8 / 2.43 |
| 4×A55 | **5.39** / **2.60** | 2.57 / 1.55 | 2.45 / 1.31 |

With Q4_K this port now prefills Qwen3-8B 2.0–2.4 times as fast as llama.cpp's Q4_K_M and decodes 31–98% faster. Against the build of the first table, prefill gained 31–32% on the A76 and 2.1 times on four A55; decode gained 22% on one A76 and 68% on four A55. The logits after both prompts are still those of 4 December, bit for bit, on 1, 2, 3 and 4 A76, four A55 and all 8 cores, also in passes of 32 tokens on one A76 and of 5 tokens on four. The tokens are those of the x86-64 build.

## LFM2-700M

The port also runs LiquidAI/LFM2-700M from the ALF2 file of the x86-64 build ([LFM2.md](../ivybridge/LFM2.md); `scripts/export_lfm2.py` wrote the same 798,229,440 bytes on the board). The loader checks the fixed layout of the file field by field, like the x86-64 reader, and takes the tensor offsets from the layer descriptors (`lfm2.s`, `transformer.s`). Ten of the 16 layers are gated short convolutions: `in_proj` gives the B, C and x planes, and C times the convolution of B·x over the current and the two previous tokens goes to `out_proj`; the history is two planes per layer. The six attention layers have 24 query heads of 64 values over 8 kv heads, and only they get a KV cache slot.

In the batched prefill, a convolution layer is one pool job per 32 channels: the job computes the rows of its channels in the three planes for all tokens of the pass with the 4 × 4 tile kernel, then runs the single-token convolution step on these channels token by token. Attention of LFM2 is one pool job per layer: a chunk is the three query heads of a kv head for a group of tokens, scored in a 3 head × 4 position tile ([Long prompts](#long-prompts)); until then it ran token by token within the pass.

Checks (`results/lfm2.txt`):

- Logits and text are bit-identical between token-by-token and batched prefill (passes of 1, 3, 5, 6, 7, 16, 24 and 32 tokens) on 1×A76, 4×A76 (also with 2 and 3 threads), 4×A55 and all 8 cores. Qwen3-0.6B and 1.7B give the same logits as before.
- `tests/lfm2_reference.py`, the NumPy reference on the original BF16 weights, now also runs against this build through the new `--tokens` option. The top-1 token matches at all three positions; the logit correlations are 0.999190, 0.999731 and 0.999601, against 0.999385, 0.999700 and 0.999563 for x86-64 ([LFM2.md](../ivybridge/LFM2.md#reproduce-the-checks)).
- The prompt tokens are the same as on x86-64, and on the 232-token prompt so are all 16 generated tokens. On the 32-token prompt the 15th token differs: there the reference puts two candidates 0.038 apart, and this build picks the reference's first, the x86-64 build the second.
- `tests/lfm2_shortconv.py` passes against `lfm2.s` built as a shared object. The layout check accepts the export and rejects 11 corrupted copies.

Tokens per second on the CM3588, default DDR governor, each run started below 65 °C; median of 5 runs for prefill and of 3 for decode; llama.cpp b12810 with the official `LFM2-700M-Q8_0.gguf`, `llama-bench`, mean of 3:

| Cores | Prefill, 32 tokens | llama.cpp | Prefill, 232 tokens | llama.cpp | Prefill, token by token | Decode | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4×A76 | **232.0** | 169.6 | **237.7** | 172.7 | 35 | **30.0** | 26.8 |
| 1×A76 | **57.7** | 51.7 | **57.1** | 51.3 | 27 | **23.2** | 19.9 |
| 4×A55 | **66.3** | 42.8 | **65.4** | 44.5 | 21 | **18.0** | 15.1 |

On four A76 the port is faster than llama.cpp on prompts (+37% on 32 tokens, +38% on 232) and in decode (+12%), on one A76 by 11–12% on prompts and 17% in decode. On four A55 it is 47–55% faster on prompts and decodes 19% faster (2–3% less with the build of 24-token passes, see [Batched prefill](#batched-prefill)). Batched prefill is 2.2–6.5 times faster than token by token. Prefill was measured with the kernel, the attention, the thread start and the pass sizes of [Batched prefill](#batched-prefill) and the attention of [Long prompts](#long-prompts) (`results/long-prompts.txt`, `results/prefill-prefetch.txt`, `results/prefill-slots.txt`, `results/scale-prefetch.txt`, `results/attn-groups.txt`, `results/a55-loads.txt`, `results/thread-start.txt`, `results/batch-size.txt`), decode with the prefetch of [Decode prefetch](#decode-prefetch), the alignment of [A55 and the address of x](#a55-and-the-address-of-x), [Weights in one stream](#weights-in-one-stream) and [A55: 64-bit loads](#a55-64-bit-loads) (`results/decode-prefetch.txt`, `results/a55-alignment.txt`, `results/inline-scales.txt`, `results/a55-loads.txt`), llama.cpp in `results/lfm2.txt`.

## Prompt on the NPU

The RK3588 also has a neural processing unit with three cores. With `--npu` the four matrix products of each layer in a prompt pass (the fused Q/K/V, O, the fused gate/up and down) run on it in fp16 with fp32 sums and fp16 outputs, and so do the two products of the attention ([Attention on the NPU](#prompt-on-the-npu)); the norms, RoPE, the softmax, SwiGLU and the residual stay on the CPU threads, and so does generation. The logits come closer to the reference than those of the CPU path. Qwen3 files with Q8_0, Q4_0 or Q4_K weights work, up to Qwen3-8B on this 32 GB board (13 GiB of fp16 weights for the NPU, [Qwen3-8B](#prompt-on-the-npu)). Prompt speed in tokens per second, 3 runs in turn, each starting with the SoC at 73 °C or below, as the board slows its A76 at 85 °C (`results/npu-prompt.txt`):

| Model | Cores | Tokens | CPU | `--npu` |
|---|---|---:|---:|---:|
| Qwen3-0.6B | 4×A76 | 34 | 280–285 | **595–615** |
| Qwen3-0.6B | 4×A76 | 227 | 283–300 | **1237–1385** |
| Qwen3-0.6B | 4×A76 | 872 | 236–237 | **1238–1257** |
| Qwen3-0.6B | 4×A76 | 1732 | 182 | **1035–1105** |
| Qwen3-0.6B | 1×A76 | 227 | 73 | **794–826** |
| Qwen3-0.6B | 4×A55 | 227 | 77–85 | **740–756** |
| Qwen3-1.7B | 4×A76 | 34 | 97 | **239–252** |
| Qwen3-1.7B | 4×A76 | 227 | 103–106 | **598–620** |
| Qwen3-1.7B | 4×A76 | 872 | 95–96 | **595–606** |
| Qwen3-1.7B | 4×A76 | 1732 | 82–83 | **565–590** |
| Qwen3-1.7B | 1×A76 | 227 | 25.2–25.4 | **450–467** |
| Qwen3-1.7B | 4×A55 | 227 | 27.9–28.3 | **382–389** |
| Qwen3-4B Q4_K | 4×A76 | 34 | 32–33 | **106–108** |
| Qwen3-4B Q4_K | 4×A76 | 227 | 35–36 | **265–266** |
| Qwen3-4B Q4_K | 4×A76 | 872 | 31 | **233–250** |
| Qwen3-4B Q4_K | 4×A76 | 1732 | 26.3 | **239–242** |
| Qwen3-4B Q4_K | 1×A76 | 227 | 9.3 | **206–216** |
| Qwen3-4B Q4_K | 4×A55 | 227 | 10.0–10.1 | **174–175** |
| Qwen3-8B Q4_K | 4×A76 | 34 | 16.6–17.7 | **52–56** |
| Qwen3-8B Q4_K | 4×A76 | 227 | 17.8–19.0 | **143–146** |
| Qwen3-8B Q4_K | 4×A76 | 872 | 15.9–16.5 | **147–152** |
| Qwen3-8B Q4_K | 4×A76 | 1732 | 14.0–14.2 | **148–150** |
| Qwen3-8B Q4_K | 1×A76 | 227 | 4.9 | **128–140** |
| Qwen3-8B Q4_K | 4×A55 | 227 | 5.3 | **91–95** |

One A76 with the NPU takes a prompt faster than four A76 alone: 2.8 times for Qwen3-0.6B, 4.4 for 1.7B, 5.9 for 4B, 7.2 for 8B. Decode does not change. With the attention on the NPU too, long prompts keep most of their speed: Qwen3-4B takes 1732 tokens at 239–242 tok/s, 9.2 times the CPU, and Qwen3-8B at 148–150, 10.4–10.7 times.

Logits after the 227-token prompt against the NumPy reference of `scripts/verify_ref.py`, on the same token IDs (cosine, largest and mean difference, KL divergence of the next-token distributions); for Q4_K files the reference runs on the exactly decoded weights (`scripts/ref_logits_q4.py`):

| Build | Cosine | max \|Δ\| | mean \|Δ\| | KL |
|---|---:|---:|---:|---:|
| Qwen3-0.6B, x86-64 CPU | 0.99935 | 0.65 | 0.106 | 1.3·10⁻² |
| Qwen3-0.6B, AArch64 CPU | 0.99951 | 0.49 | 0.089 | 3.0·10⁻³ |
| Qwen3-0.6B, AArch64 `--npu` | **0.99996** | **0.15** | **0.025** | **2.5·10⁻⁴** |
| Qwen3-1.7B, AArch64 CPU | 0.99968 | 0.84 | 0.116 | 1.3·10⁻² |
| Qwen3-1.7B, AArch64 `--npu` | **0.99996** | **0.28** | **0.041** | **3.2·10⁻⁴** |
| Qwen3-0.6B Q4_K, AArch64 CPU | 0.99902 | 0.58 | 0.133 | 3.5·10⁻³ |
| Qwen3-0.6B Q4_K, AArch64 `--npu` | **0.99996** | **0.15** | **0.023** | **1.2·10⁻⁴** |
| Qwen3-1.7B Q4_K, AArch64 CPU | 0.99952 | 0.81 | 0.186 | 1.1·10⁻² |
| Qwen3-1.7B Q4_K, AArch64 `--npu` | **0.99997** | **0.23** | **0.037** | **6.1·10⁻⁴** |
| Qwen3-4B Q4_K, AArch64 CPU | 0.99969 | 0.56 | 0.068 | 1.5·10⁻² |
| Qwen3-4B Q4_K, AArch64 `--npu` | **0.99993** | **0.19** | **0.033** | **1.6·10⁻⁴** |
| Qwen3-8B Q4_K, AArch64 CPU | 0.99976 | 0.33 | 0.056 | 1.9·10⁻³ |
| Qwen3-8B Q4_K, AArch64 `--npu` | **0.99993** | **0.18** | **0.029** | **4.5·10⁻⁵** |

The logits with `--npu` are bit-identical on 1, 2, 4 and 8 threads, on A76 and on A76 with A55, with passes of any size, and with the layers spread over more IOMMU domains, as long as K is split the same way: the split follows the prompt's largest pass, or its halves where it runs as two ([Weight banks](#prompt-on-the-npu)), and with only A55 cores is coarser ([Parts of K on the NPU](#prompt-on-the-npu)); four A55 alone give the logits of four A76 with `--batch 64` (`results/npu-prompt.txt`). With the attention on the NPU this holds as long as it runs there in the same passes: a short pass in one piece at the start of a prompt keeps it on the threads ([Attention on the NPU](#prompt-on-the-npu)).

**Driver.** No Rockchip library is used. The engine opens the render node of the vendor driver `rknpu` (0.9.8 with the board's kernel 6.1), finds it by the DRM version query, and calls three of its ioctls: create and map a buffer, submit a job (and DRM's import of a dma-buf, below). Two structs of kernel 6.1 differ from those of 5.10: `rknpu_mem_create` gained an IOMMU domain and a core mask, and `rknpu_submit` has an IOMMU domain and the hardware time in place of two older fields. A task is a list of 126 register writes for the convolution unit (CNA), the core, the output unit (DPU) and the output unit's read unit (DPU RDMA), which the NPU's command processor fetches by DMA. The register names follow the register map of Mesa's Rocket driver (MIT); the values of an fp16 matmul were taken from register dumps of the [rk3588-npu](https://github.com/mtx512/rk3588-npu) experiments and checked against exact sums on the hardware.

**fp16, not int8.** On three cores int8 runs 1.5–2.8 times faster than fp16 on the matrices of Qwen3 (2.0–3.6 against 0.8–1.8 TOPS at 227–512 tokens). But with one scale per weight row and one per token for the activations (the W8A8 scheme of RKLLM), a NumPy model of the int8 path (`scripts/npu_numerics.py`) moves the logits of Qwen3-0.6B to a cosine of 0.995 on the 34-token prompt and 0.983 on the 227-token one, further from the reference than the CPU path; the activations cause most of it (int8 weights alone: 0.9993). The fp16 path accumulates in fp32: on real inputs of Qwen3-0.6B (four matrices in three layers) the NPU's sums differ from exact sums of the same fp16 inputs by 1–2·10⁻⁷ (relative) and from fp32 sums by 2–3·10⁻⁴, the rounding of the inputs (the rounding of the outputs to fp16 adds up to 4.9·10⁻⁴); the int8 activations of the CPU path, in blocks of 32, give 4–9·10⁻³.

**Tiles.** The convolution buffer (12 banks of 32 KiB) holds the fp16 features of a tile of tokens while the weights stream through the other banks, 16 rows at a time, so each tile reads all the weights. A group of 16 rows of K channels (32 × K bytes) must fit in the banks left, and not every fit runs ([Weight banks](#prompt-on-the-npu)): otherwise the NPU hangs until the driver resets it after 6 s. With K = 1024 a tile takes up to 176 tokens, with K = 3072 48 and with K = 6144 (down of Qwen3-1.7B) 16, and then the NPU waits for memory: down of 1.7B took 414 ms of a 1.2 s prompt. So K is split in parts where a tile would hold fewer than 128 tokens, half a pass (now in up to 16 parts of any size, [The weights' ring](#prompt-on-the-npu)); the first version split it below 64, and each part wrote its own copy of the outputs, which the CPU added in order in fp32 (down per 227-token prompt: 53 → 34 ms on 0.6B, 414 → 111 ms on 1.7B). Now the NPU adds the parts ([Parts of K on the NPU](#prompt-on-the-npu)). The N outputs are split in three parts at multiples of 32, one per core; each core runs its tasks as one chain, each register list ending with the address and size of the next one, and one ioctl starts the three chains. A pass has 256 tokens and the passes of a prompt are made equal; passes of fewer than 16 tokens stay on the CPU.

**Weights.** At start the projections become fp16 in the layout of the convolution unit, each weight rounded once: Q8_0 and Q4_0 as q · scale, Q4_K as d · sc · q − dmin · m computed in fp32. They match a NumPy decode of the file bit for bit, and a Q4_0 file gives the same logits as its Q8_0 copy. The NPU addresses 32 bits through its IOMMU, a little under 4 GiB, and the driver keeps up to 16 such address spaces (IOMMU domains): a buffer is created in the domain its request names, a job runs in the domain its submit names, and the driver switches between them. So the layers fill the domains in order, each domain with its own buffers of a pass: Qwen3-4B takes three, and the switches cost a few milliseconds per pass. By default the driver aligns a buffer to its size rounded up to a power of two (15 layers of 192 MiB per domain), with the flag `RKNPU_MEM_IOMMU_LIMIT_IOVA_ALIGNMENT` it does not (21). It maps a buffer into the IOMMU one 4 KiB page at a time under one lock, 115 ms per 192 MiB however many threads ask, so domain 0 takes its layers from the system dma-heap when the engine may open it (root): those pages come in large blocks, 19 ms per 192 MiB, imported into the driver as a dma-buf. Only domain 0, because the driver unmaps an imported buffer in domain 0 whatever domain it was imported in. The weights are ready in 0.1 s for Qwen3-0.6B, 0.4 s for 1.7B and 3 s for 4B on four A76. They stay pinned next to the CPU's copy, so the engine leaves the NPU off when they and 1 GiB exceed the available memory. LFM2 stays on the CPU.

**Cache.** The buffers of a pass are cacheable pages: the driver maps its contiguous buffers uncached, and reading the outputs of one matrix from such a buffer took 4.7 ms instead of 1.3. The threads clean the input's cache lines before a job and drop the output's after it (`DC CVAC`, `DC CIVAC`, which Linux allows at EL0), 64 KiB per item: 6.5 ms per 227-token prompt of 0.6B instead of 35 ms with the driver's sync ioctl, which runs on one core. The logits do not change. Once at start, before the first job, they also drop all lines of these buffers ([Rows on the stack](#prompt-on-the-npu)).

**CPU steps in the NPU's layout.** The features of a tile and its outputs are 8 fp16 channels per 16 bytes, one plane of the tile's rows per 8 channels. The RMSNorm writes the fp16 input of the next product, SwiGLU reads gate and up from the outputs of gate/up and writes the input of down, each Q/K/V head is read from the outputs, and the residual adds the outputs of O and down. Four tokens share each 64-byte line of a plane, so the norm and SwiGLU items take four tokens at once. Separate passes between the two layouts had taken 100 of 425 ms. Their fp32 rows now stay on the stack of each thread ([Rows on the stack](#prompt-on-the-npu)).

**Memory clock.** The board's DDR governor keeps the memory at 534 MHz until it has been busy for about 0.2 s, and until then the NPU runs 2–3 times slower (one fp16 matrix of 227 tokens: 2.08 ms at 534 MHz, 0.74 ms at 2400 MHz), so short prompts gain less.

In one piece and with fp32 outputs, a 227-token prompt of Qwen3-0.6B on four A76 (334 ms) took: NPU 152 ms, attention 74, SwiGLU 40, the Q/K/V heads 38, norms 17, the input of O 6, the rest 7; of Qwen3-4B Q4_K (1.82 s): NPU 1171 ms (1.4 TFLOPS), SwiGLU 221, attention 186, norms 133, the Q/K/V heads 77, the rest 33 (`as --defsym NPU_PROF=1` builds a binary that prints this).

**NPU and CPU at once.** A helper thread makes the blocking submit, so the threads work while the NPU does. A pass then runs as two halves, each an NPU pass of its own with its own buffers in every IOMMU domain: while the NPU computes a product of one half, the threads run a CPU step of the other (a norm, the Q/K/V heads with their attention, or SwiGLU), eight steps per layer. The second half attends to the K and V that the step of the first has written, and the logits do not change. Each half reads all the weights again, so a pass stays in one piece when its halves would read the weights more than 35% more often: short prompts, with the tiles of now ([Parts of K on the NPU](#prompt-on-the-npu)) Qwen3-0.6B and 1.7B below 177 tokens, 4B below 129. Against the pass in one piece, in the same runs, at 227 tokens: Qwen3-0.6B +7% on four A76, +9% on one A76, +15% on four A55; 1.7B +13%, +23%, +56%; 4B +23%, +24%, +15%; at 872 tokens +5%, +9%, +11%. Memory holds it back: while the NPU streams the weights (about 13 GB/s), the CPU steps, which then read fp32 outputs in 2 to 8 copies, took 32% (0.6B, 176 → 233 ms) to 50% (4B, 667 → 1000 ms) longer per 227-token prompt.

**fp16 outputs.** A log of every step of that pass (the start and end of each of the helper's submits next to the CPU steps) showed the NPU busy for 87% of a 227-token prompt of Qwen3-1.7B and 4B, idle mostly while the threads ran the attention, and the CPU steps of Qwen3-0.6B, 230 of 306 ms, reading the products: fp32, in up to 8 copies, from the planes the NPU had just written, 2.5 GB per 227-token prompt of 4B next to its 14.5 GB of weights. Four fields of the output unit (the output precision, the element size, the conversion to fp16 and the step between surfaces, the values of rk3588-npu's fp16 output) make the outputs fp16: the NPU still adds in fp32 and rounds each output once, and the CPU added the parts in fp32 (now the NPU does, below), so the NPU writes and the threads read half the bytes. The largest outputs are those of down in the first layers, the massive activations of these models: 8136 in Qwen3-0.6B, 14456 in 1.7B, 8272 in 4B, the same on eight prompts of 34 to 1732 tokens (prose, code, Chinese, numbers, one word repeated), 4.5 times below the largest fp16 value. Beyond it the output unit writes inf, which attention carries to the logits of the last token; the engine then says so and runs the prompt again on the CPU (tested with the NPU's inputs scaled by 16). The logits stay as close to the reference (table above). Against fp32 outputs, in turn in the same runs (medians): Qwen3-0.6B +5–20% (the most on one A76 and on short prompts), 1.7B +5–10%, 4B +12–27% (four A55: 60 → 77 tok/s).

**Parts of K on the NPU.** Each part of K wrote its own copy of the outputs, and the threads added the copies: up to 8 for down of Qwen3-4B. The output unit can instead add a tensor from memory to its sums before it rounds them (its element-wise unit, EW, fed by its read unit), and with the outputs' own address as that operand the parts add up in place: the first part writes the outputs, and each later one, next in the core's chain, reads them back, adds its sums and writes them over. One read channel takes 16 channels per row, two planes of these outputs, so both channels share the operand as Mesa's Rocket sets them for an int8 addition, one reading the even planes and one the odd; a task also enables the read unit, without which a task with the addition hangs. On the hardware the sums of 2 to 8 parts in place match exact sums within the fp16 rounding, and a task with the addition takes about as long as one that writes its own copy. The threads then read one copy, and K can be split for larger tiles at no cost to them: tiles of 128 tokens, half a pass, read the weights of Qwen3-1.7B once per half instead of twice. A short prompt fits one tile anyway, and more parts only add work there, so the split follows the prompt's largest pass (`main.s` tokenizes before the NPU starts): tiles of 128 tokens, or of the pass where it is shorter, and a pass of 1.7B of 81 to 176 tokens now runs in one piece instead of two halves. With only A55 cores the memory clock stays low (above), and the NPU's reads of the sums cost more than they save: Qwen3-1.7B on four A55 took 201–222 tok/s with tiles of 128, against 220–224 before and with tiles of 64, which such a pool keeps. Against the parts added by the threads (tiles of 64), in turn in the same runs (medians): on four A76 Qwen3-0.6B ±0% (1732 tokens) to +9% (227), 1.7B +1% (34) to +17% (227) and +9–14% at 105–173 tokens, 4B −4% (144) to +7% (34); on one A76 0.6B +1%, 1.7B +18%, 4B +17%; on four A55 0.6B and 1.7B ±1%, 4B +22%. At 144 tokens of 4B each half already fitted one tile, and O took four parts instead of two. The logits stay as close to the reference (table above).

**Weight banks.** Qwen3-4B hung the NPU on some prompts in every build with the NPU: a pass or a half of 121 to 128 tokens stopped at down (K = 9728 in eight parts of 1216 channels) until the driver reset the NPU after 6 s. The 1732-token prompt (passes of 248 tokens, halves of 124) has such halves, the 227- and 872-token prompts do not. A tile of 122 tokens or more takes ten data banks there, and the weights go round the two banks left in groups of 16 rows, 38 KiB each. A probe that runs one task at a time, about 200 shapes on the hardware (`results/npu-prompt.txt`), gave the rule: the weights stream through their banks as a ring, and with w banks a task runs only if a group of K′/32 KiB leaves a bank free (K′/32 ≤ 32 (w − 1)), or its part in the last bank divides 32 KiB (1, 2, 4, 8, 16 or 32 KiB). With two banks, groups of 33, 34, 36, 40, 48 and 64 KiB run and the others from 33 to 64 hang, 38 KiB from the sixth group on; with one bank, of the groups of 12 to 32 KiB tried, only 16 and 32 KiB run. `npu_kind` now gives the weights the banks this rule needs and splits K in up to 16 parts: down of 4B takes 16 parts of 608 channels for tiles of more than 120 tokens. Those cost 4B 4–7% (227 tokens: 172 → 161 tok/s), so K is now split for the tiles the passes use, those of the first half where a pass runs as two halves (`main.s` gives `npu_init` the size of the largest of the equal passes). 4B then keeps eight parts of down on halves of up to 120 tokens, with the logits and speed of before on the 227- and 872-token prompts, and takes 16 only above: the 1732-token prompt now runs at 86 tok/s, against 26.3 on the CPU. Fewer parts elsewhere (0.6B and 1.7B on halves of up to 106 tokens, O of 4B on halves of up to 80) moved neither the speed (within ±4%) nor the accuracy: on the first 200 IDs of the reference's prompt Qwen3-0.6B gives a cosine of 0.99997 (KL 1.5·10⁻⁴, before 2.0·10⁻⁴) and 1.7B 0.99991 (1.3·10⁻³, before 1.0·10⁻³), and on the first 144 IDs 4B 0.99998 (3.5·10⁻⁴, before 2.9·10⁻⁴).

**Attention on the NPU.** The log of each step of a pass (as for the fp16 outputs above) then put the threads' attention first among the CPU steps: 125 of 196 ms of them in a 227-token prompt of Qwen3-0.6B and 3.1 of 6.4 s in an 872-token prompt of 4B, while the NPU, busy 60% of the pass, waited; at 1732 tokens of 0.6B the steps with the attention took 4.4 of 5.6 s, the NPU busy 24%. Now QKᵀ and P V run on the NPU too, two more jobs per half of a pass between Q/K/V and O (twelve steps per layer), and the threads keep the softmax. Per kv head, QKᵀ multiplies the K rows of the positions a half attends to (the positions as the pixels of an image, 8 dimensions per 16 bytes) by the q rows of its G query heads (their tokens as kernels) into fp32 scores, four tokens per 16 bytes, in tasks of up to 1024 positions. The threads take each token's softmax over its positions and write the probabilities in fp16 as the weights of P V, which multiplies Vᵀ (the 128 dimensions as pixels, 8 positions per 16 bytes) by them in parts of 1024 positions added up by the EW unit into fp16 Oᵀ, and the threads transpose Oᵀ into the input of O. Each layer keeps the prompt's K and V in these two layouts after its weights, 512 bytes per position and kv head (248 MiB for 1732 tokens of Qwen3-4B), which the Q/K/V heads write next to the f32 cache that generation reads. A probe on the hardware (`results/npu-prompt.txt`) shaped the tasks: as a column of tokens (width 1, as the products run) a task with K = 128 spends about 2.4 ns per fp16 output and core besides its products, the output unit writing rows of 16 bytes, and the same bytes described as an image of four lines take half that; a task over part of a larger plane needs the outputs' plane stride in `DPU_SURFACE_ADD` too, or its outputs land elsewhere; a submit that names a core without tasks hangs; and the NPU takes fp16 subnormals exactly, so the probabilities need no scaling. With the memory clock up, QKᵀ of Qwen3-4B's eight kv heads takes 0.23 ns per score and P V runs at 950 GMAC/s. q, K, V and the probabilities are rounded to fp16, as the products' inputs are, and the scores stay fp32: the logits stay as close to the reference (table above), and since each token's softmax sums its positions in order and P V splits at fixed positions, they do not depend on the passes either. A pass in one piece with little attention (up to 35 to 50 tokens at the start of a prompt) keeps it on the threads, where it costs less than two jobs per layer; its K and V still go into the layouts. Against the attention on the threads, in turn in the same runs (medians), on four A76: Qwen3-0.6B +14% at 227 tokens, 1.77 times at 872, 2.46 times at 1732; 1.7B +7%, 1.35 and 1.67 times; 4B +6%, 1.41 and 1.71 times; on one A76 at 227 tokens 0.6B 1.68 times, 1.7B 1.32, 4B 1.39; on four A55 0.6B 1.93 times, 1.7B 1.46, 4B 1.53. At 227 tokens Qwen3-4B now keeps the NPU busy 93% of the pass, on its products; at 872 tokens the NPU waits 11% of the pass for the threads, mostly for the softmax, which reads 8.6 MB of scores and writes 4.3 MB of probabilities per half.

**Tiles as images.** The probe of the attention also changed the products: their tasks described a tile as a column of tokens, as in the register dumps the values came from, and the output unit then writes rows of 16 bytes. Described as an image of four lines, with the same bytes and the fields of the attention's tasks, the tiles give the same logits bit for bit, and in turn on four A76 Qwen3-0.6B took prompts of 227 to 1732 tokens 8–21% faster, 1.7B 19–24% and 4B 12–18%; four A55 gained 1–5%.

**The weights' ring.** A log of each step of that build showed gate/up of Qwen3-4B taking 7.6 ms on a half of 124 tokens (the 1732-token prompt) and 4.6 ms on a half of 109 (872 tokens). From 116 tokens on the features leave the weights two banks there, room for 1.6 groups of 40 KiB, and the NPU refills a bank only when every group in it is done, so it waits for each refill: one task per core ran gate/up at 820 GMAC/s with two banks and at 1245 with three. A model of that ring, the weights in chunks of one bank in order and a bank refilled once the groups that held it are done, deadlocks exactly where the NPU hangs ([Weight banks](#prompt-on-the-npu)) and slows down where a scan of 147 shapes slows down, by about twice as much (`results/npu-prompt.txt`). `npu_kind` now gives the weights the banks of a table of that model and splits K in up to 16 parts of any size, the last one shorter: on halves of 124 tokens of 4B Q/K/V and gate/up take three parts instead of two and down nine instead of sixteen (one task per core: gate/up 7.5 → 4.5 ms, Q/K/V 2.4 → 1.5, down 2.9 → 2.5). In turn on four A76 Qwen3-4B took 227 tokens 11% faster than with the image tiles alone and 1732 tokens 18%, 872 tokens as fast; 0.6B and 1.7B, whose down now takes three and six parts instead of four and eight, up to 6%. The logits stay as close to the reference (table above), and no prompt of 16 to 520 tokens hangs.

**Rows on the stack.** With the products faster, the CPU steps set the pace of Qwen3-0.6B (the NPU busy 62% of a 1732-token prompt), and they waited for memory: the Q/K/V heads took up to 1.8 times longer beside the NPU's Q/K/V than beside its QKᵀ. Their fp32 rows went through the large buffers of the CPU path (the norms' output, Q/K/V, gate/up), whose lines go to memory and back; now they stay on the stack of each thread, in its caches. The logits do not change, and in turn on four A76 Qwen3-0.6B took prompts 14–23% faster, 1.7B 13–16%, 4B 12–13%. This brought out a fault that the larger memory traffic of the builds before had hidden: about 1% of runs on one A76 gave other logits, each time different. A build that kept a checksum of every job's outputs put the first difference in the first jobs of layer 0, in outputs the NPU had just written; so the threads now drop all lines of the pass buffers once at start (most likely a line kept in the caches since the pages were allocated reached memory over those outputs), and 1000 runs gave the same logits (`results/npu-prompt.txt`).

**The softmax.** The log of each step then left the NPU idle 36% of a 1732-token prompt of Qwen3-0.6B, mostly waiting for the softmax (500 of 645 ms), and 12% of an 872-token prompt of 4B. Counters inside the softmax (0.6B, 1732 tokens, summed over four A76) gave 339 ms for the maxima, 1540 for the exponentials and 746 for the probabilities, most of that for writing them out. The exponentials now keep EXP's bits in fewer steps: the inputs that count are at most 0, so nothing is clamped; adding and subtracting 1.5·2²³ rounds to even as `frintn` does, and the low bits of that sum, shifted into the exponent, make 2^k; the polynomial's constants are loaded instead of moved on the vector pipes; four positions at a time. The probabilities are rounded to fp16 before they are transposed, by 16-bit unzips, each token's 32 of a block go out as one 64-byte line, and the block's four lines are cleaned after all four stores: a clean right behind each store had made the A55 wait for it. While an item computes its exponentials, the scores of the item four on are prefetched into L2, and the reads of four tokens' outputs for the norms and SwiGLU prefetch the line four planes on. The three parts now take 213, 1080 and 465 ms. The logits do not change, and in turn on four A76 Qwen3-0.6B took 1732 tokens 15% faster and 872 tokens 10%, 1.7B 7% and 3%, 4B 8% and 5%; at 227 tokens one A76 4–6% and four A55 14% (0.6B), 1% (1.7B) and 8% (4B). Past that the softmax waits for memory, which the scores (fp32, 2.7 GB at 1732 tokens of 0.6B) and the probabilities share with the NPU's QKᵀ and P V; fp16 scores, tried (QKᵀ writing fp16, the softmax widening them), halve those bytes but gained 5% at 1732 tokens of 0.6B and nothing elsewhere, as each item still reads every line of its plane, so the scores stay fp32 (`results/npu-prompt.txt`).

**Against RKLLM.** Rockchip's own runtime for LLMs on this NPU (RKLLM 1.3.0, closed), with the Qwen3 models in w8a8 (weights and activations in int8) that were on the board, given the same token IDs on the same four A76, 128 tokens generated after each prompt; tokens per second, RKLLM three runs, this port one (the table above has three):

| Model | Tokens | RKLLM prompt | `--npu` prompt | RKLLM decode (NPU) | Decode here (CPU) |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 227 | 492–532 | **1388** | 24–25 | **33.1** |
| Qwen3-0.6B | 1732 | 275–299 | **1004** | 12.6–13.0 | **20.8** |
| Qwen3-1.7B | 227 | 273–279 | **644** | 12.4–12.7 | 12.6 |
| Qwen3-1.7B | 1732 | 197–198 | **579** | 8.3–8.4 | **10.1** |
| Qwen3-4B Q8_0 | 227 | 108–109 | **266** | **6.1** | 4.9 (Q4_K: 8.5) |
| Qwen3-4B Q8_0 | 1732 | 75–80 | **232** | 3.6–4.1 | 4.0 (Q4_K: 6.4) |

At 34 tokens this port's prompt is 1.1–1.4 times as fast, at 872 tokens 2.5–3.3 times. Against the NumPy reference on the same 227 IDs, computed on the Q8_0 weights (the files closest to the checkpoints RKLLM's models come from; 4B Q8_0 for this comparison), RKLLM gives a cosine of 0.971, 0.982 and 0.925 and a KL divergence of 0.20, 0.34 and 0.54 for 0.6B, 1.7B and 4B, and `--npu` 0.99996, 0.99996 and 0.99992 with 2.5·10⁻⁴, 3.2·10⁻⁴ and 5.1·10⁻⁵: the same top token, a KL 1000 to 10 000 times smaller. That is the int8 activations the NumPy model of [fp16, not int8](#prompt-on-the-npu) predicted. RKLLM's other quantizations (w4a16, grouped w8a8) need the models converted again with its closed toolkit (`results/npu-prompt.txt`, section 17).

**Qwen3-8B.** Its fp16 weights, 13 GiB, take four IOMMU domains, and the engine needed nothing new for them. Next to services that keep 10 GB pinned on this board 19–21 GB were available, and a run peaked at 17.7 GB: the Q4_K copy the CPU kernels read (5.2 GB) and the NPU's weights. Those take 17–25 s to convert and map at start (4B: 3 s). On four A76 the prompt runs 2.9–10.7 times faster than on the CPU, 148–150 tok/s at 1732 tokens against 14.0–14.2, one A76 with the NPU 7.2 times faster than four alone, and the logits come closer to the NumPy reference than those of the CPU path (table above; `scripts/ref_logits_q4.py` now reads its untied `lm_head`).

## Server

Each run of the program loads the model and, with `--npu`, makes the NPU's fp16 weights before its first token: on this board 0.2 s for Qwen3-0.6B, 0.4 s for 1.7B, 3.2 s for 4B and 7.5–8 s for 8B, longer than a prompt of a few hundred tokens takes. A server pays that once. With `--serve` the program takes one prompt after another over a pipe and ends when its input closes; `scripts/serve.py` (Python's standard library only) puts an OpenAI-compatible HTTP API in front of it: `/v1/chat/completions`, also streamed, `/v1/completions`, `/v1/models` and `/health`. It renders Qwen3's chat template, lets the requests take turns, stops the engine after the next token when a client goes away or a stop string comes out, and reports the times of each request (`timings`). Decoding stays greedy.

A server gets prompts of any length, so `npu_init` cannot fit the split of K to the first one: it takes the split of a full pass of 256 tokens and keeps the NPU's K and V for the whole KV cache (`--npu-any` does the same in a single run), and before each prompt the NPU and its attention are put back as they were after start. The server's tokens are those of single runs with `--npu-any`, also when a short prompt follows a long one, and the single runs of this build give the previous build's logits bit for bit (`results/serve.txt`). The split of a full pass costs a short prompt about 15 % (34 tokens: 93 instead of 106–110 tok/s); from 227 tokens on it is level.

Qwen3-4B Q4_K with `--npu` on four A76 and a KV cache of 4096 positions: the server is ready after 4.5–4.7 s and holds 10.9 GB. Through HTTP, 64 tokens generated, the board at 73 °C or below before each request (a single run takes 4.21 s to the first token of the 34-token prompt and 11.23 s to that of the 1732-token one):

| Prompt, tokens | First token | Prompt, tok/s | Decode, tok/s |
|---:|---:|---:|---:|
| 34 | 0.36–0.39 s | 87–93 | 9.3–9.4 |
| 227 | 0.89–0.90 s | 252–255 | 8.8–9.0 |
| 872 | 3.53–3.59 s | 243–247 | 7.7–7.8 |
| 1732 | 7.26–7.41 s | 234–239 | 6.4 |

The wrapper runs on the cores the engine does not use and costs nothing measurable: through the pipe alone and through HTTP in turn, decode after the 1732-token prompt was 6.71 / 6.36 and 6.26 / 6.25 tok/s.

Qwen3.6 and Qwen4 (`.asmbin` v6 and v7) carry a state from token to token besides the KV cache: DeltaNet's matrices, and in Qwen4 QSA's last incomplete block and the n-gram step's last tokens, about 63 MB for Qwen4. After each prompt the server keeps a copy of it and the prompt's tokens. A request whose prompt starts with all of the last prompt's tokens, as the next turn of a chat does, takes the copy back and runs only its new tokens: the KV cache and the block keys before them are still in place. `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n` give the tokens taken over. Under QEMU, on a 4-layer slice of Qwen4, a second turn of 254 tokens, 231 of them from the first, got its first token after 15.6 s instead of 139.6 on the CPU and after 84 s instead of 867 with a software NPU, and the same text as a single run. Qwen4's template in `scripts/serve.py` keeps the earlier answers with their reasoning, so a chat's next prompt extends the last one; Qwen3.6's drops the reasoning of earlier answers, so its chats still run from the first token.

## Qwen3-30B-A3B: a mixture of experts

Qwen3-30B-A3B (the 2507 release) has 48 layers whose MLP is a mixture of 128 experts with an inner size of 768; a router picks 8 of them per token. That is 30.5 billion parameters, 3.3 billion of them used per token. `scripts/export_gguf_moe.py` turns a GGUF of llama.cpp's `qwen3moe`, such as the Q4_K_M file Ollama keeps, into an `.asmbin` v5:

- Q4_K tensors are repacked into the engine's Q4_K rows byte for byte, so nothing is lost;
- Q6_K tensors (down of half the layers' experts, the LM head) become Q8_0;
- a Q6_K `attn_v` is quantized again to Q4_K, so that the fused Q/K/V has one type;
- the embedding becomes Q8_0;
- the norms and the routers stay F32.

The file has 18.58 GiB, and the conversion takes 10 minutes on the four A55. Each layer's experts follow the layers, with a table of their offsets and types.

**Generation** (`moe.s`). Per layer the router's 128 logits are computed in F32, the 8 largest are chosen, and the softmax of theirs weighs them, as Hugging Face's Qwen3MoE renormalizes its top 8. gate/up of the 8 experts runs as one job of the pool, then SwiGLU and down; the outputs are added in the order of choice.

**Prompt** (`moe_prefill`). Layer by layer: a layer's attention runs in passes over the whole prompt with the items of the batched prefill, then its experts take all tokens at once. Each expert reads its matrices once per group of up to 32 of its tokens (`moe_layer_batch`), and the steps by rows run as jobs of the pool. The logits are those of the token-by-token path bit for bit. With `--npu`, Q/K/V, O and the attention run on the NPU in fp16 (1.7 GiB of weights, one IOMMU domain), and the experts stay on the CPU threads. Each layer's passes start at position 0 of that layer's K and V layouts (`npa_rewind`).

**Memory.** The engine keeps a repacked copy of the weights. After each matrix of experts, the pages of its source rows leave the process and the page cache (`MADV_PAGEOUT`). Before that change the file stayed in the cache while the copy grew, and at the end of the load the kernel swapped out about 3 GB of the copy even with 13 GB available, so the first request waited 14.6 s for its first token. The server then holds 18.8 GiB, or 19.6 GiB with `--npu`.

**Correctness.** On the full model, the 48 tokens generated greedily for a raw chat prompt are those of llama.cpp on the same GGUF, byte for byte, both on the CPU and with `--npu`. A copy cut to 2 layers (`--layers 2`) was checked against a NumPy reference in float64 on the exactly decoded weights (`scripts/ref_moe.py`). The CPU path gives a cosine of 0.99989 and a KL divergence of 8.3·10⁻⁴ after the 34-token prompt, and 0.99989 and 8.1·10⁻⁴ after the 227-token one. With `--npu` these are 0.99992 / 6.4·10⁻⁴ and 0.99992 / 5.9·10⁻⁴: fp16 inputs round less than the CPU's int8 activations. The top 5 tokens are the same in all four cases.

Speed with the server (`--serve`, a KV cache of 4096 positions) on four A76, 64 tokens generated, the requests in the table's order: the prompt in tokens per second (the first token in brackets), then decode. In the same session Ollama 0.32.5 took the same GGUF with its flash attention and q8_0 KV cache, 4 threads and 128 tokens generated; each prompt started with `Run r.`, so nothing came from its prompt cache. llama.cpp 3797e3c is `llama-bench` on the same file earlier that day (`results/moe.txt`):

| Prompt, tokens | `--npu` | CPU | Ollama | llama.cpp |
|---:|---:|---:|---:|---:|
| 34 | **30.7–31.0** (1.11 s) / **10.1** | 27.7–27.9 (1.22 s) / 9.8–9.9 | 23.0–24.7 (2.2–2.3 s) / 8.1–8.2 | 10.9 / 8.9 |
| 227 | **53.1–54.4** (4.2–4.3 s) / **9.6–9.7** | 39.8–40.3 (5.6–5.7 s) / 8.9 | 19.1–19.2 (12.7–12.8 s) / 7.4–7.5 | 16.1 |
| 872 | **54.4** (16.0 s) / **7.8** | 34.3 (25.4 s) / 7.1 | 18.4 (48.1 s) / 5.4 | 16.0 |
| 1732 | **51.0** (34.0 s) / **6.0** | 28.9 (60.0 s) / 5.7 | 18.3 (95.8 s) / 4.3 | 13.9 |

With the NPU the prompt runs 2.8–3.0 times as fast as Ollama's from 227 tokens on (1.2–1.3 times at 34) and 2.8–3.7 times as fast as llama.cpp's; the first token of the 1732-token prompt comes after 34 s instead of 96. Decode is 23–46% faster than Ollama's and 13% faster than llama.cpp's. The NPU gives the prompt 1.1–1.8 times over this engine's CPU path, and the experts' matrices on the CPU now take about 70% of a long prompt (`results/moe.txt`, section 6). Ollama keeps the KV of the previous request and computes only the tokens of a new prompt past the prefix they share. That cache helps a conversation; this comparison leaves it out by making every prompt new. The first request right after the load is as fast as the next ones.

On all eight cores (`taskset -c 0-7`, `-t 8`) the A55 take part in the experts of the prompt, and generation stays on the A76 ([Mixing](#findings)). Against the four A76 in turn in one session, with `--npu` (`results/moe.txt`, section 7): 30.8–32.2 instead of 30.4–30.9 tok/s at 34 tokens, 57.0–58.5 instead of 53.7–53.8 at 227, 59.3 instead of 52.7 at 872 and 52.9 instead of 49.8 at 1732, where the first token comes after 32.8 s instead of 34.8; the tokens are the same.

The board slows its A76 at 85 °C, and prompts of 872 and 1732 tokens reach it in every engine; the runs start at 73 °C or below.

## Qwen3.6-35B-A3B: Gated DeltaNet

Qwen3.6-35B-A3B has 40 layers. Three of every four mix the tokens with Gated DeltaNet, a linear attention whose state is a 128 × 128 matrix per value head (32 heads), updated by a gated delta rule; every fourth layer has full attention over 16 query heads of 256 values and 2 kv heads, with an output gate. Each layer's MLP is a mixture of 256 experts with an inner size of 512, of which a router picks 8 per token, plus a shared expert. That is 34.7 billion parameters, 3 billion of them used per token, with a vocabulary of 248,320 tokens. `scripts/export_gguf_q35.py` turns a GGUF of llama.cpp's `qwen35moe` into an `.asmbin` v6: the projections stay Q8_0 (Q6_K becomes Q8_0) and the experts Q4_K, and each layer has a descriptor with its kind and the offsets of its tensors. With `--consume-gguf` the blocks of each tensor of the GGUF are freed once it is converted, so the disk never holds both files; the conversion of unsloth's UD-Q4_K_S file takes 176 s on one A76 and gives 19.75 GiB. `scripts/ref_q35.py` is a NumPy reference of the format in float64.

**Generation** (`q35.s`). In a DeltaNet layer one projection gives q, k, v and the gate z; a causal convolution of 4 taps with SiLU runs over q, k and v; q and k get L2 norms; small F32 projections give each head's β and decay. Each value head then applies the delta rule to its state in blocks of 32 columns that stay in the cache: one pass reads Sᵀk and Sᵀq, the next updates the block. The state is kept block by block (each block's 128 rows of 32 columns, 16 KiB, one after the other), so a block is read as one stream; with rows of 128 columns a block read 128 bytes of every 512-byte row, and for Qwen4 the core of DeltaNet (with the attention's) took 9.1 ms a token instead of 5.5 (decode 149.5 against 144.8 ms a token, --mtp-spec on the code prompt 118.6 against 114.6, the same logits). The output is the RMS norm of each head times SiLU(z). The attention layers use QK-norm, rotary embeddings on the first 64 of the 256 dimensions, and the sigmoid of their gate rows on the output; decode reads each K and V row once for all the query heads of its kv head (`attn_kv_dec`): the scores in tiles of 4 heads × 4 positions, the sums over V for 4 heads × 16 values in registers. After a prompt of 4,181 tokens (QSA's 2,048 rows) the core of the attention with DeltaNet's took 17.4 ms a token by pairs of query heads and 11.2 by kv head (decode 163.1 against 158.2 ms a token, the same logits). The tokenizer has Qwen3.6's 26 added tokens and its pre-split, where combining marks join letters.

**Prompt** (`q35_prefill`). Layer by layer, in passes of 32 tokens: the fused projection as a batch job; DeltaNet's convolution by blocks of channels and its heads, each head over the tokens in turn with its state in the core's cache; the attention by pairs of query heads over groups of tokens (`attn_pair_item`); the shared expert of the pass; then the layer's experts for all tokens at once, as for Qwen3-30B-A3B. The logits are those of the token-by-token path bit for bit.

**Correctness.** The first 4 layers (3 of DeltaNet, 1 of attention) against the float64 reference: a cosine of 0.99980–0.99984 of the logits with the same top 5 tokens; the reference against llama.cpp: 0.9995–0.9998. On the full model the 39 tokens generated greedily for a raw chat prompt are llama.cpp's byte for byte. The tokenizer gives Hugging Face's tokens for 7,129 of 7,131 texts; the other two are longer than the engine's 8,192 tokens.

Speed with the server (`--serve`, a KV cache of 4096 positions), 64 tokens generated, the board at 73 °C or below before each request; llama.cpp 3797e3c is `llama-bench` on the same GGUF with 4 threads on the A76 (`results/q36.txt`): the prompt in tokens per second (the first token in brackets), then decode.

| Prompt, tokens | all 8 cores | four A76 | llama.cpp, four A76 |
|---:|---:|---:|---:|
| 34 | 27.9–30.3 (1.12–1.22 s) / 7.0–7.3 | 29.2–29.4 (1.16–1.17 s) / 7.2–7.3 | 14.2 / 4.9 |
| 227 | 45.1–46.1 (4.9–5.0 s) / 7.1–7.2 | 43.2–43.5 (5.2–5.3 s) / 7.1–7.2 | 22.3 |
| 875 | 48.6 (18.0 s) / 6.9 | 44.8 (19.5 s) / 6.7 | 23.3 (872) |
| 1739 | 42.6 (40.8 s) / 6.4 | 40.8 (42.6 s) / 6.2 | 19.2 (1732) |

The prompt runs about twice as fast as llama.cpp's and decode 1.5 times as fast. The server holds 20.6 GB and does not swap; while llama.cpp ran, the board's swap grew from 4.4 to 8 GB. Grouping the query heads in pairs for the attention of heads of 256 took the 875- and 1739-token prompts from 35.2 and 27.6 tok/s to 48.6 and 42.6 on all eight cores, and decode after them from 6.1 and 5.0 to 6.9 and 6.4, with the same logits and tokens. In the profile of the 875-token prompt the Q8_0 projections take 38% of the time, the Q4_K experts 42%, DeltaNet 14% and the attention 5%.

**Prompt on the NPU.** With `--npu` each pass of up to 256 tokens runs the fused projection, the output projection and the shared expert in fp16 on the NPU: 2,800 MiB of fp16 weights in two IOMMU domains, made in 9–10 s at start, where an attention layer's fused projection (9,216 rows) takes the place of a DeltaNet layer's (12,288). DeltaNet, the attention of heads of 256 and the experts stay on the threads; the experts' fp16 copies would take 64 GB. The NPU takes the activations in fp16 where the CPU path quantizes them to int8 in blocks of 32, so the prompt comes out closer to the float64 reference: on 215 tokens the rows of every token differ from it by 3.0·10⁻⁴ (relative RMS) after the first layer's mixing and shared expert, the part on the NPU, against 8.7·10⁻³ on the CPU, and by 3.7·10⁻³ after four whole layers, against 1.2·10⁻²; after the 40 layers the logits keep the CPU path's five best tokens in order (KL 3.7·10⁻⁵). The runs below kept all 40 layers' weights pinned; the engine now pins at most 2,048 MiB by default (27 layers) and passes the others through two buffers, as for Qwen4 (below), and `--npu-mem 2800` keeps them all.

| Prompt, tokens | `--npu`, all 8 cores | `--npu`, four A76 |
|---:|---:|---:|
| 34 | 36.3–37.0 (0.93–0.94 s) / 7.3–7.4 | 35.7–35.8 (0.95 s) / 7.3 |
| 227 | 64.9–65.2 (3.5 s) / 7.1–7.2 | 61.9–62.3 (3.7 s) / 6.9–7.0 |
| 875 | 66.7 (13.1 s) / 7.0 | 62.6 (14.0 s) / 6.4 |
| 1739 | 60.1 (28.9 s) / 6.3 | 59.1 (29.4 s) / 6.0 |

That is 1.2–1.45 times the CPU path's prompt and 2.5–3.1 times llama.cpp's; the server holds 21.4 GB. In the profile of the 875-token prompt the experts now take 61% of the time, and the threads wait 1.4 s of 13.9 for the NPU. Running the NPU's matmuls of one half of a pass while the threads work on the other half, as for Qwen3, hides most of that wait but gains at most 2%: the NPU streams its fp16 weights at about 17 GB/s, and the threads' steps need the same memory (`results/q36.txt`, section 7).

## Qwen4-35B-A3B: hyper-connections and n-gram tables

Qwen4-35B-A3B keeps the 40 layers of Qwen3.6-35B-A3B (three of Gated DeltaNet to one of attention, 256 experts and a shared one) and adds:

- **hyper-connections:** the residual is four streams of 2,048 values. Before the mixing and before the MLP of each layer, every stream gets its own RMS norm; a low-rank mixer (down to 256 values and back up, with SiLU) gives a sigmoid gate for every value of the streams, and the block's input is the mean of the gated streams. After the block, each stream adds the output times twice the sigmoid of its own injection value from the same mixer. A last mixer, without the injection, takes the place of the final norm;
- **an n-gram table:** at the second layer each token takes 16 rows of 128 values from a table of 160 million rows (20.5 billion values, 11.5 GB in IQ4_NL), found by hashes of its bigram and trigram. A sigmoid of the rows' match with the streams gates them; the gated values are normalized and added to the streams together with their depthwise convolution (with SiLU) over the token and the ones 3, 6 and 9 positions back;
- DeltaNet's output gate is a sigmoid instead of SiLU, and the attention layers get a sparse indexer (QSA): every 4 positions make a block with a key of its own, and a token attends to the 512 blocks (2,048 positions) that its query of 4 heads scores highest and to its own incomplete block. Up to 2,051 positions that is all of them, and the attention is full.

`scripts/export_gguf_q4.py` turns a GGUF of llama.cpp's `qwen4exp` into an `.asmbin` v7. The table stays in the second file of the pair: the engine maps it with `--ple` and reads 16 rows of 72 bytes per token without read-ahead (`MADV_RANDOM`), so the table never comes into memory as a whole. Decode asks for a token's 16 rows at once before its first layer (`MADV_WILLNEED`), so that their reads from the eMMC run together, behind that layer, instead of one after the other: after questions the board had not seen, decode takes 165.0 ms a token instead of 177.9 (5.97 instead of 5.53 tok/s), the mixer and the n-gram step 19.2 ms instead of 26.1. A prompt asks for all its tokens' rows from a thread of its own before its first layer, so a full queue of reads blocks that thread, not the prompt: for 4,178 tokens whose n-grams the board had not read, the n-gram step took 4.63 s instead of 8.78 (3.87 with the rows cached). unsloth's files keep the experts in IQ4_XS, Q4_K and Q5_K; the engine has decode and prompt kernels for all three, and the converter repacks them byte for byte. The IQ4_NL embedding becomes Q8_0 rows with the same values, the Q8_0 projections are copied, and the Q6_K LM head stays Q6_K, with a kernel of its own (`matmulq6.s`), so the engine runs on llama.cpp's weights exactly. The PLE projections, BF16 in the GGUF, are F32 in the file; at load the engine keeps them as BF16 rows (40 MiB instead of 80) once it has checked that every value is exactly a BF16, and widens them back on the fly: decode after a short prompt takes 163.8 ms a token instead of 166.9, with the same logits. The routers (40 × 1 MiB) and the QSA indexer's query and key rows are F32 in the file for the same reason and are kept the same way (65 MiB of BF16 rows); DeltaNet's b and a rows are not exactly BF16 and stay F32. The conversion took 354 s on one A76 and gave 21.10 GiB with the head requantized to Q8_0, the same file by md5 as on an x86-64 host; with the head in Q6_K the file is 20.98 GiB, and `scripts/lm_head_q6k.py` appends the exact head to a file made before. The tokenizer gives llama.cpp's tokens for all 2,656 texts tried. `scripts/serve.py` builds Qwen4's chat template, which starts with a system line of the reasoning effort, and takes `reasoning_effort`. `scripts/ref_q4.py` is a float64 reference; with `REF_GGUF` and `REF_EXACT` it reads the tensors the converter requantized from the GGUF and runs on llama.cpp's exact weights.

**Generation and prompt** (`q4.s`). A token's four streams take 32 KB. The streams' norms, the mixers, the injection and the n-gram step run as jobs of the thread pool; the prompt runs them for each pass of 32 tokens in `q35_prefill`, with the logits of the token-by-token path bit for bit. In decode the streams' norms, the gated mean and the adds to the streams, DeltaNet's b and a rows and its convolution with the norms of q and k used to run on the main thread alone; as jobs of the pool, together with the BF16 routers, they take decode after a short prompt from 155.9 to 151.2 ms a token by the median of three runs each, with the A76 at 2304 MHz in every run and the same logits.

**MTP block** (`mtp.s`). The GGUF carries one more layer, llama.cpp's nextn block, that drafts the token after the next one from the trunk's four streams and the next token's embedding. `scripts/export_gguf_q4_mtp.py` writes it to a file of its own (587 MiB: its Q5_K projections, mixers and shared expert requantized to Q8_0, its experts in asm Q5_K rows exactly), and `--mtp FILE` runs it after the trunk's layers as one more attention layer with its own KV cache and indexer state; the trunk's logits stay the same bit for bit. For now the block only drafts: `--mtp-stats` drafts after every token and counts the drafts that the trunk then picks. On the full model (under QEMU on an x86-64 host, greedily) the trunk picked 34 of 46 drafts after the sky prompt and 57 of 63 after the code prompt; llama.cpp's own MTP, with one draft, had 0.714 and 0.909 on the same prompts. `--mtp-spec` decodes with the drafts: each pass of the trunk runs the tokens it already knows and the draft together (the batched prompt path on the threads, bit for bit the token path), the trunk's own choice after them decides, and a refused draft's state comes back from a snapshot, so the text is the one without it, token for token. Under QEMU the sky prompt's 46 tokens took 26 passes of the trunk (20 drafts taken) and the code prompt's 64 took 34 (30 taken). On the board (four A76, the same tokens as without it) the code prompt's 128 tokens take 127.2 ms a token instead of 155.2 (67 passes, 62 drafts taken: 1.22 times as fast) and the sky prompt's 46 take 142.6 instead of 152.6 (26 passes, 20 taken). A pass of up to 3 tokens runs each token's experts with decode's kernels on its own x (the batch kernels computed four tokens for one or two, and the pass took 213 ms instead of 180), but an expert that several of its tokens chose is read once for them: one job over the chunks of the experts they chose runs each chunk for every token that chose it in turn, the next ones from the cache (consecutive tokens share 3.4 of their 8 experts on average). On the code prompt that made a pass 8.7 ms shorter: 113.9 ms a token instead of 118.5, the same tokens. Both of a pass's trunk heads take one pass over the Q6_K head (a GEMV of two x, each output the one-x GEMV's bit for bit): 22.9 ms a cycle instead of 33-35. The rest of a cycle is the block's step with the draft's head (25-28 ms). A pass writes DeltaNet's states into a second set of slots, which become the trunk's when the draft is taken, instead of first copying the 60 MB of states into a snapshot (5-6 ms a cycle): with the n-gram table's pages dropped before each run, the code prompt took 118.9 ms a token instead of 120.9 and the sky prompt 138.1 instead of 141.5, the same tokens. A cheaper draft head did not pay: scoring every row from the high 2 bits of its Q6_K codes and computing the best 64 exactly gave the same drafts, but reading every third cache line of the head cost as much as reading all of it, and with the high bits in a region of their own the scores took 14 ms and the trunk's heads got 2 ms slower. The server decodes with the drafts as well (`scripts/serve.py --mtp FILE`): under QEMU, five requests in a row (two turns of a chat, the second taking over the first prompt's 34 tokens, a request the client stopped after three tokens, and one after it) gave the tokens of the server without them; a cycle emits a taken draft and the token after it together, so a stop can come one token later. On the board, with the prompts on the NPU, the same five requests gave the same tokens, and decode went from 6.43 to 7.11 tok/s (sky), from 6.28 to 7.78 (its next turn) and from 6.47 to 8.20 (code); the first token comes 0.1-0.25 s later, as the block runs over the prompt.

**Long context** (`qsa.s`). The indexer follows llama.cpp's `qwen4exp`: a block's key is the mean of the raw keys of its 4 positions, normalized and rotated at its first position; a token scores the blocks complete up to it by the sum over its 4 heads of relu(q·k), and of equal scores keeps the earlier block. A radix select over the scores' bits (11, 11 and 10 bits at a time) finds the 512 best. The chosen rows' positions are listed in order, and the attention stages each chunk of those rows of K and V from the cache onto its stack (as it widens the rows of an f16 cache), so the attention over them is the full attention's code; decode copied the rows into a buffer before, and without that copy it takes 183 instead of 187 ms a token after the 10,914-token prompt on a cool board (255 instead of 277 at 85 °C). The prompt takes 8 tokens at a time: the pool picks the blocks of the 8 tokens at once, the attention reads the union of their rows from the cache in the same way, and for each token it sets the scores of the rows that are not its own to −∞ before the softmax, which weighs them by exactly 0. A pair of tokens' scores are computed only on the blocks of four rows that one of the two keeps, and a token's sums only over its own blocks, since the others would add exact zeros: the attention's work follows each token's own rows, not the union of the eight. These three steps took the 10,914-token prompt with the NPU from 378.9 to 298.1 s (28.8 to 36.6 tok/s; the attention from 134 to 76 s) and the 4,181-token one from 98.6 to 96.3 s, with the same logits; a shorter prompt also spends less time at 85 °C (below). The softmax then adds a token's rows in other lanes than the token-by-token path does, so the two paths differ in the last bits. On an 8-layer copy of the model (two attention layers) after 4,181 tokens the two agree to a cosine of 0.99991, and each keeps a cosine of 0.99914–0.99919 with the float64 reference. Over the full model's 10 attention layers the difference grows through the choice of near-equal blocks: after 4,181 and 10,914 tokens the two paths' logits keep a cosine of 0.979 and 0.985 and the same first token, and the groups are the closer to llama.cpp. `-c` sets the context (2,048 positions by default, as for every model): the KV cache takes 4 KB per position and attention layer (half with `--kv f16`), and the prompt's streams 32 KB per position.

**Prompt on the NPU.** With `--npu` each pass of up to 256 tokens runs every matmul of a layer but the experts' on the NPU, in fp16: Qwen3.6's four (the fused projection, O, and the shared expert's gate/up and down) and the down and up of both mixers of the streams (from the streams' 8,192 values to 260, and from 256 back to 8,192; the 260 rows of down are padded to 288 with zero rows, as the NPU's three cores take the outputs in multiples of 32). The mixers' norms, SiLU and gated means, DeltaNet, the attention and the experts stay on the threads, which pack the streams' rows into the NPU's inputs four tokens to a 64-byte line and unpack the outputs of O and of the mixers. The fp16 weights of the 40 layers take 3,480 MiB, more than this board can pin next to the engine's 24 GB and its other services: with all of them pinned it kept only 3.2 GB available, and 3.7 GB of the services went to swap. So the engine pins at most 2,048 MiB of them by default (`--npu-mem`, at least two layers): 21 layers keep buffers of their own, and the other 19 take turns in two more, converted again for each prompt from the file's Q8_0 rows, which generation reads anyway. The prompt runs layer by layer, every pass of a layer before the next, so each prompt converts a layer once, one matmul of the next layer while the NPU runs one of the current layer: of the 0.9 s that converting all 40 layers takes in an 886-token prompt, 24 ms are not hidden behind the NPU. Taking turns changes no bit: the server's answers to all seven requests and the logits after the sky prompt and the two long ones are those with every layer pinned. With 2,048 MiB pinned the board kept at least 6.8 GB available, with `--npu-mem 0` (two layers, 174 MiB) 8.7 GB, and neither swapped.

The mixers read the four streams with their outliers, which the CPU path quantizes to int8 in blocks of 32; with fp16 inputs there the prompt comes out closer to the float64 reference than llama.cpp's for all three chat prompts and than the CPU path's for two. The first token differs from the reference by at most 1.30, 2.23 and 1.56 nats at llama.cpp's top 20 (llama.cpp: 1.44, 4.54 and 1.75; the CPU: 2.67, 2.32 and 1.28), by 0.33, 0.57 and 0.75 on average (llama.cpp: 0.55, 1.53 and 0.94), with a KL divergence of 4.0·10⁻⁴, 6.4·10⁻⁶ and 1.2·10⁻⁵; for the sky and code prompts its five best tokens are the reference's, in order. Greedily, the code prompt gives llama.cpp's 24 tokens and the capital prompt "Paris"; the sky prompt's near tie at the sixth token goes to " air", the reference's. After 4,181 and 10,914 tokens the greedy text keeps llama.cpp's first 20 tokens of 24, at most 1.95 and 1.16 nats from it at its top 20.

**Correctness.** The first 4 layers against the reference: a cosine of 0.99970–0.99975 of the logits, a KL divergence of (3–7)·10⁻⁵ and the same top 5; the reference against llama.cpp: at most 0.04 nats at llama.cpp's top 20. The full model, UD-Q4_K_S on the board, the first token after three chat prompts against the reference on the GGUF's exact weights (`results/qwen4.txt`): at llama.cpp's top 20, the log-probabilities of this engine differ from the reference's by at most 2.32 and 1.28 nats for two prompts, against 4.54 and 1.75 for llama.cpp; for the third prompt by 2.67 against 1.44, where the CPU path's int8 activations make the tail sharper. The first token is the same everywhere. Greedily, the code prompt gives llama.cpp's 24 tokens and the capital prompt the same answer. The sky prompt parts at the sixth token, where llama.cpp's two best are 0.08 nats apart: the reference gives " air" 50% and " nitrogen" 20%; this engine says " air" and llama.cpp " nitrogen".

**Past 2,048 tokens.** `scripts/ref_q4.py` chooses the blocks as llama.cpp's `build_qsa_sel` does. A copy of the first 4 layers with the budget cut to 32 positions makes short prompts choose: there the reference is within 0.038 and 0.020 nats of llama.cpp at 215 and 863 tokens (the reference with the full budget is 0.24 and 0.14 nats off, so the test sees the choice), and this engine's logits keep a cosine of 0.99889 and 0.99989 with the reference and its top 5. The full model on the board, with prompts of 4,181 and 10,914 tokens (a request to summarize the start of this README, reasoning off), against llama.cpp b13171 on an x86-64 host with the same GGUF: the same first token; at llama.cpp's top 20 at most 1.82 and 1.87 nats apart (2.68 and 2.01 token by token); the same top 5 as llama.cpp after 4,181 tokens and the same top 3 after 10,914. Greedily, both lengths give llama.cpp's first 20 tokens of 24. The 21st is a near tie for llama.cpp itself: its two best are 0.005 nats apart after the first prompt and 0.16 after the second, and this engine takes its second.

Speed with the server (`--serve`, a KV cache of 2,048 positions), 64 tokens generated, the board at 73 °C or below before each request; llama.cpp b13171 is `llama-bench` on the same GGUF with 4 threads on the A76 (`results/qwen4.txt`): the prompt in tokens per second (the first token in brackets), then decode.

| Prompt, tokens | all 8 cores | four A76 | four A76, `--npu` | four A76, `--npu --npu-mem 0` | llama.cpp, four A76 |
|---:|---:|---:|---:|---:|---:|
| 45 | 26.6–26.7 (1.69 s) / 5.7–6.0 | 27.2–27.5 (1.64–1.65 s) / 5.8 | 29.0–30.8 (1.46–1.55 s) / 5.6–5.9 | 27.7–27.9 (1.61–1.62 s) / 5.7–6.1 | 8.7 / 3.7 |
| 238 | 31.9–33.1 (7.2–7.5 s) / 5.6 | 32.9–33.3 (7.2 s) / 5.5 | 45.1–45.7 (5.2–5.3 s) / 5.6 | 41.6–44.6 (5.3–5.75 s) / 5.6–5.9 | 12.4 |
| 886 | 30.7 (28.8 s) / 5.0 | 32.2 (27.5 s) / 5.0 | 46.5 (19.0 s) / 5.3 | 47.0 (18.9 s) / 5.5 | 12.2 |
| 1750 | 28.8 (60.8 s) / 4.35 | 30.5 (57.5 s) / 4.6 | 44.5 (39.4 s) / 4.75 | 47.0 (37.2 s) / 5.1 | 9.5 |

The prompt runs 2.6–3.2 times as fast as llama.cpp's on the CPU and 3.3–4.9 times with the NPU, up to 1.5 times the CPU's speed; decode runs 1.55 times as fast. A short prompt gains least from the NPU, as converting the layers that take turns is then not hidden: with every layer pinned, the 45-token prompt took 33.7–34.7 tok/s (1.30–1.34 s), but that left this board too little memory (above). With the NPU, all eight cores are slower than the four A76 alone (31.5–31.6, 38.9–42.4, 41.4 and 38.6 tok/s, measured with the mixers on the threads). The server holds 22.1 GB on the CPU and 24.0 GB with the NPU, and does not swap; of the table only the pages of the rows read come into memory. The A55 do not help this model's prompt: the four A76 alone are 2–6% faster. The start reads the 22.7 GB file from the eMMC in 108–121 s, as the file does not fit in the page cache next to the engine's copy.

Long prompts with the CLI on the four A76 (`-c 4352` and `-c 11264`, `results/qwen4.txt`): the prompt in tokens per second, then the decode of 24 tokens; the board reached 85 °C in these runs.

| Prompt, tokens | token by token | groups of 8 tokens | groups, `--npu --npu-mem 0` | groups, `--npu`, the attention of each token's rows |
|---:|---:|---:|---:|---:|
| 4,181 | 23.0 / 4.4 | 30.0–30.7 / 4.7 | 38.1 / 4.3 | 43.4 |
| 10,914 | 15.9 / 3.55 | 20.7–20.9 / 3.55 | 27.1 / 3.5 | 36.6 |

With the groups, a prompt of 4,181 tokens runs as fast as one of 1,750 with full attention. With every layer's weights pinned the same prompts ran at 34.7 and 20.6 tok/s and decoded at 3.5 and 2.3, as the board ran short of memory. The last column is the attention described above (2,048 MiB of the NPU's weights pinned, each prompt from a cool start at 66 °C or below); the CPU's columns were measured before it. With it, on the CPU, the 4,181-token prompt took 139.8 s (29.9 tok/s) from 63 °C, and with the build before 152.6 s (27.4 tok/s) from 68 °C: started that much warmer, the second run is no measure of the build's speed, only of its logits, which are the same. The 10,914-token prompt took 464.2 s (23.5 tok/s), 363 s of them with the A76 below 2,304 MHz: on the CPU alone the board heats more than with the NPU. llama.cpp was not measured at these lengths.

**Heat.** With the fan at full speed from 70 °C, this board's SoC reaches 85 °C 1.5–2 minutes into a long prompt; there the kernel lowers the A76 from 2,304 to 1,608 MHz (the second trip point of its thermal zone) and the NPU runs at 800 MHz instead of 1,000. The 10,914-token prompt spent 158–267 s of its 300–380 s that way. Decode right after it took 255 ms a token, and after a pause in which the board cooled to 66 °C, 183 ms at 2,304 MHz (164 after a short prompt): a decoded token's time follows the A76's clock. Decode alone warms the SoC by about 1 °C a second from a cool start (70 → 81 °C in 22 s). Better cooling would let long prompts, and the decode after them, run at the speeds of a cool board.

## Build and run

```bash
aarch64/build.sh                     # on an AArch64 Linux machine (GNU as + ld)
taskset -c 4-7 build/asm-llm-arm64 -m models/qwen3-0.6b-q8_0.asmbin -p "..." -n 64 -t 4
taskset -c 4-7 build/asm-llm-arm64 -m models/qwen3-0.6b-q8_0.asmbin -p "..." --npu   # prompt on the NPU (rknpu driver)
python3 scripts/serve.py --engine build/asm-llm-arm64 --model models/qwen3-4b-q4_k.asmbin --npu --cpus 4-7   # server, 127.0.0.1:8095
curl -s 127.0.0.1:8095/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":64}'
python3 scripts/export_lfm2.py --model-dir <LFM2-700M checkpoint> --out models/lfm2-q8.bin
taskset -c 4-7 build/asm-llm-arm64 -m models/lfm2-q8.bin -p "..." -n 64
aarch64/bench_cores.sh build/asm-llm-arm64 <model.asmbin> <llama-bench> <model.gguf> 3 out.csv
(cd aarch64 && as -o ../build/kbench.o kbench.s && ld -static -o ../build/kbench ../build/kbench.o ../build/aarch64/matmul.o)
taskset -c 4 python3 aarch64/kbench.py build/kbench 1   # kernel cycles on an A76; use cpu0 and 0 for an A55
(cd aarch64 && as -o ../build/kbench_q4.o kbench_q4.s && ld -static -o ../build/kbench_q4 ../build/kbench_q4.o ../build/aarch64/matmul.o ../build/aarch64/matmulq4.o)
taskset -c 4 python3 aarch64/kbench.py build/kbench_q4 1   # the same for the Q4_0 kernels
python3 scripts/gen_a55_kernels.py   # rewrites aarch64/kernels_a55.s: the A55 GEMVs for Q4_K and Q4_0, its Q4_K prefill kernel
python3 scripts/export_weights.py --model-dir <Qwen3 checkpoint> --out models/qwen3-0.6b-q4_k.asmbin --quant q4_k --imatrix <upstream scripts/imatrix/qwen3-0.6b.npz>
python3 scripts/export_gguf_moe.py <qwen3moe .gguf> <Qwen3 tokenizer.json> models/qwen3-30b-a3b.asmbin   # mixture of experts, .asmbin v5
taskset -c 0-7 build/asm-llm-arm64 -m models/qwen3-30b-a3b.asmbin -p "..." -n 64 --npu -t 8   # the experts of the prompt on the A55 too
python3 scripts/export_gguf_q35.py <qwen35moe .gguf> <Qwen3.6 tokenizer.json> models/qwen3.6-35b-a3b.asmbin --consume-gguf   # Gated DeltaNet, .asmbin v6; uses up the GGUF
python3 scripts/export_gguf_q4.py <qwen4exp .gguf> <its table: the -00002-of-00002 .gguf> <tokenizer-compat/tokenizer.json of Qwen4> models/qwen4-35b-a3b.asmbin   # hyper-connections and n-gram tables, .asmbin v7
taskset -c 4-7 build/asm-llm-arm64 -m models/qwen4-35b-a3b.asmbin --ple <the table .gguf> -p "..." -n 64 -t 4   # the table stays in its file
taskset -c 4-7 build/asm-llm-arm64 -m models/qwen4-35b-a3b.asmbin --ple <the table .gguf> -c 16384 --kv f16 -p "..." -n 64 -t 4   # past 2,048 positions: the sparse attention
taskset -c 4-7 build/asm-llm-arm64 -m models/qwen4-35b-a3b.asmbin --ple <the table .gguf> -p "..." -n 64 -t 4 --npu   # the prompt's matmuls on the NPU, 2,048 MiB of their weights pinned
taskset -c 4-7 build/asm-llm-arm64 -m models/qwen4-35b-a3b.asmbin --ple <the table .gguf> -p "..." -n 64 -t 4 --npu --npu-mem 0   # two layers' weights pinned, the others converted for each prompt
python3 scripts/export_gguf_q4_mtp.py <qwen4exp .gguf> models/qwen4-35b-a3b.mtp   # its MTP block, 587 MiB
taskset -c 4-7 build/asm-llm-arm64 -m models/qwen4-35b-a3b.asmbin --ple <the table .gguf> --mtp models/qwen4-35b-a3b.mtp --mtp-stats -p "..." -n 64 -t 4   # the drafts of the MTP block counted
taskset -c 4-7 build/asm-llm-arm64 -m models/qwen4-35b-a3b.asmbin --ple <the table .gguf> --mtp models/qwen4-35b-a3b.mtp --mtp-spec -p "..." -n 64 -t 4   # greedy decode with the drafts, the same text
python3 scripts/serve.py --engine build/asm-llm-arm64 --model models/qwen4-35b-a3b.asmbin --ple <the table .gguf> --ctx 16384 --npu --cpus 4-7   # reasoning_effort per request
python3 scripts/serve.py --engine build/asm-llm-arm64 --model models/qwen4-35b-a3b.asmbin --ple <the table .gguf> --mtp models/qwen4-35b-a3b.mtp --npu --cpus 4-7   # the server with the drafts
```

The model file is the same `.asmbin` v2 or v4 as for x86-64 (`scripts/export_weights.py`, `--quant q4_0` / `q4_k` for v4). Qwen3-30B-A3B uses the `.asmbin` v5 of `scripts/export_gguf_moe.py`, made from a GGUF ([Qwen3-30B-A3B](#qwen3-30b-a3b-a-mixture-of-experts)). Qwen3.6-35B-A3B uses the `.asmbin` v6 of `scripts/export_gguf_q35.py` ([Qwen3.6-35B-A3B](#qwen36-35b-a3b-gated-deltanet)). Qwen4-35B-A3B uses the `.asmbin` v7 of `scripts/export_gguf_q4.py` with its table file passed by `--ple` ([Qwen4-35B-A3B](#qwen4-35b-a3b-hyper-connections-and-n-gram-tables)). LFM2-700M uses the ALF2 file of `scripts/export_lfm2.py`, also shared with x86-64. `--tokens <csv>` passes exact token IDs; `--tokenize` prints the prompt IDs and exits.

## License

MIT, as upstream. Original work © 2026 Alexey Fateev ([alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)).
