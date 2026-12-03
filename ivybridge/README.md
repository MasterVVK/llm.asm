# llm.asm on Ivy Bridge (AVX + F16C, no AVX2/FMA)

**English** · [Русский](README.ru.md) · [简体中文](README.zh-CN.md)

A port of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) (upstream commit `48feccb`) to x86-64 CPUs without AVX2 and FMA. It needs only AVX and F16C, so it runs on Intel Ivy Bridge (2012) and newer, including the Xeon E5 v2 servers that are still common in homelabs and Proxmox clusters. Upstream requires AVX2 + FMA (Haswell or newer) and on these machines stops with `Illegal instruction` (Linux) or `[FATAL] CPU lacks AVX2+FMA` (bare-metal OS).

Both upstream programs are ported: the Linux inference engine (`build/asm-llm`, 52,528 bytes) and the bootable bare-metal OS (`build/asm-llm-os.elf`, 62,680 bytes).

## What changed

- `shared/matmul.asm`: the INT8×INT8 kernel (`FAST_Q8=1`) runs on 128-bit integer SIMD (`vpsignb`, `vpmaddubsw`, `vpmaddwd`). Each 32-byte block is processed as two 16-byte halves whose int32 sums are added exactly before a single conversion to float. |x| of the activation vector is computed once per matmul instead of once per weight row. FMA is replaced by `vmulps` + `vaddps`. The int32→int8 packing and the embedding dequantization work on 128-bit halves.
- `shared/math.asm`: FMA is replaced by multiply + add (`MADD213SD` / `MADD213PS` macros), 2^k in `expf` is built on 128-bit halves, `argmax` keeps indices as floats, and `vbroadcastss` from a register is replaced by the `BCAST_SS` macro.
- `02-baremetal-os/boot.asm`, `kernel.asm`: the CPUID check requires XSAVE + AVX + F16C; banner and error text are updated.
- `FAST_Q8=0` (FP32 activations) is not ported; building it stops with `%error`.
- Checked with a disassembler: neither binary contains a single AVX2 or FMA instruction, and there are no legacy (non-VEX) SSE instructions, so there are no AVX–SSE transition penalties.

## Correctness

- The upstream AVX2 build, run under `qemu-x86_64 -cpu max` emulation, and this port produce **the same 64 of 64 greedy tokens** and byte-identical text on the upstream benchmark prompt. The cosine similarity of the prefill logits is 0.99970: rounding without FMA flips a few activation quantizations. Upstream itself is at 0.99965 against its FP32 reference. See `results/parity-*`.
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

Bare-metal OS in a diskless Proxmox VM on the same host (`results/proxmox-os-vm250.txt`): the kernel boots in 170–180 ms and the prompt appears 8 s after the VM starts. On the same prompt it decodes faster than the Linux build by 24% with 1 core, 12% with 4, 4% with 8 and 5% with 12 cores, reaching 55.4 tok/s at 12 cores.

## Batched prefill

The prompt is processed in passes of up to 16 tokens (`--batch n`, default 16; `--batch 1` = one token at a time). The pass kernel is a 1 row × 2 token register tile: both tokens share |w| of each 32-byte block, and each token forms x·sign(w), so `vpmaddubsw(|w|, x·sign(w))` gives exactly the int16 sums of the single-token kernel. The float part runs in 256-bit registers, one token in each 128-bit half, with the same IEEE operations as the single-token kernel. The KV cache and the logits are bit-identical to token-by-token prefill at any batch size and thread count. Threads claim 16-row chunks through an atomic counter instead of fixed slices, which helps when vCPUs share physical cores.

Kernel alone, data in L1 (`ivybridge/kbench.asm`): 6.0–6.4 cycles per row, token and 32-value block, down from 8.4–8.9.

Attention of a pass is one pool job per layer instead of one per token: a chunk is the two query heads of one kv head for a group of up to 8 tokens of the pass, so every K and V load serves both heads and every token of the group ([Long contexts](#long-contexts)). The scores keep the four accumulators and the reduction order of the single-token dot product, and the sums over V the order of the positions; each 32-value output block of both heads stays in registers over a chunk of positions instead of a load and a store of the output per position. The logits stay bit-identical.

Between the matrix passes, residual adds, RMSNorm and activation quantization run as pool jobs with one token per chunk, and the attention job quantizes its own outputs. QK-norm, RoPE, the KV copy and SwiGLU run inside the matrix passes, on rows the core has just computed: a Q/K/V chunk is half a head, and the chunk that completes the second half of a head runs these steps for that head; a gate/up chunk is 32 gate rows with the same 32 up rows, followed by SwiGLU and the Q8_0 block of those 32 values, which goes to a second activation buffer while the other chunks still read the first. Every step runs the single-token code, so the logits stay bit-identical. Adding the residual inside the projection chunks was slower and is not used (`results/prefill-fused.txt`).

Prefill, Qwen3-0.6B, tokens per second (5 runs; llama.cpp b12810, `llama-bench -p 34,227`, mean ± sd of 3 repetitions; `results/prefill-tiles.txt`, `results/prefill-attention.txt`, `results/prefill-steps.txt`, `results/prefill-fused.txt`):

| Threads | 34 tokens: this port | 34 tokens: llama.cpp | 227 tokens: this port | 227 tokens: llama.cpp |
|---:|---:|---:|---:|---:|
| 1 | 26.5–27.5 | 21.6 | 28.2–29.7 | 21.0 |
| 4 | 97–101 | 75 | 99–104 | 75.5 |
| 8 | 177–185 | 124 ± 19 | 188–195 | 145 |
| 16 | 230–252 | 248 ± 19 | 302–318 | 240 |

Against the previous version in alternating runs (medians of 5), running these steps inside the matrix passes adds 5–22% on the 34-token prompt at 4–16 threads (16 threads: 205 → 249 tok/s) and 0.5–5% on the 227-token one (301 → 316 at 16 threads); one thread and Qwen3-1.7B / 4B stay within ±1.3%. The per-token steps in the pool added 5–16% at 8–16 threads before that, and batched attention 3–8% on the 227-token prompt. The first batched version (one row and one token at a time, fixed slices, 8 tokens per pass) reached 20 / 70 / 125–130 / 141–183 tok/s on the 227-token prompt at 1 / 4 / 8 / 16 threads.

On the short prompt at 16 threads the port is now level with llama.cpp (249 vs 248 ± 19 tok/s).

The bootable OS runs the same passes (`batch=n` on the kernel command line, default 16; `batch=1` = token by token): its pool claims the items of a pass through the same atomic counter. In a KVM guest with 8 vCPUs on the same host, prefill of the 20–35-token prompts of `/bench` and of a two-turn chat went from 68–70 to 180–197 tok/s for Qwen3-0.6B and from 51 to 142–152 tok/s for LFM2-700M. The prompt and generated IDs are the same as token by token, also in the second turn, which continues the KV cache (`results/os-batched-prefill.txt`, `ivybridge/qemu_check.py`).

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

Now an item of the attention job is the query heads of one kv head for a group of up to 8 tokens of the pass (`ATT_GRP`), and decode is a group of one token. The rows are walked in chunks of 32 positions: the scores of every token of the group over a chunk while its K rows are in L1, then, after the softmax, the sums over V of every token over a chunk, the output blocks of the heads in turn, kept in the outputs between chunks. The K and V rows thus come from memory once per group instead of once per token and query head (Qwen3-4B, with four query heads per kv head, reads them once per pair of heads). The first token of a group also asks for the same cache lines of the V rows a chunk ahead (software prefetch): +2–6% in decode; when every token of the group did it, prefill lost 2%. LFM2-700M gets the same code for its three query heads of 64 values per kv head (`attn_tri_item`); its batched prefill ran attention token by token before. The scores and sums use the operations of the single-head code in the same order, so the logits stay bit-identical: token by token and in passes of 1–16 tokens, on 1–16 threads, for Qwen3-0.6B, 1.7B and 4B and LFM2-700M; the bootable OS gives the same IDs (`results/long-context.txt`). Groups of 4 and 8 tokens measured best; with 16, the 8 items of a layer leave half of 16 threads idle.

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

The Qwen3 context is `-c` tokens, 2048 by default, up to `max_seq_len` in the header of the model file: `scripts/export_weights.py` writes 4096 by default, and with `--max-seq-len 40960`, the context of Qwen3, the export differs in that field only. A prompt holds up to 8192 tokens. After the first 512, 2048, 4000, 6000 and 8192 tokens of this repository's English documentation, the logits stay as close to those of Qwen3-0.6B in FP32 (transformers, the same token IDs) as after a short prompt: cosine 0.9993–0.9999, the same top token and the same top five; the AArch64 build gives 0.9998 and 0.9993 after 4000 and 8192 tokens (`results/long-context.txt`). Speed after 4000 and 8000 tokens of that text, tokens per second (mean of 2 runs, 64 tokens generated, `-c 8272`; llama.cpp `llama-bench -n 64 -d 4000,8000` and `-p 4000,8000`):

| Threads | Context | Decode | llama.cpp | Prefill | llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 4 | 4000 | **13.3** | 4.7 | **60.7** | 49.1 |
| 4 | 8000 | **8.5** | 2.8 | **42.1** | 34.8 |
| 8 | 4000 | **21.4** | 10.4 | **116.6** | 91.7 |
| 8 | 8000 | **13.6** | 4.3 | **79.6** | 69.0 |
| 16 | 4000 | **21.1** | 12.9 | **192.9** | 154.1 |
| 16 | 8000 | **12.5** | 7.6 | **128.8** | 115.6 |

After 8000 tokens a decoded token reads 1.8 GB of K and V rows and the 0.63 GB of weights: about 33 GB/s on 8 threads, the rate at which decode after a short prompt reads the weights on 16, so 16 threads add nothing here. llama.cpp reads half of those bytes (f16 K and V) and still decodes 1.6–3.2 times slower; prefill is 11–27% faster here.

## Tokenizer

The tokenizer now does what the Hugging Face tokenizer of the model does around BPE (`shared/tokenizer.asm`; the AArch64 build runs the same algorithm). Added tokens such as `<|im_end|>`, `<think>` or the `python` token of LFM2 are taken out of the text first. The rest is cut by the pre-tokenizer pattern of `tokenizer.json` into pieces: words with their leading space, digits (one at a time for Qwen3, up to three for LFM2), punctuation and runs of whitespace. Each piece is BPE-encoded on its own. Upstream applied BPE to the whole text, so merges crossed these boundaries: in `x  y` the two spaces became one token instead of leaving the second space to the word, the digits of a long number merged across groups, and `python3` did not get the added token. The pattern is evaluated in one forward pass without a regex engine. Its Unicode classes (letter, number, whitespace) come from a 3.4 KB table, `shared/unicode_table.inc`, written by `scripts/gen_unicode_table.py`; it matches the classes of the tokenizers library on every code point.

The test corpus has 5,835 texts: paragraphs of this repository's documentation and sources in English, Russian and Chinese, random strings over letters, digits, whitespace, punctuation, combining marks, CJK and emoji, long numbers, runs of spaces and tabs, added tokens inside text, and text for the NFC normalizer of Qwen3 (decomposed paragraphs, random runs of bases and combining marks, Hangul jamo, singletons and composition exclusions; 1,456 texts that NFC changes). On every text the engine prints the IDs of `Tokenizer.encode(text)`, for Qwen3 and LFM2-700M, on x86-64 and AArch64 (`tests/tokenizer_check.py`; `--tokenize` prints the prompt IDs and exits). Before the pre-tokenizer change, the IDs differed on 1,795 of 3,793 Qwen3 texts and on 2,080 of 3,883 LFM2 texts of the first version of this corpus. The prompts of all measurements here tokenize as before, so their logits are unchanged. An 8 KB prompt now takes about 10 ms to tokenize instead of 0.45 s.

For Qwen3, whose `tokenizer.json` normalizes with NFC, the text between added tokens is normalized first, as UAX #15 defines it: canonical decomposition (Hangul algorithmically), canonical order of the combining marks, canonical composition, in one pass that keeps one starter and its marks. The data is that of the tokenizers library, which is older than the Unicode 13 of Python: 59 marks from Unicode 10–13 are starters for it, and one decomposition (U+11938) is missing. `scripts/gen_unicode_table.py` takes it from the library itself (combining classes from how it orders marks, decompositions where they expand to its NFD, compositions where its NFC composes them): 19.7 KB in the binary, next to the 3.4 KB of classes. Text below U+00C0 skips the pass, since nothing there decomposes or combines; LFM2 has no normalizer.

## The bootable OS at rest

Upstream's OS kept every core busy while it waited: the worker cores looked for the next job in a `pause` loop, and the boot core polled COM1 and the PS/2 keyboard, so a guest with 8 vCPUs held 8 host cores at the prompt. Now a worker core that has had no job for 20 ms (`IDLE_SPIN_US`) counts itself in `tp_sleepers` and sleeps in `hlt`. The boot core reads that count after it publishes a job and, when it is not zero, sends one IPI to all other cores (`tp_wake_aps`). It waits for input the same way: it polls for 20 ms after the last key, then sleeps in `hlt` until COM1 or the keyboard raises its IRQ, which the I/O APIC now routes to it, or until a one-shot LAPIC timer fires after 50 ms. The 8259 PIC and the inputs of every I/O APIC but these two are masked, and any other vector that still comes only ends a `hlt` early; without an I/O APIC in the MADT the timer fires every millisecond instead, if it runs while the core is halted (ARAT), and otherwise the boot core polls as before. Within a request the jobs follow each other by microseconds and no core sleeps, so the IDs stay the same (`results/os-idle.txt`).

In a KVM guest that itself runs in the KVM guest of the main results, QEMU took 100% of a host core per vCPU at the prompt, 800% with 8 vCPUs and 1600% with 16; now it takes 0.5–0.7% with 1, 8 or 16 vCPUs (19% with 8 when the timer alone wakes the boot core every millisecond). Commands typed over COM1 or the PS/2 keyboard are answered as fast as before, and decode keeps its speed. A request that comes after the cores fell asleep waits for them to wake: in this nested guest 8 ms with 8 vCPUs and 11 ms with 16, so prefill of the 25-token `/bench` prompt after a second at the prompt went from 194 to 183 tok/s and from 341 to 297; a build that keeps spinning for 2 s matched the old speed.

## Limitations

- Prefill (see above) is faster than llama.cpp at 1–16 threads on a 227-token prompt (+32% at 16 threads) and level with it on the 34-token prompt at 16 threads.
- Dense Qwen3 models (0.6B, 1.7B and 4B tested) and one specific [LiquidAI/LFM2-700M checkpoint](LFM2.md), which has its own model format, context limit and measurements. The architectures are hard-coded, a Qwen3 prompt holds up to 8192 tokens and the context is capped by `max_seq_len` of the export (4096 by default, see [Long contexts](#long-contexts)), and there is no GPU support or network API.
- Under Linux, do not set `-t` above the number of free cores. The default is 32 threads, and on a busy machine throughput drops by more than an order of magnitude (upstream issues #9 and #10).
- F16C is required for the FP16 block scales, so Sandy Bridge (Xeon E5 v1) is not supported.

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
# model export: see 01-qwen3-inference/README.md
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
