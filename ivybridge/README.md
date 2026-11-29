# llm.asm on Ivy Bridge (AVX + F16C, no AVX2/FMA)

**English** · [Русский](README.ru.md) · [简体中文](README.zh-CN.md)

A port of [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm) (upstream commit `48feccb`) to x86-64 CPUs without AVX2 and FMA. It needs only AVX and F16C, so it runs on Intel Ivy Bridge (2012) and newer, including the Xeon E5 v2 servers that are still common in homelabs and Proxmox clusters. Upstream requires AVX2 + FMA (Haswell or newer) and on these machines stops with `Illegal instruction` (Linux) or `[FATAL] CPU lacks AVX2+FMA` (bare-metal OS).

Both upstream programs are ported: the Linux inference engine (`build/asm-llm`, 49,456 bytes) and the bootable bare-metal OS (`build/asm-llm-os.elf`, 58,456 bytes).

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

Attention of a pass is one pool job per layer instead of one per token: a chunk is two query heads of one token, which read the same kv head, so every K and V load serves both heads. The scores keep the four accumulators and the reduction order of the single-token dot product; each 32-value output block of both heads stays in registers over all positions instead of a load and a store of the output per position. The chunks of one head pair follow each other, so its K and V rows stay in the core's L2 from token to token. The logits stay bit-identical.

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

The port also runs one specific [LiquidAI/LFM2-700M checkpoint](LFM2.md): ten short-convolution layers and six attention layers, with the prompt in the same batched passes and logits bit-identical to token-by-token prefill. Linux CLI on the same host, tokens per second, llama.cpp b12810 with the official Q8_0 GGUF (`results/lfm2-prefill.txt`):

| Threads | Prefill, 232 tokens: this port | llama.cpp | Decode: this port | llama.cpp |
|---:|---:|---:|---:|---:|
| 1 | 21.2 | 16.2 | 10.6 | 6.6 |
| 4 | 77.9 | 58.9 | 34.2 | 25.8 |
| 8 | 154.1 | 113.1 | 45.9 | 37.4 |
| 16 | 272.0 | 195.6 | 49.1 | 39.2 |

## Tokenizer

The tokenizer now does what the Hugging Face tokenizer of the model does around BPE (`shared/tokenizer.asm`; the AArch64 build runs the same algorithm). Added tokens such as `<|im_end|>`, `<think>` or the `python` token of LFM2 are taken out of the text first. The rest is cut by the pre-tokenizer pattern of `tokenizer.json` into pieces: words with their leading space, digits (one at a time for Qwen3, up to three for LFM2), punctuation and runs of whitespace. Each piece is BPE-encoded on its own. Upstream applied BPE to the whole text, so merges crossed these boundaries: in `x  y` the two spaces became one token instead of leaving the second space to the word, the digits of a long number merged across groups, and `python3` did not get the added token. The pattern is evaluated in one forward pass without a regex engine. Its Unicode classes (letter, number, whitespace) come from a 3.4 KB table, `shared/unicode_table.inc`, written by `scripts/gen_unicode_table.py`; it matches the classes of the tokenizers library on every code point.

The test corpus has 5,835 texts: paragraphs of this repository's documentation and sources in English, Russian and Chinese, random strings over letters, digits, whitespace, punctuation, combining marks, CJK and emoji, long numbers, runs of spaces and tabs, added tokens inside text, and text for the NFC normalizer of Qwen3 (decomposed paragraphs, random runs of bases and combining marks, Hangul jamo, singletons and composition exclusions; 1,456 texts that NFC changes). On every text the engine prints the IDs of `Tokenizer.encode(text)`, for Qwen3 and LFM2-700M, on x86-64 and AArch64 (`tests/tokenizer_check.py`; `--tokenize` prints the prompt IDs and exits). Before the pre-tokenizer change, the IDs differed on 1,795 of 3,793 Qwen3 texts and on 2,080 of 3,883 LFM2 texts of the first version of this corpus. The prompts of all measurements here tokenize as before, so their logits are unchanged. An 8 KB prompt now takes about 10 ms to tokenize instead of 0.45 s.

For Qwen3, whose `tokenizer.json` normalizes with NFC, the text between added tokens is normalized first, as UAX #15 defines it: canonical decomposition (Hangul algorithmically), canonical order of the combining marks, canonical composition, in one pass that keeps one starter and its marks. The data is that of the tokenizers library, which is older than the Unicode 13 of Python: 59 marks from Unicode 10–13 are starters for it, and one decomposition (U+11938) is missing. `scripts/gen_unicode_table.py` takes it from the library itself (combining classes from how it orders marks, decompositions where they expand to its NFD, compositions where its NFC composes them): 19.7 KB in the binary, next to the 3.4 KB of classes. Text below U+00C0 skips the pass, since nothing there decomposes or combines; LFM2 has no normalizer.

## Limitations

- Prefill (see above) is faster than llama.cpp at 1–16 threads on a 227-token prompt (+32% at 16 threads) and level with it on the 34-token prompt at 16 threads.
- Dense Qwen3 models (0.6B, 1.7B and 4B tested) and one specific [LiquidAI/LFM2-700M checkpoint](LFM2.md), which has its own model format, context limit and measurements. The architectures are hard-coded, the Qwen3 context is limited to 2048 tokens, and there is no GPU support or network API.
- **The bare-metal OS keeps all of its vCPUs at 100% even when idle**: worker cores wait in a `pause` loop and there is no `hlt`. On a shared hypervisor, run it only while you use it.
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
