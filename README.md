# llm.asm

> **Ivy Bridge port (AVX + F16C, no AVX2/FMA)**: [English](ivybridge/README.md) · [Русский](ivybridge/README.ru.md) · [简体中文](ivybridge/README.zh-CN.md)
>
> **AArch64 port (Cortex-A76 / Cortex-A55, RK3588)**: [English](aarch64/README.md) · [Русский](aarch64/README.ru.md) · [简体中文](aarch64/README.zh-CN.md)
>
> This fork runs llm.asm on CPUs without AVX2/FMA, such as Xeon E5 v2, and on ARM (AArch64). · Этот форк запускает llm.asm на процессорах без AVX2/FMA, например Xeon E5 v2, и на ARM (AArch64). · 本分支让 llm.asm 可在不支持 AVX2/FMA 的处理器（如至强 E5 v2）以及 ARM（AArch64）上运行。

Native LFM2-700M support [on Ivy Bridge](ivybridge/LFM2.md) and [on AArch64](aarch64/README.md#lfm2-700m): Linux CLI with batched prefill on both, bare-metal guest on x86-64, with export and reference checks. · Поддержка LFM2-700M на Ivy Bridge и [на AArch64](aarch64/README.ru.md#lfm2-700m): Linux-версия с обработкой промпта пачками на обеих архитектурах и загрузочная ОС на x86-64, с проверкой экспорта и сверкой с эталоном. · 在 Ivy Bridge 和 [AArch64](aarch64/README.zh-CN.md#lfm2-700m) 上原生支持 LFM2-700M：两种架构都有支持批量预填充的 Linux 命令行版本，x86-64 另有裸机系统，附导出检查与参考对比。

4-bit Q4_0 and Q4_K weights in upstream's `.asmbin` v4 format, for which upstream has AVX2 kernels only, [on Ivy Bridge](ivybridge/README.md#q4_0-and-q4_k-weights) and [on AArch64](aarch64/README.md#q4_0-and-q4_k-weights): the same files as upstream's exporter, decode up to 62% faster than with Q8_0 on x86-64 and up to 61% on four Cortex-A76; [Q4_K decodes faster than llama.cpp's Q4_K](aarch64/README.md#q4_k-decode) on one and four A76 and on four A55 of the CM3588, by 13%, 11% and 61% (Qwen3-0.6B), and prefills [1.9 times as fast on four A76](aarch64/README.md#q4_k-prefill-on-the-a76) and [2.1 times as fast on four A55](aarch64/README.md#q4_k-prefill-on-the-a55). · 4-битные веса Q4_0 и Q4_K в формате `.asmbin` v4 из upstream, где для них есть только ядра AVX2, [на Ivy Bridge](ivybridge/README.ru.md#веса-q4_0-и-q4_k) и [на AArch64](aarch64/README.ru.md#веса-q4_0-и-q4_k): те же файлы, что у экспортёра upstream, генерация до 62% быстрее, чем на Q8_0, на x86-64 и до 61% на четырёх Cortex-A76; [Q4_K генерирует быстрее, чем Q4_K llama.cpp](aarch64/README.ru.md#генерация-на-q4_k), на одном и четырёх A76 и на четырёх A55 платы CM3588: на 13%, 11% и 61% (Qwen3-0.6B), а промпт обрабатывает [в 1,9 раза быстрее на четырёх A76](aarch64/README.ru.md#промпт-на-q4_k-на-a76) и [в 2,1 раза быстрее на четырёх A55](aarch64/README.ru.md#промпт-на-q4_k-на-a55). · 上游 `.asmbin` v4 格式的 4 位 Q4_0 和 Q4_K 权重（上游只有 AVX2 内核）现在可在 [Ivy Bridge](ivybridge/README.zh-CN.md#q4_0-与-q4_k-权重) 和 [AArch64](aarch64/README.zh-CN.md#q4_0-与-q4_k-权重) 上运行：与上游导出器生成的文件相同，解码在 x86-64 上比 Q8_0 最多快 62%，在四个 Cortex-A76 上最多快 61%；在 CM3588 的一个和四个 A76 以及四个 A55 上，[Q4_K 的解码快于 llama.cpp 的 Q4_K](aarch64/README.zh-CN.md#q4_k-解码)，分别快 13%、11% 和 61%（Qwen3-0.6B）；其预填充在[四个 A76 上是 llama.cpp 的 1.9 倍](aarch64/README.zh-CN.md#a76-上的-q4_k-预填充)，在[四个 A55 上是 2.1 倍](aarch64/README.zh-CN.md#a55-上的-q4_k-预填充)。

Qwen3-8B, whose LM head is separate, in upstream's format [on Ivy Bridge](ivybridge/README.md#qwen3-8b) and [on AArch64](aarch64/README.md#qwen3-8b): the same files as upstream's exporter; with Q4_0 it decodes 8.7 tokens/s on 16 threads of the Xeon and 5.2 on the four A76 of the CM3588, 17% and 27% faster than llama.cpp's Q4_0. · Qwen3-8B с отдельной LM-головой в формате upstream [на Ivy Bridge](ivybridge/README.ru.md#qwen3-8b) и [на AArch64](aarch64/README.ru.md#qwen3-8b): те же файлы, что у экспортёра upstream; на Q4_0 генерация 8,7 токена/с на 16 потоках Xeon и 5,2 на четырёх A76 платы CM3588, на 17% и 27% быстрее Q4_0 у llama.cpp. · LM head 独立的 Qwen3-8B（上游格式）可在 [Ivy Bridge](ivybridge/README.zh-CN.md#qwen3-8b) 和 [AArch64](aarch64/README.zh-CN.md#qwen3-8b) 上运行：与上游导出器生成的文件相同；使用 Q4_0 时在 Xeon 的 16 个线程上每秒解码 8.7 个 token，在 CM3588 的四个 A76 上为 5.2 个，分别比 llama.cpp 的 Q4_0 快 17% 和 27%。

Qwen4-35B-A3B and Qwen3.6-35B-A3B, mixtures of experts with Gated DeltaNet, on AArch64 from their GGUFs ([Qwen4](aarch64/README.md#qwen4-35b-a3b-hyper-connections-and-n-gram-tables), [Qwen3.6](aarch64/README.md#qwen36-35b-a3b-gated-deltanet)): on the CM3588 (32 GB) Qwen4's prompts of 34 to 556 tokens run at 37–109 tokens/s with the RK3588's NPU and a document of 19,750 tokens at 99; with drafts from the model's own MTP block and its dense rows in 6 bits it decodes at 14.4 tokens/s on a Russian question and at 19.1 on code, where llama.cpp reaches 5.0 on the four A76. · Qwen4-35B-A3B и Qwen3.6-35B-A3B, смеси экспертов с Gated DeltaNet, на AArch64 из своих GGUF ([Qwen4](aarch64/README.ru.md#qwen4-35b-a3b-гиперсвязи-и-таблицы-n-грамм), [Qwen3.6](aarch64/README.ru.md#qwen36-35b-a3b-gated-deltanet)): на плате CM3588 (32 ГБ) промпты Qwen4 от 34 до 556 токенов идут с NPU RK3588 со скоростью 37–109 токенов/с, а документ в 19 750 токенов — 99; с черновиками собственного блока MTP модели и плотными строками в 6 битах генерация — 14,4 токена/с на русском вопросе и 19,1 на коде, а у llama.cpp на четырёх A76 — до 5,0. · 采用 Gated DeltaNet 的混合专家模型 Qwen4-35B-A3B 和 Qwen3.6-35B-A3B 可直接使用各自的 GGUF 在 AArch64 上运行（[Qwen4](aarch64/README.zh-CN.md#qwen4-35b-a3b-超连接与-n-gram-表)、[Qwen3.6](aarch64/README.zh-CN.md#qwen36-35b-a3b-与-gated-deltanet)）：在 CM3588（32 GB）上借助 RK3588 的 NPU，Qwen4 的 34 到 556 个 token 的提示词为每秒 37–109 个 token，19,750 个 token 的文档为每秒 99 个；使用模型自带 MTP 块的草稿且稠密行用 6 位时，俄语问题每秒生成 14.4 个 token，代码 19.1 个，而 llama.cpp 在四个 A76 上最高为 5.0 个。

Qwen3-30B-A3B, a mixture of experts, [on AArch64](aarch64/README.md#qwen3-30b-a3b-a-mixture-of-experts) from its Q4_K_M GGUF: on the CM3588 the prompt runs at 51–54 tokens/s with the RK3588's NPU, 2.8–3.0 times as fast as Ollama, and decode at up to 10.1 tokens/s. · Qwen3-30B-A3B со смесью экспертов [на AArch64](aarch64/README.ru.md#qwen3-30b-a3b-смесь-экспертов) из своего GGUF Q4_K_M: на плате CM3588 с NPU RK3588 промпт идёт со скоростью 51–54 токена/с, в 2,8–3,0 раза быстрее Ollama, генерация — до 10,1 токена/с. · 混合专家模型 Qwen3-30B-A3B 可直接使用其 Q4_K_M GGUF 在 [AArch64](aarch64/README.zh-CN.md#qwen3-30b-a3b-混合专家模型) 上运行：在 CM3588 上借助 RK3588 的 NPU，提示词速度为每秒 51–54 个 token，是 Ollama 的 2.8–3.0 倍，生成最高每秒 10.1 个 token。

An f16 K and V cache with `--kv f16` [on Ivy Bridge](ivybridge/README.md#f16-k-and-v-cache) and [on AArch64](aarch64/README.md#f16-k-and-v-cache): half the cache memory and faster decode on long contexts (45–61% after 4000–8000 tokens on the Xeon, about 25% after 1732 on four A76 or four A55; one A76 stays 4% slower); f32 stays the default. · Кэш K и V в f16 по флагу `--kv f16` [на Ivy Bridge](ivybridge/README.ru.md#кэш-k-и-v-в-f16) и [на AArch64](aarch64/README.ru.md#кэш-k-и-v-в-f16): вдвое меньше памяти под кэш и более быстрая генерация на длинных контекстах (на 45–61% после 4000–8000 токенов на Xeon, примерно на 25% после 1732 на четырёх A76 или четырёх A55; один A76 медленнее на 4%); по умолчанию остаётся f32. · 通过 `--kv f16` 使用 f16 的 K 与 V 缓存，[Ivy Bridge](ivybridge/README.zh-CN.md#f16-的-k-与-v-缓存) 和 [AArch64](aarch64/README.zh-CN.md#f16-的-k-与-v-缓存) 均支持：缓存内存减半，长上下文生成更快（Xeon 上 4000–8000 个 token 之后快 45–61%，四个 A76 或四个 A55 上 1732 个之后快约 25%；单个 A76 慢 4%）；默认仍为 f32。

[The tokenizer gives the IDs of the Hugging Face tokenizer](ivybridge/README.md#tokenizer) for Qwen3 and LFM2-700M on x86-64 and AArch64: added tokens, the NFC normalizer of Qwen3 and the pre-tokenizer split of `tokenizer.json` before BPE. · [Токенизатор выдаёт те же ID, что токенизатор Hugging Face](ivybridge/README.ru.md#токенизатор), для Qwen3 и LFM2-700M на x86-64 и AArch64: добавленные токены, нормализация NFC у Qwen3 и нарезка из `tokenizer.json` перед BPE. · [分词器给出与 Hugging Face 分词器相同的 ID](ivybridge/README.zh-CN.md#分词器)，适用于 x86-64 和 AArch64 上的 Qwen3 与 LFM2-700M：在 BPE 之前处理添加的 token、Qwen3 的 NFC 规范化和 `tokenizer.json` 的预分词。

**Three complete LLM projects written in 100% pure x86-64 NASM assembly.**
Zero C, zero C++, zero Rust, zero libc, zero libm, zero runtime dependencies.

Assembled directly with `nasm` and linked with `ld`. Every math kernel (`expf`, `sincosf`, `RMSNorm`, `RoPE`, `SiLU`, `Softmax`), AVX2+FMA+F16C GEMM/GEMV engine, BPE tokenizer, `clone()`/`futex()` thread pool, bare-metal SMP kernel, analytical backward pass, AdamW optimizer, and live Unicode Braille TUI is hand-written x86-64 assembly (`17,252` lines total across all three projects).

## The Trilogy

| Project | Binary | Size | Deps | Key Numbers |
|---|---|---:|---:|---|
| **[01-qwen3-inference/](01-qwen3-inference/)** | `build/asm-llm` | **14,712 B** *(14,008 B `FAST_Q8=0`)* | **0** | Static Linux ELF running `Qwen/Qwen3-0.6B` (Q8_0, built-in BPE tokenizer, GQA + QK-Norm + RoPE + SwiGLU, single-shot & `--chat` multi-turn KV-cache REPL). **`FAST_Q8=1` (default):** **126.8 tok/s** decode at 40T (**20.7 tok/s** at 1T), **+18% to +36% faster than `llama.cpp` CPU (`Q8_0`) across 1..40T**, **`0.99965`** cosine & **64/64** exact greedy tokens vs PyTorch FP32. |
| **[02-baremetal-os/](02-baremetal-os/)** | `build/asm-llm-os.elf` | **24,252 B** *(23,612 B `FAST_Q8=0`)* | **0** | Bootable bare-metal `Qwen3-0.6B` OS with no Linux or Windows. Multiboot 1 -> Long Mode -> AVX2/FMA/F16C -> ACPI/APIC SMP -> VGA + PS/2 + COM1 multi-turn KV-cache chat (`/clear`, `/think`, `/bench`). **74–94 ms** boot, **134.9 tok/s** KVM EPYC (**23.7 tok/s** 1 vCPU, **136.6 tok/s** peak), **55.4 tok/s** live on Proxmox Xeon E5-2670 v3 with **0 GB** disk. |
| **[03-minigpt-train/](03-minigpt-train/)** | `build/asm-gpt-train` | **32,944 B** | **0** | From-scratch FP32 Mini-GPT trainer and sampler. Register-blocked `6x16` AVX2+FMA SGEMM, full analytical backward pass (**`1.0000000000`** cosine across all 21 gradient tensors vs PyTorch CPU), decoupled AdamW, **27,662 train tok/s**, live 80x24 Braille TUI, `val_loss 4.19 -> 1.51` on TinyShakespeare in 4 min. |

---

## Head-to-Head CPU Decode Benchmark: `llm.asm` vs `llama.cpp` (`Qwen3-0.6B Q8_0`)

Measured on the same machine (**AMD EPYC 7642**, 47C online, 256 MiB L3, DDR4, CPU-only `-ngl 0`), same model (`Qwen3-0.6B Q8_0`: `613.66 MiB` `.asmbin` v2 FP16-scale vs `604.15 MiB` GGUF `Q8_0`), `34` prompt tokens / `64` generated tokens, `3`-run average:

| Threads | `llm.asm` (`FAST_Q8=0`, FP32 act) | `llama.cpp` (`Q8_0`, `-ngl 0`) | **`llm.asm` (`FAST_Q8=1`, 14.7 KB)** | **vs `llama.cpp`** | **Bare-Metal OS KVM (`FAST_Q8=1`)** |
|---:|---:|---:|---:|---:|---:|
| **1** | 7.18 tok/s | 16.63 tok/s | **20.70 tok/s** | **1.24x (+24.5%)** | **23.67 tok/s** |
| **4** | 28.12 tok/s | 51.08 tok/s | **69.24 tok/s** | **1.36x (+35.6%)** | **78.89 tok/s** |
| **8** | 53.09 tok/s | 80.79 tok/s | **103.64 tok/s** | **1.28x (+28.3%)** | **118.08 tok/s** |
| **16** | 77.50 tok/s | 103.03 tok/s | **121.86 tok/s** | **1.18x (+18.3%)** | **134.94 tok/s** |
| **24** | 91.88 tok/s | 104.11 tok/s | **123.72 tok/s** | **1.19x (+18.8%)** | **132.90 tok/s** |
| **32** | 96.63 tok/s | 103.82 tok/s | **122.51 tok/s** | **1.18x (+18.0%)** | **133.75 tok/s** |
| **40** | 98.50 tok/s | 105.08 tok/s | **125.86 tok/s** *(peak 126.81)* | **1.20x (+19.8%)** | — |

*(Note: `llama.cpp` uses batched GEMM for prompt prefill `pp34`, whereas `llm.asm` runs token-by-token GEMV. For autoregressive decode `tg64`, `llm.asm` (`FAST_Q8=1`) combines INT8xINT8 AVX2 `vpmaddubsw`/`vpmaddwd`, `.asmbin` v2 FP16 block scales (`F16C vcvtph2ps`), monotonic next-row prefetch, contiguous head-major KV-cache, and parallel GQA attention — beating `llama.cpp` by +18%..+36% across 1..40 threads while producing bit-exact deterministic outputs across all thread counts. The bare-metal OS gains another ~10% from 2 MiB huge-page identity mapping.)*

---

## Live Output & Visual Proof

### Phase 2: Booting Qwen3-0.6B Directly on Bare Metal (QEMU KVM, 16 vCPUs)

![Bare-Metal Qwen3-0.6B OS VGA Console](assets/baremetal-vga.png)

### Phase 2: Running Live on a Proxmox VE VM (0 GB Disk, Intel Xeon E5-2670 v3, 12 Cores)

![Running on Real Proxmox VE VM (0 GB Disk, Intel Xeon KVM)](assets/proxmox-vm250-vga.png)

### Phase 3: Pure-Assembly Live 80x24 UTF-8 Braille TUI (`build/asm-gpt-train`)

```text
╭──────────────────────────────────────────────────────────────────────────────╮
│ asm-gpt-train │ 100% Pure x86-64 Assembly (Zero libc, AVX2+FMA)              │
│ L=6 D=192 H=6 FF=512 V=65 │ params=2681664 │ B=16 T=128 │ threads=20         │
├──────────────────────────────────────────────────────────────────────────────┤
│ Loss Curve (0..400)    ⣿⣿⣿ train   ◆ val    best_val=1.8399                  │
│ 4.34 ┤◆   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │⡇                                                                      │
│ 3.61 ┤⢱   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │ ⢱                                                                     │
│ 2.87 ┤· ⠣⣀·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │    ⠑⠢⠤⣀◆                                                              │
│ 2.14 ┤·   ·   ·⠉⠉⠑⠒⠒⠢⠤⠤◆⠤⣀⣀⣀⡀⣀⣀◆  ·   · ◆ ·   ·   ·   ·   ·   ·   ·   ·   ·  │
│      │                      ⠈  ⠉⠉⠉⠊⠉⠊⠒⠊⠒⠊⠒⠔⠒⠢⠤⠤⠔⠢◆⠤⠤⠤⢄⣀⣀⢄◆⣀⣀⣀⣀⡀⣀⣀⢀◆⡀ ⡀⢀   ⣀◆ │
│ 1.40 ┤·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ·   ⠈  ⠁⠁⠈⠉⠈⠁⠉⠉⠉·⠈ │
│      └step 0 ───────────────────────── 200 ────────────────────────── 400    │
├──────────────────────────────────────────────────────────────────────────────┤
│ Step 400/400 [████████████████████████████] 100% │ elapsed 35.2s             │
│ loss=1.6604  val=1.8399  best=1.8399  gnorm=0.53  lr=0.000200  25470 tok/s   │
├─ Live Sample (step 400) ─────────────────────────────────────────────────────┤
│ ROMEO:                                                                       │
│ Nay, to lond, in if as my kears, some with death.                            │
│                                                                              │
│ DUKE VINCENTIO:                                                              │
╰──────────────────────────────────────────────────────────────────────────────╯
```

---

## Quick Start

Clone the repo and build everything with `make all`:

```bash
git clone https://github.com/alesha-pro/llm.asm.git
cd llm.asm
make all
```

### 1. Run Qwen3-0.6B Inference in 14 KB (`01-qwen3-inference/`)

```bash
# Export compact .asmbin v2 (FP16 block scales, 613.66 MiB; or --scale-dtype fp32 for legacy v1)
python3 scripts/export_weights.py --model-dir models/qwen3-0.6b-bf16 --out models/qwen3-0.6b-q8_0.asmbin --scale-dtype fp16
# Build with FAST_Q8=1 (default: INT8xINT8 AVX2 + parallel GQA) or FAST_Q8=0 (exact FP32 activations)
make inference FAST_Q8=1
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin -p "Explain how a CPU cache works in 3 concise sentences." -n 128 -t 16
# Or start an interactive multi-turn chat preserving the KV-cache across turns:
./build/asm-llm -m models/qwen3-0.6b-q8_0.asmbin --chat -t 16
```

Full step-by-step setup, model download, CLI flags, and benchmarks: **[01-qwen3-inference/README.md](01-qwen3-inference/README.md)**.

### 2. Boot Bare-Metal Qwen3-0.6B OS in 24 KB (`02-baremetal-os/`)

```bash
make os FAST_Q8=1
make os-run MODEL=models/qwen3-0.6b-q8_0.asmbin SMP=16
# Or build a bootable BIOS+UEFI ISO for QEMU / Proxmox VE:
make os-iso MODEL=models/qwen3-0.6b-q8_0.asmbin
```

Full QEMU KVM, bootable ISO, and 0 GB disk Proxmox VE deployment guide: **[02-baremetal-os/README.md](02-baremetal-os/README.md)**.

### 3. Train Mini-GPT from Scratch in 32 KB (`03-minigpt-train/`)

Zero Python required to train or run inference:

```bash
mkdir -p data checkpoints && curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt
make train
./build/asm-gpt-train --data data/tinyshakespeare.txt --steps 400 --seq 128 -t 16 --save checkpoints/shakespeare.ckpt
```

Full training, live Braille TUI, checkpoint chat loop, and PyTorch gradient check guide: **[03-minigpt-train/README.md](03-minigpt-train/README.md)**.

---

## Repository Layout

```text
llm.asm/
├── LICENSE                        # MIT License
├── Makefile                       # Single build file: inference, os, os-iso, train, all, check
├── README.md                      # You are here
├── assets/
│   ├── baremetal-vga.png          # QEMU KVM 80x25 VGA text-mode capture (EPYC 7642, 16 cores)
│   └── proxmox-vm250-vga.png      # Real Proxmox VE 0 GB disk VM capture (Xeon E5-2670 v3, 12 cores)
├── shared/                        # Pure x86-64 NASM core reused across phases (3,857 lines)
│   ├── constants.inc              # Linux syscalls, .asmbin v1/v2 header, runtime context offsets
│   ├── syscalls.asm               # Raw Linux syscalls + string/number formatting helpers
│   ├── math.asm                   # AVX2/SSE2 expf, sincosf, FP64 RoPE, RMSNorm, Softmax, SiLU, argmax, top-p
│   ├── matmul.asm                 # FAST_Q8=1 INT8xINT8 AVX2+F16C & FAST_Q8=0 Q8_0xFP32 matmul, dequant, dot, saxpy
│   ├── threads.asm                # Zero-libc Linux clone() + hybrid spin/futex thread pool (matmul + GQA attn)
│   ├── tokenizer.asm              # Fibonacci-hashed BPE encoder, UTF-8 decoder, Qwen3 chat template
│   └── transformer.asm            # Full 28-layer Qwen3 forward pass (v1/v2 auto-detect, contiguous KV, parallel GQA)
├── 01-qwen3-inference/            # Phase 1: 14 KB static Linux ELF inference engine + --chat (1,251 lines)
│   ├── README.md
│   ├── main.asm
│   └── test_math.asm
├── 02-baremetal-os/               # Phase 2: 24 KB bare-metal bootable LLM OS (4,167 lines)
│   ├── README.md
│   ├── boot.asm                   # Multiboot 1 -> 4-level paging -> Long Mode -> AVX2/FMA -> IDT
│   ├── drivers.asm                # COM1 115200, 80x25 Color VGA, PS/2 keyboard, PIT+RDTSC, ACPI poweroff
│   ├── kernel.asm                 # Kernel entrypoint, CPUID banner, cmdline parser, multi-turn chat REPL
│   ├── linker.ld                  # Bare-metal linker script at 0x00100000
│   ├── os_constants.inc           # Hardware, Multiboot 1, Local APIC, and SMP constants
│   ├── runtime.asm                # Multiboot mmap bump allocator + bare-metal formatting runtime
│   └── smp.asm                    # ACPI MADT + 16->32->64 AP trampoline + INIT-SIPI-SIPI spin-barrier
├── 03-minigpt-train/              # Phase 3: 32 KB Mini-GPT trainer + inference engine (7,977 lines)
│   ├── README.md
│   ├── train_constants.inc        # Training context offsets, SGEMM flags, .gptckpt format
│   ├── sgemm.asm                  # Thread pool + register-blocked 6x16 AVX2+FMA FP32 SGEMM (NN/TN/NT)
│   ├── kernels.asm                # Forward/backward RMSNorm, RoPE, Causal MHA, SwiGLU, CE, AdamW, PRNG
│   ├── model.asm                  # Arena layout, deterministic init, full fwd/bwd pass, sampler
│   ├── tui.asm                    # ioctl(TCGETS) TTY detect + flicker-free 80x24 ANSI/Braille TUI
│   └── main.asm                   # CLI, auto char-vocab, 90/10 split, .gptckpt I/O, train/sample loop
└── scripts/
    ├── export_weights.py          # Offline HuggingFace Qwen3-0.6B -> .asmbin (Q8_0) converter
    ├── mkiso.sh                   # Bootable BIOS+UEFI hybrid GRUB Multiboot 1 ISO builder
    ├── test_math.py               # Automated SIMD & math kernel unit test driver
    ├── verify_ref.py              # Independent NumPy Q8_0 + PyTorch FP32 parity harness
    ├── verify_os.py               # Phase 2 parity, SMP determinism, KVM benchmark & VGA capture suite
    └── verify_train_ref.py        # Phase 3 per-tensor PyTorch CPU grad-check & AdamW trajectory suite
```

---

## System Requirements

- **CPU:** x86-64 with **AVX2 + FMA + F16C** (Intel Haswell / AMD Excavator or newer).
- **Build tools:** `nasm` and GNU `binutils` (`ld`, `objcopy`).
  ```bash
  sudo apt install nasm binutils
  ```
- **Phase 1 & 3 runtime:** Any Linux x86-64 kernel. Zero shared libraries (`readelf -d` reports no dynamic section).
- **Phase 2 runtime (optional):** `qemu-system-x86_64` with KVM, or any x86-64 hypervisor/bare-metal machine (Proxmox VE, VirtualBox, real hardware). Building bootable ISOs uses `grub-mkrescue` (`grub-pc-bin`, `grub-efi-amd64-bin`, `mtools`, `xorriso`).
- **Offline tooling (optional):** `python3` + `numpy` only for one-time `Qwen3-0.6B` `.asmbin` export and reference verification (`torch` + `transformers` only if running PyTorch parity checks).

---

## Architecture & Verification Summary

Every phase is built on the same engineering rules: no runtime libraries, deterministic parallel partitioning, and numerical verification against independent Python/PyTorch references.

- **Shared assembly core (`shared/`):** Phase 2 compiles the exact same `math.asm`, `matmul.asm`, `tokenizer.asm`, and `transformer.asm` with `-DBARE_METAL` (swapping Linux `mmap`/`clone`/`write` for physical Multiboot modules, APIC spin-barriers, and VGA+COM1 drivers). Phase 3 reuses `syscalls.asm` and `math.asm`.
- **Phase 1 verification:** All math/SIMD kernels pass unit tests within `1e-7..1e-6` (`init_rope_freqs` FP64 `< 5e-14`) for both `FAST_Q8=1` and `FAST_Q8=0` across v1 FP32 and v2 FP16 scale formats. `FAST_Q8=1` matches PyTorch FP32 `Qwen3-0.6B` with `cosine = 0.9996517` and **64/64 exact greedy tokens** (`FAST_Q8=0` matches the Python Q8_0 reference with `cosine = 1.000000000`). Bit-exact deterministic from `1T` to `40T`.
- **Phase 2 verification:** **100% token-exact and byte-for-byte identical** to Phase 1 across 5 test prompts (English, Russian UTF-8, arithmetic, `--think` mode), multi-turn KV-cache recall + `/clear`, and across `1..32` KVM vCPUs (`134.9 tok/s` at 16 vCPUs). Verified on both QEMU KVM (AMD EPYC 7642) and a real Proxmox VE VM (Intel Xeon E5-2670 v3, 0 GB disk, BIOS GRUB ISO).
- **Phase 3 verification:** Verified against PyTorch FP32 CPU on all **21 parameter tensors** (`worst max_abs_diff = 3.35e-8`, `min cosine_sim = 1.0000000000`), 10-step AdamW + cosine LR + grad-clip trajectory (`max_loss_diff = 4.77e-7`), and bit-exact determinism across `1T`, `8T`, and `16T`.

See each project's README for full tables, memory layouts, and reproduction steps:
- [01-qwen3-inference/README.md](01-qwen3-inference/README.md)
- [02-baremetal-os/README.md](02-baremetal-os/README.md)
- [03-minigpt-train/README.md](03-minigpt-train/README.md)

---

## License

MIT License. See [LICENSE](LICENSE).
