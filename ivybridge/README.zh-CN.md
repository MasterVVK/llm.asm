# llm.asm 的 Ivy Bridge 移植版（AVX + F16C，无需 AVX2/FMA）

[English](README.md) · [Русский](README.ru.md) · **简体中文**

本项目将 [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)（上游提交 `48feccb`）移植到不支持 AVX2 和 FMA 的 x86-64 处理器上。它只需要 AVX 和 F16C，因此可以在 Intel Ivy Bridge（2012 年）及更新的处理器上运行，包括至今仍常见于家庭实验室和 Proxmox 集群的至强 E5 v2 服务器。上游版本要求 AVX2 + FMA（Haswell 或更新），在这些机器上会以 `Illegal instruction`（Linux）或 `[FATAL] CPU lacks AVX2+FMA`（裸机操作系统）退出。

上游的两个程序都已移植：Linux 推理引擎（`build/asm-llm`，52,528 字节）和可引导的裸机操作系统（`build/asm-llm-os.elf`，62,680 字节）。

## 改动内容

- `shared/matmul.asm`：INT8×INT8 内核（`FAST_Q8=1`）改用 128 位整数 SIMD 指令（`vpsignb`、`vpmaddubsw`、`vpmaddwd`）。每个 32 字节的块拆成两个 16 字节的半块处理，两半的 int32 和先精确相加，再一次性转换为浮点数。激活向量的 |x| 在每次矩阵乘法中只计算一次，而不是每一行权重都计算一次。FMA 改为 `vmulps` + `vaddps`。int32→int8 打包和嵌入反量化都在 128 位半块上完成。
- `shared/math.asm`：FMA 改为乘法加加法（宏 `MADD213SD` / `MADD213PS`）；`expf` 中的 2^k 在 128 位半块上构造；`argmax` 以浮点数保存索引；以寄存器为源操作数的 `vbroadcastss` 由宏 `BCAST_SS` 代替。
- `02-baremetal-os/boot.asm`、`kernel.asm`：CPUID 检查改为要求 XSAVE + AVX + F16C，并更新了启动横幅和错误信息。
- `FAST_Q8=0`（FP32 激活）未移植，构建时会以 `%error` 停止。
- 已用反汇编器检查：两个二进制文件中没有任何 AVX2 或 FMA 指令，也没有传统（非 VEX 编码）SSE 指令，因此不存在 AVX–SSE 切换惩罚。

## 正确性

- 在上游基准提示词上，用 `qemu-x86_64 -cpu max` 模拟运行的上游 AVX2 版本与本移植版**生成的 64 个贪心解码 token 完全一致（64/64）**，输出文本逐字节相同。预填充后 logits 的余弦相似度为 0.99970：不使用 FMA 时舍入方式不同，少数激活的量化结果会发生变化。上游自身相对其 FP32 参考实现为 0.99965。见 `results/parity-*`。
- 上游单元测试（`python3 scripts/test_math.py build/test_math`）全部通过，各项误差均不高于上游 README 中的数值。
- `ivybridge/test_matmul_k.py` 在模型实际尺寸下测试每次处理 4 个块的主循环；上游测试只用 K = 64，只覆盖尾部分支。在 K = 1024 / 2048 / 3072、FP32 与 FP16 两种缩放因子下，相对精确 Q8_0×Q8_0 参考结果的最大相对误差为 4e-8…1.4e-7。激活量化本身带来约 1e-2 的误差。
- 1 线程与 4 线程的输出逐位一致。

## 测试结果

硬件：一台 Proxmox VE 8.4 主机，2 颗至强 E5-2696 v2（Ivy Bridge-EP，每颗 12 核），内存为 DDR3-1600。Linux 数据来自该主机上一台 32 vCPU 的 Ubuntu 22.04 KVM 虚拟机。模型：Qwen3-0.6B Q8_0（asm-llm 使用 `.asmbin` v2，llama.cpp 使用官方 `Qwen3-0.6B-Q8_0.gguf`）。与上游表格相同：提示词 34 个 token，生成 64 个 token。llama.cpp：官方发布版 b12810（`ca123ba76`，CPU 后端 `ivybridge`），`llama-bench -ngl 0`，flash attention 为 `auto`（即开启，比关闭时更快）。数值范围来自两轮测试，每轮 3 次（`results/linux-vm-run*.csv`），单位为 token/秒：

| 线程数 | 生成：本移植版 | 生成：llama.cpp | 提升 | 预填充：本移植版 | 预填充：llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.9 | 7.6–8.1 | +36…44% | 14.5 | 20.9–21.9 |
| 4 | 33.7–33.9 | 25.7–26.0 | +31% | 44.3–44.6 | 72–73 |
| 8 | 47.7–49.9 | 39.1–40.0 | +22…25% | 61.5–62.1 | 143–146 |
| 16 | 51.4–54.4 | 39.9–40.9 | +29…33% | 65–69 | 200–223 |
| 24 | 49.5 | 32.2 | +54% | 63.1 | 249 |

此表中的预填充为逐个 token 处理，即移植版最初的测量结果；当前数据见[“批量预填充”](#批量预填充)一节。

同一主机上无磁盘 Proxmox 虚拟机中的裸机操作系统（`results/proxmox-os-vm250.txt`）：内核启动耗时 170–180 毫秒，虚拟机启动 8 秒后出现提示符。在同一提示词下，其生成速度比 Linux 版本快：1 核快 24%，4 核快 12%，8 核快 4%，12 核快 5%；12 核时达到 55.4 token/秒。

## 批量预填充

提示词按每批最多 16 个 token 处理（`--batch n`，默认 16；`--batch 1` 为逐个 token）。每批使用“1 行 × 2 个 token”的寄存器分块内核：两个 token 共用每个 32 字节块的 |w|，每个 token 计算 x·sign(w)，因此 `vpmaddubsw(|w|, x·sign(w))` 得到的 int16 和与单 token 内核完全相同。浮点部分在 256 位寄存器中计算，每个 128 位半部分对应一个 token，所用的 IEEE 运算与单 token 内核相同。无论批大小和线程数如何，KV 缓存和 logits 都与逐 token 预填充逐位一致。线程通过原子计数器领取每块 16 行的任务，而不是使用预先划分的固定区间；当 vCPU 共用物理核心时，这样更快。

单独测试内核，数据位于 L1（`ivybridge/kbench.asm`）：每行、每个 token、每个 32 值块需要 6.0–6.4 个周期，之前为 8.4–8.9。

每批的注意力在每层只作为一个线程池任务派发，而不是每个 token 派发一次：每个任务块是同一个 kv 头的两个 query 头，处理本批中最多 8 个 token 组成的一组，因此每次加载 K 和 V 都同时服务两个头和组内所有 token（[长上下文](#长上下文)）。分数计算保留单 token 点积的四个累加器和归约顺序，对 V 的求和也保持位置顺序；两个头的每个 32 值输出块在一段位置上都保留在寄存器中，而不是每个位置都从内存读写一次输出。logits 仍然逐位一致。

在矩阵乘法批次之间，残差加法、RMSNorm 和激活量化作为线程池任务执行，每个任务块处理一个 token，注意力任务则直接量化自己的输出。QK 归一化、RoPE、写入 KV 缓存和 SwiGLU 直接在矩阵乘法批次内部执行，处理的是核心刚刚算出的行：Q/K/V 的任务块是半个头，完成某个头第二半的任务块负责执行该头的这些步骤；gate/up 的任务块是 32 行 gate 加上对应的 32 行 up，随后执行 SwiGLU，并把这 32 个值的 Q8_0 块写入第二个激活缓冲区，因为其他任务块仍在读取第一个缓冲区。每个步骤执行的都是单 token 代码，因此 logits 仍然逐位一致。在投影的任务块内部做残差加法的方案更慢，未被采用（`results/prefill-fused.txt`）。

预填充速度，Qwen3-0.6B，token/秒（各 5 次；llama.cpp b12810，`llama-bench -p 34,227`，3 次重复的均值 ± 标准差；`results/prefill-tiles.txt`、`results/prefill-attention.txt`、`results/prefill-steps.txt`、`results/prefill-fused.txt`）：

| 线程数 | 34 个 token：本移植版 | 34 个 token：llama.cpp | 227 个 token：本移植版 | 227 个 token：llama.cpp |
|---:|---:|---:|---:|---:|
| 1 | 26.5–27.5 | 21.6 | 28.2–29.7 | 21.0 |
| 4 | 97–101 | 75 | 99–104 | 75.5 |
| 8 | 177–185 | 124 ± 19 | 188–195 | 145 |
| 16 | 230–252 | 248 ± 19 | 302–318 | 240 |

与上一版交替运行对比（5 次的中位数），把这些步骤放进矩阵乘法批次内部后，34 个 token 的提示词在 4–16 线程提升 5–22%（16 线程从 205 提高到 249 token/秒），227 个 token 的提示词提升 0.5–5%（16 线程从 301 提高到 316）；单线程以及 Qwen3-1.7B / 4B 的差异在 ±1.3% 以内。在此之前，把逐 token 步骤交给线程池在 8–16 线程提升了 5–16%，批量注意力在 227 个 token 的提示词上提升了 3–8%。第一版批量预填充（每次处理一行和一个 token，线程使用固定区间，每批 8 个 token）在 227 个 token 的提示词上，1 / 4 / 8 / 16 线程分别为 20 / 70 / 125–130 / 141–183 token/秒。

短提示词在 16 线程下，本移植版现在与 llama.cpp 持平（249 对 248 ± 19 token/秒）。

可引导操作系统也使用相同的批次（内核命令行 `batch=n`，默认 16；`batch=1` 为逐 token）：它的线程池用同样的原子计数器分发批次中的任务。在同一主机上 8 个 vCPU 的 KVM 客户机中，`/bench` 和两轮对话的提示词（20–35 个 token）预填充速度提升：Qwen3-0.6B 从 68–70 提高到 180–197 token/秒，LFM2-700M 从 51 提高到 142–152 token/秒。提示词和生成的 token ID 与逐 token 处理完全相同，延续 KV 缓存的第二轮对话也是如此（`results/os-batched-prefill.txt`、`ivybridge/qemu_check.py`）。

## 更大的 Qwen3 模型

同一个引擎可以运行 Qwen3-1.7B 和 Qwen3-4B；`scripts/export_weights.py` 现在支持分片存储的模型。同一台主机上的生成速度（token/秒），3 次测量取中位数，llama.cpp b12810 使用官方 Q8_0 GGUF：

| 模型 | 线程数 | 本移植版 | llama.cpp | 提升 |
|---|---:|---:|---:|---:|
| 1.7B | 1 | 4.7 | 2.8 | +69% |
| 1.7B | 4 | 13.6 | 10.0 | +36% |
| 1.7B | 8 | 19.0 | 15.7 | +21% |
| 1.7B | 16 | 19.0 | 17.0 | +12% |
| 4B | 4 | 5.7 | 4.6 | +24% |
| 4B | 8 | 8.4 | 7.3 | +16% |
| 4B | 16 | 8.8 | 7.8 | +13% |

227 个 token 提示词的批量预填充速度，token/秒（本移植版取 3 次的中位数；llama.cpp 为 `llama-bench -p 227` 3 次的均值；`results/prefill-tiles.txt`、`results/prefill-attention.txt`、`results/prefill-steps.txt`、`results/prefill-fused.txt`）：

| 模型 | 线程数 | 本移植版 | llama.cpp | 提升 |
|---|---:|---:|---:|---:|
| 1.7B | 4 | 36.3 | 26.0 | +40% |
| 1.7B | 8 | 69.8 | 48.8 | +43% |
| 1.7B | 16 | 124.1 | 71.5 | +74% |
| 4B | 4 | 14.1 | 10.2 | +38% |
| 4B | 8 | 28.0 | 19.7 | +42% |
| 4B | 16 | 50.9 | 33.1 | +54% |

`--hugepages` 会把权重复制到 2 MiB 透明大页中：1.7B 和 4B 在 4 线程时提升 8%，8–16 线程时没有提升，因此默认关闭。

## LFM2-700M

本移植版还能运行一个特定的 [LiquidAI/LFM2-700M 检查点](LFM2.md)（英文说明）：十个短卷积层和六个注意力层。提示词同样按批处理，logits 与逐 token 预填充逐位一致。注意力在预填充和生成中都以一个 kv 头的三个 query 头为一个任务（`attn_tri_item`，[长上下文](#长上下文)）；下表是在此之前测得的，当时批量预填充中的注意力逐 token 计算。同一台主机上的 Linux 版本，单位为 token/秒，llama.cpp b12810 使用官方 Q8_0 GGUF（`results/lfm2-prefill.txt`）：

| 线程数 | 预填充 232 个 token：本移植版 | llama.cpp | 生成：本移植版 | llama.cpp |
|---:|---:|---:|---:|---:|
| 1 | 21.2 | 16.2 | 10.6 | 6.6 |
| 4 | 77.9 | 58.9 | 34.2 | 25.8 |
| 8 | 154.1 | 113.1 | 45.9 | 37.4 |
| 16 | 272.0 | 195.6 | 49.1 | 39.2 |

## 长上下文

K 和 V 缓存以 f32 存储每一行：在 1732 个位置时，Qwen3-0.6B 每生成一个 token，除了 633 MB 权重之外还要读取 397 MB 的这些行。生成阶段每个线程池任务只处理一个 query 头（`gqa_attn_range`），每行 K 调用一次点积，每行 V 调用一次 axpy，因此同一 kv 头的两个 query 头会把它的行读两遍。预填充中注意力任务的一个块是同一 token 的两个 query 头：它读取该 kv 头的全部 K 和 V 行，而它的四个 32 输出块又各自重新遍历全部 V 行，因此在长提示词上每个块都要从 L3 或内存取这些行，V 行要取四次。在 4 线程上，1732 个 token 上下文之后的生成速度只有 25 个 token 之后的一半。

现在注意力任务的一项是同一 kv 头的全部 query 头，处理本批中最多 8 个 token 组成的一组（`ATT_GRP`），生成则是只有一个 token 的组。各行按每 32 个位置一段来遍历：先在该段 K 行位于 L1 时计算组内每个 token 在这一段上的分数；softmax 之后，再计算组内每个 token 在这一段上对 V 的求和，各头的输出块依次处理，段与段之间的结果保存在输出中。这样 K 和 V 行每组只从内存读取一次，而不是每个 token、每个 query 头各读一次（Qwen3-4B 的每个 kv 头有四个 query 头，每对头读取一次）。组内第一个 token 还会提前一段请求 V 行中相同的缓存行（软件预取）：生成提升 2–6%；若组内每个 token 都这样做，预填充会慢 2%。LFM2-700M 的每个 kv 头有三个 64 维的 query 头，也使用同样的代码（`attn_tri_item`）；此前它批量预填充中的注意力是逐 token 计算的。分数和求和按单头代码的运算和顺序执行，因此 logits 逐位一致：逐 token 以及每批 1–16 个 token、1–16 线程、Qwen3-0.6B、1.7B、4B 和 LFM2-700M 都是如此；可引导系统给出相同的 ID（`results/long-context.txt`）。每组 4 或 8 个 token 效果最好；每组 16 个时一层只有 8 项任务，16 个线程中有一半空闲。

Qwen3-0.6B，单位为 token/秒：在 25、227、872 和 1732 个 token 的提示词之后生成 64 个 token，`-c 2048`，改动前后交替运行（3 次的中位数）；随后运行 llama.cpp b12810，使用默认设置（启用 flash attention，K 和 V 为 f16；`llama-bench -n 64 -d 0,250,900,1760` 和 `-p 227,872,1732`）：

| 线程数 | 上下文 | 生成：改动前 | 改动后 | llama.cpp | 预填充：改动前 | 改动后 | llama.cpp |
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

短上下文没有变化。表中 4 线程、25 个 token 一行取每个版本交替运行 6 次的中位数（3 次运行得到 34.5 → 31.8，在单次运行的波动范围内）；在这些 6 次运行的检查中，在 25 和 34 个 token 的提示词之后，4 线程生成速度分别从 33.0 变为 33.9、从 32.5 变为 33.9 token/秒，单线程保持 10.9；16 线程下 34 个 token 提示词的预填充改动前为 241–278 token/秒，改动后为 238–275；LFM2-700M 在 22 个 token 之后的 4 线程生成从 31.5 变为 33.2。

LFM2-700M 只有 16 层中的 6 层有注意力，而且行较小（1800 个位置时每个 token 44 MB）。在 1800 个 token 之后，它的预填充在 4 / 8 / 16 线程上分别从 72.4 / 141 / 247 提高到 76.8 / 150 / 270 token/秒（llama.cpp 为 54.7 / 104.7 / 178.9），生成分别从 27.4 / 39.6 / 43.9 提高到 30.3 / 42.1 / 45.4（llama.cpp 为 18.8 / 32.7 / 38.1）。

Qwen3 的上下文为 `-c` 个 token，默认 2048，上限是模型文件头中的 `max_seq_len`：`scripts/export_weights.py` 默认写入 4096；使用 `--max-seq-len 40960`（Qwen3 本身的上下文长度）导出时，只有这个字段不同。一个提示词最多 8192 个 token。在本仓库英文文档的前 512、2048、4000、6000 和 8192 个 token 之后，logits 与 FP32 的 Qwen3-0.6B（transformers，相同的 token ID）的接近程度与短提示词时相同：余弦相似度 0.9993–0.9999，概率最高的 token 相同，前五个也相同；AArch64 版本在 4000 和 8192 个 token 之后为 0.9998 和 0.9993（`results/long-context.txt`）。在这段文本的 4000 和 8000 个 token 之后的速度，单位 token/秒（2 次运行的平均值，生成 64 个 token，`-c 8272`；llama.cpp 为 `llama-bench -n 64 -d 4000,8000` 和 `-p 4000,8000`）：

| 线程数 | 上下文 | 生成 | llama.cpp | 预填充 | llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 4 | 4000 | **13.3** | 4.7 | **60.7** | 49.1 |
| 4 | 8000 | **8.5** | 2.8 | **42.1** | 34.8 |
| 8 | 4000 | **21.4** | 10.4 | **116.6** | 91.7 |
| 8 | 8000 | **13.6** | 4.3 | **79.6** | 69.0 |
| 16 | 4000 | **21.1** | 12.9 | **192.9** | 154.1 |
| 16 | 8000 | **12.5** | 7.6 | **128.8** | 115.6 |

在 8000 个 token 之后，每生成一个 token 要读取 1.8 GB 的 K 和 V 行以及 0.63 GB 权重：8 线程时约 33 GB/s，与短提示词之后的生成在 16 线程时读取权重的速率相同，因此这里 16 线程没有额外收益。llama.cpp 只读取一半的字节（K 和 V 为 f16），生成仍慢 1.6–3.2 倍；预填充本移植快 11–27%。

## 分词器

现在分词器在 BPE 前后的处理与模型在 Hugging Face 中的分词器一致（`shared/tokenizer.asm`；AArch64 版本使用相同算法）。首先从文本中取出添加的 token，例如 `<|im_end|>`、`<think>` 或 LFM2 的 `python` token。其余文本按 `tokenizer.json` 中的预分词规则切成片段：带前导空格的单词、数字（Qwen3 每次一位，LFM2 最多三位）、标点和连续的空白字符。每个片段单独做 BPE。上游对整段文本做 BPE，合并会跨越这些边界：在 `x  y` 中两个空格合成一个 token，而不是把第二个空格留给后面的单词；长数字的各位会跨组合并；`python3` 得不到添加的 token。该规则一次正向扫描即可判定，不需要正则引擎。它所需的 Unicode 类别（字母、数字、空白）来自一张 3.4 KB 的表 `shared/unicode_table.inc`，由 `scripts/gen_unicode_table.py` 生成；该表在每个码位上都与 tokenizers 库的类别一致。

测试语料共 5,835 段文本：本仓库英文、俄文和中文的文档与源码段落，由字母、数字、空白、标点、组合附加符号、汉字和表情符号组成的随机字符串，长数字，连续的空格和制表符，夹在文本中的添加 token，以及用于 Qwen3 的 NFC 规范化的文本（分解形式的段落、字母与组合附加符号的随机序列、韩文字母（jamo）、单一映射字符和组合排除字符；其中 1,456 段会被 NFC 改变）。对每段文本，引擎输出的 ID 都与 `Tokenizer.encode(text)` 相同，Qwen3 和 LFM2-700M 均如此，x86-64 和 AArch64 均如此（`tests/tokenizer_check.py`；`--tokenize` 输出提示词的 token ID 后退出）。在修改预分词之前，这一语料的第一版中，Qwen3 的 3,793 段里有 1,795 段、LFM2 的 3,883 段里有 2,080 段的 ID 不同。这里所有测量用的提示词分词结果与之前相同，因此 logits 不变。8 KB 的提示词现在约 10 毫秒即可完成分词，之前需要 0.45 秒。

Qwen3 的 `tokenizer.json` 使用 NFC 规范化，因此添加 token 之间的文本先按 UAX #15 规范化：规范分解（韩文音节按公式计算）、组合附加符号的规范排序、规范组合，一次扫描完成，扫描时只保留一个起始字符及其附加符号。所用数据与 tokenizers 库一致，而该库比 Python 的 Unicode 13 旧：Unicode 10–13 中的 59 个附加符号对它来说是起始字符，并且缺少一个分解（U+11938）。`scripts/gen_unicode_table.py` 直接从该库取得这些数据（组合类别取自它对附加符号的排序方式，分解取自展开结果与其 NFD 一致的条目，组合对取自其 NFC 能够组合的条目）：二进制中占 19.7 KB，另有 3.4 KB 的字符类别表。U+00C0 以下的文本跳过这一步，因为那里没有可分解或可组合的字符；LFM2 没有规范化步骤。

## 可引导系统的空闲状态

上游的操作系统在等待时让所有核心保持忙碌：工作核心在 `pause` 循环中查找下一个任务，引导核心轮询 COM1 和 PS/2 键盘，因此一个 8 vCPU 的客户机在提示符处会占用 8 个主机核心。现在，工作核心若 20 ms 没有任务（`IDLE_SPIN_US`），就把自己计入 `tp_sleepers` 并在 `hlt` 中休眠。引导核心发布任务后读取这个计数，若不为零，就向其他所有核心发送一个 IPI（`tp_wake_aps`）。它等待输入的方式相同：最后一次按键后轮询 20 ms，然后在 `hlt` 中休眠，直到 COM1 或键盘发出中断（现在由 I/O APIC 路由到引导核心），或 50 ms 后单次 LAPIC 定时器到期。8259 PIC 以及所有 I/O APIC 中除这两个之外的输入都被屏蔽，其他向量即使到来也只会让 `hlt` 提前结束；若 MADT 中没有 I/O APIC，则在核心停机时定时器仍在运行（ARAT）的情况下每毫秒触发一次，否则引导核心像以前一样轮询。在一次请求内部，任务之间只相隔几微秒，没有核心会休眠，因此 ID 不变（`results/os-idle.txt`）。

在一个本身运行于主要测量所用 KVM 客户机中的 KVM 客户机里，QEMU 在提示符处原先每个 vCPU 占用一个主机核心的 100%：8 vCPU 时 800%，16 vCPU 时 1600%；现在在 1、8 和 16 vCPU 时只占 0.5–0.7%（若仅靠每毫秒一次的定时器唤醒引导核心，8 vCPU 时为 19%）。通过 COM1 或 PS/2 键盘输入的命令响应速度与之前相同，生成速度也不变。核心休眠之后到来的请求要等它们醒来：在这个嵌套客户机中，8 vCPU 时为 8 ms，16 vCPU 时为 11 ms，因此在提示符处停留一秒后，`/bench` 的 25 个 token 提示词的预填充速度从 194 降到 183 token/秒，从 341 降到 297；持续自旋 2 s 的版本速度与之前相同。

## 局限

- 预填充（见上文）在 227 个 token 的提示词上，1–16 线程均快于 llama.cpp（16 线程时快 32%）；在 34 个 token 的提示词上，16 线程时与 llama.cpp 持平。
- 仅支持 Qwen3 稠密模型（已测试 0.6B、1.7B 和 4B）和一个特定的 [LiquidAI/LFM2-700M 检查点](LFM2.md)（英文说明），后者有自己的模型格式、上下文上限和测量结果。模型结构写死在代码中，Qwen3 的提示词最多 8192 个 token，上下文受导出文件的 `max_seq_len` 限制（默认 4096，见[长上下文](#长上下文)），不支持 GPU，也没有网络 API。
- 在 Linux 下，`-t` 不要超过空闲核心数。默认是 32 个线程，在繁忙的机器上吞吐量会下降一个数量级以上（上游 issue #9 和 #10）。
- FP16 块缩放因子需要 F16C，因此不支持 Sandy Bridge（至强 E5 v1）。

## 复现

```bash
make inference os test-math          # 需要 nasm 和 binutils
python3 scripts/test_math.py build/test_math
nasm -f elf64 -DFAST_Q8=1 -Ishared/ ivybridge/test_matmul_k.asm -o build/test_matmul_k.o
ld --gc-sections -s -z noexecstack build/test_matmul_k.o build/syscalls.o build/matmul.o -o build/test_matmul_k
python3 ivybridge/test_matmul_k.py build/test_matmul_k
nasm -f elf64 -DFAST_Q8=1 -Ishared/ ivybridge/kbench.asm -o build/kbench.o
ld --gc-sections -z noexecstack build/kbench.o build/matmul.o -o build/kbench
python3 ivybridge/kbench.py build/kbench   # 内核每行、每个 token、每个块的周期数
# 模型导出：见 01-qwen3-inference/README.md
python3 tests/tokenizer_check.py expect /path/to/Qwen3-0.6B/tokenizer.json build/tok-qwen3.json   # 需要 tokenizers 包
python3 tests/tokenizer_check.py run build/asm-llm models/qwen3-0.6b-q8_0.asmbin build/tok-qwen3.json -t 1 -c 16
ivybridge/bench.sh build/asm-llm models/qwen3-0.6b-q8_0.asmbin /path/to/llama-bench /path/to/Qwen3-0.6B-Q8_0.gguf "1 4 8 16" 3 out.csv
```

可引导 ISO：`make os-iso MODEL=models/qwen3-0.6b-q8_0.asmbin`（需要 `grub-pc-bin grub-efi-amd64-bin mtools xorriso`）。无磁盘、无网络的 Proxmox VE 虚拟机：

```bash
qm create 250 --name asm-llm-os --machine pc --bios seabios --cpu host --cores 8 \
  --memory 2048 --balloon 0 --vga std --serial0 socket \
  --sata0 local:iso/asm-llm-os.iso,media=cdrom --boot order=sata0 --ostype other --onboot 0
qm start 250 && python3 ivybridge/serial_bench.py 250 3; qm stop 250
```

请将 ISO 挂载为 `sata0`。按上游说明使用 `ide2` 时，GRUB 读取 614 MiB 的模型约需 64 秒；使用 `sata0` 约需 8 秒。`serial_bench.py` 在 Proxmox 主机上运行：它在虚拟机串口套接字上等待 `asm-llm>` 提示符，然后执行 `/bench`。

## 许可证

MIT，与上游相同。原始作品 © 2026 Alexey Fateev（[alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)）。
