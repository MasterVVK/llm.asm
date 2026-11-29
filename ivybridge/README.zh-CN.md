# llm.asm 的 Ivy Bridge 移植版（AVX + F16C，无需 AVX2/FMA）

[English](README.md) · [Русский](README.ru.md) · **简体中文**

本项目将 [alesha-pro/llm.asm](https://github.com/alesha-pro/llm.asm)（上游提交 `48feccb`）移植到不支持 AVX2 和 FMA 的 x86-64 处理器上。它只需要 AVX 和 F16C，因此可以在 Intel Ivy Bridge（2012 年）及更新的处理器上运行，包括至今仍常见于家庭实验室和 Proxmox 集群的至强 E5 v2 服务器。上游版本要求 AVX2 + FMA（Haswell 或更新），在这些机器上会以 `Illegal instruction`（Linux）或 `[FATAL] CPU lacks AVX2+FMA`（裸机操作系统）退出。

上游的两个程序都已移植：Linux 推理引擎（`build/asm-llm`，49,456 字节）和可引导的裸机操作系统（`build/asm-llm-os.elf`，58,456 字节）。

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

每批的注意力在每层只作为一个线程池任务派发，而不是每个 token 派发一次：每个任务块是同一 token 的两个 query 头，它们读取同一个 kv 头，因此每次加载 K 和 V 都同时服务两个头。分数计算保留单 token 点积的四个累加器和归约顺序；两个头的每个 32 值输出块在所有位置上都保留在寄存器中，而不是每个位置都从内存读写一次输出。同一对头的任务块连续排列，因此其 K 和 V 行在 token 之间一直留在核心的 L2 中。logits 仍然逐位一致。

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

本移植版还能运行一个特定的 [LiquidAI/LFM2-700M 检查点](LFM2.md)（英文说明）：十个短卷积层和六个注意力层。提示词同样按批处理，logits 与逐 token 预填充逐位一致。同一台主机上的 Linux 版本，单位为 token/秒，llama.cpp b12810 使用官方 Q8_0 GGUF（`results/lfm2-prefill.txt`）：

| 线程数 | 预填充 232 个 token：本移植版 | llama.cpp | 生成：本移植版 | llama.cpp |
|---:|---:|---:|---:|---:|
| 1 | 21.2 | 16.2 | 10.6 | 6.6 |
| 4 | 77.9 | 58.9 | 34.2 | 25.8 |
| 8 | 154.1 | 113.1 | 45.9 | 37.4 |
| 16 | 272.0 | 195.6 | 49.1 | 39.2 |

## 分词器

现在分词器在 BPE 前后的处理与模型在 Hugging Face 中的分词器一致（`shared/tokenizer.asm`；AArch64 版本使用相同算法）。首先从文本中取出添加的 token，例如 `<|im_end|>`、`<think>` 或 LFM2 的 `python` token。其余文本按 `tokenizer.json` 中的预分词规则切成片段：带前导空格的单词、数字（Qwen3 每次一位，LFM2 最多三位）、标点和连续的空白字符。每个片段单独做 BPE。上游对整段文本做 BPE，合并会跨越这些边界：在 `x  y` 中两个空格合成一个 token，而不是把第二个空格留给后面的单词；长数字的各位会跨组合并；`python3` 得不到添加的 token。该规则一次正向扫描即可判定，不需要正则引擎。它所需的 Unicode 类别（字母、数字、空白）来自一张 3.4 KB 的表 `shared/unicode_table.inc`，由 `scripts/gen_unicode_table.py` 生成；该表在每个码位上都与 tokenizers 库的类别一致。

测试语料共 5,835 段文本：本仓库英文、俄文和中文的文档与源码段落，由字母、数字、空白、标点、组合附加符号、汉字和表情符号组成的随机字符串，长数字，连续的空格和制表符，夹在文本中的添加 token，以及用于 Qwen3 的 NFC 规范化的文本（分解形式的段落、字母与组合附加符号的随机序列、韩文字母（jamo）、单一映射字符和组合排除字符；其中 1,456 段会被 NFC 改变）。对每段文本，引擎输出的 ID 都与 `Tokenizer.encode(text)` 相同，Qwen3 和 LFM2-700M 均如此，x86-64 和 AArch64 均如此（`tests/tokenizer_check.py`；`--tokenize` 输出提示词的 token ID 后退出）。在修改预分词之前，这一语料的第一版中，Qwen3 的 3,793 段里有 1,795 段、LFM2 的 3,883 段里有 2,080 段的 ID 不同。这里所有测量用的提示词分词结果与之前相同，因此 logits 不变。8 KB 的提示词现在约 10 毫秒即可完成分词，之前需要 0.45 秒。

Qwen3 的 `tokenizer.json` 使用 NFC 规范化，因此添加 token 之间的文本先按 UAX #15 规范化：规范分解（韩文音节按公式计算）、组合附加符号的规范排序、规范组合，一次扫描完成，扫描时只保留一个起始字符及其附加符号。所用数据与 tokenizers 库一致，而该库比 Python 的 Unicode 13 旧：Unicode 10–13 中的 59 个附加符号对它来说是起始字符，并且缺少一个分解（U+11938）。`scripts/gen_unicode_table.py` 直接从该库取得这些数据（组合类别取自它对附加符号的排序方式，分解取自展开结果与其 NFD 一致的条目，组合对取自其 NFC 能够组合的条目）：二进制中占 19.7 KB，另有 3.4 KB 的字符类别表。U+00C0 以下的文本跳过这一步，因为那里没有可分解或可组合的字符；LFM2 没有规范化步骤。

## 局限

- 预填充（见上文）在 227 个 token 的提示词上，1–16 线程均快于 llama.cpp（16 线程时快 32%）；在 34 个 token 的提示词上，16 线程时与 llama.cpp 持平。
- 仅支持 Qwen3 稠密模型（已测试 0.6B、1.7B 和 4B）和一个特定的 [LiquidAI/LFM2-700M 检查点](LFM2.md)（英文说明），后者有自己的模型格式、上下文上限和测量结果。模型结构写死在代码中，Qwen3 的上下文最多 2048 个 token，不支持 GPU，也没有网络 API。
- **裸机操作系统即使空闲也会让所有 vCPU 保持 100% 占用**：工作核心在 `pause` 循环中等待，没有使用 `hlt`。在共享的虚拟化主机上，只在使用时运行它。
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
