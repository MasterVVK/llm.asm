# LFM2-700M on Ivy Bridge

This branch runs the original LiquidAI/LFM2-700M checkpoint in the static Linux executable and the Multiboot guest. The Qwen ASML reader remains available. The new ALF2 reader is specific to this model: 16 blocks (six grouped-query attention, ten gated depthwise convolutions), 1,536 hidden dimensions and tied embeddings. Each convolution retains two steps of state per channel. This is not generic support for the LFM family. The [AArch64 port](../aarch64/README.md#lfm2-700m) runs the same file.

## Build and run

Start with the original BF16 model.safetensors, tokenizer.json and config.json from [the tested checkpoint](https://huggingface.co/LiquidAI/LFM2-700M/tree/86f49fc9a3800c3a325b7320bde179c318062583). Check the publisher’s license and hashes; no weights are included here. The converter requires Python 3 and NumPy. On Linux x86-64, with NASM and GNU binutils:

```sh
python3 scripts/export_lfm2.py --model-dir /path/to/checkpoint --out models/lfm2-q8.bin
make inference os
build/asm-llm -m models/lfm2-q8.bin --chat -c 4096 -t 4 -n 32
# On a KVM host with AVX and F16C:
make os-run MODEL=models/lfm2-q8.bin RAM=2G SMP=4 CMDLINE='ctx=4096 max_tokens=32'
```

The default export is 798,229,440 bytes for the pinned model. Matrices are row-split Q8 with FP16 scales; norms and the convolution taps are FP32. The export supports 1–4,096 context slots. That is an allocation limit, **not** a measured useful retrieval length. Chat supports user/assistant turns and reset. It does not expose the publisher’s full tool or system-message API. The tokenizer takes the added tokens and the pre-tokenizer pattern of the pinned `tokenizer.json` into account and gives the IDs of the Hugging Face tokenizer on every text of the `tests/tokenizer_check.py` corpus ([Tokenizer](README.md#tokenizer)).

## Speed

The prompt is processed in passes of 16 tokens, a short last pass joined to the one before, as for Qwen3 ([batched prefill](README.md#batched-prefill), [a short last pass](README.md#a-short-last-pass)). A short-convolution layer is a set of pool jobs of 32 channels each: a job computes its rows of the B, C and x planes of `in_proj` for all tokens of the pass, then runs the single-token convolution step on those channels token by token (which also moves their two-step history on) and quantizes the 32 outputs for `out_proj`. The six attention layers use the Q/K/V jobs of Qwen3; a pool item of their attention is the three query heads of a kv head for a group of up to 8 tokens (`attn_tri_item`, [long contexts](README.md#long-contexts)). They attended token by token before, which cost nothing measurable on a 232-token prompt; on prompts of 904 and 1800 tokens the new code is 3–9% faster. Logits and output are bit-identical to token-by-token prefill at any thread count and batch size. The KV cache holds only the six attention layers, 160 MiB less at 4,096 tokens of context.

Linux CLI on the Xeon E5-2696 v2 host of the [main results](README.md#results), tokens per second, median of 5 runs for prefill and of 3 for decode; llama.cpp b12810 with the official `LFM2-700M-Q8_0.gguf`, `llama-bench`, mean of 3 ([per-run data and prompts](results/lfm2-prefill.txt)):

| Threads | Prefill, 32 tokens: this port | llama.cpp | Prefill, 232 tokens: this port | llama.cpp | Decode: this port | llama.cpp |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.2 | 15.8 | 21.2 | 16.2 | 10.6 | 6.6 |
| 4 | 75.5 | 59.0 | 77.9 | 58.9 | 34.2 | 25.8 |
| 8 | 144.5 | 110.3 ± 7.9 | 154.1 | 113.1 | 45.9 | 37.4 |
| 16 | 252.6 | 209.7 ± 21 | 272.0 | 195.6 ± 20 | 49.1 | 39.2 |

Token by token, prefill ran at 50–55 tok/s at 8–16 threads. The bootable guest processes the prompt in the same passes (`batch=` on its command line; [batched prefill](README.md#batched-prefill)).

## Reproduce the checks

```sh
nasm -f elf64 -Ishared/ shared/lfm2_shortconv.asm -o build/lfm2-shortconv-test.o
ld -shared build/lfm2-shortconv-test.o -o build/lfm2-shortconv-test.so
python3 tests/lfm2_shortconv.py ./build/lfm2-shortconv-test.so
python3 tests/lfm2_export.py /path/to/checkpoint/model.safetensors models/lfm2-q8.bin
python3 tests/lfm2_engine.py build/asm-llm models/lfm2-q8.bin
python3 tests/lfm2_chat.py build/asm-llm models/lfm2-q8.bin
OPENBLAS_NUM_THREADS=1 python3 tests/lfm2_reference.py build/asm-llm models/lfm2-q8.bin /path/to/checkpoint/model.safetensors
python3 tests/tokenizer_check.py expect /path/to/checkpoint/tokenizer.json build/tok-lfm2.json
python3 tests/tokenizer_check.py run build/asm-llm models/lfm2-q8.bin build/tok-lfm2.json -t 1 -c 16
```

The independent full-sequence NumPy reference reads the original BF16 weights. For one 16-token input and two subsequent greedy steps, the native and reference top-1 IDs matched at all three positions (full-vocabulary logit correlations 0.999385, 0.999700, 0.999563). The chat check compares a cached continuation with a fresh replay of the same whole token history; clearing the session must reproduce the first turn’s IDs.

See the [four- and eight-core test report](results/lfm2-ivybridge.md) for hardware placement, per-run data, Qwen regression checks and reproduction instructions.
