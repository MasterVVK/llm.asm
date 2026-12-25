#!/bin/sh
# Build the AArch64 port natively (GNU as + ld, no C, no libc).
set -e
cd "$(dirname "$0")"
OUT=../build/aarch64
mkdir -p "$OUT"
for f in sys math matmul matmulq4 matmuliq matmulq6 matmulq60 matmulxn matmulgn bf16 threads tokenizer lfm2 moe q35 q4 qsa mtp heads sample script talks tkfile rest attnpass attnh transformer npu npux early gpu gpux gxtile gxdnh gxsplit gxdirect gxattn main; do
    as -o "$OUT/$f.o" "$f.s"
done
ld -static --gc-sections -s -z noexecstack -o ../build/asm-llm-arm64 "$OUT"/*.o
ls -l ../build/asm-llm-arm64
