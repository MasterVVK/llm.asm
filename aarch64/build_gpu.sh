#!/bin/sh
# Build the Mali kbase test client natively (GNU as + ld, no C, no libc):
# build/gputest-arm64 from gpu.s, gputest.s (with gpudq.s) and sys.s, and for
# its "dq" the engine's CPU kernels, tile maker and row writer. AS and LD may
# name a cross toolchain (AS=aarch64-linux-gnu-as LD=aarch64-linux-gnu-ld).
# The objects go to their own directory: build.sh links every object in
# build/aarch64, and gputest.s has its own _start.
set -e
cd "$(dirname "$0")"
AS=${AS:-as}
LD=${LD:-ld}
OUT=../build/aarch64-gpu
mkdir -p "$OUT"
SRC="sys gpu gputest gxsplit gxtile matmul matmulq4 matmuliq matmulgn"
for f in $SRC; do
    $AS -o "$OUT/$f.o" "$f.s"
done
# shellcheck disable=SC2046 # a word per object
$LD -static --gc-sections -s -z noexecstack -o ../build/gputest-arm64 \
    $(for f in $SRC; do echo "$OUT/$f.o"; done)
ls -l ../build/gputest-arm64
