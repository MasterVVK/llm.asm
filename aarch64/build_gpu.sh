#!/bin/sh
# Build the Mali kbase test client natively (GNU as + ld, no C, no libc):
# build/gputest-arm64 from gpu.s, gputest.s and sys.s. AS and LD may name a
# cross toolchain (AS=aarch64-linux-gnu-as LD=aarch64-linux-gnu-ld). The
# objects go to their own directory: build.sh links every object in
# build/aarch64, and gputest.s has its own _start.
set -e
cd "$(dirname "$0")"
AS=${AS:-as}
LD=${LD:-ld}
OUT=../build/aarch64-gpu
mkdir -p "$OUT"
for f in sys gpu gputest; do
    $AS -o "$OUT/$f.o" "$f.s"
done
$LD -static --gc-sections -s -z noexecstack -o ../build/gputest-arm64 \
    "$OUT/sys.o" "$OUT/gpu.o" "$OUT/gputest.o"
ls -l ../build/gputest-arm64
