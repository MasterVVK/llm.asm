#!/bin/sh
# SPDX-License-Identifier: MIT
# Assemble every variant listed in shaders.txt into build/shaders/:
#   NAME.bin   raw program for the GPU (code address 128-byte aligned)
#   NAME.meta  launch parameters (README.md, "Metadata")
#   NAME.lst   listing with the static cost model
#   NAME.mesa  the program in Mesa's syntax with its encodings
set -e
cd "$(dirname "$0")"
OUT=../../build/shaders
mkdir -p "$OUT"
grep -v '^[[:space:]]*#' shaders.txt | while read -r name src opts; do
    [ -n "$name" ] || continue
    # shellcheck disable=SC2086 # opts holds several -D options
    python3 -I ../../scripts/valhall_asm.py "$src" $opts --name "$name" -q \
        -o "$OUT/$name.bin" --lst "$OUT/$name.lst" --meta "$OUT/$name.meta" --mesa "$OUT/$name.mesa"
    echo "$OUT/$name.bin"
done
