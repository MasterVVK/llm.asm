#!/usr/bin/env python3
"""
Write the Q8_0 copy of a Q4_0 .asmbin (v4): every Q4_0 row becomes a Q8_0 row
with the int8 weights c - 8 and the same fp16 block scales, so both files hold
exactly the same weights. The Q4_0 kernels form the same int32 lanes and the
same float operations as the Q8_0 kernels, so asm-llm must give bit-identical
logits and tokens for the two files; this is the end-to-end test of the Q4_0
kernels (x86 and AArch64). Q4_K has a per-sub-block minimum and no exact Q8_0
copy, so such files are refused. An untied LM head (Qwen3-8B) is Q8_0 already
and is copied as it is.

usage: scripts/q4_to_q8.py model-q4_0.asmbin model-q4_0-as-q8_0.asmbin
"""
import struct
import sys

import numpy as np

HEADER = "<4sIIIIIIIIIffIIIIQQQQQQQI4s"
FLAG_Q4_LAYERS, FLAG_Q4_EMBED, FLAG_Q4K = 8, 16, 32


def align64(n):
    return (n + 63) & ~63


def q4_to_q8_rows(buf, M, K):
    a = np.frombuffer(buf, dtype=np.uint8).reshape(M, K // 2 + K // 16)
    packed = a[:, : K // 2].reshape(M, K // 64, 32)
    lo = (packed & 0x0F).astype(np.int16) - 8
    hi = (packed >> 4).astype(np.int16) - 8
    q = np.stack([lo, hi], axis=2).reshape(M, K).astype(np.int8)
    return np.concatenate([q.view(np.uint8), a[:, K // 2 :]], axis=1).tobytes()


def main():
    src, dst = sys.argv[1], sys.argv[2]
    data = open(src, "rb").read()
    h = list(struct.unpack_from(HEADER, data, 0))
    (magic, version, dim, hidden, n_layers, n_heads, n_kv, head_dim, vocab, max_seq, eps, theta,
     eos1, eos2, ht_mask, flags, off_tok, off_emb, off_layers, layer_stride, off_norm, file_size,
     off_lm_head, q4_mask, _) = h
    if magic != b"ASML" or version != 4:
        raise SystemExit("not an .asmbin v4 file")
    if flags & FLAG_Q4K and flags & FLAG_Q4_LAYERS:
        raise SystemExit("Q4_K has no exact Q8_0 copy")
    mask = (q4_mask & 0x7F or 0x7F) if flags & FLAG_Q4_LAYERS else 0
    q8rs = lambda k: k + k // 16
    q4rs = lambda k: k // 2 + k // 16
    qd, kvd = n_heads * head_dim, n_kv * head_dim
    proj = [(qd, dim), (kvd, dim), (kvd, dim), (dim, qd), (hidden, dim), (hidden, dim), (dim, hidden)]

    out = bytearray(data[:off_emb])                      # header + tokenizer (+ padding)
    emb_q4 = bool(flags & FLAG_Q4_EMBED)
    emb_len = vocab * (q4rs(dim) if emb_q4 else q8rs(dim))
    emb = data[off_emb : off_emb + emb_len]
    out += q4_to_q8_rows(emb, vocab, dim) if emb_q4 else emb
    out += b"\0" * (align64(len(out)) - len(out))
    new_layers = len(out)
    norms = 4 * (2 * dim + 2 * head_dim)
    new_stride = None
    for l in range(n_layers):
        base = off_layers + l * layer_stride
        start = len(out)
        out += data[base : base + norms]
        pos = norms                                      # offset in the source layer
        for i, (m, k) in enumerate(proj):
            pos = align64(pos)
            out += b"\0" * (align64(len(out) - start) - (len(out) - start))
            if mask >> i & 1:
                n = m * q4rs(k)
                out += q4_to_q8_rows(data[base + pos : base + pos + n], m, k)
            else:
                n = m * q8rs(k)
                out += data[base + pos : base + pos + n]
            pos += n
        assert align64(pos) == layer_stride, (l, pos, layer_stride)
        out += b"\0" * (align64(len(out)) - len(out))
        stride = len(out) - start
        assert new_stride in (None, stride)
        new_stride = stride
    new_norm = len(out)
    out += data[off_norm : off_norm + 4 * dim]
    out += b"\0" * (align64(len(out)) - len(out))
    new_lm_head = 0
    if off_lm_head:                                      # untied LM head: Q8_0 [vocab, dim]
        new_lm_head = len(out)
        out += data[off_lm_head : off_lm_head + vocab * q8rs(dim)]
        out += b"\0" * (align64(len(out)) - len(out))
    h[1] = 2
    h[15] = flags & ~(FLAG_Q4_LAYERS | FLAG_Q4_EMBED | FLAG_Q4K)
    h[17], h[18], h[19], h[20], h[21] = off_emb, new_layers, new_stride, new_norm, len(out)
    h[22], h[23], h[24] = new_lm_head, 0, b"\0" * 4
    struct.pack_into(HEADER, out, 0, *h)
    open(dst, "wb").write(out)
    print(f"{dst}: {len(out):,} bytes, layer stride {new_stride:,}")


if __name__ == "__main__":
    main()
