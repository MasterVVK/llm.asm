#!/usr/bin/env python3
"""
A Qwen4 mixture-of-experts GGUF (llama.cpp's qwen4exp, such as
Qwen4-35B-A3B in UD-Q4_K_S) into an .asmbin v7 for asm-llm.

The model is Qwen3.6's (40 layers, three of Gated DeltaNet for each one of
full attention, 256 experts of which 8 per token plus one shared expert)
with:
  - hyper-connections in place of the layer norms: the residual is 4 streams
    of dim; before each mixer and each MLP a gated residual mixes the
    normalized streams into the block's input (a low-rank gate of 256) and
    after it adds the block's output to every stream with its own weight;
    a last mixer of the same kind is the final norm;
  - a sigmoid output gate in DeltaNet (Qwen3.6: silu);
  - PLE on layer 1: 16 hashed bigram/trigram rows of 128 from a table of
    160M rows (the second file of the GGUF pair, or unsloth's engram file;
    the engine maps that file itself), projected to a key per stream and one
    value, gated by the streams and convolved (4 taps, dilation 3);
  - QSA on the attention layers: an indexer picks 2048 tokens (512 blocks of
    4) of a longer context; up to 2048 positions it is full attention.
The MTP layer of the GGUF is not converted.

Weights:
  - Q8_0 tensors (projections, shared expert, hyper-connections) are
    repacked into the asm Q8_0 rows byte for byte;
    if every code of theirs is in [-32, 31] (a GGUF whose dense tensors were
    quantized to 6 bits in Q8_0 blocks), flag 16: the engine then holds them
    in 6 bits (aarch64/matmulq60.s), the file is the same;
  - Q4_K expert matrices are repacked into the asm Q4_K rows byte for byte;
  - IQ4_NL tensors (the embedding) become Q8_0 rows with the same scales and
    the int8 values of the IQ4_NL grid: exactly the same weights;
  - IQ4_XS experts are repacked into asm IQ4_XS rows (the asm Q4_K layout of
    the codes, a header of d and the 8 signed sub-block scales), the same
    values; with --iq4xs-as-q8, Q8_0 rows of the grid values with the block
    scale d * (ls - 32) rounded to fp16 (a relative error below 2^-11);
  - Q5_K experts are repacked into asm Q5_K rows (the asm Q4_K rows of the
    low 4 bits, then the fifth bits in the order of the repack), the same
    values (--q5k-as-q8: requantized to Q8_0);
  - the Q6_K LM head becomes asm Q6_K rows (q6k_to_asm: the low 4 bits of
    the codes in the asm Q4_K order, their high 2 bits in the order of the
    4-row repack, the scales and d), the same values; flag 8 of the v7 flags;
  - the other Q5_K and Q6_K tensors are requantized to Q8_0;
  - BF16 / F16 tensors (PLE projections and convolution, the indexer) and
    the DeltaNet b/a rows (Q8_0 in the GGUF) become F32, exactly;
  - F32 tensors stay F32.

Layout (v7): the v6 layout (scripts/export_gguf_q35.py) with version 7, its
descriptors' input and post-attention norms 0, a 512-byte header and:
  header 228  u32 hyper-connection streams (4), u32 their low rank (256),
              u32 flags (1: sigmoid DeltaNet gate, 2: PLE, 4: QSA indexer,
              8: the LM head at 112 in asm Q6_K rows, 16: every code of the
              dense Q8_0 rows is in [-32, 31])
         240  u64 offset of the v7 descriptors (16 u64 per layer)
         248  u64 CRC-32 of what was written before the header (0 in older files)
         256  u64 offsets of the final mixer: its norm (F32 [streams x dim]),
              down (Q8_0 [low rank][streams x dim]), up (Q8_0 [streams x
              dim][low rank])
         280  PLE: u32 layer, u32 n-gram size, u32 rows per n-gram length,
              u32 convolution taps, u32 eos id, u32 row dim (128); at 304
              u64 hash multipliers [3]; at 328 u32 head offsets [16]; at 392
              u32 head sizes [16]; at 456 u64 table rows, u64 offset of the
              rows in the table file, u64 size of that file, u32 its type
              (20: IQ4_NL, 18 bytes per 32 values)
         484  QSA: u32 indexer heads, u32 indexer head dim, u32 budget
              (tokens), u32 block size
  v7 descriptor of a layer: absolute file offsets (0 = none) of
    [0] the attention mixer's norm (F32 [4 x dim]), [1] its down and inject
    rows (Q8_0 [256 + 4][4 x dim]), [2] its up (Q8_0 [4 x dim][256]),
    [3] [4] [5] the same of the MLP's, [6] PLE key (F32 [4 x dim][2048]),
    [7] PLE value (F32 [dim][2048]), [8] [9] [10] PLE norms of the key, of
    the streams and of the gated value (F32 [4 x dim]), [11] PLE taps
    (F32 [4][4 x dim], tap-major, the oldest input first), [12] indexer q
    (F32 [4 x 128][dim]), [13] indexer k (F32 [128][dim]), [14] [15] its q
    and k norms (F32 [128]); every norm's weight is (1 + w) as in the GGUF
  The tokenizer flags at 224 gain 2 (no NFC normalization) and 4 (merges
  ignored: a pre-tokenizer piece that is a token is that token).

  python3 scripts/export_gguf_q4.py MODEL.gguf TABLE.gguf TOKENIZER.json OUT.asmbin [--layers N] [--consume-gguf]

TABLE.gguf is the file with per_layer_token_embd (the -00002-of-00002 file
of the pair or unsloth's engram file); only its header is read here.
--layers keeps the first N layers (a small file for testing the engine
against scripts/ref_q4.py). --consume-gguf frees the disk blocks of each
tensor of MODEL.gguf once it is converted (export_gguf_q35.py).
"""

import argparse
import importlib.util
import json
import os
import struct
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ew = load("export_weights")
em = load("export_gguf_moe")
eq = load("export_gguf_q35")

F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, BF16 = 0, 1, 8, 12, 13, 14, 20, 23, 30
# type -> (values per block, bytes per block)
BLOCK = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176),
         Q6_K: (256, 210), IQ4_NL: (32, 18), IQ4_XS: (256, 136)}
KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.int8)
VERSION_V7 = 7
HEADER_V7 = 512
DESC = 16
F7_SIGMOID_GATE, F7_PLE, F7_QSA, F7_LMH_Q6K, F7_DENSE_6BIT = 1, 2, 4, 8, 16
TOKF_MARKS, TOKF_NO_NFC, TOKF_IGNORE_MERGES = 1, 2, 4


def raw(g, name, rows=None):
    """-> (bytes of the tensor as uint8, K, M, type); rows=(a, b): rows a..b of its 2-D view"""
    dims, t, off = g.tensors[name]
    K, M = dims[0], int(np.prod(dims[1:]))
    be, bb = BLOCK[t]
    rb = K // be * bb
    a, b = rows or (0, M)
    return np.frombuffer(g.mm, dtype=np.uint8, count=(b - a) * rb, offset=g.data + off + a * rb), K, b - a, t


def q5k_dequant(b8, M, K):
    """ggml Q5_K rows -> float32 [M][K]: Q4_K's scales and nibbles plus a fifth bit
    per value (bit j of qh[l] for value l of sub-block j)."""
    nb = K // 256
    b = b8.reshape(M, nb, 176)
    sc, mn = em.q4k_scales(b)
    d = b[..., 0:2].copy().view("<f2").astype(np.float32)
    dm = b[..., 2:4].copy().view("<f2").astype(np.float32)
    qh = b[..., 16:48]
    qs = b[..., 48:176].reshape(M, nb, 4, 32)
    lo = np.stack([qs & 15, qs >> 4], axis=3).reshape(M, nb, 8, 32)
    hb = np.stack([(qh >> j) & 1 for j in range(8)], axis=2)
    q = (lo + 16 * hb).astype(np.float32)
    w = q * (d * sc)[..., None] - (dm * mn)[..., None]
    return w.reshape(M, K)


def iq4xs_parts(b8, M, K):
    """ggml IQ4_XS rows -> (int8 grid values [M][K], float32 scales [M][K/32])"""
    nb = K // 256
    b = b8.reshape(M, nb, 136)
    d = b[..., 0:2].copy().view("<f2").astype(np.float32)[..., 0]
    sh = b[..., 2:4].copy().view("<u2")[..., 0].astype(np.int32)
    sl = b[..., 4:8].astype(np.int32)
    ib = np.arange(8)
    ls = ((sl[..., ib // 2] >> (4 * (ib % 2))) & 15) | (((sh[..., None] >> (2 * ib)) & 3) << 4)
    qs = b[..., 8:136].reshape(M, nb, 8, 16)
    codes = np.concatenate([qs & 15, qs >> 4], axis=-1)
    return KVALUES[codes].reshape(M, K), (d[..., None] * (ls - 32)).reshape(M, K // 32)


def iq4nl_parts(b8, M, K):
    """ggml IQ4_NL rows -> (int8 grid values [M][K], fp16 scale bytes [M][K/16])"""
    b = b8.reshape(M, K // 32, 18)
    qs = b[..., 2:18]
    codes = np.concatenate([qs & 15, qs >> 4], axis=-1)
    return KVALUES[codes].reshape(M, K), b[..., 0:2].reshape(M, K // 16)


def dequant(g, name, rows=None):
    """any handled tensor -> float32 [M][K]"""
    b, K, M, t = raw(g, name, rows)
    if t == F32:
        return b.view(np.float32).reshape(M, K)
    if t == F16:
        return b.view("<f2").astype(np.float32).reshape(M, K)
    if t == BF16:
        return (b.view("<u2").astype(np.uint32) << 16).view(np.float32).reshape(M, K)
    if t == Q8_0:
        blk = b.reshape(M, K // 32, 34)
        d = blk[..., 0:2].copy().view("<f2").astype(np.float32)
        return (blk[..., 2:].view(np.int8).astype(np.float32) * d).reshape(M, K)
    if t == Q4_K:
        return em.q4k_dequant(b, M, K)
    if t == Q5_K:
        return q5k_dequant(b, M, K)
    if t == Q6_K:
        return em.q6k_dequant(b, M, K)
    if t == IQ4_XS:
        v, s = iq4xs_parts(b, M, K)
        return (v.reshape(M, K // 32, 32).astype(np.float32) * s[..., None]).reshape(M, K)
    if t == IQ4_NL:
        v, s = iq4nl_parts(b, M, K)
        d = s.copy().view("<f2").astype(np.float32).reshape(M, K // 32, 1)
        return (v.reshape(M, K // 32, 32).astype(np.float32) * d).reshape(M, K)
    raise SystemExit(f"{name}: type {t} not handled")


class Inexact(bytes):
    """q8_rows of a tensor whose values change (requantized): .src = (name,
    perm, rows) for --exact-map"""


class Recorder:
    """the output file; with a map, the offsets of the Inexact writes"""

    def __init__(self, f, rec):
        self.f, self.rec = f, rec

    def write(self, data):
        if self.rec is not None and isinstance(data, Inexact):
            name, perm, rows = data.src
            self.rec.append({"off": self.f.tell(), "bytes": len(data), "name": name, "rows": rows,
                             "perm": None if perm is None else [int(x) for x in perm]})
        return self.f.write(data)

    def tell(self):
        return self.f.tell()

    def seek(self, *a):
        return self.f.seek(*a)


def q8_rows(g, name, perm=None, rows=None):
    """A tensor [M][K] as asm Q8_0 rows (K int8, then K/32 fp16 scales): Q8_0 and
    IQ4_NL exactly, IQ4_XS with fp16 block scales, the rest requantized"""
    b, K, M, t = raw(g, name, rows)
    if t not in (Q8_0, IQ4_NL, IQ4_XS):
        r = Inexact(q8_rows_exact(g, name, perm, rows, b, K, M, t))
        r.src = (name, perm, rows)
        return r
    return q8_rows_exact(g, name, perm, rows, b, K, M, t)


def q8_rows_exact(g, name, perm, rows, b, K, M, t):
    out = np.empty((M, K + K // 16), np.uint8)
    if t == Q8_0:
        blk = b.reshape(M, K // 32, 34)
        out[:, :K] = blk[:, :, 2:].reshape(M, K)
        out[:, K:] = blk[:, :, :2].reshape(M, K // 16)
    elif t == IQ4_NL:
        v, s = iq4nl_parts(b, M, K)
        out[:, :K] = v.view(np.uint8)
        out[:, K:] = s
    elif t == IQ4_XS:
        v, s = iq4xs_parts(b, M, K)
        out[:, :K] = v.view(np.uint8)
        out[:, K:] = s.astype("<f2").view(np.uint8).reshape(M, K // 16)
    else:
        out = np.frombuffer(ew.quantize_matrix_q8_0_row_split(dequant(g, name, rows), "fp16"), np.uint8)
        out = out.reshape(M, K + K // 16)
    if perm is not None:
        out = out[perm]
    return out.tobytes()


TYPE_IQ4_XS = 3                         # the expert table's type of asm IQ4_XS rows


def iq4xs_to_asm(b8, M, K):
    """ggml IQ4_XS rows -> asm IQ4_XS rows, the layout of the asm Q4_K rows: the
    K/2 code bytes (per pair of sub-blocks of 32, byte j = code j of the first
    | code j of the second << 4), then per 256 values a 16-byte header: fp16 d,
    the 8 sub-blocks' signed scales ls - 32 (int8), 6 zero bytes; w = d * scale
    * kvalues[code]."""
    nb = K // 256
    b = b8.reshape(M, nb, 136)
    sh = b[..., 2:4].copy().view("<u2")[..., 0].astype(np.int32)
    sl = b[..., 4:8].astype(np.int32)
    ib = np.arange(8)
    ls = ((sl[..., ib // 2] >> (4 * (ib % 2))) & 15) | (((sh[..., None] >> (2 * ib)) & 3) << 4)
    qs = b[..., 8:136].reshape(M, nb, 8, 16)
    codes = np.concatenate([qs & 15, qs >> 4], axis=-1)           # [M, nb, 8 sub-blocks, 32]
    pairs = codes.reshape(M, nb, 4, 2, 32)
    packed = (pairs[:, :, :, 0, :] | (pairs[:, :, :, 1, :] << 4)).astype(np.uint8)
    hdr = np.zeros((M, nb, 16), np.uint8)
    hdr[..., 0:2] = b[..., 0:2]
    hdr[..., 2:10] = (ls - 32).astype(np.int8).view(np.uint8)
    out = np.empty((M, K // 2 + K // 16), np.uint8)
    out[:, :K // 2] = packed.reshape(M, K // 2)
    out[:, K // 2:] = hdr.reshape(M, K // 16)
    return out


TYPE_Q5_K = 4                           # asm Q5_K rows
TYPE_Q6_K = 5                           # asm Q6_K rows (the LM head)


def q6k_codes(b8, M, K):
    """ggml Q6_K rows -> the codes [M, nb, 256] (w = d * sc[w // 16] * (code - 32)),
    the int8 sub-block scales [M, nb, 16] and the fp16 d [M, nb, 2] as bytes."""
    nb = K // 256
    b = b8.reshape(M, nb, 210)
    ql, qh = b[..., 0:128], b[..., 128:192]
    c = np.empty((M, nb, 256), np.uint8)
    for n in range(2):
        l0, l1 = ql[..., 64 * n:64 * n + 32], ql[..., 64 * n + 32:64 * n + 64]
        h = qh[..., 32 * n:32 * n + 32]
        qs = [(l0 & 15) | ((h & 3) << 4), (l1 & 15) | (((h >> 2) & 3) << 4),
              (l0 >> 4) | (((h >> 4) & 3) << 4), (l1 >> 4) | (((h >> 6) & 3) << 4)]
        for k in range(4):
            c[..., 128 * n + 32 * k:128 * n + 32 * k + 32] = qs[k]
    return c, b[..., 192:208], b[..., 208:210]


def q6k_to_asm(b8, M, K):
    """ggml Q6_K rows -> asm Q6_K rows, 210 bytes per 256 weights as in ggml:
    the K/2 bytes of the codes' low 4 bits in the order of the asm Q4_K rows (per
    64 weights 32 bytes, byte j = weight j | weight 32 + j << 4), then per 64
    weights 16 bytes of their high 2 bits, byte 4P + b holding those of k-groups
    2P and 2P + 1 of the 4-row repack (of weight 4 kg + b of the first half at
    bits 0-1 and 4-5, of the second half at bits 2-3 and 6-7), then per 256
    weights the 16 int8 sub-block scales and fp16 d."""
    nb = K // 256
    c, sc, d = q6k_codes(b8, M, K)
    g = c.reshape(M, K // 64, 64)
    lo = (g[..., :32] & 15) | ((g[..., 32:] & 15) << 4)
    hi = g >> 4
    A = hi[..., :32].reshape(M, K // 64, 8, 4)
    B = hi[..., 32:].reshape(M, K // 64, 8, 4)
    h = A[..., 0::2, :] | (B[..., 0::2, :] << 2) | (A[..., 1::2, :] << 4) | (B[..., 1::2, :] << 6)
    out = np.empty((M, K // 2 + K // 4 + 18 * nb), np.uint8)
    out[:, :K // 2] = lo.reshape(M, K // 2)
    out[:, K // 2:K // 2 + K // 4] = h.astype(np.uint8).reshape(M, K // 4)
    out[:, K // 2 + K // 4:] = np.concatenate([sc, d], axis=-1).reshape(M, 18 * nb)
    return out


def q6k_asm_dequant(asm, M, K):
    """asm Q6_K rows (q6k_to_asm) -> float32 [M][K]"""
    nb = K // 256
    asm = asm.reshape(M, K // 2 + K // 4 + 18 * nb)
    lo = asm[:, :K // 2].reshape(M, K // 64, 32)
    hi = asm[:, K // 2:K // 2 + K // 4].reshape(M, K // 64, 4, 4)
    hdr = asm[:, K // 2 + K // 4:].reshape(M, nb, 18)
    c = np.empty((M, K // 64, 64), np.uint8)
    c[..., :32] = lo & 15
    c[..., 32:] = lo >> 4
    hA = np.empty((M, K // 64, 8, 4), np.uint8)
    hB = np.empty((M, K // 64, 8, 4), np.uint8)
    hA[..., 0::2, :], hB[..., 0::2, :] = hi & 3, (hi >> 2) & 3
    hA[..., 1::2, :], hB[..., 1::2, :] = (hi >> 4) & 3, hi >> 6
    c[..., :32] |= hA.reshape(M, K // 64, 32) << 4
    c[..., 32:] |= hB.reshape(M, K // 64, 32) << 4
    sc = hdr[..., :16].copy().view(np.int8).astype(np.float32)
    d = hdr[..., 16:18].copy().view("<f2").astype(np.float32)
    w = d * np.repeat(sc, 16, axis=-1) * (c.reshape(M, nb, 256).astype(np.float32) - 32)
    return w.reshape(M, K)


def q6k_rows(g, name):
    """the LM head (Q6_K in unsloth's files) as asm Q6_K rows, its values exactly"""
    b, K, M, t = raw(g, name)
    if t != Q6_K:
        raise SystemExit(f"{name}: Q6_K expected, type {t}")
    return q6k_to_asm(b, M, K).tobytes()


def q5k_to_asm(b8, M, K):
    """ggml Q5_K rows -> asm Q5_K rows: the asm Q4_K rows of the low 4 bits
    (codes, then the 16-byte headers of d, dmin and the scales and mins), then
    per 256 weights 32 bytes of the fifth bits, 8 per pair of sub-blocks in the
    order of the 4-row repack's k-groups: byte b of part P (k-groups 4P ..
    4P + 3) holds, for k-group kg = 4P + k and code byte j = 4 kg + b of the
    pair, the fifth bit of the first sub-block's value j at bit 2k and of the
    second's at bit 2k + 1."""
    nb = K // 256
    b = b8.reshape(M, nb, 176)
    as4 = np.concatenate([b[..., 0:16], b[..., 48:176]], axis=-1)     # a Q4_K block of the low bits
    low = em.q4k_to_asm(np.ascontiguousarray(as4).reshape(-1), M, K)
    qh = b[..., 16:48].astype(np.uint32)                               # [M, nb, 32]: bit j of byte l
    h = np.zeros((M, nb, 4, 2, 4), np.uint32)                          # pair, part, byte b
    for p in range(4):
        for part in range(2):
            for k in range(4):
                kg = 4 * part + k
                j = 4 * kg + np.arange(4)
                lo = (qh[..., j] >> (2 * p)) & 1
                hi = (qh[..., j] >> (2 * p + 1)) & 1
                h[:, :, p, part, :] |= (lo << (2 * k)) | (hi << (2 * k + 1))
    out = np.empty((M, K // 2 + K // 16 + K // 8), np.uint8)
    out[:, :K // 2 + K // 16] = low
    out[:, K // 2 + K // 16:] = h.astype(np.uint8).reshape(M, K // 8)
    return out


def expert_matrix(g, name, rows, iq4xs=True):
    """rows of an expert tensor: asm Q4_K or IQ4_XS rows if the GGUF has those
    (IQ4_XS as Q8_0 with iq4xs False), else Q8_0 rows"""
    b, K, M, t = raw(g, name, rows)
    if t == Q4_K:
        return em.q4k_to_asm(b, M, K).tobytes(), em.TYPE_Q4_K
    if t == IQ4_XS and iq4xs:
        return iq4xs_to_asm(b, M, K).tobytes(), TYPE_IQ4_XS
    if t == Q5_K and expert_matrix.q5k:
        return q5k_to_asm(b, M, K).tobytes(), TYPE_Q5_K
    return q8_rows(g, name, rows=rows), em.TYPE_Q8_0


expert_matrix.q5k = True


def f32(g, name):
    return np.ascontiguousarray(dequant(g, name), np.float32)


def table_info(path):
    """the per_layer_token_embd tensor of the table file -> (rows, row dim, type, data offset, file size)"""
    t = em.GGUF(path)
    dims, ty, off = t.tensors["per_layer_token_embd.weight"]
    size = os.path.getsize(path)
    be, bb = BLOCK[ty]
    if t.data + off + dims[0] * dims[1] // be * bb > size:
        raise SystemExit(f"{path}: the table is cut")
    return dims[1], dims[0], ty, t.data + off, size


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gguf")
    ap.add_argument("table", help="the GGUF with per_layer_token_embd (only its header is read)")
    ap.add_argument("tokenizer", help="tokenizer.json of the same vocabulary (tokenizer-compat/ of Qwen4)")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=0, help="keep the first N layers (tests)")
    ap.add_argument("--consume-gguf", action="store_true",
                    help="free each tensor's blocks of the GGUF after its conversion (destroys the GGUF)")
    ap.add_argument("--iq4xs-as-q8", action="store_true", help="IQ4_XS experts as Q8_0 rows (tests)")
    ap.add_argument("--q5k-as-q8", action="store_true", help="Q5_K experts as Q8_0 rows (tests)")
    ap.add_argument("--exact-map", help="write where the requantized tensors went (JSON, for ref_q4.py --gguf)")
    a = ap.parse_args()
    expert_matrix.q5k = not a.q5k_as_q8
    g = em.GGUF(a.gguf)
    eat = eq.Consumer(g, a.gguf, a.consume_gguf)
    kv = g.kv
    if kv.get("general.architecture") != "qwen4exp":
        raise SystemExit("not a qwen4exp GGUF")
    P = "qwen4exp."
    dim = kv[P + "embedding_length"]
    n_layers = kv[P + "block_count"] - kv.get(P + "nextn_predict_layers", 0)
    n_heads = kv[P + "attention.head_count"]
    n_kv = kv[P + "attention.head_count_kv"]
    head_dim = kv[P + "attention.key_length"]
    n_exp = kv[P + "expert_count"]
    n_used = kv[P + "expert_used_count"]
    exp_dim = kv[P + "expert_feed_forward_length"]
    sh_dim = kv[P + "expert_shared_feed_forward_length"]
    eps = kv[P + "attention.layer_norm_rms_epsilon"]
    theta = kv[P + "rope.freq_base"]
    rot = kv[P + "rope.dimension_count"]
    interval = kv[P + "full_attention_interval"]
    conv_k = kv[P + "ssm.conv_kernel"]
    kd = kv[P + "ssm.state_size"]
    n_kh = kv[P + "ssm.group_count"]
    n_vh = kv[P + "ssm.time_step_rank"]
    inner = kv[P + "ssm.inner_size"]
    vd = inner // n_vh
    hc = kv[P + "hyper_connection.count"]
    hc_lr = kv[P + "hyper_connection.low_rank"]
    recurrent = kv[P + "attention.recurrent_layers"]
    vocab = g.tensors["token_embd.weight"][0][1]
    if a.layers:
        n_layers = min(n_layers, a.layers)
    qd = n_heads * head_dim
    if (exp_dim % 256 or dim % 256 or qd != inner or kd != 128 or vd != 128 or n_vh % n_kh or hc != 4
            or hc_lr % 32):
        raise SystemExit("unexpected shapes")
    ple_layers = kv.get(P + "ple.layers", [])
    if len(ple_layers) != 1:
        raise SystemExit("expected PLE on one layer")
    ple_layer = ple_layers[0]
    ngram = kv[P + "ple.ngram_size"]
    per_gram = kv[P + "ple.heads_per_ngram"]
    ple_taps = kv[P + "ple.conv_kernel"]
    ple_eos = kv[P + "ple.eos_token_id"]
    ple_hd = kv[P + "embedding_length_per_layer_input"]
    mult = kv[P + "ple.layer_multipliers"]
    h_off = kv[P + "ple.head_offsets"]
    h_size = kv[P + "ple.head_vocab_sizes"]
    n_ple = (ngram - 1) * per_gram
    if ngram != 3 or len(mult) != ngram or len(h_off) != n_ple or len(h_size) != n_ple or n_ple * ple_hd != dim:
        raise SystemExit("unexpected PLE parameters")
    t_rows, t_dim, t_type, t_off, t_size = table_info(a.table)
    if t_dim != ple_hd or t_type != IQ4_NL or t_rows < max(o + s for o, s in zip(h_off, h_size)):
        raise SystemExit(f"{a.table}: not the n-gram table of this model ({t_rows} x {t_dim}, type {t_type})")
    idx_heads = kv[P + "attention.indexer.head_count"]
    idx_dim = kv[P + "attention.indexer.key_length"]
    idx_top = kv[P + "attention.indexer.top_k"]
    ratios = [r for r in kv[P + "attention.compress_ratios"] if r]
    idx_block = ratios[0] if ratios else 0
    conv_ch = 2 * n_kh * kd + inner
    hcd = hc * dim
    tok_blob = ew.build_tokenizer_blob(a.tokenizer, vocab)
    chat, eot = eq.chat_tokens(a.tokenizer)
    tj = json.load(open(a.tokenizer, encoding="utf-8"))
    tokf = TOKF_MARKS | TOKF_NO_NFC * (tj.get("normalizer") is None)
    tokf |= TOKF_IGNORE_MERGES * bool(tj["model"].get("ignore_merges"))
    hq = np.arange(qd * 2).reshape(n_heads, 2, head_dim)
    q_rows, gate_rows = hq[:, 0].reshape(-1), hq[:, 1].reshape(-1)
    t0 = time.time()
    rec = [] if a.exact_map else None
    with open(a.out, "wb") as raw_out:
        out = Recorder(ew.Summed(raw_out), rec)
        out.write(b"\0" * HEADER_V7)
        off_tok = ew.pad64(out)
        out.write(tok_blob)
        off_emb = ew.pad64(out)
        print(f"embedding {vocab} x {dim}: Q8_0", flush=True)
        out.write(q8_rows(g, "token_embd.weight"))
        eat("token_embd.weight")
        off_desc = ew.pad64(out)
        out.write(b"\0" * (8 * DESC * n_layers))
        off_desc7 = ew.pad64(out)
        out.write(b"\0" * (8 * DESC * n_layers))
        descs, descs7 = [], []
        flags7 = F7_SIGMOID_GATE | F7_PLE | F7_DENSE_6BIT

        def dense(name, perm=None):
            nonlocal flags7
            data = q8_rows(g, name, perm)
            K = g.tensors[name][0][0]
            codes = np.frombuffer(data, np.int8).reshape(-1, K + K // 16)[:, :K]
            if codes.min() < -32 or codes.max() > 31:
                flags7 &= ~F7_DENSE_6BIT
            return data

        for l in range(n_layers):
            b = f"blk.{l}."
            attn = not recurrent[l]
            if attn != (b + "attn_q.weight" in g.tensors) or attn != ((l + 1) % interval == 0):
                raise SystemExit(f"layer {l}: not the expected kind")
            d = [0] * DESC
            d7 = [0] * DESC
            d[0] = eq.KIND_ATTENTION if attn else eq.KIND_DELTANET

            def put(desc, slot, data):
                desc[slot] = ew.pad64(out)
                out.write(data if isinstance(data, bytes) else np.ascontiguousarray(data).tobytes())

            if attn:
                put(d, 3, f32(g, b + "attn_q_norm.weight"))
                put(d, 4, f32(g, b + "attn_k_norm.weight"))
                d[5] = ew.pad64(out)
                out.write(dense(b + "attn_q.weight", q_rows))
                out.write(dense(b + "attn_k.weight"))
                out.write(dense(b + "attn_v.weight"))
                out.write(dense(b + "attn_q.weight", gate_rows))
                put(d, 8, dense(b + "attn_output.weight"))
                if b + "indexer.q_proj.weight" in g.tensors:
                    flags7 |= F7_QSA
                    put(d7, 12, f32(g, b + "indexer.q_proj.weight"))
                    put(d7, 13, f32(g, b + "indexer.k_proj.weight"))
                    put(d7, 14, f32(g, b + "indexer.q_norm.weight"))
                    put(d7, 15, f32(g, b + "indexer.k_norm.weight"))
            else:
                put(d, 3, f32(g, b + "ssm_norm.weight"))
                put(d, 5, dense(b + "attn_qkv_gate.weight"))
                put(d, 6, f32(g, b + "ssm_beta_alpha.weight"))
                put(d, 7, f32(g, b + "ssm_conv1d.weight").reshape(conv_ch, conv_k).T)
                put(d, 8, dense(b + "ssm_out.weight"))
                d[9] = ew.pad64(out)
                out.write(f32(g, b + "ssm_dt.bias").tobytes())
                out.write(f32(g, b + "ssm_a").tobytes())
            put(d, 10, f32(g, b + "ffn_gate_inp.weight"))
            d[11] = ew.pad64(out)
            out.write(dense(b + "ffn_gate_shexp.weight"))
            out.write(dense(b + "ffn_up_shexp.weight"))
            put(d, 12, dense(b + "ffn_down_shexp.weight"))
            put(d, 13, f32(g, b + "ffn_gate_inp_shexp.weight"))
            for k, part in ((0, "attn"), (3, "ffn")):
                put(d7, k, f32(g, b + f"hc_{part}_norm.weight"))
                put(d7, k + 1, dense(b + f"hc_{part}_down_inject.weight"))
                put(d7, k + 2, dense(b + f"hc_{part}_up.weight"))
            if l == ple_layer:
                put(d7, 6, f32(g, b + "ple_key.weight"))
                put(d7, 7, f32(g, b + "ple_value.weight"))
                put(d7, 8, f32(g, b + "ple_norm_key.weight"))
                put(d7, 9, f32(g, b + "ple_norm_query.weight"))
                put(d7, 10, f32(g, b + "ple_norm_conv.weight"))
                put(d7, 11, f32(g, b + "ple_conv1d.weight").reshape(hcd, ple_taps).T)
            descs.append(d)
            descs7.append(d7)
            eat(*(n for n in g.tensors if n.startswith(b) and "_exps." not in n))
        if ple_layer >= n_layers:
            flags7 &= ~F7_PLE
        off_fin = []
        for n in ("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"):
            off_fin.append(ew.pad64(out))
            out.write(f32(g, n).tobytes() if n.endswith("norm.weight") else dense(n))
        table = []
        for l in range(n_layers):
            b = f"blk.{l}."
            off_gu = ew.pad64(out)
            for e in range(n_exp):
                rows = (e * exp_dim, (e + 1) * exp_dim)
                gm, t_g = expert_matrix(g, b + "ffn_gate_exps.weight", rows, not a.iq4xs_as_q8)
                um, t_u = expert_matrix(g, b + "ffn_up_exps.weight", rows, not a.iq4xs_as_q8)
                if t_g != t_u:
                    raise SystemExit(f"layer {l}: gate and up of different types")
                out.write(gm)
                out.write(um)
            off_down = ew.pad64(out)
            for e in range(n_exp):
                dm, t_d = expert_matrix(g, b + "ffn_down_exps.weight", (e * dim, (e + 1) * dim),
                                        not a.iq4xs_as_q8)
                out.write(dm)
            table.append((off_gu, off_down, t_g, t_d))
            eat(b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight", b + "ffn_down_exps.weight")
            name = {em.TYPE_Q4_K: "Q4_K", em.TYPE_Q8_0: "Q8_0", TYPE_IQ4_XS: "IQ4_XS", TYPE_Q5_K: "Q5_K"}
            print(f"layer {l + 1}/{n_layers} ({'attention' if descs[l][0] else 'DeltaNet'}): gate/up "
                  f"{name[t_g]}, down {name[t_d]}, {out.tell() / 2**30:.2f} GiB, {time.time() - t0:.0f} s",
                  flush=True)
        off_table = ew.pad64(out)
        for row in table:
            out.write(struct.pack("<QQIIQ", *row, 0))
        off_lm = ew.pad64(out)
        if raw(g, "output.weight")[3] == Q6_K:
            print(f"LM head {vocab} x {dim}: Q6_K, exactly", flush=True)
            out.write(q6k_rows(g, "output.weight"))
            flags7 |= F7_LMH_Q6K
        else:
            print(f"LM head {vocab} x {dim}: Q8_0", flush=True)
            out.write(q8_rows(g, "output.weight"))
        print(f"dense rows: {'6-bit codes' if flags7 & F7_DENSE_6BIT else 'Q8_0'}", flush=True)
        eat("output.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight")
        size = ew.pad64(out)
        out.seek(off_desc)
        for d in descs:
            out.write(struct.pack(f"<{DESC}Q", *d))
        out.seek(off_desc7)
        for d in descs7:
            out.write(struct.pack(f"<{DESC}Q", *d))
        flags = ew.FLAG_QK_NORM | ew.FLAG_FP16_SCALES | em.FLAG_MOE | eq.FLAG_HYBRID
        hdr = struct.pack("<4sIIIIIIIIIffIIIIQQQQQQQI4s", ew.MAGIC, VERSION_V7, dim, n_used * exp_dim, n_layers,
                          n_heads, n_kv, head_dim, vocab, 262144, eps, theta, chat[1], eot, ew.HT_MASK, flags,
                          off_tok, off_emb, off_desc, 8 * DESC, 0, size, off_lm, 0, b"\0" * 4)
        hdr += struct.pack("<IIIIQ", n_exp, n_used, exp_dim, 1, off_table)
        hdr += b"\0" * (160 - len(hdr))
        hdr += struct.pack("<7I", rot, sh_dim, n_kh, n_vh, kd, vd, conv_k)
        hdr += b"\0" * (192 - len(hdr))
        hdr += struct.pack("<8I", *chat)
        hdr += struct.pack("<IIII", tokf, hc, hc_lr, flags7)
        hdr += struct.pack("<QQ", off_desc7, out.f.crc)
        hdr += struct.pack("<3Q", *off_fin)
        hdr += struct.pack("<6I", ple_layer, ngram, per_gram, ple_taps, ple_eos, ple_hd)
        hdr += struct.pack(f"<{ngram}Q", *mult)
        hdr += struct.pack(f"<{n_ple}I", *h_off) + struct.pack(f"<{n_ple}I", *h_size)
        hdr += struct.pack("<QQQI", t_rows, t_off, t_size, t_type)
        hdr += struct.pack("<4I", idx_heads, idx_dim, idx_top, idx_block)
        assert len(hdr) <= HEADER_V7, len(hdr)
        out.seek(0)
        out.write(hdr + b"\0" * (HEADER_V7 - len(hdr)))
    if rec is not None:
        json.dump(rec, open(a.exact_map, "w"))
    print(f"{a.out}: {size / 2**30:.2f} GiB, {n_layers} layers, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
