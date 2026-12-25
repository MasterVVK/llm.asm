#!/usr/bin/env python3
"""
Export Qwen3-0.6B (BF16 safetensors + tokenizer.json) into a compact,
64-byte aligned, directly mmap-able .asmbin file for pure x86-64 asm-llm.

Weight format: Per-row split Q8_0 (block size = 32, symmetric int8 in [-127, 127]):
  Each row of K elements (K multiple of 32) is stored as:
    - v2 (--scale-dtype fp16, default): [K int8 weights][K/32 * 2B fp16 scales]
      For Qwen3-0.6B (K in {1024, 2048, 3072}), row strides are {1088, 2176, 3264} B.
    - v1 (--scale-dtype fp32):          [K int8 weights][K/32 * 4B fp32 scales]
      For Qwen3-0.6B (K in {1024, 2048, 3072}), row strides are {1152, 2304, 3456} B.
  Every row stride is an exact multiple of 64 bytes, ensuring 32-byte aligned AVX2 loads.

Q4_0 / Q4_K (--quant q4_0 | q4_k, .asmbin v4, FP16 scales only): the format of
upstream alesha-pro/llm.asm (export_weights.py, MIT), byte for byte, so files
from either exporter load in either program. Each row of K elements is
[K/2 packed bytes][K/16 bytes of scales] (stride 9*K/16). The packed bytes come
in 64-weight groups of 32 bytes: byte j of group g holds weight 64g+j in its
low nibble and weight 64g+32+j in its high nibble.
  Q4_0: per 32 weights an fp16 scale d; code c in [0, 15] is w = (c - 8) * d.
  Q4_K: per 256 weights a 16-byte header: fp16 d, fp16 dmin, 8 bytes
    (sc_j & 15) | (m_j & 15) << 4, and a u32 whose bits 2j..2j+1 are sc_j >> 4
    and bits 16+2j..17+2j are m_j >> 4 (6-bit sc_j, m_j for the 32-weight
    sub-block j); code q in [0, 15] is w = d * sc_j * q - dmin * m_j.
Header: offset 112 is a u64 offset of an untied lm_head (Qwen3-8B; 0 when the
embedding is tied), offset 120 a u32 mask of the projections that are
Q4 (bit i: q, k, v, o, gate, up, down), flags FLAG_Q4_LAYERS / FLAG_Q4_EMBED
(the tied embedding is Q4_0) / FLAG_Q4K (the Q4 projections are Q4_K).
An untied lm_head is a Q8_0 [vocab, dim] matrix with the embedding's row
layout, 64-byte aligned after the final norm, and FLAG_TIED_EMB is clear; as
in upstream's exporter, it is always Q8_0 and the embedding of such a model
is never Q4.
"""

import argparse
import json
import os
import struct
import time
import zlib
import numpy as np

MAGIC = b"ASML"
VERSION_V1 = 1
VERSION_V2 = 2
VERSION_V4 = 4
FLAG_TIED_EMB = 1
FLAG_QK_NORM = 2
FLAG_FP16_SCALES = 4
FLAG_Q4_LAYERS = 8
FLAG_Q4_EMBED = 16
FLAG_Q4K = 32
CHUNK_ELEMS = 1 << 23  # elements quantized per step of a Q4 matrix (bounds peak RAM)
HEADER_SIZE = 128
TOK_HEADER_SIZE = 64
HT_BITS = 19
HT_SIZE = 1 << HT_BITS  # 524,288 slots for 151,387 merges (load factor ~0.289)
HT_MASK = HT_SIZE - 1
FIB_MULT = 0x9E3779B97F4A7C15


def align64(n: int) -> int:
    return (n + 63) & ~63


def pad64(f) -> int:
    pos = f.tell()
    aligned = align64(pos)
    if aligned > pos:
        f.write(b"\x00" * (aligned - pos))
    return aligned


class Summed:
    """An output file, and the CRC-32 of all that was written to it. The headers of
    .asmbin v6 and v7 and of the MTP file have it: the engine tells files of one
    size apart by it (a text kept with one of them is not for the other)"""

    def __init__(self, f):
        self.f, self.crc = f, 0

    def write(self, data):
        self.crc = zlib.crc32(data, self.crc)
        return self.f.write(data)

    def tell(self):
        return self.f.tell()

    def seek(self, *a):
        return self.f.seek(*a)


def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def load_safetensors_header(path: str):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    data_offset = 8 + hdr_len
    return hdr, data_offset


def read_tensor_f32(f, hdr, data_offset: int, name: str) -> np.ndarray:
    meta = hdr[name]
    dtype = meta["dtype"]
    shape = tuple(meta["shape"])
    start, end = meta["data_offsets"]
    f.seek(data_offset + start)
    raw = f.read(end - start)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    raise ValueError(f"Unsupported dtype {dtype} for tensor {name}")


class Checkpoint:
    """BF16/F16/F32 safetensors checkpoint, single file or sharded (model.safetensors.index.json)."""

    def __init__(self, model_dir: str):
        single = os.path.join(model_dir, "model.safetensors")
        if os.path.exists(single):
            paths = [single]
        else:
            with open(os.path.join(model_dir, "model.safetensors.index.json"), "r") as f:
                weight_map = json.load(f)["weight_map"]
            paths = [os.path.join(model_dir, p) for p in sorted(set(weight_map.values()))]
        self.tensors = {}
        self.files = {}
        for path in paths:
            hdr, data_offset = load_safetensors_header(path)
            for name, meta in hdr.items():
                if name != "__metadata__":
                    self.tensors[name] = (path, meta, data_offset)

    def has(self, name: str) -> bool:
        return name in self.tensors

    def shape(self, name: str) -> tuple:
        return tuple(self.tensors[name][1]["shape"])

    def read(self, name: str) -> np.ndarray:
        path, meta, data_offset = self.tensors[name]
        f = self.files.get(path) or self.files.setdefault(path, open(path, "rb"))
        return read_tensor_f32(f, {name: meta}, data_offset, name)


def quantize_matrix_q8_0_row_split(w: np.ndarray, scale_dtype: str = "fp16") -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q8_0 bytes."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 32 == 0, f"K={K} must be a multiple of 32"
    nb = K // 32
    blocks = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    amax = np.max(np.abs(blocks), axis=2)  # [M, nb]
    scale_f32 = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(0.0)).astype(np.float32)
    if scale_dtype == "fp16":
        scale_f16 = scale_f32.astype(np.float16)
        scale_eff = scale_f16.astype(np.float32)
        inv_scale = np.where(scale_eff > 0.0, np.float32(1.0) / scale_eff, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
        scale_bytes_per_block = 2
    elif scale_dtype == "fp32":
        inv_scale = np.where(scale_f32 > 0.0, np.float32(1.0) / scale_f32, np.float32(0.0)).astype(np.float32)
        q = np.clip(np.rint(blocks * inv_scale[:, :, None]), -127, 127).astype(np.int8)
        s_bytes = scale_f32.astype("<f4").view(np.uint8).reshape(M, nb * 4)
        scale_bytes_per_block = 4
    else:
        raise ValueError(f"Unsupported scale_dtype: {scale_dtype}")
    q_flat = q.reshape(M, K)  # [M, K] int8
    # Pack each row contiguously: [K int8][nb*scale_bytes_per_block scale bytes]
    row_packed = np.concatenate([q_flat.view(np.uint8), s_bytes], axis=1)
    assert row_packed.shape == (M, K + nb * scale_bytes_per_block)
    return row_packed.tobytes()


# The engine's tokenizer (shared/tokenizer.asm, aarch64/tokenizer.s) runs this
# pre-tokenizer pattern, with \p{N} for Qwen3 and \p{N}{1,3} for LFM2, and
# takes these added tokens out of the text first; it would encode text of
# another tokenizer.json differently from the Hugging Face tokenizer.
PRETOKENIZER = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}%s| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
QWEN3_ADDED = list(range(151643, 151669))


# Q4_0 and Q4_K quantizers: the code of upstream export_weights.py (MIT),
# unchanged, so both exporters write the same bytes.
Q4_SEARCH_T = (-8.0, -8.5, -8.25, -7.75, -7.5, -7.25, -7.0, 7.0, 7.25, 7.5, 6.75)
Q4_SEARCH_T_WIDE = tuple(-8.0 + 0.1 * k for k in range(-9, 10)) + (7.0, 7.25, 7.5, 6.75)


def _quantize_q4_0_rows(w: np.ndarray, search: str, imp=None) -> bytes:
    M, K = w.shape
    nb = K // 32
    x = w.reshape(M, nb, 32).astype(np.float32, copy=False)
    idx = np.argmax(np.abs(x), axis=2)[:, :, None]
    m = np.take_along_axis(x, idx, axis=2)  # signed max-abs value per block [M, nb, 1]
    safe_m = np.where(m == 0.0, np.float32(1.0), m)
    if imp is not None:
        # llama.cpp-style importance weights: imatrix[j] * sqrt(sigma2 + x^2)
        sigma2 = np.mean(x * x, axis=(1, 2), keepdims=True)
        wts = imp.reshape(1, nb, 32).astype(np.float32) * np.sqrt(sigma2 + x * x)
        ts = Q4_SEARCH_T_WIDE
    else:
        wts = None
        ts = (-8.0,) if search == "none" else Q4_SEARCH_T
    best_d = None
    best_score = None
    for t in ts:
        q = np.clip(np.rint(x * (np.float32(t) / safe_m)), -8, 7)
        wq = q if wts is None else wts * q
        sxq = np.sum(x * wq, axis=2)
        sqq = np.sum(q * wq, axis=2)
        if search == "none" and wts is None:
            d = (m[:, :, 0] / np.float32(t)).astype(np.float32)
            score = np.zeros_like(d)
        else:
            d = np.where(sqq > 0, sxq / np.where(sqq > 0, sqq, 1.0), 0.0).astype(np.float32)
            score = np.where(sqq > 0, sxq * sxq / np.where(sqq > 0, sqq, 1.0), 0.0)
        if best_d is None:
            best_d, best_score = d, score
        else:
            better = score > best_score
            best_d = np.where(better, d, best_d)
            best_score = np.where(better, score, best_score)
    d16 = np.where(m[:, :, 0] == 0.0, 0.0, best_d).astype(np.float16)
    d_eff = d16.astype(np.float32)
    inv = np.where(d_eff != 0.0, np.float32(1.0) / np.where(d_eff == 0.0, 1.0, d_eff), 0.0).astype(np.float32)
    q = np.clip(np.rint(x * inv[:, :, None]), -8, 7).astype(np.int16)
    c = (q + 8).astype(np.uint8).reshape(M, K // 64, 2, 32)
    packed = (c[:, :, 0, :] | (c[:, :, 1, :] << 4)).astype(np.uint8).reshape(M, K // 2)
    s_bytes = d16.astype("<f2").view(np.uint8).reshape(M, nb * 2)
    return np.concatenate([packed, s_bytes], axis=1).tobytes()

def quantize_matrix_q4_0_row_split(w: np.ndarray, search: str = "rmse", imp=None) -> bytes:
    """Quantize [M, K] float32 matrix into per-row split Q4_0 bytes (see module doc).
    imp: optional [K] importance (mean x^2 of the input channel, from make_imatrix.py)."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 64 == 0, f"K={K} must be a multiple of 64 for Q4_0"
    if imp is not None:
        assert imp.shape == (K,), f"imatrix shape {imp.shape} != ({K},)"
        imp = np.maximum(imp.astype(np.float32), np.float32(1e-10))
    rows = max(1, CHUNK_ELEMS // K)
    out = b"".join(_quantize_q4_0_rows(w[r : r + rows], search, imp) for r in range(0, M, rows))
    assert len(out) == M * (K // 2 + K // 16)
    return out

def dequantize_q4_0_rows(buf: bytes, M: int, K: int) -> np.ndarray:
    """Reference decoder for Q4_0 row-split bytes -> [M, K] float32."""
    a = np.frombuffer(buf, dtype=np.uint8).reshape(M, K // 2 + K // 16)
    packed = a[:, : K // 2].reshape(M, K // 64, 32)
    d = a[:, K // 2 :].copy().view("<f2").astype(np.float32).reshape(M, K // 32)
    lo = (packed & 0x0F).astype(np.int8) - 8
    hi = (packed >> 4).astype(np.int8) - 8
    q = np.stack([lo, hi], axis=2).reshape(M, K // 32, 32).astype(np.float32)
    return (q * d[:, :, None]).reshape(M, K)


def _qkx_search(x, wts, nmax=15, rmin=-1.0, rdelta=0.1, nstep=20):
    """Vectorized llama.cpp make_qkx2_quants: per 32-block (scale>=0, minv>=0) for
    w ~= scale*q - minv, q in [0, nmax], minimizing the weighted squared error."""
    xmin = np.minimum(np.min(x, axis=-1, keepdims=True), 0.0)
    xmax = np.max(x, axis=-1, keepdims=True)
    rng = np.where(xmax - xmin > 0, xmax - xmin, 1.0)
    sw = np.sum(wts, axis=-1, keepdims=True)
    sx = np.sum(wts * x, axis=-1, keepdims=True)
    best_s = (rng / nmax)
    best_m = xmin
    q = np.clip(np.rint((x - xmin) * (nmax / rng)), 0, nmax)
    best_err = np.sum(wts * (best_s * q + best_m - x) ** 2, axis=-1, keepdims=True)
    for k in range(nstep + 1):
        iscale = (rmin + rdelta * k + nmax) / rng
        l = np.clip(np.rint(iscale * (x - xmin)), 0, nmax)
        sl = np.sum(wts * l, axis=-1, keepdims=True)
        sl2 = np.sum(wts * l * l, axis=-1, keepdims=True)
        sxl = np.sum(wts * x * l, axis=-1, keepdims=True)
        D = sw * sl2 - sl * sl
        ok = D > 0
        Ds = np.where(ok, D, 1.0)
        s = (sw * sxl - sx * sl) / Ds
        m = (sl2 * sx - sl * sxl) / Ds
        pos = m > 0
        s = np.where(pos, sxl / np.where(sl2 > 0, sl2, 1.0), s)
        m = np.where(pos, 0.0, m)
        err = np.sum(wts * (s * l + m - x) ** 2, axis=-1, keepdims=True)
        better = ok & (err < best_err)
        best_s = np.where(better, s, best_s)
        best_m = np.where(better, m, best_m)
        best_err = np.where(better, err, best_err)
    return np.maximum(best_s[..., 0], 0.0), np.maximum(-best_m[..., 0], 0.0)

def _quantize_q4k_rows(w: np.ndarray, imp=None) -> bytes:
    M, K = w.shape
    nsb = K // 256
    x = w.reshape(M, nsb, 8, 32).astype(np.float32, copy=False)
    if imp is not None:
        sigma2 = np.mean(x * x, axis=(1, 2, 3), keepdims=True)
        wts = imp.reshape(1, nsb, 8, 32).astype(np.float32) * np.sqrt(sigma2 + x * x)
    else:
        av = np.sqrt(np.mean(x * x, axis=-1, keepdims=True))
        wts = av + np.abs(x)
    sc, mn = _qkx_search(x, wts)                       # [M, nsb, 8]
    d = (np.max(sc, axis=-1) / 63.0).astype(np.float16)    # [M, nsb]
    dm = (np.max(mn, axis=-1) / 63.0).astype(np.float16)
    df, dmf = d.astype(np.float32)[..., None], dm.astype(np.float32)[..., None]
    scq = np.clip(np.rint(sc / np.where(df > 0, df, 1.0)), 0, 63).astype(np.uint32)
    mnq = np.clip(np.rint(mn / np.where(dmf > 0, dmf, 1.0)), 0, 63).astype(np.uint32)
    s_eff = (df * scq)[..., None]                      # [M, nsb, 8, 1]
    m_eff = (dmf * mnq)[..., None]
    q = np.clip(np.rint((x + m_eff) / np.where(s_eff > 0, s_eff, 1.0)), 0, 15)
    q = np.where(s_eff > 0, q, 0).astype(np.uint8).reshape(M, K // 64, 2, 32)
    packed = (q[:, :, 0, :] | (q[:, :, 1, :] << 4)).astype(np.uint8).reshape(M, K // 2)
    hdr = np.zeros((M, nsb, 16), dtype=np.uint8)
    hdr[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(M, nsb, 2)
    hdr[:, :, 2:4] = dm.astype("<f2").view(np.uint8).reshape(M, nsb, 2)
    hdr[:, :, 4:12] = ((scq & 15) | ((mnq & 15) << 4)).astype(np.uint8)
    sh = np.arange(8, dtype=np.uint32) * 2
    hi = np.sum(((scq >> 4) & 3) << sh, axis=-1) + np.sum(((mnq >> 4) & 3) << (sh + 16), axis=-1)
    hdr[:, :, 12:16] = hi.astype("<u4").view(np.uint8).reshape(M, nsb, 4)
    return np.concatenate([packed, hdr.reshape(M, nsb * 16)], axis=1).tobytes()

def quantize_matrix_q4k_row_split(w: np.ndarray, imp=None) -> bytes:
    """Quantize [M, K] float32 into per-row split Q4_K (asm layout, see above)."""
    assert w.ndim == 2
    M, K = w.shape
    assert K % 256 == 0, f"K={K} must be a multiple of 256 for Q4_K"
    if imp is not None:
        assert imp.shape == (K,), f"imatrix shape {imp.shape} != ({K},)"
        imp = np.maximum(imp.astype(np.float32), np.float32(1e-10))
    rows = max(1, CHUNK_ELEMS // K)
    out = b"".join(_quantize_q4k_rows(w[r : r + rows], imp) for r in range(0, M, rows))
    assert len(out) == M * (K // 2 + K // 16)
    return out

def dequantize_q4k_rows(buf: bytes, M: int, K: int) -> np.ndarray:
    """Reference decoder for Q4_K (asm layout) row-split bytes -> [M, K] float32."""
    nsb = K // 256
    a = np.frombuffer(buf, dtype=np.uint8).reshape(M, K // 2 + K // 16)
    packed = a[:, : K // 2].reshape(M, K // 64, 32)
    lo = packed & 0x0F
    hi = packed >> 4
    q = np.stack([lo, hi], axis=2).reshape(M, nsb, 8, 32).astype(np.float32)
    h = a[:, K // 2 :].reshape(M, nsb, 16)
    d = h[:, :, 0:2].copy().view("<f2").astype(np.float32)          # [M, nsb, 1]
    dm = h[:, :, 2:4].copy().view("<f2").astype(np.float32)
    b = h[:, :, 4:12].astype(np.uint32)
    hb = h[:, :, 12:16].copy().view("<u4").astype(np.uint32)        # [M, nsb, 1]
    sh = np.arange(8, dtype=np.uint32) * 2
    sc = (b & 15) | (((hb >> sh) & 3) << 4)
    mn = (b >> 4) | (((hb >> (sh + 16)) & 3) << 4)
    s_eff = (d * sc)[..., None]
    m_eff = (dm * mn)[..., None]
    return (q * s_eff - m_eff).reshape(M, K)

def q4_row_stride(k: int) -> int:
    """Q4_0 / Q4_K row bytes: packed nibbles + fp16 scales. K must be a multiple of 64."""
    return (k >> 1) + (k >> 4)


def check_tokenizer(tok_json_path: str, digits: str, added_ids: list) -> None:
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tok = json.load(f)
    pre = tok.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers") or [{}, {}]
    model = tok["model"]
    added = tok.get("added_tokens", [])
    ok = (
        pre.get("type") == "Sequence"
        and len(steps) == 2
        and steps[0].get("type") == "Split"
        and steps[0].get("pattern", {}).get("Regex") == PRETOKENIZER % digits
        and steps[0].get("behavior") == "Isolated"
        and not steps[0].get("invert")
        and steps[1].get("type") == "ByteLevel"
        and not steps[1].get("use_regex")
        and model.get("type") == "BPE"
        and not model.get("ignore_merges")
        and not model.get("byte_fallback")
        and sorted(a["id"] for a in added) == added_ids
        and not any(a["lstrip"] or a["rstrip"] or a["single_word"] for a in added)
    )
    if not ok:
        raise ValueError("tokenizer.json differs from the tokenizer the engine implements")


def build_tokenizer_blob(tok_json_path: str, vocab_size: int) -> bytes:
    with open(tok_json_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    vocab = tj["model"]["vocab"]
    merges = tj["model"]["merges"]
    added_tokens = tj.get("added_tokens", [])

    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    # 1. byte_to_tok[256]
    byte_to_tok = np.array([vocab[b2u[b]] for b in range(256)], dtype=np.uint32)

    # 2. Raw decoded UTF-8 byte string for every token ID 0..vocab_size-1
    tok_raw = [b""] * vocab_size
    for piece, tid in vocab.items():
        if tid < vocab_size:
            tok_raw[tid] = bytes(u2b[ch] for ch in piece)
    for at in added_tokens:
        tid = at["id"]
        if tid < vocab_size:
            tok_raw[tid] = at["content"].encode("utf-8")

    tok_offsets = np.zeros(vocab_size + 1, dtype=np.uint32)
    chunks = []
    cur = 0
    for tid in range(vocab_size):
        b = tok_raw[tid]
        tok_offsets[tid] = cur
        chunks.append(b)
        cur += len(b)
    tok_offsets[vocab_size] = cur
    tok_bytes = b"".join(chunks)

    # 3. Pre-built Fibonacci-hashed open-addressing merge table
    # Entry layout (16 bytes): <Q key, <I merged_id, <I rank (0xFFFFFFFF = empty)
    ht_keys = np.zeros(HT_SIZE, dtype=np.uint64)
    ht_merged = np.zeros(HT_SIZE, dtype=np.uint32)
    ht_rank = np.full(HT_SIZE, 0xFFFFFFFF, dtype=np.uint32)

    max_probe = 0
    total_probes = 0
    for rank, m in enumerate(merges):
        if isinstance(m, list):
            a, b = m[0], m[1]
        else:
            a, b = m.split(" ")
        ia = vocab[a]
        ib = vocab[b]
        ic = vocab[a + b]
        key = (ia << 32) | ib
        slot = ((key * FIB_MULT) & 0xFFFFFFFFFFFFFFFF) >> (64 - HT_BITS)
        probes = 1
        while ht_rank[slot] != 0xFFFFFFFF:
            slot = (slot + 1) & HT_MASK
            probes += 1
        ht_keys[slot] = key
        ht_merged[slot] = ic
        ht_rank[slot] = rank
        total_probes += probes
        if probes > max_probe:
            max_probe = probes

    print(
        f"Tokenizer: {len(merges)} merges in {HT_SIZE} slots "
        f"(load={len(merges)/HT_SIZE:.3f}, avg_probe={total_probes/len(merges):.2f}, max_probe={max_probe}), "
        f"tok_bytes={len(tok_bytes):,} B"
    )

    # Pack structured array for merge table
    ht_dtype = np.dtype([("key", "<u8"), ("merged_id", "<u4"), ("rank", "<u4")])
    ht_arr = np.empty(HT_SIZE, dtype=ht_dtype)
    ht_arr["key"] = ht_keys
    ht_arr["merged_id"] = ht_merged
    ht_arr["rank"] = ht_rank
    ht_bytes = ht_arr.tobytes()

    # Lay out sub-sections inside tokenizer blob (all 64-byte aligned relative to blob start)
    off_byte_to_tok = TOK_HEADER_SIZE
    off_tok_offsets = align64(off_byte_to_tok + byte_to_tok.nbytes)
    off_tok_bytes = align64(off_tok_offsets + tok_offsets.nbytes)
    off_merge_ht = align64(off_tok_bytes + len(tok_bytes))
    total_tok_size = align64(off_merge_ht + len(ht_bytes))

    buf = bytearray(total_tok_size)
    struct.pack_into(
        "<QQQQ",
        buf,
        0,
        off_byte_to_tok,
        off_tok_offsets,
        off_tok_bytes,
        off_merge_ht,
    )
    buf[off_byte_to_tok : off_byte_to_tok + byte_to_tok.nbytes] = byte_to_tok.tobytes()
    buf[off_tok_offsets : off_tok_offsets + tok_offsets.nbytes] = tok_offsets.tobytes()
    buf[off_tok_bytes : off_tok_bytes + len(tok_bytes)] = tok_bytes
    buf[off_merge_ht : off_merge_ht + len(ht_bytes)] = ht_bytes
    return bytes(buf)


Q8_KEEP_GROUPS = {"qkv": 0x07, "o": 0x08, "gate_up": 0x30, "down": 0x40}


def quantize_rows(w: np.ndarray, kind: str, q4_search: str = "rmse", imp=None,
                  scale_dtype: str = "fp16") -> bytes:
    """Rows of w in the given weight type ("q8_0", "q4_0" or "q4_k")."""
    if kind == "q8_0":
        return quantize_matrix_q8_0_row_split(w, scale_dtype=scale_dtype)
    if imp is not None:
        imp = np.asarray(imp, dtype=np.float32)
    if kind == "q4_0":
        return quantize_matrix_q4_0_row_split(w, search=q4_search, imp=imp)
    return quantize_matrix_q4k_row_split(w, imp=imp)


def write_rows(out, w: np.ndarray, kind: str, q4_search: str = "rmse", imp=None,
               scale_dtype: str = "fp16"):
    """Quantize the rows of w (quantize_rows) a block of rows at a time: the
    bytes do not depend on the block size, the peak RAM does."""
    step = max(1, CHUNK_ELEMS // w.shape[1])
    for r0 in range(0, w.shape[0], step):
        out.write(quantize_rows(w[r0 : r0 + step], kind, q4_search, imp, scale_dtype))


def export_model(model_dir: str, out_path: str, max_seq_len: int = 4096, scale_dtype: str = "fp16",
                 quant: str = "q8_0", embed_quant: str = "q8_0", q4_search: str = "rmse",
                 q8_keep=(), imatrix=None):
    t0 = time.time()
    use_fp16 = scale_dtype == "fp16"
    version = VERSION_V2 if use_fp16 else VERSION_V1
    q4_mask = 0x7F if quant in ("q4_0", "q4_k") else 0
    for g in q8_keep:
        if g not in Q8_KEEP_GROUPS:
            raise SystemExit(f"unknown --q8-keep group {g!r} (use qkv,o,gate_up,down)")
        q4_mask &= ~Q8_KEEP_GROUPS[g]
    q4_embed = embed_quant == "q4_0"
    if q4_mask or q4_embed:
        if not use_fp16:
            raise SystemExit("Q4_0 / Q4_K need --scale-dtype fp16")
        version = VERSION_V4
    with open(os.path.join(model_dir, "config.json"), "r") as f:
        cfg = json.load(f)

    dim = int(cfg["hidden_size"])
    hidden_dim = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    vocab_size = int(cfg["vocab_size"])
    rms_norm_eps = float(cfg["rms_norm_eps"])
    rope_theta = float(cfg["rope_theta"])
    tie_emb = bool(cfg.get("tie_word_embeddings", True))
    if q4_embed and not tie_emb:
        raise SystemExit("a Q4 embedding / LM head needs tied embeddings; "
                         "an untied lm_head is always written Q8_0")
    need = 256 if quant == "q4_k" else 64
    q4_ks = [k for k, bits in ((dim, 0x37), (n_heads * head_dim, 0x08), (hidden_dim, 0x40))
             if q4_mask & bits] + ([dim] if q4_embed else [])
    if any(k % need for k in q4_ks):
        raise SystemExit(f"Q4 needs K to be a multiple of {need}; got {q4_ks}")
    im = None
    if imatrix:
        im = np.load(imatrix)
        print(f"Using imatrix {imatrix} ({int(im['ntokens'])} calibration tokens)")
        if f"{n_layers - 1}.down" not in im.files:
            raise SystemExit("imatrix does not match this model")

    tok_path = os.path.join(model_dir, "tokenizer.json")
    ck = Checkpoint(model_dir)
    if not tie_emb:
        # checked before the output file is written
        if not ck.has("lm_head.weight"):
            raise SystemExit("tie_word_embeddings is false but the checkpoint has no lm_head.weight")
        if ck.shape("lm_head.weight") != (vocab_size, dim):
            raise SystemExit(f"lm_head.weight: got {ck.shape('lm_head.weight')}, "
                             f"expected (vocab_size={vocab_size}, hidden_size={dim})")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    check_tokenizer(tok_path, "", QWEN3_ADDED)
    tok_blob = build_tokenizer_blob(tok_path, vocab_size)

    with open(out_path, "wb") as out:
        # Reserve header
        out.write(b"\x00" * HEADER_SIZE)

        # 1. Tokenizer section
        off_tokenizer = pad64(out)
        out.write(tok_blob)

        # 2. Embeddings (also the LM head when tied)
        off_embed = pad64(out)
        emb = ck.read("model.embed_tokens.weight")
        assert emb.shape == (vocab_size, dim), f"Unexpected embed shape {emb.shape}"
        if ck.has("lm_head.weight") and tie_emb:
            lmh = ck.read("lm_head.weight")
            max_diff = float(np.max(np.abs(emb - lmh)))
            assert max_diff == 0.0, f"tie_word_embeddings=True but diff={max_diff}"
            print("Verified embed_tokens == lm_head exact (max_diff=0.0)")
            del lmh
        print(f"Quantizing embed_tokens {emb.shape} -> {embed_quant.upper()} (scale_dtype={scale_dtype}, v{version})...")
        write_rows(out, emb, embed_quant, q4_search, scale_dtype=scale_dtype)
        del emb

        # 3. Transformer layers (fixed 64-byte aligned stride)
        off_layers = pad64(out)
        layer_stride = 0
        for l in range(n_layers):
            layer_start = pad64(out)
            prefix = f"model.layers.{l}"

            # 4 FP32 norm vectors
            in_norm = ck.read(f"{prefix}.input_layernorm.weight")
            q_norm = ck.read(f"{prefix}.self_attn.q_norm.weight")
            k_norm = ck.read(f"{prefix}.self_attn.k_norm.weight")
            post_norm = ck.read(f"{prefix}.post_attention_layernorm.weight")

            assert in_norm.shape == (dim,)
            assert q_norm.shape == (head_dim,)
            assert k_norm.shape == (head_dim,)
            assert post_norm.shape == (dim,)

            out.write(in_norm.astype("<f4").tobytes())
            out.write(q_norm.astype("<f4").tobytes())
            out.write(k_norm.astype("<f4").tobytes())
            out.write(post_norm.astype("<f4").tobytes())

            # 7 projection matrices in fixed order (Q8_0, or Q4 where q4_mask has the bit)
            proj_specs = [
                (f"{prefix}.self_attn.q_proj.weight", (n_heads * head_dim, dim), "qkv"),
                (f"{prefix}.self_attn.k_proj.weight", (n_kv_heads * head_dim, dim), "qkv"),
                (f"{prefix}.self_attn.v_proj.weight", (n_kv_heads * head_dim, dim), "qkv"),
                (f"{prefix}.self_attn.o_proj.weight", (dim, n_heads * head_dim), "o"),
                (f"{prefix}.mlp.gate_proj.weight", (hidden_dim, dim), "gate_up"),
                (f"{prefix}.mlp.up_proj.weight", (hidden_dim, dim), "gate_up"),
                (f"{prefix}.mlp.down_proj.weight", (dim, hidden_dim), "down"),
            ]
            for bit, (name, expected_shape, grp) in enumerate(proj_specs):
                before = out.tell()
                pad64(out)
                if bit in (1, 2, 5) and out.tell() != before:
                    raise SystemExit(f"{name}: padding would break the fused matmul")
                mat = ck.read(name)
                assert mat.shape == expected_shape, f"{name}: got {mat.shape}, expected {expected_shape}"
                kind = (quant if q4_mask >> bit & 1 else "q8_0")
                imp = None if im is None else im[f"{l}.{grp}"]
                write_rows(out, mat, kind, q4_search, imp, scale_dtype)
                del mat

            layer_end = pad64(out)
            this_stride = layer_end - layer_start
            if l == 0:
                layer_stride = this_stride
            else:
                assert this_stride == layer_stride, f"Layer {l} stride {this_stride} != {layer_stride}"

            if (l + 1) % 7 == 0 or l == n_layers - 1:
                print(f"  Exported layer {l + 1}/{n_layers} (stride={layer_stride:,} B)")

        # 4. Final RMSNorm
        off_final_norm = pad64(out)
        final_norm = ck.read("model.norm.weight")
        assert final_norm.shape == (dim,)
        out.write(final_norm.astype("<f4").tobytes())

        # 5. Untied LM head (Qwen3-8B): Q8_0 [vocab, dim] with the embedding's
        #    row layout, as upstream's exporter writes it
        off_lm_head = 0
        if not tie_emb:
            off_lm_head = pad64(out)
            lmh = ck.read("lm_head.weight")
            print(f"Quantizing untied lm_head {lmh.shape} -> Q8_0 (scale_dtype={scale_dtype})...")
            write_rows(out, lmh, "q8_0", scale_dtype=scale_dtype)
            del lmh
        file_size = pad64(out)

        # Write 128-byte header
        flags = (FLAG_TIED_EMB if tie_emb else 0) | FLAG_QK_NORM | (FLAG_FP16_SCALES if use_fp16 else 0)
        if q4_mask:
            flags |= FLAG_Q4_LAYERS
        if q4_embed:
            flags |= FLAG_Q4_EMBED
        if q4_mask and quant == "q4_k":
            flags |= FLAG_Q4K
        eos_1 = 151645  # <|im_end|>
        eos_2 = 151643  # <|endoftext|>
        header = struct.pack(
            "<4sIIIIIIIIIffIIIIQQQQQQQI4s",
            MAGIC,
            version,
            dim,
            hidden_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_seq_len,
            rms_norm_eps,
            rope_theta,
            eos_1,
            eos_2,
            HT_MASK,
            flags,
            off_tokenizer,
            off_embed,
            off_layers,
            layer_stride,
            off_final_norm,
            file_size,
            off_lm_head,  # 112: untied Q8_0 lm_head (0 = tied embeddings)
            q4_mask,  # 120: projections stored as Q4 (.asmbin v4)
            b"\x00" * 4,
        )
        assert len(header) == HEADER_SIZE
        out.seek(0)
        out.write(header)

    dt = time.time() - t0
    print(f"\nExport complete: {out_path}")
    print(f"  Format       : .asmbin v{version} (scale_dtype={scale_dtype}, flags=0x{flags:x})")
    print(f"  Total size   : {file_size:,} bytes ({file_size / (1024**2):.2f} MiB)")
    print(f"  off_tokenizer: {off_tokenizer:,}")
    print(f"  off_embed    : {off_embed:,}")
    print(f"  off_layers   : {off_layers:,} (stride={layer_stride:,} x {n_layers})")
    print(f"  off_final_nrm: {off_final_norm:,}")
    if off_lm_head:
        print(f"  off_lm_head  : {off_lm_head:,}")
    print(f"  Elapsed      : {dt:.2f} s")


def main():
    ap = argparse.ArgumentParser(description="Export Qwen3 (0.6B, 1.7B, 4B tied; 8B untied) safetensors to .asmbin Q8_0, Q4_0 or Q4_K")
    ap.add_argument("--model-dir", default="models/qwen3-0.6b-bf16", help="Directory containing Qwen3-0.6B config.json, model.safetensors, tokenizer.json")
    ap.add_argument("--out", default="models/qwen3-0.6b-q8_0.asmbin", help="Output .asmbin path")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--scale-dtype", choices=["fp16", "fp32"], default="fp16", help="Per-block Q8_0 scale dtype (fp16 -> v2 compact, fp32 -> v1 legacy)")
    ap.add_argument("--quant", choices=["q8_0", "q4_0", "q4_k"], default="q8_0",
                    help="Weight type of the per-layer projections (q4_0 / q4_k -> .asmbin v4)")
    ap.add_argument("--embed-quant", choices=["q8_0", "q4_0"], default="q8_0",
                    help="Weight type of the tied embedding / LM head (an untied lm_head is always Q8_0)")
    ap.add_argument("--q8-keep", default="",
                    help="with --quant q4_0 / q4_k: comma list of projection groups kept Q8_0 (qkv,o,gate_up,down)")
    ap.add_argument("--q4-search", choices=["rmse", "none"], default="rmse",
                    help="Q4_0 block scale search (rmse = default, none = llama.cpp max/-8)")
    ap.add_argument("--imatrix", help="importance matrix .npz of upstream make_imatrix.py "
                    "(weights the Q4 scale search)")
    args = ap.parse_args()
    export_model(args.model_dir, args.out, args.max_seq_len, scale_dtype=args.scale_dtype,
                 quant=args.quant, embed_quant=args.embed_quant, q4_search=args.q4_search,
                 q8_keep=[g for g in args.q8_keep.split(",") if g], imatrix=args.imatrix)


if __name__ == "__main__":
    main()
