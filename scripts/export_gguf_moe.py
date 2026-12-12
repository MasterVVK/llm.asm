#!/usr/bin/env python3
"""
A Qwen3 mixture-of-experts GGUF (llama.cpp's qwen3moe, such as Qwen3-30B-A3B
in Q4_K_M) into an .asmbin v5 for asm-llm: the v4 layout of
scripts/export_weights.py (header, tokenizer, embedding, layers of one
stride, final norm, untied LM head) with a mixture of experts in place of
each layer's MLP.

Weights:
  - Q4_K tensors are repacked into the asm Q4_K rows (export_weights.py) byte
    for byte: the same d, dmin, 6-bit scales and nibbles, nothing is lost;
  - Q6_K tensors (the down projections of half the layers' experts, the LM
    head) become Q8_0 (rows of K int8 and K/32 fp16 scales);
  - attn_v must have the type of attn_q and attn_k (one fused matmul): a Q6_K
    attn_v is quantized again to Q4_K;
  - the embedding (Q4_K) becomes Q8_0: an untied model reads it by rows;
  - the norms and the router (F32) stay F32.

Layout (v5):
  header    the v4 fields (version 5, FLAG_MOE, hidden_dim = experts used *
            expert_dim for the buffers, q4_mask = q, k, v, o) and at 128: u32
            experts, u32 experts used, u32 expert_dim, u32 1 (the chosen
            experts' weights renormalized), u64 offset of the expert table;
            192 bytes
  layer     4 norm vectors (F32), q k v (Q4_K, contiguous), o (Q4_K), the
            router (F32 [experts][dim]), each 64-byte aligned
  experts   per layer, 64-byte aligned: gate and up of each expert as one
            [2 expert_dim][dim] Q4_K matrix (gate rows first), the experts
            in turn; then down [dim][expert_dim] of each expert (Q4_K, or
            Q8_0 where the file has Q6_K)
  table     per layer: u64 offset of gate/up, u64 offset of down, u32 type of
            gate/up (2 = Q4_K), u32 type of down (0 = Q8_0, 2 = Q4_K), u64 0

  python3 scripts/export_gguf_moe.py MODEL.gguf TOKENIZER.json OUT.asmbin [--layers N]

--layers keeps the first N layers (a small file for testing the engine
against scripts/ref_moe.py).
"""

import argparse
import importlib.util
import mmap
import os
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ew = load("export_weights")

GGML_F32, GGML_Q4_K, GGML_Q6_K = 0, 12, 14
BLOCK_BYTES = {GGML_Q4_K: 144, GGML_Q6_K: 210}
VERSION_V5 = 5
FLAG_MOE = 64
HEADER_V5 = 192
TYPE_Q8_0, TYPE_Q4_K = 0, 2


class GGUF:
    """The metadata and tensors of a GGUF v3 file (mmapped)."""

    def __init__(self, path):
        self.file = open(path, "rb")
        self.mm = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, n_tensors, n_kv = struct.unpack_from("<4sIQQ", self.mm, 0)
        if magic != b"GGUF" or version != 3:
            raise SystemExit(f"{path}: not a GGUF v3 file")
        self.pos = 24
        self.kv = {}
        for _ in range(n_kv):
            key = self.string()
            (t,) = self.unpack("<I")
            self.kv[key] = self.value(t)
        self.tensors = {}
        for _ in range(n_tensors):
            name = self.string()
            (nd,) = self.unpack("<I")
            dims = self.unpack("<%dQ" % nd)
            t, off = self.unpack("<IQ")
            self.tensors[name] = (dims, t, off)
        align = self.kv.get("general.alignment", 32)
        self.data = (self.pos + align - 1) // align * align

    def unpack(self, fmt):
        v = struct.unpack_from(fmt, self.mm, self.pos)
        self.pos += struct.calcsize(fmt)
        return v

    def string(self):
        (n,) = self.unpack("<Q")
        s = self.mm[self.pos:self.pos + n].decode("utf-8", "surrogatepass")
        self.pos += n
        return s

    def value(self, t):
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
        if t == 8:
            return self.string()
        if t == 9:
            at, n = self.unpack("<IQ")
            return [self.value(at) for _ in range(n)]
        return self.unpack(fmt[t])[0]

    def raw(self, name):
        """-> (bytes of the tensor as uint8, dims, type)"""
        dims, t, off = self.tensors[name]
        n = int(np.prod(dims))
        size = n * 4 if t == GGML_F32 else n // 256 * BLOCK_BYTES[t]
        start = self.data + off
        return np.frombuffer(self.mm, dtype=np.uint8, count=size, offset=start), dims, t


def q4k_scales(b):
    """6-bit scales and mins of ggml Q4_K blocks [..., 144] -> two [..., 8]."""
    q = b[..., 4:16]
    sc = np.empty(b.shape[:-1] + (8,), np.uint8)
    mn = np.empty_like(sc)
    sc[..., :4] = q[..., 0:4] & 63
    mn[..., :4] = q[..., 4:8] & 63
    sc[..., 4:] = (q[..., 8:12] & 15) | ((q[..., 0:4] >> 6) << 4)
    mn[..., 4:] = (q[..., 8:12] >> 4) | ((q[..., 4:8] >> 6) << 4)
    return sc, mn


def q4k_to_asm(raw, M, K):
    """ggml Q4_K rows [M][K] -> asm Q4_K rows: the same values, repacked."""
    nb = K // 256
    b = raw.reshape(M, nb, 144)
    sc, mn = q4k_scales(b)
    hdr = np.empty((M, nb, 16), np.uint8)
    hdr[..., 0:4] = b[..., 0:4]                         # d, dmin
    hdr[..., 4:12] = (sc & 15) | ((mn & 15) << 4)
    sh = np.arange(8, dtype=np.uint32) * 2
    hi = ((sc.astype(np.uint32) >> 4) << sh).sum(-1) | ((mn.astype(np.uint32) >> 4) << (sh + 16)).sum(-1)
    hdr[..., 12:16] = hi.astype("<u4")[..., None].view(np.uint8)
    out = np.empty((M, K // 2 + K // 16), np.uint8)
    out[:, :K // 2] = b[..., 16:144].reshape(M, K // 2)  # nibbles: the same order
    out[:, K // 2:] = hdr.reshape(M, K // 16)
    return out


def q4k_dequant(raw, M, K):
    """ggml Q4_K rows -> float32 [M][K]."""
    nb = K // 256
    b = raw.reshape(M, nb, 144)
    sc, mn = q4k_scales(b)
    d = b[..., 0:2].copy().view("<f2").astype(np.float32)        # [M, nb, 1]
    dm = b[..., 2:4].copy().view("<f2").astype(np.float32)
    qs = b[..., 16:144].reshape(M, nb, 4, 32)
    q = np.stack([qs & 15, qs >> 4], axis=3).reshape(M, nb, 8, 32).astype(np.float32)
    w = q * (d * sc)[..., None] - (dm * mn)[..., None]
    return w.reshape(M, K)


def q6k_dequant(raw, M, K):
    """ggml Q6_K rows -> float32 [M][K]."""
    nb = K // 256
    b = raw.reshape(M, nb, 210)
    ql, qh = b[..., 0:128], b[..., 128:192]
    sc = b[..., 192:208].copy().view(np.int8).astype(np.float32)
    d = b[..., 208:210].copy().view("<f2").astype(np.float32)    # [M, nb, 1]
    w = np.empty((M, nb, 256), np.float32)
    for n in range(2):
        l0, l1 = ql[..., 64 * n:64 * n + 32], ql[..., 64 * n + 32:64 * n + 64]
        h = qh[..., 32 * n:32 * n + 32]
        qs = [(l0 & 15) | ((h & 3) << 4), (l1 & 15) | (((h >> 2) & 3) << 4),
              (l0 >> 4) | (((h >> 4) & 3) << 4), (l1 >> 4) | (((h >> 6) & 3) << 4)]
        for k in range(4):
            s = np.repeat(sc[..., 8 * n + 2 * k:8 * n + 2 * k + 2], 16, axis=-1)   # [M, nb, 32]
            w[..., 128 * n + 32 * k:128 * n + 32 * k + 32] = d * s * (qs[k].astype(np.float32) - 32)
    return w.reshape(M, K)


def matrix(g, name, want, rows=None):
    """Tensor `name` as asm rows of type `want` (TYPE_Q4_K or TYPE_Q8_0);
    rows=(a, b): only rows a..b of the 2-D view."""
    raw, dims, t = g.raw(name)
    K = dims[0]
    M = int(np.prod(dims[1:]))
    rb = K // 256 * BLOCK_BYTES[t]
    if rows:
        raw, M = raw[rows[0] * rb:rows[1] * rb], rows[1] - rows[0]
    if t == GGML_Q4_K and want == TYPE_Q4_K:
        return q4k_to_asm(raw, M, K).tobytes()
    w = q4k_dequant(raw, M, K) if t == GGML_Q4_K else q6k_dequant(raw, M, K) if t == GGML_Q6_K else None
    if w is None:
        raise SystemExit(f"{name}: type {t} not handled")
    if want == TYPE_Q4_K:
        return ew.quantize_matrix_q4k_row_split(w)
    return ew.quantize_matrix_q8_0_row_split(w, "fp16")


def f32(g, name):
    raw, dims, t = g.raw(name)
    if t != GGML_F32:
        raise SystemExit(f"{name}: expected F32, got type {t}")
    return raw.tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gguf")
    ap.add_argument("tokenizer", help="tokenizer.json of the same vocabulary (Qwen3)")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=0, help="keep the first N layers (tests)")
    a = ap.parse_args()
    g = GGUF(a.gguf)
    kv = g.kv
    if kv.get("general.architecture") != "qwen3moe":
        raise SystemExit("not a qwen3moe GGUF")
    P = "qwen3moe."
    dim = kv[P + "embedding_length"]
    n_layers = kv[P + "block_count"]
    n_heads = kv[P + "attention.head_count"]
    n_kv = kv[P + "attention.head_count_kv"]
    head_dim = kv[P + "attention.key_length"]
    n_exp = kv[P + "expert_count"]
    n_used = kv[P + "expert_used_count"]
    exp_dim = kv[P + "expert_feed_forward_length"]
    eps = kv[P + "attention.layer_norm_rms_epsilon"]
    theta = kv[P + "rope.freq_base"]
    vocab = g.tensors["token_embd.weight"][0][1]
    if a.layers:
        n_layers = min(n_layers, a.layers)
    if exp_dim % 256 or dim % 256 or (n_heads * head_dim) % 256:
        raise SystemExit("Q4_K needs K to be a multiple of 256")
    tok_blob = ew.build_tokenizer_blob(a.tokenizer, vocab)
    t0 = time.time()
    with open(a.out, "wb") as out:
        out.write(b"\0" * HEADER_V5)
        off_tok = ew.pad64(out)
        out.write(tok_blob)
        off_emb = ew.pad64(out)
        print(f"embedding {vocab} x {dim} -> Q8_0", flush=True)
        out.write(matrix(g, "token_embd.weight", TYPE_Q8_0))
        off_layers = ew.pad64(out)
        stride = 0
        for l in range(n_layers):
            start = ew.pad64(out)
            b = f"blk.{l}."
            for n in ("attn_norm", "attn_q_norm", "attn_k_norm", "ffn_norm"):
                out.write(f32(g, b + n + ".weight"))
            ew.pad64(out)
            for n in ("attn_q", "attn_k", "attn_v"):    # one Q4_K matmul
                out.write(matrix(g, b + n + ".weight", TYPE_Q4_K))
            ew.pad64(out)
            out.write(matrix(g, b + "attn_output.weight", TYPE_Q4_K))
            ew.pad64(out)
            out.write(f32(g, b + "ffn_gate_inp.weight"))
            end = ew.pad64(out)
            if l == 0:
                stride = end - start
            elif end - start != stride:
                raise SystemExit(f"layer {l}: stride {end - start} != {stride}")
        off_final = ew.pad64(out)
        out.write(f32(g, "output_norm.weight"))
        table = []
        for l in range(n_layers):
            b = f"blk.{l}."
            off_gu = ew.pad64(out)
            for e in range(n_exp):
                rows = (e * exp_dim, (e + 1) * exp_dim)
                out.write(matrix(g, b + "ffn_gate_exps.weight", TYPE_Q4_K, rows))
                out.write(matrix(g, b + "ffn_up_exps.weight", TYPE_Q4_K, rows))
            off_down = ew.pad64(out)
            t_down = TYPE_Q4_K if g.tensors[b + "ffn_down_exps.weight"][1] == GGML_Q4_K else TYPE_Q8_0
            for e in range(n_exp):
                out.write(matrix(g, b + "ffn_down_exps.weight", t_down, (e * dim, (e + 1) * dim)))
            table.append((off_gu, off_down, TYPE_Q4_K, t_down))
            print(f"layer {l + 1}/{n_layers}: down {'Q4_K' if t_down == TYPE_Q4_K else 'Q8_0'}, "
                  f"{out.tell() / 2**30:.2f} GiB, {time.time() - t0:.0f} s", flush=True)
        off_table = ew.pad64(out)
        for row in table:
            out.write(struct.pack("<QQIIQ", *row, 0))
        off_lm = ew.pad64(out)
        print(f"LM head {vocab} x {dim} -> Q8_0", flush=True)
        out.write(matrix(g, "output.weight", TYPE_Q8_0))
        size = ew.pad64(out)
        flags = ew.FLAG_QK_NORM | ew.FLAG_FP16_SCALES | ew.FLAG_Q4_LAYERS | ew.FLAG_Q4K | FLAG_MOE
        hdr = struct.pack("<4sIIIIIIIIIffIIIIQQQQQQQI4s", ew.MAGIC, VERSION_V5, dim, n_used * exp_dim, n_layers,
                          n_heads, n_kv, head_dim, vocab, 40960, eps, theta, 151645, 151643, ew.HT_MASK, flags,
                          off_tok, off_emb, off_layers, stride, off_final, size, off_lm, 0x0F, b"\0" * 4)
        hdr += struct.pack("<IIIIQ", n_exp, n_used, exp_dim, 1, off_table)
        out.seek(0)
        out.write(hdr + b"\0" * (HEADER_V5 - len(hdr)))
    print(f"{a.out}: {size / 2**30:.2f} GiB, {n_layers} layers, layer stride {stride}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
