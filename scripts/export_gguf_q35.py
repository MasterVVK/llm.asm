#!/usr/bin/env python3
"""
A Qwen3.5/3.6 mixture-of-experts GGUF (llama.cpp's qwen35moe, such as
Qwen3.6-35B-A3B in Q4_K_S) into an .asmbin v6 for asm-llm.

The model: 40 layers, three of Gated DeltaNet (linear attention with a
recurrent state) for each one of full attention; every layer's MLP is a
mixture of 256 experts (8 per token) plus one shared expert.

Weights:
  - Q8_0 tensors (the projections, the shared expert, the embedding) are
    repacked into the asm Q8_0 rows byte for byte: the same int8 values and
    fp16 scales;
  - Q4_K tensors (the experts) are repacked into the asm Q4_K rows byte for
    byte (export_gguf_moe.py);
  - Q6_K tensors (the down projections of the experts of a few layers, the
    LM head) become Q8_0;
  - F32 tensors stay F32.

Layout (v6):
  header    the v5 fields (version 6, FLAG_MOE | FLAG_HYBRID, q4_mask 0: the
            projections are Q8_0; head_dim 256, the attention's) and at 160:
            u32 rotary dims (64), u32 shared expert size, u32 key heads,
            u32 value heads, u32 key head dim, u32 value head dim, u32
            convolution taps of DeltaNet; at 192 the chat tokens (u32
            im_start, im_end, think, /think, user, assistant, "\\n",
            "\\n\\n") and at 224 u32 tokenizer flags (1: \\p{M} joins \\p{L}
            in the pre-split), at 248 u64 CRC-32 of what was written before
            the header (0 in older files); 256 bytes
  layers    per layer a descriptor of 16 u64 (the layer stride, 128 bytes):
            [0] kind: 0 Gated DeltaNet, 1 full attention; then absolute file
            offsets (0 = none): [1] input norm, [2] post-attention norm,
            [3] q norm (attention) or the gated norm of DeltaNet, [4] k norm,
            [5] the fused input projection: attention q (16 x 256 rows), k,
            v, then the output gate (16 x 256 rows); DeltaNet qkv (8192
            rows) and z (4096 rows); [6] DeltaNet beta and alpha (F32
            [64][dim], beta rows first), [7] DeltaNet convolution (F32
            [taps][8192], tap-major, the oldest input first), [8] the output
            projection (Q8_0 [dim][4096]), [9] DeltaNet dt bias and A (F32
            [32] each, A = -exp(A_log)), [10] the router (F32 [256][dim]),
            [11] gate and up of the shared expert (Q8_0 [2 x 512][dim], gate
            rows first), [12] its down (Q8_0 [dim][512]), [13] its gate
            vector (F32 [dim]); the tensors follow the descriptors, each
            64-byte aligned
  experts   per layer as in v5: gate and up of each expert as one [2 x 512]
            [dim] Q4_K matrix, then down of each expert (Q4_K, or Q8_0 where
            the file has Q6_K); the table of v5 after them
  LM head   Q8_0 [vocab][dim]

  python3 scripts/export_gguf_q35.py MODEL.gguf TOKENIZER.json OUT.asmbin [--layers N] [--consume-gguf]

--layers keeps the first N layers (a small file for testing the engine
against scripts/ref_q35.py). --consume-gguf frees the disk blocks of each
tensor of the GGUF once it is converted (fallocate PUNCH_HOLE; the GGUF is
destroyed, its size stays), so that the disk never holds both files: for a
disk with room for one of them.
"""

import argparse
import ctypes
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

GGML_F32, GGML_Q8_0, GGML_Q4_K, GGML_Q6_K = 0, 8, 12, 14
VERSION_V6 = 6
FLAG_HYBRID = 128
HEADER_V6 = 256
DESC = 16                               # u64 per layer descriptor
KIND_DELTANET, KIND_ATTENTION = 0, 1


def raw(g, name):
    """-> (bytes of the tensor as uint8, dims, type); Q8_0 added to GGUF.raw"""
    dims, t, off = g.tensors[name]
    n = int(np.prod(dims))
    size = {GGML_F32: n * 4, GGML_Q8_0: n // 32 * 34, GGML_Q4_K: n // 256 * 144, GGML_Q6_K: n // 256 * 210}[t]
    return np.frombuffer(g.mm, dtype=np.uint8, count=size, offset=g.data + off), dims, t


def q8_rows(g, name, perm=None):
    """A Q8_0 tensor [M][K] as asm Q8_0 rows (K int8, then K/32 fp16 scales),
    the same values; perm: the order of the rows."""
    b, dims, t = raw(g, name)
    K, M = dims[0], int(np.prod(dims[1:]))
    if t == GGML_Q8_0:
        blk = b.reshape(M, K // 32, 34)
        out = np.empty((M, K + K // 16), np.uint8)
        out[:, :K] = blk[:, :, 2:].reshape(M, K)
        out[:, K:] = blk[:, :, :2].reshape(M, K // 16)
    elif t == GGML_Q6_K:
        out = np.frombuffer(ew.quantize_matrix_q8_0_row_split(em.q6k_dequant(b, M, K), "fp16"), np.uint8)
        out = out.reshape(M, K + K // 16)
    else:
        raise SystemExit(f"{name}: type {t} not handled")
    if perm is not None:
        out = out[perm]
    return out.tobytes()


def f32(g, name, shape=None):
    b, dims, t = raw(g, name)
    if t != GGML_F32:
        raise SystemExit(f"{name}: expected F32, got type {t}")
    a = b.view(np.float32)
    return a if shape is None else a.reshape(shape)


class Consumer:
    """Frees the whole pages of a tensor's bytes in the GGUF (fallocate
    PUNCH_HOLE | KEEP_SIZE) after its last use; does nothing when off."""

    def __init__(self, g, path, on):
        self.g, self.on = g, on
        if on:
            self.fd = os.open(path, os.O_RDWR)
            self.libc = ctypes.CDLL(None, use_errno=True)
            self.libc.fallocate.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_long, ctypes.c_long]

    def __call__(self, *names):
        if not self.on:
            return
        for name in names:
            b, _, _ = raw(self.g, name)
            a = self.g.data + self.g.tensors[name][2]
            lo, hi = (a + 4095) & ~4095, (a + b.size) & ~4095
            if hi > lo and self.libc.fallocate(self.fd, 3, lo, hi - lo) != 0:
                raise OSError(ctypes.get_errno(), f"fallocate PUNCH_HOLE {name}")


def chat_tokens(tokenizer):
    tj = json.load(open(tokenizer, encoding="utf-8"))
    ids = {a["content"]: a["id"] for a in tj["added_tokens"]}
    v = tj["model"]["vocab"]
    return [ids["<|im_start|>"], ids["<|im_end|>"], ids["<think>"], ids["</think>"], v["user"], v["assistant"],
            v["Ċ"], v["ĊĊ"]], ids["<|endoftext|>"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gguf")
    ap.add_argument("tokenizer", help="tokenizer.json of the same vocabulary (Qwen3.5/3.6)")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=0, help="keep the first N layers (tests)")
    ap.add_argument("--consume-gguf", action="store_true",
                    help="free each tensor's blocks of the GGUF after its conversion (destroys the GGUF)")
    a = ap.parse_args()
    g = em.GGUF(a.gguf)
    eat = Consumer(g, a.gguf, a.consume_gguf)
    kv = g.kv
    if kv.get("general.architecture") != "qwen35moe":
        raise SystemExit("not a qwen35moe GGUF")
    P = "qwen35moe."
    dim = kv[P + "embedding_length"]
    n_layers = kv[P + "block_count"]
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
    kd = kv[P + "ssm.state_size"]               # key (and value) head dim of DeltaNet
    n_kh = kv[P + "ssm.group_count"]            # key heads
    n_vh = kv[P + "ssm.time_step_rank"]         # value heads
    inner = kv[P + "ssm.inner_size"]            # value heads x value head dim
    vd = inner // n_vh
    vocab = g.tensors["token_embd.weight"][0][1]
    if a.layers:
        n_layers = min(n_layers, a.layers)
    qd = n_heads * head_dim
    if exp_dim % 256 or dim % 256 or qd != inner or kd != 128 or vd != 128 or n_vh % n_kh:
        raise SystemExit("unexpected shapes")
    conv_ch = 2 * n_kh * kd + inner
    tok_blob = ew.build_tokenizer_blob(a.tokenizer, vocab)
    chat, eot = chat_tokens(a.tokenizer)
    # attention q rows: per head 256 of q, then 256 of the output gate -> all q
    # heads, then all gates (the gate rows go after k and v)
    hq = np.arange(qd * 2).reshape(n_heads, 2, head_dim)
    q_rows, gate_rows = hq[:, 0].reshape(-1), hq[:, 1].reshape(-1)
    t0 = time.time()
    with open(a.out, "wb") as raw_out:
        out = ew.Summed(raw_out)
        out.write(b"\0" * HEADER_V6)
        off_tok = ew.pad64(out)
        out.write(tok_blob)
        off_emb = ew.pad64(out)
        print(f"embedding {vocab} x {dim}: Q8_0", flush=True)
        out.write(q8_rows(g, "token_embd.weight"))
        eat("token_embd.weight")
        off_desc = ew.pad64(out)
        out.write(b"\0" * (8 * DESC * n_layers))
        descs = []
        for l in range(n_layers):
            b = f"blk.{l}."
            attn = (l + 1) % interval == 0
            if attn != (b + "attn_q.weight" in g.tensors):
                raise SystemExit(f"layer {l}: not the expected kind")
            d = [0] * DESC
            d[0] = KIND_ATTENTION if attn else KIND_DELTANET

            def put(slot, data):
                d[slot] = ew.pad64(out)
                out.write(data if isinstance(data, bytes) else np.ascontiguousarray(data).tobytes())

            put(1, f32(g, b + "attn_norm.weight"))
            put(2, f32(g, b + "post_attention_norm.weight"))
            if attn:
                put(3, f32(g, b + "attn_q_norm.weight"))
                put(4, f32(g, b + "attn_k_norm.weight"))
                d[5] = ew.pad64(out)
                out.write(q8_rows(g, b + "attn_q.weight", q_rows))
                out.write(q8_rows(g, b + "attn_k.weight"))
                out.write(q8_rows(g, b + "attn_v.weight"))
                out.write(q8_rows(g, b + "attn_q.weight", gate_rows))
                put(8, q8_rows(g, b + "attn_output.weight"))
            else:
                put(3, f32(g, b + "ssm_norm.weight"))
                d[5] = ew.pad64(out)
                out.write(q8_rows(g, b + "attn_qkv.weight"))
                out.write(q8_rows(g, b + "attn_gate.weight"))
                d[6] = ew.pad64(out)
                out.write(f32(g, b + "ssm_beta.weight").tobytes())
                out.write(f32(g, b + "ssm_alpha.weight").tobytes())
                put(7, f32(g, b + "ssm_conv1d.weight", (conv_ch, conv_k)).T)
                put(8, q8_rows(g, b + "ssm_out.weight"))
                d[9] = ew.pad64(out)
                out.write(f32(g, b + "ssm_dt.bias").tobytes())
                out.write(f32(g, b + "ssm_a").tobytes())
            put(10, f32(g, b + "ffn_gate_inp.weight"))
            d[11] = ew.pad64(out)
            out.write(q8_rows(g, b + "ffn_gate_shexp.weight"))
            out.write(q8_rows(g, b + "ffn_up_shexp.weight"))
            put(12, q8_rows(g, b + "ffn_down_shexp.weight"))
            put(13, f32(g, b + "ffn_gate_inp_shexp.weight"))
            descs.append(d)
            if attn:
                eat(*(b + n + ".weight" for n in ("attn_q_norm", "attn_k_norm", "attn_q", "attn_k", "attn_v",
                                                  "attn_output")))
            else:
                eat(*(b + n + ".weight" for n in ("ssm_norm", "attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha",
                                                  "ssm_conv1d", "ssm_out")), b + "ssm_dt.bias", b + "ssm_a")
            eat(*(b + n + ".weight" for n in ("attn_norm", "post_attention_norm", "ffn_gate_inp", "ffn_gate_shexp",
                                              "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_inp_shexp")))
        off_final = ew.pad64(out)
        out.write(f32(g, "output_norm.weight").tobytes())
        table = []
        for l in range(n_layers):
            b = f"blk.{l}."
            off_gu = ew.pad64(out)
            for e in range(n_exp):
                rows = (e * exp_dim, (e + 1) * exp_dim)
                out.write(em.matrix(g, b + "ffn_gate_exps.weight", em.TYPE_Q4_K, rows))
                out.write(em.matrix(g, b + "ffn_up_exps.weight", em.TYPE_Q4_K, rows))
            off_down = ew.pad64(out)
            t_down = em.TYPE_Q4_K if g.tensors[b + "ffn_down_exps.weight"][1] == GGML_Q4_K else em.TYPE_Q8_0
            for e in range(n_exp):
                out.write(em.matrix(g, b + "ffn_down_exps.weight", t_down, (e * dim, (e + 1) * dim)))
            table.append((off_gu, off_down, em.TYPE_Q4_K, t_down))
            eat(b + "ffn_gate_exps.weight", b + "ffn_up_exps.weight", b + "ffn_down_exps.weight")
            print(f"layer {l + 1}/{n_layers} ({'attention' if descs[l][0] else 'DeltaNet'}): down "
                  f"{'Q4_K' if t_down == em.TYPE_Q4_K else 'Q8_0'}, {out.tell() / 2**30:.2f} GiB, "
                  f"{time.time() - t0:.0f} s", flush=True)
        off_table = ew.pad64(out)
        for row in table:
            out.write(struct.pack("<QQIIQ", *row, 0))
        off_lm = ew.pad64(out)
        print(f"LM head {vocab} x {dim}: Q8_0", flush=True)
        out.write(q8_rows(g, "output.weight"))
        eat("output.weight", "output_norm.weight")
        size = ew.pad64(out)
        out.seek(off_desc)
        for d in descs:
            out.write(struct.pack(f"<{DESC}Q", *d))
        flags = ew.FLAG_QK_NORM | ew.FLAG_FP16_SCALES | em.FLAG_MOE | FLAG_HYBRID
        hdr = struct.pack("<4sIIIIIIIIIffIIIIQQQQQQQI4s", ew.MAGIC, VERSION_V6, dim, n_used * exp_dim, n_layers,
                          n_heads, n_kv, head_dim, vocab, 262144, eps, theta, chat[1], eot, ew.HT_MASK, flags,
                          off_tok, off_emb, off_desc, 8 * DESC, off_final, size, off_lm, 0, b"\0" * 4)
        hdr += struct.pack("<IIIIQ", n_exp, n_used, exp_dim, 1, off_table)
        hdr += b"\0" * (160 - len(hdr))
        hdr += struct.pack("<7I", rot, sh_dim, n_kh, n_vh, kd, vd, conv_k)
        hdr += b"\0" * (192 - len(hdr))
        hdr += struct.pack("<8I", *chat)
        hdr += struct.pack("<I", 1)
        hdr += b"\0" * (248 - len(hdr)) + struct.pack("<Q", out.crc)
        out.seek(0)
        out.write(hdr + b"\0" * (HEADER_V6 - len(hdr)))
    print(f"{a.out}: {size / 2**30:.2f} GiB, {n_layers} layers, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
