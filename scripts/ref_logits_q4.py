#!/usr/bin/env python3
"""
Logits of the NumPy reference of scripts/verify_ref.py after a chat prompt,
for an .asmbin v4 file with Q4_0 or Q4_K projections (embedding Q4_0 or
Q8_0, tied or with a Q8_0 lm_head): the Q4 rows are decoded exactly by
scripts/export_weights.py, Q4_0 as its Q8_0 copy and Q4_K as fp32 weights
with block scales 1, and the forward pass is verify_ref's. Writes the
float32 logits after the last token to OUT and the token IDs of the prompt
to OUT.ids, for

  asm-llm -m MODEL --tokens "$(cat OUT.ids)" -n 1 --dump-logits x.bin [--npu]

  python3 scripts/ref_logits_q4.py models/qwen3-4b-q4_k.asmbin prompt.txt ref.bin
"""

import importlib.util
import mmap
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HEADER = "<4sIIIIIIIIIffIIIIQQQQQQQI4s"
FLAG_Q4_LAYERS, FLAG_Q4_EMBED, FLAG_Q4K = 8, 16, 32


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vr = load("verify_ref")
ew = load("export_weights")


class AsmBinV4(vr.AsmBinModel):
    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.buf = memoryview(self._mm)
        h = struct.unpack_from(HEADER, self.buf, 0)
        assert h[0] == b"ASML" and h[1] == 4, "not an .asmbin v4 file"
        (self.magic, self.version, self.dim, self.hidden_dim, self.n_layers, self.n_heads,
         self.n_kv_heads, self.head_dim, self.vocab_size, self.max_seq_len, self.rms_norm_eps,
         self.rope_theta, self.eos_1, self.eos_2, self.ht_mask, self.flags, self.off_tokenizer,
         self.off_embed, self.off_layers, self.layer_stride, self.off_final_norm, self.file_size,
         self.off_lm_head, q4_mask, _) = h
        self.fp16_scales, self.scale_bytes = True, 2
        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.mask = (q4_mask & 0x7F or 0x7F) if self.flags & FLAG_Q4_LAYERS else 0
        self.q4k = bool(self.flags & FLAG_Q4K)
        self._load_tokenizer()
        self._load_v4()

    def _raw(self, off, n):
        return bytes(self.buf[off : off + n])

    def _q4_0_as_q8(self, off, rows, cols):
        a = np.frombuffer(self._raw(off, rows * (cols // 2 + cols // 16)), np.uint8)
        a = a.reshape(rows, cols // 2 + cols // 16)
        p = a[:, : cols // 2].reshape(rows, cols // 64, 32)
        q = np.stack([(p & 15).astype(np.int16) - 8, (p >> 4).astype(np.int16) - 8], axis=2)
        s = a[:, cols // 2 :].copy().view("<f2").astype(np.float32).reshape(rows, cols // 32)
        return q.reshape(rows, cols).astype(np.int8), s

    def _matrix(self, off, rows, cols, i):
        if not (self.mask >> i & 1):
            return self._view_q8_0(off, rows, cols), rows * (cols + cols // 16)
        n = rows * (cols // 2 + cols // 16)
        if not self.q4k:
            return self._q4_0_as_q8(off, rows, cols), n
        w = ew.dequantize_q4k_rows(self._raw(off, n), rows, cols).astype(np.float32)
        return (w, np.ones((rows, cols // 32), np.float32)), n

    def _load_v4(self):
        if self.flags & FLAG_Q4_EMBED:
            self.emb_q, self.emb_s = self._q4_0_as_q8(self.off_embed, self.vocab_size, self.dim)
        else:
            self.emb_q, self.emb_s = self._view_q8_0(self.off_embed, self.vocab_size, self.dim)
        self.final_norm = np.frombuffer(self.buf, dtype="<f4", count=self.dim, offset=self.off_final_norm)
        if self.off_lm_head:                # untied (Qwen3-8B): Q8_0, rows as the embedding's
            self.lm_head = self._view_q8_0(self.off_lm_head, self.vocab_size, self.dim)
        dims = [(self.q_dim, self.dim), (self.kv_dim, self.dim), (self.kv_dim, self.dim), (self.dim, self.q_dim),
                (self.hidden_dim, self.dim), (self.hidden_dim, self.dim), (self.dim, self.hidden_dim)]
        names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        self.layers = []
        for l in range(self.n_layers):
            base = self.off_layers + l * self.layer_stride
            layer, pos = {}, 0
            for name, count in (("in_norm", self.dim), ("q_norm", self.head_dim),
                                ("k_norm", self.head_dim), ("post_norm", self.dim)):
                layer[name] = np.frombuffer(self.buf, dtype="<f4", count=count, offset=base + pos)
                pos += count * 4
            for i, (name, (rows, cols)) in enumerate(zip(names, dims)):
                pos = vr.align64(pos)
                layer[name], n = self._matrix(base + pos, rows, cols, i)
                pos += n
            self.layers.append(layer)


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    model = AsmBinV4(sys.argv[1])
    text = open(sys.argv[2]).read() if os.path.isfile(sys.argv[2]) else sys.argv[2]
    ids = model.format_chat_prompt(text)
    with open(sys.argv[3] + ".ids", "w") as f:
        f.write(",".join(map(str, ids)) + "\n")
    kc = np.zeros((model.n_layers, len(ids) + 1, model.n_kv_heads, model.head_dim), dtype=np.float32)
    vc = np.zeros_like(kc)
    for p, t in enumerate(ids):
        logits = model.forward_token(t, p, kc, vc, compute_logits=(p == len(ids) - 1))
    logits.astype(np.float32).tofile(sys.argv[3])
    print(f"{len(ids)} tokens, top token {int(np.argmax(logits))}")


if __name__ == "__main__":
    main()
