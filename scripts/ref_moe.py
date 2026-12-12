#!/usr/bin/env python3
"""
Logits of a NumPy reference for an .asmbin v5 (scripts/export_gguf_moe.py,
Qwen3 with a mixture of experts) after a prompt given as token IDs: the
weights decoded exactly from the file (asm Q4_K rows by
export_weights.dequantize_q4k_rows, Q8_0 rows, F32), the forward pass in
float64 as Hugging Face's Qwen3MoE runs it (RMSNorm, QK-norm, split-half
RoPE, grouped-query attention, softmax router, the top experts' weights
renormalized, SwiGLU experts). Writes the float32 logits after the last token
to OUT, for

  asm-llm -m MODEL --tokens "$(cat IDS)" -n 1 --dump-logits x.bin

  python3 scripts/ref_moe.py MODEL.asmbin IDS OUT.bin

IDS: a file of comma-separated token IDs.
"""

import importlib.util
import mmap
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HEADER = "<4sIIIIIIIIIffIIIIQQQQQQQI4s"


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ew = load("export_weights")


def pad64(x):
    return (x + 63) & ~63


class Model:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        h = struct.unpack_from(HEADER, self.mm, 0)
        (magic, version, self.dim, _, self.n_layers, self.n_heads, self.n_kv, self.hd, self.vocab, _, self.eps,
         self.theta, _, _, _, flags, _, self.off_emb, self.off_layers, self.stride, self.off_final, _, self.off_lm,
         _, _) = h
        if magic != b"ASML" or version != 5:
            raise SystemExit(f"{path}: not an .asmbin v5")
        self.n_exp, self.n_used, self.exp_dim, self.renorm, off_table = struct.unpack_from("<IIIIQ", self.mm, 128)
        self.table = [struct.unpack_from("<QQIIQ", self.mm, off_table + 32 * l) for l in range(self.n_layers)]

    def f32(self, off, n):
        return np.frombuffer(self.mm, np.float32, n, off).astype(np.float64)

    def q4k(self, off, M, K):
        n = M * (K // 2 + K // 16)
        return ew.dequantize_q4k_rows(self.mm[off:off + n], M, K)

    def q8(self, off, M, K):
        a = np.frombuffer(self.mm, np.uint8, M * (K + K // 16), off).reshape(M, K + K // 16)
        q = a[:, :K].view(np.int8).astype(np.float32)
        s = a[:, K:].copy().view("<f2").astype(np.float32)
        return (q.reshape(M, K // 32, 32) * s[:, :, None]).reshape(M, K)

    def rows(self, t, off, M, K):
        return self.q4k(off, M, K) if t == 2 else self.q8(off, M, K)

    def layer(self, l):
        d, hd = self.dim, self.hd
        b = self.off_layers + l * self.stride
        w = {"in": self.f32(b, d), "qn": self.f32(b + 4 * d, hd), "kn": self.f32(b + 4 * (d + hd), hd),
             "post": self.f32(b + 4 * (d + 2 * hd), d)}
        o = pad64(b + 4 * (2 * d + 2 * hd))
        qd, kd = self.n_heads * hd, self.n_kv * hd
        w["qkv"] = self.q4k(o, qd + 2 * kd, d)
        o = pad64(o + (qd + 2 * kd) * (d // 2 + d // 16))
        w["o"] = self.q4k(o, d, qd)
        o = pad64(o + d * (qd // 2 + qd // 16))
        w["router"] = np.frombuffer(self.mm, np.float32, self.n_exp * d, o).reshape(self.n_exp, d)
        return w

    def expert(self, l, e):
        off_gu, off_down, t_gu, t_down, _ = self.table[l]
        d, f = self.dim, self.exp_dim
        rb = d // 2 + d // 16
        gu = self.rows(t_gu, off_gu + e * 2 * f * rb, 2 * f, d)
        rd = f // 2 + f // 16 if t_down == 2 else f + f // 16
        down = self.rows(t_down, off_down + e * d * rd, d, f)
        return gu[:f], gu[f:], down


def rmsnorm(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rope(x, pos, theta):
    hd = x.shape[-1]
    inv = 1.0 / theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd)
    a = pos[:, None] * inv[None, :]
    cos, sin = np.cos(a), np.sin(a)
    c = np.concatenate([cos, cos], -1)[:, None, :]
    s = np.concatenate([sin, sin], -1)[:, None, :]
    rot = np.concatenate([-x[..., hd // 2:], x[..., :hd // 2]], -1)
    return x * c + rot * s


def forward(m, ids):
    n = len(ids)
    d, hd, nh, nkv = m.dim, m.hd, m.n_heads, m.n_kv
    x = np.stack([m.q8(m.off_emb + t * (d + d // 16), 1, d)[0] for t in ids]).astype(np.float64)
    pos = np.arange(n, dtype=np.float64)
    mask = np.triu(np.full((n, n), -np.inf), 1)
    for l in range(m.n_layers):
        w = m.layer(l)
        h = rmsnorm(x, w["in"], m.eps)
        qkv = h @ w["qkv"].T.astype(np.float64)
        q = qkv[:, :nh * hd].reshape(n, nh, hd)
        k = qkv[:, nh * hd:(nh + nkv) * hd].reshape(n, nkv, hd)
        v = qkv[:, (nh + nkv) * hd:].reshape(n, nkv, hd)
        q = rope(rmsnorm(q, w["qn"], m.eps), pos, m.theta)
        k = rope(rmsnorm(k, w["kn"], m.eps), pos, m.theta)
        g = nh // nkv
        att = np.empty((n, nh, hd))
        for i in range(nh):
            s = q[:, i] @ k[:, i // g].T / np.sqrt(hd) + mask
            p = np.exp(s - s.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            att[:, i] = p @ v[:, i // g]
        x = x + att.reshape(n, nh * hd) @ w["o"].T.astype(np.float64)
        h = rmsnorm(x, w["post"], m.eps)
        logits = h @ w["router"].T.astype(np.float64)
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        top = np.argsort(-p, axis=-1, kind="stable")[:, :m.n_used]
        y = np.zeros_like(x)
        experts = {}
        for t in range(n):
            wt = p[t, top[t]]
            if m.renorm:
                wt = wt / wt.sum()
            for e, we in zip(top[t], wt):
                if e not in experts:
                    experts[e] = m.expert(l, e)
                gate, up, down = experts[e]
                a = gate.astype(np.float64) @ h[t]
                u = up.astype(np.float64) @ h[t]
                y[t] += we * (down.astype(np.float64) @ (a / (1 + np.exp(-a)) * u))
        x = x + y
        print(f"layer {l + 1}/{m.n_layers}: {len(experts)} experts", file=sys.stderr, flush=True)
    xl = rmsnorm(x[-1], m.f32(m.off_final, d), m.eps)
    out = np.empty(m.vocab, np.float64)
    for r in range(0, m.vocab, 8192):
        nr = min(8192, m.vocab - r)
        out[r:r + nr] = m.q8(m.off_lm + r * (d + d // 16), nr, d) @ xl
    return out


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    m = Model(sys.argv[1])
    ids = [int(t) for t in open(sys.argv[2]).read().replace("\n", "").split(",") if t.strip()]
    logits = forward(m, ids)
    logits.astype(np.float32).tofile(sys.argv[3])
    top = np.argsort(-logits)[:5]
    print("top-5:", ", ".join(f"{t} {logits[t]:.3f}" for t in top))


if __name__ == "__main__":
    main()
