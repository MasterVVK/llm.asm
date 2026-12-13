#!/usr/bin/env python3
"""
Logits of a NumPy reference for an .asmbin v6 (scripts/export_gguf_q35.py,
Qwen3.5/3.6 with Gated DeltaNet and a mixture of experts) after a prompt
given as token IDs: the weights decoded exactly from the file (asm Q4_K rows
by export_weights.dequantize_q4k_rows, Q8_0 rows, F32), the forward pass in
float64 as Hugging Face's Qwen3_5Moe runs it:

  - RMSNorm x * w, the stored w being 1 + the trained weight (the GGUF's
    convention for the zero-centered norms);
  - Gated DeltaNet: causal depthwise convolution of 4 taps with SiLU over
    q, k, v; q and k L2-normalized, q scaled by 1/sqrt(128); beta =
    sigmoid(b), g = A softplus(a + dt_bias); per value head the state S
    (128 x 128) decays by exp(g), then S += k (x) (v - S^T k) beta, and the
    output is S^T q; RMSNorm of each head's output times silu(z), and the
    output projection. The GGUF orders the value heads so that value head j
    reads key head j mod 16 (Hugging Face: head j reads key head j // 2);
  - full attention: QK-norm, RoPE on the first 64 dims of each 256-dim head
    (split halves of 32), grouped-query attention with 2 kv heads, the
    output times sigmoid of the gate rows;
  - softmax router, the top 8 experts' weights renormalized, SwiGLU experts,
    and a shared expert times sigmoid(w . x).

Writes the float32 logits after the last token to OUT, for

  asm-llm -m MODEL --tokens "$(cat IDS)" -n 1 --dump-logits x.bin

  python3 scripts/ref_q35.py MODEL.asmbin IDS OUT.bin [HIDDEN.bin]

IDS: a file of comma-separated token IDs. HIDDEN: the last token's state
after the final norm (float32), as llama.cpp gives it for embeddings.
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


class Model:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        h = struct.unpack_from(HEADER, self.mm, 0)
        (magic, version, self.dim, _, self.n_layers, self.n_heads, self.n_kv, self.hd, self.vocab, _, self.eps,
         self.theta, _, _, _, flags, _, self.off_emb, self.off_desc, self.stride, self.off_final, _, self.off_lm,
         _, _) = h
        if magic != b"ASML" or version != 6:
            raise SystemExit(f"{path}: not an .asmbin v6")
        self.n_exp, self.n_used, self.exp_dim, self.renorm, off_table = struct.unpack_from("<IIIIQ", self.mm, 128)
        (self.rot, self.sh_dim, self.n_kh, self.n_vh, self.kd, self.vd, self.taps) = struct.unpack_from("<7I",
                                                                                                         self.mm, 160)
        self.table = [struct.unpack_from("<QQIIQ", self.mm, off_table + 32 * l) for l in range(self.n_layers)]
        self.desc = [struct.unpack_from("<16Q", self.mm, self.off_desc + self.stride * l)
                     for l in range(self.n_layers)]

    def f32(self, off, n):
        return np.frombuffer(self.mm, np.float32, n, off).astype(np.float64)

    def q4k(self, off, M, K):
        n = M * (K // 2 + K // 16)
        return ew.dequantize_q4k_rows(self.mm[off:off + n], M, K)

    def q8(self, off, M, K):
        a = np.frombuffer(self.mm, np.uint8, M * (K + K // 16), off).reshape(M, K + K // 16)
        q = a[:, :K].view(np.int8).astype(np.float64)
        s = a[:, K:].copy().view("<f2").astype(np.float64)
        return (q.reshape(M, K // 32, 32) * s[:, :, None]).reshape(M, K)

    def iq4xs(self, off, M, K):
        """asm IQ4_XS rows (scripts/export_gguf_q4.py) -> float64 [M][K]"""
        a = np.frombuffer(self.mm, np.uint8, M * (K // 2 + K // 16), off).reshape(M, K // 2 + K // 16)
        nb = K // 256
        packed = a[:, :K // 2].reshape(M, nb, 4, 32)
        codes = np.stack([packed & 15, packed >> 4], axis=3).reshape(M, nb, 8, 32)
        h = a[:, K // 2:].reshape(M, nb, 16)
        d = h[:, :, 0:2].copy().view("<f2").astype(np.float64)        # [M, nb, 1]
        sc = h[:, :, 2:10].copy().view(np.int8).astype(np.float64)    # [M, nb, 8]
        kv = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float64)
        return (kv[codes] * (d * sc)[..., None]).reshape(M, K)

    def q5k(self, off, M, K):
        """asm Q5_K rows (scripts/export_gguf_q4.py) -> float64 [M][K]"""
        rb4 = K // 2 + K // 16
        a = np.frombuffer(self.mm, np.uint8, M * (rb4 + K // 8), off).reshape(M, rb4 + K // 8)
        w4 = ew.dequantize_q4k_rows(np.ascontiguousarray(a[:, :rb4]).tobytes(), M, K).astype(np.float64)
        nb = K // 256
        h = a[:, rb4:].reshape(M, nb, 4, 2, 4).astype(np.int64)        # pair, part, byte b
        hb = np.zeros((M, nb, 8, 32), np.int64)                         # sub-block, value j
        for p in range(4):
            for part in range(2):
                for k in range(4):
                    j = 4 * (4 * part + k) + np.arange(4)
                    hb[:, :, 2 * p, j] = (h[:, :, p, part, :] >> (2 * k)) & 1
                    hb[:, :, 2 * p + 1, j] = (h[:, :, p, part, :] >> (2 * k + 1)) & 1
        hdr = a[:, K // 2:rb4].reshape(M, nb, 16)
        d = hdr[:, :, 0:2].copy().view("<f2").astype(np.float64)        # [M, nb, 1]
        b = hdr[:, :, 4:12].astype(np.int64)
        hi = hdr[:, :, 12:16].copy().view("<u4").astype(np.int64)
        sh = np.arange(8) * 2
        sc = (b & 15) | (((hi >> sh) & 3) << 4)                          # [M, nb, 8]
        return w4 + (16 * hb * (d * sc)[..., None]).reshape(M, K)

    def rows(self, t, off, M, K):
        if t == 3:
            return self.iq4xs(off, M, K)
        if t == 4:
            return self.q5k(off, M, K)
        return self.q4k(off, M, K) if t == 2 else self.q8(off, M, K)

    def expert(self, l, e):
        off_gu, off_down, t_gu, t_down, _ = self.table[l]
        d, f = self.dim, self.exp_dim
        rb = d // 2 + d // 16 if t_gu in (2, 3) else d // 2 + d // 16 + d // 8 if t_gu == 4 else d + d // 16
        gu = self.rows(t_gu, off_gu + e * 2 * f * rb, 2 * f, d)
        rd = f // 2 + f // 16 if t_down in (2, 3) else f // 2 + f // 16 + f // 8 if t_down == 4 else f + f // 16
        down = self.rows(t_down, off_down + e * d * rd, d, f)
        return gu[:f], gu[f:], down


ACTQ = os.environ.get("REF_ACTQ") == "1"
ACTQ_SITES = set(filter(None, os.environ.get("REF_ACTQ_SITES", "").split(",")))


def aq(x, site=""):
    """the input of a Q8_0 / K-quant matmul; with REF_ACTQ=1 rounded as the
    CPU kernels quantize it (int8 per block of 32 values, scale max|x| / 127),
    else as it is (REF_ACTQ_SITES: only at these sites: attn, o, dn, dnout,
    exp, sh, lm, hcd, hcu)"""
    if not ACTQ or (ACTQ_SITES and site not in ACTQ_SITES):
        return x
    sh = x.shape
    b = x.reshape(-1, 32)
    sc = np.abs(b).max(-1, keepdims=True) / 127
    q = np.round(np.divide(b, sc, out=np.zeros_like(b), where=sc > 0))
    return (q * sc).reshape(sh)


def rmsnorm(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rope(x, pos, theta, rot):
    """split-half RoPE on the first rot dims of each head"""
    inv = 1.0 / theta ** (np.arange(0, rot, 2, dtype=np.float64) / rot)
    a = pos[:, None] * inv[None, :]
    c = np.concatenate([np.cos(a), np.cos(a)], -1)[:, None, :]
    s = np.concatenate([np.sin(a), np.sin(a)], -1)[:, None, :]
    xr = x[..., :rot]
    turned = np.concatenate([-xr[..., rot // 2:], xr[..., :rot // 2]], -1)
    return np.concatenate([xr * c + turned * s, x[..., rot:]], -1)


def silu(x):
    return x / (1 + np.exp(-x))


def attention(m, w, h, pos):
    n, hd, nh, nkv = len(h), m.hd, m.n_heads, m.n_kv
    qd, kvd = nh * hd, nkv * hd
    y = aq(h, 'attn') @ m.q8(w[5], 2 * qd + 2 * kvd, m.dim).T
    q = y[:, :qd].reshape(n, nh, hd)
    k = y[:, qd:qd + kvd].reshape(n, nkv, hd)
    v = y[:, qd + kvd:qd + 2 * kvd].reshape(n, nkv, hd)
    gate = y[:, qd + 2 * kvd:]
    q = rope(rmsnorm(q, m.f32(w[3], hd), m.eps), pos, m.theta, m.rot)
    k = rope(rmsnorm(k, m.f32(w[4], hd), m.eps), pos, m.theta, m.rot)
    mask = np.triu(np.full((n, n), -np.inf), 1)
    g = nh // nkv
    att = np.empty((n, nh, hd))
    for i in range(nh):
        s = q[:, i] @ k[:, i // g].T / np.sqrt(hd) + mask
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        att[:, i] = p @ v[:, i // g]
    o = att.reshape(n, qd) / (1 + np.exp(-gate))
    return aq(o, 'o') @ m.q8(w[8], m.dim, qd).T


def deltanet(m, w, h, gate=None):
    n, nkh, nvh, kd, vd = len(h), m.n_kh, m.n_vh, m.kd, m.vd
    ch = 2 * nkh * kd + nvh * vd
    y = aq(h, 'dn') @ m.q8(w[5], ch + nvh * vd, m.dim).T
    qkv, z = y[:, :ch], y[:, ch:].reshape(n, nvh, vd)
    ba = h @ m.f32(w[6], 2 * nvh * m.dim).reshape(2 * nvh, m.dim).T
    b, a = ba[:, :nvh], ba[:, nvh:]
    taps = m.f32(w[7], m.taps * ch).reshape(m.taps, ch)
    pad = np.concatenate([np.zeros((m.taps - 1, ch)), qkv])
    c = sum(taps[i] * pad[i:i + n] for i in range(m.taps))
    c = silu(c)
    q = c[:, :nkh * kd].reshape(n, nkh, kd)
    k = c[:, nkh * kd:2 * nkh * kd].reshape(n, nkh, kd)
    v = c[:, 2 * nkh * kd:].reshape(n, nvh, vd)
    q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6) / np.sqrt(kd)
    k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
    dt_a = m.f32(w[9], 2 * nvh)
    dt, A = dt_a[:nvh], dt_a[nvh:]
    beta = 1 / (1 + np.exp(-b))
    x = a + dt
    g = A * np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))
    kh = np.arange(nvh) % nkh
    S = np.zeros((nvh, kd, vd))
    o = np.empty((n, nvh, vd))
    for t in range(n):
        kt, qt = k[t, kh], q[t, kh]                                 # [nvh, kd]
        S *= np.exp(g[t])[:, None, None]
        kv = np.einsum("hij,hi->hj", S, kt)
        delta = (v[t] - kv) * beta[t][:, None]
        S += kt[:, :, None] * delta[:, None, :]
        o[t] = np.einsum("hij,hi->hj", S, qt)
    o = rmsnorm(o, m.f32(w[3], vd), m.eps) * (gate or silu)(z)
    return aq(o.reshape(n, nvh * vd), 'dnout') @ m.q8(w[8], m.dim, nvh * vd).T


def moe(m, l, w, h):
    n = len(h)
    logits = h @ m.f32(w[10], m.n_exp * m.dim).reshape(m.n_exp, m.dim).T
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    top = np.argsort(-p, axis=-1, kind="stable")[:, :m.n_used]
    y = np.zeros_like(h)
    experts = {}
    for t in range(n):
        wt = p[t, top[t]]
        if m.renorm:
            wt = wt / wt.sum()
        for e, we in zip(top[t], wt):
            if e not in experts:
                experts[e] = m.expert(l, e)
            gate, up, down = experts[e]
            ht = aq(h[t], 'exp')
            y[t] += we * (down @ aq(silu(gate @ ht) * (up @ ht), 'exp'))
    f = m.sh_dim
    gu = m.q8(w[11], 2 * f, m.dim)
    hq = aq(h, 'sh')
    sh = aq(silu(hq @ gu[:f].T) * (hq @ gu[f:].T), 'sh') @ m.q8(w[12], m.dim, f).T
    sg = h @ m.f32(w[13], m.dim)
    return y + sh / (1 + np.exp(-sg))[:, None], len(experts)


def forward(m, ids):
    n, d = len(ids), m.dim
    x = np.stack([m.q8(m.off_emb + t * (d + d // 16), 1, d)[0] for t in ids])
    pos = np.arange(n, dtype=np.float64)
    for l in range(m.n_layers):
        w = m.desc[l]
        h = rmsnorm(x, m.f32(w[1], d), m.eps)
        x = x + (attention(m, w, h, pos) if w[0] == 1 else deltanet(m, w, h))
        y, ne = moe(m, l, w, rmsnorm(x, m.f32(w[2], d), m.eps))
        x = x + y
        print(f"layer {l + 1}/{m.n_layers} ({'attention' if w[0] == 1 else 'DeltaNet'}): {ne} experts",
              file=sys.stderr, flush=True)
    xl = rmsnorm(x[-1], m.f32(m.off_final, d), m.eps)
    forward.hidden = xl
    out = np.empty(m.vocab, np.float64)
    for r in range(0, m.vocab, 8192):
        nr = min(8192, m.vocab - r)
        out[r:r + nr] = m.q8(m.off_lm + r * (d + d // 16), nr, d) @ aq(xl, 'lm')
    return out


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit(__doc__)
    m = Model(sys.argv[1])
    ids = [int(t) for t in open(sys.argv[2]).read().replace("\n", "").split(",") if t.strip()]
    logits = forward(m, ids)
    logits.astype(np.float32).tofile(sys.argv[3])
    if len(sys.argv) == 5:
        forward.hidden.astype(np.float32).tofile(sys.argv[4])
    top = np.argsort(-logits)[:5]
    print("top-5:", ", ".join(f"{t} {logits[t]:.3f}" for t in top))


if __name__ == "__main__":
    main()
