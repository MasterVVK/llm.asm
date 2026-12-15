#!/usr/bin/env python3
"""
Logits of a NumPy reference for an .asmbin v7 (scripts/export_gguf_q4.py,
Qwen4 with hyper-connections, PLE and QSA) after a prompt given as token IDs:
the weights decoded exactly from the file and the n-gram table, the forward
pass in float64 as Hugging Face's Qwen4Moe runs it, on ref_q35.py's mixers
and experts:

  - the residual: 4 streams of dim, each the token's embedding at first;
  - a gated residual before each mixer and each MLP: the streams RMS-
    normalized one by one (weights 1 + w); r = their 4 x dim values times
    the down rows / 4; the block's input = the mean over the streams of
    the normalized streams times sigmoid(up . silu(r[:256])); after the
    block every stream gains the block's output times 2 sigmoid(r[256 + s]);
    the final mixer (without those weights) is the final norm;
  - DeltaNet's output gate is sigmoid(z) (Qwen3.6: silu(z));
  - PLE at the start of its layer: for each token the n-gram context of
    itself and the 2 tokens before it, cut at an eos token (the eos token of
    the PLE, or the sequence start, reads as eos onwards); per n of 2 and 3
    the 64-bit XOR of token * multiplier over the first n, and per head
    (8 for each n) the row (that % head size) + head offset of the table;
    16 rows of 128 make the token's 2048 values e; a key per stream (Wk e,
    normalized per stream) and one value (Wv e); per stream the dot of the
    key with the normalized stream / sqrt(dim), g = sigmoid(sign * sqrt|.|);
    the streams gain g v + silu(conv(norm(g v))), conv being depthwise over
    the 4 x dim channels with 4 taps at t - 9, t - 6, t - 3, t;
  - QSA on the attention layers: per token an indexer query of 4 heads of
    128 (Wq h, RMS-normalized per head, rotated at the token's position) and
    a raw key (Wk h); each complete block of 4 tokens gets one key: the mean
    of its raw keys, RMS-normalized, rotated at the block's first position.
    Token t scores the complete blocks up to it (block b visible when
    4b + 3 <= t): the sum over the heads of relu(q . key) / sqrt(128); it
    attends to the budget / 4 best blocks (ties: the earlier block) and to
    the tokens of its own incomplete block, every block while they are no
    more than budget / 4 (up to 2051 positions with the budget of 2048).

With REF_GGUF=MODEL.gguf and REF_EXACT=MAP.json (export_gguf_q4.py
--exact-map), the tensors the converter requantized (Q5_K, Q6_K into Q8_0)
are read from the GGUF instead, exactly: the reference then runs on the
GGUF's weights, as llama.cpp does.

Writes the float32 logits after the last token to OUT, for

  asm-llm -m MODEL --ple TABLE --tokens "$(cat IDS)" -n 1 --dump-logits x.bin

  python3 scripts/ref_q4.py MODEL.asmbin TABLE.gguf IDS OUT.bin [HIDDEN.bin]

IDS: a file of comma-separated token IDs. HIDDEN: the last token's state
after the final mixer (float32), as llama.cpp gives it for embeddings.
"""

import importlib.util
import mmap
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rq = load("ref_q35")
KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float64)


class Model(rq.Model):
    def __init__(self, path, table):
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        h = struct.unpack_from(rq.HEADER, self.mm, 0)
        (magic, version, self.dim, _, self.n_layers, self.n_heads, self.n_kv, self.hd, self.vocab, _, self.eps,
         self.theta, _, _, _, flags, _, self.off_emb, self.off_desc, self.stride, _, _, self.off_lm, _, _) = h
        if magic != b"ASML" or version != 7:
            raise SystemExit(f"{path}: not an .asmbin v7")
        self.n_exp, self.n_used, self.exp_dim, self.renorm, off_table = struct.unpack_from("<IIIIQ", self.mm, 128)
        (self.rot, self.sh_dim, self.n_kh, self.n_vh, self.kd, self.vd, self.taps) = struct.unpack_from("<7I",
                                                                                                         self.mm, 160)
        self.hc, self.lr, self.flags7 = struct.unpack_from("<III", self.mm, 228)
        (off_desc7,) = struct.unpack_from("<Q", self.mm, 240)
        self.fin = struct.unpack_from("<3Q", self.mm, 256)
        (self.ple_layer, self.ngram, self.per_gram, self.ple_taps, self.eos,
         self.ple_hd) = struct.unpack_from("<6I", self.mm, 280)
        n_ple = (self.ngram - 1) * self.per_gram
        self.mult = struct.unpack_from(f"<{self.ngram}Q", self.mm, 304)
        self.h_off = struct.unpack_from(f"<{n_ple}I", self.mm, 328)
        self.h_size = struct.unpack_from(f"<{n_ple}I", self.mm, 392)
        self.t_rows, self.t_off, t_size, t_type = struct.unpack_from("<QQQI", self.mm, 456)
        self.qsa = struct.unpack_from("<4I", self.mm, 484)   # indexer heads, head dim, budget, block
        self.table = [struct.unpack_from("<QQIIQ", self.mm, off_table + 32 * l) for l in range(self.n_layers)]
        self.desc = [struct.unpack_from("<16Q", self.mm, self.off_desc + self.stride * l)
                     for l in range(self.n_layers)]
        self.desc7 = [struct.unpack_from("<16Q", self.mm, off_desc7 + 128 * l) for l in range(self.n_layers)]
        self.tf = open(table, "rb")
        if os.fstat(self.tf.fileno()).st_size != t_size or t_type != 20:
            raise SystemExit(f"{table}: not the table this model was converted with")
        self.tmm = mmap.mmap(self.tf.fileno(), 0, access=mmap.ACCESS_READ)

    def exact(self, gguf, mapfile):
        """read the requantized tensors from the GGUF (REF_GGUF, REF_EXACT)"""
        import json
        self.xq = load("export_gguf_q4")
        self.xg = self.xq.em.GGUF(gguf)
        self.xmap = sorted(json.load(open(mapfile)), key=lambda e: e["off"])
        self.xoffs = [e["off"] for e in self.xmap]
        self.xcache = {}

    def q8(self, off, M, K):
        xm = getattr(self, "xmap", None)
        if xm:
            import bisect
            i = bisect.bisect_right(self.xoffs, off) - 1
            if i >= 0 and off < xm[i]["off"] + xm[i]["bytes"]:
                e = xm[i]
                r0 = (off - e["off"]) // (K + K // 16)
                base = e["rows"][0] if e["rows"] else 0
                if e["perm"] is None:
                    return self.xq.dequant(self.xg, e["name"], (base + r0, base + r0 + M)).astype(np.float64)
                if i not in self.xcache:
                    full = self.xq.dequant(self.xg, e["name"], tuple(e["rows"]) if e["rows"] else None)
                    self.xcache[i] = full[np.array(e["perm"])].astype(np.float64)
                return self.xcache[i][r0:r0 + M]
        return super().q8(off, M, K)

    def table_row(self, r):
        """row r of the IQ4_NL table -> float64 [128]"""
        b = np.frombuffer(self.tmm, np.uint8, self.ple_hd // 32 * 18, self.t_off + r * (self.ple_hd // 32 * 18))
        b = b.reshape(-1, 18)
        d = b[:, 0:2].copy().view("<f2").astype(np.float64)
        codes = np.concatenate([b[:, 2:] & 15, b[:, 2:] >> 4], axis=-1)
        return (KVALUES[codes] * d).reshape(-1)


def group_norm(m, x, w):
    """RMSNorm of each stream of x [n][hc x dim], weights w [hc x dim]"""
    n = len(x)
    s = x.reshape(n, m.hc, m.dim)
    s = s / np.sqrt((s * s).mean(-1, keepdims=True) + m.eps)
    return s.reshape(n, m.hc * m.dim) * w


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def hc_mix(m, H, off_norm, off_down, off_up, inject=True):
    """-> (the block's input [n][dim], the streams' weights [n][hc] or None)"""
    n, hcd = len(H), m.hc * m.dim
    Hn = group_norm(m, H, m.f32(off_norm, hcd))
    r = rq.aq(Hn, 'hcd') @ m.q8(off_down, m.lr + m.hc * inject, hcd).T / m.hc
    gate = sigmoid(rq.aq(rq.silu(r[:, :m.lr]), 'hcu') @ m.q8(off_up, hcd, m.lr).T)
    mixed = (gate * Hn).reshape(n, m.hc, m.dim).mean(1)
    return mixed, (2 * sigmoid(r[:, m.lr:]) if inject else None)


def ple_rows(m, ids):
    """the 16 table rows of each token -> int [n][16]"""
    out = np.empty((len(ids), len(m.h_off)), np.int64)
    for i, tok in enumerate(ids):
        ctx, cut = [tok], False
        for s in range(1, m.ngram):
            t = ids[i - s] if i - s >= 0 else None
            cut = cut or t is None or t == m.eos
            ctx.append(m.eos if cut else t)
        for ng in range(2, m.ngram + 1):
            mixed = 0
            for j in range(ng):
                mixed ^= (ctx[j] * m.mult[j]) & (2**64 - 1)
            for g in range(m.per_gram):
                h = (ng - 2) * m.per_gram + g
                out[i, h] = mixed % m.h_size[h] + m.h_off[h]
    return out


def ple(m, w7, H, ids):
    n, d, hcd = len(H), m.dim, m.hc * m.dim
    rows = ple_rows(m, ids)
    e = np.stack([np.concatenate([m.table_row(r) for r in rr]) for rr in rows])
    key = group_norm(m, e @ m.f32(w7[6], hcd * d).reshape(hcd, d).T, m.f32(w7[8], hcd))
    val = e @ m.f32(w7[7], d * d).reshape(d, d).T
    q = group_norm(m, H, m.f32(w7[9], hcd))
    s = (key * q).reshape(n, m.hc, d).sum(-1) / np.sqrt(d)
    g = sigmoid(np.sign(s) * np.sqrt(np.maximum(np.abs(s), 1e-6)))
    gated = (g[:, :, None] * val[:, None, :]).reshape(n, hcd)
    gn = group_norm(m, gated, m.f32(w7[10], hcd))
    taps = m.f32(w7[11], m.ple_taps * hcd).reshape(m.ple_taps, hcd)
    dil = m.ngram
    conv = np.zeros_like(gn)
    for k in range(m.ple_taps):
        sh = (m.ple_taps - 1 - k) * dil
        conv[sh:] += taps[k] * gn[:n - sh]
    return H + gated + rq.silu(conv)


def qsa_mask(m, w7, h, pos):
    """the cells each token attends to: 0, else -inf ([n][n]); the count of tokens past the budget"""
    heads, idim, budget, block = m.qsa
    n = len(h)
    q = h @ m.f32(w7[12], heads * idim * m.dim).reshape(heads * idim, m.dim).T
    k = h @ m.f32(w7[13], idim * m.dim).reshape(idim, m.dim).T
    q = rq.rope(rq.rmsnorm(q.reshape(n, heads, idim), m.f32(w7[14], idim), m.eps), pos, m.theta, m.rot)
    nb = n // block
    pk = k[:nb * block].reshape(nb, block, idim).mean(1)
    pk = rq.rope(rq.rmsnorm(pk[:, None, :], m.f32(w7[15], idim), m.eps), pos[:nb * block:block], m.theta, m.rot)
    pk = pk[:, 0]
    keep = budget // block
    mask = np.full((n, n), -np.inf)
    sparse, ties = 0, 0
    for t in range(n):
        nvis = (t + 1) // block
        if nvis <= keep:
            mask[t, :t + 1] = 0
            continue
        s = np.maximum(q[t] @ pk[:nvis].T, 0).sum(0) / np.sqrt(idim)
        order = np.lexsort((np.arange(nvis), -s))
        ties += s[order[keep - 1]] == s[order[keep]]
        mask[t, (order[:keep, None] * block + np.arange(block)).reshape(-1)] = 0
        mask[t, nvis * block:t + 1] = 0
        sparse += 1
    return mask, sparse, ties


def attention(m, w, w7, h, pos):
    """ref_q35.attention, with the cells of QSA when the file has its indexer"""
    if not m.flags7 & 4:
        return rq.attention(m, w, h, pos)
    n, hd, nh, nkv = len(h), m.hd, m.n_heads, m.n_kv
    qd, kvd = nh * hd, nkv * hd
    y = rq.aq(h, 'attn') @ m.q8(w[5], 2 * qd + 2 * kvd, m.dim).T
    q = y[:, :qd].reshape(n, nh, hd)
    k = y[:, qd:qd + kvd].reshape(n, nkv, hd)
    v = y[:, qd + kvd:qd + 2 * kvd].reshape(n, nkv, hd)
    gate = y[:, qd + 2 * kvd:]
    q = rq.rope(rq.rmsnorm(q, m.f32(w[3], hd), m.eps), pos, m.theta, m.rot)
    k = rq.rope(rq.rmsnorm(k, m.f32(w[4], hd), m.eps), pos, m.theta, m.rot)
    mask, sparse, ties = qsa_mask(m, w7, h, pos)
    if sparse:
        print(f"QSA: {sparse} of {n} tokens past the budget, {ties} with a tie at its edge", file=sys.stderr)
    g = nh // nkv
    att = np.empty((n, nh, hd))
    for i in range(nh):
        s = q[:, i] @ k[:, i // g].T / np.sqrt(hd) + mask
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        att[:, i] = p @ v[:, i // g]
    o = att.reshape(n, qd) / (1 + np.exp(-gate))
    return rq.aq(o, 'o') @ m.q8(w[8], m.dim, qd).T


def forward(m, ids, dump=None):
    n, d = len(ids), m.dim
    x = np.stack([m.q8(m.off_emb + t * (d + d // 16), 1, d)[0] for t in ids])
    H = np.tile(x, (1, m.hc))
    pos = np.arange(n, dtype=np.float64)
    for l in range(m.n_layers):
        w, w7 = m.desc[l], m.desc7[l]
        if l == m.ple_layer and m.flags7 & 2:
            H = ple(m, w7, H, ids)
        h, inj = hc_mix(m, H, w7[0], w7[1], w7[2])
        y = attention(m, w, w7, h, pos) if w[0] == 1 else rq.deltanet(m, w, h, sigmoid)
        H = H + (inj[:, :, None] * y[:, None, :]).reshape(n, -1)
        h, inj = hc_mix(m, H, w7[3], w7[4], w7[5])
        y, ne = rq.moe(m, l, w, h)
        H = H + (inj[:, :, None] * y[:, None, :]).reshape(n, -1)
        if dump:
            H.astype(np.float32).tofile(f"{dump}.{l}")
        print(f"layer {l + 1}/{m.n_layers} ({'attention' if w[0] == 1 else 'DeltaNet'}): {ne} experts",
              file=sys.stderr, flush=True)
    xl, _ = hc_mix(m, H[-1:], *m.fin, inject=False)
    xl = xl[0]
    forward.hidden = xl
    out = np.empty(m.vocab, np.float64)
    q6 = m.flags7 & 8                   # the LM head in asm Q6_K rows (the GGUF's values)
    xq = load("export_gguf_q4") if q6 else None
    for r in range(0, m.vocab, 8192):
        nr = min(8192, m.vocab - r)
        if q6:
            rb = d // 256 * 210
            w = xq.q6k_asm_dequant(np.frombuffer(m.mm, np.uint8, nr * rb, m.off_lm + r * rb), nr, d)
            out[r:r + nr] = w.astype(np.float64) @ rq.aq(xl, 'lm')
        else:
            out[r:r + nr] = m.q8(m.off_lm + r * (d + d // 16), nr, d) @ rq.aq(xl, 'lm')
    return out


def main():
    if len(sys.argv) not in (5, 6):
        raise SystemExit(__doc__)
    m = Model(sys.argv[1], sys.argv[2])
    if os.environ.get("REF_GGUF"):
        m.exact(os.environ["REF_GGUF"], os.environ["REF_EXACT"])
    ids = [int(t) for t in open(sys.argv[3]).read().replace("\n", "").split(",") if t.strip()]
    logits = forward(m, ids, os.environ.get("REF_DUMP"))
    logits.astype(np.float32).tofile(sys.argv[4])
    if len(sys.argv) == 6:
        forward.hidden.astype(np.float32).tofile(sys.argv[5])
    top = np.argsort(-logits)[:5]
    print("top-5:", ", ".join(f"{t} {logits[t]:.3f}" for t in top))


if __name__ == "__main__":
    main()
