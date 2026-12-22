#!/usr/bin/env python3
"""
The LM head of a GGUF by product quantization, for asm-llm --mtp-pq: the MTP
block's drafts take their token from these 4-bit codes instead of the whole
head.

Each row of the head (vocab x dim) is cut into subspaces of 4 dimensions; per
subspace 16 centroids (k-means++, then 20 rounds over all rows) and per row
the code of the nearest one. The distances weight each dimension by the RMS
of the head's input in the drafts (asm-llm --mtp-xrms FILE): a few dimensions
of that input are 20 times the others, and codes made without the weights
lose them. The engine scores every row from 16-entry tables of the centroids'
dot products with x, takes the 256 best rows and computes their exact logits
with the head itself: a draft is the full head's whenever its row is among
them.

Layout (little-endian):
  0    u32 "APQ1", u32 vocab, u32 dim, u32 4 (dimensions a subspace), u32 16
       (centroids), u32 16 (rows a block of codes); zeros up to 64
  64   per subspace s, per dimension j, the component j of its 16 centroids
       (f32), 256 bytes a subspace
  64 + 64 dim   per block of 16 rows, per pair of subspaces (2p, 2p + 1), 16
       bytes: byte r = row r's code of subspace 2p | its code of 2p + 1 << 4

At 24, u32 N (--draft N, 256 unless given; 0: none): the file ends in N of the
subspaces (u16, ascending), those whose table entries vary the most over the
rows, by the RMS files. The engine scores the drafts' rows by them alone, from
a copy of their codes: half the memory a draft reads at 256 of 512, and of 303
recorded drafts all are still among its 1024 candidates (with 192, 300). In
place of the GGUF a file without a second layer gets such a list, its codes as
they are.

With --after FIRST.pq the file holds a second layer for asm-llm --head-pq: the
same codes, but of what FIRST's leave of each row, so that both together give
a row's score about 1.7 times closer; the engine then takes the trunk's own
tokens from the scores too, when their margin over the rows left out vouches
for them. The layout is the same with "APQ2", at 24 u32 512 (rows named at the
end), at 28 the u32 sum of FIRST's centroids as u32 words, and after the codes
the 512 rows (u32, ascending) whose weighted residual is the largest: the
engine always computes their logits exactly.

The k-means is deterministic (fixed seeds, distances without BLAS), so the
same GGUF and RMS files give the same file.

  asm-llm -m MODEL.asmbin --ple TABLE.gguf --mtp MODEL.mtp --mtp-stats --mtp-xrms xrms.f32 -p "..."
  python3 scripts/export_head_pq.py MODEL.gguf OUT.pq xrms.f32 [more RMS files]
  python3 scripts/export_head_pq.py MODEL.gguf OUT.pq2 xrms.f32 [the same files] --after OUT.pq
"""
import argparse
import importlib.util
import multiprocessing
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


q4 = load("export_gguf_q4")

MAGIC = 0x31515041                      # "APQ1"
MAGIC2 = 0x32515041                     # "APQ2"
KEEP = 512                              # the second layer's rows named at the end
HEADER = 64
D = 4                                   # dimensions a subspace
NC = 16                                 # centroids a subspace
RB = 16                                 # rows a block of codes
BATCH = 8                               # subspaces a task

W = None                                # the head [vocab][dim] (f32), for the workers
WD = None                               # the dimensions' weights


def nearest(p, c):
    """the nearest of the centroids c [16][D] to each row of p [V][D]"""
    d = (p[:, None, 0] - c[None, :, 0]) ** 2
    for j in range(1, D):
        d += (p[:, None, j] - c[None, :, j]) ** 2
    return d.argmin(axis=1)


def kpp(p, rng):
    """k-means++: each next centroid a row drawn with the probability of its squared distance to
    the nearest one so far"""
    V = p.shape[0]
    c = np.empty((NC, D), np.float32)
    c[0] = p[rng.integers(V)]
    d2 = ((p - c[0]).astype(np.float64) ** 2).sum(axis=1)
    for k in range(1, NC):
        c[k] = p[rng.choice(V, p=d2 / d2.sum())]
        d2 = np.minimum(d2, ((p - c[k]).astype(np.float64) ** 2).sum(axis=1))
    return c


def kmeans(task):
    """subspaces s0 .. s0 + n - 1 -> (s0, centroids [n][16][D] unweighted, codes [V][n],
    the weighted squared error)"""
    s0, n, iters = task
    V = W.shape[0]
    C = np.empty((n, NC, D), np.float32)
    codes = np.empty((V, n), np.uint8)
    err = 0.0
    for b in range(n):
        s = s0 + b
        w = WD[s * D:(s + 1) * D]
        p = W[:, s * D:(s + 1) * D] * w
        c = kpp(p, np.random.default_rng(1000 + s))
        for _ in range(iters):
            a = nearest(p, c)
            cnt = np.bincount(a, minlength=NC)
            sums = np.stack([np.bincount(a, weights=p[:, j], minlength=NC) for j in range(D)], axis=1)
            nc = np.where(cnt[:, None] > 0, sums / np.maximum(cnt, 1)[:, None], c).astype(np.float32)
            for k in np.nonzero(cnt == 0)[0]:       # an empty one takes the farthest row
                nc[k] = p[((p - nc[a]) ** 2).sum(axis=1).argmax()]
            c = nc
        a = nearest(p, c)
        err += float(((p - c[a]).astype(np.float64) ** 2).sum())
        codes[:, b] = a
        C[b] = c / w
    return s0, C, codes, err


def first_layer(path):
    """a file without a second layer, mapped -> it, vocab, dim, the bytes before its list"""
    f = np.memmap(path, np.uint8, "r")
    magic, V, K, d, nc, rb, n = struct.unpack("<7I", f[:28].tobytes())
    end = HEADER + 64 * K + V * K // 8
    if (magic, d, nc, rb) != (MAGIC, D, NC, RB) or f.size != end + 2 * n:
        raise SystemExit(f"{path}: not a first layer")
    return f, V, K, end


def heaviest(C, count, n):
    """the n subspaces (ascending) whose centroids' weighted variance over the rows is the largest:
    C [S][16][D], count [S][16] the rows of each"""
    p = count / count.sum(axis=1, keepdims=True)
    mean = (p[:, :, None] * C).sum(axis=1)
    var = ((p[:, :, None] * (C - mean[:, None]) ** 2).sum(axis=1) * WD.reshape(-1, D).astype(np.float64) ** 2).sum(axis=1)
    return np.sort(np.argsort(-var, kind="stable")[:n]).astype("<u2")


def write(out, *parts):
    """the parts as the file out, whole or not at all"""
    with open(out + ".part", "wb") as f:
        for p in parts:
            f.write(p)
    os.replace(out + ".part", out)


def add_list(path, out, n):
    """the file at path with a list of n subspaces for the drafts, as out"""
    f, V, K, end = first_layer(path)
    if WD.size != K or n > K // D:
        raise SystemExit(f"{path} has {K} dimensions: not as many in the RMS files, or fewer than --draft's")
    C = np.frombuffer(f[HEADER:HEADER + 64 * K].tobytes(), "<f4").reshape(K // D, D, NC).transpose(0, 2, 1)
    P = np.asarray(f[HEADER + 64 * K:end]).reshape(V // RB, K // 8, RB)
    count = np.empty((K // D, NC))
    for p in range(K // 8):
        c = P[:, p].reshape(V)
        count[2 * p] = np.bincount(c & 15, minlength=NC)
        count[2 * p + 1] = np.bincount(c >> 4, minlength=NC)
    head = bytearray(f[:end].tobytes())
    head[24:28] = struct.pack("<I", n)
    write(out, head, heaviest(C, count, n).tobytes())


def subtract(path, V, K):
    """W less the rows that the codes of the file at path give -> the u32 sum of its centroids"""
    f, v, k, end = first_layer(path)
    if (v, k) != (V, K):
        raise SystemExit(f"{path}: not a first layer of this head")
    cent = f[HEADER:HEADER + 64 * K]
    C = np.frombuffer(cent.tobytes(), "<f4").reshape(K // D, D, NC).transpose(0, 2, 1)
    P = f[HEADER + 64 * K:end].reshape(V // RB, K // 8, RB)
    for p in range(K // 8):
        c = np.asarray(P[:, p]).reshape(V)
        W[:, 8 * p:8 * p + 4] -= C[2 * p][c & 15]
        W[:, 8 * p + 4:8 * p + 8] -= C[2 * p + 1][c >> 4]
    return int(np.frombuffer(cent.tobytes(), "<u4").sum(dtype=np.uint64)) & 0xffffffff


def main():
    global W, WD
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gguf", help="the model, or a file without a second layer to give a list of --draft subspaces")
    ap.add_argument("out")
    ap.add_argument("xrms", nargs="+", help="asm-llm --mtp-xrms files (f32 [dim]); their mean square")
    ap.add_argument("--tensor", default="output.weight")
    ap.add_argument("--after", help="a first layer (the output without this option): the second one's file for --head-pq")
    ap.add_argument("--draft", type=int, default=256, help="subspaces that the drafts are scored by, a multiple of 8 "
                    "(0: all; not with --after)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    t0 = time.time()
    if a.draft < 0 or a.draft % 8:
        raise SystemExit("--draft: a multiple of 8")
    if os.path.exists(a.out):
        with open(a.out, "rb") as f:
            if f.read(4) not in (b"", b"APQ1", b"APQ2"):
                raise SystemExit(f"{a.out} exists and is not such a file: not overwritten")
    sq = []
    for f in a.xrms:
        x = np.fromfile(f, dtype="<f4")
        if not x.size or (sq and x.size != sq[0].size) or not np.isfinite(x).all():
            raise SystemExit(f"{f}: not finite f32 values, as many as the others")
        sq.append(x.astype(np.float64) ** 2)
    wd = np.sqrt(np.mean(sq, axis=0))
    WD = np.maximum(wd, wd.max() * 1e-6).astype(np.float32)
    with open(a.gguf, "rb") as f:
        listed = f.read(4) == struct.pack("<I", MAGIC)
    if listed:
        if a.after:
            raise SystemExit("--after needs the GGUF, not a file without a second layer")
        add_list(a.gguf, a.out, a.draft)
        print(f"{a.out}: {os.path.getsize(a.out)} bytes, the drafts by {a.draft} subspaces")
        return
    g = q4.em.GGUF(a.gguf)
    if a.tensor not in g.tensors:
        raise SystemExit(f"no {a.tensor} in the GGUF")
    dims = g.tensors[a.tensor][0]
    K, V = dims[0], int(np.prod(dims[1:]))
    if K % 32 or V % RB:
        raise SystemExit(f"{a.tensor} is {V} x {K}: dim must be a multiple of 32, vocab of {RB}")
    if WD.size != K:
        raise SystemExit(f"{a.tensor} has {K} dimensions: not as many in the RMS files")
    if not a.after and a.draft > K // D:
        raise SystemExit(f"{a.tensor} has {K // D} subspaces: fewer than --draft's")
    W = np.empty((V, K), np.float32)
    step = 16384
    for r in range(0, V, step):
        W[r:r + min(step, V - r)] = q4.dequant(g, a.tensor, (r, r + min(step, V - r)))
    print(f"{a.tensor}: {V} x {K}, read in {time.time() - t0:.0f} s; weights from {len(a.xrms)} RMS file(s), "
          f"largest/median {WD.max() / np.median(WD):.1f}", flush=True)
    check = subtract(a.after, V, K) if a.after else 0
    S = K // D
    tasks = [(s, min(BATCH, S - s), a.iters) for s in range(0, S, BATCH)]
    C = np.empty((S, NC, D), np.float32)
    codes = np.empty((V, S), np.uint8)
    err = 0.0
    with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
        for s0, c, cd, e in pool.imap_unordered(kmeans, tasks):
            C[s0:s0 + c.shape[0]] = c
            codes[:, s0:s0 + c.shape[0]] = cd
            err += e
    tot = float(((W.astype(np.float64) * WD) ** 2).sum())
    print(f"k-means of {S} subspaces in {time.time() - t0:.0f} s, weighted relative squared error {err / tot:.4f}",
          flush=True)
    cb = codes.reshape(V // RB, RB, S // 2, 2)
    packed = (cb[..., 0] | (cb[..., 1] << 4)).astype(np.uint8).transpose(0, 2, 1)
    head = (MAGIC2, V, K, D, NC, RB, KEEP, check) if a.after else (MAGIC, V, K, D, NC, RB)
    parts = [struct.pack(f"<{len(head)}I", *head).ljust(HEADER, b"\0"),
             np.ascontiguousarray(C.transpose(0, 2, 1)).astype("<f4").tobytes(), np.ascontiguousarray(packed).tobytes()]
    if a.after:
        left = np.zeros(V)
        for s in range(S):
            d = (W[:, s * D:(s + 1) * D] - C[s][codes[:, s]]) * WD[s * D:(s + 1) * D]
            left += (d.astype(np.float64) ** 2).sum(axis=1)
        parts.append(np.sort(np.argsort(-left, kind="stable")[:KEEP]).astype("<u4").tobytes())
    write(a.out, *parts)
    if a.draft and not a.after:
        add_list(a.out, a.out, a.draft)
    print(f"{a.out}: {os.path.getsize(a.out)} bytes ({os.path.getsize(a.out) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
