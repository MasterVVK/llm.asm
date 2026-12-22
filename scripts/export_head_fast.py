#!/usr/bin/env python3
"""
Codes of the LM head's rows with short ones first, for asm-llm --head-pq (an
"APQ3" file): the trunk's tokens and the MTP block's drafts without the whole
head. aarch64/heads.s describes the file and how the engine uses it.

What it makes from a GGUF and from the head's inputs that the engine recorded
(asm-llm --head-log; the more of them, and the more like the texts to come,
the better):
  - the H rows that are among the 16 largest logits most often: always scored
  - every row's codes, a code per 4 dimensions (export_head_pq.py's), and for
    the frequent rows what to add to their scores
  - the short codes of the other rows: the dimensions that move their logits
    most, each times its RMS in the recorded inputs, in subspaces of 1, 2, 4 or
    8 that leave the least error, 16 centroids each
  - the factors of the thresholds: with L the largest exact logit of the 8 rows
    tried first and s the spread of the frequent rows' scores, a row is looked
    at closer when its score is at least mean + a L + b s. b is what the
    recorded inputs' best rows need, but for the share --miss of them; where
    that is less than a few inputs, from the tail of the values they need
The scores are the engine's integer sums. Texts to come have best rows that the
recorded ones do not have, so for the thresholds a row counts as frequent for an
input only if the other four fifths of the recording make it so. It says how
thresholds fitted on four fifths do on the last one, then fits them on all of
them. What the engine misses later is measured, not proven: about that share.

  asm-llm -m MODEL.asmbin --ple TABLE.gguf --mtp MODEL.mtp --mtp-spec --mtp-draft 3 --head-log a.log -p "..."
  python3 scripts/export_head_fast.py MODEL.gguf OUT.apq3 a.log [more logs] [--codes HEAD.pq]

--codes takes the codes of a file of export_head_pq.py; without it they are
made here in the same way, their weights the RMS of the drafts' inputs.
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


pq = load("export_head_pq")
q4 = pq.q4

MAGIC = 0x33515041                      # "APQ3"
FIRST = 8                               # frequent rows tried first (heads.s: HQ_Q), the best of
BLOCK = 256                             # as many blocks of this many rows (16 HQ_AB)
TOP = 16                                # a row is counted when it is among so many largest logits
FOLDS, RUNS = 5, 25                     # each kind's inputs in so many runs, every fifth in the same fold
FULL, SHORT = 127, 63                   # the largest table entries: of all codes, of the short ones
KINDS = ("trunk", "drafts")
FACTOR_A = ((.3, .1, .4), (.3, .05, .4))        # per kind: frequent, short scores, scores by all codes
SHARE = ((.4, .4, .2), (.4, .4, .2))            # of the misses allowed (--miss), per threshold
SKIP_D, SKIP_MISS = 6.0, 2.6e-3                 # drafts: no other row is looked at from c + d s on
TAIL, FEW = 80, 8                               # below FEW misses allowed: an exponential tail through the TAIL least values
LEFT = {1: 0.0115, 2: 0.107, 4: 0.335, 8: 0.57}  # what 16 centroids leave of a Gaussian's variance, by dimensions

W = X = R = None                        # the head [V][K], the inputs [N][K], the short codes' input (for the workers)
P = {}                                  # the file's parts


def nearest(p, c):
    """the nearest of the centroids c [16][d] to each row of p [n][d]"""
    d = (p[:, None, 0] - c[None, :, 0]) ** 2
    for j in range(1, p.shape[1]):
        d += (p[:, None, j] - c[None, :, j]) ** 2
    return d.argmin(axis=1)


def means(p, a, c):
    n = np.bincount(a, minlength=16)
    s = np.stack([np.bincount(a, weights=p[:, j], minlength=16) for j in range(p.shape[1])], axis=1)
    return np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], c).astype(np.float32)


def short(task):
    """a subspace of the short codes, dimensions a .. a + d - 1 of R -> its centroids, every row's code"""
    s, a, d = task
    p = R[P["rest"], a:a + d]
    if d == 1:
        c = np.quantile(p[:, 0], (np.arange(16) + .5) / 16)[:, None].astype(np.float32)
    else:                               # k-means++
        rng = np.random.default_rng(2000 + s)
        c = np.empty((16, d), np.float32)
        c[0] = p[rng.integers(len(p))]
        e = ((p - c[0]).astype(np.float64) ** 2).sum(axis=1)
        for k in range(1, 16):
            c[k] = p[rng.choice(len(p), p=e / e.sum())]
            e = np.minimum(e, ((p - c[k]).astype(np.float64) ** 2).sum(axis=1))
    for _ in range(12):
        c = means(p, nearest(p, c), c)
    return s, c, nearest(R[:, a:a + d], c).astype(np.uint8)


def subspaces(var, n):
    """the first dimensions (variances var, largest first) in n subspaces of 1, 2, 4 or 8 -> [(first, dimensions)]"""
    m = min(len(var), 8 * n)
    lg = np.concatenate([[0], np.cumsum(np.log(np.maximum(var[:m], 1e-30)))])
    cost = np.full(m + 1, np.inf)
    cost[0] = 0
    back = []
    for _ in range(n):
        new, by = np.full(m + 1, np.inf), np.zeros(m + 1, np.int8)
        for d, left in LEFT.items():
            v = cost[:m + 1 - d] + left * d * np.exp((lg[d:] - lg[:-d]) / d)
            w = v < new[d:]
            new[d:][w], by[d:][w] = v[w], d
        cost = new
        back.append(by)
    total = np.concatenate([[0], np.cumsum(var)])
    i = int(np.argmin(cost + total[-1] - total[:m + 1]))
    seg = []
    for by in reversed(back):
        d = int(by[i])
        seg.append((i - d, d))
        i -= d
    return seg[::-1]


def tables(t, top):
    """entries t [n][subspaces][16] -> u8 tables, what 1 in a sum stands for [n], what a sum of 0 does [n]"""
    lo = t.min(axis=2)
    unit = (t.max(axis=2) - lo).max(axis=1) / np.float32(top)
    return np.rint((t - lo[:, :, None]) / unit[:, None, None]).astype(np.uint8), unit, lo.sum(axis=1)


def sums(lut, codes):
    """the tables [n][S][16] and rows' packed codes [S / 2][rows] -> the sums [n][rows]"""
    out = np.zeros((len(lut), codes.shape[1]), np.uint16)
    for p in range(len(codes)):
        two = (lut[:, 2 * p + 1, :, None].astype(np.uint16) + lut[:, 2 * p, None, :]).reshape(len(lut), 256)
        out += np.take(two, codes[p], axis=1)
    return out


def full_tables(x):
    n = len(x)
    return tables(np.einsum("nsj,sjk->nsk", x.reshape(n, -1, 4), P["cent"], optimize=True), FULL)


def short_tables(x, use):
    s = P["na"] if use else P["nt"]
    return tables(np.einsum("nsj,sjk->nsk", x[:, P["dims"][:s]], P["cent0"][:s], optimize=True), SHORT)


def score(task):
    """for the inputs a .. b - 1: L, s, whether the best row is frequent (without it: L is that of the other rows), whether
    it is among the rows tried first, its scores less the mean: as a frequent row, short (the trunk's codes, the drafts'),
    by all the codes"""
    a, b = task
    H, order, place = P["H"], P["order"], P["place"]
    x = np.asarray(X[a:b], np.float32)
    n = len(x)
    row = np.arange(n)
    lut, unit, low = full_tables(x)
    q = sums(lut, P["fcodes"]).astype(np.int64)
    q = np.clip(q + np.clip(np.rint(P["off"][:H] / unit[:, None]), -32768, 32767).astype(np.int64), 0, 65535)
    mu, sd = q.mean(axis=1), q.std(axis=1) * unit
    blocks = q.reshape(n, H // BLOCK, BLOCK)
    top = blocks.max(axis=2)
    pick = np.argsort(-top, axis=1, kind="stable")[:, :FIRST]
    first = pick * BLOCK + blocks[row[:, None], pick].argmax(axis=2)
    rows = (order[first][:, :, None] // 4 * 4 + np.arange(4)).reshape(n, -1)
    best, known = P["best"][a:b], P["known"][a:b]
    it = rows == best[:, None]
    L = np.where(it & ~known[:, None], -np.inf, np.einsum("nd,nkd->nk", x, W[rows])).max(axis=1)
    out = np.zeros((n, 8), np.float32)
    out[:, 0], out[:, 1], out[:, 2] = L, sd, known
    out[:, 3] = it.any(axis=1) & known
    out[:, 4] = np.where(known, (q[row, np.minimum(place[best], H - 1)] - mu) * unit, 0)
    rare = np.nonzero(~known)[0]
    if len(rare):
        m0 = x[rare] @ P["mean"]
        r = best[rare]
        for use, col in ((0, 5), (1, 6)):
            t, u, lo = short_tables(x[rare], use)
            c = P["short"][:t.shape[1], r].T
            out[rare, col] = np.take_along_axis(t, c[:, :, None].astype(np.int64), 2)[:, :, 0].sum(axis=1) * u + lo
        c = P["codes"][:, r].T
        out[rare, 7] = np.take_along_axis(lut[rare], c[:, :, None].astype(np.int64), 2)[:, :, 0].sum(axis=1) * unit[rare] + low[rare] - m0
    return a, out


def count(task):
    """for one input i of the kind use, under the factors f: the rows that pass the short scores, the scores by all the codes"""
    i, use, f, skip = task
    x = np.asarray(X[i:i + 1], np.float32)
    L, sd = P["stats"][i, :2]
    if L >= skip[0] + skip[1] * sd:
        return use, 0, 0
    t, u, lo = short_tables(x, use)
    s = t.shape[1]
    c = P["spacked"][:s // 2]
    q = sums(t, c)[0]
    at = np.nonzero(q * u[0] + lo[0] >= f[1][0] * L + f[1][1] * sd)[0]
    lut, unit, low = full_tables(x)
    r = P["codes"][:, P["order"][P["H"] + at]]
    q = lut[0][np.arange(len(r))[:, None], r].sum(axis=0) * unit[0] + low[0] - x[0] @ P["mean"]
    return use, len(at), int((q >= f[2][0] * L + f[2][1] * sd).sum())


def least(v, m):
    """what all but m (not a whole number) of the inputs need, from the needs v of those that have any, sorted"""
    if not len(v):
        return -8.0
    if m >= FEW:
        return float(v[min(round(m), len(v)) - 1])
    k = min(TAIL, len(v) - 1)
    if k < FEW:
        return float(v[0]) - 1
    return min(float(v[k] - (v[k] - v[:k]).mean() * np.log(k / m)), float(v[0]) if m < 1 else np.inf)


def fit(st, sel, use, miss):
    """the factors for the inputs sel (a mask): each b the largest that should leave the share miss of such inputs out"""
    L, sd, fr, found = st[:, 0], st[:, 1], st[:, 2] > 0, st[:, 3] > 0
    y = (st[:, 4], st[:, 6 if use else 5], st[:, 7])
    f = []
    for k in range(3):
        a = FACTOR_A[use][k]
        at = np.nonzero(sel & ~found & (fr if k == 0 else ~fr))[0]
        f.append((a, least(np.sort((y[k][at] - a * L[at]) / sd[at]), miss * SHARE[use][k] * sel.sum())))
    skip = (1e30, 0.0)
    if use:
        at = np.nonzero(sel & ~found & ~fr)[0]
        v = np.sort(L[at] - SKIP_D * sd[at])[::-1]
        m = round(SKIP_MISS * sel.sum())
        skip = (float(v[min(m, len(v) - 1)]) if len(v) else 1e30, SKIP_D)
    return f, skip


def missed(st, sel, use, f, skip):
    L, sd, fr, found = st[:, 0], st[:, 1], st[:, 2] > 0, st[:, 3] > 0
    t = [a * L + b * sd for a, b in f]
    y = st[:, 6 if use else 5]
    bad = np.where(fr, st[:, 4] < t[0], (y < t[1]) | (st[:, 7] < t[2]) | (L >= skip[0] + skip[1] * sd))
    return int((bad & ~found & sel).sum())


def best_rows(fold, chunk=128):
    """each input's largest logit's row and, for each fold of the inputs, how often and how high the rows are among the largest"""
    best, cnt = np.empty(len(X), np.int64), np.zeros((FOLDS, len(W)))
    for a in range(0, len(X), chunk):
        g = np.asarray(X[a:a + chunk], np.float32) @ W.T
        best[a:a + chunk] = g.argmax(axis=1)
        t = np.argpartition(-g, TOP, axis=1)[:, :TOP]
        t = np.take_along_axis(t, np.argsort(-np.take_along_axis(g, t, 1), axis=1, kind="stable"), 1)
        for r in range(TOP):
            np.add.at(cnt, (fold[a:a + chunk], t[:, r]), 1 / (r + 1))
    return best, cnt


def read_codes(path, V, K):
    """an export_head_pq.py file -> centroids [K / 4][4][16], codes [K / 4][V]"""
    f = np.memmap(path, np.uint8, "r")
    if struct.unpack("<6I", f[:24].tobytes()) != (pq.MAGIC, V, K, 4, 16, 16) or f.size < 64 + 64 * K + V * K // 8:
        raise SystemExit(f"{path}: not a file of export_head_pq.py for this head")
    c = np.frombuffer(f[64:64 + 64 * K].tobytes(), "<f4").reshape(K // 4, 4, 16)
    p = np.asarray(f[64 + 64 * K:64 + 64 * K + V * K // 8]).reshape(V // 16, K // 8, 16).transpose(1, 0, 2).reshape(K // 8, V)
    codes = np.empty((K // 4, V), np.uint8)
    codes[0::2], codes[1::2] = p & 15, p >> 4
    return c, codes


def blocks(c):
    """codes [subspaces][rows] -> per block of 16 rows, per pair of subspaces 16 bytes"""
    p = c[0::2] | (c[1::2] << 4)
    return p.reshape(len(p), -1, 16).transpose(1, 0, 2).tobytes()


def main():
    global W, X, R
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("logs", nargs="+", help="files of asm-llm --head-log")
    ap.add_argument("--codes", help="a file of export_head_pq.py: its codes (default: made here)")
    ap.add_argument("--tensor", default="output.weight")
    ap.add_argument("--frequent", type=int, default=16384, help="the rows always scored (a multiple of 256)")
    ap.add_argument("--short", type=int, default=160, help="short codes a row")
    ap.add_argument("--short-drafts", type=int, default=96, help="those the drafts take, the first ones")
    ap.add_argument("--miss", type=float, nargs=2, default=(2.5e-5, 4.5e-3), metavar=("TRUNK", "DRAFTS"),
                    help="the share of the inputs whose best row may stay out")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    t0 = time.time()

    def say(s):
        print(f"{time.time() - t0:6.0f} s  {s}", flush=True)

    g = q4.em.GGUF(a.gguf)
    if a.tensor not in g.tensors:
        raise SystemExit(f"no {a.tensor} in the GGUF")
    dims = g.tensors[a.tensor][0]
    K, V = dims[0], int(np.prod(dims[1:]))
    H, NT, NA = a.frequent, a.short, a.short_drafts
    if K % 256 or V % 32 or H % 256 or not 0 < H < V or NA % 8 or NT % 8 or not 0 < NA <= NT <= 512:
        raise SystemExit("the sizes do not fit (heads.s: hq_open)")
    rec = np.dtype([("kind", "<u4"), ("x", "<f4", (K,))])
    kinds, xs = [], []
    for f in a.logs:
        if os.path.getsize(f) % rec.itemsize or not os.path.getsize(f):
            raise SystemExit(f"{f}: not records of a kind and {K} f32")
        r = np.memmap(f, rec, "r")
        ok = (r["kind"] <= 1) & np.isfinite(r["x"]).all(axis=1)
        kinds.append(np.asarray(r["kind"][ok], np.int64))
        xs.append(np.asarray(r["x"][ok]))
    kind, X = np.concatenate(kinds), np.concatenate(xs)
    if not (kind == 0).any():
        raise SystemExit("no inputs of the trunk's head in the logs")
    W = np.empty((V, K), np.float32)
    for r in range(0, V, 16384):
        W[r:r + 16384] = q4.dequant(g, a.tensor, (r, min(r + 16384, V)))
    say(f"{a.tensor}: {V} x {K}; {(kind == 0).sum()} inputs of the trunk's head, {(kind == 1).sum()} of the drafts'")
    fork = multiprocessing.get_context("fork")

    fold = np.empty(len(X), np.int64)
    for use in (0, 1):
        at = np.nonzero(kind == use)[0]
        fold[at] = np.arange(len(at)) * RUNS // max(len(at), 1) % FOLDS
    P["best"], cnt = best_rows(fold)
    most = lambda c: np.argsort(-c, kind="stable")[:H]
    freq = most(cnt.sum(axis=0))        # in the order of how often: a block's rows are alike
    rest = np.setdiff1d(np.arange(V), freq)
    order = np.concatenate([freq, rest])
    P["place"] = np.empty(V, np.int64)
    P["place"][order] = np.arange(V)
    P["known"] = P["place"][P["best"]] < H
    seen = P["known"].copy()
    for f in range(FOLDS):
        P["known"][fold == f] &= np.isin(P["best"][fold == f], most(cnt.sum(axis=0) - cnt[f]))
    say("the best rows found; frequent, by all the inputs and by the other four fifths: " + ", ".join(
        f"{100 * seen[kind == use].mean():.2f} and {100 * P['known'][kind == use].mean():.2f} % of the {KINDS[use]}" for use in (0, 1) if (kind == use).any()))

    if a.codes:
        cent, codes = read_codes(a.codes, V, K)
    else:
        w = np.sqrt((X[kind == (1 if (kind == 1).any() else 0)].astype(np.float64) ** 2).mean(axis=0))
        pq.W, pq.WD = W, np.maximum(w, w.max() * 1e-6).astype(np.float32)
        cent, codes = np.empty((K // 4, 4, 16), np.float32), np.empty((K // 4, V), np.uint8)
        with fork.Pool(a.jobs) as pool:
            for s0, c, cd, _ in pool.imap_unordered(pq.kmeans, [(s, min(8, K // 4 - s), 20) for s in range(0, K // 4, 8)]):
                cent[s0:s0 + len(c)], codes[s0:s0 + len(c)] = c.transpose(0, 2, 1), cd.T
    off, m = np.zeros(V), W.mean(axis=0)
    for r in range(0, V, 16384):        # what a row's codes leave of it, along the row
        w = W[r:r + 16384]
        y = np.stack([cent[s].T[codes[s, r:r + 16384]] for s in range(K // 4)], axis=1).reshape(len(w), K)
        off[r:r + 16384] = ((w - m) * (w - y)).sum(axis=1)
    say("every row's codes" + (f" ({a.codes})" if a.codes else ""))

    rms = np.sqrt((X[kind == 0].astype(np.float64) ** 2).mean(axis=0)).astype(np.float32)
    mean = W[rest].mean(axis=0)
    var = W[rest].var(axis=0) * rms ** 2
    by = np.argsort(-var, kind="stable")
    seg = subspaces(var[by].astype(np.float64), NT)
    R, P["rest"] = (W[:, by[:8 * NT]] - mean[by[:8 * NT]]) * rms[by[:8 * NT]], rest
    dims0, cent0 = np.zeros((NT, 8), "<u2"), np.zeros((NT, 8, 16), "<f4")
    scodes = np.empty((NT, V), np.uint8)
    with fork.Pool(a.jobs) as pool:
        for s, c, cd in pool.imap_unordered(short, [(s, b, d) for s, (b, d) in enumerate(seg)]):
            b, d = seg[s]
            dims0[s, :d], scodes[s] = by[b:b + d], cd
            cent0[s, :d] = (c / rms[by[b:b + d]]).T
    R = None
    n = [d for _, d in seg]
    say(f"{NT} short codes over {seg[-1][0] + seg[-1][1]} dimensions ({'/'.join(str(n.count(d)) for d in LEFT)} of {'/'.join(map(str, LEFT))})")

    fpack, short_all, scodes = codes[:, freq], scodes, scodes[:, rest]
    P.update(H=H, na=NA, nt=NT, order=order, cent=cent, codes=codes, mean=mean, dims=dims0.astype(np.int64), cent0=cent0, short=short_all,
             off=off[order].astype("<f2").astype(np.float32), fcodes=fpack[0::2] | (fpack[1::2] << 4), spacked=scodes[0::2] | (scodes[1::2] << 4))
    st = np.empty((len(X), 8), np.float32)
    with fork.Pool(a.jobs) as pool:
        for b, o in pool.imap_unordered(score, [(b, min(b + 32, len(X))) for b in range(0, len(X), 32)]):
            st[b:b + len(o)] = o
    P["stats"] = st
    say(f"scored; the best row is among the {FIRST} tried first for {100 * st[:, 3].mean():.1f} %")

    fifth = fold == FOLDS - 1
    fac, skips = [], []
    for use, name in enumerate(KINDS):
        sel = kind == use
        if use and sel.sum() < 1000:    # too few: the trunk's
            fac.append(fac[0])
            skips.append((1e30, 0.0))
            print(f"{name}: too few inputs, the trunk's thresholds")
            continue
        f, sk = fit(st, sel & ~fifth, use, a.miss[use])
        print(f"{name}: fitted on four fifths: {missed(st, sel & ~fifth, use, f, sk)} of {(sel & ~fifth).sum()} missed there, "
              f"{missed(st, sel & fifth, use, f, sk)} of {(sel & fifth).sum()} on the last fifth")
        f, sk = fit(st, sel, use, a.miss[use])
        fac.append(f)
        skips.append(sk)
        print(f"{name}: fitted on all: {missed(st, sel, use, f, sk)} of {sel.sum()} missed; a, b " + ", ".join(f"{x:.2f} {y:.4f}" for x, y in f) +
              (f"; none of the others looked at from {sk[0]:.2f} + {sk[1]:g} s on, {100 * (st[sel, 0] >= sk[0] + sk[1] * st[sel, 1]).mean():.0f} % of them" if sk[0] < 1e29 else ""))
    rng = np.random.default_rng(3)
    task = [(int(i), int(kind[i]), fac[kind[i]], skips[kind[i]]) for i in rng.permutation(len(X))[:800]]
    with fork.Pool(a.jobs) as pool:
        c = np.array(pool.map(count, task))
    for use, name in enumerate(KINDS):
        if (c[:, 0] == use).any():
            print(f"{name}: of {len(rest)} other rows {c[c[:, 0] == use, 1].mean():.0f} pass the short scores, {c[c[:, 0] == use, 2].mean():.0f} the others (means of {(c[:, 0] == use).sum()})")

    head = struct.pack("<8I", MAGIC, V, K, H, NA, NT, 0, 0) + struct.pack("<16f", *[v for f in fac for t in f for v in t], *[v for s in skips for v in s])
    r = codes[:, rest]
    parts = [head.ljust(128, b"\0"), cent.astype("<f4").tobytes(), mean.astype("<f4").tobytes(), dims0.tobytes(), cent0.tobytes(),
             order.astype("<u4").tobytes(), off[order].astype("<f2").tobytes(), blocks(fpack), blocks(scodes[:NA]), blocks(scodes[NA:]),
             (r[0::2] | (r[1::2] << 4)).T.copy().tobytes()]
    if any(len(p) % 64 for p in parts):
        raise SystemExit("a part is not whole lines")
    with open(a.out, "wb") as f:
        for p in parts:
            f.write(p)
    say(f"{a.out}: {os.path.getsize(a.out)} bytes ({os.path.getsize(a.out) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
