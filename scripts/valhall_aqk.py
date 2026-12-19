#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
The attention-scores kernel of aarch64/shaders/KERNELS.md section 16 (aarch64/shaders/aqk.vasm),
checked offline:

  - scores, the reference: the CPU's ap_scores / ap_scores4 (aarch64/transformer.s; dot_f32's
    order) step by step: per score 16 FMA chains from +0 (chain c = 4 a + l takes d = 16 i + c,
    i in increasing order; fmla rounds once), then DOT4SUM: per lane l (chain l + chain 4 + l) +
    (chain 8 + l + chain 12 + l), then faddp, faddp: (s0 + s1) + (s2 + s3); then fmul by the
    scale (tp_scale); the FMA is the emulator's exactly rounded fma32;
  - qmix / kprime: the copies of q and K in the lanes' order that the kernel reads (and
    qmix_rows / kprime_rows read them back);
  - work lists of a pass of the prompt: per token, head group of 4 heads and block of 8
    positions up to the token's own (the causal rows), in several orders;
  - cases: typical values, and edge values (make_edge: subnormal q and K, zeros of both signs and
    scores of -0, cancellations, large and small exponents, rounding ties, a scale that rounds);
  - the kernel run in the emulator on a work list, compared with the reference bit for bit, and
    every output word that no entry owns left untouched;
  - with --write, the files of a case for gputest's kq mode on the board (KERNELS.md section 11)
    and the expected time of its dispatch;
  - with --cpu-check, the reference against the real ap_scores and ap_scores4 (and their _256
    forms): their text is taken from aarch64/transformer.s into a small static harness, assembled
    with AS, linked with LD and run (under QEMU with --run, or natively on an AArch64 machine).

  python3 -I scripts/valhall_aqk.py [--D 256] [--tokens 5] [--pos0 3] [--heads 8] [--kv 2]
      [--seed 1] [--edge] [--order tok|band8|rand] [--write PREFIX [--orders band4,tok] [--emulate]]
  python3 -I scripts/valhall_aqk.py --cpu-check --as AS --ld LD [--run QEMU]
"""

import argparse
import math
import os
import subprocess
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import valhall_asm as va  # noqa: E402
import valhall_emu as ve  # noqa: E402

ROOT = os.path.dirname(HERE)
KERNEL = os.path.join(ROOT, 'aarch64', 'shaders', 'aqk.vasm')
TRANSFORMER_S = os.path.join(ROOT, 'aarch64', 'transformer.s')
f32 = np.float32
POISON = 0xDEADBEEF
JP = 8          # positions of an entry
HG = 4          # heads of an entry (a head group)


def tp_scale(D):
    """The CPU's scale: fdiv(1, fsqrt(f32(D))) in f32 (q35_prefill, transformer_forward)."""
    return f32(f32(1) / f32(math.sqrt(D)))


# ---- the CPU's steps ---------------------------------------------------------------

def scores(qv, kv, scale):
    """fmul(dot(q, k), scale) of each row pair, as ap_scores and ap_scores4 compute it: qv, kv
    f32 [N][D] -> f32 [N]."""
    N, D = qv.shape
    assert D % 16 == 0 and kv.shape == (N, D)
    acc = np.zeros((N, 16), dtype=f32)                          # chain c = 4 a + l
    for i in range(D // 16):
        acc = ve.fma32(qv[:, 16 * i:16 * i + 16], kv[:, 16 * i:16 * i + 16], acc)
    with np.errstate(all='ignore'):
        s = (acc[:, 0:4] + acc[:, 4:8]) + (acc[:, 8:12] + acc[:, 12:16])      # fadd x 3
        d = (s[:, 0] + s[:, 1]) + (s[:, 2] + s[:, 3])                         # faddp x 2
        return (d * f32(scale)).astype(f32)                                   # fmul


def entry_scores(q, K, work_info, scale, chunk=4096):
    """The 32 scores of every entry: q f32 [rows][D] (row of head h of token t: t * H + h), K f32
    [rows][D] (row of position p of kv head v: v * PK + p), work_info int [E][3]: the first q row
    (head 4 g of the token), the first K row (p0), and the output index. -> f32 [E][4][8]: head k,
    position j."""
    E = len(work_info)
    out = np.empty((E, HG, JP), dtype=f32)
    kk = np.arange(HG).reshape(1, HG, 1)
    jj = np.arange(JP).reshape(1, 1, JP)
    for e0 in range(0, E, chunk):
        w = work_info[e0:e0 + chunk]
        qi = (w[:, 0].reshape(-1, 1, 1) + kk + 0 * jj).reshape(-1)
        ki = (w[:, 1].reshape(-1, 1, 1) + 0 * kk + jj).reshape(-1)
        out[e0:e0 + len(w)] = _scores_idx(q, K, qi, ki, scale).reshape(-1, HG, JP)
    return out


def _scores_idx(q, K, qi, ki, scale):
    """scores() of the pairs (q[qi], K[ki]), gathering 16 columns at a time."""
    N = len(qi)
    D = q.shape[1]
    acc = np.zeros((N, 16), dtype=f32)
    for i in range(D // 16):
        acc = ve.fma32(q[qi, 16 * i:16 * i + 16], K[ki, 16 * i:16 * i + 16], acc)
    with np.errstate(all='ignore'):
        s = (acc[:, 0:4] + acc[:, 4:8]) + (acc[:, 8:12] + acc[:, 12:16])
        d = (s[:, 0] + s[:, 1]) + (s[:, 2] + s[:, 3])
        return (d * f32(scale)).astype(f32)


# ---- the copies in the lanes' order -------------------------------------------------------

def kprime(K):
    """K f32 [P][D] -> K' f32 [P][D]: per block m of 64 values, lane L's 4 words w = 0..3 hold
    K[p][64 m + 16 w + L] (chain L's steps 4 m .. 4 m + 3)."""
    P, D = K.shape
    return np.ascontiguousarray(K.reshape(P, D // 64, 4, 16).transpose(0, 1, 3, 2)).reshape(P, D)


def kprime_rows(Kp):
    P, D = Kp.shape
    return np.ascontiguousarray(Kp.reshape(P, D // 64, 16, 4).transpose(0, 1, 3, 2)).reshape(P, D)


def qmix(q):
    """q f32 [T][H][D] (H a multiple of 4) -> Qmix f32 [T][H/4][4][D]: per token and head group g,
    4 mixes s; in mix s, block m, lane L's 4 words w hold q[4 g + ((L >> 2) ^ s)][64 m + 16 w + L]."""
    T, H, D = q.shape
    G = H // HG
    qg = q.reshape(T, G, HG, D // 64, 4, 16)                     # [t][g][k][m][w][L]
    out = np.empty((T, G, HG, D // 64, 16, 4), dtype=f32)        # [t][g][s][m][L][w]
    for s in range(HG):
        for L in range(16):
            out[:, :, s, :, L, :] = qg[:, :, (L >> 2) ^ s, :, :, L]
    return out.reshape(T, G, HG, D)


def qmix_rows(qm):
    """The q [T][H][D] that a Qmix holds. Each (head, lane) is in exactly one mix (s = k ^ (L >> 2)):
    the mixes are a permutation of the group's 4 D values, with nothing twice."""
    T, G, _, D = qm.shape
    m = qm.reshape(T, G, HG, D // 64, 16, 4)
    q = np.empty((T, G, HG, D // 64, 4, 16), dtype=f32)          # [t][g][k][m][w][L]
    for s in range(HG):
        for L in range(16):
            q[:, :, (L >> 2) ^ s, :, :, L] = m[:, :, s, :, L, :]
    return q.reshape(T, G * HG, D)


# ---- work lists ------------------------------------------------------------------------

def entries(T, pos0, H, KV, D, PK, S, order='tok', seed=0, tokens=None):
    """The work list of a pass of T tokens at positions pos0 .. pos0 + T - 1, H query heads over
    KV kv heads (H / KV a multiple of 4), head size D; K' rows PK per kv head, the output rows S
    floats per head ([T][H][S]). Per token t (pass index), head group g and block of 8 positions
    p0 <= pos0 + t. -> (work uint32 [E][4]: Qmix byte offset, K' byte offset, output index, 0;
    info int64 [E][3]: q row, K row, output index). Orders:
      tok    token by token, each token's head groups, each group's blocks in turn;
      bandN  per kv head, per band of N tokens, block by block, the band's tokens and that kv
             head's groups in each block (a band's q stays in L2 while the K rows stream);
      rand   a random permutation (the outputs do not depend on the order).
    tokens: a subset of the pass's tokens (default all)."""
    G = H // HG
    gpk = G // KV                                               # head groups per kv head
    toks = range(T) if tokens is None else tokens
    rows = []
    for t in toks:
        nb = (pos0 + t) // JP + 1
        for g in range(G):
            v = g // gpk
            for b in range(nb):
                rows.append((t, g, v, JP * b))
    rows = np.array(rows, dtype=np.int64).reshape(-1, 4)
    if order == 'tok':
        idx = np.arange(len(rows))
    elif order.startswith('band'):
        n = int(order[4:])
        key = rows[:, 2] * (1 << 40) + (rows[:, 0] // n) * (1 << 28) + rows[:, 3] * (1 << 12) + \
            (rows[:, 0] % n) * 16 + rows[:, 1]
        idx = np.argsort(key, kind='stable')
    elif order == 'rand':
        idx = np.random.default_rng(seed).permutation(len(rows))
    else:
        raise ValueError(order)
    rows = rows[idx]
    t, g, v, p0 = rows.T
    qoff = (t * G + g) * (16 * D)
    koff = (v * PK + p0) * (4 * D)
    ooff = (t * H + HG * g) * S + p0
    work = np.stack([qoff, koff, ooff, np.zeros_like(t)], axis=1)
    if work.max(initial=0) >= 1 << 32:
        raise ValueError('a work-list field does not fit 32 bits')
    info = np.stack([t * H + HG * g, v * PK + p0, ooff], axis=1)
    return work.astype(np.uint32), info


def fau(out, qm, kp, work, S, n, scale):
    """The kernel's uniforms u0-u5 (KERNELS.md section 16)."""
    return [out, qm, kp, work, S | (n << 32), int(np.asarray(scale, dtype=f32).view(np.uint32))]


# ---- running the kernel in the emulator -------------------------------------------------

def assemble(D):
    prog = va.assemble_file(KERNEL, {'D': D}, f'aqk_d{D}')
    return prog.code(), {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'}


def run_kernel(q, K, work, T, H, S, scale, code=None, wgs=None):
    """The kernel in the emulator: Qmix of q [T][H][D], K' of K [KV * PK][D], the work list ->
    (the output [T][H][S] as uint32, 0xDEADBEEF where nothing wrote; the 64 guard words after it).
    wgs: the workgroups to run (default all), so a sample of a large case can run."""
    D = q.shape[2]
    code, meta = code or assemble(D)
    mem = ve.Memory()
    bufs = []
    for b in (qmix(q).reshape(-1).view(np.uint8), kprime(K).reshape(-1).view(np.uint8),
              np.ascontiguousarray(work).reshape(-1).view(np.uint8)):
        a = mem.alloc(len(b))
        mem.write(a, b)
        bufs.append(a)
    words = T * H * S
    out = mem.alloc(4 * words + 256)
    mem.fill_u32(out, np.full(words + 64, POISON, dtype=np.uint32))
    n = len(work)
    emu = ve.emulator_for(code, meta)
    u = fau(out, bufs[0], bufs[1], bufs[2], S, n, scale)
    if wgs is None:
        emu.run((-(-n // 4), 1, 1), u, mem)
    else:
        emu.mem, emu.fau = mem, [x & 0xFFFFFFFFFFFFFFFF for x in u]
        for g in wgs:                   # one workgroup at a time: its id is the grid's x
            emu._run_workgroup((int(g), 0, 0), int(g), 64, 10_000_000)
    got = mem.u32(out, words + 64)
    return got[:words].reshape(T, H, S), got[words:]


# ---- cases -------------------------------------------------------------------------------

def make_typical(T, pos0, H, KV, D, rng, PK):
    """q and K as after QK-norm and RoPE: about N(0, 1) per value with a scale per head and row,
    a few channels larger (as RMSNorm weights make them). K rows PK per kv head: the positions up
    to the pass's last token and the rows a block may read past it (other values)."""
    q = rng.standard_normal((T, H, D)) * rng.uniform(0.5, 2.0, (T, H, 1))
    q[:, :, rng.integers(0, D, 6)] *= 6
    K = rng.standard_normal((KV * PK, D)) * rng.uniform(0.5, 2.0, (KV * PK, 1))
    K[:, rng.integers(0, D, 6)] *= 6
    return q.astype(f32), K.astype(f32)


def subn(rng, shape):
    """Subnormal f32 of both signs."""
    bits = rng.integers(1, 0x800000, shape).astype(np.uint32) | (rng.integers(0, 2, shape).astype(np.uint32) << 31)
    return bits.view(f32)


def make_edge(T, pos0, H, KV, D, rng, PK):
    """Edge values, a pattern per q row (token, head) and per K row (position):
    q: subnormal, mixed with subnormals, zeros of both signs, huge (to 2^60), tiny (2^-120 ..
    2^-100), a second half that negates the first (with K's repeating rows: catastrophic
    cancellation), small integers (exact products: ties in the chains' sums), magnitudes 2^-40 ..
    2^40, all positive (with K's tiny negative rows: scores of -0), mostly zero, all +0 (with K's
    negative rows every product is -0: the score is +0 only from chains that start at +0);
    K: typical, subnormal, tiny negative (2^-140 .. 2^-120), huge (to 2^40), zeros of both signs,
    a second half equal to the first, integers, magnitudes 2^-60 .. 2^40.
    Rows whose products could overflow are scaled down; the reference is finite."""
    q = (rng.standard_normal((T, H, D)) * 0.5).astype(f32)
    for t in range(T):
        for h in range(H):
            kind = (t * H + h) % 11
            r = q[t, h]
            if kind == 0:
                r[:] = subn(rng, D)
            elif kind == 1:
                r[:] = np.where(rng.random(D) < 0.5, subn(rng, D), r)
            elif kind == 2:
                m = rng.random(D) < 0.6
                r[:] = np.where(m, np.where(rng.random(D) < 0.5, f32(0), f32(-0.0)), r)
            elif kind == 3:
                r[:] = (rng.standard_normal(D) * 2.0 ** rng.uniform(30, 60, D)).astype(f32)
            elif kind == 4:
                r[:] = (rng.standard_normal(D) * 2.0 ** rng.uniform(-120, -100, D)).astype(f32)
            elif kind == 5:
                r[D // 2:] = -r[:D // 2]
            elif kind == 6:
                r[:] = rng.integers(-255, 256, D).astype(f32)
            elif kind == 7:
                r[:] = (rng.standard_normal(D) * 2.0 ** rng.integers(-40, 40, D)).astype(f32)
            elif kind == 8:
                r[:] = np.abs(subn(rng, D))                        # with K kind 2: products of -0
            elif kind == 9:
                r[:] = 0
                r[rng.integers(0, D, 6)] = (rng.standard_normal(6) * 1e6).astype(f32)
            elif kind == 10:                                    # +0 (with K kind 2 every product
                r[:] = 0                                        # is -0: chains from +0 give +0)
    K = (rng.standard_normal((KV * PK, D)) * rng.uniform(0.5, 2, (KV * PK, 1))).astype(f32)
    for p in range(KV * PK):
        kind = p % 8
        r = K[p]
        if kind == 1:
            r[:] = subn(rng, D)
        elif kind == 2:
            r[:] = -(2.0 ** rng.uniform(-140, -120, D)).astype(f32)
        elif kind == 3:
            r[:] = (rng.standard_normal(D) * 2.0 ** rng.uniform(10, 40, D)).astype(f32)
        elif kind == 4:
            m = rng.random(D) < 0.5
            r[:] = np.where(m, np.where(rng.random(D) < 0.5, f32(0), f32(-0.0)), r)
        elif kind == 5:
            r[D // 2:] = r[:D // 2]
        elif kind == 6:
            r[:] = rng.integers(-4096, 4097, D).astype(f32)
        elif kind == 7:
            r[:] = (rng.standard_normal(D) * 2.0 ** rng.integers(-60, 40, D)).astype(f32)
    # keep every product below 2^110 in magnitude (no partial sum can overflow)
    ka = np.abs(K.astype(np.float64)).max()
    qa = np.abs(q.astype(np.float64)).max(axis=2)
    lim = 2.0 ** 110 / max(ka, 1e-300)
    big = qa > lim
    if big.any():
        q[big] = (q[big].astype(np.float64) * (lim / qa[big].reshape(-1, 1)) * 0.5).astype(f32)
    return q, K


def subnormals(a):
    return int(np.count_nonzero((a != 0) & (np.abs(a) < np.finfo(f32).tiny)))


def out_stats(out):
    """Subnormal, +0, -0 scores and the largest magnitude."""
    return (f'scores subnormal {subnormals(out)}, +0 {int(np.count_nonzero((out == 0) & ~np.signbit(out)))}, '
            f'-0 {int(np.count_nonzero((out == 0) & np.signbit(out)))}, max |score| {float(np.abs(out).max()):.3g}')


def make_job(T, pos0, H, KV, D, seed, edge=False, order='tok', spad=0, scale=None, tokens=None):
    """A case and its dispatch: q, K, the work list, the reference and the expected output.
    spad: floats past the rows the blocks reach in each output row (S); scale: default tp_scale."""
    rng = np.random.default_rng(seed)
    last = pos0 + T - 1
    PK = JP * (last // JP + 1)                                  # K' rows a kv head: all blocks
    S = PK + spad
    q, K = (make_edge if edge else make_typical)(T, pos0, H, KV, D, rng, PK)
    scale = tp_scale(D) if scale is None else f32(scale)
    work, info = entries(T, pos0, H, KV, D, PK, S, order, seed, tokens)
    ref = entry_scores(q.reshape(T * H, D), K, info, scale)
    want = np.full(T * H * S, POISON, dtype=np.uint32)
    kk = np.arange(HG).reshape(1, HG, 1)
    jj = np.arange(JP).reshape(1, 1, JP)
    want[(info[:, 2].reshape(-1, 1, 1) + kk * S + jj).reshape(-1)] = ref.reshape(-1).view(np.uint32)
    return dict(q=q, K=K, PK=PK, S=S, scale=scale, work=work, info=info, ref=ref,
                want=want.reshape(T, H, S))


def check(T, pos0, H, KV, D, seed, edge=False, order='tok', spad=0, scale=None, code=None, verbose=True):
    """A case through the reference and the kernel -> failures. The copies must read back to q
    and K, the reference must be finite, every owned word the reference's bits, every other word
    untouched."""
    job = make_job(T, pos0, H, KV, D, seed, edge, order, spad, scale)
    q, K, ref, work, want = job['q'], job['K'], job['ref'], job['work'], job['want']
    fails = 0
    if not (qmix_rows(qmix(q)).view(np.uint32) == q.view(np.uint32)).all() or \
            not (kprime_rows(kprime(K)).view(np.uint32) == K.view(np.uint32)).all():
        fails += 1
        print('aqk: the copies do not read back to q and K')
    if not np.isfinite(ref).all():
        fails += 1
        print('aqk: the reference has infinities or NaNs')
    got, guard = run_kernel(q, K, work, T, H, job['S'], job['scale'], code)
    same = got == want
    if not same.all() or not (guard == POISON).all():
        fails += 1
        bad = np.argwhere(~same)[:4]
        print(f'aqk: {int((~same).sum())} of {same.size} words differ, e.g. at {bad.tolist()}: '
              f'{[hex(got[tuple(b)]) for b in bad]} vs {[hex(want[tuple(b)]) for b in bad]}'
              f'{"; guard words written" if not (guard == POISON).all() else ""}')
    if verbose:
        what = (f'D {D}, {T} tokens at {pos0}, {H} heads over {KV} kv heads, {len(work)} entries ({order}'
                f'{f", rows padded by {spad}" if spad else ""}), scale 0x{int(job["scale"].view(np.uint32)):08x}')
        print(f'aqk{" edge" if edge else ""}: {what}: kernel vs the CPU steps '
              f'{"bit-identical" if not fails else f"{fails} FAILURES"} ({out_stats(ref)}'
              + (f', subnormal q {subnormals(q)}, K {subnormals(K)}' if edge else '') + ')')
    return fails


# cases of scripts/valhall_test.py: (T, pos0, H, KV, D, seed, edge, order, spad, scale). D = 256
# runs the built variant aqk_d256 (about 0.2 s per entry in the emulator), the others aqk.vasm
# assembled for their D. Every q and K pattern of make_edge appears; the last workgroups have idle
# warps; one case has a scale that rounds (1 / sqrt(128) for D = 128, as Qwen3 runs it).
TEST_CASES = [(2, 5, 4, 1, 256, 1, False, 'tok', 0, None),
              (3, 9, 8, 2, 256, 2, True, 'rand', 8, None),
              (1, 22, 8, 2, 256, 6, True, 'tok', 0, None),
              (5, 13, 8, 2, 64, 3, True, 'band2', 0, None),
              (3, 6, 8, 1, 128, 4, True, 'tok', 16, None),
              (4, 17, 16, 2, 128, 5, False, 'band4', 0, 0.3)]


# ---- gputest kq --------------------------------------------------------------------------

# cycles of a core per entry: the LS bound of the listing (49 loads and 2 stores of 4 cycles; the
# issue needs 165) over the 75-87 % that mm_qk and mvb reached (KERNELS.md sections 8, 15)
LS_CYCLES = 51 * 4


def expected(n, mhz=1000, cores=4):
    """(seconds at 87 %, at 75 % of the LS bound, FMA lanes) of a dispatch of n entries."""
    bound = n * LS_CYCLES / cores / (mhz * 1e6)
    return bound / 0.87, bound / 0.75


def write_case(prefix, T, pos0, H, KV, D, seed, edge=False, order='tok', spad=0, scale=None, emulate=False,
               binfile=None, orders=(), sample=0):
    """Files for gputest's kq mode (KERNELS.md section 11): PREFIX.qmix (in0), PREFIX.krows (in1),
    PREFIX.work (in2: an entry per warp), PREFIX.expect (the output [T][H][S]: the CPU's bits where
    an entry writes, 0xDEADBEEF elsewhere) and PREFIX.txt (the parameters with the FAU list).
    orders: other work-list orders, written as PREFIX.work_ORDER (the same outputs). sample: with
    emulate, run every sample-th workgroup only. -> a dict of the parameters."""
    t0 = time.time()
    job = make_job(T, pos0, H, KV, D, seed, edge, order, spad, scale)
    t_ref = time.time() - t0
    q, K, ref, work, want, S = job['q'], job['K'], job['ref'], job['work'], job['want'], job['S']
    if not np.isfinite(ref).all():
        sys.exit(f'{prefix}: the reference has infinities or NaNs')
    qmix(q).tofile(f'{prefix}.qmix')
    kprime(K).tofile(f'{prefix}.krows')
    work.tofile(f'{prefix}.work')
    for o in orders:
        w2, _ = entries(T, pos0, H, KV, D, job['PK'], S, o, seed)
        w2.tofile(f'{prefix}.work_{o}')
    want.tofile(f'{prefix}.expect')
    n = len(work)
    u4 = f'0x{(n << 32) | S:016x}'
    u5 = f'0x{int(job["scale"].view(np.uint32)):08x}'
    t87, t75 = expected(n)
    fma = n * HG * JP * D
    info = dict(D=D, tokens=T, pos0=pos0, heads=H, kv=KV, seed=seed, order=order, PK=job['PK'], S=S,
                wgs=-(-n // 4), entries=n, out_bytes=want.nbytes,
                in_bytes=q.nbytes + K.nbytes + work.nbytes, u4=u4, u5=u5, fma=fma,
                t_bound=round(t87 * 0.87 * 1e3, 3), t_87=round(t87 * 1e3, 3), t_75=round(t75 * 1e3, 3),
                fau=f'out,in0,in1,in2,{u4},{u5}')
    info['scores'] = out_stats(ref)
    if edge:
        info['edge'] = f'subnormal q {subnormals(q)}, subnormal K {subnormals(K)}'
    with open(f'{prefix}.txt', 'w') as f:
        for k, v in info.items():
            f.write(f'{k} {v}\n')
    info['reference_s'] = round(t_ref, 1)
    if emulate:
        code = None
        if binfile:
            meta = ve.read_meta(os.path.splitext(binfile)[0] + '.meta')
            code = (open(binfile, 'rb').read(), meta)
        wgs = None if not sample else range(0, -(-n // 4), sample)
        t0 = time.time()
        got, guard = run_kernel(q, K, work, T, H, S, job['scale'], code, wgs)
        if wgs is None:
            ok = (got == want).all() and (guard == POISON).all()
        else:                           # the sampled workgroups' words, and nothing else written
            own = np.zeros(want.size, dtype=bool)
            kk = np.arange(HG).reshape(1, HG, 1)
            jj = np.arange(JP).reshape(1, 1, JP)
            es = np.concatenate([np.arange(4 * g, min(4 * g + 4, n)) for g in wgs])
            own[(job['info'][es, 2].reshape(-1, 1, 1) + kk * S + jj).reshape(-1)] = True
            g, w = got.reshape(-1), want.reshape(-1)
            ok = bool((g[own] == w[own]).all() and (g[~own] == POISON).all() and (guard == POISON).all())
        info['emulated'] = bool(ok)
        info['emulated_s'] = round(time.time() - t0, 1)
    return info


# ---- the real CPU functions ----------------------------------------------------------------

HARNESS = r"""
// aqk's CPU check: ap_scores, ap_scores4 (head 128) and ap_scores_256, ap_scores4_256 as
// aarch64/transformer.s has them, on inputs from stdin: u64 D, u64 n (positions), u64 groups,
// u64 the scale's f32 bits, then per group 4 q rows (token A heads h, h + 1, token B heads h,
// h + 1; D floats each) and n K rows; writes per group 8 score rows of n floats: the 4 rows by
// ap_scores alone, then the 4 rows by ap_scores4 (tiles of 4 positions while 4 fit) and
// ap_scores for the rest, as attn_pair_item calls them.
        .include "constants.s"
        .text
        .global _start
_start:
        adrp    x19, buf
        add     x19, x19, :lo12:buf
        mov     x20, #0
1:      mov     x0, #0
        add     x1, x19, x20
        ldr     x2, =BUFSZ
        sub     x2, x2, x20
        mov     x8, #63                         // read
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x20, x20, x0
        b       1b
2:      ldp     x21, x22, [x19]                 // D, n
        ldp     x16, x17, [x19, #16]            // groups, scale
        ADR_L   x9, tp_scale
        str     w17, [x9]
        add     x18, x19, #32                   // the group's inputs
        adrp    x27, outb
        add     x27, x27, :lo12:outb           // the next output row
        ADR_L   x9, ap_scores
        ADR_L   x10, ap_scores_256
        cmp     x21, #256
        csel    x19, x10, x9, eq                // the kernels of the head size
        ADR_L   x9, ap_scores4
        ADR_L   x10, ap_scores4_256
        csel    x28, x10, x9, eq
        lsl     x21, x21, #2                    // bytes of a row
        lsl     x22, x22, #2                    // bytes of a score row
3:      cbz     x16, 6f
        add     x26, x18, x21, lsl #2           // K rows after the 4 q rows
        // ap_scores: token A, then token B
        mov     x0, #0
        lsr     x1, x22, #2
        mov     x23, x18
        mov     x24, x27
        add     x25, x27, x22
        blr     x19
        mov     x0, #0
        lsr     x1, x22, #2
        add     x23, x18, x21, lsl #1
        add     x24, x27, x22, lsl #1
        add     x25, x24, x22
        blr     x19
        // ap_scores4 for both tokens, then ap_scores for the positions left
        add     x27, x27, x22, lsl #2
        mov     x0, #0
        lsr     x1, x22, #2
        mov     x23, x18
        lsl     x3, x21, #1                     // token B's q
        mov     x24, x27
        add     x25, x27, x22
        lsl     x4, x22, #1                     // token B's rows
        blr     x28
        mov     x17, x0
        lsr     x1, x22, #2
        cmp     x0, x1
        b.hs    4f
        mov     x23, x18
        mov     x24, x27
        add     x25, x27, x22
        blr     x19
        mov     x0, x17
        lsr     x1, x22, #2
        add     x23, x18, x21, lsl #1
        add     x24, x27, x22, lsl #1
        add     x25, x24, x22
        blr     x19
4:      add     x27, x27, x22, lsl #2
        lsr     x9, x22, #2                     // n K rows
        mul     x9, x9, x21
        add     x18, x26, x9
        sub     x16, x16, #1
        b       3b
6:      mov     x0, #1
        adrp    x1, outb
        add     x1, x1, :lo12:outb
        sub     x2, x27, x1
        mov     x8, #64                         // write
        svc     #0
        mov     x0, #0
        mov     x8, #93                         // exit
        svc     #0
        .ltorg
        .equ    BUFSZ, 64 << 20
"""


def score_functions():
    """The text of ap_scores .. ap_scores4_256 with their macros, from transformer.s."""
    s = open(TRANSFORMER_S).read()
    a = s.index('// ap_scores: scores of positions x0 .. x1 - 1')
    b = s.index('// ap_values: outputs of heads h / h + 1')
    text = s[a:b]
    for name in ('ap_scores:', 'ap_scores_256:', 'ap_scores4:', 'ap_scores4_256:', '.macro  AP_SCORES pf',
                 '.macro  AP_SCORES4 hd', '.macro  SC4_STEP'):
        if name not in text:
            sys.exit(f'{TRANSFORMER_S}: {name} not found between ap_scores and ap_values')
    return text


def cpu_check(as_, ld, run, seed, groups, npos, workdir):
    """The reference against ap_scores, ap_scores4, ap_scores_256 and ap_scores4_256 themselves
    (typical and edge values) -> failures."""
    os.makedirs(workdir, exist_ok=True)
    src = os.path.join(workdir, 'aqk_cpu.s')
    with open(src, 'w') as f:
        f.write(HARNESS + '\n' + score_functions() +
                '\n        .data\n        .p2align 4\ntp_scale: .skip 16\n'
                '        .bss\n        .p2align 4\nbuf:    .skip   BUFSZ\noutb:   .skip   32 << 20\n')
    obj, exe = os.path.join(workdir, 'aqk_cpu.o'), os.path.join(workdir, 'aqk_cpu')
    subprocess.run([as_, '-I', os.path.join(ROOT, 'aarch64'), '-o', obj, src], check=True)
    subprocess.run([ld, '-static', '-o', exe, obj], check=True)
    fails = 0
    for D in (256, 128):
        for edge in (False, True):
            for scale in ((tp_scale(D), f32(0.3)) if edge else (tp_scale(D),)):
                rng = np.random.default_rng(seed + D + 7 * edge)
                maker = make_edge if edge else make_typical
                q, K = maker(2 * groups, 0, 2, 1, D, rng, npos * groups)
                q = q.reshape(groups, 4, D)                     # A h, A h + 1, B h, B h + 1
                K = K.reshape(groups, npos, D)
                body = b''.join(q[g].astype('<f4').tobytes() + K[g].astype('<f4').tobytes() for g in range(groups))
                data = np.array([D, npos, groups, int(np.asarray(scale, f32).view(np.uint32))],
                                dtype='<u8').tobytes() + body
                p = subprocess.run(([run] if run else []) + [exe], input=data, capture_output=True, check=True)
                got = np.frombuffer(p.stdout, dtype='<u4').reshape(groups, 2, 4, npos)
                qi = np.repeat(np.arange(groups * 4), npos)
                ki = (np.arange(groups).reshape(-1, 1, 1) * npos + np.zeros((1, 4, 1), np.int64)
                      + np.arange(npos).reshape(1, 1, -1)).reshape(-1)
                want = _scores_idx(q.reshape(-1, D), K.reshape(-1, D), qi, ki, scale).reshape(groups, 4, npos)
                for path, name in ((0, 'ap_scores'), (1, 'ap_scores4 + ap_scores')):
                    same = got[:, path] == want.view(np.uint32)
                    what = f'{name}{"_256" if D == 256 else ""} (D {D}{", edge" if edge else ""}, scale ' \
                           f'0x{int(np.asarray(scale, f32).view(np.uint32)):08x})'
                    if not same.all():
                        fails += 1
                        bad = np.argwhere(~same)[:4]
                        print(f'{what}: {int((~same).sum())} of {same.size} scores differ from the model, e.g. '
                              f'{[(hex(got[g, path, r, c]), hex(want.view(np.uint32)[g, r, c])) for g, r, c in bad]}')
                    else:
                        print(f'{what}: {want.size} scores ({groups} groups of 2 tokens x 2 heads x {npos} '
                              f'positions): the model bit-identical to the CPU code ({out_stats(want)})')
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--D', type=int, default=256)
    ap.add_argument('--tokens', type=int, default=5)
    ap.add_argument('--pos0', type=int, default=3)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--kv', type=int, default=2)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--edge', action='store_true', help='edge values instead of typical ones')
    ap.add_argument('--order', default='tok', help='tok, bandN or rand')
    ap.add_argument('--spad', type=int, default=0, help='floats past the blocks in each output row')
    ap.add_argument('--scale', type=float, default=None, help='the scale (default 1 / sqrt(D) as the CPU)')
    ap.add_argument('--write', metavar='PREFIX', help='write the files of a gputest kq case instead')
    ap.add_argument('--orders', default='', help='with --write: other work-list orders, also written')
    ap.add_argument('--emulate', action='store_true', help='with --write: run the kernel in the emulator too')
    ap.add_argument('--sample', type=int, default=0, help='with --emulate: every N-th workgroup only')
    ap.add_argument('--bin', help='with --emulate: a built binary (its .meta next to it) instead of aqk.vasm')
    ap.add_argument('--cpu-check', action='store_true', help='the model against transformer.s, natively or under QEMU')
    ap.add_argument('--as', dest='as_', default='as')
    ap.add_argument('--ld', default='ld')
    ap.add_argument('--run', default='', help='with --cpu-check: e.g. qemu-aarch64-static')
    ap.add_argument('--groups', type=int, default=64, help='with --cpu-check: groups of 2 tokens x 2 heads')
    ap.add_argument('--npos', type=int, default=37, help='with --cpu-check: positions of each group')
    ap.add_argument('--workdir', default=os.path.join(ROOT, 'build', 'valhall-aqk'))
    args = ap.parse_args()
    if args.cpu_check:
        sys.exit(1 if cpu_check(args.as_, args.ld, args.run, args.seed, args.groups, args.npos, args.workdir) else 0)
    if args.write:
        info = write_case(args.write, args.tokens, args.pos0, args.heads, args.kv, args.D, args.seed, args.edge,
                          args.order, args.spad, args.scale, args.emulate, args.bin,
                          [o for o in args.orders.split(',') if o], args.sample)
        print(' '.join(f'{k}={v}' for k, v in info.items()))
        return
    sys.exit(1 if check(args.tokens, args.pos0, args.heads, args.kv, args.D, args.seed, args.edge, args.order,
                        args.spad, args.scale) else 0)


if __name__ == '__main__':
    main()
