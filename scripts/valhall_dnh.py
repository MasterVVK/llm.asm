#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Gated DeltaNet's heads of the prompt on the GPU (aarch64/shaders/dnh.vasm, KERNELS.md
section 16), checked offline:

  - the CPU's steps (aarch64/q35.s dn_head_core, run per value head over a pass's tokens in
    turn by dnb_head_item), step by step with the emulator's exactly rounded fma32:
      kq   = k . q: 8 chains from +0 (chain l takes i = 8 m + l, m = 0..15), then
             (c0 + c4) + (c1 + c5) and (c2 + c6) + (c3 + c7), added (fadd, faddp, faddp);
      stk  = S^T k and stq = S^T q: per column c one chain from +0 over i = 0..127 in order,
             fma(S[i][c], k[i], .) (fmla, one rounding);
      delta = fmul(fma(-stk, decay, v), beta)                   (fmls, fmul)
      o     = fma(delta, kq, fmul(stq, decay))                  (fmul, fmla)
      S'    = fma(delta[c], k[i], fmul(S[i][c], decay))         (fmul, fmla)
    then the gated RMSNorm (gated_norm): the sum of o^2 in kq's order, times 1/128, plus
    eps, fsqrt, 1 / it (fdiv), the gate silu(z) (v6) or sigmoid(z) (v7, Q4F_SIG) by EXP1 and
    an IEEE division, and ((o r) w) g;
  - --cpu-check: those steps against dn_head_core itself (and its text cut before the norm,
    for o before the norm and kq): the text is taken from aarch64/q35.s into a small static
    harness, assembled with AS, linked with LD and run (natively, or under QEMU with --run);
  - the kernel (dnh.vasm) in the emulator on a layer's pass: the state before it (the CPU's
    layout), the rows of buf_dnb (q, k, v), the gates with kq; the state after the pass and
    o before the norm compared with the model bit for bit, every other word untouched;
  - with --write, the files of a case for gputest's kq mode on the board (KERNELS.md
    section 11) and the expected time of its dispatch.

  python3 -I scripts/valhall_dnh.py [--tokens 13] [--heads 2] [--j0 0] [--seed 1] [--edge]
      [--variant csel|reload] [--wgs 0,5,...]      (the emulator runs ~4,000 warp instructions a
                                                   second: a head of 13 tokens takes about a minute)
  python3 -I scripts/valhall_dnh.py --cpu-check --as AS --ld LD [--run QEMU] [--tokens 24] [--seed 1]
  python3 -I scripts/valhall_dnh.py --write PREFIX --tokens 256 --heads 32 [--j0 0] [--seed 1] [--edge]
"""

import argparse
import os
import re
import subprocess
import sys
import time

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import valhall_asm as va  # noqa: E402
import valhall_emu as ve  # noqa: E402
import valhall_swq8 as vs  # noqa: E402

ROOT = os.path.dirname(HERE)
KERNEL = os.path.join(ROOT, 'aarch64', 'shaders', 'dnh.vasm')
Q35_S = os.path.join(ROOT, 'aarch64', 'q35.s')
MATH_S = os.path.join(ROOT, 'aarch64', 'math.s')
f32 = np.float32
POISON = 0xDEADBEEF
fma = ve.fma32

# Qwen3.6 / Qwen4: 16 key heads and 32 value heads of 128; value head j reads key head j mod 16
NKH, NVH, D = 16, 32, 128
ROW = (2 * NKH + 2 * NVH) * D * 4           # bytes of a token's row of buf_dnb: q | k | v | z


def fmul(a, b):
    """a * b rounded once to f32 (exact in float64 first)."""
    return (np.asarray(a, f32).astype(np.float64) * np.asarray(b, f32).astype(np.float64)).astype(f32)


# ---- the CPU's steps -------------------------------------------------------------------

def dot8(a, b):
    """dn_head_core's k . q (and the norm's o . o): fmla into v0 (i = 8 m + l, l = 0..3) and v1
    (i = 8 m + 4 + l) from +0, m = 0..15 in order; fadd v0, v0, v1; faddp; faddp."""
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    acc = np.zeros(a.shape[:-1] + (8,), dtype=f32)
    for m in range(D // 8):
        acc = fma(a[..., 8 * m:8 * m + 8], b[..., 8 * m:8 * m + 8], acc)
    with np.errstate(all='ignore'):
        s = acc[..., 0:4] + acc[..., 4:8]
        return (s[..., 0] + s[..., 1]) + (s[..., 2] + s[..., 3])


def head_step(S, q, k, v, decay, beta, kq):
    """One token of dn_head_core before the norm, for H heads at once: S [H][i][c] (rows i of
    the key dims, columns c of the value dims), q, k, v [H][128], decay, beta, kq [H] ->
    (o [H][128] before the norm, S after the token)."""
    H = S.shape[0]
    stk = np.zeros((H, D), dtype=f32)
    stq = np.zeros((H, D), dtype=f32)
    for i in range(D):                                  # one chain per column, i in order
        stk = fma(S[:, i, :], k[:, i, None], stk)
        stq = fma(S[:, i, :], q[:, i, None], stq)
    dc, bt, kq = decay[:, None], beta[:, None], kq[:, None]
    delta = fmul(fma(-stk, dc, v), bt)                  # fmls, fmul
    o = fma(delta, kq, fmul(stq, dc))                   # fmul, fmla
    S2 = fma(delta[:, None, :], k[:, :, None], fmul(S, decay[:, None, None]))   # fmul, fmla
    return o, S2


def heads_pass(S, q, k, v, decay, beta, j0=0):
    """dnb_head_item for value heads j0 .. j0 + H - 1 over a pass of T tokens, before the norm:
    S [H][i][c], q, k [T][NKH][128] (value head j reads key head j mod NKH), v [T][H][128],
    decay, beta [T][H] -> (o [T][H][128], kq [T][H], S after the pass)."""
    T, H = v.shape[0], v.shape[1]
    kh = (j0 + np.arange(H)) % q.shape[1]
    o = np.empty((T, H, D), dtype=f32)
    kqs = np.empty((T, H), dtype=f32)
    for t in range(T):
        qt, kt = q[t, kh], k[t, kh]
        kqs[t] = dot8(kt, qt)
        o[t], S = head_step(S, qt, kt, v[t], decay[t], beta[t], kqs[t])
    return o, kqs, S


def exp1(a):
    """EXP1 of aarch64/constants.s (valhall_swq8's steps): e^a for a <= 0, 0 below exp_lo."""
    fm, one = ve.fma32, f32(1)
    with np.errstate(all='ignore'):
        m = a >= vs.EXP_LO
        a = np.minimum(np.maximum(a, vs.EXP_LO), vs.EXP_HI)
        kk = np.rint(fmul(a, vs.LOG2E))
        ki = kk.astype(np.int32)
        a = fm(-kk, vs.LN2_HI, a)
        a = fm(-kk, vs.LN2_LO, a)
        p = fm(vs.C6, a, vs.C5)
        qq = fm(p, a, vs.C4)
        p = fm(qq, a, vs.C3)
        qq = fm(p, a, vs.C2)
        p = fm(qq, a, one)
        qq = fm(p, a, one)
        e = fmul(qq, ((ki + 127) << 23).astype(np.uint32).view(f32))
        return np.where(m, e, f32(0)).astype(f32)


def gated_norm(o, z, w, eps, sig):
    """dn_head_core's end: ((o / sqrt(mean o^2 + eps)) w) g, g = sigmoid(z) (sig, v7) or silu(z)."""
    z = np.asarray(z, f32)
    with np.errstate(all='ignore'):
        ss = fmul(dot8(o, o), f32(1 / 128))
        ss = (ss + f32(eps)).astype(f32)
        r = (f32(1) / np.sqrt(ss)).astype(f32)
        e = exp1(-np.abs(z))
        num = np.where(z < 0, e, f32(1)).astype(f32)
        g = ((num if sig else fmul(num, z)) / (e + f32(1))).astype(f32)
        return fmul(fmul(fmul(o, r[..., None]), w), g)


def to_cpu_layout(S):
    """S [H][i][c] -> the CPU's slots: per head four blocks of 32 columns, each its 128 rows of
    32 f32 ([H][c >> 5][i][c & 31])."""
    H = S.shape[0]
    return np.ascontiguousarray(S.reshape(H, D, 4, 32).transpose(0, 2, 1, 3))


def from_cpu_layout(Sc):
    H = Sc.shape[0]
    return np.ascontiguousarray(Sc.reshape(H, 4, D, 32).transpose(0, 2, 1, 3).reshape(H, D, D))


# ---- cases ------------------------------------------------------------------------------

def l2n(x, scale):
    """dn_l2norm's result in kind (not its bits: the kernel takes q and k as they are)."""
    n = np.sqrt((x.astype(np.float64) ** 2).sum(-1, keepdims=True) + 1e-6)
    return (x / n * scale).astype(f32)


def make_typical(T, H, rng, warm=24, j0=0):
    """A pass of T tokens for value heads 0..H-1 with values of the kind the layer has: q and
    k L2-normalized (q times 1/sqrt(128)), v about N(0, 0.5^2), decay in (0.6, 1), beta in
    (0.05, 0.95); the state the model leaves after warm tokens of the same kind."""
    def tokens(n):
        q = l2n(rng.standard_normal((n, NKH, D)), 1 / np.sqrt(D))
        k = l2n(rng.standard_normal((n, NKH, D)), 1.0)
        v = (rng.standard_normal((n, H, D)) * 0.5).astype(f32)
        decay = np.exp(-rng.exponential(0.08, (n, H))).clip(0.6, 1).astype(f32)
        beta = rng.uniform(0.05, 0.95, (n, H)).astype(f32)
        return q, k, v, decay, beta
    S = np.zeros((H, D, D), dtype=f32)
    if warm:
        _, _, S = heads_pass(S, *tokens(warm), j0=j0)
    return (S,) + tokens(T)


def make_edge(T, H, rng, j0=0):
    """Edge values, a pattern per token and head (cycling): zeros of both signs and subnormals in
    q, k and v; decay 1, 0.5 (exact products), tiny (products under the subnormals), subnormal
    and 0; beta 1, 0, subnormal; v equal to decay S^T k (fmls gives an exact 0: delta = +0 or
    -0); huge v; a state with subnormals, zeros of both signs and huge rows to start from.
    Each token's v is made after the model has run the tokens before it."""
    S = (rng.standard_normal((H, D, D)) * 0.3).astype(f32)
    for h in range(H):
        kind = (j0 + h) % 4
        if kind == 1:                                   # subnormal state
            bits = rng.integers(1, 0x800000, (D, D)).astype(np.uint32) | (rng.integers(0, 2, (D, D)).astype(np.uint32) << 31)
            S[h] = bits.view(f32)
        elif kind == 2:                                 # zeros of both signs among values
            m = rng.random((D, D)) < 0.5
            S[h] = np.where(m, np.where(rng.random((D, D)) < 0.5, f32(0), f32(-0.0)), S[h])
        elif kind == 3:                                 # rows of very different sizes
            S[h] *= (2.0 ** rng.integers(-60, 40, (D, 1))).astype(f32)
    q = l2n(rng.standard_normal((T, NKH, D)), 1 / np.sqrt(D))
    k = l2n(rng.standard_normal((T, NKH, D)), 1.0)
    for t in range(T):
        kind = t % 6
        if kind == 1:                                   # zeros of both signs in k and q
            m = rng.random((NKH, D)) < 0.4
            k[t] = np.where(m, np.where(rng.random((NKH, D)) < 0.5, f32(0), f32(-0.0)), k[t])
            q[t] = np.where(rng.random((NKH, D)) < 0.4, f32(-0.0), q[t])
        elif kind == 2:                                 # subnormal k, tiny q
            bits = rng.integers(1, 0x800000, (NKH, D)).astype(np.uint32) | (rng.integers(0, 2, (NKH, D)).astype(np.uint32) << 31)
            k[t] = np.where(rng.random((NKH, D)) < 0.5, bits.view(f32), k[t])
            q[t] *= f32(2.0 ** -100)
        elif kind == 3:                                 # integers: exact products, rounding ties
            k[t] = rng.integers(-3, 4, (NKH, D)).astype(f32)
            q[t] = rng.integers(-3, 4, (NKH, D)).astype(f32) * f32(0.125)
        elif kind == 4:                                 # mixed sizes
            k[t] *= (2.0 ** rng.integers(-40, 20, (NKH, D))).astype(f32)
    v = np.empty((T, H, D), dtype=f32)
    decay = np.empty((T, H), dtype=f32)
    beta = np.empty((T, H), dtype=f32)
    kh = (j0 + np.arange(H)) % NKH
    St = S.copy()
    tiny_sub = np.array([0x00000400], dtype=np.uint32).view(f32)[0]
    for t in range(T):
        for h in range(H):
            kind = (t + 3 * (j0 + h)) % 9
            decay[t, h] = [f32(rng.uniform(0.5, 1)), f32(1), f32(0.5), f32(2.0 ** -100), tiny_sub, f32(0),
                           f32(rng.uniform(0.9, 1)), f32(0.5), f32(1)][kind]
            beta[t, h] = [f32(rng.uniform(0, 1)), f32(1), f32(rng.uniform(0, 1)), f32(0.5), f32(1), f32(0.25),
                          f32(0), tiny_sub, f32(rng.uniform(0, 1))][kind]
        vt = (rng.standard_normal((H, D)) * 0.5).astype(f32)
        stk = np.zeros((H, D), dtype=f32)
        for i in range(D):
            stk = fma(St[:, i, :], k[t, kh][:, i, None], stk)
        for h in range(H):
            kind = (t + j0 + h) % 5
            if kind == 1:                               # v = decay stk exactly: delta = +-0
                e = fmul(stk[h], decay[t, h])
                exact = fma(-stk[h], decay[t, h], e) == 0
                vt[h] = np.where(exact, e, vt[h])
                vt[h, ::7] = -vt[h, ::7]
            elif kind == 2:                             # zeros of both signs, subnormal v
                vt[h] = np.where(rng.random(D) < 0.3, f32(-0.0), vt[h])
                vt[h, ::5] = np.array([0x00000011], dtype=np.uint32).view(f32)[0]
            elif kind == 3:                             # huge v
                vt[h] *= f32(2.0 ** 40)
        v[t] = vt
        kqs = dot8(k[t, kh], q[t, kh])
        _, St = head_step(St, q[t, kh], k[t, kh], vt, decay[t], beta[t], kqs)
        if not np.isfinite(St).all():
            sys.exit('make_edge: the state left the finite range; change the patterns')
    return S, q, k, v, decay, beta


def make_case(T, H, seed, edge=False, j0=0):
    rng = np.random.default_rng(seed)
    return make_edge(T, H, rng, j0) if edge else make_typical(T, H, rng, j0=j0)


def subnormals(a):
    return int(np.count_nonzero((a != 0) & (np.abs(a) < np.finfo(f32).tiny)))


def stats(name, a):
    a = np.asarray(a, f32)
    return (f'{name}: subnormal {subnormals(a)}, +0 {int(np.count_nonzero((a == 0) & ~np.signbit(a)))}, '
            f'-0 {int(np.count_nonzero((a == 0) & np.signbit(a)))}, max |x| {float(np.abs(a).max()):.3g}')


# ---- the kernel's buffers and the emulator ------------------------------------------------

VARIANTS = ('csel', 'reload')


def fau(sout, sin, rows, gates, oout, T, j0, heads):
    """The kernel's uniforms u0-u8 (KERNELS.md section 16)."""
    return [sout, sin, rows, gates, oout, T | (j0 << 32), (heads * 64) | ((NKH * 512) << 32),
            14 | (12 << 32), 8 | (2 << 32)]


def assemble(variant='csel'):
    prog = va.assemble_file(KERNEL, {'VARIANT': variant}, f'dnh_{variant}')
    return prog.code(), {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'}


def make_job(T, heads, seed, edge=False, j0=0):
    """A pass and its buffers: the inputs as the kernel reads them (the state before it in the
    CPU's slots for heads 0 .. j0 + heads - 1, the rows of buf_dnb, the gates with kq) and the
    model's outputs (the state after it, o before the norm), with 0xDEADBEEF where the kernel
    must not write."""
    S0, q, k, v, decay, beta = make_case(T, heads, seed, edge, j0)
    o, kq, S1 = heads_pass(S0, q, k, v, decay, beta, j0)
    rng = np.random.default_rng(seed + 2000)
    nh = j0 + heads                             # the slots up to the last head (the others' stay unread)
    sin = (rng.standard_normal((nh, D, D)) * 0.1).astype(f32)
    sin[j0:] = S0
    rows = np.zeros((T, ROW // 4), dtype=f32)
    rows[:, :NKH * D] = q.reshape(T, NKH * D)
    rows[:, NKH * D:2 * NKH * D] = k.reshape(T, NKH * D)
    vall = (rng.standard_normal((T, NVH, D)) * 0.5).astype(f32)
    vall[:, j0:j0 + heads] = v
    rows[:, 2 * NKH * D:2 * NKH * D + NVH * D] = vall.reshape(T, NVH * D)
    rows[:, 2 * NKH * D + NVH * D:] = rng.standard_normal((T, NVH * D)).astype(f32)    # z: not read
    gates = np.zeros((T, NVH, 4), dtype=f32)
    gates[:, :, 0] = rng.uniform(0.5, 1, (T, NVH))
    gates[:, :, 1] = rng.uniform(0, 1, (T, NVH))
    gates[:, j0:j0 + heads, 0] = decay
    gates[:, j0:j0 + heads, 1] = beta
    gates[:, j0:j0 + heads, 2] = kq
    want_s = np.full((nh, D * D), POISON, dtype=np.uint32)
    want_s[j0:] = to_cpu_layout(S1).reshape(heads, -1).view(np.uint32)
    want_o = np.full((T, NVH * D), POISON, dtype=np.uint32)
    want_o[:, j0 * D:(j0 + heads) * D] = o.reshape(T, heads * D).view(np.uint32)
    return dict(sin=to_cpu_layout(sin), rows=rows, gates=gates, want_s=want_s, want_o=want_o, T=T, j0=j0,
                heads=heads, o=o, S1=S1, S0=S0, kq=kq)


def emulate(job, code, wgs=None):
    """The kernel in the emulator on a job's buffers (all its workgroups, or those listed) ->
    (state words [heads up to j0 + heads][16384], o words [T][NVH * 128], guard words of both)."""
    code, meta = code
    mem = ve.Memory()
    nh = job['j0'] + job['heads']
    bins = [job['sin'].reshape(-1).view(np.uint8), job['rows'].reshape(-1).view(np.uint8),
            job['gates'].reshape(-1).view(np.uint8)]
    addrs = [mem.alloc(max(len(b), 16)) for b in bins]
    for a, b in zip(addrs, bins):
        mem.write(a, b)
    ns, no = nh * D * D, max(job['T'], 1) * NVH * D
    sout = mem.alloc(4 * ns + 256)
    mem.fill_u32(sout, np.full(ns + 64, POISON, dtype=np.uint32))
    oout = mem.alloc(4 * no + 256)
    mem.fill_u32(oout, np.full(no + 64, POISON, dtype=np.uint32))
    emu = ve.emulator_for(code, meta)
    u = fau(sout, addrs[0], addrs[1], addrs[2], oout, job['T'], job['j0'], job['heads'])
    if wgs is None:
        emu.run((job['heads'] * 16, 1, 1), u, mem)
    else:
        emu.mem, emu.fau = mem, [x & 0xFFFFFFFFFFFFFFFF for x in u]
        for g in wgs:
            emu._run_workgroup((g, 0, 0), g, 64, 10 ** 9)
    got_s = mem.u32(sout, ns + 64)
    got_o = mem.u32(oout, no + 64)
    return got_s[:ns].reshape(nh, D * D), got_o[:job['T'] * NVH * D].reshape(job['T'], NVH * D), \
        np.concatenate([got_s[ns:], got_o[no:]])


def owned(job, wgs):
    """The output words the warps of workgroups wgs write: (state [heads][16384], o [T][NVH * 128])
    masks. Warp w = 4 g + i has value head j0 + (w >> 6), columns 2 (w & 63) and + 1."""
    nh, T = job['j0'] + job['heads'], job['T']
    ms = np.zeros((nh, D * D), dtype=bool)
    mo = np.zeros((T, NVH * D), dtype=bool)
    rows = np.arange(D) * 32
    for g in wgs:
        for w in range(4 * g, min(4 * g + 4, job['heads'] * 64)):
            j, p = job['j0'] + (w >> 6), w & 63
            for c in (2 * p, 2 * p + 1):
                ms[j, (c >> 5) * 4096 + rows + (c & 31)] = True
                mo[:, j * D + c] = True
    return ms, mo


def compare(job, got_s, got_o, guard, wgs=None):
    """-> (failures, text): the words of the emulated workgroups' warps the model's bits, every
    other word untouched (0xDEADBEEF), the guard words too."""
    wgs = range(job['heads'] * 16) if wgs is None else wgs
    ms, mo = owned(job, wgs)
    fails, text = 0, []
    for what, got, want, m in (('state', got_s, job['want_s'], ms), ('o', got_o, job['want_o'], mo)):
        bad = np.argwhere(m & (got != want))
        if len(bad):
            fails += 1
            text.append(f'{what}: {len(bad)} of {int(m.sum())} owned words differ, e.g. at {bad[:4].tolist()}: '
                        f'{[hex(int(got[tuple(b)])) for b in bad[:4]]} vs {[hex(int(want[tuple(b)])) for b in bad[:4]]}')
        stray = int((~m & (got != POISON)).sum())
        if stray:
            fails += 1
            text.append(f'{what}: {stray} words written outside the warps\' own')
    if not (guard == POISON).all():
        fails += 1
        text.append('guard words written')
    return fails, '; '.join(text)


def check(T, heads, seed, edge=False, j0=0, variant='csel', code=None, wgs=None, verbose=True):
    """A pass through the model and the kernel (all workgroups, or those listed) -> failures: every
    word the emulated warps own the model's bits, every other word and the guard words untouched."""
    job = make_job(T, heads, seed, edge, j0)
    fails = 0
    if not (np.isfinite(job['o']).all() and np.isfinite(job['S1']).all()):
        fails += 1
        print('dnh: the model has infinities or NaNs')
    got_s, got_o, guard = emulate(job, code or assemble(variant), wgs)
    f, text = compare(job, got_s, got_o, guard, wgs)
    ms, mo = owned(job, range(heads * 16) if wgs is None else wgs)
    fails += f
    if text:
        print(f'dnh: {text}')
    if verbose:
        what = 'all workgroups' if wgs is None else f'workgroups {list(wgs)}'
        print(f'dnh {variant}{" edge" if edge else ""}: heads {j0}..{j0 + heads - 1}, {T} tokens, {what}: kernel vs '
              f'the CPU steps {"bit-identical" if not fails else f"{fails} FAILURES"}'
              + (f' (its words: {stats("o", job["want_o"][mo].view(f32))}; '
                 f'{stats("state", job["want_s"][ms].view(f32))})' if edge else ''))
    return fails


# cases of scripts/valhall_test.py: (tokens, heads, seed, edge, j0, workgroups). 13 tokens (a first
# group of 5, then 8), 11 (3, then 8), 1 and 0 (the state copied); edge values with subnormal and
# signed-zero outputs in the emulated words (heads 1 and 5); heads past 0 and two heads. The emulator
# runs about 4,000 warp instructions a second, so each case runs one or two workgroups.
TEST_CASES = [(13, 1, 1, False, 0, (0,)), (13, 2, 2, True, 1, (3, 16 + 10)), (11, 1, 3, True, 5, (15,)),
              (1, 1, 4, False, 30, (7,)), (0, 1, 5, False, 2, (3,))]


# ---- gputest kq --------------------------------------------------------------------------

def issue_per_token(variant):
    """The listing's issue slots per warp and token: the token's block (the largest), the loop's
    branch (the block marked loop) and an eighth of the blocks between them (the group's store)."""
    prog = va.assemble_file(KERNEL, {'VARIANT': variant}, f'dnh_{variant}')
    blocks = [(int(a, 16), int(n), 'loop' in m) for a, m, n in
              re.findall(r'block ([0-9a-f]+)-[0-9a-f]+( \(loop\))?: .*?-> (\d+) issue cycles', va.listing(prog, KERNEL))]
    tok = max(range(len(blocks)), key=lambda i: blocks[i][1])
    loop = next(i for i in range(tok, len(blocks)) if blocks[i][2])
    return blocks[tok][1] + blocks[loop][1] + sum(b[1] for b in blocks[tok + 1:loop]) / 8


def expected(T, heads, variant='csel', mhz=1000, cores=4):
    """(seconds at 100 %, 87 % and 75 % of the issue bound) of a dispatch: 64 warps per head, the
    issue model of 4 instructions per cycle per core (README.md, window 3); 75-87 % is what the
    other kernels reached against their static bounds (KERNELS.md sections 8 and 15)."""
    slots = issue_per_token(variant) * T * heads * 64
    bound = slots / 4 / cores / (mhz * 1e6)
    return bound, bound / 0.87, bound / 0.75


def write_case(prefix, T, heads, seed, edge=False, j0=0):
    """Files for gputest's kq mode: PREFIX.sin (in0: the state before the pass, heads 0 .. j0 +
    heads - 1), PREFIX.rows (in1: the rows of buf_dnb), PREFIX.gates (in2), PREFIX.expect (the
    output: the state after the pass, then o before the norm, 0xDEADBEEF where the kernel must not
    write) and PREFIX.txt (the parameters with the FAU list and the expected times of both
    variants at 1000 MHz). -> a dict of the parameters."""
    t0 = time.time()
    job = make_job(T, heads, seed, edge, j0)
    if not (np.isfinite(job['o']).all() and np.isfinite(job['S1']).all()):
        sys.exit(f'{prefix}: the model has infinities or NaNs')
    job['sin'].tofile(f'{prefix}.sin')
    job['rows'].tofile(f'{prefix}.rows')
    job['gates'].tofile(f'{prefix}.gates')
    np.concatenate([job['want_s'].reshape(-1), job['want_o'].reshape(-1)]).tofile(f'{prefix}.expect')
    ns = job['want_s'].size * 4
    u5 = f'0x{(j0 << 32) | T:016x}'
    u6 = f'0x{((NKH * 512) << 32) | (heads * 64):016x}'
    info = dict(tokens=T, heads=heads, j0=j0, seed=seed, edge=int(edge), wgs=heads * 16, out_bytes=ns + T * NVH * D * 4,
                state_bytes=ns, in_bytes=job['sin'].nbytes + job['rows'].nbytes + job['gates'].nbytes,
                head_tokens=T * heads)
    for v, tag in (('csel', ''), ('reload', '_rl')):
        b, b87, b75 = expected(T, heads, v)
        info.update({f'issue{tag}': issue_per_token(v), f't{tag}_bound': round(b, 7), f't{tag}_87': round(b87, 7),
                     f't{tag}_75': round(b75, 7)})
    info['fau'] = f'out,in0,in1,in2,out+{ns},{u5},{u6},0x0000000c0000000e,0x0000000200000008'
    if edge:
        info['edge_o'] = stats('o', job['o'])
        info['edge_state'] = stats('state', job['S1'])
    with open(f'{prefix}.txt', 'w') as f:
        for kk, vv in info.items():
            f.write(f'{kk} {vv}\n')
    info['model_s'] = round(time.time() - t0, 1)
    return info


# ---- the real CPU function (--cpu-check) -------------------------------------------------

HARNESS = r"""
// dnh's CPU check: dn_head_core as aarch64/q35.s has it, on inputs from stdin: u64 mode (0:
// dn_head_core, 1: its text cut before the gated norm), u64 tokens, u64 the Q4F flags (bit 0:
// sigmoid gate), u64 eps (f32 bits); the norm's weight (128 f32); the state (64 KiB, the CPU's
// layout); per token q, k, v, z (128 f32 each), decay, beta and 8 bytes of padding. Writes per
// token o (128 f32), kq (f32, mode 1) and 12 bytes of padding, then the state after the tokens.
        .include "constants.s"
        .text
        .global _start
_start:
        ADR_L   x19, buf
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
2:      ldp     x21, x22, [x19]                 // mode, tokens
        ldp     x23, x24, [x19, #16]            // Q4F flags, eps
        ADR_L   x9, g_ctx
        str     x23, [x9, #CTX_Q4F]
        str     w24, [x9, #CTX_RMS_EPS]
        add     x25, x19, #32                   // the norm's weight
        add     x26, x25, #512                  // the state
        add     x27, x26, #65536                // the tokens
        ADR_L   x28, outb
3:      cbz     x22, 6f
        mov     x2, x27                         // q
        add     x3, x27, #512                   // k
        add     x4, x27, #1024                  // v
        add     x12, x27, #1536                 // z
        ldr     s26, [x27, #2048]               // decay
        ldr     s27, [x27, #2052]               // beta
        mov     x5, x26
        mov     x6, x28
        mov     x13, x25
        cbnz    x21, 4f
        bl      dn_head_core
        b       5f
4:      bl      dn_head_core_nn
        str     s28, [x28, #512]                // k . q
5:      add     x27, x27, #2064
        add     x28, x28, #528
        sub     x22, x22, #1
        b       3b
6:      mov     x0, x26
        mov     x1, x28
        mov     x2, #65536
7:      ldp     q0, q1, [x0], #32
        stp     q0, q1, [x1], #32
        subs    x2, x2, #32
        b.ne    7b
        mov     x0, #1
        ADR_L   x1, outb
        add     x2, x28, #65536
        sub     x2, x2, x1
        mov     x8, #64                         // write
        svc     #0
        mov     x0, #0
        mov     x8, #93                         // exit
        svc     #0
        .ltorg
        .equ    BUFSZ, 32 << 20
"""


def q35_text():
    """dn_head_core (and its text cut before the gated norm, as dn_head_core_nn) and dn_consts
    from q35.s; expf_consts from math.s."""
    s = open(Q35_S).read()
    a = s.index('\ndn_head_core:\n') + 1
    b = s.index('// void q35_gate(')
    core = s[a:b]
    cut = core.index('        // gated RMSNorm:')
    nn = core[:cut].replace('dn_head_core:', 'dn_head_core_nn:', 1) + '        ret\n'
    c = s.index('\ndn_consts:\n') + 1
    e = s.index('\n\n', c)
    consts = s[c:e]
    m = open(MATH_S).read()
    x = m.index('\nexpf_consts:') + 1
    y = m.index('.balign', x)
    expc = m[x:y]
    for need, where in (('ret', core), ('.single', consts), ('.float', expc)):
        if need not in where:
            sys.exit(f'q35_text: {need} not found where expected')
    return core, nn, consts, expc


def cpu_run(exe, run, mode, S, q, k, v, z, decay, beta, w, sig, eps):
    """One head over T tokens through the harness -> (o [T][128], kq [T] (mode 1), S after)."""
    T = v.shape[0]
    head = np.array([mode, T, 1 if sig else 0, int(np.array([eps], f32).view(np.uint32)[0])], dtype='<u8')
    recs = np.zeros((T, 516), dtype='<u4')
    for t in range(T):
        recs[t, 0:128] = q[t].view(np.uint32)
        recs[t, 128:256] = k[t].view(np.uint32)
        recs[t, 256:384] = v[t].view(np.uint32)
        recs[t, 384:512] = z[t].view(np.uint32)
        recs[t, 512] = np.array([decay[t]], f32).view(np.uint32)[0]
        recs[t, 513] = np.array([beta[t]], f32).view(np.uint32)[0]
    data = (head.tobytes() + np.asarray(w, f32).tobytes() + to_cpu_layout(S[None])[0].astype('<f4').tobytes()
            + recs.tobytes())
    p = subprocess.run(([run] if run else []) + [exe], input=data, capture_output=True, check=True)
    out = np.frombuffer(p.stdout, dtype='<u4')
    per = out[:T * 132].reshape(T, 132)
    o = per[:, :128].copy().view(f32)
    kq = per[:, 128].copy().view(f32)
    Sa = from_cpu_layout(out[T * 132:].copy().view(f32).reshape(1, 4, D, 32))[0]
    return o, kq, Sa


def cpu_check(as_, ld, run, seed, tokens, workdir):
    """The model against dn_head_core itself -> failures. Per case one value head over tokens
    in turn, its state carried as dnb_head_item does: typical and edge values, the silu gate
    (v6) and the sigmoid gate (v7)."""
    os.makedirs(workdir, exist_ok=True)
    core, nn, consts, expc = q35_text()
    src = os.path.join(workdir, 'dnh_cpu.s')
    with open(src, 'w') as f:
        f.write(HARNESS + '\n' + core + '\n' + nn + '\n        .data\n        .p2align 3\n' + consts + '\n'
                '        .p2align 2\n' + expc + '\n        .bss\n        .p2align 6\n'
                'g_ctx:  .skip   CTX_SIZE\n        .p2align 4\nbuf:    .skip   BUFSZ\noutb:   .skip   16 << 20\n')
    obj, exe = os.path.join(workdir, 'dnh_cpu.o'), os.path.join(workdir, 'dnh_cpu')
    subprocess.run([as_, '-I', os.path.join(ROOT, 'aarch64'), '-o', obj, src], check=True)
    subprocess.run([ld, '-static', '-o', exe, obj], check=True)
    fails = 0
    eps = f32(1e-6)
    for edge in (False, True):
        H = 8                                           # every head pattern of make_edge twice
        S0, q, k, v, decay, beta = make_case(tokens, H, seed + 7 * edge, edge)
        o_m, kq_m, S_m = heads_pass(S0, q, k, v, decay, beta)
        rng = np.random.default_rng(seed + 100 + edge)
        z = (rng.standard_normal((tokens, H, D)) * 3).astype(f32)
        z[:, :, ::9] = f32(-0.0)
        z[:, :, 1::9] = f32(-95)                       # past exp's limit: e = 0
        z[:, :, 2::9] = f32(90)
        w = (1 + rng.standard_normal((H, D)) * 0.1).astype(f32)
        name = 'edge' if edge else 'typical'
        n_o = n_s = 0
        for h in range(H):
            kh = h % NKH
            for sig in (False, True):
                o_c, kq_c, S_c = cpu_run(exe, run, 1, S0[h], q[:, kh], k[:, kh], v[:, h], z[:, h], decay[:, h],
                                         beta[:, h], w[h], sig, eps)
                g_c, _, _ = cpu_run(exe, run, 0, S0[h], q[:, kh], k[:, kh], v[:, h], z[:, h], decay[:, h],
                                    beta[:, h], w[h], sig, eps)
                g_m = gated_norm(o_m[:, h], z[:, h], w[h], eps, sig)
                checks = (('o before the norm', o_c, o_m[:, h]), ('kq', kq_c, kq_m[:, h]),
                          ('state after the pass', S_c, S_m[h]), ('gated output', g_c, g_m))
                for what, got, want in checks:
                    same = got.view(np.uint32) == want.view(np.uint32)
                    if not same.all():
                        fails += 1
                        bad = np.argwhere(~same)[:3]
                        print(f'dn_head_core {name} head {h} {"sigmoid" if sig else "silu"}: {what}: '
                              f'{int((~same).sum())} of {same.size} differ, e.g. {bad.tolist()}: '
                              f'{[hex(int(got.view(np.uint32)[tuple(b)])) for b in bad]} vs '
                              f'{[hex(int(want.view(np.uint32)[tuple(b)])) for b in bad]}')
                n_o += o_c.size
                n_s += S_c.size
        print(f'dn_head_core {name}: {H} heads x {tokens} tokens, silu and sigmoid gates: o before the norm, kq, '
              f'the gated output ({n_o} values each) and the state after the pass ({n_s} values): the model '
              f'{"bit-identical to the CPU code" if not fails else "DIFFERS"} '
              f'({stats("o", o_m)}; {stats("state", S_m)})')
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tokens', type=int, default=13)
    ap.add_argument('--heads', type=int, default=2)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--edge', action='store_true')
    ap.add_argument('--cpu-check', action='store_true', help='the model against q35.s run natively or under QEMU')
    ap.add_argument('--as', dest='as_', default='as')
    ap.add_argument('--ld', default='ld')
    ap.add_argument('--run', default='', help='with --cpu-check: e.g. qemu-aarch64-static')
    ap.add_argument('--workdir', default=os.path.join(ROOT, 'build', 'valhall-dnh'))
    ap.add_argument('--j0', type=int, default=0, help='the first value head')
    ap.add_argument('--variant', choices=VARIANTS, default='csel')
    ap.add_argument('--write', metavar='PREFIX', help='write the files of a gputest kq case instead')
    ap.add_argument('--wgs', default='', help='emulate only these workgroups (comma-separated)')
    args = ap.parse_args()
    if args.cpu_check:
        sys.exit(1 if cpu_check(args.as_, args.ld, args.run, args.seed, args.tokens, args.workdir) else 0)
    if args.write:
        info = write_case(args.write, args.tokens, args.heads, args.seed, args.edge, args.j0)
        print(' '.join(f'{k}={v}' for k, v in info.items()))
        return
    wgs = [int(x) for x in args.wgs.split(',') if x] or None
    sys.exit(1 if check(args.tokens, args.heads, args.seed, args.edge, args.j0, args.variant, wgs=wgs) else 0)


if __name__ == '__main__':
    main()
