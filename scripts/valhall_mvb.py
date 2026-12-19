#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
The BF16-rows kernel of aarch64/shaders/KERNELS.md section 15 (aarch64/shaders/mvb.vasm),
checked offline:

  - reference: the CPU's moe_dot4_a16 / moe_dot4_bf16 (aarch64/moe.s) step by step: each BF16
    weight widened exactly (SHLL #16), 16 FMA chains from +0 (chain j = 4 q + l takes
    k = 16 c + j, c in increasing order; fmla rounds once), then DOT4SUM: per lane l
    (chain l + chain 4 + l) + (chain 8 + l + chain 12 + l), then faddp, faddp:
    (s0 + s1) + (s2 + s3); the FMA is the emulator's exactly rounded fma32;
  - b16t_tiles: the B16T tiles of BF16 rows [M][K] (tile_rows reads them back);
  - cases: typical values, and edge values (make_edge: subnormal BF16 weights and x, zeros
    of both signs and outputs of -0, cancellations, large exponents, rounding ties);
  - the kernel run in the emulator on a work list (any order; output rows apart from the
    tokens, an x row stride with padding, entries not a multiple of 4), compared with the
    reference bit for bit, and every output word that no entry owns left untouched;
  - with --write, the files of a case for gputest's kq mode on the board (KERNELS.md
    section 11) and the expected time of its dispatch;
  - with --cpu-check, the reference against the real moe_dot4_a16 and moe_dot4_bf16: their
    text is taken from aarch64/moe.s into a small static harness, assembled with AS, linked
    with LD and run (under QEMU with --run, or natively on an AArch64 machine).

  python3 -I scripts/valhall_mvb.py [--M 64] [--K 2048] [--tokens 6] [--seed 1] [--edge] [--scatter]
      [--xpad BYTES] [--order tile|group4] [--write PREFIX [--orders group4] [--emulate [--bin FILE]]]
  python3 -I scripts/valhall_mvb.py --cpu-check --as AS --ld LD [--run QEMU] [--K 2048]
"""

import argparse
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
KERNEL = os.path.join(ROOT, 'aarch64', 'shaders', 'mvb.vasm')
MOE_S = os.path.join(ROOT, 'aarch64', 'moe.s')
f32 = np.float32
POISON = 0xDEADBEEF


# ---- the CPU's steps ---------------------------------------------------------------

def widen(w16):
    """BF16 bits -> f32, exactly (SHLL #16)."""
    return (np.asarray(w16, dtype=np.uint32) << np.uint32(16)).view(f32)


def reference(w16, x, rows_per_chunk=1024):
    """moe_dot(x[t], W[i]) for every token t and row i: out [T][M] f32 with the bits of
    moe_dot4_a16 and moe_dot4_bf16. w16: BF16 rows [M][K] (uint16), x: f32 [T][K]."""
    M, K = w16.shape
    T = x.shape[0]
    assert K % 16 == 0 and x.shape[1] == K
    out = np.empty((T, M), dtype=f32)
    xs = np.ascontiguousarray(x, dtype=f32).reshape(T, 1, K // 16, 16)
    for r0 in range(0, M, rows_per_chunk):
        w = widen(w16[r0:r0 + rows_per_chunk]).reshape(1, -1, K // 16, 16)
        acc = np.zeros((T, w.shape[1], 16), dtype=f32)          # chain j = 4 q + l
        for c in range(K // 16):
            acc = ve.fma32(w[:, :, c, :], xs[:, :, c, :], acc)
        with np.errstate(all='ignore'):
            s = (acc[..., 0:4] + acc[..., 4:8]) + (acc[..., 8:12] + acc[..., 12:16])   # fadd x 3
            out[:, r0:r0 + w.shape[1]] = (s[..., 0] + s[..., 1]) + (s[..., 2] + s[..., 3])  # faddp x 2
    return out


# ---- B16T tiles ------------------------------------------------------------------------

def b16t_tiles(w16):
    """BF16 rows [M][K] (M a multiple of 32) -> the B16T tiles (uint8): tile T (rows 32 T ..
    32 T + 31) at 64 K T; per 16-k step c, 1024 bytes at + 1024 c: planes p = 0..3 of 256
    bytes, lane L's 16 bytes at + 256 p + 16 L holding the 8 BF16 of row 32 T + 2 L + (p >> 1),
    k = 16 c + 8 (p & 1) .. + 7, in k order."""
    M, K = w16.shape
    assert M % 32 == 0 and K % 16 == 0
    t = np.ascontiguousarray(w16, dtype='<u2').reshape(M // 32, 16, 2, K // 16, 2, 8)   # [T][L][r][c][h][8]
    return np.ascontiguousarray(t.transpose(0, 3, 2, 4, 1, 5)).reshape(-1).view(np.uint8)


def tile_rows(tiles, M, K):
    """The BF16 rows [M][K] that B16T tiles hold (to check b16t_tiles)."""
    t = tiles.view('<u2').reshape(M // 32, K // 16, 2, 2, 16, 8)                       # [T][c][r][h][L][8]
    return np.ascontiguousarray(t.transpose(0, 4, 2, 1, 3, 5)).reshape(M, K)


# ---- work lists ------------------------------------------------------------------------

def entries(M, K, tokens, order='tile', orows=None):
    """The work list (uint32 [n][4]: tile offset, token, output row, row0) for every (tile,
    token) pair of a matrix of M rows. order 'tile': tile after tile, each tile's tokens in
    order, so the 16 warps of a task (4 workgroups) share a tile; 'group4': per group of 4
    tiles, token after token, so a workgroup's 4 warps are the 4 tiles of one token and share
    its x (KERNELS.md section 15). orows: each token's output row (default: the token)."""
    tiles = M // 32
    orows = np.arange(tokens) if orows is None else np.asarray(orows)
    if order == 'tile':
        pairs = [(T, t) for T in range(tiles) for t in range(tokens)]
    elif order == 'group4':
        pairs = [(T, t) for g in range(0, tiles, 4) for t in range(tokens) for T in range(g, min(g + 4, tiles))]
    else:
        raise ValueError(order)
    return np.array([(T * 64 * K, t, orows[t], 32 * T) for T, t in pairs], dtype=np.uint32).reshape(-1, 4)


def fau(out, tiles, x, xstride, work, M, n):
    """The kernel's uniforms u0-u5 (KERNELS.md section 15)."""
    return [out, tiles, x, xstride, work, M | (n << 32)]


# ---- running the kernel in the emulator -------------------------------------------------

def assemble(K):
    prog = va.assemble_file(KERNEL, {'K': K}, f'mvb_k{K}')
    return prog.code(), {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'}


def run_kernel(w16, x, work, out_rows, xpad=0, code=None):
    """The kernel in the emulator: tiles of w16, x rows padded by xpad bytes, the work list
    (uint32 [n][4]) -> (the output [out_rows][M] as uint32, 0xDEADBEEF where nothing wrote;
    the 64 guard words after it). code: (binary, meta) of a built variant (default:
    assembled from mvb.vasm for this K)."""
    M, K = w16.shape
    code, meta = code or assemble(K)
    mem = ve.Memory()
    stride = 4 * K + xpad
    xb = np.zeros((x.shape[0], stride), dtype=np.uint8)
    xb[:, :4 * K] = np.ascontiguousarray(x, dtype=f32).view(np.uint8).reshape(x.shape[0], -1)
    tiles = b16t_tiles(w16)
    bufs = [mem.alloc(len(b)) for b in (tiles, xb.reshape(-1), work.reshape(-1).view(np.uint8))]
    for addr, b in zip(bufs, (tiles, xb.reshape(-1), work.reshape(-1).view(np.uint8))):
        mem.write(addr, b)
    out = mem.alloc(4 * out_rows * M + 256)
    mem.fill_u32(out, np.full(out_rows * M + 64, POISON, dtype=np.uint32))
    n = len(work)
    emu = ve.emulator_for(code, meta)
    u = fau(out, bufs[0], bufs[1], stride, bufs[2], M, n)
    emu.run((-(-n // 4), 1, 1), u, mem)
    got = mem.u32(out, out_rows * M + 64)
    return got[:out_rows * M].reshape(out_rows, M), got[out_rows * M:]


# ---- cases -------------------------------------------------------------------------------

def bf16_round(a):
    """f32 -> BF16 bits, round to nearest even (the weights' file came from such values)."""
    b = np.asarray(a, dtype=f32).view(np.uint32).astype(np.uint64)
    r = (b + 0x7FFF + ((b >> 16) & 1)) >> 16
    return r.astype(np.uint16)


def make_typical(M, K, T, rng, wscale=0.03):
    """Router- or PLE-like values: weights about N(0, wscale^2) in BF16, x about N(0, 1) with a
    scale per token and a few outliers."""
    w16 = bf16_round(rng.standard_normal((M, K)) * wscale)
    x = (rng.standard_normal((T, K)) * rng.uniform(0.3, 3, (T, 1))).astype(f32)
    x[:, rng.integers(0, K, 4)] *= f32(20)
    return w16, x


def make_edge(M, K, T, rng):
    """Edge values; each row of a tile and each token get one of several patterns:
    rows: subnormal BF16 (all, or mixed with normal ones), zeros of both signs, huge (to
    2^100) and tiny (2^-125 .. 2^-100) BF16, a second half that negates the first
    (cancellation), small integers (exact products: rounding ties in the chains' sums),
    mixed magnitudes, positive subnormals (with the tiny negative x: outputs of -0), mostly
    zeros with a few huge terms, typical; tokens:
    typical, subnormal x (bits 1 .. 0x7FFFFF), tiny x (2^-140 .. 2^-120) and huge x (to
    2^24), zeros of both signs, a second half equal to the first (with the negating rows:
    catastrophic cancellation, whose remainder depends on every rounding), integers.
    Pairs whose products could overflow are scaled down; the reference is finite."""
    w = rng.standard_normal((M, K)).astype(f32) * f32(0.05)
    for i in range(M):
        kind = i % 11
        if kind == 0:                                   # subnormal BF16, both signs
            bits = rng.integers(1, 128, K).astype(np.uint16) | (rng.integers(0, 2, K).astype(np.uint16) << 15)
            w[i] = widen(bits)
        elif kind == 1:                                 # half subnormal, half normal
            bits = rng.integers(1, 128, K).astype(np.uint16) | (rng.integers(0, 2, K).astype(np.uint16) << 15)
            m = rng.random(K) < 0.5
            w[i] = np.where(m, widen(bits), w[i])
        elif kind == 2:                                 # zeros of both signs among values
            m = rng.random(K) < 0.6
            w[i] = np.where(m, np.where(rng.random(K) < 0.5, f32(0), f32(-0.0)), w[i])
        elif kind == 3:                                 # huge
            w[i] = (rng.standard_normal(K) * 2.0 ** rng.uniform(60, 100, K)).astype(f32)
        elif kind == 4:                                 # tiny (normal BF16)
            w[i] = (rng.standard_normal(K) * 2.0 ** rng.uniform(-125, -100, K)).astype(f32)
        elif kind == 5:                                 # cancellation: second half = -first
            w[i, K // 2:] = -w[i, :K // 2]
        elif kind == 6:                                 # integers: exact products, ties in the sums
            w[i] = rng.integers(-255, 256, K).astype(f32)
        elif kind == 7:                                 # mixed magnitudes, 2^-30 .. 2^30
            w[i] = (rng.standard_normal(K) * 2.0 ** rng.integers(-30, 30, K)).astype(f32)
        elif kind == 8:                                 # sign pattern for -0 outputs with tiny x
            w[i] = widen(rng.integers(1, 128, K).astype(np.uint16))      # positive subnormal
        elif kind == 9:                                 # mostly zero with a few big terms
            w[i] = 0
            j = rng.integers(0, K, 8)
            w[i, j] = (rng.standard_normal(8) * 1e10).astype(f32)
    w16 = bf16_round(w)
    # the cancelling rows: exact negation of the BF16 bits of the first half
    for i in range(5, M, 11):
        w16[i, K // 2:] = w16[i, :K // 2] ^ np.uint16(0x8000)
    x = (rng.standard_normal((T, K)) * rng.uniform(0.5, 2, (T, 1))).astype(f32)
    for t in range(T):
        kind = t % 8
        if kind == 1:                                   # subnormal x
            bits = rng.integers(1, 0x800000, K).astype(np.uint32) | (rng.integers(0, 2, K).astype(np.uint32) << 31)
            x[t] = bits.view(f32)
        elif kind == 2:                                 # tiny x, all negative (with row kind 8: -0)
            x[t] = -(2.0 ** rng.uniform(-140, -120, K)).astype(f32)
        elif kind == 3:                                 # huge x
            x[t] = (rng.standard_normal(K) * 2.0 ** rng.uniform(10, 24, K)).astype(f32)
        elif kind == 4:                                 # zeros of both signs among values
            m = rng.random(K) < 0.5
            x[t] = np.where(m, np.where(rng.random(K) < 0.5, f32(0), f32(-0.0)), x[t])
        elif kind == 5:                                 # second half = first: cancellation
            x[t, K // 2:] = x[t, :K // 2]
        elif kind == 6:                                 # integers
            x[t] = rng.integers(-4096, 4097, K).astype(f32)
        elif kind == 7:                                 # mixed magnitudes
            x[t] = (rng.standard_normal(K) * 2.0 ** rng.integers(-60, 40, K)).astype(f32)
    # keep every product below 2^110 in magnitude (no partial sum can overflow)
    wa = np.abs(widen(w16).astype(np.float64)).max(axis=1)
    xa = np.abs(x.astype(np.float64)).max(axis=1)
    for t in range(T):
        lim = 2.0 ** 110 / max(xa[t], 1e-300)
        big = wa > lim
        if big.any():
            x[t] = (x[t].astype(np.float64) * (lim / wa[big].max()) * 0.5).astype(f32)
    return w16, x


def subnormals(a):
    return int(np.count_nonzero((a != 0) & (np.abs(a) < np.finfo(f32).tiny)))


def out_stats(out):
    """Subnormal, +0, -0 outputs and the largest magnitude."""
    return (f'outputs subnormal {subnormals(out)}, +0 {int(np.count_nonzero((out == 0) & ~np.signbit(out)))}, '
            f'-0 {int(np.count_nonzero((out == 0) & np.signbit(out)))}, max |out| {float(np.abs(out).max()):.3g}')


def edge_stats(w16, x, ref):
    """Counts that show what an edge case covers."""
    return f'subnormal BF16 {subnormals(widen(w16))}, subnormal x {subnormals(x)}, {out_stats(ref)}'


def make_case(M, K, T, seed, edge=False, wscale=0.03):
    rng = np.random.default_rng(seed)
    return make_edge(M, K, T, rng) if edge else make_typical(M, K, T, rng, wscale)


# ---- checks ------------------------------------------------------------------------------

def make_job(M, K, T, seed, edge=False, order='tile', scatter=False, xpad=0, wscale=0.03):
    """A case and its dispatch: the rows, x, the reference, the work list and the expected
    output. scatter: each token's outputs go to a row of a larger output, in no order (the
    rows no token has stay 0xDEADBEEF); xpad: bytes between x rows (u3 = 4 K + xpad)."""
    w16, x = make_case(M, K, T, seed, edge, wscale)
    ref = reference(w16, x)
    rng = np.random.default_rng(seed + 1000)
    out_rows = T + T // 2 + 1 if scatter else T
    orows = rng.permutation(out_rows)[:T] if scatter else np.arange(T)
    want = np.full((out_rows, M), POISON, dtype=np.uint32)
    want[orows] = ref.view(np.uint32)
    return dict(w16=w16, x=x, ref=ref, work=entries(M, K, T, order, orows), out_rows=out_rows, orows=orows,
                want=want, xpad=xpad)


def check(M, K, T, seed, edge=False, order='tile', scatter=False, xpad=0, code=None, verbose=True):
    """A case through the reference and the kernel -> failures (make_job's options). The
    tiles must read back to the rows, the reference must be finite, every owned word the
    reference's bits, every other word untouched."""
    job = make_job(M, K, T, seed, edge, order, scatter, xpad)
    w16, x, ref, work, want = job['w16'], job['x'], job['ref'], job['work'], job['want']
    fails = 0
    if not (tile_rows(b16t_tiles(w16), M, K) == w16).all():
        fails += 1
        print('mvb: the tiles do not read back to the rows')
    if not np.isfinite(ref).all():
        fails += 1
        print('mvb: the reference has infinities or NaNs')
    got, guard = run_kernel(w16, x, work, job['out_rows'], xpad, code)
    same = got == want
    if not same.all() or not (guard == POISON).all():
        fails += 1
        bad = np.argwhere(~same)[:4]
        print(f'mvb: {int((~same).sum())} of {same.size} words differ, e.g. at {bad.tolist()}: '
              f'{[hex(got[tuple(b)]) for b in bad]} vs {[hex(want[tuple(b)]) for b in bad]}'
              f'{"; guard words written" if not (guard == POISON).all() else ""}')
    if verbose:
        what = f'M {M}, K {K}, tokens {T}, {len(work)} entries ({order}{", scattered rows" if scatter else ""}' \
               f'{f", x rows padded by {xpad}" if xpad else ""})'
        print(f'mvb{" edge" if edge else ""}: {what}: kernel vs the CPU steps '
              f'{"bit-identical" if not fails else f"{fails} FAILURES"}'
              + (f' ({edge_stats(w16, x, ref)})' if edge else ''))
    return fails


# cases of scripts/valhall_test.py: (M, K, tokens, seed, edge, order, scatter, xpad). K = 2048
# runs the built variant mvb_k2048 (about 2 s per warp in the emulator), the others mvb.vasm
# assembled for their K. Every row and token pattern of make_edge appears (96 rows, 8 tokens).
TEST_CASES = [(32, 2048, 1, 1, False, 'tile', False, 0), (32, 2048, 3, 4, True, 'tile', True, 16),
              (96, 64, 8, 2, True, 'tile', False, 0), (160, 128, 3, 3, True, 'group4', True, 64),
              (64, 256, 3, 5, False, 'group4', False, 0)]


# ---- gputest kq --------------------------------------------------------------------------

# cycles of a core per warp and 16-k step: the LS bound of the listing (8 loads of 4 cycles;
# the issue needs 18.4) over the 75-87 % that mm_qk reached (KERNELS.md section 8)
LS_CYCLES = 32


def expected(K, n, mhz=1000, cores=4):
    """(seconds at 87 %, at 75 % of the LS bound, FMA lanes) of a dispatch of n entries."""
    steps = n * K // 16
    bound = steps * LS_CYCLES / cores / (mhz * 1e6)
    return bound / 0.87, bound / 0.75, n * 32 * K


def write_case(prefix, M, K, T, seed, edge=False, order='tile', scatter=False, xpad=0, wscale=0.03,
               emulate=False, binfile=None, orders=()):
    """Files for gputest's kq mode (KERNELS.md section 11): PREFIX.tiles (in0, the B16T tiles),
    PREFIX.x (in1, f32 rows of K, xpad bytes of zeros after each), PREFIX.work (in2, an entry
    per warp), PREFIX.expect (the output [rows][M]: the CPU's bits, 0xDEADBEEF in the rows
    no token has) and PREFIX.txt (the parameters with the FAU list). orders: other work-list
    orders, written as PREFIX.work_ORDER (the same outputs). -> a dict of the parameters."""
    t0 = time.time()
    job = make_job(M, K, T, seed, edge, order, scatter, xpad, wscale)
    t_ref = time.time() - t0
    w16, x, ref, work, want = job['w16'], job['x'], job['ref'], job['work'], job['want']
    if not (tile_rows(b16t_tiles(w16), M, K) == w16).all():
        sys.exit(f'{prefix}: the tiles do not read back')
    if not np.isfinite(ref).all():
        sys.exit(f'{prefix}: the reference has infinities or NaNs')
    n = len(work)
    xb = np.zeros((T, 4 * K + xpad), dtype=np.uint8)
    xb[:, :4 * K] = x.astype(f32).view(np.uint8).reshape(T, -1)
    b16t_tiles(w16).tofile(f'{prefix}.tiles')
    xb.tofile(f'{prefix}.x')
    work.tofile(f'{prefix}.work')
    for o in orders:
        entries(M, K, T, o, job['orows']).tofile(f'{prefix}.work_{o}')
    want.tofile(f'{prefix}.expect')
    u5 = f'0x{(n << 32) | M:016x}'
    t87, t75, lanes = expected(K, n)
    info = dict(M=M, K=K, tokens=T, seed=seed, order=order, out_rows=job['out_rows'], wgs=-(-n // 4), entries=n,
                out_bytes=want.nbytes, in_bytes=M * K * 2 + xb.nbytes + work.nbytes, xstride=4 * K + xpad,
                u5=u5, fma=lanes, t_bound=t87 * 0.87, t_87=t87, t_75=t75,
                fau=f'out,in0,in1,{4 * K + xpad},in2,{u5}')
    if edge:
        info['edge'] = edge_stats(w16, x, ref)
    with open(f'{prefix}.txt', 'w') as f:
        for k, v in info.items():
            f.write(f'{k} {v}\n')
    info['reference_s'] = round(t_ref, 1)
    if emulate:
        code = None
        if binfile:
            meta = ve.read_meta(os.path.splitext(binfile)[0] + '.meta')
            code = (open(binfile, 'rb').read(), meta)
        t0 = time.time()
        got, guard = run_kernel(w16, x, work, job['out_rows'], xpad, code)
        info['emulated'] = bool((got == want).all() and (guard == POISON).all())
        info['emulated_s'] = round(time.time() - t0, 1)
    return info


# ---- the real CPU functions ----------------------------------------------------------------

HARNESS = r"""
// mvb's CPU check: moe_dot4_a16 and moe_dot4_bf16 as aarch64/moe.s has them, on inputs from
// stdin: u64 kind (0: a16, the BF16 row in x0 and 4 f32 rows; 1: bf16, the f32 row in x0 and
// 4 BF16 rows), u64 n, u64 groups, then per group the row of x0 and the 4 rows of x1..x4;
// writes 4 f32 per group to stdout.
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
2:      ldp     x21, x22, [x19]                 // kind, n
        ldr     x23, [x19, #16]                 // groups
        add     x24, x19, #24
        adrp    x25, outb
        add     x25, x25, :lo12:outb
        mov     x26, x25
        lsl     x27, x22, #1                    // BF16 row bytes
        lsl     x28, x22, #2                    // f32 row bytes
3:      cbz     x23, 6f
        mov     x0, x24
        cbnz    x21, 4f
        add     x1, x0, x27                     // a16: BF16 row, then 4 f32 rows
        add     x2, x1, x28
        add     x3, x2, x28
        add     x4, x3, x28
        add     x24, x4, x28
        b       5f
4:      add     x1, x0, x28                     // bf16: f32 row, then 4 BF16 rows
        add     x2, x1, x27
        add     x3, x2, x27
        add     x4, x3, x27
        add     x24, x4, x27
5:      mov     x5, x22
        mov     x6, x26
        mov     x7, #4
        cbnz    x21, 51f
        bl      moe_dot4_a16
        b       52f
51:     bl      moe_dot4_bf16
52:     add     x26, x26, #16
        sub     x23, x23, #1
        b       3b
6:      mov     x0, #1
        mov     x1, x25
        sub     x2, x26, x25
        mov     x8, #64                         // write
        svc     #0
        mov     x0, #0
        mov     x8, #93                         // exit
        svc     #0
        .ltorg
        .equ    BUFSZ, 64 << 20
"""


def moe_functions():
    """The text of moe_dot4, moe_dot4_a16 and moe_dot4_bf16 with their macros, from moe.s."""
    s = open(MOE_S).read()
    a = s.index('// void moe_dot4(const float *a x0')
    b = s.index('// void moe_axpy(')
    text = s[a:b]
    for name in ('moe_dot4_a16:', 'moe_dot4_bf16:', '.macro  DOT4SUM', '.macro  DOT4ACC16'):
        if name not in text:
            sys.exit(f'{MOE_S}: {name} not found between moe_dot4 and moe_axpy')
    return text


def cpu_check(as_, ld, run, K, seed, groups, workdir):
    """The reference against moe_dot4_a16 and moe_dot4_bf16 themselves (typical and edge
    values) -> failures."""
    os.makedirs(workdir, exist_ok=True)
    src = os.path.join(workdir, 'mvb_cpu.s')
    with open(src, 'w') as f:
        f.write(HARNESS + '\n' + moe_functions() +
                '\n        .bss\n        .p2align 4\nbuf:    .skip   BUFSZ\noutb:   .skip   1 << 20\n')
    obj, exe = os.path.join(workdir, 'mvb_cpu.o'), os.path.join(workdir, 'mvb_cpu')
    subprocess.run([as_, '-o', obj, src], check=True)
    subprocess.run([ld, '-static', '-o', exe, obj], check=True)
    fails = 0
    for edge in (False, True):
        M = T = 256                             # every row and token pattern of make_edge, many times
        w16, x = make_case(M, K, T, seed + edge, edge)
        ref = reference(w16, x)
        for kind in (0, 1):
            if kind == 0:                       # a16: row e of W, tokens 4 g .. 4 g + 3
                pick = [(e % M, [(4 * g + j) % T for j in range(4)]) for g, e in enumerate(range(groups))]
                body = b''.join(w16[e].astype('<u2').tobytes() + b''.join(x[t].astype('<f4').tobytes() for t in ts)
                                for e, ts in pick)
                want = np.array([[ref[t, e] for t in ts] for e, ts in pick], dtype=f32)
            else:                               # bf16: token g, rows 4 g .. 4 g + 3
                pick = [(g % T, [(4 * g + j) % M for j in range(4)]) for g in range(groups)]
                body = b''.join(x[t].astype('<f4').tobytes() + b''.join(w16[e].astype('<u2').tobytes() for e in es)
                                for t, es in pick)
                want = np.array([[ref[t, e] for e in es] for t, es in pick], dtype=f32)
            data = np.array([kind, K, groups], dtype='<u8').tobytes() + body
            cmd = ([run] if run else []) + [exe]
            p = subprocess.run(cmd, input=data, capture_output=True, check=True)
            got = np.frombuffer(p.stdout, dtype='<u4').reshape(groups, 4)
            same = got == want.view(np.uint32)
            name = ('moe_dot4_a16' if kind == 0 else 'moe_dot4_bf16') + (' edge' if edge else '')
            if not same.all():
                fails += 1
                bad = np.argwhere(~same)[:4]
                print(f'{name}: {int((~same).sum())} of {same.size} outputs differ from the model, e.g. '
                      f'{[(hex(got[tuple(b)]), hex(want.view(np.uint32)[tuple(b)])) for b in bad]}')
            else:
                print(f'{name}: K {K}, {want.size} outputs ({groups} calls): the model bit-identical to the CPU '
                      f'code{f" ({out_stats(want)})" if edge else ""}')
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--M', type=int, default=64)
    ap.add_argument('--K', type=int, default=2048)
    ap.add_argument('--tokens', type=int, default=6)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--edge', action='store_true', help='edge values instead of typical ones')
    ap.add_argument('--scatter', action='store_true', help='output rows apart from the tokens')
    ap.add_argument('--order', choices=('tile', 'group4'), default='tile')
    ap.add_argument('--xpad', type=int, default=0, help='bytes between x rows (a multiple of 16)')
    ap.add_argument('--wscale', type=float, default=0.03, help='typical weights: their standard deviation')
    ap.add_argument('--write', metavar='PREFIX', help='write the files of a gputest kq case instead')
    ap.add_argument('--orders', default='', help='with --write: other work-list orders, also written')
    ap.add_argument('--emulate', action='store_true', help='with --write: run the kernel in the emulator too')
    ap.add_argument('--bin', help='with --emulate: a built binary (its .meta next to it) instead of mvb.vasm')
    ap.add_argument('--cpu-check', action='store_true', help='the model against moe.s run natively or under QEMU')
    ap.add_argument('--as', dest='as_', default='as')
    ap.add_argument('--ld', default='ld')
    ap.add_argument('--run', default='', help='with --cpu-check: e.g. qemu-aarch64-static')
    ap.add_argument('--groups', type=int, default=256, help='with --cpu-check: calls of each function (4 outputs each)')
    ap.add_argument('--workdir', default=os.path.join(ROOT, 'build', 'valhall-mvb'))
    args = ap.parse_args()
    if args.cpu_check:
        sys.exit(1 if cpu_check(args.as_, args.ld, args.run, args.K, args.seed, args.groups, args.workdir) else 0)
    if args.write:
        info = write_case(args.write, args.M, args.K, args.tokens, args.seed, args.edge, args.order, args.scatter,
                          args.xpad, args.wscale, args.emulate, args.bin, [o for o in args.orders.split(',') if o])
        print(' '.join(f'{k}={v}' for k, v in info.items()))
        return
    sys.exit(1 if check(args.M, args.K, args.tokens, args.seed, args.edge, args.order, args.scatter, args.xpad) else 0)


if __name__ == '__main__':
    main()
