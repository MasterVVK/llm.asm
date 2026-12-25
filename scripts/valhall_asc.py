#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
The kernel of the half-precision attention's scores (aarch64/shaders/asc.vasm), checked offline:
random keys and queries, every token with blocks of its own out of a union's, the kernel in the
emulator against a NumPy model of the CPU's steps (ah_tiles of aarch64/attnh.s: eight fp16 sums of
fused products, two levels of their additions in fp16, the last one and the scale in fp32), bit for
bit. Nothing may be written outside the scores.

  python3 -I scripts/valhall_asc.py [--tokens 2] [--blocks 20] [--seed 1]
"""

import argparse
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import valhall_asm as va  # noqa: E402
import valhall_emu as ve  # noqa: E402

KERNEL = os.path.join(os.path.dirname(HERE), 'aarch64', 'shaders', 'asc.vasm')
f16, f32 = np.float16, np.float32
KV, HEADS, D = 2, 8, 256            # heads of K, query heads of one, values of a row
SCALE = f32(0.0625)
# valhall_test.py's cases: (tokens, most blocks of a token, seed)
TEST_CASES = [(1, 1, 1), (2, 17, 2)]


def lines(x):
    """Every 64-byte line transposed as 4 x 4 pairs of fp16 (st4 of four vectors)."""
    y = np.ascontiguousarray(x).reshape(-1).view(np.uint32).reshape(-1, 4, 4)
    return np.ascontiguousarray(y.transpose(0, 2, 1)).reshape(-1)


def make_job(tokens, blocks, seed):
    """A group's inputs: k [KV][blocks of the union][4][D], per token its blocks (indices into the
    union, ascending), q [token][KV][HEADS][D]."""
    rng = np.random.default_rng(seed)
    union = blocks + blocks // 2 + 1
    k = (rng.standard_normal((KV, union, 4, D)) * np.exp(rng.normal(0, 1, (KV, union, 4, 1)))).astype(f16)
    q = (rng.standard_normal((tokens, KV, HEADS, D)) * np.exp(rng.normal(0, 1, (tokens, KV, HEADS, 1)))).astype(f16)
    for x in (k, q):
        x.reshape(-1)[rng.integers(0, x.size, x.size // 50)] = f16(3e-6)      # subnormals
        x.reshape(-1)[rng.integers(0, x.size, x.size // 50)] = f16(-0.0)
    own = [np.sort(rng.choice(union, blocks if t == 0 else int(rng.integers(max(1, blocks - 9), blocks + 1)), replace=False))
           for t in range(tokens)]
    return {'k': k, 'q': q, 'own': own}


def model(job, t):
    """ah_tiles for token t -> [4 quads][own row][4 heads] fp32."""
    k, own = job['k'][:, job['own'][t]], job['own'][t]                         # [KV][block][4][D]
    n = 4 * len(own)
    k = k.reshape(KV, n, 1, D // 8, 8)
    q = job['q'][t].reshape(KV, 1, HEADS, D // 8, 8)
    acc = np.zeros((KV, n, HEADS, 8), dtype=f16)
    for s in range(D // 8):
        acc = ve.fma16(np.broadcast_to(k[..., s, :], acc.shape), np.broadcast_to(q[..., s, :], acc.shape), acc)
    a = acc[..., 0::2] + acc[..., 1::2]
    b = a[..., 0::2] + a[..., 1::2]
    x = (b[..., 0].astype(f32) + b[..., 1].astype(f32)) * SCALE               # [KV][row][HEADS]
    return x.reshape(KV, n, 2, 4).transpose(0, 2, 1, 3).reshape(2 * KV, n, 4)


def check(tokens, blocks, seed, code=None, verbose=True):
    """Random inputs through the kernel and the model -> failures."""
    job = make_job(tokens, blocks, seed)
    rng = np.random.default_rng(seed + 1000)
    if code is None:
        prog = va.assemble_file(KERNEL, {}, 'asc')
        code = (prog.code(), {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'})
    mem, guard = ve.Memory(), 4096
    union = job['k'].shape[1]
    head = 3 * union                                                         # units of 2 KiB from one head of K to the next
    place = np.sort(rng.permutation(head)[:union])                           # the same place in both heads
    base = mem.alloc(2048 * KV * head + 2048, align=2048, fill=0xFF)         # (NaNs in the blocks nobody has)
    for g in range(KV):
        for b in range(union):
            mem.write(base + 2048 * (g * head + int(place[b])), lines(job['k'][g, b]).view(np.uint8))
    ls = 8 * ((blocks + 15) // 16 * 16) + 128
    lists = mem.alloc(tokens * ls, fill=0xFF)
    qs = mem.alloc(tokens * 2 * HEADS * D * 2)
    mem.write(qs, lines(job['q']).view(np.uint8))
    for t, own in enumerate(job['own']):
        n = (len(own) + 15) // 16 * 16
        i = np.minimum(np.arange(n), len(own) - 1)
        e = np.stack([place[own[i]].astype(np.uint32), i.astype(np.uint32)], axis=1)
        e[n - 16:, 1] |= np.uint32(1 << 31)
        mem.write(lists + t * ls, e.reshape(-1).view(np.uint8))
    quad = 64 * blocks + 64                                                  # a quad's scores, some room between
    step = 2 * KV * quad + 192
    size = tokens * step
    out = mem.alloc(size + 2 * guard)
    mem.fill_u32(out, np.full((size + 2 * guard) // 4, 0xDEADBEEF, dtype=np.uint32))
    fau = [out + guard, base, lists, qs, ls | head << 32, step | quad << 32,
           0x3C003C00 | int(np.frombuffer(SCALE.tobytes(), np.uint32)[0]) << 32, 7 | 1 << 32]
    ve.emulator_for(*code).run((2 * tokens, 1, 1), fau, mem)
    got = mem.u32(out, (size + 2 * guard) // 4)
    want = np.full(got.size, 0xDEADBEEF, dtype=np.uint32)
    for t, own in enumerate(job['own']):
        x = model(job, t)
        for q in range(2 * KV):
            o = (guard + t * step + q * quad) // 4
            want[o:o + 16 * len(own)] = x[q].reshape(-1).view(np.uint32)
    fails = 0
    if not np.array_equal(got, want):
        fails, bad = 1, np.flatnonzero(got != want)
        o = 4 * int(bad[0]) - guard
        print(f'asc: {bad.size} words differ, the first at byte {o}: token {o // step}, quad {o % step // quad}, row '
              f'{o % step % quad // 16}, head {o % 16 // 4}: {int(got[bad[0]]):#010x} vs {int(want[bad[0]]):#010x}')
    if verbose:
        n = sum(len(o) for o in job['own'])
        print(f'asc: {tokens} tokens, {n} blocks of {union}: kernel vs model {"identical" if not fails else "FAILED"}')
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tokens', type=int, default=2)
    ap.add_argument('--blocks', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    sys.exit(1 if check(args.tokens, args.blocks, args.seed) else 0)


if __name__ == '__main__':
    main()
