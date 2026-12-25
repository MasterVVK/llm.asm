#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
The kernel of the half-precision attention's sums over V (aarch64/shaders/avl.vasm), checked
offline: random weights, values, flags and norms, every token with blocks of its own out of a
union's, the kernel in the emulator against a NumPy model of the CPU's steps (ah_vals and ah_last
of aarch64/attnh.s: fp16 multiply-adds in the order of the rows, a head's sum into fp32 after a
block with its flag), bit for bit. Nothing may be written outside the outputs.

  python3 -I scripts/valhall_avl.py [--tokens 2] [--blocks 40] [--seed 1]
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

KERNEL = os.path.join(os.path.dirname(HERE), 'aarch64', 'shaders', 'avl.vasm')
f16, f32 = np.float16, np.float32
QUADS, HEADS, D = 4, 4, 256         # quads of query heads, heads of one, outputs of a head
KV = 2                              # heads of V: quads 0, 1 and quads 2, 3
LAST = 1 << 27
# valhall_test.py's cases: (tokens, most blocks of a token, seed)
TEST_CASES = [(1, 1, 1), (2, 19, 2), (1, 33, 3)]


def make_job(tokens, blocks, seed):
    """A group's inputs: v [KV][blocks of the union][4][D], per token its blocks (indices into the
    union, ascending), w [token][quad][own row][head], the flags [token][quad][own block], norms."""
    rng = np.random.default_rng(seed)
    union = blocks + blocks // 2 + 1
    v = (rng.standard_normal((KV, union, 4, D)) * np.exp(rng.normal(0, 1.5, (KV, union, 4, 1)))).astype(f16)
    v.reshape(-1)[rng.integers(0, v.size, v.size // 50)] = f16(3e-6)          # subnormals
    v.reshape(-1)[rng.integers(0, v.size, v.size // 50)] = f16(-0.0)
    own, w, flags = [], [], []
    for t in range(tokens):
        n = blocks if t == 0 else int(rng.integers(max(1, blocks - 3), blocks + 1))
        own.append(np.sort(rng.choice(union, n, replace=False)))
        x = np.exp(rng.normal(-9, 3, (QUADS, 4 * n, HEADS)))                 # some below fp16's normals
        x = (x / x.sum(axis=1, keepdims=True)).astype(f16)
        x[:, 4 * n - 4 + int(rng.integers(1, 5)):] = 0                       # rows past the token's
        w.append(x)
        heavy = x.astype(np.float64).reshape(QUADS, n, 4, HEADS).sum(axis=2) > 1 / 64
        heavy[:, 31::32] = True
        flags.append((heavy << np.arange(HEADS)).sum(axis=2).astype(np.uint32))
    return {'v': v, 'own': own, 'w': w, 'flags': flags, 'norm': rng.uniform(0.9, 1.1, (tokens, QUADS, HEADS)).astype(f32)}


def model(job):
    """ah_vals, ah_last -> [token][16 heads][D] fp32."""
    out = np.zeros((len(job['own']), QUADS * HEADS, D), dtype=f32)
    for t, own in enumerate(job['own']):
        for q in range(QUADS):
            acc, total = np.zeros((HEADS, D), dtype=f16), np.zeros((HEADS, D), dtype=f32)
            for i, b in enumerate(own):
                for r in range(4):
                    acc = ve.fma16(job['w'][t][q][4 * i + r][:, None], job['v'][q // (QUADS // KV)][b][r][None, :], acc)
                for h in range(HEADS):
                    if job['flags'][t][q][i] >> h & 1:
                        total[h] = total[h] + acc[h].astype(f32)
                        acc[h] = 0
            out[t, q * HEADS:(q + 1) * HEADS] = (total + acc.astype(f32)) * job['norm'][t][q][:, None]
    return out


def check(tokens, blocks, seed, code=None, verbose=True):
    """Random inputs through the kernel and the model -> failures."""
    job = make_job(tokens, blocks, seed)
    rng = np.random.default_rng(seed + 1000)
    if code is None:
        prog = va.assemble_file(KERNEL, {}, 'avl')
        code = (prog.code(), {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'})
    mem, guard = ve.Memory(), 4096
    union = job['v'].shape[1]
    # the values: 2 KiB a block, the two heads' anywhere from vbase on, a piece of the union here and one there
    place = rng.permutation(2 * KV * union)[:KV * union].reshape(KV, union)
    base = mem.alloc(2048 * 2 * KV * union + 2048, align=2048, fill=0xFF)     # (NaNs in the blocks nobody has)
    for g in range(KV):
        for b in range(union):
            mem.write(base + 2048 * int(place[g, b]), job['v'][g, b].reshape(-1).view(np.uint8))
    vbase = base - 2048 * 5
    qs = (8 * 4 * blocks + 511) // 512 * 512
    ts = QUADS * qs + 512
    wts, lists = mem.alloc(tokens * ts, fill=0xFF), mem.alloc(tokens * ts // 8, fill=0xFF)
    norm = mem.alloc(64 * tokens)
    mem.write(norm, job['norm'].reshape(-1).view(np.uint8))
    for t in range(tokens):
        for q in range(QUADS):
            mem.write(wts + t * ts + q * qs, job['w'][t][q].reshape(-1).view(np.uint8))
            e = place[q // (QUADS // KV)][job['own'][t]].astype(np.uint32) + 5 | job['flags'][t][q] << np.uint32(28)
            e[-1] |= LAST
            mem.write(lists + (t * ts + q * qs) // 8, e.astype(np.uint32).view(np.uint8))
    size = tokens * QUADS * HEADS * D * 4
    out = mem.alloc(size + 2 * guard)
    mem.fill_u32(out, np.full((size + 2 * guard) // 4, 0xDEADBEEF, dtype=np.uint32))
    ve.emulator_for(*code).run((2 * tokens, 1, 1), [out + guard, vbase, wts, lists, norm, ts | qs << 32, 15 | 1 << 32, 32], mem)
    everything = mem.u32(out, (size + 2 * guard) // 4)
    got, g = everything[guard // 4:-guard // 4], guard // 4
    want, fails = model(job).reshape(-1).view(np.uint32), 0
    if not np.array_equal(got, want):
        fails += 1
        bad = np.flatnonzero(got != want)
        t, h, d = np.unravel_index(bad[0], (tokens, QUADS * HEADS, D))
        print(f'avl: {bad.size} of {got.size} outputs differ, the first: token {t}, head {h}, output {d}: '
              f'{int(got[bad[0]]):#010x} vs {int(want[bad[0]]):#010x}')
    if not (np.all(everything[:g] == 0xDEADBEEF) and np.all(everything[-g:] == 0xDEADBEEF)):
        fails += 1
        print('avl: writes outside the outputs')
    if verbose:
        n = sum(len(o) for o in job['own'])
        f = sum(int(bin(int(x)).count('1')) for a in job['flags'] for x in a.reshape(-1))
        print(f'avl: {tokens} tokens, {n} blocks of {union}, {f} flags: kernel vs model {"identical" if not fails else "FAILED"}')
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tokens', type=int, default=2)
    ap.add_argument('--blocks', type=int, default=40)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    sys.exit(1 if check(args.tokens, args.blocks, args.seed) else 0)


if __name__ == '__main__':
    main()
