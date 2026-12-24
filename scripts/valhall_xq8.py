#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
The kernel that gathers the prompt's quantized rows for mm_dq in Q4_K (aarch64/shaders/xq8.vasm),
checked offline: random rows of a number of tokens, a table of slots that names some of them more
than once, the kernel in the emulator against valhall_dq.split_rows (the bytes of gx_split8)
byte for byte; nothing may be written outside the groups.

  python3 -I scripts/valhall_xq8.py [--K 2048] [--slots 32] [--tokens 50] [--seed 1]
"""

import argparse
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import valhall_asm as va  # noqa: E402
import valhall_dq as vdq  # noqa: E402
import valhall_emu as ve  # noqa: E402

KERNEL = os.path.join(os.path.dirname(HERE), 'aarch64', 'shaders', 'xq8.vasm')
f32 = np.float32
# valhall_test.py's cases: (K or None for the variant's own, slots, tokens, seed)
TEST_CASES = [(None, 8, 3, 1), (None, 32, 50, 2), (256, 24, 5, 3)]


def workgroups(slots, K):
    """Workgroups of 64 threads: K / 32 threads a slot."""
    return slots * (K // 32) // 64


def check(K, slots, tokens, seed, verbose=True):
    """Random rows through the kernel and split_rows -> failures."""
    rng = np.random.default_rng(seed)
    xq = rng.integers(-127, 128, (tokens, K), dtype=np.int8)
    xs = rng.standard_normal((tokens, K // 32)).astype(f32)
    xf = rng.standard_normal((tokens, K // 32)).astype(f32)
    rows = np.concatenate([xq.view(np.uint8), xs.view(np.uint8), xf.view(np.uint8)], axis=1)
    assert rows.shape == (tokens, 5 * K // 4)
    table = rng.integers(0, tokens, slots, dtype=np.uint32)
    table[-1] = tokens - 1
    want = vdq.split_rows('q4k', xq[table], xs[table], xf[table])
    prog = va.assemble_file(KERNEL, {'K': K}, 'xq8')
    meta = {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'}
    mem, guard = ve.Memory(), 4096
    inp, out, tab = mem.alloc(rows.nbytes), mem.alloc(want.nbytes + 2 * guard), mem.alloc(table.nbytes)
    mem.write(inp, rows.reshape(-1))
    mem.fill_u32(out, np.full((want.nbytes + 2 * guard) // 4, 0xDEADBEEF, dtype=np.uint32))
    mem.write(tab, table.view(np.uint8))
    ve.emulator_for(prog.code(), meta).run((workgroups(slots, K), 1, 1), [inp, out + guard, tab], mem)
    all_ = mem.u32(out, (want.nbytes + 2 * guard) // 4)
    got, g = all_[guard // 4:-guard // 4], guard // 4
    fails = 0
    if not np.array_equal(got, want.view(np.uint32)):
        fails += 1
        bad = np.flatnonzero(got != want.view(np.uint32))
        print(f'xq8: {bad.size} of {got.size} words differ, the first at byte {4 * int(bad[0])}: '
              f'{int(got[bad[0]]):#010x} vs {int(want.view(np.uint32)[bad[0]]):#010x}')
    if not (np.all(all_[:g] == 0xDEADBEEF) and np.all(all_[-g:] == 0xDEADBEEF)):
        fails += 1
        print('xq8: writes outside its groups')
    if verbose:
        print(f'xq8: K {K}, {slots} slots of {tokens} tokens: kernel vs split_rows '
              f'{"identical" if not fails else "FAILED"}')
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--K', type=int, default=2048)
    ap.add_argument('--slots', type=int, default=32, help='a multiple of 8')
    ap.add_argument('--tokens', type=int, default=50)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    sys.exit(1 if check(args.K, args.slots, args.tokens, args.seed) else 0)


if __name__ == '__main__':
    main()
