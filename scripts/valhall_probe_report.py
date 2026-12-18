#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Check and summarise the output of a probe shader (aarch64/shaders/probe_*.vasm)
saved from the board, e.g. with `gputest-arm64 hello SHADER.bin ... stride=48
save=OUT`: every 48-byte record's checksum is compared with the Python model of
the shader (scripts/valhall_test.py), then the clocks give the rates that the
plan's model predicts (aarch64/shaders/README.md, "The probe record").

  python3 -I scripts/valhall_probe_report.py OUT probe_idpadd --iterations 100000
  python3 -I scripts/valhall_probe_report.py OUT probe_mix_fma_sfu2 --iterations 50000
  python3 -I scripts/valhall_probe_report.py OUT probe_ls_strided --iterations 400 \\
      --mask 0x1fff --lane-stride 1152 --warp-stride 128

For probe_ls the source region must be gputest's input buffer (word i = i, the
default u1) unless --no-region-check is given.
"""

import argparse
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import valhall_test as vt  # noqa: E402

MODEL = {  # cycles per chain operation per fetch unit (README)
    'probe_mix_fma': 1, 'probe_mix_cvt': 1, 'probe_mix_fma_cvt': 1, 'probe_mix_fma_sfu4': 1,
    'probe_mix_fma_sfu2': 2, 'probe_mix_sfu': 4, 'probe_mix_imul': 4,
    'probe_clper': 4, 'probe_clper_fma': 2, 'probe_idpadd': 1,
}


def u64(lo, hi):
    return lo.astype(np.uint64) | (hi.astype(np.uint64) << np.uint64(32))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('output', help='the saved output buffer (48 bytes per invocation)')
    ap.add_argument('shader', help='variant name from aarch64/shaders/shaders.txt')
    ap.add_argument('--iterations', type=int, required=True)
    ap.add_argument('--cores', type=int, default=4)
    ap.add_argument('--ts-hz', type=float, default=24e6,
                    help='system timestamp frequency (from the GPU properties; 24 MHz assumed)')
    ap.add_argument('--mask', type=lambda s: int(s, 0), help='probe_ls: footprint - 1')
    ap.add_argument('--lane-stride', type=lambda s: int(s, 0))
    ap.add_argument('--warp-stride', type=lambda s: int(s, 0))
    ap.add_argument('--no-region-check', action='store_true')
    args = ap.parse_args()

    data = np.fromfile(args.output, dtype=np.uint32)
    n = len(data) // 12
    rec = data[:n * 12].reshape(n, 12)
    print(f'{args.shader}: {n} records')
    bad_gid = np.nonzero(rec[:, 11] != np.arange(n))[0]
    if len(bad_gid):
        print(f'  gid field wrong in {len(bad_gid)} records, first {bad_gid[:5].tolist()}')

    name, it = args.shader, args.iterations
    if name == 'probe_idpadd':
        def exp(g):
            return (8 * it * 4 * 38) & 0xFFFFFFFF
    elif name.startswith('probe_mix_'):
        def exp(g):
            return vt.probe_mix_expected(name[len('probe_mix_'):], it)
    elif name.startswith('probe_clper'):
        def exp(g):
            return vt.probe_clper_expected('clper_fma' if name.endswith('_fma') else 'clper', it, g % 16)
    elif name.startswith('probe_ls_'):
        mode = name[len('probe_ls_'):]
        step = 256 if mode == 'coalesced' else 16
        if None in (args.mask, args.lane_stride, args.warp_stride):
            sys.exit('probe_ls needs --mask, --lane-stride and --warp-stride')
        size = args.mask + 1 + 15 * args.lane_stride + 8 * step
        region = np.arange(size // 4 + 4, dtype=np.uint64).astype(np.uint32)   # gputest input: word i = i

        def exp(g):
            return vt.probe_ls_expected(region, step, it, args.mask, args.lane_stride, args.warp_stride, g)
    else:
        sys.exit(f'unknown probe {name}')
    if name.startswith('probe_ls_') and args.no_region_check:
        print('  checksums not checked (--no-region-check)')
    else:
        want = np.array([exp(g) for g in range(n)], dtype=np.uint64)
        bad = np.nonzero(rec[:, 8].astype(np.uint64) != want)[0]
        print(f'  checksums: {"all correct" if not len(bad) else f"{len(bad)} WRONG, first gid {bad[:5].tolist()}"}')

    c0, c1 = u64(rec[:, 0], rec[:, 1]), u64(rec[:, 2], rec[:, 3])
    t0, t1 = u64(rec[:, 4], rec[:, 5]), u64(rec[:, 6], rec[:, 7])
    cores = rec[:, 9]
    running = bool((c1 > c0).all())
    cycles = int(c1.max() - c0.min()) if running else 0
    seconds = int(t1.max() - t0.min()) / args.ts_hz
    print(f'  cycle counter {"running" if running else "NOT running (use the timestamps)"}; '
          f'dispatch: {cycles} cycles, {seconds * 1e3:.3f} ms by the timestamp'
          + (f', {cycles / seconds / 1e6:.0f} MHz' if running and seconds > 0 else ''))
    for c in sorted(set(cores.tolist())):
        sel = cores == c
        cc = int(c1[sel].max() - c0[sel].min()) if running else 0
        print(f'    core_id {c}: {int(sel.sum())} invocations, {cc} cycles')
    warps = n // 16
    if name.startswith('probe_ls_'):
        nbytes = 128 * it * n
        print(f'  {nbytes} bytes loaded: {nbytes / seconds / 1e9:.2f} GB/s'
              + (f', {nbytes / cycles / args.cores:.1f} bytes per cycle per core' if running else ''))
    else:
        ops = 32 * it * warps                 # warp-level chain operations
        if name == 'probe_idpadd':
            lane_ops = ops * 16
            print(f'  IDPADD: {lane_ops / seconds / 1e9:.1f} G per s = {lane_ops * 8 / seconds / 1e9:.0f} int8 GOPS'
                  + (f'; {lane_ops / cycles / args.cores:.1f} per cycle per core (model 64)' if running else ''))
        if running:
            per_op = cycles * 4 * args.cores / ops
            print(f'  {per_op:.2f} cycles per operation per fetch unit (model {MODEL[name]}, '
                  f'+2 loop instructions per 32 operations)')


if __name__ == '__main__':
    main()
