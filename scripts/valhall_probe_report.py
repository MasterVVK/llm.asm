#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Check and summarise the output of a probe shader (aarch64/shaders/probe_*.vasm)
saved from the board with `gputest-arm64 hello SHADER.bin ... stride=48
save=OUT`. Every 48-byte record's checksum is compared with the Python model
of the shader (scripts/valhall_test.py); then the cycle counter gives
per-cycle rates, which do not depend on the GPU's DVFS state:

  python3 -I scripts/valhall_probe_report.py OUT build/shaders/probe_idpadd.meta --u1 20000
  python3 -I scripts/valhall_probe_report.py OUT build/shaders/probe_ls_strided.meta \\
      --u2 0x00001fff00001388 --u3 0x0000008000000480 --wall-us 143674
  python3 -I scripts/valhall_probe_report.py OUT build/shaders/probe_kmix_native.meta \\
      --u2 ... --u3 ... --log gpuwin3.log --step kmix_n_l2

--u1/--u2/--u3 are the uniforms exactly as given to gputest. Source regions
(probe_ls, probe_kmix) must be gputest's input buffer (word i = i, the default
u1).

Time comes from --wall-us or from the step's block in a window log (--log,
--step: from its "== STEP:" line to the next "rc=" line, the last such block).
With repeat=R gputest prints every dispatch as "run K:", and OUT holds what
the last one wrote: the last run is the measurement, the earlier ones only
warm the clock up. Its time is the GPU's own when the timestamps were written
(STORE_STATE of the system timestamp around RUN_COMPUTE: "GPU: X us (T
ticks)"), else "submit to wake-up" (the CPU's view, slightly longer). The
effective clock is the probe's cycle span over that time; for the ALU probes,
whose cycles per run do not depend on the clock, the other runs' times give
their clocks too (the DVFS ramp).

The system timestamp of LD_GCLK (the probes' own timestamp fields) reads 0
under kbase CSF: kbase only starts "the cycle counter and system timestamp
propagation" (GPU_COMMAND CYCLE_COUNT_START) on its job-manager paths, so
those fields are ignored when they do not move.
"""

import argparse
import os
import re
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import valhall_test as vt  # noqa: E402

MODEL = {  # cycles per chain operation per fetch unit at full occupancy (README)
    'fma': 1, 'cvt': 1, 'fma_cvt': 1, 'fma_sfu4': 1, 'fma_sfu2': 2, 'sfu': 4, 'imul': 4,
    'clper': 4, 'clper_fma': 2, 'idpadd': 1,
}


def u64(lo, hi):
    return lo.astype(np.int64) | (hi.astype(np.int64) << 32)


def read_meta(path):
    meta, extra = {}, {}
    for line in open(path):
        k, _, v = line.strip().partition(' ')
        if k == 'meta':
            mk, _, mv = v.partition(' ')
            extra[mk] = mv.strip()
        elif k and not k.startswith('#'):
            meta[k] = v.strip()
    return meta, extra


def runs_from_log(log, step):
    """The runs of STEP's last block in a window log, in order: submit-to-wake-up us, and the
    GPU's us and cycles when its timestamps were written; with the devfreq readings and the
    task increment of Mesa's rule when gputest printed them."""
    lines = open(log).read().split('\n')
    heads = [i for i, line in enumerate(lines) if re.match(r'\d\d:\d\d:\d\d == ' + re.escape(step) + ':', line)]
    if not heads:
        sys.exit(f'step {step} is not in {log}')
    runs, info = {}, {}
    for line in lines[heads[-1] + 1:]:
        if re.match(r'\d\d:\d\d:\d\d (rc=|== )', line):
            break
        m = re.match(r'hello: (?:run (\d+): )?(?:submit to wake-up: (\d+) us|GPU: ([0-9.]+) us \((\d+) ticks\), '
                     r'(\d+) cycles)', line)
        if m:
            run = runs.setdefault(int(m.group(1) or 1), {})
            if m.group(2):
                run['wake_us'] = int(m.group(2))
            elif int(m.group(4)):
                run['gpu_us'], run['cs_cycles'] = float(m.group(3)), int(m.group(5))
            continue
        m = re.match(r'hello: GPU clock \(devfreq\) (before|after): (\S+)', line)
        if m:
            info[m.group(1)] = m.group(2)
        m = re.match(r"hello: task increment by Mesa's rule: (\d+)", line)
        if m:
            info['task'] = int(m.group(1))
    return [runs[k] for k in sorted(runs)], info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('output', help='the saved output buffer (48 bytes per invocation)')
    ap.add_argument('meta', help='NAME.meta written by aarch64/shaders/build.sh')
    ap.add_argument('--u1', type=lambda s: int(s, 0))
    ap.add_argument('--u2', type=lambda s: int(s, 0))
    ap.add_argument('--u3', type=lambda s: int(s, 0))
    ap.add_argument('--cores', type=int, default=4)
    ap.add_argument('--wall-us', type=int)
    ap.add_argument('--log')
    ap.add_argument('--step')
    args = ap.parse_args()

    meta, extra = read_meta(args.meta)
    name = meta['name']
    data = np.fromfile(args.output, dtype=np.uint32)
    n = len(data) // 12
    rec = data[:n * 12].reshape(n, 12)
    print(f'{name}: {n} records')
    bad_gid = np.nonzero(rec[:, 11] != np.arange(n))[0]
    if len(bad_gid):
        print(f'  gid field wrong in {len(bad_gid)} records, first {bad_gid[:5].tolist()}')

    unroll = int(extra.get('unroll', 4))
    chains = int(extra.get('chains', 8))
    if name.startswith('probe_ls') or name.startswith('probe_kmix'):
        it, mask = args.u2 & 0xFFFFFFFF, args.u2 >> 32
    else:
        it = args.u1 & 0xFFFFFFFF
    kind = None
    if name.startswith('probe_idpadd'):
        kind = 'idpadd'

        def exp(g):
            return (8 * it * unroll * 38) & 0xFFFFFFFF
    elif name.startswith('probe_mix'):
        kind = extra['mix']

        def exp(g):
            return vt.probe_mix_expected(kind, it, unroll, chains)
    elif name.startswith('probe_clper'):
        kind = extra['mix']

        def exp(g):
            return vt.probe_clper_expected(kind, it, g % 16, unroll)
    elif name.startswith('probe_ls'):
        step = int(extra['step'])
        lane_stride, warp_stride = args.u3 & 0xFFFFFFFF, args.u3 >> 32
        region = np.arange((mask + 1 + 15 * lane_stride + 8 * step) // 4 + 4, dtype=np.uint64).astype(np.uint32)

        def exp(g):
            return vt.probe_ls_expected(region, step, it, mask, lane_stride, warp_stride, g)
    elif name.startswith('probe_kmix44'):
        act_wrap, act_offset = args.u3 & 0xFFFFFFFF, args.u3 >> 32
        words = max(act_offset + 9216, mask + 1 + 1280) // 4
        raw = np.arange(words, dtype=np.uint64).astype(np.uint32).view(np.uint8)

        def exp(g):
            return vt.probe_kmix44_expected(raw, it, mask, act_wrap, act_offset, g)
    elif name.startswith('probe_kmix'):
        layout = extra['layout']
        lane_stride, act_offset = args.u3 & 0xFFFFFFFF, args.u3 >> 32
        words = (max(act_offset + 9216, mask + 1 + 15 * lane_stride + 1200)) // 4
        raw = np.arange(words, dtype=np.uint64).astype(np.uint32).view(np.uint8)

        def exp(g):
            return vt.probe_kmix_expected(raw, layout, it, mask, lane_stride, act_offset, g)
    else:
        sys.exit(f'unknown probe {name}')
    want = np.array([exp(g) for g in range(n)], dtype=np.uint64)
    bad = np.nonzero(rec[:, 8].astype(np.uint64) != want)[0]
    print(f'  checksums: {"all correct" if not len(bad) else f"{len(bad)} WRONG, first gid {bad[:5].tolist()}"}')

    c0, c1 = u64(rec[:, 0], rec[:, 1]), u64(rec[:, 2], rec[:, 3])
    t0, t1 = u64(rec[:, 4], rec[:, 5]), u64(rec[:, 6], rec[:, 7])
    if not (c1 > c0).all():
        print('  cycle counter NOT running: no per-cycle figures')
        return
    cycles = int(c1.max() - c0.min())
    if (t1 == t0).all():
        ts_note = 'system timestamp not propagated (reads 0)' if not t1.any() else 'system timestamp flat'
    else:
        ts_note = 'system timestamp moves'
    runs, info = runs_from_log(args.log, args.step) if args.log and args.step else ([], {})
    last = runs[-1] if runs else {}
    wall = args.wall_us or last.get('gpu_us') or last.get('wake_us')
    how = '--wall-us' if args.wall_us else 'GPU timestamps' if 'gpu_us' in last else 'submit to wake-up'
    if runs:
        print(f'  {len(runs)} run(s), the last one measured'
              + (f', submit to wake-up {last["wake_us"] / 1e3:.2f} ms' if 'wake_us' in last else '')
              + (f'; devfreq before {info.get("before")} after {info.get("after")}' if 'before' in info else '')
              + (f'; task increment {info["task"]} (Mesa\'s rule)' if 'task' in info else ''))
    print(f'  dispatch: {cycles / 1e6:.2f} M cycles' + (f' in {wall / 1e3:.2f} ms ({how}) -> {cycles / wall:.0f} MHz '
          'effective' if wall else '') + f'; {ts_note}')
    if last.get('cs_cycles'):
        print(f'  CS cycle counter: {last["cs_cycles"] / 1e6:.2f} M cycles -> {last["cs_cycles"] / last["gpu_us"]:.0f} MHz')
    if len(runs) > 1:
        key = 'gpu_us' if all('gpu_us' in r for r in runs) else 'wake_us'
        times = [r.get(key) for r in runs]
        print(f'  run times ({"GPU" if key == "gpu_us" else "submit to wake-up"}), ms: '
              + ' '.join(f'{t / 1e3:.1f}' if t else '?' for t in times))
        if kind is not None and all(times):   # ALU probes: the same cycles in every run
            print('  so the clock per run, MHz: ' + ' '.join(f'{cycles / t:.0f}' for t in times))

    # per warp: lane 0 of every warp; occupancy = sum of warp durations / span, per core
    w = np.arange(0, n, 16)
    dur, wc0, wc1, cores = (c1 - c0)[w], c0[w], c1[w], rec[w, 9]
    occ = []
    for c in sorted(set(cores.tolist())):
        sel = cores == c
        span = int(wc1[sel].max() - wc0[sel].min())
        occ.append(dur[sel].sum() / span)
        print(f'    core_id {c:2d}: {int(sel.sum())} warps, {span / 1e6:.2f} M cycles, '
              f'{occ[-1]:.1f} warps resident on average')
    warps = len(w)
    if kind is not None:
        per_iter = 8 * unroll + 2
        ops = 8 * unroll * it * warps
        per_op = cycles * 4 * args.cores / ops
        print(f'  {per_op:.2f} cycles per operation per fetch unit (model {MODEL[kind]} at full occupancy, '
              f'+2 loop instructions per {8 * unroll}); a warp issues every '
              f'{np.median(dur) / (per_iter * it):.2f} cycles')
        if kind == 'idpadd':
            lane_ops = ops * 16
            print(f'  IDPADD: {lane_ops / cycles / args.cores:.1f} lanes per cycle per core (peak 64) = '
                  f'{lane_ops * 8 / cycles:.0f} int8 ops per cycle = {lane_ops * 8 / cycles:.0f} GOPS at 1 GHz'
                  + (f', {lane_ops * 8 / wall / 1e3:.0f} GOPS in the measured time' if wall else ''))
    elif name.startswith('probe_ls'):
        width = int(extra.get('width', 16))
        loads = 8 * it * warps
        lane_bytes = 16 * width * loads
        print(f'  {loads / cycles / args.cores:.3f} LOAD.i{8 * width} per cycle per core, '
              f'{lane_bytes / cycles / args.cores:.1f} bytes into registers per cycle per core'
              + (f'; {lane_bytes / wall / 1e3:.2f} GB/s in the measured time' if wall else ''))
    else:
        # per iteration and warp: 128 IDPADD either way; bytes loaded and issue cycles of the tile
        loaded, issue = (13 * 256 + 4 * 128, 277) if name.startswith('probe_kmix44') else (24 * 256, 250)
        idp = 128 * 16 * it * warps
        print(f'  IDPADD: {idp / cycles / args.cores:.1f} lanes per cycle per core (peak 64) = '
              f'{idp * 8 / cycles:.0f} int8 ops per cycle = {idp * 8 / cycles:.0f} GOPS at 1 GHz'
              + (f', {idp * 8 / wall / 1e3:.0f} GOPS in the measured time' if wall else '')
              + f'; {loaded * it * warps / cycles / args.cores:.1f} bytes loaded per cycle per core; '
              f'{cycles * 4 * args.cores / (it * warps):.0f} cycles per iteration per fetch unit (issue model {issue})')


if __name__ == '__main__':
    main()
