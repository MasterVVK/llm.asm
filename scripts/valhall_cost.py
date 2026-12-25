#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
What the kernels of aarch64/shaders/shaders.txt ask of a core of the Mali-G610: each runs a
small job of its usual shape in the emulator, and its counts give a core's cycles per unit of
work for
  - issue: 4 instructions a cycle (a 64-bit add counts twice);
  - the SFU: a quarter rate, a cycle of a core per warp and instruction;
  - loads and stores: the load/store unit takes a warp's lanes a quad (4 lanes) at a time and
    one line of 64 bytes a cycle, so a message costs the lines each quad touches, added up: 4
    cycles a warp at best, 16 when every lane has a line of its own. The column before it is
    the older model, the lines of the whole warp, at least 4: the two part where the quads of a
    warp read the same lines, but each quad several.
The largest of them bounds the rate (the board reached 75-90 % of it where memory did not).

  python3 -I scripts/valhall_cost.py [NAME ...]      a table, "*" marks kernels with messages
                                                     that spread a quad over several lines
"""
import argparse
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import valhall_asm as va                                                    # noqa: E402
import valhall_emu as ve                                                    # noqa: E402
import valhall_test as vt                                                   # noqa: E402


def jobs(name, src, d):
    """A shader's jobs: (what, the unit of work, units in the job, the function that runs it)."""
    prog = va.assemble_file(src, d, name)
    code = (prog.code(), {'regs': str(prog.reg_mode), 'preload_mask': hex(prog.preload_mask()),
                          'wg_size': ' '.join(map(str, prog.wg_size))})
    scatter = d.get('OUT') == 'scatter'
    if name.startswith('mm_'):
        import valhall_qk as vq
        return [('4 slots', '64 rows x 32 k x 4 slots', d['K'] // 32,
                 lambda: vq.check(d['TYPE'], 64, d['K'], [4], 1, verbose=False, scatter=scatter))]
    if name.startswith('dq'):
        import valhall_dq as vdq
        return [(f'{n} slots', f'{rows} rows x 64 k x {n} slots', 64 // rows * d['K'] // 64,
                 lambda n=n: vdq.check(d['TYPE'], 64, d['K'], [n], 1, scatter=scatter, verbose=False,
                                       touch=d.get('TOUCH', 1)))
                for n, rows in ((8, 16), (4, 32))]
    if name.startswith('swq8'):
        import valhall_swq8 as vs
        n = 4 if d.get('ROWS', 'grouped') == 'grouped' else 8
        return [('E 512', '4 slots', n // 4, lambda: vs.check(d['E'], n, 1, False, d.get('ROWS', 'grouped')))]
    if name.startswith('xq8'):
        import valhall_xq8 as vx
        return [('K 2048', '8 slots', 1, lambda: vx.check(d['K'], 8, 8, 1, verbose=False))]
    if name.startswith('avl'):
        import valhall_avl as vl
        return [('40 blocks', 'a warp and block', 8 * 40, lambda: vl.check(1, 40, 1, code=code, verbose=False))]
    if name.startswith('asc'):
        import valhall_asc as vc
        return [('16 blocks', 'a warp and 4 blocks', 8, lambda: vc.check(1, 16, 1, code=code, verbose=False))]
    if name.startswith('mvb'):
        import valhall_mvb as vm
        return [('K 2048', '32 rows x 16 k', 4 * d['K'] // 16, lambda: vm.check(32, d['K'], 4, 1, code=code, verbose=False))]
    if name.startswith('aqk'):
        import valhall_aqk as vk
        n = len(vk.make_job(2, 5, 4, 1, d['D'], 1)['info'])
        return [(f'D {d["D"]}', '32 scores', n, lambda: vk.check(2, 5, 4, 1, d['D'], 1, code=code, verbose=False))]
    if name.startswith('dnh'):
        import valhall_dnh as vd
        return [('16 tokens', 'a warp and token', 4 * 16,
                 lambda: vd.check(16, 1, 1, False, 0, d['VARIANT'], code=code, wgs=(3,), verbose=False))]

    def probe(iterations):          # valhall_test.py's own case of the probe, 2 workgroups
        saved = vt.shader_variants, vt.PROBE_ITERATIONS
        vt.shader_variants, vt.PROBE_ITERATIONS = (lambda: [(name, src, d)]), iterations
        try:
            r = vt.Results()
            vt.test_shaders(r)
            return max(0, r.fail - 1)                       # one variant alone fails the list's length
        finally:
            vt.shader_variants, vt.PROBE_ITERATIONS = saved
    warps = 2 * prog.wg_size[0] // 16
    return [('the loop', 'a warp and iteration', 2 * warps, lambda: probe(3) + probe(5))]


def counts(e):
    return [*e.ls.values(), e.issue, e.counts['sfu']]


def row(name, what, unit, units, run):
    ve.Emulator.made = []
    with contextlib.redirect_stdout(io.StringIO()) as said:
        failed = run()
    made, ve.Emulator.made = ve.Emulator.made, None
    if failed or len(made) not in (1, 2):
        raise SystemExit(f'{name}: {len(made)} runs, {failed} failures {said.getvalue()}')
    n = [b - a for a, b in zip(counts(made[0]) if made[1:] else [0] * 7, counts(made[-1]))]
    ls = {k: v / units for k, v in zip(made[-1].ls, n)}
    issue, sfu = n[5] / 4 / units, n[6] / units
    bounds = {'issue': issue, 'SFU': sfu, 'LS': ls['quads']}
    most = max(bounds, key=bounds.get)
    print(f'{name:22} {what:9} {unit:26} {ls["load"]:6.2f} {ls["store"]:6.2f} {ls["wide"]:6.2f}{"*" if ls["wide"] else " "}'
          f'{ls["warp"]:8.1f} {ls["quads"]:8.1f} {issue:8.1f} {sfu:8.1f}   {bounds[most]:7.1f} {most}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('names', nargs='*', help='shader variants (default: all but hello)')
    args = ap.parse_args()
    known = vt.shader_variants()
    bad = set(args.names) - {n for n, _, _ in known}
    if bad:
        ap.error(f'not in shaders.txt: {" ".join(sorted(bad))}')
    print(f'{"":59} {"messages per unit":>20} {"cycles of a core per unit":>36}')
    print(f'{"kernel":22} {"job":9} {"unit of work":26} {"loads":>6} {"stores":>6} {"wide":>6} {"LS, warp":>8} '
          f'{"LS, quad":>8} {"issue":>8} {"SFU":>8}   {"bound":>7}')
    for name, src, d in known:
        if name == 'hello' or args.names and name not in args.names:
            continue
        for what, unit, units, run in jobs(name, src, d):
            row(name, what, unit, units, run)


if __name__ == '__main__':
    main()
