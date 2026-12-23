#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
The SwiGLU-and-quantization kernel of aarch64/shaders/KERNELS.md section 12
(aarch64/shaders/swq8.vasm), checked offline:

  - silu_mul_cpu: aarch64/math.s silu_mul step by step (its EXP steps, the select,
    the IEEE division), bit for bit;
  - reference: silu_mul_cpu then quantize_core (valhall_qk.quantize_x) per slot, into
    the grouped rows that mm_q*_dn reads (valhall_qk.group_rows), or with --rows q4k or
    q5k into mm_dq's (valhall_dq.split_rows, the bytes of gx_split);
  - the kernel run in the emulator on mm_q4k_gu-shaped outputs, compared with the
    reference byte for byte;
  - with --write, the files of a case for gputest's kq mode (KERNELS.md section 11);
  - with --cost, what a group of 4 slots takes, for every form: the instructions by unit
    from the listing, the lines of 64 bytes from the addresses of a run.

  python3 -I scripts/valhall_swq8.py [--rows grouped|q4k|q5k] [--E 512] [--slots 8] [--seed 1]
      [--write PREFIX [--gu FILE] [--emulate] | --cost]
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
import valhall_qk as vq  # noqa: E402

KERNEL = os.path.join(os.path.dirname(HERE), 'aarch64', 'shaders', 'swq8.vasm')
f32 = np.float32
# expf_consts of aarch64/math.s
EXP_LO, EXP_HI, LOG2E = f32(-87.3365447504000), f32(88.3762626647949), f32(1.4426950408889634)
LN2_HI, LN2_LO = f32(0.693359375), f32(-0.000212194440)
C6, C5, C4, C3, C2 = (f32(0.0013888889225199819), f32(0.008333333767950535), f32(0.0416666679084301),
                      f32(0.1666666716337204), f32(0.5))
INV127 = f32(0.007874015748031496)       # q8_consts of aarch64/matmul.s
ROWS = ('grouped', 'q4k', 'q5k')         # -DROWS: mm_q*_dn's rows, mm_dq's for a Q4_K or a Q5_K down
# valhall_test.py's cases per form: (E or None for the variant's own, slots, seed); with E 256
# and 12 slots half a workgroup, with E 768 a quarter of the threads are past the end
TEST_CASES = {'grouped': [(None, 8, 1)]}
TEST_CASES['q4k'] = TEST_CASES['q5k'] = [(None, 8, 1), (256, 12, 2), (768, 4, 3)]


def bits(x):
    return int(np.asarray(x, f32).view(np.uint32))


def threads_per_slot(E):
    """E/32 rounded up to a power of two: the kernel's threads per slot."""
    return 1 << (E // 32 - 1).bit_length()


def fau(slots):
    """The kernel's uniforms u2-u15 (KERNELS.md section 12): u2.w0 = slots, then the constants."""
    def pair(lo, hi):
        return (lo & 0xFFFFFFFF) | ((hi & 0xFFFFFFFF) << 32)
    return [slots, pair(bits(-EXP_LO), bits(LOG2E)), pair(bits(LN2_HI), bits(LN2_LO)), pair(bits(C6), bits(C5)),
            pair(bits(C4), bits(C3)), pair(bits(f32(8 / 17)), bits(f32(24 / 17))), pair(bits(C2), bits(INV127)),
            pair(bits(f32(127)), bits(f32(2.0 ** 100))), pair(bits(f32(2.0 ** -100)), 0x0D800000),
            pair(0xFF, 0x7F800000), pair(0x007FFFFF, 0), pair(127, -127), pair(0xFF00, 0xFF0000),
            pair(0x3FFFFFFF, 0x3F000001)]


def workgroups(slots, E):
    return -(-slots * threads_per_slot(E) // 64)


def silu_mul_cpu(g, u):
    """silu_mul: e = exp(-|x|) by EXP1 (clamp, k = frintn(a log2e), r = a - k ln2_hi - k ln2_lo
    fused, the degree-6 polynomial in fmla, 2^k), num = x < 0 ? e : 1, (num x) / (1 + e) * up."""
    fma, one = ve.fma32, f32(1)
    with np.errstate(all='ignore'):
        a = -np.abs(g)
        m = a >= EXP_LO
        a = np.minimum(np.maximum(a, EXP_LO), EXP_HI)
        k = np.rint(vq.fmul32(a, LOG2E))
        ki = k.astype(np.int32)
        a = fma(-k, LN2_HI, a)
        a = fma(-k, LN2_LO, a)
        p = fma(C6, a, C5)
        q = fma(p, a, C4)
        p = fma(q, a, C3)
        q = fma(p, a, C2)
        p = fma(q, a, one)
        q = fma(p, a, one)
        e = vq.fmul32(q, ((ki + 127) << 23).astype(np.uint32).view(f32))
        e = np.where(m, e, f32(0)).astype(f32)
        num = np.where(g < 0, e, one).astype(f32)
        t = vq.fmul32(num, g)
        return vq.fmul32((t / (e + one)).astype(f32), u)


def reference(gu, E, rows='grouped'):
    """mm_q4k_gu's outputs [slots][2E] (gate, then up) -> the rows that down reads."""
    sw = silu_mul_cpu(gu[:, :E].astype(f32), gu[:, E:].astype(f32))
    xq, xs, xf = vq.quantize_x(sw)
    return vq.group_rows(xq, xs, xf) if rows == 'grouped' else vdq.split_rows(rows, xq, xs, xf)


class Messages(ve.Emulator):
    """The emulator, noting of every message: the warp, load or store, its 64-byte lines."""
    log = None

    def _mem_hazard(self, w, op, kind, ranges, mask):
        if self.log is not None:
            self.log.append(((w.wg, w.index), kind, {a >> 6 for lo, hi in ranges for a in (lo, hi - 1)}))
        super()._mem_hazard(w, op, kind, ranges, mask)


def run_kernel(gu, E, rows='grouped', log=None):
    """The kernel in the emulator on mm_q4k_gu's outputs [slots][2E] -> the rows. Both buffers
    have their exact size: a load or a store past an end stops the run."""
    prog = va.assemble_file(KERNEL, {'E': E, 'ROWS': rows}, 'swq8')
    n = gu.shape[0]
    mem = ve.Memory()
    src = mem.alloc(4 * gu.size)
    mem.write(src, gu.astype(f32).reshape(-1).view(np.uint8))
    out_bytes = n // 4 * (6 if rows == 'grouped' else 5) * E
    out = mem.alloc(out_bytes, fill=0xEE)
    emu = Messages(prog.code(), regs=64, preload_mask=prog.preload_mask(), wg_size=(64, 1, 1))
    emu.log = log
    emu.run((workgroups(n, E), 1, 1), [src, out] + fau(n), mem)
    return np.frombuffer(bytes(mem.u32(out, out_bytes // 4).view(np.uint8)), dtype=np.uint8)


def make_gu(n, E, seed):
    """mm_q4k_gu-like outputs (f32 [n][2E]) with the special cases of the steps in slots 0-1:
    gates past the exp's limit (e = 0) and next to it, zeros of both signs, a subnormal gate,
    the two gates whose 1 + e is 2 - 2^-23 (where Newton misses the reciprocal; in slot 2 they
    set a block's max, so an ulp off would show), tiny quotients; blocks whose max |v| is 0, subnormal, under 2^-121 (127 / max overflows
    to +inf, as on the CPU), at that edge and over it, large, and one whose v * 127 / max
    are halves (ties of the rounding)."""
    rng = np.random.default_rng(seed)
    g = (rng.standard_normal((n, E)) * rng.choice([0.5, 3, 12], (n, 1))).astype(f32)
    u = (rng.standard_normal((n, E)) * rng.choice([0.1, 1, 4], (n, 1))).astype(f32)
    g[:, 0:8] = np.array([-87.34, -87.33, -90, -100, -70, 0, -0.0, 1e-40], dtype=f32)
    g[:, 8:10] = np.array([2.0 ** -23, -(2.0 ** -23 + 2.0 ** -46)], dtype=f32)   # den = 2 - 2^-23
    g[0, 32:64] = rng.uniform(-90, -60, 32).astype(f32)        # tiny values
    g[0, 64:96] = 0
    u[0, 96:128] = 0                                            # a block of zeros
    if n > 1:
        s1 = float(silu_mul_cpu(np.ones(1, f32), np.ones(1, f32))[0])     # silu(1)
        for b, amax in enumerate([1e-39, 3.0e-37, 3.7324e-37, 0.0, 1e30, 4e-45, 4.5e-37]):
            if 32 * b + 32 > E:
                break
            g[1, 32 * b:32 * b + 32] = 1
            u[1, 32 * b:32 * b + 32] = (rng.uniform(-1, 1, 32) * amax / s1).astype(f32)
            u[1, 32 * b] = f32(amax / s1)
        u[1, 1:4] = 0                                           # 0 * inf in the CPU's steps
        u[1, 3] = -0.0
        if E >= 256:                                            # silu(32) = 32: v = 127 and halves
            g[1, 224:256] = 32
            u[1, 224:256] = ((2 * rng.integers(-126, 126, 32) + 1) / 64).astype(f32)
            u[1, 224] = f32(127 / 32)
    if n > 2:                                                   # those two gates set the block's max
        g[2, 0:32] = np.tile(np.array([2.0 ** -23, -(2.0 ** -23 + 2.0 ** -46)], dtype=f32), 16)
        u[2, 0:32] = 1
    return np.concatenate([g, u], axis=1)


def check(E, n, seed, verbose=True, rows='grouped'):
    gu = make_gu(n, E, seed)
    want, got = reference(gu, E, rows), run_kernel(gu, E, rows)
    same = want == got
    if verbose:
        print(f'swq8{"" if rows == "grouped" else f", mm_dq rows ({rows})"}: E {E}, {n} slots: kernel vs the CPU steps '
              f'{"byte-identical" if same.all() else f"{int((~same).sum())} bytes differ"}')
    return 0 if same.all() else 1


def show_cost(E):
    """Per form and group of 4 slots: the instructions by unit, a core's cycles for issue (4 fetch
    units), for the SFU (a quarter rate) and for the messages (4 each, or one per line of 64
    bytes if it is more), and the lines written, by one warp or by several."""
    for rows in ROWS:
        units, issue, _ = va.cost(va.assemble_file(KERNEL, {'E': E, 'ROWS': rows}, 'swq8').instrs)
        log = []
        run_kernel(make_gu(4, E, 1), E, rows, log)
        warps = len({w for w, _, _ in log})
        ls = {kind: sum(max(4, len(lines)) for _, k, lines in log if k == kind) for kind in ('load', 'store')}
        by = {}
        for w, kind, lines in log:
            if kind == 'store':
                for a in lines:
                    by.setdefault(a, set()).add(w)
        print(f'{rows}: a warp: ' + ', '.join(f'{u} {c}' for u, c in units.items()) + f'; 4 slots ({warps} warps): '
              f'issue {issue * warps / 4:.0f}, SFU {units["sfu"] * warps}, LS {ls["load"]} + {ls["store"]} cycles '
              f'of a core; {len(by)} lines written, {sum(len(v) > 1 for v in by.values())} of them by several warps')


def write_case(prefix, E, gu, emulate=False, rows='grouped'):
    """Files for gputest's kq mode: PREFIX.in (in0, f32 [slots][2E]), PREFIX.expect (the rows,
    the CPU's bytes) and PREFIX.txt (the parameters, with the uniforms)."""
    n = gu.shape[0]
    want = reference(gu, E, rows)
    gu.astype(f32).tofile(f'{prefix}.in')
    want.tofile(f'{prefix}.expect')
    info = dict(E=E, rows=rows, slots=n, wgs=workgroups(n, E), out_bytes=len(want), in_bytes=4 * gu.size,
                fau=','.join(['in0', 'out'] + [f'0x{c:x}' for c in fau(n)]))
    with open(f'{prefix}.txt', 'w') as f:
        for k, v in info.items():
            f.write(f'{k} {v}\n')
    if emulate:
        info['emulated'] = bool((run_kernel(gu, E, rows) == want).all())
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rows', choices=ROWS, default='grouped', help="mm_q*_dn's grouped rows, or mm_dq's")
    ap.add_argument('--E', type=int, default=512)
    ap.add_argument('--slots', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--write', metavar='PREFIX')
    ap.add_argument('--gu', help='with --write: mm_q4k_gu outputs (f32 [slots][2E]) instead of random ones')
    ap.add_argument('--emulate', action='store_true')
    ap.add_argument('--cost', action='store_true', help='only what a group of 4 slots takes, for every form')
    args = ap.parse_args()
    if args.cost:
        return show_cost(args.E)
    if args.write:
        gu = (np.fromfile(args.gu, f32).reshape(-1, 2 * args.E) if args.gu
              else make_gu(args.slots, args.E, args.seed))
        print(' '.join(f'{k}={v}' for k, v in write_case(args.write, args.E, gu, args.emulate,
                                                             args.rows).items()))
        return
    sys.exit(check(args.E, args.slots, args.seed, rows=args.rows))


if __name__ == '__main__':
    main()
