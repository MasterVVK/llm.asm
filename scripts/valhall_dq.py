#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
The GPU expert kernel on the CPU's packed rows (aarch64/shaders/mm_dq.vasm), checked
offline. It reads what repack_q4k_4x4 and repack_q5k_4x4 leave for the CPU's kernels, so
no tiles are made; the rows (activations) have a layout of their own.

  - make_rows_extreme: asm rows with edge values (codes at both ends, scales and mins 0 and
    63, fp16 d and dmin subnormal, huge, zero, of either sign);
  - split_rows: the slots' quantized rows as the kernel reads them (its header);
  - work_list: the entries of a batch: modes 2 (16 rows x 8 slots) and 1 (32 rows x 4 slots);
  - the kernel run in the emulator on a batch of experts, against the NumPy reference of
    the CPU kernels in scripts/valhall_qk.py, bit for bit. Every buffer has its exact size
    and ends at memory that is not there: a load past an end stops the run;
  - with --cost, the counts of the loop and the rates they allow;
  - with --write, the files of a batch for gputest's kq mode on the board;
  - with --saved, the buffers of gputest's dq mode (aarch64/gpudq.s; its dry=1 needs no
    device): the rows gx_split wrote, the work list, and the kernel on that memory against
    the outputs of the engine's own CPU kernels.

  python3 -I scripts/valhall_dq.py [--type q4k|q5k] [--M 64] [--K 512] [--slots 5,12,1] [--seed 1]
      [--modes 21|1|2] [--extreme] [--scatter] [--cost | --write PREFIX | --saved PREFIX]
  gputest dq - - dry=1 q5k=0 k=512 m=128 mb=3 experts=6 slots=7 check=6 reps=2 save=PREFIX
  python3 -I scripts/valhall_dq.py --saved PREFIX --type q4k --K 512 --M 128 --slots 7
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
import valhall_qk as vq  # noqa: E402

KERNEL = os.path.join(os.path.dirname(HERE), 'aarch64', 'shaders', 'mm_dq.vasm')
SB = {'q4k': 576, 'q5k': 704}           # bytes of a super-block of 4 rows
XSTEP = 1280                            # bytes of a super-block of a group of 4 slots' rows
f32 = np.float32


# ---- weights -------------------------------------------------------------------

def make_rows_extreme(kind, M, K, rng):
    """Random asm rows as valhall_qk.make_rows, but with edge values: codes mostly at both
    ends, sc and m mostly 0 and 63, d and dmin subnormal, near the fp16 maximum, zero, the
    smallest normals or any finite, of either sign."""
    nsb = K // 256
    top = 32 if kind == 'q5k' else 16
    q = np.where(rng.random((M, K)) < 0.7, rng.choice(np.array([0, top - 1]), (M, K)), rng.integers(0, top, (M, K)))
    sc, mn = (np.where(rng.random((M, nsb, 8)) < 0.6, rng.choice(np.array([0, 63]), (M, nsb, 8)),
                       rng.integers(0, 64, (M, nsb, 8))).astype(np.uint32) for _ in range(2))

    def half():
        k = rng.integers(0, 6, (M, nsb))
        k[::8] = 0                          # every 8th row all subnormal
        b = np.select([k == 0, k == 1, k == 2, k == 3, k == 4],
                      [rng.integers(1, 0x400, (M, nsb)), rng.integers(0x7800, 0x7C00, (M, nsb)),
                       np.zeros((M, nsb), np.int64), rng.integers(0x400, 0x800, (M, nsb)),
                       rng.integers(0x1000, 0x2400, (M, nsb))], rng.integers(1, 0x7C00, (M, nsb)))
        return (b | (rng.integers(0, 2, (M, nsb)) << 15)).astype('<u2')

    lo = (q & 15).astype(np.uint8).reshape(M, K // 64, 2, 32)
    packed = (lo[:, :, 0] | (lo[:, :, 1] << 4)).reshape(M, K // 2)
    hdr = np.zeros((M, nsb, 16), dtype=np.uint8)
    hdr[:, :, 0:2] = half().view(np.uint8).reshape(M, nsb, 2)
    hdr[:, :, 2:4] = half().view(np.uint8).reshape(M, nsb, 2)
    hdr[:, :, 4:12] = ((sc & 15) | ((mn & 15) << 4)).astype(np.uint8)
    sh = np.arange(8, dtype=np.uint32) * 2
    hi = np.sum(((sc >> 4) & 3) << sh, axis=-1) + np.sum(((mn >> 4) & 3) << (sh + 16), axis=-1)
    hdr[:, :, 12:16] = hi.astype('<u4').view(np.uint8).reshape(M, nsb, 4)
    parts = [packed, hdr.reshape(M, nsb * 16)]
    if kind == 'q5k':                       # the fifth bits, as make_rows packs them
        f = (q >> 4).astype(np.uint32).reshape(M, nsb, 4, 2, 32)
        h = np.zeros((M, nsb, 4, 2, 4), dtype=np.uint32)
        for part in range(2):
            for k in range(4):
                j = 4 * (4 * part + k) + np.arange(4)
                h[:, :, :, part, :] |= (f[:, :, :, 0, j] << (2 * k)) | (f[:, :, :, 1, j] << (2 * k + 1))
        parts.append(h.astype(np.uint8).reshape(M, K // 8))
    return np.concatenate(parts, axis=1)


# ---- activations ---------------------------------------------------------------

def split_rows(kind, xq, xs, xf):
    """Slots' quantized rows [n][K] (n a multiple of 4) -> the kernel's rows: per group of 4
    slots, per pair of sub-blocks and lane parity p, 160 bytes: the int8 of the pair's two
    sub-blocks (64 each), then xs, xf of the lane's own slots 2 p and 2 p + 1 for each.
    A sub-block's 64 bytes are, for the slots 2 p, 2 p + 1, 2 - 2 p, 3 - 2 p, the 4 k-groups
    (4 int8) of parity p (q4k), or the first two of them of the 4 slots, then the last two
    (q5k)."""
    n, K = xq.shape
    x = xq.view(np.uint8).reshape(n // 4, 4, K // 64, 2, 8, 4)           # [group][slot][pair][sub][k-group][b]
    t = np.stack([xs, xf], axis=2).astype(f32).reshape(n // 4, 4, K // 64, 2, 2)      # ... [sub][xs, xf]
    out = np.zeros((n // 4, K // 64, 2, 160), dtype=np.uint8)
    for p in (0, 1):
        slot = np.array([0, 1, 2, 3]) ^ (2 * p)
        for s in (0, 1):
            c = x[:, :, :, s][:, slot][:, :, :, p::2]                    # [group][j][pair][4 k-groups][b]
            c = c.transpose(0, 2, 1, 3, 4)                               # [group][pair][j][4][b]
            if kind == 'q5k':
                c = c.reshape(n // 4, K // 64, 4, 2, 2, 4).transpose(0, 1, 3, 2, 4, 5)
            out[:, :, p, 64 * s:64 * s + 64] = c.reshape(n // 4, K // 64, 64)
            tab = np.ascontiguousarray(t[:, :, :, s][:, slot[:2]].transpose(0, 2, 1, 3))
            out[:, :, p, 128 + 16 * s:144 + 16 * s] = tab.view(np.uint8).reshape(n // 4, K // 64, 16)
    return out.reshape(-1)


# ---- a batch -------------------------------------------------------------------

def work_list(kind, slots, offsets, K, M, modes='21'):
    """The entries of a batch, one per warp: (matrix offset / 64, first slot, mode, first row).
    An expert's slots are padded to a multiple of 4. modes '21': 8 slots at a time in mode 2
    (16 rows), a last group of 4 in mode 1 (32 rows); '1': all in mode 1; '2': all in mode 2,
    the slots padded to a multiple of 8. By expert, then rows, then slots, so the warps that
    read the same weights run together. -> the entries, each expert's first slot, the slots."""
    work, firsts, first = [], [], 0
    for n, off in zip(slots, offsets):
        assert off % 64 == 0
        firsts.append(first)
        padded = n + (-n % (8 if modes == '2' else 4))
        for row in range(0, M, 32):
            at = 0
            while at < padded:
                if modes != '1' and padded - at >= 8:
                    work += [(off // 64, first + at, 2, r) for r in range(row, min(row + 32, M), 16)]
                    at += 8
                else:
                    work.append((off // 64, first + at, 1, row))
                    at += 4
        first += padded
    work += [(0, 0, 0, 0)] * (-len(work) % 4)
    return np.array(work, dtype=np.uint32), firsts, first


def make_batch(kind, M, K, slots, seed, extreme=False, modes='21'):
    """Random experts with the given pair counts: the CPU's packed matrices one after another,
    the rows, the reference outputs per expert, the work list. The matrices are in shuffled
    order, 64 bytes of 0xFF between them, and the last one ends the buffer."""
    rng = np.random.default_rng(seed)
    mats, xs_all, refs, pad = [], [], [], 8 if modes == '2' else 4
    for n in slots:
        rows = (make_rows_extreme if extreme else vq.make_rows)(kind, M, K, rng)
        q, sc, mn, d, dm = vq.decode_rows(kind, rows, M, K)
        mats.append(vq.cpu_repack(kind, rows, M, K))
        assert mats[-1].size == M // 4 * (K // 256) * SB[kind]
        if extreme:
            x = vq.make_x_extreme(n, K, rng)
        else:
            x = (rng.standard_normal((n, K)) * rng.random((n, 1)) * 4).astype(f32)
            x[:, :32] = 0                                    # a block of zeros: xs = 0
        xq, xs, xf = vq.quantize_x(x)
        idx = list(range(n)) + [n - 1] * (-n % pad)
        xs_all.append((xq[idx], xs[idx], xf[idx]))
        refs.append(vq.reference(q, sc, mn, d, dm, xq, xs, xf))
    order = rng.permutation(len(slots))
    offsets, parts, at = [0] * len(slots), [], 0
    for i, e in enumerate(order):
        if i:
            parts.append(np.full(64, 0xFF, dtype=np.uint8))
            at += 64
        offsets[e] = at
        parts.append(mats[e])
        at += mats[e].size
    rows = np.concatenate([split_rows(kind, *x) for x in xs_all])
    work, firsts, nslot = work_list(kind, slots, offsets, K, M, modes)
    return np.concatenate(parts), rows, work, firsts, nslot, refs


def fau(kind, out, bufs, M):
    """The kernel's uniforms; bufs: weights, rows, work list (and the row table)."""
    masks = 0x0F0F0F0F | (0x3F3F3F3F << 32)
    return [out, *bufs[:3], M | (0x10101010 << 32), masks, SB[kind] | (XSTEP << 32), *bufs[3:]]


def run_kernel(kind, weights, rows, work, nslot, K, M, rowtab=None, out_rows=0):
    """The kernel in the emulator -> its output [slots][M] as u32; with rowtab [out_rows][M],
    the rows that no slot names 0xDEADBEEF."""
    prog = va.assemble_file(KERNEL, {'K': K, 'TYPE': kind, 'OUT': 'slots' if rowtab is None else 'scatter'}, 'mm_dq')
    meta = {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'}
    nout = nslot if rowtab is None else out_rows
    mem = ve.Memory()
    out = mem.alloc(4 * nout * M)
    mem.fill_u32(out, np.full(nout * M, 0xDEADBEEF, dtype=np.uint32))
    ins = [weights, rows, work.reshape(-1).view(np.uint8)]
    if rowtab is not None:
        ins.append(rowtab.astype('<u4').view(np.uint8))
    bufs = [mem.alloc(len(b)) for b in ins]
    for addr, b in zip(bufs, ins):
        mem.write(addr, b)
    ve.emulator_for(prog.code(), meta).run((len(work) // 4, 1, 1), fau(kind, out, bufs, M), mem)
    return mem.u32(out, nout * M).reshape(nout, M)


def expected(M, slots, seed, firsts, nslot, refs, scatter):
    """What the kernel must write -> the outputs as u32 [slots][M] (a padding slot repeats its
    expert's last pair), None; with scatter [out_rows][M], 0xDEADBEEF where no slot's row
    goes, and the row table."""
    pick = [np.minimum(np.arange(b - a), n - 1) for a, b, n in zip(firsts, firsts[1:] + [nslot], slots)]
    if not scatter:
        return np.concatenate([r[i].view(np.uint32) for r, i in zip(refs, pick)]), None
    _, out_rows, per_expert = vq.scatter_rows(slots, seed)
    want = np.full((out_rows, M), 0xDEADBEEF, dtype=np.uint32)
    for ref, mine in zip(refs, per_expert):
        want[mine] = ref.view(np.uint32)
    return want, np.concatenate([mine[i] for mine, i in zip(per_expert, pick)]).astype(np.uint32)


def check(kind, M, K, slots, seed, extreme=False, scatter=False, modes='21', verbose=True):
    """A random batch through the CPU's repack, the reference and the kernel -> failures."""
    weights, rows, work, firsts, nslot, refs = make_batch(kind, M, K, slots, seed, extreme, modes)
    fails = 0
    if not all(np.isfinite(r).all() for r in refs):
        fails += 1
        print(f'{kind}: the reference has infinities or NaNs')
    want, table = expected(M, slots, seed, firsts, nslot, refs, scatter)
    got = run_kernel(kind, weights, rows, work, nslot, K, M, table, len(want))
    same = got == want
    if not same.all():
        fails += 1
        bad = np.argwhere(~same)[:4]
        print(f'{kind}: {int((~same).sum())} of {same.size} outputs differ, e.g. at {bad.tolist()}: '
              f'{got[tuple(bad[0])]:#010x} vs {want[tuple(bad[0])]:#010x}')
    if verbose:
        n1, n2 = (int((work[:, 2] == m).sum()) for m in (1, 2))
        note = ''
        if extreme:
            o = np.concatenate([r.reshape(-1) for r in refs])
            tiny = np.count_nonzero((o != 0) & (np.abs(o) < np.finfo(f32).tiny))
            note = f' (extreme: {tiny} of {o.size} outputs subnormal, max |out| {np.abs(o).max():.3g})'
        print(f'{kind}{" scatter" if scatter else ""}: M {M}, K {K}, slots {",".join(map(str, slots))}, '
              f'{n2} warps of 16 x 8 and {n1} of 32 x 4: kernel vs reference '
              f'{"bit-identical" if not fails else "FAILED"}{note}')
    return fails


def write_case(prefix, kind, M, K, slots, seed, extreme=False, scatter=False, modes='21'):
    """Files for gputest's kq mode (KERNELS.md section 11): PREFIX.weights (in0, the packed
    matrices), PREFIX.rows (in1), PREFIX.work (in2), with scatter PREFIX.rowtab (in3),
    PREFIX.expect (the outputs of every slot) and PREFIX.txt (the parameters, with the FAU
    entries) -> the parameters."""
    weights, rows, work, firsts, nslot, refs = make_batch(kind, M, K, slots, seed, extreme, modes)
    if not all(np.isfinite(r).all() for r in refs):
        sys.exit(f'{prefix}: the reference has infinities or NaNs')
    want, table = expected(M, slots, seed, firsts, nslot, refs, scatter)
    files = [('weights', weights), ('rows', rows), ('work', work)] + ([('rowtab', table)] if scatter else [])
    for ext, b in files + [('expect', want)]:
        b.tofile(f'{prefix}.{ext}')
    names = ['in0', 'in1', 'in2'] + (['in3'] if scatter else [])
    entries = [e if isinstance(e, str) else f'0x{e:016x}' for e in fau(kind, 'out', names, M)]
    info = dict(kind=kind, M=M, K=K, slots=','.join(map(str, slots)), seed=seed, padded=nslot, wgs=len(work) // 4,
                out_bytes=want.nbytes, in_bytes=sum(b.nbytes for _, b in files), ops=2 * sum(slots) * M * K,
                fau=','.join(entries))
    with open(f'{prefix}.txt', 'w') as f:
        f.writelines(f'{k} {v}\n' for k, v in info.items())
    return info


# ---- what the listing says -------------------------------------------------------

def check_saved(prefix, kind, M, K, S):
    """The buffers PREFIX.* of `gputest dq ... slots=S save=PREFIX` (aarch64/gpudq.s): the
    number of checks that failed, each printed."""
    def load(ext, t=np.uint8):
        return np.fromfile(f'{prefix}.{ext}', dtype=t)

    failed = 0

    def ok(good, what):
        nonlocal failed
        failed += not good
        print(f'{"ok" if good else "FAILED"}: {what}')

    weights, rows, work = load('weights'), load('rows'), load('work', np.uint32).reshape(-1, 4)
    perm, stok, ref = load('perm', np.uint32), load('stok', np.uint32), load('ref', np.uint32).reshape(-1, S, M)
    E, P, C, size = len(perm), (S + 3) // 4 * 4, len(ref), M // 4 * (K // 256) * SB[kind]
    tok = load('tok').reshape(-1, K + K // 4)[stok]
    xq, xs, xf = tok[:, :K].view(np.int8), *(tok[:, K + i * K // 8:][:, :K // 8].copy().view('<f4') for i in (0, 1))
    ok(len(set(perm.tolist())) == E and (int(perm.max()) + 1) * size <= len(weights) and len(stok) == E * P,
       f'{E} different experts inside the memory, {P} slots each')
    ok(np.array_equal(split_rows(kind, xq, xs, xf), rows), 'the rows of gx_split')
    ok(np.array_equal(work_list(kind, [P] * E, [int(e) * size for e in perm], K, M)[0], work),
       f'the work list, {len(work)} entries')
    got = run_kernel(kind, weights, rows, work, E * P, K, M).reshape(E, P, M)
    ok(np.array_equal(got[[c * E // C for c in range(C)], :S], ref),
       f"the kernel's bits are the CPU kernel's: {C} experts, {ref.size} outputs, |out| to "
       f'{np.abs(ref.view(f32)).max():.3g}')
    ok(np.array_equal(got[:, S:], np.repeat(got[:, S - 1:S], P - S, axis=1)), 'the padding slots repeat the last pair')
    return failed


def loop_cost(kind, K=2048):
    """Per pair of sub-blocks (128 IDPADD a lane = 16384 products a warp): the instructions of
    the loop by unit, the core's cycles for issue and for the SFU, and the loads' lines of 64
    bytes in each mode (a load takes the LS unit 4 cycles, or one per line if it is more)."""
    prog = va.assemble_file(KERNEL, {'K': K, 'TYPE': kind}, 'mm_dq')
    at = {n: pc for n, pc in prog.labels.items()}
    body = [i for i in prog.instrs if at['loop'] <= i.pc < at['loop'] + 10 ** 9]
    end = next(k for k, i in enumerate(body) if i.mnemonic == 'BRANCHZ')
    body = body[:end + 1]
    units, issue, _ = va.cost(body)
    ls = {1: 0, 2: 0}
    for i in body:
        if i.mnemonic.startswith('LOAD'):
            w = next(s for s, size, _ in i.srcs if size == 64).reg != 62             # the weights, not the rows
            for mode, groups in ((1, 8), (2, 4)):
                ls[mode] += max(4, groups if w else 2 if mode == 1 else 4)
    return units, issue / 16, units['sfu'] / 4, {m: n / 4 for m, n in ls.items()}


def show_cost(kind):
    units, issue, sfu, ls = loop_cost(kind)
    print(f'{kind}, per pair of sub-blocks and warp: ' + ', '.join(f'{u} {n / 4:.2f}' for u, n in units.items()) +
          f'; core cycles: issue {issue:.1f}, SFU {sfu:.1f}, LS {ls[2]:.1f} (mode 2), {ls[1]:.1f} (mode 1)')
    for mode in (2, 1):
        bound = max(issue, sfu, ls[mode])
        for eff in (0.77, 0.65):
            cyc = bound / eff
            rate = [128 * 16 * 8 / cyc * 4 * mhz * 1e6 / 1e12 for mhz in (1000, 400, 300)]
            print(f'  mode {mode}: bound {bound:.1f} cycles, at {eff:.0%} of it {cyc:.0f}: '
                  f'{rate[0]:.3f} TOPS at 1 GHz, {rate[1]:.3f} at 400 MHz, {rate[2]:.3f} at 300 MHz')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--type', choices=('q4k', 'q5k'), default='q4k')
    ap.add_argument('--M', type=int, default=64)
    ap.add_argument('--K', type=int, default=512)
    ap.add_argument('--slots', default='5,12,1', help='pairs of each expert of the batch')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--modes', choices=('21', '1', '2'), default='21')
    ap.add_argument('--extreme', action='store_true', help='edge values in weights and activations')
    ap.add_argument('--scatter', action='store_true', help='the -DOUT=scatter form')
    ap.add_argument('--cost', action='store_true', help='only the counts of the loop and the rates they allow')
    ap.add_argument('--write', metavar='PREFIX', help='write the files of a gputest kq case instead')
    ap.add_argument('--saved', metavar='PREFIX', help="check the buffers of gputest's dq mode instead")
    args = ap.parse_args()
    if args.cost:
        return show_cost(args.type)
    slots = [int(s) for s in args.slots.split(',')]
    if args.saved:
        sys.exit(1 if check_saved(args.saved, args.type, args.M, args.K, slots[0]) else 0)
    if args.write:
        info = write_case(args.write, args.type, args.M, args.K, slots, args.seed, args.extreme, args.scatter,
                          args.modes)
        return print(' '.join(f'{k}={v}' for k, v in info.items()))
    sys.exit(1 if check(args.type, args.M, args.K, slots, args.seed, args.extreme, args.scatter, args.modes) else 0)


if __name__ == '__main__':
    main()
