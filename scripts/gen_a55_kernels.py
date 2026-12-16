"""Write aarch64/kernels_a55.s: the Q4_K and Q4_0 GEMVs for the Cortex-A55,
matmul_q4k_4x4_a55 and matmul_q4_0_4x4_a55, and its batched Q4_K prefill
kernel, matmul_q4k_4x4b_a55, with their loop bodies list-scheduled for the
in-order core.

The A55 issues one 128-bit SIMD operation per cycle and, in the same cycle, a
64-bit load (LDR D, LDR X) or an INS from a general register; a 128-bit load
takes two cycles of its own (aarch64/results/a55-loads.txt). Every load in the
loops is 64 bits wide: 16 bytes are LDR D + LDR X + INS. The operations and the
order of the float steps are those of MM4X4Q4K, MM4X4Q4 and MM4X4BQ4K in
aarch64/matmulq4.s, so the outputs are bit-identical; the schedule overlaps
them: each register is reloaded for the next step right after its last reader.
Besides one PLDL2KEEP 8 KB ahead per pair of sub-blocks or blocks, each GEMV
prefetches with PLDL1KEEP every line 1152 bytes ahead; without the L1 prefetch
a single A55 streaming from memory was slower than the macros. The batched
kernel prefetches the x of its four tokens one super-block ahead (x of 16
tokens fills the 32 KB L1 from K = 2048).

Q4_K: one super-block (256 weights) of a 4-row group per iteration, the four
pairs of sub-blocks of MM4X4Q4K; the header of the next super-block is decoded
during the last pair. Q4_0: one block pair (64 weights, 144 bytes) per
iteration, as K is only a multiple of 64. Batched Q4_K: one super-block of a
4-row group for 4 tokens per iteration, S_j and M_j from the table of the
group as in MM4X4BQ4K; each pair of sub-blocks in four quarters (low codes of
k-groups 0-3, high codes 0-3, low 4-7, high 4-7), so that four registers hold
the codes and the sums of one sub-block are converted and scaled while the
other's are summed.

Model (greedy list scheduling, cycle by cycle, highest latency-weighted path
first): per cycle at most one SIMD operation and one load / INS, two
instructions in all; latencies LDR 12 for Q4_K and 8 for Q4_0 (the faster
schedules on the board), INS 2, logic 2, shifts and widening 3, SDOT / SCVTF /
FMUL / FMLA / FCVTL 4; an SDOT right after the SDOT that wrote its accumulator
issues in the next cycle (results/a55-loads.txt: one chain 1.05 cycles, two
alternating chains 2.0); a register is written only in a later cycle than the
operations that read it.

Q4_K registers: v0-v7 k-groups of the pair, v8/v9 low codes, v10-v13 sc and m
bytes [j][r], v14/v15 d and dmin, v16-v19 x of the pair (low / high
sub-block), v20-v23 S and M, v24 acc, v25 0x0F, v26 x scales (lanes 0-1) and
scale * sum(x) (lanes 2-3), v27 0x3F, v28/v29 int sums, v30/v31 widened sc and
m. Q4_0: v0-v7 k-groups, v8/v9 block A codes, v16-v19 x, v20/v21 scales,
v22 fp16 scales, v23 0xF0, v24/v25 acc of blocks A / B, v27 x scales, v28/v30
int sums. The high halves pass through x0, x2, x3, x5, x9, x19-x23. The last
iteration of a group reads up to 192 bytes past it (the next group, the next
tensor or the tail of the repacked buffer, which has at least 4 KB more) and
up to 72 past the x row and its scales, as MM4X4D does in matmul.s.

Batched Q4_K registers: v0-v3 k-group vectors of a quarter, v4/v5 low codes,
v6-v13 x (token t: v6 + 2t k-groups 0-1 of the quarter, v7 + 2t 2-3),
v14 0x0F, v15/v30/v31 x scales, the S_j products and scale * sum(x),
v16-v19 / v20-v23 int sums of tokens A-D in the low / high sub-block,
v24-v27 acc of tokens A-D, v28/v29 S_j / M_j; the high halves pass through
x2, x3, x5, x7-x9, x24, x25, x27, x28. Tokens B-D are read at fixed distances
from A (XQ_STRIDE, XS_STRIDE), past the last token of a pass too, whose
outputs are not stored; the last iteration reads up to 128 bytes past the
group and 16 past the x of each token, inside its slot.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAT_LD = 12
LAT_B = 4           # loads of the batched kernel (latencies 4-12 measured alike)
PF_L2 = 8192
PF_L1 = 1152
GPRS = ['x0', 'x2', 'x3', 'x5', 'x9', 'x19', 'x20', 'x21', 'x22', 'x23']
GPRS_B = ['x2', 'x3', 'x5', 'x7', 'x8', 'x9', 'x24', 'x25', 'x27', 'x28']


class Ins:
    def __init__(self, text, cls, dst=(), src=(), lat=1, acc=None, boost=0):
        self.text, self.cls, self.dst, self.src, self.lat = text, cls, tuple(dst), tuple(src), lat
        self.acc, self.boost = acc, boost   # acc: an SDOT's accumulator


def body_q4k():
    code, start, late = [], {}, []
    gpr = iter(GPRS * 100)

    def simd(text, dst, src, lat, acc=None):
        code.append(Ins(text, 'S', dst, src, lat, acc))

    def load16(v, base, off):        # LDR D + LDR X + INS, as early as its register allows
        t = next(gpr)
        code.append(Ins(f'ldr     d{v}, [{base}, #{off}]', 'L', [f'v{v}'], [base], LAT_LD, boost=40))
        code.append(Ins(f'ldr     {t}, [{base}, #{off + 8}]', 'L', [t], [base], LAT_LD, boost=40))
        code.append(Ins(f'ins     v{v}.d[1], {t}', 'L', [f'v{v}'], [f'v{v}', t], 2, boost=40))

    def prefetch(p, text):           # after the first MOVI of pair p, where a load slot is free
        code.append(Ins(text, 'L', [], ['x11'], 1, boost=-1000))
        late.append((len(code) - 1, p))

    for p in range(4):
        sc, mn = ('v10', 'v12') if p < 2 else ('v11', 'v13')
        if p % 2 == 0:
            simd(f'uxtl    v30.8h, {sc}.8b', ['v30'], [sc], 3)
            simd(f'uxtl    v31.8h, {mn}.8b', ['v31'], [mn], 3)
        else:
            simd(f'uxtl2   v30.8h, {sc}.16b', ['v30'], [sc], 3)
            simd(f'uxtl2   v31.8h, {mn}.16b', ['v31'], [mn], 3)
        simd('uxtl    v20.4s, v30.4h', ['v20'], ['v30'], 3)
        simd('uxtl2   v21.4s, v30.8h', ['v21'], ['v30'], 3)
        simd('uxtl    v22.4s, v31.4h', ['v22'], ['v31'], 3)
        simd('uxtl2   v23.4s, v31.8h', ['v23'], ['v31'], 3)
        for r in (20, 21, 22, 23):
            simd(f'ucvtf   v{r}.4s, v{r}.4s', [f'v{r}'], [f'v{r}'], 4)
        simd('fmul    v20.4s, v20.4s, v14.4s', ['v20'], ['v20', 'v14'], 4)
        simd('fmul    v21.4s, v21.4s, v14.4s', ['v21'], ['v21', 'v14'], 4)
        simd('fmul    v22.4s, v22.4s, v15.4s', ['v22'], ['v22', 'v15'], 4)
        simd('fmul    v23.4s, v23.4s, v15.4s', ['v23'], ['v23', 'v15'], 4)
        simd('movi    v28.4s, #0', ['v28'], [], 2)
        start[p] = len(code) - 1
        simd('movi    v29.4s, #0', ['v29'], [], 2)
        for g in range(8):           # low codes: sub-block 2p
            t, x = ('v8', 'v9')[g % 2], ('v16', 'v17')[g // 4]
            simd(f'and     {t}.16b, v{g}.16b, v25.16b', [t], [f'v{g}', 'v25'], 2)
            simd(f'sdot    v28.4s, {t}.16b, {x}.4b[{g % 4}]', ['v28'], ['v28', t, x], 4, acc='v28')
        for g in range(8):           # high codes: sub-block 2p + 1
            x = ('v18', 'v19')[g // 4]
            simd(f'ushr    v{g}.16b, v{g}.16b, #4', [f'v{g}'], [f'v{g}'], 3)
            simd(f'sdot    v29.4s, v{g}.16b, {x}.4b[{g % 4}]', ['v29'], ['v29', f'v{g}', x], 4, acc='v29')
        simd('scvtf   v28.4s, v28.4s', ['v28'], ['v28'], 4)
        simd('fmul    v20.4s, v20.4s, v26.s[0]', ['v20'], ['v20', 'v26'], 4)
        simd('fmla    v24.4s, v28.4s, v20.4s', ['v24'], ['v24', 'v28', 'v20'], 4)
        simd('fmls    v24.4s, v22.4s, v26.s[2]', ['v24'], ['v24', 'v22', 'v26'], 4)
        simd('scvtf   v29.4s, v29.4s', ['v29'], ['v29'], 4)
        simd('fmul    v21.4s, v21.4s, v26.s[1]', ['v21'], ['v21', 'v26'], 4)
        simd('fmla    v24.4s, v29.4s, v21.4s', ['v24'], ['v24', 'v29', 'v21'], 4)
        simd('fmls    v24.4s, v23.4s, v26.s[3]', ['v24'], ['v24', 'v23', 'v26'], 4)
        # the next pair: codes, x, x scales and sums (the next super-block after pair 3)
        nxt = 64 + 128 * (p + 1) if p < 3 else 576 + 64
        for g in range(8):
            load16(g, 'x11', nxt + 16 * g)
        xo = 64 * (p + 1) if p < 3 else 256
        for k, v in enumerate((16, 17, 18, 19)):
            load16(v, 'x13', xo + 16 * k)
        so = 8 * (p + 1) if p < 3 else 32
        t = next(gpr)
        code.append(Ins(f'ldr     d26, [x16, #{so}]', 'L', ['v26'], ['x16'], LAT_LD, boost=40))
        code.append(Ins(f'ldr     {t}, [x12, #{so}]', 'L', [t], ['x12'], LAT_LD, boost=40))
        code.append(Ins(f'ins     v26.d[1], {t}', 'L', ['v26'], ['v26', t], 2, boost=40))
        for k in ((0, 1), (2, 3), (4, 5), (6, 7, 8))[p]:
            prefetch(p, f'prfm    PLDL1KEEP, [x11, #{PF_L1 + 64 * k}]')
        prefetch(p, f'prfm    PLDL2KEEP, [x11, #{PF_L2 + 64 + 128 * p}]')
    # header of the next super-block, decoded into v10-v15
    for v, k in ((10, 0), (11, 1), (14, 2), (15, 3)):
        load16(v, 'x11', 576 + 16 * k)
    simd('ushr    v12.16b, v10.16b, #2', ['v12'], ['v10'], 3)
    simd('and     v10.16b, v10.16b, v27.16b', ['v10'], ['v10', 'v27'], 2)
    simd('ushr    v13.16b, v11.16b, #2', ['v13'], ['v11'], 3)
    simd('and     v11.16b, v11.16b, v27.16b', ['v11'], ['v11', 'v27'], 2)
    simd('bit     v12.16b, v14.16b, v25.16b', ['v12'], ['v12', 'v14', 'v25'], 2)
    simd('sri     v13.16b, v14.16b, #4', ['v13'], ['v13', 'v14'], 3)
    simd('fcvtl   v14.4s, v15.4h', ['v14'], ['v15'], 4)
    simd('fcvtl2  v15.4s, v15.8h', ['v15'], ['v15'], 4)
    for r, n in (('x11', 576), ('x13', 256), ('x16', 32), ('x12', 32)):
        code.append(Ins(f'add     {r}, {r}, #{n}', 'X', [r], [r], 1))
    code.append(Ins('subs    x17, x17, #1', 'X', ['x17', 'nzcv'], ['x17'], 1))
    return code, start, late


def body_q40(lat_ld=8):
    code, start, late = [], {}, []
    gpr = iter(GPRS * 100)

    def simd(text, dst, src, lat, acc=None):
        code.append(Ins(text, 'S', dst, src, lat, acc))

    def load16(v, base, off):
        t = next(gpr)
        code.append(Ins(f'ldr     d{v}, [{base}, #{off}]', 'L', [f'v{v}'], [base], lat_ld, boost=40))
        code.append(Ins(f'ldr     {t}, [{base}, #{off + 8}]', 'L', [t], [base], lat_ld, boost=40))
        code.append(Ins(f'ins     v{v}.d[1], {t}', 'L', [f'v{v}'], [f'v{v}', t], 2, boost=40))

    def prefetch(text):
        code.append(Ins(text, 'L', [], ['x11'], 1, boost=-1000))
        late.append((len(code) - 1, 0))

    simd('fcvtl   v20.4s, v22.4h', ['v20'], ['v22'], 4)
    simd('fcvtl2  v21.4s, v22.8h', ['v21'], ['v22'], 4)
    simd('movi    v28.4s, #0', ['v28'], [], 2)
    start[0] = len(code) - 1
    simd('movi    v30.4s, #0', ['v30'], [], 2)
    for g in range(8):           # block A: SHL #4 gives 16 (c - 8)
        t, x = ('v8', 'v9')[g % 2], ('v16', 'v17')[g // 4]
        simd(f'shl     {t}.16b, v{g}.16b, #4', [t], [f'v{g}'], 3)
        simd(f'sdot    v28.4s, {t}.16b, {x}.4b[{g % 4}]', ['v28'], ['v28', t, x], 4, acc='v28')
    for g in range(8):           # block B: AND #0xF0
        x = ('v18', 'v19')[g // 4]
        simd(f'and     v{g}.16b, v{g}.16b, v23.16b', [f'v{g}'], [f'v{g}', 'v23'], 2)
        simd(f'sdot    v30.4s, v{g}.16b, {x}.4b[{g % 4}]', ['v30'], ['v30', f'v{g}', x], 4, acc='v30')
    simd('fmul    v20.4s, v20.4s, v27.s[0]', ['v20'], ['v20', 'v27'], 4)
    simd('fmul    v21.4s, v21.4s, v27.s[1]', ['v21'], ['v21', 'v27'], 4)
    simd('scvtf   v28.4s, v28.4s, #4', ['v28'], ['v28'], 4)
    simd('scvtf   v30.4s, v30.4s, #4', ['v30'], ['v30'], 4)
    simd('fmla    v24.4s, v28.4s, v20.4s', ['v24'], ['v24', 'v28', 'v20'], 4)
    simd('fmla    v25.4s, v30.4s, v21.4s', ['v25'], ['v25', 'v30', 'v21'], 4)
    # the next block pair
    load16(22, 'x11', 144)
    for g in range(8):
        load16(g, 'x11', 160 + 16 * g)
    for k, v in enumerate((16, 17, 18, 19)):
        load16(v, 'x13', 64 + 16 * k)
    code.append(Ins('ldr     d27, [x16, #8]', 'L', ['v27'], ['x16'], lat_ld, boost=40))
    prefetch(f'prfm    PLDL1KEEP, [x11, #{PF_L1}]')     # with the 144-byte step, two
    prefetch(f'prfm    PLDL1KEEP, [x11, #{PF_L1 + 64}]')    # lines per pair reach them all
    prefetch(f'prfm    PLDL2KEEP, [x11, #{PF_L2 + 144}]')
    for r, n in (('x11', 144), ('x13', 64), ('x16', 8)):
        code.append(Ins(f'add     {r}, {r}, #{n}', 'X', [r], [r], 1))
    code.append(Ins('subs    x17, x17, #1', 'X', ['x17', 'nzcv'], ['x17'], 1))
    return code, start, late


def body_q4kb():
    code, start, late = [], {}, []
    gpr = iter(GPRS_B * 100)
    pool = iter(['v15', 'v30', 'v31'] * 100)
    raw = ['v0', 'v1', 'v2', 'v3']
    x = [[f'v{6 + 2 * t + m}' for m in range(2)] for t in range(4)]
    sl, sh = ['v16', 'v17', 'v18', 'v19'], ['v20', 'v21', 'v22', 'v23']
    acc = ['v24', 'v25', 'v26', 'v27']

    def simd(text, dst, src, lat, a=None):
        code.append(Ins(text, 'S', dst, src, lat, a))

    def load(text, dst, base):
        code.append(Ins(text, 'L', [dst], [base], LAT_B, boost=40))

    def load16(v, base, off):
        t = next(gpr)
        load(f'ldr     d{v[1:]}, [{base}, #{off}]', v, base)
        load(f'ldr     {t}, [{base}, #{off + 8}]', t, base)
        code.append(Ins(f'ins     {v}.d[1], {t}', 'L', [v], [v, t], 2, boost=40))

    def load_x(t, m, off):          # 8 bytes of x of token t at byte off of the super-block
        base = 'x13' if t < 2 else 'x23'
        o = f'(XQ_STRIDE + {off})' if t % 2 else f'{off}'
        load(f'ldr     d{x[t][m][1:]}, [{base}, #{o}]', x[t][m], base)

    def scaled(sums, j):            # the float steps of MM4X4BQ4K for sub-block j
        load16('v28', 'x0', 32 * j)
        load16('v29', 'x0', 32 * j + 16)
        for t in range(4):
            ps, pf = next(pool), next(pool)
            load(f'ldr     s{ps[1:]}, [x16, #(XS_STRIDE * {t} + {4 * j})]', ps, 'x16')
            load(f'ldr     s{pf[1:]}, [x26, #(XS_STRIDE * {t} + {4 * j})]', pf, 'x26')
            simd(f'scvtf   {sums[t]}.4s, {sums[t]}.4s', [sums[t]], [sums[t]], 4)
            simd(f'fmul    {ps}.4s, v28.4s, {ps}.s[0]', [ps], ['v28', ps], 4)
            simd(f'fmla    {acc[t]}.4s, {sums[t]}.4s, {ps}.4s', [acc[t]], [acc[t], sums[t], ps], 4)
            simd(f'fmls    {acc[t]}.4s, v29.4s, {pf}.s[0]', [acc[t]], [acc[t], 'v29', pf], 4)

    def quarter(sums, hi, k0):
        for k in range(k0, k0 + 4):
            r = raw[k - k0]
            if hi:
                simd(f'ushr    {r}.16b, {r}.16b, #4', [r], [r], 3)
                c = r
            else:
                c = ('v4', 'v5')[k % 2]
                simd(f'and     {c}.16b, {r}.16b, v14.16b', [c], [r, 'v14'], 2)
            for t in range(4):
                xv = x[t][(k - k0) // 2]
                simd(f'sdot    {sums[t]}.4s, {c}.16b, {xv}.4b[{k % 2}]', [sums[t]], [sums[t], c, xv], 4, sums[t])

    for p in range(4):
        cb, jl, jh = 64 + 128 * p, 2 * p, 2 * p + 1
        for t in range(4):
            simd(f'movi    {sl[t]}.4s, #0', [sl[t]], [], 2)
        start[p] = len(code) - 4
        quarter(sl, False, 0)                   # low codes, k-groups 0-3
        for t in range(4):
            for m in range(2):
                load_x(t, m, 32 * jh + 8 * m)
        if p:
            scaled(sh, jh - 2)                  # the high sub-block of the last pair
        for t in range(4):
            simd(f'movi    {sh[t]}.4s, #0', [sh[t]], [], 2)
        quarter(sh, True, 0)                    # high codes 0-3
        for k in range(4):
            load16(raw[k], 'x11', cb + 64 + 16 * k)
        for t in range(4):
            for m in range(2):
                load_x(t, m, 32 * jl + 16 + 8 * m)
        quarter(sl, False, 4)                   # low codes 4-7
        for t in range(4):
            for m in range(2):
                load_x(t, m, 32 * jh + 16 + 8 * m)
        scaled(sl, jl)
        quarter(sh, True, 4)                    # high codes 4-7
        nb = cb + 128 if p < 3 else 576 + 64    # the next pair (super-block after pair 3)
        for k in range(4):
            load16(raw[k], 'x11', nb + 16 * k)
        nx = 32 * (jl + 2) if p < 3 else 256
        for t in range(4):
            for m in range(2):
                load_x(t, m, nx + 8 * m)
        base = 'x13' if p < 2 else 'x23'        # x of token p one super-block ahead
        for k in range(4):
            o = f'(XQ_STRIDE + {256 + 64 * k})' if p % 2 else f'{256 + 64 * k}'
            code.append(Ins(f'prfm    PLDL1KEEP, [{base}, #{o}]', 'L', [], [base], 1, boost=-1000))
            late.append((len(code) - 1, p))
    scaled(sh, 7)
    for r, n in (('x11', 576), ('x0', 256), ('x13', 256), ('x23', 256), ('x16', 32), ('x26', 32)):
        code.append(Ins(f'add     {r}, {r}, #{n}', 'X', [r], [r], 1))
    code.append(Ins('subs    x17, x17, #1', 'X', ['x17', 'nzcv'], ['x17'], 1))
    return code, start, late


def schedule(code, start, late):
    n = len(code)
    preds = [[] for _ in range(n)]
    last_w, readers = {}, {}
    for i, ins in enumerate(code):
        for r in ins.src:
            if r in last_w:
                preds[i].append((last_w[r], 'raw', r))
        for r in ins.dst:
            if r in last_w:
                preds[i].append((last_w[r], 'after', r))
            preds[i] += [(j, 'after', r) for j in readers.get(r, []) if j != i]
        for r in ins.src:
            readers.setdefault(r, []).append(i)
        for r in ins.dst:
            last_w[r] = i
            readers[r] = []
    for i, p in late:
        preds[i].append((start[p], 'after', None))
    succ = [[] for _ in range(n)]
    for i in range(n):
        for j, kind, _ in preds[i]:
            succ[j].append((i, code[j].lat if kind == 'raw' else 1))
    height = [0] * n
    for i in reversed(range(n)):
        height[i] = max([0] + [d + height[s] for s, d in succ[i]]) + 1
    prio = [height[i] + code[i].boost for i in range(n)]

    issued, order, cycle, last_simd = {}, [], 0, None
    while len(issued) < n:
        used = {'S': 0, 'L': 0, 'X': 0}
        while sum(used.values()) < 2:
            best = None
            for i in range(n):
                ins = code[i]
                if i in issued or used[ins.cls]:
                    continue
                ok = True
                for j, kind, r in preds[i]:
                    if j not in issued:
                        ok = False
                    elif kind == 'raw':
                        lat = code[j].lat
                        if ins.acc and r == ins.acc and code[j].acc == r and last_simd == j \
                                and issued[j] == cycle - 1:
                            lat = 1
                        ok = issued[j] + lat <= cycle
                    else:
                        ok = issued[j] < cycle
                    if not ok:
                        break
                if ok and (best is None or prio[i] > prio[best]):
                    best = i
            if best is None:
                break
            issued[best] = cycle
            order.append(best)
            used[code[best].cls] += 1
            if code[best].cls == 'S':
                last_simd = best
        cycle += 1
    return [code[i].text for i in order], cycle


HEAD_Q4K = """// matmul_q4k_4x4_a55(const void *Wr x0, float *out x1, uint64 K x2, uint64 r0 x3,
//                    uint64 r1 x4): the Q4_K GEMV of MM4X4Q4K (matmulq4.s) for
// the in-order A55, all loads 64 bits wide, one super-block of a 4-row group
// per iteration, list-scheduled (see the script). Bit-identical to MM4X4Q4K.
        .text
matmul_q4k_4x4_a55:
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
        ADR_L   x8, q8_xf
matmul_q4k_4x4_a55_x:                   // x14, x15, x8: x's int8 values, scales
        cmp     x4, x3                  // and sums (moe_few: a token's own x)
        b.ls    9f
        stp     x19, x20, [sp, #-48]!
        stp     x21, x22, [sp, #16]
        str     x23, [sp, #32]
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4      // row stride
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x7, x2, #8              // super-blocks
        movi    v25.16b, #0x0F
        movi    v27.16b, #0x3F
1:      mov     x11, x10
        mov     x13, x14
        mov     x16, x15
        mov     x12, x8
        movi    v24.4s, #0
        mov     x17, x7
        ldp     q10, q11, [x11]         // header of super-block 0
        ldp     q14, q15, [x11, #32]
        ldp     q0, q1, [x11, #64]      // its first pair
        ldp     q2, q3, [x11, #96]
        ldp     q4, q5, [x11, #128]
        ldp     q6, q7, [x11, #160]
        ldp     q16, q17, [x13]
        ldp     q18, q19, [x13, #32]
        ldr     d26, [x16]
        ld1     {v26.d}[1], [x12]
        ushr    v12.16b, v10.16b, #2
        and     v10.16b, v10.16b, v27.16b
        ushr    v13.16b, v11.16b, #2
        and     v11.16b, v11.16b, v27.16b
        bit     v12.16b, v14.16b, v25.16b
        sri     v13.16b, v14.16b, #4
        fcvtl   v14.4s, v15.4h
        fcvtl2  v15.4s, v15.8h
2:      // %d instructions, %d SIMD, %d cycles in the model
"""

TAIL_Q4K = """        b.ne    2b
        str     q24, [x1], #16          // rows 4g .. 4g+3
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
        ldr     x23, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #48
9:      ret
"""


FILE_HEAD = """// Generated by scripts/gen_a55_kernels.py; do not edit.
"""

HEAD_Q40 = """// matmul_q4_0_4x4_a55(const void *Wr x0, float *out x1, uint64 K x2, uint64 r0 x3,
//                     uint64 r1 x4): the Q4_0 GEMV of MM4X4Q4 (matmulq4.s) for
// the in-order A55, all loads 64 bits wide, one block pair of a 4-row group
// per iteration, list-scheduled (see the script). Bit-identical to MM4X4Q4.
        .text
matmul_q4_0_4x4_a55:
        cmp     x4, x3
        b.ls    9f
        stp     x19, x20, [sp, #-48]!
        stp     x21, x22, [sp, #16]
        str     x23, [sp, #32]
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4      // row stride
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x7, x2, #6              // block pairs
        ADR_L   x14, q8_xq
        ADR_L   x15, q8_xs
        movi    v23.16b, #0xF0
1:      mov     x11, x10
        mov     x13, x14
        mov     x16, x15
        movi    v24.4s, #0
        movi    v25.4s, #0
        mov     x17, x7
        ldr     q22, [x11]              // fp16 scales of the first pair
        ldp     q0, q1, [x11, #16]      // its k-groups
        ldp     q2, q3, [x11, #48]
        ldp     q4, q5, [x11, #80]
        ldp     q6, q7, [x11, #112]
        ldp     q16, q17, [x13]
        ldp     q18, q19, [x13, #32]
        ldr     d27, [x16]
2:      // %d instructions, %d SIMD, %d cycles in the model
"""

TAIL_Q40 = """        b.ne    2b
        fadd    v24.4s, v24.4s, v25.4s
        str     q24, [x1], #16          // rows 4g .. 4g+3
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
        ldr     x23, [sp, #32]
        ldp     x21, x22, [sp, #16]
        ldp     x19, x20, [sp], #48
9:      ret
"""


HEAD_Q4KB = """// matmul_q4k_4x4b_a55(const void *Wr x0, float *out x1, uint64 K x2, uint64 r0 x3,
//                     uint64 r1 x4): the batched Q4_K prefill kernel of MM4X4BQ4K
// (matmulq4.s) for the in-order A55: g_mm_b tokens, out[t] at out + t * g_mm_m4;
// the S_j, M_j table of a 4-row group built once for all token passes, then
// per pass of 4 tokens one super-block per iteration, all loads 64 bits wide,
// list-scheduled (see the script). Bit-identical to MM4X4BQ4K.
        .text
matmul_q4k_4x4b_a55:
        stp     x29, x30, [sp, #-96]!
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        sub     sp, sp, #(Q8_MAX_K / 256 * 256)    // table of S_j, M_j
        cmp     x4, x3
        b.ls    9f
        lsr     x5, x2, #1
        add     x5, x5, x2, lsr #4      // row stride
        lsl     x6, x5, #2              // group stride
        lsr     x7, x3, #2
        madd    x10, x7, x6, x0         // first group
        add     x1, x1, x3, lsl #2      // out of token 0, first row
        sub     x4, x4, x3
        lsr     x4, x4, #2              // groups
        lsr     x12, x2, #8             // super-blocks
        ADR_L   x19, g_mm_b
        ldr     x19, [x19]
        ADR_L   x20, g_mm_m4
        ldr     x20, [x20]
1:      mov     x11, x10                // the group's headers -> table
        mov     x3, sp
        mov     x17, x12
        movi    v25.16b, #0x0F
4:      Q4K_DECODE
        add     x11, x11, #512          // past the super-block's codes
        Q4K_SM2 v10, v12, 1
        stp     q20, q22, [x3], #32     // S_j, M_j of sub-block 0
        stp     q21, q23, [x3], #32     // 1
        Q4K_SM2 v10, v12, 0
        stp     q20, q22, [x3], #32
        stp     q21, q23, [x3], #32
        Q4K_SM2 v11, v13, 1
        stp     q20, q22, [x3], #32
        stp     q21, q23, [x3], #32
        Q4K_SM2 v11, v13, 0
        stp     q20, q22, [x3], #32
        stp     q21, q23, [x3], #32
        subs    x17, x17, #1
        b.ne    4b
        movi    v14.16b, #0x0F
        ADR_L   x14, q8b_xq             // token A slots
        ADR_L   x15, q8b_xs
        mov     x21, x1                 // out of token A
        mov     x22, x19                // tokens left
2:      mov     x13, x14                // x of tokens A, B (+XQ_STRIDE)
        mov     x7, #(2 * XQ_STRIDE)
        add     x23, x14, x7            // C, D
        mov     x16, x15                // x scales of A-D (+XS_STRIDE each)
        ldr     x8, =Q8B_XF_OFF
        add     x26, x15, x8            // scale * sum(x)
        mov     x11, x10                // weights
        mov     x0, sp                  // S_j, M_j of the group
        movi    v24.4s, #0
        movi    v25.4s, #0
        movi    v26.4s, #0
        movi    v27.4s, #0
        mov     x17, x12
        ldp     q0, q1, [x11, #64]      // codes of pair 0, k-groups 0-3
        ldp     q2, q3, [x11, #96]
        ldr     d6, [x13]               // x of its low sub-block, k-groups 0-3
        ldr     d7, [x13, #8]
        ldr     d8, [x13, #XQ_STRIDE]
        ldr     d9, [x13, #(XQ_STRIDE + 8)]
        ldr     d10, [x23]
        ldr     d11, [x23, #8]
        ldr     d12, [x23, #XQ_STRIDE]
        ldr     d13, [x23, #(XQ_STRIDE + 8)]
3:      // %d instructions, %d SIMD, %d cycles in the model
"""

TAIL_Q4KB = """        b.ne    3b
        str     q24, [x21]              // rows 4g .. 4g+3 of tokens A-D
        cmp     x22, #2
        b.lo    5f
        str     q25, [x21, x20]
        cmp     x22, #3
        b.lo    5f
        add     x7, x21, x20, lsl #1
        str     q26, [x7]
        cmp     x22, #4
        b.lo    5f
        add     x7, x7, x20
        str     q27, [x7]
        add     x21, x7, x20            // out of the next token A
        mov     x7, #XQ_STRIDE
        add     x14, x14, x7, lsl #2
        mov     x8, #XS_STRIDE
        add     x15, x15, x8, lsl #2
        subs    x22, x22, #4
        b.ne    2b
5:      add     x1, x1, #16
        add     x10, x10, x6
        subs    x4, x4, #1
        b.ne    1b
9:      add     sp, sp, #(Q8_MAX_K / 256 * 256)
        ldp     x27, x28, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .ltorg
"""


def main():
    with open(os.path.join(ROOT, 'aarch64', 'kernels_a55.s'), 'w') as f:
        f.write(FILE_HEAD)
        for name, build, head, tail in (('Q4_K', body_q4k, HEAD_Q4K, TAIL_Q4K),
                                        ('Q4_0', body_q40, HEAD_Q40, TAIL_Q40),
                                        ('Q4_K batched', body_q4kb, HEAD_Q4KB, TAIL_Q4KB)):
            code, start, late = build()
            lines, cycles = schedule(code, start, late)
            simd = sum(1 for c in code if c.cls == 'S')
            f.write('\n' + head % (len(code), simd, cycles))
            f.writelines(f'        {t}\n' for t in lines)
            f.write(tail)
            print(f'{name}: {len(code)} instructions, {simd} SIMD, {cycles} cycles in the model')


if __name__ == '__main__':
    main()
