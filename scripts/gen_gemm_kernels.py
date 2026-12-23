"""Write aarch64/matmulgn.s: the prompt's matrix products on the Cortex-A76,
4 rows by up to 8 tokens at a time, for passes of more than 4 tokens.

Every sum and every float step is that of the GEMVs of one x in
aarch64/matmul*.s, in their order, so the outputs are bit-identical.

The A76 has two SIMD pipes. SDOT, FMLA, FMUL, FSUB, AND and TBL run on both,
SCVTF and FCVTL on the first alone (4 lanes take it for two cycles), shifts on
the second alone (Arm's optimization guide for the Neoverse N1, the same core).
4 rows x 32 weights of a token need 8 SDOT, an FMUL, an FMLA and, for a minimum,
an FMLS, whatever the tile's shape. The tiles add one FSUB to that:
- the int32 sums start at the bits of 1.5 x 2^23, two of them by one load, and
  stay within 2^22 of it, so an FSUB leaves their exact floats: no SCVTF;
- a group of 4 rows is taken apart once for all tokens into a copy on the stack:
  int8 weights and the products of its scales with d (Q8_0 needs no copy);
- the fp16 scales of dense rows become f32 once a group: with the copy, or (Q8_0)
  in the group's first tile, which leaves them in a table for the others.

A tile holds as many tokens as the registers do: an output, a sum and an x each,
8 tokens; dense rows have two outputs a token (of the even and the odd blocks), 6
tokens. That shares the loads of the weights and a tile's start and end among
more tokens. B tokens make ceil(B / 8) or ceil(B / 6) tiles of the same size or
one token less, and nothing is computed for tokens that are not there.

Order: a group of rows at a time, all its tiles from the copy in L1; every other
group takes the tiles backwards, so its first one finds its x in L1. The rest of
the x come from L2. Meanwhile the tiles ask for the next group's lines, into L2.
The copy is not prefetched: it was just written.

The SIMD operations of a loop stand in the order written below; class Loop puts
the loads among them.

  python3 scripts/gen_gemm_kernels.py aarch64/matmulgn.s
"""
import sys

LEAD = 16                       # SIMD operations from a load to its value's first use, at most
NEXT = 3                        # lines of the next group that a tile's round asks for


class Val:
    """A value of a loop's round: its register and its load (base, symbol, offset; None: an operation makes
    it). after: the first operation its load may stand before (it reads what the round stores)."""

    def __init__(self, reg, load=None, size='q', after=None):
        self.reg, self.load, self.size, self.after = reg, load, size, after
        self.first = self.last = None


class Loop:
    """A loop's round: its SIMD operations in their order, and the loads among them, each as early as its
    register is free but at most LEAD operations before the first use. What that puts before the round's
    start goes to the end of the round before (and before the loop, for the first), except from the pointer
    `within`, which is never read past the last round's bytes."""

    def __init__(self, steps, within=None):
        self.steps, self.within = steps, within         # steps: bytes a round of each pointer
        self.ops, self.vals, self.pairs, self.others = [], [], [], {}

    def val(self, *a, **k):
        v = Val(*a, **k)
        self.vals.append(v)
        return v

    def op(self, name, *args):
        """an operation; arguments: text, or (a value or a register's number, what follows its name; 'q': the
        register as qN)"""
        k, out = len(self.ops), []
        for a in args:
            if isinstance(a, tuple):
                r = a[0]
                if isinstance(r, Val):
                    if r.first is None:
                        r.first = k
                    r.last = k
                    r = r.reg
                a = f'q{r}' if a[1] == 'q' else f'v{r}.{a[1]}'
            out.append(a)
        self.ops.append(name.ljust(8) + ', '.join(out))
        return k

    def pair(self, a, b):
        """two values that one LDP may load"""
        self.pairs.append((a, b))

    def also(self, at, text):
        """a scalar instruction or a prefetch before operation `at`"""
        self.others.setdefault(at, []).append(text)

    def place(self):
        n, by, items, paired = len(self.ops), {}, [], set()
        for v in self.vals:
            by.setdefault(v.reg, []).append(v)
        for vs in by.values():                  # no value may take a register that another one still needs
            vs.sort(key=lambda v: v.first)
            assert all(a.last <= b.first for a, b in zip(vs, vs[1:]))

        def free(v):                            # past the last use of what the register held before
            e = [w.last for w in by[v.reg] if w is not v and w.last < v.first]
            e = max(e) + 1 if e else max(w.last for w in by[v.reg]) + 1 - n
            if v.load and v.load[0] == self.within:
                e = max(e, 0)
            return e if v.after is None else max(e, v.after)

        for a, b in self.pairs:
            lo, hi = max(free(a), free(b)), min(a.first, b.first)
            if lo <= hi:
                items.append((lo, hi, (a, b)))
                paired |= {id(a), id(b)}
        items += [(free(v), v.first, (v,)) for v in self.vals if v.load and id(v) not in paired]
        used, self.before, first = {}, {k: [] for k in range(n)}, []
        self.ahead = {}                         # how far a pointer's loads reach into the next round
        for lo, hi, vs in sorted(items, key=lambda i: (i[1] - i[0], i[1])):
            assert lo <= hi
            want = max(lo, hi - LEAD)
            spots = list(range(want, lo - 1, -1)) + list(range(want + 1, hi + 1))
            most, at = 1, None                  # loads before one operation
            while at is None:
                at = next((s for s in spots if used.get(s % n, 0) < most), None)
                most += 1
            used[at % n] = used.get(at % n, 0) + 1
            self.before[at % n].append((at, self.load(vs, at < 0)))
            if at < 0:
                first.append((at, self.load(vs, False)))
                base, _, off = vs[0].load
                self.ahead[base] = max(self.ahead.get(base, 0), off + 16 * len(vs))
        self.first = [t for _, t in sorted(first)]

    def load(self, vs, ahead):
        base, sym, off = vs[0].load
        off += self.steps.get(base, 0) if ahead else 0
        where = f'({sym} + {off})' if sym and off else f'({sym})' if sym else str(off)
        return ('ldp' if len(vs) > 1 else 'ldr').ljust(8) + ', '.join(f'{v.size}{v.reg}' for v in vs) + \
            (f', [{base}, #{where}]' if sym or off else f', [{base}]')

    def lines(self):
        out = []
        for k, o in enumerate(self.ops):
            out += [t for _, t in sorted(self.before[k])] + self.others.get(k, []) + [o]
        return out + self.others.get(len(self.ops), [])


def text(lines):
    return ''.join(l + '\n' if l.endswith(':') or l.startswith('//') or not l else '        ' + l + '\n' for l in lines)


# ---------------------------------------------------------------------------------------------------------
# The tiles: 4 rows x n tokens, a round is a pair of sub-blocks (blocks) of 32 weights
#   x11 the copy (dense: or the group), x13 / x14 the x of tokens 0-3 / 4-7, x15, x16 their scales and sums,
#   x3 the table of the dense scales, x17 rounds, x9 what to ask for, up to x5, x12 gn_const, x21 the output
#   of token 0, x20 from token to token; clobbers x6
# A pair in the copy: the 8 vectors of the first sub-block, those of the second, then s: S of both; sm: S and
# M of the first, S and M of the second. d, e, f: the 272-byte pairs of blocks of repack_q8_0_4x4, with the
# scales from the table (d) or from the pair's fp16: e, a group's first tile, writes the table; f is its only
# one, with the GEMV's prefetch.
# ---------------------------------------------------------------------------------------------------------
def tile(kind, n):
    dense, m, conv = kind in 'def', kind == 'sm', kind in 'ef'
    size = 272 if dense else 320 if m else 288
    lp = Loop({'x11': size, 'x13': 64, 'x14': 64, 'x15': 8, 'x16': 8, 'x3': 32})
    nacc = 1 + dense                                    # outputs a token
    acc = [[nacc * t + h * dense for t in range(n)] for h in (0, 1)]
    sums, xr = [[b * n + t for t in range(n)] for b in (nacc, nacc + 1)]
    free = list(range((nacc + 2) * n, 31))              # v31: 1.5 x 2^23
    w = [free.pop() for _ in range(4)]
    if dense:
        s, half = [free.pop(), free.pop()], free.pop() if conv else None
    else:                                               # S, M, a token's sum; two where there is room
        s, mm, f = [free.pop()], [free.pop()] if m else [], [free.pop()] if m else []
        if len(free) >= 1 + m:
            s.append(free.pop())
            if m:
                mm.append(free.pop())
        if m and free:
            f.append(free.pop())
        while len(free) >= 4 and len(w) < 8:
            w += [free.pop(), free.pop()]
    x2 = {t: free.pop() for t in range(n) if free}      # a second register for a token's x

    def of(t, base, stride):                            # token t's slot, within an LDR's reach
        t -= 4 * (base == 'x14')
        return f'{t} * {stride}' if t > 1 else stride if t else ''

    W = {}
    for h in (0, 1):
        for k in range(8):
            W[h, k] = lp.val(w[(8 * h + k) % len(w)], ('x11', '', 16 * dense + 128 * h + 16 * k))
        for k in range(0, 8, 2):
            lp.pair(W[h, k], W[h, k + 1])
    if conv:
        f16, S = lp.val(half, ('x11', '', 0)), [lp.val(r) for r in s]
    elif dense:
        S = [lp.val(s[h], ('x3', '', 16 * h)) for h in (0, 1)]
    else:
        S = [lp.val(s[h % len(s)], ('x11', '', 256 + (16 << m) * h)) for h in (0, 1)]
    if m:
        M = [lp.val(mm[h % len(mm)], ('x11', '', 272 + 32 * h)) for h in (0, 1)]
        lp.pair(S[0], M[0])
        lp.pair(S[1], M[1])
    elif not conv and len(s) > 1:
        lp.pair(*S)
    for h in (0, 1):
        sm = [lp.val(sums[t], ('x12', '', 0)) for t in range(n)]
        for t in range(0, n - 1, 2):
            lp.pair(sm[t], sm[t + 1])
        for k in range(8):
            if k % 4 == 0:
                x = []
                for t in range(n):
                    b = 'x13' if t < 4 else 'x14'
                    x.append(lp.val(x2[t] if t in x2 and k else xr[t], (b, of(t, b, 'XQ_STRIDE'), 32 * h + 4 * k)))
            for t in range(n):
                lp.op('sdot', (sm[t], '4s'), (W[h, k], '16b'), (x[t], f'4b[{k % 4}]'))
            if conv and h == 0 and k == 2:
                lp.op('fcvtl', (S[0], '4s'), (f16, '4h'))
            if conv and h == 0 and k == 4:
                lp.op('fcvtl2', (S[1], '4s'), (f16, '8h'))
            if kind == 'e' and h == 0 and k == 7:
                lp.op('stp', (S[0], 'q'), (S[1], 'q'), '[x3]')
        for t0 in range(0, n, 2):                       # the float steps of two tokens at a time
            ts = range(t0, min(n, t0 + 2))
            z = {t: lp.val(xr[t], ('x15', of(t, 'x15', 'XS_STRIDE'), 4 * h), 's') for t in ts}
            for t in ts:
                lp.op('fmul', (z[t], '4s'), (S[h], '4s'), (z[t], 's[0]'))
            for t in ts:
                lp.op('fsub', (sm[t], '4s'), (sm[t], '4s'), 'v31.4s')
            for t in ts:
                lp.op('fmla', (acc[h][t], '4s'), (sm[t], '4s'), (z[t], '4s'))
            for t in ts if m else ():
                q = lp.val(f[t % len(f)], ('x16', of(t, 'x16', 'XS_STRIDE'), 4 * h), 's')
                lp.op('fmls', (acc[h][t], '4s'), (M[h], '4s'), (q, 's[0]'))
    lp.place()
    assert not dense or lp.ahead.get('x11', 0) <= 80    # as far past the last group as BLK4 reads
    end = len(lp.ops)
    lines = -(-size // 64) if kind == 'f' else NEXT
    for i in range(lines):
        lp.also((2 * i + 1) * end // (2 * lines), 'prfm    ' + ('pldl1strm' if kind == 'f' else 'pldl2keep') +
                ', [x9' + (f', #{64 * i}]' if i else ']'))
    lp.also(end, f'add     x9, x9, #{size if kind == "f" else 64 * NEXT}')
    if kind != 'f':
        lp.also(end, 'cmp     x9, x5')
        lp.also(end, 'csel    x9, x9, x5, lo')
    lp.also(end, 'subs    x17, x17, #1')
    for b in ['x11', 'x13'] + ['x14'] * (n > 4) + ['x15'] + ['x16'] * m + ['x3'] * (kind in 'de'):
        lp.also(end, f'add     {b}, {b}, #{lp.steps[b]}')
    regs = sorted({a for h in acc for a in h})
    out = ['.balign 32', f'gn_{kind}{n}:', 'ldr     q31, [x12]'] + [f'movi    v{a}.4s, #0' for a in regs] + lp.first
    out += ['3:'] + lp.lines() + ['b.ne    3b', 'mov     x6, x21']
    if dense:
        out += [f'fadd    v{a}.4s, v{a}.4s, v{b}.4s' for a, b in zip(*acc)]
    return text(out + [f'st1     {{v{a}.4s}}, [x6], x20' for a in acc[0]] + ['ret', ''])


# ---------------------------------------------------------------------------------------------------------
# Taking a group apart: x11 the group, x13 the copy, x3 the table of the dense scales, x17 rounds, x8 bytes to
# ask ahead for, x12 gn_const, 32 bytes at [x29, #GN_TMP]; clobbers x7
# ---------------------------------------------------------------------------------------------------------
def weave(units):
    """units: (slot, stages): stage k of a unit runs in slot + k; in a slot the older units go first"""
    for t in range(max(at + len(st) for at, st in units)):
        for at, st in sorted(units, key=lambda u: u[0]):
            if 0 <= t - at < len(st):
                st[t - at]()


def unpacked(lp, src, head):
    lp.place()
    n, k = len(lp.ops), -(-src // 64)                   # every line of the group is asked for
    for i in range(k):
        lp.also((2 * i + 1) * n // (2 * k), 'prfm    pldl1keep, [x7' + (f', #{64 * i}]' if i else ']'))
    lp.also(n, 'subs    x17, x17, #1')
    for b, step in lp.steps.items():
        lp.also(n, f'add     {b}, {b}, #{step}')
    lp.also(n, f'add     x7, x7, #{src}')
    return ['add     x7, x11, x8'] + head + lp.first + ['4:'] + lp.lines() + ['b.ne    4b']


def unpack_iq4xs():
    """a round: a super-block; a pair in the copy: [values of the first][of the second][S of both]. S = sc d:
    sc added to the bits of 1.5 x 2^23 makes the float of the sum, and an FMLA of it and d onto -1.5 x 2^23 d
    leaves sc d with one rounding, as SCVTF and FMUL do"""
    lp = Loop({'x11': 576, 'x13': 1152}, 'x11')
    v, op = lp.val, lp.op
    head = ['add     x13, x13, #512', 'movi    v31.16b, #0x0F',
            'ldp     q30, q29, [x12, #GN_KV]',          # the 16 values; -1.5 x 2^23
            'ldr     q28, [x12]']                       # 1.5 x 2^23
    d, t = v(27, ('x11', '', 32), 'd'), v(24)
    sc = [v(25 + h, ('x11', '', 16 * h)) for h in (0, 1)]
    lp.pair(*sc)
    mark = {}

    def to(pair, o):                                    # (STP reaches 1008 bytes)
        return f'[x13, #{pair * 288 + o - 512}]'

    def store_d():
        mark['at'] = op('stp', (t, 'q'), (t, 'q'), '[x29, #GN_TMP]') + 1

    def codes(u):                                       # two k-groups of both sub-blocks
        p, q = u // 4, u % 4
        r = [4 * (u % 5) + i for i in range(4)]
        a, b = v(r[0], ('x11', '', 64 + 32 * u)), v(r[1], ('x11', '', 80 + 32 * u))
        lp.pair(a, b)
        la, lb = v(r[2]), v(r[3])

        def s0():
            op('and', (la, '16b'), (a, '16b'), 'v31.16b')
            op('and', (lb, '16b'), (b, '16b'), 'v31.16b')
            op('ushr', (a, '16b'), (a, '16b'), '#4')
            op('ushr', (b, '16b'), (b, '16b'), '#4')

        def s1():
            for z in (la, lb, a, b):
                op('tbl', (z, '16b'), '{v30.16b}', (z, '16b'))

        def s2():
            op('stp', (la, 'q'), (lb, 'q'), to(p, 32 * q))
            op('stp', (a, 'q'), (b, 'q'), to(p, 128 + 32 * q))
        return [s0, s1, s2]

    def scales(p):                                      # S of both sub-blocks of pair p
        lo, hi, s = v(20), v(21), []

        def s0():
            op('sxtl' if p % 2 == 0 else 'sxtl2', (lo, '8h'), (sc[p // 2], '8b' if p % 2 == 0 else '16b'))
            op('saddw2', (hi, '4s'), 'v28.4s', (lo, '8h'))
            op('saddw', (lo, '4s'), 'v28.4s', (lo, '4h'))

        def s1():
            s[:] = [v(22 + h, ('x29', 'GN_TMP', 16 * h), after=mark['at']) for h in (0, 1)]
            lp.pair(*s)
            op('fmla', (s[0], '4s'), (lo, '4s'), (d, '4s'))
            op('fmla', (s[1], '4s'), (hi, '4s'), (d, '4s'))
        return [s0, s1, lambda: op('stp', (s[0], 'q'), (s[1], 'q'), to(p, 256))]
    weave([(0, [lambda: op('fcvtl', (d, '4s'), (d, '4h')),
                lambda: op('fmul', (t, '4s'), (d, '4s'), 'v29.4s'), store_d])] +
          [(u, codes(u)) for u in range(16)] + [(5 + 3 * p, scales(p)) for p in range(4)])
    return unpacked(lp, 576, head)


def header_k(lp):
    """a super-block's header (Q4_K, Q5_K): bytes sc and m of sub-blocks 0-3 (v0, v2) and 4-7 (v3, v5), d and
    dmin (v6, v7); needs v30 = 0x3F, v31 = 0x0F"""
    v, op = lp.val, lp.op
    h = [v(r, ('x11', '', 16 * i)) for i, r in enumerate((0, 3, 6, 7))]
    lp.pair(h[0], h[1])
    lp.pair(h[2], h[3])
    sc, mn, d, dm = [v(0), v(3)], [v(2), v(5)], v(6), v(7)

    def h0():
        op('ushr', (mn[0], '16b'), (h[0], '16b'), '#2')         # m: its high bits at 4-5, 6-7 clear
        op('and', (sc[0], '16b'), (h[0], '16b'), 'v30.16b')
        op('ushr', (mn[1], '16b'), (h[1], '16b'), '#2')
        op('and', (sc[1], '16b'), (h[1], '16b'), 'v30.16b')

    def h1():
        op('bit', (mn[0], '16b'), (h[2], '16b'), 'v31.16b')     # and the low ones
        op('sri', (mn[1], '16b'), (h[2], '16b'), '#4')
        op('fcvtl', (d, '4s'), (h[3], '4h'))
        op('fcvtl2', (dm, '4s'), (h[3], '8h'))
    return sc, mn, d, dm, [h0, h1]


def to_k(pair, o):                                      # a pair in the copy: [codes of the first][of the
    return f'[x13, #{pair * 320 + o - 512}]'            # second][S, M][S, M]


def unpack_q4k():
    """a round: a super-block. S = sc d and M = m dmin: ZIPs with zeros and 0x4B00 make the float 2^23 + sc of
    a byte, exactly, and FSUB and FMUL leave sc d with one rounding, as UCVTF and FMUL do"""
    lp = Loop({'x11': 576, 'x13': 1280}, 'x11')
    v, op = lp.val, lp.op
    head = ['add     x13, x13, #512', 'movi    v31.16b, #0x0F',
            'ldr     q30, [x12, #GN_K3F]', 'ldr     q29, [x12, #GN_K23]',       # 0x3F; 2^23
            'movi    v1.16b, #0', 'movi    v4.8h, #0x4B, lsl #8']
    sc, mn, d, dm, stages = header_k(lp)

    def scales(p):                                      # of both sub-blocks of pair p
        z = [v(r) for r in ((9, 10, 11, 12), (13, 26, 27, 28))[p % 2]]      # S, M of the first, of the second

        def s0():
            for i, y in ((0, sc[p // 2]), (1, mn[p // 2])):     # the bytes of both between zeros
                op('zip1' if p % 2 == 0 else 'zip2', (z[i], '16b'), (y, '16b'), 'v1.16b')

        def s1():
            for i in (0, 1):                            # under 0x4B00
                op('zip2', (z[2 + i], '8h'), (z[i], '8h'), 'v4.8h')
                op('zip1', (z[i], '8h'), (z[i], '8h'), 'v4.8h')

        def s2():
            for y in z:
                op('fsub', (y, '4s'), (y, '4s'), 'v29.4s')

        def s3():
            for i, y in enumerate(z):
                op('fmul', (y, '4s'), (y, '4s'), ((d, dm)[i % 2], '4s'))

        def s4():
            op('stp', (z[0], 'q'), (z[1], 'q'), to_k(p, 256))
            op('stp', (z[2], 'q'), (z[3], 'q'), to_k(p, 288))
        return [s0, s1, s2, s3, s4]

    def codes(u):                                       # two k-groups of both sub-blocks
        p, q = u // 4, u % 4
        r = [14 + 4 * (u % 3) + i for i in range(4)]
        a, b = v(r[0], ('x11', '', 64 + 32 * u)), v(r[1], ('x11', '', 80 + 32 * u))
        lp.pair(a, b)
        la, lb = v(r[2]), v(r[3])

        def s0():
            op('and', (la, '16b'), (a, '16b'), 'v31.16b')
            op('ushr', (a, '16b'), (a, '16b'), '#4')
            op('and', (lb, '16b'), (b, '16b'), 'v31.16b')
            op('ushr', (b, '16b'), (b, '16b'), '#4')

        def s1():
            op('stp', (la, 'q'), (lb, 'q'), to_k(p, 32 * q))
            op('stp', (a, 'q'), (b, 'q'), to_k(p, 128 + 32 * q))
        return [s0, s1]
    weave([(0, stages)] + [(u, codes(u)) for u in range(16)] + [(3 + 3 * p, scales(p)) for p in range(4)])
    return unpacked(lp, 576, head)


def unpack_q5k():
    """a round: a super-block. The loop has more SIMD operations than Q4_K's, so S and M take fewer and two
    loads each: a TBL makes the float 2^23 + sc, an FMLA of it and d onto -2^23 d leaves sc d with one
    rounding. The fifth bits: TBL makes of a nibble of them the bit 4 of a k-group's codes"""
    lp = Loop({'x11': 704, 'x13': 1280}, 'x11')
    v, op = lp.val, lp.op
    head = ['add     x13, x13, #512', 'movi    v31.16b, #0x0F',
            'ldp     q30, q29, [x12, #GN_K3F]',         # 0x3F; -2^23
            'ldr     q1, [x12, #GN_K23]', 'mov     v4.16b, v1.16b',     # 2^23, between sc and m for TBL
            'ldp     q24, q25, [x12, #GN_BIT]', 'ldp     q26, q27, [x12, #(GN_BIT + 32)]']
    sc, mn, d, dm, stages = header_k(lp)
    t0, t1, mark, bits = v(8), v(9), {}, {}

    def h2():
        op('fmul', (t0, '4s'), (d, '4s'), 'v29.4s')
        op('fmul', (t1, '4s'), (dm, '4s'), 'v29.4s')

    def h3():
        mark['at'] = op('stp', (t0, 'q'), (t1, 'q'), '[x29, #GN_TMP]') + 1

    def scales(j):                                      # S and M of sub-block j
        i = [v(8 + z, ('x12', 'GN_IDX', 32 * (j % 4) + 16 * z)) for z in (0, 1)]
        lp.pair(*i)
        s, k = [], 3 * (j // 4)

        def s0():
            op('tbl', (i[0], '16b'), f'{{v{k}.16b, v{k + 1}.16b}}', (i[0], '16b'))
            sc[j // 4].last = len(lp.ops) - 1
            op('tbl', (i[1], '16b'), f'{{v{k + 1}.16b, v{k + 2}.16b}}', (i[1], '16b'))
            mn[j // 4].last = len(lp.ops) - 1

        def s1():
            s[:] = [v(10 + z, ('x29', 'GN_TMP', 16 * z), after=mark['at']) for z in (0, 1)]
            lp.pair(*s)
            op('fmla', (s[0], '4s'), (i[0], '4s'), (d, '4s'))
            op('fmla', (s[1], '4s'), (i[1], '4s'), (dm, '4s'))
        return [s0, s1, lambda: op('stp', (s[0], 'q'), (s[1], 'q'), to_k(j // 2, 256 + 32 * (j % 2)))]

    def codes(u):                                       # two k-groups of both sub-blocks
        p, q = u // 4, u % 4
        at, r = 64 + 160 * p, [12 + 6 * (u % 2) + i for i in range(6)]
        a, b = v(r[0], ('x11', '', at + 32 * q)), v(r[1], ('x11', '', at + 32 * q + 16))
        lp.pair(a, b)
        if q % 2 == 0:                                  # the fifth bits of k-groups 0-3, 4-7
            bits[u // 2] = v(28, ('x11', '', at + 128 + 8 * q))
        x = bits[u // 2]
        z = [v(r[2 + i]) for i in range(4)]             # (the last: first the nibbles)

        def s0():
            if q % 2 == 0:
                op('and', (z[3], '16b'), (x, '16b'), 'v31.16b')
            else:
                op('ushr', (z[3], '16b'), (x, '16b'), '#4')

        def s1():
            for i in range(4):
                op('tbl', (z[i], '16b'), f'{{v{24 + i}.16b}}', (z[3], '16b'))

        def s2():
            op('bit', (z[0], '16b'), (a, '16b'), 'v31.16b')
            op('sri', (z[1], '16b'), (a, '16b'), '#4')
            op('bit', (z[2], '16b'), (b, '16b'), 'v31.16b')
            op('sri', (z[3], '16b'), (b, '16b'), '#4')

        def s3():
            op('stp', (z[0], 'q'), (z[2], 'q'), to_k(p, 32 * q))
            op('stp', (z[1], 'q'), (z[3], 'q'), to_k(p, 128 + 32 * q))
        return [s0, s1, s2, s3]
    weave([(0, stages + [h2, h3])] + [(2 * u, codes(u)) for u in range(16)] +
          [(6 + 3 * j, scales(j)) for j in range(8)])
    return unpacked(lp, 704, head)


def dense_scales(lp):
    """a pair's 8 scales as f32, times the power of two in v30, into the table at x3"""
    v, op = lp.val, lp.op
    f16, s = v(26, ('x11', '', 0)), [v(27), v(28)]

    def f0():
        op('fcvtl', (s[0], '4s'), (f16, '4h'))
        op('fcvtl2', (s[1], '4s'), (f16, '8h'))

    def f1():
        for z in s:
            op('fmul', (z, '4s'), (z, '4s'), 'v30.4s')
    return 0, [f0, f1, lambda: op('stp', (s[0], 'q'), (s[1], 'q'), '[x3]')]


def unpack_q6_0():
    """a round: a pair of blocks, into the layout of repack_q8_0_4x4: 4 times the codes, a quarter of the
    scales"""
    lp = Loop({'x11': 208, 'x13': 272, 'x3': 32}, 'x11')
    v, op = lp.val, lp.op

    def quad(u):                                        # 4 k-groups: c0-c2 as they lie, c3 from their low bits
        r = [6 * (u % 4) + i for i in range(6)]
        a, b, c = [v(r[i], ('x11', '', 16 + 48 * u + 16 * i)) for i in range(3)]
        lp.pair(a, b)
        z, c3 = [v(r[3 + i]) for i in range(3)], v(24 + u % 2)

        def s0():
            op('and', (z[0], '16b'), (a, '16b'), 'v31.16b')
            op('shl', (c3, '16b'), (c, '16b'), '#2')            # 4 c3: its bits 0-1, 2-3 and 4-5
            op('and', (z[1], '16b'), (b, '16b'), 'v31.16b')
            op('and', (z[2], '16b'), (c, '16b'), 'v31.16b')
            op('sli', (c3, '16b'), (b, '16b'), '#4')

        def s1():
            op('stp', (z[0], 'q'), (z[1], 'q'), f'[x13, #{16 + 64 * u}]')
            op('sli', (c3, '16b'), (a, '16b'), '#6')
        return [s0, s1, lambda: op('stp', (z[2], 'q'), (c3, 'q'), f'[x13, #{48 + 64 * u}]')]
    weave([dense_scales(lp)] + [(u, quad(u)) for u in range(4)])
    return unpacked(lp, 208, ['movi    v31.16b, #0xFC', 'fmov    v30.4s, #0.25'])


def unpack_q5_0():
    """the same: 8 times the codes, an eighth of the scales"""
    lp = Loop({'x11': 176, 'x13': 272, 'x3': 32}, 'x11')
    v, op = lp.val, lp.op

    def block(h):                                       # 8 k-groups: c0-c4 as they lie, c5-c7 from the low bits
        r = [13 * h + i for i in range(13)]
        at, out = 16 + 80 * h, 16 + 128 * h
        c = [v(r[i], ('x11', '', at + 16 * i)) for i in range(5)]
        lp.pair(c[0], c[1])
        lp.pair(c[2], c[3])
        z, w = [v(r[5 + i]) for i in range(7)], v(r[12])

        def s0():
            for i in range(4):
                op('and', (z[i], '16b'), (c[i], '16b'), 'v31.16b')

        def s1():
            op('and', (z[4], '16b'), (c[4], '16b'), 'v31.16b')
            op('shl', (z[5], '16b'), (c[1], '16b'), '#3')       # c5: p1's bits 0-1, p0's 0-2
            op('add', (w, '16b'), (c[1], '16b'), (c[1], '16b')) # (p1's bit 2, c7's bit 1, at 3)
            op('shl', (z[6], '16b'), (c[3], '16b'), '#3')       # c6: p3's bits 0-1, p2's 0-2

        def s2():
            op('stp', (z[0], 'q'), (z[1], 'q'), f'[x13, #{out}]')
            op('bit', (w, '16b'), (c[3], '16b'), 'v29.16b')     # (p3's bit 2, c7's bit 0, at 2)
            op('sli', (z[5], '16b'), (c[0], '16b'), '#5')
            op('stp', (z[2], 'q'), (z[3], 'q'), f'[x13, #{out + 32}]')
            op('sli', (z[6], '16b'), (c[2], '16b'), '#5')

        def s3():
            op('add', (w, '16b'), (w, '16b'), (w, '16b'))       # c7's bits 0-1 at 3-4
            op('stp', (z[4], 'q'), (z[5], 'q'), f'[x13, #{out + 64}]')
            op('and', (w, '16b'), (w, '16b'), 'v31.16b')
            op('sli', (w, '16b'), (c[4], '16b'), '#5')          # and 2-4
        return [s0, s1, s2, s3, lambda: op('stp', (z[6], 'q'), (w, 'q'), f'[x13, #{out + 96}]')]
    weave([dense_scales(lp)] + [(2 * h, block(h)) for h in (0, 1)])
    return unpacked(lp, 176, ['movi    v31.16b, #0xF8', 'fmov    v30.4s, #0.125', 'movi    v29.16b, #4'])


# ---------------------------------------------------------------------------------------------------------
# The kernels
# ---------------------------------------------------------------------------------------------------------
class Kind:
    def __init__(self, key, quarters, tokens, tiles, unpack=None, blocks=1, copy=0, table=0, own=False):
        self.key, self.quarters = key, quarters         # a group of 4 rows: quarters * K / 4 bytes
        self.tokens, self.tiles = tokens, tiles         # of the largest tile; the tiles: a group's first (or
                                                        # only one), the later ones
        self.unpack, self.blocks = unpack, blocks       # the loop that writes the copy, pairs a round
        self.copy, self.table = copy, table             # bytes on the stack a pair: the copy, the f32 scales
        self.own = own                                  # with the entry for a thread's own slots


KINDS = [Kind('iq4xs', 9, 8, ['s'], unpack_iq4xs, 4, 288, own=True),
         Kind('q4k', 9, 8, ['sm'], unpack_q4k, 4, 320, own=True),
         Kind('q5k', 11, 8, ['sm'], unpack_q5k, 4, 320, own=True),
         Kind('q8_0', 17, 6, ['f', 'e', 'd'], table=32),
         Kind('q6_0', 13, 6, ['d'], unpack_q6_0, 1, 272, 32),
         Kind('q5_0', 11, 6, ['d'], unpack_q5_0, 1, 272, 32)]


def kernel(k):
    """x10 the group, x0 its bytes, x4 groups left, x1 their outputs of token 0, x2 pairs of blocks, x8 bytes to
    ask ahead for, x9 the lines asked for, x23 tiles, x24 the current one in their list, x25 to the next"""
    big = f'Q8_MAX_K / 64 * {k.copy + k.table}'
    copy = f'add     %s, sp, #(Q8_MAX_K / 64 * {k.table})' if k.table else 'mov     %s, sp'     # above the table
    o = [f'gn_{k.key}:',
         'cmp     x4, x3', 'b.ls    9f',
         'stp     x29, x30, [sp, #-GN_FRAME]!', 'stp     x19, x20, [sp, #16]', 'stp     x21, x22, [sp, #32]',
         'stp     x23, x24, [sp, #48]', 'stp     x25, x26, [sp, #64]', 'stp     x27, x28, [sp, #80]',
         'mov     x29, sp']
    if k.copy:
        o += [f'.if     ({big}) % 4096', '.error  "sub sp, #n, lsl #12 takes whole pages"', '.endif',
              f'sub     x12, sp, #({big} / 4096 + 1), lsl #12',
              'and     sp, x12, #~4095         // the copy at a page\'s start']
    else:
        o += [f'sub     x12, sp, #({big})        // the scales as f32', 'and     sp, x12, #~63']
    o += [f'mov     x6, #{k.quarters}', 'mul     x6, x6, x2',
          'lsr     x6, x6, #2              // bytes of a group',
          'lsr     x3, x3, #2',
          'madd    x10, x3, x6, x0         // group of row r0',
          'mov     x0, x6',
          'add     x1, x1, x3, lsl #4      // out of token 0, row r0',
          'lsr     x4, x4, #2',
          'sub     x4, x4, x3              // groups',
          'lsr     x2, x2, #6              // pairs of blocks',
          *(['cbz     x5, 7f', 'ldp     x20, x26, [x5, #8]      // a call\'s own slots and outputs',
             'ldr     x27, [x5, #24]', 'b       8f', '7:'] if k.own else []),
          'ADR_L   x20, g_mm_m4', 'ldr     x20, [x20]', 'ADR_L   x26, q8b_xq', 'ADR_L   x27, q8b_xs',
          *(['8:'] if k.own else []), 'ADR_L   x12, gn_const',
          f'add     x23, x9, #{k.tokens - 1}'.ljust(32) + f'// tiles of up to {k.tokens} tokens']
    if k.tokens == 8:
        o += ['lsr     x23, x23, #3']
    else:
        o += [f'mov     x6, #{k.tokens}', 'udiv    x23, x23, x6']
    many = len(k.tiles) > 1
    if many:
        o += ['cmp     x23, #1', 'csel    x8, x7, x8, eq          // one tile a group: the GEMV\'s prefetch']
    o += ['udiv    x6, x9, x23             // x6 tokens each, the first x7 tiles one more',
          'msub    x7, x6, x23, x9',
          f'ADR_L   x19, gn_tab_{k.tiles[-1]}']
    if many:
        o += [f'ADR_L   x22, gn_tab_{k.tiles[1]}', f'ADR_L   x21, gn_tab_{k.tiles[0]}', 'csel    x22, x21, x22, eq']
    o += ['add     x24, x29, #GN_LIST      // the list of the tiles: the slots of their x,',
          'mov     x25, x24                // their code (as a group\'s first, later), outputs',
          'mov     x21, #0', 'mov     x28, x23',
          '5:', 'cmp     x7, #0', 'cinc    x3, x6, ne', 'csetm   x9, ne', 'add     x7, x7, x9',
          'stp     x26, x27, [x25]',
          f'ldr     x11, [{"x22" if many else "x19"}, x3, lsl #3]', 'ldr     x13, [x19, x3, lsl #3]',
          'stp     x11, x13, [x25, #16]', 'str     x21, [x25, #32]', 'add     x25, x25, #GN_ITEM',
          'mov     x9, #XQ_STRIDE', 'madd    x26, x3, x9, x26', 'mov     x9, #XS_STRIDE', 'madd    x27, x3, x9, x27',
          'madd    x21, x3, x20, x21', 'subs    x28, x28, #1', 'b.ne    5b',
          'mov     x25, #GN_ITEM           // from tile to tile, backwards in every other',
          'cmp     x8, x0                  // group: its first x are those just used',
          'csel    x8, x8, x0, lo          // the first group: its first x8 bytes now',
          'mov     x6, x10', 'add     x7, x10, x8',
          '0:', 'prfm    pldl2keep, [x6]', 'add     x6, x6, #64', 'cmp     x6, x7', 'b.lo    0b',
          'add     x9, x10, x0             // the tiles ask for the next group' if k.copy else
          'mov     x9, x7                  // the tiles go on, to the end of the next group',
          '1:']
    if k.copy:
        o += ['mov     x11, x10                // take the group apart', copy % 'x13'] + ['mov     x3, sp'] * bool(k.table)
        o += ['lsr     x17, x2, #2' if k.blocks == 4 else 'mov     x17, x2'] + k.unpack()
        o += ['mov     x8, #512                // the later groups come from L2']
    o += ['add     x5, x10, x0', 'add     x6, x5, x0', 'cmp     x4, #1',
          'csel    x5, x5, x6, eq          // nothing after the last one',
          f'sub     x5, x5, #{64 * NEXT}', 'mov     x28, x23',
          'ldr     x7, [x24, #16]', 'b       3f',
          '2:', 'add     x24, x24, x25', 'ldr     x7, [x24, #24]',
          '3:', 'ldp     x13, x15, [x24]', 'ldr     x21, [x24, #32]',
          'mov     x6, #XQ_STRIDE', 'add     x14, x13, x6, lsl #2',
          'mov     x6, #XS_STRIDE', 'add     x16, x15, x6, lsl #5    // q8b_xf - q8b_xs: 32 slots',
          'add     x21, x21, x1', copy % 'x11' if k.copy else 'mov     x11, x10'] + ['mov     x3, sp'] * bool(k.table)
    o += ['mov     x17, x2', 'blr     x7', 'subs    x28, x28, #1', 'b.ne    2b', 'neg     x25, x25',
          'add     x1, x1, #16', 'add     x10, x10, x0', 'subs    x4, x4, #1', 'b.ne    1b',
          'mov     sp, x29',
          'ldp     x27, x28, [sp, #80]', 'ldp     x25, x26, [sp, #64]', 'ldp     x23, x24, [sp, #48]',
          'ldp     x21, x22, [sp, #32]', 'ldp     x19, x20, [sp, #16]', 'ldp     x29, x30, [sp], #GN_FRAME',
          '9:', 'ret', '']
    return text(o)


# by the A76 threads (1, 2, 3, 4 or more): bytes of a call's first group asked for ahead; with one tile a group,
# of all of them, as the GEMV does
THREADS = ('1', 12288, 6144), ('2', 6144, 3072), ('3', 4096, 1536), ('', 3072, 'PF4')


def entries(name, key, direct=None, alone=False):
    """name{1,2,3,}; direct: the kernels for up to 4 tokens, with them also name_c, a call with slots and outputs
    of its own; alone: with tiles that are a group's only one"""
    out = []
    if direct:
        out += [f'.global {name[:-1]}c', f'{name[:-1]}c:', 'ldr     x9, [x5]', f'mov     x8, #{THREADS[-1][1]}',
                f'b       gn_{key}']
    for th, ahead, one in THREADS:
        out += [f'.global {name}{th}', f'{name}{th}:', 'ADR_L   x9, g_mm_b', 'ldr     x9, [x9]', f'mov     x8, #{ahead}']
        out += [f'mov     x7, #{one}'] * alone
        if direct:
            out += ['cmp     x9, #4', f'b.ls    {direct}{th}', 'mov     x5, #0']
        out += [f'b       gn_{key}']
    return text(out + [''])


HEAD = '''// ============================================================================
// matmulgn.s: the prompt's matrix products on the Cortex-A76, 4 rows by up to 8
// tokens at a time.
//
// Written by scripts/gen_gemm_kernels.py, which describes them. Do not edit.
//
// void matmul_{iq4xs,q4k,q5k}_4x4b_u{1,2,3,}, matmul_q8_0_4x4b_pf{1,2,3,},
// matmul_{q6_0,q5_0}_4x4m_pf{1,2,3,}(const void *w x0, float *out x1, uint64 K x2,
// uint64 r0 x3, uint64 r1 x4), by the A76 threads: rows r0 .. r1 (multiples of
// 4) of the repacked matrix w times the g_mm_b tokens of the q8b slots, token
// t's outputs at out + t * g_mm_m4. The first three pass up to 4 tokens on to
// matmul_*_4x4b_pf*; the callers of the last do. Clobbers x5-x17, v0-v31
// (v8-v15 whole), x30; up to 88 KiB of stack below its frame.
// void matmul_{iq4xs,q4k,q5k}_4x4b_c(w x0, out x1, K x2, r0 x3, r1 x4, const
// uint64 own[4] x5): the same for own[0] tokens, 5 or more, whose slots start
// at own[2] (int8, XQ_STRIDE apart) and own[3] (scales, XS_STRIDE apart, and
// Q8B_XF_OFF bytes on the sums), token t's outputs at out + t * own[1]:
// threads that run matrix products of their own at a time (moe.s).
// ============================================================================
        .include "constants.s"

        .equ GN_TMP, 96                         // in the frame: 32 bytes of the unpacking,
        .equ GN_LIST, 128                       // the list of the tiles
        .equ GN_ITEM, 48
        .equ GN_FRAME, GN_LIST + 6 * GN_ITEM
        .if MAX_BATCH > 36
        .error "GN_LIST: 6 tiles of 6 tokens"
        .endif
        .if Q8B_XF_OFF != 32 * XS_STRIDE
        .error "the kernels take q8b_xf 32 slots after q8b_xs"
        .endif

        .section .rodata
        .balign 64
gn_const:                                       // the sums' start: 1.5 x 2^23
        .rept 8
        .word 0x4B400000
        .endr
        .equ GN_KV, . - gn_const                // IQ4_XS's 16 values
        .byte -127, -104, -83, -65, -49, -35, -22, -10
        .byte 1, 13, 25, 38, 53, 69, 89, 113
        .rept 4                                 // -1.5 x 2^23
        .word 0xCB400000
        .endr
        .equ GN_K3F, . - gn_const               // the 6 bits of a scale
        .fill 16, 1, 0x3F
        .rept 4                                 // -2^23
        .word 0xCB000000
        .endr
        .equ GN_K23, . - gn_const               // 2^23
        .rept 4
        .word 0x4B000000
        .endr
        .balign 32
'''


def data():
    b = lambda v: '        .byte ' + ', '.join(map(str, v)) + '\n'
    out = ['        // TBL, by sub-block (mod 4): the 4 rows\' bytes under the exponent byte of 2^23,\n'
           '        // the scale\'s from {bytes, 2^23}, the minimum\'s from {2^23, bytes}\n'
           '        .equ GN_IDX, . - gn_const\n']
    for j in range(4):
        out.append(b(sum(([4 * j + r, 16, 16, 19] for r in range(4)), [])))
        out.append(b(sum(([16 + 4 * j + r, 0, 0, 3] for r in range(4)), [])))
    out.append('        .equ GN_BIT, . - gn_const               // bit k of a nibble as 0x10\n')
    out += [b((i >> k & 1) << 4 for i in range(16)) for k in range(4)]
    out.append('        .balign 8\n')
    for tab, lo, hi in ('s', 4, 8), ('sm', 4, 8), ('d', 1, 6), ('e', 1, 6), ('f', 1, 6):
        out.append(f'gn_tab_{tab}:'.ljust(48) + '// by the tokens of a tile\n')
        out.append('        .quad ' + ', '.join(f'gn_{tab}{n}' if n >= lo else '0' for n in range(hi + 1)) + '\n')
    return ''.join(out) + '\n        .text\n'


def main():
    out = [HEAD, data()]
    out += [entries(f'matmul_{k}_4x4b_u', k, f'matmul_{k}_4x4b_pf') for k in ('iq4xs', 'q4k', 'q5k')]
    out += [entries('matmul_q8_0_4x4b_pf', 'q8_0', alone=True)]
    out += [entries(f'matmul_{k}_4x4m_pf', k) for k in ('q6_0', 'q5_0')]
    out += [kernel(k) for k in KINDS]
    out += [tile(kind, n) for kind in ('s', 'sm') for n in range(4, 9)]
    out += [tile(kind, n) for kind in 'def' for n in range(1, 7)]
    with open(sys.argv[1], 'w') as f:
        f.write(''.join(out))


if __name__ == '__main__':
    main()
