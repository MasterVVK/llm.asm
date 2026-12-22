"""Write aarch64/matmulxn.s: the experts' GEMVs for 1 to 4 x at once on the
Cortex-A76, matmul_{q4k,iq4xs,q5k}_4x4_x{1..4} (moe_few: the few tokens of a
--mtp-spec pass that chose the same expert).

A chunk of an expert's rows is read from memory once and taken apart once for
all its tokens. Per x every sum and every float step is that of the GEMVs of
one x in aarch64/matmulq4.s and matmuliq.s, in their order, so the outputs are
bit-identical.

Two steps save instructions against those:
- the int32 sums start at the bits of 1.5 x 2^23, so that one FSUB makes the
  exact float of a sum (it stays far below 2^22), with no SCVTF;
- the scale and the minimum of a sub-block, sc d and m dmin: TBL puts the
  scale's byte under the exponent byte of 2^23, and FMLA adds its product with
  d to -2^23 d, which gives sc d with one rounding, as SCVTF + FMUL do.

Prefetch: every 64-byte line of the weights exactly once, 512 bytes ahead (a
4-row super-block is 9 lines of Q4_K and IQ4_XS, 11 of Q5_K; a chunk's first
8 lines at its start). Two PRFM a pair of sub-blocks, which leave one line of
9 or three of 11 to the hardware, were 4 and 14 % slower on the board, and
distances of 768 to 1536 bytes 0.5 to 4 %.

  python3 scripts/gen_moe_kernels.py aarch64/matmulxn.s
"""
import sys

AHEAD = 512
FIRST = 8                       # lines at a chunk's start


class Kernel:
    # v0-v7 the codes of a pair of sub-blocks; from v8 the tokens' x (two
    # registers each), v16-v19 their sums, v20-v23 their outputs; v24 the scale
    # bytes, v25 those of 2^23, v26 the minimum's (IQ4_XS: the 16 values), v27 d,
    # v28 dmin (IQ4_XS: 2^23 + 128), v29 the sums' start, v31 0x0F. What the
    # absent tokens leave is free.
    # x5 bytes a row, x7 / x8 super-blocks / row groups left, x9 xn_const, x10
    # super-blocks a row, x11 the weights, x12-x15 the x, x16, x17, x19, x20 their
    # scales and sums, x21-x24 the outputs
    CC, SC2, DD = 48, 80, 112   # on the stack: -2^23 d and dmin; the bytes of sub-blocks 4-7; d and dmin

    def __init__(self, kind, n):
        self.kind, self.n, self.lines = kind, n, []
        free = list(range(8 + 2 * n, 16)) + [16 + t for t in range(n, 4)] + [20 + t for t in range(n, 4)]
        self.full = kind == 'q5k' and n == 4        # no register for d, dmin and the sums' start
        if self.full:
            self.bits, self.ten, self.tmp = (27, 27), 28, 29
        elif kind == 'q5k':
            self.bits, self.ten, self.tmp = (free[-1], free[-4]), free[-2], free[-3]
            free = free[:-4]
        self.free = free

    def e(self, op, *a):
        self.lines.append('        ' + op.ljust(8) + ', '.join(str(x) for x in a))

    def x(self, t, half):
        return 8 + 2 * t + half

    def code(self):
        e, n, kind = self.e, self.n, self.kind
        name = f'matmul_{kind}_4x4_x{n}'
        self.lines += [f'        .global {name}', '        .balign 32', f'{name}:']
        self.xq = ['x12', 'x13', 'x14', 'x15'][:n]
        self.xz = ['x16', 'x17', 'x19', 'x20'][:n]
        self.out = ['x21', 'x22', 'x23', 'x24'][:n]
        e('cmp', 'x4', 'x3')
        e('b.ls', '9f')
        e('stp', 'x19', 'x20', '[sp, #-144]!')
        e('stp', 'x21', 'x22', '[sp, #16]')
        e('stp', 'x23', 'x24', '[sp, #32]')
        for t in range(n):
            e('ldp', self.xq[t], self.xz[t], f'[x1, #{24 * t}]')
            e('ldr', self.out[t], f'[x1, #{24 * t + 16}]')
            e('add', self.out[t], self.out[t], 'x3', 'lsl #2')
        e('lsr', 'x5', 'x2', '#1')
        e('add', 'x5', 'x5', 'x2', 'lsr #4')
        if kind == 'q5k':
            e('add', 'x5', 'x5', 'x2', 'lsr #3')
        e('madd', 'x11', 'x3', 'x5', 'x0')
        e('sub', 'x8', 'x4', 'x3')
        e('lsr', 'x8', 'x8', '#2')
        e('lsr', 'x10', 'x2', '#8')
        e('ADR_L', 'x9', 'xn_const')
        for i in range(FIRST):
            e('prfm', 'pldl1strm', f'[x11, #{64 * i}]')
        e('movi', 'v31.16b', '#0x0F')
        e('ldr', 'q25', '[x9, #XN_K23]')
        if kind == 'iq4xs':
            e('ldr', 'q26', '[x9, #XN_KV]')
            e('ldr', 'q28', '[x9, #XN_U23]')
        if kind == 'q5k':
            e('movi', f'v{self.ten}.16b', '#0x10')
        if not self.full:
            e('ldr', 'q29', '[x9, #XN_SUM]')
        self.lines.append('1:')
        for t in range(n):
            e('movi', f'v{20 + t}.4s', '#0')
        e('mov', 'x7', 'x10')
        self.lines.append('2:')
        self.header()
        for p in range(4):
            self.pair(p)
        e('subs', 'x7', 'x7', '#1')
        e('b.ne', '2b')
        for t in range(n):
            e('str', f'q{20 + t}', f'[{self.out[t]}], #16')
            e('sub', self.xq[t], self.xq[t], 'x2')
            e('sub', self.xz[t], self.xz[t], 'x2', 'lsr #2')
        e('subs', 'x8', 'x8', '#1')
        e('b.ne', '1b')
        e('ldp', 'x23', 'x24', '[sp, #32]')
        e('ldp', 'x21', 'x22', '[sp, #16]')
        e('ldp', 'x19', 'x20', '[sp], #144')
        self.lines += ['9:      ret', '']
        return '\n'.join(self.lines)

    def header(self):
        """the super-block's 64 bytes: the scales' and minimums' bytes, d and dmin"""
        e = self.e
        if self.kind == 'iq4xs':                    # sc + 128
            e('ldp', 'q0', 'q1', '[x11]')
            e('ldr', 'q3', '[x11, #32]')
            e('add', 'x11', 'x11', '#64')
            e('ldr', 'q30', '[x9, #XN_K80]')
            e('eor', 'v24.16b', 'v0.16b', 'v30.16b')
            e('eor', 'v5.16b', 'v1.16b', 'v30.16b')
            e('str', 'q5', f'[sp, #{self.SC2}]')
            e('fcvtl', 'v27.4s', 'v3.4h')
            return
        e('ldp', 'q0', 'q1', '[x11], #32')
        e('ldp', 'q2', 'q3', '[x11], #32')
        e('ldp', 'q30', 'q4', '[x9, #XN_K3F]')      # and -2^23
        e('and', 'v24.16b', 'v0.16b', 'v30.16b')
        e('and', 'v5.16b', 'v1.16b', 'v30.16b')
        e('ushr', 'v26.16b', 'v0.16b', '#2')
        e('ushr', 'v6.16b', 'v1.16b', '#2')
        e('bit', 'v26.16b', 'v2.16b', 'v31.16b')
        e('sri', 'v6.16b', 'v2.16b', '#4')
        e('stp', 'q5', 'q6', f'[sp, #{self.SC2}]')
        d, dmin = (7, 30) if self.full else (27, 28)
        e('fcvtl', f'v{d}.4s', 'v3.4h')
        e('fcvtl2', f'v{dmin}.4s', 'v3.8h')
        if self.full:
            e('stp', f'q{d}', f'q{dmin}', f'[sp, #{self.DD}]')
        e('fmul', 'v0.4s', f'v{d}.4s', 'v4.4s')
        e('fmul', 'v1.4s', f'v{dmin}.4s', 'v4.4s')
        e('stp', 'q0', 'q1', f'[sp, #{self.CC}]')

    def pair(self, p):
        """sub-blocks 2 p and 2 p + 1: the low and the high nibbles of the same 128 bytes"""
        e, n, kind = self.e, self.n, self.kind
        size, lines = (160, 11) if kind == 'q5k' else (128, 9)
        for i in range(4):
            e('ldp', f'q{2 * i}', f'q{2 * i + 1}', f'[x11, #{32 * i}]')
        e('add', 'x11', 'x11', f'#{size}')
        if p == 2:
            e('ldr', 'q24', f'[sp, #{self.SC2}]')
            if kind != 'iq4xs':
                e('ldr', 'q26', f'[sp, #{self.SC2 + 16}]')
        for k in range(lines * p // 4, lines * (p + 1) // 4):
            e('prfm', 'pldl1strm', f'[x11, #{AHEAD - 64 + 64 * k - size * p}]')
        if kind == 'q5k' and not self.full:         # the fifth bits
            e('ldp', f'q{self.bits[0]}', f'q{self.bits[1]}', '[x11, #-32]')
        for high in (0, 1):
            for t in range(n):
                e('ldp', f'q{self.x(t, 0)}', f'q{self.x(t, 1)}', f'[{self.xq[t]}], #32')
            for t in range(0, n, 2):
                if t + 1 < n:
                    e('ldp', f'q{16 + t}', f'q{17 + t}', '[x9, #XN_SUM]')
                else:
                    e('ldr', f'q{16 + t}', '[x9, #XN_SUM]')
            for k in range(8):
                if self.full and k % 4 == 0:
                    e('ldr', f'q{self.bits[0]}', f'[x11, #{-32 + 16 * (k // 4)}]')
                c = self.values(k, high)
                for t in range(n):
                    e('sdot', f'v{16 + t}.4s', f'v{c}.16b', f'v{self.x(t, k // 4)}.4b[{k % 4}]')
            self.floats((2 * p + high) % 4, high)

    def values(self, k, high):
        """the register with the values of the low or high nibbles of codes k"""
        e, kind, r = self.e, self.kind, k if high else 30
        if high:
            e('ushr', f'v{r}.16b', f'v{k}.16b', '#4')
        else:
            e('and', f'v{r}.16b', f'v{k}.16b', 'v31.16b')
        if kind == 'iq4xs':
            e('tbl', f'v{r}.16b', '{v26.16b}', f'v{r}.16b')
        if kind == 'q5k':
            shift = 4 - high - 2 * (k % 4)
            b = h = self.bits[k // 4]
            if shift:
                b = self.tmp
                e('shl' if shift > 0 else 'ushr', f'v{b}.16b', f'v{h}.16b', f'#{abs(shift)}')
            e('bit', f'v{r}.16b', f'v{b}.16b', f'v{self.ten}.16b')
        return r

    def floats(self, j, high):
        """the sub-block's scale and minimum, then each token's steps"""
        e, n, kind = self.e, self.n, self.kind
        r = sorted(set(self.free) | {self.x(t, h) for t in range(n) for h in (0, 1)} | {30})    # not needed any more
        d, dmin, start = 27, 28, 29
        if kind == 'iq4xs':
            z, s, t0 = r[:3]
            e('ldr', f'q{z}', f'[x9, #(XN_IDX + {32 * j})]')
            e('tbl', f'v{z}.16b', '{v24.16b, v25.16b}', f'v{z}.16b')
            e('fsub', f'v{z}.4s', f'v{z}.4s', 'v28.4s')
            e('fmul', f'v{s}.4s', f'v{z}.4s', 'v27.4s')
        else:
            if self.full:
                r += [self.tmp, self.bits[0]]
            s, m, t0, z = r[:4]
            e('ldp', f'q{s}', f'q{m}', f'[sp, #{self.CC}]')
            e('ldp', f'q{t0}', f'q{z}', f'[x9, #(XN_IDX + {32 * j})]')
            e('tbl', f'v{t0}.16b', '{v24.16b, v25.16b}', f'v{t0}.16b')
            e('tbl', f'v{z}.16b', '{v25.16b, v26.16b}', f'v{z}.16b')
            if self.full:
                d, dmin, start = r[4:7]
                e('ldp', f'q{d}', f'q{dmin}', f'[sp, #{self.DD}]')
            e('fmla', f'v{s}.4s', f'v{t0}.4s', f'v{d}.4s')
            e('fmla', f'v{m}.4s', f'v{z}.4s', f'v{dmin}.4s')
            if self.full:
                e('ldr', f'q{start}', '[x9, #XN_SUM]')
        for t in range(n):
            e('ldr', f'q{z}', f'[{self.xz[t]}]' + (', #16' if high else ''))
            e('fsub', f'v{16 + t}.4s', f'v{16 + t}.4s', f'v{start}.4s')
            e('fmul', f'v{t0}.4s', f'v{s}.4s', f'v{z}.s[{2 * high}]')
            e('fmla', f'v{20 + t}.4s', f'v{16 + t}.4s', f'v{t0}.4s')
            if kind != 'iq4xs':
                e('fmls', f'v{20 + t}.4s', f'v{m}.4s', f'v{z}.s[{2 * high + 1}]')


HEAD = '''// ============================================================================
// matmulxn.s: the experts' GEMVs for 1 to 4 x at once on the Cortex-A76.
//
// Written by scripts/gen_moe_kernels.py, which describes them. Do not edit.
//
// void matmul_{q4k,iq4xs,q5k}_4x4_x{1..4}(const void *w x0, const void *t x1,
// uint64 K x2, uint64 r0 x3, uint64 r1 x4): rows r0 .. r1 (multiples of 4) of
// the repacked matrix w times each x of the table t, 24 bytes an x: its int8
// values, their scales and scaled sums by block of 32 in turn (mf_zip), the
// output (f32, by row). Clobbers x5-x17, v0-v31 (v8-v15 whole).
// ============================================================================
        .include "constants.s"

        .section .rodata
        .balign 64
xn_const:
        .equ XN_SUM, 0                          // the sums' start: 1.5 x 2^23
        .rept 8
        .word 0x4B400000
        .endr
        .equ XN_K3F, 32
        .fill 16, 1, 0x3F
        .rept 4                                 // -2^23
        .word 0xCB000000
        .endr
        .equ XN_K23, 64                         // 2^23's exponent byte, zeros
        .fill 15, 1, 0
        .byte 0x4B
        .equ XN_KV, 80                          // IQ4_XS's 16 values
        .byte -127, -104, -83, -65, -49, -35, -22, -10
        .byte 1, 13, 25, 38, 53, 69, 89, 113
        .equ XN_U23, 96
        .rept 4                                 // 2^23 + 128
        .word 0x4B000080
        .endr
        .equ XN_K80, 112
        .fill 16, 1, 0x80
        .equ XN_IDX, 128                        // by sub-block (mod 4): the four
'''


def main():
    out = [HEAD]
    for j in range(4):                              # rows' bytes to f32 lanes, for the scale and the minimum
        for base, zero, top in ((0, 16, 31), (16, 0, 15)):
            b = sum(([base + 4 * j + r, zero, zero, top] for r in range(4)), [])
            out.append('        .byte ' + ', '.join(map(str, b)) + '\n')
    out.append('''        .if . - xn_const != 256
        .error "xn_const"
        .endif

        .text
''')
    for kind in ('q4k', 'iq4xs', 'q5k'):
        for n in (1, 2, 3, 4):
            out.append(Kernel(kind, n).code() + '\n')
    with open(sys.argv[1], 'w') as f:
        f.write(''.join(out))


if __name__ == '__main__':
    main()
