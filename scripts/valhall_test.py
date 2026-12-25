#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Offline tests of the Valhall tool chain (no GPU, no network, no Docker):

  python3 -I scripts/valhall_test.py            # all tests
  python3 -I scripts/valhall_test.py --regen    # rewrite tests/valhall_encodings.txt

1. encodings: every supported instruction form assembles to the word stored in
   tests/valhall_encodings.txt (whose words were checked against Mesa with
   scripts/valhall_mesa_check.py) and decodes back through Arm's field tables;
2. checker: programs with known mistakes (a wait on the consumer instead of
   before it, a missing .reconverge, r20 with .regs 32, ...) are rejected;
3. shaders: every variant of aarch64/shaders/shaders.txt assembles, and runs in
   scripts/valhall_emu.py with results checked against Python (the expert kernels
   against scripts/valhall_qk.py and valhall_dq.py, swq8 against valhall_swq8.py, xq8 against
   valhall_xq8.py, avl against valhall_avl.py, asc against valhall_asc.py, mvb against valhall_mvb.py, aqk against
   valhall_aqk.py, dnh against valhall_dnh.py);
4. emulator: a missing wait is caught at run time ("poison").
"""

import os
import shlex
import struct
import sys
from fractions import Fraction

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import valhall_asm as va  # noqa: E402

GOLDEN = os.path.join(ROOT, 'tests', 'valhall_encodings.txt')
SHADERS = os.path.join(ROOT, 'aarch64', 'shaders')

# One line per supported form and modifier class (Mesa syntax, plus .cycle_counter /
# .system_timestamp on LD_GCLK_U64, which Mesa's syntax cannot express).
FORMS = """
NOP
NOP.wait012
NOP.reconverge
NOP.end
MOV.i32 r1, r2
MOV.i32 r1, u5.w0
MOV.i32 r1, u37.w1
MOV.i32 r1, lane_id.w0
MOV.i32 r1, core_id.w0
MOV.i32 r1, warp_id.w0
MOV.i32 r1, workgroup_local_pointer.w1
MOV.i32 r63, 0x3F800000
IADD_IMM.i32 r0, 0x0, #0x7B
IADD_IMM.i32 r2, r2, #0xFFFFFFFF
IADD.u32 r0, r1, r2
IADD.u32 r0, r1.b3, r2.h1
IADD.u32.saturate r0, r1, u1.w0
IADD.s32 r1, r1, r2
IADD.v4u8 r1, r2, r3
IADD.v4u8 r1, r2.b3210, r3.b0000
IADD.u64 [r0:r1], [r2:r3], [r4:r5]
IADD.u64 [r0:r1], u2, [r4:r5].w0
ISUB.u32 r0, r1, r2
ISUB.s32 r0, r1, 0x0
IMUL.i32 r1, r2, r3
IMUL.s32 r1, r2, r3.h0
LSHIFT_AND.i32 r6, r4, 0x0.b00, u0.w0
RSHIFT_AND.i32 r7, r4, 0x07060504.b00, u0.w0
ARSHIFT_AND.i32 r7, r4, 0x07060504.b11, 0xFFFFFFFF
LSHIFT_OR.i32 r8, r9, 0x07060504.b00, r10
RSHIFT_OR.i32 r8, r9, r11.b22, r10.not
LSHIFT_XOR.i32.not_result r8, r9, 0x0.b00, r10
RSHIFT_XOR.i32 r8, r9.h1, r12.b33, r10
LSHIFT_AND.v4i8 r7, r4.b3210, 0x07060504.b00, 0xFFFFFFFF
RSHIFT_AND.v4i8 r7, r4, 0x07060504.b00, 0xFFFFFFFF
RSHIFT_OR.v4i8 r8, r9, 0x07060504.b00, r10
RSHIFT_OR.v4i8 r8, r9.b3210, r11.b22, r10.not
MUX.i32.bit r1, r2, r3, u0.w1
MUX.i32.neg r1, r2, r3, r4
MKVEC.v2i16 r2, 0x0.h0, r55.h1
MKVEC.v2i16 r57, 0x0.h0, r48.h0
MKVEC.v2i16 r1, r0.h1, u3.w0.h0
IDPADD.v4s8 r10, r2, r3, r10
IDPADD.v4u8 r10, r2, r3, r10
IDPADD.v4s8.saturate r10, r2, r3, 0x0
FMA.f32 r20, r21, r22, r20
FMA.f32.rtz r20, r21.neg, r22.abs, 0x3F800000
FMA.f32.clamp_0_1 r20, r21, u3.w1, r20.neg
FMA.f32 r20, r21, r22.h0, r20
FMA.f32 r20, r21.neg.h1, r22.abs.h0, r23.h1
FMA.v2f16 r20, r21, r22, r20
FMA.v2f16 r20, r21, r22.h00, r20
FMA.v2f16 r20, r21, u3.w1.h11, r20
FMA.v2f16.rtz r20, r21.neg.h10, r22.abs.h11, r23.h10
FMA.v2f16.clamp_0_1 r20, r21.h00, r22, 0x0.neg
FADD.f32 r20, r20, r21
FADD.f32 r20, r20, r21.h0
FADD.f32 r20, r20.neg.h1, r21.abs.h1
FADD.f32.clamp_0_inf r20, r20.abs, 0x0
S32_TO_F32 r21, r10
S32_TO_F32.rtz r21, r10
U32_TO_F32 r21, r10
U8_TO_F32 r21, r10.b0
U8_TO_F32 r21, r10.b3
F32_TO_S32.rtz r21, r10
F32_TO_U32 r21, r10.abs
V2F32_TO_V2F16 r23, r20, r21
CSEL.u32.eq r1, r2, r3, u2.w0, u2.w1
CSEL.s32.lt r1, r2, r3, r4, r5
ICMP_OR.u32.lt.m1 r1, r0, u1.w0, 0x0
ICMP_OR.s32.gt.i1 r2, r3, r4, 0x0
SHADDX.u64 [r0:r1], u1, [r60:r61].w0, shift:0x2
SHADDX.u64 [r0:r1], [r2:r3], [r4:r5].w0, shift:0x0
CLPER.i32 r1, r2, r3.b00
CLPER.i32.xor r1, r2, r3.b11
CLPER.i32.subgroup4.umax r1, r2, r3.b00
CLPER.i32.rotate r1, r2, 0x3020100.b11
BRANCHZ.reconverge r1, offset:-8
BRANCHZ.eq.reconverge r1.h0, offset:3
BRANCHZ r1, offset:0
BARRIER.slot7.wait
LD_GCLK_U64.cycle_counter.slot0 @r2:r3
LD_GCLK_U64.system_timestamp.slot1.wait1 @r4:r5
LOAD.i32.unsigned.slot0 @r14, [r0:r1], offset:32
LOAD.i64.unsigned.slot2 @r12:r13, [r0:r1], offset:-8
LOAD.i96.unsigned.slot1 @r12:r13:r14, [r0:r1], offset:0
LOAD.i128.unsigned.slot0 @r4:r5:r6:r7, [r0:r1], offset:0
LOAD.i128.unsigned.istream.slot0.wait0 @r4:r5:r6:r7, u3, offset:16
LOAD.i128.unsigned.estream.slot1 @r8:r9:r10:r11, [r0:r1], offset:-16
STORE.i32.slot0 @r60, [r0:r1], offset:0
STORE.i64.slot1 @r2:r3, [r0:r1], offset:8
STORE.i96.slot2 @r4:r5:r6, [r0:r1], offset:12
STORE.i128.slot0.end @r4:r5:r6:r7, [r2:r3], offset:0
STORE.i128.estream.slot0 @r4:r5:r6:r7, u0, offset:32
"""


def form_lines():
    return [l.strip() for l in FORMS.strip().split('\n') if l.strip()]


def golden_lines(mesa=False):
    """Golden lines; mesa=True gives the text Mesa's assembler understands."""
    out = []
    for text in form_lines():
        word, canon, ins = va.assemble_line(text)
        if mesa:
            canon = va.canonical(ins, mesa=True)
        hexb = ' '.join(f'{b:02x}' for b in word.to_bytes(8, 'little'))
        out.append(f'{hexb}    {canon}')
    return out


def shader_variants():
    """(name, source path, defines) of every line of aarch64/shaders/shaders.txt."""
    out = []
    path = os.path.join(SHADERS, 'shaders.txt')
    if not os.path.exists(path):
        return out
    for line in open(path):
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        w = shlex.split(line)
        defines = va.parse_defines([d[2:] for d in w[2:] if d.startswith('-D')])
        out.append((w[0], os.path.join(SHADERS, w[1]), defines))
    return out


# ---------------------------------------------------------------------------

class Results:
    def __init__(self):
        self.ok = self.fail = 0

    def check(self, cond, what):
        if cond:
            self.ok += 1
        else:
            self.fail += 1
            print(f'FAIL {what}')


def test_encodings(r):
    want = [l.rstrip('\n') for l in open(GOLDEN) if l.strip()]
    got = golden_lines()
    r.check(len(want) == len(got), f'golden file has {len(want)} lines, the form list {len(got)}')
    for w, g in zip(want, got):
        r.check(w == g, f'encoding changed:\n  golden {w}\n  now    {g}')
        word = sum(int(b, 16) << (8 * i) for i, b in enumerate(g[:23].split()))
        try:
            table, _ = va.decode(word)
            r.check(True, '')
        except va.AsmError as e:
            r.check(False, f'{g}: {e}')


# Programs the checker must reject, with a piece of the expected message.
BAD_PROGRAMS = [
    ('wait on the consumer', 'read while a message on slot 0', """
        .regs 32
        LOAD.i32.unsigned.slot0 @r2, u0, offset:0
        IADD.u32.wait0 r3, r2, r2
        STORE.i32.slot0.end @r3, u0, offset:4
    """),
    ('load result overwritten before the wait', 'overwritten while a message on slot 1', """
        LOAD.i32.unsigned.slot1 @r2, u0, offset:0
        MOV.i32 r2, 0x0
        NOP.wait1
        STORE.i32.slot0.end @r2, u0, offset:4
    """),
    ('store while a load is pending', 'STORE issued while loads/stores', """
        LOAD.i32.unsigned.slot0 @r2, u0, offset:0
        IADD_IMM.i32 r3, 0x0, #1
        STORE.i32.slot1.end @r3, u0, offset:4
    """),
    ('loop without .reconverge', 'needs .reconverge', """
        IADD_IMM.i32 r0, 0x0, #4
    loop:
        IADD_IMM.i32 r0, r0, #0xFFFFFFFF
        BRANCHZ r0, offset:loop
        NOP.end
    """),
    ('r20 with .regs 32', 'not available with .regs 32', """
        .regs 32
        IADD_IMM.i32 r20, 0x0, #1
        STORE.i32.slot0.end @r20, u0, offset:0
    """),
    ('two uniform slots', 'only one 64-bit uniform slot', """
        IADD.u32 r0, u1.w0, u2.w0
        STORE.i32.slot0.end @r0, u0, offset:0
    """),
    ('odd staging group', 'must start at an even register', """
        LOAD.i64.unsigned.slot0.wait0 @r3:r4, u0, offset:0
        STORE.i32.slot0.end @r3, u0, offset:8
    """),
    ('no .end', 'must carry .end', """
        IADD_IMM.i32 r0, 0x0, #1
    """),
    ('uninitialised register', 'read before it is written', """
        IADD.u32 r0, r1, r1
        STORE.i32.slot0.end @r0, u0, offset:0
    """),
    ('global id not preloaded', 'preload it?', """
        STORE.i32.slot0.end @r60, u0, offset:0
    """),
    ('barrier without .wait', 'BARRIER must carry .wait', """
        BARRIER.slot7
        NOP.end
    """),
    ('barrier with a pending load', 'BARRIER with messages pending', """
        LOAD.i32.unsigned.slot0 @r2, u0, offset:0
        BARRIER.slot7.wait
        STORE.i32.slot0.end @r2, u0, offset:4
    """),
    ('not a hardware immediate', 'not a hardware immediate', """
        IADD.u32 r0, 0x0, 0x12345678
        STORE.i32.slot0.end @r0, u0, offset:0
    """),
    ('last-use marker', 'not supported', """
        IADD_IMM.i32 r0, 0x0, #1
        STORE.i32.slot0.end @r0^, u0, offset:0
    """),
    ('clock source missing', 'needs a source modifier', """
        LD_GCLK_U64.slot0.wait0 @r2:r3
        STORE.i64.slot0.end @r2:r3, u0, offset:0
    """),
    ('high word of a uniform as a 64-bit source', 'a slot of its own', """
        SHADDX.u64 [r0:r1], u1, u2.w1, shift:0x0
        STORE.i32.slot0.end @r0, u0, offset:0
    """),
    ('message on page-3 special', 'cannot be used by a message instruction', """
        LOAD.i32.unsigned.slot0.wait0 @r2, program_counter, offset:0
        STORE.i32.slot0.end @r2, u0, offset:0
    """),
]


def assemble_text(text, name='t', defines=None):
    path = os.path.join(ROOT, 'build', 'valhall-test', name + '.vasm')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)
    return va.assemble_file(path, defines, name)


def test_checker(r):
    for what, msg, text in BAD_PROGRAMS:
        try:
            assemble_text(text, 'bad')
            r.check(False, f'checker accepted: {what}')
        except va.AsmError as e:
            r.check(msg in str(e), f'checker, {what}: expected "{msg}", got:\n{e}')


# ---------------------------------------------------------------------------
# Expected probe results (Python models of the shaders)

M32 = 0xFFFFFFFF


def f32_bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def mix_kind(mix, n):
    return {'fma': 0, 'cvt': 1, 'sfu': 2, 'imul': 3,
            'fma_cvt': 0 if n % 2 == 0 else 1, 'fma_sfu4': 2 if n % 4 == 3 else 0,
            'fma_sfu2': 0 if n % 2 == 0 else 2}[mix]


def probe_mix_expected(mix, iterations, unroll=4, chains=8):
    total = 0
    for n in range(8):
        k = mix_kind(mix, n)
        s = iterations * unroll * (8 // chains) if n < chains else 0   # operations on r(n)
        total += [f32_bits(float(s)), n + 1 + s, (n + 1) ^ (0x5A5A5A5A if s % 2 else 0),
                  (n + 1) * pow(3, s, 1 << 32)][k]
    return total & M32


KMIX = {'native': (1152, 16, 32), 'interleaved': (512, 256, 1024)}     # ROWB, STEPB, WADV


def probe_kmix_expected(data, layout, iterations, mask, lane_stride, act_offset, gid):
    """data: uint8 array starting at u1 (base). Sum of the 8 IDPADD results of the last pass."""
    import numpy as np
    rowb, stepb, wadv = KMIX[layout]
    lane, warp = gid % 16, gid >> 4
    woff = (((warp * 36864) & mask) + (iterations - 1) * wadv) & mask
    aoff = ((iterations - 1) * 64) & 2047
    total = 0
    for row in (0, rowb):
        codes = [data[lane * lane_stride + woff + s * stepb + row:][:16] for s in (0, 1)]
        hi = [(c >> 4).astype(np.int64) for c in codes]
        for t in range(4):
            acts = [data[act_offset + aoff + t * 2304 + 32 + 16 * s:][:16].view(np.int8).astype(np.int64)
                    for s in (0, 1)]
            total += int(sum((hi[s] * acts[s]).sum() for s in (0, 1)))
    return total & M32


def probe_kmix44_expected(data, iterations, mask, act_wrap, act_offset, gid):
    """data: uint8 array starting at u1 (base). Sum of the 16 int32 dot products (4 rows x
    4 tokens) of the last sub-block of probe_kmix44."""
    import numpy as np
    lane, warp = gid % 16, gid >> 4
    i = iterations - 1
    woff = ((warp * 40960) + i * 1280) & mask
    aoff = (48 * i) & act_wrap
    total = 0
    for r in range(4):
        for h in (0, 1):
            # 16 codes of the half: 8 bytes, byte b of word w: weights 8 w + b (low nibble), 8 w + 4 + b
            c = data[woff + 512 * h + 256 * (r // 2) + 16 * lane + 8 * (r % 2):][:8].astype(np.int64)
            q = np.concatenate([c[0:4] & 15, c[0:4] >> 4, c[4:8] & 15, c[4:8] >> 4])
            for t in range(4):
                a = data[act_offset + 2304 * t + aoff + 16 * h:][:16].view(np.int8).astype(np.int64)
                total += int((q * a).sum())
    return total & M32


def probe_clper_expected(mix, iterations, lane, unroll=4):
    s = iterations * unroll
    total = 0
    for n in range(8):
        if mix == 'clper_fma' and n % 2 == 0:
            total += f32_bits(float(s))
        else:
            total += (lane + s) % 16 + 16 * n
    return total & M32


def probe_ls_expected(region, mode_step, iterations, mask, lane_stride, warp_stride, gid, lanes=16):
    lane, warp = gid % lanes, gid >> 4
    off = (warp * warp_stride) & mask
    total = 0
    for _ in range(iterations):
        total += int(region[(lane * lane_stride + off) // 4])
        off = (off + 8 * mode_step) & mask
    return total & M32


def check_records(r, name, rec, n, checksum):
    """rec: (n, 12) uint32 probe records."""
    import numpy as np
    r.check((rec[:, 11] == np.arange(n)).all(), f'{name}: gid field')
    c0 = rec[:, 0].astype(np.uint64) | (rec[:, 1].astype(np.uint64) << np.uint64(32))
    c1 = rec[:, 2].astype(np.uint64) | (rec[:, 3].astype(np.uint64) << np.uint64(32))
    t0 = rec[:, 4].astype(np.uint64) | (rec[:, 5].astype(np.uint64) << np.uint64(32))
    t1 = rec[:, 6].astype(np.uint64) | (rec[:, 7].astype(np.uint64) << np.uint64(32))
    r.check((c1 > c0).all() and (t1 >= t0).all(), f'{name}: clocks do not advance')
    want = np.array([checksum(g) for g in range(n)], dtype=np.uint64)
    r.check((rec[:, 8].astype(np.uint64) == want).all(),
            f'{name}: checksums {rec[:4, 8].tolist()} expected {want[:4].tolist()}')


# mm_iq4_gu (TYPE iq4) beyond the standard case: (M, K, slots, seed, extreme, u5/u6). extreme
# draws edge values (valhall_qk.make_rows_iq4, make_x_extreme: |kv| = 127, |x| = 127, scales
# -32 and 31, fp16 d subnormal and huge, subnormal xs and t = Sj * xs, subnormal outputs);
# u5 = u6 = 0 shows that the kernel reads neither (it takes mm_q4k_gu's FAU as it is).
IQ4_CASES = [(64, 256, [1, 4], 2, False, None), (128, 512, [7, 2], 3, False, None),
             (64, 1024, [6], 4, False, None), (64, 256, [3, 9, 2], 5, True, None),
             (128, 512, [6], 6, True, None), (64, 2048, [3], 7, True, None),
             (64, 512, [3], 8, False, (0, 0))]

# mm_dq, per variant: (M, K or None for the variant's own, slots, seed, extreme, modes)
DQ_CASES = [(64, None, [5, 12, 1], 1, False, '21'), (32, 512, [3, 12, 2], 2, True, '21'),
            (32, 256, [9, 2], 3, True, '1'), (48, 256, [9, 2], 4, False, '2')]


PROBE_ITERATIONS = 3


def test_shaders(r):
    import numpy as np
    import valhall_emu as ve
    variants = shader_variants()
    r.check(len(variants) >= 19, f'only {len(variants)} shader variants listed')
    for name, src, defines in variants:
        try:
            prog = va.assemble_file(src, defines, name)
        except va.AsmError as e:
            r.check(False, f'{name}: {e}')
            continue
        code = prog.code()
        r.check(len(code) % 128 == 0 and len(code) >= len(prog.words) * 8 + 16, f'{name}: padding')
        meta = {'regs': str(prog.reg_mode), 'preload_mask': hex(prog.preload_mask()),
                'wg_size': ' '.join(map(str, prog.wg_size))}
        emu = ve.emulator_for(code, meta)
        mem = ve.Memory()
        groups, iters = 2, PROBE_ITERATIONS
        n = groups * prog.wg_size[0]
        mix = defines.get('MIX')
        if name == 'hello':
            out = mem.alloc(4 * n + 64, fill=0xFF)
            emu.run((groups, 1, 1), [out], mem)
            got = mem.u32(out, n + 16)
            r.check((got[:n] == np.arange(n)).all() and (got[n:] == M32).all(), f'hello: {got[:8].tolist()}...')
            continue
        out = mem.alloc(48 * n)
        if name.startswith('mm_'):
            import valhall_qk as vq
            fails = vq.check(defines['TYPE'], 64, defines['K'], [5, 1], seed=1, verbose=False,
                             scatter=defines.get('OUT') == 'scatter')
            r.check(fails == 0, f'{name}: kernel vs the reference of the CPU kernels')
            if defines['TYPE'] == 'iq4':
                for M, K, slots, seed, extreme, u56 in IQ4_CASES:
                    fails = vq.check('iq4', M, K, slots, seed, verbose=False, extreme=extreme, u56=u56)
                    r.check(fails == 0, f'{name} (K {K}, M {M}, slots {slots}, seed {seed}'
                                        f'{", extreme" if extreme else ""}{", u5 = u6 = 0" if u56 else ""}): '
                                        'kernel vs the reference of the CPU kernel')
            continue
        if name.startswith('dq'):
            import valhall_dq as vdq
            for M, K, slots, seed, extreme, modes in DQ_CASES:
                K = K or defines['K']
                fails = vdq.check(defines['TYPE'], M, K, slots, seed, extreme, defines.get('OUT') == 'scatter', modes,
                                  verbose=False, touch=defines.get('TOUCH', 1))
                r.check(fails == 0, f'{name} (K {K}, M {M}, slots {slots}, seed {seed}, modes {modes}'
                                    f'{", extreme" if extreme else ""}): kernel vs the reference of the CPU kernels')
            continue
        if name.startswith('mvb'):
            import valhall_mvb as vm
            for M, K, T, seed, edge, order, scatter, xpad in vm.TEST_CASES:
                built = (code, meta) if K == defines['K'] else None
                fails = vm.check(M, K, T, seed, edge, order, scatter, xpad, code=built, verbose=False)
                r.check(fails == 0, f'{name} (M {M}, K {K}, {T} tokens, seed {seed}{", edge" if edge else ""}, '
                                    f'{order}{", scattered rows" if scatter else ""}{f", x padded {xpad}" if xpad else ""}): '
                                    'kernel vs the CPU steps')
            continue
        if name.startswith('aqk'):
            import valhall_aqk as vk
            for T, pos0, H, KV, D, seed, edge, order, spad, scale in vk.TEST_CASES:
                built = (code, meta) if D == defines['D'] else None
                fails = vk.check(T, pos0, H, KV, D, seed, edge, order, spad, scale, code=built, verbose=False)
                r.check(fails == 0, f'{name} (D {D}, {T} tokens at {pos0}, {H} heads over {KV}, seed {seed}'
                                    f'{", edge" if edge else ""}, {order}{f", rows padded {spad}" if spad else ""}'
                                    f'{f", scale {scale}" if scale else ""}): kernel vs the CPU steps')
            continue
        if name.startswith('dnh'):
            import valhall_dnh as vd
            for T, heads, seed, edge, j0, wgs in vd.TEST_CASES:
                fails = vd.check(T, heads, seed, edge, j0, defines['VARIANT'], code=(code, meta), wgs=wgs, verbose=False)
                r.check(fails == 0, f'{name} ({T} tokens, heads {j0}..{j0 + heads - 1}, workgroups {list(wgs)}'
                                    f'{", edge" if edge else ""}): kernel vs the CPU steps')
            continue
        if name.startswith('swq8'):
            import valhall_swq8 as vs
            rows = defines.get('ROWS', 'grouped')
            for E, slots, seed in vs.TEST_CASES[rows]:
                E = E or defines['E']
                r.check(vs.check(E, slots, seed, verbose=False, rows=rows) == 0,
                        f'{name} (E {E}, {slots} slots, seed {seed}): kernel vs the CPU steps')
            continue
        if name.startswith('avl'):
            import valhall_avl as vl
            for case in vl.TEST_CASES:
                r.check(vl.check(*case, code=(code, meta), verbose=False) == 0, f'{name}: {case}')
            continue
        if name.startswith('asc'):
            import valhall_asc as vc
            for case in vc.TEST_CASES:
                r.check(vc.check(*case, code=(code, meta), verbose=False) == 0, f'{name}: {case}')
            continue
        if name.startswith('xq8'):
            import valhall_xq8 as vx
            for K, slots, tokens, seed in vx.TEST_CASES:
                K = K or defines['K']
                r.check(vx.check(K, slots, tokens, seed, verbose=False) == 0,
                        f'{name} (K {K}, {slots} slots of {tokens} tokens, seed {seed}): kernel vs split_rows')
            continue
        if name.startswith('probe_kmix44'):
            mask, act_wrap, act_offset = 0x7FFF, 2047, 0x11000
            words = (act_offset + 9216) // 4
            data = np.arange(words, dtype=np.uint32)          # like gputest's input: word i = i
            base = mem.alloc(4 * words)
            mem.fill_u32(base, data)
            emu.run((groups, 1, 1), [out, base, iters | (mask << 32), act_wrap | (act_offset << 32)], mem)
            raw = data.view(np.uint8)
            exp = lambda g: probe_kmix44_expected(raw, iters, mask, act_wrap, act_offset, g)  # noqa: E731
        elif name.startswith('probe_kmix'):
            layout = defines['LAYOUT']
            lane_stride = 2304 if layout == 'native' else 16
            mask, act_offset = 0x7FFF, 0x11000
            words = (act_offset + 9216) // 4
            data = np.arange(words, dtype=np.uint32)          # like gputest's input: word i = i
            base = mem.alloc(4 * words)
            mem.fill_u32(base, data)
            emu.run((groups, 1, 1), [out, base, iters | (mask << 32), lane_stride | (act_offset << 32)], mem)
            raw = data.view(np.uint8)
            exp = lambda g, lay=layout, ls=lane_stride: probe_kmix_expected(  # noqa: E731
                raw, lay, iters, mask, ls, act_offset, g)
        elif name.startswith('probe_ls'):
            mode, width = defines['MODE'], defines.get('WIDTH', 16)
            step = {'coalesced': 16 * width, 'quad': 256}.get(mode, width)
            lane_stride = {'coalesced': width, 'broadcast': 0, 'strided': 1152, 'quad': 64}[mode]
            mask = 4096 - 1
            warp_stride = 8 * step
            size = mask + 1 + 15 * lane_stride + 8 * step
            rng = np.random.default_rng(1)
            region = rng.integers(0, 1 << 32, size // 4, dtype=np.uint64).astype(np.uint32)
            src_addr = mem.alloc(size)
            mem.fill_u32(src_addr, region)
            fau = [out, src_addr, iters | (mask << 32), lane_stride | (warp_stride << 32)]
            emu.run((groups, 1, 1), fau, mem)
            lanes = 4 if mode == 'quad' else 16
            exp = lambda g, n=lanes: probe_ls_expected(region, step, iters, mask, lane_stride, warp_stride, g, n)  # noqa: E731
        else:
            emu.run((groups, 1, 1), [out, iters], mem)
            if name.startswith('probe_idpadd'):
                exp = lambda g, u=defines.get('UNROLL', 4): (8 * iters * u * 38) & M32  # noqa: E731
            elif name.startswith('probe_mix'):
                exp = lambda g, m=mix, u=defines.get('UNROLL', 4), c=defines.get('CHAINS', 8): \
                    probe_mix_expected(m, iters, u, c)  # noqa: E731
            else:
                exp = lambda g, m=mix: probe_clper_expected(m, iters, g % 16)  # noqa: E731
        rec = mem.u32(out, 12 * n).reshape(n, 12)
        check_records(r, name, rec, n, exp)


DIVERGE = """
    .regs 32
    .preload r60
    .wg_size 16
    .fau 0 out
    MOV.i32 r2, lane_id.w0
    IADD_IMM.i32 r4, 0x0, #8
    ICMP_OR.u32.lt.m1 r3, r2, r4, 0x0       ; lanes 0-7: all ones
    IADD_IMM.i32 r5, 0x0, #100
    BRANCHZ.reconverge r3, offset:then
    IADD_IMM.i32 r5, r5, #1000              ; lanes 8-15
    BRANCHZ.reconverge 0xFFFFFFFF, offset:join
then:
    IADD_IMM.i32.reconverge r5, r5, #1      ; lanes 0-7
join:
    SHADDX.u64 [r0:r1], out, [r60:r61].w0, shift:0x2
    STORE.i32.slot0.end @r5, [r0:r1], offset:0
"""


def round_f16(x, negative_zero):
    """A fraction rounded to fp16, to nearest even -> its bits; the sign of an exact zero is given."""
    if x == 0:
        return 0x8000 if negative_zero else 0
    sign, x = (0x8000 if x < 0 else 0), abs(x)
    e = max(-14, min(16, x.numerator.bit_length() - x.denominator.bit_length() - 1))
    while Fraction(2) ** (e + 1) <= x:
        e += 1
    m = x / Fraction(2) ** (e - 10)                         # in units of the last place
    n = m.numerator // m.denominator
    rest = m - n
    n += rest > Fraction(1, 2) or rest == Fraction(1, 2) and n & 1
    bits = n + ((e + 14) << 10)                             # a carry moves on into the exponent
    return sign | min(bits, 0x7C00)


def test_emulator(r):
    import numpy as np
    import valhall_emu as ve
    # fma32 at the overflow threshold (2^128 - 2^103): past it +-inf whatever the error term's
    # sign, at it a tie (to even: inf), below it FLT_MAX
    big, flt_max, thr = 2.0 ** 127, 3.4028234663852886e38, 2.0 ** 103
    for a, b, c, want in ((big, 2.0, -2.0 ** -149, np.inf), (big, 2.0, 2.0 ** -149, np.inf),
                          (big, -2.0, 2.0 ** -149, -np.inf), (flt_max, 1.0, thr, np.inf),
                          (flt_max, 1.0, thr - 2.0 ** 80, flt_max), (flt_max, 1.0, -2.0 ** 80, flt_max),
                          (flt_max, 1.0, -thr, flt_max - 2.0 ** 104)):        # a tie below: to even
        got = ve.fma32(np.float32(a), np.float32(b), np.float32(c))
        r.check(got == np.float32(want), f'fma32({a}, {b}, {c}) = {got}, expected {want}')
    # fma16 against exact arithmetic: random bits, among them subnormals and sums far apart
    rng, wrong = np.random.default_rng(16), 0
    x = rng.integers(0, 1 << 16, (3, 6000)).astype(np.uint16)
    x[2, ::3] = rng.integers(0, 1 << 11, 2000)
    x[0, ::4] = x[0, ::4] & 0x83FF | 0x3C00                 # 1 .. 2 times c's neighbours: ties
    x[1, ::4] = x[1, ::4] & 0x7C00 | 0x0200
    a, b, c = x.view(np.float16)
    fine = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    got = ve.fma16(a, b, c)
    for i in np.flatnonzero(fine):
        wrong += got[i].view(np.uint16) != round_f16(Fraction(float(a[i])) * Fraction(float(b[i])) + Fraction(float(c[i])),
                                                     np.signbit(a[i]) ^ np.signbit(b[i]) and np.signbit(c[i]))
    r.check(wrong == 0, f'fma16: {wrong} of {fine.sum()} random sums are not the exact ones rounded once')
    # divergent branches and reconvergence
    prog = assemble_text(DIVERGE, 'diverge')
    emu = ve.Emulator(prog.code(), regs=32, preload_mask=prog.preload_mask(), wg_size=(16, 1, 1))
    mem = ve.Memory()
    out = mem.alloc(64)
    emu.run((1, 1, 1), [out], mem)
    got = mem.u32(out, 16)
    r.check((got == np.where(np.arange(16) < 8, 101, 1100)).all(), f'divergence: {got.tolist()}')
    # a missing wait, assembled line by line to get past the checker: poison at run time
    words = [va.assemble_line(t)[0] for t in (
        'LOAD.i32.unsigned.slot0 @r2, u0, offset:0',
        'IADD.u32.wait0 r3, r2, r2',
        'STORE.i32.slot0.end @r3, u0, offset:4')]
    code = struct.pack(f'<{len(words)}Q', *words) + bytes(128 - 8 * len(words))
    mem = ve.Memory()
    buf = mem.alloc(64)
    try:
        ve.Emulator(code, regs=64, wg_size=(16, 1, 1)).run((1, 1, 1), [buf], mem)
        r.check(False, 'emulator missed a read before the wait')
    except ve.PoisonError as e:
        r.check('before the wait for slot 0' in str(e), f'emulator poison message: {e}')
    # r20 does not exist with 32 registers per thread
    words = [va.assemble_line(t)[0] for t in ('IADD_IMM.i32 r20, 0x0, #1', 'STORE.i32.slot0.end @r20, u0, offset:0')]
    code = struct.pack('<2Q', *words) + bytes(112)
    try:
        ve.Emulator(code, regs=32, wg_size=(16, 1, 1)).run((1, 1, 1), [buf], mem)
        r.check(False, 'emulator ran r20 with 32 registers')
    except ve.EmuError as e:
        r.check('32 registers' in str(e), f'emulator 32-register message: {e}')
    # CLPER: a warp-uniform index (broadcast, rotate, xor, shift); a per-lane index fails
    lanes = np.arange(16)
    for text, want in (('CLPER.i32 r3, r2, 0x3020100.b22', np.full(16, 102)),
                       ('CLPER.i32.rotate r3, r2, 0x3020100.b33', 100 + (lanes + 3) % 16),
                       ('CLPER.i32.xor r3, r2, 0x3020100.b11', 100 + (lanes ^ 1)),
                       ('CLPER.i32.shift r3, r2, 0x3020100.b22', np.where(lanes < 14, 102 + lanes, 0)),
                       ('CLPER.i32 r3, r2, r4.b00', None)):
        words = [va.assemble_line(t)[0] for t in (
            'MOV.i32 r4, lane_id.w0', 'IADD_IMM.i32 r2, r4, #100', text,
            'SHADDX.u64 [r0:r1], u0, [r60:r61].w0, shift:0x2', 'STORE.i32.slot0.end @r3, [r0:r1], offset:0')]
        code = struct.pack(f'<{len(words)}Q', *words) + bytes(128 - 8 * len(words))
        mem = ve.Memory()
        buf = mem.alloc(64)
        try:
            ve.Emulator(code, regs=64, preload_mask=0x1000, wg_size=(16, 1, 1)).run((1, 1, 1), [buf], mem)
            got = mem.u32(buf, 16)
            r.check(want is not None and (got == want).all(), f'{text}: {got.tolist()}')
        except ve.EmuError as e:
            r.check(want is None and 'differs between lanes' in str(e), f'{text}: {e}')


def main():
    if '--regen' in sys.argv:
        with open(GOLDEN, 'w') as f:
            f.write('\n'.join(golden_lines()) + '\n')
        print(f'wrote {GOLDEN}; now run scripts/valhall_mesa_check.py')
        return
    r = Results()
    for name, test in (('encodings', test_encodings), ('checker', test_checker),
                       ('shaders', test_shaders), ('emulator', test_emulator)):
        before = r.fail
        test(r)
        print(f'{name}: {"ok" if r.fail == before else "FAILED"}')
    print(f'{r.ok} checks passed, {r.fail} failed')
    sys.exit(1 if r.fail else 0)


if __name__ == '__main__':
    main()
