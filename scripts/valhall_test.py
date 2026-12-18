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
   scripts/valhall_emu.py with results checked against Python;
4. emulator: a missing wait is caught at run time ("poison").
"""

import os
import shlex
import struct
import sys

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
MUX.i32.bit r1, r2, r3, u0.w1
MUX.i32.neg r1, r2, r3, r4
IDPADD.v4s8 r10, r2, r3, r10
IDPADD.v4u8 r10, r2, r3, r10
IDPADD.v4s8.saturate r10, r2, r3, 0x0
FMA.f32 r20, r21, r22, r20
FMA.f32.rtz r20, r21.neg, r22.abs, 0x3F800000
FMA.f32.clamp_0_1 r20, r21, u3.w1, r20.neg
FADD.f32 r20, r20, r21
FADD.f32.clamp_0_inf r20, r20.abs, 0x0
S32_TO_F32 r21, r10
S32_TO_F32.rtz r21, r10
U32_TO_F32 r21, r10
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


def probe_clper_expected(mix, iterations, lane, unroll=4):
    s = iterations * unroll
    total = 0
    for n in range(8):
        if mix == 'clper_fma' and n % 2 == 0:
            total += f32_bits(float(s))
        else:
            total += (lane + s) % 16 + 16 * n
    return total & M32


def probe_ls_expected(region, mode_step, iterations, mask, lane_stride, warp_stride, gid):
    lane, warp = gid % 16, gid >> 4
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
        groups, iters = 2, 3
        n = groups * prog.wg_size[0]
        mix = defines.get('MIX')
        if name == 'hello':
            out = mem.alloc(4 * n + 64, fill=0xFF)
            emu.run((groups, 1, 1), [out], mem)
            got = mem.u32(out, n + 16)
            r.check((got[:n] == np.arange(n)).all() and (got[n:] == M32).all(), f'hello: {got[:8].tolist()}...')
            continue
        out = mem.alloc(48 * n)
        if name.startswith('probe_kmix'):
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
            mode = defines['MODE']
            step = 256 if mode == 'coalesced' else 16
            lane_stride = {'coalesced': 16, 'broadcast': 0, 'strided': 1152}[mode]
            mask = 4096 - 1
            warp_stride = 8 * step
            size = mask + 1 + 15 * lane_stride + 8 * step
            rng = np.random.default_rng(1)
            region = rng.integers(0, 1 << 32, size // 4, dtype=np.uint64).astype(np.uint32)
            src_addr = mem.alloc(size)
            mem.fill_u32(src_addr, region)
            fau = [out, src_addr, iters | (mask << 32), lane_stride | (warp_stride << 32)]
            emu.run((groups, 1, 1), fau, mem)
            exp = lambda g: probe_ls_expected(region, step, iters, mask, lane_stride, warp_stride, g)  # noqa: E731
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


def test_emulator(r):
    import numpy as np
    import valhall_emu as ve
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
