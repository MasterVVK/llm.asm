#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Functional emulator of the Valhall v10 subset of scripts/valhall_asm.py, for
testing shaders without a GPU. It decodes the binary (so it also tests the
encoding), runs warps of 16 lanes per workgroup and fails loudly where the
hardware would silently compute garbage:

  - a register written by a LOAD or LD_GCLK is poisoned until an instruction
    whose flow waits on that slot has executed (the wait applies AFTER its own
    instruction); reading or overwriting it earlier raises PoisonError;
  - registers that were never written (and not preloaded) are poisoned too;
  - with .regs 32 only r0-r15 and r48-r63 exist (they are the 32 registers of
    a thread); others raise;
  - a load overlapping a pending store, or a store overlapping a pending load
    or store, raises (memory ordering needs a wait);
  - out-of-bounds and misaligned accesses raise; BARRIER and CLPER need a
    converged warp, and CLPER a lane index that is the same in every lane.

FMA.f32 is rounded once, exactly (fma32: the float64 sum and its error term
decide the float32 ties), and so is FMA.v2f16 (fma16). Subnormals are kept, as the shader program
descriptor's flush-to-zero mode 0 does. Not modelled: timing (LD_GCLK returns
a counter of executed warp instructions; the system timestamp is that counter
/ 40), the other flush-to-zero modes.

  python3 -I scripts/valhall_emu.py SHADER.bin --meta SHADER.meta --grid N [--fau V ...]
runs a shader whose FAU slot 0 is an output buffer (hello and the probes; --fau
gives slots 1, 2, ...) and prints the start of the output; the tests in
scripts/valhall_test.py use the Python API (Memory, Emulator.run).
"""

import argparse
import os
import struct
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import valhall_asm as va  # noqa: E402

LANES = 16
M32 = 0xFFFFFFFF
SPLIT = set(range(16)) | set(range(48, 64))
SPECIAL_BY_INDEX = {(page, idx): name for name, (page, idx) in va.SPECIAL.items()}


class EmuError(Exception):
    pass


class PoisonError(EmuError):
    pass


# ---------------------------------------------------------------------------
# Memory: flat 64-bit address space made of allocated regions

def fma32(a, b, c):
    """a * b + c rounded once to float32 (round to nearest even), elementwise; the
    inputs are float32 values (any float dtype). The product is exact in float64;
    TwoSum gives the sum's rounding error, which settles the float32 ties."""
    a, b, c = (np.asarray(x, dtype=np.float32).astype(np.float64) for x in (a, b, c))
    with np.errstate(all='ignore'):
        p = a * b
        s = p + c
        bp = s - p
        e = (p - (s - bp)) + (c - bp)               # s + e == p + c exactly
        r = s.astype(np.float32)
        r64 = r.astype(np.float64)
        d = s - r64
        up = np.nextafter(r, np.float32(np.inf)).astype(np.float64)
        dn = np.nextafter(r, np.float32(-np.inf)).astype(np.float64)
        # s is a float32 tie that RNE resolved towards r: past it the true sum goes the other way
        tie = np.where(d > 0, 2 * d == up - r64, 2 * -d == r64 - dn) & (d != 0)
        # r = +-inf: a tie only at the overflow threshold (FLT_MAX + half an ulp), not past it
        tie = np.where(np.isinf(r), np.abs(s) == 2.0 ** 128 - 2.0 ** 103, tie)
        flip = tie & (e != 0) & ((e > 0) == (d > 0))
        return np.where(flip, np.where(d > 0, up, dn), r64).astype(np.float32)


def fma16(a, b, c):
    """a * b + c rounded once to float16 (round to nearest even), elementwise; the
    inputs are float16 values. The product has 22 bits; where the float64 sum is not
    exact, one of the two is below 2^-30 of the other and cannot decide a float16 tie."""
    a, b, c = (np.asarray(x, dtype=np.float16).astype(np.float64) for x in (a, b, c))
    with np.errstate(all='ignore'):
        return (a * b + c).astype(np.float16)


class Memory:
    def __init__(self, base=0x10_0000_0000):
        self.regions = []       # (start, numpy uint8 array)
        self.next = base

    def alloc(self, size, align=4096, fill=0):
        start = (self.next + align - 1) // align * align
        arr = np.full(size, fill, dtype=np.uint8)
        self.regions.append((start, arr))
        self.next = start + size + 4096          # a gap: running off the end faults
        return start

    def _find(self, addr, n):
        for start, arr in self.regions:
            if start <= addr and addr + n <= start + len(arr):
                return arr, addr - start
        raise EmuError(f'access of {n} bytes at 0x{addr:x} outside every buffer')

    def read(self, addr, n):
        arr, off = self._find(addr, n)
        return arr[off:off + n].copy()

    def write(self, addr, data):
        data = np.asarray(data, dtype=np.uint8)
        arr, off = self._find(addr, len(data))
        arr[off:off + len(data)] = data

    def u32(self, addr, count):
        return self.read(addr, 4 * count).view(np.uint32)

    def fill_u32(self, addr, values):
        self.write(addr, np.asarray(values, dtype=np.uint32).view(np.uint8))


# ---------------------------------------------------------------------------
# Decoded program

_DECODED = {}           # word -> (table, fields): decoding is pure, and slow (every table is tried)


class Op:
    def __init__(self, pc, word):
        self.pc, self.word = pc, word
        if word not in _DECODED:
            _DECODED[word] = va.decode(word)
        self.table, self.f = _DECODED[word]
        self.key = self.table.key
        self.unit = self.table.unit
        self.flow = va.enum_name('flow_control_m', self.f['flow'])
        self.slot = self.f.get('message_slot_index')
        self._names = {}

    def e(self, field):
        """Enum name of a field (cached: the fields never change)."""
        if field not in self._names:
            fld = self.table.byname[field]
            self._names[field] = va.enum_name(fld.type, self.f[field])
        return self._names[field]


def load_program(code):
    """Decoded instructions up to the last non-zero word (the rest is zero padding)."""
    if len(code) % 8:
        raise EmuError('program size is not a multiple of 8 bytes')
    words = struct.unpack(f'<{len(code) // 8}Q', code)
    last = max((i for i, w in enumerate(words) if w), default=-1)
    return [Op(pc, w) for pc, w in enumerate(words[:last + 1])]


# ---------------------------------------------------------------------------
# Warp state

class Warp:
    def __init__(self, wg, index, lanes_valid, core, warp_id):
        self.wg, self.index, self.core, self.warp_id = wg, index, core, warp_id
        self.regs = np.zeros((64, LANES), dtype=np.uint32)
        self.defined = np.zeros((64, LANES), dtype=bool)
        self.pending = {}           # reg -> (slot, values, mask)
        self.mem_pending = []       # (slot, kind, ranges) kind = load/store, ranges = [(lo, hi)]
        self.fibers = [[0, lanes_valid.copy()]]
        self.valid = lanes_valid
        self.at_barrier = False
        self.done = False


class Emulator:
    """Runs one dispatch. regs: 32 or 64; preload_mask: SPD word 1 (bit i = r48+i)."""

    made = None                     # a list here collects the emulators (their counts)

    def __init__(self, code, regs=64, preload_mask=0, wg_size=(16, 1, 1), cores=4, code_va=0x8_0000_0000,
                 wls_bytes=0):
        self.ops = load_program(code)
        self.regs_mode = regs
        self.preload_mask = preload_mask
        self.wg_size = tuple(wg_size)
        self.cores = cores
        self.code_va = code_va
        self.wls_bytes = wls_bytes
        self.clock = 0
        self.counts = {'fma': 0, 'cvt': 0, 'sfu': 0, 'msg': 0}
        # Loads and stores: their number, and a core's cycles for them. 'quads': the load/store
        # unit takes a warp's lanes a quad at a time and a line of 64 bytes a cycle, so a message
        # costs the lines that each quad touches, added up; 'warp', the model before mm_dq ran on
        # the board: the lines of the whole warp, at least 4. 'wide': messages with a quad on
        # more than one line. 'issue': issue slots, a 64-bit add takes two.
        self.ls = {'load': 0, 'store': 0, 'quads': 0, 'warp': 0, 'wide': 0}
        self.issue = 0
        if Emulator.made is not None:
            Emulator.made.append(self)
        bad = [48 + i for i in range(16) if preload_mask >> i & 1 and not 55 <= 48 + i <= 62]
        if bad:
            raise EmuError(f'preload of r{bad} has no meaning in a compute shader')

    # -- dispatch ---------------------------------------------------------
    def run(self, grid, fau, memory, max_steps=10_000_000):
        self.mem, self.fau = memory, [int(x) & 0xFFFFFFFFFFFFFFFF for x in fau]
        gx, gy, gz = (tuple(grid) + (1, 1))[:3]
        wx, wy, wz = self.wg_size
        nthreads = wx * wy * wz
        steps = 0
        wg_index = 0
        for z in range(gz):
            for y in range(gy):
                for x in range(gx):
                    steps += self._run_workgroup((x, y, z), wg_index, nthreads, max_steps - steps)
                    wg_index += 1
        return steps

    def _run_workgroup(self, wg_id, wg_index, nthreads, budget):
        wx, wy, wz = self.wg_size
        core = wg_index % self.cores
        self.wls = self.mem.alloc(self.wls_bytes, fill=0) if self.wls_bytes else 0
        warps = []
        for w in range((nthreads + LANES - 1) // LANES):
            lin = w * LANES + np.arange(LANES)
            valid = lin < nthreads
            warp = Warp(wg_id, w, valid, core, warp_id=(wg_index * 64 + w) % 1024)
            lx, ly, lz = lin % wx, (lin // wx) % wy, lin // (wx * wy)
            pre = {55: (lx & 0xFFFF) | ((ly & 0xFFFF) << 16), 56: lz,
                   57: np.full(LANES, wg_id[0]), 58: np.full(LANES, wg_id[1]), 59: np.full(LANES, wg_id[2]),
                   60: wg_id[0] * wx + lx, 61: wg_id[1] * wy + ly, 62: wg_id[2] * wz + lz}
            for r, val in pre.items():
                if self.preload_mask >> (r - 48) & 1:
                    warp.regs[r] = np.asarray(val, dtype=np.int64).astype(np.uint32)
                    warp.defined[r] = valid
            warps.append(warp)
        steps = 0
        while not all(w.done for w in warps):
            progressed = False
            for w in warps:
                while not w.done and not w.at_barrier:
                    self._step(w)
                    steps += 1
                    progressed = True
                    if steps > budget:
                        raise EmuError('step budget exhausted (endless loop?)')
            live = [w for w in warps if not w.done]
            if live and all(w.at_barrier for w in live):
                for w in live:
                    w.at_barrier = False
                    w.fibers[0][0] += 1
                progressed = True
            if not progressed:
                raise EmuError('deadlock: warps wait at a barrier that others never reach')
        return steps

    # -- registers --------------------------------------------------------
    def _check_reg(self, r):
        if self.regs_mode == 32 and r not in SPLIT:
            raise EmuError(f'r{r} does not exist with 32 registers per thread')

    def read_reg(self, w, r, mask, pc):
        self._check_reg(r)
        if r in w.pending:
            raise PoisonError(f'pc {pc}: r{r} read before the wait for slot {w.pending[r][0]}')
        if not w.defined[r][mask].all():
            raise PoisonError(f'pc {pc}: r{r} read but never written (lanes {np.nonzero(mask & ~w.defined[r])[0].tolist()})')
        return w.regs[r]

    def write_reg(self, w, r, val, mask, pc):
        self._check_reg(r)
        if r in w.pending:
            raise PoisonError(f'pc {pc}: r{r} overwritten while slot {w.pending[r][0]} still writes it')
        val = np.asarray(val)
        if val.dtype != np.uint32:
            val = (val.astype(np.int64) & M32).astype(np.uint32)
        w.regs[r][mask] = np.broadcast_to(val, (LANES,))[mask]
        w.defined[r][mask] = True

    # -- sources ------------------------------------------------------------
    def _special(self, w, page, idx, word, mask):
        name = SPECIAL_BY_INDEX.get((page, idx))
        if name == 'lane_id':
            v64 = np.arange(LANES, dtype=np.uint64)
        elif name == 'core_id':
            v64 = np.full(LANES, w.core, dtype=np.uint64)
        elif name == 'warp_id':
            v64 = np.full(LANES, w.warp_id | (63 << 32), dtype=np.uint64)
        elif name == 'workgroup_local_pointer':
            v64 = np.full(LANES, self.wls, dtype=np.uint64)
        elif name == 'program_counter':
            v64 = np.full(LANES, self.code_va + 8 * self.cur_pc, dtype=np.uint64)
        else:
            raise EmuError(f'special FAU value {name or (page, idx)} not emulated')
        return v64

    def src32(self, w, op, field, mask):
        b = op.f[field]
        if b < 0x80:
            return self.read_reg(w, b & 0x3F, mask, op.pc).copy()
        page = op.f.get('fau_page_index', 0)
        if b < 0xC0:
            slot = page * 32 + ((b >> 1) & 31)
            if slot >= len(self.fau):
                raise EmuError(f'pc {op.pc}: FAU slot u{slot} not provided')
            v = self.fau[slot]
            return np.full(LANES, (v >> 32) if b & 1 else (v & M32), dtype=np.uint32)
        if b < 0xE0:
            return np.full(LANES, va.ISA.SMALL_CONSTANTS[b & 31], dtype=np.uint32)
        v64 = self._special(w, page, (b & 31) >> 1, b & 1, mask)
        return ((v64 >> np.uint64(32)) if b & 1 else (v64 & np.uint64(M32))).astype(np.uint32)

    def src64(self, w, op, field, mask, widen='none'):
        b = op.f[field]
        if b < 0x80:
            r = b & 0x3F
            if widen in ('w1',):
                return self.read_reg(w, r + 1, mask, op.pc).astype(np.uint64)
            lo = self.read_reg(w, r, mask, op.pc).astype(np.uint64)
            if widen != 'none':
                return _widen64(lo, widen)
            hi = self.read_reg(w, r + 1, mask, op.pc).astype(np.uint64)
            return lo | (hi << np.uint64(32))
        page = op.f.get('fau_page_index', 0)
        if b < 0xC0:
            slot = page * 32 + ((b >> 1) & 31)
            if slot >= len(self.fau):
                raise EmuError(f'pc {op.pc}: FAU slot u{slot} not provided')
            v = np.full(LANES, self.fau[slot], dtype=np.uint64)
        elif b < 0xE0:
            v = np.full(LANES, va.ISA.SMALL_CONSTANTS[b & 31], dtype=np.uint64)
        else:
            v = self._special(w, page, (b & 31) >> 1, 0, mask)
        return _widen64(v, widen) if widen != 'none' else v

    # -- one instruction ------------------------------------------------------
    def _step(self, w):
        w.fibers.sort(key=lambda f: f[0])
        # merge fibers that reached the same pc
        merged = []
        for f in w.fibers:
            if merged and merged[-1][0] == f[0]:
                merged[-1][1] |= f[1]
            else:
                merged.append(f)
        w.fibers = merged
        fib = w.fibers[0]
        pc, mask = fib
        if pc >= len(self.ops):
            raise EmuError(f'execution ran off the end of the program (pc {pc})')
        op = self.ops[pc]
        self.cur_pc = pc
        self.clock += 1
        self.counts[op.unit] += 1
        self.issue += 2 if op.key[0] in ('SHADDX', 'IADD') and op.key[1] == 'u64' else 1
        next_pc = self._exec(w, op, mask)
        name = op.key[0]
        if name == 'BARRIER':
            if len(w.fibers) != 1 or not (mask == w.valid).all():
                raise EmuError(f'pc {pc}: BARRIER in divergent control flow')
            if any(p[0] in (0, 1, 2) for p in w.pending.values()) or w.mem_pending:
                raise PoisonError(f'pc {pc}: BARRIER with messages still pending on general slots')
            w.at_barrier = True
            return
        if isinstance(next_pc, tuple):          # divergent branch: (taken pc, taken mask)
            tpc, tmask = next_pc
            fall = mask & ~tmask
            w.fibers.pop(0)
            if tmask.any():
                w.fibers.append([tpc, tmask])
            if fall.any():
                w.fibers.append([pc + 1, fall])
        else:
            fib[0] = next_pc
        self._flow(w, op, mask)

    def _flow(self, w, op, mask):
        slots = va.FLOW_WAIT_SLOTS.get(op.flow, set()) & {0, 1, 2}
        if op.flow == 'end':
            slots = {0, 1, 2}
        for s in slots:
            self._commit(w, s)
        if op.flow == 'end':
            for f in w.fibers:
                if f[0] == op.pc + 1 and (f[1] == mask).all():
                    w.fibers.remove(f)
                    break
            if not w.fibers:
                w.done = True
        elif op.flow in ('discard', 'wait_resource'):
            raise EmuError(f'pc {op.pc}: flow {op.flow} is not for compute shaders')

    def _commit(self, w, slot):
        for r in [r for r, p in w.pending.items() if p[0] == slot]:
            _, vals, m = w.pending.pop(r)
            w.regs[r][m] = vals[m]
            w.defined[r][m] = True
        w.mem_pending = [p for p in w.mem_pending if p[0] != slot]

    def _exec(self, w, op, mask):
        name, var = op.key
        fn = getattr(self, 'op_' + name, None)
        if fn is None:
            raise EmuError(f'pc {op.pc}: {name} not emulated')
        r = fn(w, op, mask, var)
        return op.pc + 1 if r is None else r

    # -- ALU ------------------------------------------------------------------
    def _dest(self, w, op, val, mask):
        self.write_reg(w, op.f['dest_register_index'], val, mask, op.pc)

    def _isrc(self, w, op, i, mask, signed, widen_field=None):
        v = self.src32(w, op, f'src{i}', mask)
        if widen_field and widen_field in op.f:
            v = _widen32(v, op.e(widen_field), signed)
        return v

    def op_NOP(self, w, op, mask, var):
        return None

    def op_MOV(self, w, op, mask, var):
        self._dest(w, op, self.src32(w, op, 'src0', mask), mask)

    def op_IADD_IMM(self, w, op, mask, var):
        v = self.src32(w, op, 'src0', mask).astype(np.uint64) + np.uint64(op.f['imm1w'])
        self._dest(w, op, (v & np.uint64(M32)).astype(np.uint32), mask)

    def _addsub(self, w, op, mask, var, sub):
        if var == 'v4u8':
            a = _bytes(_swz(self.src32(w, op, 'src0', mask), op.e('lanes0'))).astype(np.int32)
            b = _bytes(_swz(self.src32(w, op, 'src1', mask), op.e('lanes1'))).astype(np.int32)
            r = a - b if sub else a + b
            r = np.clip(r, 0, 255) if op.f['saturate'] else r & 0xFF
            return self._dest(w, op, _unbytes(r), mask)
        if var == 'u64':
            a = self.src64(w, op, 'src0', mask, op.e('widen0'))
            b = self.src64(w, op, 'src1', mask, op.e('widen1'))
            if op.f['saturate']:
                raise EmuError('saturating 64-bit add not emulated')
            r = a - b if sub else a + b
            d = op.f['dest_register_index']
            self.write_reg(w, d, (r & np.uint64(M32)).astype(np.uint32), mask, op.pc)
            self.write_reg(w, d + 1, (r >> np.uint64(32)).astype(np.uint32), mask, op.pc)
            return None
        signed = var == 's32'
        a = self._isrc(w, op, 0, mask, signed, 'widen0').astype(np.int64)
        b = self._isrc(w, op, 1, mask, signed, 'widen1').astype(np.int64)
        if signed:
            a, b = _s32(a), _s32(b)
        r = a - b if sub else a + b
        if op.f['saturate']:
            r = np.clip(r, -2**31, 2**31 - 1) if signed else np.clip(r, 0, M32)
        self._dest(w, op, (r & M32).astype(np.uint32), mask)

    def op_IADD(self, w, op, mask, var):
        return self._addsub(w, op, mask, var, False)

    def op_ISUB(self, w, op, mask, var):
        return self._addsub(w, op, mask, var, True)

    def op_IMUL(self, w, op, mask, var):
        if op.f['saturate']:
            raise EmuError('saturating IMUL not emulated')
        signed = var == 's32'
        a = self._isrc(w, op, 0, mask, signed, 'widen0').astype(np.uint64)
        b = self._isrc(w, op, 1, mask, signed, 'widen1').astype(np.uint64)
        self._dest(w, op, ((a * b) & np.uint64(M32)).astype(np.uint32), mask)

    def _shift(self, w, op, mask, var):
        name = op.key[0]
        kind = op.e('shift_operation')
        bitop = op.e('bitwise_operation')
        b = self.src32(w, op, 'src2', mask)
        if op.f['not2']:
            b = ~b
        if var == 'v4i8':
            a = _bytes(_swz(self.src32(w, op, 'src0', mask), op.e('lanes0')))
            s = _bytes(_swz(self.src32(w, op, 'src1', mask), op.e('lanes1')))
            if (s[mask] >= 8).any():
                raise EmuError(f'pc {op.pc}: byte shift by 8 or more is not emulated')
            if kind == 'lshift':
                r = (a.astype(np.uint32) << s) & 0xFF
            elif kind == 'rshift':
                r = a >> s
            else:
                r = (a.astype(np.int8) >> s).astype(np.uint8)
            av = _unbytes(r)
        else:
            a = self.src32(w, op, 'src0', mask)
            a = _widen32(a, op.e('widen0'), kind == 'arshift')
            lane = op.e('lanes1')
            s = (self.src32(w, op, 'src1', mask) >> np.uint32(8 * int(lane[1]))) & np.uint32(0xFF)
            if (s[mask] >= 32).any():
                raise EmuError(f'pc {op.pc}: shift by 32 or more is not emulated')
            if kind == 'lshift':
                av = (a.astype(np.uint64) << s.astype(np.uint64)) & np.uint64(M32)
            elif kind == 'rshift':
                av = a >> s
            else:
                av = (a.view(np.int32) >> s.astype(np.int32)).view(np.uint32)
            av = av.astype(np.uint32)
        r = {'and': av & b, 'or': av | b, 'xor': av ^ b}[bitop]
        if op.f['not_result']:
            r = ~r
        self._dest(w, op, r, mask)

    op_LSHIFT_AND = op_RSHIFT_AND = op_ARSHIFT_AND = _shift
    op_LSHIFT_OR = op_RSHIFT_OR = op_LSHIFT_XOR = op_RSHIFT_XOR = _shift

    def op_MUX(self, w, op, mask, var):
        a, b, m = (self.src32(w, op, f'src{i}', mask) for i in range(3))
        mode = op.e('muxf')
        if mode == 'bit':
            r = (a & m) | (b & ~m)
        elif mode == 'neg':
            r = np.where(m.view(np.int32) < 0, a, b)
        elif mode == 'int_zero':
            r = np.where(m == 0, a, b)
        else:
            r = np.where((m & np.uint32(0x7FFFFFFF)) == 0, a, b)
        self._dest(w, op, r, mask)

    def op_MKVEC(self, w, op, mask, var):
        if var != 'v2i16':
            raise EmuError(f'pc {op.pc}: MKVEC.{var} not emulated')
        a, b = (self.src32(w, op, f'src{i}', mask) >> np.uint32(16 * int(op.e(f'lane{i}')[1])) & np.uint32(0xFFFF)
                for i in range(2))
        self._dest(w, op, a | (b << np.uint32(16)), mask)

    def op_IDPADD(self, w, op, mask, var):
        a = _bytes(self.src32(w, op, 'src0', mask))
        b = _bytes(self.src32(w, op, 'src1', mask))
        acc = self.src32(w, op, 'src2', mask)
        if var == 'v4s8':
            dot = (a.view(np.int8).astype(np.int64) * b.view(np.int8).astype(np.int64)).sum(axis=1)
            r = acc.view(np.int32).astype(np.int64) + dot
            r = np.clip(r, -2**31, 2**31 - 1) if op.f['saturate'] else r
        else:
            dot = (a.astype(np.int64) * b.astype(np.int64)).sum(axis=1)
            r = acc.astype(np.int64) + dot
            r = np.clip(r, 0, M32) if op.f['saturate'] else r
        self._dest(w, op, (r & M32).astype(np.uint32), mask)

    def _fsrc(self, w, op, i, mask):
        v = self.src32(w, op, f'src{i}', mask)
        how = op.e(f'widen{i}')
        if how != 'none':                   # an fp16 half, exact in f32 (subnormals too)
            v = (v >> np.uint32(16 * int(how[1])) & np.uint32(0xFFFF)).astype(np.uint16)
            v = v.view(np.float16).astype(np.float32).view(np.uint32)
        if op.f.get(f'abs{i}'):
            v = v & np.uint32(0x7FFFFFFF)
        if op.f.get(f'neg{i}'):
            v = v ^ np.uint32(0x80000000)
        return v.view(np.float32).astype(np.float64)

    def _hsrc(self, w, op, i, mask):            # the fp16 halves [lanes][2] of a v2f16 source
        v = self.src32(w, op, f'src{i}', mask)
        how = op.e(f'swz{i}')                   # hXY: X for the low result, Y for the high one
        h = np.stack([v >> np.uint32(16 * int(how[k])) & np.uint32(0xFFFF) for k in (1, 2)], axis=1).astype(np.uint16)
        if op.f.get(f'abs{i}'):
            h = h & np.uint16(0x7FFF)
        if op.f.get(f'neg{i}'):
            h = h ^ np.uint16(0x8000)
        return h.view(np.float16)

    def _fresult(self, w, op, r, mask):
        if op.e('round') != 'none':
            raise EmuError(f'pc {op.pc}: rounding mode {op.e("round")} not emulated (only round to nearest even)')
        r = r.astype(np.float32)
        c = op.e('clamp')
        if c == 'clamp_0_inf':
            r = np.maximum(r, np.float32(0))
        elif c == 'clamp_m1_1':
            r = np.clip(r, np.float32(-1), np.float32(1))
        elif c == 'clamp_0_1':
            r = np.clip(r, np.float32(0), np.float32(1))
        self._dest(w, op, r.view(np.uint32), mask)

    def op_FMA(self, w, op, mask, var):
        if var == 'v2f16':
            if op.e('round') != 'none' or op.e('clamp') != 'none':
                raise EmuError(f'pc {op.pc}: rounding/clamp on FMA.v2f16 not emulated')
            r = fma16(*(self._hsrc(w, op, i, mask) for i in range(3))).view(np.uint16).astype(np.uint32)
            return self._dest(w, op, r[:, 0] | (r[:, 1] << np.uint32(16)), mask)
        a, b, c = (self._fsrc(w, op, i, mask) for i in range(3))
        self._fresult(w, op, fma32(a, b, c), mask)

    def op_FADD(self, w, op, mask, var):
        a, b = (self._fsrc(w, op, i, mask) for i in range(2))
        with np.errstate(all='ignore'):
            self._fresult(w, op, a + b, mask)

    def _int_to_f32(self, w, op, mask, signed):
        if op.e('round') != 'none':
            raise EmuError(f'pc {op.pc}: rounding mode {op.e("round")} not emulated')
        v = self.src32(w, op, 'src0', mask)
        x = v.view(np.int32) if signed else v
        self._dest(w, op, x.astype(np.float32).view(np.uint32), mask)

    def op_S32_TO_F32(self, w, op, mask, var):
        self._int_to_f32(w, op, mask, True)

    def op_U32_TO_F32(self, w, op, mask, var):
        self._int_to_f32(w, op, mask, False)

    def op_U8_TO_F32(self, w, op, mask, var):
        v = self.src32(w, op, 'src0', mask) >> np.uint32(8 * int(op.e('lane0')[1])) & np.uint32(0xFF)
        self._dest(w, op, v.astype(np.float32).view(np.uint32), mask)

    def _f32_to_int(self, w, op, mask, signed):
        v = self.src32(w, op, 'src0', mask)
        if op.f['abs0']:
            v = v & np.uint32(0x7FFFFFFF)
        if op.f['neg0']:
            v = v ^ np.uint32(0x80000000)
        rnd = op.e('round')
        fn = {'none': np.rint, 'round_up': np.ceil, 'round_down': np.floor, 'round_zero': np.trunc}.get(rnd)
        if fn is None:
            raise EmuError(f'pc {op.pc}: rounding mode {rnd} not emulated')
        y = fn(v.view(np.float32).astype(np.float64))
        y = np.nan_to_num(y, nan=0.0)
        lo, hi = (-2**31, 2**31 - 1) if signed else (0, M32)
        y = np.clip(y, lo, hi).astype(np.int64)
        self._dest(w, op, (y & M32).astype(np.uint32), mask)

    def op_F32_TO_S32(self, w, op, mask, var):
        self._f32_to_int(w, op, mask, True)

    def op_F32_TO_U32(self, w, op, mask, var):
        self._f32_to_int(w, op, mask, False)

    def op_V2F32_TO_V2F16(self, w, op, mask, var):
        if op.e('round') != 'none' or op.e('clamp') != 'none':
            raise EmuError(f'pc {op.pc}: rounding/clamp on V2F32_TO_V2F16 not emulated')
        h = []
        for i in range(2):
            v = self.src32(w, op, f'src{i}', mask)
            if op.f[f'abs{i}']:
                v = v & np.uint32(0x7FFFFFFF)
            if op.f[f'neg{i}']:
                v = v ^ np.uint32(0x80000000)
            with np.errstate(all='ignore'):
                h.append(v.view(np.float32).astype(np.float16).view(np.uint16).astype(np.uint32))
        self._dest(w, op, h[0] | (h[1] << np.uint32(16)), mask)

    def _cmp(self, op, a, b, signed):
        if signed:
            a, b = a.view(np.int32), b.view(np.int32)
        c = op.e('cmpf')
        return {'eq': a == b, 'ne': a != b, 'lt': a < b, 'le': a <= b, 'gt': a > b, 'ge': a >= b}[c]

    def op_CSEL(self, w, op, mask, var):
        a, b, t, e = (self.src32(w, op, f'src{i}', mask) for i in range(4))
        self._dest(w, op, np.where(self._cmp(op, a, b, var == 's32'), t, e), mask)

    def op_ICMP_OR(self, w, op, mask, var):
        signed = var == 's32'
        a = self._isrc(w, op, 0, mask, signed, 'widen0')
        b = self._isrc(w, op, 1, mask, signed, 'widen1')
        c = self.src32(w, op, 'src2', mask)
        true = {'i1': 1, 'f1': 0x3F800000, 'm1': M32}[op.e('result_type')]
        r = np.where(self._cmp(op, a, b, signed), np.uint32(true), np.uint32(0)) | c
        self._dest(w, op, r, mask)

    def op_SHADD(self, w, op, mask, var):
        a = self.src64(w, op, 'src0', mask)
        b = self.src64(w, op, 'src1', mask, op.e('widen1'))
        r = a + (b << np.uint64(op.f['shift']))
        d = op.f['dest_register_index']
        self.write_reg(w, d, (r & np.uint64(M32)).astype(np.uint32), mask, op.pc)
        self.write_reg(w, d + 1, (r >> np.uint64(32)).astype(np.uint32), mask, op.pc)

    def op_CLPER(self, w, op, mask, var):
        if len(w.fibers) != 1:
            raise EmuError(f'pc {op.pc}: CLPER in divergent control flow')
        a = self.src32(w, op, 'src0', w.valid)
        lane = op.e('lanes1')
        idx = (self.src32(w, op, 'src1', mask) >> np.uint32(8 * int(lane[1]))) & np.uint32(0xFF)
        # The hardware takes one lane index for the whole warp (Mesa lowers to
        # CLPER only when the index is warp-invariant); with a per-lane index
        # the board gave every lane the same value.
        if len(set(idx[mask].tolist())) > 1:
            raise EmuError(f'pc {op.pc}: CLPER lane index differs between lanes: {idx[mask].tolist()}')
        k = int(idx[mask][0]) if mask.any() else 0
        size = {'subgroup2': 2, 'subgroup4': 4, 'subgroup8': 8, 'subgroup16': 16}[op.e('subgroup')]
        lop = op.e('lane_op')
        me = np.arange(LANES)
        base = me & ~(size - 1)
        inside = np.ones(LANES, dtype=bool)
        if lop == 'none':                   # broadcast lane k of the cluster
            src = base | (k & (size - 1))
        elif lop == 'xor':
            src = me ^ (k & (size - 1))
        elif lop == 'rotate':               # SPIR-V rotate: lane (L + k) mod size
            src = base | ((me + k) & (size - 1))
        elif lop == 'shift':                # signed k, no wrap: outside is inactive
            off = me - base + (k - 256 if k > 127 else k)
            inside = (off >= 0) & (off < size)
            src = base | (off & (size - 1))
        else:
            raise EmuError(f'pc {op.pc}: CLPER lane_op {lop} not emulated')
        inactive = {'zero': 0, 'umax': M32, 'i1': 1, 'f1': 0x3F800000}.get(op.e('inactive_result'))
        if inactive is None:
            raise EmuError(f'pc {op.pc}: CLPER inactive_result {op.e("inactive_result")} not emulated')
        val = np.where(inside & mask[src], a[src], np.uint32(inactive))
        self._dest(w, op, val.astype(np.uint32), mask)

    def op_BRANCH(self, w, op, mask, var):
        v = self.src32(w, op, 'src0', mask)
        comb = op.e('combine')
        if comb == 'h0':
            v = v & np.uint32(0xFFFF)
        elif comb == 'h1':
            v = v >> np.uint32(16)
        elif comb != 'none':
            raise EmuError(f'pc {op.pc}: BRANCHZ combine {comb} not emulated')
        off = op.f['offset']
        off = off - (1 << 27) if off >> 26 else off
        taken = (v != 0) if not op.f['not'] else (v == 0)
        taken = taken & mask
        target = op.pc + 1 + off
        if not taken.any():
            return op.pc + 1
        if (taken == mask).all():
            return target
        return (target, taken)

    def op_BARRIER(self, w, op, mask, var):
        if op.flow != 'wait':
            raise EmuError(f'pc {op.pc}: BARRIER without .wait')
        return op.pc        # the scheduler advances it when all warps arrive

    # -- messages ---------------------------------------------------------------
    def _staging(self, op, n):
        return list(range(op.f['staging_register_index'], op.f['staging_register_index'] + n))

    def _mem_hazard(self, w, op, kind, ranges, mask):
        for slot, k, rs in w.mem_pending:
            if kind == 'load' and k == 'store' or kind == 'store':
                for lo, hi in rs:
                    for lo2, hi2 in ranges:
                        if lo < hi2 and lo2 < hi:
                            raise PoisonError(f'pc {op.pc}: {kind} overlaps a {k} still pending on slot {slot}')

    def _ls_cycles(self, kind, ranges, lanes):
        quads = {}
        for l, (lo, hi) in zip(lanes, ranges):
            quads.setdefault(int(l) >> 2, set()).update(range(lo >> 6, (hi + 63) >> 6))
        n = sum(len(q) for q in quads.values())
        self.ls[kind] += 1
        self.ls['quads'] += n
        self.ls['warp'] += max(4, len(set().union(*quads.values())))
        self.ls['wide'] += n > len(quads)

    def _addresses(self, w, op, mask, nbytes):
        base = self.src64(w, op, 'src0', mask)
        off = op.f['offset']
        off = off - 0x10000 if off & 0x8000 else off
        with np.errstate(over='ignore'):
            addr = base.astype(np.uint64) + np.uint64(off & 0xFFFFFFFFFFFFFFFF)
        align = 4 if nbytes == 12 else min(nbytes, 16)
        lanes = np.nonzero(mask)[0]
        for l in lanes:
            if int(addr[l]) % align:
                raise EmuError(f'pc {op.pc}: lane {l}: address 0x{int(addr[l]):x} not aligned to {align}')
        return addr, lanes

    def op_LOAD(self, w, op, mask, var):
        nbytes = {'i32': 4, 'i64': 8, 'i96': 12, 'i128': 16}[var]
        regs = self._staging(op, nbytes // 4)
        addr, lanes = self._addresses(w, op, mask, nbytes)
        ranges = [(int(addr[l]), int(addr[l]) + nbytes) for l in lanes]
        self._mem_hazard(w, op, 'load', ranges, mask)
        self._ls_cycles('load', ranges, lanes)
        vals = np.zeros((len(regs), LANES), dtype=np.uint32)
        for l in lanes:
            vals[:, l] = self.mem.read(int(addr[l]), nbytes).view(np.uint32)
        for i, r in enumerate(regs):
            self._check_reg(r)
            if r in w.pending:
                raise PoisonError(f'pc {op.pc}: LOAD into r{r}, still pending on slot {w.pending[r][0]}')
            w.pending[r] = (op.slot, vals[i], mask.copy())
        w.mem_pending.append((op.slot, 'load', ranges))

    def op_STORE(self, w, op, mask, var):
        nbytes = {'i32': 4, 'i64': 8, 'i96': 12, 'i128': 16}[var]
        regs = self._staging(op, nbytes // 4)
        data = [self.read_reg(w, r, mask, op.pc) for r in regs]
        addr, lanes = self._addresses(w, op, mask, nbytes)
        ranges = [(int(addr[l]), int(addr[l]) + nbytes) for l in lanes]
        self._mem_hazard(w, op, 'store', ranges, mask)
        self._ls_cycles('store', ranges, lanes)
        for l in lanes:
            self.mem.write(int(addr[l]), np.array([d[l] for d in data], dtype=np.uint32).view(np.uint8))
        w.mem_pending.append((op.slot, 'store', ranges))

    def op_LD_GCLK(self, w, op, mask, var):
        src = op.e('source')
        v = self.clock if src == 'cycle_counter' else self.clock // 40
        regs = self._staging(op, 2)
        for i, r in enumerate(regs):
            self._check_reg(r)
            if r in w.pending:
                raise PoisonError(f'pc {op.pc}: LD_GCLK into r{r}, still pending')
            w.pending[r] = (op.slot, np.full(LANES, (v >> (32 * i)) & M32, dtype=np.uint32), mask.copy())


# ---------------------------------------------------------------------------
# helpers

def _s32(a):
    a = a & M32
    return np.where(a >= 2**31, a - 2**32, a)


def _bytes(v):
    return v.astype(np.uint32).view(np.uint8).reshape(-1, 4)


def _unbytes(b):
    return np.ascontiguousarray(np.asarray(b, dtype=np.int64).astype(np.uint8)).view(np.uint32).reshape(-1)


SWZ = {'b0123': (0, 1, 2, 3), 'b3210': (3, 2, 1, 0), 'b0101': (0, 1, 0, 1), 'b2323': (2, 3, 2, 3),
       'b0000': (0, 0, 0, 0), 'b1111': (1, 1, 1, 1), 'b2222': (2, 2, 2, 2), 'b3333': (3, 3, 3, 3),
       'b2301': (2, 3, 0, 1), 'b1032': (1, 0, 3, 2), 'b0011': (0, 0, 1, 1), 'b2233': (2, 2, 3, 3)}


def _swz(v, name):
    if name == 'b0123':
        return v
    b = _bytes(v)[:, list(SWZ[name])]
    return _unbytes(b)


def _widen32(v, how, signed):
    if how == 'none':
        return v
    if how in ('h0', 'h1'):
        x = (v >> np.uint32(16 * int(how[1]))) & np.uint32(0xFFFF)
        return (x.astype(np.int16).astype(np.int32).view(np.uint32) if signed else x).astype(np.uint32)
    if how in ('b0', 'b1', 'b2', 'b3'):
        x = (v >> np.uint32(8 * int(how[1]))) & np.uint32(0xFF)
        return (x.astype(np.int8).astype(np.int32).view(np.uint32) if signed else x).astype(np.uint32)
    raise EmuError(f'widen {how} not emulated')


def _widen64(v, how):
    v = v.astype(np.uint64)
    if how == 'none':
        return v
    if how == 'w0':
        return v & np.uint64(M32)
    if how == 'w1':
        return v >> np.uint64(32)
    if how in ('h0', 'h1'):
        return (v >> np.uint64(16 * int(how[1]))) & np.uint64(0xFFFF)
    if how in ('b0', 'b1', 'b2', 'b3'):
        return (v >> np.uint64(8 * int(how[1]))) & np.uint64(0xFF)
    raise EmuError(f'widen {how} not emulated')


def read_meta(path):
    meta = {'fau': {}}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        k, _, v = line.partition(' ')
        if k == 'fau':
            slot, _, rest = v.partition(' ')
            meta['fau'][int(slot)] = rest
        else:
            meta[k] = v
    return meta


def emulator_for(code, meta, **kw):
    """An Emulator set up from a metadata file's values."""
    return Emulator(code, regs=int(meta['regs']), preload_mask=int(meta['preload_mask'], 0),
                    wg_size=tuple(int(x) for x in meta['wg_size'].split()), **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('binary')
    ap.add_argument('--meta', required=True)
    ap.add_argument('--grid', type=int, default=1, help='number of workgroups (1-D)')
    ap.add_argument('--fau', action='append', default=[], help='extra 64-bit FAU values after slot 0 (ints)')
    ap.add_argument('--out-bytes', type=int, default=4096)
    args = ap.parse_args()
    meta = read_meta(args.meta)
    code = open(args.binary, 'rb').read()
    emu = emulator_for(code, meta)
    mem = Memory()
    out = mem.alloc(args.out_bytes, fill=0xFF)
    steps = emu.run((args.grid, 1, 1), [out] + [int(x, 0) for x in args.fau], mem)
    print(f'{steps} warp instructions; per unit {emu.counts}')
    words = mem.u32(out, min(args.out_bytes // 4, 64))
    print(' '.join(f'{x:08x}' for x in words))


if __name__ == '__main__':
    main()
