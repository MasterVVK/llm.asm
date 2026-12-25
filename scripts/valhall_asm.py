#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Assembler for a subset of the Valhall v10 shader ISA (Mali-G610 in the RK3588).

The bit fields come from scripts/valhall_isa_v10.py, generated from Arm's ISA
description in Mesa (see scripts/valhall_gen_tables.py). The syntax is the one
of Mesa's Valhall assembler and disassembler, so every instruction we emit can
be cross-checked against them (scripts/valhall_mesa_check.py).

  python3 -I scripts/valhall_asm.py SHADER.vasm -o SHADER.bin [--lst SHADER.lst]
          [--meta SHADER.meta] [--mesa SHADER.mesa] [-D NAME=VALUE ...]

Outputs: the raw program (64-bit little-endian words, zero padded to
ALIGN(size + 16, 128) as the hardware prefetches past the end), a listing, a
metadata file with everything the driver needs to launch the shader (register
allocation, preloaded registers, workgroup size, FAU layout; format in
aarch64/shaders/README.md), and the program as plain Mesa-syntax lines.

Source format (one instruction per line, Mesa syntax):

  label:                       ; ';', '//' and '#' at the start of a line comment
  OP.mods  @staging, dest, src, ..., name:imm
  IADD_IMM.i32 r0, 0x0, #0x7B
  LOAD.i128.unsigned.slot0 @r4:r5:r6:r7, [r0:r1], offset:16
  BRANCHZ.reconverge r2, offset:loop     ; a label as branch target

Operands: rN, [rN:rN+1] (64-bit pair), uN (64-bit FAU slot) or uN.w0/.w1,
hardware immediates as hex (0x0, 0xFFFFFFFF, 0x03020100, 1.0f is 0x3F800000,
...), special values lane_id.w0, core_id.w0, warp_id.w0,
workgroup_local_pointer[.w0/.w1], ...; source modifiers .neg .abs .not, widen
.h0 .h1 .b0-.b3 .w0, shift/lane byte .b00 .b11 .b22 .b33, byte swizzles .b0123
etc.; MKVEC.v2i16 takes a 16-bit half of each source, .h0 or .h1. The last-use
marker 'rN^' is rejected on purpose.

Directives:
  .regs 32|64|auto     SPD register allocation (32 = r0-r15 and r48-r63 only)
  .preload rN ...      registers the hardware fills (compute: r55 local id x|y<<16,
                       r56 local z, r57-r59 workgroup id, r60-r62 global id)
  .wg_size X [Y [Z]]   workgroup size the program assumes
  .fau N NAME [text]   64-bit FAU slot N is NAME (usable as an operand)
  .req NAME rN         register alias
  .set NAME EXPR       assembly-time constant (also -D NAME=VALUE)
  .memorder relaxed    in-flight loads and stores never alias (skips the
                       memory-ordering check, keeps the register checks)
  .meta KEY TEXT       copied to the metadata file
  .error TEXT          stop with this message (inside .if)
  .include "FILE"   .macro NAME ARGS / .endm   .rept N / .endr
  .irp VAR, V1, V2 / .endr   .if EXPR / .ifdef NAME / .ifndef NAME / .else / .endif
  {EXPR} anywhere in a line is replaced by its value, \\ARG by a macro argument.

Checks (errors stop the assembly): operand ranges and the 32-register mode,
pair and staging alignment, the FAU limits of an instruction, reads of
registers that are not written on every path, and the scoreboard: a register
written by a LOAD/LD_GCLK may not be read or written before an earlier
instruction (the wait applies after its instruction) waited for that slot;
loads, stores and BARRIER are ordered; .reconverge is required at the end of a
block that branches or falls into a join; the program must end with .end.
"""

import argparse
import ast
import importlib.util
import os
import re
import struct
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ISA = _load('valhall_isa_v10')


class AsmError(Exception):
    def __init__(self, msg, where=None):
        super().__init__(msg)
        self.msg, self.where = msg, where

    def __str__(self):
        return f'{self.where}: {self.msg}' if self.where else self.msg


# ---------------------------------------------------------------------------
# Instruction tables (from the Arm XML)

class Field:
    __slots__ = ('name', 'pos', 'width', 'type', 'exact', 'default', 'restrict', 'modifier')

    def __init__(self, t):
        (self.name, self.pos, self.width, self.type, self.exact, self.default,
         self.restrict, self.modifier) = t

    def enum(self):
        return ISA.ENUMS.get(self.type)

    def value_of(self, name):
        if isinstance(name, int):
            return name
        if name.isdigit():
            return int(name)
        e = self.enum()
        if e is None or name not in e:
            raise AsmError(f'field {self.name}: no value {name!r}')
        return e[name]


class Table:
    def __init__(self, key, unit, fields):
        self.key, self.unit = key, unit
        self.fields = [Field(t) for t in fields]
        self.byname = {f.name: f for f in self.fields if f.name}

    def encode(self, values):
        """values: field name -> int or enum name. Fills exact and default fields."""
        word, used = 0, set()
        for f in self.fields:
            if f.name is None:
                continue
            if f.exact is not None:
                v = f.value_of(f.exact)
                if f.name in values and f.value_of(values[f.name]) != v:
                    raise AsmError(f'{self.key[0]}: field {f.name} must be {f.exact}')
            elif f.name in values:
                v = f.value_of(values[f.name])
            elif f.default is not None:
                v = f.value_of(f.default)
            else:
                v = 0
            used.add(f.name)
            if v < 0 or v >> f.width:
                raise AsmError(f'{self.key[0]}: value {v} does not fit field {f.name} ({f.width} bits)')
            word |= v << f.pos
        extra = set(values) - used
        if extra:
            raise AsmError(f'{self.key[0]}: unknown fields {sorted(extra)}')
        problems = self.check(word)
        if problems:
            raise AsmError(f'{self.key[0]}.{self.key[1]}: invalid encoding: {problems}')
        return word

    def check(self, word):
        """Problems of a word against this table (empty if it decodes as this instruction)."""
        bad = []
        for f in self.fields:
            v = (word >> f.pos) & ((1 << f.width) - 1)
            if f.name is None:
                if v:
                    bad.append(f'reserved bits {f.pos}..{f.pos + f.width - 1} = {v}')
                continue
            e = f.enum()
            if f.exact is not None:
                if v != f.value_of(f.exact):
                    bad.append(f'{f.name}={v} (must be {f.exact})')
            elif f.restrict and e:
                if v not in {e[n] for n in f.restrict if n in e}:
                    bad.append(f'{f.name}={v} not in {f.restrict}')
            elif e is not None and v not in e.values():
                bad.append(f'{f.name}={v} not a {f.type}')
        return bad

    def fields_of(self, word):
        return {f.name: (word >> f.pos) & ((1 << f.width) - 1) for f in self.fields if f.name}


TABLES = {k: Table(k, unit, fields) for k, (unit, fields) in ISA.INSTRUCTIONS.items()}


def decode(word):
    """(table, fields) of the subset instruction a 64-bit word encodes."""
    hits = [t for t in TABLES.values() if not t.check(word)]
    if len(hits) != 1:
        raise AsmError(f'word 0x{word:016x} decodes as {[t.key for t in hits] or "nothing"} in the v10 subset')
    return hits[0], hits[0].fields_of(word)


def enum_name(type_, value):
    for k, v in ISA.ENUMS[type_].items():
        if v == value:
            return k
    return str(value)


FLOW = ISA.ENUMS['flow_control_m']
FLOW_WAIT_SLOTS = {'none': set(), 'wait0': {0}, 'wait1': {1}, 'wait01': {0, 1}, 'wait2': {2},
                   'wait02': {0, 2}, 'wait12': {1, 2}, 'wait012': {0, 1, 2},
                   'wait0126': {0, 1, 2, 6}, 'wait': {0, 1, 2, 6, 7}, 'reconverge': set(), 'end': set()}

SPECIAL = {}            # name -> (page, index)
for _page, _names in ISA.SPECIAL_FAU.items():
    for _n, _i in _names.items():
        SPECIAL[_n] = (_page, _i)
SPECIAL_64 = {'thread_local_pointer', 'workgroup_local_pointer', 'resource_table_pointer', 'program_counter'}
SPECIAL_COMPUTE = {'warp_id', 'thread_local_pointer', 'workgroup_local_pointer', 'resource_table_pointer',
                   'lane_id', 'core_id', 'program_counter'}

# ---------------------------------------------------------------------------
# Syntax forms: Mesa mnemonic -> Arm instruction and operand layout.
#
# Operand kinds: ('sw', counts) staging written, ('sr', counts) staging read,
# ('d32',) / ('d64',) destination, ('s32', field, srcmods) / ('s64', field, srcmods)
# source, ('imm', field, kind) immediate. srcmods: dict source modifier class ->
# Arm field (widen, widenf, swz16, lane8, lane16, lanes, lanes0, not, neg, abs, combine).

WIDEN_INT = ('none', 'h0', 'h1', 'b0', 'b1', 'b2', 'b3')
SWZ8 = ('b0123', 'b3210', 'b0101', 'b2323', 'b0000', 'b1111', 'b2222', 'b3333',
        'b2301', 'b1032', 'b0011', 'b2233')
LANE_BYTE = {'b00': 'b0', 'b11': 'b1', 'b22': 'b2', 'b33': 'b3'}     # Mesa name -> Arm i32 lane


def _alu2(arm, sat=True, widen=True):
    return dict(arm=arm, ops=[('d32',), ('s32', 'src0', {'widen': 'widen0'} if widen else {}),
                              ('s32', 'src1', {'widen': 'widen1'} if widen else {})],
                mods={'saturate': ('saturate', 'sat')} if sat else {})


def _shift(arm, v4=False):
    if v4:
        a, s = {'lanes0': 'lanes0'}, {'lanes': 'lanes1'}
    else:
        a, s = {'widen': 'widen0'}, {'lanes': 'lanes1'}
    return dict(arm=arm, ops=[('d32',), ('s32', 'src0', a), ('s32', 'src1', s), ('s32', 'src2', {'not': 'not2'})],
                mods={'not_result': ('not_result', 'not')})


ROUND = {'rte': 'none', 'rtp': 'round_up', 'rtn': 'round_down', 'rtz': 'round_zero'}
CLAMP = {'clamp_0_inf': 'clamp_0_inf', 'clamp_m1_1': 'clamp_m1_1', 'clamp_0_1': 'clamp_0_1'}
COND = {c: c for c in ('eq', 'gt', 'ge', 'ne', 'lt', 'le')}


def _round_mods(field='round'):
    m = {k: (field, v) for k, v in ROUND.items()}
    return m


FORMS = {
    'NOP': dict(arm=('NOP', ''), ops=[], mods={}),
    'MOV.i32': dict(arm=('MOV', 'i32'), ops=[('d32',), ('s32', 'src0', {})], mods={}),
    'IADD_IMM.i32': dict(arm=('IADD_IMM', 'i32'), ops=[('d32',), ('s32', 'src0', {}), ('imm', 'imm1w', 'const32')], mods={}),
    'IADD.u32': _alu2(('IADD', 'u32')),
    'IADD.s32': _alu2(('IADD', 's32')),
    'ISUB.u32': _alu2(('ISUB', 'u32')),
    'ISUB.s32': _alu2(('ISUB', 's32')),
    'IMUL.i32': _alu2(('IMUL', 'u32')),
    'IMUL.s32': _alu2(('IMUL', 's32')),
    'IADD.v4u8': dict(arm=('IADD', 'v4u8'), ops=[('d32',), ('s32', 'src0', {'lanes0': 'lanes0'}),
                                                 ('s32', 'src1', {'lanes0': 'lanes1'})],
                      mods={'saturate': ('saturate', 'sat')}),
    'IADD.u64': dict(arm=('IADD', 'u64'), ops=[('d64',), ('s64', 'src0', {'widen64': 'widen0'}),
                                               ('s64', 'src1', {'widen64': 'widen1'})],
                     mods={'saturate': ('saturate', 'sat')}),
    'LSHIFT_AND.i32': _shift(('LSHIFT_AND', 'i32')),
    'RSHIFT_AND.i32': _shift(('RSHIFT_AND', 'i32')),
    'ARSHIFT_AND.i32': _shift(('ARSHIFT_AND', 'i32')),
    'LSHIFT_OR.i32': _shift(('LSHIFT_OR', 'i32')),
    'RSHIFT_OR.i32': _shift(('RSHIFT_OR', 'i32')),
    'LSHIFT_XOR.i32': _shift(('LSHIFT_XOR', 'i32')),
    'RSHIFT_XOR.i32': _shift(('RSHIFT_XOR', 'i32')),
    'LSHIFT_AND.v4i8': _shift(('LSHIFT_AND', 'v4i8'), v4=True),
    'RSHIFT_AND.v4i8': _shift(('RSHIFT_AND', 'v4i8'), v4=True),
    'RSHIFT_OR.v4i8': _shift(('RSHIFT_OR', 'v4i8'), v4=True),
    'MUX.i32': dict(arm=('MUX', 'i32'), ops=[('d32',), ('s32', 'src0', {}), ('s32', 'src1', {}), ('s32', 'src2', {})],
                    mods={m: ('muxf', m) for m in ('neg', 'int_zero', 'fp_zero', 'bit')}),
    # (src0's half) | (src1's half) << 16; with src0 = 0x0.h0 it widens a BF16 half to its f32
    'MKVEC.v2i16': dict(arm=('MKVEC', 'v2i16'), ops=[('d32',), ('s32', 'src0', {'lane16': 'lane0'}),
                                                     ('s32', 'src1', {'lane16': 'lane1'})], mods={}),
    'IDPADD.v4s8': dict(arm=('IDPADD', 'v4s8'), ops=[('d32',), ('s32', 'src0', {}), ('s32', 'src1', {}), ('s32', 'src2', {})],
                        mods={'saturate': ('saturate', 'sat')}),
    'IDPADD.v4u8': dict(arm=('IDPADD', 'v4u8'), ops=[('d32',), ('s32', 'src0', {}), ('s32', 'src1', {}), ('s32', 'src2', {})],
                        mods={'saturate': ('saturate', 'sat')}),
    # .h0/.h1 on a source: that fp16 half, widened to f32 (exact)
    'FMA.f32': dict(arm=('FMA', 'f32'), ops=[('d32',)] + [('s32', f'src{i}', {'neg': f'neg{i}', 'abs': f'abs{i}', 'widenf': f'widen{i}'})
                                                          for i in range(3)],
                    mods={**_round_mods(), **{k: ('clamp', v) for k, v in CLAMP.items()}}),
    # two fp16 results; .h00/.h11 on a source: that half for both of them, .h10: its halves swapped
    'FMA.v2f16': dict(arm=('FMA', 'v2f16'), ops=[('d32',)] + [('s32', f'src{i}', {'neg': f'neg{i}', 'abs': f'abs{i}', 'swz16': f'swz{i}'})
                                                              for i in range(3)],
                      mods={**_round_mods(), **{k: ('clamp', v) for k, v in CLAMP.items()}}),
    # no rounding modifiers on FADD: Mesa's syntax lists round_mode twice there, so they could not be cross-checked
    'FADD.f32': dict(arm=('FADD', 'f32'), ops=[('d32',)] + [('s32', f'src{i}', {'neg': f'neg{i}', 'abs': f'abs{i}', 'widenf': f'widen{i}'})
                                                            for i in range(2)],
                     mods={k: ('clamp', v) for k, v in CLAMP.items()}),
    # Arm's description fixes the widening of S32/U32_TO_F32 at none: a byte goes through U8_TO_F32
    'S32_TO_F32': dict(arm=('S32_TO_F32', ''), ops=[('d32',), ('s32', 'src0', {})], mods=_round_mods()),
    'U32_TO_F32': dict(arm=('U32_TO_F32', ''), ops=[('d32',), ('s32', 'src0', {})], mods=_round_mods()),
    'U8_TO_F32': dict(arm=('U8_TO_F32', ''), ops=[('d32',), ('s32', 'src0', {'lane8': 'lane0'})], mods={}),
    'F32_TO_S32': dict(arm=('F32_TO_S32', ''), ops=[('d32',), ('s32', 'src0', {'neg': 'neg0', 'abs': 'abs0'})], mods=_round_mods()),
    'F32_TO_U32': dict(arm=('F32_TO_U32', ''), ops=[('d32',), ('s32', 'src0', {'neg': 'neg0', 'abs': 'abs0'})], mods=_round_mods()),
    'V2F32_TO_V2F16': dict(arm=('V2F32_TO_V2F16', ''), ops=[('d32',), ('s32', 'src0', {'neg': 'neg0', 'abs': 'abs0'}),
                                                           ('s32', 'src1', {'neg': 'neg1', 'abs': 'abs1'})],
                           mods={**_round_mods(), **{k: ('clamp', v) for k, v in CLAMP.items()}}),
    'CSEL.u32': dict(arm=('CSEL', 'u32'), ops=[('d32',)] + [('s32', f'src{i}', {}) for i in range(4)],
                     mods={k: ('cmpf', v) for k, v in COND.items()}),
    'CSEL.s32': dict(arm=('CSEL', 's32'), ops=[('d32',)] + [('s32', f'src{i}', {}) for i in range(4)],
                     mods={k: ('cmpf', v) for k, v in COND.items()}),
    'ICMP_OR.u32': dict(arm=('ICMP_OR', 'u32'), ops=[('d32',), ('s32', 'src0', {'widen': 'widen0'}),
                                                     ('s32', 'src1', {'widen': 'widen1'}), ('s32', 'src2', {})],
                        mods={**{k: ('cmpf', v) for k, v in COND.items()},
                              **{k: ('result_type', k) for k in ('i1', 'f1', 'm1')}}),
    'ICMP_OR.s32': dict(arm=('ICMP_OR', 's32'), ops=[('d32',), ('s32', 'src0', {'widen': 'widen0'}),
                                                     ('s32', 'src1', {'widen': 'widen1'}), ('s32', 'src2', {})],
                        mods={**{k: ('cmpf', v) for k, v in COND.items()},
                              **{k: ('result_type', k) for k in ('i1', 'f1', 'm1')}}),
    'SHADDX.u64': dict(arm=('SHADD', 'u64'), ops=[('d64',), ('s64', 'src0', {}), ('s64', 'src1', {'widen64': 'widen1'}),
                                                  ('imm', 'shift', 'shift')], mods={}),
    'CLPER.i32': dict(arm=('CLPER', ''), ops=[('d32',), ('s32', 'src0', {}), ('s32', 'src1', {'lanes': 'lanes1'})],
                      mods={**{f'subgroup{n}': ('subgroup', f'subgroup{n}') for n in (2, 4, 8, 16)},
                            **{k: ('lane_op', k) for k in ('none', 'xor', 'accumulate', 'shift', 'rotate')},
                            **{k: ('inactive_result', k) for k in ISA.ENUMS['clper_inactive_result_m']}},
                      defaults={'subgroup': 'subgroup16', 'lane_op': 'none'}),
    'BRANCHZ': dict(arm=('BRANCH', ''), ops=[('s32', 'src0', {'combine': 'combine'}), ('imm', 'offset', 'branch')],
                    mods={'eq': ('not', 'not'), 'conservative': ('conservative', 'conservative')}),
    'BARRIER': dict(arm=('BARRIER', ''), ops=[], mods={}),
    'LD_GCLK_U64': dict(arm=('LD_GCLK', ''), ops=[('sw', (2,))],
                        mods={'cycle_counter': ('source', 'cycle_counter'), 'system_timestamp': ('source', 'system_timestamp')},
                        required=['source']),
}
for _w, _n in (('i32', 1), ('i64', 2), ('i96', 3), ('i128', 4)):
    _lm = {'unsigned': ('encoded_extend', 'zext_or_none'), 'signed': ('encoded_extend', 'sext')} if _w == 'i32' else \
          {'unsigned': ('extend', 'zext_or_none')}
    FORMS['LOAD.' + _w] = dict(arm=('LOAD', _w), ops=[('sw', (_n,)), ('s64', 'src0', {}), ('imm', 'offset', 'off16')],
                               mods={**_lm, **{k: ('access', k) for k in ('istream', 'estream', 'force')}},
                               defaults={'encoded_extend': 'zext_or_none'} if _w == 'i32' else {})
    FORMS['STORE.' + _w] = dict(arm=('STORE', _w), ops=[('sr', (_n,)), ('s64', 'src0', {}), ('imm', 'offset', 'off16')],
                                mods={k: ('access', k) for k in ('istream', 'estream', 'force')})

MNEMONICS = sorted(FORMS, key=len, reverse=True)
MESSAGE = {k for k, f in FORMS.items() if TABLES[f['arm']].unit == 'msg'}

# ---------------------------------------------------------------------------
# Expressions (safe subset of Python syntax)

_BINOPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
           ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b, ast.LShift: lambda a, b: a << b,
           ast.RShift: lambda a, b: a >> b, ast.BitAnd: lambda a, b: a & b, ast.BitOr: lambda a, b: a | b,
           ast.BitXor: lambda a, b: a ^ b, ast.Pow: lambda a, b: a ** b}
_CMP = {ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b, ast.Lt: lambda a, b: a < b,
        ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b,
        ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}


def evaluate(text, symbols):
    try:
        tree = ast.parse(text.strip(), mode='eval')
    except SyntaxError:
        raise AsmError(f'bad expression {text!r}')

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, str)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in symbols:
                raise AsmError(f'undefined symbol {n.id!r}')
            return symbols[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _BINOPS:
            return _BINOPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            if isinstance(n.op, ast.USub):
                return -v
            if isinstance(n.op, ast.UAdd):
                return v
            if isinstance(n.op, ast.Invert):
                return ~v
            if isinstance(n.op, ast.Not):
                return int(not v)
        if isinstance(n, ast.BoolOp):
            vals = [ev(v) for v in n.values]
            return int(all(vals)) if isinstance(n.op, ast.And) else int(any(vals))
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _CMP:
            return int(_CMP[type(n.ops[0])](ev(n.left), ev(n.comparators[0])))
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        if isinstance(n, ast.Tuple):
            return tuple(ev(e) for e in n.elts)
        raise AsmError(f'unsupported expression {text!r}')

    return ev(tree)


def evaluate_int(text, symbols):
    v = evaluate(text, symbols)
    if not isinstance(v, int):
        raise AsmError(f'{text!r} is not an integer')
    return v


# ---------------------------------------------------------------------------
# Preprocessor: include, macros, repetition, conditionals, {expr}

class Line:
    __slots__ = ('text', 'where')

    def __init__(self, text, where):
        self.text, self.where = text, where


def strip_comment(s):
    s = s.split(';', 1)[0].split('//', 1)[0]
    if s.lstrip().startswith('#'):
        return ''
    return s.rstrip()


def _block(lines, i, openers, closer):
    """Index of the line that closes the block opened at lines[i] (nesting aware)."""
    depth = 0
    for j in range(i, len(lines)):
        w = lines[j].text.split()
        if not w:
            continue
        if w[0] in openers:
            depth += 1
        elif w[0] == closer:
            depth -= 1
            if depth == 0:
                return j
    raise AsmError(f'no {closer} for this block', lines[i].where)


def read_source(path, seen=()):
    if path in seen:
        raise AsmError(f'recursive include of {path}')
    with open(path) as f:
        raw = f.read().split('\n')
    out = []
    base = os.path.basename(path)
    for n, s in enumerate(raw, 1):
        s = strip_comment(s)
        w = s.split(None, 1)
        if w and w[0] == '.include':
            inc = w[1].strip().strip('"')
            out.extend(read_source(os.path.join(os.path.dirname(path), inc), seen + (path,)))
        elif s.strip():
            out.append(Line(s.strip(), f'{base}:{n}'))
    return out


BRACE = re.compile(r'\{([^{}]*)\}')
IF_OPENERS = ('.if', '.ifdef', '.ifndef')


def substitute(text, args, symbols, where):
    for k in sorted(args, key=len, reverse=True):
        text = text.replace('\\' + k, str(args[k]))
    if '\\' in text:
        raise AsmError(f'unknown macro argument in {text!r}', where)
    try:
        return BRACE.sub(lambda m: str(evaluate(m.group(1), symbols)), text)
    except AsmError as e:
        raise AsmError(e.msg, where)


def expand(lines, symbols, macros, args=None, depth=0):
    """Expanded instruction/directive lines; .set/.macro/.rept/.irp/.if handled here."""
    if depth > 32:
        raise AsmError('macro nesting too deep')
    args = args or {}
    out = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        w = ln.text.split(None, 1)
        head = w[0]
        rest = w[1] if len(w) > 1 else ''
        if head == '.macro':
            j = _block(lines, i, ('.macro',), '.endm')
            parts = [p for p in re.split(r'[\s,]+', rest.strip()) if p]
            macros[parts[0]] = (parts[1:], lines[i + 1:j])
            i = j + 1
            continue
        if head in ('.rept', '.irp'):
            j = _block(lines, i, ('.rept', '.irp'), '.endr')
            body = lines[i + 1:j]
            if head == '.rept':
                n = evaluate_int(substitute(rest, args, symbols, ln.where), symbols)
                for _ in range(n):
                    out.extend(expand(body, symbols, macros, args, depth + 1))
            else:
                var, _, vals = substitute(rest, args, symbols, ln.where).partition(',')
                for v in [x.strip() for x in vals.split(',') if x.strip()]:
                    out.extend(expand(body, symbols, macros, {**args, var.strip(): v}, depth + 1))
            i = j + 1
            continue
        if head in IF_OPENERS:
            j = _block(lines, i, IF_OPENERS, '.endif')
            depth_, k_else = 0, None
            for k in range(i + 1, j):
                hk = lines[k].text.split()[0]
                if hk in IF_OPENERS:
                    depth_ += 1
                elif hk == '.endif':
                    depth_ -= 1
                elif hk == '.else' and depth_ == 0:
                    k_else = k
            if head == '.if':
                cond = evaluate(substitute(rest, args, symbols, ln.where), symbols)
            else:
                cond = (rest.strip() in symbols) == (head == '.ifdef')
            body = lines[i + 1:(k_else if k_else is not None else j)] if cond else \
                (lines[k_else + 1:j] if k_else is not None else [])
            out.extend(expand(body, symbols, macros, args, depth + 1))
            i = j + 1
            continue
        if head in ('.endm', '.endr', '.endif', '.else'):
            raise AsmError(f'unmatched {head}', ln.where)
        text = substitute(ln.text, args, symbols, ln.where)
        w = text.split(None, 1)
        if w[0] in ('.set', '.equ'):
            name, _, expr = w[1].partition(' ') if ',' not in w[1] else w[1].partition(',')
            try:
                symbols[name.strip()] = evaluate(expr, symbols)
            except AsmError as e:
                raise AsmError(e.msg, ln.where)
        elif w[0] in macros:
            params, body = macros[w[0]]
            vals = [v.strip() for v in (w[1] if len(w) > 1 else '').split(',')] if len(w) > 1 else []
            if len(vals) != len(params):
                raise AsmError(f'macro {w[0]} takes {len(params)} arguments', ln.where)
            out.extend(expand(body, symbols, macros, dict(zip(params, vals)), depth + 1))
        else:
            out.append(Line(text, ln.where))
        i += 1
    return out


# ---------------------------------------------------------------------------
# Operands

class Src:
    """A parsed source operand."""
    __slots__ = ('kind', 'reg', 'slot', 'word', 'lut', 'page', 'index', 'name', 'mods', 'value')

    def __init__(self, kind, **kw):
        self.kind = kind               # reg, pair, uniform, lut, special
        self.reg = self.slot = self.word = self.lut = self.page = self.index = self.name = self.value = None
        self.mods = []
        for k, v in kw.items():
            setattr(self, k, v)


REG = re.compile(r'^r(\d+)$')
PAIR = re.compile(r'^\[r(\d+):r(\d+)\]$')
UNI = re.compile(r'^u(\d+)$')


def parse_src(text, ctx):
    t = text.strip()
    base, mods = (t, [])
    if t.startswith('['):
        end = t.index(']') + 1
        base, mods = t[:end], [m for m in t[end:].split('.') if m]
    else:
        parts = t.split('.')
        base, mods = parts[0], parts[1:]
    if base.endswith('^'):
        raise AsmError(f'{text}: the last-use marker ^ is not supported (hint only, unsafe by hand)')
    if base in ctx.req:
        base = ctx.req[base]
    if base in ctx.fau_names:
        base = f'u{ctx.fau_names[base]}'
    m = REG.match(base)
    if m:
        return Src('reg', reg=int(m.group(1)), mods=mods)
    m = PAIR.match(base)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if b != a + 1:
            raise AsmError(f'{text}: a pair must be [rN:rN+1]')
        return Src('pair', reg=a, mods=mods)
    m = UNI.match(base)
    if m:
        return Src('uniform', slot=int(m.group(1)), mods=mods)
    if base in SPECIAL:
        page, idx = SPECIAL[base]
        if base not in SPECIAL_COMPUTE:
            raise AsmError(f'{base} is not available in compute shaders')
        return Src('special', page=page, index=idx, name=base, mods=mods)
    try:
        v = evaluate_int(base, ctx.symbols)
    except AsmError:
        raise AsmError(f'bad source operand {text!r}')
    v &= 0xFFFFFFFF
    if v not in ISA.SMALL_CONSTANTS:
        raise AsmError(f'{text}: 0x{v:08X} is not a hardware immediate (put it in FAU or IADD_IMM it into a register)')
    return Src('lut', lut=ISA.SMALL_CONSTANTS.index(v), value=v, mods=mods)


class Ctx:
    def __init__(self, symbols):
        self.symbols = symbols
        self.req = {}
        self.fau_names = {}


# ---------------------------------------------------------------------------
# One instruction

class Instr:
    def __init__(self, line, pc):
        self.line, self.pc = line, pc
        self.mnemonic = None
        self.form = None
        self.values = {}        # Arm field values
        self.flow = 'none'
        self.slot = None
        self.reads, self.writes = [], []    # register numbers
        self.staging_reads, self.staging_writes = [], []
        self.srcs = []          # (Src, size, field)
        self.branch_target = None           # label or None
        self.branch_offset = None
        self.word = None
        self.text = None        # canonical Mesa syntax
        self.extra = []         # our extensions (not expressible in Mesa syntax)
        self.mem = None         # 'load' / 'store' / None
        self.cond_const = None  # BRANCHZ on a constant: True (always), False (never)

    @property
    def table(self):
        return TABLES[self.form['arm']]

    @property
    def unit(self):
        return self.table.unit


def split_operands(s):
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch == '[':
            depth += 1
        elif ch == ']':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur.strip())
            cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def parse_staging(text, counts, where):
    t = text.strip()
    if not t.startswith('@'):
        raise AsmError(f'expected staging registers @rN[:rN+1...], got {text!r}', where)
    if '^' in t:
        raise AsmError(f'{text}: the last-use marker ^ is not supported (hint only, unsafe by hand)', where)
    regs = []
    for p in t[1:].split(':'):
        m = REG.match(p.strip())
        if not m:
            raise AsmError(f'bad staging register {p!r}', where)
        regs.append(int(m.group(1)))
    if any(r != regs[0] + i for i, r in enumerate(regs)):
        raise AsmError(f'staging registers must be consecutive: {text}', where)
    if len(regs) not in counts:
        raise AsmError(f'{len(regs)} staging registers, expected {" or ".join(map(str, counts))}', where)
    if len(regs) > 1 and regs[0] % 2:
        raise AsmError(f'staging group {text} must start at an even register', where)
    return regs


def encode_src(ins, src, size, field, smods, where):
    """Fill the Arm source field and its modifier fields; return the source byte."""
    v = ins.values
    if size == 64:
        if src.kind == 'pair':
            if src.reg % 2:
                raise AsmError(f'64-bit register pair must start at an even register (r{src.reg})', where)
            byte = src.reg
        elif src.kind == 'uniform':
            byte = 0x80 | ((src.slot & 31) << 1)
        elif src.kind == 'special':
            if src.name not in SPECIAL_64:
                raise AsmError(f'{src.name} is not a 64-bit value', where)
            byte = 0xE0 | (src.index << 1)
        elif src.kind == 'lut' and src.value == 0:
            byte = 0xC0
        else:
            raise AsmError('a 64-bit source must be [rN:rN+1], uN, a 64-bit special value or 0x0', where)
    else:
        if src.kind == 'reg':
            byte = src.reg
        elif src.kind == 'pair':
            raise AsmError('a 32-bit source cannot be a register pair', where)
        elif src.kind == 'uniform':
            byte = 0x80 | ((src.slot & 31) << 1)
        elif src.kind == 'special':
            byte = 0xE0 | (src.index << 1)
        else:
            byte = 0xC0 | src.lut
    word_sel = None
    for m in src.mods:
        if m in ('w0', 'w1') and size == 32:
            if src.kind not in ('uniform', 'special'):
                raise AsmError(f'.{m} word select needs a FAU operand', where)
            word_sel = int(m[1])
        elif m in ('neg', 'abs', 'not') and m in smods:
            v[smods[m]] = m
        elif 'lane16' in smods and m in ('h0', 'h1'):
            v[smods['lane16']] = m
        elif 'lane8' in smods and m in ('b0', 'b1', 'b2', 'b3'):
            v[smods['lane8']] = m
        elif 'widenf' in smods and m in ('h0', 'h1'):
            v[smods['widenf']] = m
        elif 'swz16' in smods and m in ('h00', 'h10', 'h01', 'h11'):
            v[smods['swz16']] = m
        elif 'widen' in smods and m in WIDEN_INT:
            v[smods['widen']] = m
        elif 'widen64' in smods and m in WIDEN_INT + ('w0', 'w1'):
            if m == 'w1' and src.kind in ('uniform', 'special'):    # Mesa reads that word as reserved
                raise AsmError('.w1 of a FAU slot as a 64-bit source: give the value a slot of its own', where)
            v[smods['widen64']] = m
        elif 'lanes' in smods and m in LANE_BYTE:
            f = ins.table.byname[smods['lanes']]
            v[smods['lanes']] = LANE_BYTE[m] if f.type == 'shift_bitwise_i32_lanes_m' else \
                {'b00': 'b0000', 'b11': 'b1111', 'b22': 'b2222', 'b33': 'b3333'}[m]
        elif 'lanes' in smods and m in SWZ8 and ins.table.byname[smods['lanes']].type == 'lanes_int_m':
            v[smods['lanes']] = m
        elif 'lanes0' in smods and m in SWZ8:
            v[smods['lanes0']] = m
        elif 'combine' in smods and m in ('h0', 'h1', 'and', 'lowbits'):
            v[smods['combine']] = m
        else:
            raise AsmError(f'source modifier .{m} not allowed here', where)
    if src.kind in ('uniform', 'special') and size == 32:
        if word_sel is None:
            raise AsmError('32-bit FAU source needs .w0 or .w1', where)
        byte |= word_sel
    v[field] = byte
    return byte


def assemble_instr(line, pc, ctx):
    """Parse and encode one instruction line (labels in branches resolved later)."""
    text, where = line.text, line.where
    head, _, rest = text.partition(' ')
    mn = next((m for m in MNEMONICS if head == m or head.startswith(m + '.')), None)
    if mn is None:
        raise AsmError(f'unknown instruction {head!r}', where)
    ins = Instr(line, pc)
    ins.mnemonic, ins.form = mn, FORMS[mn]
    form = ins.form
    v = ins.values
    mods = [m for m in head[len(mn):].split('.') if m]
    for m in mods:
        if m in FLOW_WAIT_SLOTS:
            if ins.flow != 'none':
                raise AsmError('two flow modifiers', where)
            ins.flow = m
        elif m in ('discard', 'wait_resource'):
            raise AsmError(f'.{m} is not used in compute shaders', where)
        elif re.fullmatch(r'slot[0127]', m):
            if mn not in MESSAGE:
                raise AsmError(f'.{m} on a non-message instruction', where)
            ins.slot = int(m[4])
        elif m in form['mods']:
            fld, val = form['mods'][m]
            if fld in v:
                raise AsmError(f'modifier for {fld} given twice', where)
            v[fld] = val
        else:
            raise AsmError(f'modifier .{m} not allowed on {mn}', where)
    for fld, val in form.get('defaults', {}).items():
        v.setdefault(fld, val)
    for fld in form.get('required', []):
        if fld not in v:
            raise AsmError(f'{mn} needs a {fld} modifier ({", ".join(k for k, f in form["mods"].items() if f[0] == fld)})', where)
    v['flow'] = ins.flow
    if mn in MESSAGE:
        if mn == 'BARRIER':
            if ins.slot != 7:
                raise AsmError('BARRIER must use .slot7', where)
        elif ins.slot not in (0, 1, 2):
            raise AsmError(f'{mn} needs .slot0, .slot1 or .slot2', where)
        if mn != 'BARRIER':
            v['message_slot_index'] = ins.slot
    if mn.startswith('LOAD') or mn.startswith('STORE'):
        ins.mem = 'load' if mn.startswith('LOAD') else 'store'

    ops = split_operands(rest)
    if len(ops) != len(form['ops']):
        raise AsmError(f'{mn} takes {len(form["ops"])} operands, got {len(ops)}', where)
    fau_page = None
    for op, spec in zip(ops, form['ops']):
        kind = spec[0]
        if kind in ('sw', 'sr'):
            regs = parse_staging(op, spec[1], where)
            v['staging_register_index'] = regs[0]
            f = ins.table.byname.get('sr_count')
            if f is not None and f.exact is None:
                v['sr_count'] = f'count{len(regs)}'
            (ins.staging_writes if kind == 'sw' else ins.staging_reads).extend(regs)
        elif kind in ('d32', 'd64'):
            s = parse_src(op, ctx)
            if kind == 'd32':
                if s.kind != 'reg' or s.mods:
                    raise AsmError(f'destination must be a register, got {op!r}', where)
                ins.writes.append(s.reg)
            else:
                if s.kind != 'pair' or s.mods or s.reg % 2:
                    raise AsmError(f'destination must be an even pair [rN:rN+1], got {op!r}', where)
                ins.writes.extend((s.reg, s.reg + 1))
            v['dest_register_index'] = s.reg
            if 'dest_width' in ins.table.byname and ins.table.byname['dest_width'].exact is None:
                v['dest_width'] = 'none'
            if 'dest_width_narrow' in ins.table.byname:
                v['dest_width_narrow'] = 'none'
        elif kind in ('s32', 's64'):
            size = 32 if kind == 's32' else 64
            s = parse_src(op, ctx)
            encode_src(ins, s, size, spec[1], spec[2], where)
            ins.srcs.append((s, size, spec[1]))
            if s.kind == 'reg':
                ins.reads.append(s.reg)
            elif s.kind == 'pair':
                w = v.get(spec[2].get('widen64', '-'), 'none')
                if w in ('none',):
                    ins.reads.extend((s.reg, s.reg + 1))
                else:
                    ins.reads.append(s.reg + 1 if w == 'w1' else s.reg)
            if s.kind in ('uniform', 'special'):
                page = s.slot >> 5 if s.kind == 'uniform' else s.page
                if fau_page is not None and page != fau_page:
                    raise AsmError('all FAU operands of an instruction must be on one page', where)
                fau_page = page
        elif kind == 'imm':
            name, _, val = op.partition(':')
            if spec[2] == 'const32':
                if not op.startswith('#'):
                    raise AsmError(f'expected #value, got {op!r}', where)
                v[spec[1]] = evaluate_int(op[1:], ctx.symbols) & 0xFFFFFFFF
            elif spec[2] == 'branch':
                if name.strip() != 'offset':
                    raise AsmError(f'expected offset:LABEL or offset:N, got {op!r}', where)
                val = val.strip()
                if re.fullmatch(r'[A-Za-z_.$][\w.$]*', val) and val not in ctx.symbols:
                    ins.branch_target = val
                else:
                    ins.branch_offset = evaluate_int(val, ctx.symbols)
            else:
                want = 'offset' if spec[2] == 'off16' else 'shift'
                if name.strip() != want:
                    raise AsmError(f'expected {want}:N, got {op!r}', where)
                n = evaluate_int(val, ctx.symbols)
                if spec[2] == 'off16':
                    if not -32768 <= n <= 32767:
                        raise AsmError(f'offset {n} out of the signed 16-bit range', where)
                    v[spec[1]] = n & 0xFFFF
                else:
                    if not 0 <= n <= 7:
                        raise AsmError(f'shift {n} out of range 0..7', where)
                    v[spec[1]] = n
    if fau_page is not None:
        v['fau_page_index'] = fau_page
    check_fau(ins, where)
    if mn == 'BRANCHZ':
        s = ins.srcs[0][0]
        if s.kind == 'lut':
            taken = (s.value != 0) != (v.get('not') == 'not')
            ins.cond_const = taken
    return ins


def check_fau(ins, where):
    """FAU limits of one instruction (as validated by Mesa's va_validate.c)."""
    message = ins.mnemonic in MESSAGE
    words, slots, specials = set(), set(), set()
    has_uniform = has_special = False
    for s, size, _ in ins.srcs:
        if s.kind == 'lut':
            if not message:
                words.add(('lut', s.lut))
        elif s.kind == 'uniform':
            has_uniform = True
            slots.add(s.slot)
            if size == 64:
                words.update({('u', s.slot, 0), ('u', s.slot, 1)})
            else:
                words.add(('u', s.slot, int('w1' in s.mods)))
        elif s.kind == 'special':
            has_special = True
            specials.add(s.name)
            if message and (s.page == 3 or s.name == 'warp_id'):
                raise AsmError(f'{s.name} cannot be used by a message instruction', where)
            if size == 64:
                words.update({('s', s.name, 0), ('s', s.name, 1)})
            else:
                words.add(('s', s.name, int('w1' in s.mods)))
    if len(slots) > 1:
        raise AsmError(f'only one 64-bit uniform slot per instruction, got u{sorted(slots)}', where)
    if len(specials) > 1:
        raise AsmError('only one special FAU value per instruction', where)
    if has_uniform and has_special and not message:
        raise AsmError('a uniform and a special FAU value cannot be mixed in an ALU instruction', where)
    if len(words) > 2:
        raise AsmError('more than 64 bits of uniforms and hardware immediates in one instruction', where)


# ---------------------------------------------------------------------------
# Canonical text (Mesa syntax)

def src_text(ins, s, size, field):
    v = ins.values
    spec = next(sp for sp in ins.form['ops'] if len(sp) > 1 and sp[1] == field)
    smods = spec[2]
    if s.kind == 'reg':
        t = f'r{s.reg}'
    elif s.kind == 'pair':
        t = f'[r{s.reg}:r{s.reg + 1}]'
    elif s.kind == 'uniform':
        t = f'u{s.slot}' + ('' if size == 64 else ('.w1' if 'w1' in s.mods else '.w0'))
    elif s.kind == 'special':
        t = s.name + ('' if size == 64 else ('.w1' if 'w1' in s.mods else '.w0'))
    else:
        t = f'0x{s.value:X}' if s.value else '0x0'
    for cls, fld in smods.items():
        f = ins.table.byname[fld]
        val = v.get(fld, f.default)
        if cls in ('neg', 'abs', 'not'):
            if val == cls:
                t += '.' + cls
        elif cls in ('lane8', 'lane16'):        # Mesa prints these lanes always (implied enums)
            t += '.' + (val or f.default)
        elif cls in ('widen', 'widen64', 'widenf', 'swz16', 'lanes0', 'combine'):
            if val not in (None, 'none', 'b0123', 'h01'):
                t += '.' + val
        elif cls == 'lanes':
            if f.type == 'shift_bitwise_i32_lanes_m':
                t += '.' + {'b0': 'b00', 'b1': 'b11', 'b2': 'b22', 'b3': 'b33'}[val or f.default]
            elif val not in (None, 'b0123'):
                t += '.' + {'b0000': 'b00', 'b1111': 'b11', 'b2222': 'b22', 'b3333': 'b33'}.get(val, val)
    return t


def canonical(ins, mesa=False):
    """Our text of the instruction; mesa=True drops what Mesa's syntax cannot express."""
    mn, v = ins.mnemonic, ins.values
    mods = []
    for m, (fld, val) in ins.form['mods'].items():
        if v.get(fld) != val or m in mods:
            continue
        f = ins.table.byname[fld]
        if fld == 'source' and mesa:
            continue                # not expressible in Mesa's syntax (bits 0-2 of LD_GCLK)
        if fld in ('encoded_extend', 'extend'):
            if val == 'zext_or_none':
                mods.append('unsigned')
        elif fld in ('cmpf', 'result_type', 'muxf') or val != (f.default or 'none'):
            mods.append(m)
    if mn == 'CLPER.i32':
        # rotate (lane_op 4, Arm's v9-v13 enum) is not in Mesa's ISA.xml
        mods = [m for m in mods if m not in ('subgroup16', 'none') and not (mesa and m == 'rotate')]
    if ins.slot is not None:
        mods.append(f'slot{ins.slot}')
    if ins.flow != 'none':
        mods.append(ins.flow)
    out = [mn + ''.join('.' + m for m in mods)]
    ops = []
    si = iter(ins.srcs)
    for spec in ins.form['ops']:
        k = spec[0]
        if k in ('sw', 'sr'):
            regs = ins.staging_writes if k == 'sw' else ins.staging_reads
            ops.append('@' + ':'.join(f'r{r}' for r in regs))
        elif k == 'd32':
            ops.append(f'r{v["dest_register_index"]}')
        elif k == 'd64':
            r = v['dest_register_index']
            ops.append(f'[r{r}:r{r + 1}]')
        elif k in ('s32', 's64'):
            s, size, field = next(si)
            ops.append(src_text(ins, s, size, field))
        elif k == 'imm':
            if spec[2] == 'const32':
                ops.append(f'#0x{v[spec[1]]:X}')
            elif spec[2] == 'branch':
                ops.append(f'offset:{ins.branch_offset}')
            elif spec[2] == 'off16':
                n = v[spec[1]]
                ops.append(f'offset:{n - 0x10000 if n & 0x8000 else n}')
            else:
                ops.append(f'shift:0x{v[spec[1]]:X}')
    return out[0] + (' ' + ', '.join(ops) if ops else '')


# ---------------------------------------------------------------------------
# Program

class Program:
    def __init__(self, name):
        self.name = name
        self.instrs = []
        self.labels = {}
        self.regs = 'auto'
        self.preload = []
        self.wg_size = (1, 1, 1)
        self.wg_given = False
        self.fau = {}           # slot -> (name, text)
        self.meta = []
        self.memorder = 'strict'
        self.errors = []
        self.warnings = []
        self.words = []
        self.reg_mode = None

    # -- encoding -------------------------------------------------------
    def code(self):
        blob = b''.join(struct.pack('<Q', w) for w in self.words)
        if not blob:
            return blob
        padded = (len(blob) + 16 + 127) // 128 * 128
        return blob + b'\0' * (padded - len(blob))

    def used_registers(self):
        regs = set(self.preload)
        for i in self.instrs:
            regs.update(i.reads, i.writes, i.staging_reads, i.staging_writes)
        return regs

    def preload_mask(self):
        m = 0
        for r in self.preload:
            m |= 1 << (r - 48)
        return m

    def spd_word0(self):
        return 8 | (1 << 4) | ((2 if self.reg_mode == 32 else 0) << 30)


def parse_program(path, defines=None, name=None):
    symbols = dict(defines or {})
    lines = expand(read_source(path), symbols, {})
    prog = Program(name or os.path.splitext(os.path.basename(path))[0])
    ctx = Ctx(symbols)
    pending = []            # (Line) of instructions to assemble after labels are known
    for ln in lines:
        text = ln.text
        m = re.match(r'^([A-Za-z_.$][\w.$]*):\s*(.*)$', text)
        if m and not m.group(1).startswith('.'):
            label = m.group(1)
            if label in prog.labels:
                prog.errors.append(AsmError(f'label {label} defined twice', ln.where))
            prog.labels[label] = len(pending)
            text = m.group(2).strip()
            if not text:
                continue
            ln = Line(text, ln.where)
        w = text.split(None, 1)
        if w[0].startswith('.'):
            try:
                directive(prog, ctx, w[0], w[1] if len(w) > 1 else '', ln.where)
            except AsmError as e:
                prog.errors.append(e if e.where else AsmError(e.msg, ln.where))
            continue
        pending.append(ln)
    for pc, ln in enumerate(pending):
        try:
            prog.instrs.append(assemble_instr(ln, pc, ctx))
        except AsmError as e:
            prog.errors.append(e if e.where else AsmError(e.msg, ln.where))
    return prog, ctx


def directive(prog, ctx, d, arg, where):
    a = arg.split()
    if d == '.regs':
        if arg.strip() not in ('32', '64', 'auto'):
            raise AsmError('.regs takes 32, 64 or auto')
        prog.regs = arg.strip()
    elif d == '.preload':
        for r in a:
            m = REG.match(r)
            if not m or not 48 <= int(m.group(1)) <= 63:
                raise AsmError(f'.preload: {r} is not one of r48..r63')
            prog.preload.append(int(m.group(1)))
    elif d == '.wg_size':
        vals = [evaluate_int(x, ctx.symbols) for x in a] + [1, 1]
        prog.wg_size = tuple(vals[:3])
        prog.wg_given = True
        if any(not 1 <= x <= 1024 for x in prog.wg_size):
            raise AsmError('.wg_size: each dimension must be 1..1024')
    elif d == '.fau':
        slot = evaluate_int(a[0], ctx.symbols)
        if not 0 <= slot < 64:
            raise AsmError('.fau slot must be 0..63')
        name = a[1] if len(a) > 1 else f'u{slot}'
        text = arg.split(None, 2)[2].strip().strip('"') if len(a) > 2 else ''
        prog.fau[slot] = (name, text)
        ctx.fau_names[name] = slot
    elif d == '.req':
        name, _, reg = arg.partition(' ') if ',' not in arg else arg.partition(',')
        if not REG.match(reg.strip()):
            raise AsmError('.req NAME rN')
        ctx.req[name.strip()] = reg.strip()
    elif d == '.memorder':
        if arg.strip() not in ('strict', 'relaxed'):
            raise AsmError('.memorder strict|relaxed')
        prog.memorder = arg.strip()
    elif d == '.meta':
        prog.meta.append(arg.strip())
    elif d == '.error':
        raise AsmError(arg.strip().strip('"') or '.error')
    else:
        raise AsmError(f'unknown directive {d}')


def link(prog):
    """Resolve branches, encode, produce canonical text; collect errors."""
    for ins in prog.instrs:
        if ins.mnemonic == 'BRANCHZ':
            if ins.branch_target is not None:
                if ins.branch_target not in prog.labels:
                    prog.errors.append(AsmError(f'undefined label {ins.branch_target}', ins.line.where))
                    continue
                ins.branch_offset = prog.labels[ins.branch_target] - (ins.pc + 1)
            if not -(1 << 26) <= ins.branch_offset < (1 << 26):
                prog.errors.append(AsmError('branch offset out of range', ins.line.where))
                continue
            ins.values['offset'] = ins.branch_offset & ((1 << 27) - 1)
        try:
            ins.word = ins.table.encode(ins.values)
            ins.text = canonical(ins)
        except AsmError as e:
            prog.errors.append(AsmError(e.msg, ins.line.where))
    prog.words = [i.word for i in prog.instrs if i.word is not None]


# ---------------------------------------------------------------------------
# Program checks (L0)

class Block:
    def __init__(self, start, end):
        self.start, self.end = start, end        # [start, end)
        self.succ, self.pred = [], []


def build_cfg(prog):
    n = len(prog.instrs)
    leaders = {0}
    for i, ins in enumerate(prog.instrs):
        if ins.mnemonic == 'BRANCHZ' and ins.branch_offset is not None:
            t = i + 1 + ins.branch_offset
            if not 0 <= t < n:
                prog.errors.append(AsmError(f'branch target {t} outside the program', ins.line.where))
                continue
            leaders.add(t)
            leaders.add(i + 1)
        if ins.flow == 'end':
            leaders.add(i + 1)
    starts = sorted(x for x in leaders if x < n)
    blocks = [Block(s, (starts + [n])[k + 1]) for k, s in enumerate(starts)]
    at = {b.start: b for b in blocks}
    for b in blocks:
        last = prog.instrs[b.end - 1]
        if last.flow == 'end':
            continue
        if last.mnemonic == 'BRANCHZ' and last.branch_offset is not None:
            t = b.end + last.branch_offset
            if t in at:
                if last.cond_const is not False:
                    b.succ.append(at[t])
            if last.cond_const is not True:
                if b.end < n:
                    if at[b.end] not in b.succ:
                        b.succ.append(at[b.end])
                else:
                    prog.errors.append(AsmError('execution falls off the end of the program (missing .end)', last.line.where))
        elif b.end < n:
            b.succ.append(at[b.end])
        else:
            prog.errors.append(AsmError('the last instruction must carry .end', last.line.where))
    for b in blocks:
        for s in b.succ:
            s.pred.append(b)
    return blocks


def check_program(prog):
    """All program-level checks; errors go to prog.errors."""
    if not prog.instrs:
        prog.errors.append(AsmError('empty program'))
        return
    used = prog.used_registers()
    split = set(range(16)) | set(range(48, 64))
    if prog.regs == 'auto':
        prog.reg_mode = 32 if used <= split else 64
    else:
        prog.reg_mode = int(prog.regs)
    for ins in prog.instrs:
        for r in set(ins.reads + ins.writes + ins.staging_reads + ins.staging_writes):
            if not 0 <= r <= 63:
                prog.errors.append(AsmError(f'r{r} does not exist', ins.line.where))
            elif prog.reg_mode == 32 and r not in split:
                prog.errors.append(AsmError(f'r{r} is not available with .regs 32 (only r0-r15, r48-r63)', ins.line.where))
        if ins.mnemonic == 'BARRIER' and ins.flow != 'wait':
            prog.errors.append(AsmError('BARRIER must carry .wait', ins.line.where))
    blocks = build_cfg(prog)
    if prog.errors:
        return
    # .reconverge at the end of blocks that branch or fall into a join point
    for b in blocks:
        last = prog.instrs[b.end - 1]
        need = len(b.succ) > 1 or (len(b.succ) == 1 and len(b.succ[0].pred) > 1)
        if last.mnemonic == 'BRANCHZ' and last.cond_const is None:
            need = True
        if need and last.flow != 'reconverge':
            prog.errors.append(AsmError(
                f'{last.mnemonic} ends a block that branches or falls into a join point: it needs .reconverge'
                + (' (move its wait to an earlier instruction or add a NOP)' if last.flow != 'none' else ''),
                last.line.where))
    check_defined(prog, blocks)
    check_scoreboard(prog, blocks)


def check_defined(prog, blocks):
    """Every register read must be written (or preloaded) on every path before."""
    allregs = frozenset(range(64))
    entry = frozenset(prog.preload)
    din = {id(b): allregs for b in blocks}
    din[id(blocks[0])] = entry
    changed = True
    while changed:
        changed = False
        for b in blocks:
            if b is not blocks[0]:
                new = allregs
                for p in b.pred:
                    new = new & dout(prog, p, din[id(p)])
                if not b.pred:
                    new = frozenset()
                if new != din[id(b)]:
                    din[id(b)], changed = new, True
    seen = set()
    for b in blocks:
        cur = set(din[id(b)])
        for ins in prog.instrs[b.start:b.end]:
            for r in ins.reads + ins.staging_reads:
                if r not in cur and (ins.pc, r) not in seen:
                    seen.add((ins.pc, r))
                    prog.errors.append(AsmError(f'r{r} is read before it is written on some path'
                                                + (' (preload it?)' if r >= 48 else ''), ins.line.where))
            cur.update(ins.writes + ins.staging_writes)


def dout(prog, b, din):
    cur = set(din)
    for ins in prog.instrs[b.start:b.end]:
        cur.update(ins.writes + ins.staging_writes)
    return frozenset(cur)


def check_scoreboard(prog, blocks):
    """Asynchronous results: read/written only after a wait on an earlier instruction."""
    empty = (frozenset(), frozenset(), frozenset(), frozenset())
    # state: (pending (slot, reg) pairs, slots with pending loads, with pending stores, slots in use)
    sin = {id(b): None for b in blocks}
    sin[id(blocks[0])] = empty
    reported = set()

    def err(ins, msg):
        if (ins.pc, msg) not in reported:
            reported.add((ins.pc, msg))
            prog.errors.append(AsmError(msg, ins.line.where))

    def run(b, state, report):
        regs, loads, stores, busy = (set(x) for x in state)
        for ins in prog.instrs[b.start:b.end]:
            if report:
                pend = {r: s for s, r in regs}
                for r in ins.reads + ins.staging_reads:
                    if r in pend:
                        err(ins, f'r{r} is read while a message on slot {pend[r]} still writes it: '
                                 f'put .wait{pend[r]} on an EARLIER instruction (a wait applies after its instruction)')
                for r in ins.writes + ins.staging_writes:
                    if r in pend:
                        err(ins, f'r{r} is overwritten while a message on slot {pend[r]} still writes it: '
                                 f'wait for slot {pend[r]} first')
                if prog.memorder == 'strict' and ins.mem == 'load' and stores:
                    err(ins, f'LOAD issued while stores on slot(s) {sorted(stores)} are pending '
                             '(wait first, or .memorder relaxed if they never alias)')
                if prog.memorder == 'strict' and ins.mem == 'store' and (loads or stores):
                    err(ins, f'STORE issued while loads/stores on slot(s) {sorted(loads | stores)} are pending '
                             '(wait first, or .memorder relaxed if they never alias)')
                if ins.mnemonic == 'BARRIER' and busy:
                    err(ins, f'BARRIER with messages pending on slot(s) {sorted(busy)}: wait for them on an earlier instruction')
            if ins.slot in (0, 1, 2):
                for r in ins.staging_writes:
                    regs.add((ins.slot, r))
                if ins.mem == 'load':
                    loads.add(ins.slot)
                if ins.mem == 'store':
                    stores.add(ins.slot)
                busy.add(ins.slot)
            for s in FLOW_WAIT_SLOTS.get(ins.flow, set()) & {0, 1, 2}:
                regs = {(x, r) for x, r in regs if x != s}
                loads.discard(s)
                stores.discard(s)
                busy.discard(s)
        return (frozenset(regs), frozenset(loads), frozenset(stores), frozenset(busy))

    changed = True
    while changed:
        changed = False
        for b in blocks:
            if sin[id(b)] is None:
                continue
            out = run(b, sin[id(b)], False)
            for s in b.succ:
                old = sin[id(s)]
                new = out if old is None else tuple(a | c for a, c in zip(old, out))
                if new != old:
                    sin[id(s)], changed = new, True
    for b in blocks:
        if sin[id(b)] is not None:
            run(b, sin[id(b)], True)


# ---------------------------------------------------------------------------
# Reports

UNIT_ORDER = ('fma', 'cvt', 'sfu', 'msg')


def cost(instrs):
    c = {u: 0 for u in UNIT_ORDER}
    for i in instrs:
        n = 2 if i.mnemonic in ('SHADDX.u64', 'IADD.u64') else 1
        c[i.unit] += n
    issue = sum(c.values())
    return c, issue, max(issue, 4 * c['sfu'])


def listing(prog, source):
    lines = [f'; {prog.name}: {len(prog.instrs)} instructions, {len(prog.code())} bytes, '
             f'.regs {prog.reg_mode}, preload {" ".join(f"r{r}" for r in sorted(prog.preload)) or "-"} '
             f'(mask 0x{prog.preload_mask():04x}), wg {"x".join(map(str, prog.wg_size))}, '
             f'FAU {max(prog.fau) + 1 if prog.fau else 0} x 64-bit',
             f'; source {source}', ';',
             '; addr  word              unit  instruction (Mesa syntax)']
    inv = {}
    for k, v in prog.labels.items():
        inv.setdefault(v, []).append(k)
    for ins in prog.instrs:
        for lab in inv.get(ins.pc, []):
            lines.append(f'{lab}:')
        extra = ''
        if ins.mnemonic == 'LD_GCLK_U64':
            extra = '  [source=' + ins.values['source'] + ']'
        lines.append(f'{ins.pc * 8:04x}  {ins.word:016x}  {ins.unit:4}  {ins.text:56}{extra} ; {ins.line.where}')
    blocks = build_cfg(prog)
    lines.append(';')
    lines.append('; static model (v10: one instruction per cycle per 16-lane fetch unit, SFU at 1/4 rate;')
    lines.append(';  message instructions counted as one issue slot, 64-bit adds as two):')
    for b in blocks:
        c, issue, bound = cost(prog.instrs[b.start:b.end])
        loop = any(s.start <= b.start for s in b.succ)
        lines.append(f';  block {b.start * 8:04x}-{b.end * 8 - 8:04x}{" (loop)" if loop else ""}: '
                     + ', '.join(f'{u} {c[u]}' for u in UNIT_ORDER)
                     + f' -> {bound} issue cycles per warp'
                     + (' (SFU-bound)' if bound > issue else ''))
    return '\n'.join(lines) + '\n'


def metadata(prog, source):
    fau_words = max(prog.fau) + 1 if prog.fau else 0
    uses = {m for i in prog.instrs for m in [i.mnemonic]}
    lines = ['# valhall shader metadata, format 1 (aarch64/shaders/README.md)',
             f'name {prog.name}',
             f'source {source}',
             'arch 10',
             f'code_bytes {len(prog.code())}',
             f'instructions {len(prog.instrs)}',
             f'regs {prog.reg_mode}',
             f'spd_word0 0x{prog.spd_word0():08x}',
             f'preload_mask 0x{prog.preload_mask():04x}',
             f'wg_size {prog.wg_size[0]} {prog.wg_size[1]} {prog.wg_size[2]}',
             f'fau_words {fau_words}']
    for slot in sorted(prog.fau):
        name, text = prog.fau[slot]
        lines.append(f'fau {slot} {name} {text}'.rstrip())
    lines += ['tls_bytes 0', 'wls_bytes 0', 'srt_entries 0',
              f'uses_barrier {int("BARRIER" in uses)}', f'uses_clper {int("CLPER.i32" in uses)}',
              f'uses_gclk {int("LD_GCLK_U64" in uses)}']
    lines += [f'meta {m}' for m in prog.meta]
    return '\n'.join(lines) + '\n'


def mesa_lines(prog):
    """Plain Mesa-syntax lines, one per instruction, in the format of Mesa's test vectors."""
    out = []
    for ins in prog.instrs:
        hexb = ' '.join(f'{b:02x}' for b in struct.pack('<Q', ins.word))
        out.append(f'{hexb}    {canonical(ins, mesa=True)}')
    return '\n'.join(out) + '\n'


def assemble_file(path, defines=None, name=None):
    """Assemble a source file; returns the Program (raises AsmError listing all errors)."""
    prog, _ = parse_program(path, defines, name)
    if not prog.errors:
        link(prog)
    if not prog.errors:
        check_program(prog)
    if prog.errors:
        raise AsmError('\n'.join(str(e) for e in prog.errors))
    if not prog.wg_given:
        prog.warnings.append('no .wg_size given, metadata says 1x1x1')
    return prog


def assemble_line(text, symbols=None):
    """One instruction (no program checks); returns (word, canonical text, Instr)."""
    ctx = Ctx(dict(symbols or {}))
    ins = assemble_instr(Line(text, '<line>'), 0, ctx)
    if ins.mnemonic == 'BRANCHZ':
        if ins.branch_target is not None:
            raise AsmError('labels need a program')
        ins.values['offset'] = ins.branch_offset & ((1 << 27) - 1)
    ins.word = ins.table.encode(ins.values)
    ins.text = canonical(ins)
    return ins.word, ins.text, ins


def parse_defines(items):
    out = {}
    for d in items or []:
        k, _, v = d.partition('=')
        v = v or '1'
        try:
            out[k] = int(v, 0)
        except ValueError:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source')
    ap.add_argument('-o', '--output', help='raw program (.bin)')
    ap.add_argument('--lst', help='listing')
    ap.add_argument('--meta', help='launch metadata')
    ap.add_argument('--mesa', help='Mesa-syntax lines with their encodings')
    ap.add_argument('--name', help='program name in the metadata (default: source file name)')
    ap.add_argument('-D', dest='defines', action='append', help='NAME=VALUE')
    ap.add_argument('-q', '--quiet', action='store_true')
    args = ap.parse_args()
    try:
        prog = assemble_file(args.source, parse_defines(args.defines), args.name)
    except AsmError as e:
        print(f'{args.source}: errors:\n{e}', file=sys.stderr)
        sys.exit(1)
    for w in prog.warnings:
        print(f'{args.source}: warning: {w}', file=sys.stderr)
    src = os.path.basename(args.source)
    if args.output:
        with open(args.output, 'wb') as f:
            f.write(prog.code())
    if args.lst:
        with open(args.lst, 'w') as f:
            f.write(listing(prog, src))
    if args.meta:
        with open(args.meta, 'w') as f:
            f.write(metadata(prog, src))
    if args.mesa:
        with open(args.mesa, 'w') as f:
            f.write(mesa_lines(prog))
    if not args.quiet:
        print(f'{prog.name}: {len(prog.instrs)} instructions, {len(prog.code())} bytes, regs {prog.reg_mode}')


if __name__ == '__main__':
    main()
