#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Generate scripts/valhall_isa_v10.py, the tables of the Valhall v10 (Mali-G610,
G710, G510, G310) instructions that scripts/valhall_asm.py assembles and
scripts/valhall_emu.py executes.

The bit fields, their allowed values and the execution unit of every
instruction come from Arm's machine-generated ISA description that ships with
Mesa (src/panfrost/compiler/kraid/isa-v9-v14.xml, Copyright (C) 2026 Arm Ltd.,
MIT). Only the variants valid on arch 10 (since <= 10 <= until) are kept. The
indices of the special FAU values (lane_id, core_id, ...) are not in that file;
they come from Mesa's src/panfrost/compiler/bifrost/valhall/ISA.xml
(Copyright (C) 2021 Collabora Ltd., (C) 2026 Arm Ltd., MIT).

The XML files are only read as data; no code from Mesa is run.

  python3 -I scripts/valhall_gen_tables.py \\
      --arm-xml MESA/src/panfrost/compiler/kraid/isa-v9-v14.xml \\
      --mesa-xml MESA/src/panfrost/compiler/bifrost/valhall/ISA.xml \\
      --commit 11bcc14cfe63 -o scripts/valhall_isa_v10.py
"""

import argparse
import pprint
import xml.etree.ElementTree as ET

ARCH = 10

# (Arm name, variant) of every instruction the assembler supports.
SUBSET = [
    ('NOP', ''), ('MOV', 'i32'), ('IADD_IMM', 'i32'),
    ('IADD', 'u32'), ('IADD', 's32'), ('IADD', 'v4u8'), ('IADD', 'u64'),
    ('ISUB', 'u32'), ('ISUB', 's32'), ('IMUL', 'u32'), ('IMUL', 's32'),
    ('LSHIFT_AND', 'i32'), ('RSHIFT_AND', 'i32'), ('ARSHIFT_AND', 'i32'),
    ('LSHIFT_OR', 'i32'), ('RSHIFT_OR', 'i32'),
    ('LSHIFT_XOR', 'i32'), ('RSHIFT_XOR', 'i32'),
    ('LSHIFT_AND', 'v4i8'), ('RSHIFT_AND', 'v4i8'), ('RSHIFT_OR', 'v4i8'),
    ('MUX', 'i32'), ('MKVEC', 'v2i16'), ('IDPADD', 'v4s8'), ('IDPADD', 'v4u8'),
    ('FMA', 'f32'), ('FMA', 'v2f16'), ('FADD', 'f32'),
    ('S32_TO_F32', ''), ('U32_TO_F32', ''), ('U8_TO_F32', ''), ('F32_TO_S32', ''), ('F32_TO_U32', ''),
    ('V2F32_TO_V2F16', ''),
    ('CSEL', 'u32'), ('CSEL', 's32'), ('ICMP_OR', 'u32'), ('ICMP_OR', 's32'),
    ('SHADD', 'u64'), ('CLPER', ''), ('BRANCH', ''), ('BARRIER', ''), ('LD_GCLK', ''),
    ('LOAD', 'i32'), ('LOAD', 'i64'), ('LOAD', 'i96'), ('LOAD', 'i128'),
    ('STORE', 'i32'), ('STORE', 'i64'), ('STORE', 'i96'), ('STORE', 'i128'),
]

EXTRA_ENUMS = ['small_constant_t', 'flow_control_m', 'instruction_class_t']

LICENSE = """\
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""


def valid(e):
    return int(e.get('since', 0)) <= ARCH <= int(e.get('until', 99))


def arm_tables(path):
    root = ET.parse(path).getroot()
    insns = {}
    for ins in root.findall('instruction'):
        if not valid(ins) or ins.get('alias'):
            continue
        key = (ins.get('name'), ins.get('variant', ''))
        if key not in SUBSET:
            continue
        if key in insns:
            raise SystemExit(f'two definitions of {key} for arch {ARCH}')
        fields = []
        for f in ins:
            if f.tag == 'reserved':
                fields.append({'name': None, 'pos': int(f.get('pos')), 'width': int(f.get('width'))})
            elif f.tag == 'field':
                d = {'name': f.get('name'), 'pos': int(f.get('pos')), 'width': int(f.get('width'))}
                for k in ('type', 'exact', 'default', 'modifier'):
                    if f.get(k) is not None:
                        d[k] = f.get(k)
                if f.get('restrict'):
                    d['restrict'] = f.get('restrict').split()
                fields.append(d)
        fields.sort(key=lambda d: d['pos'])
        insns[key] = {'unit': ins.get('exec_unit'), 'fields': fields}
    missing = [k for k in SUBSET if k not in insns]
    if missing:
        raise SystemExit(f'not found for arch {ARCH}: {missing}')
    used = set(EXTRA_ENUMS)
    for d in insns.values():
        used.update(f['type'] for f in d['fields'] if f.get('type'))
    enums, small = {}, None
    for e in root.findall('enum'):
        if not valid(e) or e.get('name') not in used:
            continue
        vals = {v.get('name'): int(v.get('value'), 0) for v in e.findall('value')}
        enums[e.get('name')] = vals
        if e.get('name') == 'small_constant_t':
            small = [0] * 32
            for v in e.findall('value'):
                small[int(v.get('value'), 0)] = int(v.get('bit_pattern'), 0)
    return insns, enums, small


def mesa_special_fau(path):
    root = ET.parse(path).getroot()
    pages = {}
    for e in root.findall('enum'):
        name = e.get('name', '')
        if not name.startswith('FAU special page '):
            continue
        page = int(name.rsplit(' ', 1)[1])
        idx = 0
        for v in e:
            if v.tag == 'value':
                pages.setdefault(page, {})[v.text.strip()] = idx
            if v.tag in ('value', 'reserved'):
                idx += 1
    return pages


def format_instructions(insns):
    lines = ['INSTRUCTIONS = {']
    for key in sorted(insns):
        d = insns[key]
        lines.append(f'    {key!r}: ({d["unit"]!r}, [')
        for f in d['fields']:
            t = (f['name'], f['pos'], f['width'], f.get('type'), f.get('exact'), f.get('default'),
                 tuple(f['restrict']) if f.get('restrict') else None, f.get('modifier'))
            lines.append(f'        {t!r},')
        lines.append('    ]),')
    lines.append('}')
    return '\n'.join(lines)


def format_enums(enums):
    lines = ['ENUMS = {']
    for name in sorted(enums):
        items = ', '.join(f'{k!r}: {v}' for k, v in sorted(enums[name].items(), key=lambda kv: kv[1]))
        lines.append(f'    {name!r}: {{{items}}},')
    lines.append('}')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm-xml', required=True)
    ap.add_argument('--mesa-xml', required=True)
    ap.add_argument('--commit', required=True, help='Mesa git commit the XML files come from')
    ap.add_argument('-o', '--output', required=True)
    args = ap.parse_args()

    insns, enums, small = arm_tables(args.arm_xml)
    special = mesa_special_fau(args.mesa_xml)
    out = [
        '# SPDX-License-Identifier: MIT',
        '#',
        '# GENERATED by scripts/valhall_gen_tables.py - do not edit.',
        '#',
        f'# Valhall arch v{ARCH} instruction subset (Mali-G610/G710/G510/G310): bit fields,',
        '# allowed values and execution units from Mesa git ' + args.commit + ',',
        '# src/panfrost/compiler/kraid/isa-v9-v14.xml:',
        '#   Copyright (C) 2026 Arm Ltd.',
        '#   SPDX-License-Identifier: MIT',
        '# special FAU indices from src/panfrost/compiler/bifrost/valhall/ISA.xml of the same commit:',
        '#   Copyright (C) 2021 Collabora Ltd.',
        '#   Copyright (C) 2026 Arm Ltd.',
        '#   SPDX-License-Identifier: MIT',
        '#',
        LICENSE.rstrip(),
        '',
        f'ARCH = {ARCH}',
        f'MESA_COMMIT = {args.commit!r}',
        '',
        '# (Arm name, variant) -> (unit: fma|cvt|sfu|msg, fields), one field per line as',
        '# (name, pos, width, type, exact, default, restrict, modifier); a field named None is',
        '# reserved and must be zero.',
        format_instructions(insns),
        '',
        '# enum name -> {value name: value}, only the enums used above',
        format_enums(enums),
        '',
        '# the 32 hardware immediates (source encodings 0xC0..0xDF), index = table entry',
        'SMALL_CONSTANTS = [' + ', '.join(f'0x{c:08X}' for c in small) + ']',
        '',
        '# special FAU values: page -> {name: index}; source byte = 0xE0 | index << 1 | word',
        'SPECIAL_FAU = ' + pprint.pformat(special, width=100, sort_dicts=True),
        '',
    ]
    with open(args.output, 'w') as f:
        f.write('\n'.join(out))
    print(f'{args.output}: {len(insns)} instructions, {len(enums)} enums')


if __name__ == '__main__':
    main()
