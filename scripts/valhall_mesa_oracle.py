# SPDX-License-Identifier: MIT
"""
Runs ONLY inside `docker run --network none` (started by
scripts/valhall_mesa_check.py): checks our Valhall encodings against Mesa's own
Python assembler (asm.py) and its C disassembler (built from Mesa's
disasm.py + test/test-disassembler.c in the same container).

  python3 -I valhall_mesa_oracle.py MESA_VALHALL_DIR CASES DISASM_BINARY

CASES has lines "xx xx xx xx xx xx xx xx    TEXT" (our word, little endian,
and our Mesa-syntax text). For every line:
  L1  Mesa's asm.py assembles TEXT to the same 64-bit word;
  L2  Mesa's disassembler prints the word as a text that asm.py assembles
      back to the same word.
LD_GCLK_U64 is compared outside bits 0-2: Mesa's ISA.xml has no field for
the clock source there, so asm.py leaves it 0, which Arm's description does
not allow; ours must be 6 (cycle counter) or 7 (system timestamp). CLPER.i32
with lane_op rotate (4 in bits 32-35, Arm's v9-v13 enum; Mesa's compiler
packs it too but its ISA.xml lists only none, xor, accumulate and shift) is
compared outside bits 32-35, where ours must be 4.
"""

import os
import struct
import subprocess
import sys

MASK_GCLK = ~0x7 & 0xFFFFFFFFFFFFFFFF
MASK_LANE_OP = ~(0xF << 32) & 0xFFFFFFFFFFFFFFFF


def compare_mask(word, text):
    """Bits of WORD that Mesa's asm.py can express for TEXT (and the check on the rest)."""
    if text.startswith('LD_GCLK_U64'):
        return MASK_GCLK, (word & 7) in (6, 7)
    if text.startswith('CLPER.i32') and (word >> 32) & 0xF == 4:
        return MASK_LANE_OP, True
    return ~0 & 0xFFFFFFFFFFFFFFFF, True


def parse_case(line):
    hexpart, text = line[:23], line[27:].rstrip('\n')
    word = sum(int(b, 16) << (8 * i) for i, b in enumerate(hexpart.split()))
    return word, text


def main():
    mesa, cases_path, disasm = sys.argv[1], sys.argv[2], sys.argv[3]
    sys.path.insert(0, mesa)
    import asm  # Mesa src/panfrost/compiler/bifrost/valhall/asm.py (MIT)

    cases = [parse_case(l) for l in open(cases_path) if l.strip()]
    fails = 0
    for word, text in cases:
        try:
            mesa_word = asm.parse_asm(text)
        except Exception as e:  # noqa: BLE001 - report any assembler failure
            print(f'L1 FAIL  {text}: Mesa asm.py rejects it: {getattr(e, "error", e)}')
            fails += 1
            continue
        mask, rest_ok = compare_mask(word, text)
        ok = (mesa_word & mask) == (word & mask) and rest_ok
        if not ok:
            print(f'L1 FAIL  {text}: ours {word:016x} Mesa {mesa_word:016x}')
            fails += 1

    # L2: feed our words with our text as the "expected" disassembly; for every
    # line the disassembler prints differently, re-assemble its text.
    tmp = os.path.join(os.path.dirname(cases_path), 'disasm_input.txt')
    with open(tmp, 'w') as f:
        for word, text in cases:
            hexb = ' '.join(f'{b:02x}' for b in struct.pack('<Q', word))
            f.write(f'{hexb}    {text}\n')
    out = subprocess.run([disasm, tmp], capture_output=True, text=True).stdout.split('\n')
    got = {}
    for i, l in enumerate(out):
        if l.startswith('Got      ') and i + 1 < len(out) and out[i + 1].startswith('Expected '):
            got.setdefault(out[i + 1][len('Expected '):], []).append(l[len('Got      '):].strip())
    l2_cosmetic = 0
    for word, text in dict.fromkeys(cases):
        for g in dict.fromkeys(got.get(text, [])):
            l2_cosmetic += 1
            try:
                back = asm.parse_asm(g)
            except Exception as e:  # noqa: BLE001
                print(f'L2 FAIL  {text}: disassembled as {g!r}, which asm.py rejects: {getattr(e, "error", e)}')
                fails += 1
                continue
            mask, _ = compare_mask(word, text)
            if back & mask != word & mask:
                print(f'L2 FAIL  {text}: disassembled as {g!r} = {back:016x}, ours {word:016x}')
                fails += 1
    print(f'{len(cases)} instructions: L1 (asm.py) and L2 (C disassembler round trip) '
          f'{"OK" if not fails else f"{fails} FAILURES"}; {l2_cosmetic} printed differently but equivalent')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
