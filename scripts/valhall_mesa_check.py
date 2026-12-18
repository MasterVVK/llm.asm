#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
Cross-check our Valhall encodings against Mesa (levels L1 and L2 of
aarch64/shaders/README.md) inside `docker run --network none`.

  python3 -I scripts/valhall_mesa_check.py --mesa MESA_CHECKOUT --wheels WHEELS_DIR

MESA_CHECKOUT is a Mesa source tree (only src/panfrost/compiler/bifrost/valhall
is used; tested with commit 11bcc14cfe63); WHEELS_DIR holds wheels of Mako and
MarkupSafe for the container's Python 3.12, used offline to generate Mesa's C
disassembler (e.g. `pip download --only-binary=:all: --python-version 3.12
--platform manylinux2014_x86_64 --dest WHEELS_DIR mako markupsafe`). Mesa's
code runs only in the container, which has no network and gets the Mesa tree
read-only.

Checked: every line of tests/valhall_encodings.txt (one line per supported
instruction form) and every instruction of every shader variant listed in
aarch64/shaders/shaders.txt.
"""

import argparse
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import valhall_asm as va  # noqa: E402
import valhall_test as vt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mesa', required=True, help='Mesa checkout (or its src/panfrost/compiler/bifrost/valhall)')
    ap.add_argument('--wheels', required=True, help='directory with mako and markupsafe wheels')
    ap.add_argument('--image', default='python:3.12-bookworm', help='local image with python3 and gcc')
    ap.add_argument('--workdir', default=os.path.join(ROOT, 'build', 'valhall-mesa-check'))
    args = ap.parse_args()

    valhall = args.mesa
    if not os.path.exists(os.path.join(valhall, 'asm.py')):
        valhall = os.path.join(args.mesa, 'src', 'panfrost', 'compiler', 'bifrost', 'valhall')
    if not os.path.exists(os.path.join(valhall, 'asm.py')):
        sys.exit(f'no Mesa Valhall assembler under {args.mesa}')

    golden = [l.rstrip('\n') for l in open(vt.GOLDEN) if l.strip()]
    if golden != vt.golden_lines():
        sys.exit(f'{vt.GOLDEN} is out of date: run scripts/valhall_test.py --regen first')
    lines = vt.golden_lines(mesa=True)
    for name, src, defines in vt.shader_variants():
        prog = va.assemble_file(src, defines, name)
        lines += va.mesa_lines(prog).rstrip('\n').split('\n')
    os.makedirs(args.workdir, exist_ok=True)
    with open(os.path.join(args.workdir, 'cases.txt'), 'w') as f:
        f.write('\n'.join(lines) + '\n')
    shutil.copy(os.path.join(HERE, 'valhall_mesa_oracle.py'), os.path.join(args.workdir, 'oracle.py'))

    inner = (
        'set -e; export HOME=/tmp; '
        'pip install --no-index --find-links /wheels --target /tmp/pydeps mako >/dev/null 2>&1; '
        'python3 -I -c "import sys, runpy; sys.path[:0] = [\'/tmp/pydeps\', \'/mesa\']; '
        'sys.argv = [\'disasm.py\', \'--xml\', \'/mesa/ISA.xml\']; '
        'runpy.run_path(\'/mesa/disasm.py\', run_name=\'__main__\')" > /tmp/valhall_disasm.c; '
        'gcc -O1 -w -I/mesa -o /tmp/valhall_disasm /mesa/test/test-disassembler.c /tmp/valhall_disasm.c; '
        'echo "Mesa C disassembler self-test: $(/tmp/valhall_disasm /mesa/test/assembler-cases.txt | tail -1)"; '
        'python3 -I /work/oracle.py /mesa /work/cases.txt /tmp/valhall_disasm')
    cmd = ['docker', 'run', '--rm', '--network', 'none', '--user', f'{os.getuid()}:{os.getgid()}',
           '-v', f'{os.path.abspath(valhall)}:/mesa:ro', '-v', f'{os.path.abspath(args.wheels)}:/wheels:ro',
           '-v', f'{os.path.abspath(args.workdir)}:/work', args.image, 'sh', '-c', inner]
    print(f'{len(lines)} instructions -> {args.workdir}/cases.txt; running Mesa in a container without network...',
          flush=True)
    sys.exit(subprocess.run(cmd).returncode)


if __name__ == '__main__':
    main()
