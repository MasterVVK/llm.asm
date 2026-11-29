"""Write the Unicode tables of the tokenizer: the classes of the pre-split and
the data of the NFC normalizer of Qwen3.

The pre-tokenizer pattern of Qwen3 and LFM2 needs three classes of a code
point: letter (\\p{L}), number (\\p{N}) and whitespace (\\s). They are taken
from the regex module, whose classes match those of the Hugging Face
tokenizers library on every code point (tests/tokenizer_check.py classes).
uc_ranges entry: first << 14 | (count - 1) << 2 | class, sorted by first code
point; class 1 = letter, 2 = number, 3 = whitespace; code points outside
every entry are "other" (0).

NFC follows the tokenizers library, whose normalizer is older than the
unicodedata of Python: combining classes come from how it orders marks
(marks it does not know have class 0), single-step canonical decompositions
from unicodedata are kept where their expansion equals its NFD, and a pair
composes where its NFC composes it. Hangul is algorithmic in the engine.
  nfc_ccc:    first << 14 | (count - 1) << 8 | class, runs of one class
  nfc_decomp: cp << 36 | first << 18 | second (0 = singleton), sorted by cp
  nfc_comp:   indexes into nfc_decomp, sorted by first << 18 | second
Output: shared/unicode_table.inc (NASM) and aarch64/unicode_table.s (GNU as).
Needs the regex and tokenizers packages.
"""
import os
import unicodedata
import regex
from tokenizers import normalizers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ((1, regex.compile(r'\p{L}')), (2, regex.compile(r'\p{N}')), (3, regex.compile(r'\s')))


def code_point_class(cp):
    if 0xD800 <= cp <= 0xDFFF:
        return 0
    c = chr(cp)
    return next((k for k, r in CLASSES if r.fullmatch(c)), 0)


def entries():
    runs = []
    for cp in range(0x110000):
        k = code_point_class(cp)
        if k and runs and runs[-1][2] == k and runs[-1][1] == cp:
            runs[-1][1] = cp + 1
        elif k:
            runs.append([cp, cp + 1, k])
    out = []
    for first, end, k in runs:
        assert end <= 1 << 18, 'code point beyond the 18-bit field'
        while first < end:
            n = min(end - first, 1 << 12)
            out.append(first << 14 | (n - 1) << 2 | k)
            first += n
    return out


HANGUL_S, HANGUL_COUNT = 0xAC00, 11172


def nfc_tables():
    nfd = normalizers.NFD().normalize_str
    nfc = normalizers.NFC().normalize_str
    cps = [cp for cp in range(0x110000) if not 0xD800 <= cp <= 0xDFFF]
    # combining class as the library orders marks: x a b -> x b a iff ccc(a) > ccc(b) > 0
    refs = {}
    for cp in range(0x0300, 0x10000):
        v = unicodedata.combining(chr(cp))
        if v and v not in refs and unicodedata.decomposition(chr(cp)) == '':
            refs[v] = cp
    vals = sorted(refs)
    def swaps(a, b):
        return a != b and nfd('x' + chr(a) + chr(b)) == 'x' + chr(b) + chr(a)
    ccc = {}
    for m in cps:
        py = unicodedata.combining(chr(m))
        if not py or unicodedata.decomposition(chr(m)):
            continue
        lower = [v for v in vals if swaps(m, refs[v])]
        higher = [v for v in vals if swaps(refs[v], m)]
        if not lower and not higher and m not in refs.values():
            continue                    # a starter for the library
        lo = max(lower, default=0)
        hi = min(higher, default=256)
        assert lo < py < hi, (hex(m), py, lo, hi)
        ccc[m] = py
    step = {}
    for cp in cps:
        d = unicodedata.decomposition(chr(cp))
        if d and not d.startswith('<') and not HANGUL_S <= cp < HANGUL_S + HANGUL_COUNT:
            step[cp] = [int(x, 16) for x in d.split()]
    def expand(cp):
        return [y for x in step[cp] for y in expand(x)] if cp in step else [cp]
    for cp in [cp for cp in step if ''.join(map(chr, expand(cp))) != nfd(chr(cp))]:
        del step[cp]
    decomp = sorted(step.items())
    assert all(cp < 1 << 18 and all(x < 1 << 18 for x in d) and 1 <= len(d) <= 2 for cp, d in decomp)
    index = {cp: i for i, (cp, d) in enumerate(decomp)}
    comp = sorted(((d[0], d[1]), index[cp]) for cp, d in decomp
                  if len(d) == 2 and nfc(chr(d[0]) + chr(d[1])) == chr(cp))
    runs = []
    for cp in sorted(ccc):
        if runs and runs[-1][1] == cp and runs[-1][2] == ccc[cp] and runs[-1][1] - runs[-1][0] < 64:
            runs[-1][1] = cp + 1
        else:
            runs.append([cp, cp + 1, ccc[cp]])
    return ([a << 14 | (b - a - 1) << 8 | v for a, b, v in runs],
            [cp << 36 | d[0] << 18 | (d[1] if len(d) == 2 else 0) for cp, d in decomp],
            [i for _, i in comp])


def write_words(f, kind, label, values, per_row):
    rows = [', '.join(('0x%016X' if kind in ('dq', '.quad') else '0x%08X' if kind in ('dd', '.word') else '%d') % v
                      for v in values[i:i + per_row]) for i in range(0, len(values), per_row)]
    pad = '    ' if kind.startswith('d') else '        '
    f.write('%s:\n' % label + ''.join('%s%s %s\n' % (pad, kind, r) for r in rows))


def main():
    table = entries()
    ccc, decomp, comp = nfc_tables()
    import tokenizers
    head = ('Generated by scripts/gen_unicode_table.py (regex %s, tokenizers %s), do not edit.'
            % (regex.__version__, tokenizers.__version__),
            'uc_ranges: classes of the tokenizer pre-split, 1 = \\p{L}, 2 = \\p{N}, 3 = \\s, else 0;',
            'entry = first << 14 | (count - 1) << 2 | class, sorted, no overlaps.',
            'nfc_ccc / nfc_decomp / nfc_comp: NFC data of the tokenizers library, see the script.')
    rows = [', '.join('0x%08X' % v for v in table[i:i + 6]) for i in range(0, len(table), 6)]
    sizes = (len(table), len(ccc), len(decomp), len(comp))
    with open(os.path.join(ROOT, 'shared', 'unicode_table.inc'), 'w') as f:
        f.write(''.join('; %s\n' % h for h in head))
        f.write('%%define UC_N_RANGES %d\n%%define NFC_N_CCC %d\n%%define NFC_N_DECOMP %d\n%%define NFC_N_COMP %d\n' % sizes)
        f.write('align 8\n')
        write_words(f, 'dq', 'nfc_decomp', decomp, 3)
        write_words(f, 'dd', 'uc_ranges', table, 6)
        write_words(f, 'dd', 'nfc_ccc', ccc, 6)
        write_words(f, 'dw', 'nfc_comp', comp, 16)
    with open(os.path.join(ROOT, 'aarch64', 'unicode_table.s'), 'w') as f:
        f.write(''.join('// %s\n' % h for h in head))
        f.write('        .equ UC_N_RANGES, %d\n        .equ NFC_N_CCC, %d\n        .equ NFC_N_DECOMP, %d\n        .equ NFC_N_COMP, %d\n' % sizes)
        f.write('        .balign 8\n')
        write_words(f, '.quad', 'nfc_decomp', decomp, 3)
        write_words(f, '.word', 'uc_ranges', table, 6)
        write_words(f, '.word', 'nfc_ccc', ccc, 6)
        write_words(f, '.hword', 'nfc_comp', comp, 16)
    print('%d class ranges, %d ccc runs, %d decompositions, %d compositions: %d bytes'
          % (sizes + (4 * len(table) + 4 * len(ccc) + 8 * len(decomp) + 2 * len(comp),)))


if __name__ == '__main__':
    main()
