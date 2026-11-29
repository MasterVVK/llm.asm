"""Compare the engine's tokenizer with the Hugging Face tokenizers library.

  expect TOKENIZER_JSON OUT.json    build the corpus and its expected IDs
                                    (Tokenizer.encode(text, add_special_tokens=False))
  run ENGINE MODEL EXPECTED.json [engine options]
                                    ENGINE -m MODEL --raw --tokenize -p TEXT must
                                    print the expected IDs for every text
  classes                           shared/unicode_table.inc against the classes
                                    of the Hugging Face pre-tokenizer, every code point

expect and classes need the tokenizers package; run needs only Python. The
corpus: paragraphs of this repository's text and sources, random strings over
letters, digits, whitespace, punctuation, combining marks, CJK and emoji, long
numbers, runs of spaces and tabs, added tokens inside text, and text for the
NFC normalizer of Qwen3: decomposed (NFD) paragraphs, random runs of bases and
combining marks, Hangul jamo, singletons and composition exclusions. In raw
mode the LFM2 engine starts with <|startoftext|> (ID 1).
"""
import glob
import json
import unicodedata
import os
import random
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def corpus():
    texts = []
    for pattern in ('**/*.md', 'aarch64/*.s', 'shared/*.asm', 'scripts/*.py', 'tests/*.py'):
        for path in sorted(glob.glob(os.path.join(ROOT, pattern), recursive=True)):
            if 'unicode_table' in path:
                continue
            with open(path, encoding='utf-8') as f:
                texts += [p for p in f.read().split('\n\n') if p.strip()]
    rng = random.Random(1)
    alphabet = list(" \t\n\r\x0b\x0c'sStTmMdDrReEvVlLxyz0123456789.,!?()-_/\\\"#@$%^&*+=<>[]{}|~`;:") + [
        'ſ', ' ', '\u0085', ' ', '　', '́', 'é', 'ж', 'Ж', 'ё', '中', '文', '²', '½',
        'Ⅻ', '٣', '😀', '‍', '﻿', 'ﬁ', 'ß', 'İ', 'ı', 'ʼ', '’']
    for _ in range(1500):
        texts.append(''.join(rng.choice(alphabet) for _ in range(rng.randint(1, 60))))
    for _ in range(300):
        texts.append(' '.join(str(rng.randint(0, 10 ** rng.randint(1, 15))) for _ in range(rng.randint(1, 6))))
    for _ in range(200):
        texts.append('x' + ' ' * rng.randint(1, 9) + 'y' + '\t' * rng.randint(0, 3) + 'z' + '\n' * rng.randint(0, 3) + ' ' * rng.randint(0, 3))
    added = ['python', 'Mathias', '<think>', '</think>', '<|im_end|>', '<|im_start|>', '<|endoftext|>',
             '<|startoftext|>', '<tool_call>', '<|fim_pre|>', ' python3', 'pythonic', '<|im_end', '<think']
    plain = list(texts)
    for _ in range(600):
        texts.append(rng.choice(plain)[:rng.randint(0, 60)] + rng.choice(added) + rng.choice(plain)[:rng.randint(0, 60)])
    # NFC: decomposed text, marks in every order, Hangul jamo, singletons, exclusions
    texts += [unicodedata.normalize('NFD', t) for t in plain[:400]]
    marks = [chr(c) for c in range(0x300, 0x370)] + list('\u0483\u0591\u05b0\u05c4\u0610\u064b\u0670\u093c\u094d'
                                                       '\u0951\u09bc\u0e38\u0e48\u0f71\u0f80\u302a\u3099\u1dc0\u20d0\u0345')
    bases = list('aeiouyAEIOUYcnsxzCNSZ \u0438\u0435\u0418\u0415\u03b1\u03c9\u0915\u0b47\u0dd9\u304b\u30cf') + \
        [chr(c) for c in (0x1100, 0x1112, 0x1161, 0x1175, 0x11a8, 0x11c2, 0xac00, 0xac01, 0xd7a3, 0x212b, 0x2126,
                          0x0958, 0x0344, 0x0f73, 0x2adc, 0x1e9b, 0xf900, 0x2f800, 0x0b3e, 0x0dcf, 0x0dca)]
    for _ in range(1500):
        texts.append(''.join(rng.choice(bases) + ''.join(rng.choice(marks) for _ in range(rng.randint(0, 4)))
                             for _ in range(rng.randint(1, 8))))
    texts += ['Ångström Ω K ﬁ é é ẹ́ ệ Việt Nam ᾂ ἄν', 'й й ё ё Ё', '한국어 한국어 \u1112\u1161\u11ab', 'क़ क़ ড় ਲ਼']
    return [t for t in texts if t and '\0' not in t]


def expect(tokenizer_json, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_json)
    norm = tok.normalizer
    items = [{'text': t, 'ids': tok.encode(t, add_special_tokens=False).ids} for t in corpus()]
    changed = sum(1 for it in items if norm is not None and norm.normalize_str(it['text']) != it['text'])
    with open(out, 'w') as f:
        json.dump(items, f)
    print(f'{len(items)} texts written to {out}, {changed} of them changed by the normalizer')


def run(engine, model, expected, options):
    with open(expected) as f:
        items = json.load(f)
    bad = 0
    with open(model, 'rb') as f:
        lfm2 = f.read(4) == b'ALF2'
    for item in items:
        p = subprocess.run([engine, '-m', model, '--raw', '--tokenize', '-p', item['text']] + options,
                           capture_output=True, timeout=60)
        line = p.stdout.decode().strip()
        got = [int(v) for v in line.split(',')] if p.returncode == 0 and line else None
        if got and lfm2:
            got = got[1:] if got[0] == 1 else None
        if got != item['ids']:
            bad += 1
            if bad <= 5:
                print('MISMATCH', repr(item['text'][:80]), '\n  engine:', got and got[:20], '\n  hf    :', item['ids'][:20])
    print(f'{len(items) - bad} of {len(items)} texts tokenized as the Hugging Face tokenizer')
    return bad == 0


def classes():
    from tokenizers import pre_tokenizers, Regex
    pattern = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
    split = pre_tokenizers.Split(Regex(pattern), behavior='isolated')
    with open(os.path.join(ROOT, 'shared', 'unicode_table.inc')) as f:
        block = f.read().split('\nuc_ranges:\n')[1].split(':')[0]
        table = [int(v, 16) for v in re.findall(r'0x([0-9A-F]{8})', block)]
    mine = bytearray(0x110000)
    for v in table:
        first = v >> 14
        mine[first:first + ((v >> 2) & 0xFFF) + 1] = bytes([v & 3]) * (((v >> 2) & 0xFFF) + 1)
    bad = 0
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        if c in '\r\n':
            k = 3
        else:
            pieces = tuple(s for s, _ in split.pre_tokenize_str('x' + c + c + 'x'))
            k = {('x' + c + c + 'x',): 1, ('x', c, c, 'x'): 2, ('x', c, c + 'x'): 3, ('x', c + c, 'x'): 0}.get(pieces, -1)
        if k != mine[cp]:
            bad += 1
    print(f'{bad} code points differ from the Hugging Face pre-tokenizer classes')
    return bad == 0


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else ''
    if cmd == 'expect' and len(sys.argv) == 4:
        expect(sys.argv[2], sys.argv[3])
    elif cmd == 'run' and len(sys.argv) >= 5:
        sys.exit(0 if run(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]) else 1)
    elif cmd == 'classes':
        sys.exit(0 if classes() else 1)
    else:
        print(__doc__)
        sys.exit(2)
