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
numbers, runs of spaces and tabs, and added tokens inside text. Qwen3 texts
that its NFC normalizer would change are left out: the engine does not
normalize. In raw mode the LFM2 engine starts with <|startoftext|> (ID 1).
"""
import glob
import json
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
    return [t for t in texts if t and '\0' not in t]


def expect(tokenizer_json, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_json)
    norm = tok.normalizer
    items = []
    skipped = 0
    for text in corpus():
        if norm is not None and norm.normalize_str(text) != text:
            skipped += 1
            continue
        items.append({'text': text, 'ids': tok.encode(text, add_special_tokens=False).ids})
    with open(out, 'w') as f:
        json.dump(items, f)
    print(f'{len(items)} texts written to {out}, {skipped} left out (changed by NFC)')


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
        table = [int(v, 16) for v in re.findall(r'0x([0-9A-F]{8})', f.read())]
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
