#!/usr/bin/env python3
"""sample_check.py [--runner "COMMAND"] [--drafts "ARGUMENTS"] [--quick] ENGINE MODEL [the engine's arguments]: the
tokens that `asm-llm --serve` draws (aarch64/sample.s) against the same rules written here once more.

1. One token after a prompt, by many settings and seeds: from the prompt's logits (--dump-logits) these rules must
   choose the same token.
2. An answer with penalties, token by token: the logits of each step come from a prompt that holds the answer so far.
3. A request's settings end with it. With --drafts (such as "--mtp FILE --mtp-spec --mtp-draft 3"): the same seeds give
   the same texts as without them (with --head-pq all but surely: aarch64/heads.s).
4. The numbers drawn for the positions of a text are spread evenly.

--runner: what runs the engine, such as qemu-aarch64-static with its options. Python's standard library only."""
import argparse, math, os, shlex, struct, subprocess, sys, tempfile

READY, END, ERROR = 0xFFFFFFFC, 0xFFFFFFFF, 0xFFFFFFFE
FRESH, IDS, DRAW = 1 << 14, 1 << 16, 1 << 17            # request flags (aarch64/main.s): from position 0, token IDs, settings
KMAX = 256


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def number(seed, pos):
    """SplitMix64's number at place pos + 1 of the seed's sequence, in [0, 1)."""
    m = (1 << 64) - 1
    z = (seed + (pos + 1) * 0x9E3779B97F4A7C15) & m
    z = ((z ^ z >> 30) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ z >> 27) * 0x94D049BB133111EB) & m
    return ((z ^ z >> 31) >> 11) / (1 << 53)


def choose(logits, pos, answer, temp=0.0, top_p=1.0, top_k=0, min_p=0.0, presence=0.0, frequency=0.0, seed=0):
    """The token and how near the next one was (a share of the sum; an engine whose exp differs in its last bits may take that)."""
    v = list(logits)
    for i, t in enumerate(answer):
        v[t] = f32(v[t] - f32(frequency))
        if t not in answer[:i]:
            v[t] = f32(v[t] - f32(presence))
    order = sorted(range(len(v)), key=lambda t: (-v[t], t))[:min(top_k or KMAX, KMAX)]
    if temp <= 0:
        return order[0], 1.0
    p = [math.exp((v[t] - v[order[0]]) / f32(temp)) for t in order]
    limit, total, n, near = f32(top_p) * sum(p), 0.0, 0, 1.0
    for x in p:
        if n and x < f32(min_p):
            near = min(near, f32(min_p) - x)
            break
        if n:
            near = min(near, x - f32(min_p) if min_p else 1.0)
        total += x
        n += 1
        near = min(near, abs(total - limit) / total) if top_p < 1 else near
        if total >= limit:
            break
    r, s = number(seed, pos) * total, 0.0
    for i in range(n):
        s += p[i]
        near = min(near, abs(s - r) / total)
        if s > r:
            return order[i], near
    return order[n - 1], near


class Engine:
    def __init__(self, argv, dump=True):
        """dump: with the logits after each prompt (the first token then comes from them, not from the codes of --head-pq)"""
        self.dir = tempfile.TemporaryDirectory()
        self.dump = os.path.join(self.dir.name, "logits")
        self.p = subprocess.Popen(argv + ["--serve"] + (["--dump-logits", self.dump] if dump else []), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(os.path.join(self.dir.name, "err"), "w"))
        magic, self.vocab = struct.unpack("<8I", self.read(32))[:2]
        assert magic == READY

    def read(self, n):
        b = self.p.stdout.read(n)
        if len(b) != n:
            sys.exit("the engine is gone: " + open(os.path.join(self.dir.name, "err")).read()[-600:])
        return b

    def run(self, text, limit, **draw):
        """text: a str or token IDs. -> the answer's tokens, the prompt's length, why it ended."""
        flags = FRESH if isinstance(text, str) else FRESH | IDS
        data = text.encode() if isinstance(text, str) else struct.pack("<%dI" % len(text), *text)
        head = b""
        if draw:
            flags |= DRAW
            head = struct.pack("<fffIffQ", draw.get("temp", 0), draw.get("top_p", 1), draw.get("min_p", 0), draw.get("top_k", 0),
                               draw.get("presence", 0), draw.get("frequency", 0), draw.get("seed", 0))
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(data), limit, flags) + head + data)
        self.p.stdin.flush()
        out = []
        while True:
            a, b = struct.unpack("<II", self.read(8))
            if a == END:
                return out, struct.unpack("<IIQQ6I", self.read(48))[0], b
            if a == ERROR:
                sys.exit("error %d from the engine" % b)
            out.append(a)
            self.read(b)

    def logits(self):
        with open(self.dump, "rb") as f:
            b = f.read()
        return struct.unpack("<%df" % self.vocab, b)

    def close(self):
        self.p.stdin.close()
        return self.p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runner", default="")
    ap.add_argument("--drafts", default="")
    ap.add_argument("--quick", action="store_true", help="fewer seeds and tokens")
    ap.add_argument("engine")
    ap.add_argument("model")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    argv = shlex.split(a.runner) + [a.engine, "-m", a.model] + a.args
    bad = near = 0
    eng = Engine(argv)

    def check(what, got, want, gap):
        nonlocal bad, near
        if got == want:
            return
        if gap < 1e-5:
            near += 1
            return
        bad += 1
        print("WRONG %s: %s, by the rules %s (%.2g from the next)" % (what, got, want, gap))
    # 1. one token
    text = "The three things that I like best about the sea are"
    kinds = [dict(temp=1.0, top_p=0.95, top_k=20), dict(temp=0.7, top_p=0.8, top_k=20), dict(temp=1.5), dict(temp=2.5, top_p=0.99, top_k=100),
             dict(temp=1.0, min_p=0.05), dict(temp=1.0, top_k=1), dict(temp=1.0, top_p=0.0), dict(temp=0.0), dict(temp=1e-3, top_k=5)]
    done, seen = 0, set()
    for i, d in enumerate(kinds):
        for s in range(2 if a.quick or i > 4 else 6):
            d["seed"] = (i * 1000 + s) * (1 if s % 2 else 0x123456789ABCDEF) & (1 << 64) - 1
            out, n, why = eng.run(text, 1, **d)
            logits = eng.logits()
            want, gap = choose(logits, n, [], **d)
            check("token after the prompt, %s" % d, out[0] if out else None, want, gap)
            done += 1
            seen.add(want)
    print("1. %d tokens after a prompt of %d, %d different ones: %d wrong, %d on an edge" % (done, n, len(seen), bad, near))
    # 2. penalties
    first, _, _ = eng.run(text, 12)
    size = 6 if a.quick else 14
    for d in (dict(temp=1.0, top_p=0.95, top_k=20, presence=1.5, frequency=0.5, seed=7), dict(temp=0.0, presence=2.0, frequency=1.0, seed=0)):
        was = bad
        out, n, why = eng.run(first, size, **d)
        for i in range(len(out)):
            eng.run(first + out[:i], 1)
            want, gap = choose(eng.logits(), n + i, out[:i], **d)
            check("token %d of an answer, %s" % (i, d), out[i], want, gap)
        print("2. an answer of %d tokens, %s: %d wrong" % (len(out), d, bad - was))
    # 3. a request's settings, drafts
    size = 12 if a.quick else 24
    asked = [(text, dict(temp=t, top_p=0.95, top_k=20, seed=s)) for t, s in ((1.0, 1), (1.0, 2), (0.6, 3))] + \
        [(text, {}), (first, dict(temp=0.8, top_p=0.95, top_k=20, presence=1.0, frequency=0.2, seed=4)), (first, dict(presence=2.0))]
    asked += [asked[0], asked[3]]
    plain = [eng.run(t, size, **d)[0] for t, d in asked]
    stays = plain[0] != plain[6] or plain[3] != plain[7]
    bad += stays
    print("3. two requests again after others with penalties: %s" % ("WRONG %s" % plain if stays else "the same"))
    if a.drafts:
        eng.close()
        eng = Engine(argv + shlex.split(a.drafts), False)
        for (t, d), want in zip(asked, plain):
            got = eng.run(t, size, **d)[0]
            same = got == want
            bad += not same
            print("3. %d tokens with drafts, %s: %s" % (len(got), d, "the same" if same else "WRONG %s, without %s" % (got, want)))
    # 4. the numbers
    for seed in (0, 1, 2, 1 << 63):
        cells = [0] * 64
        for pos in range(6400):
            cells[int(number(seed, pos) * 64)] += 1
        chi = sum((c - 100) ** 2 / 100 for c in cells)
        if not 25 < chi < 125:          # (63 degrees of freedom: about 1 in 10^5 outside)
            bad += 1
            print("WRONG spread of the numbers of seed %d: %.0f" % (seed, chi))
    code = eng.close()
    print("%s: %d wrong, %d on an edge, the engine's exit code %d" % ("BAD" if bad or code else "OK", bad, near, code))
    return 1 if bad or code else 0


if __name__ == "__main__":
    sys.exit(main())
