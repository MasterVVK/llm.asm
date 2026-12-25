#!/usr/bin/env python3
"""serve_parts.py REFERENCE_CMD -- ENGINE_CMD: a question that is run while it is being typed (request flags bit 18) gets the
answer that it gets when it is sent whole, also when its text was changed on the way, and the state before it stays for that.

Both are command lines of `asm-llm ... --serve` (without --serve and --dump-logits; under QEMU as well); IDS names a file with
the tokens of a first question, 24 or more of them. Two questions of a talk, in parts and whole, against the reference
engine's answers to the same tokens from position 0: tokens, the logits after the question, and where each run started. With
--talks among ENGINE_CMD's options the text before a change may be kept as another talk: a run may start later then."""
import hashlib, os, random, struct, subprocess, sys, tempfile

IDS, FROM0, KEEP, PART = 1 << 16, 1 << 14, 1 << 13, 1 << 18
N = int(os.environ.get("N") or 6)                                   # tokens of an answer


class Engine:
    def __init__(self, cmd, name):
        self.lg = os.path.join(tempfile.gettempdir(), f"serve_parts.{os.getpid()}.{name}")
        self.p = subprocess.Popen(cmd + ["--serve", "--dump-logits", self.lg], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        ready = self.u32(8)
        if ready[0] != 0xFFFFFFFC: sys.exit(name + ": no ready frame")
        self.knows = ready[5] >> 8 & 255                            # the flag bits that it knows

    def u32(self, n):
        b = self.p.stdout.read(4 * n)
        if len(b) != 4 * n: sys.exit("the engine closed its output")
        return struct.unpack(f"<{n}I", b)

    def ask(self, ids, n, flags=0, keep=None):
        """-> its tokens, how many of the question's were not run, the logits' sum"""
        if os.path.exists(self.lg): os.remove(self.lg)
        body = struct.pack(f"<{len(ids)}I", *ids) if keep is None else struct.pack(f"<{len(ids) - keep + 1}I", keep, *ids[keep:])
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(body), n, flags | IDS | (0 if keep is None else KEEP)) + body)
        self.p.stdin.flush()
        out = []
        while True:
            t, k = self.u32(2)
            if t == 0xFFFFFFFE: sys.exit(f"refused, error {k}")
            if t == 0xFFFFFFFF: cached = self.u32(12)[7]; break
            self.p.stdout.read(k); out.append(t)
        return out, cached, hashlib.md5(open(self.lg, "rb").read()).hexdigest()

    def refused(self, flags, before=b""):
        """-> the code that it refuses a request of such flags with (their text: 5 bytes)"""
        self.p.stdin.write(b"REQ1" + struct.pack("<III", 5, 1, flags) + before + b"REQ1R")
        self.p.stdin.flush()
        t = self.u32(4)
        return t[1] if t[0] == 0xFFFFFFFE else sys.exit(f"a request of unknown flags {flags:#x} was taken: {t}")

    def end(self):
        self.p.stdin.close(); rc = self.p.wait()
        if os.path.exists(self.lg): os.remove(self.lg)
        return rc


cut = sys.argv.index("--")
first = [int(x) for x in open(os.environ["IDS"]).read().replace(",", " ").split()]
ref, eng, bad = Engine(sys.argv[1:cut], "ref"), Engine(sys.argv[cut + 1:], "eng"), 0
starts = lambda got, want: got == want or "--talks" in sys.argv[cut:] and got > want > 0


def check(what, got, want, start=None):
    global bad
    ok = got[0] == want[0] and got[2] == want[2] and (start is None or starts(got[1], start))
    bad += not ok
    print(f"{what}: {'as it has to be' if ok else 'WRONG'}, {got[1]} tokens not run" + ("" if ok else f"; {got} for {want}, start {start}"), flush=True)


codes = [eng.refused(1 << eng.knows), eng.refused(1 << 31 | 1 << 17 | KEEP, bytes(32))]    # (what comes after them shows that it is in step)
if codes != [5, 5]: bad += 1; print(f"WRONG: errors {codes} for flags that the engine does not know, not 5")
rnd = random.Random(5)
q1 = first; w1 = ref.ask(q1, N, FROM0)
q2 = q1 + w1[0][:N - 1] + [rnd.choice(first) for _ in range(30)]; w2 = ref.ask(q2, N, FROM0)
q3 = q2[:-12] + [rnd.choice(first) for _ in range(9)]; w3 = ref.ask(q3, N, FROM0)
a = len(q1) + N - 1                                                 # the tokens run after the first answer
for n in (len(q1) // 4, len(q1) // 2, len(q1) - 3): eng.ask(q1[:n], 1, PART)
check("the first question, read in parts", eng.ask(q1, N), w1, len(q1) - 3)
if not starts(eng.ask(q2[:a + 4], 1, PART)[1], a): bad += 1; print("WRONG: the second question's first part does not go on from the first answer")
eng.ask(q2[:a + 11], 1, PART, keep=a + 4)
eng.ask(q2[:a + 7] + [q1[0], q1[1], q1[2]], 1, PART)                # its text was changed
got = eng.ask(q2[:a + 16], 1, PART)
if not starts(got[1], a): bad += 1; print(f"WRONG: after a change it starts after {got[1]} tokens, not after the first answer's {a}")
check("the second question, changed on the way", eng.ask(q2, N, keep=a + 16), w2, a + 16)
check("the same again", eng.ask(q2, N), w2, a)
check("another one in its place", eng.ask(q3, N), w3, a)
eng.ask(q2[:a + 9], 1, PART)
check("the second one again, a part of it read before", eng.ask(q2, N), w2)
check("the first one again", eng.ask(q1, N, FROM0), w1, 0)
rc = ref.end(), eng.end()
print("wrong:", bad, "exit codes:", *rc)
sys.exit(1 if bad or any(rc) else 0)
