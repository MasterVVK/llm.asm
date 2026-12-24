#!/usr/bin/env python3
"""serve_cut.py ENGINE_CMD: a byte on the engine's stdin while a long prompt is read stops it after the part that runs, the end
frame says so (stop 4, the tokens that were run), and the same prompt sent once more goes on from there to the answer that it
gets without a stop. The token that the stop ends with is no part of the text: nothing goes on from it.

ENGINE_CMD is a command line of `asm-llm ... --serve` with a v6 or v7 file (without --serve and --dump-logits; under QEMU as
well); IDS names a file with 24 or more tokens, of which long texts are made. RUN: the tokens of a part (RUN_TOKENS of
aarch64/main.s: 2048, less in a build made for this test); a text has RUNS (5, at least 4) times as many, and -c must hold them."""
import hashlib, os, random, select, struct, subprocess, sys, tempfile, time

IDS, FROM0, KEEP, RUN, RUNS, N = 1 << 16, 1 << 14, 1 << 13, int(os.environ.get("RUN") or 2048), float(os.environ.get("RUNS") or 5), 4
lg = os.path.join(tempfile.gettempdir(), f"serve_cut.{os.getpid()}")
p = subprocess.Popen(sys.argv[1:] + ["--serve", "--dump-logits", lg], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
bad = 0


def u32(n):
    b = p.stdout.read(4 * n)
    if len(b) != 4 * n: sys.exit("the engine closed its output")
    return struct.unpack(f"<{n}I", b)


def ask(ids, n, flags=0, stop=None, keep=None):
    """stop: seconds after which a byte is sent; keep: ids go on after so many tokens of the last text -> its tokens, stop
    (-e: refused, error e), prompt tokens, those not run, the logits' sum, seconds"""
    if os.path.exists(lg): os.remove(lg)
    body = struct.pack(f"<{len(ids)}I", *ids); t0 = time.time()
    if keep is not None: body = struct.pack("<I", keep) + body; flags |= KEEP
    p.stdin.write(b"REQ1" + struct.pack("<III", len(body), n, flags | IDS) + body); p.stdin.flush()
    if stop is not None:
        if stop and select.select([p.stdout], [], [], stop)[0]: print("(answered before the stop)")
        p.stdin.write(b"\n"); p.stdin.flush()
    out = []
    while True:
        t, k = u32(2)
        if t == 0xFFFFFFFE: return [], -k, u32(2)[0], 0, "", time.time() - t0
        if t == 0xFFFFFFFF: end = u32(12); break
        p.stdout.read(k); out.append(t)
    return out, k, end[0], end[7], hashlib.md5(open(lg, "rb").read()).hexdigest() if os.path.exists(lg) else "", time.time() - t0


def check(what, ok, got):
    global bad
    bad += not ok
    print(f"{what}: {'as it has to be' if ok else 'WRONG'}; stop {got[1]}, prompt tokens {got[2]}, not run {got[3]}, answer {got[0]}, {got[5]:.0f} s", flush=True)


if u32(8)[0] != 0xFFFFFFFC: sys.exit("no ready frame")
first = [int(x) for x in open(os.environ["IDS"]).read().replace(",", " ").split()]
rnd = random.Random(7); long = lambda n: first + [rnd.choice(first[3:]) for _ in range(int(n) - len(first))]
a = long(RUN * RUNS); want = ask(a, N, FROM0)
check(f"{len(a)} tokens from the start", want[1] in (0, 1) and want[2] == len(a) and not want[3], want)
got = ask(a, N, FROM0, 0)                                           # it waits when the first part ends
check("stopped in the first part", got[1] == 4 and got[2] == RUN + 1 and len(got[0]) <= 1, got)
got = ask(a[RUN + 2:], N, keep=RUN + 2)
check("what comes after the token of the stop", got[1] == -4, got)
got = ask(a[RUN + 1:], N, keep=RUN + 1)
check("the rest of the text", got[0] == want[0] and got[4] == want[4] and got[3] == RUN + 1, got)
t = want[5] * 0.45
for _ in range(5):                                                  # a new text each time: when the machine reads much faster than
    b = long(RUN * RUNS); got = ask(b, N, 0, t); k = got[2]         # it did before, the byte comes after the prompt's end, or in its
    if got[1] == 4 and k + RUN < len(b): break                      # last part but one: then the next stop would have none to end
    t /= 2
check("another text, stopped on its way", got[1] == 4 and RUN < k < len(b) and (k - 1 - got[3]) % RUN == 0, got)
got = ask(b, 1, 0, 0)
check("once more, for one token, stopped again", got[1] == 4 and got[3] == k and got[2] == k + RUN + 1 or got[1] in (0, 1) and got[2] == len(b), got)
other = ask(b, N); got = ask(b, N, FROM0)
check("the same text from the start", got[1] in (0, 1) and got[2] == len(b) and not got[3], got)
check("the other text whole", got[0] == other[0] and got[4] == other[4] and other[3] >= k, other)
got = ask(a, N)
check("the first text again", got[0] == want[0] and got[4] == want[4], got)
p.stdin.close(); rc = p.wait()
if os.path.exists(lg): os.remove(lg)
print("wrong:", bad, "exit code:", rc)
sys.exit(1 if bad or rc else 0)
