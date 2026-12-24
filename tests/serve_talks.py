#!/usr/bin/env python3
"""serve_talks.py REFERENCE_CMD -- ENGINE_CMD: several conversations at once (--talks) in random order: chats that go on, whose
last question is changed, whose answers lose their thoughts or their first tokens, a chat's first question asked by somebody
else too, texts run from their beginning (flags bit 14), questions about one document, questions read while they are typed,
answers that go on until the cache is full, requests stopped as soon as they are sent, a chat's last prompt sent once more,
requests that go on after k tokens of a talk (flags bits 13 and 19). Every answer and the logits after its prompt are
those of the reference engine, which runs the same tokens from position 0; which talk a request gets, where it starts and what
all the talks hold after it are what the rules at the top of aarch64/talks.s say, written down here once more (Talks).

Both are command lines of `asm-llm ... --serve` with a v6 or v7 file (without --serve and --dump-logits; under QEMU as well),
ENGINE_CMD with --talks and -c. IDS names a file with the tokens of a chat's first prompt (<|im_start|>user .. <|im_end|> ..
<|im_start|>assistant ..), of which the texts are made. RUNS (40): the requests; SEED; for an engine built with others: SNAP:
SRV_SNAP_MIN of main.s (64), STATE: the tokens that a snapshot counts (talks.s: tk_cost). NOLOGITS=1: the answers alone are
compared, as the engines are started without --dump-logits: for v7 with --mtp-spec and --head-pq, where a prompt sent once
more starts after all of its tokens then (main.s: srv_same). A context of 8 k + 7 tokens and rows
of 512 bytes (--kv f16, heads of 256) put the end of a head's rows at the end of a page."""
import hashlib, os, random, struct, subprocess, sys, tempfile

FROM0, KEEP, IDS, PART, TALK = 1 << 14, 1 << 13, 1 << 16, 1 << 18, 1 << 19
N, RUNS, SNAP = 3, int(os.environ.get("RUNS") or 40), int(os.environ.get("SNAP") or 64)
SAME = int(os.environ.get("NOLOGITS") or 0)                         # 1: srv_same
LAST, PREV, SYS, LIVE = "last", "prev", "sys", "live"               # the states of a talk: after so many of its tokens


class Engine:
    def __init__(self, cmd, name):
        self.lg = os.path.join(tempfile.gettempdir(), f"serve_talks.{os.getpid()}.{name}")
        self.p = subprocess.Popen(cmd + ["--serve"] + ([] if SAME else ["--dump-logits", self.lg]), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.old = self.u32(1)[0] == 0xFFFFFFFD                     # (the reference may be an engine without --talks)
        ready = self.u32(5) + (0, 1) if self.old else self.u32(7)
        self.ctx, self.talks = ready[1], ready[4] >> 16
        self.state = int(os.environ.get("STATE") or -(-ready[6] // max(ready[5], 1)))                       # a snapshot, in tokens

    def u32(self, n):
        b = self.p.stdout.read(4 * n)
        if len(b) != 4 * n: sys.exit("the engine closed its output")
        return struct.unpack(f"<{n}I", b)

    def send(self, ids, n, flags=0, keep=None, stop=False):
        """keep: (tokens, a talk's number): ids go on after them; stop: with the byte that stops it"""
        if os.path.exists(self.lg): os.remove(self.lg)
        body = struct.pack(f"<{len(ids)}I", *ids)
        if keep: body = struct.pack("<2I", *keep) + body; flags |= KEEP | TALK
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(body), n, flags | IDS) + body + b"S" * stop); self.p.stdin.flush()

    def answer(self):
        """-> its tokens, the logits' sum, how many of the prompt's were not run, the talk's number, stop, then the talks kept, their
        tokens and snapshots and how many were given up for this one, and the prompt's tokens; an error's code"""
        out = []
        while True:
            t, k = self.u32(2)
            if t == 0xFFFFFFFE: self.u32(2); return k
            if t == 0xFFFFFFFF: end = self.u32(8 if self.old else 12); break
            self.p.stdout.read(k); out.append(t)
        return out, None if SAME else hashlib.md5(open(self.lg, "rb").read()).hexdigest(), end[7], end[6] >> 8, k, end[8:], end[0]

    def end(self):
        self.p.stdin.close(); rc = self.p.wait()
        if os.path.exists(self.lg): os.remove(self.lg)
        return rc


def common(a, b):
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    return min(len(a), len(b)) if n is None else n


class Talks:
    """What the engine has, by its rules."""

    def __init__(self, places, ctx, state):
        self.at, self.ctx, self.state = [None] * places, ctx, state
        self.cur = None; self.level = self.clock = self.no = self.gone = 0

    @staticmethod
    def worth(t): return t["level"] + len(t["ids"]) - t["common"]

    def least(self, talks): return min(talks, key=lambda t: (self.worth(t), t["used"]))

    @staticmethod
    def held(t): return sum(1 for k in (LAST, PREV, SYS) if t[k])

    def rise(self, t): self.level = max(self.level, self.worth(t)); self.gone += 1

    def give_up(self, t):
        self.rise(t)
        if self.cur is t: self.cur = None
        s = t[SYS]
        for u in self.at if s else ():
            if u and u is not t and not u[SYS] and u[LAST] >= s and u["ids"][:s] == t["ids"][:s]: u[SYS] = s; break
        self.at[self.at.index(t)] = None

    def room(self, need, i, b=None):
        """The talks at other places than i give up what they hold, the ones worth the least first, until the prompt has room there.
        -> False: b would have to go: there is no room beside it and those worth more, each with one state of its two (then none
        gives up anything)"""
        full = self.ctx + len(self.at) * self.state - need
        holds = lambda t: len(t["ids"]) + self.state * self.held(t)
        order = lambda t: (self.worth(t), t["used"])
        if b and holds(b) + sum(holds(t) - self.state * bool(t[PREV] and t[LAST]) for k, t in enumerate(self.at)
                                if t and k != i and order(t) > order(b)) > full: return False
        while sum(holds(t) for k, t in enumerate(self.at) if t and k != i) > full:
            rest = [t for k, t in enumerate(self.at) if t and k != i]
            two = [t for t in rest if t is not b and t[PREV] and t[LAST]]
            if two:                             # one of its two states: the one without which less is run again
                t = self.least(two)
                if t[LAST] - t[PREV] < t[PREV] - t[SYS]: t[LAST] = t[PREV]
                t[PREV] = 0
                continue
            if not rest or self.least(rest) is b: return False
            self.give_up(self.least(rest))
        return True

    def park(self, t, best, slot):
        """Another talk comes into place: of the states after the last prompt and after its answer the one there keeps one."""
        u = self.cur
        if u is t: return
        if u and u[LIVE] > u[LAST]:
            if best is u and slot in (LAST, LIVE): answer = slot == LIVE
            else: answer = not u[LAST] or u["ids"][u[LAST] - 1] == SHUT or u[LAST] - max(u[PREV], u[SYS]) < u[LIVE] - u[LAST]
            if answer: u[LAST] = u[LIVE]
        if u: u[LIVE] = 0
        self.cur = None

    def pick(self, ids, most, part, anew=False):
        """most: the tokens that its answer may have -> the talk's number, where the prompt starts"""
        self.clock += 1; n = len(ids); need = min(n + most, self.ctx); self.gone = 0
        turns = [i for i in range(n - 1) if ids[i:i + 2] == USER]
        user = turns[0] if turns else None
        asked = n if not turns else turns[-1] + 2 if part else ids.index(IM_END, turns[-1]) + 1 if IM_END in ids[turns[-1]:] else n
        best, start, slot, c0 = None, 0, None, 0
        for t in self.at:
            if t: t["common"] = common(t["ids"], ids)
        alike = [(common(t["ids"], ids), t["used"], t) for t in self.at if t and not anew]
        state = lambda t, c: max(((t[k] if t[k] <= c and t[k] < n + SAME else 0, i, k) for i, k in enumerate((LIVE, LAST, PREV, SYS))), key=lambda x: (x[0], -x[1]))[::2]
        for c, _, t in alike:
            s, sl = state(t, c)
            if s and (s, c) > (start, c0): best, start, slot, c0 = t, s, sl, c
        top = max([c for c, _, _ in alike], default=0)
        home = [(c, used, t) for c, used, t in alike if c >= min(t["asked"], len(t["ids"])) and (not t["part"] or len(t["ids"]) - c < 1024)]
        c, _, t = max(home, key=lambda x: x[:2]) if home else (0, 0, None)
        if t and state(t, c)[0] == start: best, slot = t, state(t, c)[1]
        elif t and (c < start or start >= len(t["ids"])): t = None            # (the last token of its answer has no rows)
        if t:
            self.park(t, best, slot)
            if slot == LIVE and best is not t: slot = LAST
            if start and best is not t: t[slot], best[slot] = start, 0
        else:
            self.no += 1
            i = self.at.index(None if None in self.at else self.least(self.at)); t = self.at[i]
            if not best or t is not best:
                self.park(t or 0, best, slot)
                if not self.room(need, i, best) and best: i = self.at.index(best); t = best         # (no room beside it)
            if best and t is best: self.rise(t); t["no"] = self.no; self.park(t, best, slot)
            else:
                if slot == LIVE: slot = LAST
                if t: self.give_up(t)
                self.at[i] = t = {"no": self.no, "ids": ids[:start], LAST: 0, PREV: 0, SYS: 0, LIVE: 0, "part": False}
                if start: t[slot], best[slot] = start, 0
        self.room(need, self.at.index(t))
        t["level"], t["used"], t["asked"], self.cur = self.level, self.clock, asked, t
        # main.s: srv_reuse
        live, was, on = t[LIVE], t["part"], False; t[LIVE] = 0; t["part"] = part
        c = common(t["ids"][:max(live, t[LAST], t[PREV], t[SYS])], ids)
        if live and live <= c and live < n:
            at, on = live, True
            if not was: t[PREV] = live
        else:
            at, k = max(((t[k] if t[k] <= c and t[k] < n + SAME else 0), k) for k in (LAST, PREV, SYS))
            on = bool(at) and at in (t[LAST], n)
        for k in (LAST, PREV, SYS): t[k] = t[k] if t[k] <= c else 0
        if on and at not in (live, n) and not (was and t[PREV]): t[PREV], t[LAST] = at, 0
        self.snap = None
        if anew: return t["no"], at
        if user is not None and user >= SNAP and user >= at:
            if user > at: self.snap = (SYS, user); t[SYS] = 0
            else: t[SYS] = user
        if not self.snap and not (was or part or on):
            c = max(c, top)
            if c // 16 * 16 >= SNAP + at and n > c: self.snap = (PREV, c // 16 * 16); t[PREV] = 0
        return t["no"], at

    def done(self, ids, out, stop):
        """stop 4: ids are the prompt's tokens that were run, there is no answer, and it counts as a part of a question"""
        t = self.cur
        if stop == 4: t["part"] = True
        if self.snap and self.snap[1] < len(ids): t[self.snap[0]] = self.snap[1]
        t["ids"], t[LAST], t[LIVE] = ids + out, len(ids), len(ids) + len(out) - (stop not in (0, 4))


first = [int(x) for x in open(os.environ["IDS"]).read().replace(",", " ").split()]
IM_START, USER, NL = first[0], first[:2], first[2]
last = max(i for i, x in enumerate(first) if x == IM_START)
IM_END, HEAD = first[last - 2], first[last - 2:]                    # <|im_end|>\n<|im_start|>assistant\n ..
SHUT = HEAD[6] if len(HEAD) == 7 else None                          # .. <think></think>: Qwen4's, without thinking
words = [x for x in first[3:last - 2] if x not in (IM_START, IM_END)]
cut = sys.argv.index("--")
ref, eng = Engine(sys.argv[1:cut], "ref"), Engine(sys.argv[cut + 1:], "eng")
rnd, bad, saved = random.Random(int(os.environ.get("SEED") or 1)), 0, 0
model, told = Talks(eng.talks, eng.ctx, eng.state), {}
print(f"{eng.talks} talks, {eng.ctx} tokens, a snapshot counts {eng.state}", flush=True)
some = lambda a, b: [rnd.choice(words) for _ in range(rnd.randint(a, b))]
systems = [[IM_START, words[i], NL] + [rnd.choice(words) for _ in range(SNAP + 2 * i)] + [IM_END, NL] for i in range(2)]
paper = some(SNAP + 20, SNAP + 20)
chats = []                                                          # each: the last prompt, its answer, where its last question starts


def ask(what, ids, flags=0, no=None, most=N, stop=False):
    """no: a talk that has the text's beginning; most: tokens of the answer (0: as many as the engine gives); stop: at once"""
    global bad, saved
    keep = None
    if no is not None and rnd.random() < 0.6:
        t = next((t for t in model.at if t and t["no"] == no), None)
        k = common(told[no], ids); k = min(k, len(ids) - 1)
        eng.send(ids[k:], most, flags, (k, no), stop)
        keep = k
        if not t:
            if eng.answer() != 4: bad += 1; print("WRONG: it goes on from a talk that it does not have any more")
            keep = None
    part, anew = bool(flags & PART), bool(flags & FROM0); n = 1 if part else most
    if keep is None: eng.send(ids, n, flags, stop=stop)
    if not part and not stop: ref.send(ids, n, FROM0)
    want_no, want_at = model.pick(ids, n or 8192, part, anew)
    got = eng.answer()
    if isinstance(got, int): sys.exit(f"{what}: refused, error {got}")
    cut = got[4] == 4                           # (its token is no part of the text)
    if cut: ids = ids[:got[6]]
    if stop: ref.send(ids, 1 if cut else max(len(got[0]), 1), FROM0)
    want = got if part else ref.answer()
    if stop: want = (got[0] if cut or got[0] == want[0][:len(got[0])] else want[0],) + want[1:]
    out = [] if cut else got[0]
    model.done(ids, out, got[4]); told[got[3]] = ids + out
    have = [t for t in model.at if t]; hold = len(have), sum(len(t["ids"]) for t in have), sum(map(model.held, have)), model.gone
    ok = got[:2] == want[:2], (got[3], got[2]) == (want_no, want_at), got[5] == hold
    bad += not all(ok); saved += got[2]
    print(f"{what}: {len(ids)} tokens{' read' if cut else ''}, {got[2]} not run, talk {got[3]}" + (f", after {keep} of its own" if keep else "") +
          (f", an answer of {len(out)}, stop {got[4]}" if stop or most != N else "") + ", " +
          ("as it has to be" if all(ok) else "WRONG" + ("" if ok[0] else f" answer {got[:2]} for {want[:2]}") +
           ("" if ok[1] else f" place: talk {want_no}, {want_at} not run") + ("" if ok[2] else f" kept: {got[5]} for {hold}")) +
          f"; {hold[0]} kept, {hold[1]} tokens, {hold[2]} snapshots" + (f", {hold[3]} given up" if hold[3] else ""), flush=True)
    return got


for i in range(RUNS):
    kind = rnd.choice(("new", "new", "paper", "on", "on", "on", "other", "other", "changed", "changed", "short", "typed", "typed new", "again", "again", "anew",
                       "full", "stopped") + ("resent",) * (1 + 3 * SAME)) if chats else "new"
    q = USER + [NL] + (some(3, 8) if rnd.random() < 0.7 else some(20, 30))
    if kind in ("new", "paper", "typed new"):
        sy, head = rnd.choice(systems), HEAD[:-1] if SHUT is not None and rnd.random() < 0.5 else HEAD       # (thinking)
        ids = sy + (USER + [NL] + paper + some(2, 5) if kind == "paper" else q) + head
        c = {"at": len(sy), "no": None, "head": head, "first": ids}; chats.append(c)
    elif kind == "again":
        c = rnd.choice(chats[-6:]); ids = c["first"]
        c = {"at": max(i for i in range(len(ids) - 1) if ids[i:i + 2] == USER), "no": None, "head": c["head"], "first": ids}; chats.append(c)
    elif kind == "full":
        ids = rnd.choice(systems) + USER + [NL]; ids += some(1, 1) * (eng.ctx - len(ids) - len(HEAD) - rnd.randint(2, 6)) + HEAD
        ask("an answer until the cache is full", ids, most=0)
        continue
    elif kind == "resent":
        c = rnd.choice(chats[-6:])
        if len(c["ids"]) < eng.ctx - 9: c["out"], _, _, c["no"] = ask("the last prompt once more", c["ids"], 0, c["no"], rnd.choice((1, N, 9)))[:4]
        continue
    elif kind == "anew":
        c = rnd.choice(chats[-6:]); ids = c["ids"] + c["out"]
        if len(ids) < eng.ctx - N: ask("a text from its beginning", ids, FROM0)
        continue
    else:
        c = rnd.choice(chats[-6:]); old, head = c["ids"], c["head"]
        if kind == "changed": ids = old[:c["at"]] + q + head
        else:
            body = {"short": old[:-2] + c["out"][1:], "other": old + some(2, 6)}.get(kind, old + c["out"])
            c["at"] = len(body) + 2; ids = body + [IM_END, NL] + q + head
        if len(ids) >= eng.ctx - N: chats.remove(c); continue
    if kind == "stopped": c["no"] = ask("stopped at once", ids, 0, c["no"], stop=True)[3]
    if kind.startswith("typed"):
        for k in sorted(rnd.sample(range(c["at"] + 1, c["at"] + len(q)), 2)): c["no"] = ask("a part", ids[:k], PART, c["no"])[3]
    got = ask({"new": "a new chat", "paper": "about the paper", "on": "a chat goes on", "changed": "another last question",
               "short": "a shorter answer", "other": "without the answer's thoughts", "again": "the first question again", "typed": "the question typed",
               "typed new": "a new chat typed", "stopped": "sent once more"}[kind], ids, 0, c["no"])
    c["ids"], c["out"], c["no"] = ids, got[0], got[3]
rc = ref.end(), eng.end()
print(f"wrong: {bad}, talks: {model.no}, tokens not run: {saved}, exit codes:", *rc)
sys.exit(1 if bad or any(rc) else 0)
