#!/usr/bin/env python3
"""serve_check.py [serve.py]: clients that leave scripts/serve.py in the middle of an answer do not shift the answers
of the others. The engine is a stand-in (this file, run by serve.py), whose tokens carry the mark of their request.

Each way of leaving is followed by three requests of others, at once or when the engine has long been done: each has to
get its own answer, all of it. The ways: the connection reset (RST) or closed (FIN) before the first token, in the middle
of the answer, while waiting for another's turn; with a stream and without; in a chat that goes on (the engine's KEEP
flag). Then many clients at once, a third of which leave. A long answer has to end soon after its client has left, also
where nothing is written to it for long (no stream, a call of a tool), and when the client stays connected and takes
nothing (as one that has lost its network). Who leaves while a long text is read stops that too; an engine that has to
read such a text to its end takes its time for it, and the others get their answers after that. Then an engine that does
not end an answer nobody wants: the server has to give up, not to go on; but when the kernel's log (a stand-in too) has
a line of the NPU's driver from after the engine's start, or cannot be read, that engine must not be killed, and the
server stays and says so. Last, how a request's tokens are to be drawn
("temperature" and its neighbours): the engine gets these settings with every request, and a wrong one is refused. And an
engine that keeps several conversations (--talks): each goes on in its own, one that the engine has given up is sent whole,
and a question that is being typed takes no place from the others' chats. And a server that is asked to end, as a service
manager does it, with a signal to every process at once: the engine hears none of it, ends the answer or the text that it
is at and leaves when its input closes; the server waits for that, whoever had an answer gets the end of it, and who had
none yet is told."""
import concurrent.futures
import http.client, json, os, random, re, select, signal, socket, struct, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
READY, END, ERROR = 0xFFFFFFFC, 0xFFFFFFFF, 0xFFFFFFFE
KEEP, DRAW, TALK = 1 << 13, 1 << 17, 1 << 19
ROW, SNAP = 24000, 60 << 20         # the bytes of a token of a chat, and of a snapshot (here every chat has one)
PROMPT_S, TOKEN_S, TOKENS = 0.12, 0.01, 12
LONG = {b"long": (400, b" word"), b"call": (400, b" word"), b"flood": (30000, b" " + b"word" * 256)}
READ_S = 30                         # of a prompt whose mark begins with "read", unless the engine is stopped on the way
SOLID_S = 3                         # with "solid", whatever comes (as models of v1 to v5 read it)
CALL = b"<tool_call>\n<function=f>\n<parameter=a>\n"
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}]


def engine():
    """The stand-in: `asm-llm --serve` as serve.py sees it (main.s: .Lsrv_loop, srv_stopped). An answer is TOKENS times " mark", its prompt takes PROMPT_S.
    The mark is the last [...] of the text; LONG: the marks with longer answers (call: in a call). With "alone" it gives up
    its other talks. A byte is a token. FAKE_LOG: a line for every request, with the number of tokens it sent."""
    i, o, log = sys.stdin.buffer.raw, sys.stdout.buffer, open(os.environ["FAKE_LOG"], "a", buffering=1)

    def take(n):
        b = b""
        while len(b) < n:
            c = i.read(n - len(b))
            if not c:
                log.write("left by itself\n")
                sys.exit(0)
            b += c
        return b
    talks = int(sys.argv[sys.argv.index("--talks") + 1]) if "--talks" in sys.argv else 1
    if "FAKE_OLD" in os.environ:
        o.write(struct.pack("<6I", READY + 1, 248320, 2048, 0, 0, talks << 16 | 19 << 8 | 4)); o.flush()
    else:
        o.write(struct.pack("<8I", READY, 248320, 2048, int("FAKE_NPU" in os.environ), 0, talks << 16 | 23 << 8 | 4, ROW, SNAP)); o.flush()
    had, no = {}, 0             # the tokens of its talks by their numbers, the one used last at the end; the last number
    while True:
        while take(1) != b"R":      # (a stop that came after the end of its answer)
            pass
        if take(3) != b"EQ1":
            sys.exit(1)             # out of step with the client
        n, limit, flags = struct.unpack("<III", take(12))
        draw = take(32) if flags & DRAW else b""
        text, kept = take(n), 0
        if flags & KEEP:
            kept, talk = struct.unpack("<II", text[:8])
            text = text[8:]
            if not flags & TALK or kept > had.get(talk, 0):
                o.write(struct.pack("<IIII", ERROR, 4, 0, 0)); o.flush()
                continue
        else:
            no += 1; talk = no
        mark = (re.findall(rb"\[([a-z0-9-]+)\]", text) or [b"none"])[-1]
        sent, why, ran = 0, 0, kept + len(text)
        count, word = LONG.get(mark.split(b"-")[0], (TOKENS, b" " + mark))
        if not mark.startswith(b"read"):
            time.sleep(SOLID_S if mark.startswith(b"solid") else PROMPT_S)
        elif select.select([i], [], [], READ_S)[0]:
            count, why, ran = 1, 4, 5   # (its first 5 tokens; the byte is read after the end, as with one token at most)
        while sent < min(limit or count, count):
            if why == 0 and select.select([i], [], [], 0)[0] and not mark.startswith(b"deaf"):
                take(1)             # (any byte is a stop)
                why = 3
                break
            b = CALL if mark.startswith(b"call") and not sent else word
            o.write(struct.pack("<II", 1000 + sent, len(b)) + b); o.flush()
            sent += 1
            if not mark.startswith(b"flood"):
                time.sleep(TOKEN_S if not (mark.startswith(b"deaf") and sent > 2) else 3600)
        had.pop(talk, 0); had[talk] = ran + sent
        gone = len(had) - 1 if mark.startswith(b"alone") else int(len(had) > talks)
        for k in list(had)[:gone]:
            del had[k]
        why |= 1234 << 8 if mark.startswith(b"rest") else 0         # (the ms of its rests)
        o.write(struct.pack("<IIIIQQ6I", END, why, ran, sent, 10 ** 8, 10 ** 8, talk << 8, 0, len(had), sum(had.values()), len(had), gone)); o.flush()
        log.write("%s %d %s %s %d\n" % (mark.decode(), sent, "keep" if flags & KEEP else "whole", draw.hex() or "none", talk))


JOURNAL = ["-k", "--no-pager", "-b", "-o", "short-monotonic"]     # what the server asks journalctl for


def at_once(f, cases):
    """f of every case, eight at a time."""
    with concurrent.futures.ThreadPoolExecutor(8) as p:
        list(p.map(f, cases))


class Server:
    def __init__(self, serve, left_s=None, client_s=None, args=(), old=False, kernel=None, unread=False, limbo=False):
        self.dir = tempfile.TemporaryDirectory()
        d = self.dir.name
        with open(d + "/model", "wb") as f:
            f.write(struct.pack("<4sI", b"ASML", 7))
        with open(d + "/engine", "w") as f:
            f.write("#!/bin/sh\nexec %s %s engine \"$@\"\n" % (sys.executable, os.path.abspath(__file__)))
        os.chmod(d + "/engine", 0o755)
        s = socket.socket(); s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]; s.close()
        self.log, self.err = d + "/log", open(d + "/err", "w+")
        path = os.environ["PATH"]
        if kernel is not None:          # an engine with the NPU, and what journalctl says then
            with open(d + "/journalctl", "w") as f:             # (lines: a time from now on, or one since the start)
                f.write("#!%s\nimport sys, time\nassert sys.argv[1:] == %r, sys.argv\nfor t, x in %r:\n" % (sys.executable, JOURNAL, kernel) +
                        "    print('[%12.6f] board kernel: %s' % (t or time.monotonic(), x) if t is not None else x)\n")
                if unread:
                    f.write("print('Hint: no rights', file=sys.stderr)\n")
            os.chmod(d + "/journalctl", 0o755)
            path = d + ":" + path
        code = "import sys; sys.argv[0] = %r; sys.path.insert(0, %r); import serve\n" % (serve, os.path.dirname(serve))
        if left_s:
            code += "serve.LEFT_S = %r\n" % left_s
        if limbo:                       # a thread that is just being started: Python lists it already
            code += "import threading; t = threading.Thread(); threading._limbo[t] = t; assert t in threading.enumerate()\n"
        if client_s:
            code += "if serve.Handler.timeout: serve.Handler.timeout = %r\n" % client_s    # (none: the test finds that)
        self.p = subprocess.Popen([sys.executable, "-c", code + "serve.main()", "--engine", d + "/engine", "--model",
                                   d + "/model", "--port", str(self.port), *args], stderr=self.err, cwd=os.path.dirname(serve),
                                  env=dict(os.environ, FAKE_LOG=self.log, PYTHONDONTWRITEBYTECODE="1", PATH=path, **({"FAKE_OLD": "1"} if old else {}),
                                           **({"FAKE_NPU": "1"} if kernel is not None else {})))
        if old:
            return
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.port), 1).close()
                return
            except OSError:
                time.sleep(0.05)
        sys.exit("serve_check: the server has not started")

    @staticmethod
    def said(turns, text):
        return [t for q, a in turns for t in ({"role": "user", "content": q}, {"role": "assistant", "content": a})] + [{"role": "user", "content": text}]

    def body(self, mark, stream, turns=()):
        return json.dumps(dict({"messages": self.said(turns, "[%s]" % mark), "stream": stream},
                               **({"tools": TOOLS} if mark.startswith("call") else {}))).encode()

    def ask(self, *a, **k):
        """answer(), or what went wrong."""
        try:
            return self.answer(*a, **k)
        except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
            return "no answer: %r" % e

    def answer(self, mark, stream=True, turns=(), who="127.0.0.1"):
        """The whole answer to a question with this mark (who: the client's address, and after a / its "user")."""
        at, _, user = who.partition("/")
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30, source_address=(at, 0))
        c.request("POST", "/v1/chat/completions", json.dumps(dict(json.loads(self.body(mark, stream, turns)), user=user)),
                  {"Content-Type": "application/json"})
        b = c.getresponse().read().decode()
        c.close()
        if not stream:
            return json.loads(b)["choices"][0]["message"]["content"]
        return "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "") for l in b.split("\n")
                       if l.startswith("data: {"))

    def end_of(self, mark, stream):
        """How a question with this mark went: the status, the number of words that came (of a call: with its head), and why
        it ended, or what the refusal says."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        try:
            c.request("POST", "/v1/chat/completions", self.body(mark, stream), {"Content-Type": "application/json"})
            r = c.getresponse()
            b = r.read().decode()
        except (OSError, http.client.HTTPException) as e:
            return "broken off", 0, repr(e)
        finally:
            c.close()
        if r.status != 200:
            return r.status, 0, json.loads(b)["error"]["message"]
        parts = [json.loads(l[6:])["choices"][0] for l in b.split("\n") if l.startswith("data: {")] if stream else json.loads(b)["choices"]
        text = "".join((p.get("delta") or p.get("message") or {}).get("content") or "" for p in parts)
        return 200, text.count("word") + text.count("<tool_call>"), parts[-1]["finish_reason"]

    def settings(self, mark, **fields):
        """What the engine got with a request of these fields (temperature, top-p, min-p, top-k, two penalties, seed), or
        the status of a refusal."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request("POST", "/v1/chat/completions", json.dumps(dict(json.loads(self.body(mark, False)), **fields)),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        r.read()
        c.close()
        if r.status != 200:
            return r.status
        for _ in range(100):        # (the stand-in writes its line after the answer's end)
            line = [x.split()[3] for x in open(self.log) if x.startswith(mark + " ")]
            if line:
                return struct.unpack("<fffIffQ", bytes.fromhex(line[0])) if line[0] != "none" else "none"
            time.sleep(0.02)

    def types(self, text, turns, who):
        """Whether a question that is being typed by this one was read ("busy": it was not)."""
        at, _, user = who.partition("/")
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30, source_address=(at, 0))
        c.request("POST", "/v1/chat/completions", json.dumps({"typing": True, "user": user, "messages": self.said(turns, text)}),
                  {"Content-Type": "application/json"})
        told = json.loads(c.getresponse().read())
        c.close()
        return "busy" if told.get("busy") else told.get("read", 0) > 0

    def where(self, mark):
        """How the engine got the question with this mark: "keep" or "whole", and its talk's number."""
        for _ in range(100):        # (the stand-in writes its line after the answer's end)
            line = [l.split() for l in open(self.log) if l.startswith(mark + " ")]
            if line:
                return line[-1][2], int(line[-1][4])
            time.sleep(0.02)

    def leave(self, mark, how, after, stream=True, turns=()):
        """Asks and leaves after so many seconds: how = "rst" or "fin" ("stay": it does not, but takes nothing either)."""
        try:
            s = socket.create_connection(("127.0.0.1", self.port), 5)
        except OSError:
            return                  # (the server has ended: ask() will tell)
        b = self.body(mark, stream, turns)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
        time.sleep(after)
        if how == "stay":
            return s
        if how == "rst":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        s.close()

    def close(self):
        self.p.send_signal(signal.SIGINT)
        try:
            self.p.wait(5)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.dir.cleanup()


def main():
    serve = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "../scripts/serve.py"))
    bad = []

    def right(what, mark, got):
        want = (" " + mark) * TOKENS
        if got.strip() != want.strip():
            bad.append("%s: %r in place of %d times %r" % (what, got[:60], TOKENS, mark))

    s = Server(serve)
    n = 0
    ways = [(pause, stream, how, when, after) for pause in (0.4, 0) for stream in (True, False) for how in ("rst", "fin")
            for when, after in (("before the first token", 0.03), ("in the middle", PROMPT_S + 5 * TOKEN_S))]
    for pause, stream, how, when, after in ways:
        n += 1
        if s.p.poll() is not None:
            bad.append("the server has ended")
            s.close()
            s = Server(serve)
        s.leave("left-%d" % n, how, after, stream)
        time.sleep(pause)
        for k in range(3):
            m = "after-%d-%d" % (n, k)
            right("%s %s, stream %s, the next after %.1f s, request %d" % (how, when, stream, pause, k + 1), m, s.ask(m, k != 1))
    # while it waits for its turn: it is not run at all
    for how in ("rst", "fin"):
        t = threading.Thread(target=lambda: right("the one before", "first-" + how, s.ask("first-" + how)))
        t.start(); time.sleep(0.04)
        s.leave("queued-" + how, how, 0.03)
        right("after one that left the queue", "next-" + how, s.ask("next-" + how)); t.join()
        if "queued-" + how in open(s.log).read():
            bad.append("%s in the queue: it was run all the same" % how)
    # a chat that goes on after one that left it: with its whole answer, and with the part that the client had
    a = s.ask("chat-a")
    s.leave("chat-b", "rst", 0.03, True, [("[chat-a]", a)])
    right("the chat again", "chat-c", s.ask("chat-c", True, [("[chat-a]", a)]))
    s.leave("chat-d", "fin", PROMPT_S + 5 * TOKEN_S, True, [("[chat-a]", a)])
    right("the chat with a part of an answer", "chat-e", s.ask("chat-e", True, [("[chat-a]", a), ("[chat-d]", " chat-d chat-d")]))
    # the engine's rests, when it made some (--rest)
    for m, want in (("rest", (1234, "stop")), ("work", (None, "stop"))):
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30)
        c.request("POST", "/v1/chat/completions", s.body(m, False), {"Content-Type": "application/json"})
        d = json.loads(c.getresponse().read()); c.close()
        got = d.get("timings", {}).get("rested_ms"), d["choices"][0]["finish_reason"]
        if got != want:
            bad.append("%s: rests and finish reason %r, not %r" % (m, got, want))
    # many at once
    random.seed(1)

    def client(k):
        for j in range(4):
            m = "many-%d-%d" % (k, j)
            if random.random() < 0.35:
                s.leave("x" + m, random.choice(("rst", "fin")), random.random() * 0.4, random.random() < 0.7)
            else:
                right("many at once", m, s.ask(m, random.random() < 0.7))
    ts = [threading.Thread(target=client, args=(k,)) for k in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    s.close()
    # a long answer that nobody takes any more
    s = Server(serve, client_s=1)
    for n, (what, stream, how) in enumerate((w, t, h) for w, t in (("long", True), ("long", False), ("call", True), ("call", False))
                                            for h in ("rst", "fin")):
        m = "%s-%d" % (what, n)
        s.leave(m, how, PROMPT_S + 30 * TOKEN_S, stream)
        right("after a %s answer left, stream %s" % (what, stream), "then-%d" % n, s.ask("then-%d" % n))
        sent = [int(l.split()[1]) for l in open(s.log) if l.startswith(m + " ")]
        if not sent or sent[0] > 200:
            bad.append("%s, stream %s, a %s answer: the engine went on, %r tokens of %d" % (how, stream, what, sent, LONG[b"long"][0]))
    # a long text whose reader is gone; the chat with it goes on later: nothing is known of where its tokens lie
    for n, (stream, how) in enumerate((t, h) for t in (True, False) for h in ("rst", "fin")):
        t = time.time()
        s.leave("read-%d" % n, how, 0.2, stream)
        right("after a text that nobody waits for, stream %s, %s" % (stream, how), "past-%d" % n, s.ask("past-%d" % n, True, [("[read-%d]" % n, "so")]))
        if time.time() - t > 5:
            bad.append("%s while a text is read, stream %s: the next waited for %.0f s" % (how, stream, time.time() - t))
        if [l.split()[2] for l in open(s.log) if l.startswith("past-%d " % n)] != ["whole"]:
            bad.append("after a text that was not read to its end: %r" % open(s.log).read()[-200:])
    t, c = time.time(), s.leave("flood-1", "stay", PROMPT_S + 0.5)
    right("after one that takes nothing", "dry", s.ask("dry"))
    if time.time() - t > 15:
        bad.append("one that takes nothing: the next waited for %.0f s" % (time.time() - t))
    c.close()
    s.close()
    # an engine that reads a text longer than the server waits for one that does not stop: the others get their answers
    s = Server(serve, left_s=1)
    s.leave("solid-1", "rst", 0.1)
    ts = [threading.Thread(target=lambda m=m: right("after a text that is read to its end", m, s.ask(m))) for m in ("wait-1", "wait-2")]
    [t.start() for t in ts]; [t.join() for t in ts]
    # one that is deaf: the server ends, nobody gets the rest of that answer
    s.leave("deaf-1", "rst", 0.03)
    got = s.ask("after-deaf")
    if not got.startswith("no answer"):
        bad.append("a deaf engine: an answer all the same, %r" % got[:60])
    if s.p.poll() is None:
        time.sleep(0.5)
        if s.p.poll() is None:
            bad.append("a deaf engine: the server goes on")
    s.close()
    # the same with the NPU: killed only when its driver has said nothing unusual
    usual = [(0, x) for x in (
        "mali fb000000.gpu: Loading Mali firmware 0x1010000", "RKNPU: switch iommu domain from 0 to 1", "eth0: link up",
        "mali fb000000.gpu: CSF_SCHED_PROTM_PROGRESS_TIMEOUT is capped from 8738ms to 4500ms",
        "mali fb000000.gpu: Clearing BASE_MEM_UNCACHED_GPU flag to avoid MMA violation",
        "mali fb000000.gpu: GPU activity takes longer than time interval: 130085970 ns > 106503250 ns")]
    fault = [(0, "RKNPU: job timeout")]
    def deaf(case):
        what, kernel, stays = case
        s = Server(serve, left_s=1, kernel=kernel or [], unread=kernel is None)
        s.leave("deaf-2", "rst", 0.03)
        got = s.ask("after-deaf")
        e = [int(x) for x in subprocess.run(["pgrep", "-P", str(s.p.pid)], capture_output=True, text=True).stdout.split()]
        time.sleep(0.5)
        if not stays and not got.startswith("no answer") or stays and got:
            bad.append("a deaf engine, %s: %r" % (what, got[:90]))
        if (s.p.poll() is None) != stays or stays != bool(e):
            bad.append("a deaf engine, %s: the server %s, its engine %s" % (what, s.p.poll(), e))
        if stays:
            c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=5)
            for ask in ("GET", "/health"), ("POST", "/v1/chat/completions", s.body("told", True), {"Content-Type": "application/json"}):
                c.request(*ask)
                r = c.getresponse()
                told = r.read().decode()
                if r.status != 503 or "is not killed" not in told:
                    bad.append("a deaf engine, %s: %s %d, %r" % (what, ask[1], r.status, told[:90]))
                c.close()
            [os.kill(x, signal.SIGKILL) for x in e]         # (this test's own stand-in)
        s.close()
    at_once(deaf, (
        ("usual lines", usual, False), ("a line of a fault", usual + fault, True),
        ("a fault before its start", [(0.5, "RKNPU: job timeout"), (None, "  and more of it: mali")] + usual, False),
        ("a fault before its start and one after", [(0.5, "RKNPU: job timeout")] + usual + fault, True),
        ("no lines", [(None, "-- No entries --")], False), ("an empty log", [], False),
        ("lines without a time", [(None, "RKNPU: job timeout")], True),
        ("a log that cannot be read", None, True)))
    # how the tokens are drawn
    f = lambda *v: struct.unpack("<fffIffQ", struct.pack("<fffIffQ", *v))
    s = Server(serve)
    for n, (fields, want) in enumerate((
            ({}, f(0, .95, 0, 20, 0, 0, 0)), ({"temperature": 0, "seed": 3}, f(0, .95, 0, 20, 0, 0, 3)),
            (dict(temperature=.7, top_p=.8, top_k=5, min_p=.1, seed=7, presence_penalty=1, frequency_penalty=-.5), f(.7, .8, .1, 5, 1, -.5, 7)),
            (dict(temperature=1, top_p=None, top_k=-1, min_p=None, seed=-1), f(1, .95, 0, 0, 0, 0, (1 << 64) - 1)),
            ({"temperature": "1"}, 400), ({"temperature": -1}, 400), ({"temperature": True}, 400), ({"temperature": float("nan")}, 400),
            ({"top_p": 2}, 400), ({"top_k": 1.5}, 400), ({"seed": 1.5}, 400), ({"presence_penalty": 3}, 400))):
        got = s.settings("draw-%d" % n, **fields)
        if got != want:
            bad.append("the settings of %r: %r in place of %r" % (fields, got, want))
    s.close()
    s = Server(serve, args=("--temp", "0.5", "--top-k", "3"))
    a, b, c = s.settings("own-1"), s.settings("own-2"), s.settings("own-3", temperature=0)
    if a[:6] != f(.5, .95, 0, 3, 0, 0, 0)[:6] or a[:6] != b[:6] or a[6] == b[6] or c[0] != 0:
        bad.append("the server's own settings: %r, %r, at temperature 0 %r" % (a, b, c))
    s.close()
    # several conversations that take turns
    for places in (3, 2, 1):
        s = Server(serve, args=("--talks", str(places)))
        said, at = {k: [] for k in "abc"}, {}
        for turn in range(3):
            for k in "abc":
                m = "talk-%s-%d" % (k, turn)
                got = s.ask(m, True, said[k])
                right("%d places, chats that take turns" % places, m, got)
                said[k].append(("[%s]" % m, got))
                want = ("keep", at[k]) if turn and places == 3 else "whole"
                now = s.where(m)
                if now != want and now[0] != want:
                    bad.append("%d places, %s: %r in place of %r" % (places, m, now, want))
                at[k] = now[1]
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=30)
        c.request("GET", "/health")
        got = json.loads(c.getresponse().read())["kept"]; c.close()
        s.err.seek(0)
        said, n = s.err.read(), min(places, 3)
        if got["talks"] != n or got["mib"] != (got["tokens"] * ROW + n * SNAP) >> 20 or not got["tokens"]:
            bad.append("%d places, what is kept after nine questions: %r" % (places, got))
        if ("%d chats kept: %d tokens, %d MiB" % (n, got["tokens"], got["mib"]) in said) != (places > 1) or (" given up for this one" in said) != (places == 2):
            bad.append("%d places, the log on what is kept: %r" % (places, said[-300:]))
        s.close()
    # a question that is being typed, beside the chats of others
    for a, b, c in (("127.0.0.2", "127.0.0.3", "127.0.0.4"), ("127.0.0.2/a", "127.0.0.2/b", "127.0.0.2/c")):
        s = Server(serve, args=("--talks", "2"))
        got = s.answer("typed-a", False, (), a)
        told = [s.types("[typed-x] one two", [], b), s.types("[typed-y] one two", [], c), s.types("[typed-z] one two", [], a)]
        if told != [True, "busy", True]:
            bad.append("typed beside the chats of others in 2 places: %r" % told)
        right("the chat of another one", "typed-b", s.ask("typed-b", True, [("[typed-a]", got)], a))
        s.close()
    a, b = "127.0.0.2", "127.0.0.3"
    long = lambda n: [("word " * n, "fine")]
    s = Server(serve, args=("--talks", "3"))                # its own chat, which the engine has given up for a's
    mine = long(1200) + [("[typed-d]", s.answer("typed-d", True, long(1200), b))]
    s.answer("alone-d", True, long(400), a)
    told = [s.types("[typed-e] one two", mine, b), s.types("[typed-e] one two three", mine, b)]
    if told != [False, "busy"] or "typed-e" in open(s.log).read():
        bad.append("typed in a chat that is gone, without room for all of it: %r" % told)
    s.close()
    s = Server(serve, args=("--talks", "2"))                # a's chat is not among the last two that were used
    s.answer("typed-f", True, long(400), a); s.answer("typed-g", True, (), b); s.answer("typed-h", True, (), b)
    told = s.types("one two", long(600), b)
    if told != "busy":
        bad.append("typed without room beside an older chat of another one: %r" % told)
    s.close()
    s = Server(serve, args=("--talks", "2"))                # signs of more than a token
    s.answer("typed-i", True, long(790), a)
    told = [s.types("\U0001f600" * 190 + " one", [], b), s.types("\u0436" * 190 + " one", [], b)]
    if told != ["busy", True]:
        bad.append("typed signs, room for five hundred tokens: %r" % told)
    s.close()
    # the server is asked to end just when somebody connects: that one is taken whole, or not at all
    def knock(n):
        s = Server(serve)
        c = [socket.create_connection(("127.0.0.1", s.port), 5) for _ in range(3)]
        time.sleep(n % 8 / 5000)
        s.p.terminate()
        try:
            rc = s.p.wait(15)
        except subprocess.TimeoutExpired:
            rc = "none"
            s.p.kill()
        [x.close() for x in c]
        s.err.seek(0)
        said = s.err.read()
        if rc != 0 or "rror" in said:
            bad.append("asked to end while somebody connects: exit code %r, %r" % (rc, said[-100:]))
        s.dir.cleanup()
    at_once(knock, range(24))
    # the server is asked to end: at rest, in the middle of an answer (while another one waits), while a text is read to its end
    for mark, stream, sig in ((None, True, signal.SIGTERM), (None, False, signal.SIGTERM), ("long-1", True, signal.SIGTERM), ("long-2", False, signal.SIGINT),
                              ("call-3", True, signal.SIGTERM), ("solid-4", True, signal.SIGTERM), ("solid-5", False, signal.SIGTERM)):
        s, got, ts = Server(serve, limbo=not mark and not stream), {}, []
        if mark:
            ts = [threading.Thread(target=lambda m=m, t=t: got.update({m: s.end_of(m, t)})) for m, t in ((mark, stream), ("queued", True))]
            ts[0].start(); time.sleep(PROMPT_S + 5 * TOKEN_S); ts[1].start(); time.sleep(0.1)
        with open("/proc/%d/task/%d/children" % (s.p.pid, s.p.pid)) as f:
            engines = f.read().split()
        t = time.time()
        for pid in engines + [s.p.pid]:             # (the engine first)
            os.kill(int(pid), sig)
        try:
            rc = s.p.wait(15)
        except subprocess.TimeoutExpired:
            rc = "none"
        t = time.time() - t
        [x.join() for x in ts]
        with open(s.log) as f:
            log = f.read().splitlines()
        s.err.seek(0)
        said = s.err.read()
        s.p.kill(); s.p.wait(); s.dir.cleanup()
        if len(engines) != 1 or rc != 0 or log[-1:] != ["left by itself"] or "rror" in said or t > SOLID_S + 3:
            bad.append("asked to end, %s: engines %r, exit code %r after %.1f s, the engine's log %r, %r" % (mark, engines, rc, t, log[-2:], said[-300:]))
        if mark:
            ran = [int(l.split()[1]) for l in log if l.startswith(mark + " ")]
            whole = LONG.get(mark[:4].encode(), (0,))[0]
            want = (200, ran[0], "length") if whole and ran else (503, 0, "the server ends")
            if len(ran) != 1 or bool(ran[0]) != bool(whole) or ran[0] > whole // 2 or got[mark] != want or got["queued"] != (503, 0, "the server ends"):
                bad.append("asked to end in %s: the engine sent %r tokens; %r to the one, %r to the next" % (mark, ran, got[mark], got["queued"]))
    # an engine that does not know the flags of its requests
    s = Server(serve, old=True)
    try:
        rc = s.p.wait(20)
    except subprocess.TimeoutExpired:
        rc = None
        s.p.kill()
    s.err.seek(0)
    said = s.err.read()
    if rc != 1 or "older" not in said or "Traceback" in said:
        bad.append("an engine older than the server: exit code %r, %r" % (rc, said[-200:]))
    print("\n".join(bad[:40]) if bad else "serve_check: every answer went to the one who had asked, and as asked")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    engine() if sys.argv[1:2] == ["engine"] else main()
