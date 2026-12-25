#!/usr/bin/env python3
"""serve_docs.py [serve.py]: the documents of scripts/serve.py (--docs), over HTTP. The engine is a stand-in (this file, run by
serve.py): a byte is a token, a talk's states are after its text's document and after all of it, reading takes its time and is stopped
between two parts, and a file has what the engine's own would have for the server: aarch64/tkfile.s, whose real files
tests/serve_files.py looks into. As in the engine, a file whose front is right and whose data is not is only found out when it is
loaded, into a talk of its own, of which nothing stays; and the talk used least recently is given up for a new one.

Who may ask at all; a document that is read once, a chat that begins with it from memory and, after a restart, from its file; the
longest of two; one that is sent again, with another name or without; files that the engine does not take (another model), which
are written anew after the chat; files that are nobody's; the limits; a chat that comes while a document is read, a client that
leaves meanwhile, two that send the same or one of their own; what is wrong with a request, and who is let through by none: proxies,
pages in a browser, a request inside another one's body; and --cool: a long text in parts, none of which begins before the board
(a file of this test) has cooled down, a damaged file, an engine with one talk, one whose parts lead nowhere, a question that is
typed; and a server that is asked to end meanwhile."""
import atexit, contextlib, http.client, json, os, re, select, shutil, signal, socket, stat, struct, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
READY, END, ERROR = 0xFFFFFFFC, 0xFFFFFFFF, 0xFFFFFFFE
KEEP, DRAW, PART, TALK, FILE, SAVE, ONE = 1 << 13, 1 << 17, 1 << 18, 1 << 19, 1 << 20, 1 << 21, 1 << 22
ROW, SNAP = 24000, 60 << 20
PIECE, PIECE_S = 1000, 0.1          # the tokens of a part of a prompt, and how long it is read
TOKENS = 5                          # of an answer


def engine():
    """The stand-in. FAKE_LOG: a line for every request: what it was, its tokens, those from memory or a file, what became of the file,
    whether it was cut, how hot it was before, the temperature of drawing; FAKE_IDENT: the model that its files are of;
    FAKE_SAVE: the error code of every SAVE; FAKE_TOKENS: how many its error frames name; FAKE_SMALL: says that a token and a state take a byte each, and reads in no time; FAKE_ZONE: the file with the temperature, 80 degrees after every text that is read;
    FAKE_STUCK: nothing stays of a part of a text"""
    i, o, log = sys.stdin.buffer.raw, sys.stdout.buffer, open(os.environ["FAKE_LOG"], "a", buffering=1)
    ident, talks = int(os.environ.get("FAKE_IDENT") or 1), int(sys.argv[sys.argv.index("--talks") + 1]) if "--talks" in sys.argv else 1

    def take(n):
        b = b""
        while len(b) < n:
            c = i.read(n - len(b))
            if not c:
                sys.exit(0)
            b += c
        return b
    row, snap, piece_s = (1, 1, 0) if "FAKE_SMALL" in os.environ else (ROW, SNAP, PIECE_S)
    o.write(struct.pack("<8I", READY, 248320, 65536, 0, 0, talks << 16 | 23 << 8 | 4, row, snap)); o.flush()
    zone = os.environ.get("FAKE_ZONE")
    had, no = {}, 0                 # number: [its text, the lengths that it has states after]; the one used last at the end
    while True:
        while take(1) != b"R":
            pass
        assert take(3) == b"EQ1"
        n, limit, flags = struct.unpack("<III", take(12))
        warm = struct.unpack("<f", take(32)[:4])[0] if flags & DRAW else 0
        text, path, did, kept, talk, most, heat = take(n), None, 0, 0, 0, 0, int(open(zone).read()) // 1000 if zone else 0
        if n > 1 << 20:
            o.write(struct.pack("<4I", ERROR, 3, 0, 0)); o.flush(); log.write("too long\n")
            continue
        if flags & FILE:
            k, = struct.unpack("<I", text[:4]); path, text = text[4:4 + k], text[4 + k:]
            assert path[-1] == 0; path = os.fsdecode(path[:-1])
        if flags & ONE:
            most, = struct.unpack("<I", text[:4]); text = text[4:]
        if flags & SAVE:
            code = int(os.environ.get("FAKE_SAVE") or 0) or 0 if any(t[:len(text)] == text and len(text) in s for t, s in had.values()) else 4
            data = struct.pack("<8s5Q", b"ASMTALK1", ident, len(text), 0, 1, 0) + b"\0" * 976 + b"\0" * 3072 + text + b"data"
            if not code and limit and len(data) > limit << 20: code = 7
            if not code:
                assert os.path.getsize(path) == 0
                open(path, "r+b").write(data)
            log.write(f"save {len(text)} {code}\n")
            o.write(struct.pack("<4I", ERROR, code, int(os.environ.get("FAKE_TOKENS") or len(text)), 0) if code else struct.pack("<IIIIQQ6I", END, 5, len(text), 0, 10**6, 0, 0, len(text), 0, 0, 0, 0)); o.flush()
            continue
        if flags & KEEP:
            kept, talk = struct.unpack("<II", text[:8]); text = text[8:]
            if talk not in had or kept > len(had[talk][0]):
                o.write(struct.pack("<4I", ERROR, 4, 0, 0)); o.flush(); log.write("gone\n")
                continue
            text = had[talk][0][:kept] + text
        else:
            best = [(max([k for k in s if k <= len(text) and t[:k] == text[:k]] or [0]), x) for x, (t, s) in had.items()]
            kept, talk = max(best or [(0, 0)])
            if path:
                did = 3
                try:
                    b = open(path, "rb").read(); magic, idn, k = struct.unpack("<8sQQ", b[:24])
                    if magic == b"ASMTALK1" and idn == ident and k < len(text):
                        if k <= kept: did = 2
                        elif text[:k] == b[4096:4096 + k]: did, kept, talk = (1, k, 0) if b[4096 + k:] == b"data" else (3, 0, 0)
                except (OSError, struct.error):
                    pass
            if not talk or not had[talk][0] == text[:len(had[talk][0])]:
                no += 1; talk = no
        ran, why = kept, 0
        to = kept + most if most and len(text) - kept > most + most // 8 else len(text)
        while ran < len(text) and not why:                          # (at least one part, and the last one is not stopped)
            ran = min(ran + PIECE, to); time.sleep(piece_s)
            if ran < len(text) and select.select([i], [], [], 0)[0]: take(1); why = 4
            if ran == to < len(text): why = 4
        if zone and ran > kept: heated(zone, 80)
        first = text.find(b"<|im_start|>user")
        states = {ran} | ({first} if 64 <= first <= ran else set())
        had.pop(talk, None)
        while len(had) >= talks: del had[next(iter(had))]
        out = b"" if why else b" w" * min(limit or TOKENS, TOKENS)
        had[talk] = [text[:ran] + out, states]
        if most and why and "FAKE_STUCK" in os.environ: del had[talk]
        for k in range(len(out) // 2): o.write(struct.pack("<II", 1000 + k, 2) + b" w"); o.flush()
        log.write(f"{'typed' if flags & PART else 'chat'} {ran} {kept} {did} {'cut' if why else 'whole'} {heat} {warm:.1f}\n")
        o.write(struct.pack("<IIIIQQ6I", END, why or 1, ran, 0 if why else len(out) // 2, 10**6 * (ran - kept), 10**6, did << 1 | talk << 8, kept,
                            len(had), sum(len(t) for t, _ in had.values()), sum(len(s) for _, s in had.values()), 0)); o.flush()


def heated(zone, degrees):
    """The temperature of the stand-in's board, all at once (nobody reads half a number)."""
    open(zone + ".new", "w").write("%d\n" % (degrees * 1000)); os.replace(zone + ".new", zone)


bad = 0


def check(ok, what, more=""):
    global bad
    bad += not ok
    print(("ok: " if ok else "WRONG: ") + what, "" if ok else more, flush=True)


class Server:
    def __init__(self, serve, folder, args=(), host="127.0.0.1", **env):
        self.log = os.path.join(folder, "log"); open(self.log, "w").close()
        self.err = open(os.path.join(folder, "err"), "a")
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
        eng = os.path.join(folder, "engine"); open(eng, "w").write(f"#!/bin/sh\nexec {sys.executable} {os.path.abspath(__file__)} --engine \"$@\"\n"); os.chmod(eng, 0o755)
        self.p = subprocess.Popen([sys.executable, serve, "--engine", eng, "--model", os.path.join(folder, "model"), "--name", "qwen4", "--talks", "3", "--host", host, "--port", str(self.port), *args],
                                  stderr=self.err, env=dict(os.environ, FAKE_LOG=self.log, **{k: str(v) for k, v in env.items()}))
        atexit.register(self.p.kill)
        for _ in range(200):
            try: self.ask("GET", "/health"); return
            except OSError: time.sleep(0.05)
        sys.exit("the server does not answer")

    def ask(self, how, path, body=None, headers={}, to="127.0.0.1"):
        c = http.client.HTTPConnection(to, self.port, timeout=60)
        c.request(how, path, body if body is None or isinstance(body, (str, bytes)) else json.dumps(body), dict({"Content-Type": "application/json"}, **headers))
        r = c.getresponse(); b = r.read(); c.close()
        return r.status, json.loads(b) if b else None

    def chat(self, *said, **more):
        s, r = self.ask("POST", "/v1/chat/completions", dict({"messages": list(said), "max_tokens": 3}, **more))
        return (r["usage"]["prompt_tokens_details"]["cached_tokens"], r["choices"][0]["message"]["content"]) if s == 200 else (s, r)

    def lines(self): return open(self.log).read().splitlines()

    def end(self):
        self.p.send_signal(signal.SIGTERM); self.p.wait(20); self.err.close()


    def raw(self, data):
        """What comes back for these bytes until the server closes, or says nothing for a while."""
        with socket.create_connection(("127.0.0.1", self.port)) as x:
            x.sendall(data); x.settimeout(1); r = b""
            with contextlib.suppress(OSError):
                while c := x.recv(65536): r += c
        return r


def system(t): return {"role": "system", "content": t}
def user(t): return {"role": "user", "content": t}


def main():
    serve = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(HERE, "..", "scripts", "serve.py")
    F = tempfile.mkdtemp(prefix="serve_docs."); docs = os.path.join(F, "docs"); at = "/v1/documents"
    # serve.py looks at the model's header for its family: a v7 file's
    open(os.path.join(F, "model"), "wb").write(model())
    text = "Паспорт станка. " + "Раздел с размерами, допусками и смазкой. " * 60
    s = Server(serve, F)
    check([s.ask(h, p, b)[0] for h, p, b in (("GET", at, None), ("POST", at, {"text": text}), ("DELETE", at + "/doc-1", None))] == [404] * 3, "without --docs there are none")
    s.end()

    s = Server(serve, F, ["--docs", docs])
    check(s.ask("GET", at) == (200, {"object": "list", "data": []}), "an empty list")
    t0 = time.time(); c, d = s.ask("POST", at, {"name": "паспорт 7", "text": text}); took = time.time() - t0
    files = os.listdir(docs)
    check(c == 200 and d["name"] == "паспорт 7" and d["object"] == "document" and files == [d["id"] + ".state"] and re.fullmatch(r"doc-[0-9a-f]{24}", d["id"]), f"a document is read ({took:.1f} s) and has a file", (c, d, files))
    p = os.path.join(docs, files[0]); n = d["tokens"]
    check(stat.S_IMODE(os.stat(p).st_mode) == 0o600 and stat.S_IMODE(os.stat(docs).st_mode) == 0o700, "only its user can read it")
    check(d["bytes"] == os.path.getsize(p) and s.ask("GET", at + "/" + d["id"]) == (200, d) and s.ask("GET", at)[1]["data"] == [d], "it is listed")
    front = json.loads(open(p, "rb").read()[1024:4096].split(b"\0")[0])
    check(front["name"] == "паспорт 7" and front["tokens"] == n and text[:20] not in json.dumps(front, ensure_ascii=False), "what the file's front says", front)
    r = s.chat(system(text), user("Какая смазка?"))
    check(r[0] == n and s.lines()[-1].split()[3] == "2", f"a chat with it: {n} tokens from memory", (r, s.lines()[-3:]))
    r = s.chat(system("Другое. " + text), user("Какая смазка?"))
    check(r[0] == 0 and s.lines()[-1].split()[3] == "0", "another text names no file", (r, s.lines()[-3:]))
    m, k = os.stat(p).st_mtime_ns, len(s.lines()); c, e = s.ask("POST", at, {"text": text})
    check((c, e) == (200, d) and os.stat(p).st_mtime_ns == m and not any(x.startswith("save") for x in s.lines()[k:]), "sent again: the same one, nothing is written", (c, e, s.lines()[k:]))
    c, e = s.ask("POST", at, {"text": text, "name": "паспорт 8"})
    check(c == 200 and e["id"] == d["id"] and e["name"] == "паспорт 8" and s.ask("GET", at)[1]["data"] == [e] and os.listdir(docs) == files, "with another name: it has that now", (c, e))
    long = [system(text), user("Что это?"), {"role": "assistant", "content": "Паспорт станка."}]
    c, g = s.ask("POST", at, {"messages": long, "name": "с вопросом"})
    check(c == 200 and g["tokens"] > n, "messages after the system one can be of it too", (c, g))
    s.end()

    open(os.path.join(docs, "doc-" + "0" * 24 + ".part"), "w").close(); open(os.path.join(docs, "doc-" + "1" * 24 + ".state"), "w").write("nothing"); open(os.path.join(docs, "notes.txt"), "w").write("mine")
    s = Server(serve, F, ["--docs", docs])
    check(sorted(x["id"] for x in s.ask("GET", at)[1]["data"]) == sorted([d["id"], g["id"]]), "after a restart they are there")
    check(sorted(os.listdir(docs)) == sorted([d["id"] + ".state", g["id"] + ".state", "doc-" + "1" * 24 + ".state", "notes.txt"]), "a file that was not finished is gone, others' stay", os.listdir(docs))
    r = s.chat(system(text), user("Какая смазка?"))
    check(r[0] == n and s.lines()[-1].split()[3] == "1", "a chat begins with the file", (r, s.lines()[-3:]))
    r = s.chat(*long, user("А смазка?"))
    check(r[0] == g["tokens"] and s.lines()[-1].split()[3] == "1", "the longest that fits is taken", (r, s.lines()[-3:]))
    r = s.ask("POST", "/v1/chat/completions", {"messages": [system(text), user("Какая смазка нужна здесь")], "typing": True})
    check(r[0] == 200 and "error" not in r[1], "a question that is typed after it", r)
    s.end()

    s = Server(serve, F, ["--docs", docs], FAKE_IDENT=2)
    r = s.chat(system(text), user("Какая смазка?"))
    for _ in range(100):
        if struct.unpack("<Q", open(p, "rb").read()[8:16])[0] == 2: break
        time.sleep(0.05)
    check(r[0] == 0 and struct.unpack("<Q", open(p, "rb").read()[8:16])[0] == 2 and s.ask("GET", at + "/" + d["id"])[1]["name"] == "паспорт 8", "another model: the text is read, and the file written anew", (r, s.lines()[-3:]))
    r = s.chat(system(text), user("Ещё вопрос"))
    check(r[0] == n and s.lines()[-1].split()[3] == "2", "and is fit now", (r, s.lines()[-3:]))
    c, e = s.ask("POST", at, {"messages": long})
    check(c == 200 and e["id"] == g["id"] and struct.unpack("<Q", open(os.path.join(docs, g["id"] + ".state"), "rb").read()[8:16])[0] == 2, "sent again it is made anew as well", (c, e))
    c, e = s.ask("DELETE", at + "/" + g["id"])
    check(c == 200 and e["deleted"] and not os.path.exists(os.path.join(docs, g["id"] + ".state")) and s.ask("DELETE", at + "/" + g["id"])[0] == s.ask("GET", at + "/" + g["id"])[0] == 404, "deleted: the file is gone", (c, e))
    check(s.ask("DELETE", at + "/../../model")[0] == s.ask("DELETE", at)[0] == 404 and os.path.exists(os.path.join(F, "model")), "nothing else can be deleted")
    # a chat that comes while a long one is read
    big = "Большой документ. " + "Строка за строкой. " * 800; got = {}
    th = threading.Thread(target=lambda: got.update(doc=s.ask("POST", at, {"text": big, "name": "большой"}), doc_at=time.time())); th.start(); time.sleep(0.5)
    r2 = s.ask("POST", at, {"text": big})
    r = s.chat(user("Срочный вопрос")); chat_at = time.time(); th.join()
    check(r2[0] == 409, "the same one, while it is read", r2)
    check(r[1] == " w w w" and got["doc"][0] == 200 and got["doc_at"] - chat_at > 0.5 and any(" cut " in x for x in s.lines()), f"a chat goes first: the document is ready {got['doc_at'] - chat_at:.1f} s after its answer", (r, got, s.lines()[-6:]))
    cuts = [x.split() for x in s.lines() if x.startswith("typed")][-2:]
    check(len(cuts) == 2 and cuts[1][2] == cuts[0][1], "and is read on from where it was", cuts)
    # a client that leaves
    k = len(os.listdir(docs)); x = socket.create_connection(("127.0.0.1", s.port)); body = json.dumps({"text": "Уходящий. " + big}).encode()
    x.sendall(b"POST /v1/documents HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(body) + body); time.sleep(0.5); x.close(); t0 = time.time()
    r = s.chat(user("После ухода")); took = time.time() - t0; time.sleep(0.3)
    check(took < 2 and len(os.listdir(docs)) == k, f"a client that leaves ends the reading, nothing stays of it ({took:.1f} s)", (r, os.listdir(docs)))
    # requests that are wrong, and who may ask
    for what, body in (("no JSON", "{"), ("nothing", {}), ("no messages", {"messages": []}), ("text and messages", {"text": "a", "messages": [user("b")]}), ("a text that is none", {"text": 5}), ("an empty one", {"text": ""}),
                       ("a name that is too long", {"text": text, "name": "x" * 201}), ("a name that is none", {"text": text, "name": 7}), ("a picture", {"messages": [{"role": "system", "content": [{"type": "image_url"}]}]})):
        r = s.ask("POST", at, body); check(r[0] == 400, what, r)
    for h in ("X-Forwarded-For", "Forwarded", "X-Real-IP", "Via"):
        check([s.ask(m, at, b, {h: "10.0.0.7"})[0] for m, b in (("GET", None), ("POST", {"text": text}), ("DELETE", None))] == [403, 403, 404] and s.ask("DELETE", at + "/" + d["id"], None, {h: "10.0.0.7"})[0] == 403, f"what a proxy hands on ({h})")
    for what, h in (("a page's request", {"Origin": "http://a.example"}), ("a page by a name of its own for this machine", {"Host": "a.example"}), ("a page of this machine", {"Origin": "null"})):
        check(s.ask("GET", at, None, h)[0] == s.ask("DELETE", at + "/" + d["id"], None, h)[0] == s.ask("POST", at, {"text": text}, h)[0] == 403, what)
    check([s.ask("GET", at, None, {"Host": h})[0] for h in ("localhost", "LOCALHOST:8095", "127.0.0.1:1", "[::1]:8095", "localhost.a.example", "127.0.0.1.a.example")] == [200] * 4 + [403] * 2, "this machine's names")
    inside = b"GET /v1/documents HTTP/1.1\r\nHost: localhost\r\n\r\n"
    for what, h in (("its length", b"Content-Length: %d" % len(inside)), ("chunks", b"Transfer-Encoding: chunked")):
        for where in (b"/health", b"/v1/models", b"/v1/documents", b"/none"):
            r = s.raw(b"GET " + where + b" HTTP/1.1\r\nHost: localhost\r\nX-Forwarded-For: 10.0.0.7\r\n" + h + b"\r\n\r\n" + inside)
            check(r.count(b"HTTP/1.1 ") == 1 and b"doc-" not in r, f"a request in the body of GET {where.decode()} ({what}) is not one", r)
    r = s.raw(b"GET /v1/documents HTTP/1.1\r\nHost: localhost\r\nno header\r\nX-Forwarded-For: 10.0.0.7\r\nConnection: close\r\n\r\n")
    check(b" 403 " in r.split(b"\r\n")[0], "a header that hides another one", r)
    r = s.raw(b"POST /v1/documents HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 40\r\n\r\n{}" + inside)
    check(b" 400 " in r.split(b"\r\n")[0] and r.count(b"HTTP/1.1 ") == 1, "two lengths", r)
    # what goes on from memory that has less of the text than the file: a question was typed there before
    c, g = s.ask("POST", at, {"messages": long}); q = os.path.join(docs, g["id"] + ".state"); s.end(); s = Server(serve, F, ["--docs", docs], FAKE_IDENT=2)
    r = s.ask("POST", "/v1/chat/completions", {"messages": [system(text), user("Другой вопрос")], "typing": True})[1]; r = s.chat(*long, user("А смазка?"))
    check(r[0] == g["tokens"] and s.lines()[-1].split()[3] == "1", "the file has more of it than another chat", (r, g, s.lines()))
    # a document with a question in it: no chat leaves its state behind, so it is read once more
    s.end(); s = Server(serve, F, ["--docs", docs], FAKE_IDENT=4)
    r = s.chat(*long, user("А смазка?")); r2 = soon(lambda: struct.unpack("<Q", open(q, "rb").read()[8:16])[0] == 4)
    check(c == 200 and r[0] == 0 and r2, "a document with a question in it is written anew too", (c, r, s.lines()))
    c, e = s.ask("POST", at, {"messages": [user(big), long[2]]}); s.end(); s = Server(serve, F, ["--docs", docs], FAKE_IDENT=6)
    s.chat(user(big), long[2], user("А смазка?")); time.sleep(0.5); k = s.ask("DELETE", at + "/" + e["id"])[0]
    r = soon(lambda: "deleted meanwhile" in open(os.path.join(F, "err")).read(), 20)
    check(c == k == 200 and r and e["id"] not in str(s.ask("GET", at)) + str(os.listdir(docs)), "one that is deleted meanwhile does not come back", (c, e, k, r, os.listdir(docs)))
    s.end(); s = Server(serve, F, ["--docs", docs], FAKE_IDENT=4)
    # a server beside this one, a folder that others may write to, a file that cannot be removed
    r = beside(serve, F, "--docs", docs); check("another server" in r, "one server a folder", r)
    wide = os.path.join(F, "wide"); os.mkdir(wide); os.chmod(wide, 0o777); r = beside(serve, F, "--docs", wide); check("others may" in r, "a folder of everybody's", r)
    for c in ("-5", "nan", "900"): r = beside(serve, F, "--cool=" + c); check("--cool" in r, "--cool " + c, r)
    if os.getuid():
        os.chmod(docs, 0o500); c, e = s.ask("DELETE", at + "/" + g["id"]); os.chmod(docs, 0o700)
        check(c == 500 and g["id"] in [x["id"] for x in s.ask("GET", at)[1]["data"]] and os.path.exists(q), "a file that cannot be removed: the document stays", (c, e))
    s.end()
    # limits: a file that takes another one's place needs no room beside it
    full = "Место. " + "Строка за строкой. " * 28000; s = Server(serve, F, ["--docs", docs, "--docs-most", "6"], FAKE_IDENT=2, FAKE_SMALL=1)
    c, e = s.ask("POST", at, {"text": full}); c1, _ = s.ask("POST", at, {"text": full + "."}); s.end()
    s = Server(serve, F, ["--docs", docs, "--docs-most", "6"], FAKE_IDENT=5, FAKE_SMALL=1); c2, e2 = s.ask("POST", at, {"text": full})
    check((c, c1, c2) == (200, 507, 200) and e["id"] == e2["id"], "a new file in the place of an old one, where there is no room for both", (c, e, c1, c2, e2)); s.ask("DELETE", at + "/" + e["id"]); s.end()

    s = Server(serve, F, ["--docs", docs, "--docs-most", "1"], FAKE_IDENT=2)
    r = s.ask("POST", at, {"text": "Новый. " + text}); check(r[0] == 507 and "there is room for" in r[1]["error"]["message"], "no room among the documents", r)
    s.end(); s = Server(serve, F, ["--docs", docs, "--docs-spare", str(1 << 40)], FAKE_IDENT=2)
    r = s.ask("POST", at, {"text": "Новый. " + text}); check(r[0] == 507, "no room on the disk", r)
    s.end()
    s = Server(serve, F, ["--docs", docs], FAKE_IDENT=2, FAKE_TOKENS=63)
    r = s.ask("POST", at, {"text": "Коротко"}); check(r[0] == 400 and "fewer than" in r[1]["error"]["message"], "a text that is too short", r); s.end()
    for code in (6, 7):
        s = Server(serve, F, ["--docs", docs], FAKE_IDENT=2, FAKE_SAVE=code)
        r = s.ask("POST", at, {"text": "Новый. " + text}); check(r[0] == 507 and not any(x.endswith(".part") for x in os.listdir(docs)), f"the engine's error {code}", r)
        s.end()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as x:     # (nothing is sent)
        try: x.connect(("192.0.2.1", 9)); mine = x.getsockname()[0]
        except OSError: mine = None
    if mine and not mine.startswith("127."):
        s = Server(serve, F, ["--docs", docs], host="0.0.0.0", FAKE_IDENT=2)
        check(s.ask("GET", at, to=mine)[0] == 403 and s.ask("GET", at)[0] == 200, "only this machine's own requests")
        s.end()
        s = Server(serve, F, ["--docs", docs, "--docs-key", "ключ"], host="0.0.0.0", FAKE_IDENT=2)
        key = {"Authorization": "Bearer ключ".encode().decode("latin-1")}
        check([s.ask("GET", at, None, h, a)[0] for h, a in (({}, "127.0.0.1"), ({"Authorization": "Bearer x"}, mine), (key, mine), (key, "127.0.0.1"))] == [401, 401, 200, 200], "with --docs-key: who has it, from anywhere",
              [s.ask("GET", at, None, h, a) for h, a in (({}, "127.0.0.1"), (key, mine))])
        s.end()
    s = Server(serve, F, ["--docs", docs, "--api-key", "k"], FAKE_IDENT=2)
    check([s.ask("GET", at, None, h)[0] for h in ({}, {"Authorization": "Bearer k"})] == [401, 200], "with --api-key alone: that one")
    s.end()
    # --cool: serve.py as a module, which looks for the temperature in this test's folder
    zones = os.path.join(F, "zones"); zone = os.path.join(zones, "thermal_zone1", "temp"); os.makedirs(os.path.dirname(zone)); os.makedirs(os.path.join(zones, "cooling_device0"))
    os.makedirs(os.path.join(zones, "thermal_zone0")); open(os.path.join(zones, "thermal_zone0", "temp"), "w").write("41000\n"); heated(zone, 90)
    mod = os.path.join(F, "cool.py"); open(mod, "w").write(f"import sys\nsys.dont_write_bytecode = True\nsys.path.insert(0, {os.path.dirname(serve)!r})\nimport serve\nserve.THERMAL = {zones!r}\nserve.main()\n")
    over = threading.Event()

    def cools():
        while not over.wait(0.05):
            t = int(open(zone).read()) // 1000
            if t > 50: heated(zone, t - 3)
    threading.Thread(target=cools, daemon=True).start()
    s = Server(mod, F, ["--docs", docs, "--cool", "66", "--fixed-draw"], FAKE_IDENT=3, FAKE_ZONE=zone)
    c, r = s.ask("POST", "/v1/chat/completions", {"messages": [system(big), user("Сколько строк?")], "max_tokens": 3, "temperature": 0.7})
    x = [l.split() for l in s.lines() if not l.startswith("save")]; ends = [int(l[1]) for l in x]; size = r["usage"]["prompt_tokens"]      # (the document, renewed after the answer)
    check(c == 200 and r["choices"][0]["message"]["content"] == " w w w" and size == ends[-1] and size > len(big.encode()), "--cool: a long text is read in parts, and has one answer", (r, x))
    check(ends[0] == 1280 and {b - a for a, b in zip(ends, ends[1:-1])} == {2048} and size - ends[-2] <= 2304 and [int(l[2]) for l in x] == [0] + ends[:-1] and all(l[4] == "cut" for l in x[:-1]), f"{len(x)} parts, each from where the last one ended", x)
    check(all(int(l[5]) <= 66 for l in x), "none begins before the board has cooled down", x)
    t = r["timings"]
    check(t["cooled_ms"] > 100 * len(x) and t["cache_n"] == 0 and t["prompt_n"] == size and abs(t["prompt_ms"] - size) < 1, "what the answer says of it", t)
    check({l[6] for l in x} == {"0.0"}, "--fixed-draw: the request's settings are left alone", x)
    k = len(s.lines()); th = threading.Thread(target=lambda: got.update(doc=s.ask("POST", at, {"text": "Второй. " + big}), doc_at=time.time())); th.start(); time.sleep(0.6)
    r = s.chat(user("Срочный вопрос")); chat_at = time.time(); th.join(); x = [l.split() for l in s.lines()[k:]]
    check(got["doc"][0] == 200 and got["doc"][1]["tokens"] > len(("Второй. " + big).encode()) and got["doc_at"] > chat_at and r[1] == " w w w", "a document too, and a chat goes first", (got, r, x))
    check(all(int(l[5]) <= 66 for l in x if l[0] != "save") and sum(l[0] == "typed" for l in x) > 5, "it waits before each part as well", x)
    r = s.chat(system("Второй. " + big), user("Что там?")); check(r[0] == got["doc"][1]["tokens"], "a chat with it", r)
    k = len(s.lines()); heated(zone, 200); x = [s.ask("POST", "/v1/chat/completions", {"messages": [system("Третий. " + big), user("Сколько строк")], "typing": True})[1] for _ in range(3)]
    check(x == [{"object": "chat.typing", "read": 0, "busy": True}] * 3 and len(s.lines()) == k, "a hot board: a question that is typed is not read", (x, s.lines()[k:]))
    soon(lambda: int(open(zone).read()) <= 66000); x = s.ask("POST", "/v1/chat/completions", {"messages": [system("Третий. " + big), user("Сколько строк")], "typing": True})[1]; l = s.lines()[k:]
    check(x.get("busy") and [y.split()[:5] for y in l] == [["typed", "2048", "0", "0", "cut"]], "a cool one: a part at a time", (x, l))
    k = len(s.lines()); heated(zone, 200); x = socket.create_connection(("127.0.0.1", s.port)); body = json.dumps({"messages": [user("Ушедший")]}).encode()
    x.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: %d\r\n\r\n" % len(body) + body); time.sleep(0.3); x.close()
    r = s.chat(user("Другой")); check(r[1] == " w w w" and len(s.lines()) == k + 1, "a client that leaves while the board cools down: nothing is run for it", (r, s.lines()[k:]))
    # the server is asked to end: while the board cools down, and while a document is read
    heated(zone, 3000); k, got["late"] = len(s.lines()), None; x = threading.Thread(target=lambda: got.update(late=s.ask("POST", "/v1/chat/completions", {"messages": [user("Поздний")]}))); x.start()
    time.sleep(0.5); t0 = time.time(); s.end(); took = time.time() - t0; x.join()
    check(got["late"][0] == 503 and took < 4 and s.p.returncode == 0 and len(s.lines()) == k, "asked to end while the board cools down: nothing is run, the client is told", (got["late"], took, s.p.returncode, s.lines()[k:]))
    was = sorted(os.listdir(docs)); s = Server(serve, F, ["--docs", docs], FAKE_IDENT=3); x = threading.Thread(target=lambda: got.update(late=s.ask("POST", at, {"text": "Недочитанный. " + big}))); x.start()
    time.sleep(0.5); parts = [f for f in os.listdir(docs) if f.endswith(".part")]; t0 = time.time(); s.end(); took = time.time() - t0; x.join(); x = [l.split() for l in s.lines()]
    check(len(parts) == 1 and got["late"][0] == 503 and took < 4 and s.p.returncode == 0 and sorted(os.listdir(docs)) == was and [l[4] for l in x if l[0] == "typed"] == ["cut"],
          "asked to end while a document is read: that stops, no file of it stays, the client is told", (parts, got["late"], took, s.p.returncode, x))
    heated(zone, 60)
    # a file whose data is damaged, sent again: it is read once, in parts, and named once
    p = os.path.join(docs, got["doc"][1]["id"] + ".state"); b = open(p, "rb").read(); open(p, "r+b").write(b[:-1] + b"A"); n = got["doc"][1]["tokens"]
    s = Server(mod, F, ["--docs", docs, "--cool", "66"], FAKE_IDENT=3, FAKE_ZONE=zone); c, r = s.ask("POST", at, {"text": "Второй. " + big}); x = [l.split() for l in s.lines()]
    check(c == 200 and open(p, "rb").read()[4096:] == b[4096:] and sum(int(l[1]) - int(l[2]) for l in x if l[0] == "typed") == n and [l[3] for l in x if l[0] == "typed"].count("3") == 1, "a damaged file that is sent again", (c, r, x))
    s.end()
    s = Server(mod, F, ["--cool", "66"], FAKE_IDENT=3, FAKE_ZONE=zone, FAKE_STUCK=1); r = s.chat(system(big), user("Что там?")); x = [l.split() for l in s.lines()]
    check(r[1] == " w w w" and {l[2] for l in x} == {"0"} and [l[4] for l in x] == ["cut"] * (len(x) - 1) + ["whole"] and len(x) <= 4, "parts that come no further than the one before: then all of it at once", (r, x))
    s.end()
    # two documents at once, with a chat now and then, in an engine with room for one talk: each is read once
    for talks in ("1", "3"):
        s = Server(mod, F, ["--docs", docs, "--cool", "66", "--talks", talks], FAKE_IDENT=3, FAKE_ZONE=zone); made = {}; x = big[:len(big) // 4]
        ths = [threading.Thread(target=lambda k=k: made.update({k: s.ask("POST", at, {"text": f"{k}-й из двух, {talks}. {x}"})})) for k in (1, 2)]; [t.start() for t in ths]; said = []
        while any(t.is_alive() for t in ths): said.append(s.chat(user(f"Вопрос {len(said)}"))[1]); time.sleep(0.8)
        l = [y.split() for y in s.lines()]; ran = sum(int(y[1]) - int(y[2]) for y in l if y[0] == "typed")
        check([made[k][0] for k in (1, 2)] == [200] * 2 and ran == sum(made[k][1]["tokens"] for k in (1, 2)) and set(said) == {" w w w"}, f"two documents at once and {len(said)} chats, --talks {talks}: nothing is read twice", (made, ran, said, l))
        s.end()
    over.set()
    print("DOCS_DONE", "wrong", bad, F if bad else "")
    if not bad: shutil.rmtree(F)
    sys.exit(bad > 0)


def soon(true, most=5):
    """Whether something becomes true."""
    t0 = time.time()
    while not true():
        if time.time() - t0 > most: return False
        time.sleep(0.05)
    return True


def beside(serve, folder, *args):
    """What a server says that does not come up."""
    p = subprocess.run([sys.executable, serve, "--engine", os.path.join(folder, "engine"), "--model", os.path.join(folder, "model"), "--talks", "3", "--port", "1", *args],
                       stderr=subprocess.PIPE, timeout=20, env=dict(os.environ, FAKE_LOG=os.devnull))
    return p.stderr.decode() if p.returncode else ""


def model():
    """What serve.py reads of a model's file to know its family: a v7 one."""
    return struct.pack("<4sI", b"ASML", 7) + b"\0" * 4088


if "--engine" in sys.argv[:2]:
    engine()
else:
    main()
