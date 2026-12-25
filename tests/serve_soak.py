#!/usr/bin/env python3
"""serve_soak.py SERVE_CMD ..: a server that runs for a long time. SERVE_CMD is the command line of scripts/serve.py with all its
options (--port among them, --talks 2 or more); it is started here, and rounds of requests of every kind go to it, again and
again: questions that are always the same, greedy and drawn, chats of three turns, questions about one document, answers whose
reader leaves, questions read while they are typed, two questions at once, requests that are no good, and with --docs a document
that is kept, used, removed and kept anew. After each round a line says what the engine and the server hold: anonymous memory,
mappings, open files, threads.

Nothing may grow: the most of the second half of the rounds is no more than that of the first (after WARM rounds), but for SLACK
MiB of memory. Every request gets the status that it has to, and a question that comes again gets the answer of its first time
(with --npu only when as many of its tokens were not run again: its passes are the same then). What is typed has to be read
ahead of the question. The last line says how many answers were compared with an earlier one, and how much was read ahead.

ROUNDS (20), or HOURS; WARM (5); WORDS (12): words of a question; ANSWER (6): tokens of an answer; SLACK (16)."""
import http.client, json, os, random, signal, subprocess, sys, threading, time

env = lambda k, v: type(v)(os.environ.get(k) or v)
ROUNDS, HOURS, WARM, WORDS, ANSWER, SLACK = env("ROUNDS", 20), env("HOURS", 0.0), env("WARM", 5), env("WORDS", 12), env("ANSWER", 6), env("SLACK", 16.0)
STOCK = ("станок масло давление клапан насос проверить двигатель почему температура график смена журнал the pressure valve how "
         "много деталь размер 12 340 DN50 после пуска нельзя report открыть 温度 левый правый срок паспорт ремонт сколько").split()
DOC = "Паспорт насоса НК-12. " + " ".join(f"Пункт {i}: деталь {i * 7} проверять раз в {i + 2} дня, давление не выше {i + 3} атм." for i in range(1, 9))
opt = lambda name, default=None: sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
PORT, KEY, DOCS, NPU = int(opt("--port", 8095)), opt("--api-key"), opt("--docs"), "--npu" in sys.argv
bad = asked = again = typed = ahead = 0
first = {}                                                          # the answer to each question, by what it is and where it began
lock = threading.Lock()


def wrong(what):
    global bad
    with lock: bad += 1
    print("WRONG", what, flush=True)


def ask(how, path, body=None, want=200):
    """-> the answer's object; body: an object, or the bytes as they go"""
    global asked
    with lock: asked += 1
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    try:
        b = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        c.request(how, path, b, dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + KEY} if KEY else {})))
        r = c.getresponse()
        got = r.read()
        if r.status != want: wrong(f"{how} {path}: {r.status} for {want}: {got[:200]}")
        return json.loads(got) if got else {}
    except (OSError, ValueError, http.client.HTTPException) as e:
        wrong(f"{how} {path}: {e!r}")
        return {}
    finally:
        c.close()


def chat(said, how=None, **more):
    """-> the answer's text; the same as the first time. how: what else makes the engine's passes others than those of before"""
    global again
    body = dict({"messages": said, "max_tokens": ANSWER, "temperature": 0}, **more)
    a = ask("POST", "/v1/chat/completions", body)
    if "choices" not in a: return ""
    text = a["choices"][0]["message"].get("content") or ""
    key = json.dumps(body, sort_keys=True), (a["timings"]["cache_n"], how) if NPU else 0
    with lock:
        again += key in first
        old = first.setdefault(key, text)
    if old != text: wrong(f"another answer than the first time: {text!r} for {old!r}, {a['timings']}")
    return text


def typing(said, most=120):
    """The start of a question that is still being typed, sent again while the server says "busy" (it has something else to do, or
    the board is hot: --cool). -> how much of it was read"""
    global typed, ahead
    t = time.monotonic()
    while True:
        a = ask("POST", "/v1/chat/completions", {"messages": said, "typing": True})
        if not a.get("busy") or time.monotonic() - t > most: break
        time.sleep(0.5)
    typed += 1
    ahead += a.get("read", 0) > 0
    return a.get("read", 0)


def leave(said):
    """a reader who goes away after the answer's first bytes"""
    global asked
    with lock: asked += 1
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": said, "max_tokens": 50 * ANSWER, "stream": True}),
              dict({"Content-Type": "application/json"}, **({"Authorization": "Bearer " + KEY} if KEY else {})))
    r = c.getresponse()
    if r.status != 200: wrong(f"a stream: {r.status}")
    r.read(20)
    r.close(); c.close()


user, system = (lambda t: {"role": "user", "content": t}), {"role": "system", "content": DOC}


def round_(n):
    r = random.Random(n % 5)                                        # (the texts of five rounds)
    words = lambda k=WORDS: " ".join(r.choice(STOCK) for _ in range(k))
    chat([user("Сколько будет семь умножить на восемь?")])
    chat([user("Расскажи о насосе.")], temperature=0.8, seed=7)
    said = []
    for _ in range(3):
        said.append(user(words()))
        said.append({"role": "assistant", "content": chat(said)})
    if DOCS:
        kept = ask("GET", "/v1/documents").get("data", [])
        if n % 5 == 4 and kept: ask("DELETE", "/v1/documents/" + kept[0]["id"])
        ask("POST", "/v1/documents", {"text": DOC, "name": "НК-12"})
    chat([system, user(words())])
    leave([system, user(words())])
    q = words()
    read = tuple(typing([user(q[:k])]) for k in (len(q) // 3, 2 * len(q) // 3))
    chat([user(q)], how=read)
    two = [threading.Thread(target=chat, args=([user(words())],)) for _ in range(2)]
    for t in two: t.start()
    for t in two: t.join()
    ask("POST", "/v1/chat/completions", b'{"messages": [', 400)
    ask("POST", "/v1/chat/completions", {"messages": "x"}, 400)
    ask("POST", "/v1/chat/completions", {"messages": [user("слово " * 300000)]}, 400)
    ask("GET", "/nothing", want=404)
    ask("GET", "/health"); ask("GET", "/v1/models")


def holds(pid, before=None):
    """anonymous memory (MiB), mappings, open files, threads. More files or threads than BEFORE: looked at again for up to 10 s, a
    request's thread may be about to end"""
    for _ in range(20):
        st = dict(l.split(":", 1) for l in open(f"/proc/{pid}/status"))
        h = int(st["RssAnon"].split()[0]) / 1024, sum(1 for _ in open(f"/proc/{pid}/maps")), len(os.listdir(f"/proc/{pid}/fd")), int(st["Threads"])
        if not before or h[2] <= before[2] and h[3] <= before[3]: break
        time.sleep(0.5)
    return h


def hottest():
    t = 0
    for z in os.listdir("/sys/class/thermal") if os.path.isdir("/sys/class/thermal") else ():
        try: t = max(t, int(open(f"/sys/class/thermal/{z}/temp").read()) // 1000)
        except (OSError, ValueError): pass
    return t


def main():
    p = subprocess.Popen(sys.argv[1:], stderr=open(os.environ.get("LOG") or os.devnull, "w"))
    try:
        for _ in range(1800):
            try: http.client.HTTPConnection("127.0.0.1", PORT, timeout=5).connect(); break
            except OSError: time.sleep(0.5)
            if p.poll() is not None: sys.exit(f"the server ended with {p.returncode}")
        engine = next(int(k) for t in os.listdir(f"/proc/{p.pid}/task") for k in open(f"/proc/{p.pid}/task/{t}/children").read().split())
        rows, t0, n = [], time.monotonic(), 0
        while time.monotonic() - t0 < HOURS * 3600 if HOURS else n < ROUNDS:
            t = time.monotonic()
            round_(n); n += 1
            time.sleep(0.5)                                         # (a reader who has left: until the engine has stopped)
            rows.append(tuple(holds(k, rows and rows[-1][who]) for who, k in enumerate((engine, p.pid))))
            print("round %d: %d requests, %.0f s; the engine %.1f MiB, %d mappings, %d files, %d threads; the server %.1f MiB, %d, %d, %d; %d C"
                  % ((n, asked, time.monotonic() - t) + rows[-1][0] + rows[-1][1] + (hottest(),)), flush=True)
        rows = rows[min(WARM, len(rows) // 3):]
        half = len(rows) // 2
        for who, name in enumerate(("the engine", "the server")):
            for k, (what, slack) in enumerate((("MiB", SLACK), ("mappings", 0), ("files", 0), ("threads", 0))):
                a, b = (max(x[who][k] for x in part) for part in (rows[:half], rows[half:]))
                if b > a + slack: wrong(f"{name} holds more and more: {a:.1f}, then {b:.1f} {what}")
        if typed and not ahead: wrong("nothing of what was typed was read ahead of its question")
        p.send_signal(signal.SIGTERM)
        if p.wait(120) not in (0, -signal.SIGTERM): wrong(f"the server ended with {p.returncode}")
    finally:
        if p.poll() is None: p.kill()
    print(f"SOAK_DONE rounds {n} requests {asked} questions {len(first)} wrong {bad}; compared with an earlier answer {again}, "
          f"typed {typed}, of these read ahead {ahead}")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
