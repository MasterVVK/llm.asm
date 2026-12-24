#!/usr/bin/env python3
"""serve_typing.py SERVE_CMD...: scripts/serve.py reads a question while it is being typed ("typing": true), and the answer
is the one that the same question gets when it comes whole. SERVE_CMD is a whole command line of scripts/serve.py with
--port PORT among its options; the model behind it is any of Qwen4's (a small one will do).

A talk of two questions, sent whole to one chat; then typed letter by letter, a few letters a request, with a change in the
middle of the second one; then a question that is only pasted; words that go on, change or get a line's end after they were
read; another client that types while a talk is going on; a question that comes while a part of it is being read, and a part
that comes during an answer; what the server says about requests it cannot take. The answers tell something only when the
model has finite logits for the text: a small one whose vocabulary is cut says one token for ever."""
import http.client, json, os, subprocess, sys, threading, time, urllib.request

PORT = int(sys.argv[sys.argv.index("--port") + 1])
N = int(os.environ.get("N") or 6)
Q = ["Почему небо голубое? Ответь одним предложением.", "А почему на закате оно красное, и всегда ли так бывает?"]
bad = 0


def post(body, path="/v1/chat/completions", me="127.0.0.1"):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=900, source_address=(me, 0))
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); b = json.loads(r.read()); c.close()
    return r.status, b


def user(t): return {"role": "user", "content": t}


def ask(said, text):
    s, r = post({"messages": said + [user(text)], "max_tokens": N})
    assert s == 200, r
    return r["choices"][0]["message"]["content"], r["usage"]["prompt_tokens"], r["usage"]["prompt_tokens_details"]["cached_tokens"], r["timings"]["prompt_ms"]


def typed(said, text, me="127.0.0.1"):
    s, r = post({"messages": said + [user(text)], "typing": True}, me=me)
    return r if s == 200 else {"status": s, **r}


def check(ok, what):
    global bad
    bad += not ok
    print(("ok: " if ok else "WRONG: ") + what, flush=True)


p = subprocess.Popen(sys.argv[1:])
try:
    for _ in range(600):
        try: post({}); break
        except OSError: time.sleep(0.5)
    a1 = ask([], Q[0]); talk = [user(Q[0]), {"role": "assistant", "content": a1[0]}]
    a2 = ask(talk, Q[1])
    print("whole:", a1, a2, flush=True)
    had = 0
    for i in list(range(1, len(Q[0]), 9)) + [len(Q[0])]:
        r = typed([], Q[0][:i])
        if not (r.get("read", -1) >= had and r["read"] <= i and "error" not in r): check(False, f"{i} letters: {r}")
        had = r.get("read", 0)
    check(Q[0][:had] + " " == Q[0][:Q[0].rindex(" ") + 1], f"the first question is read up to its last word: {Q[0][:had]!r}")
    b1 = ask([], Q[0])
    check(b1[:2] == a1[:2] and b1[2] > a1[2] + 5, f"the same answer to it, {b1[2]} of its {b1[1]} tokens known, {b1[3]:.0f} ms instead of {a1[3]:.0f}")
    for t in (Q[1][:20], Q[1][:14] + "рассвете оно ", Q[1][:9], Q[1][:33], Q[1][:33], Q[1][:47] + "  "): r = typed(talk, t); print("  ", repr(t), r)
    b2 = ask(talk, Q[1])
    check(b2[:2] == a2[:2] and b2[2] > a2[2], f"the second, changed on the way: the same answer, {b2[2]} of its {b2[1]} tokens known")
    n = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health"))["served"]
    check(n == 4, f"the server counts its answers, not the parts of a question: {n}")
    long = " ".join(Q * 6)
    r = typed([], long); k = 1
    while r.get("more"): r = typed([], long); k += 1
    check(k >= 3 and r["read"] == long.rindex(" "), f"a long text pasted: read in {k} parts, {r}")
    check(typed([], long)["read"] == long.rindex(" ") and "ms" not in typed([], long), "nothing is run again when nothing is new")
    check(typed([], "")["read"] == 0 and typed([], "  \n")["read"] == 0, "nothing typed: nothing is read")
    b1 = ask([], Q[0])
    check(b1[:2] == a1[:2], f"the first question once more, whole: {b1}")
    for part, whole in (("Почему неб ", Q[0]), ("Почему небо голубо ", Q[0]), ("Почему небо голубое?  ", Q[0]), ("П", "\n" + Q[0]), ("Почему небо ", "Почему небо\nголубое?")):
        ask([], "Другое."); w = ask([], whole); ask([], "Другое.")             # (as nobody had typed anything)
        r = typed([], part); b = ask([], whole)
        known = "--talks" in sys.argv and r["read"] == len(part.rstrip()) * (" " in part)  # (another talk that is kept begins alike: nothing to run)
        check(("ms" in r or known) and b[:2] == w[:2], f"{part!r} was read ({r}), then the question is {whole[:24]!r}: {b[1]} tokens as without it ({w[1]}), the same answer")
    a1 = ask([], Q[0]); a2 = ask(talk, Q[1])
    r = [typed(talk + [user(Q[1]), {"role": "assistant", "content": a2[0]}], "И"), typed([], "Как дела ", "127.0.0.2"), typed([], "К", "127.0.0.2")]
    check("ms" in r[0] and all(x["read"] == 0 and "ms" not in x for x in r[1:]), f"another client's typing leaves a talk alone: {r}")
    b2 = ask(talk + [user(Q[1]), {"role": "assistant", "content": a2[0]}], "И ещё?")
    check(b2[2] >= a2[1], f"so that it goes on: {b2[2]} of {b2[1]} tokens known")
    got = []; t = threading.Thread(target=lambda: got.append(typed(talk, Q[1]))); t.start(); time.sleep(0.3)
    b2 = ask(talk, Q[1]); t.join()
    check(b2[:2] == a2[:2] and "ms" in got[0], f"the second one, sent while it was being read: the same answer, {b2[2]} of its {b2[1]} tokens known; {got[0]}")
    got = []; t = threading.Thread(target=lambda: got.append(ask([], Q[0]))); t.start(); time.sleep(0.3)
    t0 = time.time(); r = typed([], Q[1]); s = time.time() - t0; t.join()
    check(r.get("busy") and s < 0.5 and got[0][:2] == a1[:2], f"typed during an answer: {r} after {s:.2f} s, and the answer is the same")
    check(typed([user("a"), {"role": "assistant", "content": "b"}][1:], "x y")["read"] >= 0, "another chat's beginning")
    s, r = post({"messages": [user("a b"), {"role": "assistant", "content": "c d"}], "typing": True})
    check(s == 400, f"the last message is not the user's: {s}")
    s, r = post({"prompt": "a b c", "typing": True}, "/v1/completions")
    check(s == 400, f"a text without a chat: {s}")
finally:
    p.terminate(); p.wait()
print("wrong:", bad)
sys.exit(1 if bad else 0)
