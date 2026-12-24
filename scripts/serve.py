#!/usr/bin/env python3
"""
OpenAI-compatible HTTP server in front of `asm-llm --serve` (Python standard
library only).

The engine keeps the model, its thread pool and, with --npu, the NPU's fp16
weights in memory, and takes one prompt at a time over a pipe (frames
described in aarch64/main.s, "--serve"). This script renders the chat
template (Qwen3's, or Qwen4's for an .asmbin v7), lets the requests take
turns, streams the tokens as server-sent events and stops the engine when a
client goes away or a stop string comes out.

  python3 scripts/serve.py --engine build/asm-llm-arm64 \\
      --model models/qwen3-4b-q4_k.asmbin --npu --cpus 4-7 --port 8095

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions and
POST /v1/completions (prompt without template). Decoding is greedy unless a
request sets "temperature" (or --temp does): then each token is drawn from the
model's distribution, by "top_p", "top_k" and "min_p" (--top-p 0.95, --top-k
20, what Qwen's authors advise, and --min-p 0 where a request names none) and
by "seed", with which the same request gives the same text ("temperature": 0 is
greedy). "presence_penalty" and "frequency_penalty" work with both.
--keep-script B keeps words in other letters out of answers in Cyrillic
(aarch64/script.s). Thinking (the <think> block) is off unless the request
sets "think": true or "chat_template_kwargs": {"enable_thinking": true} (or
--think); its text then comes as "reasoning_content". Qwen4 also takes
"reasoning_effort" (xhigh, high, low or off; thinking on is high), its
template's first system line; none is off, minimal low, medium high, max xhigh.
Qwen4 takes "tools" too, in its template's words: a call comes back whole, as
"tool_calls" after the text before it ("tool_choice": "auto" or "none").
Qwen4 needs its n-gram table: --ple FILE (the GGUF it was converted with).
With --mtp FILE (Qwen4's MTP block, scripts/export_gguf_q4_mtp.py) the engine
decodes in passes over the block's drafts (asm-llm --mtp-spec), the same
tokens as without it; --mtp-pq FILE (scripts/export_head_pq.py) takes the
drafts' tokens from the LM head's 4-bit codes; --mtp-draft N checks up to N
drafts a pass, the later ones while the product of their probabilities is at
least --mtp-gate (0.8). --head-pq FILE takes the model's own tokens from codes
too: a file of scripts/export_head_fast.py, which serves the drafts as well
(no --mtp-pq then), or the second layer of --mtp-pq's (export_head_pq.py
--after). Faster, and a statistical rather than a strict guarantee that they
are the whole head's. --overlay FILE (scripts/make_overlay.py) maps the pages
of another version of the model over its file, such as dense rows in 6 bits.
A chat that goes on is not read again: the engine (.asmbin v6 and v7) has the
states after its last answer, after and before the last prompt, and before the
first turn of a user, and runs what follows the furthest of them that fits; with
Qwen4's template it also keeps its own tokens of the answers sent back. --talks N
keeps up to N such chats, whose questions may come in any order, in the memory of
one of --ctx tokens and N snapshots of the state (aarch64/talks.s); after each
answer the log says how many it has, their tokens and their memory.
A question can be read while it is being typed (Qwen4): a chat request with
"typing": true, its last message as far as it is typed, runs the whole words of
it, up to PART characters more at a time, and answers {"read": characters,
"more": true when it stopped at PART}. It never waits for its turn ("busy":
true), nor is it read when the chats of others that were used in the last TALK_S
seconds have all the places, or when there is no room for it beside all that is
kept (when only some of the places are theirs, a new chat takes the place of the
one whose loss costs least, as it does with its question). The question itself
then starts where the reading ended. Others are those at another address, or
whose "prompt_cache_key" (else "safety_identifier", else "user") is another one:
behind a proxy all have one address.
The template is rendered as text, so special-token strings inside messages
become those tokens (as with the Jinja templates of other servers; Qwen4's
reference encoder keeps them as text).
"""

import argparse
import codecs
import contextlib
import json
import math
import os
import re
import select
import socket
import struct
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAGIC_READY, MAGIC_END, MAGIC_ERROR = 0xFFFFFFFC, 0xFFFFFFFF, 0xFFFFFFFE
REQ = b"REQ1"
STOP_BYTE = b"S"
LEFT_S = 900                    # an engine that says something and does not stop in this time is lost (before its first
                                # token it may be reading a long prompt that it cannot leave: that takes what it takes)
CLIENT_S = 60                   # a client that takes or sends nothing for this long is gone (it may have left the
                                # network without a word, and the others wait for its answer to end)
BODY_MOST = 1 << 24             # bytes of a request's body
KEEP = 1 << 13                  # request flag: the text goes on after the first tokens of an earlier one
DRAW = 1 << 17                  # request flag: before the text come the settings its tokens are drawn by (drawing)
TYPING = 1 << 18                # request flag: the start of a question that is still being typed
TALK = 1 << 19                  # request flag, with KEEP: of the talk whose number is given (else the last one)
FLAG_BITS = 20                  # the flags' bits that the engine has to know, from bit 0 on
PART = 200                      # characters of one that are read at a time: a request that comes meanwhile waits for them
TALK_S = 120                    # so long another client's chat keeps its place in the engine
# What a text has to go on with after a place in an earlier one, for its tokens up to there to be the same (Talk.marks):
ANYTHING = re.compile("")                       # after the template's last token
TURN_END = re.compile(r"<\|im_end\|>")          # after an answer
WORD_END = re.compile(r" |<\|im_end\|>")        # after a word of a question: a letter more would be another word
NO_SPACE = re.compile(r"\S")                    # before a question: a space would join the line's end in one token
STOPS = {0: "stop", 1: "length", 2: "length", 3: "stop", 4: "stop"}
CUT = 4                         # of them: stopped while a long prompt was read, which ended there
ERRORS = {1: "the prompt has no tokens",
          2: "the prompt does not fit the context",
          3: "the prompt text is too long",
          4: "there is nothing to go on from",
          5: "the engine does not know this kind of request: it is not of serve.py's version"}
THINK_IDS = {151936: (151667, 151668), 248320: (248068, 248069)}    # <think>, </think> by vocabulary
EFFORTS = ("xhigh", "high", "low", "off")
EFFORT_OF = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}         # the other names of OpenAI's API
# the words of Qwen4's template on tools, and the shape of a call in an answer
TOOLS_HEAD = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
"""
TOOLS_TAIL = """</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>"""
CALL_START = "<tool_call>"
CALL = re.compile(r"<tool_call>\s*<function=([^>]*)>(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>]*)>\n?(.*?)\n?</parameter>\s*(?=<parameter=|$)", re.S)


class EngineGone(Exception):
    pass


def utf8(s):
    """The bytes of a text. JSON can hold half a surrogate pair, UTF-8 cannot:
    a question mark for it."""
    return s.encode("utf-8", "replace")


class Talk:
    """What is known of a conversation that the engine has."""

    def __init__(self, said="", marks=(), who=None):
        self.said = said        # its text with the last answer, as the template renders them
        self.marks = list(marks)        # places in it: (characters, the engine's tokens up to there, what must follow, a regexp)
        self.who = who          # who asked last, and when
        self.when = time.monotonic()
        self.tokens = 0         # that the engine has of it


class Engine:
    """One `asm-llm --serve` process; requests take turns (self.lock)."""

    def __init__(self, argv, cpus=None, stderr=None):
        pre = (lambda: os.sched_setaffinity(0, cpus)) if cpus else None
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, preexec_fn=pre)
        old = "the engine is older than this serve.py: build it from the same sources"
        if struct.unpack("<I", self.read(4))[0] != MAGIC_READY:
            self.p.stdin.close()
            raise EngineGone(old)
        self.vocab, self.ctx, self.npu, self.npu_attention, self.threads, self.row_bytes, self.state_bytes = \
            struct.unpack("<7I", self.read(28))         # (the bytes that a token of a chat takes, and a snapshot)
        self.talks, knows, self.threads = self.threads >> 16, self.threads >> 8 & 255, self.threads & 255
        if knows < FLAG_BITS:           # (it would take the settings of a request for the start of its text)
            self.p.stdin.close()
            raise EngineGone(old)
        self.held = {"talks": 0, "tokens": 0, "mib": 0}         # the talks that the engine has after the last answer
        self.state = -(-self.state_bytes // max(self.row_bytes, 1))     # what a snapshot counts in their common room, and
        self.used = 0                                           # they all: in tokens (aarch64/talks.s)
        self.lock = threading.Lock()
        self.count = threading.Lock()   # of waiting
        self.lost = None        # stop()'s timer
        self.asked = self.begun = self.ended = False    # the request in progress: to stop; its first, its last frame is here
        self.waiting = 0
        self.served = 0         # answers
        self.part = False       # the request in progress: a question that is still being typed
        self.known = {}         # the engine's talks by their numbers: Talk, the one used last at the end (some that the
                                # engine has given up are still among them)
        self.now = Talk()       # that of the request in progress

    def read(self, n):
        b = self.p.stdout.read(n)
        if len(b) != n:
            raise EngineGone("the engine closed its output")
        return b

    def run(self, text, max_tokens, flags=0, draw=b"", client=None, talk=None):
        """Yields ("token", id, bytes) and then ("end", stats) or
        ("error", code, prompt_tokens). The caller holds self.lock. text:
        a str, or bytes as they go (with flags bit 16, u32 token IDs);
        flags as the engine's request frame (aarch64/main.s, "--serve");
        draw: drawing()'s settings; b"": those of the engine's own options;
        client: the socket of who asks: stop() when it closes during the prompt;
        talk: what is known of the text's (marks: the places that it goes on
        from). Closed before its end, it stops the engine and reads the rest of
        the answer: what stays in the pipe would be the next request's."""
        data = text if isinstance(text, bytes) else utf8(text)
        self.now = talk or Talk()
        self.part = bool(flags & TYPING)
        self.asked = self.begun = self.ended = False
        try:
            self.p.stdin.write(REQ + struct.pack("<III", len(data), max_tokens, flags | (DRAW if draw else 0)) + draw + data)
            self.p.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise EngineGone(str(e))
        try:
            if client and self.leaves(client):
                self.stop()
            while not self.ended:
                yield self.event()
        except EngineGone:
            self.ended = True
            raise
        finally:
            if not self.ended:
                self.stop()
                while not self.ended:
                    self.event()
            if self.lost:
                self.lost.cancel()
                self.lost = None

    def leaves(self, client):
        """Waits for the engine's first frame. -> whether the client closed its end before that."""
        if self.p.stdout in select.select([self.p.stdout, client], [], [])[0]:
            return False
        try:
            return not client.recv(1, socket.MSG_PEEK)  # (it asks for something more: no telling from now on)
        except OSError:
            return True

    def event(self):
        """The engine's next frame, as run() yields it."""
        a, b = struct.unpack("<II", self.read(8))
        self.begun = True
        self.hurry()
        if a == MAGIC_END:
            n_prompt, n_gen, t_prompt, t_gen, npu, cached, talks, tokens, states, gone = struct.unpack("<IIQQ6I", self.read(48))
            self.ended = True
            self.held = {"talks": talks, "tokens": tokens,
                         "mib": (tokens * self.row_bytes + states * self.state_bytes) >> 20}
            self.used, self.now.tokens = tokens + states * self.state, n_prompt + n_gen
            no, npu, self.now.when = npu >> 8, npu & 1, time.monotonic()
            if b == CUT:                            # (what comes after that is not in the engine)
                self.now.marks = [m for m in self.now.marks if m[1] <= n_prompt]
            self.known.pop(no, None)
            self.known[no] = self.now
            while len(self.known) > 4 * max(self.talks, 1):
                del self.known[next(iter(self.known))]
            self.served += not self.part            # (a part of a question is no answer)
            return ("end", {"stop": b, "prompt_tokens": n_prompt, "completion_tokens": n_gen,
                            "prompt_s": t_prompt / 1e9, "decode_s": t_gen / 1e9, "npu": npu,
                            "cached_tokens": cached, "given_up": gone})
        if a == MAGIC_ERROR:
            n_prompt, _ = struct.unpack("<II", self.read(8))
            self.ended = True
            return ("error", b, n_prompt)
        return ("token", a, self.read(b))

    def goes_on(self, text):
        """-> the number of the talk that text goes on, and the marks that it
        goes on from: of all of them the talk with the last such place"""
        best = 0, []
        for no, t in self.known.items():
            marks = [m for m in t.marks if len(text) > m[0] and m[2].match(text, m[0]) and text.startswith(t.said[:m[0]])]
            if marks and (not best[1] or marks[-1][0] >= best[1][-1][0]):
                best = no, marks
        return best

    def run_chat(self, text, max_tokens, draw=b"", flags=0, client=None, who=None):
        """run() of a chat's text (self.lock held). When it goes on from a
        place in a chat that the engine has (marks), the engine takes its own
        tokens up to there, and only the rest is sent; the whole text when the
        engine has that chat no more, unless this is a part of a question (error 4)."""
        while True:
            no, marks = self.goes_on(text)
            if not marks:
                break
            chars, tokens, _ = marks[-1]
            it = self.run(struct.pack("<II", tokens, no) + utf8(text[chars:]), max_tokens, KEEP | TALK | flags, draw, client,
                          Talk(text, marks, who))
            try:
                ev = next(it)
                if ev[:2] != ("error", 4):
                    yield ev
                    yield from it
                    return
            finally:
                it.close()
            del self.known[no]                      # (the engine has it no more)
            if flags & TYPING:
                yield ev
                return
        yield from self.run(text, max_tokens, flags, draw, client, Talk(text, (), who))

    def read_ahead(self, text, start, who, client):
        """Runs the start of a question that is still being typed: text is the
        chat's up to what is typed now, which begins at start. It ends before
        a space that follows a word: up to there the tokens are the same
        whatever comes next. -> the answer to the client."""
        if self.waiting or not self.lock.acquire(blocking=False):
            return {"read": 0, "busy": True}
        try:
            others = [t.who not in (None, who) and time.monotonic() - t.when < TALK_S for t in self.known.values()]
            if sum(others[-max(self.talks, 1):]) >= max(self.talks, 1):
                return {"read": 0, "busy": True}        # (every chat begins alike: a mark there is no sign of theirs)
            no, marks = self.goes_on(text)
            done, tokens, _ = marks[-1] if marks else (0, 0, None)
            ends = [i for i in range(start + 1, len(text)) if text[i] == " " and not text[i - 1].isspace()]
            if text[start:start + 1].strip():       # (what comes before the question)
                ends.insert(0, start)
            ends = [i for i in ends if i > done]
            near = max(done, start) + PART
            if not ends or ends[0] > near + PART:   # (nothing new, or too much at once: a text without spaces)
                return {"read": max(done - start, 0)}
            end = max([i for i in ends if i <= near] or ends[:1])
            if any(others) and self.talks > 1:      # beside all that the talks hold, but for the client's own, when it is that
                t = self.known.get(no)              # one that goes on; a letter is a token at most, a sign of another kind four
                mine = t.tokens if marks and t.who == who and marks[-1] in t.marks[-2:] else 0
                more = sum(1 if c < "\u0800" else 4 for c in text[done:end])
                if self.used - mine + tokens + more + 1 > self.ctx + self.talks * self.state:
                    return {"read": max(done - start, 0), "busy": True}
            for ev in self.run_chat(text[:end], 1, flags=TYPING, client=client, who=who):
                if ev[:2] == ("error", 4):              # (that chat is gone: the next part is looked at as one of a new chat)
                    return {"read": 0}
                if ev[0] == "error":
                    return {"read": max(done - start, 0), "error": ERRORS.get(ev[1], "engine error %d" % ev[1])}
            if ev[1]["stop"] == CUT:
                return {"read": 0}                      # (the client left)
            self.mark(text[:end], None, ev[1]["prompt_tokens"], 0, NO_SPACE if end == start else WORD_END)
            return {"read": end - start, "more": end < ends[-1], "tokens": ev[1]["prompt_tokens"],
                    "ms": round(ev[1]["prompt_s"] * 1e3, 1)}
        finally:
            self.lock.release()

    def mark(self, text, answer, prompt_tokens, completion_tokens, follows=ANYTHING):
        """After run_chat: the places at the end of its text and of the answer
        (as the template renders it before the turn's end; None: when that is
        not the text of its tokens). follows: what the text has to go on with
        for its tokens to stay those of the whole."""
        self.now.said = text + (answer or "")
        self.now.marks.append((len(text), prompt_tokens, follows))
        if answer is not None:
            self.now.marks.append((len(self.now.said), prompt_tokens + completion_tokens, TURN_END))

    def stop(self):
        """Stops the request in progress after its current token, or after the
        part of its prompt that runs. An engine that does not end it in LEFT_S
        from its first frame on is killed: then event() raises EngineGone, and
        nobody gets what it still had to say."""
        self.asked = True
        self.hurry()
        try:
            self.p.stdin.write(STOP_BYTE)
            self.p.stdin.flush()
        except OSError:
            self.p.kill()

    def hurry(self):
        """LEFT_S begins when the engine is asked to stop and has said something."""
        if self.asked and self.begun and not self.lost:
            self.lost = threading.Timer(LEFT_S, self.p.kill)
            self.lost.daemon = True
            self.lost.start()


def tojson(x):
    return json.dumps(x, ensure_ascii=False)


def text_of(content, thought=False):
    """A message's content (thought: its reasoning) as Qwen4's template writes
    it: strings and parts of text in a row, other values as JSON. ValueError:
    a part that is no text, such as a picture."""
    if content is None or isinstance(content, str):
        return content or ""
    if not isinstance(content, list):
        return tojson(content)
    out = []
    for p in content:
        if isinstance(p, dict) and (p.get("type") == "text" or thought and p.get("type") is None):
            p = p.get("text") or ""
        elif not isinstance(p, str) and not thought:
            raise ValueError("only text is supported in a message's content")
        out.append(p if isinstance(p, str) else tojson(p))
    return "".join(out)


def chat_prompt(messages, think):
    """Qwen3's chat template without tools: earlier answers lose their
    <think> blocks, and without thinking the answer starts after an empty
    one (as the model's template with enable_thinking=False)."""
    out = []
    for m in messages:
        role = m.get("role", "user")
        content = text_of(m.get("content"))
        if role == "assistant" and "</think>" in content:
            content = content.split("</think>")[-1].lstrip("\n")
        if role == "tool":
            out.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
            continue
        if role not in ("system", "user", "assistant"):
            role = "user"
        out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    out.append("<|im_start|>assistant\n")
    if not think:
        out.append("<think>\n\n</think>\n\n")
    return "".join(out)


def function_of(tool):
    """The function schema in one of a request's tools. ValueError: there is none."""
    f = tool.get("function", tool) if isinstance(tool, dict) else None
    if not isinstance(f, dict) or not isinstance(f.get("name"), str):
        raise ValueError("tools: a list of function schemas with names is required")
    return f


def tools_q4(tools):
    """The template's text on the tools a request offers."""
    out = [TOOLS_HEAD]
    for t in tools:
        f = function_of(t)
        whole = t.get("type") == "function" and "function" in t
        out.append(tojson(t if whole else {"type": "function", "function": f}) + "\n")
    return "".join(out) + TOOLS_TAIL


def calls_q4(calls):
    """The calls of an earlier answer, as the template writes them (and the
    model): strings as they are, other values as JSON."""
    out = []
    for call in calls:
        f = call.get("function") if isinstance(call, dict) else None
        f = f if isinstance(f, dict) else call
        args = f.get("arguments") if isinstance(f, dict) else 0
        if isinstance(args, str):
            with contextlib.suppress(ValueError):   # (what is no JSON stays a string)
                args = json.loads(args) if args.strip() else {}
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError("tool_calls: the arguments of a call are a JSON object")
        out.append(f"<tool_call>\n<function={f.get('name', '')}>\n")
        for k, v in args.items():
            out.append(f"<parameter={k}>\n{v if isinstance(v, str) else tojson(v)}\n</parameter>\n")
        out.append("</function>\n</tool_call>")
    return "".join(out)


def in_call_order(messages):
    """The messages, each run of tool results in the order of the calls they
    answer, when every one of them names its call and is text."""
    out, run, ids = [], [], []
    for m in messages + [None]:
        if m is not None and m.get("role") == "tool":
            content = m.get("content")
            parts = content if isinstance(content, list) else []
            text = content is None or isinstance(content, (str, list)) and all(
                isinstance(p, str) or isinstance(p, dict) and p.get("type") == "text" for p in parts)
            cid = m.get("tool_call_id")
            run.append((ids.index(str(cid)) if text and cid is not None and str(cid) in ids else None, m))
            continue
        if all(at is not None for at, _ in run):
            run.sort(key=lambda r: r[0])
        out += [r[1] for r in run]
        run = []
        if m is not None:
            if m.get("role") == "assistant":
                ids = [str(c["id"]) for c in m.get("tool_calls") or [] if isinstance(c, dict) and c.get("id") is not None]
            out.append(m)
    return out


def chat_prompt_q4(messages, effort, tools=None):
    """Qwen4's chat template: the reasoning effort and the tools as the first
    system turn, earlier answers with their <think> blocks (its
    preserve_thinking default) and calls, the answer after <think> (and
    </think> when the effort is off). ValueError: tools or calls that are
    none."""
    out = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
    if tools:
        out.append("\n\n" + tools_q4(tools))
    out.append("<|im_end|>\n")
    for m in in_call_order(messages):
        role = m.get("role", "user")
        content = text_of(m.get("content"))
        if role == "developer":
            role = "system"
        if role == "assistant":
            reasoning = text_of(m.get("reasoning_content", m.get("reasoning")), True).strip()
            if "</think>" in content:
                reasoning, content = content.split("</think>")[0].replace("<think>", "").strip(), \
                    content.split("</think>")[-1]
            calls = calls_q4(m.get("tool_calls") or [])
            out.append(f"<|im_start|>assistant\n<think>{reasoning}</think>{content.strip()}{calls}<|im_end|>\n")
        elif role == "tool":
            out.append(f"<|im_start|>tool\n{content}\n<|im_end|>\n")
        else:
            out.append(f"<|im_start|>{role if role in ('system', 'user') else 'user'}\n{content}<|im_end|>\n")
    out.append("<|im_start|>assistant\n<think>")
    if effort == "off":
        out.append("</think>")
    return "".join(out)


def finite(s):
    """A number in JSON. ValueError: NaN, Infinity or beyond a double, which
    could not be written as JSON again."""
    x = float(s)
    if not math.isfinite(x):
        raise ValueError("not a number in JSON: " + s)
    return x


def value_of(text, schema):
    """A call's parameter, whose text is a string as it is or JSON, by its schema."""
    def listed(x):
        return x if isinstance(x, list) else [x]
    schema = schema if isinstance(schema, dict) else {}
    kinds = set()
    for x in [schema] + [y for k in ("anyOf", "oneOf", "allOf") for y in listed(schema.get(k))]:
        kinds.update(t for t in listed(x.get("type") if isinstance(x, dict) else None) if isinstance(t, str))
    if text == "null" and "null" in kinds:
        return None
    if "string" in kinds or not kinds and text[:1] not in ("{", "["):
        return text
    try:
        value = json.loads(text.lower() if kinds & {"boolean"} and text.lower() in ("true", "false") else text,
                           parse_constant=finite, parse_float=finite)
        tojson([[value]])           # (not too deep to be written again)
        return value
    except (ValueError, RecursionError):
        return text


class Calls:
    """The calls of an answer apart from its text: the text goes on as it
    comes (held back while it could still begin a call), the rest is read at
    the answer's end."""

    def __init__(self, tools):
        self.schemas = {}
        for f in map(function_of, tools or []):
            params = f.get("parameters")
            types = params.get("properties") if isinstance(params, dict) else None
            self.schemas[f["name"]] = types if isinstance(types, dict) else {}
        self.on = bool(tools)
        self.held = ""
        self.calls = ""

    def add(self, s):
        """-> the text to send now."""
        if not self.on:
            return s
        if self.calls:
            self.calls += s
            return ""
        s = self.held + s
        at = s.find(CALL_START)
        if at >= 0:
            self.held, self.calls = "", s[at:]
            return s[:at]
        n = next((n for n in range(min(len(CALL_START) - 1, len(s)), 0, -1) if CALL_START.startswith(s[-n:])), 0)
        self.held = s[len(s) - n:]
        return s[:len(s) - n]

    def end(self):
        """-> (the text left: what is no whole call, as it is; the calls as the API has them)."""
        calls = []
        for name, body in CALL.findall(self.calls):
            name = name.strip()
            types = self.schemas.get(name, {})
            args = {k.strip(): value_of(v, types.get(k.strip())) for k, v in PARAM.findall(body)}
            calls.append({"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                          "function": {"name": name, "arguments": tojson(args)}})
        left = CALL.sub("", self.calls)
        return self.held + (left if left.strip() else ""), calls


def drawing(req, cfg):
    """How a request's tokens are drawn, by its fields and the server's defaults: the engine's settings (SMP_* in
    aarch64/constants.s; at temperature 0 without penalties: greedy decode) and the words for the log. ValueError for
    a field that is no such number."""
    def number(name, default, low, high):
        v = req.get(name)
        v = default if v is None else v
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high:
            raise ValueError("%s: a number from %g to %g is required" % (name, low, high))
        return v

    def whole(name, default):
        v = req.get(name)
        if v is not None and (isinstance(v, bool) or not isinstance(v, int)):
            raise ValueError("%s: an integer is required" % name)
        return default if v is None else v
    temp = number("temperature", cfg.temp, 0, 100)
    top_p, min_p = number("top_p", cfg.top_p, 0, 1), number("min_p", cfg.min_p, 0, 1)
    top_k = min(max(whole("top_k", cfg.top_k), 0), 1 << 20)         # (-1, as 0: no limit but the engine's)
    presence, frequency = number("presence_penalty", 0, -2, 2), number("frequency_penalty", 0, -2, 2)
    seed = whole("seed", None)
    if seed is None:
        seed = int.from_bytes(os.urandom(4), "little") if temp else 0
    said = (["temperature %g, top-p %g, top-k %d, min-p %g, seed %d" % (temp, top_p, top_k, min_p, seed)] if temp else []) + \
        (["penalties %g and %g" % (presence, frequency)] if presence or frequency else [])
    return struct.pack("<fffIffQ", temp, top_p, min_p, top_k, presence, frequency, seed & (1 << 64) - 1), "".join(", " + s for s in said)


class Output:
    """Token bytes to text: whole UTF-8 characters, the <think> block apart,
    stop strings cut (the text is held back while it could still begin one)."""

    def __init__(self, stops, think_ids, thinking=False):
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.stops = [s for s in stops if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.think_start, self.think_end = think_ids
        self.thinking = thinking        # Qwen4: the prompt ends inside <think>
        self.lstrip = False             # the newlines after </think>
        self.pending = ""
        self.content = []
        self.reasoning = []
        self.hit = False
        self.inside = thinking
        self.whole = True               # the text sent is that of the tokens

    def answer(self):
        """The answer as chat_prompt_q4 renders it after the text of its
        prompt, or None when its tokens are not those of such a text."""
        if self.hit or self.thinking or not self.whole:
            return None
        content = "".join(self.content).strip()
        return "".join(self.reasoning).strip() + "</think>" + content if self.inside else content

    def add(self, tid, raw):
        """-> (reasoning, content) to send now."""
        if self.hit:                    # tokens after a stop string
            return "", ""
        if tid == self.think_start:
            self.thinking, self.whole = True, False
            return "", ""
        if tid == self.think_end:
            self.whole = self.whole and self.thinking
            self.thinking, self.lstrip = False, True
            return "", ""
        s = self.dec.decode(raw)
        if self.thinking:
            self.reasoning.append(s)
            return s, ""
        if self.lstrip:
            s = s.lstrip("\n")
            self.lstrip = not s
        self.pending += s
        if self.stops:
            cut = min((i for i in (self.pending.find(x) for x in self.stops) if i >= 0), default=-1)
            if cut >= 0:
                send, self.pending, self.hit = self.pending[:cut], "", True
                self.content.append(send)
                return "", send
            if len(self.pending) <= self.hold:
                return "", ""
            send, self.pending = self.pending[:len(self.pending) - self.hold], self.pending[len(self.pending) - self.hold:]
        else:
            send, self.pending = self.pending, ""
        self.content.append(send)
        return "", send

    def flush(self):
        # a character cut by max_tokens is dropped, not shown as U+FFFD
        cut = self.dec.decode(b"", final=True)
        self.whole = self.whole and not cut
        s = "" if self.hit else self.pending + cut.rstrip("�")
        self.pending = ""
        if self.thinking:
            self.reasoning.append(s)
            return s, ""
        self.content.append(s)
        return "", s


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "asm-llm-serve"
    timeout = CLIENT_S              # of the connection: each read and each write
    typed = False                   # a request about a question that is still being typed

    def log_message(self, fmt, *args):
        if not self.typed:          # (many of them come with every question)
            sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))

    def send_json(self, code, obj):
        body = utf8(tojson(obj))
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        try:
            self.end_headers()
            self.wfile.write(body)
        except OSError:             # (the client is gone)
            self.close_connection = True

    def error(self, code, message, kind="invalid_request_error", ecode=None):
        self.send_json(code, {"error": {"message": message, "type": kind, "code": ecode}})

    def authorized(self):
        key = self.server.cfg.api_key
        if not key or self.headers.get("Authorization", "") == "Bearer " + key:
            return True
        self.refuse(401, "invalid API key", "authentication_error")
        return False

    def body(self):
        """The request's body. ValueError: its length is unknown or beyond
        BODY_MOST. It stays unread then, and the connection ends with the answer."""
        n = self.headers.get("Content-Length") or "0"
        if self.headers.get("Transfer-Encoding") or not re.fullmatch("[0-9]{1,9}", n) or int(n) > BODY_MOST:
            self.close_connection = True
            raise ValueError("a body of at most %d bytes is required, with its Content-Length" % BODY_MOST)
        return self.rfile.read(int(n))

    def refuse(self, *error):
        """error() for a request that is not looked into: what follows its body is the next one."""
        with contextlib.suppress(ValueError):
            self.body()
        self.error(*error)

    def do_GET(self):
        eng, cfg = self.server.engine, self.server.cfg
        if self.path == "/health":
            self.send_json(200, {"status": "ok", "model": cfg.name, "ctx": eng.ctx, "npu": bool(eng.npu),
                                 "npu_attention": bool(eng.npu_attention), "threads": eng.threads, "talks": eng.talks,
                                 "kept": eng.held,
                                 "busy": eng.lock.locked(), "waiting": eng.waiting, "served": eng.served})
        elif self.path == "/v1/models":
            if self.authorized():
                self.send_json(200, {"object": "list", "data": [
                    {"id": cfg.name, "object": "model", "created": cfg.started, "owned_by": "llm-asm"}]})
        else:
            self.error(404, "no such endpoint")

    def do_POST(self):
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            return self.refuse(404, "no such endpoint")
        if not self.authorized():
            return
        try:
            req = self.body()
            try:
                req = json.loads(req or b"{}")
            except (ValueError, RecursionError):
                raise ValueError("the body is not JSON, or nested too deep")
            if not isinstance(req, dict):
                raise ValueError("the body is not a JSON object")
            args = self.asked(req, self.path == "/v1/chat/completions")
            keys = [req.get(k) for k in ("prompt_cache_key", "safety_identifier", "user")]
            self.who = self.client_address[0], next((k for k in keys if k and isinstance(k, str)), None)
            if req.get("typing"):
                return self.typing(req, *args[:2])
        except (ValueError, TypeError, AttributeError, RecursionError) as e:
            return self.error(400, str(e) if isinstance(e, ValueError) else "a field of the wrong type: %s" % e)
        self.generate(*args)

    def asked(self, req, chat):
        """generate()'s arguments for a request. ValueError (or, for a field of
        another type than expected, whatever comes of it): it is not to be run."""
        cfg = self.server.cfg
        kw = req.get("chat_template_kwargs") or {}
        think = bool(req.get("think", kw.get("enable_thinking", cfg.think)))
        inside = False                  # the answer starts inside <think>
        tools = None
        if chat:
            if not isinstance(req.get("messages"), list) or not req["messages"]:
                raise ValueError("messages: a non-empty list is required")
            if not all(isinstance(m, dict) for m in req["messages"]):
                raise ValueError("messages: each is an object with a role and a content")
            if req.get("tools"):
                if cfg.family != "qwen4" or not isinstance(req["tools"], list):
                    raise ValueError("tools: a list, and a Qwen4 model")
                choice = req.get("tool_choice") or "auto"
                if choice not in ("auto", "none"):
                    raise ValueError("tool_choice: auto or none")
                tools = req["tools"] if choice == "auto" else None
            if cfg.family == "qwen4":
                effort = req.get("reasoning_effort", kw.get("reasoning_effort")) or ("high" if think else "off")
                effort = EFFORT_OF.get(effort, effort)
                if effort not in EFFORTS:
                    raise ValueError("reasoning_effort: one of " + ", ".join(EFFORTS + tuple(EFFORT_OF)))
                text = chat_prompt_q4(req["messages"], effort, tools)
                inside = effort != "off"
            else:
                text = chat_prompt(req["messages"], think)
        else:
            prompt = req.get("prompt", "")
            text = prompt[0] if isinstance(prompt, list) and prompt else prompt
            if not isinstance(text, str) or not text:
                raise ValueError("prompt: a non-empty string is required")
        stops = req.get("stop") or []
        stops = [stops] if isinstance(stops, str) else stops
        if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
            raise ValueError("stop: a string or a list of strings is required")
        max_tokens = req.get("max_completion_tokens", req.get("max_tokens")) or 0
        if not isinstance(max_tokens, int) or max_tokens < 0:
            raise ValueError("max_tokens: a non-negative integer is required")
        opts = req.get("stream_options") or {}
        return (chat, text, min(max_tokens, 0xFFFFFFFF), stops, bool(req.get("stream")), bool(opts.get("include_usage")),
                inside, Calls(tools), drawing(req, cfg))

    def typing(self, req, chat, text):
        """A chat's last question as far as it is typed; text: the chat's as if it were whole."""
        last = req["messages"][-1] if chat and self.server.cfg.family == "qwen4" else {"role": "none"}
        if last.get("role", "user") != "user":
            raise ValueError("typing: only a chat of Qwen4 whose last message is the user's")
        end = text.rindex("<|im_end|>\n<|im_start|>assistant\n<think>")
        try:
            told = self.server.engine.read_ahead(text[:end], end - len(text_of(last.get("content"))), self.who, self.connection)
        except EngineGone as e:
            sys.stderr.write("engine gone: %s\n" % e)
            os._exit(1)
        self.typed = True
        self.send_json(200, dict({"object": "chat.typing"}, **told))
        self.typed = False

    def generate(self, chat, text, max_tokens, stops, stream, usage_chunk, inside, calls, draw):
        eng, cfg = self.server.engine, self.server.cfg
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        kind = "chat.completion" if chat else "text_completion"
        out = Output(stops, THINK_IDS.get(eng.vocab, (-1, -1)), inside)
        said = []                       # the answer's text without its calls
        t0 = time.time()
        with eng.count:
            eng.waiting += 1
        with eng.lock:
            with eng.count:
                eng.waiting -= 1
            if self.gone():
                self.close_connection = True
                sys.stderr.write("%s left before its turn\n" % rid)
                return
            t_start = time.time()
            first, end, client = None, None, True
            try:
                with contextlib.closing(eng.run_chat(text, max_tokens, draw[0], client=self.connection, who=self.who) if chat else
                                        eng.run(text, max_tokens, 0, draw[0], self.connection, Talk(who=self.who))
                                        ) as events:                                            # (whatever goes wrong in here)
                    for ev in events:
                        if ev[0] == "error":
                            msg = ERRORS.get(ev[1], "engine error %d" % ev[1])
                            if ev[1] == 2:
                                msg += " (%d tokens, %d positions)" % (ev[2], eng.ctx)
                            return self.error(400, msg, ecode="context_length_exceeded" if ev[1] == 2 else None)
                        if ev[0] == "end":
                            end = ev[1]
                            break
                        if client and self.gone():      # (no stream or a call: nothing is written to it for long)
                            client = False
                            eng.stop()
                        if first is None:
                            first = time.time()
                            if stream and client:
                                client = self.start_stream(rid, created, kind, chat)
                                if not client:
                                    eng.stop()
                        hit = out.hit
                        r, c = out.add(ev[1], ev[2])
                        if out.hit and not hit:
                            eng.stop()
                        c = calls.add(c)
                        said.append(c)
                        if stream and client and (r or c):
                            client = self.delta(rid, created, kind, chat, r, c)
                            if not client:
                                eng.stop()
            except EngineGone as e:
                sys.stderr.write("engine gone: %s\n" % e)
                os._exit(1)
            r, c = out.flush()
            c = calls.add(c)
            left, made = calls.end()
            c += left
            said.append(c)
            if chat and cfg.family == "qwen4" and end["stop"] != CUT:
                eng.mark(text, out.answer(), end["prompt_tokens"], end["completion_tokens"])
        finish = "tool_calls" if made else "stop" if out.hit else STOPS.get(end["stop"], "stop")
        usage = {"prompt_tokens": end["prompt_tokens"], "completion_tokens": end["completion_tokens"],
                 "total_tokens": end["prompt_tokens"] + end["completion_tokens"],
                 "prompt_tokens_details": {"cached_tokens": end["cached_tokens"]}}
        n_dec = max(end["completion_tokens"] - 1, 0)
        n_run = end["prompt_tokens"] - end["cached_tokens"]   # the tokens the engine ran
        timings = {"prompt_n": n_run, "cache_n": end["cached_tokens"], "prompt_ms": round(end["prompt_s"] * 1e3, 2),
                   "prompt_per_second": round(n_run / end["prompt_s"], 2) if end["prompt_s"] and n_run else None,
                   "predicted_n": end["completion_tokens"], "predicted_ms": round(end["decode_s"] * 1e3, 2),
                   "predicted_per_second": round(n_dec / end["decode_s"], 2) if end["decode_s"] and n_dec else None,
                   "first_token_ms": round(((first or time.time()) - t_start) * 1e3, 2),
                   "queued_ms": round((t_start - t0) * 1e3, 2), "npu": bool(end["npu"])}
        held = "; %(talks)d chats kept: %(tokens)d tokens, %(mib)d MiB" % eng.held if eng.talks > 1 else ""
        if held and end["given_up"]:
            held += ", %d given up for this one" % end["given_up"]
        sys.stderr.write("%s %d+%d tokens (%d of them not run again), first token %.0f ms, %s%s%s\n" % (
            rid, usage["prompt_tokens"], usage["completion_tokens"], end["cached_tokens"],
            timings["first_token_ms"], finish if client else "the client left", draw[1], held))
        if not client:
            self.close_connection = True
            return
        if stream:
            if first is None and not self.start_stream(rid, created, kind, chat):
                return
            if (r or c) and not self.delta(rid, created, kind, chat, r, c):
                return
            if made and not self.chunk(rid, created, kind, {"tool_calls": [dict(m, index=i) for i, m in enumerate(made)]}, None):
                return
            last = {"id": rid, "object": kind + ".chunk" if chat else kind, "created": created, "model": cfg.name,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": finish} if chat else
                                {"index": 0, "text": "", "finish_reason": finish}], "timings": timings}
            if usage_chunk:
                last["usage"] = usage
            self.event(last)
            self.event_raw(b"data: [DONE]\n\n")
            return
        content = "".join(said)
        if chat:
            msg = {"role": "assistant", "content": content or None if made else content}
            if made:
                msg["tool_calls"] = made
            if out.reasoning:
                msg["reasoning_content"] = "".join(out.reasoning).strip("\n")
            choice = {"index": 0, "message": msg, "finish_reason": finish}
        else:
            choice = {"index": 0, "text": content, "finish_reason": finish}
        self.send_json(200, {"id": rid, "object": kind, "created": created, "model": cfg.name,
                             "choices": [choice], "usage": usage, "timings": timings})

    def gone(self):
        """Whether the client has closed its end of the connection."""
        try:
            return bool(select.select([self.connection], [], [], 0)[0]) and \
                not self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def start_stream(self, rid, created, kind, chat):
        """The stream's headers, and the first chunk of a chat's. This and the
        functions below: False when the client is gone."""
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
        except OSError:
            return False
        return not chat or self.chunk(rid, created, kind, {"role": "assistant", "content": ""}, None)

    def event_raw(self, b):
        try:
            self.wfile.write(b)
            self.wfile.flush()
            return True
        except OSError:             # (a TimeoutError too)
            return False

    def event(self, obj):
        return self.event_raw(b"data: " + utf8(tojson(obj)) + b"\n\n")

    def chunk(self, rid, created, kind, delta, finish):
        return self.event({"id": rid, "object": kind + ".chunk", "created": created, "model": self.server.cfg.name,
                           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    def delta(self, rid, created, kind, chat, reasoning, content):
        if not chat:
            return self.event({"id": rid, "object": kind, "created": created, "model": self.server.cfg.name,
                               "choices": [{"index": 0, "text": content, "finish_reason": None}]})
        d = {}
        if reasoning:
            d["reasoning_content"] = reasoning
        if content:
            d["content"] = content
        return self.chunk(rid, created, kind, d, None)


def cpu_list(s):
    cpus = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--engine", required=True, help="the asm-llm binary")
    ap.add_argument("--model", required=True, help="the .asmbin file")
    ap.add_argument("--name", help="model name in the API (default: the file's name)")
    ap.add_argument("--ctx", type=int, default=4096, help="KV cache length (default 4096)")
    ap.add_argument("--talks", type=int, default=1, help="how many conversations the engine keeps, so that none is read "
                    "again when they take turns (v6 and v7; asm-llm --talks N, 1 to 16; default 1)")
    ap.add_argument("--npu", action="store_true", help="prompts on the RK3588 NPU")
    ap.add_argument("--cpus", default="", help="CPU list of the engine, e.g. 4-7 (the A76 of the RK3588)")
    ap.add_argument("--think", action="store_true", help="thinking on by default (Qwen4: effort high)")
    ap.add_argument("--ple", default="", help="Qwen4: the n-gram table's GGUF (asm-llm --ple)")
    ap.add_argument("--mtp", default="", help="Qwen4: the MTP block's file, decode with its drafts "
                    "(asm-llm --mtp FILE --mtp-spec)")
    ap.add_argument("--mtp-pq", default="", help="with --mtp: the drafts' LM head by its 4-bit codes "
                    "(asm-llm --mtp-pq FILE)")
    ap.add_argument("--head-pq", default="", help="with --mtp: the model's own tokens and the drafts' from codes, a file "
                    "of export_head_fast.py; or with --mtp-pq its second layer (asm-llm --head-pq FILE)")
    ap.add_argument("--overlay", default="", help="pages mapped over the model's file, made by make_overlay.py "
                    "(asm-llm --overlay FILE)")
    ap.add_argument("--mtp-draft", type=int, default=0, help="with --mtp: up to N drafts a pass, the later ones "
                    "while the product of their probabilities is at least --mtp-gate (asm-llm --mtp-draft N)")
    ap.add_argument("--mtp-gate", default="", help="with --mtp-draft: that threshold (asm-llm --mtp-gate P, 0.8)")
    ap.add_argument("--temp", type=float, default=0, help="the temperature of the requests that name none (default 0: "
                    "greedy decode)")
    ap.add_argument("--top-p", type=float, default=0.95, help="with a temperature: \"top_p\" where a request names none "
                    "(default 0.95)")
    ap.add_argument("--top-k", type=int, default=20, help="\"top_k\" (default 20; 0: 256, the engine's most)")
    ap.add_argument("--min-p", type=float, default=0, help="\"min_p\" (default 0)")
    ap.add_argument("--keep-script", type=float, default=0, metavar="B", help="in answers in Cyrillic: B off the logits of "
                    "words in other letters that the text before does not hold (asm-llm --keep-script B; default 0, off)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--api-key", default=os.environ.get("ASM_LLM_API_KEY", ""),
                    help="require 'Authorization: Bearer KEY' (default: $ASM_LLM_API_KEY)")
    ap.add_argument("engine_args", nargs="*", help="more options for asm-llm after --")
    cfg = ap.parse_args()
    if not 0 <= cfg.keep_script < float("inf"):
        ap.error("--keep-script: 0 or a positive number")
    try:
        drawing({}, cfg)
    except ValueError as e:
        ap.error("the settings of requests that name none: %s" % e)
    cfg.name = cfg.name or os.path.splitext(os.path.basename(cfg.model))[0]
    cfg.started = int(time.time())
    with open(cfg.model, "rb") as f:
        magic, version = struct.unpack("<4sI", f.read(8))
    cfg.family = "qwen4" if magic == b"ASML" and version == 7 else "qwen3"
    argv = [cfg.engine, "-m", cfg.model, "-c", str(cfg.ctx), "--serve"] + (["--npu"] if cfg.npu else []) + \
        (["--overlay", cfg.overlay] if cfg.overlay else []) + (["--ple", cfg.ple] if cfg.ple else []) + \
        (["--mtp", cfg.mtp, "--mtp-spec"] if cfg.mtp else []) + \
        (["--mtp-pq", cfg.mtp_pq] if cfg.mtp and cfg.mtp_pq else []) + \
        (["--head-pq", cfg.head_pq] if cfg.mtp and cfg.head_pq else []) + \
        (["--mtp-draft", str(cfg.mtp_draft)] if cfg.mtp and cfg.mtp_draft else []) + \
        (["--mtp-gate", cfg.mtp_gate] if cfg.mtp and cfg.mtp_gate else []) + \
        (["--keep-script", "%g" % cfg.keep_script] if cfg.keep_script > 0 else []) + \
        (["--talks", str(cfg.talks)] if cfg.talks != 1 else []) + cfg.engine_args
    t0 = time.time()
    cpus = cpu_list(cfg.cpus) if cfg.cpus else None
    try:
        engine = Engine(argv, cpus)
    except EngineGone as e:
        sys.exit("serve.py: %s" % e)
    others = set(range(os.cpu_count() or 1)) - (cpus or set())
    if cpus and others:                 # this process (a few wakeups per token)
        os.sched_setaffinity(0, others) # off the engine's cores: a preempted
                                        # thread of a decode job holds up all
    n = engine.talks if engine.talks > 1 else 0
    room = ", %d chats in at most %d MiB" % (n, (engine.ctx * engine.row_bytes + (3 + n) * engine.state_bytes) >> 20) if n else ""
    sys.stderr.write("%s ready in %.1f s: ctx %d%s, npu %d, npu attention %d, %d threads; http://%s:%d/v1\n" % (
        cfg.name, time.time() - t0, engine.ctx, room, engine.npu, engine.npu_attention, engine.threads, cfg.host,
        cfg.port))
    httpd = ThreadingHTTPServer((cfg.host, cfg.port), Handler)
    httpd.daemon_threads = True
    httpd.engine, httpd.cfg = engine, cfg
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    engine.p.stdin.close()
    engine.p.wait()


if __name__ == "__main__":
    main()
