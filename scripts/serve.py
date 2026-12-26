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
greedy). "presence_penalty" and "frequency_penalty" work with both. With
--fixed-draw none of these fields counts, only the options.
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
true, also when somebody else's request ended it before it got there), nor is it read when the chats of others that were used in the last TALK_S
seconds have all the places, or when there is no room for it beside all that is
kept (when only some of the places are theirs, a new chat takes the place of the
one whose loss costs least, as it does with its question). The question itself
then starts where the reading ended. Others are those at another address, or
whose "prompt_cache_key" (else "safety_identifier", else "user") is another one:
behind a proxy all have one address.
--docs DIR keeps texts that many chats begin with, such as documents in the system
message (Qwen4 and Qwen3.6): POST /v1/documents with "messages" (or "text", which is
one system message), and "tools" and "reasoning_effort" as in the chats that are to
come, has the engine read them once and write its state after them to a file of
--docs. A chat request that begins with the same messages then starts from there,
also after a restart; only when no chat in memory has them the file is read
(aarch64/tkfile.s). GET /v1/documents lists them, DELETE /v1/documents/ID removes one
and its file. A file holds its document: it can be read by the server's user only,
and its name says nothing of it. No chat is ever written there. Only programs on this
machine may see or change them, at 127.0.0.1, ::1 or localhost (not through a proxy,
and no page of a browser), or with --docs-key whoever has that key. Reading one takes
as long as in a chat; requests that come meanwhile go first after each part of it,
when the engine keeps more than one chat (--talks 2 or more: with one they would take
the place of what is read, and so they wait).
--cool C is for a board that gets too hot from a long text: it is read in parts of
some 20 seconds (256 to 2,048 tokens), and before each of them, and before every
answer, the server waits until the hottest of the system's thermal zones has at most
C degrees Celsius (four minutes at most). A document that is being read leaves that
time to the chats. While the board is hotter, a question that is being typed is not
read ("busy").
SIGTERM and Ctrl-C end the server when the engine has done the token that it is at, or
the part of a text (up to 3,072 tokens): a service needs time for its end (systemd:
TimeoutStopSec=300). The engine itself does not hear them, and ends after that.
The template is rendered as text, so special-token strings inside messages
become those tokens (as with the Jinja templates of other servers; Qwen4's
reference encoder keeps them as text).
"""

import argparse
import codecs
import contextlib
import fcntl
import hashlib
import hmac
import ipaddress
import json
import math
import os
import re
import select
import signal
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
DRIVERS = re.compile(r"mali|kbase|rknpu|iommu", re.I)   # the lines of the NPU's and the GPU's drivers in the kernel's log
USUAL = re.compile(r"takes longer than time interval|switch iommu domain|[Ff]irmware|Register LUT|shader.present|"
                   r"PROGRESS_TIMEOUT is capped|Clearing BASE_MEM_UNCACHED_GPU", re.I)
                                # and those that mean nothing (the third and on: when the GPU is opened for the first time)
STAMP = re.compile(r"\[ *(\d+\.\d+)\] \S+ [^ :]+: ")      # what a line of that log begins with (-o short-monotonic)
CLIENT_S = 60                   # a client that takes or sends nothing for this long is gone (it may have left the
                                # network without a word, and the others wait for its answer to end)
BODY_MOST = 1 << 24             # bytes of a request's body
KEEP = 1 << 13                  # request flag: the text goes on after the first tokens of an earlier one
DRAW = 1 << 17                  # request flag: before the text come the settings its tokens are drawn by (drawing)
TYPING = 1 << 18                # request flag: the start of a question that is still being typed
TALK = 1 << 19                  # request flag, with KEEP: of the talk whose number is given (else the last one)
FILE = 1 << 20                  # request flag: the text begins with the name of a file that has the state after a text
SAVE = 1 << 21                  # request flag, with FILE: that is written now, and nothing is run
ONE_PART = 1 << 22              # request flag: the text begins with a u32 n: of a long prompt n tokens, then the end with CUT
FLAG_BITS = 23                  # the flags' bits that the engine has to know, from bit 0 on
PART = 200                      # characters of one that are read at a time: a request that comes meanwhile waits for them
TALK_S = 120                    # so long another client's chat keeps its place in the engine
# What a text has to go on with after a place in an earlier one, for its tokens up to there to be the same (Talk.marks):
ANYTHING = re.compile("")                       # after the template's last token
TURN_END = re.compile(r"<\|im_end\|>")          # after an answer
WORD_END = re.compile(r" |<\|im_end\|>")        # after a word of a question: a letter more would be another word
NO_SPACE = re.compile(r"\S")                    # before a question: a space would join the line's end in one token
STOPS = {0: "stop", 1: "length", 2: "length", 3: "stop", 4: "stop"}
STOPPED, CUT = 3, 4             # of them: by the server (stop), and that while a long prompt was read, which ended there
SAVED = 5                       # after a request with SAVE
NOT_THERE, NOT_WRITTEN, TOO_BIG = 4, 6, 7       # of the errors, those that such a request can have
FIT, UNFIT = (1, 2), 3          # what became of the file of a request, "file" of the end: the prompt began with it, or memory
                                # had as much; it was not fit to be used
LOCAL = re.compile(r"(?i)(localhost|127(\.\d{1,3}){3}|\[::1\])(:\d+)?")     # how a program on this machine names it (a page that
                                # got another name to lead here is not one)
SNAP_MIN = 64                   # the engine keeps the state before a chat's first question from so many tokens on (main.s)
USER = "<|im_start|>user\n"     # how that question begins
ERRORS = {1: "the prompt has no tokens",
          2: "the prompt does not fit the context",
          3: "the prompt text is too long",
          4: "there is nothing to go on from",
          5: "the engine does not know this kind of request: it is not of serve.py's version",
          6: "the file cannot be written",
          7: "there is no room for the file"}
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


def drivers_said(since):
    """What the drivers of the NPU and the GPU have written to the kernel's log since that time (time.monotonic(): the
    clock of a board without a battery is set some seconds after its start, maybe by a year, and lines from before would
    count), but for the usual lines. None: it cannot be read here."""
    try:
        r = subprocess.run(["journalctl", "-k", "--no-pager", "-b", "-o", "short-monotonic"], stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, errors="replace", timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode or r.stderr.strip():        # (without the right to: a hint there)
        return None
    said, stamped, late = [], False, False
    lines = [x for x in r.stdout.splitlines() if not x.startswith("-- ")]
    for x in lines:                             # (one without a time belongs to the one before it)
        if m := STAMP.match(x):
            stamped, late = True, float(m[1]) >= since
        if late and DRIVERS.search(x, m.end() if m else 0) and not USUAL.search(x):
            said.append(x)
    return said if stamped or not lines else None


class EngineGone(Exception):
    """The engine is no more, or takes no more requests (Engine.leave)."""


def lost(engine, why):
    """What a thread does then: the server ends too, for whoever supervises both to start them anew. Not when it is just
    being ended (Engine.leave): main() sees to that, nor when the engine is left as it is (Engine.lose)."""
    if not engine.leaving and not engine.stuck:
        sys.stderr.write("engine gone: %s\n" % why)
        os._exit(1)


class ClientLeft(Exception):
    """Whoever asked closed the connection while the board cooled down."""


def utf8(s):
    """The bytes of a text. JSON can hold half a surrogate pair, UTF-8 cannot:
    a question mark for it."""
    return s.encode("utf-8", "replace")


def named(path, data):
    """The bytes of a request with FILE: the file's name before its text."""
    name = os.fsencode(path) + b"\0"
    return struct.pack("<I", len(name)) + name + data


THERMAL = "/sys/class/thermal"  # where the system says how hot it is
COOL_S = 240                    # --cool: no longer than that before a part, which is as long as the engine reads
READ_S = 22                     # in so many seconds, in passes of 256 tokens, eight of them at most


def hottest():
    """The temperature of the hottest of the system's thermal zones in degrees Celsius, 0 without any."""
    best = 0
    with contextlib.suppress(OSError):
        for zone in os.listdir(THERMAL):
            with contextlib.suppress(OSError, ValueError):
                if zone.startswith("thermal_zone"):
                    with open(os.path.join(THERMAL, zone, "temp")) as f:
                        best = max(best, int(f.read()) / 1000)
    return best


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
        def pre():
            for s in signal.SIGINT, signal.SIGTERM, signal.SIGHUP:      # what ends a terminal's or a service's processes
                signal.signal(s, signal.SIG_IGN)                        # all at once: leave()
            signal.signal(signal.SIGPIPE, signal.SIG_IGN)               # (the server is gone: the engine ends in order)
            if cpus:
                os.sched_setaffinity(0, cpus)
        self.heard, self.wake = b"", os.pipe()                          # (read())
        self.began = time.monotonic()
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
        self.leaving = False            # leave() has been called
        self.stuck = False              # the engine does not stop, and may not be killed: lose()
        self.gone = None                # (and why)
        self.drivers = bool(self.npu) or any(a.startswith("--gpu") for a in argv)
        self.count = threading.Lock()   # of waiting
        self.lost = None        # stop()'s timer
        self.losing = threading.Lock()  # of it: stop() comes from other threads too
        self.asked = self.begun = self.ended = False    # the request in progress: to stop; its first, its last frame is here
        self.waiting = 0
        self.served = 0         # answers
        self.part = False       # the request in progress: a question that is still being typed
        self.yields = False     # and it is stopped, to go on later, when another one comes (guarded by self.count)
        self.documents = None   # --docs
        self.cool_to = 0        # --cool
        self.speed = 60         # tokens a second of the last long text
        self.known = {}         # the engine's talks by their numbers: Talk, the one used last at the end (some that the
                                # engine has given up are still among them)
        self.now = Talk()       # that of the request in progress

    def read(self, n):
        """The next n bytes that the engine says. EngineGone: it says no more, or lose()."""
        while len(self.heard) < n:
            if self.wake[0] in select.select([self.p.stdout, self.wake[0]], [], [])[0]:
                raise EngineGone(self.gone)
            b = os.read(self.p.stdout.fileno(), 1 << 16)
            if not b:
                raise EngineGone("the engine closed its output")
            self.heard += b
        b, self.heard = self.heard[:n], self.heard[n:]
        return b

    def run(self, text, max_tokens, flags=0, draw=b"", client=None, talk=None, path=None, yields=False, most=0):
        """Yields ("token", id, bytes) and then ("end", stats) or
        ("error", code, prompt_tokens). The caller holds self.lock. text:
        a str, or bytes as they go (with flags bit 16, u32 token IDs);
        flags as the engine's request frame (aarch64/main.s, "--serve");
        draw: drawing()'s settings; b"": those of the engine's own options;
        client: the socket of who asks: stop() when it closes during the prompt;
        talk: what is known of the text's (marks: the places that it goes on
        from); path: a file that it may begin with; yields: any request that
        waits its turn stops this one; most: of a long prompt so many tokens are
        run, then it ends with CUT (0: all of it). Closed before its end, it
        stops the engine and reads the rest of the answer: what stays in the
        pipe would be the next request's."""
        data = text if isinstance(text, bytes) else utf8(text)
        if most:
            data, flags = struct.pack("<I", most) + data, flags | ONE_PART
        if path:
            data, flags = named(path, data), flags | FILE
        self.now = talk or Talk()
        self.part = bool(flags & TYPING)
        self.asked = self.begun = self.ended = False
        if self.leaving or self.stuck:
            raise EngineGone(self.gone or "the server ends")
        try:
            self.p.stdin.write(REQ + struct.pack("<III", len(data), max_tokens, flags | (DRAW if draw else 0)) + draw + data)
            self.p.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise EngineGone(str(e))
        try:
            if yields:
                with self.count:
                    self.yields = True
                    if self.waiting:
                        self.stop()
            if client and self.leaves(client):
                self.stop()
            while not self.ended:
                yield self.event()
        except EngineGone:
            self.ended = True
            raise
        finally:
            if yields:
                with self.count:                # (nobody stops it from now on)
                    self.yields = False
            if not self.ended:
                self.stop()
                while not self.ended:
                    self.event()
            if self.lost:
                self.lost.cancel()
                self.lost = None

    def hot(self):
        """Whether the board has to cool down before it reads on (--cool)."""
        return self.cool_to and hottest() > self.cool_to

    def a_part(self):
        """With --cool: the tokens that are read between two such breaks; 0 without it."""
        return min(max(int(self.speed * READ_S / 256), 1), 8) * 256 if self.cool_to else 0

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
            b, rested = b & 255, b >> 8             # (why it ended, and the ms of its rests)
            n_prompt, n_gen, t_prompt, t_gen, npu, cached, talks, tokens, states, gone = struct.unpack("<IIQQ6I", self.read(48))
            self.ended = True
            no, npu, file = npu >> 8, npu & 1, npu >> 1 & 3
            if b != SAVED:                          # (that is of no talk's tokens)
                self.held = {"talks": talks, "tokens": tokens,
                             "mib": (tokens * self.row_bytes + states * self.state_bytes) >> 20}
                self.used, self.now.tokens = tokens + states * self.state, n_prompt + n_gen
                self.now.when = time.monotonic()
                if b == CUT:                        # (what comes after that is not in the engine)
                    self.now.marks = [m for m in self.now.marks if m[1] <= n_prompt]
                self.known.pop(no, None)
                self.known[no] = self.now
                while len(self.known) > 4 * max(self.talks, 1):
                    del self.known[next(iter(self.known))]
                self.served += not self.part and b != CUT       # (a part of a question is no answer)
                if n_prompt - cached >= 256:
                    self.speed = (n_prompt - cached) / max(t_prompt / 1e9, 0.001)
            return ("end", {"stop": b, "prompt_tokens": n_prompt, "completion_tokens": n_gen,
                            "prompt_s": t_prompt / 1e9, "decode_s": t_gen / 1e9, "npu": npu,
                            "cached_tokens": cached, "given_up": gone, "file": file, "talk": no, "rested_ms": rested})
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

    def answer(self, text, max_tokens, flags=0, draw=b"", client=None, who=None, chat=True):
        """run() of a request's text, as often as it takes (self.lock held). Of a chat's that goes on from a place that the
        engine has of it (marks) only what follows is sent, after the engine's own tokens. When it begins with a document's
        (--docs), its file is named: the engine uses that when it has less of the text itself. With --cool the board cools
        down first, and again after each part of a long text. ClientLeft: meanwhile. For a part of a question (flags TYPING)
        nothing is waited for, and nothing is run twice."""
        doc = self.documents.find(text) if chat and self.documents else None
        typed = flags & TYPING
        waited, rested, read_s, cached, from_file, unfit = 0, 0, 0, None, False, False
        reached, further = 0, True
        while True:
            t0 = time.monotonic()
            while self.cool_to and not typed:
                if client and has_left(client):
                    raise ClientLeft()
                if self.leaving or not self.hot() or time.monotonic() - t0 >= COOL_S:
                    break
                time.sleep(0.2)
            waited += time.monotonic() - t0
            no, marks = self.goes_on(text) if chat else (0, [])
            chars, tokens, _ = marks[-1] if marks else (0, 0, None)
            data = (struct.pack("<II", tokens, no) if marks else b"") + utf8(text[chars:])
            with contextlib.closing(self.run(data, max_tokens, flags | (KEEP | TALK if marks else 0), draw, client,
                                             Talk(text if chat else "", marks, who), self.documents.path(doc["id"]) if doc else None,
                                             yields=bool(typed), most=self.a_part() if further else 0)) as events:
                for ev in events:
                    if ev[:2] == ("error", 4) and marks:                # (the engine has that chat no more)
                        self.known.pop(no, None)
                        if not typed:
                            break
                    if ev[0] == "end":
                        end = ev[1]
                        from_file = from_file or end["file"] == FIT[0]
                        if end["file"] == UNFIT:
                            doc, unfit = None, True
                        rested += end["rested_ms"]
                        read_s, cached = read_s + end["prompt_s"], end["cached_tokens"] if cached is None else cached
                        if end["stop"] == CUT and not self.asked and not typed:         # (nobody stopped it: there is more to read,
                            reached, further = end["prompt_tokens"], end["prompt_tokens"] > reached     # all at once if a part
                            break                                                       # came no further than the one before it)
                        end.update(prompt_s=read_s, cached_tokens=cached, cooled_s=waited if self.cool_to else None, from_file=from_file, rested_ms=rested)
                        if unfit and end["stop"] != CUT:                # (this chat has the document's state now, as a rule)
                            threading.Thread(target=self.documents.renew, args=(text,), daemon=True).start()
                    yield ev
                else:
                    return

    def save(self, text, path, most):
        """The state after a text that a talk has into the file at path, which
        is there and empty, of at most so many MiB (self.lock held). -> the
        end, or the error (NOT_THERE: no talk has it)."""
        *_, last = self.run(text, most, SAVE, path=path)
        return last

    def read_ahead(self, text, start, who, client):
        """Runs the start of a question that is still being typed: text is the
        chat's up to what is typed now, which begins at start. It ends before
        a space that follows a word: up to there the tokens are the same
        whatever comes next. -> the answer to the client."""
        if self.waiting or self.hot() or not self.lock.acquire(blocking=False):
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
            for ev in self.answer(text[:end], 1, TYPING, client=client, who=who):
                if ev[:2] == ("error", 4):              # (that chat is gone: the next part is looked at as one of a new chat)
                    return {"read": 0}
                if ev[0] == "error":
                    return {"read": max(done - start, 0), "error": ERRORS.get(ev[1], "engine error %d" % ev[1])}
            if ev[1]["stop"] == CUT:                    # (somebody waits, or, with --cool, that was a part of a long text before
                return {"read": 0, "busy": True}        # the question: the next request goes on from there)
            self.mark(text[:end], None, ev[1]["prompt_tokens"], 0, NO_SPACE if end == start else WORD_END)
            return {"read": end - start, "more": end < ends[-1], "tokens": ev[1]["prompt_tokens"],
                    "ms": round(ev[1]["prompt_s"] * 1e3, 1)}
        finally:
            self.lock.release()

    def mark(self, text, answer, prompt_tokens, completion_tokens, follows=ANYTHING):
        """After answer(): the places at the end of its text and of the answer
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
        from its first frame on is lost (lose): then event() raises EngineGone,
        and nobody gets what it still had to say."""
        self.asked = True
        self.hurry()
        try:
            self.p.stdin.write(STOP_BYTE)
            self.p.stdin.flush()
        except OSError:
            self.lose()

    def lose(self):
        """An engine that does not stop: it is killed, and the server ends (lost). Not when the driver of the NPU or the GPU
        has reported something since it began, or nobody can tell: to kill a process whose job the driver has lost can
        take the NPU and the GPU from every other one until the board is started anew. Then both stay as they are, for
        somebody to look at, and every request is told so."""
        said = drivers_said(self.began) if self.drivers else []
        if said == []:
            self.p.kill()
            return
        with self.losing:
            if self.stuck:
                return
            self.gone = "the engine does not stop, and is not killed: " + (
                "the kernel's log has lines of the NPU's or the GPU's driver" if said else "the kernel's log cannot be read")
            self.stuck = True
        sys.stderr.write("%s; process %d\n%s" % (self.gone, self.p.pid, "".join("  %s\n" % x for x in (said or [])[-20:])))
        os.write(self.wake[1], b"!")            # (whoever listens to it hears this instead, from now on)

    def leave(self):
        """The server ends: the request in progress is stopped, no other is run, and the engine, when its input is closed,
        ends by itself. A job that it has on the NPU or the GPU is over by then; with a signal it would not be."""
        self.leaving = True
        while not self.lock.acquire(timeout=0.5):
            self.stop()                 # (again: one that comes before a request's first byte is none)
        with contextlib.suppress(OSError):
            self.p.stdin.close()
        self.lock.release()
        self.p.wait()

    def hurry(self):
        """LEFT_S begins when the engine is asked to stop and has said something."""
        with self.losing:
            if self.asked and self.begun and not self.lost:
                self.lost = threading.Timer(LEFT_S, self.lose)
                self.lost.daemon = True
                self.lost.start()


class NotKept(Exception):
    """A document that cannot be kept: the status of the answer, and why."""


class Documents:
    """--docs: texts that chats begin with, each with the engine's state after it in a file of its own
    (aarch64/tkfile.s), made for it by POST /v1/documents. What is known of a document is in the front of its
    file, where the engine leaves room: "chars" and "sha256" are the length and the hash of its text, by which
    a chat that begins with it is known. The text itself is in the file as tokens."""

    ID = re.compile(r"doc-[0-9a-f]{24}")
    MAGIC = b"ASMTALK1"
    FRONT, FRONT_BYTES = 1024, 3072

    def __init__(self, folder, engine, most, spare):
        self.folder, self.engine = os.path.abspath(folder), engine
        self.most, self.spare = most << 20, spare << 20         # bytes that all of them may have, that stay free on the disk
        self.lock = threading.Lock()    # of known and making
        self.turn = threading.Lock()    # they are read one after the other: two would take each other's place in the engine
        self.known = {}                 # by their ids
        self.making = set()             # of the texts whose files are being made: lengths and hashes
        os.makedirs(self.folder, 0o700, exist_ok=True)
        self.mine = os.open(self.folder, os.O_RDONLY | os.O_DIRECTORY)
        if os.fstat(self.mine).st_mode & 0o022:
            raise ValueError("%s: others may change what is in it (chmod go-w)" % self.folder)
        try:
            fcntl.flock(self.mine, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError("%s: another server keeps its documents there" % self.folder)
        for name in sorted(os.listdir(self.folder)):
            stem, kind = os.path.splitext(name)
            if not self.ID.fullmatch(stem):
                continue
            path = os.path.join(self.folder, name)
            if kind == ".part":                         # (a server that ended while it was written)
                os.unlink(path)
            elif kind == ".state":
                doc = self.front(path)
                if doc and doc["id"] == stem:
                    self.known[stem] = doc
                else:
                    sys.stderr.write("%s is no document's file, it is left alone\n" % path)

    def path(self, no, kind=".state"):
        return os.path.join(self.folder, no + kind)

    def front(self, path):
        """What is known of the document in a file; None: it is no such file."""
        try:
            with open(path, "rb") as f:
                head = f.read(self.FRONT + self.FRONT_BYTES)
            doc = json.loads(head[self.FRONT:].split(b"\0", 1)[0])
            if head.startswith(self.MAGIC) and all(isinstance(doc[k], int) for k in ("chars", "tokens", "created")) and \
                    all(isinstance(doc[k], str) for k in ("id", "name", "sha256")):
                return doc
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def find(self, text):
        """-> the longest document that a text goes on from, or None"""
        with self.lock:
            known = {(d["chars"], d["sha256"]): d for d in self.known.values()}
        so_far, at, best = hashlib.sha256(), 0, None
        for chars in sorted({c for c, _ in known if c < len(text)}):
            so_far.update(utf8(text[at:chars]))
            at, best = chars, known.get((chars, so_far.hexdigest()), best)
        return best

    def room(self, no):
        """The bytes that the file of the document no may have, in the place of the one that it has."""
        used = 0
        with os.scandir(self.folder) as files:
            for f in files:
                if f.name != no + ".state":
                    with contextlib.suppress(OSError):      # (one that goes meanwhile)
                        used += f.stat(follow_symlinks=False).st_size
        disk = os.statvfs(self.folder)
        return min(self.most - used, disk.f_bavail * disk.f_frsize - self.spare)

    def keep(self, text, name="", client=None, read=True, new=True):
        """Makes the file of a text, anew when the one that there is does not fit the engine any more. The engine
        reads what it does not have of the text; requests that come meanwhile go first after each part of that.
        client: the socket of who asks: the reading ends when it closes. read: False: only when the engine has it
        all; new: False: only in the place of a file that there is. -> what is known of it"""
        key, mine = (len(text), hashlib.sha256(utf8(text)).hexdigest()), False
        with self.lock:
            if key in self.making:
                raise NotKept(409, "this document is being read already")
            self.making.add(key)
        try:
            while read and not mine:
                mine = self.turn.acquire(timeout=0.2)
                if client and has_left(client):
                    raise NotKept(499, "the client left")
            with self.lock:
                old = next((d for d in self.known.values() if (d["chars"], d["sha256"]) == key), None)
            return self.make(text, key, name, client, read, new, old)
        finally:
            if mine:
                self.turn.release()
            with self.lock:
                self.making.discard(key)

    def make(self, text, key, name, client, read, new, old):
        """keep()'s work; key: the text's length and hash; old: what is known of the file that there is, or None"""
        eng, t0, ran = self.engine, time.monotonic(), 0
        doc = {"id": old["id"] if old else "doc-" + uuid.uuid4().hex[:24], "name": name or (old["name"] if old else ""),
               "created": int(time.time()), "chars": key[0], "sha256": key[1]}
        part, file = self.path(doc["id"], ".part"), self.path(old["id"]) if old and read else None
        try:
            os.close(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
            with eng.lock:
                while True:
                    if not file:                    # (one that there is may still be fit: that is looked at first)
                        end = eng.save(text, part, max(self.room(doc["id"]) >> 20, 1))
                        if end[0] == "end":
                            break
                        self.may_read(doc["id"], *end[1:], ran if read else None)
                    self.others_first(client)       # (the file is for a prompt that goes on after the text)
                    *_, end = eng.run(text + USER if file else text, 1, TYPING, client=client, talk=Talk(text), path=file,
                                      yields=eng.talks > 1, most=eng.a_part())
                    if end[0] == "error":
                        raise NotKept(400, ERRORS.get(end[1], "engine error %d" % end[1]))
                    if file and end[1]["file"] in FIT and doc["name"] == old["name"]:
                        os.unlink(part)
                        return old
                    file, ran = None, ran + end[1]["prompt_tokens"] - end[1]["cached_tokens"]
            doc["tokens"] = end[1]["prompt_tokens"]
            with open(part, "r+b") as f:
                f.seek(self.FRONT)
                f.write(json.dumps(doc).encode() + b"\0")
                f.flush()
                os.fsync(f.fileno())
            with self.lock:
                if not new and doc["id"] not in self.known:
                    raise NotKept(410, "it was deleted meanwhile")
                os.replace(part, self.path(doc["id"]))
                self.known[doc["id"]] = doc
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(part)
            raise
        with contextlib.suppress(OSError):          # (it is there, for as long as the power is)
            os.fsync(self.mine)
        sys.stderr.write("%s kept: %d tokens, %d MiB, in %.1f s\n" % (doc["id"], doc["tokens"], self.size(doc["id"]) >> 20,
                                                                   time.monotonic() - t0))
        return doc

    def may_read(self, no, error, tokens, ran):
        """After save()'s error for the document no: NotKept, unless the engine only has to read it. ran: the tokens that it
        has run of it so far; None: it is not to be read."""
        if error != NOT_THERE:
            raise NotKept(507 if error in (NOT_WRITTEN, TOO_BIG) else 400, ERRORS.get(error, "engine error %d" % error))
        need, room = tokens * (self.engine.row_bytes + 4) + self.engine.state_bytes + (1 << 20), self.room(no)
        if need > room:
            raise NotKept(507, "its file takes %d MiB, there is room for %d" % (need >> 20, max(room, 0) >> 20))
        if tokens < SNAP_MIN:
            raise NotKept(400, "%d tokens: fewer than %d are read sooner than a file" % (tokens, SNAP_MIN))
        if ran is None:
            raise NotKept(503, "the engine does not have the document's state any more")
        if ran > 3 * tokens:
            raise NotKept(503, "the chats of others take the place of what is read of it")

    def others_first(self, client):
        """Before a part of a document is read (the engine's lock held): the requests that wait get their answers, and with
        --cool the board cools down. An engine with one talk (--talks 1) would lose what it has read: then nobody goes first."""
        eng, waited = self.engine, 0
        while True:
            if client and has_left(client):
                raise NotKept(499, "the client left")
            others = eng.talks > 1 and eng.waiting and not eng.leaving
            if eng.leaving or not others and (waited >= COOL_S or not eng.hot()):
                return
            if eng.talks > 1:
                eng.lock.release()
            try:
                time.sleep(0.02 if others else 0.2)             # (a lock is nobody's turn)
            finally:
                if eng.talks > 1:
                    eng.lock.acquire()
            waited += 0 if others else 0.2

    def renew(self, text):
        """After a chat whose document's file was not fit (another model, a damaged one): the engine has the document's
        state now, from that chat, unless a question of the user is in the document itself: then it is read once more.
        In a thread of its own, when it is its turn."""
        doc = self.find(text)
        if doc:
            text = text[:doc["chars"]]
            try:
                try:
                    self.keep(text, read=False, new=False)
                except NotKept as e:
                    if e.args[0] != 503:
                        raise
                    self.keep(text, new=False)
            except (NotKept, OSError) as e:
                sys.stderr.write("%s is not written anew: %s\n" % (doc["id"], e.args[-1]))
            except EngineGone as e:
                lost(self.engine, e)

    def drop(self, no):
        """-> whether there was such a document; it and its file are gone. OSError: the file is not, and so it stays"""
        with self.lock:
            if no not in self.known:
                return False
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self.path(no))
            del self.known[no]
            return True

    def size(self, no):
        try:
            return os.stat(self.path(no)).st_size
        except OSError:
            return 0

    def told(self, doc):
        """A document as the API has it."""
        return {"id": doc["id"], "object": "document", "name": doc["name"], "created": doc["created"],
                "tokens": doc["tokens"], "bytes": self.size(doc["id"])}


def has_left(client):
    """Whether a client has closed its end of the connection."""
    try:
        return bool(select.select([client], [], [], 0)[0]) and not client.recv(1, socket.MSG_PEEK)
    except OSError:
        return True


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

    def ends(self):
        """To whoever has no word of an answer yet when the server ends, or has lost its engine."""
        self.close_connection = True
        self.error(503, self.server.engine.gone or "the server ends", "server_error")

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
        n, *more = self.headers.get_all("Content-Length") or ["0"]
        if more or self.headers.get("Transfer-Encoding") or not re.fullmatch("[0-9]{1,9}", n) or int(n) > BODY_MOST:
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
        if any(self.headers.get(h, "0") != "0" for h in ("Content-Length", "Transfer-Encoding")):
            self.close_connection = True        # (the body, which is not read, would be the next request, and not a proxy's)
        if self.path == "/health":
            self.send_json(503 if eng.stuck else 200, {"status": eng.gone if eng.stuck else "ok",
                                 "model": cfg.name, "ctx": eng.ctx, "npu": bool(eng.npu),
                                 "npu_attention": bool(eng.npu_attention), "threads": eng.threads, "talks": eng.talks,
                                 "kept": eng.held,
                                 "busy": eng.lock.locked(), "waiting": eng.waiting, "served": eng.served})
        elif self.path == "/v1/models":
            if self.authorized():
                self.send_json(200, {"object": "list", "data": [
                    {"id": cfg.name, "object": "model", "created": cfg.started, "owned_by": "llm-asm"}]})
        elif self.path == "/v1/documents" or self.path.startswith("/v1/documents/"):
            if self.trusted():
                self.get_documents()
        else:
            self.error(404, "no such endpoint")

    def trusted(self):
        """Whether the client may see and change the documents: with --docs-key who has that key, else this machine's
        own requests. Those that a proxy hands on from others are not among them, nor those of pages in a browser here."""
        if not self.server.engine.documents:
            self.refuse(404, "no such endpoint")
            return False
        key = self.server.cfg.docs_key
        if key:
            if hmac.compare_digest(self.headers.get("Authorization", "").encode("latin-1", "replace"), utf8("Bearer " + key)):
                return True
            self.refuse(401, "the documents have a key of their own", "authentication_error")
            return False
        address = ipaddress.ip_address(self.client_address[0].partition("%")[0])
        address = getattr(address, "ipv4_mapped", None) or address
        if not address.is_loopback or self.headers.defects or not LOCAL.fullmatch(self.headers.get("Host", "localhost")) or \
                any(h in self.headers for h in ("Forwarded", "X-Forwarded-For", "X-Real-IP", "Via", "Origin")):
            self.refuse(403, "the documents are for this machine's own requests (or --docs-key)", "permission_error")
            return False
        return self.authorized()

    def get_documents(self):
        docs, no = self.server.engine.documents, self.path[len("/v1/documents/"):]
        with docs.lock:
            known = list(docs.known.values()) if not no else [docs.known[no]] if no in docs.known else []
        if no and not known:
            return self.error(404, "no such document")
        told = [docs.told(d) for d in known]
        self.send_json(200, told[0] if no else {"object": "list", "data": told})

    def do_DELETE(self):
        if not self.path.startswith("/v1/documents/"):
            return self.refuse(404, "no such endpoint")
        if self.trusted():
            with contextlib.suppress(ValueError):
                self.body()
            no = self.path[len("/v1/documents/"):]
            try:
                there = self.server.engine.documents.drop(no)
            except OSError as e:
                return self.error(500, "the document's file: %s" % e.strerror, "server_error")
            if there:
                self.send_json(200, {"id": no, "object": "document", "deleted": True})
            else:
                self.error(404, "no such document")

    def new_document(self):
        """POST /v1/documents: the answer comes when the document is read and its file written."""
        try:
            req = self.asked_json()
            name = req.get("name") or ""
            if not isinstance(name, str) or len(name) > 200:
                raise ValueError("name: a string of at most 200 characters")
            if "text" in req:
                if not isinstance(req["text"], str) or not req["text"] or req.get("messages"):
                    raise ValueError("text: a string that is not empty, and no messages beside it")
                req["messages"] = [{"role": "system", "content": req["text"]}]
            text = self.asked(req, True)[1]
        except (ValueError, TypeError, AttributeError, RecursionError) as e:
            return self.error(400, str(e) if isinstance(e, ValueError) else "a field of the wrong type: %s" % e)
        docs = self.server.engine.documents
        try:
            doc = docs.keep(text[:text.rindex("<|im_start|>assistant\n")], name, self.connection)
        except NotKept as e:
            if e.args[0] == 499:
                self.close_connection = True
                return
            return self.error(e.args[0], e.args[1], "invalid_request_error" if e.args[0] < 500 else "server_error")
        except OSError as e:
            return self.error(507, "the document's file: %s" % e.strerror, "server_error")
        except EngineGone as e:
            lost(self.server.engine, e)
            return self.ends()
        self.send_json(200, docs.told(doc))

    def asked_json(self):
        """The object in the request's body. ValueError: there is none."""
        req = self.body()
        try:
            req = json.loads(req or b"{}")
        except (ValueError, RecursionError):
            raise ValueError("the body is not JSON, or nested too deep")
        if not isinstance(req, dict):
            raise ValueError("the body is not a JSON object")
        return req

    def do_POST(self):
        if self.path == "/v1/documents":
            return self.new_document() if self.trusted() else None
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            return self.refuse(404, "no such endpoint")
        if not self.authorized():
            return
        try:
            req = self.asked_json()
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
                inside, Calls(tools), drawing({} if cfg.fixed_draw else req, cfg))

    def typing(self, req, chat, text):
        """A chat's last question as far as it is typed; text: the chat's as if it were whole."""
        last = req["messages"][-1] if chat and self.server.cfg.family == "qwen4" else {"role": "none"}
        if last.get("role", "user") != "user":
            raise ValueError("typing: only a chat of Qwen4 whose last message is the user's")
        end = text.rindex("<|im_end|>\n<|im_start|>assistant\n<think>")
        try:
            told = self.server.engine.read_ahead(text[:end], end - len(text_of(last.get("content"))), self.who, self.connection)
        except EngineGone as e:
            lost(self.server.engine, e)
            return self.ends()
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
            if eng.yields:
                eng.stop()
        with eng.lock:
            with eng.count:
                eng.waiting -= 1
            if eng.leaving:
                return self.ends()
            if self.gone():
                self.close_connection = True
                sys.stderr.write("%s left before its turn\n" % rid)
                return
            t_start = time.time()
            first, end, client = None, None, True
            try:
                with contextlib.closing(eng.answer(text, max_tokens, 0, draw[0], self.connection, self.who, chat)) as events:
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
            except ClientLeft:
                self.close_connection = True
                sys.stderr.write("%s left while the board cooled down\n" % rid)
                return
            except EngineGone as e:
                lost(eng, e)
            cut = (eng.leaving or eng.stuck) and (end is None or end["stop"] in (STOPPED, CUT) and not out.hit)
            if cut and first is None:
                return self.ends()
            if end is None:                             # (in the middle of a stream: it breaks off)
                self.close_connection = True
                return
            r, c = out.flush()
            c = calls.add(c)
            left, made = calls.end()
            c += left
            said.append(c)
            if chat and cfg.family == "qwen4" and end["stop"] != CUT:
                eng.mark(text, out.answer(), end["prompt_tokens"], end["completion_tokens"])
        finish = "tool_calls" if made else "stop" if out.hit else "length" if cut else STOPS.get(end["stop"], "stop")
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
        if end["cooled_s"] is not None:
            timings["cooled_ms"] = round(end["cooled_s"] * 1e3, 2)
        if end["rested_ms"]:
            timings["rested_ms"] = end["rested_ms"]
        held = "; %(talks)d chats kept: %(tokens)d tokens, %(mib)d MiB" % eng.held if eng.talks > 1 else ""
        if held and end["given_up"]:
            held += ", %d given up for this one" % end["given_up"]
        if end["rested_ms"] >= 500:
            held = ", %.1f s of rests" % (end["rested_ms"] / 1e3) + held
        if end["cooled_s"] and end["cooled_s"] >= 0.5:
            held = ", after %.0f s of cooling down" % end["cooled_s"] + held
        if end["from_file"]:
            timings["from_file"] = True
        sys.stderr.write("%s %d+%d tokens (%d of them not run again%s), first token %.0f ms, %s%s%s\n" % (
            rid, usage["prompt_tokens"], usage["completion_tokens"], end["cached_tokens"], ", a document's from its file" * end["from_file"],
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
        return has_left(self.connection)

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


class Listener(ThreadingHTTPServer):
    """The server's socket. A signal that asks for the end is seen between two connections, half a second later at most:
    in the middle of one its thread would be there and its socket gone, or neither."""
    daemon_threads = True
    asked = False

    def service_actions(self):
        if self.asked:
            raise KeyboardInterrupt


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
    ap.add_argument("--fixed-draw", action="store_true", help="every answer is drawn as these options say (greedy without "
                    "--temp), whatever settings its request names")
    ap.add_argument("--cool", type=float, default=0, metavar="C", help="a long prompt is read in parts, and before each of them, and "
                    "before every answer, the system's hottest thermal zone cools down to C degrees Celsius (default: no waiting)")
    ap.add_argument("--docs", default="", metavar="DIR", help="keep documents that chats begin with in this folder "
                    "(POST /v1/documents)")
    ap.add_argument("--docs-most", type=int, default=8192, metavar="MIB", help="with --docs: no more than that in all (default 8192)")
    ap.add_argument("--docs-spare", type=int, default=4096, metavar="MIB", help="with --docs: so much stays free on its disk "
                    "(default 4096)")
    ap.add_argument("--docs-key", default=os.environ.get("ASM_LLM_DOCS_KEY", ""),
                    help="with --docs: 'Authorization: Bearer KEY' for /v1/documents from anywhere; without it only this "
                    "machine's own requests (default: $ASM_LLM_DOCS_KEY)")
    ap.add_argument("engine_args", nargs="*", help="more options for asm-llm after --")
    cfg = ap.parse_args()
    if not 0 <= cfg.keep_script < float("inf"):
        ap.error("--keep-script: 0 or a positive number")
    if cfg.cool and not 20 <= cfg.cool <= 110:
        ap.error("--cool: 20 to 110 degrees")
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
    engine.cool_to = cfg.cool
    if cfg.docs:
        try:
            if not engine.state_bytes:
                raise ValueError("only with a model file of .asmbin v6 or v7")
            engine.documents = Documents(cfg.docs, engine, cfg.docs_most, cfg.docs_spare)
        except (OSError, ValueError) as e:
            engine.p.stdin.close()
            sys.exit("serve.py: --docs: %s" % e)
    others = set(range(os.cpu_count() or 1)) - (cpus or set())
    if cpus and others:                 # this process (a few wakeups per token)
        os.sched_setaffinity(0, others) # off the engine's cores: a preempted
                                        # thread of a decode job holds up all
    n = engine.talks if engine.talks > 1 else 0
    room = ", %d chats in at most %d MiB" % (n, (engine.ctx * engine.row_bytes + (3 + n) * engine.state_bytes) >> 20) if n else ""
    sys.stderr.write("%s ready in %.1f s: ctx %d%s, npu %d, npu attention %d, %d threads; http://%s:%d/v1\n" % (
        cfg.name, time.time() - t0, engine.ctx, room, engine.npu, engine.npu_attention, engine.threads, cfg.host,
        cfg.port))
    httpd = Listener((cfg.host, cfg.port), Handler)
    httpd.engine, httpd.cfg = engine, cfg

    def ends(*_):
        if engine.leaving:
            raise KeyboardInterrupt
        httpd.asked = True
    signal.signal(signal.SIGTERM, ends)
    signal.signal(signal.SIGINT, ends)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    sys.stderr.write("%s ends when the engine has done the part of the request that it is at\n" % cfg.name)
    httpd.server_close()
    with contextlib.suppress(KeyboardInterrupt):    # (asked once more: the engine is left to end alone)
        engine.leave()
        t0 = time.monotonic()                       # who has an answer gets the end of it
        for t in threading.enumerate():
            if t is not threading.main_thread():
                with contextlib.suppress(RuntimeError):     # (one that another thread is just starting)
                    t.join(max(t0 + 2 - time.monotonic(), 0))


if __name__ == "__main__":
    main()
