#!/usr/bin/env python3
"""serve_files.py ENGINE_CMD: the beginning of conversations in a file (aarch64/tkfile.s): the state after a document is written
(flags bits 20 and 21) and prompts begin with it (bit 20), in the engine that wrote it and in others. Every answer and the logits
after its prompt have to be those of an engine that has the document in memory, a file that is written once more has to be the
same bytes, and a file that is not whole, or of another text, engine or name, must change nothing but the time.

ENGINE_CMD is the command line of `asm-llm ...` with a v6 or v7 file (without --serve and --dump-logits; under QEMU as well), with
--talks 1 or without it. IDS names a file with the tokens of a chat's first prompt (<|im_start|>user .. <|im_end|> ..
<|im_start|>assistant ..), of which the texts are made; DOC (45): the document's tokens; OTHER: a word that ENGINE_CMD gets
beside it for an engine of another kind (say "--kv f32"), whose rows are others; KEEP: a folder for the files (they stay there).
A document of fewer than 64 tokens needs an engine that was built with a smaller SRV_SNAP_MIN (main.s)."""
import hashlib, os, struct, subprocess, sys, tempfile, zlib

IDS, PART, FILE, SAVE, ONE, FROM0, KEEP, TALK = 1 << 16, 1 << 18, 1 << 20, 1 << 21, 1 << 22, 1 << 14, 1 << 13, 1 << 19
SUMS, TOKS = 4096, 20480                                            # of the file (tkfile.s)
D = os.environ.get("KEEP") or tempfile.mkdtemp(prefix="serve_files.")
bad = 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print(("ok    " if ok else "WRONG ") + what, more, flush=True)


class Engine:
    def __init__(self, cmd, name):
        self.lg, self.name = os.path.join(D, name + ".logits"), name
        self.err = open(os.path.join(D, name + ".err"), "w")
        self.p = subprocess.Popen(cmd + ["--serve", "--dump-logits", self.lg], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        ready = self.u32(8)
        self.row, self.state = ready[6], ready[7]

    def u32(self, n):
        b = self.p.stdout.read(4 * n)
        if len(b) != 4 * n: sys.exit(f"{self.name}: the engine closed its output")
        return struct.unpack(f"<{n}I", b)

    def ask(self, ids, n=2, flags=0, path=None, name=None, part=None):
        """name: the bytes of a name as they go (with their number), else path's; part: the most tokens to run"""
        if os.path.exists(self.lg): os.remove(self.lg)
        body = struct.pack(f"<{len(ids)}I", *ids)
        if part: body = struct.pack("<I", part) + body; flags |= ONE
        if path or name:
            b = os.fsencode(path or "") + b"\0"
            body = (name or struct.pack("<I", len(b)) + b) + body
            flags |= FILE
        self.p.stdin.write(b"REQ1" + struct.pack("<III", len(body), n, flags | IDS) + body); self.p.stdin.flush()
        out = []
        while True:
            t, k = self.u32(2)
            if t == 0xFFFFFFFE: return ("error", k, self.u32(2)[0])
            if t == 0xFFFFFFFF: end = self.u32(12); break
            self.p.stdout.read(k); out.append(t)
        lg = hashlib.md5(open(self.lg, "rb").read()).hexdigest() if os.path.exists(self.lg) else ""
        return {"tokens": out, "logits": lg, "stop": k, "n": end[0], "file": end[6] >> 1 & 3, "talk": end[6] >> 8, "kept": end[7], "s": (end[2] | end[3] << 32) / 1e9}

    def save(self, ids, path, most=0):
        open(path, "wb").close()
        return self.ask(ids, most, SAVE, path)

    def end(self):
        self.p.stdin.close()
        return self.p.wait()


def same(a, b):
    return isinstance(a, dict) and isinstance(b, dict) and (a["tokens"], a["logits"]) == (b["tokens"], b["logits"])


def sums(path):
    """The file's parts by its own numbers: -> header, pieces' checksums; checks every checksum but the pieces'"""
    b = open(path, "rb").read()
    magic, ident, n, size, pieces, mfrom, tsum, ssum, hsum, zero = struct.unpack("<8s5Q4I", b[:64])
    ok = magic == b"ASMTALK1" and size == len(b) and zlib.crc32(b[:56]) == hsum and zlib.crc32(b[TOKS:TOKS + 4 * n]) == tsum \
        and zlib.crc32(b[SUMS:SUMS + 4 * pieces]) == ssum and mfrom < n and b[64:SUMS].count(0) == SUMS - 64
    return ok, n, pieces, size, struct.unpack(f"<{n}I", b[TOKS:TOKS + 4 * n])


def with_header(b, at, new):
    b = bytearray(b); b[at:at + len(new)] = new; b[56:60] = struct.pack("<I", zlib.crc32(bytes(b[:56]))); return bytes(b)


def main():
    cmd = sys.argv[1:]
    ids = [int(x) for x in open(os.environ["IDS"]).read().replace(",", " ").split()]
    im_start, first, nl = ids[:3]; im_end = im_start + 1            # (so in all the vocabularies of Qwen)
    user, assistant = [ids[i + 1] for i, x in enumerate(ids) if x == im_start][-2:]
    r = [x for x in ids if x < min(im_start, 151000) and x not in (first, user, nl, assistant)]
    k = int(os.environ.get("DOC") or 45)
    turn = lambda role, body: [im_start, role, nl] + body + [im_end, nl]
    doc = turn(r[0], r[1:k - 4])                                    # (any role but the user's)
    ask1, ask2 = ([*turn(user, r[k:k + 6]), im_start, assistant, nl], [*turn(user, r[k + 10:k + 19]), im_start, assistant, nl])
    f1, f2, f3, g1, g3 = (os.path.join(D, x + ".state") for x in ("one", "two", "three", "chat", "chat3"))

    a = Engine(cmd, "a")
    e = a.save(doc, f1)
    check("nothing to write before the text is read", e == ("error", 4, len(doc)), e)
    a.ask(doc, 1, PART)
    e = a.save(doc, f1)
    check("written", isinstance(e, dict) and e["stop"] == 5 and e["n"] == len(doc) and not e["tokens"], e)
    ok, n, pieces, size, toks = sums(f1)
    check("the file's own numbers", ok and list(toks) == doc, f"{n} tokens, {pieces} pieces, {size} bytes; {a.row} a token, {a.state} a state")
    m1 = a.ask(doc + ask1); a.save(doc + ask1, g1); m2 = a.ask(doc + ask2)          # from memory
    check("both from memory", m1["kept"] == m2["kept"] == len(doc) and m1["file"] == m2["file"] == 0, (m1, m2))
    go = doc + ask1 + m1["tokens"] + [im_end, nl] + ask2
    m3 = a.ask(go)
    e = a.save(doc, f2)
    check("written once more, after the chats: the same bytes", isinstance(e, dict) and open(f1, "rb").read() == open(f2, "rb").read(), e)
    e = a.save(doc, f2, 1)
    check("no more than so many MiB", e == ("error", 7, len(doc)), e)
    e = a.save(doc, f2, -(-size // (1 << 20)))
    check("exactly so many are enough", isinstance(e, dict) and e["stop"] == 5, e)
    e = a.ask(doc, 0, SAVE, os.path.join(D, "none", "x"))
    check("a file that is not there", e == ("error", 6, len(doc)), e)
    e = a.ask(doc, 0, SAVE, "/dev/full")
    check("a full disk", e == ("error", 6, len(doc)), e)
    e = a.ask(doc, 0, SAVE)
    check("no name at all", e == ("error", 4, len(doc)), e)
    for what, b in (("no 0 at the name's end", struct.pack("<I", 3) + b"abc"), ("a name of no bytes", struct.pack("<I", 0)),
                    ("a name that is longer than the text", struct.pack("<I", 1 << 30) + b"abc\0")):
        e = a.ask(doc + ask1, 2, 0, name=b)
        check(what, e[:2] == ("error", 4) if isinstance(e, tuple) else False, e)
    check("a ends", a.end() == 0)

    b = Engine(cmd, "b")                                            # another engine: from the file
    e = b.ask(doc + ask1, path=f1)
    check("begins with the file", same(e, m1) and e["file"] == 1 and e["kept"] == len(doc), e)
    e = b.save(doc + ask1, g3)                                      # (all that a talk has: the MTP block's entries too)
    check("the state after the question: the same bytes", isinstance(e, dict) and open(g1, "rb").read() == open(g3, "rb").read(), e)
    one = "--talks" not in cmd or cmd[cmd.index("--talks") + 1] == "1"
    e = b.ask(doc + ask2, path=f1)
    check("memory has it now", same(e, m2) and e["file"] == 2 and e["kept"] == len(doc), e)
    e = b.ask(go, path=f1)
    check("the chat goes on", same(e, m3) and e["file"] == 2 and e["kept"] >= m3["kept"], (e, m3["tokens"], m3["logits"], m3["kept"]))
    e = b.save(doc, f3)
    check("written by the engine that began with it: the same bytes", isinstance(e, dict) and open(f1, "rb").read() == open(f3, "rb").read(), e)
    if one:                                                         # a talk of its own drives the document out
        other = turn(user, r[60:64])
        b.ask(other, 1, FROM0)
        plain = b.ask(doc + ask1)                                   # read from its beginning
        check("without a file it is read", plain["kept"] == 0 and plain["file"] == 0, plain)
        good = open(f1, "rb").read()
        flip = lambda at: good[:at] + bytes([good[at] ^ 0x10]) + good[at + 1:]
        data = (TOKS + 4 * n + 4095) & ~4095
        cases = [("empty", b""), ("not whole", good[:-1]), ("longer", good + b"\0"), ("a bit of the header", flip(17)), ("a bit of the checksums", flip(SUMS + 1)),
                 ("a bit of the tokens", flip(TOKS + 5)), ("a bit of the state", flip(data + 12345)), ("a bit of the last part", flip(size - 4096)),
                 ("another model's", with_header(good, 8, b"\1\2\3\4\5\6\7\0")), ("another number of tokens", with_header(good, 16, struct.pack("<Q", n - 1))),
                 ("no tokens", with_header(good, 16, struct.pack("<Q", 0))), ("too many tokens", with_header(good, 16, struct.pack("<Q", 1 << 40))),
                 ("too many pieces", with_header(good, 32, struct.pack("<Q", 1 << 40))), ("fewer pieces", None), ("another text", None)]
        for what, x in cases:
            if what == "fewer pieces":                              # (its checksums are right)
                x = bytearray(good); x[32:40] = struct.pack("<Q", pieces - 1); x[52:56] = struct.pack("<I", zlib.crc32(good[SUMS:SUMS + 4 * pieces - 4]))
                x = with_header(bytes(x), 32, struct.pack("<Q", pieces - 1))
            if what == "another text":
                t = struct.pack("<I", doc[-3] + 1); at = TOKS + 4 * (n - 3); x = good[:at] + t + good[at + 4:]
                x = with_header(x, 48, struct.pack("<I", zlib.crc32(x[TOKS:TOKS + 4 * n])))
            p = os.path.join(D, "bad.state"); open(p, "wb").write(x)
            b.ask(other, 1, FROM0)
            e = b.ask(doc + ask1, path=p)
            check(f"{what}: not used", same(e, plain) and e["file"] == 3 and e["kept"] == 0, e)
        p = os.path.join(D, "bad.state"); open(p, "wb").write(flip(size - 4096))
        b.ask(other, 1, FROM0); seen = []
        while len(seen) < 20:                                       # (its damage shows once all of it is read: only the first tries that)
            e = b.ask(doc + ask1, path=p, part=16); seen.append((e["kept"], e["n"], e["file"]))
            if e["stop"] != 4: break
        check(f"a bit of the last part, for a text that is read in parts: {seen}",
              same(e, plain) and all(f == 3 for *_, f in seen) and [k for k, *_ in seen] == [0] + [m for _, m, _ in seen[:-1]], e)
        os.unlink(p); os.symlink(f1, p)
        for what, x in (("a file that is not there", os.path.join(D, "none")), ("a folder", D), ("a link", p)):
            b.ask(other, 1, FROM0)
            e = b.ask(doc + ask1, path=x)
            check(f"{what}: not used", same(e, plain) and e["file"] == 3 and e["kept"] == 0, e)
        os.unlink(p)
        b.ask(other, 1, FROM0)
        e = b.ask(doc + ask1, 2, FROM0, f1)
        check("from position 0 in spite of the file", same(e, plain) and e["kept"] == 0 and e["file"] == 0, e)
        b.ask(other, 1, FROM0)
        e = b.ask(doc, 1, 0, f1)
        check("a prompt of no more than the file's tokens", e["kept"] == 0 and e["file"] == 3, e)
        b.ask(other, 1, FROM0)
        e = b.ask(doc + ask1, path=f1)
        check("and the file is good after all that", same(e, m1) and e["file"] == 1 and e["kept"] == len(doc), e)
        open(p, "wb").write(good)                                   # (a damaged one with the same checksums was there)
        b.ask(other, 1, FROM0); b.ask(doc + ask1, 1, path=p)
        b.ask(other, 1, FROM0); x = b.ask(doc[:-(len(doc) // 4)], 1)
        e = b.ask(doc + ask1, path=p)
        check("whole again, for a text that memory has the beginning of", same(e, m1) and e["file"] == 1 and e["kept"] == len(doc), (x["n"], e))
    else:                                                           # two damaged files, their texts read in parts in turn, and what
        other, doc2 = turn(user, r[60:64]), turn(r[0], r[::-1][:k - 5])                                  # another talk has is written between
        b.ask(doc2, 1, PART); b.save(doc2, f2)
        texts, names, seen, last = (doc + ask1, doc2 + ask2), [os.path.join(D, x + ".state") for x in ("bad1", "bad2")], ([], []), [None, None]
        for x, y in zip((f1, f2), names):
            x = bytearray(open(x, "rb").read()); x[-4096] ^= 0x10; open(y, "wb").write(x)
        c = Engine(cmd, "c4"); c.ask(other, 1, PART); wrote = []
        for _ in range(12):
            for i in (0, 1):
                if last[i] is None or last[i]["stop"] == 4:
                    last[i] = c.ask(texts[i], path=names[i], part=16); seen[i].append((last[i]["kept"], last[i]["n"], last[i]["file"]))
            wrote.append(isinstance(c.save(other, f3), dict))       # (with two talks the third one is gone)
        check(f"two damaged files, their texts read in parts in turn: {seen}, {sum(wrote)} times another talk written", (all(wrote) or cmd[cmd.index("--talks") + 1] == "2") and all(x["stop"] != 4 and all(f == 3 for *_, f in s) and
              [k for k, *_ in s] == [0] + [m for _, m, _ in s[:-1]] for s, x in zip(seen, last)) and ("--npu" in cmd or same(last[0], m1)), last)
        check("c4 ends", c.end() == 0)
    t = b.ask(doc[:12] + turn(user, r[60:64]), 1, FROM0)["talk"]    # a chat that has the document's beginning only, and one
    e = b.ask([12, t] + (doc + ask1)[12:], 2, KEEP | TALK, f1)      # that goes on from there: the file has more of it
    check("a file for a text that goes on from a talk", same(e, m1) and e["file"] in ((1,) if one else (1, 2)) and e["kept"] == len(doc), e)
    check("b ends", b.end() == 0)
    at = cmd.index("-c") + 1 if "-c" in cmd else 0
    if at:
        c = Engine(cmd[:at] + [str(2 * int(cmd[at]))] + cmd[at + 1:], "c2")
        e = c.ask(doc + ask1, path=f1)
        check("an engine with a KV cache of another size", same(e, m1) and e["file"] == 1 and e["kept"] == len(doc), e)
        check("c2 ends", c.end() == 0)
    if "--mtp-spec" in cmd:                                         # (its states lack the MTP block's entries, that one's have them)
        c = Engine([x for x in cmd if x != "--mtp-spec"], "c3")
        e = c.ask(doc + ask1, path=f1)
        check("an engine without the MTP block's drafts: not used", e["file"] == 3 and e["kept"] == 0 and e["tokens"] == m1["tokens"], e)
        check("c3 ends", c.end() == 0)
    if os.environ.get("OTHER"):
        c = Engine(cmd + os.environ["OTHER"].split(), "c")
        e = c.ask(doc + ask1, path=f1)
        check(f"an engine with {os.environ['OTHER']}: not used", e["file"] == 3 and e["kept"] == 0, e)
        check("c ends", c.end() == 0)
    print("FILES_DONE", "wrong", bad)
    sys.exit(bad > 0)


main()
