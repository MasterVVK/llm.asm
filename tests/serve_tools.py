#!/usr/bin/env python3
"""serve_tools.py [serve.py]: tools in scripts/serve.py with Qwen4's template: the text of a chat with tools, calls and
their results, and the calls in an answer, whatever pieces it comes in, with a stream and without. The engine is a
stand-in (this file, run by serve.py) that answers with the text of $FAKE_ANSWER, a few characters a token."""
import http.client, importlib.util, json, os, random, socket, struct, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = [{"type": "function", "function": {"name": "weather", "description": "Погода", "parameters": {"type": "object", "properties": {
    "city": {"type": "string"}, "days": {"type": "integer"}, "wind": {"type": "boolean"}, "at": {"anyOf": [{"type": "object"}, {"type": "null"}]}}}}},
    {"name": "write", "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "tags": {"type": "array"}}}}]
CALL_1 = "<tool_call>\n<function=weather>\n<parameter=city>\nПермь\n</parameter>\n<parameter=days>\n3\n</parameter>\n" \
         "<parameter=wind>\nTrue\n</parameter>\n<parameter=at>\nnull\n</parameter>\n</function>\n</tool_call>"
CALL_2 = "<tool_call>\n<function=write>\n<parameter=text>\n\na <b> </parameter> of 5\n\n</parameter>\n<parameter=tags>\n" \
         "[\"x\", 2]\n</parameter>\n</function>\n</tool_call>"
ARGS_1 = {"city": "Пермь", "days": 3, "wind": True, "at": None}
ARGS_2 = {"text": "\na <b> </parameter> of 5\n", "tags": ["x", 2]}


def engine():
    """`asm-llm --serve` as serve.py sees it (tests/serve_check.py has the whole of it)."""
    i, o = sys.stdin.buffer, sys.stdout.buffer
    o.write(struct.pack("<6I", 0xFFFFFFFD, 248320, 2048, 0, 0, 4)); o.flush()
    while i.read(4) == b"REQ1":
        n, limit, flags = struct.unpack("<III", i.read(12))
        text = i.read(n)
        open(os.environ["FAKE_LOG"], "ab").write(text + b"\0")
        b = open(os.environ["FAKE_ANSWER"], "rb").read()
        k = 0
        for at in range(0, len(b), 7):          # (cuts characters too)
            o.write(struct.pack("<II", 1000, len(b[at:at + 7])) + b[at:at + 7]); k += 1
        o.write(struct.pack("<IIIIQQII", 0xFFFFFFFF, 0, 50, k, 10 ** 8, 10 ** 8, 0, 0)); o.flush()


def check(what, got, want):
    if got != want:
        print("WRONG", what, "\n  got ", repr(got), "\n  want", repr(want))
        check.bad += 1


check.bad = 0


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "scripts", "serve.py")
    spec = importlib.util.spec_from_file_location("serve", path)
    serve = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(serve)

    # the text of a chat, as the model's template (tokenizer.chat_template of its GGUF) renders it
    calls = [{"id": "a", "function": {"name": "weather", "arguments": json.dumps(ARGS_1)}},
             {"id": "b", "function": {"name": "write", "arguments": ARGS_2}}]
    chat = [{"role": "user", "content": "?"}, {"role": "assistant", "content": " One. ", "tool_calls": calls},
            {"role": "tool", "tool_call_id": "b", "content": "ok"}, {"role": "tool", "tool_call_id": "a", "content": "+5"}]
    text = serve.chat_prompt_q4(chat, "off", TOOLS)
    check("the tools", text[:text.index("<|im_end|>")], "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\n"
          "You may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within "
          "<tools></tools> XML tags:\n<tools>\n" + "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in (
              TOOLS[0], {"type": "function", "function": TOOLS[1]})) + "</tools>\n\nIf you choose to call a function, use exactly "
          "this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
          "</function>\n</tool_call>")
    check("the chat", text[text.index("<|im_end|>\n") + 11:], "<|im_start|>user\n?<|im_end|>\n<|im_start|>assistant\n<think></think>One."
          + CALL_1.replace("True", "true") + CALL_2 + "<|im_end|>\n<|im_start|>tool\n+5\n<|im_end|>\n<|im_start|>tool\nok\n<|im_end|>\n"
          "<|im_start|>assistant\n<think></think>")

    # an answer in pieces of any length
    r = random.Random(1)
    cut = CALL_1[:-9]
    for answer, said, want in (("Look:" + CALL_1 + CALL_2, "Look:", [ARGS_1, ARGS_2]), (CALL_2, "", [ARGS_2]), ("a < b <tool", "a < b <tool", []),
                               ("x" + CALL_1 + "\n" + cut, "x\n" + cut, [ARGS_1]), ("<tool_call>\nno\n</tool_call>", "<tool_call>\nno\n</tool_call>", [])):
        for _ in range(300):
            c, got, at = serve.Calls(TOOLS), "", 0
            while at < len(answer):
                n = r.choice((1, 2, 3, 9, 40))
                got, at = got + c.add(answer[at:at + n]), at + n
            left, made = c.end()
            check("the text of " + repr(answer[:20]), got + left, said)
            check("the calls of " + repr(answer[:20]), [json.loads(m["function"]["arguments"]) for m in made], want)
            if check.bad:
                break
    c = serve.Calls(None)                       # no tools: the text as it is
    check("no tools", c.add(CALL_1) + c.end()[0], CALL_1)

    # over HTTP
    with tempfile.TemporaryDirectory() as d:
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        open(d + "/m.asmbin", "wb").write(b"ASML\x07\0\0\0")
        open(d + "/engine", "w").write("#!/bin/sh\nexec %s %s engine\n" % (sys.executable, os.path.abspath(__file__)))
        os.chmod(d + "/engine", 0o755)
        env = dict(os.environ, FAKE_ANSWER=d + "/answer", FAKE_LOG=d + "/log")
        p = subprocess.Popen([sys.executable, path, "--engine", d + "/engine", "--model", d + "/m.asmbin", "--port", str(port)],
                             env=env, stderr=subprocess.DEVNULL)

        def ask(**kw):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            c.request("POST", "/v1/chat/completions", json.dumps(dict({"messages": [{"role": "user", "content": "?"}]}, **kw)))
            a = c.getresponse()
            return a.status, a.read().decode()
        try:
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", port), 1).close()
                    break
                except OSError:
                    time.sleep(0.1)
            open(d + "/answer", "w").write("Смотрю." + CALL_1 + CALL_2)
            code, b = ask(tools=TOOLS)
            m = json.loads(b)["choices"][0]
            check("an answer", [m["message"]["content"], m["finish_reason"], [json.loads(x["function"]["arguments"]) for x in m["message"]["tool_calls"]],
                                [x["function"]["name"] for x in m["message"]["tool_calls"]], len({x["id"] for x in m["message"]["tool_calls"]})],
                  ["Смотрю.", "tool_calls", [ARGS_1, ARGS_2], ["weather", "write"], 2])
            code, b = ask(tools=TOOLS, stream=True)
            ev = [json.loads(x[6:])["choices"][0] for x in b.split("\n") if x.startswith("data: {")]
            made = [t for e in ev for t in e["delta"].get("tool_calls", [])]
            check("a stream", ["".join(e["delta"].get("content", "") for e in ev), ev[-1]["finish_reason"], [t["index"] for t in made],
                               [json.loads(t["function"]["arguments"]) for t in made]], ["Смотрю.", "tool_calls", [0, 1], [ARGS_1, ARGS_2]])
            code, b = ask(tools=TOOLS, tool_choice="none")
            m = json.loads(b)["choices"][0]
            check("tool_choice none", [m["message"]["content"], m["finish_reason"]], ["Смотрю." + CALL_1 + CALL_2, "stop"])
            check("its prompt has no tools", b"# Tools" in open(d + "/log", "rb").read().split(b"\0")[-2], False)
            open(d + "/answer", "w").write(CALL_2)
            m = json.loads(ask(tools=TOOLS)[1])["choices"][0]["message"]
            check("a call alone", [m["content"], len(m["tool_calls"])], [None, 1])
            open(d + "/answer", "w").write("Plain <tool")
            check("no call", json.loads(ask(tools=TOOLS)[1])["choices"][0]["message"], {"role": "assistant", "content": "Plain <tool"})
            for bad in (dict(tools=TOOLS, tool_choice="required"), dict(tools=["x"]), dict(tools={"a": 1}), dict(messages=[
                    {"role": "user", "content": "?"}, {"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}])):
                check("refused: " + json.dumps(bad)[-60:], ask(**bad)[0], 400)
        finally:
            p.terminate()
            p.wait()
    print("tools: %s" % ("%d wrong" % check.bad if check.bad else "all right"))
    sys.exit(bool(check.bad))


if __name__ == "__main__":
    engine() if sys.argv[1:] == ["engine"] else main()
