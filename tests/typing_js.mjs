// node typing_js.mjs: scripts/typing.js (a question read while it is typed, the page's side) against scripts/serve.py with
// the stand-in engine of serve_check.py: typed letter by letter, changed on the way, pasted; a server that is busy, one
// that does not know "typing", one that is away. Node 18 or later and python3.
import { spawn } from "node:child_process";
import { mkdtempSync, copyFileSync, readFileSync, writeFileSync, chmodSync, rmSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
const tests = dirname(fileURLToPath(import.meta.url)), scripts = join(tests, "../scripts");
const sleep = ms => new Promise(r => setTimeout(r, ms));
let bad = 0;
const check = (ok, what) => { bad += !ok; console.log((ok ? "ok: " : "WRONG: ") + what); };

const dir = mkdtempSync(join(tmpdir(), "typing-"));
copyFileSync(scripts + "/typing.js", dir + "/typing.mjs");       // (Node takes a .js for a module only in a package that says so)
const { ReadAhead } = await import(dir + "/typing.mjs");
writeFileSync(dir + "/model", Buffer.concat([Buffer.from("ASML"), Buffer.from([7, 0, 0, 0])]));
writeFileSync(dir + "/engine", `#!/bin/sh\nexec python3 ${tests}/serve_check.py engine "$@"\n`); chmodSync(dir + "/engine", 0o755);
const port = await new Promise(r => { const s = createServer().listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => r(p)); }); });
const server = spawn("python3", [scripts + "/serve.py", "--engine", dir + "/engine", "--model", dir + "/model", "--port", String(port), "--talks", "3"],
  { env: { ...process.env, FAKE_LOG: dir + "/log", PYTHONDONTWRITEBYTECODE: "1" }, stdio: "ignore" });
const url = `http://127.0.0.1:${port}/v1/chat/completions`;
for (let i = 0; i < 100; i++) { try { await fetch(`http://127.0.0.1:${port}/health`); break; } catch { await sleep(50); } }

let seen = [], live = 0, most = 0;                               // the requests of the page, and how many at once
const watched = async (u, o) => {
  const q = { body: JSON.parse(o.body), t: Date.now() }; seen.push(q); most = Math.max(most, ++live);
  try { const r = await fetch(u, o); q.status = r.status; q.told = await r.clone().json(); return r; } finally { live--; }
};
const user = t => ({ role: "user", content: t });
let said = [];
const body = who => text => ({ messages: [...said, user(text)], prompt_cache_key: who });
const send = async (who, text) => (await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body(who)(text)) })).json();
const page = (who, o = {}) => { seen = []; most = 0; return new ReadAhead(url, body(who), { fetch: watched, least: 12, pause: 60, again: 80, ...o }); };
const letters = async (a, text, from = 0, ms = 12) => { const all = [...text]; for (let i = from + 1; i <= all.length; i++) { a.typed(all.slice(0, i).join("")); await sleep(ms); } };
const kept = mark => readFileSync(dir + "/log", "utf8").split("\n").some(l => l.startsWith(mark + " ") && l.includes(" keep "));  // went on from what was read
const idle = async a => { for (let n = 0; n < 6; n = live || a.running ? 0 : n + 1) await sleep(40); };

try {
  const Q = "Почему небо голубое? Ответь одним 🙂 предложением [q1]";
  let a = page("v1");
  await letters(a, Q); await idle(a);
  check(a.done === Q.slice(0, Q.lastIndexOf(" ")), `typed letter by letter: read up to the last word: ${JSON.stringify(a.done)} in ${seen.length} requests`);
  check(most === 1 && seen.every(q => q.told.object === "chat.typing" && q.body.max_tokens === 1), "one request at a time, all of them parts of a question");
  a.sent(); let r = await send("v1", Q), n = seen.length;
  check(r.choices[0].message.content.includes("q1") && kept("q1"), "the question itself: its own answer, and it goes on from what was read");
  a.typed("more text here, and more "); await sleep(200);
  check(seen.length === n, "nothing is read between the question and its answer's end");

  said = [user(Q), { role: "assistant", content: r.choices[0].message.content }]; a.next();
  const P = "А почему на закате оно красное, и всегда ли так бывает [q2]";
  await letters(a, P.slice(0, 20)); await letters(a, "А почему на рассвете оно "); a.typed(P); await idle(a);
  check(a.done === P.slice(0, P.lastIndexOf(" ")), "changed on the way: read up to the last word of the new text");
  a.sent(); r = await send("v1", P);
  check(r.choices[0].message.content.includes("q2") && kept("q2"), "the second question: its own answer, and it goes on too");

  said = []; a = page("v1"); const L = Array(40).fill("слово за словом, и ещё одно").join(" ") + " [q3]";
  a.typed(L); await idle(a);
  check(a.done === L.slice(0, L.lastIndexOf(" ")) && seen.length > 3, `a long text pasted: read in ${seen.length} requests, one after another (${most} at once)`);
  n = seen.length; a.typed(L); await idle(a); check(seen.length === n, "nothing new: nothing is asked");

  a = page("v1"); a.typed("  "); await idle(a); check(seen.length === 0, "only spaces: nothing is asked");
  a.typed("Слово"); await idle(a); a.typed("Словосочетание"); await idle(a); check(seen.length === 1, `a single word: ${seen.length} request`);
  a.typed("x".repeat(500)); await idle(a); check(seen.length <= 2, `a long text without spaces: ${seen.length} requests in all`);

  a = page("v1", { again: 300 }); const other = send("v5", "[long-1]"); await sleep(150);
  a.typed("Пока сервер занят другим "); await sleep(700); const busy = seen.filter(q => q.told?.busy).length;
  await other; await sleep(400); await idle(a);
  check(busy > 0 && a.done === "Пока сервер занят другим", `the server is busy with another: asked again (${busy} times), then read`);

  a = page("v1", { again: 40, tries: 3 }); const third = send("v5", "[long-2]"); await sleep(150); a.typed("Никто не ждёт вечно "); await sleep(500);
  check(seen.length === 4, `a server that stays busy: asked ${seen.length} times, then not before the next letter`); await third;
  a = page("v1"); a.typed("Вопрос уходит, пока его часть [q6] читают"); a.sent(); n = seen.length;
  r = await send("v1", "Вопрос уходит, пока его часть читают [q6]"); await idle(a);
  check(r.choices[0].message.content.includes("q6") && kept("q6") && seen.length === n, "sent while a part is being read: the answer is its own, no more parts");

  let k = 0; const plain = async () => (k++, new Response(JSON.stringify({ object: "chat.completion", choices: [] }), { status: 200 }));
  a = new ReadAhead(url, body("w"), { fetch: plain, pause: 10 }); await letters(a, "a server that knows nothing of it "); a.next(); await letters(a, "and again another text ");
  check(k === 1, `a server without this: asked ${k} time`);
  k = 0; let up = false; const away = async () => (k++, up ? new Response(JSON.stringify({ object: "chat.typing", read: 3 }), { status: 200 }) : new Response("away", { status: 502 }));
  a = new ReadAhead(url, body("w"), { fetch: away, pause: 10 }); await letters(a, "one two three four five "); const k1 = k; up = true; a.next(); a.typed("six seven "); await sleep(50);
  check(k1 === 1 && k > 1, `a proxy whose server is away: asked ${k1} time for that question, again for the next one`);
  a = new ReadAhead("http://127.0.0.1:9/", body("w"), {}); a.typed("no connection at all "); await sleep(100); check(!a.running && !a.open, "no connection: no error reaches the page");
} finally { server.kill(); rmSync(dir, { recursive: true }); }
console.log("wrong:", bad); process.exit(bad ? 1 : 0);
