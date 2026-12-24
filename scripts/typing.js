// typing.js: the page's side of a question that is read while it is typed ("typing": true of scripts/serve.py, Qwen4):
// the first word of the answer comes sooner, for most of the question has been read when it is sent. No libraries; a
// module for a browser or Node 18 and later.
//
//   import { ReadAhead } from "./typing.js";
//   const visitor = crypto.randomUUID();                 // behind a proxy all visitors come from one address
//   const body = text => ({ messages: [...said, { role: "user", content: text }], prompt_cache_key: visitor });
//   const ahead = new ReadAhead("/v1/chat/completions", body);
//   input.addEventListener("input", () => ahead.typed(input.value));
//   async function send(text) {
//     ahead.sent();                                      // no more parts of it
//     const answer = await fetch("/v1/chat/completions", { method: "POST", headers: { "Content-Type": "application/json" },
//                                                          body: JSON.stringify({ ...body(text), stream: true }) });
//     // ... show the answer, add both to said, then
//     ahead.next();                                      // also when another chat is opened
//   }
//
// body(text) has to give what the question itself will be sent with: the same messages before it, tools, reasoning_effort
// and prompt_cache_key; and text just as it will be sent (when the page trims it, trim it at its start here too). Nothing
// else hangs on these requests: when one fails, is refused or comes late, the question is only read when it is sent.

// The end of the last whole word: a space after a word (up to there the tokens stay the same whatever follows), or -1.
function lastEnd(text) {
  for (let i = text.length - 1; i > 0; i--)
    if (text[i] === " " && /\S/.test(text[i - 1])) return i;
  return -1;
}

export class ReadAhead {
  // least: so many new characters are worth a request while the typing goes on; pause: after so many ms without a letter
  // any whole word is; again: the ms to wait when the server is busy with others, tries: how often in a row
  constructor(url, body, { headers = {}, least = 24, pause = 400, again = 1000, tries = 20, fetch = (...a) => globalThis.fetch(...a) } = {}) {
    Object.assign(this, { url, body, headers, least, pause, again, tries, fetch, able: true, turn: 0, running: false });
    this.next();
  }

  // A new question begins (after an answer, or in another chat).
  next() {
    clearTimeout(this.timer);
    Object.assign(this, { turn: this.turn + 1, open: true, text: "", done: "", begun: false, busy: 0 });
  }

  // The question goes out now: a part that is being read is not broken off, the server uses it.
  sent() {
    clearTimeout(this.timer);
    this.open = false;
  }

  // The text as it is now, at every change of it.
  typed(text) {
    this.text = text;
    this.busy = 0;
    this.plan();
  }

  plan(wait = 0) {
    clearTimeout(this.timer);
    if (!this.able || !this.open || this.running) return;
    if (!this.text.startsWith(this.done)) this.done = "";          // changed before the place that was read
    const more = lastEnd(this.text) - this.done.length;
    // with the first letter the server can read what comes before the question
    if (this.begun ? more <= 0 : !/^\S/.test(this.text)) return;
    if (!wait && this.begun && more < this.least) wait = this.pause;
    if (wait) this.timer = setTimeout(() => this.ask(), wait);
    else this.ask();
  }

  async ask() {
    const { turn, text } = this, had = this.done.length;
    let wait = 0;
    this.running = true;
    try {
      // max_tokens: a server that does not know "typing" then answers with a single token, and is not asked again
      const r = await this.fetch(this.url, { method: "POST", headers: { "Content-Type": "application/json", ...this.headers },
        body: JSON.stringify({ ...this.body(text), typing: true, stream: false, max_tokens: 1, max_completion_tokens: undefined }) });
      if (r.status >= 500) throw new Error(r.status);              // (a proxy whose server is away)
      const a = await r.json();
      if (a.object !== "chat.typing") this.able = false;
      else if (turn === this.turn) {
        if (a.busy) {
          if (++this.busy > this.tries) return void (this.running = false);   // until the next letter
          wait = this.again;
        } else {
          this.begun = true;
          this.done = [...text].slice(0, a.read).join("");         // (read counts characters, not UTF-16 units)
          if (this.done.length <= had && this.text === text) return void (this.running = false);
        }
      }
    } catch {
      if (turn === this.turn) this.open = false;                   // no connection: not for this question
    }
    this.running = false;
    this.plan(wait);
  }
}
