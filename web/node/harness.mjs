// Node harness for the browser engines: runs an engine worker script (Hams's engine/worker.js for TinyASR, or
// tinydam's web/tinydam-worker.js) through its page protocol on WAV files, with no browser.
//
//   node web/node/harness.mjs --worker W.js --wasm E.wasm [--mt E-mt.wasm --threads N] [--helper helper.js]
//        --model ar.tzf --vad silero_vad.onnx [--mode file|live|both] [--real-clock] [--out DIR]
//        [--spk-model M.campp16 --speakers auto|N] FILE.wav:LANG ...
//
// file: one `file` message (5 s pushes inside the worker), the words of every commit. live: `start`, the audio in
// 640-sample chunks (the page's AudioWorklet sends 640 to 680), `stop`; every event. The decoding clock is held at 0
// (the same live schedule on every machine) unless --real-clock. Writes DIR/NAME.json per file and prints a line each.
// With --speakers (tinydam's worker only): file_labels (a speaker per file word), live_prov (each live word's
// provisional speaker) and live_labels (the final ones).
import { Worker } from "node:worker_threads";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const opt = { mode: "both", threads: 1, out: null, realClock: false };
const inputs = [];
for (let i = 0; i < args.length; i++) {
  const a = args[i];
  if (a === "--worker") opt.worker = args[++i];
  else if (a === "--wasm") opt.wasm = args[++i];
  else if (a === "--mt") opt.mt = args[++i];
  else if (a === "--threads") opt.threads = +args[++i];
  else if (a === "--helper") opt.helper = args[++i];
  else if (a === "--model") opt.model = args[++i];
  else if (a === "--vad") opt.vad = args[++i];
  else if (a === "--mode") opt.mode = args[++i];
  else if (a === "--out") opt.out = args[++i];
  else if (a === "--real-clock") opt.realClock = true;
  else if (a === "--repeat") opt.repeat = +args[++i];
  else if (a === "--spk-model") opt.spkModel = args[++i];
  else if (a === "--speakers") opt.speakers = args[++i];
  else inputs.push(a);
}
if (!opt.worker || !opt.wasm || !opt.model || !opt.vad || inputs.length === 0) {
  console.error("usage: harness.mjs --worker W.js --wasm E.wasm [--mt E-mt.wasm --threads N] --model M --vad V [--mode file|live|both] [--out DIR] FILE.wav:LANG ...");
  process.exit(2);
}

function readWav(p) {
  const b = fs.readFileSync(p);
  let o = 12, data = null, fmt = null;
  while (o + 8 <= b.length) {
    const id = b.toString("ascii", o, o + 4), n = b.readUInt32LE(o + 4);
    if (id === "fmt ") fmt = { ch: b.readUInt16LE(o + 10), rate: b.readUInt32LE(o + 12), bits: b.readUInt16LE(o + 22) };
    if (id === "data") data = b.subarray(o + 8, Math.min(b.length, o + 8 + n));
    o += 8 + n + (n & 1);
  }
  if (!fmt || fmt.ch !== 1 || fmt.rate !== 16000 || fmt.bits !== 16 || !data) throw new Error(p + ": not 16 kHz mono 16-bit");
  const x = new Float32Array(data.length >> 1);
  for (let i = 0; i < x.length; i++) x[i] = data.readInt16LE(2 * i) / 32768;
  return x;
}

class Engine {
  constructor() {
    this.w = new Worker(path.join(here, "shim.cjs"), { workerData: { src: fs.readFileSync(opt.worker, "utf8"), sim: !opt.realClock } });
    this.waiters = [];
    this.events = [];
    this.w.on("message", (m) => {
      if (m.type === "error") { console.error("engine error:", m.text); process.exit(1); }
      if (m.type === "events") this.events.push(m);
      const i = this.waiters.findIndex((w) => w.type === m.type);
      if (i >= 0) this.waiters.splice(i, 1)[0].resolve(m);
    });
    this.w.on("error", (e) => { console.error("worker crashed:", e); process.exit(1); });
  }
  wait(type) { return new Promise((resolve) => this.waiters.push({ type, resolve })); }
  send(m) { this.w.postMessage(m); }
}

const wasm = fs.readFileSync(opt.wasm);
const mt = opt.mt ? fs.readFileSync(opt.mt) : null;
const helper = fs.readFileSync(opt.helper || path.join(here, "../../../pandan-hams/site/engine/helper.js"), "utf8");
const model = fs.readFileSync(opt.model), vad = fs.readFileSync(opt.vad);

const fix2 = (v) => v.toFixed(2);
const wordsOf = (ws) => ws.map((w) => ({ text: w.text, start: w.start, end: w.end }));

const eng = new Engine();
let t0 = performance.now();
eng.send({ type: "init", wasm, vad, para: null, mt, threads: opt.threads, helper });
const ready = await eng.wait("ready");
eng.send({ type: "model", file: "ar.tzf", buf: model });
await eng.wait("loaded");
if (opt.speakers) {
  eng.send({ type: "spkmodel", buf: fs.readFileSync(opt.spkModel) });
  await eng.wait("spkloaded");
}
const loadMs = performance.now() - t0;
console.error(`ready: ${ready.threads} thread(s), model loaded in ${loadMs.toFixed(0)} ms`);

for (let rep = 0; rep < (opt.repeat || 1); rep++) {
for (const inp of inputs) {
  const k = inp.lastIndexOf(":");
  const file = inp.slice(0, k), lang = inp.slice(k + 1);
  const x = readWav(file);
  const secs = x.length / 16000;
  const res = { file: path.basename(file), lang, seconds: secs, threads: ready.threads };
  if (opt.mode === "file" || opt.mode === "both") {
    eng.events = [];
    t0 = performance.now();
    eng.send({ type: "file", file: "ar.tzf", x, lang, speakers: opt.speakers });
    const done = await eng.wait("filedone");
    const ms = performance.now() - t0;
    const words = [];
    for (const e of eng.events) for (const ev of e.ev) {
      if (ev.type === "commit") words.push(...wordsOf(ev.words));
      if (ev.type === "speakers") { res.file_labels = ev.labels; res.file_turns = ev.turns; }
    }
    res.file_ms = ms;
    res.file_words = words;
    if (opt.speakers) res.spk_ms = done.spk_ms;
  }
  if (opt.mode === "live" || opt.mode === "both") {
    eng.events = [];
    t0 = performance.now();
    eng.send({ type: "start", file: "ar.tzf", lang, speakers: opt.speakers });
    const C = 640;
    for (let o = 0; o < x.length; o += C) eng.send({ type: "audio", x: x.slice(o, Math.min(o + C, x.length)) });
    eng.send({ type: "stop" });
    await eng.wait("stopped");
    const ms = performance.now() - t0;
    const log = [], words = [];
    for (const e of eng.events) for (const ev of e.ev) {
      if (ev.type === "commit") {
        log.push({ type: "commit", words: wordsOf(ev.words) });
        words.push(...wordsOf(ev.words));
        if (opt.speakers) (res.live_prov ||= []).push(...ev.words.map(() => ev.speaker || 0));
      }
      else if (ev.type === "speakers") res.live_labels = ev.labels;
      else if (ev.type === "partial") log.push({ type: "partial", open: wordsOf(ev.open), tail: wordsOf(ev.tail) });
    }
    res.live_ms = ms;
    res.live_words = words;
    res.live_events = log;
  }
  eng.send({ type: "__mem" });
  res.memory_bytes = (await eng.wait("__mem")).bytes;
  const line = [res.file];
  if (res.file_words) line.push(`file ${res.file_words.length} words ${(res.file_ms / 1000).toFixed(2)} s (rtf ${(res.file_ms / 1000 / secs).toFixed(3)})`);
  if (res.file_labels) line.push(`speakers ${new Set(res.file_labels).size} in ${((res.spk_ms || 0) / 1000).toFixed(2)} s`);
  if (res.live_words) line.push(`live ${res.live_words.length} words ${(res.live_ms / 1000).toFixed(2)} s`);
  line.push(`mem ${(res.memory_bytes / 1048576).toFixed(0)} MiB`);
  console.log(line.join("  "));
  if (opt.out) {
    fs.mkdirSync(opt.out, { recursive: true });
    fs.writeFileSync(path.join(opt.out, path.basename(file, ".wav") + ".json"), JSON.stringify(res, (key, v) => (typeof v === "number" && (key === "start" || key === "end") ? +fix2(v) : v), 1));
  }
}
}
process.exit(0);
