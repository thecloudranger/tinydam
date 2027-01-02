// tinydam in the browser: Arabic and English speech to text on this device. The engine is tinydam built for
// WebAssembly (engine/tinydam.wasm, engine/tinydam-mt.wasm with helper threads) run by engine/tinydam-worker.js.
"use strict";

// Models come from TinyASR's Hugging Face page, pinned to one revision
const HF = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/";
const MODELS = {
  ar: { url: HF + "ar.tzf.gz", file: "ar.tzf", mb: 31.3, name: "Arabic" },
  en: { url: HF + "en-es-it-pt.tzf.gz", file: "en-es-it-pt.tzf", mb: 32.2, name: "English" },
};
const VAD = HF + "silero_vad.onnx.gz";
const CACHE = "tinydam-models-v1";
// Speaker labels: the CAM++ speaker model in tinydam's 16-bit form, served by this site
const SPK = { url: "models/campplus-16k-common-advanced.campp16", mb: 14.0 };

// the codes each model takes, with their names
const LANGS = {
  ar: [
    ["ar", "فصحى", "Standard Arabic"], ["ar-EG", "مصري", "Egyptian"], ["ar-Levantine", "شامي", "Levantine"],
    ["ar-Gulf", "خليجي", "Gulf"], ["ar-IQ", "عراقي", "Iraqi"], ["ar-MA", "مغربي", "Moroccan"], ["ar-DZ", "جزائري", "Algerian"],
    ["ar-TN", "تونسي", "Tunisian"], ["ar-LY", "ليبي", "Libyan"], ["ar-SD", "سوداني", "Sudanese"], ["ar-YE", "يمني", "Yemeni"],
    ["ar-MR", "موريتاني", "Mauritanian"],
  ],
  en: [["en", "English", "English"], ["es", "Español", "Spanish"], ["it", "Italiano", "Italian"], ["pt", "Português", "Portuguese"]],
};
const HOLD_MS = 450;

const $ = id => document.getElementById(id);
const status = s => { $("status").textContent = s; };
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};

// ---- language: the model (Arabic or English) and its dialect or language ----
let model = MODELS[store.get("tinydam.model")] ? store.get("tinydam.model") : "ar";
const langOf = m => { const v = store.get("tinydam.lang." + m); return LANGS[m].some(l => l[0] === v) ? v : LANGS[m][0][0]; };
let lang = langOf(model);
function renderLang() {
  document.querySelectorAll("#model button").forEach(b => b.setAttribute("aria-checked", String(b.dataset.m === model)));
  $("langlbl").innerHTML = model === "ar" ? 'Dialect <span class="ar" lang="ar" dir="rtl">اللهجة</span>' : 'Language <span class="ar" lang="ar" dir="rtl">اللغة</span>';
  $("lang").innerHTML = LANGS[model].map(([c, n, en]) =>
    `<option value="${c}"${c === lang ? " selected" : ""}>${model === "ar" ? `${n} · ${en}` : n === en ? en : `${en} · ${n}`}</option>`).join("");
}
function setModel(m) {
  if (!MODELS[m] || m === model || filing) return;
  if (recording) stopMic();
  model = m; store.set("tinydam.model", m); lang = langOf(m); renderLang();
  if (ready) status(MODELS[m].loaded ? "Ready." : `Ready. The ${MODELS[m].name} model (${MODELS[m].mb} MB) downloads when you first use it.`);
}
$("model").addEventListener("click", e => { const b = e.target.closest("button"); if (b) setModel(b.dataset.m); });
$("lang").addEventListener("change", e => {
  lang = e.target.value; store.set("tinydam.lang." + model, lang);
  if (recording) { stopMic(); status("Language changed. Press Record to start again."); }
});
renderLang();

// ---- downloads, kept in Cache Storage so later visits work offline ----
async function cached(url, onProgress) {
  let cache = null;
  try { cache = await caches.open(CACHE); const hit = await cache.match(url); if (hit) return hit.arrayBuffer(); } catch {}
  const r = await fetch(url, { mode: "cors" });
  if (!r.ok) throw new Error(`${r.status} ${r.statusText}`);
  const total = +r.headers.get("content-length") || 0, rd = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; onProgress?.(got, total); }
  const blob = new Blob(parts);
  try { await cache?.put(url, new Response(blob, { headers: { "content-type": "application/gzip" } })); } catch {}
  return blob.arrayBuffer();
}
async function gunzip(buf) {
  const b = new Uint8Array(buf, 0, Math.min(2, buf.byteLength));
  if (b[0] !== 0x1f || b[1] !== 0x8b) return buf;
  return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
}
const get = f => fetch(f).then(r => { if (!r.ok) throw new Error(`${f}: ${r.status}`); return r.arrayBuffer(); });

// ---- cross-origin isolation for the threaded build ----
// GitHub Pages cannot send COOP/COEP headers, so sw.js adds them. On the first visit the page is not yet under the
// service worker (or a hard reload skipped it): register it and reload, up to twice per tab. If the page is still
// not isolated after that, use one thread.
async function isolate() {
  const KEY = "tinydam.coi.tries";
  if (self.crossOriginIsolated) { try { sessionStorage.removeItem(KEY); } catch {} return; }
  if (!("serviceWorker" in navigator) || !window.isSecureContext) return;
  try {
    await navigator.serviceWorker.register("sw.js");
    const tries = Number(sessionStorage.getItem(KEY) || 0);
    if (tries >= 2) return;  // tried twice: stay on one thread
    await navigator.serviceWorker.ready;
    sessionStorage.setItem(KEY, String(tries + 1));
    location.reload();
    await new Promise(r => setTimeout(r, 5000));  // if the reload never happens, go on with one thread
  } catch {}
}

// ---- engine ----
let threads = 1, engineThreads = 1;
let worker = null, ready = false;
// speakers: the switch (off unless turned on), the model in this worker, and whether this run labels
let speakersOn = store.get("tinydam.speakers") === "1", spkLoaded = false, spkPromise = null, onSpk = null;
async function boot() {
  threads = self.crossOriginIsolated && typeof SharedArrayBuffer === "function" ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const [wasm, vad, mt, helper] = await Promise.all([
    get("engine/tinydam.wasm"),
    cached(VAD).then(gunzip),
    threads > 1 ? get("engine/tinydam-mt.wasm").catch(() => null) : null,
    fetch("engine/helper.js").then(r => r.text()),
  ]);
  worker = new Worker("engine/tinydam-worker.js");
  worker.onmessage = onWorker;
  worker.onerror = ev => status("The engine could not start: " + (ev.message || "error"));
  worker.postMessage({ type: "init", wasm, vad, para: null, mt, threads, helper }, [wasm, vad].concat(mt ? [mt] : []));
}

function renderSpeakers() {
  $("spk").setAttribute("aria-checked", String(speakersOn));
  $("spklbl").textContent = speakersOn ? "On" : "Off";
}
function setSpeakers(on) {
  if (on === speakersOn || filing) return;
  if (recording) stopMic();
  speakersOn = on; store.set("tinydam.speakers", on ? "1" : "0"); renderSpeakers();
  // the speaker model is downloaded the first time the switch is turned on
  if (speakersOn && ready) getSpk().catch(() => {});
}
$("spk").addEventListener("click", () => setSpeakers(!speakersOn));
renderSpeakers();

function showDl(text, mb) {
  $("dl").hidden = false; $("dltext").textContent = text;
  return (a, b) => {
    b = b || mb * 1e6;
    $("dlbar").style.width = (100 * a / b).toFixed(1) + "%";
    $("dlmb").textContent = `${(a / 1e6).toFixed(1)} / ${(b / 1e6).toFixed(1)} MB`;
  };
}
// a speech model into the worker: from the cache, else downloaded once
function getModel(key) {
  const M = MODELS[key];
  if (M.loaded) return Promise.resolve();
  if (M.promise) return M.promise;
  M.promise = new Promise((resolve, reject) => {
    M.onLoaded = resolve;
    (async () => {
      const show = showDl(`Downloading the ${M.name} model (once)`, M.mb);
      show(0, 0);
      const buf = await gunzip(await cached(M.url, show));
      $("dltext").textContent = "Preparing the model…"; $("dlmb").textContent = "";
      worker.postMessage({ type: "model", file: M.file, buf }, [buf]);
    })().catch(err => {
      M.promise = null; $("dl").hidden = true;
      status("The model did not download. Check the connection and try again. (" + err.message + ")");
      reject(err);
    });
  });
  return M.promise;
}
// the speaker model into this worker: from the cache, else downloaded once
function getSpk() {
  if (spkLoaded) return Promise.resolve();
  if (spkPromise) return spkPromise;
  spkPromise = new Promise((resolve, reject) => {
    onSpk = { resolve, reject };
    (async () => {
      const show = showDl("Downloading the speaker model (once)", SPK.mb);
      show(0, 0);
      const buf = await cached(SPK.url, show);
      $("dltext").textContent = "Preparing the speaker model…"; $("dlmb").textContent = "";
      worker.postMessage({ type: "spkmodel", buf }, [buf]);
    })().catch(err => {
      spkPromise = null; onSpk = null; $("dl").hidden = true;
      status("The speaker model did not download. Check the connection and try again. (" + err.message + ")");
      reject(err);
    });
  });
  return spkPromise;
}

// ---- transcript ----
// runs: each recording or file, with its words ({text, start, end, speaker}); the open run also has words not final yet
let runs = [], cur = null, openW = [], tail = [];
const joinW = ws => ws.map((w, i) => (w.text === "\n" || w.text === "\n\n") ? w.text : (i && !w.join && !/\n$/.test(ws[i - 1].text) ? " " : "") + w.text);
const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const arDigits = n => String(n).replace(/\d/g, d => "٠١٢٣٤٥٦٧٨٩"[d]);
const who = (run, k) => run.model === "ar" ? `المتحدث ${arDigits(k)}:` : `Speaker ${k}:`;
// a run as paragraphs: with speakers, one per run of one speaker's words
function paras(run) {
  const ws = run.words, out = [];
  if (!run.spk || !ws.some(w => w.speaker)) return ws.length ? [{ k: 0, from: 0, to: ws.length }] : [];
  let i = 0;
  while (i < ws.length) {
    const k = ws[i].speaker || 0;
    let j = i;
    while (j < ws.length && (ws[j].speaker || 0) === k) j++;
    out.push({ k, from: i, to: j }); i = j;
  }
  return out;
}
const hasText = () => runs.some(r => r.words.length) || openW.length > 0 || tail.length > 0;
let pending = false;
function render() {
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => { pending = false; draw(); });
}
function draw() {
  const out = $("out");
  out.dir = model === "ar" ? "rtl" : "ltr";
  if (!hasText()) { out.innerHTML = '<span class="empty">The transcript appears here.</span>'; }
  else {
    let h = "";
    runs.forEach((run, r) => {
      const ps = paras(run), live = run === cur ? joinW(openW.concat(tail)).join("") : "";
      if (!ps.length && !live) return;
      ps.forEach((p, n) => {
        const parts = joinW(run.words.slice(p.from, p.to));
        const body = run.seek
          ? parts.map((t, i) => { const m = /^(\s*)(.*)$/s.exec(t); return `${m[1]}<span class="w seek" data-r="${r}" data-i="${p.from + i}">${esc(m[2])}</span>`; }).join("")
          : esc(parts.join(""));
        const last = n === ps.length - 1;
        h += `<p dir="auto">${p.k ? `<span class="who">${esc(who(run, p.k))}</span>` : ""}${body}${last && live ? `<span class="open"> ${esc(live)}</span>` : ""}</p>`;
      });
      if (!ps.length && live) h += `<p dir="auto"><span class="open">${esc(live)}</span></p>`;
    });
    out.innerHTML = h;
    if (recording || filing) out.scrollTop = out.scrollHeight;
  }
  const t = hasText();
  ["copy", "txt", "clear"].forEach(id => $(id).disabled = !t || !!recording || filing);
  $("srt").disabled = !t || !!recording || filing || !runs.some(r => r.words.some(w => w.end > 0));
  nowIdx = -1;
}
// the transcript as plain text: a blank line between paragraphs, a speaker label on each turn
function plainText() {
  return runs.map(run => paras(run).map(p => (p.k ? who(run, p.k) + " " : "") + joinW(run.words.slice(p.from, p.to)).join("").trim()).join("\n\n"))
    .filter(Boolean).join("\n\n");
}
// SubRip captions: runs one after another; a cue ends at a speaker change, a pause, a sentence end, or when long
function srtText() {
  const ts = s => { const ms = Math.max(0, Math.round(s * 1000)); const p = (n, w) => String(n).padStart(w, "0");
    return `${p(Math.floor(ms / 3600000), 2)}:${p(Math.floor(ms / 60000) % 60, 2)}:${p(Math.floor(ms / 1000) % 60, 2)},${p(ms % 1000, 3)}`; };
  const cues = [];
  let off = 0;
  for (const run of runs) {
    const ws = run.words.filter(w => w.text.trim());
    let c = null, lastK = -1;
    const flush = () => { if (c) { cues.push(c); c = null; } };
    for (const w of ws) {
      const k = run.spk ? (w.speaker || 0) : 0;
      if (c && (k !== c.k || w.start - c.end > 0.8 || w.end - c.start > 6 || c.text.length > 70)) flush();
      if (!c) { c = { start: off + w.start, end: off + w.end, k, text: k && k !== lastK ? who(run, k) + " " + w.text : w.text }; lastK = k; }
      else { c.text += (w.join ? "" : " ") + w.text; c.end = off + w.end; }
      if (/[.!?؟…]$/.test(w.text) && c.end - c.start > 1.5) flush();
    }
    flush();
    off += (ws.length ? ws[ws.length - 1].end : 0) + 1;
  }
  return cues.map((c, i) => `${i + 1}\n${ts(c.start)} --> ${ts(Math.max(c.end, c.start + 0.3))}\n${c.text.trim()}\n`).join("\n");
}
function beginRun(kind, spk, name) {
  cur = { words: [], spk: !!spk, model, lang, seek: kind === "file", name };
  if (kind === "file") { runs = [cur]; } else runs.push(cur);
  openW = []; tail = []; render();
}
function endRun() { openW = []; tail = []; cur = null; render(); }

function onWorker(ev) {
  const m = ev.data;
  if (m.type === "ready") {
    ready = true; engineThreads = m.threads || 1; $("mic").disabled = false; $("file").disabled = false; $("filebtn").classList.remove("off");
    renderSpeakers();
    const M = MODELS[model];
    status(`Ready, ${engineThreads} ${engineThreads > 1 ? "threads" : "thread"}. ` + (store.get("tinydam.had." + model) ? "" : `The ${M.name} model (${M.mb} MB) downloads when you first use it.`));
    if (speakersOn) getSpk().catch(() => {});
  } else if (m.type === "loaded") {
    const M = Object.values(MODELS).find(x => x.file === m.file);
    if (M) { M.loaded = true; store.set("tinydam.had." + (M === MODELS.ar ? "ar" : "en"), "1"); M.onLoaded?.(); }
    $("dl").hidden = true;
  } else if (m.type === "spkloaded") {
    spkLoaded = true; $("dl").hidden = true; onSpk?.resolve(); onSpk = null;
    if (!filing && !recording) status("The speaker model is ready.");
  } else if (m.type === "spkstart") {
    status("Labelling the speakers…");
  } else if (m.type === "error") {
    status("Engine error: " + m.text.split("\n")[0]);
    if (onSpk) { onSpk.reject(new Error(m.text)); onSpk = null; spkPromise = null; $("dl").hidden = true; }
    if (filing) { endRun(); busy(false); }
  } else if (m.type === "events") {
    if (!cur) return;
    for (const e of m.ev) {
      // a live commit carries its sentence's provisional speaker; a speakers event the final label of each word
      if (e.type === "commit") { cur.words.push(...(e.speaker ? e.words.map(w => ({ ...w, speaker: e.speaker })) : e.words)); openW = []; tail = []; }
      else if (e.type === "speakers") { cur.words = cur.words.map((w, i) => ({ ...w, speaker: e.labels[i] || w.speaker })); }
      else if (e.type === "replace") { cur.words = e.words.slice(); openW = []; tail = []; }
      else if (e.type === "partial") { openW = e.open; tail = e.tail; }
    }
    render();
  } else if (m.type === "stopped") {
    const got = cur && cur.words.length;
    endRun(); status(got ? "Done." : "No speech heard. Try again closer to the microphone.");
  } else if (m.type === "progress") {
    status(`Transcribing… ${Math.round(100 * m.done)}%`);
  } else if (m.type === "filedone") {
    const run = cur, secs = run?.secs || 0;
    endRun(); busy(false);
    const took = m.rtf * secs;
    status(run && run.words.length ? "Done. Tap a word to play from there." : "No speech found in this file.");
    if (secs) $("meta").textContent = `${fmtDur(secs)} of audio in ${took.toFixed(1)} s (${(1 / m.rtf).toFixed(1)}× real time), ${engineThreads} ${engineThreads > 1 ? "threads" : "thread"}${m.spk_ms ? `, speakers ${(m.spk_ms / 1000).toFixed(1)} s` : ""}`;
  }
}
const fmtDur = s => s >= 60 ? `${Math.floor(s / 60)} min ${Math.round(s % 60)} s` : `${s.toFixed(0)} s`;

// ---- microphone ----
// The device's own rate, resampled to 16 kHz in a worklet; 40 ms pieces to onChunk.
// raw: without echo cancellation, noise suppression and gain control (the model was trained on raw audio).
async function openMic(raw, onChunk) {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: raw ? { echoCancellation: false, noiseSuppression: false, autoGainControl: false } : true });
  const ctx = new AudioContext();
  const proc = `class P extends AudioWorkletProcessor{constructor(){super();this.r=sampleRate/16000;this.t=0;this.p=0;this.q=0;this.o=[]}
process(i){const c=i[0][0];if(!c)return true;const r=this.r,n=c.length,x=new Float32Array(n);
for(let j=0;j<n;j++){const a=j>0?c[j-1]:this.p,b=c[j],d=j+1<n?c[j+1]:c[j];x[j]=r>=2?(a+b+d)/3:b}
let t=this.t;while(t<n-1){const k=Math.floor(t),f=t-k,a=k<0?this.q:x[k];this.o.push(a+(x[k+1]-a)*f);t+=r}
this.t=t-n;this.p=c[n-1];this.q=x[n-1];
if(this.o.length>=640){const o=Float32Array.from(this.o);this.o=[];this.port.postMessage(o,[o.buffer])}return true}}
registerProcessor("p",P)`;
  const url = URL.createObjectURL(new Blob([proc], { type: "text/javascript" }));
  await ctx.audioWorklet.addModule(url); URL.revokeObjectURL(url);
  const src = ctx.createMediaStreamSource(stream), node = new AudioWorkletNode(ctx, "p");
  node.port.onmessage = ev => onChunk(ev.data);
  src.connect(node);
  if (ctx.state === "suspended") await ctx.resume();
  return { stream, ctx };
}
function closeMic(m) { m.stream.getTracks().forEach(t => t.stop()); m.ctx.close(); }

let recording = null, starting = false;
function micUI(on) {
  $("mic").classList.toggle("on", on);
  $("mic").setAttribute("aria-label", on ? "Stop recording" : "Record from the microphone");
  $("miclabel").textContent = on ? "Stop" : "Record";
  $("mic").style.setProperty("--lvl", 1);
  ["model", "lang"].forEach(id => $(id).classList.toggle("busy", on));
}
async function startMic() {
  if (recording || starting || !ready || filing) return;
  starting = true;
  try {
    const M = MODELS[model];
    if (!M.loaded) { status(`Loading the ${M.name} model…`); await getModel(model); }
    const spk = speakersOn;
    if (spk && !spkLoaded) { status("Loading the speaker model…"); await getSpk(); }
    clearPlayer();
    const session = { peak: 0, heard: 0, raw: true };
    const onChunk = x => {
      let s = 0;
      for (const v of x) { s += v * v; session.peak = Math.max(session.peak, Math.abs(v)); }
      $("mic").style.setProperty("--lvl", (1 + Math.min(0.5, Math.sqrt(s / x.length) * 8)).toFixed(3));
      session.heard += x.length;
      // some setups give silence without the browser's processing: retry once with it on
      if (session.heard >= 2 * 16000 && session.peak < 0.001 && recording?.session === session && session.raw) {
        session.raw = false; session.heard = 0; closeMic(recording);
        openMic(false, onChunk).then(m => { if (recording?.session === session) Object.assign(recording, m); else closeMic(m); })
          .catch(err => status("Microphone: " + err.message));
      }
      worker.postMessage({ type: "audio", x }, [x.buffer]);
    };
    const m = await openMic(true, onChunk);
    beginRun("mic", spk);
    worker.postMessage({ type: "start", file: M.file, lang, speakers: spk ? "auto" : undefined });
    recording = { ...m, session };
    micUI(true); render(); status("Listening. Press Stop when you are done.");
  } catch (err) {
    const denied = err && (err.name === "NotAllowedError" || err.name === "SecurityError");
    status(denied ? "The microphone was not allowed. Allow it for this site in the browser's settings and try again." : "The microphone did not start: " + (err?.message || err));
    if (cur) endRun();
  } finally { starting = false; }
}
function stopMic() {
  if (!recording) return;
  const r = recording; recording = null;
  closeMic(r); micUI(false);
  worker.postMessage({ type: "stop" });
  status("Finishing the last sentence…");
}

// tap: start, tap again: stop. Press and hold: records while held. Space: start / stop.
let downAt = 0, pressStarted = false;
$("mic").addEventListener("pointerdown", e => {
  e.preventDefault();
  if (recording) { stopMic(); pressStarted = false; return; }
  downAt = performance.now(); pressStarted = !!MODELS[model].loaded; startMic();
});
const release = () => { if (pressStarted && recording && performance.now() - downAt > HOLD_MS) stopMic(); pressStarted = false; };
$("mic").addEventListener("pointerup", release);
$("mic").addEventListener("pointercancel", release);
$("mic").addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.stopPropagation(); recording ? stopMic() : startMic(); } });
document.addEventListener("keydown", e => {
  if (e.code !== "Space" || e.repeat || e.target.isContentEditable || /INPUT|TEXTAREA|SELECT|BUTTON|A/.test(e.target.tagName)) return;
  e.preventDefault(); recording ? stopMic() : startMic();
});

// ---- player: a picked file plays here; the word being spoken is marked, and a tap on a word plays from it ----
let media = null, mediaUrl = null, nowIdx = -1;
function clearPlayer() {
  if (media) { media.pause(); media = null; }
  if (mediaUrl) { URL.revokeObjectURL(mediaUrl); mediaUrl = null; }
  $("player").innerHTML = ""; $("player").hidden = true;
}
function showPlayer(f) {
  clearPlayer();
  mediaUrl = URL.createObjectURL(f);
  media = document.createElement(/^video\//.test(f.type) ? "video" : "audio");
  media.controls = true; media.preload = "metadata"; media.playsInline = true; media.src = mediaUrl;
  $("player").appendChild(media); $("player").hidden = false;
  const tick = () => { mark(); if (media && !media.paused) requestAnimationFrame(tick); };
  media.addEventListener("play", tick);
  media.addEventListener("seeked", mark);
}
function mark() {
  const run = runs[0];
  if (!media || !run || !run.seek) return;
  const t = media.currentTime, ws = run.words;
  let lo = 0, hi = ws.length - 1, at = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (ws[mid].start <= t) { at = mid; lo = mid + 1; } else hi = mid - 1; }
  if (at >= 0 && t > ws[at].end + 0.4) at = -1;
  if (at === nowIdx) return;
  $("out").querySelector(".w.now")?.classList.remove("now");
  nowIdx = at;
  const el = at >= 0 ? $("out").querySelector(`.w[data-r="0"][data-i="${at}"]`) : null;
  if (el) {
    el.classList.add("now");
    const o = $("out"), top = el.offsetTop - o.offsetTop;
    if (top < o.scrollTop || top > o.scrollTop + o.clientHeight - 40) o.scrollTop = top - o.clientHeight / 3;
  }
}
$("out").addEventListener("click", e => {
  const w = e.target.closest(".w.seek");
  if (!w || !media || filing) return;
  const word = runs[+w.dataset.r]?.words[+w.dataset.i];
  if (!word) return;
  media.currentTime = Math.max(0, word.start - 0.05); media.play().catch(() => {});
});

// ---- files: voice notes, audio, video ----
let filing = false;
function busy(b) {
  filing = b; $("mic").disabled = b || !ready; $("file").disabled = b || !ready; $("filebtn").classList.toggle("off", b);
  $("spk").disabled = b; render();
}
async function transcribeFile(f) {
  if (!ready || !f || filing) return;
  if (recording) stopMic();
  busy(true); $("meta").textContent = "";
  try {
    const M = MODELS[model];
    if (!M.loaded) { status(`Loading the ${M.name} model…`); await getModel(model); }
    status(`Reading ${f.name}…`);
    // decoded at 16 kHz where the browser allows it: a 16 kHz file then reaches the engine sample for sample,
    // as it does natively; other rates are resampled once
    let dec;
    const bytes = await f.arrayBuffer();
    for (const opts of [{ sampleRate: 16000 }, undefined]) {
      try { const tmp = new AudioContext(opts); dec = await tmp.decodeAudioData(bytes.slice(0)); tmp.close(); break; } catch {}
    }
    if (!dec) throw new Error("The browser could not read this file. Try Chrome, or export it as m4a or mp3.");
    let x;
    if (dec.sampleRate === 16000 && dec.numberOfChannels === 1) x = dec.getChannelData(0).slice();
    else {
      const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(dec.duration * 16000)), 16000);
      const s = off.createBufferSource(); s.buffer = dec; s.connect(off.destination); s.start();
      x = (await off.startRendering()).getChannelData(0).slice();
    }
    const spk = speakersOn;
    if (spk && !spkLoaded) { status("Loading the speaker model…"); await getSpk(); }
    showPlayer(f);
    beginRun("file", spk, f.name.replace(/\.[^.]+$/, ""));
    cur.secs = x.length / 16000;
    status("Transcribing…");
    worker.postMessage({ type: "file", file: M.file, x, lang, speakers: spk ? "auto" : undefined }, [x.buffer]);
  } catch (err) { busy(false); status(err.message); }
}
$("file").addEventListener("change", () => { transcribeFile($("file").files[0]); $("file").value = ""; });
let dragDepth = 0;
const hasFiles = e => [...(e.dataTransfer?.types || [])].includes("Files");
document.addEventListener("dragenter", e => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth++; $("drophint").hidden = false; });
document.addEventListener("dragover", e => { if (hasFiles(e)) e.preventDefault(); });
document.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("drophint").hidden = true; } });
document.addEventListener("drop", e => { e.preventDefault(); dragDepth = 0; $("drophint").hidden = true; transcribeFile(e.dataTransfer.files[0]); });

// ---- copy, download, clear ----
$("copy").addEventListener("click", async () => {
  const t = plainText(); if (!t) return;
  try { await navigator.clipboard.writeText(t); }
  catch { const r = document.createRange(); r.selectNodeContents($("out")); const s = getSelection(); s.removeAllRanges(); s.addRange(r); document.execCommand("copy"); s.removeAllRanges(); }
  $("copylbl").textContent = "Copied"; setTimeout(() => $("copylbl").textContent = "Copy", 1500);
});
// the file is named after the audio (talk.m4a -> talk.txt); a recording after the time it was saved
function baseName() {
  const f = [...runs].reverse().find(r => r.name);
  if (f) return f.name;
  const d = new Date(), p = n => String(n).padStart(2, "0");
  return `tinydam-${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`;
}
// UTF-8 with a byte order mark, so Arabic opens right in TextEdit and Notepad
function download(text, ext, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\uFEFF" + text + "\n"], { type: `${type};charset=utf-8` }));
  a.download = `${baseName()}.${ext}`;
  a.rel = "noopener"; a.style.display = "none";
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}
$("txt").addEventListener("click", () => { const t = plainText(); if (t) download(t, "txt", "text/plain"); });
$("srt").addEventListener("click", () => { const t = srtText(); if (t) download(t, "srt", "application/x-subrip"); });
$("clear").addEventListener("click", () => {
  if (recording || filing) return;
  runs = []; cur = null; openW = []; tail = []; clearPlayer(); $("meta").textContent = ""; render();
});

// ---- start ----
if (!window.isSecureContext || !navigator.mediaDevices) status("Open this page over https for the microphone to work.");
isolate().then(boot).catch(err => status("The engine could not start: " + err.message));
