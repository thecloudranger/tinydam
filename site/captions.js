// captions.html: live Arabic captions for the sound of a browser tab, on this device. The engine and its worker are
// the main page's (engine/tinydam-worker.js, live session messages); cap/audio.js gives the audio and cap/view.js
// draws the lines. Test hook: ?src=<audio url> plays that file through the same path in place of a tab (&mute: silent).
import { openTabAudio, openFileAudio, pipe, tabAudioSupport, RATE } from "./cap/audio.js";
import { CaptionView } from "./cap/view.js";

const HF = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/";
const M = { url: HF + "ar.tzf.gz", file: "ar.tzf", mb: 31.3 };
const VAD = HF + "silero_vad.onnx.gz";
const CACHE = "tinydam-models-v1";
const DIALECTS = [
  ["ar", "فصحى", "Standard Arabic"], ["ar-EG", "مصري", "Egyptian"], ["ar-Levantine", "شامي", "Levantine"],
  ["ar-Gulf", "خليجي", "Gulf"], ["ar-IQ", "عراقي", "Iraqi"], ["ar-MA", "مغربي", "Moroccan"], ["ar-DZ", "جزائري", "Algerian"],
  ["ar-TN", "تونسي", "Tunisian"], ["ar-LY", "ليبي", "Libyan"], ["ar-SD", "سوداني", "Sudanese"], ["ar-YE", "يمني", "Yemeni"],
  ["ar-MR", "موريتاني", "Mauritanian"],
];
const q = new URLSearchParams(location.search), TEST = q.get("src");

const $ = id => document.getElementById(id);
const status = s => { $("status").textContent = s; };
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};

// ---- dialect: shared with the main page's Arabic choice ----
let lang = DIALECTS.some(d => d[0] === store.get("tinydam.lang.ar")) ? store.get("tinydam.lang.ar") : "ar";
$("lang").innerHTML = DIALECTS.map(([c, n, en]) => `<option value="${c}"${c === lang ? " selected" : ""}>${n} · ${en}</option>`).join("");
$("lang").addEventListener("change", e => {
  lang = e.target.value; store.set("tinydam.lang.ar", lang);
  if (running) { stop(); status("Dialect changed. Press Caption a tab to start again."); }
});

// ---- downloads, in the same Cache Storage as the main page ----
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

// cross-origin isolation for the threaded build, as on the main page (sw.js adds the headers)
async function isolate() {
  const KEY = "tinydam.coi.tries";
  if (self.crossOriginIsolated) { try { sessionStorage.removeItem(KEY); } catch {} return; }
  if (!("serviceWorker" in navigator) || !window.isSecureContext) return;
  try {
    await navigator.serviceWorker.register("sw.js");
    const tries = Number(sessionStorage.getItem(KEY) || 0);
    if (tries >= 2) return;
    await navigator.serviceWorker.ready;
    sessionStorage.setItem(KEY, String(tries + 1));
    location.reload();
    await new Promise(r => setTimeout(r, 5000));
  } catch {}
}

// ---- engine ----
let worker = null, ready = false, threads = 1, loaded = false, loading = null, onLoaded = null;
async function boot() {
  const n = self.crossOriginIsolated && typeof SharedArrayBuffer === "function" ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const [wasm, vad, mt, helper] = await Promise.all([
    get("engine/tinydam.wasm"), cached(VAD).then(gunzip),
    n > 1 ? get("engine/tinydam-mt.wasm").catch(() => null) : null,
    fetch("engine/helper.js").then(r => r.text()),
  ]);
  worker = new Worker("engine/tinydam-worker.js");
  worker.onmessage = onWorker;
  worker.onerror = ev => status("The engine could not start: " + (ev.message || "error"));
  worker.postMessage({ type: "init", wasm, vad, para: null, mt, threads: n, helper }, [wasm, vad].concat(mt ? [mt] : []));
}
function getModel() {
  if (loaded) return Promise.resolve();
  if (loading) return loading;
  loading = new Promise((resolve, reject) => {
    onLoaded = resolve;
    (async () => {
      $("dl").hidden = false; $("dltext").textContent = "Downloading the Arabic model (once)";
      const buf = await gunzip(await cached(M.url, (a, b) => {
        b = b || M.mb * 1e6;
        $("dlbar").style.width = (100 * a / b).toFixed(1) + "%";
        $("dlmb").textContent = `${(a / 1e6).toFixed(1)} / ${(b / 1e6).toFixed(1)} MB`;
      }));
      $("dltext").textContent = "Preparing the model…"; $("dlmb").textContent = "";
      worker.postMessage({ type: "model", file: M.file, buf }, [buf]);
    })().catch(err => {
      loading = null; $("dl").hidden = true;
      status("The model did not download. Check the connection and try again. (" + err.message + ")");
      reject(err);
    });
  });
  return loading;
}

// ---- captions ----
const SIZE_KEY = "tinydam.cap.size", SHADE_KEY = "tinydam.cap.light";
const view = new CaptionView($("cap"), { lines: 3, empty: "يظهر النص هنا." });
let size = Math.min(72, Math.max(18, Number(store.get(SIZE_KEY)) || 34));
function setSize(px) { size = Math.min(72, Math.max(18, px)); $("cap").style.setProperty("--cap-size", size + "px"); store.set(SIZE_KEY, String(size)); }
setSize(size);
$("smaller").addEventListener("click", () => setSize(size - 4));
$("bigger").addEventListener("click", () => setSize(size + 4));
function setShade(light) {
  $("cap").classList.toggle("light", light); $("shade").textContent = light ? "Dark" : "Light";
  $("shade").setAttribute("aria-label", light ? "Dark background" : "Light background"); store.set(SHADE_KEY, light ? "1" : "0");
}
setShade(store.get(SHADE_KEY) === "1");
$("shade").addEventListener("click", () => setShade(!$("cap").classList.contains("light")));
function tools() {
  const has = view.lines.length > 0;
  $("save").disabled = !has; $("clear").disabled = !has || !!running;
}

// the real-time factor: the worker's time on each piece over the piece's length, in the console every 10 s
const perf = { sent: [], busy: 0, audio: 0, last: 0, logged: 0 };
function sent(n) { perf.sent.push([performance.now(), n]); }
function answered() {
  const s = perf.sent.shift(); if (!s) return;
  const t = performance.now();
  perf.busy += t - Math.max(s[0], perf.last); perf.last = t; perf.audio += s[1] / RATE;
  if (perf.audio - perf.logged >= 10) {
    perf.logged = perf.audio;
    const rtf = perf.busy / 1000 / perf.audio;
    console.log(`tinydam captions: real-time factor ${rtf.toFixed(3)} over ${perf.audio.toFixed(0)} s, ${perf.sent.length} pieces waiting`);
    $("meta").textContent = `${rtf.toFixed(2)} s of work per second of sound, ${threads} ${threads > 1 ? "threads" : "thread"}`;
  }
}

function onWorker(ev) {
  const m = ev.data;
  if (m.type === "ready") {
    ready = true; threads = m.threads || 1; $("go").disabled = false; $("pip").disabled = false;
    const sup = TEST ? { ok: true } : tabAudioSupport();
    if (!sup.ok) status("Sharing a tab's sound needs Chrome or Edge on a computer. Open this page there.");
    else status(TEST ? `Ready. Test audio: ${TEST}` : "Ready. Press Caption a tab.");
  } else if (m.type === "loaded") {
    loaded = true; $("dl").hidden = true; onLoaded?.();
  } else if (m.type === "error") {
    status("Engine error: " + m.text.split("\n")[0]);
  } else if (m.type === "events") {
    if (running) answered();
    for (const e of m.ev) {
      if (e.type === "commit") view.commit(e.words);
      else if (e.type === "partial") view.partial(e.open, e.tail);
    }
    tools();
  } else if (m.type === "stopped") {
    view.partial([], []); tools();
  }
}

// ---- start and stop ----
let running = null, starting = false;
function goUI(on) {
  $("go").classList.toggle("on", on);
  $("golabel").textContent = on ? "Stop" : "Caption a tab";
  $("go").setAttribute("aria-label", on ? "Stop the captions" : "Caption a tab");
  $("lang").classList.toggle("busy", on);
}
async function start() {
  if (running || starting || !ready) return;
  const sup = TEST ? { ok: true } : tabAudioSupport();
  if (!sup.ok) { status("Sharing a tab's sound needs Chrome or Edge on a computer. Open this page there."); return; }
  starting = true;
  let file = null, stream = null;
  try {
    // the picker first, while the press still counts as a user gesture
    if (TEST) { file = await openFileAudio(TEST, { mute: q.has("mute") }); stream = file.stream; }
    else { status("Pick the tab and keep “Share with tab audio” switched on."); stream = await openTabAudio(); }
    if (!loaded) { status("Loading the Arabic model…"); await getModel(); }
    perf.sent = []; perf.busy = 0; perf.audio = 0; perf.last = 0; perf.logged = 0;
    worker.postMessage({ type: "start", file: M.file, lang });
    view.origin = Date.now();
    const p = await pipe(stream, x => { sent(x.length); worker.postMessage({ type: "audio", x }, [x.buffer]); });
    running = { p, file };
    stream.getAudioTracks()[0]?.addEventListener("ended", () => { if (running?.p === p) { stop(); status("The tab stopped sharing."); } });
    file?.ended.then(() => { if (running?.p === p) setTimeout(() => { if (running?.p === p) { stop(); status("The test audio ended."); } }, 1500); });
    goUI(true); tools();
    status(TEST ? "Captioning the test audio." : "Captioning. Press Stop when you are done.");
  } catch (err) {
    stream?.getTracks().forEach(t => t.stop()); file?.close();
    status(err.code === "no-audio" ? "No sound came with the tab. Press Caption a tab again, pick a tab and switch on “Share with tab audio”."
      : err.code === "denied" ? "Nothing was shared. Press Caption a tab to try again."
      : "The captions did not start: " + (err.message || err));
  } finally { starting = false; }
}
function stop() {
  if (!running) return;
  const r = running; running = null;
  r.p.close(); r.file?.close();
  worker.postMessage({ type: "stop" });
  goUI(false); tools();
  if (perf.audio) {
    const rtf = perf.busy / 1000 / perf.audio;
    console.log(`tinydam captions: real-time factor ${rtf.toFixed(3)} over ${perf.audio.toFixed(0)} s (done)`);
  }
  status("Stopped.");
}
$("go").addEventListener("click", () => running ? stop() : start());

// ---- Picture-in-Picture: the caption box moves into a small window that stays on top ----
let pipWin = null;
async function openPip() {
  if (pipWin) { pipWin.close(); return; }
  const w = Math.min(900, Math.max(420, $("stage").offsetWidth)), h = Math.max(240, Math.round(size * 1.6 * 3 + 60));
  let win = null;
  if ("documentPictureInPicture" in window) {
    try { win = await documentPictureInPicture.requestWindow({ width: w, height: h }); } catch (err) { console.warn("tinydam captions: PiP", err); }
  }
  // a plain window where Document Picture-in-Picture is missing
  if (!win) {
    win = window.open("", "tinydam-captions", `popup,width=${w},height=${h}`);
    if (!win) { status("The browser blocked the window. Allow pop-ups for this site and try again."); return; }
    win.document.title = "tinydam captions";
  }
  const d = win.document;
  d.documentElement.lang = "en";
  for (const l of document.querySelectorAll('link[rel="stylesheet"]')) {
    const c = d.createElement("link"); c.rel = "stylesheet"; c.href = l.href; d.head.appendChild(c);
  }
  d.body.className = "pipwin";
  d.body.appendChild($("stage"));
  pipWin = win;
  $("floating").hidden = false; $("piplabel").textContent = "Bring the captions back";
  const back = () => {
    if (pipWin !== win) return;
    pipWin = null;
    $("home").insertBefore(win.document.getElementById("stage") || $("stage"), $("floating"));
    $("floating").hidden = true; $("piplabel").textContent = "Float the captions";
  };
  win.addEventListener("pagehide", back);
  win.addEventListener("beforeunload", back);
}
$("pip").addEventListener("click", () => openPip().catch(err => status("The window did not open: " + err.message)));

// ---- transcript ----
$("save").addEventListener("click", () => {
  const t = view.text(); if (!t) return;
  const d = new Date(), p = n => String(n).padStart(2, "0");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob(["\uFEFF" + t + "\n"], { type: "text/plain;charset=utf-8" }));
  a.download = `tinydam-captions-${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}.txt`;
  a.rel = "noopener"; a.style.display = "none";
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
});
$("clear").addEventListener("click", () => { if (!running) { view.clear(); tools(); } });
window.addEventListener("pagehide", () => pipWin?.close());

// ---- start ----
if (!window.isSecureContext) status("Open this page over https for tab sharing to work.");
isolate().then(boot).catch(err => status("The engine could not start: " + err.message));
