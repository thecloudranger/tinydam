// tinydam's service worker. Two jobs:
// 1. Cross-origin isolation on hosts that cannot set headers (GitHub Pages): every same-origin response gets
//    COOP same-origin, COEP require-corp and CORP same-origin, so the page can use SharedArrayBuffer and the
//    threaded build. Cross-origin fetches (the models on Hugging Face) are left alone: they are CORS requests,
//    which COEP require-corp allows.
// 2. An offline copy of the page and engine: network first, the cached copy when offline. The speech and speaker
//    models are cached by app.js (Cache Storage), so models/ is passed through here.
const SHELL = "tinydam-shell-v3";
const FILES = ["./", "index.html", "app.css", "app.js", "captions.html", "captions.css", "captions.js", "cap/audio.js", "cap/view.js", "cap/view.css", "engine/tinydam-worker.js", "engine/helper.js",
  "engine/tinydam.wasm", "engine/tinydam-mt.wasm", "brand/logo-dark.png", "brand/favicon-32.png", "brand/apple-touch-icon.png",
  "fonts/plex-arabic-arabic-400.woff2", "fonts/plex-arabic-arabic-500.woff2", "fonts/plex-arabic-arabic-600.woff2", "fonts/plex-arabic-arabic-700.woff2"];
const MODELS = new URL("models/", self.registration.scope).pathname;

function isolated(res) {
  if (!res || res.status === 0 || res.type === "opaqueredirect") return res;
  const h = new Headers(res.headers);
  h.set("Cross-Origin-Opener-Policy", "same-origin");
  h.set("Cross-Origin-Embedder-Policy", "require-corp");
  h.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

self.addEventListener("install", e => e.waitUntil(caches.open(SHELL).then(c => c.addAll(FILES)).catch(() => {}).then(() => self.skipWaiting())));
self.addEventListener("activate", e => e.waitUntil(
  caches.keys().then(ks => Promise.all(ks.filter(k => k.startsWith("tinydam-shell-") && k !== SHELL).map(k => caches.delete(k))))
    .then(() => self.clients.claim())));
self.addEventListener("fetch", e => {
  const r = e.request, u = new URL(r.url);
  if (r.method !== "GET" || u.origin !== location.origin) return;
  if (r.cache === "only-if-cached" && r.mode !== "same-origin") return;
  if (u.pathname.startsWith(MODELS)) { e.respondWith(fetch(r).then(isolated)); return; }
  // revalidate with the server each time (a 304 is cheap), so a new deploy shows on the next load
  e.respondWith(fetch(r.mode === "navigate" ? r.url : r, { cache: "no-cache" }).then(res => {
    if (res.ok) { const copy = res.clone(); caches.open(SHELL).then(c => c.put(r, copy)); }
    return isolated(res);
  }).catch(() => caches.match(r, { ignoreSearch: true }).then(hit => hit || caches.match("index.html")).then(isolated)));
});
