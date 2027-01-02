// Audio sources for live captions, as MediaStreams, and one path from a stream to 16 kHz mono pieces.
// No page globals: a page or an extension (a chrome.tabCapture stream in an offscreen document) can use it as it is.
//
//   const stream = await openTabAudio();          // the audio of a tab the user picks (getDisplayMedia)
//   const f = await openFileAudio(url);           // a file played in real time, for tests: {stream, ended, close}
//   const p = await pipe(stream, x => ...);       // Float32Array pieces of at least 640 samples (40 ms) at 16 kHz
//   p.close();                                    // stops the stream's tracks and the audio context
export const RATE = 16000;

// Sharing a tab's audio works in Chromium browsers (Chrome, Edge) on a computer.
export function tabAudioSupport(nav = navigator) {
  if (!nav.mediaDevices || !nav.mediaDevices.getDisplayMedia) return { ok: false, why: "screen" };
  const brands = nav.userAgentData?.brands || [];
  const chromium = brands.some(b => /Chromium|Google Chrome|Microsoft Edge/.test(b.brand));
  if (!chromium || nav.userAgentData?.mobile) return { ok: false, why: "browser" };
  return { ok: true };
}

// A tab's audio. Chrome asks for video as well: it is stopped at once and only the audio is kept.
// Errors carry a code: "denied" (the picker was closed or refused), "no-audio" (no audio was shared).
export async function openTabAudio(nav = navigator) {
  let s;
  try {
    s = await nav.mediaDevices.getDisplayMedia({
      video: { displaySurface: "browser" },
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, suppressLocalAudioPlayback: false },
      preferCurrentTab: false, selfBrowserSurface: "exclude", surfaceSwitching: "include", systemAudio: "include",
    });
  } catch (err) {
    throw Object.assign(new Error(err?.message || String(err)), { code: err?.name === "NotAllowedError" ? "denied" : "error" });
  }
  s.getVideoTracks().forEach(t => { t.stop(); s.removeTrack(t); });
  if (!s.getAudioTracks().length) throw Object.assign(new Error("no audio track"), { code: "no-audio" });
  return s;
}

// A file played in real time as a stream: the tests' stand-in for a tab. mute: not played out loud.
export async function openFileAudio(url, { mute = false } = {}) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  const ctx = new AudioContext();
  const buf = await ctx.decodeAudioData(await r.arrayBuffer());
  const src = ctx.createBufferSource(), out = ctx.createMediaStreamDestination(), gain = ctx.createGain();
  src.buffer = buf; gain.gain.value = mute ? 0 : 1;
  src.connect(out); src.connect(gain); gain.connect(ctx.destination);
  if (ctx.state === "suspended") await ctx.resume();
  const ended = new Promise(res => { src.onended = res; });
  src.start();
  return { stream: out.stream, ended, seconds: buf.duration, close() { try { src.stop(); } catch {} ctx.close(); } };
}

// The stream downmixed to one channel at the device's rate, resampled to 16 kHz in a worklet (the microphone's resampler
// of the main page), posted in pieces of at least 640 samples.
const PROC = `class P extends AudioWorkletProcessor{constructor(){super();this.r=sampleRate/16000;this.t=0;this.p=0;this.q=0;this.o=[]}
process(i){const c=i[0][0];if(!c)return true;const r=this.r,n=c.length,x=new Float32Array(n);
for(let j=0;j<n;j++){const a=j>0?c[j-1]:this.p,b=c[j],d=j+1<n?c[j+1]:c[j];x[j]=r>=2?(a+b+d)/3:b}
let t=this.t;while(t<n-1){const k=Math.floor(t),f=t-k,a=k<0?this.q:x[k];this.o.push(a+(x[k+1]-a)*f);t+=r}
this.t=t-n;this.p=c[n-1];this.q=x[n-1];
if(this.o.length>=640){const o=Float32Array.from(this.o);this.o=[];this.port.postMessage(o,[o.buffer])}return true}}
registerProcessor("p",P)`;
export async function pipe(stream, onChunk) {
  const ctx = new AudioContext();
  const url = URL.createObjectURL(new Blob([PROC], { type: "text/javascript" }));
  try { await ctx.audioWorklet.addModule(url); } finally { URL.revokeObjectURL(url); }
  const src = ctx.createMediaStreamSource(stream), node = new AudioWorkletNode(ctx, "p", { channelCount: 1, channelCountMode: "explicit" });
  node.port.onmessage = ev => onChunk(ev.data);
  src.connect(node);
  if (ctx.state === "suspended") await ctx.resume();
  return {
    ctx, stream,
    close() { node.port.onmessage = null; stream.getTracks().forEach(t => t.stop()); ctx.close(); },
  };
}
