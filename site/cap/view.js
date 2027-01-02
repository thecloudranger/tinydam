// The caption view: the last few lines of speech, right to left, the newest one growing as words arrive and the
// settled ones moving up and fading. It keeps every settled line with its time for the transcript.
// No page globals: it draws into the element it is given, in whatever document that element is in (a page, a
// Picture-in-Picture window, an extension's overlay). Style it with view.css.
//
//   const v = new CaptionView(el, { lines: 3, dir: "rtl", lang: "ar" });
//   v.partial(open, tail);      // the engine's partial event: words not final yet
//   v.commit(words);            // a commit event: a sentence's final words ({text, start, end}, seconds)
//   v.origin = Date.now();      // optional, at the start of each session: lines then also get the clock time
//   v.lines;                    // settled lines: [{start, end, at, text}] (seconds into the session; at: ms or null)
//   v.text();                   // the transcript as text, one line each with its time
//   v.clear();
const joinWords = ws => ws.map(w => w.text).join(" ").replace(/\s+/g, " ").trim();

export function clock(s) {
  s = Math.max(0, Math.floor(s));
  const p = n => String(n).padStart(2, "0");
  return `${p(Math.floor(s / 3600))}:${p(Math.floor(s / 60) % 60)}:${p(s % 60)}`;
}

// the local time of day, 24 h
export function wall(ms) {
  const d = new Date(ms), p = n => String(n).padStart(2, "0");
  return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

export class CaptionView {
  constructor(root, { lines = 3, dir = "rtl", lang = "ar", empty = "" } = {}) {
    this.root = root; this.max = lines; this.emptyText = empty; this.origin = null;
    this.lines = []; this.live = ""; this.nodes = []; this.liveNode = null; this.drawn = 0;
    root.classList.add("capview");
    root.setAttribute("dir", dir); root.setAttribute("lang", lang);
    root.setAttribute("aria-live", "polite");
    this.draw();
  }
  partial(open, tail) { this.live = joinWords((open || []).concat(tail || [])); this.draw(); }
  commit(words) {
    const text = joinWords(words || []);
    if (!text) return;
    const w = words.filter(x => x.text.trim());
    const start = w[0]?.start ?? 0;
    this.lines.push({ start, end: w[w.length - 1]?.end ?? 0, at: this.origin ? this.origin + start * 1000 : null, text });
    this.live = "";
    // the growing line becomes the settled one, so it keeps its place and only changes colour
    if (this.liveNode) { this.liveNode.classList.remove("live"); this.liveNode.classList.add("done"); this.liveNode.textContent = text; this.nodes.push(this.liveNode); this.liveNode = null; this.drawn++; }
    this.draw();
  }
  clear() {
    this.lines = []; this.live = ""; this.nodes = []; this.liveNode = null; this.drawn = 0;
    this.root.replaceChildren(); this.draw();
  }
  text() { return this.lines.map(l => `[${l.at ? wall(l.at) : clock(l.start)}] ${l.text}`).join("\n"); }
  draw() {
    const doc = this.root.ownerDocument, root = this.root;
    // settled lines without a node yet: a commit that came without a partial first
    for (; this.drawn < this.lines.length; this.drawn++) {
      const el = doc.createElement("p"); el.className = "line done rise";
      el.textContent = this.lines[this.drawn].text;
      root.insertBefore(el, this.liveNode); this.nodes.push(el);
    }
    if (this.live) {
      if (!this.liveNode) { this.liveNode = doc.createElement("p"); this.liveNode.className = "line live rise"; root.appendChild(this.liveNode); }
      this.liveNode.textContent = this.live;
    } else if (this.liveNode) { this.liveNode.remove(); this.liveNode = null; }
    // keep the last lines only: with a growing line, one settled line fewer
    const keep = Math.max(1, this.max - (this.liveNode ? 1 : 0));
    while (this.nodes.length > keep) this.nodes.shift().remove();
    this.nodes.forEach((el, i) => el.classList.toggle("old", i < this.nodes.length - 1 || !!this.liveNode));
    let e = root.querySelector(":scope > .capempty");
    if (!this.nodes.length && !this.liveNode && this.emptyText) {
      if (!e) { e = doc.createElement("p"); e.className = "capempty"; root.appendChild(e); }
      e.textContent = this.emptyText;
    } else e?.remove();
  }
}
