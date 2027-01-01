// Compares speaker labels of the Node harness (harness.mjs --speakers) with native tinydam's.
//
//   node web/node/cmp-spk.mjs file NATIVE.tsv RUN.json      transcribe --speakers --format tsv vs file_labels
//   node web/node/cmp-spk.mjs live NATIVE.events RUN.json   live --speakers --events vs live_prov / live_labels
//   node web/node/cmp-spk.mjs turns NATIVE.rttm RUN.json    diarize (RTTM) vs file_turns
//   node web/node/cmp-spk.mjs agree A B                     speech-time agreement of two label sets (any of the
//                                                           above files), labels paired for the most agreement
//
// file / live: "identical" when every word, its times and its labels match; else the first difference. agree: the
// share of the time covered by words in both (10 ms steps) where the paired labels are the same.
import fs from "node:fs";

// words [{text, start, end, spk, prov?}] from a file of any kind
function read(p) {
  const s = fs.readFileSync(p, "utf8");
  if (p.endsWith(".json")) {
    const r = JSON.parse(s);
    if (r.file_labels) return r.file_words.map((w, i) => ({ ...w, spk: r.file_labels[i] }));
    return r.live_words.map((w, i) => ({ ...w, spk: r.live_labels[i], prov: r.live_prov[i] }));
  }
  const lines = s.split("\n").filter(Boolean);
  if (lines[0].startsWith("F\t") || lines.some(l => l.startsWith("S\t"))) {
    // live --events: F at a b speaker text (a sentence, provisional), S a b speaker text (final runs)
    const ws = [];
    for (const l of lines) if (l.startsWith("F\t")) { const f = l.split("\t"); for (const t of f.slice(5).join("\t").split(" ")) ws.push({ text: t, prov: +f[4] }); }
    let i = 0;
    for (const l of lines) if (l.startsWith("S\t")) { const f = l.split("\t"); for (const t of f.slice(4).join("\t").split(" ")) { if (ws[i].text !== t) throw new Error(`S word ${i}: ${t} vs ${ws[i].text}`); ws[i++].spk = +f[3]; } }
    // times: from the sentences (a word's own times are not printed); agree uses F spans split evenly
    let k = 0;
    for (const l of lines) if (l.startsWith("F\t")) {
      const f = l.split("\t"), n = f.slice(5).join("\t").split(" ").length, a = +f[2], b = +f[3];
      for (let j = 0; j < n; j++, k++) { ws[k].start = a + (b - a) * j / n; ws[k].end = a + (b - a) * (j + 1) / n; }
    }
    return ws;
  }
  // tsv: start_ms end_ms speaker word
  return lines.map(l => { const f = l.split("\t"); return { start: +f[0] / 1000, end: +f[1] / 1000, spk: +f[2], text: f.slice(3).join("\t") }; });
}

const [mode, a, b] = process.argv.slice(2);
if (mode === "turns") {
  // RTTM: onset and duration in seconds with 3 decimals; turns: samples
  const want = fs.readFileSync(a, "utf8").split("\n").filter(Boolean).map(l => { const f = l.split(" "); return [f[3], f[4], f[7]].join(" "); });
  const got = JSON.parse(fs.readFileSync(b, "utf8")).file_turns.map(([s, e, k]) => [(Math.floor(s / 16) / 1000).toFixed(3), (Math.floor((e - s) / 16) / 1000).toFixed(3), String(k)].join(" "));
  const i = want.findIndex((w, j) => w !== got[j]);
  const same = want.length === got.length && i < 0;
  console.log(same ? `identical: ${want.length} turns` : `DIFFERENT: ${want.length} turns vs ${got.length}; first at ${i}: ${want[i]} vs ${got[i]}`);
  process.exit(same ? 0 : 1);
}
const A = read(a), B = read(b);
if (mode === "file" || mode === "live") {
  let bad = null;
  if (A.length !== B.length) bad = `${A.length} words vs ${B.length}`;
  for (let i = 0; !bad && i < A.length; i++) {
    const x = A[i], y = B[i];
    if (x.text !== y.text) bad = `word ${i}: ${x.text} vs ${y.text}`;
    else if (mode === "file" && (Math.abs(x.start - y.start) > 0.0015 || Math.abs(x.end - y.end) > 0.0015)) bad = `word ${i} times ${x.start}-${x.end} vs ${y.start}-${y.end}`;
    else if (x.spk !== y.spk) bad = `word ${i} (${x.text} at ${x.start}): speaker ${x.spk} vs ${y.spk}`;
    else if (mode === "live" && x.prov !== y.prov) bad = `word ${i} (${x.text}): provisional speaker ${x.prov} vs ${y.prov}`;
  }
  const ks = new Set(B.map(w => w.spk)).size;
  console.log(bad ? `DIFFERENT: ${bad}` : `identical: ${A.length} words, ${ks} speakers`);
  process.exit(bad ? 1 : 0);
}
// agree: 10 ms steps covered by a word in both
const grid = ws => { const m = new Map(); for (const w of ws) for (let t = Math.round(w.start * 100); t < Math.round(w.end * 100); t++) m.set(t, w.spk); return m; };
const ga = grid(A), gb = grid(B);
const count = new Map(); let both = 0;
for (const [t, x] of ga) if (gb.has(t)) { both++; const k = x + ":" + gb.get(t); count.set(k, (count.get(k) || 0) + 1); }
const la = [...new Set(A.map(w => w.spk))], lb = [...new Set(B.map(w => w.spk))];
// the pairing with the most shared time (exhaustive over the smaller side, at most 12 speakers: greedy past 8)
let best = 0;
function search(i, used, acc) {
  if (i === la.length) { best = Math.max(best, acc); return; }
  search(i + 1, used, acc);
  for (const y of lb) if (!used.has(y)) { used.add(y); search(i + 1, used, acc + (count.get(la[i] + ":" + y) || 0)); used.delete(y); }
}
if (la.length <= 8 && lb.length <= 8) search(0, new Set(), 0);
else {
  const pairs = [...count.entries()].sort((p, q) => q[1] - p[1]), ua = new Set(), ub = new Set();
  for (const [k, v] of pairs) { const [x, y] = k.split(":"); if (!ua.has(x) && !ub.has(y)) { ua.add(x); ub.add(y); best += v; } }
}
console.log(`agreement ${(100 * best / Math.max(both, 1)).toFixed(1)}% of ${(both / 100).toFixed(1)} s (speakers ${la.length} vs ${lb.length})`);
