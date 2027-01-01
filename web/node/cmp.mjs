// Compare word lists: node web/node/cmp.mjs GOLD.json OTHER [--live]
// OTHER: a harness JSON (file_words / live_words), or native tinydam `--words` TSV (start_ms, end_ms, word).
// Words match when text and times (10 ms) are equal. Prints "same N words" or the first difference; exit 1 if any.
import fs from "node:fs";

const [goldPath, otherPath, flag] = process.argv.slice(2);
const key = flag === "--live" ? "live_words" : "file_words";
const norm = (ws) => ws.map((w) => [w.text, Math.round(w.start * 100), Math.round(w.end * 100)]);
const gold = norm(JSON.parse(fs.readFileSync(goldPath, "utf8"))[key]);
let other;
const txt = fs.readFileSync(otherPath, "utf8");
if (txt.trimStart().startsWith("{")) other = norm(JSON.parse(txt)[key]);
else other = txt.split("\n").filter((l) => l).map((l) => { const [s, e, ...w] = l.split("\t"); return [w.join("\t"), Math.round(+s / 10), Math.round(+e / 10)]; });
const n = Math.max(gold.length, other.length);
for (let i = 0; i < n; i++) {
  const a = gold[i], b = other[i];
  if (!a || !b || a[0] !== b[0] || a[1] !== b[1] || a[2] !== b[2]) {
    console.log(`DIFF at word ${i} of ${gold.length}/${other.length}: gold ${JSON.stringify(a)} other ${JSON.stringify(b)}`);
    console.log("  gold ctx: " + gold.slice(Math.max(0, i - 3), i + 3).map((w) => w[0]).join(" "));
    console.log("  othr ctx: " + other.slice(Math.max(0, i - 3), i + 3).map((w) => w[0]).join(" "));
    process.exit(1);
  }
}
console.log(`same ${n} words`);
