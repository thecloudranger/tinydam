"""Score speaker turns against a reference (test-only; plain Python, no packages).

    python3 scripts/diar/score.py REF HYP.rttm [--min-speaker SECS] [--collar SECS] [--top N] [--json]

REF is an RTTM file, or a Whisper-style speaker transcript (.txt) whose turns start with lines like
`[Speaker 2] (1:47 - 2:06)` or `[Speaker 1] (1:02:03 - 1:02:10)`. HYP is RTTM (tinydam diarize).

Reported:
- DER (diarization error rate): (missed + false alarm + confusion) / scored reference speech, on a 10 ms grid,
  with no scoring within --collar (0.25 s) of every reference turn boundary and none where the reference has two
  speakers at once (overlap ignored). Reference and hypothesis speakers are paired one to one to maximise their
  shared time (Hungarian method).
- Speaker change precision / recall: a change is the midpoint between two consecutive turns of different speakers
  (consecutive turns of one speaker are merged first); a hypothesis change matches an unmatched reference change
  within +/- 1 s.
- Speaker counts. Reference speakers with less than --min-speaker seconds in total (default 30 for .txt transcripts, 0
  for RTTM) are strays: their time is left out of scoring and they are not counted.
- Interruption zones, a proxy for crosstalk: +/- 2 s around reference changes with under 0.5 s between the turns;
  their share of the scored speech and of the confusion.
- The longest stretches where the two disagree (confusion after pairing), to listen to.
"""

import json
import re
import sys

STEP = 0.01


def read_rttm(path):
    turns = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                a = float(p[3])
                turns.append((a, a + float(p[4]), p[7]))
    return turns


def hms(s):
    parts = [int(x) for x in s.split(":")]
    v = 0
    for x in parts:
        v = v * 60 + x
    return float(v)


STAMP = re.compile(r"^\[Speaker (\d+)\]\s*\(([\d:]+)\s*-\s*([\d:]+)\)")


def read_stamped(path):
    turns = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = STAMP.match(line.strip())
            if m:
                a, b = hms(m.group(2)), hms(m.group(3))
                if b > a:
                    turns.append((a, b, m.group(1)))
    return turns


def hungarian(cost):
    """Minimum-cost assignment for a square matrix (list of lists); returns col for each row."""
    n = len(cost)
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    out = [0] * n
    for j in range(1, n + 1):
        if p[j]:
            out[p[j] - 1] = j - 1
    return out


def frames(turns, n):
    """Per 10 ms frame, the list of speakers active."""
    g = [[] for _ in range(n)]
    for a, b, s in turns:
        for i in range(max(0, int(round(a / STEP))), min(n, int(round(b / STEP)))):
            g[i].append(s)
    return g


def changes(turns):
    t = sorted(turns)
    # consecutive turns of one speaker are one turn for this purpose
    seq = []
    for a, b, s in t:
        if seq and seq[-1][2] == s:
            seq[-1] = (seq[-1][0], max(seq[-1][1], b), s)
        else:
            seq.append((a, b, s))
    return [0.5 * (seq[i - 1][1] + seq[i][0]) for i in range(1, len(seq))]


def match_changes(ref, hyp, tol=1.0):
    used = [False] * len(ref)
    hit = 0
    for h in sorted(hyp):
        best, bd = -1, tol + 1e-9
        for i, r in enumerate(ref):
            if not used[i] and abs(r - h) <= bd:
                best, bd = i, abs(r - h)
        if best >= 0:
            used[best] = True
            hit += 1
    p = hit / len(hyp) if hyp else 0.0
    r = hit / len(ref) if ref else 0.0
    return p, r, hit


def mmss(t):
    t = int(round(t))
    h, m, s = t // 3600, (t // 60) % 60, t % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def score(ref, hyp, min_speaker, collar, top):
    tot = {}
    for a, b, s in ref:
        tot[s] = tot.get(s, 0.0) + (b - a)
    strays = {s for s, v in tot.items() if v < min_speaker}
    end = max([b for _, b, _ in ref] + [b for _, b, _ in hyp] + [0.0])
    n = int(end / STEP) + 2
    rf = frames(ref, n)
    hf = frames(hyp, n)
    skip = [False] * n
    for a, b, s in ref:
        for t in (a, b):
            for i in range(max(0, int((t - collar) / STEP)), min(n, int(round((t + collar) / STEP)))):
                skip[i] = True
    for i in range(n):
        if len(rf[i]) > 1 or any(s in strays for s in rf[i]):
            skip[i] = True
    rs = sorted({s for s in tot if s not in strays}, key=lambda x: -tot[x])
    hs = sorted({s for _, _, s in hyp})
    k = max(len(rs), len(hs), 1)
    ov = [[0] * k for _ in range(k)]
    ri = {s: i for i, s in enumerate(rs)}
    hi = {s: i for i, s in enumerate(hs)}
    for i in range(n):
        if skip[i]:
            continue
        for r in rf[i]:
            for h in hf[i]:
                ov[ri[r]][hi[h]] += 1
    assign = hungarian([[-ov[i][j] for j in range(k)] for i in range(k)])
    h2r = {}
    for i, j in enumerate(assign):
        if i < len(rs) and j < len(hs):
            h2r[hs[j]] = rs[i]
    miss = fa = conf = total = 0
    wrong = [False] * n
    for i in range(n):
        if skip[i]:
            continue
        nr, nh = len(rf[i]), len(hf[i])
        total += nr
        miss += max(0, nr - nh)
        fa += max(0, nh - nr)
        correct = sum(1 for h in hf[i] if h2r.get(h) in rf[i])
        c = min(nr, nh) - correct
        conf += c
        if c > 0:
            wrong[i] = True
    der = (miss + fa + conf) / total if total else 0.0
    # interruption zones (a proxy for crosstalk, which neither reference marks): +/- 2 s around a reference change
    # where the next speaker starts less than 0.5 s after the last one stops
    seq = []
    for a, b, sp in sorted(t for t in ref if t[2] not in strays):
        if seq and seq[-1][2] == sp:
            seq[-1] = (seq[-1][0], max(seq[-1][1], b), sp)
        else:
            seq.append((a, b, sp))
    zone = [False] * n
    for i in range(1, len(seq)):
        if seq[i][0] - seq[i - 1][1] < 0.5:
            c = 0.5 * (seq[i][0] + seq[i - 1][1])
            for j in range(max(0, int((c - 2.0) / STEP)), min(n, int((c + 2.0) / STEP))):
                zone[j] = True
    zs = sum(1 for i in range(n) if zone[i] and not skip[i] and rf[i])
    zc = sum(1 for i in range(n) if zone[i] and wrong[i])
    # disagreements: confusion stretches, joined over gaps under 1 s
    spans = []
    i = 0
    while i < n:
        if not wrong[i]:
            i += 1
            continue
        j = i
        last = i
        while j < n and (wrong[j] or j - last < int(1.0 / STEP)):
            if wrong[j]:
                last = j
            j += 1
        spans.append((i * STEP, (last + 1) * STEP))
        i = last + 1
    spans.sort(key=lambda x: -(x[1] - x[0]))
    out_spans = []
    for a, b in spans[:top]:
        mid = int((a + b) / 2 / STEP)
        r = rf[mid][0] if rf[mid] else "-"
        h = hf[mid][0] if hf[mid] else "-"
        out_spans.append({"from": mmss(a), "to": mmss(b), "secs": round(b - a, 1), "ref": r, "hyp": h, "hyp_as": h2r.get(h, "unpaired")})
    ref_turns = [t for t in ref if t[2] not in strays]
    p, r, _ = match_changes(changes(ref_turns), changes(hyp))
    htot = {}
    for a, b, s in hyp:
        htot[s] = htot.get(s, 0.0) + (b - a)
    return {
        "der": der,
        "miss": miss / total if total else 0.0,
        "fa": fa / total if total else 0.0,
        "conf": conf / total if total else 0.0,
        "scored_s": total * STEP,
        "change_p": p,
        "change_r": r,
        "ref_speakers": len(rs),
        "ref_strays": len(strays),
        "hyp_speakers": len(hs),
        "hyp_speakers_30s": sum(1 for v in htot.values() if v >= 30.0),
        "disagree": out_spans,
        "zone_share": zs / total if total else 0.0,
        "conf_in_zones": zc / conf if conf else 0.0,
    }


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    opts = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--"):
            if argv[i] == "--json":
                opts["json"] = True
                i += 1
                continue
            opts[argv[i][2:]] = argv[i + 1]
            args.remove(argv[i + 1])
            i += 2
        else:
            i += 1
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    stamped = not args[0].endswith(".rttm")
    ref = read_stamped(args[0]) if stamped else read_rttm(args[0])
    hyp = read_rttm(args[1])
    ms = float(opts.get("min-speaker", 30.0 if stamped else 0.0))
    r = score(ref, hyp, ms, float(opts.get("collar", 0.25)), int(opts.get("top", 8)))
    if opts.get("json"):
        print(json.dumps(r, ensure_ascii=False))
        return 0
    print(f"DER {100 * r['der']:.1f}% (miss {100 * r['miss']:.1f}, false alarm {100 * r['fa']:.1f}, confusion {100 * r['conf']:.1f}) over {r['scored_s']:.0f} s scored")
    print(f"changes: precision {100 * r['change_p']:.0f}%, recall {100 * r['change_r']:.0f}% (+/- 1 s)")
    print(f"speakers: reference {r['ref_speakers']} (+{r['ref_strays']} strays), hypothesis {r['hyp_speakers']} ({r['hyp_speakers_30s']} with >= 30 s)")
    print(f"interruption zones: {100 * r['zone_share']:.0f}% of scored speech, {100 * r['conf_in_zones']:.0f}% of the confusion")
    for d in r["disagree"]:
        print(f"  {d['from']} - {d['to']} ({d['secs']} s): reference speaker {d['ref']}, tinydam speaker {d['hyp']} (paired with {d['hyp_as']})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
