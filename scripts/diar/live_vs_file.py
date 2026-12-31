"""Live speakers against file mode on one recording (test-only, plain Python):

    python3 scripts/diar/live_vs_file.py LIVE_EVENTS.txt FILE_WORDS.tsv

LIVE_EVENTS is `tinydam live ... --wav FILE --fast --speakers auto --events` output (its S lines: start, end,
speaker, text); FILE_WORDS is `tinydam transcribe ... --speakers auto --words` (start_ms, end_ms, speaker, word).
Prints the share of file-mode speech time (each word's span) where the live final speaker is the same, after
pairing labels one to one by shared time.
"""

import itertools
import sys


def main(live_path, file_path):
    live = []
    for line in open(live_path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if p[0] == "S" and len(p) >= 4:
            live.append((float(p[1]), float(p[2]), p[3]))
    words = []
    for line in open(file_path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4:
            words.append((int(p[0]) / 1000.0, int(p[1]) / 1000.0, p[2]))
    shared = {}
    total = 0.0
    for a, b, f in words:
        total += b - a
        for la, lb, s in live:
            o = min(b, lb) - max(a, la)
            if o > 0:
                shared[(f, s)] = shared.get((f, s), 0.0) + o
    fs = sorted({f for _, _, f in words})
    ls = sorted({s for _, _, s in live})
    best = 0.0
    pad = ls + [None] * max(0, len(fs) - len(ls))
    for perm in itertools.permutations(pad, len(fs)):
        v = sum(shared.get((f, s), 0.0) for f, s in zip(fs, perm) if s is not None)
        best = max(best, v)
    print(f"file-mode speakers {len(fs)}, live speakers {len(ls)}; agreement {100 * best / total:.1f}% of {total:.0f} s of words")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
