"""Checks of score.py on hand-made turns:  python3 scripts/diar/test_score.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score  # noqa: E402

REF = [(0.0, 10.0, "A"), (10.0, 20.0, "B"), (20.0, 30.0, "A")]


def close(a, b, tol=0.002):
    return abs(a - b) <= tol


def run():
    # same turns under other names: no error, every change found
    r = score.score(REF, [(0.0, 10.0, "x"), (10.0, 20.0, "y"), (20.0, 30.0, "x")], 0.0, 0.25, 4)
    assert close(r["der"], 0.0), r
    assert r["change_p"] == 1.0 and r["change_r"] == 1.0
    # one speaker for everything: B's 10 s minus its collars (9.5 s) is confusion
    r = score.score(REF, [(0.0, 30.0, "x")], 0.0, 0.25, 4)
    assert close(r["conf"], 9.5 / 28.5, 0.003), r
    assert r["change_r"] == 0.0
    # a missed second and a false alarm second
    r = score.score([(0.0, 10.0, "A")], [(1.0, 11.0, "x")], 0.0, 0.25, 4)
    assert close(r["miss"], 0.75 / 9.5, 0.003) and close(r["fa"], 0.75 / 9.5, 0.003), r
    # changes 0.8 s off match, 1.5 s off do not
    r = score.score(REF, [(0.0, 10.8, "x"), (10.8, 21.5, "y"), (21.5, 30.0, "x")], 0.0, 0.25, 4)
    assert close(r["change_p"], 0.5) and close(r["change_r"], 0.5), r
    # a stray reference speaker under the threshold is left out
    r = score.score(REF + [(40.0, 45.0, "C")], [(0.0, 10.0, "x"), (10.0, 20.0, "y"), (20.0, 30.0, "x")], 30.0 - 25.0 + 1.0, 0.25, 4)
    assert r["ref_strays"] == 1 and close(r["der"], 0.0), r
    # transcript time stamps
    assert score.hms("1:02:03") == 3723.0 and score.hms("2:06") == 126.0
    print("score.py: ok")


if __name__ == "__main__":
    run()
