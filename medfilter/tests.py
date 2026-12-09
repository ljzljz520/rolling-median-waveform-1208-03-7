"""Correctness tests: parity midpoints, signed midpoint, burst recovery,
pointwise agreement with per-window-sort references."""
from __future__ import annotations

import os

import numpy as np

from ._native import rolling_median
from .reference import median_sorted_python, median_sorted_numpy
from .waveform import BASELINE, BURST_LEN, make_waveform

PASS = "PASS"
_failures = []


def check(name: str, cond: bool, detail: str = ""):
    status = PASS if cond else "FAIL"
    print(f"  [{status}] {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        _failures.append(name)


def test_odd_basic():
    print("odd window (w=3), hand-computed medians")
    x = np.array([5, 1, 9, 3, 0, 7], dtype=np.int32)
    got = rolling_median(x, 3)
    # prefix medians [5] ->5, [5,1] ->3; then trailing windows of 3
    expect = np.array([5.0, 3.0, 5.0, 3.0, 3.0, 3.0])
    check("pointwise values", np.array_equal(got, expect), f"got {got}")


def test_even_basic():
    print("even window (w=4), midpoint of two middle values")
    x = np.array([10, 20, 30, 40, 50], dtype=np.int32)
    got = rolling_median(x, 4)
    # prefixes: 10 | 10,20 ->15 | 10,20,30 ->20 | 10..40 ->25 | 20..50 ->35
    expect = np.array([10.0, 15.0, 20.0, 25.0, 35.0])
    check("pointwise values", np.array_equal(got, expect), f"got {got}")


def test_signed_midpoint():
    print("even window midpoint is correctly signed")
    x = np.array([-5, -3, 2, 4], dtype=np.int32)
    got = rolling_median(x, 4)
    # sorted: -5,-3,2,4 -> (-3+2)/2 = -0.5
    check("negative half (-0.5)", got[-1] == -0.5, f"got {got[-1]}")
    x2 = np.array([-4, -2, 3, 5], dtype=np.int32)
    got2 = rolling_median(x2, 4)
    check("positive half (0.5)", got2[-1] == 0.5, f"got {got2[-1]}")
    x3 = np.array([-2_000_000_000, -2_000_000_000, 2_000_000_000, 2_000_000_000],
                  dtype=np.int32)
    got3 = rolling_median(x3, 4)
    check("no int32 overflow on sum", got3[-1] == 0.0, f"got {got3[-1]}")


def test_matches_python_reference():
    print("random arrays vs pure-Python per-window sort")
    rng = np.random.default_rng(7)
    for trial in range(6):
        n = int(rng.integers(50, 400))
        x = rng.integers(-500, 500, size=n).astype(np.int32)
        for w in (1, 2, 3, 4, 7, 8, 15, 16, n - 1, n):
            got = rolling_median(x, w)
            expect = np.array(median_sorted_python(x, w), dtype=np.float64)
            ok = np.array_equal(got, expect)
            if not ok:
                check(f"trial {trial} w={w}", False,
                      f"first diff at {np.argmax(got != expect)}")
                return
    check("all trials, widths 1..n", True)


def test_burst_recovery():
    print("seven-point hammer burst: median flat, then returns to floor")
    x, landmarks = make_waveform()
    w = 1024
    med = rolling_median(x, w)
    start, end, _ = landmarks["bursts"][0]
    assert end - start == BURST_LEN

    inside = med[end - 1 : start + w]  # windows fully or partly containing burst
    check("median never follows the burst",
          np.all(inside == BASELINE),
          f"range {inside.min()}..{inside.max()}")

    after = med[end - 1 + w : end - 1 + w + 5000]
    check("median back on baseline once burst leaves the window",
          np.all(after == BASELINE),
          f"range {after.min()}..{after.max()}")

    # an isolated spike cannot move the median, and leaves no trace once gone
    spike_idx = next(iter(landmarks["spikes"]))
    check("single-point spike rejected by median",
          med[spike_idx] == BASELINE and med[spike_idx + w - 1] == BASELINE)


def test_large_sample_consistency():
    print("6M sample vs numpy per-window-sort (subset; FULL=1 for all points)")
    x, _ = make_waveform()
    w = 1024
    got = rolling_median(x, w)

    full = os.environ.get("FULL") == "1"
    if full:
        expect = median_sorted_numpy(x, w)
        check("all 6,000,000 points identical", np.array_equal(got, expect))
        return

    # complete prefix (covers the partial-window warm-up) plus full windows
    # spread across the whole signal
    head = 200_000
    expect_head = median_sorted_numpy(x[:head], w)
    check(f"first {head} points incl. warm-up",
          np.array_equal(got[:head], expect_head))

    rng = np.random.default_rng(11)
    starts = rng.integers(w, x.size - 5000, size=40)
    ok = True
    for s in starts:
        s = int(s)
        seg = x[s - w + 1 : s + 5000]
        ref = median_sorted_numpy(seg, w)[w - 1 :]
        if not np.array_equal(got[s : s + 5000], ref):
            ok = False
            break
    check("40 random 5000-window spans across full signal", ok)


def test_even_window_on_sample():
    print("even window (w=1024) midpoint alignment on the 6M sample")
    x, _ = make_waveform()
    w = 1024
    got = rolling_median(x, w)
    # midpoint of the two middle values, exactly as an independent sort gives it
    s = 3_000_000
    seg = np.sort(x[s - w + 1 : s + 1])
    expect = (int(seg[w // 2 - 1]) + int(seg[w // 2])) / 2.0
    check("half-integer midpoint preserved",
          got[s] == expect, f"got {got[s]} expect {expect}")
    # every even-window output must be integer or half-integer
    frac = np.modf(got)[0]
    check("all outputs are integer or .5",
          np.all((frac == 0.0) | (frac == 0.5) | (frac == -0.5)))


def main() -> int:
    test_odd_basic()
    test_even_basic()
    test_signed_midpoint()
    test_matches_python_reference()
    test_burst_recovery()
    test_large_sample_consistency()
    test_even_window_on_sample()
    print()
    if _failures:
        print(f"{len(_failures)} test group(s) failed")
        return 1
    print("all tests passed")
    return 0
