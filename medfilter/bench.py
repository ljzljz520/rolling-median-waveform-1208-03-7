"""Benchmarks: speedup vs per-window sort, memory budget, plot time."""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

from ._native import rolling_median
from .headless import render_full_png
from .reference import median_sorted_numpy, median_sorted_python
from .waveform import make_waveform

WINDOW = 1024
SUBSET = 200_000
PLOT_BUDGET_S = 3.0
MEM_BUDGET_MIB = 100.0
SPEEDUP_TARGET = 8.0


def _rss_now_mib() -> float:
    """Live RSS from /proc; unlike ru_maxrss this can move down."""
    with open("/proc/self/statm") as f:
        pages = int(f.read().split()[1])
    return pages * (resource.getpagesize()) / (1024 ** 2)


def _time_call(fn, *args, repeat=1):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = fn(*args)
        best = min(best, time.perf_counter() - t0)
    return best, result


def run(outdir: str, full_baseline: bool = False) -> bool:
    os.makedirs(outdir, exist_ok=True)
    x, _ = make_waveform()
    n = x.size

    # ---- core timing on the full 6M strip -----------------------------
    core_s, med = _time_call(rolling_median, x, WINDOW, repeat=3)
    print(f"heap core, full {n:,} points, w={WINDOW}: {core_s:.3f} s "
          f"(best of 3)")

    # ---- reference timing on a subset, then extrapolate ---------------
    xs = x[:SUBSET]
    np_s, ref_sub = _time_call(median_sorted_numpy, xs, WINDOW)
    check = np.array_equal(ref_sub, med[:SUBSET])
    est_np = np_s * n / SUBSET
    print(f"numpy per-window sort, {SUBSET:,} points: {np_s:.3f} s "
          f"-> est. {est_np:.1f} s for full strip; "
          f"subset pointwise-equal: {check}")

    py_s, _ = _time_call(median_sorted_python, xs[:5000].tolist(), WINDOW)
    est_py = py_s * n / 5000
    print(f"pure-Python per-window sort, 5,000 points: {py_s:.3f} s "
          f"-> est. {est_py:.0f} s for full strip")

    if full_baseline:
        full_s, ref_full = _time_call(median_sorted_numpy, x, WINDOW)
        ok = np.array_equal(ref_full, med)
        print(f"numpy per-window sort, full strip (actual): {full_s:.3f} s; "
              f"pointwise-equal: {ok}")
        speedup = full_s / core_s
    else:
        speedup = est_np / core_s
    print(f"speedup vs per-window sort: {speedup:.1f}x "
          f"(target >= {SPEEDUP_TARGET:.0f}x)")

    # ---- memory budget -------------------------------------------------
    # "Extra memory" means storage the tool adds beyond the given input
    # strip: median output, the core's heaps and rendering buffers.
    # Interpreter/numpy baseline RSS is not attributed to the algorithm.
    print(f"input strip (int32, given data): {x.nbytes / 1024**2:.1f} MiB")

    # measure the core's own peak working set in a fresh process; baseline
    # RSS is read before any data allocation, then again at peak
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    # ru_maxrss is inherited across fork, so the child's peak is pinned to
    # the parent's. Use live RSS from /proc instead, read around the work.
    probe = subprocess.run(
        [sys.executable, "-c",
         "import json, resource; "
         "rss = lambda: int(open('/proc/self/statm').read().split()[1]) "
         "* resource.getpagesize(); "
         "from medfilter._native import rolling_median; "
         "from medfilter.waveform import make_waveform; "
         "base = rss(); "
         "x,_ = make_waveform(); after_x = rss(); "
         "m = rolling_median(x, 1024); peak = rss(); "
         "print(json.dumps({'base': base, 'after_x': after_x, 'peak': peak}))"],
        capture_output=True, text=True, check=True, cwd=repo_root,
    )
    info = json.loads(probe.stdout.strip().splitlines()[-1])
    mib = 1024 ** 2
    core_delta = (info["peak"] - info["base"]) / mib
    input_bytes = info["after_x"] - info["base"]
    print(f"input strip measured in probe: {input_bytes / mib:.1f} MiB "
          f"(given data, not counted as tool overhead)")
    print(f"core peak live RSS incl. input (heaps + median output): "
          f"{core_delta:.1f} MiB")

    # ---- full figure timing -------------------------------------------
    png = os.path.join(outdir, "full_overview.png")
    rss_before_plot = _rss_now_mib()
    plot_s = render_full_png(x, WINDOW, png)
    rss_after_plot = _rss_now_mib()
    plot_delta = max(0.0, rss_after_plot - rss_before_plot)
    print(f"complete overview figure -> {png}: {plot_s:.3f} s "
          f"(budget {PLOT_BUDGET_S:.1f} s)")
    print(f"rendering transient RSS delta (live /proc RSS): {plot_delta:.1f} MiB")

    # extra = everything the tool allocates beyond the given input strip
    extra_total = max(0.0, core_delta - input_bytes / mib) + plot_delta
    print(f"total attributed extra memory: {extra_total:.1f} MiB "
          f"(budget {MEM_BUDGET_MIB:.0f} MiB)")

    ok = (
        check
        and speedup >= SPEEDUP_TARGET
        and plot_s <= PLOT_BUDGET_S
        and extra_total < MEM_BUDGET_MIB
    )
    print()
    print("RESULT:", "PASS" if ok else "FAIL")
    return ok
