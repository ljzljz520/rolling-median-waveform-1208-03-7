"""Headless rendering so timing and tests never need a display."""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np

from ._native import rolling_median
from .downsample import minmax_envelope


def render_full_png(x: np.ndarray, window: int, path: str) -> float:
    """Build and save the complete overview figure; return elapsed seconds."""
    t0 = time.perf_counter()
    med = rolling_median(x, window)

    fig, ax = plt.subplots(figsize=(14, 7))
    rx, ry = minmax_envelope(x, max_points=6000)
    ax.plot(rx, ry, lw=0.6, color="#888888", label="raw")

    centers = np.arange(x.size, dtype=np.float64) - (window - 1) / 2.0
    valid = centers >= 0
    mx, my = minmax_envelope(med[valid], max_points=6000)
    ax.plot(centers[valid][mx], my, lw=1.1, color="#d62728", label="median")

    ax.set_title(f"full waveform, n={x.size}, window={window}")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return time.perf_counter() - t0


def render_window_png(x: np.ndarray, window: int, lo: int, hi: int, path: str) -> float:
    t0 = time.perf_counter()
    med = rolling_median(x, window)
    centers = np.arange(x.size, dtype=np.float64) - (window - 1) / 2.0

    fig, ax = plt.subplots(figsize=(14, 7))
    idx = np.arange(lo, hi)
    ax.plot(idx, x[lo:hi], lw=0.8, color="#888888", label="raw")
    mask = (centers >= lo) & (centers < hi)
    ax.plot(centers[mask], med[mask], lw=1.4, color="#d62728", label="median")

    ax.set_xlim(lo, hi)
    ax.set_title(f"window={window}, view=[{lo}, {hi})")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return time.perf_counter() - t0
