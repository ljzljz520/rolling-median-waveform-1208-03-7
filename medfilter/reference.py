"""Reference medians computed by sorting every window independently."""
from __future__ import annotations

import numpy as np


def median_sorted_python(x, window: int):
    """Plain-Python per-window sort; the obviously-correct baseline."""
    n = len(x)
    out = [0.0] * n
    for i in range(n):
        lo = max(0, i - window + 1)
        win = sorted(x[lo : i + 1])
        m = len(win)
        if m % 2:
            out[i] = float(win[m // 2])
        else:
            a, b = win[m // 2 - 1], win[m // 2]
            out[i] = (a + b) / 2.0
    return out


def median_sorted_numpy(x: np.ndarray, window: int, chunk: int = 20000) -> np.ndarray:
    """Vectorized per-window sort over chunks; same algorithm, numpy speed.

    Memory per chunk is roughly chunk * window * 4 bytes, so 20k * 1024 * 4
    is about 82 MiB transiently while output stays O(n).
    """
    x = np.ascontiguousarray(x, dtype=np.int32)
    n = x.size
    out = np.empty(n, dtype=np.float64)
    half = window // 2

    # prefix: partial windows of length 1..window-1
    for i in range(min(window - 1, n)):
        part = np.sort(x[: i + 1])
        m = part.size
        if m % 2:
            out[i] = float(part[m // 2])
        else:
            out[i] = float(part[m // 2 - 1] + part[m // 2]) / 2.0

    start = min(window - 1, n)
    while start < n:
        end = min(start + chunk, n)
        cols = np.arange(window)
        rows = np.arange(start, end)[:, None]
        windows = x[rows + cols - (window - 1)]
        windows.sort(axis=1)
        length = end - start
        if window % 2:
            out[start:end] = windows[:, half].astype(np.float64)
        else:
            out[start:end] = (
                windows[:, half - 1].astype(np.float64)
                + windows[:, half].astype(np.float64)
            ) / 2.0
        del windows
        start = end
    return out
