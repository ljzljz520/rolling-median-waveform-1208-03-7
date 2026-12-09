"""Min/max envelope decimation for plotting long signals.

Each output bucket contributes its minimum and maximum sample, so a
single-point spike survives any zoom level instead of being averaged away.
"""
from __future__ import annotations

import numpy as np


def minmax_envelope(y: np.ndarray, max_points: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    n = y.size
    if n <= max_points:
        return np.arange(n, dtype=np.int64), y.astype(np.float64, copy=True)

    bucket = max(2, (n + max_points // 2 - 1) // (max_points // 2))
    nb = n // bucket
    if nb == 0:
        return np.arange(n, dtype=np.int64), y.astype(np.float64, copy=True)

    trimmed = y[: nb * bucket].astype(np.float64, copy=False)
    grid = trimmed.reshape(nb, bucket)

    with np.errstate(invalid="ignore"):
        lo = np.nanmin(grid, axis=1)
        hi = np.nanmax(grid, axis=1)

    base = np.arange(nb, dtype=np.int64) * bucket
    # argnanmin/argnanmax ignore NaN, which is what we want for prefix medians.
    lo_idx = base + np.nanargmin(grid, axis=1)
    hi_idx = base + np.nanargmax(grid, axis=1)

    tail = np.arange(nb * bucket, n, dtype=np.int64)
    if tail.size:
        tail_vals = y[nb * bucket :].astype(np.float64)
        lo_idx = np.concatenate([lo_idx, tail])
        lo = np.concatenate([lo, tail_vals])
        hi_idx = np.concatenate([hi_idx, tail])
        hi = np.concatenate([hi, tail_vals])

    order = np.argsort(np.concatenate([lo_idx, hi_idx]), kind="stable")
    xs = np.concatenate([lo_idx, hi_idx])[order]
    ys = np.concatenate([lo, hi])[order]
    return xs, ys
