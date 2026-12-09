"""Synthetic 6,000,000-point integer waveform with known landmarks.

Layout (all regions disjoint):
  baseline        flat floor with a few isolated single-point spikes
  ramp            monotone ramp
  noisy           random walk around a noisy baseline
  bursts          seven-point hammer bursts on a flat floor
Landmark indices are exported so tests and the viewer can annotate them.
"""
from __future__ import annotations

import numpy as np

N_POINTS = 6_000_000
BASELINE = 1000
BURST_LEN = 7

# positions stored as fractions of the strip so any length stays consistent
_SPIKE_FRACS = {
    0.025: 9000,
    0.11667: -6000,
    0.20833: 9500,
    0.31667: -7000,
}

_BURST_FRACS = [
    (0.43333, 12_000),
    (0.55, -11_000),
    (0.66667, 15_000),
    (0.78333, -13_500),
]


def make_waveform(n: int = N_POINTS, seed: int = 20261209) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)
    x = np.full(n, BASELINE, dtype=np.int32)

    # regions are proportional so smaller strips stay valid for quick tests
    ramp_lo, ramp_hi = int(n * 0.1333), int(n * 0.2667)
    ramp_len = max(1, ramp_hi - ramp_lo)
    x[ramp_lo:ramp_hi] = (
        BASELINE + np.linspace(0, 4000, ramp_len, dtype=np.float64)
    ).astype(np.int32)

    noise_lo, noise_hi = int(n * 0.85), int(n * 0.9667)
    m = max(1, noise_hi - noise_lo)
    walk = np.cumsum(rng.integers(-25, 26, size=m), dtype=np.int64)
    jitter = rng.integers(-40, 41, size=m)
    x[noise_lo:noise_hi] = (BASELINE + walk + jitter).astype(np.int32)

    landmarks = {"spikes": {}, "bursts": []}

    for frac, amp in _SPIKE_FRACS.items():
        idx = min(n - 1, int(n * frac))
        x[idx] = np.int32(BASELINE + amp)
        landmarks["spikes"][idx] = amp

    for frac, amp in _BURST_FRACS:
        start = min(n - 1, int(n * frac))
        end = min(n, start + BURST_LEN)
        if end > start:
            x[start:end] = np.int32(BASELINE + amp)
            landmarks["bursts"].append((start, end, BASELINE + amp))

    return x, landmarks
