"""Interactive waveform viewer with sliding median overlay."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import matplotlib

# pick an interactive backend when a display exists, otherwise stay headless
if not matplotlib.get_backend().lower().endswith("agg"):
    try:
        matplotlib.use("TkAgg", force=False)
    except Exception:
        pass
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox

from ._native import rolling_median
from .downsample import minmax_envelope


class WaveformViewer:
    def __init__(self, x: np.ndarray, window: int = 1024, landmarks: dict | None = None):
        self.x = np.ascontiguousarray(x, dtype=np.int32)
        self.n = self.x.size
        self.window = max(1, int(window))
        self.landmarks = landmarks or {}
        self.reversed = False
        self.view = (0, min(self.n, 20_000))
        self.median_cache = lru_cache(maxsize=4)(self._compute_median)

        self.fig, self.ax = plt.subplots(figsize=(13, 7))
        plt.subplots_adjust(left=0.07, right=0.97, top=0.93, bottom=0.16)
        (self.raw_line,) = self.ax.plot([], [], lw=0.7, color="#888888", label="raw")
        (self.med_line,) = self.ax.plot(
            [], [], lw=1.4, color="#d62728", label="median"
        )
        self.ax.grid(alpha=0.25)
        self.ax.legend(loc="upper right")

        self._add_landmarks()
        self._build_controls()
        self.refresh()

    # ------------------------------------------------------------------ core
    def _compute_median(self, window: int) -> np.ndarray:
        return rolling_median(self.x, window)

    def median_centered(self, window: int) -> tuple[np.ndarray, np.ndarray]:
        med = self.median_cache(window)
        # trailing-window medians are centered on the window midpoint
        centers = np.arange(self.n, dtype=np.float64) - (window - 1) / 2.0
        valid = centers >= 0
        return centers[valid], med[valid]

    def _add_landmarks(self):
        for idx in self.landmarks.get("spikes", {}):
            self.ax.plot(idx, self.x[idx], marker="o", ms=7, mfc="none",
                         mec="#1f77b4", mew=1.5, zorder=5)
        for start, end, val in self.landmarks.get("bursts", ()):
            self.ax.axvspan(start, end - 1, color="#ff7f0e", alpha=0.18, zorder=1)
            self.ax.annotate(
                f"{end - start}-pt burst",
                xy=(start, val),
                xytext=(start + 3000, val),
                fontsize=8, color="#cc5500",
                arrowprops=dict(arrowstyle="->", color="#cc5500", lw=0.8),
            )

    # -------------------------------------------------------------- rendering
    def refresh(self, _event=None):
        lo, hi = self.view
        lo = max(0, lo)
        hi = min(self.n, hi)

        rx, ry = minmax_envelope(self.x[lo:hi], max_points=4000)
        self.raw_line.set_data(lo + rx, ry)

        cx, cy = self.median_centered(self.window)
        mask = (cx >= lo) & (cx < hi)
        mx, my = minmax_envelope(cy[mask], max_points=4000)
        self.med_line.set_data(cx[mask][mx], my)

        seg = self.x[lo:hi].astype(np.float64)
        pad = max(1.0, 0.05 * (np.nanmax(seg) - np.nanmin(seg)))
        self.ax.set_ylim(np.nanmin(seg) - pad, np.nanmax(seg) + pad)
        self.ax.set_xlim(hi, lo) if self.reversed else self.ax.set_xlim(lo, hi)

        parity = "even" if self.window % 2 == 0 else "odd"
        direction = "reversed" if self.reversed else "forward"
        self.ax.set_title(
            f"window={self.window} ({parity})  view=[{lo}, {hi})  {direction}  "
            f"n={self.n}"
        )
        self.fig.canvas.draw_idle()

    # --------------------------------------------------------------- controls
    def _build_controls(self):
        axbg = "#f4f4f4"
        specs = [
            (0.045, "◀ half", self.pan_left),
            (0.125, "half ▶", self.pan_right),
            (0.205, "◀ page", self.page_left),
            (0.285, "page ▶", self.page_right),
            (0.365, "reverse", self.toggle_reverse),
            (0.445, "w ±1", self.toggle_parity),
            (0.525, "w ×2", self.double_window),
            (0.605, "w ÷2", self.halve_window),
            (0.685, "full", self.full_view),
        ]
        self.buttons = []
        for pos, label, cb in specs:
            axb = plt.axes([pos, 0.05, 0.072, 0.055], facecolor=axbg)
            b = Button(axb, label)
            b.on_clicked(cb)
            self.buttons.append(b)

        axw = plt.axes([0.80, 0.05, 0.07, 0.055])
        self.win_box = TextBox(axw, "width ", initial=str(self.window))
        self.win_box.on_submit(self._set_window)

        axj = plt.axes([0.905, 0.05, 0.065, 0.055])
        center = (self.view[0] + self.view[1]) // 2
        self.jump_box = TextBox(axj, "jump ", initial=str(center))
        self.jump_box.on_submit(self._jump)

    def _shift(self, frac: float):
        lo, hi = self.view
        span = hi - lo
        d = max(1, int(span * frac))
        nlo, nhi = lo + d, hi + d
        if nhi > self.n:
            nlo, nhi = self.n - span, self.n
        if nlo < 0:
            nlo, nhi = 0, span
        self.view = (max(0, nlo), min(self.n, nhi))
        self.jump_box.set_val(str((self.view[0] + self.view[1]) // 2))
        self.refresh()

    def pan_left(self, _event=None):
        self._shift(-0.5)

    def pan_right(self, _event=None):
        self._shift(0.5)

    def page_left(self, _event=None):
        self._shift(-1.0)

    def page_right(self, _event=None):
        self._shift(1.0)

    def toggle_reverse(self, _event=None):
        self.reversed = not self.reversed
        self.refresh()

    def toggle_parity(self, _event=None):
        # switch parity while keeping the window midpoint in the same place
        self.window = self.window + 1 if self.window % 2 == 0 else self.window - 1
        self.window = max(1, self.window)
        self.win_box.set_val(str(self.window))
        self.refresh()

    def double_window(self, _event=None):
        self.window = min(self.n, self.window * 2)
        self.win_box.set_val(str(self.window))
        self.refresh()

    def halve_window(self, _event=None):
        self.window = max(1, self.window // 2)
        self.win_box.set_val(str(self.window))
        self.refresh()

    def _set_window(self, text):
        try:
            w = int(text)
            if 1 <= w <= self.n:
                self.window = w
                self.refresh()
        except ValueError:
            pass

    def _jump(self, text):
        try:
            center = int(text)
        except ValueError:
            return
        span = self.view[1] - self.view[0]
        lo = max(0, center - span // 2)
        hi = min(self.n, lo + span)
        lo = max(0, hi - span)
        self.view = (lo, hi)
        self.refresh()

    def full_view(self, _event=None):
        self.view = (0, self.n)
        self.jump_box.set_val(str(self.n // 2))
        self.refresh()

    def show(self):
        plt.show()
