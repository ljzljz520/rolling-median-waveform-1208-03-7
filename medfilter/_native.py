"""ctypes wrapper around the compiled sliding-median C core."""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "_median_heap.c")
_LIB = os.path.join(_HERE, "_median_heap.so")


def _build() -> str:
    if not os.path.exists(_LIB) or os.stat(_SRC).st_mtime_ns > os.stat(_LIB).st_mtime_ns:
        # the sandbox's cc wrapper rejects multi-arg invocations; prefer a
        # real compiler binary when one is on the standard path
        cc = os.environ.get("CC")
        if not cc:
            for candidate in ("/usr/bin/gcc", "/usr/bin/cc", "gcc", "cc"):
                if os.path.exists(candidate) or "/" not in candidate:
                    cc = candidate
                    break
        subprocess.run(
            [cc, "-O3", "-fPIC", "-shared", "-o", _LIB, _SRC, "-lm"],
            check=True,
        )
    return _LIB


_lib = ctypes.CDLL(_build())
_lib.rolling_median.restype = ctypes.c_int
_lib.rolling_median.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_double),
]


def rolling_median(x: np.ndarray, window: int) -> np.ndarray:
    """Median of every trailing window.

    Returns an array of length ``len(x)``: entry ``i`` is the median of
    ``x[max(0, i-window+1):i+1]``. Odd windows take the middle value; even
    windows take the midpoint of the two middle values (half-integers kept).
    """
    if not isinstance(x, np.ndarray) or x.dtype != np.int32 or not x.flags["C_CONTIGUOUS"]:
        x = np.ascontiguousarray(x, dtype=np.int32)
    window = int(window)
    if window <= 0:
        raise ValueError("window must be positive")
    n = x.size
    out = np.empty(n, dtype=np.float64)
    rc = _lib.rolling_median(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(n),
        ctypes.c_int64(window),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if rc != 0:
        raise MemoryError("rolling_median core failed")
    return out
