"""Command line entry point.

  python -m medfilter                 interactive viewer
  python -m medfilter test [--full]   correctness suite
  python -m medfilter bench [--full-baseline] [--out DIR]
  python -m medfilter plot --out DIR [--window W] [--lo A --hi B]
"""
from __future__ import annotations

import argparse
import sys

from .waveform import make_waveform


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="medfilter")
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("test", help="run correctness tests")
    t.add_argument("--full", action="store_true",
                   help="compare all 6M points against the sort reference")

    b = sub.add_parser("bench", help="performance, memory and plot timing")
    b.add_argument("--full-baseline", action="store_true",
                   help="run the full-strip sort reference instead of extrapolating")
    b.add_argument("--out", default="bench_out")

    pl = sub.add_parser("plot", help="render PNG figures without a display")
    pl.add_argument("--out", default="bench_out")
    pl.add_argument("--window", type=int, default=1024)
    pl.add_argument("--lo", type=int, default=2_595_000)
    pl.add_argument("--hi", type=int, default=2_620_000)

    v = sub.add_parser("view", help="open the interactive viewer (default)")
    v.add_argument("--window", type=int, default=1024)

    args = p.parse_args(argv)

    if args.cmd == "test":
        if args.full:
            import os
            os.environ["FULL"] = "1"
        from .tests import main as test_main
        return test_main()

    if args.cmd == "bench":
        from .bench import run
        return 0 if run(args.out, full_baseline=args.full_baseline) else 1

    if args.cmd == "plot":
        import os
        from .headless import render_full_png, render_window_png
        x, landmarks = make_waveform()
        os.makedirs(args.out, exist_ok=True)
        full = os.path.join(args.out, "full_overview.png")
        zoom = os.path.join(args.out, "burst_zoom.png")
        t1 = render_full_png(x, args.window, full)
        t2 = render_window_png(x, args.window, args.lo, args.hi, zoom)
        print(f"{full} ({t1:.3f} s)\n{zoom} ({t2:.3f} s)")
        return 0

    # default: interactive viewer
    from .viewer import WaveformViewer
    x, landmarks = make_waveform()
    win = getattr(args, "window", 1024)
    viewer = WaveformViewer(x, window=win, landmarks=landmarks)
    viewer.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
