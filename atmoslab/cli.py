"""Command-line interface.

    python3 -m atmoslab --scenario jet --steps 2000 --out report.html
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from . import diagnostics, scenarios
from .render import Recorder, write_report


def run(scenario="jet", steps=2000, frames=80, seed=0, nx=128, ny=64,
        dt=None, progress=None):
    """Run a scenario, recording at most ``frames`` snapshots after the
    starting state (the last step is always recorded). Returns (model, recorder)."""
    model = scenarios.make(scenario, nx=nx, ny=ny, seed=seed, dt=dt)
    frames = max(1, frames)
    every = max(1, -(-steps // frames))   # ceiling, so frames is an upper bound
    rec = Recorder(model)
    for k in range(1, steps + 1):
        model.step()
        if k % every == 0 or k == steps:
            if model.has_nan():
                raise FloatingPointError("model blew up at step %d" % k)
            rec.capture(model)
            if progress:
                progress(model, rec)
    return model, rec


def main(argv=None):
    ap = argparse.ArgumentParser(prog="atmoslab",
                                 description="Rotating shallow-water atmosphere model with HTML diagnostics")
    ap.add_argument("--scenario", default="jet", choices=sorted(scenarios.SCENARIOS))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--frames", type=int, default=80, help="snapshots stored in the report")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nx", type=int, default=128)
    ap.add_argument("--ny", type=int, default=64)
    ap.add_argument("--dt", type=float, default=None,
                    help="time step in seconds (default: scenario's own, 150 s for jet, 300 s otherwise)")
    ap.add_argument("--out", default="report.html")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    last = [0]

    def progress(m, rec):
        if args.quiet:
            return
        if m.steps - last[0] >= args.steps // 8 or m.steps == args.steps:
            last[0] = m.steps
            s = rec.stats[-1]
            print("  step %5d  day %5.2f  max wind %5.1f m/s  KE %.3e J  mass drift %+.1e  (%.1fs)"
                  % (m.steps, m.time / 86400.0, s["max_speed"], s["ke"], s["mass_drift"],
                     time.time() - t0))
            sys.stdout.flush()

    desc = scenarios.SCENARIOS[args.scenario][1]
    print("atmos-lab: scenario=%s grid=%dx%d steps=%d (%s)"
          % (args.scenario, args.nx, args.ny, args.steps, desc))
    model, rec = run(args.scenario, args.steps, args.frames, args.seed,
                     args.nx, args.ny, args.dt, progress)
    wall = time.time() - t0
    meta = {"scenario": args.scenario, "description": desc, "steps": args.steps,
            "dt": model.dt, "dx": model.dx, "f": model.f, "g": model.g,
            "seed": args.seed, "wall": wall}
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    size = write_report(args.out, rec, meta)
    first, final = rec.stats[0], rec.stats[-1]
    print("energy %.4e -> %.4e J (%+.2f%%), max |mass drift| %.1e"
          % (first["energy"], final["energy"], 100 * (final["energy"] / first["energy"] - 1),
             max(abs(s["mass_drift"]) for s in rec.stats)))
    print("wrote %s (%.0f KB, %d frames) in %.1fs" % (args.out, size / 1024.0, len(rec.stats), wall))
    return 0


if __name__ == "__main__":
    sys.exit(main())
