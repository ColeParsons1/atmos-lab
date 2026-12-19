"""Command-line interface.

    python3 -m atmoslab --scenario jet --steps 2000 --out report.html
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

from . import diagnostics, scenarios
from .model import ADVECTION_SCHEMES
from .render import Recorder, write_report


def run(scenario="jet", steps=2000, frames=80, seed=0, nx=128, ny=64,
        dt=None, progress=None, advection=None, beta=None):
    """Run a scenario, recording at most ``frames`` snapshots after the
    starting state (the last step is always recorded). Returns (model, recorder)."""
    model = scenarios.make(scenario, nx=nx, ny=ny, seed=seed, dt=dt, advection=advection,
                           beta=beta)
    frames = max(1, frames)
    every = max(1, -(-steps // frames))   # ceiling, so frames is an upper bound
    c0 = model.cfl()
    if c0 >= 1.0:
        raise ValueError("time step %g s is unstable: the starting Courant number is %.2f "
                         "(must be below 1); try --dt %g or less"
                         % (model.dt, c0, math.floor(0.5 * model.dt / c0)))
    rec = Recorder(model)
    for k in range(1, steps + 1):
        model.step()
        if k % every == 0 or k == steps:
            if model.has_nan() or model.cfl() > 2.0:
                raise FloatingPointError(
                    "numerical instability at step %d (Courant number %s); "
                    "try a smaller --dt" % (k, "nan" if model.has_nan() else "%.3g" % model.cfl()))
            rec.capture(model)
            if progress:
                progress(model, rec)
    return model, rec


MIN_CELLS = 8   # the wind-arrow grid samples every 8th cell


def _positive_int(minimum):
    def parse(text):
        try:
            n = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError("expected an integer, got %r" % text)
        if n < minimum:
            raise argparse.ArgumentTypeError("must be at least %d, got %d" % (minimum, n))
        return n
    return parse


def _positive_float(text):
    try:
        x = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a number, got %r" % text)
    if not x > 0 or x != x or x == float("inf"):
        raise argparse.ArgumentTypeError("must be a positive number of seconds, got %s" % text)
    return x


CSV_COLUMNS = [("step", None), ("time_s", "t"), ("mass_m3", "mass"), ("mass_drift", "mass_drift"),
               ("ke_J", "ke"), ("ape_J", "pe"), ("energy_J", "energy"),
               ("visc_loss_J", "visc_loss"), ("max_speed_ms", "max_speed"),
               ("max_abs_vorticity", "zeta_max"), ("h_min_m", "h_min"), ("h_max_m", "h_max"),
               ("q_min", "q_min"), ("q_max", "q_max"), ("pot_enstrophy", "penstrophy")]
FRONT_COLUMNS = [("front_grad_ratio", "grad_ratio"), ("front_area", "front_area"),
                 ("frontogenesis", "frontogenesis")]


def write_stats_csv(path, stats):
    """One row per recorded snapshot; front columns only for tracer runs."""
    import csv
    cols = CSV_COLUMNS + (FRONT_COLUMNS if "grad_ratio" in stats[0] else [])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([name for name, _ in cols])
        for s in stats:
            w.writerow([s["step"] if key is None else repr(float(s[key])) for name, key in cols])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="atmoslab",
                                 description="Rotating shallow-water atmosphere model with HTML diagnostics")
    ap.add_argument("--scenario", default="jet", choices=sorted(scenarios.SCENARIOS))
    ap.add_argument("--steps", type=_positive_int(1), default=2000)
    ap.add_argument("--frames", type=_positive_int(1), default=80,
                    help="snapshots stored in the report")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nx", type=_positive_int(MIN_CELLS), default=128)
    ap.add_argument("--ny", type=_positive_int(MIN_CELLS), default=64)
    ap.add_argument("--dt", type=_positive_float, default=None,
                    help="time step in seconds (default: scenario's own, 150 s for jet, 300 s otherwise)")
    ap.add_argument("--advection", default=None, choices=ADVECTION_SCHEMES,
                    help="advection scheme: first-order upwind or van Leer flux-limited "
                         "(default: the scenario's own, vanleer for front, upwind otherwise)")
    ap.add_argument("--out", default="report.html")
    ap.add_argument("--beta", type=float, default=None,
                    help="df/dy in 1/(m s) for a beta plane, e.g. 1.6e-11 "
                         "(default: the scenario's own, 1.6e-11 for rossby, 0 otherwise)")
    ap.add_argument("--stats-csv", metavar="PATH",
                    help="also write the per-snapshot diagnostics as CSV")
    ap.add_argument("--quiet", action="store_true",
                    help="print nothing except errors")
    args = ap.parse_args(argv)

    t0 = time.time()
    last = [0]

    def say(*a):
        if not args.quiet:
            print(*a)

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
    say("atmos-lab: scenario=%s grid=%dx%d steps=%d (%s)"
          % (args.scenario, args.nx, args.ny, args.steps, desc))
    try:
        model, rec = run(args.scenario, args.steps, args.frames, args.seed,
                         args.nx, args.ny, args.dt, progress, args.advection, args.beta)
    except (ValueError, FloatingPointError) as exc:
        print("atmoslab: error: %s" % exc, file=sys.stderr)
        return 1
    wall = time.time() - t0
    say("advection: %s" % model.advection)
    meta = {"scenario": args.scenario, "description": desc, "steps": args.steps,
            "dt": model.dt, "dx": model.dx, "f": model.f, "g": model.g,
            "seed": args.seed, "wall": wall, "advection": model.advection, "beta": model.beta}
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    size = write_report(args.out, rec, meta)
    if args.stats_csv:
        d = os.path.dirname(args.stats_csv)
        if d:
            os.makedirs(d, exist_ok=True)
        write_stats_csv(args.stats_csv, rec.stats)
    first, final = rec.stats[0], rec.stats[-1]
    say("energy %.4e -> %.4e J (%+.2f%%), max |mass drift| %.1e"
          % (first["energy"], final["energy"], 100 * (final["energy"] / first["energy"] - 1),
             max(abs(s["mass_drift"]) for s in rec.stats)))
    if "grad_ratio" in final:
        say("fronts: peak gradient %.2fx starting, frontal area %.1f%% at the end"
              % (max(s["grad_ratio"] for s in rec.stats), 100 * final["front_area"]))
    say("wrote %s (%.0f KB, %d frames) in %.1fs" % (args.out, size / 1024.0, len(rec.stats), wall))
    return 0


if __name__ == "__main__":
    sys.exit(main())
