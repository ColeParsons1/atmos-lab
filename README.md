# atmos-lab

A simplified regional atmosphere model: rotating shallow-water dynamics,
jets, mountains and geostrophic adjustment, with animated HTML diagnostics.
Pure Python 3, standard library only.

## The hard system

The core engine is the **shallow-water dynamics solver**
(`atmoslab/model.py`): depth and velocity fields on a 128x64 Arakawa
C-grid evolved under the pressure-gradient force from the free surface,
f-plane Coriolis, and first-order upwind advection, with
forward-backward time stepping. The hard problem it must get right is
**conservation and geostrophic balance**: total mass must be conserved to
round-off over thousands of steps, a balanced flow must stay in balance
(wind along the isobaths of the height field, exactly as geostrophy
demands), and no scenario may blow up numerically.

How it is scored, with the measured values as of 2026-12-18:

- **Mass conservation**: the flux-form continuity scheme keeps total mass
  exact. Measured: relative drift **0.0e+00** (not just below — equal
  to zero at `fsum` resolution) over **3,000 steps at the full 128x64
  grid for all three scenarios**. The test bar is 1e-8 after 300 steps;
  a direct single-bump test holds 1e-12 after 40 steps.
- **Geostrophic balance** (unperturbed jet, 64x32): the diagnosed
  geostrophic wind correlates with the model wind at **1.0000**, and
  the worst pointwise mismatch where the wind exceeds 20% of its peak is
  **0.6%** (bar 10%).
- **Balance is real, not cosmetic**: the balanced jet stays steady to
  **max |v| = 0.0011 m/s after 200 steps**, while the identical wind over
  a flat surface generates **13.3 m/s** of ageostrophic flow — a
  12,000x separation.
- **Adjustment to an anticyclone** (blob scenario): a collapsing dome
  ends with **-1.0e-05 s^-1** anticyclonic vorticity at the centre, and
  its time-mean wind matches the geostrophic wind at **correlation
  0.992** (bar 0.95) with rms mismatch **0.197** (bar 0.35).
- **Stability**: no NaNs or infinities, strictly positive depth and
  Courant numbers of **0.38-0.46** (bar 1.0) across all scenarios.
- **Scale and speed**: 128x64 grids, thousands of steps, at a measured
  **~41-43 steps/second** in pure Python (3,000 steps ≈ 72 s; a full
  2,000-step, 3.5-day jet run ≈ 48 s).

The scoreboard is fully runnable:

```sh
python3 -m unittest discover -s tests -v   # 49 tests, ~66 s — see "Tests"
python3 -m atmoslab --scenario jet --steps 2000 --out reports/jet.html
```

## Overview

atmos-lab integrates the single-layer **rotating shallow-water equations** on
an f-plane, the standard toy model for large-scale atmospheric dynamics. A
layer of fluid of depth `h` over topography `b` moves with velocity `(u, v)`
under gravity and the Coriolis force. That is enough to produce geostrophic
jets and their meanders, flow deflected around mountains, inertia-gravity
waves and geostrophic adjustment.

The model runs on a 128x64 Arakawa C-grid, periodic west to east with solid
walls to the north and south. A 2000-step run takes about 50 seconds in pure
Python. Each operator is a list comprehension over row-shifted copies of
flat lists, with no per-cell Python function calls.

Every run writes a self-contained `report.html`: an animated heatmap of
surface height or relative vorticity with wind arrows, plus SVG charts of
energy partition and mass conservation.

## Features

- **Model** (`atmoslab/model.py`)
  - prognostic depth `h` and winds `u`, `v` on a C-grid
  - pressure-gradient force from the free surface `h + b` (topography aware)
  - f-plane Coriolis force (`f = 1e-4 s^-1` by default), or a beta plane
    with `beta=` (f varies linearly north-south about mid-channel)
  - first-order upwind advection of momentum and of depth (mass fluxes)
  - weak Laplacian diffusion (free-slip at the walls)
  - flux-form continuity: total mass is conserved to round-off
  - forward-backward time stepping: depth first, then the momentum
    components one at a time in alternating order, which keeps
    inertia-gravity waves and inertial oscillations stable
- **Diagnostics** (`atmoslab/diagnostics.py`): total mass, kinetic and
  available potential energy, relative vorticity, geostrophic wind,
  cell-centred winds, run summary
- **Scenarios** (`atmoslab/scenarios.py`)
  - `jet`: a 40 m/s sech² westerly jet in geostrophic balance, displaced by a
    seeded wave-number-2 meander. It develops troughs and ridges with closed
    cyclonic and anticyclonic lobes (50 km grid, 150 s step, 3.5 days)
  - `mountain`: balanced 8 m/s westerlies over a 900 m Gaussian mountain. An
    anticyclone forms over the peak with a cyclonic lee trough and a
    meandering wake downstream (100 km grid, 300 s step, 6.9 days)
  - `blob`: a 200 m dome of fluid at rest collapses, radiates inertia-gravity
    wave rings, and leaves a geostrophically adjusted anticyclone
    (100 km grid, 300 s step, 6.9 days)
  - `front`: the `jet` carrying a 10 K temperature-like passive tracer, warm
    to the south of the axis and cold to the north. The meanders squeeze the
    contrast into narrow bands — the kinematics of frontogenesis — which
    `diagnostics.front_stats` measures (peak gradient, frontal area, mean
    Petterssen frontogenesis). The single layer does not feel the
    temperature; dynamically active fronts need the two-layer model on the
    roadmap. Uses van Leer advection by default; at 64x32 the peak gradient
    grows 2.4x in 300 steps (1.4x with upwind)
  - `rossby`: a balanced wave-number-2 planetary wave on a beta plane
    (`beta = 1.6e-11 m^-1 s^-1`) that drifts west at the Rossby phase speed
    `c = -beta / (k^2 + l^2 + 1/Ld^2)` = -8.5 m/s, about 5,100 km in 6.9 days
    (100 km grid, 300 s step). Measured at 64x32: phase speed within 1.4% of
    theory for wave number 1 and 0.9% for wave number 2
- **Report** (`atmoslab/render.py`): one HTML file with embedded frames
  (uint8 height per frame with its own range, 2x2-averaged vorticity,
  sub-sampled wind vectors), play/pause, step, scrub, speed, field switcher,
  arrow toggle, legend, per-frame stats, a run summary, and SVG charts
  generated in Python (energy with the viscous share, mass, PV
  conservation, and for tracer runs a tracer field plus a front-strength
  chart)
- **CLI** (`atmoslab/cli.py`): `--scenario`, `--steps`, `--frames`, `--seed`,
  `--nx`, `--ny`, `--dt`, `--out`

## Requirements

- Python 3.9 or newer (developed against 3.9.6)
- No third-party packages
- A modern browser for the reports

## Usage

```
$ python3 -m atmoslab --scenario jet --steps 2000 --out reports/jet.html
atmos-lab: scenario=jet grid=128x64 steps=2000 (Perturbed geostrophic jet meandering into troughs and ridges)
  step   250  day  0.43  max wind  39.5 m/s  KE 5.948e+18 J  mass drift +0.0e+00  (6.8s)
  step   500  day  0.87  max wind  32.6 m/s  KE 5.309e+18 J  mass drift +0.0e+00  (13.7s)
  step   750  day  1.30  max wind  29.6 m/s  KE 4.935e+18 J  mass drift +0.0e+00  (21.2s)
  step  1000  day  1.74  max wind  27.4 m/s  KE 4.532e+18 J  mass drift +0.0e+00  (28.5s)
  step  1250  day  2.17  max wind  26.5 m/s  KE 4.214e+18 J  mass drift +0.0e+00  (35.6s)
  step  1500  day  2.60  max wind  26.9 m/s  KE 4.040e+18 J  mass drift +0.0e+00  (42.6s)
  step  1750  day  3.04  max wind  26.5 m/s  KE 3.769e+18 J  mass drift +0.0e+00  (49.6s)
  step  2000  day  3.47  max wind  26.0 m/s  KE 3.580e+18 J  mass drift +0.0e+00  (57.3s)
advection: upwind
energy 1.0457e+19 -> 5.5938e+18 J (-46.51%), max |mass drift| 0.0e+00
wrote reports/jet.html (1138 KB, 81 frames) in 57.3s
```

The other scenarios:

```
$ python3 -m atmoslab --scenario mountain --steps 2000 --out reports/mountain.html
...
energy 1.3028e+19 -> 1.2630e+19 J (-3.06%), max |mass drift| 0.0e+00
wrote reports/mountain.html (1138 KB, 81 frames) in 57.3s

$ python3 -m atmoslab --scenario blob --steps 2000 --out reports/blob.html
...
energy 2.3413e+17 -> 1.9083e+17 J (-18.49%), max |mass drift| 0.0e+00
wrote reports/blob.html (1138 KB, 81 frames) in 57.4s
```

```
$ python3 -m atmoslab --scenario front --steps 2000 --out out/front.html
...
advection: vanleer
energy 1.0457e+19 -> 9.2620e+18 J (-11.43%), max |mass drift| 0.0e+00
fronts: peak gradient 6.81x starting, frontal area 37.3% at the end
wrote out/front.html (2006 KB, 81 frames) in 138.8s

$ python3 -m atmoslab --scenario rossby --steps 2000 --out out/rossby.html
atmos-lab: scenario=rossby grid=128x64 steps=2000 (Planetary wave drifting west on a beta plane)
...
advection: upwind
energy 2.7837e+16 -> 2.6777e+16 J (-3.81%), max |mass drift| 0.0e+00
wrote out/rossby.html (1138 KB, 81 frames) in 47.2s
```

The diagnostics behind the charts can be exported for plotting elsewhere:

```
$ python3 -m atmoslab --scenario blob --steps 100 --frames 4 --nx 64 --ny 32 --out out/b.html --stats-csv out/b.csv --quiet
$ cut -d, -f1-2,4,7 out/b.csv
step,time_s,mass_drift,energy_J
0,0.0,0.0,1.8896812655003526e+17
25,7500.0,0.0,1.8676600088077296e+17
50,15000.0,0.0,1.867512717228044e+17
75,22500.0,0.0,1.838732211452336e+17
100,30000.0,0.0,1.8471905388660816e+17
```

`python3 -m atmoslab.cli` works too. Options:

| flag | default | meaning |
|------|---------|---------|
| `--scenario` | `jet` | `jet`, `mountain`, `blob` or `rossby` |
| `--steps` | 2000 | number of time steps |
| `--frames` | 80 | snapshots stored in the report (plus the initial state) |
| `--seed` | 0 | seed for the jet's meander phase and noise |
| `--nx`, `--ny` | 128, 64 | grid size |
| `--dt` | per scenario | time step in seconds (150 for `jet`, 300 otherwise) |
| `--advection` | per scenario | `upwind` (first order) or `vanleer` (flux-limited, second order); `front` defaults to `vanleer`, the rest to `upwind` |
| `--out` | `report.html` | output path (directories are created) |
| `--beta` | per scenario | beta-plane df/dy in 1/(m s) (`1.6e-11` for `rossby`, `0` otherwise) |
| `--stats-csv` | none | also write every snapshot's diagnostics (step, time, mass drift, energies, viscous loss, max wind, vorticity, depth range, PV extremes, potential enstrophy, and front columns for tracer runs) as CSV |

The reported mass drift is `(M - M0) / M0`, with each total summed by
`math.fsum`. The flux-form scheme keeps it at zero or within a few ulps.
Energy is not conserved: first-order upwind advection is diffusive, and the
jet loses about half its energy over 3.5 days. That is the price of a cheap,
monotone, very stable scheme.

`--advection vanleer` switches depth and momentum advection to a MUSCL
scheme with van Leer limited slopes (still one flux per face, so mass stays
exact). It costs about 2x the time per step and keeps far more energy:

```
$ python3 -m atmoslab --scenario blob --steps 500 --out out/blob-upwind.html
...
energy 2.3413e+17 -> 2.1976e+17 J (-6.14%), max |mass drift| 0.0e+00
$ python3 -m atmoslab --scenario blob --steps 500 --advection vanleer --out out/blob-vanleer.html
...
energy 2.3413e+17 -> 2.3084e+17 J (-1.40%), max |mass drift| 0.0e+00
```

### Library use

```python
from atmoslab import scenarios, diagnostics

m = scenarios.make("blob", nx=128, ny=64)
m.run(500)
print(diagnostics.summary(m))          # mass, energy, max wind, vorticity...
ug, vg = diagnostics.geostrophic_wind(m)
```

`ShallowWaterModel(nx, ny, dx=1e5, dt=300, f=1e-4, nu=2e4, depth=1500)` can
also be built directly: fill `h`, `b`, `u`, `v` (flat lists, row-major,
`j` northward) and call `step()` or `run(n)`.

## Viewing the reports in a browser

Three reports are committed in `reports/`, with an `index.html` linking them.
From the repository root:

```
python3 -m http.server 8000
```

then open <http://localhost:8000/> or go straight to
<http://localhost:8000/reports/jet.html>. The reports are single files with
no external assets, so opening one directly from disk also works. Inside a
report:

- **Field**: surface height (colour range rescaled every frame so weak late
  waves stay visible; the legend shows the range) or relative vorticity
  (red = cyclonic, blue = anticyclonic)
- **wind arrows**: winds at every 8th cell, scaled to the strongest wind in the run
- **Pause / step / slider / speed** for playback; space toggles play
- below the map: the **energy chart** (kinetic, potential and total as a
  fraction of the initial total) and the **mass chart** (relative drift)

## Tests

```
$ python3 -m unittest discover -s tests -v
...
Ran 49 tests in 65.8s

OK
```

The suite runs on reduced grids (64x32 and smaller) and checks (bar →
measured):

- **mass conservation**: relative drift below 1e-8 after 300 steps for every
  scenario — measured **exactly 0.0** over 3,000 steps at full 128x64 scale;
  zero normal flow through the walls
- **geostrophic balance**: for the unperturbed jet, the diagnosed geostrophic
  wind matches the model wind (correlation > 0.99, same sign, within 10%) —
  measured correlation **1.0000** and worst mismatch **0.6%**; the
  balanced jet stays steady (max |v| < 0.05 m/s after 200 steps — measured
  **0.0011 m/s**), while the same wind over a flat surface immediately
  generates > 1 m/s of ageostrophic flow (measured **13.3 m/s**); a
  collapsing dome adjusts to an *anticyclone* (negative vorticity at the
  centre, eastward wind to the north, westward to the south) whose
  time-averaged wind tracks the geostrophic wind (correlation > 0.95 —
  measured **0.992**)
- **stability**: no NaNs or infinities, depth stays positive, CFL < 1 for
  400 steps of every scenario — measured CFL **0.38-0.46**; a resting
  fluid, even over rough topography, stays at rest
- **determinism**: same seed gives identical fields and identical reports;
  different seeds differ
- **diagnostics and output**: vorticity of a uniform shear, energy partition,
  periodic shifts, valid SVG charts, frame counts and sizes of the embedded
  data, CLI end to end

## Numerical notes

- Grid: `h`, `b` at cell centres; `u` on west faces (periodic); `v` on south
  faces with rows `0` and `ny` fixed at zero (walls).
- Continuity: `h -= dt * div(F)` with upwind face fluxes `F = u * h_upwind`.
  Every flux leaves one cell and enters its neighbour, so the global sum
  changes only by round-off.
- Momentum: upwind `u·grad(u)`, Coriolis with the 4-point average of the
  other component, pressure gradient from the *updated* surface
  (forward-backward), Laplacian diffusion `nu = 2e4` (`5e3` for the jet).
- Gravity-wave speed is `sqrt(g H) ≈ 121 m/s` for `H = 1500 m`, and the
  Rossby deformation radius is `sqrt(g H) / f ≈ 1200 km`. The default steps
  keep the Courant number around 0.4-0.5.

## Roadmap

The solver's conservation and balance behavior is the center of gravity,
so most of the remaining work is hard-problem work on the dynamics:

- Done: van Leer flux-limited advection (`--advection vanleer`: jet
  energy loss over 3.5 days 46.5% -> 11.4%), PV and potential-enstrophy
  diagnostics with a report chart, viscous vs advective energy accounting,
  beta-plane Coriolis with a Rossby dispersion test, and a passive-tracer
  `front` scenario with frontogenesis diagnostics.
- The regenerated jet report shows why: of its 46.51% energy loss only
  0.45% is the explicit Laplacian viscosity; 46.06% is upwind advection
  and time stepping.
- **Make van Leer the default** once the balance and adjustment scores
  above are re-measured with it (it costs about 2x per step).
- **Two-layer model** for baroclinic instability and dynamically active
  fronts: the `front` tracer becomes the interface/temperature, reusing
  the same conservation harness and front diagnostics.
- Moisture tracer with condensation and latent heating, radiative
  relaxation and day/season forcing, and tracer advection in the report
  after the dynamics work above.

## License

MIT. See [LICENSE](LICENSE).
