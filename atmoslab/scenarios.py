"""Initial conditions: perturbed jet, flow over a mountain, dense blob."""

from __future__ import annotations

import math
import random

from . import diagnostics
from .model import ShallowWaterModel


def sech2(x):
    c = math.cosh(x)
    return 1.0 / (c * c)


def balance_zonal_flow(m, u_of_row, h_south):
    """Set a zonal flow u(j) and a depth h(j) in exact discrete geostrophic
    balance on the C-grid: f * avg(u) = -g * d(h + b)/dy at every v face.

    ``h_south`` is the surface height of the southernmost row before mass
    adjustment; topography is subtracted afterwards so the *surface* is
    balanced.
    """
    nx, ny = m.nx, m.ny
    eta_row = [0.0] * ny
    eta_row[0] = h_south
    for j in range(1, ny):
        ua = 0.5 * (u_of_row[j] + u_of_row[j - 1])
        eta_row[j] = eta_row[j - 1] - m.coriolis(j * m.dy) * m.dy / m.g * ua
    for j in range(ny):
        for i in range(nx):
            c = j * nx + i
            m.u[c] = u_of_row[j]
            m.h[c] = eta_row[j] - m.b[c]
    return eta_row


def jet(nx=128, ny=64, seed=0, perturb=True, u0=40.0, width_km=500.0,
        meander_km=500.0, wavenumber=2, **kw):
    """Barotropically unstable sech^2 jet in geostrophic balance.

    Unperturbed (``perturb=False``) the zonal jet and its depth field are in
    exact discrete balance and the flow is steady apart from diffusion.
    With ``perturb=True`` the jet axis is displaced north-south by a
    wave-number-``wavenumber`` meander of amplitude ``meander_km`` (with the
    matching geostrophic u and v) plus seeded depth noise; the meanders then
    steepen into troughs and ridges with closed cyclonic and anticyclonic
    circulations over a few simulated days.

    Defaults use a finer 50 km grid (6400 x 3200 km domain) and a 150 s step
    so the jet spans ten cells and is not smeared out by upwind diffusion.
    """
    kw.setdefault("dx", 5.0e4)
    kw.setdefault("dt", 150.0)
    kw.setdefault("nu", 5.0e3)
    m = ShallowWaterModel(nx, ny, **kw)
    L = width_km * 1e3
    y0 = 0.5 * ny * m.dy
    if not perturb:
        rows = [u0 * sech2(((j + 0.5) * m.dy - y0) / L) for j in range(ny)]
        eta = balance_zonal_flow(m, rows, 0.0)
        shift = m.mean_depth - sum(eta) / ny
        m.h = [x + shift for x in m.h]
        m.jet_axis = lambda x: y0
        m.scenario = "jet"
        return m

    rng = random.Random(seed)
    A = meander_km * 1e3
    k = 2 * math.pi * wavenumber / (nx * m.dx)
    phase = rng.uniform(0, 2 * math.pi)
    amp = m.f * u0 * L / m.g          # depth drop across half the jet

    def axis(x):
        return y0 + A * math.sin(k * x + phase)

    for j in range(ny):
        yc = (j + 0.5) * m.dy
        for i in range(nx):
            c = j * nx + i
            xc = (i + 0.5) * m.dx
            m.h[c] = m.mean_depth - amp * math.tanh((yc - axis(xc)) / L)
            m.h[c] += rng.uniform(-1.5, 1.5)
            xu = i * m.dx                       # u point: west face
            m.u[c] = u0 * sech2((yc - axis(xu)) / L)
    for j in range(1, ny):
        yv = j * m.dy
        for i in range(nx):
            xv = (i + 0.5) * m.dx
            m.v[j * nx + i] = (u0 * sech2((yv - axis(xv)) / L)
                               * A * k * math.cos(k * xv + phase))
    m.jet_axis = axis            # y of the jet axis as a function of x
    m.scenario = "jet"
    return m


def mountain(nx=128, ny=64, seed=0, u0=8.0, height=900.0, radius_km=500.0, **kw):
    """Uniform balanced westerly flow impinging on an isolated Gaussian mountain."""
    m = ShallowWaterModel(nx, ny, **kw)
    R = radius_km * 1e3
    xc, yc = 0.25 * nx * m.dx, 0.5 * ny * m.dy
    for j in range(ny):
        for i in range(nx):
            r2 = ((i + 0.5) * m.dx - xc) ** 2 + ((j + 0.5) * m.dy - yc) ** 2
            m.b[j * nx + i] = height * math.exp(-r2 / (R * R))
    eta = balance_zonal_flow(m, [u0] * ny, 0.0)
    shift = m.mean_depth - sum(eta) / ny
    m.h = [x + shift for x in m.h]
    m.scenario = "mountain"
    return m


def blob(nx=128, ny=64, seed=0, amplitude=200.0, radius_km=900.0, **kw):
    """A fluid at rest with a raised Gaussian dome of dense fluid.

    The dome collapses, radiates inertia-gravity waves, and leaves behind a
    geostrophically adjusted anticyclone (clockwise flow around the high).
    The default radius is comparable to the Rossby deformation radius
    sqrt(g H) / f (about 1200 km), so a good part of the dome survives the
    adjustment instead of radiating away entirely.
    """
    m = ShallowWaterModel(nx, ny, **kw)
    R = radius_km * 1e3
    xc, yc = 0.5 * nx * m.dx, 0.5 * ny * m.dy
    for j in range(ny):
        for i in range(nx):
            r2 = ((i + 0.5) * m.dx - xc) ** 2 + ((j + 0.5) * m.dy - yc) ** 2
            m.h[j * nx + i] += amplitude * math.exp(-r2 / (R * R))
    m.scenario = "blob"
    return m


def front(nx=128, ny=64, seed=0, contrast=10.0, **kw):
    """The meandering jet carrying a temperature-like tracer: warm air
    (+contrast/2 K) to the south of the jet axis and cold air to the north,
    with a smooth transition as wide as the jet.

    The single layer cannot feel the temperature (that needs the two-layer
    model on the roadmap), but its troughs and ridges deform the tracer
    exactly as they would a passive temperature field: the gradient
    collapses into narrow bands, i.e. the kinematics of frontogenesis.
    ``model.front_threshold`` is the starting peak gradient; zones that
    exceed it count as fronts. Van Leer advection is the default here,
    since upwind diffusion would smear the bands it is meant to show.
    """
    kw.setdefault("advection", "vanleer")
    width_km = kw.get("width_km", 500.0)
    m = jet(nx, ny, seed=seed, **kw)
    L = width_km * 1e3
    m.tracer = [-0.5 * contrast * math.tanh(((c // nx + 0.5) * m.dy
                                             - m.jet_axis(((c % nx) + 0.5) * m.dx)) / L)
                for c in range(nx * ny)]
    m.front_threshold = max(diagnostics.tracer_gradient(m))
    m.scenario = "front"
    return m


def rossby_phase_speed(m, wavenumber=1):
    """Linear Rossby-wave phase speed (m/s, negative = westward) of the
    channel's gravest meridional mode with ``wavenumber`` waves around the
    domain: c = -beta / (k^2 + l^2 + 1 / Ld^2), Ld = sqrt(g H) / f."""
    k = 2 * math.pi * wavenumber / (m.nx * m.dx)
    l = math.pi / (m.ny * m.dy)
    return -m.beta / (k * k + l * l + m.f * m.f / (m.g * m.mean_depth))


def rossby(nx=128, ny=64, seed=0, amplitude=10.0, wavenumber=2, **kw):
    """A geostrophically balanced planetary (Rossby) wave on a beta plane.

    Surface height eta = A sin(k x) sin(pi y / Ly) with the matching
    geostrophic wind; beta defaults to 1.6e-11 1/(m s) (mid-latitudes). The
    pattern drifts west at close to :func:`rossby_phase_speed`, slower for
    longer meridional and zonal scales, with no forcing at all.
    """
    kw.setdefault("beta", 1.6e-11)
    m = ShallowWaterModel(nx, ny, **kw)
    k = 2 * math.pi * wavenumber / (nx * m.dx)
    Ly = ny * m.dy
    l = math.pi / Ly
    gf = m.g / m.f
    for j in range(ny):
        yc = (j + 0.5) * m.dy
        for i in range(nx):
            c = j * nx + i
            m.h[c] = m.mean_depth + amplitude * math.sin(k * (i + 0.5) * m.dx) * math.sin(l * yc)
            # u = -(g/f) d(eta)/dy at the west face
            m.u[c] = -gf * amplitude * math.sin(k * i * m.dx) * l * math.cos(l * yc)
    for j in range(1, ny):
        for i in range(nx):
            # v = (g/f) d(eta)/dx at the south face
            m.v[j * nx + i] = (gf * amplitude * k * math.cos(k * (i + 0.5) * m.dx)
                               * math.sin(l * j * m.dy))
    m.scenario = "rossby"
    return m


SCENARIOS = {
    "jet": (jet, "Perturbed geostrophic jet meandering into troughs and ridges"),
    "mountain": (mountain, "Balanced westerly flow over an isolated Gaussian mountain"),
    "blob": (blob, "Dense fluid dome collapsing into gravity waves and an anticyclone"),
    "front": (front, "Meandering jet deforming a temperature contrast into fronts"),
    "rossby": (rossby, "Planetary wave drifting west on a beta plane"),
}


def make(name, **kw):
    """Build a scenario by name. Keyword arguments set to None are dropped,
    so scenario defaults (grid spacing, time step) apply."""
    kw = {k: v for k, v in kw.items() if v is not None}
    try:
        fn = SCENARIOS[name][0]
    except KeyError:
        raise ValueError("unknown scenario %r (choose from %s)"
                         % (name, ", ".join(sorted(SCENARIOS))))
    return fn(**kw)
