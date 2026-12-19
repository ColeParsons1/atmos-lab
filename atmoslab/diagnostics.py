"""Integral and field diagnostics for :class:`ShallowWaterModel`."""

from __future__ import annotations

import math

from .model import shift_east, shift_west


def total_mass(m):
    """Total fluid volume (m^3); conserved exactly by the flux-form scheme."""
    return math.fsum(m.h) * m.dx * m.dy


def tracer_content(m):
    """Integral of h * tracer (tracer units * m^3); conserved by the
    flux-form tracer scheme. Zero when the model carries no tracer."""
    if m.tracer is None:
        return 0.0
    return math.fsum(h * t for h, t in zip(m.h, m.tracer)) * m.dx * m.dy


def cell_velocity(m):
    """Velocity components interpolated to cell centres."""
    nx = m.nx
    u, v = m.u, m.v
    uc = [0.5 * (a + u[k]) for a, k in zip(u, m.E)]
    vc = [0.5 * (a + b) for a, b in zip(v[:-nx], v[nx:])]
    return uc, vc


def kinetic_energy(m):
    uc, vc = cell_velocity(m)
    return 0.5 * math.fsum(h * (a * a + b * b) for h, a, b in zip(m.h, uc, vc)) * m.dx * m.dy


def potential_energy(m):
    """Available potential energy relative to a flat free surface."""
    eta = m.surface()
    mean = math.fsum(m.h) / len(m.h) + math.fsum(m.b) / len(m.b)
    return 0.5 * m.g * math.fsum((e - mean) ** 2 for e in eta) * m.dx * m.dy


def energy(m):
    ke = kinetic_energy(m)
    pe = potential_energy(m)
    return {"kinetic": ke, "potential": pe, "total": ke + pe}


def vorticity(m):
    """Relative vorticity dv/dx - du/dy at cell centres (1/s).

    Computed at cell corners on the C-grid, then averaged to centres.
    Corners on the walls use du/dy = 0 (free slip).
    """
    nx, ny, dx, dy = m.nx, m.ny, m.dx, m.dy
    u, v = m.u, m.v
    # corner (i, j) sits at the south-west corner of cell (i, j); j = 0..ny
    z = [0.0] * (nx * (ny + 1))
    for j in range(1, ny):
        row = j * nx
        for i in range(nx):
            iw = (i - 1) % nx
            dvdx = (v[row + i] - v[row + iw]) / dx
            dudy = (u[row + i] - u[row - nx + i]) / dy
            z[row + i] = dvdx - dudy
    out = []
    for j in range(ny):
        r0, r1 = j * nx, (j + 1) * nx
        for i in range(nx):
            ie = (i + 1) % nx
            out.append(0.25 * (z[r0 + i] + z[r0 + ie] + z[r1 + i] + z[r1 + ie]))
    return out


def laplacian_dissipation(m):
    """Rate (W, negative) at which the explicit Laplacian viscosity removes
    kinetic energy right now: the sum of h * u * nu lap(u) over u faces plus
    the same for v, with the stencils and wall treatment of the model.
    Integrated over time it separates the deliberate viscosity from the
    implicit dissipation of the advection scheme."""
    nx = m.nx
    u, v, h, nu = m.u, m.v, m.h, m.nu
    if nu == 0.0:
        return 0.0
    inv = 1.0 / (m.dx * m.dx)
    uW, uE = shift_west(u, nx), shift_east(u, nx)
    uN = u[nx:] + u[-nx:]
    uS = u[:nx] + u[:-nx]
    hu = [0.5 * (a + b) for a, b in zip(h, shift_west(h, nx))]
    wu = math.fsum(hh * uc * (ue + uw + un + us - 4.0 * uc)
                   for hh, uc, uw, ue, un, us in zip(hu, u, uW, uE, uN, uS))
    vi = v[nx:-nx]
    vW, vE = shift_west(vi, nx), shift_east(vi, nx)
    hv = [0.5 * (a + b) for a, b in zip(h[:-nx], h[nx:])]
    wv = math.fsum(hh * vc * (ve + vw + vn + vs - 4.0 * vc)
                   for hh, vc, vw, ve, vn, vs in zip(hv, vi, vW, vE, v[2 * nx:], v[:-2 * nx]))
    return nu * inv * (wu + wv) * m.dx * m.dy


def potential_vorticity(m):
    """Shallow-water potential vorticity q = (zeta + f) / h at cell centres
    (1/(m s)). In the inviscid equations q is carried with the flow, so its
    extremes cannot grow; dissipation can only smooth them."""
    return [(z + f) / h for z, h, f in zip(vorticity(m), m.h, m.coriolis_rows())]


def potential_enstrophy(m):
    """Domain integral of h q^2 / 2 (m s^-2): an inviscid invariant that
    numerical diffusion can only decrease. Relative to its starting value it
    measures how much of the PV field a scheme preserves."""
    return 0.5 * math.fsum(h * q * q for h, q in zip(m.h, potential_vorticity(m))) * m.dx * m.dy


def geostrophic_wind(m):
    """Geostrophic wind (ug, vg) at cell centres from the surface slope.

    ug = -(g/f) d(eta)/dy, vg = (g/f) d(eta)/dx, centred differences
    (one-sided next to the walls).
    """
    nx, ny = m.nx, m.ny
    eta = m.surface()
    ug, vg = [], []
    for j in range(ny):
        k = m.g / m.coriolis((j + 0.5) * m.dy)
        jn, js = min(j + 1, ny - 1), max(j - 1, 0)
        span = (jn - js) * m.dy
        for i in range(nx):
            c = j * nx + i
            ug.append(-k * (eta[jn * nx + i] - eta[js * nx + i]) / span)
            vg.append(k * (eta[j * nx + (i + 1) % nx] - eta[j * nx + (i - 1) % nx]) / (2 * m.dx))
    return ug, vg


def correlation(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    saa = sum((x - ma) ** 2 for x in a)
    sbb = sum((y - mb) ** 2 for y in b)
    if saa == 0 or sbb == 0:
        return 0.0
    return sab / math.sqrt(saa * sbb)


def summary(m):
    e = energy(m)
    z = vorticity(m)
    q = potential_vorticity(m)
    return {
        "q_min": min(q),
        "q_max": max(q),
        "penstrophy": 0.5 * math.fsum(h * x * x for h, x in zip(m.h, q)) * m.dx * m.dy,
        "t": m.time,
        "mass": total_mass(m),
        "ke": e["kinetic"],
        "pe": e["potential"],
        "energy": e["total"],
        "max_speed": max(math.hypot(a, b) for a, b in zip(*cell_velocity(m))),
        "zeta_max": max(abs(x) for x in z),
        "h_min": min(m.h),
        "h_max": max(m.h),
    }
