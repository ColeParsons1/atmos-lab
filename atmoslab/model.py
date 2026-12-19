"""Single-layer shallow-water model on an Arakawa C-grid.

Geometry and storage (row-major, ``j`` increasing northward):

* ``h`` (fluid depth) and ``b`` (bottom topography) live at cell centres,
  ``nx * ny`` values, index ``c = j * nx + i``.
* ``u`` lives on the west face of each cell, ``nx * ny`` values. The domain
  is periodic in x, so the east face of cell ``c`` is the west face of its
  eastern neighbour.
* ``v`` lives on the south face of each cell, ``nx * (ny + 1)`` values; rows
  ``0`` and ``ny`` are the solid southern/northern walls and stay zero.

Equations (f-plane, rotating shallow water)::

    dh/dt = -div(h * velocity)                         (flux form, upwind h)
    du/dt = -u du/dx - v du/dy + f v - g d(h+b)/dx + nu lap(u)
    dv/dt = -u dv/dx - v dv/dy - f u - g d(h+b)/dy + nu lap(v)

Advection is first-order upwind. Time stepping is forward-backward: depth is
updated first, the new surface drives the pressure-gradient force, and the
Coriolis terms are applied one component at a time (alternating order each
step), which keeps inertia-gravity waves stable without an implicit solve.

Because continuity is written as a divergence of face fluxes with zero flux
through the walls, total mass is conserved to floating-point round-off.

Everything is plain Python lists; each operator is a list comprehension over
pre-computed neighbour index arrays so a 128x64 grid runs at roughly 50-60
steps per second.
"""

from __future__ import annotations

import math
from operator import sub


def shift_west(a, nx):
    """Periodic neighbour to the west: out[j, i] = a[j, i - 1] (row-major)."""
    out = []
    ext = out.extend
    for r in range(0, len(a), nx):
        ext(a[r + nx - 1:r + nx])
        ext(a[r:r + nx - 1])
    return out


def shift_east(a, nx):
    """Periodic neighbour to the east: out[j, i] = a[j, i + 1] (row-major)."""
    out = []
    ext = out.extend
    for r in range(0, len(a), nx):
        ext(a[r + 1:r + nx])
        ext(a[r:r + 1])
    return out


def vl_slopes(a, lo, hi):
    """Van Leer limited slopes from backward (``a - lo``) and forward
    (``hi - a``) differences: their harmonic mean when they agree in sign,
    zero at extrema (where their product is not positive)."""
    return [2.0 * p / (d1 + d2) if (p := d1 * d2) > 0.0 else 0.0
            for d1, d2 in zip(map(sub, a, lo), map(sub, hi, a))]


def limited_derivative(q, qlo, qhi, slope, nx, k, vel, periodic, padded=False):
    """Flux-limited upwind difference of ``q`` along one axis (in units of
    q, i.e. not yet divided by the grid spacing).

    For an advecting velocity ``a > 0`` this is
    ``(q - qlo) + c * (s - s_lo)`` with ``c = (1 - k*a) / 2``, and the mirror
    image for ``a < 0``: the difference of MUSCL face values reconstructed
    from the upwind side. ``slope`` holds the limited slope of every point;
    along x the neighbours' slopes are periodic shifts, along y they are the
    rows above/below, repeated at the domain edges (zero-gradient). With
    ``padded`` the slope array already has one extra row on each side.
    """
    if periodic:
        s, slo, shi = slope, shift_west(slope, nx), shift_east(slope, nx)
    elif padded:
        s, slo, shi = slope[nx:-nx], slope[:-2 * nx], slope[2 * nx:]
    else:
        s, slo, shi = slope, slope[:nx] + slope[:-nx], slope[nx:] + slope[-nx:]
    return [((c - lo) + 0.5 * (1.0 - k * a) * (sc - sl)) if a > 0.0
            else ((hi - c) - 0.5 * (1.0 + k * a) * (sh - sc))
            for c, lo, hi, sc, sl, sh, a in zip(q, qlo, qhi, s, slo, shi, vel)]


ADVECTION_SCHEMES = ("upwind", "vanleer")


class ShallowWaterModel:
    def __init__(self, nx: int = 128, ny: int = 64, dx: float = 1.0e5,
                 dy: float = None, dt: float = 300.0, g: float = 9.81,
                 f: float = 1.0e-4, nu: float = 2.0e4, depth: float = 1500.0,
                 advection: str = "upwind", beta: float = 0.0):
        if advection not in ADVECTION_SCHEMES:
            raise ValueError("unknown advection scheme %r (choose from %s)"
                             % (advection, ", ".join(ADVECTION_SCHEMES)))
        self.advection = advection
        self.nx, self.ny = nx, ny
        self.dx = dx
        self.dy = dx if dy is None else dy
        self.dt = dt
        self.g = g
        self.f = f
        self.beta = beta   # df/dy (1/(m s)); f = f + beta * (y - mid-channel)
        self._fdt_key = None
        self.nu = nu
        self.mean_depth = depth
        n = nx * ny
        self.h = [float(depth)] * n
        self.b = [0.0] * n
        self.u = [0.0] * n
        self.v = [0.0] * (nx * (ny + 1))
        self.time = 0.0
        self.steps = 0
        # optional passive tracer (e.g. a temperature-like scalar), one value
        # per cell; None disables it
        self.tracer = None
        self._build_indices()

    # ----------------------------------------------------------- indexing
    def _build_indices(self):
        nx, ny = self.nx, self.ny
        # periodic west/east neighbour of every cell (used by diagnostics)
        self.W = [j * nx + (i - 1) % nx for j in range(ny) for i in range(nx)]
        self.E = [j * nx + (i + 1) % nx for j in range(ny) for i in range(nx)]

    def coriolis(self, y):
        """Coriolis parameter at distance ``y`` (m) north of the southern wall
        (beta plane centred on the middle of the channel)."""
        return self.f + self.beta * (y - 0.5 * self.ny * self.dy)

    def coriolis_rows(self):
        """f at the cell-centre row of every cell (row-major, nx * ny values)."""
        nx, dy = self.nx, self.dy
        return [self.coriolis((j + 0.5) * dy) for j in range(self.ny) for _ in range(nx)]

    def _fdt(self):
        """Cached f*dt at u points (cell rows) and interior v faces."""
        key = (self.f, self.beta, self.dt, self.dy)
        if self._fdt_key != key:
            nx, ny, dy, dt = self.nx, self.ny, self.dy, self.dt
            self._fdt_u = [self.coriolis((j + 0.5) * dy) * dt
                           for j in range(ny) for _ in range(nx)]
            self._fdt_v = [self.coriolis(j * dy) * dt for j in range(1, ny) for _ in range(nx)]
            self._fdt_key = key
        return self._fdt_u, self._fdt_v

    def cell(self, i, j):
        return j * self.nx + i

    # ------------------------------------------------------- diagnostics
    def surface(self):
        return [h + b for h, b in zip(self.h, self.b)]

    def has_nan(self):
        for arr in (self.h, self.u, self.v):
            for x in arr:
                if x != x or x in (float("inf"), float("-inf")):
                    return True
        return False

    # ------------------------------------------------------------- step
    def step(self):
        nx = self.nx
        dt, dx, dy = self.dt, self.dx, self.dy
        h, u, v, b = self.h, self.u, self.v, self.b

        # ---- continuity: fluxes through faces ---------------------------
        kx, ky = dt / dx, dt / dy
        hW = shift_west(h, nx)
        zeros = [0.0] * nx
        if self.advection == "upwind":
            Fx = [uu * (hw if uu > 0.0 else hc) for uu, hw, hc in zip(u, hW, h)]
            Fy = zeros + [vv * (hs if vv > 0.0 else hn)
                          for vv, hs, hn in zip(v[nx:-nx], h[:-nx], h[nx:])] + zeros
        else:
            # MUSCL / flux-limited: upwind value plus a van Leer limited
            # slope, scaled by (1 - Courant) as in Lax-Wendroff. Still one
            # flux per face, so mass stays conserved to round-off.
            sx = vl_slopes(h, hW, shift_east(h, nx))
            sxW = shift_west(sx, nx)
            Fx = [uu * (hw + 0.5 * (1.0 - kx * uu) * sw if uu > 0.0
                        else hc - 0.5 * (1.0 + kx * uu) * sc)
                  for uu, hw, hc, sw, sc in zip(u, hW, h, sxW, sx)]
            sy = vl_slopes(h, h[:nx] + h[:-nx], h[nx:] + h[-nx:])   # zero at walls
            Fy = zeros + [vv * (hs + 0.5 * (1.0 - ky * vv) * ss if vv > 0.0
                                else hn - 0.5 * (1.0 + ky * vv) * sn)
                          for vv, hs, hn, ss, sn in zip(v[nx:-nx], h[:-nx], h[nx:],
                                                        sy[:-nx], sy[nx:])] + zeros
        FxE = shift_east(Fx, nx)
        h_old = h
        h = [hc - kx * (fe - fw) - ky * (fn - fs)
             for hc, fe, fw, fn, fs in zip(h, FxE, Fx, Fy[nx:], Fy[:-nx])]
        self.h = h
        if self.tracer is not None:
            self.tracer = self._advect_tracer(self.tracer, h_old, h, Fx, Fy, u, v)

        eta = [a + c for a, c in zip(h, b)]
        if self.steps % 2 == 0:
            u = self._update_u(u, v, eta)
            v = self._update_v(u, v, eta)
        else:
            v = self._update_v(u, v, eta)
            u = self._update_u(u, v, eta)
        self.u, self.v = u, v
        self.time += dt
        self.steps += 1

    def _advect_tracer(self, th, h_old, h_new, Fx, Fy, u, v):
        """Advance a passive tracer in flux form with the same mass fluxes
        as the continuity equation: (h th)' = h th - dt div(F th_face).

        Using the very same fluxes keeps a uniform tracer exactly uniform and
        conserves the tracer content sum(h th) to round-off. Face values are
        upwind, plus van Leer limited slopes when ``advection='vanleer'``.
        """
        nx = self.nx
        kx, ky = self.dt / self.dx, self.dt / self.dy
        tW = shift_west(th, nx)
        zeros = [0.0] * nx
        if self.advection == "upwind":
            Gx = [f * (tw if uu > 0.0 else tc) for f, uu, tw, tc in zip(Fx, u, tW, th)]
            Gy = zeros + [f * (ts if vv > 0.0 else tn)
                          for f, vv, ts, tn in zip(Fy[nx:-nx], v[nx:-nx], th[:-nx], th[nx:])] + zeros
        else:
            sx = vl_slopes(th, tW, shift_east(th, nx))
            sxW = shift_west(sx, nx)
            Gx = [f * (tw + 0.5 * (1.0 - kx * uu) * sw if uu > 0.0
                       else tc - 0.5 * (1.0 + kx * uu) * sc)
                  for f, uu, tw, tc, sw, sc in zip(Fx, u, tW, th, sxW, sx)]
            sy = vl_slopes(th, th[:nx] + th[:-nx], th[nx:] + th[-nx:])
            Gy = zeros + [f * (ts + 0.5 * (1.0 - ky * vv) * ss if vv > 0.0
                               else tn - 0.5 * (1.0 + ky * vv) * sn)
                          for f, vv, ts, tn, ss, sn in zip(Fy[nx:-nx], v[nx:-nx], th[:-nx],
                                                           th[nx:], sy[:-nx], sy[nx:])] + zeros
        GxE = shift_east(Gx, nx)
        return [(ho * tc - kx * (ge - gw) - ky * (gn - gs)) / hn
                for ho, hn, tc, ge, gw, gn, gs in zip(h_old, h_new, th, GxE, Gx,
                                                      Gy[nx:], Gy[:-nx])]

    def _update_u(self, u, v, eta):
        nx = self.nx
        dt, dx, dy, g, nu = self.dt, self.dx, self.dy, self.g, self.nu
        vS = v[:-nx]
        vN = v[nx:]
        vSW = shift_west(vS, nx)
        vNW = shift_west(vN, nx)
        uW = shift_west(u, nx)
        uE = shift_east(u, nx)
        uN = u[nx:] + u[-nx:]   # clamped at the northern wall (free slip)
        uS = u[:nx] + u[:-nx]   # clamped at the southern wall
        etaW = shift_west(eta, nx)
        a_pg = g * dt / dx
        a_x = dt / dx
        a_y = dt / dy
        a_nu = nu * dt / (dx * dx)
        fdt = self._fdt()[0]
        va = [0.25 * (p + q + r + s) for p, q, r, s in zip(vS, vN, vSW, vNW)]
        if self.advection != "upwind":
            ax = limited_derivative(u, uW, uE, vl_slopes(u, uW, uE), nx, a_x, u, periodic=True)
            ay = limited_derivative(u, uS, uN, vl_slopes(u, uS, uN), nx, a_y, va, periodic=False)
            return [uc - a_x * uc * dx_ - a_y * vv * dy_
                    + fd * vv
                    - a_pg * (ec - ew)
                    + a_nu * (ue + uw + un + us - 4.0 * uc)
                    for uc, dx_, dy_, uw, ue, un, us, ec, ew, vv, fd in zip(
                        u, ax, ay, uW, uE, uN, uS, eta, etaW, va, fdt)]
        return [uc
                - a_x * uc * ((uc - uw) if uc > 0.0 else (ue - uc))
                - a_y * vv * ((uc - us) if vv > 0.0 else (un - uc))
                + fd * vv
                - a_pg * (ec - ew)
                + a_nu * (ue + uw + un + us - 4.0 * uc)
                for uc, uw, ue, un, us, ec, ew, vv, fd in zip(
                    u, uW, uE, uN, uS, eta, etaW, va, fdt)]

    def _update_v(self, u, v, eta):
        nx = self.nx
        dt, dx, dy, g, nu = self.dt, self.dx, self.dy, self.g, self.nu
        # interior faces k = 0..nx*(ny-1)-1 sit between cell k (below) and k+nx (above)
        vi = v[nx:-nx]
        vN = v[2 * nx:]
        vS = v[:-2 * nx]
        vW = shift_west(vi, nx)
        vE = shift_east(vi, nx)
        u_above = u[nx:]
        u_below = u[:-nx]
        uE_all = shift_east(u, nx)
        ua = [0.25 * (p + q + r + s)
              for p, q, r, s in zip(u_above, u_below, uE_all[nx:], uE_all[:-nx])]
        e_above = eta[nx:]
        e_below = eta[:-nx]
        a_pg = g * dt / dy
        a_x = dt / dx
        a_y = dt / dy
        a_nu = nu * dt / (dx * dx)
        fdt = self._fdt()[1]
        if self.advection != "upwind":
            ax = limited_derivative(vi, vW, vE, vl_slopes(vi, vW, vE), nx, a_x, ua, periodic=True)
            # slopes on the full v array; the wall rows (always zero) get none
            sy = [0.0] * nx + vl_slopes(vi, vS, vN) + [0.0] * nx
            ay = limited_derivative(vi, vS, vN, sy, nx, a_y, vi, periodic=False, padded=True)
            new = [vc - a_x * uu * dx_ - a_y * vc * dy_
                   - fd * uu
                   - a_pg * (ea - eb)
                   + a_nu * (ve + vw + vn + vs - 4.0 * vc)
                   for vc, dx_, dy_, vw, ve, vn, vs, uu, ea, eb, fd in zip(
                       vi, ax, ay, vW, vE, vN, vS, ua, e_above, e_below, fdt)]
            zeros = [0.0] * nx
            return zeros + new + zeros
        new = [vc
               - a_x * uu * ((vc - vw) if uu > 0.0 else (ve - vc))
               - a_y * vc * ((vc - vs) if vc > 0.0 else (vn - vc))
               - fd * uu
               - a_pg * (ea - eb)
               + a_nu * (ve + vw + vn + vs - 4.0 * vc)
               for vc, vw, ve, vn, vs, uu, ea, eb, fd in zip(
                   vi, vW, vE, vN, vS, ua, e_above, e_below, fdt)]
        zeros = [0.0] * nx
        return zeros + new + zeros

    def run(self, steps, callback=None, every=1):
        for _ in range(steps):
            self.step()
            if callback is not None and self.steps % every == 0:
                callback(self)
        return self

    def cfl(self):
        """Gravity-wave + advective Courant number (should stay below ~0.7)."""
        c = math.sqrt(self.g * max(self.h))
        umax = max(max(abs(x) for x in self.u), max(abs(x) for x in self.v))
        return (c + umax) * self.dt / min(self.dx, self.dy)
