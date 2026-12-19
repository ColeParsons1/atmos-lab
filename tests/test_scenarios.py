import math
import unittest

from atmoslab import diagnostics as diag
from atmoslab import scenarios
from atmoslab.model import ShallowWaterModel


def finite(arr):
    return all(math.isfinite(x) for x in arr)


class ConservationTest(unittest.TestCase):
    def check_mass(self, name, steps=300):
        m = scenarios.make(name, nx=64, ny=32, seed=1)
        m0 = diag.total_mass(m)
        m.run(steps)
        rel = abs(diag.total_mass(m) - m0) / m0
        self.assertLess(rel, 1e-8, "%s mass drift %.2e" % (name, rel))
        return m

    def test_mass_conserved_jet(self):
        self.check_mass("jet")

    def test_mass_conserved_mountain(self):
        self.check_mass("mountain")

    def test_mass_conserved_blob(self):
        self.check_mass("blob")

    def test_mass_conserved_with_limited_advection(self):
        for name in sorted(scenarios.SCENARIOS):
            m = scenarios.make(name, nx=48, ny=24, seed=1, advection="vanleer")
            m0 = diag.total_mass(m)
            m.run(200)
            rel = abs(diag.total_mass(m) - m0) / m0
            self.assertLess(rel, 1e-12, "%s mass drift %.2e" % (name, rel))
            self.assertGreater(min(m.h), 0.0, name)
            self.assertFalse(m.has_nan(), name)

    def test_unknown_advection_scheme(self):
        with self.assertRaises(ValueError):
            ShallowWaterModel(8, 8, advection="spectral")

    def test_walls_carry_no_flow(self):
        m = self.check_mass("blob", steps=100)
        nx = m.nx
        self.assertTrue(all(x == 0.0 for x in m.v[:nx]))
        self.assertTrue(all(x == 0.0 for x in m.v[-nx:]))


class TracerTest(unittest.TestCase):
    def test_uniform_tracer_stays_uniform(self):
        for adv in ("upwind", "vanleer"):
            m = scenarios.make("jet", nx=48, ny=24, advection=adv)
            m.tracer = [7.0] * len(m.h)
            m.run(150)
            self.assertLess(max(abs(t - 7.0) for t in m.tracer), 1e-11, adv)

    def test_tracer_content_conserved_and_bounded(self):
        for adv in ("upwind", "vanleer"):
            m = scenarios.make("jet", nx=48, ny=24, advection=adv)
            m.tracer = [math.tanh((c // m.nx - 12) / 3.0) for c in range(len(m.h))]
            lo, hi = min(m.tracer), max(m.tracer)
            c0 = diag.tracer_content(m)
            m.run(200)
            self.assertLess(abs(diag.tracer_content(m) - c0) / (abs(c0) + diag.total_mass(m)),
                            1e-12, adv)
            span = hi - lo
            self.assertGreater(min(m.tracer), lo - 0.01 * span, adv)
            self.assertLess(max(m.tracer), hi + 0.01 * span, adv)

    def test_limited_tracer_keeps_sharper_gradients(self):
        spread = {}
        for adv in ("upwind", "vanleer"):
            # a sharp step across the jet, smeared by its meanders
            m = scenarios.make("jet", nx=48, ny=24, advection=adv)
            m.tracer = [1.0 if c // m.nx >= 12 else 0.0 for c in range(len(m.h))]
            m.run(200)
            spread[adv] = sum(1 for t in m.tracer if 0.05 < t < 0.95)
        # measured: 1052 smeared cells with upwind, 824 with van Leer
        self.assertLess(spread["vanleer"], 0.85 * spread["upwind"])

    def test_no_tracer_by_default(self):
        m = scenarios.make("blob", nx=16, ny=8)
        self.assertIsNone(m.tracer)
        self.assertEqual(diag.tracer_content(m), 0.0)


class FrontTest(unittest.TestCase):
    def sharpening(self, adv):
        m = scenarios.make("front", nx=64, ny=32, advection=adv)
        th = m.front_threshold
        self.assertEqual(diag.front_stats(m, th)["front_area"], 0.0)
        m.run(200)
        return diag.front_stats(m, th)

    def test_meanders_collapse_temperature_contrast_into_fronts(self):
        vl = self.sharpening("vanleer")
        self.assertGreater(vl["grad_max"] / scenarios.make("front", nx=64, ny=32).front_threshold, 1.8)
        self.assertGreater(vl["front_area"], 0.1)
        self.assertGreater(vl["frontogenesis"], 0.0)     # fronts still strengthening
        up = self.sharpening("upwind")                   # smeared by upwind diffusion
        self.assertLess(up["front_area"], 0.5 * vl["front_area"])

    def test_front_defaults_to_limited_advection(self):
        m = scenarios.make("front", nx=64, ny=64)
        self.assertEqual(m.advection, "vanleer")
        self.assertEqual(len(m.tracer), 64 * 64)
        self.assertAlmostEqual(max(m.tracer) - min(m.tracer), 10.0, delta=1.0)


class StabilityTest(unittest.TestCase):
    def test_no_nans_any_scenario(self):
        for name in sorted(scenarios.SCENARIOS):
            m = scenarios.make(name, nx=64, ny=32, seed=2)
            m.run(400)
            self.assertFalse(m.has_nan(), name)
            self.assertTrue(finite(m.h) and finite(m.u) and finite(m.v), name)
            self.assertGreater(min(m.h), 0.0, name)
            self.assertLess(m.cfl(), 1.0, name)


class DeterminismTest(unittest.TestCase):
    def run_jet(self, seed):
        m = scenarios.make("jet", nx=48, ny=24, seed=seed)
        m.run(120)
        return m.h, m.u, m.v

    def test_same_seed_identical(self):
        self.assertEqual(self.run_jet(5), self.run_jet(5))

    def test_different_seed_differs(self):
        self.assertNotEqual(self.run_jet(5)[0], self.run_jet(6)[0])


class GeostrophyTest(unittest.TestCase):
    def test_balanced_jet_wind_matches_height_gradient(self):
        m = scenarios.jet(nx=64, ny=32, perturb=False)
        ug, vg = diag.geostrophic_wind(m)
        uc, vc = diag.cell_velocity(m)
        nx = m.nx
        interior = range(nx, len(uc) - nx)   # one-sided rows at walls excluded
        a = [uc[c] for c in interior]
        b = [ug[c] for c in interior]
        self.assertGreater(diag.correlation(a, b), 0.99)
        peak = max(a)
        for x, y in zip(a, b):
            if x > 0.2 * peak:
                self.assertGreater(y, 0.0)            # same sign (westerly)
                self.assertLess(abs(x - y) / x, 0.1)  # and within 10 %
        self.assertLess(max(abs(x) for x in vg), 1e-9)

    def test_balanced_jet_is_steady_unbalanced_is_not(self):
        bal = scenarios.jet(nx=64, ny=32, perturb=False)
        unb = scenarios.jet(nx=64, ny=32, perturb=False)
        unb.h = [unb.mean_depth] * len(unb.h)       # same wind, flat surface
        bal.run(200)
        unb.run(200)
        vb = max(abs(x) for x in bal.v)
        vu = max(abs(x) for x in unb.v)
        self.assertLess(vb, 0.05)                    # m/s; jet peak is 40 m/s
        self.assertGreater(vu, 100 * max(vb, 1e-6))
        self.assertGreater(vu, 1.0)

    def test_beta_plane_balance_uses_local_coriolis(self):
        # f varies by +-32% across the channel; the balanced jet must still be
        # steady, and the geostrophic wind must use the local f
        bal = scenarios.jet(nx=64, ny=32, perturb=False, beta=2e-11)
        self.assertAlmostEqual(bal.coriolis(0.5 * 32 * bal.dy), 1e-4, places=18)
        self.assertAlmostEqual(bal.coriolis(0.0), 1e-4 - 2e-11 * 16 * 5e4, places=18)
        ug, _ = diag.geostrophic_wind(bal)
        uc, _ = diag.cell_velocity(bal)
        nx = bal.nx
        a = [uc[c] for c in range(nx, len(uc) - nx)]
        b = [ug[c] for c in range(nx, len(uc) - nx)]
        self.assertGreater(diag.correlation(a, b), 0.99)
        bal.run(200)
        self.assertLess(max(abs(x) for x in bal.v), 0.05)
        # the f-plane balance on a beta plane is wrong by up to 32%
        off = scenarios.jet(nx=64, ny=32, perturb=False)
        wrong = scenarios.jet(nx=64, ny=32, perturb=False, beta=2e-11)
        wrong.h = list(off.h)
        wrong.run(200)
        self.assertGreater(max(abs(x) for x in wrong.v), 20 * max(abs(x) for x in bal.v))

    def test_dome_adjusts_to_anticyclone(self):
        m = scenarios.blob(nx=64, ny=32)
        m.run(400)  # about 1.4 days, several inertial periods
        nx, ny = m.nx, m.ny
        z = diag.vorticity(m)
        ic, jc = nx // 2, ny // 2
        centre = [z[j * nx + i] for j in range(jc - 2, jc + 2) for i in range(ic - 2, ic + 2)]
        self.assertLess(sum(centre) / len(centre), 0.0)  # clockwise = anticyclonic
        uc, _ = diag.cell_velocity(m)
        self.assertGreater(uc[(jc + 5) * nx + ic], 0.0)  # eastward north of the high
        self.assertLess(uc[(jc - 6) * nx + ic], 0.0)     # westward south of it
        # Gravity waves radiated by the collapse keep sloshing between the
        # walls, so compare the wind with the geostrophic wind averaged over
        # many snapshots (a common way to filter fast waves).
        box = [(j * nx + i) for j in range(jc - 8, jc + 8) for i in range(ic - 12, ic + 12)]
        U = [0.0] * len(box)
        G = [0.0] * len(box)
        for _ in range(30):
            m.run(10)
            uc, _ = diag.cell_velocity(m)
            ug, _ = diag.geostrophic_wind(m)
            U = [a + uc[c] for a, c in zip(U, box)]
            G = [a + ug[c] for a, c in zip(G, box)]
        self.assertGreater(diag.correlation(U, G), 0.95)
        err = math.sqrt(sum((a - b) ** 2 for a, b in zip(U, G)) / sum(a * a for a in U))
        self.assertLess(err, 0.35)


class RossbyWaveTest(unittest.TestCase):
    @staticmethod
    def phase(m, w):
        """Phase of zonal wavenumber w of the surface along the middle row."""
        j, k = m.ny // 2, 2 * math.pi * w / m.nx
        row = m.h[j * m.nx:(j + 1) * m.nx]
        a = sum(x * math.sin(k * (i + 0.5)) for i, x in enumerate(row))
        b = sum(x * math.cos(k * (i + 0.5)) for i, x in enumerate(row))
        return math.atan2(b, a)

    def test_phase_speed_matches_dispersion_relation(self):
        speeds = {}
        for w in (1, 2):
            m = scenarios.make("rossby", nx=64, ny=32, wavenumber=w)
            theory = scenarios.rossby_phase_speed(m, w)
            p0 = self.phase(m, w)
            m.run(400)
            dp = (self.phase(m, w) - p0 + math.pi) % (2 * math.pi) - math.pi
            speeds[w] = -dp / (2 * math.pi * w / (m.nx * m.dx) * m.time)
            self.assertLess(speeds[w], 0.0)                      # westward
            self.assertLess(abs(speeds[w] / theory - 1), 0.05, (w, speeds[w], theory))
        self.assertGreater(abs(speeds[1]), 1.8 * abs(speeds[2]))  # dispersive

    def test_no_drift_without_beta(self):
        m = scenarios.make("rossby", nx=64, ny=32, beta=0.0)
        p0 = self.phase(m, 2)
        m.run(200)
        self.assertLess(abs(self.phase(m, 2) - p0), 0.02)


class DiagnosticsTest(unittest.TestCase):
    def test_energy_components(self):
        m = scenarios.blob(nx=32, ny=16)
        e = diag.energy(m)
        self.assertEqual(e["kinetic"], 0.0)
        self.assertGreater(e["potential"], 0.0)
        m.run(50)
        e2 = diag.energy(m)
        self.assertGreater(e2["kinetic"], 0.0)
        self.assertLess(e2["total"], e["total"] * 1.01)  # no spurious energy source

    def test_limited_advection_dissipates_far_less(self):
        # a collapsing dome's gravity waves lose ~6% of the energy to upwind
        # diffusion in 200 steps; the van Leer scheme keeps all but ~0.5%
        loss = {}
        for adv in ("upwind", "vanleer"):
            m = scenarios.make("blob", nx=48, ny=24, advection=adv)
            e0 = diag.energy(m)["total"]
            m.run(200)
            loss[adv] = 1.0 - diag.energy(m)["total"] / e0
        self.assertGreater(loss["vanleer"], 0.0)       # still dissipative
        self.assertLess(loss["vanleer"], 0.2 * loss["upwind"])

    def test_potential_vorticity_extremes_only_erode(self):
        # PV is carried with the flow, so diffusion can only wear its
        # extremes down; the limited scheme should keep much more of them
        kept = {}
        for adv in ("upwind", "vanleer"):
            m = scenarios.make("jet", nx=48, ny=24, advection=adv)
            q0 = diag.potential_vorticity(m)
            z0 = diag.potential_enstrophy(m)
            m.run(200)
            q = diag.potential_vorticity(m)
            self.assertLess(diag.potential_enstrophy(m), z0, adv)
            self.assertLessEqual(max(q), max(q0), adv)
            kept[adv] = (max(q) - min(q)) / (max(q0) - min(q0))
        self.assertLess(kept["upwind"], 0.6)
        self.assertGreater(kept["vanleer"], 0.85)

    def test_limited_advection_keeps_balanced_jet_steady(self):
        m = scenarios.jet(nx=64, ny=32, perturb=False, advection="vanleer")
        m.run(200)
        self.assertLess(max(abs(x) for x in m.v), 0.05)

    def test_laplacian_dissipation_accounts_for_viscous_decay(self):
        # A 1 m dome makes winds so weak that advection hardly dissipates;
        # with strong viscosity the integrated Laplacian loss must explain
        # most of the energy decay, and with nu = 0 it must be zero.
        m = scenarios.blob(nx=32, ny=16, amplitude=1.0, nu=2e5)
        e0 = diag.energy(m)["total"]
        acc, r0 = 0.0, diag.laplacian_dissipation(m)
        for _ in range(200):
            m.step()
            r1 = diag.laplacian_dissipation(m)
            acc += 0.5 * (r0 + r1) * m.dt
            r0 = r1
        lost = diag.energy(m)["total"] - e0
        self.assertLess(acc, 0.0)
        self.assertGreater(acc / lost, 0.75)
        self.assertLess(acc / lost, 1.0)
        self.assertEqual(diag.laplacian_dissipation(scenarios.blob(nx=16, ny=8, nu=0.0)), 0.0)

    def test_unknown_scenario(self):
        with self.assertRaises(ValueError):
            scenarios.make("hurricane")


if __name__ == "__main__":
    unittest.main()
