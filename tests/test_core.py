import math
import unittest

from atmoslab import diagnostics as diag
from atmoslab.model import ShallowWaterModel, shift_east, shift_west


class ShiftTest(unittest.TestCase):
    def test_periodic_shifts(self):
        a = list(range(8))  # two rows of four
        self.assertEqual(shift_west(a, 4), [3, 0, 1, 2, 7, 4, 5, 6])
        self.assertEqual(shift_east(a, 4), [1, 2, 3, 0, 5, 6, 7, 4])


class CoreModelTest(unittest.TestCase):
    def test_has_nan_detects_blowup(self):
        m = ShallowWaterModel(8, 4)
        self.assertFalse(m.has_nan())
        m.u[3] = float("nan")
        self.assertTrue(m.has_nan())

    def test_rest_state_stays_at_rest(self):
        m = ShallowWaterModel(32, 16)
        m.run(50)
        self.assertEqual(max(abs(x) for x in m.u), 0.0)
        self.assertEqual(max(abs(x) for x in m.v), 0.0)
        self.assertEqual(set(m.h), {1500.0})

    def test_vorticity_of_uniform_shear(self):
        m = ShallowWaterModel(16, 16, dx=1000.0)
        for j in range(16):
            for i in range(16):
                m.u[j * 16 + i] = -0.001 * (j + 0.5) * 1000.0  # du/dy = -1e-3
        z = diag.vorticity(m)
        for j in range(2, 14):
            self.assertAlmostEqual(z[j * 16 + 5], 1e-3, places=9)

    def test_flat_surface_with_topography_stays_at_rest(self):
        m = ShallowWaterModel(32, 16)
        for c in range(len(m.b)):
            m.b[c] = 100.0 * math.sin(c * 0.37) ** 2
            m.h[c] = 1500.0 - m.b[c]
        m.run(50)
        self.assertLess(max(abs(x) for x in m.u), 1e-9)

    def test_potential_vorticity_of_rest_state(self):
        m = ShallowWaterModel(16, 8, f=1.2e-4, depth=1000.0)
        m.h[3 * 16 + 4] = 1200.0
        q = diag.potential_vorticity(m)
        self.assertAlmostEqual(q[0], 1.2e-7, places=20)
        self.assertAlmostEqual(q[3 * 16 + 4], 1.0e-7, places=20)   # deeper: lower PV
        self.assertAlmostEqual(diag.potential_enstrophy(m),
                               0.5 * m.dx * m.dy * (127 * 1.44e-8 / 1000.0 + 1.44e-8 / 1200.0),
                               delta=1e-12)

    def test_single_bump_conserves_mass_and_spreads(self):
        m = ShallowWaterModel(32, 16)
        m.h[8 * 32 + 16] += 50.0
        m0 = diag.total_mass(m)
        m.run(40)
        self.assertLess(abs(diag.total_mass(m) - m0) / m0, 1e-12)
        self.assertLess(max(m.h), 1540.0)


if __name__ == "__main__":
    unittest.main()
