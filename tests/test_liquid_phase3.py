import unittest

import numpy as np

from workspaces.liquid_display.discovery.material import MATERIALS, evolve
from workspaces.liquid_display.discovery.distributed import angular_bins, timing_weights


class EmergentLiquidTests(unittest.TestCase):
    def test_phase_separation_conserves_mass_and_depends_on_wipe(self):
        card = MATERIALS[0]
        a = evolve(card, seed=2, size=48, steps=350)
        b = evolve(card, seed=3, size=48, steps=350)
        self.assertAlmostEqual(a.composition.mean(), card.mean, places=12)
        self.assertGreater(a.composition.std(), .05)
        self.assertFalse(np.allclose(a.composition, b.composition))
        self.assertTrue(np.isfinite(a.order).all())

    def test_rebinning_conserves_in_field_flux_and_excludes_pupil_misses(self):
        angles = np.tile(np.array([-.05, .05]), (2, 1))
        use = np.array([[True, False], [True, True]])
        histogram = angular_bins(angles, angles.T, use, np.ones((2, 2)), 4)
        self.assertEqual(histogram.sum(), 3)

    def test_exposure_weights_match_held_command(self):
        held, slots = timing_weights(.028, 8)
        self.assertAlmostEqual(held, sum(slots), places=13)
        self.assertTrue(np.all(np.diff(slots) < 0))


if __name__ == "__main__":
    unittest.main()
