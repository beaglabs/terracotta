import json
from pathlib import Path
import unittest

import numpy as np

from workspaces.optics.ceiling_hybrid import pose_coupling, timing


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.card = json.loads((Path(__file__).resolve().parents[1] /
                                "experiments/ceiling-hybrid.json").read_text())
        self.angles = np.array([25., 30., 35.])
        self.efficiency = np.array([.02, .65, .02])

    def test_nominal_incidence_and_pupil_capture(self):
        result = pose_coupling(self.card, self.card["wearers"][0], .7, 0,
                               .7, 20, self.angles, self.efficiency, 30, .5)
        self.assertAlmostEqual(result["incidence_deg"], 30)
        self.assertAlmostEqual(result["exit_angle_deg"], 0)
        self.assertAlmostEqual(result["pupil_fraction"], .65 * (1 - np.exp(-1.5**2 / 800)))

    def test_outside_table_is_uncharacterized(self):
        result = pose_coupling(self.card, self.card["wearers"][0], .7, 8,
                               .7, 20, self.angles, self.efficiency, 30, .5)
        self.assertIsNone(result["pupil_fraction"])

    def test_shutter_gate_includes_closed_transmission_during_guard(self):
        rate, desired, unwanted = timing(self.card, addressed=True)
        self.assertEqual(rate, 90)
        self.assertAlmostEqual(desired, (.75 * .91 + .005 * .09) / 2)
        self.assertAlmostEqual(unwanted, .005 / 2)
        self.assertEqual(timing(self.card, addressed=False), (90, .5, .5))
