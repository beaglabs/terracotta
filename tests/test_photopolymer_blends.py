import json
from pathlib import Path
import unittest

import numpy as np

from workspaces.optics.photopolymer_blends import cured_grating, rayleigh_loss, run_curve


class PhotopolymerBlendTests(unittest.TestCase):
    def test_pinned_cure_preserves_lateral_pitch_and_precompensates_slant(self):
        thickness, kx, kz = cured_grating(24, -6, 1, .08, False)
        self.assertAlmostEqual(thickness, 22.08)
        self.assertEqual(kx, -6)
        self.assertAlmostEqual(kz, 1 / .92)
        self.assertEqual(cured_grating(24, -6, 1, .08, True), (thickness, kx, 1))

    def test_rayleigh_sensitivity_scales_with_loading_and_size(self):
        wavelengths = np.array([450, 532, 650])
        self.assertTrue(np.all(rayleigh_loss(wavelengths, 24, 13, 0, 1.5) == 0))
        baseline = rayleigh_loss(wavelengths, 24, 13, .05, 1.5)
        self.assertTrue(np.all(rayleigh_loss(wavelengths, 24, 26, .05, 1.5) > baseline))
        self.assertTrue(np.all(rayleigh_loss(wavelengths, 24, 13, .11, 1.5) > baseline))

    def test_recording_compensation_recenters_shrunk_grating(self):
        path = Path(__file__).resolve().parents[1] / "experiments/photopolymer-blends.json"
        card = json.loads(path.read_text())
        plain = card["formulations"][0]
        angles = np.arange(25, 35.25, .25).tolist()
        basic, _ = run_curve(card, plain, 24, .01, angles, False)
        corrected, _ = run_curve(card, plain, 24, .01, angles, True)
        self.assertEqual(corrected["peak_incidence_deg"], 30)
        self.assertGreater(basic["peak_incidence_deg"], 30)
        self.assertGreater(corrected["nominal_power"], basic["nominal_power"])
