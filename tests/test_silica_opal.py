import json
from pathlib import Path
import unittest

import numpy as np

from workspaces.optics.silica_opal import plane_fill, screen, silica_index, spectrum


class SilicaOpalTests(unittest.TestCase):
    def test_axial_profile_has_fcc_mean_packing(self):
        spacing, fill = plane_fill(250, 1024)
        self.assertAlmostEqual(spacing, 250 * np.sqrt(2 / 3))
        self.assertAlmostEqual(fill.mean(), np.pi / (3 * np.sqrt(2)), places=5)
        self.assertTrue(np.all((fill >= 0) & (fill <= 1)))

    def test_uncoated_boundary_matches_fresnel(self):
        wavelengths = np.array([532., 600.])
        reflection, transmission = spectrum(wavelengths, 0, 200, np.zeros(16), 1, 1.5, 20)
        np.testing.assert_allclose(reflection, .04)
        np.testing.assert_allclose(reflection + transmission, 1)
        self.assertAlmostEqual(silica_index(532), 1.4607, places=4)

    def test_screen_tracks_pore_filling_and_conserves_power(self):
        path = Path(__file__).resolve().parents[1] / "experiments/synthetic-silica-opal.json"
        report, _ = screen(json.loads(path.read_text()))
        cases = {(row["sphere_diameter_nm"], row["void_state"]): row for row in report["cases"]}
        dry, wet = cases[250, "dry"], cases[250, "infiltrated"]
        self.assertGreater(wet["bragg_peak_nm"], dry["bragg_peak_nm"])
        self.assertLess(dry["max_balance_error"], 1e-8)
        self.assertFalse(report["can_model_target_steering"])
