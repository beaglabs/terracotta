import unittest

import numpy as np

from workspaces.optics.liquid_screen import (
    fresnel_power, isotropic_conversion, polarization_grating, surface_phase_power,
)
from workspaces.s4.te_reference import solve_te


class LiquidScreenTests(unittest.TestCase):
    def test_zero_modulation_controls(self):
        self.assertEqual(surface_phase_power(0, 30, .532, 1.52, 1.5), 0)
        self.assertEqual(polarization_grating(30, .532, 2, 1.5, 0, 1.5)["s"], 0)

    def test_geometric_phase_grating_splits_linear_input(self):
        values = polarization_grating(0, .5, 2.5, 1.5, .1, 1.5)
        self.assertAlmostEqual(values["matched_circular"], .96)
        self.assertAlmostEqual(values["s"], .48)

    def test_fluorescence_power_budget_includes_stokes_loss_and_solid_angle(self):
        emitted, pupil = isotropic_conversion(1, 1, 450, 532, 1.5, 14)
        self.assertAlmostEqual(emitted, 450 / 532)
        self.assertGreater(pupil, 0)
        self.assertLess(pupil, emitted * .003)

    def test_half_space_matches_fresnel_and_no_order_for_uniform_layer(self):
        material = {
            "photopolymer_thickness_um": .25, "photopolymer_index": 1.5,
            "index_modulation": 0, "substrate_index": 1.5, "substrate_thickness_um": 0,
        }
        geometry = {"wavelength_nm": 532}
        _, (row,) = solve_te(material, geometry, {"orders": 9, "depth_slices": 8},
                             [30], -2*np.pi/1.064, 0, exit_index=1.5)
        self.assertAlmostEqual(row["total_transmission"], fresnel_power(30, 1.5))
        self.assertAlmostEqual(row["total_transmission"] + row["total_reflection"], 1)
        self.assertAlmostEqual(row["target_transmission"], 0)
