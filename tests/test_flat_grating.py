import json
import math
from pathlib import Path
import unittest

import numpy as np

from workspaces.s4.flat_grating import grating_vector
from workspaces.s4.te_reference import solve_te


CARD = json.loads((Path(__file__).resolve().parents[1] /
                   "experiments/bayfol-hx200-flat.json").read_text())


class FlatGratingTests(unittest.TestCase):
    def test_grating_vector_steers_incidence_to_normal(self):
        kx, kz = grating_vector(.532, 1.505, 30, 0)
        self.assertAlmostEqual(2 * math.pi / abs(kx), 1.064)
        self.assertGreater(kz, 0)
        self.assertAlmostEqual(kx + (2 * math.pi / .532) * .5, 0)

    def test_uniform_stack_matches_analytic_boundary_solution(self):
        material = dict(CARD["material"], index_modulation=0)
        kx, kz = grating_vector(.532, 1.505, 30, 0)
        _, (row,) = solve_te(material, CARD["geometry"], CARD["sweep"]["coarse"],
                             [30], kx, kz)
        transfer = np.eye(2, dtype=complex)
        for index, thickness in ((1.505, 16), (1.485, 60)):
            q = math.sqrt(index**2 - .25)
            phase = 2 * math.pi / .532 * q * thickness
            cosine, sine = math.cos(phase), 1j * math.sin(phase)
            transfer = np.array([[cosine, sine/q], [q*sine, cosine]]) @ transfer
        q_air = math.sqrt(.75)
        forward = np.array([1, q_air])
        backward = np.array([1, -q_air])
        reflected, transmitted = np.linalg.solve(
            np.column_stack((transfer @ backward, -forward)), -transfer @ forward
        )
        self.assertAlmostEqual(row["total_transmission"], abs(transmitted)**2, places=10)
        self.assertAlmostEqual(row["total_reflection"], abs(reflected)**2, places=10)
        self.assertEqual(row["target_transmission"], 0)

    def test_diffraction_at_external_grazing_cutoff_conserves_power(self):
        kx, kz = grating_vector(.532, 1.505, 30, 0)
        _, rows = solve_te(CARD["material"], CARD["geometry"], CARD["sweep"]["coarse"],
                           [29.95, 30, 30.05], kx, kz)
        for row in rows:
            self.assertAlmostEqual(row["total_transmission"] + row["total_reflection"], 1,
                                   places=9)
            self.assertGreater(row["target_transmission"], .5)
