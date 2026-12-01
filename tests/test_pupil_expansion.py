import json
from pathlib import Path
import unittest

import numpy as np

from workspaces.optics.pupil_expansion import (
    direction_slopes, exact_nominal_check, grating_response, pupil_capture,
)


CARD = json.loads((Path(__file__).resolve().parents[1] /
                   "experiments/pupil-expansion.json").read_text())


class PupilExpansionTests(unittest.TestCase):
    def test_diagonal_field_is_set_independently_of_aspect(self):
        x, y = direction_slopes(32, [22, 24], 7)
        self.assertAlmostEqual(np.rad2deg(2 * np.arctan(np.hypot(x, y).max())), 32)

    def test_replication_trades_center_power_for_edge_power(self):
        x, y = np.array([0., 8.]), np.array([0., 9.])
        single, _ = pupil_capture(CARD, x, y, False)
        expanded, overlap = pupil_capture(CARD, x, y, True)
        self.assertLess(expanded[0], single[0])
        self.assertGreater(expanded[1], single[1])
        self.assertTrue(np.all((overlap >= 0) & (overlap <= 1)))

    def test_sector_power_budget_and_nominal_rcwa(self):
        x, y = direction_slopes(12, [22, 24], 7)
        sectors = [-10, 0, 10]
        grating = CARD["thin_grating"]
        split = grating_response(CARD, grating, x, y, sectors)
        routed = grating_response(CARD, grating, x, y, sectors, routed=True)
        np.testing.assert_allclose(split * len(sectors), routed)
        self.assertLess(exact_nominal_check(CARD)["absolute_difference"], .01)
