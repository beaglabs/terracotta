import json
from pathlib import Path
import unittest

import numpy as np

from workspaces.optics.pupil_rebalance import evaluate, maximize_minimum


class PupilRebalanceTests(unittest.TestCase):
    def test_optimizer_rebalances_the_weakest_position_under_fixed_power(self):
        weights, worst = maximize_minimum(np.array([[1., 0.], [0., .5]]))
        np.testing.assert_allclose(weights, [1 / 3, 2 / 3])
        self.assertAlmostEqual(worst, 1 / 3)

    def test_target_comparison_improves_floor_and_reports_coverage_tradeoff(self):
        path = Path(__file__).resolve().parents[1] / "experiments/pupil-expansion.json"
        card = json.loads(path.read_text())
        summary, _, _, equal, balanced = evaluate(card)
        self.assertAlmostEqual(np.asarray(summary["replica_weights"]).sum(), 1)
        self.assertGreater(balanced.min(), equal.min())
        self.assertLessEqual(balanced.min(), summary["training_grid_optimum"] + 1e-9)
        self.assertFalse(summary["alternatives"]["rebalanced"]["full_target_passes"])
        self.assertLess(summary["alternatives"]["rebalanced"]["passing_fraction"],
                        summary["alternatives"]["equal"]["passing_fraction"])
