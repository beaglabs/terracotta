import json
from pathlib import Path
import unittest

from workspaces.optics.opal_mixture import PACKING, dry_structure, full_coupon_transmission, simulate


class OpalMixtureTests(unittest.TestCase):
    def test_dry_thickness_uses_silica_volume_balance(self):
        thickness, periods = dry_structure(40, .03, 200)
        self.assertAlmostEqual(thickness * PACKING, 40 * .03)
        self.assertAlmostEqual(periods, thickness * 5)

    def test_bare_coupon_has_two_incoherent_interfaces(self):
        self.assertAlmostEqual(full_coupon_transmission(.04, .96, 0, 1.5),
                               (.96**2) / (1 - .04**2))

    def test_full_sweep_ranks_using_all_pore_states(self):
        path = Path(__file__).resolve().parents[1] / "experiments/opal-mixture.json"
        report, spectra = simulate(json.loads(path.read_text()))
        self.assertEqual(len(report["cases"]), 36)
        self.assertEqual(len(spectra), 36 * 401)
        first = report["transmission_ranking"][0]
        cases = [case for case in report["cases"] if
                 (case["diameter_nm"], case["wet_silica_volume_fraction"])
                 == (first["diameter_nm"], first["wet_silica_volume_fraction"])]
        self.assertAlmostEqual(first["worst_projector_transmission"],
                               min(case["projector_transmission"] for case in cases))
        self.assertAlmostEqual(first["worst_visible_min_transmission"],
                               min(case["visible_min_transmission"] for case in cases))
