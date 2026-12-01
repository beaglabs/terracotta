import math
import unittest

from workspaces.lab.bayfol_coupon import ANGLES, ANGULAR, METADATA, assess, bandwidth


class CouponTests(unittest.TestCase):
    def setUp(self):
        self.predicted = {angle: .65 * math.exp(-math.log(2) * ((angle - 30) / 2.5)**2)
                          for angle in ANGLES}

    def coupon(self, sample, recording):
        metadata = dict(zip(METADATA, [sample, recording, "lot", "bench", "88", "1"]))
        readings = [dict(zip(ANGULAR, [sample, str(angle), "1", str(value), ".1", "0"]))
                    for angle, value in self.predicted.items()]
        return metadata, readings

    def test_independent_repeats_are_required(self):
        a, readings_a = self.coupon("A", "recording-1")
        b, readings_b = self.coupon("B", "recording-1")
        readings = readings_a + readings_b
        self.assertEqual(assess([a, b], readings, self.predicted)["status"],
                         "pending_repeat_validation")
        b["recording_id"] = "recording-2"
        report = assess([a, b], readings, self.predicted)
        self.assertEqual(report["status"], "ready_for_curved_coupon")
        self.assertAlmostEqual(report["coupons"][0]["measured"]["angular_fwhm_deg"], 5)
        self.assertAlmostEqual(report["coupons"][0]["comparison"]["sweep_rmse_fraction"], 0)

    def test_failed_or_missing_readings_leave_gate_closed(self):
        a, readings = self.coupon("A", "recording-1")
        a["haze_pct"] = "3"
        self.assertEqual(assess([a], readings, self.predicted)["status"], "hold_failed_coupon")
        readings[0]["zero_order_power_mw"] = ""
        self.assertEqual(assess([a], readings, self.predicted)["status"],
                         "pending_bench_validation")

    def test_unbracketed_bandwidth_is_not_extrapolated(self):
        self.assertIsNone(bandwidth([(29, .6), (30, .65), (31, .7)], 2))
