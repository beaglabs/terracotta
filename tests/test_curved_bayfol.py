import unittest

import numpy as np

from workspaces.optics.curved_bayfol import (
    angular_spectrum, prescription_path, retinal_field, surface_geometry,
)


class CurvedBayfolTests(unittest.TestCase):
    def test_propagation_reverses_and_conserves_power(self):
        rng = np.random.default_rng(23)
        field = rng.normal(size=(64, 64)) + 1j * rng.normal(size=(64, 64))
        args = (30e-6, 532e-9)
        displaced = angular_spectrum(field, *args, .014)
        np.testing.assert_allclose(angular_spectrum(displaced, *args, -.014), field,
                                   atol=1e-12)
        self.assertAlmostEqual(np.sum(abs(retinal_field(displaced))**2),
                               np.sum(abs(field)**2), places=9)

    def test_curvature_changes_local_incidence_across_surface(self):
        x = np.array([-2.5e-3, 0, 2.5e-3])
        angle, path = surface_geometry(x, np.zeros_like(x), .080, np.radians(30))
        expected = 30 + np.degrees(np.arcsin(x / .080))
        np.testing.assert_allclose(angle, expected)
        self.assertEqual(path[1], 0)
        flat, flat_path = surface_geometry(x, x, np.inf, np.radians(30))
        np.testing.assert_allclose(flat, 30)
        np.testing.assert_array_equal(flat_path, 0)

    def test_cylinder_power_is_perpendicular_to_prescription_axis(self):
        r = .001
        x, y = np.array([r, 0]), np.array([0, r])
        np.testing.assert_allclose(prescription_path(x, y, -2, -1, 0),
                                   [r*r, 1.5*r*r])
        np.testing.assert_allclose(prescription_path(x, y, -2, -1, 90),
                                   [1.5*r*r, r*r])
