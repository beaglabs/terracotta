import unittest

import numpy as np

from workspaces.benchmark.film_twin import (
    Settings, design_phase, focal_field, pupil_grid, sample_film, target_image,
)


class FilmTwinTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(grid=64, iterations=35)
        self.x, self.y, self.pupil = pupil_grid(self.settings)

    def test_fourier_plane_power_and_tilt(self):
        ramp = np.exp(2j * np.pi * 5 * np.arange(64) / 64)
        image = abs(focal_field(self.pupil * ramp)) ** 2
        self.assertEqual(np.unravel_index(image.argmax(), image.shape), (32, 37))
        self.assertAlmostEqual(image.sum(), self.pupil.sum(), places=8)

    def test_inverse_design_puts_power_in_target(self):
        target = target_image(64)
        phase = design_phase(target, self.pupil, self.settings)
        blank = abs(focal_field(self.pupil)) ** 2
        image = abs(focal_field(self.pupil * np.exp(1j * phase))) ** 2
        self.assertGreater(image[target].sum(), 0.5 * image.sum())
        self.assertLess(blank[target].sum(), 0.05 * blank.sum())

    def test_material_phase_range_and_complete_vacancy(self):
        phase = np.linspace(0, 2 * np.pi, 64 ** 2).reshape(64, 64)
        rng = np.random.default_rng(2)
        film = sample_film(phase, self.settings, 0, rng)
        self.assertAlmostEqual(film.phase.flat[0], 0)
        self.assertAlmostEqual(film.phase.flat[-1], 2 * np.pi)
        empty = sample_film(phase, self.settings, 1, rng)
        np.testing.assert_array_equal(empty.occupied, 0)
        np.testing.assert_allclose(empty.phase, 0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
