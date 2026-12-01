import unittest

import numpy as np

from workspaces.liquid_display.discovery.scan import (
    GLYCEROL, WAVE, acoustic_wavenumber, commanded_frequency, first_order_1d,
    uniform_aperture, waveform_duty,
)


class ScannedAcoustoOpticTests(unittest.TestCase):
    def test_acoustic_wave_number_matches_momentum_and_attenuates(self):
        spatial_frequency = np.sin(np.deg2rad(7.5)) / WAVE
        frequency = commanded_frequency(spatial_frequency, GLYCEROL)
        wave_number = acoustic_wavenumber(frequency, GLYCEROL)
        self.assertAlmostEqual(wave_number.real / (2 * np.pi) / spatial_frequency, 1)
        self.assertGreater(wave_number.imag, 1000)

    def test_uniform_aperture_integrates_the_diffraction_order(self):
        edges = np.linspace(-1e6, 1e6, 1025)
        np.testing.assert_allclose(uniform_aperture(edges, [0., 100000.], .002).sum(axis=0), 1, atol=.0001)

    def test_rim_loss_and_dead_time(self):
        k = acoustic_wavenumber(10e6, GLYCEROL)
        _, rim = first_order_1d(k, np.array([-1e5, 1e5]), GLYCEROL, .024, .002, 8e-6)
        _, local = first_order_1d(k, np.array([-1e5, 1e5]), GLYCEROL, .001, .002, 8e-6)
        self.assertLess(rim, local)
        self.assertEqual(waveform_duty(2e-6, 3e-6), 0)
        self.assertAlmostEqual(waveform_duty(4e-6, 3e-6), .25)


if __name__ == '__main__':
    unittest.main()
