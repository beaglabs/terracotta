import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from workspaces.liquid_display.control.controller import glyph, run_loop
from workspaces.liquid_display.control.hardware import BOARDS, Exciter, project
from workspaces.liquid_display.control.plant import FILMS, Plant
from workspaces.liquid_display.control.rank import convergence, lifted, measure


class ActiveLiquidControlTests(unittest.TestCase):
    def test_dds_recovers_quantized_phase_and_amplitude(self):
        rng = np.random.default_rng(31)
        command = project(rng.normal(size=(8,8))+1j*rng.normal(size=(8,8)), .7)
        device = Exciter(BOARDS[1])
        for _ in range(3):
            delivered, mean_square = device.emit(command,1/480,rng)
            np.testing.assert_allclose(delivered,command,atol=6e-5)
            self.assertGreater(mean_square,0)

    def test_temporal_derivative_and_exposure_converge(self):
        with threadpool_limits(limits=1):
            model = Plant(FILMS[2],4,n=8)
            results = convergence(model)
        self.assertLess(results['tangent_fd_relative_rms'],1e-6)
        self.assertLess(results['held_exposure_relative_rms'],1e-8)
        self.assertLess(results['exposure_grid_relative_rms_16_to_32'],.02)

    def test_gated_samples_cannot_create_angular_dimensions(self):
        with threadpool_limits(limits=1):
            film = Plant(FILMS[0],4,n=8)
            exposure, _, gated = lifted(film)
            self.assertEqual(measure(exposure)['effective_rank'],1)
            self.assertGreater(measure(gated)['effective_rank'],1)

    def test_short_closed_loop_is_finite_and_temperatures_fold_back(self):
        self.assertGreater(glyph(4,0).sum(),0.)
        self.assertLess(glyph(4,0).sum(),16.)
        with threadpool_limits(limits=1):
            p = Plant(FILMS[1],8,n=4,distance=1.)
            full, _, images, _ = run_loop(p,BOARDS[1],'MPC',frames=6)
            limited, _, _, _ = run_loop(p,BOARDS[1],'MPC',frames=6,thermal_limit_K=14.)
        self.assertTrue(np.all(np.isfinite(images)))
        self.assertGreaterEqual(images.min(),0.)
        self.assertLess(limited['pump_incident_W'],full['pump_incident_W'])
        self.assertLess(limited['frame_steady_state_rise_K'],14.01)
