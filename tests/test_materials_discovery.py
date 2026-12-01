import unittest
import numpy as np
from workspaces.materials.discovery import modal, assemble


class DiscoveryTests(unittest.TestCase):
    def test_empty_patch_two_uncoated_interfaces(self):
        for polarization in ("TE", "TM"):
            _, transmission, _, error = modal(np.zeros((1,64)), .3, 2.1, .532, 0, polarization, 5)
            self.assertAlmostEqual(transmission[5], .96**2)
            self.assertLess(error, 1e-9)

    def test_seed_repeatability(self):
        cfg = dict(width_um=3, wet_height_um=1, size_cv=.02, temperature_K=298,
                   viscosity_Pa_s=.00089, recession_um_s=1, steps=20)
        first = assemble(.25,.08,3,cfg)
        second = assemble(.25,.08,3,cfg)
        np.testing.assert_array_equal(first[0],second[0])

class WaveChecks(unittest.TestCase):
    def test_ridge_efficiency_is_bounded_for_both_polarizations(self):
        mask=np.zeros((1,256))
        mask[:,:128]=.74
        for pol in ("TE","TM"):
            _,power,_,error=modal(mask,.75,1.064,.532,30,pol,12)
            self.assertTrue(.30<power[11]<.40)
            self.assertLess(error,1e-8)

    def test_uniform_sphere_screen_only_passes_specular(self):
        from workspaces.materials.interfacial import channels
        amp,_,_=channels(np.ones((32,32)),8,.532)
        self.assertAlmostEqual(float(abs(amp[0,0])),1.)
        self.assertAlmostEqual(float(np.sum(abs(amp)**2)),1.)
