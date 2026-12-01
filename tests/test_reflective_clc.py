import unittest
import numpy as np
from workspaces.optics.kim_film import bragg,calibrate
from workspaces.optics.reflective_rays import rays,reflect,refract
from workspaces.optics.reflective_response import response
from workspaces.optics.reflective_design import layer,ambient


class ReflectiveTests(unittest.TestCase):
    def test_published_sem_peaks_and_resonance(self):
        for pitch,peak in [(290,435),(350,525),(420,630)]:
            np.testing.assert_allclose(abs(bragg(peak,pitch,1.2,.15)),np.tanh(np.pi*.15*1200/peak))

    def test_axial_ray_paths(self):
        s=rays([0,0],[0,0],np.zeros((1,2)),tilt_deg=0,port_z=-18)
        self.assertTrue(s['valid'][0] and s['ghost_valid'][0])
        self.assertAlmostEqual(s['path'][0],32.)
        self.assertAlmostEqual(s['ghost_path'][0]-s['path'][0],6.)
        np.testing.assert_allclose(s['ghost_xy'],s['xy'])
        self.assertAlmostEqual(s['ghost_F'][0],.04)
        q=rays([72,0],[0,0],np.zeros((1,2)),tilt_deg=0)
        self.assertFalse(q['valid'][0])

    def test_handedness_and_power(self):
        fit=[.15,.04,.85,1.,.29,.13,124.]
        stack=[layer(532,1.,350,.15)]
        r1,t1=response('clc',532,8,.04,stack,fit,1)
        r2,t2=response('clc',532,8,.04,stack,fit,-1)
        self.assertGreater(r1,r2)
        self.assertLess(t1,t2)
        self.assertLessEqual(r1+t1,1.)
        self.assertAlmostEqual(ambient('bare',stack,fit),.96**2)

    def test_benchmark_holdout(self):
        _,curves=calibrate()
        self.assertLess(curves['green']['rmse'],.09)
        self.assertLessEqual(abs(curves['green']['predicted_minimum_nm']-curves['green']['minimum_nm']),10.)
