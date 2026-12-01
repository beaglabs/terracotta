"""Physical regression checks independent of the empirical target values."""
import unittest

import numpy as np

from workspaces.materials.aperture import capture
from workspaces.materials.architectures import capsule_chord
from workspaces.materials.collective import columns, dielectric, fdfd
from workspaces.materials.vector_film import solve


class ArchitectureTests(unittest.TestCase):
    def test_pupil_footprint_and_bare_reference(self):
        self.assertAlmostEqual(capture(0),.36)
        self.assertAlmostEqual(capture(0,reflection=True),(.6/1.35)**2)
        self.assertEqual(capture(0,reflection=True,footprint_mm=2),1)
        self.assertEqual(capture(.5),0)

    def test_capsule_axes(self):
        x=np.array([[0.]])
        self.assertAlmostEqual(capsule_chord(x,x,[1,0,0],.525,.075).item(),.15)
        self.assertAlmostEqual(capsule_chord(x,x,[0,0,1],.525,.075).item(),1.2)

    def test_maxwell_independent_complex_fields(self):
        # Prescribed homogeneous slab is a solver control only.
        d=np.broadcast_to([.36,.48,.8],(10,16,3))
        eps=1.49**2*np.eye(3)+(1.61**2-1.49**2)*d[...,None]*d[...,None,:]
        reduced=dielectric(d,1.49,1.61)
        r,t=columns(reduced,.4,.532)
        _,rv,tv,err=solve(eps,1.6,.4,.532,0,3)
        np.testing.assert_allclose(rv[3],r[0],atol=1e-12)
        np.testing.assert_allclose(tv[3],np.sqrt(1.5*.96)*t[0],atol=1e-12)
        rf,tf=fdfd(reduced[:,0],.4,.532,16)
        np.testing.assert_allclose(rf,r[0],atol=.0004)
        np.testing.assert_allclose(tf,t[0],atol=.0008)
        self.assertLess(err,1e-10)

    def test_multi_angle_matches_single_angle(self):
        eps=np.broadcast_to(np.eye(3)*2.25,(1,32,3,3))
        u,r,t,e=solve(eps,4,.2,.532,30,5,input_orders=[-1,0])
        _,r0,t0,_=solve(eps,4,.2,.532,30,5)
        np.testing.assert_allclose(t[:,:,[1,3]],t0,atol=1e-12)
        np.testing.assert_allclose(r[:,:,[1,3]],r0,atol=1e-12)
        self.assertLess(e,1e-12)
