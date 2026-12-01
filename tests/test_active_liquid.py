import json
from pathlib import Path
import unittest

import numpy as np

from workspaces.liquid_display.flow import evolve
from workspaces.liquid_display.modes import mrank,ray_operator,rim_field
from workspaces.liquid_display.optics import optical,pupil_mtf


class ActiveLiquidTests(unittest.TestCase):
    def test_rim_constant_potential_has_zero_field(self):
        xy=np.array([[0.,0.],[.001,.002],[-.002,.012]])
        E=rim_field(xy,24)
        np.testing.assert_allclose(E.sum(axis=2),0,atol=3e-13)
        np.testing.assert_allclose(np.linalg.norm(E[0],axis=0),
            2*np.sinc(1/24)/(24*.024),atol=1e-12)
        self.assertEqual(mrank(np.ones((256,1)))['rank_1pct'],1)

    def test_point_to_retina_power_and_focus(self):
        x=np.zeros(2)
        A=ray_operator(16,15,np.inf,x,[0,0])
        I=ray_operator(16,15,np.inf,x,[0,0],beam=True)
        self.assertLessEqual(A.sum(0).max(),1.)
        self.assertGreater(np.trace(I),5*np.trace(A))
        ideal=pupil_mtf(512,0,0,0)
        self.assertGreater(ideal[3],.85)
        blur=pupil_mtf(1536,0,1/.014,0)
        self.assertLess(blur[3],.04)

    def test_flow_and_dispersion_limits(self):
        c=json.loads(Path('workspaces/liquid_display/candidates.json').read_text())['common']
        c|={'viscosity':25.,'PLQY':.86,'chapter':'InP'}
        a=evolve(c,56,31,298.15,False)
        b=evolve(c,112,31,298.15,False)
        self.assertTrue(np.all(a['heights']>0))
        self.assertTrue(np.all(np.diff(a['heights'].sum(1))<0))
        self.assertAlmostEqual(a['heights'][-1].mean(),b['heights'][-1].mean(),delta=.1e-6)
        o=optical(c,8)
        self.assertGreater(o['T'],.90)
        self.assertGreater(o['pump_incident_mW'],o['green_generated_mW'])
