"""Literature controls, LC limits, molecular action screen and numerical verification."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .run import KB,HC,NA,SIGMA,PITCH,SMILES,TEMP

# Table 1 in doi:10.1002/anie.202008700. Each molecule has four ortho chlorines.
# para group, 526 forward action, 426 reverse action, dark half-life days, H and S.
SWITCHES=[("OMe",264,506,14.3,107.6,-3.9),("Me",87,963,12.5,96,-41.7),
          ("H",113,660,38.1,110.3,-2.9),("SMe",155,663,7.4,107.1,-12.5),
          ("OAc",212,1010,14.6,97.1,-36.4)]


def run(out):
    base=json.loads((out/"results.json").read_text())
    intensity=base["intensity_W_m2"]
    rates=[]
    for group,fwd,rev,days,enthalpy,entropy in SWITCHES:
        # Use temperature scaling about measured 25 C rate; do not borrow
        # activation parameters for congeners without a checked value.
        temperatures=[288.15,298.15,308.15]
        k=np.log(2)/(86400*days)
        thermal=[k*T/TEMP*np.exp(-enthalpy*1000/8.314*(1/T-1/TEMP))
                 for T in temperatures] if group in ('H','OMe','Me') else None
        wf,er=intensity*SIGMA*np.array([526e-9*fwd,426e-9*rev])/HC
        rates.append(dict(para_group=group,write_s=wf,erase_s=er,
            dark_loss_s=k,thermal_rates_15_25_35C=thermal,
            target_write_W_m2=461*intensity/wf,target_erase_W_m2=461*intensity/er))
    # Small-angle director mode, torque-free glass and finite Rapini-Papoular
    # anchoring at air. q_z tan(q_z h)=W/K. Report finite-W inference range.
    h=8e-6
    elastic=1e-11
    gamma=.1
    lc=[]
    for W in np.array([9.8-1.12,9.8,9.8+1.12])*1e-6:
        z=brentq(lambda z:z*np.tan(z)-W*h/elastic,0,np.pi/2-1e-8)/h
        lc.append(dict(W_J_m2=W,vertical_k_per_m=z,
            director_grating_decay_s=(elastic/gamma*((2*np.pi/PITCH)**2+z*z)).tolist()))
    # Independent trajectory-level test calibrated on measured E and Z transport
    # of parent azobenzene in the published hydrated gel. The product is a
    # diffusion control, not the PDMS-host force field.
    rng=np.random.default_rng(230)
    tracer=[]
    for D in (3.1e-10,4.5e-10):
        t=.001
        dx=rng.normal(0,np.sqrt(2*D*t),200000)
        observed=np.cos(2*np.pi*dx/5e-6).mean()
        expected=np.exp(-D*t*(2*np.pi/5e-6)**2)
        assert abs(observed-expected)<.007
        tracer.append(dict(measured_D=D,simulated_grating=observed,analytic=expected))
    for row in base["candidates"]:
        assert np.all(np.diff(row["dark_rate_s"])<0)
        assert abs(row["CG"]["D_COM"]-row["CG"]["free_draining_limit"])<4*row["CG"]["standard_error"]
        assert 0<row["min_visible_band_transmission"]<=1
    assert all(np.isfinite(v).all() for v in np.load(out/"maps.npz").values())
    (out/"controls.json").write_text(json.dumps(dict(action_screen=rates,LC=lc,
                diffusion_validation=tracer,structure_E=SMILES),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    run(p.parse_args().output)
