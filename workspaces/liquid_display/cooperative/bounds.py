"""Independent budget and kinetic bounds. Run on a completed Phase IX directory."""
import argparse
from pathlib import Path
import json
import numpy as np

from .run import Film,q2,READ,KB,HC,NA
from ..molecular.run import SIGMA

def evaluate(out):
    film=Film(.01,.1)
    I=film.circuit.write_W/9e-6
    h=8e-6
    # Neat-salt concentration scale left explicit; every absorbed photon assigned to DTE.
    dte=[]
    for molar in (.001,.1,1):
        molecules=molar*1000*NA*h
        for nm,phi in [(248,.23),(500,.18)]:
            photon_dose=I*.005*nm*1e-9/HC
            dte.append(dict(molar=molar,wavelength_nm=nm,
                ceiling_switched_fraction_with_solution_yield=min(1,phi*photon_dose/molecules),
                one_photon_absolute_ceiling=min(1,photon_dose/molecules),
                max_epsilon_if_T85=-np.log10(.85)/(molar*h*100)))
    # Elastic mode driven by optical torque. Span measured order of magnitude;
    # these are transfer trials, not universal ceilings on other host mixtures.
    pitches=np.geomspace(.5,10,60)*1e-6
    q=2*np.pi/pitches
    stiffness=1e-11*(q*q+film.z**2)
    rate=stiffness/.1
    torque=[]
    for eta in (100,300,500):
        force=(1+eta)*(1.7**2-1.5**2)*I/(2*1.6*299792458)
        angle=force/stiffness*(-np.expm1(-rate*.005))
        dn=.2*angle*np.exp(-rate*.05)
        watts=READ*(np.pi*h*dn/546e-9)**2
        torque.append(dict(torque_ratio=eta,single_order_W_before_pupil=watts.tolist()))
    # Reciprocal limits for DTE and uncalibrated cooperative architectures.
    limits=[]
    for pitch in (.5,2,5,10):
        maxD=20*(pitch*1e-6/(2*np.pi))**2
        limits.append(dict(period_um=pitch,max_D_for_50ms=maxD,
                           min_eta_for_0p75nm_Pa_s=KB*298/(6*np.pi*.75e-9*maxD)))
    # Absolute (single-photon) read erasure bound conditional on spectral absorption.
    photons=15*.002*546e-9/HC
    read_bound=photons*.15/(film.conc*1000*NA*h)
    rows=json.loads((out/'results.json').read_text())
    for r in rows['images']:
        assert 0<=r['switched_fraction_mean']<=1
        assert r['dark50_peak_W']<=r['dark50_total_W']<=READ
    mats=np.load(out/'images.npz')
    assert all(np.isfinite(a).all() for a in mats.values())
    bare=Film(0.001,1)
    bare.circuit.write_W=0.
    assert np.max(bare.responses(np.zeros(512))[1])==0.
    result=dict(DTE=dte,transport_limits=limits,torque_pitch_um=(pitches*1e6).tolist(),
                anthraquinone_torque=torque,read_population_change_bound_2ms=read_bound,
                thermal_temperature_rms_2um_cell_K=np.sqrt(KB*308**2/(2e6*h*(2e-6)**2)),
                critical_gap_forcing_clock_status="screening assumption")
    (out/'bounds.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    evaluate(p.parse_args().output)
