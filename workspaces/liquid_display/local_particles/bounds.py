"""Analytical spatial, electrical, colloidal, and arbitrary-command checks."""
import json
import numpy as np
from .run import OUT, Film, KT, PHI, R, WL, READ, optics
from ..cooperative.run import detection


def main():
    film=Film(.01,.1)
    eps=8.854e-12
    charge=1.602e-19
    h=film.h
    # Parseval for unique emitters; Cauchy-Schwarz for their strongest focus.
    gains=film.circuit.imbalance
    mean_I=film.circuit.write_W/9e-6*np.mean(gains**2)
    peak_I=film.circuit.write_W/9e-6*gains.sum()**2/len(gains)
    action=.005*film.kphot*1600*.13
    p2=min(1.,action*peak_I)*min(1.,action*mean_I)
    table=[]
    for alpha in (2,5,47,1966.7):
        for phi in (.001,.01):
            delta=optics(phi,.5*2.4**3*923e-12*alpha*100*50)[0]-optics(phi)[0]
            # Lipschitz phase-screen bound, including possible differential absorption.
            phase=2*np.pi*h/WL*abs(delta)
            ceiling=READ*phase**2*p2*np.exp(2*phase)
            table.append(dict(alpha=alpha,phi=phi,total_pattern_W_bound=ceiling))
    volume=4*np.pi*R**3/3
    eta=.1
    ms=4e5
    moment=ms*volume*.6**3
    density=PHI/volume
    ionic=[]
    for molar in (1e-9,1e-6,1e-3):
        debye=np.sqrt(5*eps*KT/(2*charge**2*6.022e26*molar))
        ionic.append(dict(molar=molar,debye_nm=debye*1e9,
            planar_at_10nm=np.exp(-10e-9/debye),ion_relax_s=debye**2/1e-11))
    thresholds=[detection(a,.05) for a in (100,1000,10000)]
    # Optimistic single-order sine gate; Faraday cross-polarized amplitude ~theta.
    theta=2*np.sqrt(thresholds[0]/READ)
    report=dict(command_bounds=table,mean_incident_bound=mean_I,peak_incident_bound=peak_I,
        mean_square_switched_bound=p2,external_screening=ionic,
        incremental_dielectric_polarization_C_m2=eps*(100-1)*25000,
        brownian_rotation_s=3*eta*volume/KT,
        head_tail_contact_kT=2e-7*moment**2/((2*R)**3*KT),
        fast_aggregation_s=1/(8*KT/(3*eta)*density),
        required_crosspolar_rotation_sine_rad=theta,
        required_bulk_rotation_rad_m=2*theta/(PHI*h),
        required_phase_sine_dn=theta*WL/(2*np.pi*h))
    (OUT/'bounds.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
