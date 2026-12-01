"""Inverse specification for dilute, independent, passive dipole resonances in liquid."""
import json
from pathlib import Path
import numpy as np
from scipy.special import spherical_jn
from ..pic.run import READ, Circuit, PERIOD, AMBIENTS
from ..writing.run import detection

OUT = Path(__file__).resolve().parents[3]/'build/experiments/liquid-coating/phase-XIII'
WAVELENGTH, HOST, H = 546e-9, 1.5, 8e-6
K = 2*np.pi*HOST/WAVELENGTH
A = 6*np.pi/K**3
HC = 6.62607015e-34*299792458
KT = 1.380649e-23*298
DOSE = 943*.005
COLUMN = .001*H/(4*np.pi*(50e-9)**3/3)
TAU = -np.log(.85)
SCATTER_TAU = -np.log(.97)
EPS_TO_AREA = np.log(10)*.1/6.02214076e23


def response(x, albedo):
    alpha = -A*albedo/(x+1j)
    ext = K*alpha.imag
    sca = K**4*abs(alpha)**2/(6*np.pi)
    assert ext+1e-27 >= sca >= 0
    return alpha, ext, sca


def endpoint(x, albedo):
    a, ext, sca = response(x, albedo)
    return dict(alpha_m3=[a.real,a.imag],ext_m2=ext,scatter_m2=sca,
                absorb_m2=max(0.,ext-sca))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results=[]
    for lum in AMBIENTS:
        threshold=detection(lum,.05)
        for capture in (1.,.25):
            field=np.sqrt(threshold/(READ*capture))
            for swing in (1.,.01,.001):
                # Population sinusoid has peak-to-trough swing S; Fourier coefficient S/4.
                delta=8*field/(K*COLUMN*swing)
                results.append(dict(ambient=lum,capture=capture,retained_swing=swing,
                    threshold_W=threshold,delta_alpha_m3=delta,
                    min_column_m2=8*field/(K*A*swing),
                    min_phi_50nm=8*field/(K*A*swing)*4*np.pi*(50e-9)**3/(3*H),
                    min_shift_over_FWHM_ext=4*field/(TAU*swing),
                    min_shift_over_FWHM_radiative=4*field/(SCATTER_TAU*swing),
                    sinusoidal_index_required=2*field*WAVELENGTH/(2*np.pi*H)))
    # Two endpoints on opposite sides of the read wavelength separated by one FWHM.
    states=[endpoint(x,.5) for x in (-1,1)]
    a0,e,s=response(-1,.5)
    a1,_,_=response(1,.5)
    assert np.isclose(abs(a1-a0)/a0.imag,2)
    column=min(TAU/e,SCATTER_TAU/s)
    c=column*K*abs(a1-a0)/8
    required_swing=np.sqrt(detection(100,.05)/READ)/c
    wipe=[]
    for pitch in (.5,1,2,5,10):
        q=2*np.pi/(pitch*1e-6)
        D=KT/(6*np.pi*.1*50e-9)
        retained=np.exp(-D*q*q*.05)*3*spherical_jn(1,q*50e-9)/(q*50e-9)
        bright=required_swing/retained
        # Unit visibility, zero trough, incident peak twice the specified mean.
        action=-np.log1p(-bright)*HC/(365e-9*2*DOSE) if bright<1 else None
        wipe.append(dict(pitch_um=pitch,retained=retained,
            min_peak_write_fraction=bright,min_action_area_m2=action,
            max_D_for_half_retention=np.log(2)/(.05*q*q)))
    erase=[]
    for name,wl,eps,yield_,enh in [('1a',600,22300,.00033,1.57),
                                    ('2a',600,16100,.0048,1.35),('3a',550,13300,.014,.98)]:
        rate=943*wl*1e-9/HC*EPS_TO_AREA*eps*yield_*enh
        erase.append(dict(polymer=name,wavelength_nm=wl,per_second=rate,
            fraction_erased=-np.expm1(-rate*.005),seconds_to_90=np.log(10)/rate))
    circuit=Circuit(256,31)
    max_order=np.ptp(circuit.xy,axis=0)
    gate=.00036 # illustrative inherited mean, not a measured DAE particle action
    abs_bound=READ*min(1,(K*column*abs(a1-a0)*gate/2)**2)
    # Rigorous for a pure phase endpoint contrast and any nonnegative written fraction:
    # |t-t0| <= k C |delta alpha| p /2; any Fourier coefficient <= mean |t-t0|.
    assert abs(a1.imag-a0.imag)<1e-35
    output=dict(inverse=results,example_endpoints=states,example=dict(column_m2=column,
        phi_50nm=column*4*np.pi*(50e-9)**3/(3*H),
        transmission=np.exp(-column*e),scattered_fraction=-np.expm1(-column*s),
        useful_order_W_upper_at_inherited_mean=abs_bound,
        minimum_retained_swing=required_swing,
        maximum_absorbed_J_per_switched_particle_at_unit_write_absorption=
        2*DOSE/(column*required_swing)),memory=wipe,erase=erase,
        max_PIC_axis_cycles_per_m=(max_order/PERIOD).tolist(),
        min_axis_period_um=(PERIOD/max_order*1e6).tolist(),
        angular_edge_cycles_per_m=np.sin(np.deg2rad(7.5))/WAVELENGTH,
        angular_bin_cycles_per_m=np.sin(np.deg2rad(15/16))/WAVELENGTH,
        focus_extra_cycles_per_m_at_1m=.0015/WAVELENGTH,
        dose_J_m2=DOSE,write_photons_per_m2=DOSE*365e-9/HC)
    # Linewidth-normalized Gaussian distribution of native resonance frequencies.
    offsets,weights=np.polynomial.hermite.hermgauss(80)
    disorder=[]
    for sigma in (0,.25,1):
        state0=np.array([response(-1+2*np.sqrt(2)*sigma*z,.5) for z in offsets])
        state1=np.array([response(1+2*np.sqrt(2)*sigma*z,.5) for z in offsets])
        avg=weights/np.sqrt(np.pi)
        coherent=abs(avg@(state1[:,0]-state0[:,0]))
        scatter=float((avg@state0[:,2]).real)
        disorder.append(dict(std_in_FWHM=sigma,relative_coherent_response=coherent/abs(a1-a0),
            scatter_cross_section_m2=scatter,orientation_factor_for_random_uniaxial=1/3))
    output['ensemble']=disorder
    output['budgets']=dict(erase_action_area_90pct_at_550nm=-np.log(.1)*HC/(550e-9*DOSE),
        write_e_fold_fluence_J_m2_at_0p5um=HC/(365e-9*wipe[0]['min_action_area_m2']),
        max_particle_internal_switch_energy_J_for_write_abs_area_1e_minus15=
        2*DOSE*1e-15/wipe[0]['min_peak_write_fraction'],
        aggregate_encounter_time_s=.1*3/(8*KT*(column/H)),
        adiabatic_heating_K_all_write_absorbed=DOSE/(H*2e6),
        thermal_grating_decay_s_10um=1/(1e-7*(2*np.pi/10e-6)**2))
    # Compare the inverse weak-grating expression with an exact sampled phase screen.
    field=np.sqrt(detection(100,.05)/READ)
    phase=2*field*np.cos(2*np.pi*np.arange(1024)/1024)
    order=np.fft.fft(np.exp(1j*phase))/len(phase)
    assert abs(abs(order[1])/field-1)<1e-6 and abs(sum(abs(order)**2)-1)<1e-12
    (OUT/'bounds.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
