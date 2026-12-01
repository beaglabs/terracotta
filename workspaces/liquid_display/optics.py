"""Emission, power/thermal bounds, wavefront sensitivity and optical optimization."""
import numpy as np
from scipy.optimize import differential_evolution
from scipy.special import spherical_jn,spherical_yn
from .modes import PUPIL,RELIEF,WAVE

K_B=1.380649e-23
HC=1.98644586e-25
AREA=.0014
V532=.885


def scattering_cross_section(radius, wavelength=WAVE, medium=1.45, particle=1.65):
    k=2*np.pi*medium/wavelength
    x=k*radius
    ratio=particle/medium
    contrast=(ratio**2-1)/(ratio**2+2)
    if x<.25:
        return 8*np.pi/3*k**4*radius**6*contrast**2
    n=np.arange(1,int(np.ceil(x+4*x**(1/3)+2))+1)
    def riccati(z, outgoing=False):
        j=spherical_jn(n,z)
        deriv=spherical_jn(n,z,True)
        if outgoing:
            j=j+1j*spherical_yn(n,z)
            deriv=deriv+1j*spherical_yn(n,z,True)
        return z*j,j+z*deriv
    p,dp=riccati(x)
    q,dq=riccati(ratio*x)
    y,dy=riccati(x,True)
    a=(ratio*q*dp-p*dq)/(ratio*q*dy-y*dq)
    b=(q*dp-ratio*p*dq)/(q*dy-ratio*y*dq)
    return float(2*np.pi/k**2*np.sum((2*n+1)*(abs(a)**2+abs(b)**2)))


def optical(card,h_um):
    h=h_um*1e-6
    r=card['radius_nm']*1e-9
    volume=4*np.pi*r**3/3
    density=card['volume_fraction']/volume
    # Geometric resonant absorption estimate; sweep uncertainty in measured sample.
    emitter_radius=card.get('emitter_radius_nm',card['radius_nm'])*1e-9
    emitter_density=card.get('emitter_volume_fraction',card['volume_fraction'])/(4*np.pi*emitter_radius**3/3)
    cross=1e-19 if emitter_radius<8e-9 else 4e-19
    pump=1-np.exp(-emitter_density*cross*h)
    ambient_abs=np.exp(-.15*emitter_density*cross*h)
    scattering=scattering_cross_section(r)
    haze=1-np.exp(-density*scattering*h)
    cone=PUPIL**2/(PUPIL**2+RELIEF**2)
    # 2x normal intensity is an exploratory directional-emitter ceiling, not a validated beam.
    cone_gain=2 if 'platelet' in card['chapter'].lower() else 1
    eta=card['PLQY']*405/532
    incident=15. # W/m² uniform pump scenario, defined at coating
    excitation=incident*AREA*pump
    emitted=excitation*eta
    heat=excitation-emitted
    sheet=1000.
    current=10e-3
    el_heat=current**2*sheet*(.048/.036)
    return dict(T=float(.96**2*ambient_abs*(1-.5*haze)),haze=float(haze),
                pump_absorption=float(pump),pump_incident_mW=1000*incident*AREA,
                green_generated_mW=float(1000*emitted),pupil_uW_per_on_axis_emitter=float(1e6*emitted*cone*cone_gain*.5),
                uniform_veiling_cd_m2=float(683*V532*emitted/(np.pi*AREA)*.5*cone_gain),
                absorbed_nonradiative_mW=float(heat*1000),temperature_rise_K_at_h10=float(heat/(10*AREA)),
                illustrative_EL_sheet_ohms=sheet,EL_rim_current_mA=10,
                EL_ohmic_heat_mW=el_heat*1000,EL_rim_voltage_V=current*sheet*.048/.036,
                EL_contact_spacing_mm=48,EL_demonstrated_addressable_area=0.)


def pupil_mtf(n,focus,conjugate,phase_rms,seed=31):
    dx=.004/n
    x=(np.arange(n)+.5-n/2)*dx
    X,Y=np.meshgrid(x,x)
    r2=X*X+Y*Y
    pupil=r2<PUPIL**2
    rng=np.random.default_rng(seed)
    modes=rng.normal(size=3)
    aberration=.06*(X/PUPIL)**2+.10*(Y/PUPIL)**3
    corr=phase_rms*(modes[0]*(X/PUPIL)**2+modes[1]*X*Y/PUPIL**2+modes[2]*(Y/PUPIL)**3)
    opd=r2/2*(conjugate-focus)
    field=pupil*np.exp(1j*(2*np.pi/WAVE*opd+aberration+corr))
    F=np.fft.fft2(field)
    otf=abs(np.fft.ifft2(abs(F)**2))
    mtf=otf[0,:n//2]/otf[0,0]
    freq=np.arange(len(mtf))*dx*np.pi/180/WAVE
    return np.interp([1,2,4,8,16,32,48],freq,mtf).tolist()


def wave_limits():
    rows=[]
    for fov in (15,30,60,90):
        # Half-wavelength sampling at largest transverse direction cosine.
        pitch=WAVE/(2*np.sin(np.deg2rad(fov/2)))
        for h,w in [(16,16),(64,64),(640,360),(1920,1080)]:
            rows.append(dict(fov_deg=fov,resolution=[h,w],intensity_modes=h*w,
                minimum_frame_updates_per_s=60*h*w,Nyquist_cycles_deg=h/(2*fov),
                holographic_sample_pitch_um=pitch*1e6,aperture_sites_3mm=int(np.pi*PUPIL**2/pitch**2)))
    return rows


def find_pareto(base):
    rows=[]
    for target in (.87,.90,.915):
        for retention in (.90,.97,.99):
            def evaluate(v):
                h,mu,logf=v
                c=base|{'viscosity':mu,'volume_fraction':10**logf}
                o=optical(c,h)
                # Screening mass balance, then finalists are rerun in the spatial PDE.
                tau=.036*3*mu/(c['density']*9.81*(h*1e-6)**2)
                remaining=1/np.sqrt(1+2*86400/tau)
                cost=-o['green_generated_mW']+200*(max(0,target-o['T'])**2+
                     max(0,retention-remaining)**2+max(0,o['haze']-.03)**2)
                return cost,o,remaining,c
            res=differential_evolution(lambda x:evaluate(x)[0],[(2,20),(.3,90),(-5,-1.9)],
                                       seed=31,maxiter=55,popsize=8,tol=.001)
            _,o,r,c=evaluate(res.x)
            rows.append(dict(thickness_um=float(res.x[0]),volume_fraction=c['volume_fraction'],
                viscosity=c['viscosity'],target_T=target,target_retention=retention,
                predicted_mass_remaining=r,**o))
    return rows
