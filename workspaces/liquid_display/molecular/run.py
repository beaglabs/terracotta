"""Transport and wavelength-resolved molecular screen; CPU only."""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp
import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..pic.run import Circuit, ROOT, READ, PERIOD
from ..memory.run import targets
from ..modes import PUPIL, RELIEF

NA=6.02214076e23
KB=1.380649e-23
HC=6.62607015e-34*299792458
TEMP=298.15
WAVES=np.array([426.,526.,625.])
# Lameijer et al. table 1 compound 4, in DMSO; columns are physical E->Z and Z->E actions.
PSS=np.array([.15,.62,.90])
FWD=np.array([660*.15/.85,113,3])
REV=FWD*(1-PSS)/PSS
SIGMA=np.log(10)*.1/NA
THERM=np.log(2)/(38.1*86400)
PITCH=np.geomspace(.5,10,41)*1e-6
SMILES=r'Clc1cccc(Cl)c1/N=N/c1c(Cl)cccc1Cl'


def transport(eta,radius):
    return KB*TEMP/(6*np.pi*eta*radius), KB*TEMP/(8*np.pi*eta*radius**3)


def cg(diffusion,seed=41):
    # Overdamped free-draining Gaussian bead-spring model. Thermal noise and
    # spring forces obey fluctuation-dissipation. COM mobility is additive in drag.
    rng=np.random.default_rng(seed)
    beads=8
    positions=np.zeros((512,beads,3))
    dt=.025  # time in bead diffusion units, length in rms bond units
    for _ in range(320):
        bonds=np.diff(positions,axis=1)
        forces=np.zeros_like(positions)
        forces[:,:-1]+=3*bonds
        forces[:,1:]-=3*bonds
        positions+=dt*forces+np.sqrt(2*dt)*rng.standard_normal(positions.shape)
    msd=np.sum(positions.mean(1)**2,axis=1)
    samples=diffusion*msd/(6*320*dt)
    return dict(beads=beads,D_COM=samples.mean(),standard_error=samples.std()/np.sqrt(len(samples)),
                free_draining_limit=diffusion/beads)


def spectra():
    # Restricted-band causal dispersion reconstruction. Missing UV/IR contributions
    # are explicitly excluded. Constant yield extrapolation across the visible band.
    grid=np.arange(400.,701.,.25)
    out=[]
    for peak,height,actions,yield_ in [(457.,847.,FWD,.51),(441.,1569.,REV,.48)]:
        wave=np.r_[426.,peak,526.,625.]
        eps=np.r_[actions[0]/yield_,height,actions[1:]/yield_]
        out.append(np.exp(PchipInterpolator(wave,np.log(eps))(np.clip(grid,426,625))))
    return grid,np.array(out)


def optical(concentration):
    grid,eps=spectra()
    alpha=100*np.log(10)*concentration*eps
    kappa=alpha*grid*1e-9/(4*np.pi)
    nu=1/(grid*1e-9)
    kernel=np.zeros_like(nu)
    use=grid!=625
    kernel[use]=nu[use]/(nu[use]**2-(1/625e-9)**2)
    dn=np.trapezoid((kappa[1]-kappa[0])*kernel,nu)*(-2/np.pi)
    return dn,kappa[:,grid==625].ravel(),np.exp(-alpha*8e-6),grid


def image_trial(diffusion,concentration,seed=31):
    circuit=Circuit(256,seed)
    size=96
    freq=np.fft.fftfreq(size)*size/PERIOD
    fx,fy=np.meshgrid(freq,freq)
    q2=(2*np.pi)**2*(fx**2+fy**2)
    dn,kappa,_,_=optical(concentration)
    sx,sy=fx*625e-9,fy*625e-9
    cz=np.sqrt(np.maximum(1-sx*sx-sy*sy,1e-9))
    slopes=np.stack([sx,sy])/cz
    ix,iy=np.floor((np.rad2deg(np.arctan(slopes))+7.5)*16/15).astype(int)
    valid=(ix>=0)&(ix<16)&(iy>=0)&(iy<16)
    half=PUPIL/np.sqrt(2)
    shift=RELIEF*slopes
    capture=(np.maximum(0,np.minimum(.0015,shift+half)-np.maximum(-.0015,shift-half))).prod(0)/.003**2
    goal=targets()["H"].astype(float)
    def evaluate(cmd,delay):
        bins=np.zeros((size,size),complex)
        x,y=circuit.xy.T
        bins[y,x]=circuit.imbalance*np.sqrt(.05+.95*cmd[:256]**2)*np.exp(1j*cmd[256:])/16
        intensity=abs(np.fft.ifft2(bins)*size**2)**2*circuit.write_W/9e-6
        rates=intensity*SIGMA*526e-9/HC
        total=rates*(FWD[1]+REV[1])+THERM
        # Exact local population step then spectral transport (split-step).
        p=rates*FWD[1]/total*(-np.expm1(-.003*total))
        p=np.fft.ifft2(np.fft.fft2(p)*np.exp(-q2*diffusion*(delay+.0015)-THERM*delay)).real
        read_rate=15*SIGMA*625e-9/HC*(FWD[2]+REV[2])
        p=PSS[2]+(p-PSS[2])*np.exp(-.001*read_rate)
        wave=np.exp(2j*np.pi*8e-6/625e-9*(dn*p+1j*(kappa[0]+np.diff(kappa)[0]*p)))
        power=READ*abs(np.fft.fft2(wave-wave.mean())/size**2)**2*capture
        return np.bincount((16*iy+ix)[valid],power[valid],minlength=256).reshape(16,16),p
    rng=np.random.default_rng(seed)
    cmd=np.r_[np.full(256,.7),rng.uniform(-np.pi,np.pi,256)]
    err=lambda frame: np.linalg.norm(frame-goal*1e-9)/np.linalg.norm(goal*1e-9)
    best=err(evaluate(cmd,.05)[0])
    for _ in range(24):
        trial=cmd+rng.normal(0,.2,512)
        trial[:256]=np.clip(trial[:256],0,1)
        score=err(evaluate(trial,.05)[0])
        if score<best: best,cmd=score,trial
    frame,p=evaluate(cmd,.05)
    return dict(error=best,delayed_pupil_W=frame.sum(),immediate_pupil_W=evaluate(cmd,0)[0].sum()),frame,p


def run(parent):
    parent.mkdir(parents=True,exist_ok=True)
    out=Path(mkdtemp(prefix="phase-VIII-",dir=parent))
    cards=[]
    frames={}
    intensity=Circuit(256,31).write_W/9e-6
    rate=SIGMA*WAVES*1e-9/HC*intensity
    for grade in (1000,10000,30000):
        eta=.973*grade*.001
        # Radius estimated from molecular volume, bracket molecular packing/slip separately.
        radius=(3*.320/(4*np.pi*NA*1400))**(1/3)
        d,dr=transport(eta,radius)
        cg_model=cg(d)
        for mode,D in [('free',d),('octamer_proxy',cg_model['D_COM'])]:
            c=.001
            optical_dn,kappa,trans,wl=optical(c)
            metric,frame,p=image_trial(D,c)
            key=f"{grade}_{mode}"
            cards.append(dict(id=key,eta_Pa_s=eta,D_m2_s=D,rotational_D_rad2_s=dr if mode=='free' else None,
                radius_m=radius, concentration_M=c,transport_factor_sensitivity=[D/3,D*3],
                dark_rate_s=(THERM+D*(2*np.pi/PITCH)**2).tolist(),
                retained_amplitude_50ms=np.exp(-.05*(THERM+D*(2*np.pi/PITCH)**2)).tolist(),
                required_minimum_pitch_um=2*np.pi*np.sqrt(D/(20-THERM))*1e6,
                directional_write_s=rate[1]*FWD[1],directional_erase_s=rate[0]*REV[0],
                write_W_m2_for_461=461/(rate[1]*FWD[1])*intensity,
                erase_W_m2_for_461=461/(rate[0]*REV[0])*intensity,
                restricted_band_delta_n=optical_dn,min_visible_band_transmission=trans.min(),
                CG=cg_model,**metric))
            frames[key+"_W"]=frame
            frames[key+"_Z_fraction"]=p
    (out/"results.json").write_text(json.dumps(dict(period_um=(PITCH*1e6).tolist(),
       intensity_W_m2=intensity,candidates=cards),indent=2))
    np.savez_compressed(out/"maps.npz",**frames,wavelength_nm=wl,absorption_epsilon=spectra()[1],transmission=trans)
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for card in cards:ax[0].loglog(PITCH*1e6,card['dark_rate_s'],label=card['id'])
    ax[0].axhline(20,ls='--',color='black')
    ax[0].set(xlabel="Period (µm)",ylabel="Grating amplitude decay rate (1/s)")
    ax[0].legend(fontsize=7)
    fig.colorbar(ax[1].imshow(frames['30000_free_W']*1e12),ax=ax[1],label="pW/bin")
    ax[1].set_title("50 ms shuttered read")
    fig.savefig(out/"screen.png")
    plt.close(fig)
    print(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'build/experiments/liquid-coating')
    run(parser.parse_args().out)
