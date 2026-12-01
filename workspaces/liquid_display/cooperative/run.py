"""Dose-to-order response on the Phase VIII PIC geometry. SI except molar extinction."""
import argparse
import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from ..pic.run import Circuit, PERIOD, READ, ROOT
from ..molecular.run import HC, SIGMA, KB, NA
from ..memory.run import targets
from ..modes import PUPIL, RELIEF
from ..writing.run import detection

SIZE=96
f=np.fft.fftfreq(SIZE)*SIZE/PERIOD
fx,fy=np.meshgrid(f,f)
q2=(2*np.pi)**2*(fx**2+fy**2)
goal=targets()["H"].astype(float)
TC=308.15


class Film:
    def __init__(self,weight,gap,seed=31,thickness=8e-6,D=5e-12):
        self.circuit=Circuit(256,31)
        self.weight=weight
        self.gap=gap
        self.h=thickness
        self.conc=1000*weight/182.22
        self.D=D
        rng=np.random.default_rng(seed)
        self.phase=rng.normal(0,.12,256)
        self.alpha=100*np.log(10)*1600*self.conc
        self.trans=np.exp(-100*np.log(10)*710*self.conc*thickness)
        self.z=brentq(lambda z:z*np.tan(z)-9.8e-6*thickness/1e-11,0,np.pi/2-1e-6)/thickness
        self.kphot=SIGMA*365e-9/HC
        slope=np.stack([fx,fy])*546e-9
        slope/=np.sqrt(1-np.sum(slope*slope,axis=0))
        ix,iy=np.floor((np.rad2deg(np.arctan(slope))+7.5)*16/15).astype(int)
        self.valid=(ix>=0)&(ix<16)&(iy>=0)&(iy<16)
        self.bins=(16*iy+ix)[self.valid]
        shift=slope*RELIEF
        b=PUPIL/np.sqrt(2)
        self.capture=np.maximum(0,np.minimum(.0015,shift+b)-np.maximum(-.0015,shift-b)).prod(0)/.003**2

    def responses(self,u):
        bins=np.zeros((SIZE,SIZE),complex)
        x,y=self.circuit.xy.T
        bins[y,x]=np.sqrt(.05+.95*u[:256]**2)*self.circuit.imbalance*np.exp(1j*(u[256:]+self.phase))/16
        incident=abs(np.fft.ifft2(bins)*SIZE**2)**2*self.circuit.write_W/9e-6
        I=incident*(-np.expm1(-self.alpha*self.h))/(self.alpha*self.h)
        photons=incident*.005*(-np.expm1(-self.alpha*self.h))/(HC/365e-9)/self.h
        kf=I*self.kphot*1600*.13
        kr=I*self.kphot*420*.44
        thermal=np.log(2)/240
        total=kf+kr+thermal
        p=kf/total*(-np.expm1(-.005*total))
        # Optical endpoint shift per unit fraction relative to an assumed 80% UV PSS.
        shift=8*self.weight/.05/.8*p
        def birefringence(margin):
            return .3505*(np.maximum(margin,0)/TC)**.1889
        order=(birefringence(self.gap-shift)-birefringence(self.gap))*2/3
        # Scalar order relaxation: phenomenological curvature proportional to
        # distance to transition, plus gradient stiffness and surface confinement.
        bulk=1000*self.gap  # inverse seconds; sensitivity clock, not fitted to 5CB
        elastic=1e-10*(q2+self.z**2)
        rate=bulk+elastic
        forcing=np.fft.fft2(order)*bulk/rate
        # Linear ramp during the weak 5 ms write; exponential forcing in darkness.
        initial=forcing*(1+np.expm1(-.005*rate)/(.005*rate))
        decay=thermal+self.D*q2
        def evolve(t,extra=0):
            loss=decay+extra
            delta=rate-loss
            factor=np.divide(np.exp(-loss*t)-np.exp(-rate*t),delta,
                             out=t*np.exp(-rate*t)*np.ones_like(rate),where=abs(delta)>1e-9)
            return initial*np.exp(-rate*t)+forcing*rate*factor
        held=evolve(.05)
        # Erase starts after the hold. Favorable 436 nm yield ceiling of unity.
        erase=self.circuit.write_W/9e-6*SIGMA*436e-9/HC*(1100+710)
        delta=rate-decay-erase
        er=held*np.exp(-rate*.005)+forcing*np.exp(-decay*.05)*rate*(
            np.exp(-(decay+erase)*.005)-np.exp(-rate*.005))/np.where(abs(delta)>1e-10,delta,1e-10)
        def retina(spec):
            dn=np.fft.ifft2(spec).real
            wave=np.exp(2j*np.pi*self.h*dn/546e-9)
            # Conditional transparent read, separately test 436 nm transmission.
            power=READ*self.capture*abs(np.fft.fft2(wave-wave.mean())/SIZE**2)**2
            return np.bincount(self.bins,power[self.valid],minlength=256).reshape(16,16),dn
        return retina(initial)[0],*retina(held),retina(er)[0],p,photons


def run(parent):
    parent.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix="phase-IX-",dir=parent))
    rows=[]
    maps={}
    thresholds=np.array([detection(a,.05) for a in (100,1000,10000)])
    for wt in (.001,.01,.05):
        for gap in (.1,1.,10.):
            film=Film(wt,gap)
            rng=np.random.default_rng(31)
            u=np.r_[np.full(256,.7),rng.uniform(-np.pi,np.pi,256)]
            error=lambda frame:np.linalg.norm(frame-goal*1e-9)/np.linalg.norm(goal*1e-9)
            best=error(film.responses(u)[1])
            for _ in range(24):
                v=u+rng.normal(0,.2,512)
                v[:256]=np.clip(v[:256],0,1)
                score=error(film.responses(v)[1])
                if score<best:
                    u,best=v,score
            start,image,dn,er,p,photons=film.responses(u)
            perturb=Film(wt,gap+.15,79,7e-6,2e-11).responses(u)[1]
            key=f"wt{wt}_K{gap}"
            maps[key]=image
            maps[key+"_dn"]=dn
            maps[key+"_cis"]=p
            signal=image[goal>0].mean()-image[goal==0].mean()
            rows.append(dict(wt_fraction=wt,margin_K=gap,error=best,write5_peak_W=start.max(),
                dark50_peak_W=image.max(),dark50_total_W=image.sum(),contrast_W=signal,
                passes_contrast=(signal>=thresholds).tolist(),after_erase5_peak_W=er.max(),
                trans436=film.trans,mean_absorbed_photons_m3=photons.mean(),
                switched_fraction_mean=p.mean(),dn_rms=dn.std(),perturbed_error=error(perturb),
                max_adiabatic_write_heating_K=photons.max()*HC/365e-9/2e6))
    pitch=np.geomspace(.5,10,60)
    q=2*np.pi/(pitch*1e-6)
    curves=[]
    for gap in (.1,1,10):
        bulk=1000*gap
        rate=bulk+1e-10*(q*q+film.z**2)
        transfer=bulk/rate*(1+np.expm1(-rate*.005)/(.005*rate))
        slope=.3505*.1889/TC*(gap/TC)**(-.8111)*2/3
        curves.append(dict(margin_K=gap,index_response_per_K=(slope*transfer).tolist(),
                           dark_population_retention=np.exp(-.05*(5e-12*q*q+np.log(2)/240)).tolist()))
    (out/'results.json').write_text(json.dumps(dict(images=rows,pitch_um=pitch.tolist(),
          transfer=curves,thresholds_W=thresholds.tolist()),indent=2))
    np.savez_compressed(out/'images.npz',target=goal,**maps)
    fig,axes=plt.subplots(1,4,figsize=(14,3),layout='constrained')
    for c in curves:axes[0].loglog(pitch,c['index_response_per_K'],label=str(c['margin_K'])+' K')
    axes[0].set(xlabel='Period (µm)',ylabel='5 ms index response / K')
    axes[0].legend()
    for ax,data,title in zip(axes[1:],[goal,maps['wt0.01_K0.1_dn'],maps['wt0.01_K0.1']*1e12],
                             ['Requested H','Retained Δn','50 ms pupil (pW/bin)']):
        fig.colorbar(ax.imshow(data),ax=ax)
        ax.set_title(title)
    fig.savefig(out/'response.png')
    plt.close(fig)
    print(out)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'build/experiments/liquid-coating')
    run(p.parse_args().out)
