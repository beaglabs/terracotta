"""Bench-first memory study. Time in seconds, pupil powers in watts."""
import argparse
import json
from pathlib import Path
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from ..pic.run import Circuit, PERIOD, READ, ROOT
from ..modes import PUPIL, RELIEF, WAVE
from ..writing.run import detection

M=96
F=np.fft.fftfreq(M)*M/PERIOD
FX,FY=np.meshgrid(F,F)
K2=(2*np.pi)**2*(FX**2+FY**2)
D=1e-12
SID=16


def dark(state,t,ret,read_rate=0,shift=0):
    return np.fft.ifft2(np.fft.fft2(state)*np.exp(-t*(1/ret+D*K2+read_rate)
                        -2j*np.pi*FX*shift)).real


def targets():
    y,x=np.indices((SID,SID))
    return dict(H=((abs(x-4)<2)|(abs(x-11)<2)|(abs(y-8)<2))&(abs(y-8)<6),
                two=((y==3)|(y==8)|(y==13)|((x==12)&(y<8))|((x==3)&(y>8)))&(x>=3)&(x<=12)&(y>=3)&(y<=13),
                ring=abs(np.hypot(x-7.5,y-7.5)-5)<1,checker=(x+y)%2,
                gray=(x+y)/30,moving=np.exp(-((x-10)**2+(y-5)**2)/5))


class Device:
    def __init__(self,n,sparse,seed):
        self.pic=Circuit(n,31)
        rng=np.random.default_rng(seed)
        self.xy=self.pic.xy.copy()
        if sparse:
            lattice=np.array([(i,j) for i in range(-18,19) for j in range(-18,19)])
            self.xy=lattice[rng.choice(len(lattice),n,replace=False)]
        self.gain=1+.04*gaussian_filter(rng.normal(size=(M,M)),1)*3
        self.temperature_K=298+rng.normal(0,.5)
        self.ret=.1*np.exp(40000/8.314*(1/self.temperature_K-1/298))
        self.displacement=rng.normal(0,np.sqrt(2*1e-13*.05))+.1e-6
        self.phase=rng.normal(0,.12,n)
        self.h=rng.uniform(6,10)*1e-6
        sx,sy=FX*WAVE,FY*WAVE
        cos=np.sqrt(np.maximum(1-sx*sx-sy*sy,1e-8))
        self.slopes=np.stack((sx/cos,sy/cos))
        ix,iy=np.floor((np.rad2deg(np.arctan(self.slopes))+7.5)*SID/15).astype(int)
        self.valid=(ix>=0)&(ix<SID)&(iy>=0)&(iy<SID)
        self.bins=(iy*SID+ix)[self.valid]

    def write(self,u,previous):
        n=self.pic.n
        bins=np.zeros((M,M),complex)
        x,y=self.xy.T
        bins[y,x]=self.pic.imbalance*np.sqrt(.05+.95*u[:n]**2)*np.exp(1j*(u[n:]+self.phase))/np.sqrt(n)
        I=abs(np.fft.ifft2(bins)*M**2)**2*self.pic.write_W/9e-6
        eq=.01*self.gain*I/(1000+I)
        return eq+(previous-eq)*np.exp(-.003/.001)

    def read(self,state,offset=0,distance=np.inf):
        # Index remains after writing is shuttered. Read-induced bleaching
        # and diffusion persist throughout the 2 ms camera integration.
        flux=np.zeros((SID,SID))
        for t in (.0005,.0015):
            dn=dark(state,t,self.ret,read_rate=2.)
            wave=np.exp(2j*np.pi*self.h*dn/WAVE)
            spec=np.fft.fft2(wave-wave.mean())/M**2
            shifts=RELIEF*self.slopes.copy()
            shifts[0]-=offset
            b=PUPIL/np.sqrt(2)
            overlap=np.maximum(0,np.minimum(.0015,shifts+b)-np.maximum(-.0015,shifts-b))
            watts=READ*abs(spec)**2*overlap.prod(axis=0)/.003**2
            flux+=np.bincount(self.bins,watts[self.valid],minlength=SID**2).reshape(SID,SID)/2
        if np.isfinite(distance):
            # Geometric defocus of an infinity image for accommodation at distance.
            grid=np.arange(-4,5)/8*np.deg2rad(15/SID)
            a,b=np.meshgrid(grid,grid)
            kernel=(a*a+b*b<=(PUPIL/distance)**2).astype(float)
            from scipy.ndimage import zoom
            enlarged=zoom(flux,8,order=0)
            flux=fftconvolve(enlarged,kernel/kernel.sum(),mode="same").reshape(SID,8,SID,8).mean((1,3))
        return flux


def main(parent):
    parent.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(dir=parent,prefix="phase-VII-"))
    rows=[]
    images={}
    geometry=[]
    for n in (4,256,512,1024):
        for sparse in (False,True):
            dev=Device(n,sparse,31)
            diffs={tuple(d) for i,q in enumerate(dev.xy) for d in dev.xy[i+1:]-q}
            canon={min(v,(-v[0],-v[1])) for v in diffs}
            geometry.append(dict(n=n,sparse=sparse,vectors=len(canon),phase_variables=n-1,
                write_W=dev.pic.write_W,heater_W=2*n*.00093,active_lane_mm2=n*.04*3.3))
            rng=np.random.default_rng(73)
            previous=np.zeros((M,M))
            for name,goal in targets().items():
                goal=goal.astype(float)
                cmd=np.r_[np.ones(n)*.7,rng.uniform(-np.pi,np.pi,n)]
                initial=dark(previous,.003,.001)  # uniform erase scenario
                def render(c):
                    return dev.read(dark(dev.write(c,initial),.050,dev.ret,shift=dev.displacement))
                def loss(frame):
                    return np.linalg.norm(frame-goal*1e-9)/np.linalg.norm(goal*1e-9)
                best=loss(render(cmd))
                for _ in range(24):
                    proposal=cmd+rng.normal(0,.20,len(cmd))
                    proposal[:n]=np.clip(proposal[:n],0,1)
                    err=loss(render(proposal))
                    if err<best:
                        best,cmd=err,proposal
                previous=dev.write(cmd,initial)
                held=dark(previous,.05,dev.ret,shift=dev.displacement)
                frame=dev.read(held)
                other=Device(n,sparse,79)
                other.xy=dev.xy.copy()
                repeat=other.read(dark(other.write(cmd,initial),.05,other.ret,shift=other.displacement))
                high=goal>=.7
                low=goal<=.3
                signal=float(frame[high].mean()-frame[low].mean())
                rows.append(dict(n=n,sparse=sparse,target=name,relative_error=best,
                    pupil_W=frame.sum(),contrast_increment_W=signal,
                    contrast_pass=[bool(signal>=detection(L,.05)) for L in (100,1000,10000)],
                    michelson=signal/max(frame[high].mean()+frame[low].mean(),1e-30),
                    rewipe_change_W=float(np.linalg.norm(frame-repeat)),
                    shifted_pupil_W=dev.read(held,.001).sum(),
                    refocus_025m_relative_error=loss(dev.read(held,distance=.25)),
                    refocus_1m_relative_error=loss(dev.read(held,distance=1)),
                    checker_transfer=signal/1e-9 if name=="checker" else None))
                if n in (4,1024) and sparse:
                    images[f"{n}_{name}"]=frame
                    images["target_"+name]=goal
                    images["index_"+name]=held
    sensitivity=[]
    for w in (.1,1,5,10):
        for r in (10,50,100,500,1000):
            amplitude=(1-np.exp(-3/w))*np.exp(-50/r-.05*D*(2*np.pi/5e-6)**2)
            sensitivity.append(dict(write_tau_ms=w,dark_tau_ms=r,
                                    relative_power_5um_after_50ms=amplitude**2))
    (out/"results.json").write_text(json.dumps(dict(images=rows,geometry=geometry,sensitivity=sensitivity),indent=2))
    np.savez_compressed(out/"frames.npz",**images)
    fig,axes=plt.subplots(2,6,figsize=(13,4),layout="constrained")
    for i,name in enumerate(targets()):
        axes[0,i].imshow(images["target_"+name],cmap="gray")
        axes[0,i].set_title(name)
        axes[1,i].imshow(images["1024_"+name]*1e9,vmin=0,vmax=1,cmap="magma")
        for ax in axes[:,i]:ax.axis("off")
    fig.suptitle("Requested images and shuttered readout · 0–1 nW per bin")
    fig.savefig(out/"images.png")
    plt.close(fig)
    print(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"build/experiments/liquid-coating")
    main(parser.parse_args().out)
