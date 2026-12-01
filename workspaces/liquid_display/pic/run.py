"""Visible PIC to transient film and pupil. CPU-only phase VI campaign."""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
from threadpoolctl import threadpool_limits

from ..control.controller import glyph
from ..control.hardware import BOARDS, FPS, quantize
from ..modes import PUPIL, RELIEF, WAVE
from ..writing.run import detection

ROOT = Path(__file__).resolve().parents[3]
SIZE = 48
PERIOD = 64e-6
DT = 1/FPS
TAU = .0067
READ = 135e-6
AMBIENTS = (100,1000,10000)


class Circuit:
    def __init__(self,n,seed):
        self.n=n
        rng=np.random.default_rng(seed)
        width=int(np.ceil(np.sqrt(n)))
        self.xy=np.array([(i%width-width//2,i//width-width//2) for i in range(n)])
        self.phase=rng.uniform(-np.pi,np.pi,n)
        self.imbalance=10**(rng.normal(0,.35,n)/20)
        self.write_W=.050*10**(-(3.1+.2*np.log2(n)+3)/10)
        coord=np.fft.fftfreq(SIZE)*SIZE*WAVE/PERIOD
        sx,sy=np.meshgrid(coord,coord)
        self.slope=np.stack([sx,sy])/np.sqrt(1-sx*sx-sy*sy)
        angles=np.rad2deg(np.arctan(self.slope))
        ix,iy=np.floor((angles+7.5)*16/15).astype(int)
        self.index=(iy*16+ix).ravel()
        self.valid=((ix>=0)&(ix<16)&(iy>=0)&(iy<16)).ravel()
        self.wipe=1+.08*gaussian_filter(rng.normal(size=(SIZE,SIZE)),2)*6
        self.drift=rng.normal(0,.12,n)

    def image(self,u,kind,changed=False,offset=0):
        a,p=np.split(quantize(np.clip(u,-1,1),BOARDS[1].dac_bits),2)
        p=self.phase+np.pi*p+(self.drift if changed else 0)
        amp=np.sqrt(.05+.95*np.sin(np.pi*(a+1)/4)**2)*self.imbalance/np.sqrt(self.n)
        x,y=self.xy.T
        def field(selection):
            bins=np.zeros((SIZE,SIZE),complex)
            # Locally tangent tile at 1 mm off axis on an 80 mm radius lens.
            # Each beam accumulates its own longitudinal phase at the sag height.
            z=.001**2/(2*.08)
            kz=np.sqrt(1-(488e-9/PERIOD)**2*(x*x+y*y))
            bins[y[selection],x[selection]]=amp[selection]*np.exp(1j*(p[selection]+
                2*np.pi*z*(kz[selection]-1)/488e-9))
            return np.fft.ifft2(bins)*SIZE**2
        full=np.arange(self.n)
        def equilibrium(selection):
            intensity=abs(field(selection))**2*self.write_W/9e-6
            return .01*intensity/(intensity+1000)
        tau=TAU
        if kind=="E":
            aperture=np.zeros((SIZE,SIZE),complex)
            aperture[y,x]=amp*np.exp(1j*p)
            spectrum=np.fft.fft2(aperture)/SIZE
            # Rectangular emitter element factor, 50% linear fill assumed.
            freq=np.fft.fftfreq(SIZE)
            element=np.sinc(.5*freq)
            spectrum*=np.outer(element,element)
            power=self.write_W
            index=np.zeros((SIZE,SIZE))
        else:
            if kind=="B":
                # Two successive half-frame writes then gated uniform read.
                decay=np.exp(-DT/(2*tau))
                index=(1-decay)*(decay*equilibrium(full[::2])+equilibrium(full[1::2]))
            else:
                index=(1-np.exp(-DT/tau))*equilibrium(full)
                if kind=="A":
                    index*=np.exp(-1)  # One dark relaxation time before readout.
            if changed:
                index=index*self.wipe
            index=index-index.mean()
            spectrum=np.fft.fft2(np.exp(2j*np.pi*8e-6*index/WAVE))/SIZE**2
            spectrum[0,0]=0
            power=READ
        slope=self.slope*(488e-9/WAVE if kind=="E" else 1)
        shift=slope*RELIEF
        shift[0]-=offset
        half=PUPIL/np.sqrt(2)
        overlap=np.maximum(0,np.minimum(.0015,shift+half)-np.maximum(-.0015,shift-half))
        flux=abs(spectrum)**2*power*overlap.prod(axis=0)/.003**2
        if kind=="E":
            ix,iy=np.floor((np.rad2deg(np.arctan(slope))+7.5)*16/15).astype(int)
            valid=(ix>=0)&(ix<16)&(iy>=0)&(iy<16)
            return np.bincount((iy*16+ix)[valid],flux[valid],minlength=256),index
        return np.bincount(self.index[self.valid],flux.ravel()[self.valid],minlength=256),index

    def jacobian(self,u,kind,changed=False):
        base=self.image(u,kind,changed)[0]
        h=.002
        cols=[]
        for j in range(len(u)):
            v=u.copy()
            v[j]+=h
            cols.append((self.image(v,kind,changed)[0]-base)/h)
        return np.array(cols).T


def run(parent):
    parent.mkdir(parents=True,exist_ok=True)
    out=Path(mkdtemp(dir=parent,prefix="phase-VI-"))
    acoustic=np.load(ROOT/"build/experiments/liquid-coating/phase-IV-s_llk7pl/operators.npz")["0.01_W"]
    rows=[]
    arrays={}
    target=glyph(16,0)
    for n in (4,8,16,32,64,128,256):
        plant=Circuit(n,31)
        u=np.zeros(2*n)
        differences={tuple(v) for i,q in enumerate(plant.xy) for v in plant.xy[i+1:]-q}
        for kind in "ABCE":
            J=plant.jacobian(u,kind)
            s=np.linalg.svd(J,compute_uv=False)
            base=plant.image(u,kind)[0]
            desired=target*max(base.max(),detection(100,.05))
            def feedback(cmd,jac,changed):
                observed=plant.image(cmd,kind,changed)[0]
                U,S,V=np.linalg.svd(jac,full_matrices=False)
                delta=V.T@((U.T@(desired-observed))*S/(S*S+(max(S[0],1e-20)*.05)**2))
                return np.clip(cmd+delta/max(1,np.linalg.norm(delta)/.35),-.9,.9)
            cmd=feedback(u,J,False)
            stale=plant.image(cmd,kind,True)[0]
            fresh=feedback(cmd,plant.jacobian(cmd,kind,True),True)
            result,index=plant.image(fresh,kind,True)
            on=result[target>0].mean()
            off=result[target==0].mean()
            def record(label,matrix,sv):
                coord=np.arange(16)+.5
                transfer=[]
                for cycles in (1,2,4,7):
                    pattern=np.tile(np.cos(2*np.pi*cycles*coord/16),16)
                    # Matched sinusoidal component for a unit-L2 small command.
                    transfer.append(float(.14*np.linalg.norm(matrix.T@pattern)/(pattern@pattern)))
                rows.append(dict(sinusoidal_amplitude_W=transfer,n=n,architecture=label,pairs=n*(n-1)//2,
                    unique_unsigned_vectors=len(differences),relative_phases=n-1,
                    delivered_writer_W=plant.write_W,heater_typical_W=n*.00093*2,
                    floorplan_mm2=n*.04*3.3,peak_bin_W=result.max(),pupil_W=result.sum(),
                    image_on_minus_off_W=on-off,stale_rmse_W=np.sqrt(np.mean((stale-desired)**2)),
                    recalibrated_rmse_W=np.sqrt(np.mean((result-desired)**2)),
                    pupil_shift_1mm_W=plant.image(fresh,kind,True,.001)[0].sum(),
                    relative_rank=int(sum(sv>sv[0]*.01)),detectable_rank=[
                        int(sum(.14*sv>=max(detection(L,.05),.01*.14*sv[0]))) for L in AMBIENTS]))
                arrays[f"{label}{n}_J"]=matrix
            record(kind,J,s)
            if kind=="C":
                hybrid=np.column_stack([J,acoustic])
                record("D",hybrid,np.linalg.svd(hybrid,compute_uv=False))
            arrays[f"{kind}{n}_image"]=result.reshape(16,16)
            arrays[f"{kind}{n}_index"]=index
    np.savez_compressed(out/"operators.npz",target=target,**arrays)
    (out/"campaign.json").write_text(json.dumps(rows,indent=2))
    fig,axes=plt.subplots(1,4,figsize=(15,3.4),layout="constrained")
    for kind in "BCDE":
        r=[x for x in rows if x["architecture"]==kind]
        axes[0].plot([x["n"] for x in r],[x["detectable_rank"][1] for x in r],label=kind)
    axes[0].set(xlabel="PIC channels",ylabel="Rank at 1,000 cd/m²")
    axes[0].legend()
    for ax,key,title in zip(axes[1:],["C256_index","C256_image","E256_image"],
                             ["Written Δn","Uniform readout (nW/bin)","Direct PIC (nW/bin)"]):
        fig.colorbar(ax.imshow(arrays[key]*(1 if "index" in key else 1e9)),ax=ax)
        ax.set_title(title)
    fig.savefig(out/"campaign.png")
    plt.close(fig)
    for name,labels in {"architecture":["GPU inverse","FPGA + DAC","PIC writer","Exposed LC","Uniform read / pupil"],
                        "layout":["Laser input","Splitter tree","Phase bank","MZI amplitudes","Emitter array"],
                        "coupling":["Frame emitters","Overlapping beams","Index memory","Delayed probe","Camera feedback"]}.items():
        fig,ax=plt.subplots(figsize=(11,1.6))
        ax.axis("off")
        for j,label in enumerate(labels):
            ax.text(.1+.2*j,.5,label,ha="center",bbox=dict(fc="aliceblue",boxstyle="round"))
            if j<4:ax.annotate("",(.23+.2*j,.52),(.17+.2*j,.52),arrowprops=dict(arrowstyle="->"))
        fig.savefig(out/(name+".svg"))
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for j in range(16):
        ax.plot([0,1,2,4],[0,j/15,j/15,j/15],color="steelblue",lw=.8)
        ax.add_patch(plt.Rectangle((2,j/15-.014),1,.028,color="darkorange"))
    ax.set(xlabel="Schematic longitudinal position",ylabel="Channel bank",
           title="One 16-channel bank · splitters, heater electrodes and exits")
    fig.savefig(out/"channel-layout.svg")
    plt.close(fig)
    print(out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"build/experiments/liquid-coating")
    with threadpool_limits(1):
        run(p.parse_args().out)
