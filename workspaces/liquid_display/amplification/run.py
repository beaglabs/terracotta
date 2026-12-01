"""Phase XXII. Absolute optical power in angular samples; SI inputs."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import j1
from ..field_reconstruction import run as prior

OUT=prior.OUT.parent/"phase-XXII"
X,Y=prior.X,prior.Y
LEVEL=prior.POWER*j1(2*np.pi*8e-6*prior.DN/546e-9)**2

def saturated(field,wave,dn):
    ports=np.zeros((prior.N,prior.N),complex)
    ports[0,0]=1/np.sqrt(2)
    ports[Y%prior.N,(X-prior.C)%prior.N]=np.sqrt(field/(2*field.sum()))
    intensity=abs(np.fft.ifft2(ports)*prior.N**2)**2
    modulation=dn*np.clip(intensity-intensity.mean(),-1,1)
    phase=2*np.pi*8e-6*modulation/wave
    spectrum=abs(np.fft.fft2(np.exp(1j*phase))/prior.N**2)**2
    assert np.isclose(spectrum.sum(),1)
    return prior.POWER*spectrum[Y%prior.N,(X-prior.C)%prior.N]

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with np.load(prior.OUT/"sensor_fields.npz") as s:
        ir=s["infrared"]
        rf=s["rf_estimate"]*s["rf_support"]
        depth=np.exp(-.5*((s["depth_m"]-8)/.35)**2)
    markers=sum(np.exp(-((X-x)**2+(Y-y)**2)/(2*.78**2)) for x,y in [(-2,0),(1,1)])
    def mono(a):
        return np.stack([0*a,a,0*a],axis=-1)
    scenes=[("IR",mono(ir)),("RF",mono(rf)),("Depth contour",mono(depth)),
            ("Waypoints",mono(markers)),("Combined",np.stack([ir,rf,depth],axis=-1))]
    fig,axes=plt.subplots(len(scenes),4,figsize=(10,11))
    rows=[]
    for i,(name,target) in enumerate(scenes):
        requested=LEVEL*target
        channels=np.flatnonzero(target.sum(axis=(0,1)))
        slots=np.count_nonzero(target)
        images=[requested]
        for dn in [prior.DN,.001]:
            result=np.zeros_like(target)
            for c in channels:
                result[:,:,c]=saturated(target[:,:,c],prior.WAVE[c],dn)/len(channels)
            images.append(result)
        # Blank for decay to 1% OLD ORDER POWER (amplitude lifetime 15 ms).
        # Equal transition overhead and variable dwell, 10 Hz field.
        live=max(0,1-slots*10*.015*np.log(10))
        coeff=prior.POWER*j1(2*np.pi*8e-6*.001/prior.WAVE)**2
        images.append(coeff*live*target/target.sum())
        for j,(label,img) in enumerate(zip(["target","XXI","strong","sequential"],images)):
            # Best uniform attenuation; cannot boost light or independently correct bins.
            gain=min(1,float(np.sum(img*requested)/max(np.sum(img*img),1e-50)))
            delivered=img*gain
            rows.append([name,label,slots,live,img.sum()*1e9,img.max()*1e9,gain,
                         np.linalg.norm(delivered-requested)/np.linalg.norm(requested)])
            axes[i,j].imshow(np.clip(delivered/LEVEL,0,1),origin="lower",interpolation="nearest")
            axes[i,j].set_xticks([])
            axes[i,j].set_yticks([])
        axes[i,0].set_ylabel(name)
    for ax,title in zip(axes[0],["Requested","Phase XXI","Stronger grating","Sequential · 10 Hz"]):
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT/"fields.png")
    with (OUT/"fields.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(["scene","model","active_slots","sequential_live_fraction","window_nW","peak_nW","attenuation","relative_error"])
        w.writerows(rows)
    # Uniform emission; route probabilities multiply, independent emitter powers add.
    with (OUT/"hybrid.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(["guided_fraction","power_decay_length_mm","selective_extraction","routes","useful_each_nW"])
        for beta in [.001,.01,.1]:
            for length in [.5,2.,10.]:
                for extraction in [.001,.01,.1]:
                    for routes in [1,8,49,147]:
                        watts=.839e-3*beta*np.exp(-2/length)*extraction*.25/routes
                        w.writerow([beta,length,extraction,routes,watts*1e9])
    single=np.eye(7)[0][:,None]*np.eye(7)[0]
    with (OUT/"sweep.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(["dn","single_nW","paired_each_nW","unchanged_port_fractional_loss","in_window_dark_over_lit"])
        for dn in [1e-4,prior.DN,3e-4,1e-3,3e-3,1e-2]:
            a=saturated(single,546e-9,dn)
            pair=single+np.roll(single,2,axis=1)
            b=saturated(pair,546e-9,dn)
            assert np.isclose(a.max(),prior.POWER*j1(2*np.pi*8e-6*dn/546e-9)**2,rtol=1e-8,atol=1e-18)
            w.writerow([dn,a.max()*1e9,b[0,0]*1e9,1-b[0,0]/a.max(),b[pair==0].sum()/b[pair>0].sum()])
if __name__=="__main__":
    main()
