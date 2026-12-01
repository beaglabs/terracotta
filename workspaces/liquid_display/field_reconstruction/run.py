"""Periodic carrier-cell scalar optical benchmark. No material fit."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import j1

OUT = Path(__file__).resolve().parents[3]/"build/experiments/liquid-coating/phase-XXI"
N=128
C=20
Y,X=np.mgrid[-3:4,-3:4]
WAVE=np.array([630,546,460])*1e-9
POWER=135e-6*.25
DN=1.0214346e-4

def simultaneous(weights,wave):
    # Coherent reference and sidebands split writer power equally.
    # Phase-aligned sidebands: an explicit implementation, not a unique optimum.
    ports=np.zeros((N,N),complex)
    ports[0,0]=1/np.sqrt(2)
    ports[Y%N,(X-C)%N]=np.sqrt(weights/(2*weights.sum()))
    intensity=abs(np.fft.ifft2(ports)*N**2)**2
    modulation=intensity-intensity.mean()
    # Fixed linear sensitivity up to the single-grating peak swing, hard saturation.
    phase=2*np.pi*8e-6/wave*DN*np.clip(modulation,-1,1)
    output=abs(np.fft.fft2(np.exp(1j*phase))/N**2)**2
    assert np.isclose(output.sum(),1)
    return POWER*output[Y%N,(X-C)%N]

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    # Synthetic sensors on an angular chart at a common known range.
    stations=[(-2,-2,.2),(2,-2,.7),(-1,1,.8),(2,2,.4)]
    d2=np.array([(X-x)**2+(Y-y)**2 for x,y,_ in stations])
    w=np.exp(-d2/2)
    rf=np.average(np.array([v for _,_,v in stations])[:,None,None]*np.ones_like(w),axis=0,weights=w)
    confidence=np.exp(-d2.min(axis=0)/3)
    ir=np.exp(-((X-1)**2+(Y+1)**2)/3)
    depth=8+.6*X-.4*Y
    blank=np.zeros_like(X,float)
    def green(a): return np.stack([blank,a,blank],axis=-1)
    origin=green((X==0)&(Y==0))
    moving=[green((X==x)&(Y==y)) for x,y in [(-2,-1),(0,0),(2,1)]]
    pair=green(((X==-2)&(Y==0))|((X==1)&(Y==2)))
    regions=np.stack([ir>.5,blank,(depth<7)],axis=-1)
    scenes=[("Stationary",origin),("Steer left",moving[0]),("Steer center",moving[1]),
            ("Steer right",moving[2]),("Two points",pair),("One point off",green((X==-2)&(Y==0))),
            ("Gradient",green((X+3)/6)),("Colored regions",regions),
            ("Sensor overlay",np.stack([ir,rf*confidence,1-depth/12],axis=-1))]
    # Local tangent-plane approximation for a synthetic shared geographic anchor.
    lat,lon=45.,-73.
    waypoint=(lat+.00018,lon+.000003)
    north=np.deg2rad(waypoint[0]-lat)*6371000
    east=np.deg2rad(waypoint[1]-lon)*6371000*np.cos(np.deg2rad(lat))
    bearings=[]
    for device,east_offset in enumerate([0.,1.]):
        angle=np.degrees(np.arctan2(east-east_offset,north))
        sigma=np.hypot(np.degrees(.25/north),.3)
        bearings.append(dict(device=device,bearing_deg=angle,sigma_deg=sigma))
        scenes.append((f"Waypoint {device+1}",green(np.exp(-((X-angle)**2+Y**2)/(2*sigma**2)))))
    (OUT/"waypoint.json").write_text(json.dumps(bearings,indent=2))
    fig,axes=plt.subplots(len(scenes),3,figsize=(8,16))
    rows=[]
    for i,(name,target) in enumerate(scenes):
        active=np.flatnonzero(target.sum(axis=(0,1)))
        sim=np.zeros_like(target,dtype=float)
        seq=sim.copy()
        for c in active:
            sim[:,:,c]=simultaneous(target[:,:,c],WAVE[c])/len(active)
            seq[:,:,c]=POWER*j1(2*np.pi*8e-6*DN/WAVE[c])**2*target[:,:,c]/target.sum()
        reference=POWER*j1(2*np.pi*8e-6*DN/WAVE[1])**2
        desired=reference*target
        rows.append(dict(scene=name,slots=int(np.count_nonzero(target)),peak_nW=sim.max()*1e9,
            simultaneous_error=float(np.linalg.norm(sim-desired)/np.linalg.norm(desired)),
            sequential_error=float(np.linalg.norm(seq-desired)/np.linalg.norm(desired))))
        for ax,a in zip(axes[i],[target,sim/reference,seq/reference]):
            ax.imshow(np.clip(a,0,1),origin="lower",interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
        axes[i,0].set_ylabel(name)
    assert np.isclose(rows[0]["peak_nW"],reference*1e9,rtol=1e-8)
    for ax,title in zip(axes[0],["Requested","Simultaneous","Sequential ceiling"]): ax.set_title(title)
    fig.tight_layout()
    fig.savefig(OUT/"fields.png")
    (OUT/"results.json").write_text(json.dumps(rows,indent=2))
    np.savez(OUT/"sensor_fields.npz",rf_samples=stations,rf_estimate=rf,rf_support=confidence,
             infrared=ir,infrared_sigma=np.full_like(ir,.05),depth_m=depth,depth_sigma_m=np.full_like(depth,.25))
if __name__=="__main__":
    main()
