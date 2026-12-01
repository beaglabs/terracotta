"""Conditional packing of spheres trapped at a receding air-water interface."""
import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
from .discovery import silica


def pack(diameter,vol_fraction,seed,cfg):
    rng=np.random.default_rng(seed)
    side=cfg["side_um"]
    count=round(vol_fraction*cfg["wet_height_um"]*side**2/(np.pi*diameter**3/6))
    radius=.5*diameter*rng.normal(1,cfg["size_cv"],count)
    # Unpatterned periodic interface. Isotropic compression represents a
    # contracting mobile patch conditional on pinning and particle retention.
    start=max(side,np.sqrt(np.pi*np.sum(radius**2)/.18))
    xy=rng.uniform(0,start,(count,2))
    a,b=np.triu_indices(count,1)
    distances=radius[a]+radius[b]
    previous=start
    for length in np.linspace(start,side,750):
        xy=xy*(length/previous)+rng.normal(0,.014*diameter,xy.shape)
        previous=length
        for _ in range(4):
            delta=xy[a]-xy[b]
            delta-=length*np.rint(delta/length)
            dist=np.linalg.norm(delta,axis=1)
            push=delta*(.5*np.maximum(distances-dist,0)/np.maximum(dist,1e-12))[:,None]
            np.add.at(xy,a,push)
            np.add.at(xy,b,-push)
        xy%=length
    return xy,radius


def thickness_map(xy,radius,side,n):
    axis=(np.arange(n)+.5)*side/n
    result=np.zeros((n,n))
    for (x,y),r in zip(xy,radius):
        dx=(axis-x+side/2)%side-side/2
        dy=(axis-y+side/2)%side-side/2
        result+=2*np.sqrt(np.maximum(r*r-dx**2-dy[:,None]**2,0))
    return result


def channels(height,side,wave):
    phase=2*np.pi*(silica(wave)-1)*height/wave
    amplitude=np.fft.fft2(np.exp(1j*phase))/phase.size
    modes=np.fft.fftfreq(len(height))*len(height)
    kx,ky=np.meshgrid(modes*wave/side,modes*wave/side)
    return amplitude,kx,ky


def study(out,cfg):
    records=[]
    for d,vol in itertools.product(cfg["diameters_um"],cfg["volume_fractions"]):
        start=time.perf_counter()
        trials=[]
        for seed in cfg["seeds"]:
            xy,r=pack(d,vol,seed,cfg)
            side=cfg["side_um"]
            height=thickness_map(xy,r,side,128)
            amp,kx,ky=channels(height,side,.532)
            power=.96**2*abs(amp)**2
            # Projector can select azimuth as well as incidence within 15-50 degrees.
            radial=np.hypot(kx,ky)
            feasible=(radial>=np.sin(np.deg2rad(15)))&(radial<=np.sin(np.deg2rad(50)))
            if not trials:
                iy,ix=np.unravel_index(np.where(feasible,power,-1).argmax(),power.shape)
            bin_radius=np.sin(np.deg2rad(3))
            fixed=np.hypot(kx+.5,ky)<bin_radius
            adaptive=np.hypot(kx-kx[iy,ix],ky-ky[iy,ix])<bin_radius
            best=np.unravel_index(np.where(feasible,power,-1).argmax(),power.shape)
            per_lens=np.hypot(kx-kx[best],ky-ky[best])<bin_radius
            visible=[]
            for wave in [.45,.532,.63]:
                aw,ux,uy=channels(height,side,wave)
                # Normal-incidence scalar radiative fraction; high-angle flux
                # and multiple scattering need vector validation.
                norm=np.hypot(ux,uy)
                pw=.96**2*abs(aw)**2
                total=pw[norm<1].sum()
                visible.append(dict(wave_um=wave,transmission_proxy=float(total),
                    haze_proxy=float(pw[(norm<1)&(norm>np.sin(np.deg2rad(2.5)))].sum()/total)))
            asset=f"interface-{d}-{vol}-{seed}.npz"
            np.savez_compressed(out/asset,centers_um=xy,radii_um=r,height_um=height)
            trials.append(dict(seed=seed,structure=asset,coverage=float(np.pi*sum(r*r)/side**2),
                fixed30=float(power[fixed].sum()),training_setting=float(power[adaptive].sum()),
                per_lens=float(power[per_lens].sum()),visible=visible,
                calibrated_input_sines=[float(-kx[best]),float(-ky[best])]))
        records.append(dict(diameter_um=d,wet_volume_fraction=vol,trials=trials,
                            seconds=time.perf_counter()-start))
    records.sort(key=lambda r:min(t["per_lens"] for t in r["trials"]),reverse=True)
    (out/"interfacial.json").write_text(json.dumps(dict(config=cfg,candidates=records),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--card",type=Path,default=Path("experiments/interfacial-discovery.json"))
    args=parser.parse_args()
    study(args.directory,json.loads(args.card.read_text()))
