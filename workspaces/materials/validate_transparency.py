"""Vector normal-incidence scene transmission and haze on one generated lens patch."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
from .discovery import silica
from .solver_build import sphere_build


def spectrum(binary,n,side,pol,xy,radii):
    settings=f"{n} {side} .532 {silica(.532)} 0 0 {pol} {len(radii)}"
    text="\n".join([settings,*[f"{x} {y} {r}" for (x,y),r in zip(xy,radii)]])+"\n"
    raw=subprocess.check_output([binary,"--through"],input=text.encode())
    return project_flux(raw,n,side)


def project_flux(raw,n,side):
    ex,ey=np.fft.fft2(np.frombuffer(raw,dtype=np.complex128).reshape(2,n,n))
    m=np.fft.fftfreq(n)
    ex*=np.exp(-1j*np.pi*m)
    ey*=np.exp(-1j*np.pi*m[:,None])
    ux,uy=np.meshgrid(m*n*.532/side,m*n*.532/side)
    transverse=np.hypot(ux,uy)
    q=np.sqrt(np.maximum(2.25-transverse**2,0))
    air=np.sqrt(np.maximum(1-transverse**2,0))
    # s and p tangential field components and their rear-interface admittances.
    safe=np.where(transverse>0,transverse,1)
    es=(-uy*ex+ux*ey)/safe
    ep=(ux*ex+uy*ey)/safe
    es[0,0],ep[0,0]=ey[0,0],ex[0,0]
    ts=4*q*air/np.maximum((q+air)**2,1e-14)
    tp=4*2.25*q*air/np.maximum((2.25*air+q)**2,1e-14)
    flux=q*ts*abs(es)**2 + 2.25/np.maximum(q,1e-12)*tp*abs(ep)**2
    return flux,transverse


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--binary",type=Path,required=True)
    parser.add_argument("--grid",type=int,default=112)
    args=parser.parse_args()
    out=args.directory
    provenance = sphere_build(args.binary)
    model=json.loads((out/"interfacial.json").read_text())
    n,side=args.grid,model["config"]["side_um"]
    bare=[spectrum(args.binary,n,side,p,[],[])[0].sum() for p in [0,1]]
    path=out/"transparency-fdtd.json"
    results=[r for r in json.loads(path.read_text()) if r["grid"]!=n] if path.exists() else []
    for c in model["candidates"]:
        if (c["diameter_um"],c["wet_volume_fraction"]) not in [(.99,.006),(.73,.003),(.99,.003)]:
            continue
        trial=c["trials"][-1]
        s=np.load(out/trial["structure"])
        mean=0
        for pol in [0,1]:
            flux,k=spectrum(args.binary,n,side,pol,s["centers_um"],s["radii_um"])
            mean+=.5*.96**2*flux/bare[pol]
        results.append(dict(solver_build=provenance,diameter_um=c["diameter_um"],loading=c["wet_volume_fraction"],seed=trial["seed"],
            grid=n, green_transmission=float(mean.sum()),green_haze_proxy=float(mean[k>np.sin(np.deg2rad(2.5))].sum()/mean.sum())))
        path.write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
