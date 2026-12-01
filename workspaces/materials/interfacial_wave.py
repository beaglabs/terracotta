"""Independent forward-only scalar split-step check on the same sphere coordinates."""
import argparse
import json
from pathlib import Path
import numpy as np
from .discovery import silica


def propagate(xy,radii,side,input_xy,n=96,nz=32,wave=.532):
    axis=(np.arange(n)+.5)*side/n
    k=np.fft.fftfreq(n,d=side/n)*wave
    ux,uy=np.meshgrid(k+input_xy[0],k+input_xy[1])
    kz=np.sqrt(1-ux**2-uy**2+0j)
    height=2*radii.max()
    dz=height/nz
    transfer=np.exp(2j*np.pi*dz*kz/wave)
    phase=2*np.pi*dz*(silica(wave)-1)/wave
    lower=np.full((n,n),np.inf)
    upper=np.full((n,n),-np.inf)
    for (x,y),r in zip(xy,radii):
        dx=(axis-x+side/2)%side-side/2
        dy=(axis-y+side/2)%side-side/2
        chord2=r**2-dx**2-dy[:,None]**2
        inside=chord2>0
        chord=np.sqrt(np.maximum(chord2,0))
        lower[inside]=np.minimum(lower[inside],(r-chord)[inside])
        upper[inside]=np.maximum(upper[inside],(r+chord)[inside])
    field=np.ones((n,n),complex)
    for z in (np.arange(nz)[::-1]+.5)*dz:
        field*=np.exp(1j*phase*((z>lower)&(z<upper)))
        field=np.fft.ifft2(transfer*np.fft.fft2(field))
    angular=np.fft.fft2(field)/field.size
    power=abs(angular)**2*kz.real/np.sqrt(1-np.dot(input_xy,input_xy))*.96**2
    return float(power[np.hypot(ux,uy)<=np.sin(np.deg2rad(3))].sum())


def validate(out):
    data=json.loads((out/"interfacial.json").read_text())
    for row in data["candidates"]:
        for t in row["trials"]:
            p=np.load(out/t["structure"])
            t["split_step_calibrated"]=[propagate(p["centers_um"],p["radii_um"],
                data["config"]["side_um"],t["calibrated_input_sines"],n,nz) for n,nz in [(64,16),(96,32)]]
    (out/"interfacial-validation.json").write_text(json.dumps(data,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    validate(parser.parse_args().directory)
