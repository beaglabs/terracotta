"""Replay a frozen spherical silica specimen with the rebuilt solver."""
import numpy as np
from .architecture_report import BASE, read
from .architecture_study import write
from .validate_spheres import flux
from .validate_transparency import spectrum
from .solver_build import ROOT,digest,sphere_build


def replay(out):
    locked=read(BASE.with_suffix('.json'))['files']
    if {p.name:digest(p) for p in BASE.iterdir()}!=locked:
        raise ValueError("Frozen silica baseline differs from its inventory")
    exe=ROOT/'build/tools/sphere_fdtd'
    info=sphere_build(exe)
    data=np.load(BASE/'interface-0.73-0.003-79.npz')
    n,side=112,8.
    xy,r=data['centers_um'],data['radii_um']
    ref=next(x for x in read(BASE/'sphere-fdtd.json') if x['grid']==n and x['diameter_um']==.73)
    trans=next(x for x in read(BASE/'transparency-fdtd.json') if x['grid']==n and x['diameter_um']==.73)
    steer=0
    power=0
    for p in (0,1):
        steer+=.5*.96**2*flux(exe,n,ref['target_order'],p,xy,r,side)/flux(exe,n,[0,0],p,[],[],side)
        f,k=spectrum(exe,n,side,p,xy,r)
        bare,_=spectrum(exe,n,side,p,[],[])
        power+=.5*.96**2*f/bare.sum()
    delta=dict(steering=float(steer-ref['unpolarized']),total=float(power.sum()-trans['green_transmission']),
               haze=float(power[k>np.sin(np.deg2rad(2.5))].sum()/power.sum()-trans['green_haze_proxy']))
    write(out/'baseline-replay.json',dict(solver=info,grid=n,seed=79,diameter_um=.73,loading=.003,
        difference_from_frozen=delta,passes=max(map(abs,delta.values()))<1e-5))


if __name__=='__main__':
    from pathlib import Path
    import sys
    replay(Path(sys.argv[1]))
