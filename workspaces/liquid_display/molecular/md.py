"""Reduced Lennard-Jones liquid MD. Structural analogue, viscosity time mapping."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.signal import correlate

def simulate(seed):
    rng=np.random.default_rng(seed)
    m=4
    L=m/.80**(1/3)
    pos=(np.indices((m,m,m)).reshape(3,-1).T+.05*rng.random((m**3,3)))*L/m
    vel=rng.normal(size=pos.shape)
    vel-=vel.mean(axis=0)
    i,j=np.triu_indices(len(pos),1)
    dt=.003
    def force(r):
        vec=r[i]-r[j]
        vec-=L*np.rint(vec/L)
        r2=(vec*vec).sum(axis=1)
        valid=r2<(L/2)**2
        d=vec[valid]
        inv=1/r2[valid]
        f=(24*inv**4*(2*inv**3-1))[:,None]*d
        a=np.stack([np.bincount(i[valid],fc,minlength=len(r))-np.bincount(j[valid],fc,minlength=len(r)) for fc in f.T],axis=1)
        return a,(d.T@f)
    acc,_=force(pos)
    samples=[]
    stress=[]
    for step in range(6500):
        vel+=.5*dt*acc
        pos+=dt*vel
        acc,virial=force(pos)
        vel+=.5*dt*acc
        if step<1500:
            vel*=np.sqrt(3*(len(pos)-1)/(vel*vel).sum())
        elif step%5==0:
            samples.append(pos.copy())
            pressure=(vel.T@vel+virial)/L**3
            stress.append(pressure[np.triu_indices(3,1)])
    traj=np.array(samples)
    lag=100
    diffusion=np.mean(np.sum((traj[lag:]-traj[:-lag])**2,axis=2))/(6*lag*5*dt)
    stress=np.array(stress)
    centered=stress-stress.mean(0)
    corr=np.mean([correlate(x,x,mode="full")[len(x)-1:]/np.arange(len(x),0,-1) for x in centered.T],axis=0)
    temperature=(vel*vel).sum()/(3*(len(pos)-1))
    eta=L**3/temperature*np.trapezoid(corr[:35],dx=5*dt)
    return dict(seed=seed,reduced_D=diffusion,reduced_viscosity=eta,reduced_temperature=temperature,
        # eta D sigma/(kT) is invariant under a change of time units.
        mapped_D_30k_m2_s=eta*diffusion/temperature*1.380649e-23*298.15/(29.19*.90e-9))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    out=p.parse_args().output
    rows=[simulate(s) for s in (31,53,79)]
    (out/'md.json').write_text(json.dumps(rows,indent=2))
    print(rows)
