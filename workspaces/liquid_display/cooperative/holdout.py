"""Bounded whole-image tests and critical response uncertainty."""
from pathlib import Path
import argparse
import json
import numpy as np
from .run import Film
from ..memory.run import targets

def run(out):
    film=Film(.01,.1)
    other=Film(.01,.25,79,7e-6,2e-11)
    rng=np.random.default_rng(19)
    rows=[]
    maps={}
    for name,desired in targets().items():
        target=desired.astype(float)*1e-9
        def cost(w):
            return float(np.linalg.norm(w-target)/np.linalg.norm(target))
        cmd=np.r_[np.full(256,.7),rng.uniform(-np.pi,np.pi,256)]
        best=cost(film.responses(cmd)[1])
        for _ in range(24):
            proposal=cmd+rng.normal(0,.2,len(cmd))
            proposal[:256]=np.clip(proposal[:256],0,1)
            score=cost(film.responses(proposal)[1])
            if score<best:
                cmd,best=proposal,score
        image=film.responses(cmd)[1]
        maps[name]=image
        rows.append(dict(target=name,error=best,transferred_error=cost(other.responses(cmd)[1]),
                         pupil_W=image.sum()))
    scan=[]
    for clock in (100,1000,10000):
        for D in (1e-13,5e-12,1e-10):
            for period in (.5,2,10):
                q=2*np.pi/(period*1e-6)
                r=clock*.1+1e-10*(q*q+film.z**2)
                g=clock*.1/r*(1+np.expm1(-.005*r)/(.005*r))
                scan.append(dict(clock_per_K_s=clock,D=D,pitch_um=period,write_transfer=g,
                                 population_hold_fraction=np.exp(-.05*D*q*q)))
    np.savez_compressed(out/'holdouts.npz',**maps)
    (out/'holdouts.json').write_text(json.dumps(dict(images=rows,sensitivity=scan),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    run(p.parse_args().output)
