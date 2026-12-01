"""Harmonic refinement on identical saved morphology near the haze gate."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .architecture_study import write
from .vector_film import solve
from .aperture import capture


def study(out):
    d=np.load(out/'wide-16-3.5-31.npz')['directors'].astype(float)
    eps=1.49**2*np.eye(3)+(1.61**2-1.49**2)*d[...,None]*d[...,None,:]
    rows=[]
    with threadpool_limits(limits=1):
        for h in (75,91):
            u,r,t,err=solve(eps,16.,3.5,.532,0,h)
            p=(abs(t)**2).sum((1,2))/2
            g=np.einsum('n,nji,njk->ik',capture(u,reflection=True),r.conj(),r)
            rows.append(dict(harmonics=h,seed=31,width=16.,height=3.5,wave=.532,
                transmission=float(p.sum()),haze=float(p[abs(u)>np.sin(np.deg2rad(2.5))].sum()/p.sum()),
                joint_5mm=float(np.linalg.eigvalsh(g)[-1]),energy_error=err))
    write(out/'harmonic-refinement.json',rows)


if __name__=='__main__':
    import sys
    study(Path(sys.argv[1]))
