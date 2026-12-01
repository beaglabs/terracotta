"""Resolve scattering near the haze cutoff and test intermediate film thickness."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .architecture_study import SEEDS,write
from .collective import directors
from .vector_film import solve
from .architectures import WAVES
from .aperture import capture


def study(out):
    rows=[]
    with threadpool_limits(limits=1):
        for width,height,seeds,hs in [(16.,1.4,SEEDS[:3],[43]),(16.,3.5,SEEDS,[43]),
                                      (16.,3.5,SEEDS[:1],[59]),(32.,3.5,SEEDS[:1],[79])]:
            for seed in seeds:
                dx=.035
                d=directors(seed,width,height,dx,.525/1.55)
                name=f'wide-{width:g}-{height:g}-{seed}'
                np.savez_compressed(out/(name+'.npz'),directors=d.astype('float32'),
                                    width_um=width,height_um=height)
                eps=1.49**2*np.eye(3)+(1.61**2-1.49**2)*d[...,None]*d[...,None,:]
                for h in hs:
                    for wave in WAVES:
                        u,r,t,err=solve(eps,width,height,wave,0,h)
                        np.savez_compressed(out/f'{name}-{h}-{wave}.npz',u=u,reflection=r,transmission=t)
                        pt=(abs(t)**2).sum((1,2))/2
                        data=dict(width=width,height=height,seed=seed,h=h,wave=wave,energy_error=err,
                            transmission=float(pt.sum()),haze=float(pt[abs(u)>np.sin(np.deg2rad(2.5))].sum()/pt.sum()))
                        for footprint in (2.,5.):
                            w=capture(u,reflection=True,footprint_mm=footprint)
                            g=np.einsum('n,nji,njk->ik',w,r.conj(),r)
                            data[f'fixed_{footprint:g}mm']=float(g.trace().real/2)
                            data[f'joint_{footprint:g}mm']=float(np.linalg.eigvalsh(g)[-1])
                        rows.append(data)
                    write(out/'wide.json',rows)


if __name__=='__main__':
    import sys
    study(Path(sys.argv[1]))
