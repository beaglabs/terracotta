"""Stochastic coarse-grained optical morphology with reversible director relaxation."""
import numpy as np
from scipy.ndimage import gaussian_filter


def maps(result,card,seed,columns=112):
    rng=np.random.default_rng(seed)
    h=result['heights']
    ny=h.shape[1]
    q=rng.normal(size=(ny,columns,2))
    q/=np.linalg.norm(q,axis=2)[...,None]
    density=np.ones((ny,columns))
    rows=[]
    # Dynamics on an illustrative 0.32 mm grid. This cannot resolve colloidal lattice order.
    for i,height in enumerate(h):
        equilibrium=card['equilibrium_order']
        shape=height[:,None]/h[0].mean()
        steps=[0,12,20,40][i]
        for _ in range(steps):
            target=gaussian_filter(q,(1.,1.,0),mode='reflect')
            q+=.18*(target-q)+rng.normal(0,.032,q.shape)
            fluct=rng.normal(0,.012,density.shape)
            density+=.16*(gaussian_filter(density,.75)-density)+fluct-fluct.mean()
        align=equilibrium*q
        # Keep concentration tied to nonvolatile solids under carrier evaporation.
        evaporation=card['evap_um_day']*[0,1,8,24][i]/24
        local=np.clip(density*(1+evaporation/np.maximum(height[:,None]*1e6,.1)),.25,8)
        scattering=(result['cluster'][i]**3)*local*shape
        rows.append((height[:,None]*np.ones((1,columns)),local,align,scattering))
    return [dict(thickness_m=h,relative_loading=d,nematic_Q=q,scatter_multiplier=s) for h,d,q,s in rows]
