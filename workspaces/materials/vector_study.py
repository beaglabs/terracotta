"""Independent vector evaluation of the emergent chiral films and polymer cross-check."""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .vector_film import solve
from .aperture import capture
from .architecture_study import SEEDS, write
from .architectures import WAVES


def vector_study(out):
    rows=[]
    with threadpool_limits(limits=1):
        for family,nbar,dn in [('cholesteric',1.55,.12),('cellulose',1.56,.05)]:
            for width in (4.,8.):
                for seed in SEEDS:
                    for h in ([15,25,35] if seed==31 else [25]):
                        file=out/f'{family}-{width:g}-{seed}-0.035.npz'
                        d=np.load(file)['directors'].astype(float)
                        no,ne=nbar-dn/2,nbar+dn/2
                        eps=no**2*np.eye(3)+(ne**2-no**2)*d[...,None]*d[...,None,:]
                        measurements=[]
                        for wave,angle in [(w,0) for w in WAVES]+[(.532,a) for a in (20,25,30,35)]+(
                                [(.532,a) for a in (-1.,1.,29.,31.)] if seed==31 and h==25 else []):
                            u,r,t,err=solve(eps,width,1.4,wave,angle,h)
                            pt=(abs(t)**2).sum((1,2))/2
                            pr=(abs(r)**2).sum((1,2))/2
                            if wave==.532 and h==25:
                                np.savez_compressed(out/f'vector-{family}-{width:g}-{seed}-{angle:g}.npz',
                                    u=u,reflection=r,transmission=t,wavelength_um=wave,incidence_deg=angle)
                            def gram(s,ref):
                                return np.einsum('n,nji,njk->ik',capture(u,reflection=ref),s.conj(),s)
                            gt,gr=gram(t,False),gram(r,True)
                            measurements.append(dict(wave=wave,angle=angle,transmission=float(pt.sum()),
                                haze=float(pt[(abs(u)>np.sin(np.deg2rad(2.5)))].sum()/pt.sum()) if angle==0 else None,
                                trans_pupil=float(gt.trace().real/2),reflect_pupil=float(gr.trace().real/2),
                                best_trans=float(np.linalg.eigvalsh(gt)[-1]),best_reflect=float(np.linalg.eigvalsh(gr)[-1]),
                                energy_error=err))
                        rows.append(dict(family=family,width=width,grid=h,seed=seed,samples=measurements))
        checks=[]
        for width in (3.2,6.4):
            TE=np.load(out/f'bcp-{width}-31-27-TE.npz')
            fill=TE['material_mask']
            eps=(1.46**2+(1.59**2-1.46**2)*fill)[...,None,None]*np.eye(3)
            u,r,t,err=solve(eps,width,.72,.532,30,27)
            for pol,j in [('TE',1),('TM',0)]:
                ref=np.load(out/f'bcp-{width}-31-27-{pol}.npz')
                checks.append(dict(width=width,pol=pol,max_transmitted_order_error=float(abs(
                    abs(t[:,j,j])**2-ref['transmitted_power']).max()),
                    max_reflected_order_error=float(abs(abs(r[:,j,j])**2-ref['reflection_power']).max()),energy_error=err))
    write(out/'vector.json',rows)
    write(out/'vector-checks.json',checks)


if __name__=='__main__':
    import sys
    vector_study(Path(sys.argv[1]))
