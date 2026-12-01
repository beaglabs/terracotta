"""Published-thickness cholesteric sensitivity: freeze free-boundary textures at two arrest times."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .collective import directors
from .vector_film import solve
from .aperture import capture
from .architecture_study import SEEDS, write
from .architectures import WAVES, PUPIL_SINE


def study(out):
    rows=[]
    width,height,dx=4.,10.,.035
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            for steps in ([240,960] if seed in SEEDS[:3] else [240]):
                d=directors(seed,width,height,dx,.525/1.55,steps)
                name=f'thick-cholesteric-{seed}-{steps}'
                np.savez_compressed(out/(name+'.npz'),directors=d.astype('float32'),width_um=width,height_um=height)
                eps=1.49**2*np.eye(3)+(1.61**2-1.49**2)*d[...,None]*d[...,None,:]
                for h in ([15,25,35] if seed==31 and steps==240 else [25]):
                    for wave,angle in [(w,0) for w in WAVES]+[(.532,30)]:
                        u,r,t,error=solve(eps,width,height,wave,angle,h)
                        pr=(abs(r)**2).sum((1,2))/2
                        pt=(abs(t)**2).sum((1,2))/2
                        gram=np.einsum('n,nji,njk->ik',capture(u,reflection=True),r.conj(),r)
                        np.savez_compressed(out/f'{name}-{h}-{wave}-{angle}.npz',u=u,reflection=r,transmission=t)
                        rows.append(dict(seed=seed,steps=steps,grid=h,wave=wave,angle=angle,
                            transmission=float(pt.sum()),haze=float(pt[abs(u)>np.sin(np.deg2rad(2.5))].sum()/pt.sum()) if angle==0 else None,
                            reflection_pupil=float(gram.trace().real/2),best_reflection=float(np.linalg.eigvalsh(gram)[-1]),
                            central_reflection=float(pr[abs(u)<PUPIL_SINE].sum()),
                            trans_pupil=float(pt@capture(u)),energy_error=error))
    write(out/'thickness.json',rows)


if __name__=='__main__':
    import sys
    study(Path(sys.argv[1]))
