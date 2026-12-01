"""Test single-lens and held-out coherent multi-angle projector weights at equal power."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .aperture import capture
from .architecture_study import SEEDS,write
from .vector_film import solve
from .solver_build import digest


def study(out):
    records=[]
    with threadpool_limits(limits=1):
        for family in ('cholesteric','cellulose','bottlebrush'):
            width=6.4 if family=='bottlebrush' else 8.
            h=25
            wave=.532
            offsets=np.arange(-h,h+1)
            sines=.5+offsets*wave/width
            orders=offsets[(sines>=np.sin(np.deg2rad(20)))&(sines<=np.sin(np.deg2rad(35)))]
            training=None
            for seed in SEEDS:
                if family=='bottlebrush':
                    data=np.load(out/f'bcp-{width}-{seed}-19-TE.npz')
                    eps=(1.46**2+(1.59**2-1.46**2)*data['material_mask'])[...,None,None]*np.eye(3)
                    height=.72
                else:
                    no,ne=(1.49,1.61) if family=='cholesteric' else (1.535,1.585)
                    d=np.load(out/f'{family}-8-{seed}-0.035.npz')['directors'].astype(float)
                    eps=no**2*np.eye(3)+(ne**2-no**2)*d[...,None]*d[...,None,:]
                    height=1.4
                u,r,t,err=solve(eps,width,height,wave,30,h,input_orders=orders)
                operator=(t*np.sqrt(capture(u))[:,None,None]).reshape(-1,t.shape[-1])
                gram=operator.conj().T@operator
                values,vecs=np.linalg.eigh(gram)
                best=vecs[:,-1]
                # Fixed equal-amplitude illumination with only phase control.
                phase=np.exp(1j*np.angle(best))/np.sqrt(len(best))
                for _ in range(30):
                    phase=np.exp(1j*np.angle(gram@phase))/np.sqrt(len(best))
                if training is None:
                    training=phase.copy()
                def power(w):
                    return float(np.vdot(w,gram@w).real)
                name=f'projector-{family}-{seed}.npz'
                np.savez_compressed(out/name,operator=operator,incident_order=orders,
                    output_u=u,optimized_complex=best,optimized_phase_only=phase)
                records.append(dict(family=family,seed=seed,angles_deg=np.degrees(np.arcsin(.5+orders*wave/width)).tolist(),
                    strongest_single_linear=float(np.diag(gram).real.max()),complex_optimum=float(values[-1]),
                    phase_only=power(phase),transferred_phase=power(training),channel_power_eigenvalues=values[::-1].tolist(),
                    energy_error=err))
    write(out/'projector.json',dict(solver_sha256=digest(Path(__file__).with_name('vector_film.py')),
        projector_sha256=digest(Path(__file__)),trials=records))


if __name__=='__main__':
    import sys
    study(Path(sys.argv[1]))
