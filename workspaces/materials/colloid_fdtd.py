"""Independent 3D time-domain checks on the native S4 platelet and ellipsoid cells."""
import subprocess
import numpy as np
from .architectures import SHAPES,assemble
from .validate_transparency import spectrum
from .solver_build import ROOT,sphere_build,digest
from .architecture_study import write


def study(out):
    from .validate_transparency import project_flux
    exe=ROOT/'build/tools/sphere_fdtd'
    info=sphere_build(exe)
    rows=[]
    side=2.4
    for n in (48,64):
        bare=[spectrum(exe,n,side,p,[],[])[0].sum() for p in (0,1)]
        for family in ('platelet','ellipsoid'):
            xy,frames=assemble(family,side,31)
            cov=(frames*np.square(SHAPES[family]))@frames.transpose(0,2,1)
            inv=np.linalg.inv(cov)
            heights=np.sqrt(cov[:,2,2])
            data=np.c_[xy,heights,inv[:,0,0],inv[:,1,1],inv[:,2,2],inv[:,0,1],inv[:,0,2],inv[:,1,2]]
            for host in (1.,1.45):
                for p in (0,1):
                    header=f'{n} {side} .532 1.46 0 0 {p} {len(xy)} {host} {2*heights.max()}'
                    txt='\n'.join([header,*[' '.join(map(str,row)) for row in data]])+'\n'
                    raw=subprocess.check_output([exe,'--through-ellipsoids'],input=txt.encode())
                    flux,k=project_flux(raw,n,side)
                    power=.96**2*flux/bare[p]
                    rows.append(dict(family=family,seed=31,host=host,grid=n,pol=p,T=float(power.sum()),
                        haze=float(power[k>np.sin(np.deg2rad(2.5))].sum()/power.sum())))
                    np.savez_compressed(out/f'3d-fdtd-{family}-{host}-{n}-{p}.npz',power=power,
                        detector=np.frombuffer(raw,dtype=np.complex128).reshape(2,n,n),side_um=side)
    write(out/'colloid-fdtd.json',dict(solver=info,source_sha256=digest(__file__),rows=rows))


if __name__=='__main__':
    from pathlib import Path
    import sys
    study(Path(sys.argv[1]))
