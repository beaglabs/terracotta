"""Native S4 3D cross-check of randomly oriented ellipsoids with exact ellipse slices."""
from pathlib import Path
import io
import json
import subprocess
import numpy as np
from .architecture_study import write
from .architectures import assemble,SHAPES
from .solver_build import ROOT,build,digest
from .aperture import capture


def slices(xy,frames,axes,side,nz):
    covariance=(frames*np.square(axes))@frames.transpose(0,2,1)
    zz=covariance[:,2,2]
    half=np.sqrt(zz)
    height=2*max(half)
    conditional=covariance[:,:2,:2]-covariance[:,:2,2,None]*covariance[:,None,2,:2]/zz[:,None,None]
    values,basis=np.linalg.eigh(conditional)
    radii=np.sqrt(values[:,::-1])
    orient=np.arctan2(basis[:,1,-1],basis[:,0,-1])/(2*np.pi)
    rows=[]
    for z in height*(1-(np.arange(nz)+.5)/nz):
        offset=z-half
        scale=1-offset**2/zz
        centers=(xy+covariance[:,:2,2]*offset[:,None]/zz[:,None])%side-side/2
        es=[[*centers[i],*(radii[i]*np.sqrt(scale[i])),orient[i]] for i in np.flatnonzero(scale>0)]
        rows+= [str(len(es)),*[' '.join(map(str,e)) for e in es]]
    return height,rows


def study(out,s4,archive,blas):
    driver=ROOT/'workspaces/s4/colloid.cpp'
    info=build(driver,ROOT/'build/tools/s4/colloid',['-O2','-std=c++11','-I'+str(s4/'S4'),str(archive),str(blas)],
               [s4/'S4/S4.h',archive,blas])
    rows=[]
    # A homogeneous film gives an independent analytic phase-sensitive interference control.
    cases=[('uniform',31,2.4,49,12,1.46,1.46)]
    for family in ('platelet','ellipsoid'):
        cases += [(family,seed,2.4,basis,16,host,1.46) for seed in (31,53,79)
                  for basis in ((49,81,113) if seed==31 else (81,)) for host in (1.,1.45)]
    for family,seed,side,basis,nz,host,particle in cases:
        if family=='uniform':
            height=.23
            strips=['0']*nz
        else:
            xy,frames=assemble(family,side,seed)
            height,strips=slices(xy,frames,SHAPES[family],side,nz)
        tag=f'3d-{family}-{seed}-{host}-{basis}'
        txt='\n'.join([f'{side} {height} {host} {particle} .532 {basis} {nz}',*strips,'0','30'])+'\n'
        (out/(tag+'.s4')).write_text(txt)
        raw=subprocess.check_output([info['executable']],input=txt,text=True)
        ar=np.loadtxt(io.StringIO(raw))
        np.savez_compressed(out/(tag+'.npz'),angle_pol_m_n_T_R=ar)
        for angle in (0,30):
            for pol in (0,1):
                p=ar[(ar[:,0]==angle)&(ar[:,1]==pol)]
                u=np.sin(np.deg2rad(angle))+p[:,2]*.532/side
                v=p[:,3]*.532/side
                s=u*u+v*v
                a=np.sqrt(np.maximum(1-s,0))
                g=np.sqrt(np.maximum(2.25-s,0))
                # S4 returns total order flux. Carry both rear-polarization limits.
                te=4*a*g/np.maximum((a+g)**2,1e-18)
                tm=4*2.25*a*g/np.maximum((2.25*a+g)**2,1e-18)
                err=abs(1-p[:,4:].sum())
                valid=bool(err<.002 and p[:,4:].min()>-1e-6)
                lower=p[:,4]*np.minimum(te,tm)
                upper=p[:,4]*np.maximum(te,tm)
                row=dict(family=family,seed=seed,width=side,basis=basis,host=host,angle=angle,pol=pol,
                    energy_error=float(err),valid=valid,T_bounds=[float(lower.sum()),float(upper.sum())],
                    pupil_bounds=[float(lower@capture(u,v)),float(upper@capture(u,v))])
                if not valid:
                    row['T_bounds']=None
                    row['pupil_bounds']=None
                if family=='uniform' and angle==0:
                    phase=np.exp(4j*np.pi*host*height/.532)
                    r1=(1-host)/(1+host)
                    r2=(host-1.5)/(host+1.5)
                    rr=abs((r1+r2*phase)/(1+r1*r2*phase))**2
                    row['analytic_reflection_error']=float(abs(p[:,5].sum()-rr))
                rows.append(row)
    write(out/'colloid-vector.json',dict(solver=info,source_sha256=digest(Path(__file__)),rows=rows))


if __name__=='__main__':
    import sys
    study(*map(Path,sys.argv[1:]))
