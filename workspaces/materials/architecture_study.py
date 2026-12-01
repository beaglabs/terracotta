"""Compare emergent films and record provenance. Run via twin.py architecture-discovery."""
import json
import platform
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from .architectures import SHAPES, WAVES, PUPIL_SINE, assemble, bounds, screen, transfer
from .collective import copolymer, directors, dielectric, columns, fdfd
from .discovery import modal
from .solver_build import ROOT, build, digest, sphere_build

SEEDS=(31,53,79,101,137,173)
BASE=ROOT/'experiments/baselines/spherical-silica'


def write(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def particle_runs(out):
    rows=[]
    for family in SHAPES:
        for side in (16.,32.):
            for seed in SEEDS:
                xy,frames=assemble(family,side,seed)
                for n in ([round(side*8),round(side*16)] if seed==31 else [round(side*16)]):
                    samples=[]
                    for wave in WAVES:
                        row,fields=screen(family,side,n,xy,frames,seed,wave)
                        samples.append(row)
                        if wave==.532:
                            u,v,amp,powers=fields
                            if seed==31 or side==32:
                                name=f'{family}-{side:g}-{seed}-{n}.npz'
                                # Complex amplitudes retain both linear polarization channels.
                                np.savez_compressed(out/name,xy_um=xy,rotation_matrices=frames,
                                    wavelength_um=wave,side_um=side,jones_fft=amp.astype('complex64'))
                            otf=transfer(*fields)
                    green=samples[1]
                    channels=np.array(green['pupil_channels'])
                    rows.append(dict(family=family,seed=seed,width=side,grid=n,
                        transmission=min(s['transmission'] for s in samples),
                        haze=max(s['haze'] for s in samples),fixed=green['fixed'],
                        calibrated=float(channels.max()),green_channels=channels.tolist(),
                        orientational_order=float(np.linalg.eigvalsh((3*frames[:,:,0].T@frames[:,:,0]/len(frames)-np.eye(3))/2)[-1]),
                        transfer=otf,spectral=samples))
    return rows


def chiral_runs(out):
    rows=[]
    for family,nbar,dn,pitch in [('cholesteric',1.55,.12,.525/1.55),
                                  ('cellulose',1.56,.05,.35)]:
        height=1.40
        for width in (4.,8.):
            for seed in SEEDS:
                for dx in ([.050,.035] if seed==31 else [.035]):
                    d=directors(seed,width,height,dx,pitch)
                    eps=dielectric(d,nbar-dn/2,nbar+dn/2)
                    samples=[]
                    for wave in WAVES:
                        r,t=columns(eps,height,wave)
                        nx=len(r)
                        u=np.fft.fftfreq(nx)*nx*wave/width
                        rf=np.fft.fft(r,axis=0)/nx
                        tf=np.fft.fft(t,axis=0)/nx
                        pt=1.5*.96*(abs(tf)**2).sum((1,2))/2
                        total=pt[abs(u)<1].sum()
                        haze=pt[(abs(u)>np.sin(np.deg2rad(2.5)))&(abs(u)<1)].sum()/total
                        use=abs(u)<PUPIL_SINE
                        pr=(abs(rf)**2).sum((1,2))/2
                        samples.append(dict(wave=wave,transmission=float(total),haze=float(haze),
                            reflected_pupil=float(pr[use].sum())))
                        if wave==.532:
                            # Optimize one incident Jones vector at equal total power.
                            gram=np.einsum('xji,xjk->ik',rf[use].conj(),rf[use])
                            circ=np.array([1,1j])/np.sqrt(2)
                            cp=[float(abs(rf[use]@e).ravel().dot(abs(rf[use]@e).ravel())) for e in (circ,circ.conj())]
                            best=float(np.linalg.eigvalsh(gram)[-1])
                            f=np.array([0.,1.,3.,5.,10.])
                            angles=np.degrees(np.arcsin(u[use]))
                            otf=np.exp(-2j*np.pi*f[:,None]*angles)@pr[use]/pr[use].sum()
                            defect=float(np.max(abs(np.einsum('xji,xjk->xik',r.conj(),r)+
                                1.5*np.einsum('xji,xjk->xik',t.conj(),t)-np.eye(2))))
                            np.savez_compressed(out/f'{family}-{width:g}-{seed}-{dx}.npz',
                                directors=d.astype('float32'),eps_transverse=eps.astype('float32'),
                                width_um=width,height_um=height,wavelength_um=wave,
                                reflected_jones=rf,transmitted_jones=tf,u=u)
                            checks=[]
                            if seed==31:
                                for refine in (4,8,16):
                                    ra,ta=fdfd(eps[:,nx//2],height,wave,refine)
                                    checks.append(dict(refinement=refine,max_complex_error=float(max(
                                        abs(ra-r[nx//2]).max(),abs(ta-t[nx//2]).max()))))
                    rows.append(dict(family=family,width=width,seed=seed,grid=dx,
                        transmission=min(s['transmission'] for s in samples),haze=max(s['haze'] for s in samples),
                        fixed=samples[1]['reflected_pupil'],calibrated=best,circular=cp,
                        otf_real=otf.real.tolist(),otf_imag=otf.imag.tolist(),column_energy_error=defect,
                        maxwell_column_check=checks,spectral=samples))
    return rows


def polymer_runs(out,exe):
    rows=[]
    for width in (3.2,6.4):
        for seed in SEEDS:
            for h in ([11,19,27] if seed==31 else [19]):
                height=.72
                phi=copolymer(seed,width,height,.0225)
                fill=(phi>0).astype(float)
                results=[]
                for wave,angle in [(w,0) for w in WAVES]+[(.532,a) for a in (20,25,30,35)]:
                    channels=[]
                    for pol in ('TE','TM'):
                        u,p,amp,res,r,ra=modal(fill,height,width,wave,angle,pol,h,
                            indices=(1.46,1.59),return_reflection=True)
                        keep=abs(u)<PUPIL_SINE
                        channels.append(dict(total=float(p.sum()),haze=float(p[abs(u)>np.sin(np.deg2rad(2.5))].sum()/p.sum()),
                            pupil=float(p[keep].sum()),reflection=float(r.sum()),energy_error=float(res)))
                        if angle==30 and (seed==31 or h==19):
                            np.savez_compressed(out/f'bcp-{width}-{seed}-{h}-{pol}.npz',order_sine=u,
                                transmitted_power=p,reflection_power=r,transmitted_amplitude=amp,
                                reflected_amplitude=ra,material_mask=fill,width_um=width,height_um=height)
                    results.append(channels)
                native=None
                if seed==31 and h==27:
                    data=[f'.532 {width} 0 {height} 1.59 1.46 0 1.5 {2*h+1} {len(fill)} {fill.shape[1]}',
                          *[''.join(row.astype(int).astype(str)) for row in fill],'30']
                    raw=subprocess.check_output([exe,'--composite'],input='\n'.join(data)+'\n',text=True)
                    ar=np.array([line.split(',') for line in raw.splitlines()],float)
                    u=.5+ar[:,1]*.532/width
                    a=np.sqrt(np.maximum(1-u*u,0))
                    g=np.sqrt(np.maximum(2.25-u*u,0))
                    power=ar[:,2]*4*a*g/np.maximum((a+g)**2,1e-20)
                    reference=np.load(out/f'bcp-{width}-{seed}-{h}-TE.npz')
                    idx=ar[:,1].astype(int)+h
                    native=dict(energy_error=float(abs(1-ar[:,2:].sum())),
                                max_transmitted_order_error=float(abs(power-reference['transmitted_power'][idx]).max()),
                                max_reflected_order_error=float(abs(ar[:,3]-reference['reflection_power'][idx]).max()))
                vals=np.array([[p['pupil'] for p in pair] for pair in results[3:]])
                rows.append(dict(family='bottlebrush',width=width,seed=seed,grid=h,
                    transmission=min(np.mean([p['total'] for p in pair]) for pair in results[:3]),
                    haze=max(np.mean([p['haze'] for p in pair]) for pair in results[:3]),
                    fixed=float(vals[2].mean()),calibrated=float(vals.max()),green_channels=vals.tolist(),
                    spectral=results,native=native))
    return rows


def run(parent,s4,archive,blas):
    parent.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='architecture-',dir=parent))
    print(out,flush=True)
    write(out/'analytical.json',bounds())
    sphere=sphere_build(ROOT/'build/tools/sphere_fdtd')
    driver=ROOT/'workspaces/s4/flat_grating.cpp'
    solver=build(driver,ROOT/'build/tools/s4/composite',['-O2','-std=c++11','-I'+str(s4/'S4'),
                 str(archive),str(blas)],[s4/'S4/S4.h',archive,blas])
    record=dict(python=sys.version,python_executable=sys.executable,python_sha256=digest(sys.executable),
        numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),sphere=sphere,s4=solver,
        s4_reference_revision='7fd00a231610bff51f5c7de5f723e3956eab7453 (repository pin; archive identified by hash)',
        sources={str(p.relative_to(ROOT)):digest(p) for p in [*Path(__file__).parent.glob('*.py'),driver,
            ROOT/'workspaces/s4/te_reference.py',ROOT/'twin.py']},
        numerical_libraries={str(p):digest(p) for package in [np,scipy] for p in Path(package.__file__).parent.rglob('*')
                             if p.suffix in ('.so','.dylib','.pyd')},
        citations='workspaces/materials/ARCHITECTURES.md',
        pupil_geometry=dict(diameter_mm=3,relief_mm=14,footprint_mm=5,front_radius_mm=80),
        thresholds=dict(min_transmission=.85,max_haze=.03,min_useful=.05,
                        stretch_max_haze=.01,stretch_min_useful=.20),
        baseline_files={p.name:digest(p) for p in BASE.glob('*') if p.is_file()},
        baseline_directory=str(BASE),seeds=SEEDS,wavelengths_um=WAVES)
    write(out/'manifest.json',record)
    with threadpool_limits(limits=1):
        for name,fn in [('particles',particle_runs),('chiral',chiral_runs),('polymer',lambda p:polymer_runs(p,solver['executable']))]:
            rows=fn(out)
            write(out/(name+'.json'),rows)
            print(name,len(rows),flush=True)
    from .vector_study import vector_study
    from .thickness_study import study as thickness
    from .domain_study import study as wide
    from .image_transfer import study as transfer_study
    from .baseline_replay import replay
    from .architecture_report import summarize
    from .projector_study import study as projector
    from .colloid_vector import study as colloids
    from .colloid_fdtd import study as colloid_fdtd
    colloids(out,s4,archive,blas)
    colloid_fdtd(out)
    from .refine_chiral import study as refine
    for stage in (vector_study, thickness, wide, refine, transfer_study, replay, projector, summarize):
        stage(out)
        print(stage.__module__, flush=True)
    from .architecture_validation import validate as audit
    audit(out)
    from .architecture_plot import plot
    plot(out)
    record['artifact_sha256']={p.name:digest(p) for p in sorted(out.iterdir()) if p.name!='manifest.json'}
    write(out/'manifest.json',record)
    return out
