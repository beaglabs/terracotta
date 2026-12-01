"""Convergence, candidate ordering and nonnegative image feasibility."""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits
from .modes import lens_grid,ray_operator,rim_field,target,mrank
from .optics import pupil_mtf
from workspaces.materials.solver_build import ROOT,digest


def run(out):
    def write(name,data):
        (out/f'{name}.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    liquids=json.loads((out/'liquids.json').read_text())
    ranked=[]
    for name,row in liquids.items():
        nominal,fine,*uncertain=row['trials']
        bounds=[t['snapshots'][-1] for t in [nominal,*uncertain]]
        limit=min(t['area_within_10pct'] for t in bounds)
        opt=row['optical']
        ranked.append(dict(name=name,bench_priority=0 if row['candidate']['emission']=='EL' else limit,
            coating_T=opt['T'],isolated_particle_haze_upper=opt['haze'],
            min_24h_length_within_10pct=limit,
            grid_mean_diff_um=fine['snapshots'][-1]['mean_um']-nominal['snapshots'][-1]['mean_um'],
            grid_uniformity_diff=fine['snapshots'][-1]['area_within_10pct']-nominal['snapshots'][-1]['area_within_10pct'],
            min_24h_mass=min(t['mass_remaining'] for t in bounds),screen_candidates_are_fluids=True,
            virtual_image_demonstrated=False))
    write('candidate-ranking',sorted(ranked,key=lambda v:v['bench_priority'],reverse=True))
    # Try independent on-lens intensities with positivity and a finite source limiter.
    # In the real rim case impose small-signal intensity bounds at every field sample.
    n=16
    y=target(n)
    eye=np.zeros(2)
    A=ray_operator(n,15,np.inf,eye,[0,0],samples=193)
    I=ray_operator(n,15,np.inf,eye,[0,0],beam=True,samples=193)
    E=rim_field(lens_grid(n,15,eye),24)[:,0]
    # Guarantees 0 <= local intensity <= 1 with a 0.5 uniform bias.
    E=E/(2*abs(E).sum(1).max())
    actual=A@E
    cases=[('rim_bias',actual,.5*A.sum(1),-1,1),
           ('perfect_surface_pixels',A,np.zeros(n*n),0,1),
           ('required_light_field',I,np.zeros(n*n),0,1)]
    metrics=[]
    for label,M,bias,lo,hi in cases:
        P=lsq_linear(M,y-bias,bounds=(lo,hi),lsmr_tol='auto').x
        image=M@P+bias
        on=image[y==1].mean()
        off=image[y==0].mean()
        metrics.append(dict(architecture=label,on=float(on),off=float(off),
                            Michelson=float((on-off)/(on+off)),rmse=float(np.sqrt(np.mean((image-y)**2)))))
        np.savez_compressed(out/f'{label}-bounded.npz',output=image.reshape(n,n),target=y.reshape(n,n))
    # Compare sampling of the actual retinal operator as the pupil quadrature is refined.
    grids=[]
    for count in (49,97,193,385):
        B=ray_operator(n,15,np.inf,eye,[0,0],samples=count)@E
        grids.append(dict(pupil_rays=count,**mrank(B)))
    baselines={}
    for path in sorted((ROOT/'build/experiments/liquid-coating').glob('reflective-clc-*/manifest.json')):
        manifest=json.loads(path.read_text())
        missing=[p for p in manifest['outputs'] if not (path.parent/p).is_file()]
        mismatched=[p for p,v in manifest['outputs'].items() if (path.parent/p).is_file()
                    and digest(path.parent/p)!=v]
        baselines[path.parent.name]=dict(manifest=digest(path),verified=len(manifest['outputs'])-len(missing)-len(mismatched),
                                         missing=missing,mismatched=mismatched)
    write('audit',dict(nonnegative_reconstructions=metrics,pupil_convergence=grids,
                       reflective_controls=baselines))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    with threadpool_limits(limits=1):
        run(args.output)
