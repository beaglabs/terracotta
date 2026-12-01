"""Execute the closed-loop active-liquid experiment and save a reproducible run."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from threadpoolctl import threadpool_limits

from .calibration import trial as calibration_trial
from .controller import glyph, run_loop, score
from .hardware import BOARDS, load_budget
from .plant import FILMS, Plant, rms, with_formulation
from .rank import NOISE, convergence, ideal_blur, lifted, measure, rank_trial, target_sweep
from .wavefront import trial as wavefront_trial
from ..modes import lens_grid, mrank, ray_operator, rim_field
from ..optics import optical, wave_limits
from workspaces.materials.solver_build import ROOT, digest, python_receipt

HERE = Path(__file__).resolve().parent


def write(out, name, data):
    (out/f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def formulation_sweep():
    base = json.loads((HERE.parent/'candidates.json').read_text())
    card = base['common'] | base['candidates']['inp_viscous_carrier']
    reference = optical(card,8)['green_generated_mW']
    runs = []
    for film in FILMS[1:]:
        for viscosity, thickness, loading in ((12,6,.001),(25,8,.001),(45,8,.002),(90,10,.002)):
            design = with_formulation(film,viscosity,thickness,loading)
            opt = optical(card | dict(volume_fraction=loading),thickness)
            flux = opt['green_generated_mW']/reference
            # Runoff sensitivity anchored to the prior 24 h 2D reference.
            retention = 1/np.sqrt(1+(.97**-2-1)*(thickness/8)**2*25/viscosity)
            for hardware in BOARDS[:2]:
                p = Plant(design,hardware.ports)
                a = measure(lifted(p,substeps=16)[0]*flux)
                runs.append(dict(film=film.name, board=hardware.name, viscosity_Pa_s=viscosity,
                    thickness_um=thickness, particle_volume_fraction=loading, transmission=opt['T'],
                    retained_mass_proxy_24h=float(retention), generated_green_uW=1000*opt['green_generated_mW'],
                    modeled_corner_Hz=1/(2*np.pi*design.tau_s), guarded_rank=a['effective_rank'],
                    qualified_screen=bool(retention>=.97-1e-12 and opt['T']>=.90),
                    frame_nominal_W=hardware.frame_idle_w+.105))
    return sorted(runs,key=lambda r:(not r['qualified_screen'],-r['guarded_rank'],r['frame_nominal_W'],
                                     -r['retained_mass_proxy_24h']))


def retinal_sweep():
    rows, maps = [], {}
    film = FILMS[-1]
    for n in (4,8,16,32,64):
        for fov, depth in ((15.,.5),(15.,1.),(15.,np.inf),(30.,1.),(60.,1.),(90.,1.)):
            plant = Plant(film,8,n,fov,depth)
            optical = plant.optical_map()
            frame = lifted(plant,substeps=16)[0]
            rank = measure(frame)
            pattern = glyph(n,0).reshape(n,n)
            desired = .30*pattern/pattern.sum()
            # Positive mixtures with bounded total domain capacity, used as a
            # best-case shape preview, independent of the RF inverse.
            from scipy.optimize import lsq_linear
            capped = lsq_linear(optical,desired.ravel(),bounds=(0.,1.),method='bvls').x
            output = (optical@capped).reshape(n,n)
            ideal = ideal_blur(desired,.016,fov)
            rows.append(dict(side=n, angular_values=n*n, field_deg=fov,
                distance_m=None if np.isinf(depth) else depth,
                effective_rank=rank['effective_rank'], condition=rank['condition'],
                granted_domain_fit=score(output.ravel(),desired.ravel()),
                independent_ideal_fit=score(ideal.ravel(),desired.ravel())))
            if fov==15. and depth==1.:
                maps[str(n)] = (desired,output,ideal)
    return rows, maps


def verify(plant, wave):
    grid = []
    for n in (12,16,24,32):
        sampled = Plant(plant.film,plant.shape[0],n)
        jac = lifted(sampled,substeps=16)[0]
        # Comparing continuous angular norms requires scaling by sample density.
        grid.append(dict(side=n, rank=measure(jac)['effective_rank'],
                         peak_times_side=float(measure(jac)['singular_values'][0]*n)))
    n = 8
    eye = np.zeros(2)
    ray = ray_operator(16,15,np.inf,eye,[0,0],samples=385)
    rim = mrank(ray@rim_field(lens_grid(16,15,eye),24)[:,0])
    basis = np.eye(n*n).reshape(n*n,n,n)
    from .rank import ideal_singular
    dense = np.column_stack([ideal_blur(x,.3,15).ravel()/n**2 for x in basis])
    error = float(np.max(abs(np.linalg.svd(dense,compute_uv=False)-ideal_singular(n,15,.3))))
    refined = wavefront_trial(384)[0]
    out = convergence(plant)
    out.update(angular_quadrature=grid, existing_rim_reference=(
        {k:v for k,v in rim.items() if k!='singular_values'}),
        ideal_dct_svd_absolute_error=error,
        carrier_DC_jacobian_relative_error=rms(plant.modulation_jacobian(0)-plant.jacobian(plant.bias))/
                                             rms(plant.jacobian(plant.bias)),
        coherent_grid_256_384={k:[wave['cases'][k]['target_power_fraction'],
                                   refined['cases'][k]['target_power_fraction']] for k in wave['cases']})
    assert rim['rank_1pct']==3 and error<1e-12
    assert out['tangent_fd_relative_rms']<1e-6 and out['held_exposure_relative_rms']<1e-8
    assert out['exposure_grid_relative_rms_16_to_32']<.02
    assert out['carrier_DC_jacobian_relative_error']<1e-10
    return out


def run(parent):
    parent.mkdir(parents=True,exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='closed-loop-liquid-',dir=parent))
    print(out,flush=True)
    ranks = {}
    for film in FILMS:
        print('Rank:',film.name,flush=True)
        p = Plant(film,8)
        ranks[film.name] = rank_trial(p)
    plant = Plant(FILMS[-1],8,distance=1.)
    ranks['optimistic, unsaturated square law'] = rank_trial(plant,False)
    write(out,'rank',ranks)
    write(out,'noise-sensitivity',{name:{str(factor):measure(
        lifted(Plant(film,8),substeps=8)[0],NOISE*factor)['effective_rank']
        for factor in (.1,1,10) } for name,film in
        ((p.name,p) for p in (FILMS[2],FILMS[-1]))})
    loops, loop_maps = {}, {}
    for board,style,film in [
        (BOARDS[1], 'open loop', FILMS[-1]), (BOARDS[1], 'closed linear', FILMS[-1]),
        (BOARDS[1], 'MPC', FILMS[-1]), (BOARDS[1], 'time multiplex', FILMS[-1]),
        (BOARDS[2], 'neural MPC', FILMS[-1]), (BOARDS[0], 'MPC', FILMS[-1]),
        (BOARDS[1], 'MPC', FILMS[2]), (BOARDS[1], 'MPC', FILMS[1])]:
        name = f'{board.name} / {style} / {film.name}'
        print('Loop:',name,flush=True)
        p = Plant(film,board.ports,distance=1.)
        loops[name],target,image,trace = run_loop(p,board,style)
        loop_maps[name] = (target,image)
        key = f'loop-{len(loops):02}'
        loops[name]['artifact'] = key+'.npz'
        np.savez_compressed(out/(key+'.npz'),target=target,retina=image,trace=trace)
    write(out,'closed-loop',loops)
    write(out,'hardware',{b.name:{str(n**2):load_budget(b,64,n**2)
                                  for n in (4,8,16,32,64)} for b in BOARDS})
    write(out,'calibration',{f.name:calibration_trial(Plant(f,8),BOARDS[1]) for f in FILMS[1:]})
    print('Joint materials and hardware screen',flush=True)
    write(out,'formulation-sweep',formulation_sweep())
    geometry, maps = retinal_sweep()
    write(out,'retinal-geometry',geometry)
    targets = target_sweep(ranks)
    for row in targets:
        side = row['image_grid'][0]
        matching = next(r for r in geometry if r['side']==side and r['field_deg']==15 and r['distance_m']==1.)
        row['optimistic_rank_at_target_grid'] = matching['effective_rank']
        row['optimistic_target_grid_pass'] = matching['effective_rank'] >= row['target_modes']
    write(out,'targets',targets)
    limited, _, _, _ = run_loop(plant,BOARDS[1],'MPC',thermal_limit_K=14.)
    write(out,'thermal-foldback',limited)
    repeats = []
    for seed in (31,53,79):
        sample = Plant(FILMS[-1],8,distance=1.,seed=seed)
        repeats.append(dict(seed=seed, full_exposure_rank=measure(lifted(sample)[0])['effective_rank']))
    write(out,'simulated-repeatability',repeats)
    voltage = []
    for fraction in (1.,.5,.25,.1,.00417):
        sample = Plant(FILMS[-1],8,distance=1.)
        sample.energy_gain *= fraction**2
        voltage.append(dict(fraction_of_assumed_response_voltage=fraction,
                            rank=measure(lifted(sample)[0])['effective_rank']))
    write(out,'drive-sensitivity',voltage)
    write(out,'geometry-limits',wave_limits())
    np.savez_compressed(out/'retinal-resolution.npz',**{k:np.array(v) for k,v in maps.items()})
    wave, target, coherent = wavefront_trial()
    write(out,'coherent',wave)
    np.savez_compressed(out/'coherent-retina.npz',target=target,**coherent)
    write(out,'validation',verify(plant,wave))
    from .report import render
    render(out,ranks,loops,loop_maps,maps,target,coherent)
    manifest = python_receipt(list(HERE.glob('*.py'))+list(HERE.glob('*.svg'))+
                              [HERE.parent/k for k in ('modes.py','optics.py','candidates.json')])
    manifest['outputs'] = {f.name:digest(f) for f in out.iterdir()}
    write(out,'manifest',manifest)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'build/experiments/liquid-coating')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out)


if __name__=='__main__':
    main()
