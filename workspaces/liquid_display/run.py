"""Run the exposed fluid display feasibility experiment."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from threadpoolctl import threadpool_limits

from .flow import evolve,summary,HOURS
from .modes import run_modes
from .morphology import maps as morphology
from .optics import optical,pupil_mtf,find_pareto,wave_limits
from workspaces.materials.solver_build import ROOT,digest,python_receipt

HERE=Path(__file__).resolve().parent


def write(out,name,data):
    (out/f'{name}.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def diagnostics(base):
    # Electric field in the actual rim has a 48 mm path. A hypothetical closer
    # planar driver is instead limited by evanescence of spatial harmonics.
    controls=[]
    for d in (.0002,.001,.005):
        for n in (16,64,640,1920):
            k=np.pi*n/.024
            controls.append(dict(driver_gap_mm=d*1000,pixels_across_24mm=n,
                field_log10_transfer=float(-k*d/np.log(10))))
    electrical=[]
    for sigma in (1e-10,1e-8,1e-6,.01):
        epsilon=5*8.854e-12
        conductivity_cutoff=sigma/(2*np.pi*epsilon)
        E=1e5
        h=8e-6
        electrical.append(dict(conductivity_S_m=sigma,charge_relaxation_s=epsilon/sigma,
            charge_relaxation_corner_hz=conductivity_cutoff,rim_voltage_V=E*.048,
            bulk_ohmic_mW=sigma*E**2*.0014*h*1000))
    # Optimistic resonator photon lifetime and thermal Brownian coherence checks.
    thermal=[]
    for r in (4e-9,12e-9,90e-9):
        for eta in (.7,25,90):
            D=1.380649e-23*298/(6*np.pi*eta*r)
            thermal.append(dict(radius_nm=r*1e9,viscosity=eta,optical_phase_diffusion_s=1/((2*np.pi/532e-9)**2*D)))
    return dict(planar_addressing=controls,electrical=electrical,phase_diffusion=thermal,
        PL_source_coherence_length_um=(532e-9)**2/(30e-9)*1e6,
        laser_threshold_gain_cm_inv={str(Q):2*np.pi*1.5/(532e-7*Q) for Q in (10,100,1000)},
        temporal_example_MHz_at_30ns=1/(2*np.pi*30e-9)/1e6,
        surface_perturbation_healing_s={str(um):3*base['viscosity']/
            (base['surface_tension']*(8e-6)**3*(2*np.pi/(um*1e-6))**4) for um in (100,1000,5000)})


def run(parent):
    parent.mkdir(exist_ok=True,parents=True)
    out=Path(tempfile.mkdtemp(prefix='active-liquid-',dir=parent))
    print(out,flush=True)
    cfg=json.loads((HERE/'candidates.json').read_text())
    records={}
    for name,variant in cfg['candidates'].items():
        c=cfg['common']|variant
        trials=[]
        for seed,temp,n,contact,loss in [(31,298.15,112,0,1.),(31,298.15,224,0,1.),
                (53,288.15,112,-4,.1),(79,310.15,112,10,10.),(101,298.15,112,0,1.)]:
            cc=c|dict(contact_deg=c['contact_deg']+contact,evap_um_day=c['evap_um_day']*loss)
            a=evolve(cc,n,seed,temp)
            trials.append(dict(seed=seed,T_kelvin=temp,grid=n,contact_angle_deg=cc['contact_deg'],
                evaporation_um_day=cc['evap_um_day'],snapshots=summary(a,cc),
                rotational_brownian_s=a['rotational_brownian_s'],order_relaxation_s=a['molecular_relaxation_s'],
                aggregation_s=a['aggregation_s']))
            if n==112 and seed==31:
                np.savez_compressed(out/f'{name}-flow.npz',**a)
                for t,fields in zip(HOURS,morphology(a,cc,seed)):
                    np.savez_compressed(out/f'{name}-{int(t)}h-morphology.npz',**fields)
        opt=optical(c,c['thickness_um'])
        if c['emission']=='EL':
            opt={k:v for k,v in opt.items() if not k.startswith(('pump_','green_','pupil_','uniform_','absorbed_','temperature_'))}
        records[name]=dict(candidate=c,trials=trials,optical=opt)
        print(name,flush=True)
    write(out,'liquids',records)
    from .surface2d import study as surface_study
    write(out,'surface-2d',surface_study(out,cfg))
    p=find_pareto(cfg['common']|cfg['candidates']['inp_viscous_carrier'])
    for i,r in enumerate(p):
        c=cfg['common']|cfg['candidates']['inp_viscous_carrier']|{
            k:r[k] for k in ('thickness_um','volume_fraction','viscosity')}
        a=evolve(c,112,31,298.15)
        r['spatial_check']=summary(a,c)[-1]
    write(out,'inverse-screen',p)
    ranks,images,mode_maps=run_modes()
    np.savez_compressed(out/'electrical-mode-maps.npz',modes=mode_maps)
    write(out,'control-and-retina',ranks)
    for k,v in images.items():
        np.savez_compressed(out/f'{k}.npz',image=v['image'],target=v['target'])
    write(out,'reconstruction-metrics',{k:v['fit'] for k,v in images.items()})
    write(out,'engineering-bounds',diagnostics(cfg['common']|cfg['candidates']['inp_viscous_carrier']))
    write(out,'resolution-targets',wave_limits())
    ws=[]
    for n in (768,1536,2048):
        for d in (.5,1.,np.inf):
            for mode,conjugate,phase in [('surface',1/.014,0),('ideal_virtual',1/d,0),('drifting_phase',1/d,1.5)]:
                ws.append(dict(grid=n,mode=mode,focus_m=None if np.isinf(d) else d,
                    cycles_per_deg=[1,2,4,8,16,32,48],mtf=pupil_mtf(n,1/d,conjugate,phase)))
    write(out,'wavefront',ws)
    from .plots import render
    render(out,records,images,ranks,mode_maps)
    finalize(out)
    return out


def finalize(out):
    from .emission import study as emission
    write(out,'emission',emission(out))
    from .hologram import study as hologram
    write(out,'hologram',hologram(out))
    from .audit import run as audit
    audit(out)
    from .plots import render_bounded
    render_bounded(out)
    baselines={}
    for path in (ROOT/'build/experiments/liquid-coating').glob('reflective-clc-*/manifest.json'):
        baselines[str(path.relative_to(ROOT))]=digest(path)
    m=python_receipt(list(HERE.glob('*.py'))+list(HERE.glob('*.svg'))+[HERE/'candidates.json',ROOT/'twin.py'])
    m['reflective_baseline_manifests']=baselines
    m['outputs']={x.name:digest(x) for x in out.iterdir() if x.name!='manifest.json'}
    write(out,'manifest',m)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'build/experiments/liquid-coating')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out)
