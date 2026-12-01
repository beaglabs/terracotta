"""Compute comparable full-footprint pupil powers and empirical Pareto sets."""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from .architecture_study import SEEDS,write
from .architectures import WAVES
from .interfacial import channels
from .discovery import modal
from .aperture import capture
from .solver_build import ROOT,digest

ANGLES=(20,25,30,35)
BASE=ROOT/'experiments/baselines/spherical-silica'


def read(path):
    return json.loads(path.read_text())


def gram(jones,weights):
    return (jones.reshape(-1,2,2).conj().transpose(0,2,1)@
            jones.reshape(-1,2,2)*weights.reshape(-1,1,1)).sum(axis=0)


def particle_grams(amp,width):
    n=amp.shape[-1]
    u,v=np.meshgrid(np.fft.fftfreq(n)*n*.532/width,np.fft.fftfreq(n)*n*.532/width)
    js=np.moveaxis(np.array([[amp[0],amp[1]],[amp[1],amp[2]]]),(0,1),(-2,-1))
    return np.array([gram(js,.96**2*capture(u+np.sin(np.deg2rad(a)),v)) for a in ANGLES])


def metrics(gs):
    # Rank-one optimal input is available to a calibrated coherent projector.
    return gs[2].trace().real/2,max(np.linalg.eigvalsh(g)[-1] for g in gs)


def bench(out):
    records=[]
    def add(family,geometry,seed,T,H,gs):
        fixed,best=metrics(gs)
        records.append(dict(family=family,geometry=geometry,seed=seed,T=T,H=H,
            fixed=float(fixed),joint=float(best),g_real=gs.real.tolist(),g_imag=gs.imag.tolist()))
    for row in read(out/'particles.json'):
        if row['width']==32 and row['grid']==512:
            fam,seed=row['family'],row['seed']
            amp=np.load(out/f'{fam}-32-{seed}-512.npz')['jones_fft']
            add(fam,'transmission',seed,row['transmission'],row['haze'],particle_grams(amp,32))
    for candidate in read(BASE/'interfacial.json')['candidates']:
        d,loading=candidate['diameter_um'],candidate['wet_volume_fraction']
        for seed in SEEDS[:3]:
            ht=np.load(BASE/f'interface-{d}-{loading}-{seed}.npz')['height_um']
            clarity=[]
            for wave in WAVES:
                amp,u,v=channels(ht,8.,wave)
                p=.96**2*abs(amp)**2
                rad=np.hypot(u,v)
                total=p[rad<1].sum()
                clarity.append((total,p[(rad<1)&(rad>np.sin(np.deg2rad(2.5)))].sum()/total))
                if wave==.532:
                    gs=particle_grams(np.array([amp,amp*0,amp]),8)
            add(f'sphere-{d}-{loading}','transmission',seed,min(c[0] for c in clarity),max(c[1] for c in clarity),gs)
    old=read(BASE/'results.json')
    width=old['configuration']['width_um']
    for candidate in old['candidates']:
        d,loading=candidate['diameter_um'],candidate['cross_section_loading']
        for trial in candidate['trials']:
            mask=np.load(BASE/trial['structure'])['material_mask']
            height=trial['height_um']
            scene=[]
            gs=[]
            for wave,angle in [(w,0) for w in WAVES]+[(.532,a) for a in ANGLES]:
                power=[]
                for pol in ('TM','TE'):
                    u,p,*_=modal(mask,height,width,wave,angle,pol,19)
                    power.append(p)
                mean=np.mean(power,axis=0)
                if angle==0:
                    scene.append((mean.sum(),mean[abs(u)>np.sin(np.deg2rad(2.5))].sum()/mean.sum()))
                else:
                    gs.append(np.diag(np.array(power)@capture(u)))
            add(f'drying-{d}-{loading}','transmission',trial['seed'],min(r[0] for r in scene),
                max(r[1] for r in scene),np.array(gs))
    for row in read(out/'polymer.json'):
        if row['width']!=6.4 or row['grid']!=19:
            continue
        seed=row['seed']
        fill=np.load(out/f'bcp-6.4-{seed}-19-TE.npz')['material_mask']
        gs=[]
        for angle in ANGLES:
            vals=[]
            for pol in ('TM','TE'):
                u,p,*_=modal(fill,.72,6.4,.532,angle,pol,19,indices=(1.46,1.59))
                vals.append(p@capture(u))
            gs.append(np.diag(vals))
        add('bottlebrush','transmission',seed,row['transmission'],row['haze'],np.array(gs))
    for row in read(out/'vector.json'):
        if row['width']!=8 or row['grid']!=25:
            continue
        fam,seed=row['family'],row['seed']
        scene=[s for s in row['samples'] if s['angle']==0]
        T,H=min(s['transmission'] for s in scene),max(s['haze'] for s in scene)
        gs=[]
        for a in ANGLES:
            s=np.load(out/f'vector-{fam}-8-{seed}-{a}.npz')
            gs.append(gram(s['transmission'],capture(s['u'])))
        add(fam,'transmission',seed,T,H,np.array(gs))
        s=np.load(out/f'vector-{fam}-8-{seed}-0.npz')
        gr=gram(s['reflection'],capture(s['u'],reflection=True))
        add(fam,'reflection',seed,T,H,np.repeat(gr[None],4,axis=0))
    for steps in (240,960):
        for seed in SEEDS if steps==240 else SEEDS[:3]:
            rows=[r for r in read(out/'thickness.json') if r['seed']==seed and r['steps']==steps and r['grid']==25 and r['angle']==0]
            s=np.load(out/f'thick-cholesteric-{seed}-{steps}-25-0.532-0.npz')
            gr=gram(s['reflection'],capture(s['u'],reflection=True))
            add(f'cholesteric-10um-{steps}','reflection',seed,min(r['transmission'] for r in rows),
                max(r['haze'] for r in rows),np.repeat(gr[None],4,axis=0))
    wide=read(out/'wide.json')
    for height,seeds in [(1.4,SEEDS[:3]),(3.5,SEEDS)]:
        for seed in seeds:
            samples=[r for r in wide if r['width']==16 and r['height']==height and r['seed']==seed and r['h']==43]
            s=np.load(out/f'wide-16-{height:g}-{seed}-43-0.532.npz')
            for footprint in (5.,2.):
                gr=gram(s['reflection'],capture(s['u'],reflection=True,footprint_mm=footprint))
                geometry='reflection' if footprint==5 else 'reflection-2mm'
                add(f'cholesteric-{height:g}um-wide',geometry,seed,min(r['transmission'] for r in samples),
                    max(r['haze'] for r in samples),np.repeat(gr[None],4,axis=0))
    return records


def summarize(out):
    with threadpool_limits(limits=1):
        trials=bench(out)
    rows=[]
    for family,geo in sorted(set((r['family'],r['geometry']) for r in trials)):
        cohort=sorted((r for r in trials if (r['family'],r['geometry'])==(family,geo)),key=lambda r:r['seed'])
        gs=np.array(cohort[0]['g_real'])+1j*np.array(cohort[0]['g_imag'])
        angle=int(np.argmax(np.linalg.eigvalsh(gs)[:,-1]))
        pol=np.linalg.eigh(gs[angle])[1][:,-1]
        held=[]
        for r in cohort[1:]:
            g=np.array(r['g_real'])[angle]+1j*np.array(r['g_imag'])[angle]
            held.append(float(np.vdot(pol,g@pol).real))
        bare=float(.04*capture(0,reflection=True,footprint_mm=2 if geo=='reflection-2mm' else 5)) if geo.startswith('reflection') else 0.
        rows.append(dict(family=family,geometry=geo,seeds=len(cohort),
            min_T=min(r['T'] for r in cohort),max_H=max(r['H'] for r in cohort),
            min_fixed=min(r['fixed'] for r in cohort),median_fixed=float(np.median([r['fixed'] for r in cohort])),
            median_joint=float(np.median([r['joint'] for r in cohort])),
            min_joint=min(r['joint'] for r in cohort),max_joint=max(r['joint'] for r in cohort),
            held_out_min=min(held),held_out_median=float(np.median(held)),bare_pupil=bare,
            min_increment=min(r['joint'] for r in cohort)-bare,
            first_three_joint_mean=float(np.mean([r['joint'] for r in cohort[:3]])),
            all_joint_mean=float(np.mean([r['joint'] for r in cohort]))))
    joint=read(out/'projector.json')['trials']
    for family in sorted(set(x['family'] for x in joint)):
        cohort=[x for x in joint if x['family']==family]
        row=next(r.copy() for r in rows if r['family']==family and r['geometry']=='transmission')
        powers=[x['phase_only'] for x in cohort]
        held=[x['transferred_phase'] for x in cohort[1:]]
        row.update(family=family+'-phase-projector',min_joint=min(powers),max_joint=max(powers),
            median_joint=float(np.median(powers)),min_increment=min(powers),
            held_out_min=min(held),held_out_median=float(np.median(held)),
            first_three_joint_mean=float(np.mean(powers[:3])),all_joint_mean=float(np.mean(powers)))
        rows.append(row)
    def score(r):
        return np.array([r['min_T'],-r['max_H'],r['min_increment']])
    for r in rows:
        def dominates(q):
            return np.all(score(q)>=score(r)) and np.any(score(q)>score(r))
        r['system_pareto']=not any(dominates(q) for q in rows)
        r['geometry_pareto']=not any(dominates(q) for q in rows if q['geometry']==r['geometry'])
        r['passes']=bool(r['min_T']>.85 and r['max_H']<.03 and r['min_increment']>.05)
    write(out/'pupil-trials.json',trials)
    write(out/'pareto.json',rows)
    return rows
