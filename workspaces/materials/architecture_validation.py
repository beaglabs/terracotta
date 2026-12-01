"""Summarize independent numerical checks and finite-domain sensitivity."""
import json
import numpy as np
from .architecture_study import write


def validate(out):
    def read(name):
        return json.loads((out/name).read_text())
    replay=read('baseline-replay.json')
    if not replay['passes']:
        raise ValueError("Archived spherical control replay failed")
    vector=read('vector.json')
    polymer=read('polymer.json')
    native=[r['native'] for r in polymer if r['native']]
    s4=read('colloid-vector.json')
    invalid=[r for r in s4['rows'] if not r['valid']]
    for r in invalid:
        # Raw order spectra stay available for debugging.
        r['T_bounds']=None
        r['pupil_bounds']=None
    write(out/'colloid-vector.json',s4)
    time=read('colloid-fdtd.json')['rows']
    wide=read('wide.json')
    if len(wide)!=33:
        raise ValueError("Incomplete wide-domain study")
    convergence=[]
    for fam in ['cholesteric','cellulose']:
        for r in vector:
            if r['family']==fam and r['seed']==31:
                g=next(s for s in r['samples'] if s['wave']==.532 and s['angle']==0)
                convergence.append(dict(family=fam,width=r['width'],harmonics=r['grid'],
                                        haze=g['haze'],best_reflected=g['best_reflect']))
    for r in wide:
        if r['seed']==31 and r['wave']==.532:
            convergence.append(dict(family=f"cholesteric-{r['height']}um",width=r['width'],harmonics=r['h'],
                                    haze=r['haze'],best_reflected=r['joint_5mm']))
    fd=[]
    for family in ('platelet','ellipsoid'):
        for host in (1.,1.45):
            for grid in (48,64):
                subset=[r for r in time if (r['family'],r['host'],r['grid'])==(family,host,grid)]
                fd.append(dict(family=family,host=host,grid=grid,T=np.mean([r['T'] for r in subset]),
                               haze=np.mean([r['haze'] for r in subset])))
    pareto=read('pareto.json')
    audit=dict(baseline=replay['difference_from_frozen'],pareto_entries=len(pareto),
        passed=[r['family'] for r in pareto if r['passes']],native_polymer=native,
        colloid_native_total=len(s4['rows']),colloid_native_invalid=len(invalid),
        fdtd_3d=fd,vector_convergence=convergence,independent_vector=read('vector-checks.json'),
        max_power_residual=max(s['energy_error'] for r in vector for s in r['samples']),
        column_refined_errors=[r['maxwell_column_check'][-1]['max_complex_error']
            for r in read('chiral.json') if r['maxwell_column_check']],
        ensemble_mean_change={r['family']+'/'+r['geometry']:r['all_joint_mean']-r['first_three_joint_mean'] for r in pareto})
    write(out/'numerical-audit.json',audit)
    return audit
