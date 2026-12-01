"""Contrast threshold and radiance budgets at equal optics for all candidates."""
import numpy as np
from .reflective_response import response


def budget(designs,fields,fit):
    rows=[]
    for name,group in designs.items():
        design=group['selected']
        stack=design['layers']
        for kind,m in fields[name].items():
            if kind in ('temple','tracked'): continue
            k=len(stack);c=m['center']
            R=np.mean(c[1:1+k]);G=np.mean(c[1+k:1+2*k])
            # Vary the common neutral relay continuously. At the transparency
            # boundary maximum display contrast uses the largest feasible injection.
            for split in [.30,max(0.,1-.85/m['ambient_T'])]:
                eye_pass=1-split
                for b in (30,300,3000):
                    T=m['ambient_T']*eye_pass
                    contrast=800*split*eye_pass*R/(b*T+800*split*eye_pass*(G+.001))
                    slope=split*eye_pass*(R-.1*(G+.001))
                    minimum=.1*b*T/slope if slope>1e-10 else None
                    rows.append(dict(architecture=name,combiner=kind,injection=split,background_cd_m2=b,
                        system_T=T,Weber=float(contrast),source_cd_m2_for_10pct=None if minimum is None else float(minimum)))
        # How much selective extinction must return specularly to double
        # bare-glass primary brightness, before any credit for scene dimming?
        at1=np.mean([response('clc',s['laser'],8.,.04,stack,fit,design['S3'],1,design['tilt_deg'])[0] for s in stack])
        rows.append(dict(architecture=name,min_specular_share_for_double_bare=float(.04/max(at1-.04,1e-12))))
    return rows
