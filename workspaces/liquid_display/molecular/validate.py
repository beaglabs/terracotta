"""Audit the archived outputs and emit composition and microviscosity sensitivities."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from .run import optical, PITCH, THERM

def run(out):
    result=json.loads((out/'results.json').read_text())
    controls=json.loads((out/'controls.json').read_text())
    md=json.loads((out/'md.json').read_text())
    assert len(result['candidates'])==6 and len(md)==3 and len(controls['action_screen'])==5
    assert all(row['mapped_D_30k_m2_s']>0 for row in md)
    scans=[]
    for mM in (.1,1,5):
        dn,k,trans,w=optical(mM/1000)
        for factor in (1/3,1,3,100):
            d=result['candidates'][4]['D_m2_s']*factor
            scans.append(dict(mM=mM,D_factor=factor,partial_dn=dn,
                peak_band_absorption_loss=1-trans.min(),
                rate_at_half_micron=THERM+d*(2*np.pi/PITCH[0])**2))
    assert all(c['write_s']<461 and c['erase_s']<461 for c in controls['action_screen'])
    assert all(c['error']>.99 for c in result['candidates'])
    src=Path(__file__).parent
    files=[*src.glob('*.py'),src/'formulations.json',*(out/n for n in
           ('results.json','md.json','controls.json','maps.npz','screen.png'))]
    data=dict(sensitivity=scans,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out/'validation.json').write_text(json.dumps(data,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    run(p.parse_args().output)
