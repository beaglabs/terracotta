"""Supplemental shuttered movie, sinusoidal transfer and wavelength dose screen."""
import argparse
import json
from pathlib import Path
import numpy as np
from .run import Device, dark, SID, M


def run(out):
    rng=np.random.default_rng(78)
    dev=Device(512,True,31)
    x,y=np.meshgrid(np.arange(SID),np.arange(SID))
    previous=np.zeros((M,M))
    cmd=np.r_[np.full(512,.6),rng.uniform(-np.pi,np.pi,512)]
    metrics=[]
    frames=[]
    targets=[]
    for index in range(12):
        frequency=(1,2,4,7)[index-8] if index>=8 else 0
        goal=((1+np.cos(2*np.pi*frequency*x/SID))/2 if frequency else
              np.exp(-((x-3-index)**2+(y-7)**2)/4))
        state=dark(previous,.003,.001)
        def exposure(c):
            return dev.read(dark(dev.write(c,state),.05,dev.ret,shift=dev.displacement))
        def error(image):
            return np.linalg.norm(image-goal*1e-9)/np.linalg.norm(goal*1e-9)
        frame=exposure(cmd)
        for _ in range(24):
            trial=cmd+rng.normal(0,.2,len(cmd))
            trial[:512]=np.clip(trial[:512],0,1)
            pred=exposure(trial)
            if error(pred)<error(frame):
                cmd,frame=trial,pred
        previous=dark(dev.write(cmd,state),.052,dev.ret,read_rate=2*.002/.052)
        frames.append(frame)
        targets.append(goal)
        component=2*np.abs((frame*np.exp(-2j*np.pi*frequency*x/SID)).mean()) if frequency else 0
        metrics.append(dict(frame=index,cycles_per_15deg=frequency,relative_error=error(frame),
                            fundamental_over_requested=float(component/.5e-9) if frequency else None))
    # Independent colour channels share fixed optical power. Distinct colours
    # average mutually incoherently during the recording. No independent storage
    # can be credited without measuring the material action matrix.
    dose=[]
    for fraction in (0,.25,.5,.75,1):
        rates=np.array([fraction,1-fraction])*1000
        dose.append(dict(write_fraction=fraction,fluence_limited_rate_per_s=rates.tolist(),
                         optimistic_population_fraction=(1-np.exp(-rates*.003)).tolist()))
    (out/'sequence.json').write_text(json.dumps(dict(metrics=metrics,cycle_s=.058,
                         two_colour_orthogonal_limit=dose),indent=2))
    np.savez_compressed(out/'sequence.npz',targets=targets,frames_W=frames)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    run(parser.parse_args().output)
