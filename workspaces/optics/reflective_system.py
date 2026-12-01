"""Microscopic film calibration, full-meniscus tracing and pupil-to-retina propagation."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
from threadpoolctl import threadpool_limits

from .kim_film import CARD,ROOT,PITCH,calibrate
from .reflective_design import maps,optimize,port_design,ambient,layer
from .reflective_response import response
from .reflective_wave import wave
from workspaces.materials.solver_build import python_receipt,digest


def write(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def run(parent):
    parent.mkdir(exist_ok=True,parents=True)
    dest=Path(tempfile.mkdtemp(prefix='reflective-clc-',dir=parent))
    print(dest,flush=True)
    fit,curves=calibrate()
    published=[layer(w,10.,p,fit[0]) for w,p in [(435.,290.),(525.,350.),(630.,420.)]]
    raw=np.genfromtxt(CARD/'spectra.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
    s=raw[raw['trace']=='stack_RH']
    w=s['wavelength_nm']
    T=response('clc',w,0.,0.,published,fit,1)[1]
    T/=T[-1]
    measured=s['transmittance']/s['transmittance'][-1]
    curves['stack_RH_relative']=dict(wavelength_nm=w.tolist(),measured=measured.tolist(),
        predicted=T.tolist(),rmse=float(np.mean((T-measured)**2)**.5))
    write(dest/'validation.json',dict(parameters=fit.tolist(),curves=curves,
        training=['blue','red'],held_out=['green','RH_over_LH','stack_RH_relative'],
        absolute_specular_R_validated=False))
    ports={name:port_design(temple) for name,temple in [('relay',False),('temple',True)]}
    designs={}
    results={}
    for name,peaks in [('green',[532.]),('rgb',[450.,532.,630.])]:
        opt=optimize(peaks,fit)
        constrained=optimize(peaks,fit,True)
        chosen=constrained if constrained['success'] and constrained['ambient_T']>=.84999 else opt
        stack=chosen['layers']
        designs[name]=dict(unconstrained=opt,constrained=constrained,selected=chosen)
        results[name]={}
        from scipy.optimize import brentq
        def difference(fill):
            stack[0]['dielectric_fill']=fill
            return ambient('dielectric_equal_T',stack,fit)-ambient('clc',stack,fit,tilt=chosen['tilt_deg'])
        stack[0]['dielectric_fill']=brentq(difference,0.,1.) if difference(0)*difference(1)<0 else 1.
        for kind in ('clc','bare','dielectric','dielectric_equal_T','ideal'):
            m=maps(stack,fit,chosen,kind,ports['relay'])
            results[name][kind]=m
        results[name]['tracked']=maps(stack,fit,chosen,'clc',ports['relay'],tracked=True)
        results[name]['temple']=maps(stack,fit,chosen,'clc',ports['temple'],folded=False)
        # Bright and dim backgrounds at identical source radiance.
        for kind,m in results[name].items():
            k=len(stack)
            center=m['center']; folded=kind!='temple'
            inject,through=(.30,.70) if folded else (1.,1.)
            signal=800*inject*through*np.mean(center[1:1+k])
            veil=800*inject*through*np.mean(center[1+k:1+2*k])
            m['center_luminance_cd_m2']=float(signal)
            m['center_ghost_cd_m2']=float(veil)
            m['weber_by_background']={str(b):float(signal/(b*m['system_ambient_T']+veil+.8*inject*through))
                                         for b in [30,300,3000]}
        print(name,'calculated',flush=True)
    write(dest/'designs.json',dict(ports=ports,designs=designs))
    write(dest/'fields.json',results)
    sensitivities=[]
    for name,group in designs.items():
        design=group['selected']
        for eta in [0.,.25,.50,.75,1.]:
            for circular in [-1.,0.,1.]:
                for tilt in [-15.,0.,15.]:
                    for order_factor in [.25,.6,1.]:
                        varied=fit.copy();varied[2]*=order_factor
                        stack=design['layers']
                        R=[float(response('clc',s['laser'],8.,.04,stack,varied,circular,eta,tilt)[0]) for s in stack]
                        sensitivities.append(dict(architecture=name,eta=eta,S3=circular,axis_tilt_deg=tilt,
                            aligned_fraction_relative=order_factor,front_R=R,scene_T=ambient('clc',stack,varied,tilt=tilt)))
    write(dest/'alignment-polarization.json',sensitivities)
    waves=[]
    for name,group in designs.items():
        d=group['selected']
        for f,n,correct in [((0,0),192,False),((0,0),192,True),((0,0),384,True),((3,2),384,True)]:
            # RGB resolution is evaluated for each primary at the same image coordinates.
            for index in range(len(d['layers'])):
                layers=d['layers']
                sample,psf=wave(layers,fit,d,ports['relay'],f,n,correct,wavelength=layers[index]['laser'])
                waves.append(dict(architecture=name,wavelength_nm=layers[index]['laser'],**sample))
                np.savez_compressed(dest/f'psf-{name}-{index}-{f[0]}-{n}-{correct}.npz',intensity=psf)
    write(dest/'wave.json',waves)
    from .reflective_alignment import shear_sweep
    write(dest/'shear.json',shear_sweep(fit,designs['green']['selected']['layers'][0]))
    defects=[]
    d=designs['green']['selected']
    for azimuth in (10.,45.,90.):
        for corr in (.2,1.,5.):
            for seed in (31,53,79):
                row,_=wave(d['layers'],fit,d,ports['relay'],n=256,azimuth_rms=azimuth,correlation_mm=corr,seed=seed)
                defects.append(row)
    write(dest/'domain-wave.json',defects)
    from .reflective_fieldcheck import evaluate
    write(dest/'resolved-field.json',evaluate(designs,results,ports,fit))
    from .reflective_budget import budget
    write(dest/'operating-envelope.json',budget(designs,results,fit))
    from .reflective_controls import controls
    write(dest/'published-chemistry.json',controls(fit))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    for ax,(name,c) in zip(axes.flat,curves.items()):
        ax.plot(c['wavelength_nm'],c['measured'],'.',ms=2,label='Digitized')
        ax.plot(c['wavelength_nm'],c['predicted'],lw=1.3,label='Model')
        ax.set(title=name,xlabel='Wavelength (nm)',ylim=(-.03,1.12))
    axes.flat[0].legend()
    axes.flat[-1].axis('off')
    fig.savefig(dest/'spectral-validation.png',dpi=150);plt.close(fig)
    sources=[*Path(__file__).parent.glob('reflective*.py'),Path(__file__).with_name('kim_film.py'),
             Path(__file__).with_name('curved_bayfol.py'),*CARD.iterdir()]
    manifest=python_receipt([p for p in sources if p.is_file()])
    manifest['outputs']={p.name:digest(p) for p in dest.iterdir()}
    write(dest/'manifest.json',manifest)
    return dest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'build/experiments/liquid-coating')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.out)
