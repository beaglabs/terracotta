"""Dilute coated-sphere screen. Run as a module from the repository root."""
from pathlib import Path
import json
import numpy as np
from scipy.special import spherical_jn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..cooperative.run import Film, q2, READ, SIGMA, HC, targets, detection
from ..magnetic.run import retina, coil

OUT = Path("build/experiments/liquid-coating/phase-XII")
WL, NM, R, PHI = 546e-9, 1.5, 10e-9, .001
KT = 1.38e-23*298
KMED = 2*np.pi*NM/WL


def optics(phi, shell_change=0, core_k=.1, radius=R):
    # Electrostatic coated sphere with radiation reaction for the dipole.
    core=(2.5+1j*core_k)**2
    shell=(2.4+shell_change)**2
    host=NM**2
    fraction=.6**3
    numerator=(shell-host)*(core+2*shell)+fraction*(core-shell)*(host+2*shell)
    denominator=(shell+2*host)*(core+2*shell)+2*fraction*(shell-host)*(core-shell)
    a0=4*np.pi*radius**3*numerator/denominator
    alpha=a0/(1-1j*KMED**3*a0/(6*np.pi))
    number=phi/(4*np.pi*radius**3/3)
    ext=number*KMED*alpha.imag
    scatter=number*KMED**4*abs(alpha)**2/(6*np.pi)
    return NM*number*alpha/2,ext,scatter,alpha


def retention(q,t,eta=.1):
    diffusion=KT/(6*np.pi*eta*R)
    return np.exp(-t*(diffusion*q*q+np.log(2)/240))


def simulate():
    OUT.mkdir(parents=True,exist_ok=True)
    pitch=np.geomspace(.5,10,100)
    q=2*np.pi/(pitch*1e-6)
    form=3*spherical_jn(1,q*R)/(q*R)
    curves={str(eta):form*retention(q,.05,eta) for eta in (.01,.1,1)}
    # Local internal field. No ionic screening is credited inside the shell.
    field=5*100*50
    delta_shell=.5*2.4**3*923e-12*field
    n0,ext,scatter,a0=optics(PHI)
    n1,_,_,a1=optics(PHI,delta_shell)
    differential=n1-n0
    assert 0<=scatter<=ext and optics(0)[1]==0
    records=[]
    maps={}
    film=Film(.01,.1)
    other=Film(.01,.25,79,7e-6,2e-11)
    rng=np.random.default_rng(19)
    def error(image,target):
        return float(np.linalg.norm(image-target)/np.linalg.norm(target))
    for name,target in targets().items():
        target=target.astype(float)*1e-9
        cmd=np.r_[np.full(256,.7),rng.uniform(-np.pi,np.pi,256)]
        score=error(film.responses(cmd)[1],target)
        for _ in range(24):
            v=cmd+rng.normal(0,.2,512)
            v[:256]=np.clip(v[:256],0,1)
            trial=error(film.responses(v)[1],target)
            if trial<score:
                cmd,score=v,trial
        for label,sample in [('reference',film),('perturbed',other)]:
            _,baseline,dn,_,p,_=sample.responses(cmd)
            # The guest pattern is assigned to attached ligands at unit endpoint gate.
            p_hat=np.fft.fft2(p-p.mean())
            qr=np.sqrt(q2)*R
            spatial=np.ones_like(qr)
            spatial[qr>0]=3*spherical_jn(1,qr[qr>0])/qr[qr>0]
            def local(t):
                return differential*np.fft.ifft2(p_hat*spatial*retention(np.sqrt(q2),t)).real
            local_dn=local(.05)
            trans=np.exp(-ext*sample.h)
            image=trans*retina(sample,dn+local_dn)
            only=trans*retina(sample,local_dn)
            extreme,extreme_ext,_,_=optics(.01,.5*2.4**3*923e-12*1966.7*100*50)
            extreme_base,extreme_ext,_,_=optics(.01)
            extreme_dn=local_dn*(extreme-extreme_base)/differential
            extreme_image=np.exp(-extreme_ext*sample.h)*retina(sample,dn+extreme_dn)
            extreme_only=np.exp(-extreme_ext*sample.h)*retina(sample,extreme_dn)
            write=trans*retina(sample,local(0))
            erase_rate=sample.circuit.write_W/9e-6*SIGMA*436e-9/HC*(1100+710)
            erased=trans*retina(sample,local(.055)*np.exp(-erase_rate*.005))
            np.testing.assert_allclose(retina(sample,dn),baseline,atol=1e-24)
            records.append(dict(target=name,wipe=label,error=error(image,target),
                extreme_error=error(extreme_image,target),extreme_particle_peak_W=extreme_only.max(),host_error=error(baseline,target),total_W=image.sum(),particle_peak_W=only.max(),
                write_particle_peak_W=write.max(),after_erase_particle_peak_W=erased.max(),
                baseline_W=baseline.sum(),particle_total_W=only.sum()))
            if label=='reference':
                maps[name+'_target']=target
                maps[name+'_retina']=image
                maps[name+'_particle']=only
                if name=='H':
                    maps.update(dn=local_dn.real,dk=local_dn.imag,cis=p)
    sensitivity=[]
    for alpha in (2,5,47,1966.7):
        for phi in (.0001,.001,.01):
            for k in (.01,.1,1):
                n,e,s,_=optics(phi,core_k=k)
                d=optics(phi,.5*2.4**3*923e-12*alpha*100*50,core_k=k)[0]-n
                # Perfect full-depth sinusoidal endpoint gate, from fully off to on.
                phase=np.pi*8e-6*abs(d)/WL
                sensitivity.append(dict(alpha=alpha,phi=phi,core_k=k,
                    transmission=np.exp(-e*8e-6),scatter_fraction=-np.expm1(-s*8e-6),
                    perfect_gate_order_W=READ*(phase/2)**2,endpoint_abs_dn=abs(d)))
    fig,ax=plt.subplots(1,4,figsize=(14,3),layout='constrained')
    for eta,curve in curves.items():
        ax[0].semilogx(pitch,curve,label=eta+' Pa s')
    ax[0].legend(); ax[0].set(xlabel='Period (µm)',ylabel='Amplitude after 50 ms')
    for a,key,title,scale in zip(ax[1:],['dn','H_particle','H_retina'],
            ['Local index change','MENP only (W/bin)','Host + MENP (pW/bin)'],[1,1,1e12]):
        fig.colorbar(a.imshow(maps[key]*scale),ax=a); a.set_title(title)
    fig.savefig(OUT/'response.png',dpi=160)
    np.savez_compressed(OUT/'maps.npz',pitch_um=pitch,**curves,**maps)
    _,hardware=coil()
    results=dict(images=records,sensitivity=sensitivity,coil=hardware,
        field_V_m=field,local_shell_dn=delta_shell,endpoint_dn=[differential.real,differential.imag],
        alpha_volume_m3=[a0.real,a0.imag],delta_alpha_m3=[(a1-a0).real,(a1-a0).imag],
        film_T=np.exp(-ext*8e-6),scatter_fraction=-np.expm1(-scatter*8e-6),
        threshold_W=[detection(a,.05) for a in (100,1000,10000)])
    (OUT/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))

if __name__=='__main__':
    simulate()
