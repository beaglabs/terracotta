"""Fixed dilute ferrite/gold mixture in squalane, glass-air geometry at normal incidence."""
import json
import numpy as np
import mlx.core as mx
from scipy.constants import epsilon_0, Boltzmann
from .guest_host import HERE, edge

def run():
    w, ferr_plane, ferr_normal = np.loadtxt(HERE/'ferrite_extinction.csv',delimiter=',',skiprows=1).T
    nk=np.loadtxt(HERE/'gold_jc_subset.dat')
    gold=(np.interp(w,1000*nk[:,0],nk[:,1])+1j*np.interp(w,1000*nk[:,0],nk[:,2]))**2
    n=1.45
    volume=np.pi*75*25**2/6
    ecc=np.sqrt(1-(25/75)**2)
    dep=(1-ecc**2)*(np.log((1+ecc)/(1-ecc))-2*ecc)/(2*ecc**3)
    deps=np.array([(1-dep)/2,dep])
    k=2*np.pi*n/w
    alpha=volume*(gold-n*n)/(n*n+deps[:,None]*(gold-n*n))
    alpha/=1-1j*k**3*alpha/(6*np.pi)
    fractions=np.array([.993,.0065,.0005])/np.array([.81,5.3,19.3])
    fractions/=sum(fractions)
    go=k*alpha.imag*1750*fractions[2]/volume
    fe=np.array([ferr_plane,ferr_normal])*1.75e-6*fractions[1]/.0006
    z, weights=np.polynomial.legendre.leggauss(72)
    phi=np.arange(96)*2*np.pi/96
    x=np.sqrt(1-z[:,None]**2)*np.cos(phi)
    y=np.sqrt(1-z[:,None]**2)*np.sin(phi)
    def optical(energy,depth):
        weights2=weights[:,None]*np.exp(energy-np.max(energy))*np.ones_like(x)
        moments=np.array([np.sum(weights2*v**2)/weights2.sum() for v in (x,y)])
        return depth[0]+moments[:,None]*(depth[1]-depth[0])
    kt=Boltzmann*298
    field=edge(4000)['field_V_m'][2]
    electric=epsilon_0*n*n*volume*1e-27*np.diff(1/deps)[0]*field**2/(2*kt)
    # Conducting oblate spheroid is a sensitivity limit for core dielectric torque.
    ob=np.sqrt((70/5)**2-1)
    lz=(1+ob**2)*(ob-np.arctan(ob))/ob**3
    f_e=epsilon_0*n*n*np.pi*70**2*5/6*1e-27*(1/lz-2/(1-lz))*field**2/(2*kt)
    rows=[]
    for moment in (1.7e-18,3e-18):
        for screening,cross in ((1,0),(1,1),(.5,1),(0,1)):
            def spectrum(b,e):
                g=optical(electric*(e*screening*x)**2,go)
                f=optical(moment*.005*b*z[:,None]/kt + cross*f_e*(e*screening*x)**2,fe)
                return .916*np.mean(np.exp(-g-f),axis=0),g+f
            commands=[[b,e] for b in (0,.5,1) for e in (0,.5,1)]
            cpu,depth=zip(*(spectrum(*u) for u in commands))
            gpu=np.array(.916*mx.mean(mx.exp(-mx.array(np.array(depth))),axis=1))
            assert np.max(abs(gpu-cpu))<2e-7
            h=.001
            j=np.column_stack([(spectrum(.5+h,.5)[0]-spectrum(.5-h,.5)[0])/(2*h),
                               (spectrum(.5,.5+h)[0]-spectrum(.5,.5-h)[0])/(2*h)])
            sig=np.linalg.svd(j/np.sqrt(len(w)),compute_uv=False)*100
            rows.append(dict(moment=moment,field_fraction=screening,ferrite_cross_fraction=cross,
                             commands=commands,T=gpu.tolist(),J=j.tolist(),s_pp=sig.tolist()))
    return dict(nm=w.tolist(),electric_energy_kT=electric,ferrite_electric_bound_kT=f_e,
                gold_depth=go.tolist(),ferrite_depth=fe.tolist(),volume_fractions=fractions.tolist(),cases=rows)
if __name__=='__main__':
    (HERE/'passive_populations.json').write_text(json.dumps(run()))
