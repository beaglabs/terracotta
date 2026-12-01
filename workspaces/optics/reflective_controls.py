"""Fixed published chemistry controls and independent vector checks on ideal helices."""
import numpy as np
from scipy.optimize import minimize
from .reflective_design import layer,ambient
from .reflective_response import response
from .kim_film import bragg
from workspaces.materials.collective import columns,dielectric


def fixed_control(fit,peaks,pitches):
    def layers(ds):return [layer(w,d,p,fit[0]) for w,d,p in zip(peaks,ds,pitches)]
    def clarity(ds):return ambient('clc',layers(ds),fit)
    def brightness(ds):
        st=layers(ds)
        vals=[response('clc',w,np.array([3.,8.,15.]),.04,st,fit,1,.75)[0] for w in peaks]
        return float(.5*np.min(vals)+.5*np.mean(vals))
    ds=minimize(lambda x:-brightness(x),np.ones(len(peaks)),bounds=[(.25,10.)]*len(peaks),
                constraints=[dict(type='ineq',fun=lambda x:clarity(x)-.85)],method='SLSQP',
                options={'ftol':1e-8,'maxiter':100})
    result=[]
    for name,x in [('published',np.full(len(peaks),10.)),('thin',ds.x)]:
        st=layers(x)
        result.append(dict(name=name,layers=st,ambient_T=clarity(x),R_matched_8deg=[
            float(response('clc',w,8.,.04,st,fit,1)[0]) for w in peaks],optimization_success=bool(ds.success)))
    return result


def controls(fit):
    checks=[]
    for depth in (1.,10.):
        for resolution in (24,48):
            n=round(depth*1000/350*resolution)
            phase=2*np.pi*(np.arange(n)+.5)*depth*1000/(350*n)
            d=np.stack([np.cos(phase),np.sin(phase),np.zeros(n)],axis=1)[:,None,:]
            eps=dielectric(d,1.5-fit[0]/2,1.5+fit[0]/2)
            for w in (480,510,525,532,550,580):
                r,t=columns(eps,depth,w/1000)
                circ=np.array([1,1j])/np.sqrt(2)
                R=[float((abs(r[0]@e)**2).sum()) for e in [circ,circ.conj()]]
                T=[float(1.5*(abs(t[0]@e)**2).sum()) for e in [circ,circ.conj()]]
                checks.append(dict(depth_um=depth,slices_per_pitch=resolution,wavelength_nm=w,
                    R_circular=R,T_circular=T,coupled_matched=float(abs(bragg(w,350.,depth,fit[0]))**2),
                    max_balance_error=float(np.max(abs(np.array(R)+T-1)))))
    return dict(green=fixed_control(fit,[532.],[350.]),rgb=fixed_control(fit,[450.,532.,630.],[290.,350.,420.]),
                uniform_helix_maxwell=checks)
