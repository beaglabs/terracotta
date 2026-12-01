"""Bounded two-population equilibrium calculation for the magnetic reference film."""
import json
import numpy as np
from scipy.constants import epsilon_0, mu_0
from scipy.integrate import solve_bvp
from .guest_host import HERE, NM, axes, edge

H = 1.75e-6
K = 12e-12
FIELD = edge(4000)["field_V_m"][2]

def equilibrium(b, e, direction, magnetization, coupling_scale=1.0):
    # b and e normalize the field amplitudes to 5 mT and 4 kV rail potential.
    mb = .005*b*magnetization
    demag = mu_0*magnetization**2
    lock = coupling_scale*140*demag
    dielectric = epsilon_0*14.1*(FIELD*e)**2
    def platelet(n):
        m = n.copy()
        for _ in range(12):
            torque = lock*np.sin(2*(m-n))/2 + mb*np.sin(m-direction)-demag*np.sin(2*m)/2
            stiffness = lock*np.cos(2*(m-n))+mb*np.cos(m-direction)-demag*np.cos(2*m)
            m -= torque/stiffness
        return m
    def ode(x,y):
        n = y[0]
        return np.vstack((y[1], H**2/K*(lock*np.sin(2*(n-platelet(n)))/2-dielectric*np.sin(2*n)/2)))
    def bc(l,r):
        return [l[1]+H/K*5e-6*np.sin(2*l[0])/2,r[1]+H/K*10e-6*np.sin(2*r[0])/2]
    x=np.linspace(0,1,81)
    candidates=[]
    for start in (.12,.65,1.35):
        sol=solve_bvp(ode,bc,x,[start*(1-.45*x),np.full_like(x,-.45*start)],tol=1e-7)
        if not sol.success:
            continue
        n, slope=sol.sol(x)
        m=platelet(n)
        energy=np.trapezoid(K/2*(slope/H)**2 - dielectric*np.sin(n)**2/2
                            - lock*np.cos(m-n)**2/2 - mb*np.cos(m-direction)
                            +demag*np.cos(m)**2/2,x)*H
        energy+=(5e-6*np.cos(n[0])**2+10e-6*np.sin(n[-1])**2)/2
        candidates.append((energy,n,m))
    _,n,m=min(candidates,key=lambda v:v[0])
    return np.array([np.trapezoid(np.sin(a)**2,x) for a in (n,m)])

def run():
    import mlx.core as mx
    result={}
    for M in (150,200):
        for direction in (0,np.pi/2):
            def state(b,e):
                return equilibrium(b,e,direction,M)
            commands=[(b,e) for b in (0,.5,1) for e in (0,.5,1)]
            p=np.array([state(*u) for u in commands])
            h=.001
            dp=np.column_stack(((state(.5+h,.5)-state(.5-h,.5))/(2*h),
                                (state(.5,.5+h)-state(.5,.5-h))/(2*h)))
            cases={}
            for label,w1,w3,attached in [('AQ1',1.5,0,0),('paired',.75,.75,0),
                                         ('paired_bound',.75,.75,.05),('trace_bound',1.5,.03,.03)]:
                free=axes((w1,w3-attached),1.75)
                bound=axes((0,attached),1.75)
                base=free[:,0]+bound[:,0]
                coeff=np.stack((free[:,1]-free[:,0],bound[:,1]-bound[:,0]))
                t=np.array(.458*(mx.exp(-mx.array(base))+mx.exp(-mx.array(base)-mx.array(p)@mx.array(coeff))))
                cpu=.458*(np.exp(-base)+np.exp(-base-p@coeff))
                assert np.max(abs(cpu-t))<2e-7
                j=-.458*np.exp(-base-p[4]@coeff)[:,None]*(coeff.T@dp)
                singular=np.linalg.svd(j/np.sqrt(len(NM)),compute_uv=False)
                cases[label]=dict(T=t.tolist(),J=j.tolist(),rms_singular_pp=(100*singular).tolist())
            result[f'{M}_{direction:.3f}']=dict(commands=commands,orientation=p.tolist(),cases=cases)
    return dict(nm=NM.tolist(),results=result)

if __name__=="__main__":
    (HERE/"spectral_populations.json").write_text(json.dumps(run()))
