"""Uncalibrated shear/anchoring sensitivity for the helix-axis tilt in an open film."""
import numpy as np
from scipy.integrate import solve_ivp
from .reflective_response import response


def shear_sweep(fit,layer):
    # Dissipative continuum surrogate for helix-axis tilt; coefficients expressed
    # relative to K/d and gamma*d^2/K. Molecular anchoring and helix angle are distinct.
    rows=[]
    for bulk_flow in (0.,1.,10.,100.):
        for substrate in (.1,1.,10.):
            for freeze_delay in (.01,1.):
                points=24
                dx=1/points
                rng=np.random.default_rng(61)
                initial=rng.uniform(-np.pi/2,np.pi/2,(5,points))
                def relax(t,y,flow):
                    a=y.reshape(initial.shape)
                    # Nematic nearest-neighbor elasticity; free azimuth represented by signed tilt.
                    tor=.5*np.sin(2*np.diff(a,axis=1))/dx**2
                    f=-.5*flow*np.sin(2*a)
                    f[:,:-1]+=tor;f[:,1:]-=tor
                    f[:,0]-=.5*substrate*np.sin(2*a[:,0])/dx
                    f[:,-1]-=.5*np.sin(2*(a[:,-1]-np.pi/2))/dx
                    return f.ravel()
                y=solve_ivp(relax,(0,.5),initial.ravel(),args=(bulk_flow,),method='LSODA').y[:,-1]
                y=solve_ivp(relax,(0,freeze_delay),y,args=(0.,),method='LSODA').y[:,-1].reshape(initial.shape)
                tilt=np.degrees(np.arccos(np.clip(abs(np.cos(y)),0,1)))
                aligned=np.mean(tilt<10,axis=1)
                rows.append(dict(dimensionless_shear=bulk_flow,substrate_Wd_over_K=substrate,
                    air_Wd_over_K=1.,freeze_delay_elastic_times=freeze_delay,
                    mean_tilt_deg=float(tilt.mean()),fraction_within_10deg=float(aligned.mean()),
                    domain_range= [float(aligned.min()),float(aligned.max())]))
    return rows
