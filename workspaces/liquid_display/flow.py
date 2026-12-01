"""Meridional thin-film flow on an exposed spherical lens. SI units."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags
from scipy.special import expit

R=.080
L=.036
G=9.81
KB=1.380649e-23
HOURS=np.array([0,1,8,24.])


def evolve(card,n,seed,temp,disturb=True):
    """Conservative lubrication with a precursor and open lower ghost cell."""
    dx=L/n
    x=(np.arange(n)+.5)*dx-L/2
    radius=card['radius_nm']*1e-9
    rho=card['density']
    viscosity=card['viscosity']*np.exp(card['temp_K']*(1/temp-1/298.15))
    sigma=card['surface_tension']
    local_gravity=G*np.cos(x/R)
    h0=card['thickness_um']*1e-6
    precursor=.15e-6
    rng=np.random.default_rng(seed)
    phase=rng.uniform(0,2*np.pi,6)
    initial=1+.05*np.cos(2*np.pi*x/L+phase[0])+.025*np.cos(6*np.pi*x/L+phase[1])
    lap=diags([1.,1.,1.,1.,1.],[-2,-1,0,1,2],shape=(n,n),format='csc')
    theta=np.deg2rad(card['contact_deg'])
    # Potential minimum yields the specified small-slope equilibrium contact angle.
    A=5*sigma*precursor**2*theta**2/3
    vol_loss=card['evap_um_day']*1e-6/86400
    def rhs(t,y):
        h=np.maximum(y*h0,.55*precursor)
        padded=np.pad(h,1,mode='edge')
        pressure=-sigma*np.diff(padded,n=2)/dx**2+A*((precursor/h)**3-(precursor/h)**6)/precursor**3
        hface=(h[:-1]+h[1:])/2
        force=rho*(local_gravity[:-1]+local_gravity[1:])/2-np.diff(pressure)/dx
        kick=np.exp(-((t-3600)/4)**2) if disturb else 0.
        shear=abs(force)*hface/viscosity
        mu=viscosity*(1+(card['relaxation_s']*shear)**2)**((card['power_index']-1)/2)
        # Terminal mobility uses the zero-shear viscosity. Carreau time is a
        # steady-flow proxy. Maxwell transient is applied to the imposed kick.
        qe=hface**3*force/(3*mu)+kick*hface**2*.025/(2*(1+card['relaxation_s']/4))
        bottom=rho*local_gravity[-1]*h[-1]**3/(3*viscosity)
        return (-np.diff(np.r_[0,qe,bottom])/dx-vol_loss*(1-np.minimum(1,precursor/h)))/h0
    # Split at the prescribed disturbance to avoid stepping across the short pulse.
    if disturb:
        breaks=[0,3584,3600,3616,28800,86400]
    else:
        breaks=[0,3600,28800,86400]
    y=initial
    snapshots={0:initial*h0}
    for start,end in zip(breaks,breaks[1:]):
        sol=solve_ivp(rhs,(start,end),y,method='BDF',jac_sparsity=lap,rtol=2e-6,atol=2e-8,
                      max_step=1 if 3584<=start<3616 else 480)
        if not sol.success:
            raise RuntimeError(sol.message)
        y=sol.y[:,-1]
        if end in (3600,28800,86400):
            snapshots[end]=y*h0
    h=np.array([snapshots[int(t*3600)] for t in HOURS])
    D=KB*temp/(6*np.pi*viscosity*radius)
    settling=2*card['density_excess']*G*radius**2/(9*viscosity)
    fraction=card['volume_fraction']
    count=fraction/(4*np.pi*radius**3/3)
    sticking=card['sticking']
    aggregation_tau=1/max(8*KB*temp/(3*viscosity)*count*sticking,1e-25)
    # Brownian relaxation of a seeded nematic texture with thermal disorder.
    tau_orient=4*np.pi*viscosity*radius**3/(KB*temp)
    molecular_tau=card['rot_viscosity']*h0*h0/(np.pi**2*card['elastic_pN']*1e-12)
    S=np.exp(-HOURS[:,None]*3600/max(molecular_tau,1e-9))*.35+card['equilibrium_order']
    S=np.broadcast_to(S,(len(HOURS),n)).copy()
    cluster=(1+3600*HOURS/aggregation_tau)**(1/3)
    return dict(x=x,heights=h,order=S,cluster=cluster,viscosity=viscosity,D=D,
                sedimentation_m=settling*HOURS*3600,
                brownian_rms_m=np.sqrt(2*D*HOURS*3600),aggregation_s=aggregation_tau,
                rotational_brownian_s=tau_orient,molecular_relaxation_s=molecular_tau)


def summary(result,card):
    h=result['heights']
    ref=card['thickness_um']
    return [dict(hours=float(t),mean_um=float(v.mean()*1e6),cv=float(v.std()/v.mean()),
                 area_within_10pct=float(np.mean(abs(v*1e6-ref)<.1*ref)),
                 mass_remaining=float(v.sum()/h[0].sum()),order=float(s.mean()),
                 sedimentation_um=float(z*1e6),brownian_rms_um=float(b*1e6),cluster_radius_ratio=float(c))
            for t,v,s,z,b,c in zip(HOURS,h,result['order'],result['sedimentation_m'],
                                    result['brownian_rms_m'],result['cluster'])]
