"""Two-dimensional spherical-cap lubrication check for the viscous finalists."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import coo_matrix
from .flow import R,G


def evolve_surface(card,n,seed=31):
    h0=card['thickness_um']*1e-6
    dx=.036/n
    nx=int(np.ceil(.048/dx))
    x=(np.arange(nx)+.5-nx/2)*dx
    y=(np.arange(n)+.5-n/2)*dx
    X,Y=np.meshgrid(x,y)
    valid=(X/.024)**2+(Y/.018)**2<=1.
    ids=np.full(valid.shape,-1)
    ids[valid]=np.arange(valid.sum())
    # Finite volume faces on the projected spherical surface. Project gravity
    # onto the local tangent. Metric corrections beyond this term enter at O(slope^2).
    edges=[]
    for i,j in ((0,1),(1,0)):
        gate=(ids>=0)&(np.roll(ids,(-i,-j),axis=(0,1))>=0)
        if i: gate[-1]=False
        if j: gate[:,-1]=False
        a=ids[gate];b=np.roll(ids,(-i,-j),axis=(0,1))[gate]
        edges.append((a,b,i))
    pairs=np.concatenate([np.stack([a,b],axis=1) for a,b,_ in edges])
    rows=np.r_[pairs[:,0],pairs[:,1]]
    cols=np.r_[pairs[:,1],pairs[:,0]]
    m=len(X[valid])
    neighbor=coo_matrix((np.ones(len(rows)),(rows,cols)),shape=(m,m)).tocsr()
    stencil=(neighbor@neighbor+neighbor).astype(bool).tocsc()
    coords=np.c_[X[valid],Y[valid]]
    drain=(valid&~np.roll(valid,-1,axis=0))
    drain[-1]=valid[-1]
    drain=drain[valid]
    rng=np.random.default_rng(seed)
    initial=1.+.06*np.sin(2*np.pi*coords[:,1]/.036)+.05*np.sin(2*np.pi*coords[:,0]/.024+rng.uniform(0,2*np.pi))
    a,b=pairs.T
    midpoint=(coords[a]+coords[b])/2
    vert=np.r_[np.zeros(len(edges[0][0])),np.ones(len(edges[1][0]))]
    gravity=G*(vert-midpoint[:,1]*np.where(vert>0,midpoint[:,1],midpoint[:,0])/R**2)
    coeff=card['density'];mu=card['viscosity'];sigma=card['surface_tension']
    epsilon=.15e-6
    amp=5*sigma*epsilon**2*np.deg2rad(card['contact_deg'])**2/3
    loss=card['evap_um_day']*1e-6/86400
    def force(t,v):
        h=np.maximum(v*h0,.55*epsilon)
        face=(h[a]+h[b])*.5
        slope=(h[b]-h[a])/dx**2
        lap=np.bincount(a,slope,m)-np.bincount(b,slope,m)
        p=-sigma*lap+amp*((epsilon/h)**3-(epsilon/h)**6)/epsilon**3
        grad=coeff*gravity-(p[b]-p[a])/dx
        shear=np.abs(grad)*face/mu
        viscosity=mu*(1+(shear*card['relaxation_s'])**2)**((card['power_index']-1)/2)
        q=face**3*grad/(3*viscosity*dx)
        transport=np.bincount(b,q,m)-np.bincount(a,q,m)
        transport-=drain*coeff*G*h**3/(3*mu*dx)
        return (transport-loss*(1-np.minimum(1,epsilon/h)))/h0
    sol=solve_ivp(force,[0,86400],initial,t_eval=np.array([0,1,8,24])*3600,
                  method='BDF',jac_sparsity=stencil,rtol=2e-6,atol=2e-8,max_step=480)
    if not sol.success: raise RuntimeError(sol.message)
    plane=np.full((4,*X.shape),np.nan)
    plane[:,valid]=sol.y.T*h0
    uniform=np.mean(abs(sol.y.T-1)<.1,axis=1)
    return dict(x=x,y=y,thickness=plane,relative_mass=sol.y.mean(0)/sol.y.mean(0)[0],
                area_in_tolerance=uniform)


def study(out,config):
    rows=[]
    for name in ('inp_viscous_carrier','supramolecular_carrier'):
        for n in (28,40):
            c=config['common']|config['candidates'][name]
            r=evolve_surface(c,n)
            np.savez_compressed(out/f'{name}-{n}-2d.npz',**r)
            rows.append(dict(name=name,grid=n,mass=r['relative_mass'].tolist(),
                             area_in_tolerance=r['area_in_tolerance'].tolist()))
    return rows
