"""Optimize reactive layers and a finite-aperture relay independently of validation data."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .reflective_rays import rays,disk
from .reflective_response import response,photopic,daylight


def port_design(temple):
    pupil=disk(65)
    # Fixed, ordinary lens mount. Finite relay budgets are identical across materials.
    samples=[(field,eye) for field in [(0,0),(-6,0),(6,0),(0,-4),(0,4)]
                         for eye in [(0,0),(-1,0),(1,0)]]
    base=[rays(f,e,pupil) for f,e in samples]
    def merit(x):
        cx,cz=x
        fractions=[]
        for r in base:
            xy=r['xy']+((cz+20)/r['direct'][:,2,None])*r['direct'][:,:2]
            radius=np.linalg.norm(xy-[cx,0],axis=1)
            fractions.append(np.mean(expit((3-radius)/.25)*r['valid']))
        return -.5*(np.mean(fractions)+np.min(fractions))
    bounds=[(17.,25.) if temple else (-12.,12.),(-28.,-12.)]
    best=min((minimize(merit,[cx,z],bounds=bounds,method='Powell') for cx in np.linspace(*bounds[0],2)
              for z in (-14,-24)),key=lambda r:r.fun)
    return dict(x=float(best.x[0]),z=float(best.x[1]),radius=3.,smooth_merit=float(-best.fun))


def layer(peak,d,p,n):
    concentration=np.interp(1/p,1/np.array([420.,350.,290.]),[8.,10.,12.])
    return dict(laser=peak,thickness=float(d),pitch=float(p),dn=float(n),
                cRM_wt_percent=float(concentration),mRM_wt_percent=25.,dRM_wt_percent=float(75-concentration))


def ambient(kind,stack,fit,angle=8.,eta=.75,tilt=0.,step=5.):
    w=np.arange(400.,701.,step)
    _,T=response(kind,w,angle,.04,stack,fit,0,eta,tilt)
    V=photopic(w)*daylight(w)
    return float(np.sum(T*V)/V.sum()*.96)


def optimize(peaks,fit,require_transmission=False):
    # Tie twisting power/composition to the measured pitch interval.
    # A common birefringence and a common tilt describe one host/process family.
    nominal=np.interp(peaks,[435,525,630],[290,350,420])
    bounds=[(.5,10.)]*len(peaks)+[(max(290,p*.93),min(420,p*1.07)) for p in nominal]+[
        (.8*fit[0],1.15*fit[0]),(-8.,8.),(-1.,1.)]
    def unpack(x):
        k=len(peaks)
        return [layer(f,x[i],x[k+i],x[-3]) for i,f in enumerate(peaks)]
    angles=np.array([3.,8.,15.])
    def objective(x):
        s=unpack(x)
        T=ambient('clc',s,fit,tilt=x[-2])
        rr=[response('clc',w,angles,.04,s,fit,x[-1],.75,x[-2])[0] for w in peaks]
        # Smooth surrogate for average and weakest-primary Weber contrast.
        R=np.array(rr)
        signal=(.5*R.mean()+.5*R.min())/T
        return -signal+90*max(.85-T,0)**2+.002*sum(b['thickness'] for b in s)+.0005*x[-2]**2
    best=None
    for initial in (1.5,4.):
        x0=np.r_[[initial]*len(peaks),nominal,fit[0],0.,.9]
        constraints=([dict(type='ineq',fun=lambda x:ambient('clc',unpack(x),fit,tilt=x[-2])-.85)] if require_transmission else [])
        res=minimize(objective,x0,method='SLSQP',bounds=bounds,constraints=constraints,options={'maxiter':55,'ftol':2e-6})
        if best is None or res.fun<best.fun: best=res
    s=unpack(best.x)
    return dict(layers=s,tilt_deg=float(best.x[-2]),S3=float(best.x[-1]),success=bool(best.success),
                objective=float(best.fun),ambient_T=ambient('clc',s,fit,tilt=best.x[-2]),
                meets_scene_target=ambient('clc',s,fit,tilt=best.x[-2])>=.85-1e-8)


def maps(stack,fit,design,kind,port,background=300.,radiance=800.,tracked=False,folded=True):
    # Spectral/angle response tables amortize the microscopic model over full-lens rays.
    angles=np.linspace(0,65,261)
    from .reflective_rays import fresnel
    F=fresnel(np.cos(np.deg2rad(angles)),1,1.5)
    peaks=[s['laser'] for s in stack]
    power=[response(kind,w,angles,F,stack,fit,design['S3'],.75,design['tilt_deg']) for w in peaks]
    back=[response(kind,w,angles,F,stack,fit,0.,.75,design['tilt_deg'])[1] for w in peaks]
    scene=ambient(kind,stack,fit,tilt=design['tilt_deg'])
    pupil=disk(81)
    axis=rays([0,0],[0,0],np.zeros((1,2)),port_z=port['z'])['direct'][0]
    fxs=np.arange(-16,17,2); fys=np.arange(-12,13,2)
    pos=np.arange(-4,4.1,1.)
    # Full field map at nominal eye; full 2D eyebox tested at five image fields.
    def sample(f,e):
        rr=rays(f,e,pupil,port_z=port['z'])
        center=np.array([port['x'],0.])
        if tracked:
            # Exit pupil translation in an actuated relay, calibrated by reverse chief rays.
            # 15 ms delay under 60 deg/s gaze rotation; limited +/-3 mm actuator.
            estimated=np.asarray(e)-[13*np.sin(np.deg2rad(.015*60)),0]
            tracked_chief=rays([0,0],estimated,np.zeros((1,2)),port_z=port['z'])
            central=rays([0,0],[0,0],np.zeros((1,2)),port_z=port['z'])
            center+=np.clip((tracked_chief['xy']-central['xy'])[0],-3,3)
        def mask(xy,d,valid):
            return valid&(np.linalg.norm(xy-center,axis=1)<=port['radius'])&(d@axis>=np.cos(np.deg2rad(16)))
        direct=mask(rr['xy'],rr['direct'],rr['valid'])
        ghost=mask(rr['ghost_xy'],rr['ghost_dir'],rr['ghost_valid'])
        gains=[]; ghosts=[]
        for (R,T),T2 in zip(power,back):
            gains.append(np.mean(direct*np.interp(rr['angle'],angles,R)))
            ghosts.append(np.mean(ghost*np.interp(rr['angle'],angles,T)*rr['ghost_F']*
                                  np.interp(rr['return_angle'],angles,T2)))
        injection,eye_pass=(.30,.70) if folded else (1.,1.)
        add=radiance*injection*eye_pass*np.mean(gains)
        veil=radiance*injection*eye_pass*np.mean(ghosts)
        return [float(np.mean(direct)),*gains,*ghosts,add/(background*scene*eye_pass+veil+.001*radiance*eye_pass*injection)]
    field=np.array([[sample([x,y],[0,0]) for x in fxs] for y in fys])
    eye=np.array([[min(sample(f,[x,y])[-1] for f in [(0,0),(-4,-2),(-4,2),(4,-2),(4,2)])
                  for x in pos] for y in pos])
    center=field[len(fys)//2,len(fxs)//2]
    usable=(field[:,:,-1]>=.1)&(field[:,:,0]>=.5)&(field[:,:,1:1+len(peaks)].min(axis=2)>=.5*max(center[1:1+len(peaks)].min(),1e-9))
    def rectangle(ok,x,y,shape=None):
        sizes=[(2*a,2*b) for a in x[x>=0] for b in y[y>=0] if
               (not shape or (a>0 and abs(b/a-shape)<=.26)) and
               np.all(ok[np.ix_(abs(y)<=b,abs(x)<=a)])]
        return list(map(float,max(sizes,key=lambda v:v[0]*v[1],default=(0,0))))
    return dict(field_deg_x=fxs.tolist(),field_deg_y=fys.tolist(),eye_mm=pos.tolist(),
        field_samples=field.tolist(),eyebox_contrast=eye.tolist(),center=center.tolist(),
        ambient_T=scene,system_ambient_T=scene*(.7 if folded else 1),geometric_fov_deg=rectangle(field[:,:,0]>=.5,fxs,fys,.75),centered_fov_deg=rectangle(usable,fxs,fys,.75),
        eyebox_mm=rectangle(eye>=.1,pos,pos),background_cd_m2=background)
