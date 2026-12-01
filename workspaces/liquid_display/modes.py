"""Boundary control, incoherent retinal ray bundles and coherent diffraction. SI units."""
import numpy as np
from scipy.special import erf
from scipy.linalg import svd
from scipy.optimize import lsq_linear
from scipy.ndimage import gaussian_filter

PUPIL=.0015
RELIEF=.014
WAVE=532e-9
RETINA=.017


def rim_field(xy,ports,radius=.024):
    """Real in-plane electric field per volt on a disk with piecewise held rim electrodes."""
    z=(xy[:,0]+1j*xy[:,1])/radius
    theta=2*np.pi*np.arange(ports)/ports
    m=np.arange(1,ports*4)
    coeff=2/ports*np.sinc(m/ports)[:,None]*np.exp(-1j*m[:,None]*theta)
    analytic=-(z[:,None]**(m-1)*m)@coeff/radius
    return np.stack([analytic.real,-analytic.imag],axis=1)


def lens_grid(n,fov,eye):
    x=RELIEF*np.tan(np.deg2rad(np.linspace(-fov/2,fov/2,n)))
    xx,yy=np.meshgrid(x,x)
    return np.column_stack([xx.ravel(),yy.ravel()])+eye


def pupil_bundle(n=49):
    i=np.arange(n)+.5
    phase=i*np.pi*(3-np.sqrt(5))
    return PUPIL*np.sqrt(i/n)[:,None]*np.column_stack([np.cos(phase),np.sin(phase)])


def ray_operator(n,fov,focus,eye,gaze,beam=False,samples=49):
    """Image bins from incoherent ray bundles emitted by the curved liquid film."""
    pos=lens_grid(n,fov,np.zeros(2))
    focus_term=0 if np.isinf(focus) else 1/focus
    gaze=np.deg2rad(gaze)
    eye=np.asarray(eye)+.013*np.sin(gaze)
    offsets=pupil_bundle(samples)
    # Surface z varies with radial sag, positive separation is bounded by geometry.
    relief=RELIEF+(pos**2).sum(1)/(.080+np.sqrt(.080**2-(pos**2).sum(1)))
    axes=np.linspace(-fov/2,fov/2,n)
    step=axes[1]-axes[0]
    if beam:
        # Required counterfactual: emitter directs rays at the curvature of the virtual plane.
        direction=pos[:,None,:]/RELIEF-(offsets[None,:,:]+eye)*focus_term
        weights=np.exp(-((offsets[None,:,:]+eye)**2).sum(2)/(2*.002**2))
        weights=np.broadcast_to(weights,(len(pos),samples))
    else:
        direction=(pos[:,None,:]-(offsets[None,:,:]+eye))/relief[:,None,None]
        cos=1/np.sqrt(1+(direction**2).sum(2))
        # Surface-normal dipole redistribution is modeled separately from the ray origin.
        weights=cos**4
    # Ideal eye refocus plus a small illustrative asymmetric aberration.
    error=2.5e-4*(offsets/PUPIL)**3
    angle=np.rad2deg(np.arctan(direction+offsets[None,:,:]*focus_term+error))-np.rad2deg(gaze)
    b=np.floor((angle-axes[0])/step+.5).astype(int)
    valid=(b>=0).all(2)&(b<n).all(2)
    indices,cells=np.nonzero(valid)
    mat=np.zeros((n*n,n*n))
    np.add.at(mat,(b[indices,cells,1]*n+b[indices,cells,0],indices),weights[indices,cells]/samples)
    return mat


def target(n):
    x,y=np.meshgrid(np.linspace(-1,1,n),np.linspace(-1,1,n))
    return ((abs(abs(x)-.53)<.11)&(abs(y)<.63)|
            ((abs(y)<.09)&(abs(x)<.65))).astype(float).ravel()


def reconstruct(A,n):
    y=target(n)
    peak=np.linalg.norm(A,axis=1).max()
    if peak==0:
        return y.reshape(n,n),np.zeros((n,n)),dict(correlation=0.,contrast=0.,rank=0)
    # Signed perturbations around a uniform illuminated bias. Total drive is bounded.
    A=A/peak
    desired=y-y.mean()
    fit=lsq_linear(A,desired,bounds=(-1,1),lsmr_tol='auto',max_iter=100)
    image=A@fit.x
    on=image[y>0].mean()
    off=image[y==0].mean()
    s=np.linalg.svd(A,compute_uv=False)
    retained=s[s>=.01*s[0]]
    return y.reshape(n,n),image.reshape(n,n),dict(
        correlation=float(np.corrcoef(image,y)[0,1]) if image.std()>1e-14 else 0.,
        contrast=float(on-off),rank=len(retained),condition=float(retained[0]/retained[-1]),
        singular_values=(s/s[0]).tolist())


def mrank(A):
    s=np.linalg.svd(A,compute_uv=False)
    if not len(s) or s[0]<1e-14:
        return dict(rank_1pct=0,rank_01pct=0,condition=None,stable_rank=0.,entropy_rank=0.,singular_values=[])
    p=s*s/(s*s).sum()
    sig=s[s>=.01*s[0]]
    return dict(rank_1pct=len(sig),rank_01pct=int(np.sum(s>=.001*s[0])),
        condition=float(sig[0]/sig[-1]),stable_rank=float((s*s).sum()/s[0]**2),
        entropy_rank=float(np.exp(-np.sum(p[p>0]*np.log(p[p>0])))),singular_values=(s/s[0]).tolist())


def run_modes():
    n=16
    shape=lens_grid(n,15,np.zeros(2))
    local=rim_field(shape,24)
    # Linearized Kerr response about a uniform bias, with two fixed in-plane
    # polarization analyzers. No electrical addressing at the particle scale.
    E=local[:,0]
    # Four overlapping spectral responses and one- or two-axis rim drives.
    f=np.array([5,15,55,180.])
    tones=np.geomspace(1,300,12)
    F=1/(1+1j*tones[:,None]/f)
    joint=np.kron(F.T,E)
    U,S,_=svd(E,full_matrices=False)
    mode_maps=U[:,:8].T.reshape(8,n,n)
    bandwidth=[]
    for hz in (0,1,5,15,30,60,120,300):
        gain=1/np.sqrt(1+(hz/f)**2)
        stat=mrank(np.kron((F*gain).T,E))
        amplitude=abs(np.kron((F*gain).T,E)).max()/abs(joint).max()
        bandwidth.append(dict(hz=hz,relative_peak=float(amplitude),**stat))
    results=dict(bandwidth=bandwidth,uniform_pump=mrank(np.ones((n*n,1))),rim=mrank(E),frequency=mrank(F),
                 multiplex=mrank(joint),finite_control_bandwidth_hz=f.tolist())
    maps={}
    for fov in (15,30,60,90):
        candidate=[]
        for dist in (.5,1.,np.inf):
            for eye,gaze in [([0,0],[0,0]),([.0015,0],[5,0]),([.003,0],[10,0])]:
                A=ray_operator(n,fov,dist,np.array(eye),gaze)
                control=rim_field(lens_grid(n,fov,np.zeros(2)),24)[:,0]
                B=A@control
                stat=mrank(B)
                candidate.append(dict(distance_m=None if np.isinf(dist) else dist,eye_mm=(1000*np.array(eye)).tolist(),
                    gaze_deg=gaze,control=stat,center_flux=float(A[:,n*n//2+n//2].sum())))
                if fov==15 and np.isinf(dist) and gaze==[0,0]:
                    ideal=ray_operator(n,fov,dist,np.zeros(2),[0,0],beam=True)
                    for key,M in [('rim_liquid',B),('uniform_pump',A@np.ones((n*n,1))),
                                  ('perfect_pixel_positions',A),('ideal_light_field',ideal)]:
                        y,image,fit=reconstruct(M,n)
                        maps[key]=dict(target=y,image=image,fit=fit)
        results[str(fov)]=candidate
    # Measure calibration transfer as the eye moves. Frozen inverse versus recalibration.
    train=ray_operator(n,15,np.inf,np.zeros(2),[0,0])@E
    scale=np.linalg.norm(train,axis=1).max()
    desired=target(n)-target(n).mean()
    w=lsq_linear(train/scale,desired,bounds=(-1,1)).x
    transfer=[]
    for offset in (0.,.5,1.,2.,3.):
        shift=np.array([offset*1e-3,0.])
        B=ray_operator(n,15,np.inf,shift,[0,0])@E
        _,_,fresh=reconstruct(B,n)
        pred=B@w/scale
        tracking=ray_operator(n,15,np.inf,shift,[0,0],beam=True)
        transfer.append(dict(eye_offset_mm=offset,frozen_rmse=float(np.sqrt(np.mean((pred-desired)**2))),
            recalibrated_correlation=fresh['correlation'],ideal_lightfield_mean_capture=float(tracking.sum(0).mean())))
    results['dynamic_calibration']=transfer
    return results,maps,mode_maps
