"""Pupil wave reconstruction with geometric eikonal, helical phase and retinal FFT."""
import numpy as np
from .reflective_rays import rays
from .kim_film import bragg
from .reflective_response import response
from .curved_bayfol import retinal_field


def wave(stack,fit,design,port,field=(0.,0.),n=256,correction=True,eye=(0.,0.),wavelength=None,azimuth_rms=0.,correlation_mm=.5,seed=31):
    # Local exit pupil sampled on the eye plane after tracing the complete meniscus.
    w=stack[len(stack)//2]['laser'] if wavelength is None else wavelength
    k=2*np.pi/(w*1e-6)
    spacing=4/n
    ax=(np.arange(n)+.5-n/2)*spacing
    xx,yy=np.meshgrid(ax,ax)
    inside=xx**2+yy**2<=1.5**2
    points=np.stack([xx[inside],yy[inside]],axis=1)
    def trace(f):
        r=rays(f,eye,points,port_z=port['z'])
        central=rays(f,eye,np.zeros((1,2)),port_z=port['z'])
        chief=central['direct'][0]
        def opd(path,xy):
            eikonal=path-xy@chief[:2]+points@r['view'][:2]
            return eikonal-np.mean(eikonal)
        return r,opd(r['path'],r['xy']),opd(r['ghost_path'],r['ghost_xy'])
    r,path,gpath=trace(field)
    def basis(xy):
        x,y=(xy-np.array([port['x'],0.])).T
        return np.stack([x*0+1,x,y,x*x,x*y,y*y],axis=1)
    if correction:
        train,trainpath,_=trace((0,0))
        # Continuous quadratic relay correction fitted once to the central field.
        coeff=np.linalg.lstsq(basis(train['xy']),trainpath,rcond=None)[0]
        path-=basis(r['xy'])@coeff
        gpath-=basis(r['ghost_xy'])@coeff
    grid=np.linspace(0,70,281)
    from .reflective_rays import fresnel
    F=fresnel(np.cos(np.deg2rad(grid)),1,1.5)
    R,T=response('clc',w,grid,F,stack,fit,design['S3'],tilt=design['tilt_deg'])
    layer=min(stack,key=lambda s:abs(s['laser']-w))
    phase=np.unwrap(np.angle(bragg(w,layer['pitch']*fit[3]*np.sqrt(1-(np.sin(np.deg2rad(grid-design['tilt_deg']))/1.5)**2),
                                  layer['thickness'],layer['dn'])))
    def psf(xy,valid,opd,power,filmphase):
        keep=valid&(np.linalg.norm(xy-[port['x'],0],axis=1)<=port['radius'])
        a=np.zeros((n,n),complex)
        a[inside]=keep*np.sqrt(power)*np.exp(1j*(k*opd+filmphase))
        return abs(retinal_field(a))**2
    # Common physical field on the complete coated surface, sampled at ray hits.
    # Random Fourier features approximate a Gaussian spatial correlation function.
    rng=np.random.default_rng(seed)
    spatial=rng.normal(size=(2,40))/correlation_mm
    domain_phase=np.sqrt(2/40)*np.cos(r['surface'][:,:2]@spatial+rng.uniform(0,2*np.pi,40)).sum(axis=1)
    # The Bragg channel acquires twice the local in-plane director azimuth.
    bragg_phase=np.interp(r['angle'],grid,phase)+2*np.deg2rad(azimuth_rms)*domain_phase
    ordinary=np.interp(r['angle'],grid,F)
    special=np.maximum(0,np.interp(r['angle'],grid,R)-ordinary)
    primary=psf(r['xy'],r['valid'],path,ordinary,0.)+psf(r['xy'],r['valid'],path,special,bragg_phase)
    ghost=psf(r['ghost_xy'],r['ghost_valid'],gpath,np.interp(r['angle'],grid,T)*r['ghost_F']*
              np.interp(r['return_angle'],grid,T),0.)
    image=primary+ghost
    if image.sum()==0: return dict(visible=False),image
    otf=abs(np.fft.fft2(np.fft.ifftshift(image)))/image.sum()
    delta_deg=np.degrees(w*1e-6/(n*spacing))
    freq=np.fft.fftfreq(n,delta_deg)[:n//2]
    pixel_deg=np.degrees(.005/12)
    mtf=np.minimum(otf[0,:n//2],otf[:n//2,0])*np.sinc(freq*pixel_deg)
    cutoff=np.flatnonzero((mtf<.2)|(freq>=.5/pixel_deg))
    i=int(cutoff[0]) if len(cutoff) else len(freq)-1
    return dict(visible=True,field_deg=list(field),grid=n,correction=correction,
        azimuth_rms_deg=azimuth_rms,correlation_mm=correlation_mm,seed=seed,angular_pixel_deg=pixel_deg,MTF20_or_pixel_limit_cpd=float(freq[max(i-1,0)]),
        ghost_fraction=float(ghost.sum()/image.sum()),cycles_per_degree=freq.tolist(),MTF=mtf.tolist()),image
