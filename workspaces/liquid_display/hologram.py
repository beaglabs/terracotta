"""Counterfactual phase-only pupil hologram and exposed-film phase-error sensitivity."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .modes import WAVE,PUPIL,target


def study(out):
    n=256
    dx=.004/n
    x=(np.arange(n)-n//2)*dx
    X,Y=np.meshgrid(x,x)
    aperture=X*X+Y*Y<PUPIL**2
    rng=np.random.default_rng(73)
    def ft(x):
        return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(x),norm='ortho'))
    def it(x):
        return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(x),norm='ortho'))
    # Small virtual test glyph in angular-frequency coordinates. Operations on
    # an ideal controllable phase plane illustrate required hardware only.
    ideal=np.zeros((n,n))
    symbol=target(16).reshape(16,16)
    ideal[120:136,120:136]=symbol
    goal=np.sqrt(ideal)
    wave=aperture*np.exp(2j*np.pi*rng.uniform(0,1,(n,n)))
    for _ in range(70):
        phase=np.angle(ft(wave))
        wave=aperture*np.exp(1j*np.angle(it(goal*np.exp(1j*phase))))
    error=gaussian_filter(rng.normal(size=wave.shape),5)
    error/=error[aperture].std()
    intensities=[]
    results=[]
    for depth in (.5,1.,np.inf):
        q=(X*X+Y*Y)/(2*depth)
        virtual=wave*np.exp(2j*np.pi*q/WAVE)
        for opd_nm in (0.,50.,150.,500.):
            pupil=virtual*np.exp(2j*np.pi*(1e-9*opd_nm*error-q)/WAVE)
            r=abs(ft(pupil))**2
            intensities.append(r)
            results.append(dict(virtual_distance_m=None if np.isinf(depth) else depth,rms_optical_path_nm=opd_nm,
                image_power_fraction=float(r[ideal>0].sum()/r.sum()),
                angular_bin_deg=np.degrees(WAVE/(n*dx)),assumed_independent_phase_sites=int(aperture.sum())))
    np.savez_compressed(out/'ideal-phase-hologram.npz',target=ideal,phase=np.angle(wave),
                            retinal_intensity=np.array(intensities))
    return results
