"""Coherent positive control and mutual-coherence requirements."""
import numpy as np
from scipy.linalg import svdvals
from ..modes import PUPIL, WAVE
from .controller import glyph


def trial(grid=256, seed=31):
    # 4 mm physical window and 3 mm pupil. This deliberately covers a narrow
    # glyph, with angular spacing lambda/L. Fifteen degrees needs much finer
    # pupil sampling and a filled coherent aperture.
    rng = np.random.default_rng(seed)
    dx = .004/grid
    x = (np.arange(grid)-grid//2)*dx/PUPIL
    X,Y = np.meshgrid(x,x)
    r2 = X**2+Y**2
    pupil = r2<1
    template = glyph(16,0).reshape(16,16)
    target = np.zeros(pupil.shape)
    mid = grid//2
    target[mid-8:mid+8,mid-8:mid+8] = template
    shape = target > 0

    def ft(a, inverse=False):
        transform = np.fft.ifft2 if inverse else np.fft.fft2
        return np.fft.fftshift(transform(np.fft.ifftshift(a),norm='ortho'))

    wave = pupil*np.exp(1j*rng.uniform(-np.pi,np.pi,pupil.shape))
    for _ in range(70):
        wave = pupil*np.exp(1j*np.angle(ft(target*np.exp(1j*np.angle(ft(wave))),True)))

    basis = np.array([X,Y,X**2-Y**2,2*X*Y,2*r2-1,X*(3*r2-2),Y*(3*r2-2)])
    basis /= np.sqrt(np.mean(basis[:,pupil]**2,axis=1))[:,None,None]
    sampled = rng.choice(np.flatnonzero(pupil),32,replace=False)
    H = basis.reshape(len(basis),-1)[:,sampled].T
    # A coherent reference and granted phase actuation are required. The
    # frame's intensity-only photodiodes cannot provide these measurements.
    phases = np.random.default_rng(seed+1).normal(0,1,len(basis))
    opd = np.einsum('k,kij->ij',phases,basis)
    actual = 2*np.pi*150e-9/WAVE * opd/np.std(opd[pupil])
    sample = actual.ravel()[sampled] + rng.normal(0,.07,len(sampled))
    # Quadrature interferometry with phase tracking from the previous estimate.
    estimate = np.einsum('k,kij->ij',np.linalg.lstsq(H,sample,rcond=None)[0],basis)
    cases, images = {}, {}
    for name,phase in [('ideal',0.),('drift',actual),('adaptive',actual-estimate)]:
        r = abs(ft(wave*np.exp(1j*phase)))**2
        images[name] = r
        cases[name] = dict(target_power_fraction=float(r[shape].sum()/r.sum()),
                           opd_nm_rms=float(np.std(np.broadcast_to(phase,pupil.shape)[pupil])*WAVE/2/np.pi*1e9))
    incoherent = np.full_like(target, images['ideal'].sum()/target.size)
    images['independent spontaneous emitters'] = incoherent
    # Two-source fringe visibility shrinks in direct proportion to |g12|.
    # Aperture in an incoherent sum retains no commandable relative phase.
    xval = np.radians(np.linspace(-.1,.1,257))
    fringes = {str(coherence): (1+coherence*np.cos(2*np.pi*.001*xval/WAVE)).tolist()
               for coherence in (0., .1, .5, 1.)}
    # Complex angular field Jacobian from only the granted seven low-order
    # phase corrections. Hologram optimization above grants full pupil phase.
    jac = np.stack([ft(1j*wave*b).ravel() for b in basis],axis=1)
    singular = svdvals(np.vstack([jac.real,jac.imag]))
    return dict(cases=cases, output_coherence_length_um=WAVE**2/30e-9*1e6,
                angular_spacing_deg=np.degrees(WAVE/.004),
                reference_sensor_condition=float(np.linalg.cond(H)),
                wavefront_corrector_field_singular_values=singular.tolist(),
                phase_control_rank_for_independent_incoherent_emitters=0,
                cavity_threshold_gain_cm_inv={str(Q):2*np.pi*1.5/(532e-7*Q) for Q in (100,1000,10000)},
                fringe_angle_deg=np.degrees(xval).tolist(),fringes=fringes),target,images
