"""Local angular-image transfer in a shift-invariant relay, with footprint clipping."""
import numpy as np
from .aperture import capture
from .architecture_study import write


def study(out):
    rows=[]
    for family in ('cholesteric','cellulose'):
        for channel,central in [('reflection',0),('transmission',30)]:
            data=np.load(out/f'vector-{family}-8-31-{central}.npz')
            u=data['u']
            w=capture(u,reflection=channel=='reflection')
            m=data[channel]
            # Unpolarized input. Angular kernel is normalized to collected DC power.
            mass=w*(abs(m)**2).sum((1,2))/2
            angle=np.degrees(np.arcsin(np.clip(u,-1,1)))
            freq=np.array([0.,.25,.5,1.,2.,5.])
            otf=np.exp(-2j*np.pi*freq[:,None]*angle)@mass/mass.sum()
            shifts=[]
            for delta in (-1,1):
                s=np.load(out/f'vector-{family}-8-31-{central+delta}.npz')
                v=s['u']
                a=m*np.sqrt(w)[:,None,None]
                b=s[channel]*np.sqrt(capture(v,reflection=channel=='reflection'))[:,None,None]
                # Keep diffraction order identity while removing the known carrier tilt.
                overlap=np.vdot(a,b)
                visibility=2*abs(overlap)/(np.vdot(a,a).real+np.vdot(b,b).real)
                shifts.append(dict(field_offset_deg=delta,fringe_visibility=float(visibility),
                                   relative_field_phase_rad=float(np.angle(overlap))))
            rows.append(dict(family=family,channel=channel,seed=31,cycles_per_degree=freq.tolist(),
                             otf_real=otf.real.tolist(),otf_imag=otf.imag.tolist(),coherent=shifts))
    write(out/'image-transfer.json',rows)
