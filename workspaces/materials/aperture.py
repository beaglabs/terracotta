"""Area fraction of a uniform illuminated disk sending a given plane wave to the pupil."""
import numpy as np


def capture(u,v=0,reflection=False,curved=True,footprint_mm=5.):
    # First-order local spherical slope. Convex front reflects divergent parallel rays.
    # Incident beam footprint 5 mm across, 3 mm pupil centered at 14 mm.
    radius=.5*footprint_mm*(1+2*14/80 if reflection and curved else 1.)
    pupil=1.5
    sine=np.hypot(u,v)
    dist=14*sine/np.sqrt(np.maximum(1-sine**2,1e-15))
    d=np.clip(dist,abs(radius-pupil)+1e-12,radius+pupil-1e-12)
    a=np.arccos(np.clip((d*d+radius**2-pupil**2)/(2*d*radius),-1,1))
    b=np.arccos(np.clip((d*d+pupil**2-radius**2)/(2*d*pupil),-1,1))
    area=radius**2*a+pupil**2*b-.5*np.sqrt(np.maximum(0,(-d+radius+pupil)*
        (d+radius-pupil)*(d-radius+pupil)*(d+radius+pupil)))
    return np.where(dist<=abs(radius-pupil),min(1.,(pupil/radius)**2),
                    np.where(dist>=radius+pupil,0,area/(np.pi*radius**2)))
