"""Power response for a single return at the eye-side surface, with independent loss."""
import numpy as np
from .kim_film import N,background,selective


from .kim_film import CARD
D65=np.loadtxt(CARD/'D65.csv',delimiter=',')
V_LAMBDA=np.loadtxt(CARD/'photopic.csv',delimiter=',')


def photopic(w):
    return np.interp(w,V_LAMBDA[:,0],V_LAMBDA[:,1])


def daylight(w):
    return np.interp(w,D65[:,0],D65[:,1])


def dielectric(w,angle,centers,periods=3,fill=1.):
    # Oblique characteristic matrix on glass, alternating high/low lossless dielectrics.
    w,sine=np.broadcast_arrays(w,np.sin(np.deg2rad(angle)))
    values=[]
    for tm in (False,True):
        adm=lambda n: n/np.sqrt(1-(sine/n)**2) if tm else n*np.sqrt(1-(sine/n)**2)
        A,D=np.ones_like(w,dtype=complex),np.ones_like(w,dtype=complex)
        B,C=A*0,A*0
        for peak in centers:
            for idx in [2.1,1.46]*periods:
                phase=np.pi/2*peak/w*(fill if idx==2.1 else 2-fill)*np.sqrt(1-(sine/idx)**2)
                c=np.cos(phase);s=1j*np.sin(phase);y=adm(idx)
                A,B,C,D=A*c+B*s*y,A*s/y+B*c,C*c+D*s*y,C*s/y+D*c
        y=(C+D*adm(1.5))/(A+B*adm(1.5))
        values.append(abs((adm(1)-y)/(adm(1)+y))**2)
    return sum(values)/2


def response(kind,w,angle,F,stack,fit,stokes=0.,eta=.75,tilt=0.):
    """Stokes S3 is defined relative to matched incident circular handedness."""
    if kind=='bare':
        return F,1-F
    if kind in ('dielectric','dielectric_equal_T'):
        r=dielectric(w,angle,[s['laser'] for s in stack],fill=stack[0].get('dielectric_fill',1.) if kind=='dielectric_equal_T' else 1.)
        return r,1-r
    P=np.ones(np.broadcast_shapes(np.shape(w),np.shape(angle)))
    attenuation=P.copy()
    for layer in stack:
        d,p,dn=layer['thickness'],layer['pitch'],layer['dn']
        if kind=='ideal':
            band=(abs(np.asarray(w)-layer['laser'])<=5).astype(float)
        else:
            band=fit[2]*selective(w,p*fit[3],d,dn,fit[1],angle,tilt)
            blue_to_red=np.clip((p-290)/130,0,1)
            low=fit[4]*(1-blue_to_red)+fit[5]*blue_to_red
            attenuation*=np.clip(background(w,low,fit[6])/.975,.05,1)**(d/10)
        P*=1-band
    fraction=(1+stokes)/2
    notch=fraction*(1-P)
    return F+(1-F)*notch*(1 if kind=='ideal' else eta), (1-F)*(1-notch)*attenuation
