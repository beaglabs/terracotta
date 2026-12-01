"""Reverse ray tracing from the moving eye through an unpatterned spherical meniscus.
Coordinates in millimetres. Positive z points from wearer to scene.
"""
import numpy as np


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)


def disk(n):
    i=np.arange(n)+.5
    phi=i*np.pi*(3-np.sqrt(5))
    return 1.5*np.sqrt(i/n)[:,None]*np.stack((np.cos(phi),np.sin(phi)),axis=-1)


def intersect(p,v,center,radius):
    d=p-center
    b=(v*d).sum(-1)
    disc=b*b-(d*d).sum(-1)+radius**2
    root=np.sqrt(np.maximum(disc,0))
    near=-b-root
    t=np.where(near>1e-6,near,-b+root)
    return p+t[...,None]*v,(disc>=0)&(t>1e-6),t


def reflect(v,n):
    return v-2*(v*n).sum(-1,keepdims=True)*n


def refract(v,n,ratio):
    dot=(v*n).sum(-1,keepdims=True)
    n=np.where(dot>0,-n,n)
    cos=-(v*n).sum(-1,keepdims=True)
    k=1-ratio**2*(1-cos*cos)
    return ratio*v+(ratio*cos-np.sqrt(np.maximum(k,0)))*n,k[...,0]>=0


def fresnel(cos,n1,n2):
    c=np.clip(abs(cos),0,1)
    k=1-(n1/n2)**2*(1-c*c)
    t=np.sqrt(np.maximum(k,0))
    return .5*(((n1*c-n2*t)/(n1*c+n2*t+1e-16))**2+((n2*c-n1*t)/(n2*c+n1*t+1e-16))**2)


def rays(field,eye,pupil,tilt_deg=8.,port_z=-20.,gaze=(0.,0.)):
    direction=unit(np.r_[np.tan(np.deg2rad(field)),1.])
    v=np.broadcast_to(direction,(len(pupil),3))
    p=np.c_[pupil+eye,np.full(len(pupil),-14.)]
    if np.any(gaze):
        from scipy.spatial.transform import Rotation
        rot=Rotation.from_euler('yx',[gaze[0],-gaze[1]],degrees=True)
        offset=rot.apply(np.c_[pupil,np.full(len(pupil),13.)])
        p=offset+np.r_[eye,-27.]
    a=np.deg2rad(tilt_deg)
    axis=np.array([np.sin(a),0,np.cos(a)])
    def surface(origin,ray,vertex,radius):
        center=vertex-radius*axis
        q,ok,t=intersect(origin,ray,center,radius)
        rel=q-vertex
        lateral=rel@np.array([np.cos(a),0,-np.sin(a)])
        ok &= (lateral/25)**2+(rel[:,1]/18)**2<=1
        return q,unit(q-center),ok,t
    back=np.zeros(3)
    front=2.*axis
    hit,n,ok,length=surface(p,v,back,80.)
    cos=(v*n).sum(-1)
    direct=reflect(v,n)
    def port(q,d):
        l=(port_z-q[:,2])/np.where(abs(d[:,2])>1e-9,d[:,2],1e-9)
        return q+l[:,None]*d,l
    loc,l=port(hit,direct)
    ing,first=refract(v,n,1/1.5)
    top,nt,ok2,t2=surface(hit,ing,front,85.)
    internal=reflect(ing,nt)
    rear,nr,ok3,t3=surface(top,internal,back,80.)
    out,last=refract(internal,nr,1.5)
    ghost,gl=port(rear,out)
    return dict(xy=loc[:,:2],ghost_xy=ghost[:,:2],valid=ok&(l>0),
        ghost_valid=ok&first&ok2&ok3&last&(gl>0),angle=np.degrees(np.arccos(np.clip(cos,-1,1))),
        F=fresnel(cos,1,1.5),ghost_F=fresnel((ing*nt).sum(-1),1.5,1),
        return_angle=np.degrees(np.arcsin(np.clip(1.5*np.sqrt(np.maximum(0,1-(internal*nr).sum(-1)**2)),0,1))),
        path=length+l,ghost_path=length+1.5*(t2+t3)+gl,direct=direct,ghost_dir=out,
        surface=hit,view=direction)


def aperture(r,center,radius,field_limit):
    # Independently addressable collimated field bundles from a finite exit port.
    # Numerical aperture is specified around the center-field chief direction.
    return r['valid']&(np.linalg.norm(r['xy']-center,axis=-1)<=radius)&field_limit
