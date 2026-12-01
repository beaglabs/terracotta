"""Coupled x-z Fourier Maxwell solver for all six real dielectric tensor components."""
import numpy as np
from scipy.linalg import expm
from .discovery import cascade


def solve(eps,width,height,wave,angle,h,input_orders=None):
    """Air/film/glass. Return power-normalized 2x2 Jones amplitudes per order in air."""
    orders=np.arange(-h,h+1)
    diff=orders[:,None]-orders
    kx=np.sin(np.deg2rad(angle))+orders*wave/width
    size=len(kx)
    identity=np.eye(2*size)
    blank=identity*0
    eye=np.eye(size)
    zero=eye*0
    k=np.diag(kx)
    def ports(index):
        q=np.sqrt(index**2-kx**2+0j)
        if np.min(abs(q))<1e-9:
            raise ValueError("Fourier order exactly at cutoff")
        return np.r_[index**2/q,q]
    def interface(left,right):
        r=np.diag((left-right)/(left+right))
        return r,identity-r,identity+r,-r
    air=ports(1.)
    glass=ports(1.5)
    stack=interface(air,np.ones(2*size))
    for layer in eps:
        coefficients=np.fft.fft(layer,axis=0)/len(layer)
        def block(i,j):
            return coefficients[diff,i,j]
        # Eliminate Ez via Dz = -kx Hy. Fields are Ex,Ey,Hy,-Hx.
        z=np.linalg.solve(block(2,2),np.hstack([-block(2,0),-block(2,1),-k,zero]))
        m=np.block([[zero,zero,eye,zero],[zero,zero,zero,eye],
                    [block(0,0),block(0,1),zero,zero],
                    [block(1,0),block(1,1)-k@k,zero,zero]])
        m+=np.vstack([k,zero,block(0,2),block(1,2)])@z
        p=expm(2j*np.pi*height/(len(eps)*wave)*m)
        a,b=np.hsplit(p[:2*size],2)
        c,d=np.hsplit(p[2*size:],2)
        fw=(a+b+c+d)*.5
        cross=(a-b+c-d)*.5
        back=(a+b-c-d)*.5
        bw=(a-b-c+d)*.5
        v=np.linalg.solve(bw,np.hstack([-back,identity]))
        r,t=np.hsplit(v,2)
        stack=cascade(stack,(r,t,fw+cross@r,cross@t),identity)
    stack=cascade(stack,interface(np.ones(2*size),glass),identity)
    selected=np.array([0] if input_orders is None else input_orders,dtype=int)+h
    inc=np.r_[selected,selected+size]
    if np.any(abs(kx[selected])>=1):
        raise ValueError("Input orders must propagate in air")
    def normalized(s,port):
        a=s[:,inc]*np.sqrt(np.maximum(port.real,0))[:,None]/np.sqrt(air[inc].real)
        return a.reshape(2,size,len(inc)).transpose(1,0,2)
    r=normalized(stack[0],air)
    t=normalized(stack[2],glass)
    energy=np.einsum('noi,noj->ij',r.conj(),r)+np.einsum('noi,noj->ij',t.conj(),t)
    rear=4*glass.real*air.real/abs(glass+air)**2
    t*=np.sqrt(np.maximum(rear,0)).reshape(2,size).T[:,:,None]
    return kx,r,t,float(abs(energy-np.eye(len(inc))).max())
