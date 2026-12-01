"""Free-boundary x-z film models and local normal-incidence vector Maxwell solutions."""
import numpy as np
from scipy.fft import dct, idct
from scipy.sparse import diags, bmat
from scipy.sparse.linalg import spsolve


def copolymer(seed,width,height,dx,period=.18,steps=200):
    """Conserved phase-field crystal dynamics, neutral reflecting z boundaries."""
    nz,nx=round(height/dx),round(width/dx)
    rng=np.random.default_rng(seed)
    phi=rng.normal(0,.08,(nz,nx))
    phi-=phi.mean()
    kx=2*np.pi*np.fft.rfftfreq(nx,width/nx)
    kz=np.pi*np.arange(nz)/height
    k2=(kx**2+kz[:,None]**2)/(2*np.pi/period)**2
    def f(a):
        return np.fft.rfft(dct(a,axis=0,norm='ortho'))
    for _ in range(steps):
        phi=idct(np.fft.irfft((f(phi)-.4*k2*f(phi**3-.35*phi))/
                              (1+.4*k2*(1-k2)**2),n=nx),axis=0,norm='ortho')
    return phi


def directors(seed,width,height,dx,pitch,steps=240):
    """Frustrated chiral nematic bonds on x/z mesh, free surfaces, no imposed director."""
    nz,nx=round(height/dx),round(width/dx)
    rng=np.random.default_rng(seed)
    d=rng.normal(size=(nz,nx,3))
    d/=np.linalg.norm(d,axis=-1,keepdims=True)
    for _ in range(steps):
        force=np.zeros_like(d)
        for axis,component,spacing in [(0,2,height/nz),(1,0,width/nx)]:
            for sign in (-1,1):
                angle=sign*2*np.pi*spacing/pitch
                nb=np.roll(d,sign,axis=axis)
                axisvec=np.eye(3)[component]
                rot=nb*np.cos(angle)+np.cross(axisvec,nb)*np.sin(angle)
                rot[...,component]+=nb[...,component]*(1-np.cos(angle))
                add=rot*(rot*d).sum(-1,keepdims=True)
                if axis==0:
                    add[0 if sign==1 else -1]=0
                force+=add
        d+=.22*(force-d*(force*d).sum(-1,keepdims=True))
        d/=np.linalg.norm(d,axis=-1,keepdims=True)
    return d


def dielectric(d,no,ne):
    eps=no**2*np.eye(3)+(ne**2-no**2)*d[...,None]*d[...,None,:]
    return eps[...,:2,:2]-eps[...,:2,2,None]*eps[...,None,2,:2]/eps[...,2,2,None,None]


def columns(eps,height,wave):
    """Characteristic matrix [E, H admittance coordinates] for each x column."""
    nz,nx=eps.shape[:2]
    phase=2*np.pi*height/(nz*wave)
    stack=np.tile(np.eye(4,dtype=complex),(nx,1,1))
    for layer in eps:
        values,axes=np.linalg.eigh(layer)
        n=np.sqrt(values)
        def mat(v):
            return (axes*v[:,None,:])@axes.swapaxes(1,2)
        c=mat(np.cos(phase*n))
        s=np.sin(phase*n)
        # Propagate fields from rear to front.
        layer_matrix=np.concatenate([np.concatenate([c,-1j*mat(s/n)],axis=2),
                                     np.concatenate([-1j*mat(s*n),c],axis=2)],axis=1)
        stack=stack@layer_matrix
    ports=stack[:,:,:2]+1.5*stack[:,:,2:]
    t=np.linalg.inv(ports[:,:2]+ports[:,2:])*2
    r=ports[:,:2]@t-np.eye(2)
    return r,t


def fdfd(eps,height,wave,refine):
    """Independent coupled Helmholtz boundary-value solve with discrete outgoing ports."""
    eps=np.repeat(eps,refine,axis=0)
    dz=height/len(eps)
    k=2*np.pi*dz/wave
    # First and last grid points are in homogeneous half spaces.
    eps=np.concatenate([np.eye(2)[None],eps,(2.25*np.eye(2))[None]])
    n=len(eps)
    ki,ko=2*np.arcsin(k/2),2*np.arcsin(1.5*k/2)
    blocks=[]
    for i in range(2):
        row=[]
        for j in range(2):
            v=(k**2*eps[:,i,j]).astype(complex)
            if i==j:
                v-=2
                v[0]+=np.exp(1j*ki)
                v[-1]+=np.exp(1j*ko)
                row.append(diags([np.ones(n-1),v,np.ones(n-1)],[-1,0,1]))
            else:
                row.append(diags(v))
        blocks.append(row)
    rhs=np.zeros((2*n,2),complex)
    rhs[[0,n],[0,1]]=2j*np.sin(ki)
    fields=spsolve(bmat(blocks,format='csc'),rhs)
    r=fields[[0,n]]-np.eye(2)
    t=fields[[n-1,2*n-1]]
    return r*np.exp(-1j*ki),t*np.exp(-.5j*(ki+ko))
