"""Unpatterned interfacial assembly and thin-element pupil screening (micrometres)."""
import numpy as np
from scipy.spatial import cKDTree

# Semiaxes, in-plane dimensions followed by height. Exploratory shape surrogates.
SHAPES = dict(rod=(.60,.075,.075), platelet=(.28,.24,.055),
              ellipsoid=(.30,.12,.12), matched=(.60,.075,.075),
              hybrid=(.60,.075,.075), core_shell=(.123,.123,.123))
WAVES = (.450,.532,.630)
PUPIL_SINE = 1.5 / np.hypot(1.5,14.)


def bounds():
    # For an isotropic thin scalar phase element in an otherwise identical path,
    # changing input tilt translates the angular spectrum in direction cosines.
    return dict(pupil_half_angle_deg=float(np.degrees(np.arcsin(PUPIL_SINE))),
                green_transverse_period_um=.532/.5,
                green_q_per_um=2*np.pi*.5/.532,
                scalar_shared_scatter_upper_for_3pct_haze=.03,
                scalar_shared_scatter_upper_for_1pct_haze=.01,
                matched_isolated_rod_max_phase_rad=2*np.pi*1.2*.01/.532,
                matched_isolated_thickness_bound=(np.pi*1.2*.01/.532)**2,
                bare_front_reflection=.04,
                hollow_core_diameter_um=.180,hollow_outer_diameters_um=[.246,.268])


def assemble(family, side, seed, coverage=.13):
    """Free 3D particle orientations, soft contacts and an arresting interface."""
    from scipy.spatial.transform import Rotation
    a,b,c=SHAPES[family]
    rng=np.random.default_rng(seed)
    n=round(coverage*side**2/(np.pi*a*b))
    xy=rng.uniform(0,side,(n,2))
    frames=Rotation.random(n,random_state=rng).as_matrix()
    axis=2 if family=='platelet' else 0
    for step in range(60):
        covariance=(frames*np.array([a*a,b*b,c*c]))@frames.transpose(0,2,1)
        i,j=cKDTree(xy,boxsize=side).query_pairs(2.4*a,output_type='ndarray').T
        delta=xy[i]-xy[j]
        delta-=side*np.rint(delta/side)
        dist=np.maximum(np.linalg.norm(delta,axis=1),1e-10)
        direction=delta/dist[:,None]
        def radius(idx):
            return np.sqrt(np.einsum('ni,nij,nj->n',direction,covariance[idx,:2,:2],direction))
        push=.16*np.maximum(radius(i)+radius(j)-dist,0)[:,None]*direction
        drift=np.zeros_like(xy)
        np.add.at(drift,i,push)
        np.add.at(drift,j,-push)
        directors=frames[:,:,axis]
        weight=.07*(1-c/a)*np.exp(-(dist/a)**2)*(directors[i]*directors[j]).sum(1)
        torque=weight[:,None]*np.cross(directors[i],directors[j])
        # d(height^2)/d(rotation) from the support function of the ellipsoid.
        # Confinement strengthens during deposition and leaves azimuth unconstrained.
        turn=-.12*(step/60)*np.cross(covariance[:,:,2],[0,0,1])/a**2
        np.add.at(turn,i,torque)
        np.add.at(turn,j,-torque)
        mobility=1-step/65
        frames=Rotation.from_rotvec(turn+mobility*rng.normal(0,.045,(n,3))).as_matrix()@frames
        xy=(xy+drift+mobility*rng.normal(0,.035*b,xy.shape))%side
    return xy,frames


def capsule_chord(dx,dy,director,half_segment,radius):
    """Vertical chord of the union of a finite circular cylinder and its end spheres."""
    vx,vy,vz=director
    dot=dx*vx+dy*vy
    r2=dx**2+dy**2
    lower=np.full_like(dx,np.inf)
    upper=-lower.copy()
    def interval(lo,hi,valid):
        np.minimum(lower,np.where(valid,lo,np.inf),out=lower)
        np.maximum(upper,np.where(valid,hi,-np.inf),out=upper)
    for sign in (-1,1):
        cap=radius**2-(dx-sign*half_segment*vx)**2-(dy-sign*half_segment*vy)**2
        root=np.sqrt(np.maximum(cap,0))
        interval(sign*half_segment*vz-root,sign*half_segment*vz+root,cap>=0)
    aa=max(1-vz**2,1e-14)
    disc=(dot*vz)**2-aa*(r2-dot**2-radius**2)
    root=np.sqrt(np.maximum(disc,0))
    lo,hi=(dot*vz-root)/aa,(dot*vz+root)/aa
    if abs(vz)>1e-12:
        u,v=(-half_segment-dot)/vz,(half_segment-dot)/vz
        lo=np.maximum(lo,np.minimum(u,v))
        hi=np.minimum(hi,np.maximum(u,v))
        valid=hi>=lo
    else:
        valid=abs(dot)<=half_segment
    interval(lo,hi,valid&(disc>=0))
    return np.maximum(upper-lower,0)


def raster(family,side,n,xy,frames):
    a,b,c=SHAPES[family]
    step=side/n
    height=np.zeros((n,n))
    core=np.zeros_like(height)
    orient=np.zeros_like(height,dtype=complex)
    span=int(np.ceil(max(a,.134 if family=='core_shell' else a)/step))+1
    offset=np.arange(-span,span+1)
    for idx,((x,y),frame) in enumerate(zip(xy,frames)):
        ix=int(x/step)+offset
        iy=int(y/step)+offset
        dx,dy=np.meshgrid((ix+.5)*step-x,(iy+.5)*step-y)
        if family=='core_shell':
            outer=.134 if idx%2 else a
            chord=2*np.sqrt(np.maximum(outer**2-dx**2-dy**2,0))
        elif family in ('rod','matched','hybrid'):
            chord=capsule_chord(dx,dy,frame[:,0],a-b,b)
        else:
            inv=(frame*np.array([a**-2,b**-2,c**-2]))@frame.T
            lin=dx*inv[0,2]+dy*inv[1,2]
            const=dx**2*inv[0,0]+2*dx*dy*inv[0,1]+dy**2*inv[1,1]-1
            chord=2*np.sqrt(np.maximum(lin**2-inv[2,2]*const,0))/inv[2,2]
        patch=np.ix_(iy%n,ix%n)
        height[patch]+=chord
        orient[patch]+=chord*(frame[0,0]+1j*frame[1,0])**2
        if family=='core_shell':
            core[patch]+=2*np.sqrt(np.maximum(.090**2-dx**2-dy**2,0))
    return height,core,orient


def screen(family,side,n,xy,theta,seed,wave):
    height,core,orient=raster(family,side,n,xy,theta)
    host=1.45 if family in ('matched','core_shell','hybrid') else 1.
    path=(1.46-host)*height+(1.-1.46)*core
    common=np.exp(2j*np.pi*path/wave)
    if family=='hybrid':
        # Head-tail symmetric 3D directors on a coarse planar film mesh.
        # Silica rods couple locally to the LC with a finite anchoring strength.
        from scipy.ndimage import map_coordinates
        size=max(4,round(side/.25))
        rng=np.random.default_rng(seed+1101)
        d=rng.normal(size=(size,size,3))
        d/=np.linalg.norm(d,axis=-1,keepdims=True)
        anchor=np.zeros((size,size,3,3))
        rod=theta[:,:,0]
        cell=(xy/side*size).astype(int)%size
        np.add.at(anchor,(cell[:,1],cell[:,0]),rod[:,:,None]*rod[:,None,:])
        for _ in range(32):
            force=.18*np.einsum('...ij,...j->...i',anchor,d)
            for axis in (0,1):
                for step in (-1,1):
                    nb=np.roll(d,step,axis=axis)
                    force+=nb*(nb*d).sum(-1,keepdims=True)
            d+=.18*(force-d*(force*d).sum(-1,keepdims=True))
            d/=np.linalg.norm(d,axis=-1,keepdims=True)
        axes=(np.arange(n)+.5)*size/n-.5
        coords=np.array(np.meshgrid(axes,axes,indexing='ij'))
        def interp(v):
            return map_coordinates(v,coords,order=1,mode='grid-wrap')
        q=interp(d[...,0]**2-d[...,1]**2)+1j*interp(2*d[...,0]*d[...,1])
        planar=abs(q)
        axis=q/np.maximum(planar,1e-12)
        # First-order weak-birefringence projection. Optical path vanishes for axial directors.
        delta=np.pi*.12*.60*planar/wave
        common*=np.exp(1j*delta)
        js=np.stack([common*(np.cos(delta)+1j*np.sin(delta)*axis.real),
                     common*1j*np.sin(delta)*axis.imag,
                     common*(np.cos(delta)-1j*np.sin(delta)*axis.real)])
    else:
        js=np.stack([common,np.zeros_like(common),common])
    amp=np.fft.fft2(js)/n**2
    # Single-pass paraxial loss; high spatial frequencies outside air light cone excluded.
    u,v=np.meshgrid(np.fft.fftfreq(n)*n*wave/side,np.fft.fftfreq(n)*n*wave/side)
    powers=.96**2*np.stack([abs(amp[0])**2+abs(amp[1])**2,
                             abs(amp[2])**2+abs(amp[1])**2])
    mean=powers.mean(axis=0)
    radius=np.hypot(u,v)
    total=mean[radius<1].sum()
    haze=mean[(radius<1)&(radius>np.sin(np.deg2rad(2.5)))].sum()/total
    def pupil(angle):
        return (u+np.sin(np.deg2rad(angle)))**2+v*v<PUPIL_SINE**2
    captures=np.array([powers[:,pupil(a)].sum(axis=1) for a in (20,25,30,35)])
    return dict(transmission=float(total),haze=float(haze),fixed=float(captures[2].mean()),
                pupil_channels=captures.tolist()),(u,v,amp,powers)


def transfer(u,v,amp,powers):
    # Incoherent angular relay: point input shifted by coating spectrum, clipped at pupil.
    # OTF is characteristic function of collected angular error; translation changes phase.
    x=u+.5
    keep=x*x+v*v<PUPIL_SINE**2
    mass=powers.mean(axis=0)*keep
    norm=mass.sum()
    freqs=np.array([0.,1.,3.,5.,10.]) # cycles per degree
    angles=np.degrees(np.arcsin(np.clip(x,-1,1)))
    otf=[(mass*np.exp(-2j*np.pi*f*angles)).sum()/max(norm,1e-30) for f in freqs]
    return dict(cycles_per_degree=freqs.tolist(),otf_real=np.real(otf).tolist(),
                otf_imag=np.imag(otf).tolist())
