"""Finite heliconical dielectric, exp(-i wt). Lengths in nm."""
import sqlite3
from pathlib import Path
from itertools import product

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DB=ROOT.parent/'polar_fluids/materials.sqlite'


def basis(n,b):
    c=np.sqrt(1-(b/n)**2)
    # Forward/back columns for unit E in p,s basis. H in vacuum admittance units.
    return np.array([[c,0,c,0],[0,1,0,1],[0,-n*c,0,n*c],[n,0,-n,0]])


def period_matrix(pitch,cone,angle,wl,slices,ne,termination):
    b=np.sin(np.radians(angle))
    theta=np.radians(cone)
    cell=np.broadcast_to(np.eye(4),(len(wl),4,4)).copy()
    for j in range(slices):
        phi=2*np.pi*(j+.5)/slices+termination
        d=np.array([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)])
        e=1.52**2*np.eye(3)+(ne**2-1.52**2)*np.outer(d,d)
        x,y,z=e
        # State Ex,Ey,Hx,Hy. Eliminate Ez using Dz=-b Hy.
        a=np.array([[-b*z[0]/z[2],-b*z[1]/z[2],0,1-b*b/z[2]],
                    [0,0,-1,0],
                    [-y[0]+y[2]*z[0]/z[2],b*b-y[1]+y[2]*z[1]/z[2],0,b*y[2]/z[2]],
                    [x[0]-x[2]*z[0]/z[2],x[1]-x[2]*z[1]/z[2],0,-b*x[2]/z[2]]])
        k,v=np.linalg.eig(a)
        phase=np.exp(2j*np.pi*pitch/slices*k[None,:]/wl[:,None])
        cell=((v[None,:,:]*phase[:,None,:])@np.linalg.inv(v))@cell
    return cell


def slab(pitch,cone,angle,wl,turns=20,slices=48,ne=1.72,termination=0,slip=0):
    b=np.sin(np.radians(angle))
    cell=period_matrix(pitch,cone,angle,wl,slices,ne,termination)
    if slip:
        second=period_matrix(pitch,cone,angle,wl,slices,ne,termination+slip)
        stack=np.linalg.matrix_power(second,turns//2)@np.linalg.matrix_power(cell,turns-turns//2)
    else:
        stack=np.linalg.matrix_power(cell,turns)
    m=np.linalg.inv(basis(1.52,b))@stack@basis(1,b)
    r=-np.linalg.solve(m[:,2:,2:],m[:,2:,:2])
    t=m[:,:2,:2]+m[:,:2,2:]@r
    R=(abs(r)**2).sum(axis=(1,2))/2
    T=(abs(t)**2).sum(axis=(1,2))/2*np.sqrt(1.52**2-b*b)/np.cos(np.radians(angle))
    assert np.max(abs(R+T-1))<1e-6
    return R,T


def main():
    wl=np.arange(400.,1201.,2)
    fig,axes=plt.subplots(1,2,figsize=(11,3.8))
    spectra=[]
    for pitch,cone,angle in product([280,350,375,400,697],[15,35,60],[0,30,60]):
        r,t=slab(pitch,cone,angle,wl)
        spectra.extend(zip([pitch]*len(wl),[cone]*len(wl),[angle]*len(wl),wl,r,t))
        if pitch in [350,697] and cone==35:
            axes[int(pitch==697)].plot(wl,r,label=f'{angle}°')
    for ax,pitch in zip(axes,[350,697]):
        ax.set(title=f'Director pitch {pitch} nm; cone 35°',xlabel='Vacuum wavelength (nm)',ylabel='Unpolarized reflectance')
        ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT/'spectra.png',dpi=150)
    r48=slab(350,35,30,wl)[0]
    assert np.max(abs(r48-slab(350,35,30,wl,slices=96)[0]))<.005
    r,t=slab(350,35,0,wl,ne=1.52)
    assert np.max(abs(r-((1.52-1)/(1.52+1))**2))<1e-9
    # External annuli mapped by Snell; reciprocal emission through the liquid filter.
    wave=np.arange(500.,642.,2)
    bins=[(0,15),(15,30),(30,60),(60,90)]
    kernels={}
    for pitch in [350,375]:
        fractions=[]
        for lo,hi in bins:
            a,b=np.cos(np.radians([hi,lo]))
            nodes,weights=np.polynomial.legendre.leggauss(10)
            result=np.zeros_like(wave)
            for v,w in zip((a+b+(b-a)*nodes)/2,weights):
                u=np.sqrt(1-(1-v*v)/1.52**2)
                angle=np.degrees(np.arccos(v))
                # Average over two orthogonal surface phases as an approximate azimuth average.
                T=sum(slab(pitch,35,angle,wave,termination=phase)[1] for phase in [0,np.pi/2])/2
                result+=(b-a)*w/4*v/(1.52**2*u)*T*np.exp(-.06/u)
            fractions.append(result)
        kernels[pitch]=np.array(fractions)
    modes=[]; powers=[]
    for pitches,sep,exchange,width in product([(350,350),(350,375)],[0,30],[0,.2],[5,18]):
        line=np.exp(-.5*((wave-570)/width)**2)
        line/=line.sum()
        h=np.stack([kernels[p]*line for p in pitches],axis=-1)
        distance=np.array([[0,sep],[sep,0]])
        absorption=-.5*np.expm1(-.03*np.exp(-.5*(distance/18)**2))
        mix=np.array([[1-exchange,exchange],[exchange,1-exchange]])
        m=h@(.05*mix@absorption)
        angle=m.sum(axis=1)
        def ratio(array):
            s=np.linalg.svd(array,compute_uv=False)
            return s[1]/s[0]
        modes.append((*pitches,sep,exchange,width,ratio(angle),ratio(m.reshape(-1,2)),
                      absorption[0,1]/absorption[0,0]))
        for i in range(2):
            power=(m[:,:,i]*([490,490+sep][i]/wave)).sum(axis=1)*1000
            for j,(lo,hi) in enumerate(bins):
                powers.append((*pitches,sep,exchange,width,i,lo,hi,angle[j,i],power[j],angle[j,i]/absorption[:,i].sum()))
    assert all(r[5]<1e-12 for r in modes if r[0]==r[1] or r[2]==0)
    with sqlite3.connect(DB) as db:
        def save(name,columns,nkey,rows):
            db.execute(f'create table if not exists vp_{name} ({columns}, primary key ({",".join(columns.split(",")[:nkey])}))')
            db.executemany(f'insert or replace into vp_{name} values ({",".join("?" for _ in columns.split(","))})',rows)
        save('spectra','pitch_nm,cone_deg,inc_deg,wl_nm,R,T',4,spectra)
        ids='pitch1,pitch2,pump_sep_nm,exchange,em_sigma_nm'
        save('modes',ids+',angular_ratio,joint_ratio,pump_cross_on',5,modes)
        save('budget',ids+',pump,lo_deg,hi_deg,photon_per_incident,uW_per_mW,photon_per_absorbed',8,powers)
        defect=[]
        fine=np.arange(516.,565.,.2)
        for angle,slip in product([0,30],[0,45,90]):
            r,t=slab(350,35,angle,fine,slip=np.radians(slip))
            defect.extend(zip([angle]*len(fine),[slip]*len(fine),fine,r,t))
        save('defect','angle,phase_slip_deg,wl_nm,R,T',3,defect)
        import csv
        with (ROOT/'candidates.tsv').open() as stream:
            reader=csv.reader(stream,delimiter='\t')
            save('portfolio',','.join(next(reader)),1,list(reader))
        print(db.execute('pragma quick_check').fetchone())


if __name__=='__main__':
    main()
