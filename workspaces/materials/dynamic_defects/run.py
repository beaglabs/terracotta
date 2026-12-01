"""Conserved segregation in a free film, adiabatic helical elasticity and finite-film optics."""
import sys
from pathlib import Path
import sqlite3
import numpy as np
from scipy.fft import dct,idct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'visible_period'))
from study import basis  # prior Maxwell basis

H=7.0  # micrometres
XI=.22
D=1.0  # um²/s, mobility times free-energy scale
BASE=350.  # assumed axial director pitch, nm


def evolution(n,dt,asym=0,seed=41):
    x=H*(np.arange(n)+.5)/n
    k=np.pi*np.arange(n)/H
    rng=np.random.default_rng(seed)
    # Same physical low-frequency seed for every resolution.
    c=.005*(np.cos(x[:,None]*k[None,1:16])@rng.normal(size=15))
    c-=c.mean()
    surface=asym*(np.exp(-x/.3)-np.exp(-(H-x)/.3))
    out={}
    for step in range(round(6/dt)+1):
        t=step*dt
        a=-1 if t<3 else 1
        if step in {round(s/dt) for s in [0,.25,.5,1,2,3,3.25,4,6]}:
            gradient=np.diff(c)/(H/n)
            energy=H*np.mean(a*c*c/2+c**4/4+surface*c)+XI**2/2*H/n*(gradient@gradient)
            out[round(t,3)]=(x.copy(),c.copy(),energy)
        # Semi-implicit stabilized conserved gradient descent, zero flux at both interfaces.
        ck=dct(c,norm='ortho')
        correction=dct((a-2)*c+c**3+surface,norm='ortho')
        c=idct((ck-dt*D*k*k*correction)/(1+dt*D*k*k*(2+XI**2*k*k)),norm='ortho')
    return out


def optics(c,angle,wl,contrast=.15,repeat=4):
    # Piecewise q(c); integrate phase rather than assigning an optical phase slip.
    c=np.repeat(c,repeat)
    dz=1000*H/len(c)
    advance=2*np.pi*dz/BASE*(1+contrast*c)
    phi=np.cumsum(advance)-advance/2
    cone=np.radians(35)
    d=np.stack([np.sin(cone)*np.cos(phi),np.sin(cone)*np.sin(phi),np.full(len(c),np.cos(cone))],axis=-1)
    eps=1.52**2*np.eye(3)+(1.72**2-1.52**2)*d[:,:,None]*d[:,None,:]
    b=np.sin(np.radians(angle))
    xx,xy,xz=eps[:,0,:].T
    _,yy,yz=eps[:,1,:].T
    zz=eps[:,2,2]
    A=np.zeros((len(c),4,4))
    A[:,0,0]=-b*xz/zz
    A[:,0,1]=-b*yz/zz
    A[:,0,3]=1-b*b/zz
    A[:,1,2]=-1
    A[:,2,0]=-xy+yz*xz/zz
    A[:,2,1]=b*b-yy+yz*yz/zz
    A[:,2,3]=b*yz/zz
    A[:,3,0]=xx-xz*xz/zz
    A[:,3,1]=xy-xz*yz/zz
    A[:,3,3]=-b*xz/zz
    k,v=np.linalg.eig(A)
    phase=np.exp(2j*np.pi*dz*k[:,None,:]/wl[None,:,None])
    layer=(v[:,None,:,:]*phase[:,:,None,:])@np.linalg.inv(v)[:,None,:,:]
    # Ordered binary multiplication
    while len(layer)>1:
        odd=len(layer)%2
        pair=layer[1::2]@layer[:len(layer)-odd:2]
        layer=np.concatenate([pair,layer[-1:]]) if odd else pair
    m=np.linalg.inv(basis(1.52,b))@layer[0]@basis(1,b)
    r=-np.linalg.solve(m[:,2:,2:],m[:,2:,:2])
    t=m[:,:2,:2]+m[:,:2,2:]@r
    R=(abs(r)**2).sum((1,2))/2
    T=(abs(t)**2).sum((1,2))/2*np.sqrt(1.52**2-b*b)/np.cos(np.radians(angle))
    assert max(abs(R+T-1))<1e-6
    return R,T,np.angle(t[:,0,0])


def main():
    states=evolution(128,.001)
    finer=evolution(256,.00025)
    for t,(_,c,_) in states.items():
        assert abs(c.mean())<1e-10
        assert np.sqrt(np.mean((c-finer[t][1].reshape(-1,2).mean(1))**2))<.025
    wl=np.arange(480.,605.,2.)
    traj=[]; spectra=[]; budget=[]; modes=[]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for bias in [0,.15]:
        for t,(x,c,e) in evolution(128,.001,bias).items():
            traj.extend(zip([bias]*len(x),[t]*len(x),x,c,[e]*len(x)))
            if bias==0 and t in [0,1,3,6]:
                axes[0].plot(x,c,label=f'{t:g} s')
                for angle in [0,30,60]:
                    r,tr,phase=optics(c,angle,wl)
                    spectra.extend(zip([t]*len(wl),[angle]*len(wl),wl,r,tr,phase))
                    if angle==0: axes[1].plot(wl,r,label=f'{t:g} s')
    r=optics(states[3][1],0,wl)[0]
    assert max(abs(r-optics(states[3][1],0,wl,repeat=8)[0]))<.006
    for ax in axes: ax.legend()
    axes[0].set(xlabel='Depth (µm)',ylabel='Composition contrast (scaled)')
    axes[1].set(xlabel='Wavelength (nm)',ylabel='Reflectance, normal incidence')
    fig.tight_layout();fig.savefig(ROOT/'recovery.png',dpi=150)
    # Conditional escape of an isotropic source behind the liquid, angular transmission by reciprocity.
    wave=np.arange(490.,597.,4.)
    line=np.exp(-.5*((wave-542)/16)**2);line/=line.sum()
    h=[]
    for time in [0,3]:
        fractions=[]
        for lo,hi in [(0,20),(20,45),(45,90)]:
            a,b=np.cos(np.radians([hi,lo]))
            nodes,weights=np.polynomial.legendre.leggauss(8)
            frac=np.zeros_like(wave)
            for mu,w in zip((a+b+(b-a)*nodes)/2,weights):
                u=np.sqrt(1-(1-mu*mu)/1.52**2)
                tr=optics(states[time][1],np.degrees(np.arccos(mu)),wave)[1]
                frac+=w*(b-a)/4*mu/(1.52**2*u)*tr*np.exp(-.06/u)
            fractions.append(frac*line)
        h.append(fractions)
    h=np.moveaxis(h,0,-1)
    for sep in [0,30]:
        absorption=-.5*np.expm1(-.03*np.exp(-.5*(np.array([[0,sep],[sep,0]])/18)**2))
        for f in [0,.2]:
            m=h@(.05*np.array([[1-f,f],[f,1-f]])@absorption)
            ang=m.sum(1)
            sv=np.linalg.svd(ang,compute_uv=False)
            shapes=ang/ang.sum(0)
            tv=.5*abs(shapes[:,1]-shapes[:,0]).sum()
            power=(m*(np.array([490,490+sep])[None,None,:]/wave[None,:,None])).sum(1)*1000
            modes.append((sep,f,sv[1]/sv[0],tv,power.sum(0).mean()))
            for j,lo in enumerate([0,20,45]):
                for i in [0,1]:budget.append((sep,f,i,lo,power[j,i],ang[j,i]/absorption[:,i].sum()))
    with sqlite3.connect(ROOT.parent/'polar_fluids/materials.sqlite') as db:
        def save(name,columns,key,rows):
            db.execute(f'create table if not exists dd_{name} ({columns},primary key ({key}))')
            db.executemany(f'insert or replace into dd_{name} values ({",".join("?" for _ in columns.split(","))})',rows)
        save('trajectory','bias,time_s,z_um,contrast,energy_scaled_um','bias,time_s,z_um',traj)
        save('spectra','time_s,angle_deg,wl_nm,R,T,phase_pp_rad','time_s,angle_deg,wl_nm',spectra)
        save('budget','sep_nm,transfer,pump,lower_angle,uW_per_mW,external_per_absorbed','sep_nm,transfer,pump,lower_angle',budget)
        save('modes','sep_nm,transfer,s2_s1,total_variation,mean_uW_per_mW','sep_nm,transfer',modes)
        trials=[]
        for seed in [11,23,41,59]:
            trial=evolution(128,.001,seed=seed)
            for sensitivity in [.05,.15,.25]:
                refl=[optics(trial[t][1],0,np.array([542.]),sensitivity)[0].item() for t in [0,3,6]]
                trials.append((seed,sensitivity,abs(refl[0]-refl[1]),abs(refl[2]-refl[0])))
        save('repeats','seed,q_sensitivity,delta_R,return_error','seed,q_sensitivity',trials)
        front=[]
        for sens in [.05,.15,.25]:
            subset=[r for r in trials if r[1]==sens]
            front.append((sens,min(r[2] for r in subset),max(r[3] for r in subset)))
        save('pareto','q_sensitivity,worst_modulation,worst_recovery_error,nondominated','q_sensitivity',
             [(*r,int(not any(t[1]>=r[1] and t[2]<=r[2] and t!=r for t in front))) for r in front])
        landscape=[(a,float(c),a*c*c/2+c**4/4) for a in [-1,1] for c in np.linspace(-1.2,1.2,121)]
        save('landscape','curvature,contrast,energy_density_scaled','curvature,contrast',landscape)
        variants=[
            ('F7-R1','DIO 69.3 / C1 29.7 / R811 1','match F7* handedness control'),
            ('F7-BDH025','DIO 69.825 / C1 29.925 / BDH1281 0.25','alternative chiral packing'),
            ('F7-R5011-025','DIO 69.825 / C1 29.925 / R5011 0.25','alternative chiral packing'),
            ('F7star-air','DIO 69.265 / C1 29.685 / S811 1 / mobile trisiloxane cyanobiphenyl 0.05','air affinity probe'),
            ('F7star-glass','DIO 69.265 / C1 29.685 / S811 1 / glycol cyanobiphenyl ether 0.05','glass affinity probe')]
        save('variants','candidate,wt_percent,proposed_purpose','candidate',variants)
        import csv
        with (ROOT/'records.tsv').open() as stream:
            reader=csv.reader(stream,delimiter='\t')
            save('evidence',','.join(next(reader)),'mechanism',list(reader))
        print(modes, db.execute('pragma integrity_check').fetchone())


if __name__=='__main__':main()
