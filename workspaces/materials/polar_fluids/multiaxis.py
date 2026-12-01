"""Conditional dynamics around T-FN-01. Run with Python, NumPy, Matplotlib."""
from pathlib import Path
import sqlite3
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
EPS=8.854e-12
P=.044
Q=2*np.pi/(546e-9/1.6)
K=3e-12

def protocols(db):
    rng=np.random.default_rng(221)
    m=48
    h=rng.uniform(4e-6,10e-6,m)
    gamma=10**rng.uniform(-1,1,m)
    ion=10**rng.uniform(-3,-1,m)
    spring=10**rng.uniform(-6,-4,m)/h
    bias=rng.normal(0,.12,(m,2))*spring[:,None]
    rows=[]
    landscape=[]
    normals=[]
    for hz in (2,20,100):
        for name in ("off","linear","circle","ellipse","orthogonal","linear+B"):
            t=np.full((m,2),.21)
            low=np.zeros(2)
            response=np.zeros((m,2))
            die=np.zeros(2)
            curvature=np.zeros((m,2,2))
            rms=0.
            dt=min(.0005,1/(96*hz))
            steps=round(2/dt)
            for i in range(steps):
                phase=2*np.pi*hz*(i+.5)*dt
                c,s=np.cos(phase),np.sin(phase)
                if name=="off": raw=np.zeros(2)
                elif name=="circle": raw=np.array([c,s])
                elif name=="ellipse": raw=np.array([c,.4*s])*np.sqrt(2/1.16)
                elif name=="orthogonal": raw=np.array(([1,0],[0,1],[-1,0],[0,-1])[int((phase%(2*np.pi))/(np.pi/2))])
                else: raw=np.array([np.sqrt(2)*c,0])
                raw=raw*2000
                if i==0: low=np.zeros((m,2)); die=np.zeros((m,2))
                low+=(raw-low)*(-np.expm1(-dt/ion[:,None]))
                e=raw-low
                response+=(e-response)*(-np.expm1(-dt*K*Q**2/gamma[:,None]))
                die+=(e-die)*(-np.expm1(-dt/.002))
                def sym(a,b):
                    ab=a[:,:,None]*b[:,None,:]
                    return (ab+ab.transpose(0,2,1))/2
                mat=P**2/(2*K*Q**2)*sym(e,response)+EPS*10/2*sym(e,die)
                if name=="linear+B":
                    mat[:,1,1]+=1e-6*.1**2/(2*4*np.pi*1e-7)
                t+=dt*(bias-spring[:,None]*t-np.einsum("mij,mj->mi",mat,t))/gamma[:,None]
                if i>=steps//2:
                    curvature+=mat/(steps-steps//2)
                    rms+=np.mean(e*e)*2/(steps-steps//2)
            axis=np.column_stack([t,np.ones(m)])
            axis/=np.linalg.norm(axis,axis=1)[:,None]
            angles=np.degrees(np.arccos(axis[:,2]))
            normals.extend((name,hz,j,*a) for j,a in enumerate(axis))
            eig=np.linalg.eigvalsh(curvature)
            rows.append((name,hz,*np.quantile(angles,[.1,.5,.9]),np.median(eig[:,0]),np.median(eig[:,1]),1e-7*rms))
            for deg in range(0,31,5):
                for az in (0,45,90):
                    v=np.sin(np.deg2rad(deg))*np.array([np.cos(np.deg2rad(az)),np.sin(np.deg2rad(az))])
                    landscape.append((name,hz,deg,az,np.median(.5*np.einsum("i,mij,j->m",v,curvature,v))))
    save(db,"protocols","name,hz,p10_deg,p50_deg,p90_deg,weak_stiff_Pa,strong_stiff_Pa,ohmic_W_m3",rows,2)
    save(db,"axis_samples","name,hz,sample,nx,ny,nz",normals,3)
    save(db,"field_landscape","name,hz,tilt_deg,azimuth_deg,deltaF_J_m3",landscape,4)
    return rows

def save(db,name,cols,rows,key):
    names=cols.split(",")
    db.execute(f"create table if not exists {name}({cols},primary key({','.join(names[:key])}))")
    db.executemany(f"insert or replace into {name} values({','.join('?' for _ in names)})",rows)

def ordering(db):
    # Complex envelope of Px+iPy = P psi exp(i q0 z); z-integrated modes.
    # Positive bulk detuning represents quench into the helical phase.
    rows=[]
    for seed in (7,19,31):
        rng=np.random.default_rng(seed)
        n=64
        y,x=np.mgrid[:n,:n]*2*np.pi/n
        h=1+.18*np.cos(x)*np.sin(y)
        bottom=np.exp(1j*(.6*np.sin(x)+.3*np.cos(y)))
        top=np.exp(1j*(Q*8e-6*(h-1)+.4))
        psi=.02*(rng.normal(size=h.shape)+1j*rng.normal(size=h.shape))
        def diff(a): return np.angle(np.exp(1j*a))
        for step in range(4001):
            if step==2000:
                # Partial loss of amplitude and flow-imposed common orientation.
                psi=.25*psi+.20*np.exp(1j*(.8+.5*np.sin(y)))
            if step%40==0:
                phase=np.angle(psi)
                dx=diff(np.roll(phase,-1,1)-phase)
                dy=diff(np.roll(phase,-1,0)-phase)
                wind=dx+np.roll(dy,-1,1)-np.roll(dx,-1,0)-dy
                rows.append((seed,step,step*.08,np.mean(abs(psi)),abs(psi.mean()),int(np.abs(np.rint(wind/(2*np.pi))).sum())))
            flux=np.zeros_like(psi)
            for axis in (0,1):
                face=(h+np.roll(h,-1,axis))/2*(np.roll(psi,-1,axis)-psi)
                flux+=face-np.roll(face,1,axis)
            psi+=.08*((1-abs(psi)**2)*psi+flux/h+(.012*bottom+.007*top-.019*psi)/h)
            assert np.isfinite(psi).all()
    save(db,"helix_quench","seed,step,time_reduced,mean_amplitude,phase_coherence,absolute_windings",rows,2)
    return np.array(rows)

def main():
    with sqlite3.connect(ROOT/"materials.sqlite") as db:
        p=protocols(db)
        a=ordering(db)
    fig,ax=plt.subplots(1,3,figsize=(12,3.6))
    for name in dict.fromkeys(r[0] for r in p):
        selected=[r for r in p if r[0]==name]
        ax[0].semilogx([r[1] for r in selected],[r[3] for r in selected],label=name)
    ax[0].set(xlabel="Drive frequency (Hz)",ylabel="Median final axis tilt (degrees)")
    ax[0].legend(fontsize=7)
    for s in (7,19,31):
        b=a[a[:,0]==s]
        ax[1].plot(b[:,2],b[:,3])
        ax[2].plot(b[:,2],b[:,5])
    for i,title in [(1,"Helix envelope magnitude"),(2,"Phase windings")]:
        ax[i].axvline(160,color="gray",ls=":")
        ax[i].set(xlabel="Reduced time",ylabel=title)
    fig.tight_layout()
    fig.savefig(ROOT/"multiaxis.png")
if __name__=="__main__": main()
