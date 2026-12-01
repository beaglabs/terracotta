"""Two liquidus branches and a conditional chiral liquid extraction benchmark."""
from pathlib import Path
from itertools import product
import sqlite3
import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
R=8.3144626
def thermal(pair,t12,h1,h2,w,x):
    # Regular solution with ideal, immiscible pure crystals; Omega in J/mol.
    a,b=(44,t12) if pair=="10/12" else (t12,53)
    def line(t,h,z):
        return (h+w*(1-z)**2)/(h/(t+273.15)-R*np.log(z))-273.15
    return line(a,h1,x),line(b,h2,1-x)

def mirror(wave,cosine,pitch,biref,L):
    # Lossless, index-matched coupled-wave slab for the matching circular eigenwave.
    k=np.pi*biref/wave
    delta=2*np.pi*(1.6*cosine/wave-1/pitch)
    g=np.sqrt((k*k-delta*delta)+0j)
    v=np.sinh(g*L)/np.where(abs(g)>1e-15,g,1)
    v=np.where(abs(g)>1e-15,v,L)
    return abs(k*v/(np.cosh(g*L)-1j*delta*v))**2

def main():
    with sqlite3.connect(ROOT.parent/'polar_fluids/materials.sqlite') as db:
        def save(name,cols,rows,n):
            names=cols.split(',')
            db.execute(f"create table if not exists {name}({cols},primary key({','.join(names[:n])}))")
            db.executemany(f"insert or replace into {name} values({','.join('?' for _ in names)})",rows)
        melts=[]; branches=[]
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for pair,t12,h1,h2,w in product(["10/12","12/14"],[35,45,55],[10000,20000,40000],[10000,20000,40000],[-2000,0,2000]):
            args=(pair,t12,h1,h2,w)
            def residual(x):
                a,b=thermal(*args,x)
                return a-b
            x=brentq(residual,1e-8,1-1e-8)
            eut=thermal(*args,x)[0]
            melts.append((*args,x,eut))
            for z in np.linspace(.05,.95,19):
                a,b=thermal(*args,z)
                branches.append((*args,z,a,b,max(a,b)))
            if t12==45 and h1==h2==20000 and w==0:
                z=np.linspace(.01,.99)
                a,b=thermal(*args,z)
                axes[0].plot(z,np.maximum(a,b),label=pair)
        save("hier_eutectic","pair,T12_C,H1_Jmol,H2_Jmol,Omega_Jmol,x_first,T_eut_C",melts,5)
        save("hier_liquidus","pair,T12_C,H1_Jmol,H2_Jmol,Omega_Jmol,x_first,T1_C,T2_C,envelope_C",branches,6)
        axes[0].axhspan(15,35,alpha=.1,color='green')
        axes[0].set(xlabel="Mole fraction of first salt",ylabel="Scenario liquidus (°C)")
        axes[0].legend()
        # Isotropic fluorescent sheet between air escape plane and planar liquid reflector.
        mu,wt=roots_legendre(200)
        waves=np.arange(445.,566.,1)
        spec=np.exp(-.5*((waves-504)/12)**2);spec/=spec.sum()
        optical=[]
        for pitch,biref,L in product([300,315,330],[0,.02,.08],[2000,8000]):
            for cone in [15,30,90]:
                cutoff=np.sqrt(1-(np.sin(np.deg2rad(cone))/1.6)**2)
                u=cutoff+(mu+1)*(1-cutoff)/2
                v=np.sqrt(np.maximum(0,1-1.6**2*(1-u*u)))
                T=1-.5*(((1.6*u-v)/(1.6*u+v))**2+((u-1.6*v)/(u+1.6*v))**2)
                refl=mirror(waves[:,None],u,pitch,biref,L)
                assert np.min(refl)>=0 and np.max(refl)<1+1e-10
                escaped=(1-cutoff)/4*np.sum(wt*T*(1+.5*(spec@refl)))
                optical.append((pitch,biref,L,cone,escaped,.24*escaped))
            if L==8000 and biref==.08:
                angles=np.linspace(0,35,160)
                axes[1].plot(angles,mirror(504,np.cos(np.deg2rad(angles)),pitch,biref,L),label=f"{pitch} nm")
        save("hier_escape","pitch_nm,birefringence,L_nm,external_cone_deg,escape_per_emitted,conditional_per_absorbed",optical,4)
        axes[1].set(xlabel="Internal angle (°)",ylabel="Matching-helicity reflectance at 504 nm")
        axes[1].legend()
        fig.tight_layout();fig.savefig(ROOT/'hierarchy.png')
        for pair in ["10/12","12/14"]:
            vals=[r[-1] for r in melts if r[0]==pair]
            print(pair,np.percentile(vals,[0,50,100]))
        print([r for r in optical if r[0]==315 and r[2]==8000 and r[3]==15])
if __name__=="__main__":main()
