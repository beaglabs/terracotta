"""F7 material sensitivity and inverse requirements. Run from any directory."""
from pathlib import Path
from itertools import product
import sqlite3

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DB = ROOT.parent / "polar_fluids/materials.sqlite"
DOSES = [0, .001, .005, .01, .025, .05, .1]
NA = 6.02214076e23


def guest_rows():
    # Sensitivity to unknown guest molecular volume, association and radiative rates.
    for dose, mass, association, q_single, q_pair in product(
            DOSES, [1000, 2000], [1e2, 1e4, 1e6], [.005,.08], [.03,.18]):
        concentration = 1000*(dose/100)/mass  # mol/L at density 1 g/mL
        monomer = 2*concentration/(1+np.sqrt(1+8*association*concentration))
        paired = 1-monomer/concentration if concentration else 0
        yield_mix = (1-paired)*q_single+paired*q_pair if dose else 0
        absorb = 1-10**(-4e4*concentration*8e-4)
        near = -np.expm1(-4*np.pi/3*(4e-9)**3*concentration*1000*NA)
        yield (dose,mass,association,q_single,q_pair,concentration,paired,near,yield_mix,absorb)


def angular(tilt, order, transfer, resolution=64):
    # Uniform bins of external solid angle, with solid-angle Jacobian for refraction.
    n=1.55
    v=(np.arange(resolution)+.5)/resolution
    phi=2*np.pi*(np.arange(2*resolution)+.5)/(2*resolution)
    u=np.sqrt(1-(1-v*v)/n**2)
    s=np.stack([-np.sin(phi),np.cos(phi),0*phi],axis=-1)
    p=np.stack(np.broadcast_arrays(u[:,None]*np.cos(phi),u[:,None]*np.sin(phi),
               -np.sqrt(1-u[:,None]**2)),axis=-1)
    ts=1-((n*u-v)/(n*u+v))**2
    tp=1-((u-n*v)/(u+n*v))**2
    angle=np.deg2rad(tilt)
    patterns=[]
    absorptions=[]
    for sign in [-1,1]:
        axis=np.array([sign*np.sin(angle),0,np.cos(angle)])
        def proj(e):
            return (1-order)/3+order*(e@axis)**2
        patterns.append(3/(8*np.pi)*(ts[:,None]*proj(s)+tp[:,None]*proj(p))
                        *(v/(n*n*u)*np.exp(-.06/u))[:,None])
        pumps=np.array([[np.sqrt(.75),0,z*.5] for z in [-1,1]])
        absorptions.append(3*proj(pumps)/2)  # optically thin, half-area domains
    angular_density=np.moveaxis(patterns,0,-1)@np.array([[1-transfer,transfer],
                            [transfer,1-transfer]])@absorptions
    density=angular_density[:,:,0]
    pixel=2*np.pi/density.size
    halves=np.array([angular_density[:,mask].sum(axis=(0,1))*pixel
                     for mask in [np.cos(phi)<0,np.cos(phi)>0]])
    vals=np.linalg.svd(halves,compute_uv=False)
    ratio=vals[1]/vals[0]
    # Narrowest solid angle containing half of escaped flux, mapped to equal-area cap.
    count=np.searchsorted(np.cumsum(np.sort(density.ravel())[::-1]),density.sum()/2)+1
    half_angle=np.rad2deg(np.arccos(1-count/density.size))
    return (ratio, halves[:,0].min()/halves[:,0].max(),half_angle,*halves.ravel())


def main():
    with sqlite3.connect(DB) as db:
        def save(name,fields,key,rows):
            db.execute(f"CREATE TABLE IF NOT EXISTS f7_{name} ({fields}, PRIMARY KEY({key}))")
            db.executemany(f"INSERT OR REPLACE INTO f7_{name} VALUES({','.join('?' for _ in fields.split(','))})",rows)
        reg=('T-F7-A05',1,'DIO 69.965; C1 29.985; TPE–rufigallol–TPE 6b 0.05',
             'proposed; primary control undoped F7','10.1002/adma.75002; S0022286021017713')
        db.execute('INSERT INTO formulation_registry VALUES(?,?,?,?,?) ON CONFLICT(id) DO NOTHING',reg)
        assert db.execute('SELECT * FROM formulation_registry WHERE id=?',(reg[0],)).fetchone()==reg
        guests=list(guest_rows())
        save('guest','wt_pct,M_g_mol,K_per_M,q_m,q_d,molar,paired,within_4nm,q_eff,absorption',
             'wt_pct,M_g_mol,K_per_M,q_m,q_d',guests)
        candidates=[(1,'F7','DIO 70 / C1 30','measured parent; primary control')]
        for dose in DOSES[1:]:
            candidates.append((2,'6b '+str(dose),f'DIO {(100-dose)*.7:g} / C1 {(100-dose)*.3:g} / 6b {dose}','hypothesis; dose response'))
        for c in [25,27.5,32.5,35]:
            candidates.append((2,'binary '+str(c),f'DIO {100-c} / C1 {c}','hypothesis; phase boundary perturbation'))
        for guest in ['DCM','PM597','1-methyl-1,2,3,4,5-pentaphenylsilole']:
            candidates.append((3,guest,f'DIO 69.965 / C1 29.985 / {guest} 0.05','hypothesis; guest control'))
        for additive in ['RM734','compound 2 of Gibb et al. 2024']:
            candidates.append((4,additive,f'DIO 68.6 / C1 29.4 / {additive} 2','hypothesis; ternary phase screen'))
        save('portfolio','priority,candidate,wt_pct_recipe,status','candidate',candidates)
        interfaces=[]
        for thickness,k,w,diff,gamma in product([2,8,20],[1,10],[1e-6,1e-4],[1e-12,1e-10],[.1,1]):
            h=thickness*1e-6
            # Harmonic anchoring of equal strength on each side, 20-degree preferred mismatch.
            extrap=k*1e-12/w
            mismatch=20*h/(h+2*extrap)
            interfaces.append((thickness,k,w,diff,gamma,mismatch,h*h/(np.pi**2*diff),
                               np.sqrt(k*1e-12/gamma)*1e6))
        save('interface','h_um,K_pN,W_J_m2,D_m2_s,gamma_Pas,mismatch_deg,tau_diff_s,one_sec_growth_um',
             'h_um,K_pN,W_J_m2,D_m2_s,gamma_Pas',interfaces)
        phase=[]
        for c,low,high in product([25,27.5,30,32.5,35],[-1.2,0,1.2],[-1.2,0,1.2]):
            lower=21+low*(c-30)
            upper=29+high*(c-30)
            phase.append((c,low,high,lower,upper,max(0,min(35,upper)-max(15,lower))))
        save('phase','C1_host_pct,slope_lower,slope_upper,low_C,high_C,target_overlap_K',
             'C1_host_pct,slope_lower,slope_upper',phase)
        structures=[]
        for period,index,harmonic in product([448/np.sin(np.deg2rad(40)),350,400],[1.5,1.65],[1,2]):
            structures.append((period,index,harmonic,period/harmonic,2*index*period/harmonic))
        save('period','axis_period_nm,n,harmonic,dielectric_period_nm,bragg_nm','axis_period_nm,n,harmonic',structures)
        modes=[(*args,*angular(*args)) for args in product([0,30,45],[0,.6,.9],[0,.1,.2])]
        save('angle','tilt,S,transfer,s2_s1,off_on,half_flux_cap_deg,L1,L2,R1,R2','tilt,S,transfer',modes)
        reference=angular(30,.6,.2)
        budgets=[]
        for dose,m,k,qm,qd,conc,paired,near,q,absorb in guests:
            # Thin absorption limit; rescale by peak OD to bound angular nonlinearity.
            scale=np.log(10)*4e4*conc*8e-4*q*1000*500/570
            budgets.append((dose,m,k,qm,qd,scale*reference[3],scale*reference[5]))
        save('power','wt_pct,M_g_mol,K_per_M,q_m,q_d,left_uW_mW,right_uW_mW',
             'wt_pct,M_g_mol,K_per_M,q_m,q_d',budgets)
        polar=[]
        for pitch,k,ptrans,gamma,hz in product([350,700],[1,10],[.002,.02],[.1,1],[0,10,1000]):
            stiffness=k*1e-12*(2*np.pi/(pitch*1e-9))**2
            tau=gamma/stiffness
            field=.1*np.hypot(stiffness,2*np.pi*hz*gamma)/ptrans/1e6
            polar.append((pitch,k,ptrans,gamma,hz,tau,field))
        save('polar','pitch_nm,K_pN,Ptrans_C_m2,gamma_Pas,Hz,tau_s,E_V_um_for_01rad',
             'pitch_nm,K_pN,Ptrans_C_m2,gamma_Pas,Hz',polar)
        # Keep nondominated designs per uncertain excitation-exchange scenario.
        frontier=[]
        for row in modes:
            _,_,f,r,_,w,l,_,right,_=row
            obj=np.array([r,-w,l+right])
            dominated=False
            for other in modes:
                if other[2]!=f: continue
                diff=np.array([other[3],-other[5],other[6]+other[8]])-obj
                dominated |= np.all(diff>=-1e-10) and np.any(diff>1e-10)
            frontier.append((*row[:3],int(not dominated)))
        save('pareto','tilt,S,transfer,nondominated','tilt,S,transfer',frontier)
        assert all(0<=r[6]<=1 and 0<=r[8]<=1 for r in guests)
        assert all(r[3]<1e-12 for r in modes if not r[0] or not r[1])
        assert np.allclose(reference,angular(30,.6,.2,128),rtol=.003)
        assert db.execute('pragma quick_check').fetchone()==('ok',)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    for sl,sh,label in [(0,0,'Unchanged'),(-1.2,1.2,'Widens with C1'),(1.2,-1.2,'Widens with DIO')]:
        rows=np.array([r for r in phase if r[1:3]==(sl,sh)])
        axes[0].plot(rows[:,0],rows[:,3],label=label)
        axes[0].plot(rows[:,0],rows[:,4],color=axes[0].lines[-1].get_color(),ls='--')
    axes[0].set(xlabel='C1 in binary host (wt%)',ylabel='Conditional boundaries (°C)')
    axes[0].legend(fontsize=7)
    for k in [1e2,1e4,1e6]:
        rows=np.array([r for r in guests if r[1:5]==(2000,k,.005,.18) and r[0]>0])
        axes[1].semilogx(rows[:,0],rows[:,6],label=f'K = {k:g} /M')
    axes[1].set(xlabel='6b loading (wt%)',ylabel='Guest molecules in pairs')
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT/'sensitivity.png',dpi=160)


if __name__=='__main__':
    main()
