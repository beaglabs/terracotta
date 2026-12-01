"""Conditional transfer of measured repeatable molecular twisting changes."""
from pathlib import Path
from itertools import product
import sys,csv,sqlite3
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'dynamic_defects'))
from run import optics  # resolved to preceding branch when executed as a script


def run():
    wl=np.arange(470.,631.,2)
    curves=[]; budgets=[]; modes=[]; figs=[]
    for change in [-.37,-.0925,0,.0925,.37]:
        # 1 mol% S-1-5 times measured 37 /um swing in E7. Sign and coupling scenarios.
        pitch=1/(1/.350+change)
        profile=np.full(128,.350/pitch-1)
        for angle in [0,30,60]:
            r,t,phase=optics(profile,angle,wl,contrast=1)
            curves.extend(zip([change]*len(wl),[pitch]*len(wl),[angle]*len(wl),wl,r,t,phase))
            if angle==0: figs.append((change,r))
        wave=np.arange(488.,606.,4)
        line=np.exp(-.5*((wave-542)/16)**2)
        line/=line.sum()
        kernel=[]
        for low,high in [(0,20),(20,45),(45,90)]:
            a,b=np.cos(np.radians([high,low]))
            nodes,weights=np.polynomial.legendre.leggauss(8)
            output=0
            for v,w in zip((a+b+(b-a)*nodes)/2,weights):
                u=np.sqrt(1-(1-v*v)/1.52**2)
                T=optics(profile,np.degrees(np.arccos(v)),wave,contrast=1)[1]
                output+=w*(b-a)/4*v/(1.52**2*u)*T*np.exp(-.06/u)
            kernel.append(output*line)
        budgets.append((change,np.array(kernel)))
    base=dict(budgets)[0]
    power_rows=[]
    for change,kernel in budgets:
        for sep,transfer in product([0,30],[0,.2]):
            absorb=-.5*np.expm1(-.03*np.exp(-.5*(np.array([[0,sep],[sep,0]])/18)**2))
            m=np.stack([base,kernel],axis=-1)@(.05*np.array([[1-transfer,transfer],[transfer,1-transfer]])@absorb)
            angular=m.sum(1)
            ratio=np.linalg.svd(angular,compute_uv=False)
            normalized=angular/angular.sum(0)
            tv=.5*abs(normalized[:,0]-normalized[:,1]).sum()
            power=(m*(np.array([490,490+sep])/wave[:,None])[None,:,:]).sum(1)*1000
            modes.append((change,sep,transfer,ratio[1]/ratio[0],tv,power.sum(0).mean()))
            for i,j in product(range(2),range(3)):
                power_rows.append((change,sep,transfer,i,j,power[j,i],angular[j,i]/absorb[:,i].sum()))
    assert all(r[3]<1e-12 for r in modes if r[0]==0 or r[1]==0)
    fig,ax=plt.subplots(figsize=(7,4))
    for change,r in figs: ax.plot(wl,r,label=f'{change:+g} µm⁻¹')
    ax.set(xlabel='Wavelength (nm)',ylabel='Normal-incidence reflectance')
    ax.legend(title='Change in inverse pitch')
    fig.tight_layout();fig.savefig(ROOT/'spectral_response.png',dpi=150)
    with sqlite3.connect(ROOT.parent/'polar_fluids/materials.sqlite') as db:
        def save(name,columns,nkeys,rows):
            cols=columns.split(',')
            db.execute(f'create table if not exists rc_{name} ({columns},primary key({",".join(cols[:nkeys])}))')
            db.executemany(f'insert or replace into rc_{name} values({",".join("?" for _ in cols)})',rows)
        save('spectra','delta_inv_um,pitch_um,angle,wl_nm,R,T,phase_rad',4,curves)
        save('angular','delta_inv_um,sep_nm,transfer,ratio,TV,mean_uW_per_mW',3,modes)
        save('power','delta_inv_um,sep_nm,transfer,pump,annulus,uW_per_mW,external_per_absorbed',5,power_rows)
        free=[]
        for x,chi in product([.0025,.01,.04,.10,.25,.5,.75,.90],[0,2,5,15]):
            # Equal solvent site, guest occupies two sites. Free energy per site in kBT.
            f=x/2*np.log(x)+(1-x)*np.log1p(-x)+chi*x*(1-x)
            free.append((x,chi,f,1/(2*x)+1/(1-x)-2*chi))
        save('mixing','vol_fraction,chi,f_kBT,curvature',2,free)
        # Equimolar, independent donor–acceptor sites; no cooperativity or solvent competition.
        association=[]
        for molar,K_dark,K_lit in product([.001,.01],[1e2,1e4],[1e2,1e4]):
            def bound(k):
                return 1-2/(1+np.sqrt(1+4*k*molar))
            association.append((molar,K_dark,K_lit,bound(K_dark),bound(K_lit)))
        save('association','site_M,K_dark_per_M,K_lit_per_M,dark_bound,lit_bound',3,association)
        time=[]
        for eps,phi,I in product([1000,30000],[.1,.5],[.015,.1,1.]):
            sigma=1000*np.log(10)*eps/6.02214076e23
            photons=I*530e-9/(6.62607015e-34*299792458)
            time.append((eps,phi,I, np.log(2)/(sigma*phi*photons)))
        save('kinetics','epsilon_Mcm,yield_iso,I_W_cm2,ideal_t50_s',3,time)
        with (ROOT/'candidates.tsv').open() as stream:
            reader=csv.reader(stream,delimiter='\t')
            save('evidence',','.join(next(reader)),1,list(reader))
        recipes=[]
        for guest in ['C3-Azo','C5-Azo','S-1-5','DAE-1o','Motor-2s','chiral proposed CN azo','linear proposed CN azo']:
            for dose in [.25,1]:
                recipes.append((guest,dose,(100-dose)*.7,(100-dose)*.3))
        save('recipes','guest,guest_wt,DIO_wt,C1_wt',2,recipes)
        frontier=[]
        for row in modes:
            same=[r for r in modes if r[1:3]==row[1:3]]
            dominated=any(r[4]>=row[4]-1e-12 and r[5]>=row[5]-1e-12 and
                          (r[4]>row[4]+1e-12 or r[5]>row[5]+1e-12) for r in same)
            frontier.append((*row[:3],int(not dominated)))
        save('front','delta_inv_um,sep_nm,transfer,nondominated',3,frontier)
        print(db.execute('pragma integrity_check').fetchone())


if __name__=='__main__':run()
