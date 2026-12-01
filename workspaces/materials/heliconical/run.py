"""Continuum heliconical response + joint spectral/angular photon budget."""
from pathlib import Path
from itertools import product
import csv
import sqlite3
import numpy as np
from scipy.special import roots_legendre
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
EPS=8.8541878e-12
def state(field,k3=.45e-12,k2=3e-12,p0=1.8e-6,de=4):
    # E is RMS V/um. Return None beyond the stationary conical branch.
    p=2*np.pi*np.sqrt(k3/(EPS*de))/(field*1e6)
    s=(p/p0-k3/k2)/(1-k3/k2)
    if not 0<s<1:return None
    no,ne=1.53,1.75
    nex=no*ne/np.sqrt(ne**2*(1-s)+no**2*s)
    return p*1e9,np.degrees(np.arcsin(np.sqrt(s))),nex-no,(nex+no)/2

def spectrum(field,center,sigma,loss,nodes):
    st=state(field)
    p,theta,dn,n=st if st else (1,0,0,1.53)
    wl=np.arange(480.,761.,2)
    f=np.exp(-.5*((wl-center)/18)**2);f/=f.sum()
    z,weight=nodes
    output=[]
    for lo,hi in [(0,15),(15,30),(30,60),(60,90)]:
        def cosine(angle):return np.sqrt(1-(np.sin(np.radians(angle))/n)**2)
        a,b=cosine(hi),cosine(lo)
        u=(a+b+(b-a)*z)/2
        v=np.sqrt(np.maximum(0,1-n*n*(1-u*u)))
        tr=1-.5*(((n*u-v)/(n*u+v))**2+((u-n*v)/(u+n*v))**2)
        reflect=0
        for offset,prob in [(-np.sqrt(3)*sigma,1/6),(0,2/3),(np.sqrt(3)*sigma,1/6)]:
            c=np.cos(np.arccos(u)+np.radians(offset))
            det=2*np.pi*(n*c/wl[:,None]-1/p)
            k=np.pi*dn/wl[:,None]
            g=np.sqrt((k*k-det*det)+0j)
            t=np.sinh(8000*g)/np.where(abs(g)>1e-14,g,1)
            t=np.where(abs(g)>1e-14,t,8000)
            reflect+=prob*abs(k*t/(np.cosh(8000*g)-1j*det*t))**2
        # Emitter at mid-height, reflector beneath it; loss includes scattering out.
        direct=np.exp(-loss*4e-6/u)
        returnpath=np.exp(-loss*12e-6/u)
        escaped=(b-a)/4*((direct+.5*reflect*returnpath)*tr)@weight
        output.append(f*escaped)
    return np.array(output)

def main():
    nodes=roots_legendre(32)
    rows=[]; modes=[]; budgets=[]
    for E in np.linspace(.85,2.55,35):
        st=state(E)
        if st:rows.append((E,*st,st[0]*st[2]))
    for E,disorder,loss,separation,transfer in product([1.65,1.8,2.0],[0,6],[0,15000],[0,30],[0,.2]):
        # Domains differ in pitch response by 5% (effective field/elastic scale).
        H=np.stack([spectrum(E,605,disorder,loss,nodes),spectrum(E*1.05,605+separation,disorder,loss,nodes)],axis=-1)
        # Equal area, equal thickness. Gaussian absorption, fixed OD at peak.
        pump=np.array([525,525+separation])
        abscoef=np.exp(-.5*((pump[:,None]-pump[None,:])/18)**2)
        A=.5*(-np.expm1(-.18*abscoef))
        mix=np.array([[1-transfer,transfer],[transfer,1-transfer]])
        # Same illustrative yield for both guest populations, per absorbed photon.
        M=H.reshape(-1,2)@(.35*mix@A)
        full=np.linalg.svd(M,compute_uv=False)
        angular=np.linalg.svd(M.reshape(4,-1,2).sum(1),compute_uv=False)
        spectral=np.linalg.svd(A,compute_uv=False)
        cosine=M[:,0]@M[:,1]/(np.linalg.norm(M[:,0])*np.linalg.norm(M[:,1]))
        modes.append((E,disorder,loss,separation,transfer,spectral[1]/spectral[0],full[1]/full[0],angular[1]/angular[0],cosine,A[1,0]/A[0,0]))
        for i,(lo,hi) in enumerate([(0,15),(15,30),(30,60),(60,90)]):
            photons=M.reshape(4,-1,2)[i,:,0]
            watts=(photons*pump[0]/np.arange(480.,761.,2)).sum()*1e-3
            budgets.append((E,disorder,loss,separation,transfer,lo,hi,photons.sum()/sum(A[:,0]),watts))
    fig,ax=plt.subplots(1,2,figsize=(9,3.5))
    r=np.array(rows)
    ax[0].plot(r[:,0],r[:,1]*r[:,4],label="Bragg center")
    ax[0].fill_between(r[:,0],r[:,1]*r[:,4]-r[:,5]/2,r[:,1]*r[:,4]+r[:,5]/2,alpha=.3)
    ax[0].set(xlabel="Field (V/µm)",ylabel="Wavelength (nm)")
    ax[1].plot(r[:,0],r[:,2])
    ax[1].set(xlabel="Field (V/µm)",ylabel="Molecular cone angle (degrees)")
    fig.tight_layout();fig.savefig(ROOT/"response.png")
    with sqlite3.connect(ROOT.parent/"polar_fluids/materials.sqlite") as db:
        def save(table,cols,keys,data):
            db.execute(f"create table if not exists {table}({cols},primary key({keys}))")
            db.executemany(f"insert or replace into {table} values({','.join('?' for _ in cols.split(','))})",data)
        with (ROOT/"evidence.csv").open() as stream:
            evidence=csv.reader(stream)
            next(evidence)
            save("hc_evidence","material,quantity,value,unit,conditions,source","material,quantity,source",list(evidence))
        base="field_V_um,disorder_deg,loss_m_inv,separation_nm,transfer"
        save("hc_states","field_V_um,pitch_nm,cone_deg,delta_n,n_average,width_nm","field_V_um",rows)
        save("hc_modes",base+",excitation_ratio,joint_ratio,angular_ratio,column_cosine,cross_excitation",base,modes)
        save("hc_budget",base+",lo_deg,hi_deg,external_per_absorbed,W_per_mW_incident",base+",lo_deg",budgets)
    for r in modes:
        if r[:5]==(1.8,6,15000,30,.2):print(r)
    print([r[-2:] for r in budgets if r[:5]==(1.8,6,15000,30,.2)])
    assert all(0<=r[-2]<.35 for r in budgets)
    assert max(r[6] for r in modes if r[3]==0)<1e-12
if __name__=="__main__":main()
