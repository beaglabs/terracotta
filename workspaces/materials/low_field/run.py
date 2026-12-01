"""Conditional open-film field and spontaneous emission calculations (SI internally)."""
from pathlib import Path
import sqlite3
import csv
from itertools import product
import numpy as np

ROOT = Path(__file__).resolve().parent
EPS = 8.8541878128e-12


def angular(tilt, order, exchange, separation):
    """Two opposite axes, ±30° internal oblique p pumps, equal incident photon flux."""
    mu, weights = np.polynomial.legendre.leggauss(24)
    phi = 2*np.pi*(np.arange(48)+0.5)/48
    n = 1.55
    critical_cos = np.sqrt(1-1/n**2)
    u = (1+critical_cos + mu*(1-critical_cos))/2
    v = np.sqrt(1-n*n*(1-u*u))
    sine = np.sqrt(1-u*u)
    # Local s,p polarization vectors for upward rays.
    s = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)],axis=-1)
    p = np.stack(np.broadcast_arrays(u[:,None]*np.cos(phi),u[:,None]*np.sin(phi),-sine[:,None]),axis=-1)
    ts = 1-((n*u-v)/(n*u+v))**2
    tp = 1-((u-n*v)/(u+n*v))**2
    wl = np.arange(460,701,2)
    escape, absorption = [], []
    for sign in [-1,1]:
        axis = np.array([sign*np.sin(np.deg2rad(tilt)),0,np.cos(np.deg2rad(tilt))])
        def projection(vector):
            return (1-order)/3 + order*(vector@axis)**2
        # Per-polarization dipole density is 3/(8 pi) times projection.
        density = ts[:,None]*projection(s) + tp[:,None]*projection(p)
        photons = density * (3/8/np.pi)*weights[:,None]*(1-critical_cos)/2*(2*np.pi/48)
        photons *= np.exp(-15000*4e-6/u)[:,None]
        halves = [photons[:,mask].sum() for mask in [np.cos(phi)<0,np.cos(phi)>0]]
        line = np.exp(-0.5*((wl-570-sign*separation/2)/18)**2)
        escape.append(np.outer(halves,line/line.sum()))
        pumps = np.array([[np.cos(np.pi/6),0,z*.5] for z in [-1,1]])
        absorption.append(0.5*(-np.expm1(-.18*3*projection(pumps))))
    a = np.array(absorption)
    mixing = np.array([[1-exchange,exchange],[exchange,1-exchange]])
    joint = np.moveaxis(escape,0,-1) @ (.24*mixing@a)
    angular_matrix = joint.sum(axis=1)
    def ratio(matrix):
        values = np.linalg.svd(matrix,compute_uv=False)
        return values[1]/values[0]
    power = (joint*(500/wl)[None,:,None]).sum(axis=1)*1000  # µW/mW in liquid
    return (ratio(joint.reshape(-1,2)),ratio(angular_matrix),
            *angular_matrix.flatten(),*power.flatten(),(angular_matrix.sum(0)/a.sum(0)).mean())


def main():
    field = []
    for k, anis, pitch in product([.05,.15,.45],[4,12,30],[320,360,400,440]):
        e = 2*np.pi/(pitch*1e-9)*np.sqrt(k*1e-12/(EPS*anis))/1e6
        field.append((k,anis,pitch,e))
    circuits = []
    for freq, sigma in product([10,100,1000,10000],[1e-9,1e-7,1e-5]):
        # Normal field, return electrode behind glass and remote electrode above air.
        omega = 2*np.pi*freq
        eps_star = 10+sigma/(1j*omega*EPS)
        effective_length = abs(8e-6 + eps_star*(100e-6+1e-3/5))
        circuits.append((freq,sigma,EPS*10/sigma,effective_length*.14e6))
    modes = [(*args,*angular(*args)) for args in product([0,15,30],[0,.3,.6],[0,.2],[0,30])]
    with sqlite3.connect(ROOT.parent/'polar_fluids/materials.sqlite') as db:
        def save(name, columns, keys, rows):
            db.execute(f'CREATE TABLE IF NOT EXISTS lf_{name} ({columns}, PRIMARY KEY ({keys}))')
            db.executemany(f'INSERT OR REPLACE INTO lf_{name} VALUES ({",".join("?" for _ in columns.split(","))})', rows)
        save('field','K33_pN,delta_eps,pitch_nm,internal_V_um','K33_pN,delta_eps,pitch_nm',field)
        save('circuit','Hz,sigma_S_m,charge_relax_s,V_for_internal_014','Hz,sigma_S_m',circuits)
        save('angle','tilt_deg,S,exchange,separation_nm,joint_ratio,angular_ratio,left1,left2,right1,right2,uW_left1,uW_left2,uW_right1,uW_right2,external_per_absorbed','tilt_deg,S,exchange,separation_nm',modes)
        with (ROOT/'portfolio.tsv').open() as stream:
            reader=csv.reader(stream,delimiter='\t')
            save('portfolio',','.join(next(reader)),'candidate',list(reader))
    assert all(abs(r[5])<1e-12 for r in modes if r[0]==0 or r[1]==0)
    assert all(0<r[-1]<.24 and r[4]+1e-10>=0 for r in modes)
    print(next(r for r in modes if r[:4]==(30,.6,.2,0)))
    print(circuits[7])


if __name__=='__main__':
    main()
