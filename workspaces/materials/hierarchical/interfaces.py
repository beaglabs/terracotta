"""Finite-inventory interfaces and two optically pumped domains."""
from pathlib import Path
from itertools import product
import sqlite3
import numpy as np
from scipy.optimize import least_squares

ROOT=Path(__file__).resolve().parent
def main():
    with sqlite3.connect(ROOT.parent/'polar_fluids/materials.sqlite') as db:
        db.execute("create table if not exists hier_interface(wt_each,dg_kT,da_kT,air_axis_deg,glass_cover,air_cover,mean_deg,mismatch_deg,pareto,primary key(wt_each,dg_kT,da_kT,air_axis_deg))")
        for eg,ea,tilt in product([4,7,10],[4,7,10],[0,20]):
            rows=[]
            for wt in [.005,.015,.025,.05,.1]:
                mass=np.array([.299,.4]) # illustrative kg/mol; activity and inventory sensitivity
                total=1000*wt/100/mass
                affinity=np.exp([[eg,2],[2,ea]])/1000
                def coverage(c):
                    z=affinity*c
                    return z/(1+z.sum(1)[:,None])
                def balance(c):return (c+2e-6/8e-6*coverage(c).sum(0)-total)/total
                c=least_squares(balance,total,bounds=(0,np.inf),gtol=1e-13).x
                assert np.max(abs(balance(c)))<1e-7
                g,a=coverage(c).diagonal()
                glass=(1-g)*8;air=(1-a)*(-12)+a*tilt
                rows.append((wt,eg,ea,tilt,g,a,(glass+air)/2,abs(glass-air)))
            loss=np.array([[r[0],abs(r[6]),r[7]] for r in rows])
            keep=[not np.any(np.all(loss<=v,1)&np.any(loss<v,1)) for v in loss]
            db.executemany("insert or replace into hier_interface values(?,?,?,?,?,?,?,?,?)",[(*r,int(k)) for r,k in zip(rows,keep)])
        db.execute("create table if not exists hier_modes(delta_az_deg,Sabs,FRET_fraction,cross_over_on,condition_number,primary key(delta_az_deg,Sabs,FRET_fraction))")
        for angle,S,f in product([0,30,60,90],[0,.3,.6,.9],[0,.1,.4]):
            # Dipole absorption along two pump polarizations aligned with the two axes.
            alpha=1+2*S
            beta=1-S+3*S*np.cos(np.deg2rad(angle))**2
            on=(1-f)*alpha+f*beta
            cross=(1-f)*beta+f*alpha
            cond=(on+cross)/(on-cross) if on-cross>1e-12 else None
            db.execute("insert or replace into hier_modes values(?,?,?,?,?)",(angle,S,f,cross/on,cond))
        print(db.execute('select mean_deg,mismatch_deg from hier_interface where wt_each=.05 and dg_kT=7 and da_kT=7 order by air_axis_deg').fetchall())
if __name__=="__main__":main()
