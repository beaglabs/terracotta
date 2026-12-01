"""Mass-balanced mobile surface adsorption and per-absorbed-photon guest screen."""
from pathlib import Path
import sqlite3
from itertools import product
import numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parent

def main():
    rt=8.314*298
    capacity=2e-6 # mol/m², each boundary
    rows=[]
    for wt,h,affinity in product([.005,.025,.05,.1],[4e-6,8e-6,12e-6],[4,7,10]):
        # Both molecular species supplied at wt% EACH. Illustrative 500 g/mol.
        total=np.full(2,1000*wt/100/.5)
        assoc=np.exp([[affinity,2],[2,affinity]])/1000 # per mol/m³, 1 M standard state
        def coverage(c):
            act=assoc*c
            return act/(1+act.sum(axis=1)[:,None])
        def balance(c):
            return (c+capacity/h*coverage(c).sum(axis=0)-total)/total
        bulk=least_squares(balance,total,bounds=(0,np.inf),gtol=1e-13).x
        assert max(abs(balance(bulk)))<1e-7
        occ=coverage(bulk)
        pressure=rt*capacity*np.log1p((assoc*bulk).sum(axis=1))
        # Harmonic coarse helix-axis preferences, one component. Equal controlled anchoring strength.
        for air_target in [0,.3]:
            targets=np.array([.13,-.20])*(1-occ.diagonal())+occ.diagonal()*[0,air_target]
            mean=targets.mean()
            rows.append((wt,h,affinity,air_target,*bulk,*occ.ravel(),*pressure,
                         np.degrees(mean),np.degrees(abs(targets[0]-targets[1]))))
    with sqlite3.connect(ROOT/"materials.sqlite") as db:
        db.execute("create table if not exists stratification(wt_each,h_m,affinity_kT,air_target_rad,bulk_glass_species_M_m3,bulk_air_species_M_m3,glass_G,glass_A,air_G,air_A,glass_pressure_N_m,air_pressure_N_m,mean_axis_deg,mismatch_deg,primary key(wt_each,h_m,affinity_kT,air_target_rad))")
        db.executemany("insert or replace into stratification values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",rows)
        db.execute("insert or replace into formulation_registry values(?,?,?,?,?)",("T-FN-G05",8,"RT12155 58.32; HTG-135200-100 38.88; BDH1281 2.75; PM597 0.05","proposed low-loading reference; no measurements","10.1002/adfm.202413674; 10.1016/j.giant.2024.100316"))
        db.execute("create table if not exists guest_cones(dye,wt,order_S,cone_axis,abs_peak_nm,em_peak_nm,reference_qy,cone_fraction,photons_per_absorbed,primary key(dye,wt,order_S,cone_axis))")
        # Internal one-sided 15-degree cone, uniaxial dipoles, no optical boundary enhancement.
        u=np.cos(np.deg2rad(15))
        for dye,abs_nm,em_nm,phi in [("PM597",524,556,.42),("PM567",518,533,.84),("coumarin 6",458,505,.78)]:
            for wt,S,direction in product([.005,.01,.025,.05],[0,.4],["parallel","perpendicular"]):
                # Average dipole radiation normalized over the sphere.
                p2=1 if direction=="parallel" else -.5
                fraction=(1-u)/2-S*p2*(u-u**3)/4
                survival=1/(1+wt/.1) # illustrative half-quench concentration
                db.execute("insert or replace into guest_cones values(?,?,?,?,?,?,?,?,?)",(dye,wt,S,direction,abs_nm,em_nm,phi,fraction,phi*survival*fraction))
        a=db.execute("select glass_G,air_pressure_N_m,mismatch_deg,mean_axis_deg from stratification where wt_each=.05 and h_m=.000008 and affinity_kT=7 order by air_target_rad").fetchall()
        print(a)
        print(db.execute("select dye,photons_per_absorbed from guest_cones where wt=.005 and order_S=.4 and cone_axis='perpendicular'").fetchall())
if __name__=="__main__":main()
