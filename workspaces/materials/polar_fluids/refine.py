"""Second screening pass: append inverse limits and SH order checks to the database."""
from itertools import product
from pathlib import Path
import sqlite3
import numpy as np
from scipy.special import j1

def main():
    root=Path(__file__).resolve().parent
    with sqlite3.connect(root/"materials.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS inverse_limits(mechanism,scenario,quantity,value REAL,unit,PRIMARY KEY(mechanism,scenario,quantity))")
        rows=[]
        # Uniform-field alignment in viscous limit, tau=gamma/(PE); no ionic screening.
        for gamma,E in product([.1,1,10,100],[1e4,6e4]):
            rows.append(("polar relaxation",f"gamma={gamma} Pa s; E={E} V/m","ideal_tau",gamma/(.04*E),"s"))
        for r,n in product([5,15,30],[1.7,2.4]):
            # Dilute Rayleigh particles in n=1.5 carrier, 546 nm vacuum.
            k=2*np.pi*1.5/546e-9
            radius=r*1e-9
            sigma=8*np.pi/3*k**4*radius**6*((n**2-1.5**2)/(n**2+2*1.5**2))**2
            limit=-np.log(.97)*4*np.pi*radius**3/(3*8e-6*sigma)
            rows.append(("colloid",f"radius={r} nm; index={n}","scatter_limited_volume_fraction",limit,"fraction; dilute approximation only"))
        # Quadratic restoring energy for a laterally varying film thickness (no slip).
        for viscosity,L in product([.1,1,10],[.0005,.001]):
            t=3*viscosity/(.03*(8e-6)**3*(2*np.pi/L)**4)
            rows.append(("wipe topography",f"viscosity={viscosity} Pa s; wavelength={L} m","capillary_leveling_tau",t,"s"))
        # Rotated nonlinear dipole under circular pump: collapse to zero order at zero splay.
        x=np.arange(2048)/2048
        for span in [0,np.pi/2,np.pi,2*np.pi]:
            a=(x-.5)*span
            for helicity in [1,3]:
                spectrum=abs(np.fft.fft(np.exp(1j*helicity*a))/len(a))**2
                assert abs(spectrum.sum()-1)<1e-10
                rows.append(("ideal nonlinear PB",f"splay={span}; factor={helicity}","zero_order_fraction",spectrum[0],"fraction"))
        # Fit-free conversion from target sinusoidal phase to first-order power.
        for dn in [.0001,.001,.01]:
            rows.append(("phase screen",f"dn={dn} h=8um wavelength=546nm","matched_first_order",j1(2*np.pi*8e-6*dn/546e-9)**2,"fraction"))
        db.executemany("INSERT OR REPLACE INTO inverse_limits VALUES(?,?,?,?,?)",rows)
if __name__=="__main__":
    main()
