"""Thermally activated helix onset surrogate: test a finite critical seed and quench."""
import numpy as np
import sqlite3
from pathlib import Path
from multiaxis import save

def main():
    rows=[]
    for radius in [0,2,4,8,12]:
        rng=np.random.default_rng(313)
        y,x=np.mgrid[-32:32,-32:32]
        psi=.015*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
        psi+=np.exp(1j*.4)*(np.hypot(x,y)<radius)
        for i in range(3001):
            if i%150==0:
                rows.append((radius,i,np.mean(abs(psi)>.7),np.mean(abs(psi))))
            # F = |grad psi|²/2 + a r²/2 - b r⁴/4 + r⁶/6
            lap=sum(np.roll(psi,d,j)-psi for d in [-1,1] for j in [0,1])
            r2=abs(psi)**2
            psi+=.07*(lap+(-.1+1.2*r2-r2**2)*psi)
    with sqlite3.connect(Path(__file__).with_name("materials.sqlite")) as db:
        save(db,"seed_barrier","radius_lattice,step,ordered_area,mean_amplitude",rows,2)
    print(rows[20::21])
if __name__=="__main__": main()
