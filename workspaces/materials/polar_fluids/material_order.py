"""Paired surface disorder propagation and post-shear relaxation, without field torque."""
from pathlib import Path
import sqlite3
import numpy as np
ROOT=Path(__file__).resolve().parent

def main():
    rng=np.random.default_rng(617)
    rows=[]
    for trial in range(128):
        n=128
        dx=2e-6
        q=2*np.pi*np.fft.fftfreq(n,dx)
        patch=10**rng.uniform(-5.7,-4.7)
        texture=np.fft.ifft(np.fft.fft(rng.normal(size=n))*np.exp(-.5*(q*patch)**2)).real
        texture=(texture-texture.mean())/texture.std()
        h=rng.uniform(4,10)*1e-6
        W=10**rng.uniform(-6,-4)
        K=3e-12
        gamma=10**rng.uniform(-1,1)
        air=rng.uniform(-.25,.25)
        for label,kfac,wfac,drag,airscale in [
            ("reference",1,1,1,1),("stronger_bulk",10,1,1,1),
            ("bulk_and_drag",10,1,10,1),("matched_interfaces",1,2,2,.1),
            ("conflicting_interfaces",1,2,2,2)]:
            spring=K*kfac*h*q*q+(1+wfac)*W
            force=W*.13*texture+wfac*W*air*airscale
            eq=np.fft.fft(force)/spring
            init=np.fft.fft(np.full(n,.30))
            tau=gamma*drag*h/spring
            t1=np.fft.ifft(eq+(init-eq)*np.exp(-1/tau)).real
            t=np.fft.ifft(eq).real
            rows.append((trial,label,np.degrees(t.std()),np.degrees(abs(t.mean())),np.degrees(np.sqrt(np.mean(t*t))),np.degrees(np.sqrt(np.mean(t1*t1))),tau[0]))
    with sqlite3.connect(ROOT/"materials.sqlite") as db:
        db.execute("create table if not exists spontaneous_order_sweep(trial,mechanism,spread_deg,bias_deg,rms_deg,rms_1s_deg,tau0_s,primary key(trial,mechanism))")
        db.executemany("insert or replace into spontaneous_order_sweep values(?,?,?,?,?,?,?)",rows)
        for label in dict.fromkeys(r[1] for r in rows):
            print(label,np.round(np.median([r[2:] for r in rows if r[1]==label],axis=0),3))
if __name__=="__main__":main()
