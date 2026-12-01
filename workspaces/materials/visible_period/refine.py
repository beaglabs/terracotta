"""Inverse twist requirement and robustness of angular separation to common background."""
import sqlite3
from itertools import product
from pathlib import Path
import numpy as np

dbpath=Path(__file__).resolve().parents[1]/'polar_fluids/materials.sqlite'
with sqlite3.connect(dbpath) as db:
    db.execute('create table if not exists vp_twist(P0_nm,P_nm,K_pN,h_N_m,work_J_m3,primary key(P0_nm,P_nm,K_pN))')
    for origin,target,k in product([450,697],[280,350,400],[1,3,10]):
        dq=2*np.pi*1e9*(1/target-1/origin)
        db.execute('insert or replace into vp_twist values(?,?,?,?,?)',
                   (origin,target,k,k*1e-12*dq,.5*k*1e-12*dq*dq))
    db.execute('create table if not exists vp_frontier(pitch2,sep,exchange,sigma,common,TV,ratio,mean_uW,pareto,primary key(pitch2,sep,exchange,sigma,common))')
    for sep,ex,width,common in product([0,30],[0,.2],[5,18],[0,.5,1]):
        cases=[]
        for p in [350,375]:
            rows=db.execute('select photon_per_incident,uW_per_mW from vp_budget where pitch2=? and pump_sep_nm=? and exchange=? and em_sigma_nm=? order by pump,lo_deg',(p,sep,ex,width)).fetchall()
            photons,power=np.array(rows).reshape(2,4,2).T
            shapes=photons/photons.sum(axis=0)
            shapes=(1-common)*shapes+common*shapes.mean(axis=1,keepdims=True)
            tv=.5*abs(shapes[:,0]-shapes[:,1]).sum()
            s=np.linalg.svd(shapes,compute_uv=False)
            cases.append((p,sep,ex,width,common,tv,s[1]/s[0],power.sum(axis=0).mean()))
        for r in cases:
            dominated=any(t[5]>=r[5]-1e-12 and t[7]>=r[7]-1e-12 and
                          (t[5]>r[5]+1e-12 or t[7]>r[7]+1e-12) for t in cases)
            db.execute('insert or replace into vp_frontier values(?,?,?,?,?,?,?,?,?)',(*r,int(not dominated)))
    db.execute('create table if not exists vp_evidence(material,observation,status,conditions,source,primary key(material,observation))')
    db.executemany('insert or replace into vp_evidence values(?,?,?,?,?)',[
        ('F7','448 nm diffraction near 40 degrees','measured','2 um parallel rubbed cell; cooling onset','10.1002/adma.75002'),
        ('F7*','8.8 um apparent pitch before dislocation','measured/inferred','under-twisted confined chiral ferroelectric texture','10.1002/adma.75002'),
        ('heliconical cholesteric','full and half pitch bands with different polarization selection','measured','tilted heliconical system','10.1002/adom.71208'),
        ('cholesteric droplet','omnidirectional lasing','measured','dye in self-assembled droplet and carrier liquid','10.1364/OE.18.026995'),
        ('PDI/HEAF','chromonic ordering and fluorescence change','measured','cationic dye in ionic solvent','10.1039/D1CC05800B')])
    print(db.execute('select * from vp_frontier where pitch2=375 and sep=30 and exchange=.2 and sigma=18').fetchall())
    db.execute('create table if not exists vp_molecules(id primary key,smiles,role,status)')
    db.executemany('insert or replace into vp_molecules values(?,?,?,?)',[
        ('CB-ether-A','N#Cc1ccc(-c2ccc(OC[C@H](C)CC)cc2)cc1','chiral terminal ether on cyanobiphenyl core','proposed'),
        ('CB-ether-B','N#Cc1ccc(-c2ccc(OC[C@@H](C)CC)cc2)cc1','opposite enantiomer','proposed'),
        ('CB-ether-linear','N#Cc1ccc(-c2ccc(OCCCCC)cc2)cc1','same carbon count unbranched control','proposed')])
    # Equal-yield monomers and pairs can have different survival of the host texture.
    # Use existing concentration model, with unity retention as an upper scenario.
    guest=db.execute('select wt_pct,min(paired),max(paired),min(absorption*q_eff),max(absorption*q_eff) from f7_guest group by wt_pct').fetchall()
    db.execute('create table if not exists vp_guest(wt_pct primary key,min_paired,max_paired,min_generated,max_generated)')
    db.executemany('insert or replace into vp_guest values(?,?,?,?,?)',guest)
