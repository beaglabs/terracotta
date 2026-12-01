"""Rebuild conditional Pareto comparisons and literature-fit curves after run.py."""
import sqlite3
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
with sqlite3.connect(root.parent/'polar_fluids/materials.sqlite') as db:
    fig, axes=plt.subplots(1,2,figsize=(9,3.7))
    for k,de in [(.45,4),(.15,12),(.05,30)]:
        points=db.execute("select pitch_nm,internal_V_um from lf_field where K33_pN=? and delta_eps=? order by pitch_nm",(k,de)).fetchall()
        axes[0].plot(*zip(*points),label=f"{k} pN, Δε={de}")
    axes[0].set(xlabel="Pitch (nm)",ylabel="Required internal field (V/µm)")
    axes[0].legend()
    e=np.linspace(0,.4,41)
    for pct,center,slope in [(3.,480,970),(3.4,415,1170)]:
        axes[1].plot(e,center+slope*e**2,label=f"{pct}% R5011 cell fit")
    axes[1].scatter([0,.4],[480,670],label="3% reported endpoints",color='black')
    axes[1].set(xlabel="Nominal cell field (V/µm)",ylabel="Reflection wavelength (nm)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root/'field.png',dpi=160)
    # Compare orientation designs only within like exchange and population spectra.
    # Maximize angular separability and absolute collected photons per absorbed photon.
    db.execute("create table if not exists lf_pareto (tilt,S,exchange,separation_nm,nondominated,primary key(tilt,S,exchange,separation_nm))")
    for f in (0,.2):
        for sep in (0,30):
            rows=db.execute("select tilt_deg,S,angular_ratio,external_per_absorbed from lf_angle where exchange=? and separation_nm=?",(f,sep)).fetchall()
            for angle,s,ratio,escape in rows:
                dominated=any(r>=ratio-1e-12 and y>=escape-1e-12 and (r>ratio+1e-12 or y>escape+1e-12) for _,_,r,y in rows)
                db.execute("insert or replace into lf_pareto values (?,?,?,?,?)",(angle,s,f,sep,int(not dominated)))
    print(db.execute('pragma integrity_check').fetchone())
