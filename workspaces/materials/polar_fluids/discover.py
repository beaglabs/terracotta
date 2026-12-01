"""Run from any directory; all predictions are conditional sensitivities."""
import csv
import json
import sqlite3
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import j1
from scipy.stats import linregress
import openpyxl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
def main():
    with (ROOT/"evidence.tsv").open() as f:
        evidence=list(csv.reader(f,delimiter="\t"))[1:]
    book=openpyxl.load_workbook(ROOT/"source_data_1.xlsx",read_only=True,data_only=True)
    power,signal=np.array([r[:2] for r in list(book["Figure 2d"].values)[1:] if isinstance(r[0],(float,int))]).T
    slope=linregress(np.log(power),np.log(signal))
    # Inverse pitch is linear in dopant mass percent at dilute loading.
    pitch_product=np.array([290*3.2,380*2.5])
    loading=1.6*pitch_product/546
    results=dict(shg_exponent=slope.slope,shg_slope_se=slope.stderr,points=len(power),
        chiral_loading_percent=loading.tolist(),heldout_2pct_nm=(1.6*pitch_product/2).tolist(),
        effective_index_scale=.026*.064,phase_screen_rad_for_3p8pct=brentq(lambda m:j1(m)**2-.038,0,1))
    # Nonlinear dipole projected onto circular polarization bases: phases ±a and ±3a.
    alpha=np.arange(512)*2*np.pi/512
    dipole=np.exp(2j*alpha)
    orders=[int(np.argmax(abs(np.fft.fft(dipole*np.exp(1j*s*alpha))))) for s in (-1,1)]
    assert orders==[1,3]
    results["ideal_SH_orders"]=orders
    # Effective spring against azimuthal twist, glass bottom pinned; top anchoring in parallel.
    # Infinitesimal torque, no defects. E drives rotation about a biased orientation.
    rows=[]
    h=8e-6
    K=3e-12
    P=.04
    for wavelength in [1.596e-6,10e-6,1e-3]:
        q=2*np.pi/wavelength
        stiffness=K*q/np.tanh(q*h)
        for W in [0,1e-6,3e-5,1e-4]:
            depth=np.tanh(q*h/2)/(q*h)
            rows.append((wavelength,W,1/stiffness if W==0 else 1/(stiffness+W),depth))
    # Charge-screening sensitivity for normal polarization tilt versus surface anchoring.
    results["unscreened_normal_energy_J_m2"]=P**2*h/(2*8.854e-12*10)
    results["residual_charge_fraction_at_30uJ"]=np.sqrt(3e-5/results["unscreened_normal_energy_J_m2"])
    results["capillary_pressure_for_16nm_Pa"]=.03*(2*np.pi/1.596e-6)**2*16e-9
    results["normal_gravity_pressure_Pa"]=1000*9.81*h
    with sqlite3.connect(ROOT/"materials.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS evidence(material,property,value,unit,geometry,source,status,uncertainty,PRIMARY KEY(material,property,geometry))")
        db.executemany("INSERT OR REPLACE INTO evidence VALUES(?,?,?,?,?,?,?,?)",evidence)
        db.execute("CREATE TABLE IF NOT EXISTS predictions(period_m,top_anchoring_J_m2,surface_compliance_m2_J,mean_to_surface_angle,PRIMARY KEY(period_m,top_anchoring_J_m2))")
        db.executemany("INSERT OR REPLACE INTO predictions VALUES(?,?,?,?)",rows)
        db.execute("CREATE TABLE IF NOT EXISTS structures(material PRIMARY KEY,structural_record,provenance)")
        db.executemany("INSERT OR REPLACE INTO structures VALUES(?,?,?)",[
            ("RM734","COc1ccc(C(=O)Oc2ccc(C(=O)Oc3ccc([N+](=O)[O-])cc3)cc2)c(OC)c1","SMILES transcribed from 2,4-dimethoxybenzoate structure; doi:10.1002/adom.202501378"),
            ("DIO","fluorinated aromatic ester with propyl-substituted 1,3-dioxane; positional structure in Fig. 1","doi:10.1080/02678292.2022.2058101"),
            ("BMIM-PF6","CCCCn1cc[n+](C)c1.F[P-](F)(F)(F)(F)F","1-butyl-3-methylimidazolium hexafluorophosphate"),
            ("KPA-02","host blend; exact structures unverified","doi:10.1002/adfm.202413674")])
    (ROOT/"results.json").write_text(json.dumps(results,indent=2))
    fig,axes=plt.subplots(1,3,figsize=(12,3.5))
    axes[0].loglog(power,signal,'o')
    axes[0].loglog(power,np.exp(slope.intercept)*power**slope.slope)
    axes[0].set(xlabel="Pump power (µW)",ylabel="SH intensity (a.u.)",title="Pan et al., Fig. 2d")
    c=np.linspace(2,3.3)
    axes[1].plot(c,1.6*pitch_product.mean()/c)
    axes[1].scatter([2],[750],label="held-out peak")
    axes[1].legend()
    axes[1].set(xlabel="BDH1281 (%)",ylabel="Peak wavelength (nm)",title="Chiral-mixture interpolation")
    for W in [0,3e-5,1e-4]:
        selected=np.array([r for r in rows if r[1]==W])
        axes[2].loglog(selected[:,0]*1e6,selected[:,2],label=f"W={W:g}")
    axes[2].legend()
    axes[2].set(xlabel="Period (µm)",ylabel="Surface compliance (m²/J)",title="Top boundary sensitivity")
    fig.tight_layout()
    fig.savefig(ROOT/"discovery.png")
    print(json.dumps(results,indent=2))
if __name__=="__main__":
    main()
