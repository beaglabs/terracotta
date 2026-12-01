"""Persistent formulation enumeration, interval Pareto screen, and boundary sensitivity."""
from pathlib import Path
from itertools import product
import csv,json,sqlite3
import numpy as np

ROOT=Path(__file__).resolve().parent
OBJECTIVES="liquid_15_35 transmission low_haze axis_order wipe_recovery modulation directional_emission field_response independent_modes long_life".split()
# All objectives are increasing fractions. No imputing unknown objectives.
KPA="10.1002/adfm.202413674"
IL="10.3390/cryst14121053"
PDI="10.1039/D1CC05800B"
def generate():
    def entry(family,recipe,ref):
        assert abs(sum(recipe.values())-100)<1e-8
        return family,recipe,ref
    for chiral,c,g,am in product(["BDH1281","R5011"],[2.5,2.75,3.0],[0,.1,.4],[0,.025,.1]):
        d={chiral:c,"RT12155":.6*(100-c-g-am),"HTG-135200-100":.4*(100-c-g-am)}
        if g:d["PM597"]=g
        if am:d["4-hydroxy-4'-cyanobiphenyl"]=am
        yield entry("polar",d,KPA if chiral=="BDH1281" else "10.1002/adom.71279")
    for c in [28,30,32,35]:
        yield entry("chromonic",{"cationic PDI (paper structure)":c,"2-hydroxyethylammonium formate":100-c},PDI)
    for c in [0,1,3]:
        d={"asymmetric imidazolium dimer 1":100-c}
        if c:d["one-methylene-shorter linker homologue"]=c
        yield entry("ionic smectic",d,IL)
    for mesogen,frac in product(["2N","7N"],[30,50,70]):
        yield entry("polar smectic",{mesogen:frac,"DIO":100-frac},"PMID:36375062")
    for host,guest in [("KPA-02","mesogen-ligated CdSe/ZnS platelets"),("KPA-02","ligated BaTiO3"),("silicone oil","silica-coated magnetite")]:
        for c in [.01,.05,.1]:
            yield entry("colloid",{host:100-c,guest:c},"10.1038/s41467-022-30200-2" if "CdSe" in guest else ("10.1080/00150193.2016.1215206" if "BaTi" in guest else "10.1039/B809958H"))
    for g in [0,.1,.4]:
        yield entry("heliconical",{"MUT_N_TBF1":100-g,"CM540":g},"10.1002/adma.202511648")

def front(x):
    return ~np.array([np.any(np.all(x>=v,axis=1)&np.any(x>v,axis=1)) for v in x])

def main():
    entries=list(generate())
    # Refine around the measured reciprocal-pitch interpolation; preserve all round-1 recipes.
    centers=[290*3.2,380*2.5]
    target_percent=np.mean(centers)*1.6/546
    for c in (np.floor(target_percent*20)/20,np.ceil(target_percent*20)/20):
        for g in (.05,.2):
            d={"BDH1281":float(c),"PM597":g,"RT12155":.6*(100-c-g),"HTG-135200-100":.4*(100-c-g)}
            entries.append(("polar",d,KPA))
    keys=[]; bounds=[]; proxy=[]
    for family,d,ref in entries:
        key=json.dumps(d,sort_keys=True)
        keys.append(key)
        lo=np.zeros(10); hi=np.ones(10)
        # No active guest or demonstrated intrinsic visible fluorescence:
        # leave emission unknown, rather than treating absence of evidence as zero.
        bounds.append((lo,hi))
        if family=="polar" and "BDH1281" in d:
            c=d["BDH1281"];g=d.get("PM597",0);a=d.get("4-hydroxy-4'-cyanobiphenyl",0)
            # Shared paired hypotheses; compare optical detuning, guest photons,
            # transmitted fraction, angular response, and recovery on physical axes.
            # Mobile adsorbate lowers easy-axis variance only if both boundaries agree.
            for sign,drag in product([-1,1],[.5,2]):
                cover=a/(.025+a)
                w=3e-5*(1+cover)
                disorder=np.hypot(3e-5*.13,w*cover*(.16 if sign<0 else .025))/(w+3e-5)
                band=1.6*939/c/(1+sign*.05*g/.8)
                T=np.exp(-.2*g)
                recovery=(1+drag*cover)*8e-6/(w+3e-5)
                captured=(1-np.exp(-g))*np.exp(-.5*((band-546)/12)**2)/(1+g)
                proxy.append((key,sign,drag,band,disorder,recovery,T,captured))
    lo,hi=np.transpose(np.array(bounds),(1,0,2))
    robust=np.array([not np.any(np.all(lo>=v,axis=1)&np.any(lo>v,axis=1)) for v in hi])
    memberships={k:0 for k in keys}
    with sqlite3.connect(ROOT/"materials.sqlite") as db:
        db.execute("create table if not exists evidence(material,property,value,unit,geometry,source,status,uncertainty,primary key(material,property,geometry))")
        with (ROOT/"discovery_evidence.tsv").open() as source:
            db.executemany("insert or replace into evidence values(?,?,?,?,?,?,?,?)",list(csv.reader(source,delimiter="\t"))[1:])
        db.execute("create table if not exists inverse_candidates(recipe primary key,family,source,classification,outer_frontier)")
        db.executemany("insert or replace into inverse_candidates values(?,?,?,?,?)",[(k,e[0],e[2],"generated; family evidence only",int(r)) for k,e,r in zip(keys,entries,robust)])
        db.execute("create table if not exists inverse_objectives(recipe,objective,lower,upper,classification,primary key(recipe,objective))")
        db.executemany("insert or replace into inverse_objectives values(?,?,?,?,?)",[(k,obj,float(l[j]),float(u[j]),"unidentified open-film fraction") for k,(l,u) in zip(keys,bounds) for j,obj in enumerate(OBJECTIVES)])
        db.execute("create table if not exists inverse_scenarios(recipe,interface_sign,drag,band_nm,tilt_rad,recovery_s,relative_T,relative_emission,on_frontier,primary key(recipe,interface_sign,drag))")
        for sign,drag in product([-1,1],[.5,2]):
            sub=[r for r in proxy if r[1:3]==(sign,drag)]
            scores=np.array([[-abs(r[3]-546),-r[4],-r[5],r[6],r[7]] for r in sub])
            keep=front(scores)
            db.executemany("insert or replace into inverse_scenarios values(?,?,?,?,?,?,?,?,?)",[(*r,int(k)) for r,k in zip(sub,keep)])
            for r,k in zip(sub,keep):memberships[r[0]]+=int(k)
        print("Generated",len(keys),"outer",sum(robust),"on conditional front in 1–4 cases",np.bincount([memberships[r[0]] for r in proxy if r[1:3]==(-1,.5)],minlength=5))
if __name__=="__main__":main()
