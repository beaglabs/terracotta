"""Phase-tagged emission and ideal-liquidus sensitivity; standard library only."""
import csv
import math
import sqlite3
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def cone(s,angle,half_angle):
    u=math.cos(math.radians(half_angle))
    p2=(3*math.cos(math.radians(angle))**2-1)/2
    return (1-u)/2-s*p2*(u-u**3)/4

def main():
    with (ROOT/"observations.tsv").open() as f:
        rows=list(csv.reader(f,delimiter="\t"))[1:]
    with sqlite3.connect(ROOT.parent/"polar_fluids/materials.sqlite") as db:
        db.execute("create table if not exists intrinsic_aie_evidence(material,phase,property,value,units,conditions,source,primary key(material,phase,property,conditions))")
        db.executemany("insert or replace into intrinsic_aie_evidence values(?,?,?,?,?,?,?)",rows)
        db.execute("create table if not exists intrinsic_aie_cone(material,axis_order,beta_deg,cone_axis_deg,half_angle_deg,emitter_order,photons_per_absorbed,primary key(material,axis_order,beta_deg,cone_axis_deg,half_angle_deg))")
        outputs=[]
        for mat,phi in [('6a',.14),('6b',.24)]:
            for order in [0,.3,.6,.9]:
                for beta in [0,30,54.73561,90]:
                    s=order*(3*math.cos(math.radians(beta))**2-1)/2
                    for angle in [0,45,90]:
                        for half in [5,15,30]:
                            outputs.append((mat,order,beta,angle,half,s,phi*cone(s,angle,half)))
                    assert abs(cone(s,0,180)-1)<1e-12
        db.executemany("insert or replace into intrinsic_aie_cone values(?,?,?,?,?,?,?)",outputs)
        db.execute("create table if not exists intrinsic_aie_liquidus(x_C10,assumed_Hfus_kJ_mol,C10_liquidus_C,primary key(x_C10,assumed_Hfus_kJ_mol))")
        for x in [.25,.5,.75,1]:
            for H in [10,20,40]:
                T=1/(1/317.15-8.314*math.log(x)/(H*1000))
                db.execute("insert or replace into intrinsic_aie_liquidus values(?,?,?)",(x,H,T-273.15))
        for R in [.762,.743]:
            s=3*R-2
            print("DPB: R, apparent S, perpendicular/parallel cone",R,s,cone(s,90,15)/cone(s,0,15))
        print("6b at S=.6",[(a,.24*cone(.6,a,15)) for a in (0,90)])
        assert db.execute("select count(*) from intrinsic_aie_cone").fetchone()[0]==288
if __name__=="__main__": main()
