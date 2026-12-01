"""Auditable evidence gates and packing sensitivity summary; no new formulation registration."""

from pathlib import Path
import json
import os
import sqlite3
import numpy as np
from library import DB

HERE = Path(__file__).resolve().parent


def snapshot(db):
    records = []
    ready = list(
        db.execute(
            "select id from rb_queue where id in(select id from rb_gates) order by priority"
        )
    )
    for (key,) in ready:
        f = lambda s, *args: db.execute(s, (key, *args)).fetchall()
        ref = " from rb_lattice where id=? and host_c1_wt=30 and guest_wt=1 and T_K=298.15 and geometry='bulk' and L=4 "
        start = f(
            "select init,avg(P),avg(Q)"
            + ref
            + "and interaction_case='pooled' group by init order by init"
        )
        if len(start) != 3:
            continue
        seeds = f(
            "select interaction_case,avg(Q)"
            + ref
            + "and interaction_case like 'seed%' group by interaction_case"
        )
        surface = f(
            """select geometry,avg(Q),avg(normal_order) from rb_lattice where id=? and host_c1_wt=30 and guest_wt=1 and T_K=298.15 and L=4 and init=0 and interaction_case='pooled' group by geometry"""
        )
        sparse = f(
            """select guest_wt,avg(guest_sites),avg(guest_sites=0) from rb_lattice where id=? and geometry='bulk' and host_c1_wt=30 and T_K=298.15 and L=4 and init=0 and interaction_case='pooled' group by guest_wt"""
        )
        ESS = f(
            """select a, max(weight),min(effective_bins),max(relative_F_kcal) from rb_landscape where b=? and T_K=298.15 group by a"""
        )
        sensitivities = {}
        for col in ["T_K", "L", "host_c1_wt", "guest_wt", "interaction_case"]:
            matches = {
                "T_K": "298.15",
                "L": "4",
                "host_c1_wt": "30",
                "guest_wt": "1",
                "interaction_case": "'pooled'",
            }
            del matches[col]
            where = " and ".join(a + "=" + b for a, b in matches.items())
            sensitivities[col] = f(
                "select "
                + col
                + ",avg(P),avg(Q),avg(peak_axial_Sk),avg(chirality) from rb_lattice where id=? and init=0 and geometry='bulk' and "
                + where
                + " group by "
                + col
            )
        m = lambda values: round(float(np.ptp(values)), 4)
        sq = m([v for _, v in seeds])
        iq = m([r[2] for r in start])
        size = m([r[2] for r in sensitivities["L"]])
        peak = max(row[1] for row in ESS if row[0] != key)
        evidence = (
            "downgrade" if max(sq, iq, size) > 0.15 or peak > 0.8 else "unresolved"
        )
        detail = f"Q spans over packing {sq:.3f}, initial conditions {iq:.3f}, size {size:.3f}; largest host registry weight {peak:.3f}"
        db.execute(
            "update rb_gates set state=?,reason=? where id=? and gate='robust molecular organization'",
            (evidence, detail, key),
        )
        boundary = f(
            "select glass_kT,air_kT,avg(glass_Qzz),avg(air_Qzz),avg(interior_Qzz) from rb_boundaries where id=? and initial=0 group by glass_kT,air_kT"
        )
        paired = f(
            "select L,c1_host_wt,guest_wt,actual_guest_wt,geometry,avg(delta_Q),min(delta_Q),max(delta_Q),avg(delta_P) from rb_dilution where id=? and init=0 group by L,c1_host_wt,guest_wt,actual_guest_wt,geometry"
        )
        fluid = f(
            "select N,actual_guest_wt,ellipsoid_fraction,initial,avg(Q),avg(P),avg(low_density_peak),avg(late_drift),avg(acceptance) from rb_mobile where id=? group by N,actual_guest_wt,ellipsoid_fraction,initial"
        )
        basin = f(
            "select geometry,L,basin,fraction,delta_F_kcal,status from rb_basin where id=?"
        )
        records.append(
            dict(
                boundary_layers=boundary,
                paired_fixed_stoichiometry=paired,
                mobile_centers=fluid,
                basin_sampling=basin,
                id=key,
                family=f("select family from rb_queue where id=?")[0][0],
                orientational_gate=evidence,
                detail=detail,
                bulk_by_start=start,
                packing_seed_Q=seeds,
                boundary_response=surface,
                dilute_occupancy=sparse,
                contact_landscape=ESS,
                sensitivities=sensitivities,
            )
        )
    db.commit()

    def query(s):
        return db.execute(s).fetchall()

    out = dict(
        studied=len(records),
        candidates=records,
        gate_counts=query(
            "select gate,state,count(*) from rb_gates group by gate,state"
        ),
        contact_counts=query("select count(*) from rb_trans_contacts")[0][0],
        archived_geometry_errors=query("select * from rb_s66_gap"),
        fragment_checks=query("select * from rb_quantum_reference"),
        host_stereochemistry=query(
            "select host,rep,original_trans,coordinate_source from rb_host_stereo order by host,rep"
        ),
        registered_leads=0,
    )
    out['gate_definitions']=json.loads((HERE/'robustness_gates.json').read_text())
    qm = np.array([[r[-2], r[-1]] for r in out["fragment_checks"]])
    if len(qm) > 1:
        residual = qm[:, 0] - qm[:, 1]
        out["fragment_validation"] = {
            "MAE_kcal": float(np.abs(residual).mean()),
            "max_relative_gap_error_kcal": float(np.ptp(residual)),
            "reference": "counterpoise density-fitted MP2/def2-SVPD at matched frozen geometries; independent computed check",
        }
    temp = HERE / f"robustness_results.{os.getpid()}.tmp"
    temp.write_text(json.dumps(out, indent=2))
    temp.replace(HERE / "robustness_results.json")
    return out


if __name__ == "__main__":
    with sqlite3.connect(DB, timeout=120) as db:
        print(snapshot(db)["studied"])
