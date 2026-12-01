"""Resolve the two film surfaces independently and retain sensitivity to their unknown anchoring."""

import sqlite3
import numpy as np
from robust_model import fields, kernel, DB, R, seed


def evaluate(db, k):
    db.execute(
        "create table if not exists rb_boundaries(id,glass_kT,air_kT,initial,repeat,glass_Qzz,air_Qzz,interior_Qzz,P,Q,primary key(id,glass_kT,air_kT,initial,repeat))"
    )
    db.execute(
        "create table if not exists rb_basin(id,geometry,L,basin,fraction,delta_F_kcal,status,primary key(id,geometry,L,basin))"
    )
    mw = db.execute("select mw from ls_library where id=?", (k,)).fetchone()[0]
    hmw = dict(db.execute("select name,mw from rb_hosts"))
    f = np.array([69.3 / hmw["DIO"], 29.7 / hmw["C1"], 1 / mw])
    f /= f.sum()
    H = fields(db, k, 298.15, "pooled", 0, {})
    db.commit()
    if H is None:
        return
    for glass, air in [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, 1), (1, -1)]:
        for i in [0, 1, 2]:
            for rep in range(2):
                if db.execute(
                    "select 1 from rb_boundaries where id=? and glass_kT=? and air_kT=? and initial=? and repeat=?",
                    (k, glass, air, i, rep),
                ).fetchone():
                    continue
                out = np.zeros(12)
                layers = np.zeros(3)
                kernel(True)(
                    6,
                    192,
                    seed("lattice", rep),
                    i,
                    R * 298.15,
                    glass,
                    air,
                    1,
                    f,
                    H,
                    out,
                    layers,
                )
                db.execute(
                    "insert into rb_boundaries values(?,?,?,?,?,?,?,?,?,?)",
                    (k, glass, air, i, rep, *layers, *out[:2]),
                )
        db.commit()
    for geom in ["bulk", "film free", "film opposed", "film reversed"]:
        for L in [4, 6]:
            for column in ["polar_basin_frac", "nematic_basin_frac"]:
                observed = np.array(
                    [
                        v
                        for (v,) in db.execute(
                            "select "
                            + column
                            + """ from rb_lattice where id=? and host_c1_wt=30 and guest_wt=1 and T_K=298.15 and geometry=? and L=? and interaction_case='pooled'""",
                            (k, geom, L),
                        )
                    ]
                )
                if len(observed) != 6:
                    continue
                p = float(observed.mean())
                ok = bool(
                    min(observed) > 0 and max(observed) < 1 and np.ptp(observed) < 0.25
                )
                value = -R * 298.15 * np.log(p / (1 - p)) if ok else None
                db.execute(
                    "insert or replace into rb_basin values(?,?,?,?,?,?,?)",
                    (
                        k,
                        geom,
                        L,
                        column,
                        p,
                        value,
                        "conditional population estimate"
                        if ok
                        else "unresolved basin mixing",
                    ),
                )
    db.commit()


if __name__ == "__main__":
    with sqlite3.connect(DB, timeout=120) as db:
        for (k,) in db.execute(
            "select id from rb_gates where gate='robust molecular organization'"
        ).fetchall():
            evaluate(db, k)
