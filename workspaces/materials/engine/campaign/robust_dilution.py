"""Paired, fixed-stoichiometry large-box calculations avoid zero-guest nominal formulations."""

import numpy as np
from robust_model import DB, R, kernel, fields, seed
import sqlite3


def evaluate(db, k):
    db.execute(
        "create table if not exists rb_dilution(id,c1_host_wt,guest_wt,L,geometry,init,rep,guests,actual_guest_wt,Q,P,delta_Q,delta_P,late_drift,primary key(id,c1_host_wt,guest_wt,L,geometry,init,rep))"
    )
    mw = db.execute("select mw from ls_library where id=?", (k,)).fetchone()[0]
    masses = dict(db.execute("select name,mw from rb_hosts"))
    mass = np.array([masses["DIO"], masses["C1"], mw])
    H = fields(db, k, 298.15, "pooled", 0, {})
    db.commit()
    if H is None:
        return
    cases = [(c, 8, film) for c in (25, 30, 35) for film in (0, 1)] + [
        (30, 10, film) for film in (0, 1)
    ]
    for c, L, film in cases:
        geom = "film opposed" if film else "bulk"
        rows = []
        if (
            db.execute(
                "select count(*) from rb_dilution where id=? and c1_host_wt=? and L=? and geometry=?",
                (k, c, L, geom),
            ).fetchone()[0]
            == 12
        ):
            continue
        for init in [0, 1]:
            for rep in range(2):
                for g in [0.0, 0.25, 1.0]:
                    f = (
                        np.array([(100 - g) * (1 - c / 100), (100 - g) * c / 100, g])
                        / mass
                    )
                    f /= f.sum()
                    out = np.zeros(12)
                    kernel()(
                        L,
                        128,
                        seed("large", rep),
                        init,
                        R * 298.15,
                        -film,
                        film,
                        2 + film,
                        f,
                        H,
                        out,
                    )
                    n = L**3
                    guests = int(out[10])
                    dio = round(f[0] * n)
                    c1 = n - guests - dio
                    real = 100 * guests * mw / np.dot([dio, c1, guests], mass)
                    if g == 0:
                        reference = out.copy()
                    rows.append(
                        (
                            k,
                            c,
                            g,
                            L,
                            geom,
                            init,
                            rep,
                            guests,
                            real,
                            out[1],
                            out[0],
                            out[1] - reference[1],
                            out[0] - reference[0],
                            out[9],
                        )
                    )
        db.executemany(
            "insert or replace into rb_dilution values(" + ",".join("?" * 14) + ")",
            rows,
        )
        db.commit()


if __name__ == "__main__":
    with sqlite3.connect(DB, timeout=120) as db:
        for (k,) in db.execute(
            "select id from rb_gates where gate='robust molecular organization'"
        ).fetchall():
            evaluate(db, k)
