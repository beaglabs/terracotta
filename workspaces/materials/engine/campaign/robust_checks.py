"""Null orientational ensemble, one-interface exact solution and database invariants."""

import numpy as np
from robust_model import kernel, DB, R
import sqlite3


def check():
    H = np.zeros((3, 3, 8))
    f = np.array([1.0, 0.0, 0.0])
    rt = R * 298.15
    xs, weight = np.polynomial.legendre.leggauss(128)
    for anch in [0.0, 1.0, -1.0]:
        exact = np.average(1.5 * xs**2 - 0.5, weights=weight * np.exp(anch * xs**2))
        measured = []
        for r in range(6):
            o = np.zeros(12)
            layer = np.zeros(3)
            kernel(True)(6, 384, r, 0, rt, anch, 0, 1, f, H, o, layer)
            assert o[10] == 0 and 0 < o[8] <= 1
            measured.append([*layer, o[0], o[1]])
        means = np.mean(measured, 0)
        assert abs(means[0] - exact) < 0.035 and max(abs(means[1:3])) < 0.035
        if not anch:
            assert abs(means[3] - np.sqrt(8 / (3 * np.pi * 216))) < 0.015
    with sqlite3.connect(DB, timeout=120) as db:
        assert db.execute("select count(*) from rb_host_stereo").fetchone()[0] == 8
        assert db.execute("select count(*) from rb_s66_gap").fetchone()[0] >= 6
        for row in db.execute(
            "select a,b,T_K,sum(weight) from rb_landscape group by a,b,T_K"
        ):
            assert abs(row[3] - 1) < 1e-10
        ctrl = db.execute(
            """select max(spread) from (select max(Q)-min(Q) spread from rb_lattice where guest_wt=0 group by host_c1_wt,T_K,L,geometry,interaction_case,init,rep)"""
        ).fetchone()[0]
        assert ctrl is None or ctrl < 1e-12
        assert (
            db.execute("select count(*) from rb_gates where state='pass'").fetchone()[0]
            == 0
        )
    print(
        "Free-spin limit, exact single-surface anchoring, registry normalization and undoped controls passed."
    )


if __name__ == "__main__":
    check()
