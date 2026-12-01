"""Release the fixed-center approximation, with dimensioned molecular shape estimates."""

import ctypes
import hashlib
import sqlite3
import subprocess
from functools import lru_cache
import numpy as np
from scipy.special import logsumexp
from rdkit import Chem
from robust_packing import DB, monomer, seed
from robust_model import R, HERE


@lru_cache(None)
def library():
    src = HERE / "robust_fluid.cpp"
    path = (
        HERE
        / "__pycache__"
        / ("fluid_" + hashlib.sha256(src.read_bytes()).hexdigest()[:14] + ".dylib")
    )
    if not path.exists():
        subprocess.run(
            ["clang++", "-std=c++17", "-O3", "-shared", "-fPIC", src, "-o", path],
            check=True,
        )
    fun = ctypes.CDLL(str(path)).fluid
    i, d = ctypes.c_int, ctypes.c_double
    a = np.ctypeslib.ndpointer(dtype="float64", flags="C_CONTIGUOUS")
    fun.argtypes = [
        i,
        i,
        ctypes.c_uint32,
        d,
        i,
        d,
        np.ctypeslib.ndpointer(dtype="int32"),
        a,
        a,
        a,
    ]
    fun.restype = None
    return fun


@lru_cache(None)
def shape(key):
    z, x, _ = monomer(key, 1)
    r = np.array([Chem.GetPeriodicTable().GetRvdw(int(v)) for v in z])[:, None]
    dims = ((x + r).max(0) - (x - r).min(0)) / 2
    return [dims[0], np.sqrt(dims[1] * dims[2])]


def evaluate(db, k):
    db.execute(
        "create table if not exists rb_mobile(id,N,nominal_guest_wt,actual_guest_wt,ellipsoid_fraction,initial,rep,Q,P,low_density_peak,late_drift,acceptance,box_A,primary key(id,N,nominal_guest_wt,ellipsoid_fraction,initial,rep))"
    )
    mass = np.array(
        [
            510.430,
            670.524,
            db.execute("select mw from ls_library where id=?", (k,)).fetchone()[0],
        ]
    )
    names = ["DIO", "C1", k]
    radii = np.array([shape(n) for n in names])
    H = np.zeros((3, 3, 8))
    rt = R * 298.15
    for i in range(3):
        for j in range(i, 3):
            e = db.execute(
                "select energy_kcal from rb_trans_contacts where a=? and b=? order by rep,bin",
                (names[i], names[j]),
            ).fetchall()
            if len(e) != 32:
                return
            H[i, j] = H[j, i] = -rt * (
                logsumexp(-np.array(e).reshape(4, 8) / rt, axis=0) - np.log(4)
            )
    for N in [64, 96]:
        for g in [0.0, 1.0]:
            w = np.array([0.7 * (100 - g), 0.3 * (100 - g), g])
            f = w / mass
            f /= f.sum()
            counts = np.rint(N * f).astype("i")
            counts[0] = N - counts[1:].sum()
            for frac in [0.18, 0.32]:
                for init in [0, 1]:
                    for rep in range(2):
                        pk = k, N, g, frac, init, rep
                        if db.execute(
                            "select 1 from rb_mobile where id=? and N=? and nominal_guest_wt=? and ellipsoid_fraction=? and initial=? and rep=?",
                            pk,
                        ).fetchone():
                            continue
                        out = np.zeros(8)
                        library()(
                            N,
                            96,
                            seed("mobile", rep),
                            frac,
                            init,
                            rt,
                            counts,
                            radii,
                            H,
                            out,
                        )
                        db.execute(
                            "insert into rb_mobile values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                k,
                                N,
                                g,
                                100 * counts[2] * mass[2] / (counts @ mass),
                                frac,
                                init,
                                rep,
                                *out[:6],
                            ),
                        )
                db.commit()


if __name__ == "__main__":
    with sqlite3.connect(DB, timeout=120) as db:
        for (k,) in db.execute(
            "select id from rb_gates where gate='robust molecular organization'"
        ).fetchall():
            evaluate(db, k)
