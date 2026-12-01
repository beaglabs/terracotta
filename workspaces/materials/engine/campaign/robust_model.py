"""Importance-weighted pose landscapes, disordered ternary lattices and separate evidence gates."""

import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import numpy as np
from scipy.special import logsumexp
from robust_packing import DB, seed

HERE = Path(__file__).resolve().parent
R = 0.00198720426


@lru_cache(None)
def kernel(layers=False):
    src = HERE / "robust_mc.cpp"
    builds = HERE / "__pycache__"
    builds.mkdir(exist_ok=True)
    lib = builds / (
        "rb_" + hashlib.sha256(src.read_bytes()).hexdigest()[:14] + ".dylib"
    )
    if not lib.exists():
        with tempfile.NamedTemporaryFile(dir=builds, suffix=".dylib") as tmp:
            subprocess.run(
                [
                    "clang++",
                    "-std=c++17",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    src,
                    "-o",
                    tmp.name,
                ],
                check=True,
            )
            lib.write_bytes(Path(tmp.name).read_bytes())
    dll = ctypes.CDLL(str(lib))
    fn = dll.run_layers if layers else dll.run
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    fn.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        arr,
        arr,
        arr,
    ]
    if layers:
        fn.argtypes = fn.argtypes + [arr]
    fn.restype = None
    return fn


def prepare(db):
    db.executescript("""
    create table if not exists rb_landscape(a,b,T_K,rep,relative_F_kcal,weight,effective_bins,primary key(a,b,T_K,rep));
    create table if not exists rb_lattice(id,host_c1_wt,guest_wt,T_K,L,geometry,interaction_case,init,rep,guest_sites,P,Q,peak_axial_Sk,chirality,harmonic,polar_basin_frac,nematic_basin_frac,normal_order,acceptance,late_drift,primary key(id,host_c1_wt,guest_wt,T_K,L,geometry,interaction_case,init,rep));
    create table if not exists rb_gates(id,gate,state,reason,primary key(id,gate));
    """)


def fit(db, a, b, T):
    rows = db.execute(
        "select rep,bin,energy_kcal from rb_trans_contacts where a=? and b=? order by rep,bin",
        (a, b),
    ).fetchall()
    if len(rows) != 32:
        return None
    e = np.array([v for _, _, v in rows]).reshape(4, 8)
    rt = R * T
    # Equal angular solid angles and equally sampled contact registries in each independent seed.
    logZ = logsumexp(-e / rt, axis=1) - np.log(8)
    F = -rt * logZ
    weights = np.exp(logZ - logsumexp(logZ))
    for i in range(4):
        bins = np.exp(-e[i] / rt - logsumexp(-e[i] / rt))
        db.execute(
            "insert or replace into rb_landscape values(?,?,?,?,?,?,?)",
            (a, b, T, i, F[i] - F.min(), weights[i], 1 / (bins @ bins)),
        )
    return e


def cases():
    base = (30.0, 1.0, 298.15, 4, "bulk", "pooled")
    conditions = {base}
    # Composition/concentration matrix in both geometries; control is undoped.
    for c in (25.0, 30.0, 35.0):
        for g in (0.0, 0.25, 1.0):
            for geom in ("bulk", "film opposed"):
                conditions.add((c, g, 298.15, 4, geom, "pooled"))
    for t in (288.15, 298.15, 308.15):
        for L in (4, 6):
            for geom in ("bulk", "film free", "film opposed", "film reversed"):
                conditions.add((30.0, 1.0, t, L, geom, "pooled"))
    for m in [
        "seed0",
        "seed1",
        "seed2",
        "seed3",
        "energy perturbation +",
        "energy perturbation -",
    ]:
        for geom in ("bulk", "film opposed"):
            conditions.add((30.0, 1.0, 298.15, 4, geom, m))
    return sorted(conditions)


def fields(db, key, T, variant, sigma, cache):
    names = ["DIO", "C1", key]
    H = np.zeros((3, 3, 8))
    for i in range(3):
        for j in range(i, 3):
            pair = names[i], names[j]
            if (pair, T) not in cache:
                cache[pair, T] = fit(db, *pair, T)
            raw = cache[pair, T]
            if raw is None:
                return None
            if variant.startswith("seed"):
                v = raw[int(variant[-1])]
            else:
                v = -R * T * (logsumexp(-raw / (R * T), axis=0) - np.log(4))
                if variant.startswith("energy perturbation"):
                    # Smooth packing-order error with peak-to-peak amplitude of the
                    # benchmark gap residual. Sign sweep; not a confidence interval.
                    v = v + np.linspace(-0.5, 0.5, 8) * sigma * (
                        1 if variant.endswith("+") else -1
                    )
            H[i, j] = H[j, i] = v - v.mean()
    return H


def summarize(db, k):
    get = lambda q: db.execute(q, (k,)).fetchone()[0]
    n = get("select count(*) from rb_lattice where id=?")
    if not n:
        return
    span = get(
        """select max(m)-min(m) from (select interaction_case,avg(Q) m from rb_lattice where id=? and host_c1_wt=30 and guest_wt=1 and T_K=298.15 and L=4 and geometry='bulk' and interaction_case like 'seed%' group by interaction_case)"""
    )
    init = get(
        """select max(m)-min(m) from (select init,avg(Q) m from rb_lattice where id=? and host_c1_wt=30 and guest_wt=1 and T_K=298.15 and L=4 and geometry='bulk' and interaction_case='pooled' group by init)"""
    )
    rows = [
        (
            "robust molecular organization",
            "downgrade" if max(span, init) > 0.15 else "unresolved",
            f"packing-seed Q span {span:.3f}; initialization Q span {init:.3f}; tolerance 0.15 is a triage criterion; short conditional lattice and uncertain interfaces",
        ),
        (
            "dielectric periodicity",
            "unresolved",
            "bond model has no calibrated physical length or dielectric tensor correlations",
        ),
        (
            "reversible stimulus response",
            "unresolved",
            "no paired stimulus trajectory and reverse cycle in this F7 formulation",
        ),
        (
            "useful optical modulation",
            "unresolved",
            "no source-validated dielectric tensor change or optical transfer measurement",
        ),
        (
            "independent angular response",
            "unresolved",
            "no independently actuated and measured wavelength-integrated angular kernels",
        ),
    ]
    db.executemany(
        "insert or replace into rb_gates values(?,?,?,?)", [(k, *r) for r in rows]
    )
    db.commit()


def run(db, k):
    prepare(db)
    mw = db.execute("select mw from ls_library where id=?", (k,)).fetchone()[0]
    host = dict(db.execute("select name,mw from rb_hosts"))
    gaps = np.array(
        [a - b for a, b in db.execute("select reference_gap,xtb_gap from rb_s66_gap")]
    )
    sigma = float(np.sqrt(np.mean(gaps * gaps)))
    completed = set(
        db.execute(
            "select host_c1_wt,guest_wt,T_K,L,geometry,interaction_case,init,rep from rb_lattice where id=?",
            (k,),
        )
    )
    cache = {}
    for c, g, t, L, geom, variant in cases():
        if all(
            (c, g, t, L, geom, variant, i, r) in completed
            for i in range(3)
            for r in range(2)
        ):
            continue
        fractions = np.array(
            [
                (100 - g) * (1 - c / 100) / host["DIO"],
                (100 - g) * (c / 100) / host["C1"],
                g / mw,
            ]
        )
        fractions /= fractions.sum()
        h = fields(db, k, t, variant, sigma, cache)
        if h is None:
            db.commit()
            return False
        pins = {
            "bulk": (0.0, 0.0),
            "film free": (0.0, 0.0),
            "film opposed": (-1.0, 1.0),
            "film reversed": (1.0, -1.0),
        }[geom]
        rows = []
        for init in range(3):
            for rep in range(2):
                if (c, g, t, L, geom, variant, init, rep) in completed:
                    continue
                out = np.zeros(12)
                kernel()(
                    L,
                    192,
                    seed("lattice", rep),
                    init,
                    R * t,
                    *pins,
                    int(geom != "bulk"),
                    fractions,
                    h,
                    out,
                )
                rows.append(
                    (k, c, g, t, L, geom, variant, init, rep, int(out[10]), *out[:10])
                )
        db.executemany(
            "insert or ignore into rb_lattice values(" + ",".join("?" * 20) + ")", rows
        )
        db.commit()
    summarize(db, k)
    return True


if __name__ == "__main__":
    with sqlite3.connect(DB, timeout=120) as db:
        for (k,) in db.execute("select id from rb_queue order by priority").fetchall():
            run(db, k)
