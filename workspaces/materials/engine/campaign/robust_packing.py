"""Stratified molecular contact quadrature for F7. Results live in additive rb_* tables."""

import hashlib
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from tblite.interface import Calculator
from library import DB
from conformers import geometry

ACID = "O=C(c1c(F)cc(C2OCC(CCC)CO2)cc1F)O"
HOST = {
    "DIO": ACID + "c1ccc(-c2cc(F)c(F)c(F)c2)c(F)c1",
    "C1": ACID + "c1ccc(-c2cc(F)c(C(F)(F)Oc3cc(F)c(F)c(F)c3)c(F)c2)cc1",
}
COS = np.linspace(-0.875, 0.875, 8)


def seed(*items):
    return int(hashlib.sha256(repr(items).encode()).hexdigest()[:8], 16)


def quantum(z, x):
    c = Calculator(
        "GFN2-xTB", z.astype(int), np.ascontiguousarray(x, dtype=float) / 0.5291772109
    )
    c.set("verbosity", 0)
    result = c.singlepoint()
    return float(result.get("energy")) * 627.509474, np.asarray(result.get("dipole"))


def initialize(db):
    db.executescript("""
    create table if not exists rb_queue(id text primary key,wave integer,family text,origin text,priority integer);
    create table if not exists rb_hosts(name primary key,smiles,formula,mw,source);
    create table if not exists rb_contacts(a,b,rep integer,bin integer,cosine real,dx_A real,dy_A real,gap_A real,energy_kcal real,primary key(a,b,rep,bin));
    create table if not exists rb_failures(a,b,rep,error,primary key(a,b,rep));
    """)
    for h, s in HOST.items():
        m = Chem.MolFromSmiles(s)
        formula = rdMolDescriptors.CalcMolFormula(m)
        if h == "C1":
            assert formula == "C33H23F9O5"
        db.execute(
            "insert or ignore into rb_hosts values(?,?,?,?,?)",
            (
                h,
                s,
                formula,
                Descriptors.MolWt(m),
                "10.1038/s41467-024-50230-2, SI p.27"
                if h == "C1"
                else "https://pmc.ncbi.nlm.nih.gov/articles/PMC12248290/",
            ),
        )
    db.execute(
        "create table if not exists rb_trans_contacts(a,b,rep integer,bin integer,cosine real,dx_A real,dy_A real,gap_A real,energy_kcal real,primary key(a,b,rep,bin))"
    )
    db.execute(
        "create table if not exists rb_host_stereo(host,rep,original_trans,coordinate_source,trans_smiles,primary key(host,rep))"
    )
    db.execute(
        "create table if not exists rb_trans_failures(a,b,rep,error,primary key(a,b,rep))"
    )
    db.commit()


def nominate(db, batch=10):
    # One candidate per available family in each round. Use lower registry order first,
    # retaining the single historic fragile maximum as a falsification control.
    rows = db.execute("""select c.id,c.wave,l.family,
       min(c.axis_order),max(c.axis_order),avg(c.axis_order)
       from ls_collective c join ls_library l using(id)
       where c.T_K=298.15 and c.pin_over_kT=0
       group by c.id,c.wave,l.family""").fetchall()
    existing = dict(db.execute("select id,priority from rb_queue"))
    counts = dict(db.execute("select family,count(*) from rb_queue group by family"))
    todo = [r for r in rows if r[0] not in existing]
    if not todo:
        return 0
    for i in range(min(batch, len(todo))):
        flags = lambda r: (
            len(existing) == 0 and r[1] == 0 and r[2] == "hybrid azo ether"
        )
        best = min(
            todo,
            key=lambda r: (not flags(r), counts.get(r[2], 0), -r[3], r[4] - r[3], r[0]),
        )
        k, w, f, *_ = best
        db.execute(
            "insert into rb_queue values(?,?,?,?,?)",
            (
                k,
                w,
                f,
                "fragile positive control"
                if flags(best)
                else "family-balanced lower registry order",
                len(existing),
            ),
        )
        existing[k] = len(existing)
        counts[f] = counts.get(f, 0) + 1
        todo.remove(best)
    db.commit()
    return i + 1


def is_trans(smiles, xyz):
    m = Chem.MolFromSmiles(smiles)
    ring = next(
        r
        for r in m.GetRingInfo().AtomRings()
        if any(m.GetAtomWithIdx(i).GetAtomicNum() == 8 for i in r)
    )
    sides = []
    for j, i in enumerate(ring):
        ext = [
            a.GetIdx()
            for a in m.GetAtomWithIdx(i).GetNeighbors()
            if a.GetIdx() not in ring
        ]
        if ext:
            sides.append(
                np.sign(
                    np.cross(xyz[ring[j - 1]] - xyz[i], xyz[ring[(j + 1) % 6]] - xyz[i])
                    @ (xyz[ext[0]] - xyz[i])
                )
            )
    return len(sides) == 2 and np.prod(sides) < 0


@lru_cache(maxsize=8)
def host_geometry(key, rep):
    s = HOST[key]
    stereo = s.replace("C2OCC(CCC)CO2", "[C@H]2OC[C@H](CCC)CO2")
    rng_seed = seed(key, rep) % 2000000000 + 1
    z, x, *_ = geometry(s, rng_seed)
    original = bool(is_trans(s, x))
    if not original:
        z, x, *_ = geometry(stereo, rng_seed)
    if not is_trans(stereo, x):
        raise ValueError("host diastereomer failed geometry check")
    return z, x, original, stereo


@lru_cache(maxsize=128)
def monomer(key, rep):
    if key in HOST:
        z, x, _, _ = host_geometry(key, rep)
    else:
        with sqlite3.connect(DB, timeout=90) as db:
            s = db.execute(
                "select smiles from ls_library where id=?", (key,)
            ).fetchone()[0]
        z, x, *_ = geometry(s, seed(key, rep) % 2000000000 + 1)
    x = x.astype(float)
    e, mu = quantum(z, x)
    # Orient the positive axial projection along each monomer's calculated dipole.
    if mu[0] < 0:
        x[:, [0, 1]] *= -1
    return z, x, e


def rotation_x(a):
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def calculate(job):
    a, b, rep = job
    rng = np.random.default_rng(seed(a, b, rep))
    try:
        za, xa, ea = monomer(a, rep)
        zb, xb, eb = monomer(b, rep)
        rows = []
        # Uniform cosine bins cover relative orientations with the correct solid-angle prior.
        for j, mid in enumerate(COS):
            u = mid + rng.uniform(-0.125, 0.125)
            v = np.sqrt(1 - u * u)
            g = (
                xb
                @ rotation_x(rng.uniform(0, 2 * np.pi))
                @ np.array([[u, v, 0], [-v, u, 0], [0, 0, 1]])
            )
            x = xa @ rotation_x(rng.uniform(0, 2 * np.pi))
            dx, dy = rng.uniform([-3, -2], [3, 2])
            g[:, :2] += [dx, dy]
            d2 = cdist(x[:, :2], g[:, :2], "sqeuclidean")
            floor = np.where((za[:, None] > 1) & (zb[None, :] > 1), 3.6, 2.25)
            valid = d2 < floor**2
            if not np.any(valid):
                raise ValueError("no projected overlap")
            shift = (x[:, 2, None] - g[:, 2] + np.sqrt(np.maximum(0, floor**2 - d2)))[
                valid
            ].max()
            gap = rng.uniform(0, 0.65)
            g[:, 2] += shift + gap
            energy = quantum(np.r_[za, zb], np.vstack((x, g)))[0] - ea - eb
            if not np.isfinite(energy):
                raise ValueError("nonfinite interaction energy")
            rows.append((a, b, rep, j, u, dx, dy, gap, energy))
        return job, rows, None
    except (ValueError, RuntimeError) as exc:
        return job, [], str(exc)


def run_contacts(db, keys, workers):
    types = [("DIO", "DIO"), ("C1", "C1"), ("DIO", "C1")] + [
        (a, b) for b in keys for a in ["DIO", "C1", b]
    ]
    for h in HOST:
        for rep in range(4):
            _, _, original, s = host_geometry(h, rep)
            db.execute(
                "insert or ignore into rb_host_stereo values(?,?,?,?,?)",
                (
                    h,
                    rep,
                    int(original),
                    "audited original" if original else "stereospecific regeneration",
                    s,
                ),
            )
    db.execute("""insert or ignore into rb_trans_contacts select p.* from rb_contacts p where not exists
                  (select 1 from rb_host_stereo h where h.rep=p.rep and h.host in(p.a,p.b) and h.original_trans=0)""")
    db.commit()
    done = set(
        db.execute(
            "select a,b,rep from rb_trans_contacts group by a,b,rep having count(*)=8"
        )
    )
    failed = set(db.execute("select a,b,rep from rb_trans_failures"))
    todo = [
        (a, b, r) for a, b in types for r in range(4) if (a, b, r) not in done | failed
    ]
    with ProcessPoolExecutor(workers) as pool:
        for (a, b, r), rows, error in pool.map(calculate, todo, chunksize=1):
            if error:
                db.execute(
                    "insert or replace into rb_trans_failures values(?,?,?,?)",
                    (a, b, r, error),
                )
            if rows:
                db.executemany(
                    "insert or ignore into rb_trans_contacts values(?,?,?,?,?,?,?,?,?)",
                    rows,
                )
            db.commit()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    with sqlite3.connect(DB, timeout=120) as db:
        initialize(db)
        if not db.execute("select 1 from rb_queue").fetchone():
            nominate(db)
        run_contacts(
            db,
            [r[0] for r in db.execute("select id from rb_queue order by priority")],
            args.workers,
        )
