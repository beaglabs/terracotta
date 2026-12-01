"""Expand the frozen-contact reference set with two xTB methods on identical geometries."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import sqlite3
import time
import numpy as np
from scipy.spatial.distance import cdist
from tblite.interface import Calculator
from library import DB
from conformers import geometry

TEST = {"tetraphenylethylene", "tricarboxamide", "chiral photonic dopant"}
HOSTS = {
    "train": "CCCCCc1ccc(-c2ccc(C#N)cc2)cc1",
    "test": "COc1ccc(C(=O)Oc2ccc(C(=O)Oc3ccc([N+](=O)[O-])cc3)cc2)c(OC)c1",
}


def energy(method, z, x):
    c = Calculator(
        method,
        np.array(z, dtype=int),
        np.ascontiguousarray(x, dtype=float) / 0.5291772109,
    )
    c.set("verbosity", 0)
    return float(c.singlepoint().get("energy")) * 627.509474


@lru_cache(maxsize=4)
def host(split):
    z, x, *_ = geometry(HOSTS[split], 2026)
    return z, x, {m: energy(m, z, x) for m in ["GFN1-xTB", "GFN2-xTB"]}


def contact(z, x, zg, g, angle, offset=0):
    a = np.deg2rad(angle)
    turned = g @ np.array(
        [[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]
    )
    turned[:, 0] += offset
    # Exterior-side first contact, with a steric floor for explicit hydrogen sites.
    xy = cdist(x[:, :2], turned[:, :2], "sqeuclidean")
    floor = np.where((z[:, None] > 1) & (zg[None, :] > 1), 3.6, 2.25)
    intersect = xy < floor**2
    shift = x[:, 2, None] - turned[:, 2] + np.sqrt(np.maximum(floor**2 - xy, 0))
    turned[:, 2] += shift[intersect].max()
    return turned


def calc(job):
    key, family, zb, xb, angles, offsets, methods = job
    t = time.monotonic()
    split = "test" if family in TEST else "train"
    z, x, eh = host(split)
    zg = np.frombuffer(zb, "u1")
    g = np.frombuffer(xb, "<f4").reshape(-1, 3)
    eg = {m: energy(m, zg, g) for m in methods}
    out = []
    for ang in angles:
        for off in offsets:
            posed = contact(z, x, zg, g, ang, off)
            distance = cdist(x, posed)
            pairs = np.minimum(z[:, None], zg)
            ends = np.maximum(z[:, None], zg)
            # Smooth counts of close C-C, polar-polar and H-hetero contacts.
            w = np.exp(-(((distance - 3.5) / 1.4) ** 2))
            feats = [
                w[(pairs == 6) & (ends == 6)].sum(),
                w[(pairs >= 7) & (ends >= 7)].sum(),
                w[(pairs == 1) & (ends >= 7)].sum(),
            ]
            energies = {
                m: energy(m, np.r_[z, zg], np.vstack((x, posed))) - eg[m] - eh[m]
                for m in methods
            }
            if not all(np.isfinite(v) for v in energies.values()):
                raise ValueError("nonfinite contact energy")
            out.append(
                (
                    key,
                    split,
                    HOSTS[split],
                    float(ang),
                    float(off),
                    energies.get("GFN1-xTB"),
                    energies["GFN2-xTB"],
                    *feats,
                    time.monotonic() - t,
                )
            )
    return out


def attempt(job):
    try:
        return job[0], calc(job), None
    except (RuntimeError, ValueError) as exc:
        return job[0], [], str(exc)


def main(wave, workers=3, scans=False):
    with sqlite3.connect(DB, timeout=120) as db, ProcessPoolExecutor(workers) as pool:
        db.execute(
            "create table if not exists ls_pairs(id,split,host,angle_deg,offset_A,gfn1_kcal,gfn2_kcal,cc,polar,h_hetero,seconds,primary key(id,angle_deg,offset_A))"
        )
        db.execute(
            "create table if not exists ls_errors(id,stage,error,primary key(id,stage))"
        )
        db.execute(
            "create table if not exists ls_quantum_queue(wave,id,priority,primary key(wave,id))"
        )
        if not db.execute(
            "select 1 from ls_quantum_queue where wave=?", (wave,)
        ).fetchone():
            rows = db.execute(
                """select id from (select s.id,row_number() over(partition by l.family order by s.priority) as n,s.priority from ls_screen s join ls_library l using(id) join ls_conf c using(id) where wave=? and c.status='ok' and l.family not in ('experimental reference','registered computational structure')) order by n,priority limit 100""",
                (wave,),
            ).fetchall()
            if len(rows) < 100:
                raise ValueError("insufficient diverse, converged structures")
            db.executemany(
                "insert into ls_quantum_queue values(?,?,?)",
                [(wave, k, i) for i, (k,) in enumerate(rows)],
            )
            db.commit()
        if scans:
            # One exemplar per newly studied family; every molecule must first have two converged contacts.
            filt = "and q.priority<10 and (select count(*) from ls_pairs p where p.id=q.id and p.offset_A=0 and p.angle_deg in (0,180))=2"
            angles = list(range(0, 360, 45))
            offsets = [-1.5, 1.5]
            methods = ["GFN2-xTB"]
            tag = "torsion"
        else:
            filt = ""
            angles = [0, 180]
            offsets = [0]
            methods = ["GFN1-xTB", "GFN2-xTB"]
            tag = "pair"
        sql = (
            """select q.id,l.family,c.z,c.xyz_A from ls_quantum_queue q join ls_library l using(id) join ls_conf c using(id)
            where wave=? and not exists(select 1 from ls_pairs p where p.id=q.id and p.offset_A=?)
            and not exists(select 1 from ls_errors e where e.id=q.id and e.stage=?) """
            + filt
            + " order by priority"
        )
        jobs = [
            (*r, angles, offsets, methods)
            for r in db.execute(sql, (wave, offsets[0], tag))
        ]
        for key, rows, error in pool.map(attempt, jobs, chunksize=1):
            if error:
                db.execute(
                    "insert or replace into ls_errors values(?,?,?)", (key, tag, error)
                )
            db.executemany(
                "insert or ignore into ls_pairs values(?,?,?,?,?,?,?,?,?,?,?)", rows
            )
            db.commit()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wave", type=int, default=0)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--scans", action="store_true")
    a = p.parse_args()
    main(a.wave, a.workers, a.scans)
