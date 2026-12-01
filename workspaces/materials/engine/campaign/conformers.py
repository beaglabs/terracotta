"""Geometry stage. Store converged coordinates once, together with conformer sensitivity."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import sqlite3
import time
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from library import DB


def geometry(s, seed):
    mol = Chem.AddHs(Chem.MolFromSmiles(s))
    opt = AllChem.ETKDGv3()
    opt.randomSeed = seed
    opt.numThreads = 1
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=3, params=opt))
    if not ids:
        raise ValueError("embedding failed")
    states = AllChem.MMFFOptimizeMoleculeConfs(
        mol, numThreads=1, maxIters=700, mmffVariant="MMFF94s"
    )
    converged = [
        (e, i) for i, (status, e) in zip(ids, states) if status == 0 and np.isfinite(e)
    ]
    if not converged:
        raise ValueError("no fully converged MMFF conformer")
    low, idx = min(converged)
    xyz = mol.GetConformer(idx).GetPositions()
    heavy = xyz[: mol.GetNumHeavyAtoms()]
    center = heavy.mean(0)
    axes = np.linalg.svd(heavy - center, full_matrices=False)[2]
    if np.linalg.det(axes) < 0:
        axes[-1] *= -1
    aligned = np.ascontiguousarray((xyz - center) @ axes.T, dtype="<f4")
    z = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], dtype="u1")
    return z, aligned, len(converged), max(e for e, i in converged) - low


def evaluate(job):
    key, s = job
    t = time.monotonic()
    try:
        z, x, n, span = geometry(s, 1 + int(key[:7], 16))
        axes = np.linalg.svd(x[z > 1] - x[z > 1].mean(0), compute_uv=False)
        return (
            key,
            "ok",
            n,
            span,
            float(axes[0] / axes[1]),
            z.tobytes(),
            x.tobytes(),
            time.monotonic() - t,
        )
    except (ValueError, RuntimeError) as exc:
        return (key, str(exc), 0, None, None, None, None, time.monotonic() - t)


def main(wave, target, workers):
    with sqlite3.connect(DB, timeout=120) as db, ProcessPoolExecutor(workers) as pool:
        db.execute(
            "create table if not exists ls_conf(id primary key,status,converged,energy_span_kcal,axis_ratio,z blob,xyz_A blob,seconds)"
        )
        while True:
            done = db.execute(
                "select count(*) from ls_conf join ls_screen using(id) where wave=? and status='ok'",
                (wave,),
            ).fetchone()[0]
            if done >= target:
                break
            jobs = db.execute(
                "select s.id,l.smiles from ls_screen s join ls_library l using(id) left join ls_conf c using(id) where s.wave=? and c.id is null order by s.priority limit ?",
                (wave, min(target - done, 60)),
            ).fetchall()
            if not jobs:
                break
            results = list(pool.map(evaluate, jobs, chunksize=2))
            db.executemany(
                "insert or ignore into ls_conf values(?,?,?,?,?,?,?,?)", results
            )
            db.commit()
            if done % 240 == 0:
                print("conformer successes before batch", done, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wave", type=int, default=0)
    p.add_argument("--target", type=int, default=1000)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    main(a.wave, a.target, a.workers)
