"""Adaptive paired-pose reference chemistry. Reference molecules only, no library writes."""

import json
import sqlite3
from functools import lru_cache
import numpy as np
from scipy.spatial.distance import cdist
from robust_packing import DB, monomer, rotation_x, seed, quantum, geometry

PAIRS = (
    ("DIO", "DIO"),
    ("DIO", "C1"),
    ("C1", "C1"),
    ("RM734", "RM734"),
    ("DIO", "RM734"),
)


def init(db):
    db.execute(
        "create table if not exists ph_pair_pose(a,b,rep,energies,pose,primary key(a,b,rep))"
    )
    db.execute(
        "create table if not exists ph_pair_failure(a,b,rep,error,primary key(a,b,rep))"
    )


@lru_cache(maxsize=4)
def mol(key, rep):
    if key != "RM734":
        return monomer(key, rep)
    with sqlite3.connect(DB) as db:
        smiles = db.execute(
            "select structural_record from structures where material='RM734'"
        ).fetchone()[0]
    z, x, *_ = geometry(smiles, seed(key, rep) % 2000000000 + 1)
    e, mu = quantum(z, x)
    if mu[0] < 0:
        x[:, [0, 1]] *= -1
    return z, x, e


def next_pose(db):
    init(db)
    choices = []
    for a, b in PAIRS:
        rows = db.execute(
            "select rep,energies from ph_pair_pose where a=? and b=?", (a, b)
        ).fetchall()
        failed = {
            r
            for (r,) in db.execute(
                "select rep from ph_pair_failure where a=? and b=?", (a, b)
            )
        }
        attempted = failed | {r for r, _ in rows}
        n = len(rows)
        if len(attempted) >= 64 or len(failed) >= 4:
            continue
        # First establish six matched broadside arrangements. Independent reference failures
        # trigger end-on and oblique packings, blocking a false precision stop within one motif.
        if n < 18:
            priority = 1000 - len(attempted)
        else:
            js = [
                [(e[0] - e[2]) / 2, (e[1] - (e[0] + e[2]) / 2) / 1.5]
                for _, s in rows
                for e in [json.loads(s)]
            ]
            # Stop tightening frozen-pose precision beneath the independent fragment-method discrepancy.
            se = float(np.std(js, axis=0, ddof=1).max() / np.sqrt(n))
            if se < 0.322:
                continue
            priority = se
        choices.append((priority, a, b, min(set(range(64)) - attempted)))
    if choices:
        _, a, b, rep = max(choices, key=lambda r: r[0])
        return a, b, rep


def calculate(a, b, rep):
    rng = np.random.default_rng(seed("phase-paired", a, b, rep))
    za, xa, ea = mol(a, rep)
    zb, xb, eb = mol(b, rep + 113)
    alpha, beta = rng.uniform(0, 2 * np.pi, 2)
    dx, dy = rng.uniform([-3, -2], [3, 2])
    gap = rng.uniform(0.05, 0.7)
    motif = (
        "broadside" if rep < 6 else ("end-on", "oblique", "broadside")[(rep - 6) % 3]
    )
    angle = {"broadside": 0, "end-on": np.pi / 2, "oblique": np.pi / 4}[motif]
    normal_rotation = np.array(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
    )
    xa = xa @ rotation_x(alpha) @ normal_rotation
    xb = xb @ rotation_x(beta)
    floor = np.where((za[:, None] > 1) & (zb[None, :] > 1), 3.6, 2.25)
    rotations = []
    separations = []
    for u in (-1, 0, 1):
        v = np.sqrt(1 - u * u)
        g = xb @ np.array([[u, v, 0], [-v, u, 0], [0, 0, 1]])
        g = g @ normal_rotation
        g[:, :2] += [dx, dy]
        d2 = cdist(xa[:, :2], g[:, :2], "sqeuclidean")
        valid = d2 < floor**2
        if not np.any(valid):
            raise ValueError("no projected overlap")
        separations.append(
            (xa[:, 2, None] - g[:, 2] + np.sqrt(np.maximum(0, floor**2 - d2)))[
                valid
            ].max()
        )
        rotations.append(g)
    zshift = float(
        max(separations) + gap
    )  # shared center-normal translation across the three orientations
    energies = []
    for g in rotations:
        g[:, 2] += zshift
        energies.append(quantum(np.r_[za, zb], np.vstack([xa, g]))[0] - ea - eb)
    if not np.all(np.isfinite(energies)):
        raise ValueError("nonfinite energies")
    return energies, dict(
        motif=motif, alpha=alpha, beta=beta, dx=dx, dy=dy, gap=gap, zshift_A=zshift
    )


def step():
    with sqlite3.connect(DB, timeout=90) as db:
        job = next_pose(db)
        if job is None:
            from phase_material_bias import step as sample_material_free_energy

            db.execute(
                "update ph_service set activity=?,ts=unixepoch() where id=1",
                ("F7 material umbrella sampling and independent-start checks",),
            )
            db.commit()
            return sample_material_free_energy(db)
        try:
            energies, pose = calculate(*job)
            db.execute(
                "insert or ignore into ph_pair_pose values(?,?,?,?,?)",
                (*job, json.dumps(energies), json.dumps(pose)),
            )
        except (ValueError, RuntimeError) as exc:
            db.execute(
                "insert or ignore into ph_pair_failure values(?,?,?,?)",
                (*job, str(exc)),
            )
        return True


if __name__ == "__main__":
    import sys

    sys.exit(0 if step() else 10)
