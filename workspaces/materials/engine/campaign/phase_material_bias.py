"""Unbias independent ordered-magnitude windows on the DIO-trained F7 rotor Hamiltonian."""

import hashlib
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import numpy as np
from scipy.special import logsumexp
from phase_mixture import run as ensure
from phase_sampling import SHAPES, ess
from phase_service import DB, HERE


def analyze(db, n, seed, sweeps, quota):
    source = HERE / "phase_mixture.cpp"
    exe = Path(tempfile.gettempdir()) / (
        "terracotta-mixture-" + hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    )
    if not exe.exists():
        ensure(db, quota)
    paired = {}
    for a, b, s in db.execute("select a,b,energies from ph_pair_pose order by a,b,rep"):
        anti, perp, para = json.loads(s)
        paired.setdefault((a, b), []).append(
            [(anti - para) / 2, (perp - (anti + para) / 2) / 1.5]
        )
    by_pair = {p: np.mean(v[:quota], axis=0) for p, v in paired.items()}
    inv = json.loads(
        db.execute(
            "select result from ph_evidence where name=?",
            (f"inverse-dio-finite-v1/{quota}",),
        ).fetchone()[0]
    )
    coef = (
        np.array([by_pair["DIO", "DIO"], by_pair["DIO", "C1"], by_pair["C1", "C1"]])
        + np.array(inv["best_couplings_kcal_mol"])
        - by_pair["DIO", "DIO"]
    )
    centers = np.linspace(0, 0.8, 11)
    # Centers may be inaccessible; diagnose adjacent histogram overlap.
    spring = max(200, 2 * n)
    edges = np.linspace(0, 1, 201)
    mids = (edges[:-1] + edges[1:]) / 2
    traces = []
    for i, center in enumerate(centers):
        # Same seed keeps the quenched chemical placement fixed across the windows.
        args = (
            *SHAPES[n],
            sweeps,
            seed,
            0.3,
            65,
            *coef.ravel(),
            center,
            spring,
            seed + 104729 * (i + 1),
        )
        p = subprocess.run(
            [str(exe), *map(str, args)], capture_output=True, text=True, check=True
        )
        traces.append(np.loadtxt(io.StringIO(p.stdout))[:, 0])
    h = np.array([np.histogram(trace, edges)[0] for trace in traces])
    weights = h.sum(axis=1)
    scaled = h / weights[:, None]
    overlap = np.minimum(scaled[:-1], scaled[1:]).sum(axis=1)
    bias = 0.5 * spring * (mids - centers[:, None]) ** 2
    counts = h.sum(axis=0)
    f = np.zeros(len(h))
    for i in range(10000):
        prob = counts * np.exp(
            -logsumexp(np.log(weights)[:, None] + f[:, None] - bias, axis=0)
        )
        prob /= prob.sum()
        new = -np.log((np.exp(-bias) * prob).sum(axis=1))
        if np.max(abs(new - new[0] - f)) < 1e-8:
            break
        f = new - new[0]
    low = prob[mids < 0.2].sum()
    high = prob[mids > 0.4].sum()
    return dict(
        C=65,
        x_C1=0.3,
        N=n,
        seed=seed,
        sweeps=sweeps,
        quota=quota,
        coefficients=coef.tolist(),
        spring=spring,
        min_overlap=float(overlap.min()),
        min_window_ess=min(ess(t) for t in traces),
        wham_converged=bool(i < 9999),
        deltaF_kBT=float(-np.log(high / low)) if high > 0 and low > 0 else None,
        bins=mids.tolist(),
        histograms=h.tolist(),
        probability=prob.tolist(),
    )


def step(db):
    quotas = [
        q
        for q in (4, 8, 16, 32)
        if db.execute(
            "select 1 from ph_evidence where name=?", (f"inverse-dio-finite-v1/{q}",)
        ).fetchone()
    ]
    # First diagnose all three sizes, then extend weakly mixing windows and inconsistent packings.
    for quota in quotas[::-1]:
        for sweeps in (512, 2048, 8192):
            for n in (96, 512, 1024):
                prev = []
                for seed in (173, 829):
                    prefix = f"F7-umbrella-v1/{quota}/{n}/"
                    r = db.execute(
                        "select result from ph_evidence where name=?",
                        (f"{prefix}{seed}/{sweeps // 4}",),
                    ).fetchone()
                    if r:
                        prev.append(json.loads(r[0]))
                if sweeps > 512 and (
                    len(prev) < 2
                    or all(
                        r["min_window_ess"] > 80
                        and r["min_overlap"] > 0.1
                        and r["wham_converged"]
                        for r in prev
                    )
                    and all(r["deltaF_kBT"] is not None for r in prev)
                    and abs(prev[0]["deltaF_kBT"] - prev[1]["deltaF_kBT"]) < 0.5
                ):
                    continue
                for seed in (173, 829):
                    name = f"F7-umbrella-v1/{quota}/{n}/{seed}/{sweeps}"
                    if db.execute(
                        "select 1 from ph_evidence where name=?", (name,)
                    ).fetchone():
                        continue
                    r = analyze(db, n, seed, sweeps, quota)
                    db.execute(
                        "insert or ignore into ph_evidence values(?,?)",
                        (name, json.dumps(r)),
                    )
                    db.commit()
                    return True
    return False


if __name__ == "__main__":
    with sqlite3.connect(DB, timeout=90) as db:
        print(step(db))
