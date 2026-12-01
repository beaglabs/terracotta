"""Finite-volume force-field repair using DIO phase labels only, then blind chemistry transfer."""

import json
from itertools import product
import io
import sqlite3
import subprocess
import hashlib
import tempfile
from pathlib import Path
import numpy as np
from phase_service import HERE, DB
from phase_mixture import run as ensure_trials
from phase_sampling import SHAPES


def run(db, quota):
    version = f"inverse-dio-finite-v1/{quota}"
    if db.execute("select 1 from ph_evidence where name=?", (version,)).fetchone():
        return
    pairs = {}
    for a, b, s in db.execute("select a,b,energies from ph_pair_pose order by a,b,rep"):
        anti, perp, para = json.loads(s)
        pairs.setdefault((a, b), []).append(
            [(anti - para) / 2, (perp - (para + anti) / 2) / 1.5]
        )
    if len(pairs) < 5 or min(map(len, pairs.values())) < quota:
        return
    pairs = {p: np.mean(r[:quota], axis=0) for p, r in pairs.items()}
    ensure_trials(db, quota)
    exe = Path(tempfile.gettempdir()) / (
        "terracotta-mixture-"
        + hashlib.sha256((HERE / "phase_mixture.cpp").read_bytes()).hexdigest()[:16]
    )

    def evaluate(n, t, seed, x, coupling, sweeps):
        args = (*SHAPES[n], sweeps, seed, x, t, *np.array(coupling).ravel())
        p = subprocess.run(
            [str(exe), *map(str, args)], capture_output=True, text=True, check=True
        )
        return np.loadtxt(io.StringIO(p.stdout)).mean(axis=0)[[0, 2]]

    # Coarse finite-volume search, parameterized about the measured axial transition energy.
    # Loss only penalizes wrong-side predictions. Finite N null scaling sets a common diagnostic threshold.
    candidates = []
    for j, k in product((0.12, 0.15, 0.18, 0.21, 0.24), (0.24, 0.28, 0.32, 0.36, 0.40)):
        loss = 0
        for t, indices, y in [
            (62, [0], [1]),
            (73, [0], [0]),
            (160, [1], [1]),
            (185, [1], [0]),
        ]:
            for seed in (41, 79):
                obs = evaluate(512, t, seed, 0, [(j, k)] * 3, 224)[indices]
                margin = 0.14
                signed = (2 * np.array(y) - 1) * (obs - margin)
                loss += float(np.maximum(0.035 - signed, 0).sum())
        candidates.append([loss, j, k])
    candidates.sort()
    score, j, k = candidates[0]
    correction = np.array([j, k]) - pairs["DIO", "DIO"]
    rows = []
    for host, partner, x, t, expected in [
        ("DIO", "C1", 0, 62, 1),
        ("DIO", "C1", 0, 73, 0),
        ("F7", "C1", 0.30, 65, 1),
        ("F7", "C1", 0.30, 105, 0),
        ("RM734", "RM734", 1, 105, 1),
        ("RM734", "RM734", 1, 155, 0),
    ]:
        coupling = (
            np.array(
                [pairs["DIO", "DIO"], pairs["DIO", partner], pairs[partner, partner]]
            )
            + correction
        )
        pred = [
            float(evaluate(512, t, seed, x, coupling, 512)[0]) for seed in (173, 829)
        ]
        rows.append([host, t, expected, pred])
    result = dict(
        quota=quota,
        training_composition="pure DIO",
        train_seeds=[41, 79],
        training_grid=candidates,
        best_couplings_kcal_mol=[j, k],
        test_seeds=[173, 829],
        N=512,
        polar_threshold=0.14,
        observations="Celsius, source phase labels, two independent magnitude estimates",
        test=rows,
    )
    db.execute(
        "insert or ignore into ph_evidence values(?,?)", (version, json.dumps(result))
    )
    db.commit()


if __name__ == "__main__":
    with sqlite3.connect(DB, timeout=90) as db:
        run(db, 4)
