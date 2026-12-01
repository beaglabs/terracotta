"""Finite-volume checks for reference chemistries; never used for novel acquisition."""

import hashlib
import io
import json
from pathlib import Path
import os
import sqlite3
import subprocess
import tempfile
import numpy as np
from phase_service import DB, HERE
from phase_sampling import SHAPES, ess
from phase_rotors import KV


def run(db, quota):
    db.execute(
        "create table if not exists ph_mixture_trial(quota,host,n,T,seed,sweeps,result,primary key(quota,host,n,T,seed,sweeps))"
    )
    pairs = {}
    for a, b, s in db.execute("select a,b,energies from ph_pair_pose order by a,b,rep"):
        anti, perp, para = json.loads(s)
        pairs.setdefault((a, b), []).append(
            [(anti - para) / 2, (perp - (para + anti) / 2) / 1.5]
        )
    if len(pairs) < 5 or min(map(len, pairs.values())) < quota:
        return
    pairs = {p: np.mean(r[:quota], axis=0) for p, r in pairs.items()}
    src = HERE / "phase_mixture.cpp"
    exe = Path(tempfile.gettempdir()) / (
        "terracotta-mixture-" + hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    )
    if not exe.exists():
        tmp = exe.with_suffix(f".{os.getpid()}")
        subprocess.run(
            ["c++", "-std=c++17", "-O3", str(src), "-o", str(tmp)], check=True
        )
        tmp.replace(exe)
    correction = (
        np.array([KV * (273.15 + 64.7) / 6, 4 * np.log(2) * KV * (273.15 + 173.6) / 9])
        - pairs["DIO", "DIO"]
    )
    for n in [96, 256, 512, 1024, 4096]:
        for host, partner, x, temperature in [
            ("F7", "C1", 0.30, 65),
            ("F7", "C1", 0.30, 105),
            ("DIO", "C1", 0, 35),
            ("DIO", "C1", 0, 65),
            ("DIO", "C1", 0, 185),
            ("RM734", "RM734", 1, 105),
            ("RM734", "RM734", 1, 155),
        ]:
            coupling = (
                np.array(
                    [
                        pairs["DIO", "DIO"],
                        pairs["DIO", partner],
                        pairs[partner, partner],
                    ]
                )
                + correction
            )
            for seed in [173, 829]:
                sweeps = 512
                key = (quota, host, n, temperature, seed, sweeps)
                if db.execute(
                    "select 1 from ph_mixture_trial where (quota,host,n,T,seed,sweeps)=(?,?,?,?,?,?)",
                    key,
                ).fetchone():
                    continue
                args = (*SHAPES[n], sweeps, seed, x, temperature, *coupling.ravel())
                p = subprocess.run(
                    [str(exe), *map(str, args)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                trace = np.loadtxt(io.StringIO(p.stdout))
                result = dict(
                    mean_P_AF_Q=trace.mean(axis=0).tolist(),
                    ess_P_AF_Q=[ess(col) for col in trace.T],
                    first_last_half_delta=(
                        trace[len(trace) // 2 :].mean(axis=0)
                        - trace[: len(trace) // 2].mean(axis=0)
                    ).tolist(),
                    coupling_kcal_mol=coupling.tolist(),
                    x_realized=round(n * x) / n,
                )
                db.execute(
                    "insert or ignore into ph_mixture_trial values(?,?,?,?,?,?,?)",
                    (*key, json.dumps(result)),
                )
                db.commit()


if __name__ == "__main__":
    with sqlite3.connect(DB, timeout=90) as db:
        run(db, 4)
