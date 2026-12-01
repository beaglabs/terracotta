"""Checkpointed reference-material work served inside the existing campaign worker."""

import json
import os
from pathlib import Path
import time
from telemetry import DB as DB, thermal_state as thermal_state

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "robustness_config.json"
SIZES = (96, 256, 512, 1024, 4096)
VERSION = "polar-lattice-v1"


def active():
    return CONFIG.exists() and json.loads(CONFIG.read_text())["mode"] in {
        "phase-validation",
        "reference-phases",
    }


def schema(db):
    db.execute(
        "create table if not exists ph_trials(version text,n integer,seed integer,sweeps integer,result text,primary key(version,n,seed,sweeps))"
    )
    db.execute(
        "create table if not exists ph_service(id integer primary key check(id=1),pid integer,ts real,activity text)"
    )
    db.execute(
        "create table if not exists ph_evidence(name text primary key,result text)"
    )
    db.commit()


def checkpoint(db, activity):
    db.execute(
        "insert or replace into ph_service values(1,?,?,?)",
        (os.getpid(), time.time(), activity),
    )
    db.commit()


def next_job(db):
    # Two independent random starts per size. Spend the next budget only on poorly mixed sizes.
    for sweeps in (320, 1280, 5120, 20480):
        for size in SIZES:
            if sweeps > 320:
                previous = [
                    json.loads(r[0])
                    for r in db.execute(
                        "select result from ph_trials where version=? and n=? and sweeps=?",
                        (VERSION, size, sweeps // 4),
                    )
                ]
                if (
                    len(previous) != 2
                    or all(r["mixing_gate"] for r in previous)
                    and abs(previous[0]["mean_abs_m"] - previous[1]["mean_abs_m"])
                    <= 3 * (previous[0]["se"] ** 2 + previous[1]["se"] ** 2) ** 0.5
                ):
                    continue
            for seed in (173, 829):
                if not db.execute(
                    "select 1 from ph_trials where version=? and n=? and seed=? and sweeps=?",
                    (VERSION, size, seed, sweeps),
                ).fetchone():
                    return size, seed, sweeps


def serve():
    from phase_dispatch import serve as dispatch

    return dispatch()


if __name__ == "__main__":
    serve()
