"""Persistent wave controller. Preserve completed stages, resource telemetry and failures."""

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from telemetry import sample, thermal_state

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DB = ROOT.parent / "polar_fluids/materials.sqlite"
PAUSE = HERE / "pause.request"


def monitor(stop):
    with sqlite3.connect(DB, timeout=120) as db:
        db.execute(
            "create table if not exists ls_telemetry(ts real primary key,available_bytes,system_mem_pct,system_cpu_pct,system_gpu_pct,pmset,memory_pressure_level)"
        )
        while not stop.is_set():
            db.execute(
                "insert or ignore into ls_telemetry values(?,?,?,?,?,?,?)", sample()
            )
            db.commit()
            stop.wait(10)


def main(continuous):
    lock = open(HERE / "controller.lock", "a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("An existing campaign controller holds the lock.")
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()
    stop = threading.Event()
    monitoring = threading.Thread(target=monitor, args=(stop,), daemon=True)
    monitoring.start()
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
    )
    worker = ROOT / ".chem/bin/python"
    try:
        # On a future login-session resume, route phase validation before consulting legacy wave stages.
        from phase_service import active as validating_phases
        if validating_phases():
            subprocess.run([worker, HERE / "phase_service.py"], env=env, check=True)
            return
        with sqlite3.connect(DB, timeout=120) as db:
            db.execute(
                "create table if not exists ls_stages(wave,stage,state,start_unix,finish_unix,error,primary key(wave,stage))"
            )
            wave = 0
            while not PAUSE.exists():
                stages = [
                    (
                        "library",
                        worker,
                        "library.py",
                        ["--target", str((wave + 1) * 100000)],
                    ),
                    ("descriptors", sys.executable, "screen.py", ["--wave", str(wave)]),
                    ("conformers", worker, "conformers.py", ["--wave", str(wave)]),
                    ("contacts", worker, "pairs.py", ["--wave", str(wave)]),
                    ("torsions", worker, "pairs.py", ["--wave", str(wave), "--scans"]),
                    ("validation", worker, "validate.py", [str(wave)]),
                    ("collective", worker, "collective.py", [str(wave)]),
                    ("report", sys.executable, "report.py", [str(wave)]),
                ]
                if wave > 0:
                    stages.insert(0, ("evolution", worker, "evolve.py", [str(wave)]))
                for stage, python, cmd, args in stages:
                    if PAUSE.exists():
                        return
                    if db.execute(
                        "select 1 from ls_stages where wave=? and stage=? and state='complete'",
                        (wave, stage),
                    ).fetchone():
                        continue
                    # Reserve room for SQLite journaling and macOS swap; recheck automatically.
                    while (
                        shutil.disk_usage(ROOT).free
                        < max(2 * 1024**3, 2 * DB.stat().st_size)
                        or thermal_state() >= 2
                    ):
                        if PAUSE.exists():
                            return
                        time.sleep(20)
                    start = time.time()
                    db.execute(
                        "insert or replace into ls_stages values(?,?,?,?,?,?)",
                        (wave, stage, "running", start, None, None),
                    )
                    db.commit()
                    proc = subprocess.run([python, HERE / cmd, *args], env=env)
                    db.execute(
                        "update ls_stages set state=?,finish_unix=?,error=? where wave=? and stage=?",
                        (
                            "complete" if proc.returncode == 0 else "failed",
                            time.time(),
                            None if not proc.returncode else proc.returncode,
                            wave,
                            stage,
                        ),
                    )
                    db.commit()
                    if proc.returncode:
                        raise SystemExit(proc.returncode)
                if not continuous:
                    break
                wave += 1
    finally:
        stop.set()
        monitoring.join(timeout=12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--continuous", action="store_true")
    main(parser.parse_args().continuous)
