"""Alternate independent reference contacts, held-out force-field fits and unconverged finite sizes."""

import json
import shutil
import sqlite3
import subprocess
import time
from phase_service import (
    DB,
    HERE,
    VERSION,
    next_job,
    checkpoint,
    schema,
    active,
    thermal_state,
)

CHEM = HERE.parent / ".chem/bin/python"


def run(db, script, args=()):
    result = subprocess.run(
        [CHEM, HERE / script, *map(str, args)], capture_output=True, text=True
    )
    if result.returncode not in (0, 10):
        raise RuntimeError(
            f"{script} exited {result.returncode}: {result.stderr[-700:]}"
        )
    return result


def serve():
    with sqlite3.connect(DB, timeout=90) as db:
        schema(db)
        while active() and not (HERE / "pause.request").exists():
            try:
                if thermal_state() >= 2 or shutil.disk_usage(HERE).free < max(
                    2 * 1024**3, 2 * DB.stat().st_size
                ):
                    checkpoint(db, "resource cooldown")
                    time.sleep(20)
                    continue
                job = next_job(db)
                if job:
                    checkpoint(db, f"finite-size validation {job}")
                    result = run(db, "phase_sampling.py", job)
                    parsed = json.loads(result.stdout)
                    db.execute(
                        "insert or ignore into ph_trials values(?,?,?,?,?)",
                        (VERSION, *job, json.dumps(parsed)),
                    )
                    db.commit()
                checkpoint(db, "matched GFN2-xTB reference packing and orientation")
                result = run(db, "phase_contacts.py")
                count = db.execute("select count(*) from ph_pair_pose").fetchone()[0]
                if (
                    count >= 4
                    and (count % 4 == 0 or result.returncode == 10)
                    and not db.execute(
                        "select 1 from ph_evidence where name=?",
                        (f"paired-refinement-v1/{count}",),
                    ).fetchone()
                ):
                    checkpoint(
                        db,
                        "refitting polar and nematic couplings; held-out F7 and RM734",
                    )
                    run(db, "phase_refinement.py")
                if result.returncode == 10 and not job:
                    checkpoint(
                        db,
                        "reference precision or pose budget reached; waiting for new calibration evidence",
                    )
                    time.sleep(60)
            except (RuntimeError, sqlite3.OperationalError) as exc:
                checkpoint(db, str(exc))
                time.sleep(60)
