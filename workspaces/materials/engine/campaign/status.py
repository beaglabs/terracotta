"""Read-only discovery status for operators and downstream analysis."""

import json
import sqlite3
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE.parents[1] / "polar_fluids/materials.sqlite"
with sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30) as db:
    db.row_factory = sqlite3.Row
    last = db.execute(
        "select * from ls_stages order by start_unix desc limit 1"
    ).fetchone()
    telemetry = db.execute(
        "select * from ls_telemetry order by ts desc limit 1"
    ).fetchone()
    print(
        json.dumps(
            {
                "last_stage": dict(last) if last else None,
                "unique_structures": db.execute(
                    "select count(*) from ls_library"
                ).fetchone()[0],
                "telemetry_age_seconds": round(time.time() - telemetry["ts"], 1)
                if telemetry
                else None,
                "research_mode": json.loads(
                    (HERE / "robustness_config.json").read_text()
                )["mode"]
                if (HERE / "robustness_config.json").exists()
                else "enumeration",
                "robustness_candidates_reviewed": db.execute(
                    "select count(distinct id) from rb_gates"
                ).fetchone()[0]
                if db.execute(
                    "select 1 from sqlite_master where name='rb_gates'"
                ).fetchone()
                else 0,
                "phase_worker": dict(
                    db.execute(
                        "select pid, ts, activity from ph_service where id=1"
                    ).fetchone()
                    or {}
                )
                if db.execute(
                    "select 1 from sqlite_master where name='ph_service'"
                ).fetchone()
                else None,
                "phase_sampling_checkpoints": db.execute(
                    "select count(*) from ph_trials"
                ).fetchone()[0]
                if db.execute(
                    "select 1 from sqlite_master where name='ph_trials'"
                ).fetchone()
                else 0,
                "reference_packing_triplets": db.execute(
                    "select count(*) from ph_pair_pose"
                ).fetchone()[0]
                if db.execute(
                    "select 1 from sqlite_master where name='ph_pair_pose'"
                ).fetchone()
                else 0,
                "pause_requested": (HERE / "pause.request").exists(),
            },
            indent=2,
        )
    )
