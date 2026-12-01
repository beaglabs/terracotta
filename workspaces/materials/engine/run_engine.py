"""Resume bounded discovery. Device failures are recorded and trigger an explicit retry."""

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--steps",
        type=int,
        default=8,
        help="maximum new molecular refinements this invocation",
    )
    parser.add_argument("--refresh-audit", action="store_true")
    parser.add_argument(
        "--until-idle",
        action="store_true",
        help="repeat batches until no eligible unscored proposals remain",
    )
    parser.add_argument(
        "--refresh-md", action="store_true", help="repeat the finite liquid trajectory"
    )
    parser.add_argument(
        "--large-scale",
        action="store_true",
        help="run the first 100,000-structure campaign",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="resume and expand the large-scale campaign in waves",
    )
    args = parser.parse_args()
    if args.large_scale or args.continuous:
        command = [sys.executable, str(ROOT / "campaign/controller.py")]
        if args.continuous:
            command.append("--continuous")
        os.execv(sys.executable, command)
    if args.steps < 0:
        parser.error("steps must be nonnegative")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MPLCONFIGDIR="/tmp/terracotta-mpl",
    )

    def worker(python, script, *args):
        subprocess.run(
            [str(python), str(ROOT / script), *map(str, args)],
            env=env,
            check=True,
            cwd=ROOT,
        )

    if args.refresh_audit or not (ROOT / "hardware.json").exists():
        worker(sys.executable, "audit.py")
    audit = json.loads((ROOT / "hardware.json").read_text())
    devices = sorted(
        (v["seconds"], k) for k, v in audit["results"].items() if "seconds" in v
    )
    key = hashlib.sha256(
        b"".join(
            (ROOT / path).read_bytes()
            for path in ["hardware.json", "ensemble.py", "backend.py"]
        )
    ).hexdigest()
    cache = ROOT / "device_cache.json"
    if cache.exists() and not args.refresh_audit:
        prev = json.loads(cache.read_text())
        if prev.get("key") == key:
            devices.sort(key=lambda t: t[1] != prev["selected"])
    attempts = []
    for _, device in devices:
        try:
            worker(
                ROOT / ".metaljax/bin/python" if device == "jax" else sys.executable,
                "ensemble.py",
                device,
            )
            attempts.append({"device": device, "accepted": True})
            break
        except subprocess.CalledProcessError as err:
            attempts.append(
                {"device": device, "accepted": False, "exit": err.returncode}
            )
            print(
                f"{device} failed scientific workload, exit {err.returncode}",
                file=sys.stderr,
            )
    else:
        raise RuntimeError("No validated numerical backend")
    (ROOT / "routing.json").write_text(json.dumps(attempts, indent=2))
    cache.write_text(json.dumps({"key": key, "selected": device}, indent=2))
    dbfile = ROOT.parent / "polar_fluids/materials.sqlite"
    with sqlite3.connect(dbfile) as db:
        db.execute(
            "create table if not exists eng_batches(id integer primary key,start_unix,end_unix,total_candidates)"
        )
        while True:
            start = time.time()
            previous = (
                db.execute("select count(*) from eng_candidates").fetchone()[0]
                if db.execute(
                    "select 1 from sqlite_master where name='eng_candidates'"
                ).fetchone()
                else 0
            )
            worker(ROOT / ".chem/bin/python", "discovery.py", "--steps", args.steps)
            total = db.execute("select count(*) from eng_candidates").fetchone()[0]
            db.execute(
                "insert into eng_batches(start_unix,end_unix,total_candidates) values(?,?,?)",
                (start, time.time(), total),
            )
            db.commit()
            if not args.until_idle or total == previous:
                break
    worker(ROOT / ".chem/bin/python", "oligomers.py")
    worker(ROOT / ".chem/bin/python", "uncertainty.py")
    worker(ROOT / ".chem/bin/python", "energetics.py")
    worker(ROOT / ".chem/bin/python", "refine_energy.py")
    worker(ROOT / ".chem/bin/python", "dft.py")
    worker(ROOT / ".chem/bin/python", "calibrate.py")
    worker(ROOT / ".chem/bin/python", "interaction.py")
    worker(ROOT / ".chem/bin/python", "bridge_fit.py")
    worker(sys.executable, "bridge.py")
    if args.refresh_md or not (ROOT / "liquid_md.json").exists():
        worker(ROOT / ".chem/bin/python", "liquid_md.py")
    worker(sys.executable, "response.py")
    worker(sys.executable, "organization.py")
    worker(sys.executable, "angular.py")
    worker(sys.executable, "catalog.py")
    worker(sys.executable, "gates.py")
    worker(sys.executable, "verify.py")


if __name__ == "__main__":
    run()
