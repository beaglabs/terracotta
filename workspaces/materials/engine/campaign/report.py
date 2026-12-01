"""Emit a verified wave-level snapshot, distinguishing predictions, references and hypotheses."""

import json
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE.parents[1] / "polar_fluids/materials.sqlite"


def report(w):
    with sqlite3.connect(DB, timeout=120) as db:
        db.row_factory = sqlite3.Row
        rows = lambda sql, *args: [dict(r) for r in db.execute(sql, args)]
        scalar = lambda sql, *args: next(iter(rows(sql, *args)[0].values()))
        q = "select count(*) from "
        snapshot = {
            "wave": w,
            "created_unix": time.time(),
            "structures_in_wave": scalar(
                q + "ls_library where rowid>? and rowid<=?",
                100000 * w,
                100000 * (w + 1),
            ),
            "families": rows(
                "select family,count(*) as n from ls_library where rowid>? and rowid<=? group by family",
                100000 * w,
                100000 * (w + 1),
            ),
            "screen_profile": json.loads(
                scalar("select profile from ls_profile where wave=?", w)
            ),
            "descriptors": scalar(q + "ls_screen where wave=?", w),
            "conformers": rows(
                "select status,count(*) as n from ls_conf join ls_screen using(id) where wave=? group by status",
                w,
            ),
            "quantum_candidates": scalar(
                "select count(distinct p.id) from ls_pairs p join ls_quantum_queue q using(id) where q.wave=? and p.offset_A=0",
                w,
            ),
            "contact_poses": scalar(
                q + "ls_pairs join ls_quantum_queue using(id) where wave=?", w
            ),
            "collective_candidates": scalar(
                "select count(distinct id) from ls_collective where wave=?", w
            ),
            "validation": rows("select * from ls_validation where wave=?", w),
            "collective": rows(
                """select c.id,l.family,l.smiles,c.axis_order,c.polar_order,c.exact_bond,c.mc_se from ls_collective c join ls_library l using(id) where wave=? and T_K=298.15 and pin_over_kT=0 and registry='equal registry prior' order by family""",
                w,
            ),
            "registry_sensitivity": rows(
                "select id,min(axis_order) as min_axis,max(axis_order) as max_axis from ls_collective where wave=? and T_K=298.15 and pin_over_kT=0 group by id",
                w,
            ),
            "finite_chain_error": scalar(
                "select max(abs(exact_bond-mc_bond)) from ls_collective where wave=?", w
            ),
            "bulk_comparator": rows("select * from ls_host_test"),
            "errors": rows(
                "select e.* from ls_errors e join ls_quantum_queue q using(id) where wave=?",
                w,
            ),
        }
        assert (
            snapshot["structures_in_wave"] == 100000
            and snapshot["descriptors"] == 10000
        )
        assert (
            abs(
                snapshot["screen_profile"]["benchmarks"][
                    snapshot["screen_profile"]["backend"]
                ]["max_err"]
            )
            < 2e-4
        )
        assert len(snapshot["validation"]) == 2
        if snapshot["quantum_candidates"] < 100 and not snapshot["errors"]:
            raise RuntimeError("incomplete interaction stage")
        if snapshot["collective_candidates"] < 10 and not snapshot["errors"]:
            raise RuntimeError("incomplete collective stage")
        assert (
            scalar(
                "select count(*) from formulation_registry where id in ('T-F7-A05','T-FN-01','T-FN-R','T-FN-G')"
            )
            == 4
        )
        out = HERE / f"wave_{w:04d}.json"
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(snapshot, indent=2))
        tmp.replace(out)


if __name__ == "__main__":
    report(int(sys.argv[1]))
