"""Existing-pool mode of the running controller. Never appends to ls_library."""

from pathlib import Path
import json
import sqlite3
import shutil
from telemetry import thermal_state
import time
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from library import DB
from robust_packing import initialize, nominate, run_contacts
from robust_model import prepare, run
from robust_interface import evaluate as boundaries
from robust_dilution import evaluate as dilute
from robust_mobile import evaluate as mobile

HERE = Path(__file__).resolve().parent


def acquire(db, batch):
    """Conservative acquisition on *computed* robustness, with family coverage and uncertainty exploration."""
    parents = db.execute("""select l.id,l.family,l.mw,l.logp,l.tpsa,l.rotors,l.rings,l.hbd,l.sa,c.axis_ratio
             from ls_conf c join ls_library l using(id)
             where c.status='ok' and l.family not in ('registered computational structure','experimental reference') order by l.id""").fetchall()
    known = (
        dict(
            db.execute(
                """select id,min(q) from (select id,geometry,L,c1_host_wt,init,avg(delta_Q) q from rb_dilution where guest_wt=1 group by id,geometry,L,c1_host_wt,init) group by id"""
            )
        )
        if db.execute("select 1 from sqlite_master where name='rb_dilution'").fetchone()
        else {}
    )
    queued = set(x[0] for x in db.execute("select id from rb_queue"))
    families = dict(db.execute("select family,count(*) from rb_queue group by family"))
    lookup = {r[0]: r for r in parents}
    remaining = [r for r in parents if r[0] not in queued]
    if not remaining:
        return 0
    training = [(lookup[k], v) for k, v in known.items() if k in lookup]
    x = np.array([r[2:] for r in remaining])
    if len(training) >= 10:
        fit = ExtraTreesRegressor(
            n_estimators=48, min_samples_leaf=2, random_state=18, n_jobs=1
        )
        xx = np.array([r[2:] for r, y in training])
        yy = np.array([y for r, y in training])
        group = np.array([r[1] for r, y in training])
        model_errors = []
        baseline_errors = []
        for fam in set(group):
            test = group == fam
            if (~test).sum() < 3:
                continue
            fit.fit(xx[~test], yy[~test])
            model_errors.extend(abs(fit.predict(xx[test]) - yy[test]))
            baseline_errors.extend(abs(np.median(yy[~test]) - yy[test]))
        validated = bool(
            model_errors and np.mean(model_errors) < np.mean(baseline_errors)
        )
        db.execute(
            "create table if not exists rb_acquisition_validation(ts,training_count,heldout_mae,median_baseline_mae,enable_model)"
        )
        db.execute(
            "insert into rb_acquisition_validation values(?,?,?,?,?)",
            (
                time.time(),
                len(training),
                np.mean(model_errors) if model_errors else None,
                np.mean(baseline_errors) if baseline_errors else None,
                int(validated),
            ),
        )
        fit.fit(xx, yy)
        predictions = np.array([tree.predict(x) for tree in fit.estimators_])
        mean = predictions.mean(0)
        uncertainty = predictions.std(0)
        if not validated:
            mean = np.zeros(len(x))
            scale = np.maximum(xx.std(0), 0.1)
            uncertainty = np.full(len(x), np.inf)
            for center in xx:
                np.minimum(
                    uncertainty,
                    np.linalg.norm((x - center) / scale, axis=1),
                    out=uncertainty,
                )
    else:
        mean = uncertainty = np.zeros(len(x))
    db.execute(
        "create table if not exists rb_acquisitions(id primary key,training_count,score_mean,tree_spread,objective)"
    )
    for step in range(min(batch, len(remaining))):
        index = min(
            (i for i, r in enumerate(remaining) if r[0] not in queued),
            key=lambda i: (
                families.get(remaining[i][1], 0),
                -(uncertainty[i] if step % 2 else mean[i] + uncertainty[i]),
                remaining[i][0],
            ),
        )
        k, f = remaining[index][:2]
        wave = db.execute(
            "select wave from ls_screen where id=? limit 1", (k,)
        ).fetchone()[0]
        db.execute(
            "insert into rb_queue values(?,?,?,?,?)",
            (k, wave, f, "existing-pool acquisition", len(queued)),
        )
        db.execute(
            "insert into rb_acquisitions values(?,?,?,?,?)",
            (
                k,
                len(training),
                mean[index],
                uncertainty[index],
                "worst paired 1wt% guest minus control Q; acquisition exploration metric is tree spread or nearest descriptor distance after failed holdout",
            ),
        )
        queued.add(k)
        families[f] = families.get(f, 0) + 1
    db.commit()
    return step + 1


def serve(config):
    from robust_report import snapshot

    def active():
        return (
            config.exists()
            and json.loads(config.read_text())["mode"] == "existing-pool"
            and not (HERE / "pause.request").exists()
        )

    with sqlite3.connect(DB, timeout=120) as db:
        initialize(db)
        prepare(db)
        db.execute("create table if not exists rb_controller(ts,id_or_count,activity)")
        while active():
            if thermal_state() >= 2 or shutil.disk_usage(HERE).free < max(
                2 * 1024**3, 2 * DB.stat().st_size
            ):
                time.sleep(20)
                continue
            pending = db.execute(
                "select id from rb_queue where id not in(select id from rb_gates) order by priority limit 10"
            ).fetchall()
            if not pending:
                # Alternate focused re-evaluation with model-guided acquisition across the fixed pool.
                rounds = db.execute(
                    "select count(*) from rb_controller where activity='F7 packing and robustness'"
                ).fetchone()[0]
                count = acquire(db, 10) if rounds % 2 else nominate(db, 10)
                if not count and not acquire(db, 10):
                    db.execute(
                        "insert into rb_controller values(?,?,?)",
                        (
                            time.time(),
                            0,
                            "existing pool fully evaluated; awaiting evidence",
                        ),
                    )
                    db.commit()
                    time.sleep(60)
                continue
            keys = [k for (k,) in pending]
            db.execute(
                "insert into rb_controller values(?,?,?)",
                (time.time(), len(keys), "F7 packing and robustness"),
            )
            db.commit()
            run_contacts(db, keys, 2)
            for k in keys:
                if not active():
                    return
                if run(db, k):
                    boundaries(db, k)
                    dilute(db, k)
                    mobile(db, k)
                else:
                    db.execute(
                        "insert or replace into rb_gates values(?,?,?,?)",
                        (
                            k,
                            "robust molecular organization",
                            "unresolved",
                            "incomplete host/guest quantum scan; see failure ledger",
                        ),
                    )
                    db.commit()
            snapshot(db)
