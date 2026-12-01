"""Recompute material holdouts as the independent reference-pose population grows."""

import json
import sqlite3
import numpy as np
from phase_service import DB, schema
from phase_contacts import init
from phase_rotors import inputs, solve


def analyze(db):
    init(db)
    contacts = {}
    for a, b, s in db.execute("select a,b,energies from ph_pair_pose order by a,b,rep"):
        anti, perp, para = json.loads(s)
        contacts.setdefault((a, b), []).append(
            [(anti - para) / 2, (perp - (para + anti) / 2) / 1.5]
        )
    report = dict(
        samples={a + "/" + b: len(v) for (a, b), v in contacts.items()}, models={}
    )
    for second, held in [
        ("C1", [(0.3, 65, True), (0.3, 105, False)]),
        ("RM734", [(1, 105, True), (1, 155, False)]),
    ]:
        groups = [
            contacts.get(p, [])
            for p in [("DIO", "DIO"), ("DIO", second), (second, second)]
        ]
        if min(map(len, groups)) < 4:
            continue
        rng = np.random.default_rng(2401)
        # Four bootstrap packing means per pair share DIO calibration and propagate packing uncertainty.
        sampled = np.array(
            [
                [
                    np.mean(rng.choice(g, size=len(g), replace=True, axis=0), axis=0)
                    for i in range(4)
                ]
                for g in groups
            ]
        )
        data = inputs(
            sampled, ("frozen-contact", "DIO-calibrated-axial", "DIO-two-channel")
        )
        out, seconds = solve(data, "cpu")
        rows = []
        for model in ("frozen-contact", "DIO-calibrated-axial", "DIO-two-channel"):
            for x, t, observed in held:
                p = []
                for case in range(4):
                    idx = [
                        i
                        for i, k in enumerate(data[0])
                        if k[:4] == (model, case, x, t) and out[i, 4] < 1e-4
                    ]
                    if not idx:
                        continue
                    best = idx[np.argmin(out[idx, 0])]
                    p.append(round(float(out[best, 1]), 5))
                rows.append(
                    dict(
                        model=model,
                        second_mole_fraction=x,
                        C=t,
                        measured_polar=observed,
                        polar_order=p,
                        correct_cases=sum((s > 0.1) == observed for s in p),
                    )
                )
        report["models"][second] = dict(
            rows=rows,
            seconds=seconds,
            classification="|P1| > 0.1 sensitivity threshold; no helical or layer identification",
        )
    return report


if __name__ == "__main__":
    with sqlite3.connect(DB, timeout=90) as db:
        schema(db)
        r = analyze(db)
        count = sum(r["samples"].values())
        db.execute(
            "insert or replace into ph_evidence values(?,?)",
            (f"paired-refinement-v1/{count}", json.dumps(r)),
        )
        db.commit()
        from phase_mixture import run as run_mixtures
        from phase_inverse import run as inverse

        for quota in (4, 8, 16, 32):
            run_mixtures(db, quota)
            inverse(db, quota)
        print(json.dumps(r))
