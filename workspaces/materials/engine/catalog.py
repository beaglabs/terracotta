from pathlib import Path
import csv
import json
import sqlite3

ROOT = Path(__file__).resolve().parent


def main():
    with sqlite3.connect(ROOT.parent / "polar_fluids/materials.sqlite") as db:
        db.execute(
            "create table if not exists eng_evidence(candidate primary key,evidence_kind,system,observation,transfer_limit,source)"
        )
        with (ROOT / "cooperative.tsv").open() as f:
            db.executemany(
                "insert or replace into eng_evidence values(?,?,?,?,?,?)",
                [tuple(r.values()) for r in csv.DictReader(f, delimiter="\t")],
            )
        db.execute(
            "create table if not exists eng_library_recipes(name primary key,DIO_wt,C1_wt,guest_A,guest_A_wt,guest_B,guest_B_wt,status)"
        )
        # Molecular identity and loadings are explicit design choices, distinct from published blends.
        recipes = []
        for guest in [
            "C3-Azo",
            "S-1-5",
            "DAE-1o",
            "Motor-2s",
            "BNAzo/(S)-OyBp equimolar complex",
        ]:
            for x in [0.25, 1.0]:
                recipes.append(
                    (
                        f"{guest} {x:g}%",
                        0.7 * (100 - x),
                        0.3 * (100 - x),
                        guest,
                        x,
                        None,
                        0,
                        "proposed F7 transfer",
                    )
                )
        soldier = "N,N′,N″-tri-n-octylbenzene-1,3,5-tricarboxamide"
        sergeant = "N,N′,N″-tris[(S)-2-methylbutyl]benzene-1,3,5-tricarboxamide"
        for x in [0.0, 0.005, 0.025, 0.25]:
            recipes.append(
                (
                    f"BTA selector {x:g}%",
                    69.825,
                    29.925,
                    soldier,
                    0.25 - x,
                    sergeant,
                    x,
                    "proposed analogues; single-sergeant and soldier controls included",
                )
            )
        assert all(abs(sum(r[k] for k in [1, 2, 4, 6]) - 100) < 1e-8 for r in recipes)
        db.executemany(
            "insert or replace into eng_library_recipes values(?,?,?,?,?,?,?,?)",
            recipes,
        )
        import math

        db.execute(
            "create table if not exists eng_polar_window(T_C,fraction,assumed_PSS_fraction,Tboundary_C,branch,primary key(T_C,fraction,assumed_PSS_fraction))"
        )
        for temp in (15, 25, 35, 45, 53, 60, 65):
            for g in (0.5, 1.0):
                for i in range(101):
                    f = 0.0001 * (0.5 / 0.0001) ** (i / 100)
                    tc = 66.2 - (66.2 - 53) * f / g
                    branch = (
                        "below measured crystallization onset"
                        if temp <= 40
                        else ("polar side" if temp < tc else "intermediate side")
                    )
                    db.execute(
                        "insert or replace into eng_polar_window values(?,?,?,?,?)",
                        (temp, f, g, tc, branch),
                    )
        db.execute(
            "create table if not exists eng_trajectory(name primary key,payload,classification)"
        )
        if (ROOT / "liquid_md.json").exists():
            db.execute(
                "insert or replace into eng_trajectory values(?,?,?)",
                (
                    "TraPPE acetonitrile",
                    (ROOT / "liquid_md.json").read_text(),
                    "computed finite bulk trajectory",
                ),
            )
        db.execute(
            "create table if not exists eng_budget(delta_R,light_mW_cm2,fraction,single_direction_tmin_s,single_direction_tmax_s,Dmin_mJ_cm2,Dmax_mJ_cm2,primary key(delta_R,fraction,light_mW_cm2))"
        )
        import math

        t0, t1 = db.execute(
            "select min(ideal_t50_s),max(ideal_t50_s) from rc_kinetics where I_W_cm2=.015"
        ).fetchone()
        for target in json.loads((ROOT / "thresholds.json").read_text()):
            for f in target["guessed_conversion_range"]:
                k = -math.log1p(-f) / math.log(2)
                db.execute(
                    "insert or replace into eng_budget values(?,?,?,?,?,?,?)",
                    (
                        target["delta_R"],
                        15,
                        f,
                        t0 * k,
                        t1 * k,
                        15 * t0 * k,
                        15 * t1 * k,
                    ),
                )


if __name__ == "__main__":
    main()
