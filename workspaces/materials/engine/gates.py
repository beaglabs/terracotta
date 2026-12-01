"""Validation decisions persist in the archive alongside the scored task and test population."""

import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    with sqlite3.connect(ROOT.parent / "polar_fluids/materials.sqlite") as db:
        db.execute(
            "create table if not exists eng_gates(task primary key,metric,value,comparator,decision,scope)"
        )
        g = db.execute(
            "select avg(within_nominal95) from eng_proxy_holdout"
        ).fetchone()[0]
        ml, xtb = db.execute(
            "select avg(abs(fit_kcal-reference_kcal)),avg(abs(xtb_kcal-reference_kcal)) from eng_s66 where split='unseen aromatic'"
        ).fetchone()
        decisions = [
            (
                "new head groups",
                "empirical coverage of nominal 95%",
                g,
                0.95,
                "diversity sampling" if g < 0.95 else "UCB",
                "gas-phase dipole proxy only; prospective calibration still required",
            ),
            (
                "aromatic contacts",
                "MAE kcal/mol",
                ml,
                xtb,
                "reject learned potential" if ml >= xtb else "energy comparison only",
                "S66 quantum references; no force validation for MD",
            ),
            (
                "bulk mesogen potential",
                "measured bulk validation",
                None,
                None,
                "withhold",
                "no F7 force model with independent phase, dielectric and transport evidence",
            ),
        ]
        row = db.execute(
            "select max(abs(predicted-measured)) from eng_validation where task='gas_Z_minus_E_kcal_mol'"
        ).fetchone()
        if row[0] is not None:
            decisions.append(
                (
                    "azo switching kinetics",
                    "worst electronic gap error vs gas enthalpy kcal/mol",
                    row[0],
                    None,
                    "withhold rates",
                    "thermodynamic endpoints; transition states, excited states and quantum yields unvalidated",
                )
            )
        db.executemany(
            "insert or replace into eng_gates values(?,?,?,?,?,?)", decisions
        )


if __name__ == "__main__":
    main()
