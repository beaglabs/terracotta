"""Hold out chemical head groups, plus independent experimental transfer challenges."""

import sqlite3
import json
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel
from discovery import ROOT, DB, descriptors


def run():
    with sqlite3.connect(DB) as db:
        rows = list(
            db.execute(
                "select smiles,abs(muE-muZ) from eng_candidates where status='refined' order by smiles"
            )
        )
        groups = np.array([s.split("c1")[0] for s, _ in rows])
        X = np.array([descriptors(s) for s, _ in rows])
        y = np.array([v for _, v in rows])
        tests = []
        for g in sorted(set(groups)):
            valid = groups == g
            if np.all(valid):
                continue
            model = GaussianProcessRegressor(
                kernel=Matern(1.0, nu=1.5) + WhiteKernel(0.05),
                optimizer=None,
                normalize_y=True,
            )
            model.fit(X[~valid], y[~valid])
            pred, dev = model.predict(X[valid], return_std=True)
            for (s, _), truth, p, d in zip(
                np.array(rows, dtype=object)[valid], y[valid], pred, dev
            ):
                tests.append((s, g, truth, p, d, abs(p - truth) <= 1.96 * d))
        db.execute(
            "create table if not exists eng_proxy_holdout(smiles primary key,heldout_head,target_D,pred_D,gp_sd_D,within_nominal95 integer)"
        )
        db.executemany(
            "insert or replace into eng_proxy_holdout values(?,?,?,?,?,?)",
            [(*r[:-1], int(r[-1])) for r in tests],
        )
        # Blind transfer of a state-specific measured property to a different host.
        challenges = [
            (
                "HTP_molar_um-1",
                "S-1-5 green",
                29,
                32,
                "10.1039/C8RA07657J",
                "E7 -> 5CB same compound",
            ),
            (
                "HTP_molar_um-1",
                "S-1-5 blue",
                68,
                69,
                "10.1039/C8RA07657J",
                "E7 -> 5CB same compound",
            ),
            (
                "HTP_molar_um-1",
                "S-1-5 initial",
                146,
                110,
                "10.1039/C8RA07657J",
                "E7 -> 5CB same compound",
            ),
            (
                "HTP_molar_um-1",
                "DAE open",
                -44,
                -50,
                "10.1039/C0JM03626A",
                "E7 -> 5CB distinct diarylethene family",
            ),
            (
                "HTP_molar_um-1",
                "DAE UV",
                -30,
                -35,
                "10.1039/C0JM03626A",
                "E7 -> 5CB distinct diarylethene family",
            ),
        ]
        challenges += [
            (
                "pitch_nm",
                "KPA 3.2 wt% BDH1281",
                290,
                380 * 2.5 / 3.2,
                "10.1002/adfm.202413674",
                "1/c with only 2.5 wt% pitch as input",
            ),
            (
                "peak_nm",
                "KPA 2 wt% BDH1281",
                750,
                1.6 * 380 * 2.5 / 2,
                "10.1002/adfm.202413674",
                "same single pitch input plus assumed n=1.6",
            ),
            (
                "boundary_C",
                "LD688 cholesteric lower",
                29.5,
                21,
                "10.1073/pnas.1612212113",
                "unchanged DCM host interval comparator",
            ),
            (
                "boundary_C",
                "LD688 cholesteric upper",
                62.8,
                64,
                "10.1073/pnas.1612212113",
                "unchanged DCM host interval comparator",
            ),
            (
                "polarization_C_m2",
                "FNLC-919 25 C",
                0.047,
                0.044,
                "10.1002/adfm.202413674",
                "KPA-02 33 C constant baseline; host and temperature change",
            ),
        ]
        for method, smiles, reference in [
            ("parent PBE0", "c1ccc(/N=N/c2ccccc2)cc1", (450.6 - 402.2) / 4.184)
        ]:
            vals = [
                db.execute(
                    "select E_hartree from eng_dft where smiles=?", (state,)
                ).fetchone()
                for state in [smiles, smiles.replace("N=N/", "N=N" + chr(92))]
            ]
            if all(vals):
                challenges.append(
                    (
                        "gas_Z_minus_E_kcal_mol",
                        method,
                        reference,
                        (vals[1][0] - vals[0][0]) * 627.509474,
                        "https://researchportal.ulisboa.pt/en/publications/enthalpies-of-formation-of-cis-azobenzene-and-trans-azobenzene/",
                        "electronic single points vs 298 K enthalpy; thermal corrections omitted",
                    )
                )
            xtb = db.execute(
                "select gap_kcal_mol from eng_relaxed where smiles=?", (smiles,)
            ).fetchone()
            if xtb:
                challenges.append(
                    (
                        "gas_Z_minus_E_kcal_mol",
                        "parent GFN2",
                        reference,
                        xtb[0],
                        "https://webbook.nist.gov/cgi/cbook.cgi?ID=C17082121&Mask=1",
                        "relaxed electronic gap vs 298 K enthalpy",
                    )
                )
        db.executemany(
            "insert or replace into eng_validation values(?,?,?,?,?,?)", challenges
        )
        all_results = {
            task: {"n": n, "MAE": mae, "max_error": worst}
            for task, n, mae, worst in db.execute(
                "select task,count(*),avg(abs(predicted-measured)),max(abs(predicted-measured)) from eng_validation group by task"
            )
        }
        all_results["proxy_holdout"] = (
            {
                "n": len(tests),
                "MAE_D": float(np.mean([abs(r[2] - r[3]) for r in tests])),
                "nominal95_coverage": float(np.mean([r[-1] for r in tests])),
            }
            if tests
            else {}
        )
        (ROOT / "validation.json").write_text(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    run()
