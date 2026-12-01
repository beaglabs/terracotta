"""Check persisted artifacts, provenance, conservation, holdout splits and formula mass balance."""

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    with sqlite3.connect(
        f"file:{ROOT.parent / 'polar_fluids/materials.sqlite'}?mode=ro", uri=True
    ) as db:
        scalar = lambda q: db.execute(q).fetchone()[0]
        assert scalar("pragma quick_check") == "ok"
        assert (
            scalar(
                "select count(*) from formulation_registry where id in ('T-F7-A05','T-FN-01','T-FN-R','T-FN-G')"
            )
            == 4
        )
        assert (
            scalar(
                "select count(distinct guest) from rc_recipes where guest in ('S-1-5','C3-Azo')"
            )
            == 2
        )
        assert scalar("select count(*) from f7_portfolio where candidate='F7'") == 1
        assert (
            scalar("select count(*) from dd_variants where candidate like 'F7-%'") > 1
        )
        assert (
            scalar(
                "select max(abs(DIO_wt+C1_wt+guest_A_wt+guest_B_wt-100)) from eng_library_recipes"
            )
            < 1e-9
        )
        assert scalar("select count(*) from eng_s66") == 66
        assert (
            scalar("select count(*) from eng_s66 where split='unseen aromatic'") == 34
        )
        assert scalar("select max(abs(R+T-1)) from eng_structure_optics") < 1e-8
        assert scalar("select max(abs(R542+T542-1)) from eng_bridge") < 1e-8
        assert (
            scalar("select max(abs(R542+T542-1)) from eng_conversion where reachable=1")
            < 1e-6
        )
        assert (
            scalar(
                "select count(*) from eng_conversion where reachable=0 and R542 is not null"
            )
            == 0
        )
        assert scalar("select count(*) from eng_energetics") == scalar(
            "select count(*) from eng_candidates where status='refined'"
        )
        assert scalar("select count(*) from eng_candidate_decisions") == scalar(
            "select count(*) from eng_candidates where status='refined'"
        )
        assert (
            scalar("select count(*) from eng_assemblies where dipole_D is not null")
            == 10
        )
        assert scalar("select count(*) from eng_handedness") == 4096
        assert (
            scalar(
                "select max(TV) from eng_angular_comparison where axis_sep=0 or order_S=0"
            )
            < 1e-10
        )
        assert scalar("select count(*) from eng_dft") == 2
        assert (
            scalar(
                'select count(*) from eng_validation where task="gas_Z_minus_E_kcal_mol"'
            )
            == 2
        )
        assert scalar("select count(*) from eng_trajectory") > 0
        assert (ROOT / "conversion.png").stat().st_size > 1000
        assert json.loads((ROOT / "ensemble.json").read_text())["max_abs_error"] < 2e-5
        print(
            "Integrity, controls, recipes, energy conservation, transfer gates and persisted work verified."
        )


if __name__ == "__main__":
    main()
