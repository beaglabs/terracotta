"""Reproducible invariant checks. No campaign writes."""

import numpy as np
import sqlite3
from phase_reference import f7, calorimetry, equal_g, OBS
from phase_exact import run as exact
from phase_rotors import calibrate, inputs, solve
from phase_service import DB


def main():
    m, e = exact()
    assert abs(m - 0.6885904455) < 1e-8 and abs(e + 1.7569763207) < 1e-8
    assert np.allclose(equal_g(np.array([0.0, 1.0]), [0.7, 0.9]), OBS[[0, -1]])
    rows = calorimetry()
    assert not set(rows["train_w"]) & set(rows["test_w"])
    assert max(rows["equal_g_MAE_K"]) < min(rows["linear_weight_MAE_K"])
    ref = f7()
    assert 63.9 < ref["equivalent_DIO_wt_pct"] < 64.1
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as db:
        data = inputs(calibrate(db))
        keys, E, T, p, x = [v[:3] for v in data]
        vals, _ = solve((keys, E * 0, T, p, x), "cpu")
        assert np.max(np.abs(vals[:, 1:4])) < 0.0001
        assert np.allclose(vals[:, 0], -T * np.log(6), rtol=1e-5)
        assert db.execute("select count(*) from ls_library").fetchone()[0] == 1900026
        assert (
            db.execute("select count(*) from ls_seed_queue where wave=19").fetchone()[0]
            == 0
        )
        assert (
            db.execute("select count(*) from ls_screen where wave=19").fetchone()[0]
            == 0
        )
        assert (
            db.execute(
                "select count(*) from ph_trials where version='polar-lattice-v1' and n=4096 and sweeps=20480"
            ).fetchone()[0]
            == 2
        )
    print(
        "Exact finite lattice, zero-contact rotor, mixture endpoints, held-out split, composition basis, fixed-pool and two-start checkpoints passed."
    )


if __name__ == "__main__":
    main()
