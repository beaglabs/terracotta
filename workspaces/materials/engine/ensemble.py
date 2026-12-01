"""Homogeneous chiral-bias Ising envelope evaluated on the selected physical device."""

import json
import sqlite3
import sys
from pathlib import Path
import numpy as np
from backend import evaluate

ROOT = Path(__file__).resolve().parent


def main(device):
    axes = [
        np.linspace(288.15, 308.15, 64),
        np.linspace(10, 12, 8),
        np.r_[-np.geomspace(0.0001, 0.5, 32)[::-1], np.geomspace(0.0001, 0.5, 32)],
        np.linspace(1.1, 2.2, 8),
    ]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    stats, vals = evaluate(device, grid.reshape(-1, 4).astype("f"))
    data = vals.reshape(grid.shape[:-1])
    assert np.allclose(data, -data[:, :, ::-1, :], atol=2e-5)
    # Envelope of parameters, not a statistical confidence interval.
    rows = [
        (
            float(T),
            float(f),
            float(np.min(data[i, :, j, :])),
            float(np.max(data[i, :, j, :])),
        )
        for i, T in enumerate(axes[0])
        for j, f in enumerate(axes[2])
    ]
    with sqlite3.connect(ROOT.parent / "polar_fluids/materials.sqlite") as db:
        db.execute(
            "create table if not exists eng_handedness(T_K real,bias real,min_m real,max_m real,primary key(T_K,bias))"
        )
        db.executemany("insert or replace into eng_handedness values(?,?,?,?)", rows)
    (ROOT / "ensemble.json").write_text(
        json.dumps(stats | {"samples": vals.size}, indent=2)
    )


if __name__ == "__main__":
    main(sys.argv[1])
