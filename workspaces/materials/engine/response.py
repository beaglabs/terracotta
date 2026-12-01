"""Molecular conversion → conditional inverse pitch → archived finite-film Maxwell solver."""

import json
import sqlite3
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "dynamic_defects"))
from run import optics


def optics_at(delta):
    p = 1 / (1 / 0.350 + delta)
    r, t, phase = optics(
        np.full(128, 0.350 / p - 1.0), 0, np.array([542.0]), contrast=1
    )
    return p * 1000, r[0], t[0], phase[0]


def main():
    steps = np.unique(np.r_[0, np.geomspace(0.0001, 0.5, 100), 0.5])
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4))
    r0 = optics_at(0)[1]
    for green in [0.5, 1.0]:
        stop = 37 * green / 78
        fractions = sorted(set(steps.tolist() + [stop]))
        for f in fractions:
            if f > stop:
                rows.append((green, f, 0, None, None, None, None, None, None, None))
                continue
            delta = -0.78 * f / green
            p, r, t, ph = optics_at(delta)
            progress = f / stop
            # Two-state relaxation approaches the actual PSS, even when back-reaction is significant.
            ratio = -np.log1p(-progress) / np.log(2) if progress < 1 else None
            rows.append((green, f, 1, delta, p, r, t, ph, progress, ratio))
        valid = [x for x in rows if x[0] == green and x[2]]
        ax.semilogx(
            [100 * x[1] for x in valid if x[1]],
            [x[5] for x in valid if x[1]],
            label=f"Green PSS conversion assumption {green:.0%}",
        )
    ax.axhline(r0, ls=":", color="grey", label="Zero host coupling")
    ax.set(
        xlabel="Fraction of guest molecules converted (%)",
        ylabel="Reflectance at 542 nm",
        ylim=(0, 0.55),
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "conversion.png", dpi=150)
    plt.close(fig)
    thresholds = []
    for target in [0.05, 0.1, 0.2]:

        def residual(u):
            return r0 - optics_at(-0.37 * u)[1] - target

        mesh = np.linspace(0, 1, 101)
        hi = next(i for i in range(1, len(mesh)) if residual(mesh[i]) >= 0)
        u = brentq(residual, mesh[hi - 1], mesh[hi])
        thresholds.append(
            dict(
                delta_R=target,
                repeatable_PSS_fraction=u,
                guessed_conversion_range=[u * 37 * 0.5 / 78, u * 37 / 78],
                pitch_nm=optics_at(-0.37 * u)[0],
                time_over_PSS_half=-np.log1p(-u) / np.log(2),
            )
        )
    with sqlite3.connect(ROOT.parent / "polar_fluids/materials.sqlite") as db:
        db.execute(
            "create table if not exists eng_conversion(green_conversion,guest_fraction,reachable,delta_q_cycles_um,pitch_nm,R542,T542,phase_rad,pss_progress,t_over_PSS_half,primary key(green_conversion,guest_fraction))"
        )
        db.executemany(
            "insert or replace into eng_conversion values(?,?,?,?,?,?,?,?,?,?)", rows
        )
        db.execute(
            "create table if not exists eng_critical(a,order_m,stable,energy_scaled,susceptibility,tau_over_drag,primary key(a,order_m))"
        )
        for a in np.linspace(-0.03, 0.30, 133):
            roots = np.roots([1, 0, -1, 0, a, 0])
            for root in roots:
                if abs(root.imag) > 1e-8:
                    continue
                m = float(root.real)
                curvature = a - 3 * m * m + 5 * m**4
                db.execute(
                    "insert or replace into eng_critical values(?,?,?,?,?,?)",
                    (
                        a,
                        m,
                        int(curvature > 0),
                        a * m * m / 2 - m**4 / 4 + m**6 / 6,
                        1 / curvature if curvature > 0 else None,
                        1 / curvature if curvature > 0 else None,
                    ),
                )
    (ROOT / "thresholds.json").write_text(json.dumps(thresholds, indent=2))


if __name__ == "__main__":
    main()
