"""Initial-condition, registry and finite-loading comparison for the archived fragile control."""

import sqlite3
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
db = sqlite3.connect(
    f"file:{HERE.parents[1] / 'polar_fluids/materials.sqlite'}?mode=ro",
    uri=True,
    timeout=120,
)
k = db.execute(
    "select id from rb_queue where origin='fragile positive control'"
).fetchone()[0]
fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.2), layout="constrained")
for i, label in enumerate(["DIO", "C1"]):
    r = db.execute(
        "select rep,relative_F_kcal,weight from rb_landscape where a=? and b=? and T_K=298.15 order by rep",
        (label, k),
    ).fetchall()
    a.bar(
        np.arange(4) + (i - 0.5) * 0.35,
        [x[1] for x in r],
        0.34,
        label=label,
        color=["#147175", "#c87a49"][i],
    )
a.set(
    xticks=range(4),
    xlabel="Independent packing sample",
    ylabel="Relative contact free energy (kcal/mol)",
    title="F7 host contacts at 25 °C",
)
a.legend(frameon=False)
for i, d in enumerate([0.18, 0.32]):
    for j, g in enumerate([0.0, 1.0]):
        r = db.execute(
            "select initial,Q from rb_mobile where id=? and N=96 and ellipsoid_fraction=? and nominal_guest_wt=? order by initial,rep",
            (k, d, g),
        ).fetchall()
        for init in [0, 1]:
            y = [v for t, v in r if t == init]
            x = init + 0.13 * (i - 0.5) + 0.035 * (j - 0.5)
            b.scatter(
                [x] * len(y),
                y,
                marker=["o", "s"][i],
                facecolors="none" if not j else "#147175",
                edgecolors="#147175",
                s=42,
                label=(f"volume {d:.2f}, " + ("host only" if not g else "with guest"))
                if init == 0
                else None,
            )
b.set(
    xticks=[0, 1],
    xticklabels=["Random", "Aligned"],
    xlim=(-0.35, 1.35),
    ylim=(0, 0.45),
    xlabel="Initial orientations",
    ylabel="Mobile-box axis order",
    title="Hybrid azo ether and undoped host",
)
b.legend(fontsize=8, frameon=False)
for axis in [a, b]:
    axis.spines[["right", "top"]].set_visible(False)
fig.savefig(HERE / "robustness_control.png", dpi=160)
