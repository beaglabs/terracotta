"""Plot contrast, angular blocking and readout throughput from the isolation audit."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / "results_cpu.json").read_text())
b = json.loads((HERE / "budget.json").read_text())["conditional_combinations"]
fig, (a, g, h) = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
labels = (
    "3 mm\nabsorber",
    "3 mm\nhybrid",
    "6 mm\nabsorber",
    "9 mm\nabsorber",
    "9 mm\nhybrid",
)
configs = ("absorber_2.9", "hybrid_2.9", "absorber_5.9", "absorber_8.9", "hybrid_8.9")
for i, size in enumerate((3, 7)):
    a.bar(
        np.arange(5) + (0.18 if i else -0.18),
        [b[f"{size}mm_{k}"]["total_with_budgets_W"] * 1e12 for k in configs],
        width=0.36,
        label=f"{size} mm pupil",
    )
a.axhline(d["contrast_W"] * 1e12, color="#b14539", ls="--", label="Contrast ceiling")
a.set(yscale="log", ylabel="Modeled pupil leakage (pW)", title="Combined path budget")
a.set_xticks(np.arange(5), labels, fontsize=8)
a.legend(fontsize=8)
bins = d["line_angle_tolerance"]
x = [np.mean(r["angle_deg"]) for r in bins]
g.plot(
    x,
    [-10 * np.log10(r["t_quantiles"][-1]) for r in bins],
    marker="o",
    label="Worst sampled s or p",
)
g.axvline(22, color="#b14539", ls="--", label="Design envelope")
g.set(
    xlabel="Incidence angle (°)",
    ylabel="Rejection at observed max T (dB)",
    title="Dielectric stage only",
)
g.legend(fontsize=8)
rows = d["transmission"]["9.0"]
angles = [r["angle_deg"] for r in rows]
for j, label in enumerate(("530 nm", "625 nm", "Photopic D65")):
    h.plot(angles, [100 * r["hybrid"][j] for r in rows], marker="o", label=label)
h.axhline(85, color="#b14539", ls="--", label="85% scene target")
h.set(
    xlabel="Readout or scene incidence (°)",
    ylabel="Transmission (%)",
    ylim=(40, 100),
    title="9 mm hybrid throughput",
)
h.legend(fontsize=8)
fig.savefig(HERE / "isolation_bounds.png", dpi=150)
