"""Plot the optical requirements and the vector cross-check from saved results."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path = Path(__file__).resolve().parent
run = json.loads((path / "results_cpu.json").read_text())
vector = json.loads((path / "vector_results.json").read_text())
fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
ax = axes[0]
fits = run["targets"]["fixed_field_fits"]
x = [f["fwhm_deg"] for f in fits]
for i, name in enumerate(("Broad hotspot", "Two hotspots", "Oblique ridge")):
    ax.plot(x, [100 * f["relative_rms"][i] for f in fits], marker="o", label=name)
ax.set(
    xlabel="Basis width (° FWHM)",
    ylabel="Relative RMS error (%)",
    title="Positive 12-mode field basis",
)
ax.legend(fontsize=8)
ax = axes[1]
for wavelength, color in [(530, "#247d58"), (625, "#aa422e")]:
    for target, style in [("field", "-"), ("marker", "--")]:
        rows = [
            r
            for r in run["optical"]["results"]
            if r["wavelength_nm"] == wavelength and r["target"] == target
        ]
        values = np.array([r["opd_nm_q"] for r in rows])
        x = [r["background_cd_m2"] for r in rows]
        ax.loglog(
            x, values[:, 1], style, color=color, label=f"{wavelength} nm {target}"
        )
        ax.fill_between(x, values[:, 0], values[:, 2], color=color, alpha=0.09)
ax.set(
    xlabel="Background luminance (cd/m²)",
    ylabel="Optical path amplitude (nm)",
    title="Conditional thin-screen budget",
)
ax.legend(fontsize=8)
ax = axes[2]
for target, shape in [(-5.9, "v"), (0, "o"), (5.9, "^")]:
    values = [r for r in vector if r["target_deg"] == target]
    ax.scatter(
        [r["thickness_um"] for r in values],
        [r["vector_to_scalar_selected_order"] for r in values],
        marker=shape,
        label=f"{target:g}°",
    )
ax.set_yscale("log")
ax.set(
    xlabel="Film thickness (µm)",
    ylabel="Vector / scalar selected efficiency",
    title="Volume phase mismatch",
)
ax.legend(fontsize=8)
fig.savefig(path / "inverse_bounds.png", dpi=150)
