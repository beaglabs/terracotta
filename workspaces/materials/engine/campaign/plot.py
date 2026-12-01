"""Display the first wave's validation errors and registry sensitivity."""

import json
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(w):
    root = Path(__file__).resolve().parent
    data = json.loads((root / f"wave_{w:04d}.json").read_text())
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.6),
        layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.5]},
    )
    val = data["validation"]
    x = np.arange(len(val))
    width = 0.32
    ax.bar(
        x - width / 2,
        [v["baseline_mae"] for v in val],
        width,
        label="Baseline",
        color="#8fa7ad",
    )
    ax.bar(
        x + width / 2,
        [v["corrected_mae"] for v in val],
        width,
        label="With correction",
        color="#135b6c",
    )
    ax.axhline(0.5925, color="#a34e2e", ls=":", lw=1, label="kBT at 298 K")
    ax.set_xticks(
        x,
        [
            "S66 quantum\nreference"
            if "S66" in v["task"]
            else "Expanded GFN2\nreference"
            for v in val
        ],
    )
    ax.set(ylabel="Held-out MAE (kcal/mol)", title="Interaction-energy corrections")
    ax.legend(frameon=False, fontsize=8)
    sens = {r["id"]: r for r in data["registry_sensitivity"]}
    rows = sorted(data["collective"], key=lambda r: r["axis_order"])
    for i, row in enumerate(rows):
        r = sens[row["id"]]
        bx.hlines(i, r["min_axis"], r["max_axis"], color="#9eada5", lw=3)
        bx.plot(row["axis_order"], i, "o", color="#135b6c", ms=5)
    bx.set_yticks(range(len(rows)), [r["family"] for r in rows], fontsize=8)
    bx.set(
        xlim=(0, 1),
        xlabel="Mean finite-chain axis order",
        title="Sensitivity to lateral contact registry",
    )
    bx.plot([], [], "o", color="#135b6c", label="Two-registry thermal mixture")
    bx.plot([], [], color="#9eada5", label="Registry scenarios")
    bx.legend(loc="lower right", frameon=False, fontsize=8)
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(root / f"wave_{w:04d}.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot(int(sys.argv[1]))
