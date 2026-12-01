"""Rebuild a checkpoint snapshot and an evidence-labelled phase-validation figure."""

import json
import sqlite3
import numpy as np
from phase_service import HERE, DB, VERSION
from phase_reference import W, OBS, equal_g


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = json.loads((HERE / "phase_reference.json").read_text())
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as db:
        rows = [
            json.loads(r)
            for (r,) in db.execute(
                "select result from ph_trials where version=? order by n,sweeps,seed",
                (VERSION,),
            )
        ]
    latest = {}
    for r in rows:
        latest[r["n"], r["seed"]] = r
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), layout="constrained")
    ax = axes[0]
    x = np.linspace(0, 1, 201)
    for k, label in enumerate(("Polar / intermediate", "Intermediate / nematic")):
        color = ["#135976", "#c05423"][k]
        ax.plot(
            x, equal_g(x, ref["ASC"]["entropy_ratios"])[:, k], color=color, label=label
        )
        train = [0, 1, 3, 5, 7, 9]
        test = [2, 4, 6, 8]
        ax.scatter(W[train], OBS[train, k], color=color, s=20)
        ax.scatter(
            W[test], OBS[test, k], facecolor="white", edgecolor=color, s=35, zorder=3
        )
    ax.set(
        xlabel="DIO mass fraction",
        ylabel="Transition temperature (°C)",
        title="DIO / RM734 calorimetry",
    )
    ax.legend(fontsize=8)
    ax = axes[1]
    f = ref["F7"]
    t = np.array(f["bend_temperatures_C"])
    b = np.array(f["bend_observed"])
    fit = t >= 33
    k0, A, t0 = f["bend_fit_parameters"]
    xx = np.linspace(max(t0 + 0.1, 26), 55, 240)
    ax.plot(xx, k0 - A / (xx - t0), color="#135976", label="Warm-data fit")
    ax.scatter(t[fit], b[fit], s=22, color="#135976")
    ax.scatter(t[~fit], b[~fit], s=32, facecolor="white", edgecolor="#135976")
    ax.axvline(29.5, color="#c05423", ls=":", label="Reported transition")
    ax.set(
        xlabel="Temperature (°C)",
        ylabel="Bend stiffness / value at 55 °C",
        ylim=(-0.17, 1.18),
        title="F7i pretransition softening",
    )
    ax.legend(fontsize=8)
    ax = axes[2]
    for seed, m in [(173, "o"), (829, "^")]:
        vals = [r for (n, s), r in latest.items() if s == seed]
        ax.errorbar(
            [r["n"] for r in vals],
            [r["delta_F_kBT"] for r in vals],
            yerr=[r["delta_F_block_se"] or 0 for r in vals],
            marker=m,
            label=f"Random start {seed}",
        )
    ax.axhline(0, ls=":", color="gray")
    ax.set_xscale("log")
    ax.set(
        xlabel="Lattice sites",
        ylabel="High- vs low-order basin ΔF / kBT",
        title="Finite-size polar benchmark",
    )
    ax.legend(fontsize=8)
    fig.savefig(HERE / "phase_validation.png", dpi=155)
    plt.close(fig)
    (HERE / "phase_sampling_snapshot.json").write_text(
        json.dumps(list(latest.values()), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
