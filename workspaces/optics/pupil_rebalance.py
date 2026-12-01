"""Reallocate fixed incident power among nine modeled exit pupils."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import linprog

from workspaces.optics.pupil_expansion import maps_for_fov, pupil_copy_capture, write_csv


def maximize_minimum(coefficients):
    """Maximize the weakest position under a fixed nonnegative power budget."""
    positions, copies = coefficients.shape
    result = linprog(
        np.r_[np.zeros(copies), -1.0],
        A_ub=np.column_stack((-coefficients, np.ones(positions))), b_ub=np.zeros(positions),
        A_eq=np.r_[np.ones(copies), 0.0][None, :], b_eq=[1.0],
        bounds=(0, None), method="highs",
    )
    if not result.success:
        raise ValueError(f"pupil allocation optimization failed: {result.message}")
    weights = result.x[:-1]
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("invalid optimized power budget")
    return weights, float(result.x[-1])


def evaluate(card, verification_step_mm=.125):
    target = card["target"]
    sampling = card["sampling"]
    routed = card["ideal_routing"]
    card = {
        **card, "sampling": {
            **sampling, "field_points_per_axis": 2 * sampling["field_points_per_axis"] - 1,
        },
    }
    footprint = {**card, "exit_pupil_sigma_mm": routed["exit_pupil_sigma_mm"],
                 "replica_pitch_xy_mm": routed["replica_pitch_xy_mm"]}
    architecture = {"grating": card["thin_grating"], "sectors": routed["field_centers_deg"],
                    "routed": True}
    width, height = target["eyebox_width_height_mm"]
    fov = target["diagonal_fov_deg"]
    training_step = verification_step_mm * 2

    def sample(step):
        x_axis = np.linspace(-width/2, width/2, round(width/step)+1)
        y_axis = np.linspace(-height/2, height/2, round(height/step)+1)
        x, y = np.meshgrid(x_axis, y_axis)
        copies = pupil_copy_capture(footprint, x, y, True)
        area, uniformity, _ = maps_for_fov(card, architecture, fov, x, y, np.ones_like(x))
        return x_axis, y_axis, copies * area[..., None], uniformity

    _, _, training, _ = sample(training_step)
    weights, optimum = maximize_minimum(training.reshape(-1, 9))
    # Symmetric averaging leaves the max-min bound feasible on this symmetric grid.
    grid = weights.reshape(3, 3)
    weights = (grid + grid[::-1] + grid[:, ::-1] + grid[::-1, ::-1]).ravel() / 4
    x, y, verification, uniformity = sample(verification_step_mm)
    equal_power = verification.mean(axis=-1)
    balanced_power = verification @ weights
    floor = card["acceptance"]["min_incident_to_pupil_power_fraction"]
    uniformity_floor = card["acceptance"]["min_field_uniformity_fraction"]
    metrics = {"target": target, "acceptance": card["acceptance"],
               "routed_zones": routed, "training_step_mm": training_step,
               "verification_step_mm": verification_step_mm,
               "training_grid_optimum": optimum, "replica_weights": weights.reshape(3, 3).tolist(),
               "field_samples_per_axis": card["sampling"]["field_points_per_axis"],
               "assumed_lossless_zone_routing": True,
               "minimum_across_field_uniformity": float(uniformity.min()),
               "alternatives": {}}
    for name, power in (("equal", equal_power), ("rebalanced", balanced_power)):
        passing = (power >= floor) & (uniformity >= uniformity_floor)
        weakest = np.unravel_index(power.argmin(), power.shape)
        metrics["alternatives"][name] = {
            "minimum_power_fraction": float(power.min()),
            "mean_worst_field_power_fraction": float(power.mean()),
            "passing_fraction": float(passing.mean()),
            "full_target_passes": bool(passing.all()),
            "weakest_pupil_xy_mm": [float(x[weakest[1]]), float(y[weakest[0]])],
        }
    return metrics, x, y, equal_power, balanced_power


def plot(path, summary, x, y, equal, balanced):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    floor = summary["acceptance"]["min_incident_to_pupil_power_fraction"]
    limits = (min(equal.min(), balanced.min()), max(equal.max(), balanced.max()))
    for axis, power, label in zip(axes[:2], (equal, balanced), ("Equal power", "Rebalanced power")):
        heat = axis.pcolormesh(x, y, power * 100, cmap="viridis", shading="nearest",
                               vmin=limits[0]*100, vmax=limits[1]*100)
        if power.min() < floor < power.max():
            axis.contour(x, y, power, [floor], colors="white", linewidths=1)
        axis.set(title=f"{label}\nWorst point {power.min():.2%}",
                 xlabel="Pupil x (mm)", ylabel="Pupil y (mm)", aspect="equal",
                 xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
    fig.colorbar(heat, ax=axes[:2], label="Worst field-point power (%)", shrink=.82)
    weights = np.asarray(summary["replica_weights"])
    axes[2].imshow(weights, origin="lower", cmap="Blues", vmin=0, vmax=.25)
    for (row, col), value in np.ndenumerate(weights):
        axes[2].text(col, row, f"{value:.1%}", ha="center", va="center")
    axes[2].set(title="Rebalanced share by copy", xticks=[], yticks=[])
    fov = summary["target"]["diagonal_fov_deg"]
    fig.suptitle(f"Pupil power allocation · {fov:g}° green-light field", fontsize=14)
    fig.savefig(path, dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        card = json.loads(args.card.read_text())
        summary, x, y, equal, balanced = evaluate(card)
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".pupil-rebalance-", dir=args.out) as tmp:
            scratch = Path(tmp)
            result = scratch / "results"
            result.mkdir()
            (result / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            write_csv(result / "pupil-map.csv",
                      ("pupil_x_mm", "pupil_y_mm", "equal_power_fraction", "rebalanced_power_fraction"),
                      ((float(xj), float(yi), equal[i, j], balanced[i, j])
                       for i, yi in enumerate(y) for j, xj in enumerate(x)))
            plot(result / "power-allocation.png", summary, x, y, equal, balanced)
            manifest = {"schema_version": 1, "stage": "optics", "artifact_kind": "pupil_power_rebalance",
                        "experiment": card,
                        "files": ["summary.json", "pupil-map.csv", "power-allocation.png"]}
            (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            destination = args.out / scratch.name.removeprefix(".")
            result.rename(destination)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
