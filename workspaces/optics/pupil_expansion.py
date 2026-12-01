"""Screen the green field of view and eyebox jointly for a recorded coating."""

import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import ncx2

from workspaces.optics.liquid_screen import fresnel_power
from workspaces.s4.flat_grating import angular_bandwidth, grating_vector
from workspaces.s4.te_reference import solve_te


def direction_slopes(diagonal_deg, aspect_xy, samples):
    normalized = np.asarray(aspect_xy) / np.linalg.norm(aspect_xy)
    half_span = np.tan(np.radians(diagonal_deg / 2)) * normalized
    coordinates = np.linspace(-1, 1, samples)
    x, y = np.meshgrid(coordinates * half_span[0], coordinates * half_span[1])
    return x.ravel(), y.ravel()


def grating_response(card, grating, slopes_x, slopes_y, sectors, *, routed=False):
    """Two-wave diffraction envelope for the incident and intended output modes."""
    source = np.sin(np.radians(card["incident_angle_deg"]))
    index = card["coating_index"]
    norm = np.sqrt(1 + slopes_x**2 + slopes_y**2)
    ux_out, uy = slopes_x / norm, slopes_y / norm
    ux_in = ux_out + source
    transverse_in = np.hypot(ux_in, uy)
    accessible = transverse_in <= card["projector_max_incident_sine"]
    z_in = np.sqrt(np.maximum(index**2 - transverse_in**2, 1e-12))
    z_out = np.sqrt(index**2 - ux_out**2 - uy**2)
    wavelength = card["wavelength_nm"] / 1000
    k0 = 2 * np.pi / wavelength
    coupling = np.pi * grating["index_modulation"] * index / (
        wavelength * np.sqrt(z_in * z_out)
    )
    interface = fresnel_power(np.degrees(np.arcsin(np.clip(transverse_in, 0, 1))),
                              card["lens_index"])
    curves = []
    for center in sectors:
        transverse_center = np.sin(np.radians(center))
        kz_center = k0 * (
            np.sqrt(index**2 - transverse_center**2)
            - np.sqrt(index**2 - (source + transverse_center)**2)
        )
        detuning = (k0 * (z_out - z_in) - kz_center) / 2
        rate = np.hypot(detuning, coupling)
        efficiency = (coupling / rate)**2 * np.sin(rate * grating["cured_thickness_um"])**2
        curves.append(np.where(accessible, interface * efficiency, 0))
    # Each ideal addressed zone receives its assigned share of incident power.
    return np.max(curves, axis=0) / (1 if routed else len(sectors))


def pupil_copy_capture(card, x, y, replicas):
    sigma = card["exit_pupil_sigma_mm"]
    pitch_x, pitch_y = card["replica_pitch_xy_mm"]
    positions = (np.arange(3) - 1) if replicas else np.array([0])
    centers_x, centers_y = np.meshgrid(positions * pitch_x, positions * pitch_y)
    noncentrality = ((x[..., None] - centers_x.ravel())**2
                     + (y[..., None] - centers_y.ravel())**2) / sigma**2
    return ncx2.cdf((card["pupil_diameter_mm"] / (2*sigma))**2, 2, noncentrality)


def pupil_capture(card, x, y, replicas):
    capture = pupil_copy_capture(card, x, y, replicas)
    # The captured powers are divided by the number of equal-power copies.
    return capture.mean(axis=-1), 1 - capture.max(axis=-1) / capture.sum(axis=-1)


def maps_for_fov(card, architecture, fov, grid_x, grid_y, capture):
    field_x, field_y = direction_slopes(
        fov, card["target"]["field_aspect_xy"], card["sampling"]["field_points_per_axis"],
    )
    efficiency = grating_response(card, architecture["grating"], field_x, field_y,
                                  architecture["sectors"], routed=architecture.get("routed", False))
    width, height = card["active_coating_width_height_mm"]
    relief = card["eye_relief_mm"]
    margin = card["pupil_diameter_mm"] / 2
    pass_aperture = (
        (abs(grid_x) + relief * abs(field_x).max() <= width/2 - margin)
        & (abs(grid_y) + relief * abs(field_y).max() <= height/2 - margin)
    )
    minimum = capture * efficiency.min() * pass_aperture
    uniformity = pass_aperture * (efficiency.min() / efficiency.max()
                                if efficiency.max() else 0)
    acceptance = card["acceptance"]
    passes = ((minimum >= acceptance["min_incident_to_pupil_power_fraction"])
              & (uniformity >= acceptance["min_field_uniformity_fraction"]))
    return minimum, uniformity, passes


def largest_centered_rectangle(passes, axis):
    best = (0, 0)
    lengths = axis[axis >= 0]
    for x in lengths:
        for y in lengths:
            width, height = float(2*x), float(2*y)
            if width * height <= best[0] * best[1]:
                continue
            subset = passes[np.ix_(abs(axis) <= y, abs(axis) <= x)]
            if subset.all():
                best = (width, height)
    return best


def exact_nominal_check(card):
    grating = card["baseline_grating"]
    lens = card["lens_index"]
    wavelength_um = card["wavelength_nm"] / 1000
    nominal = card["incident_angle_deg"]
    kx, kz = grating_vector(wavelength_um, card["coating_index"], nominal, 0)
    material = {"photopolymer_index": card["coating_index"],
                "photopolymer_thickness_um": grating["cured_thickness_um"],
                "index_modulation": grating["index_modulation"],
                "substrate_thickness_um": 0, "substrate_index": lens}
    _, (row,) = solve_te(material, {"wavelength_nm": card["wavelength_nm"]},
                          {"orders": 15, "depth_slices": 96}, [nominal], kx, kz,
                          exit_index=lens)
    proxy = float(grating_response(card, grating, np.zeros(1), np.zeros(1), [0])[0])
    return {"te_rcwa_nominal_order_power": row["target_transmission"],
            "two_wave_nominal_order_power": proxy,
            "absolute_difference": abs(proxy - row["target_transmission"])}


def simulate(card):
    sample, target = card["sampling"], card["target"]
    span, step = sample["eyebox_half_span_mm"], sample["eyebox_grid_step_mm"]
    axis = np.linspace(-span, span, round(2*span/step)+1)
    x, y = np.meshgrid(axis, axis)
    target_width, target_height = target["eyebox_width_height_mm"]
    box = (abs(x) <= target_width/2) & (abs(y) <= target_height/2)
    target_fov = target["diagonal_fov_deg"]
    dense_card = {**card, "sampling": {
        **sample, "field_points_per_axis": 2 * sample["field_points_per_axis"] - 1,
    }}
    start, stop, fov_step = sample["fov_sweep_deg"]
    fovs = sorted(set(np.arange(start, stop + fov_step/2, fov_step)) | {target_fov})
    architectures = {
        "single_pupil": {"replicas": False, "grating": card["baseline_grating"], "sectors": [0]},
        "nine_pupils": {"replicas": True, "grating": card["baseline_grating"], "sectors": [0]},
        "nine_pupils_thin": {"replicas": True, "grating": card["thin_grating"], "sectors": [0]},
        "nine_pupils_angular_zones": {"replicas": True, "grating": card["thin_grating"],
                                     "sectors": card["angular_sector_field_centers_deg"]},
        "ideal_routed_zones": {"replicas": True, "grating": card["thin_grating"],
                                "sectors": card["ideal_routing"]["field_centers_deg"],
                                "routed": True},
    }
    summaries, maps, fov_rows, angular_rows = {}, {"eyebox_axis_mm": axis}, [], []
    angles = np.linspace(18, 42, 97)
    # For the arrival-angle sweep, the chosen order moves with incidence.
    ux = np.sin(np.radians(angles)) - np.sin(np.radians(card["incident_angle_deg"]))
    slopes = ux / np.sqrt(1 - ux**2)
    for key, architecture in architectures.items():
        routed = architecture.get("routed", False)
        footprint = card if not routed else {
            **card, "exit_pupil_sigma_mm": card["ideal_routing"]["exit_pupil_sigma_mm"],
            "replica_pitch_xy_mm": card["ideal_routing"]["replica_pitch_xy_mm"],
        }
        capture, overlap = pupil_capture(footprint, x, y, architecture["replicas"])
        passing_fovs = []
        for fov in fovs:
            sampling_card = dense_card if fov == target_fov else card
            power, uniformity, passes = maps_for_fov(
                sampling_card, architecture, fov, x, y, capture
            )
            covers_box = bool(passes[box].all())
            fov_rows.append((key, fov, covers_box, float(power[box].min()),
                             float(uniformity[box].min()), float(passes[box].mean())))
            if covers_box:
                passing_fovs.append(fov)
            if fov == target_fov:
                maps[f"{key}_power"] = power
                maps[f"{key}_passes"] = passes
                summaries[key] = {
                    "pupil_copies": 9 if architecture["replicas"] else 1,
                    "angular_zones": architecture["sectors"],
                    "assumed_lossless_angle_routing": routed,
                    "target_pass": covers_box,
                    "target_field_points_per_axis": sampling_card["sampling"]["field_points_per_axis"],
                    "minimum_target_box_power_fraction": float(power[box].min()),
                    "minimum_target_box_uniformity": float(uniformity[box].min()),
                    "target_box_passing_fraction": float(passes[box].mean()),
                    "centered_eyebox_at_target_fov_mm": largest_centered_rectangle(passes, axis),
                    "maximum_overlap_fraction_in_target_box": float(overlap[box].max()),
                }
        response = grating_response(card, architecture["grating"], slopes, np.zeros_like(slopes),
                                    architecture["sectors"], routed=routed)
        angular_rows.extend((key, float(a), float(r)) for a, r in zip(angles, response))
        entries = [{"angle_deg": float(a), "target_transmission": float(r)}
                   for a, r in zip(angles, response)]
        summaries[key].update(
            max_sampled_fov_over_target_eyebox_deg=max(passing_fovs, default=None),
            designed_order_incidence_fwhm_deg=angular_bandwidth(entries, int(np.argmax(response))),
        )
    return {"settings": card, "architectures": summaries, "nominal_diffraction_check": exact_nominal_check(card),
            "status": "green_geometric_and_power_screen"}, maps, fov_rows, angular_rows


def plot(path, summary, maps, fov_rows, angular_rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12, 7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 4)
    card = summary["settings"]
    width, height = card["target"]["eyebox_width_height_mm"]
    fov = card["target"]["diagonal_fov_deg"]
    labels = ("Single pupil", "Nine pupils", "Nine + thinner", "Nine + split zones",
              "Ideal routed zones")
    axis = maps["eyebox_axis_mm"]
    extent = (axis[0], axis[-1], axis[0], axis[-1])
    peak = max(maps[f"{key}_power"].max() for key in summary["architectures"])
    for ax, (key, detail), label in zip(axes.flat, summary["architectures"].items(), labels):
        power = maps[f"{key}_power"]
        image = ax.imshow(100*power, origin="lower", extent=extent, vmin=0, vmax=100*peak,
                          cmap="viridis")
        if maps[f"{key}_passes"].any():
            ax.contour(axis, axis, maps[f"{key}_passes"].astype(float), [.5], colors="white",
                       linewidths=.7)
        ax.plot([-width/2, width/2, width/2, -width/2, -width/2],
                [-height/2, -height/2, height/2, height/2, -height/2], ":", color="#d45526")
        coverage = detail["target_box_passing_fraction"]
        ax.set(title=f"{label}\n{coverage:.0%} of target box passes",
               xlabel="Pupil x (mm)", ylabel="Pupil y (mm)")
    fig.colorbar(image, ax=list(axes.flat)[:5], label="Minimum incident-to-pupil power (%)",
                 shrink=.8)
    for key, label in zip(summary["architectures"], labels):
        fov_points = [(f, fraction) for model, f, _, _, _, fraction in fov_rows if model == key]
        angle_points = [(a, p) for model, a, p in angular_rows if model == key]
        for ax, pairs in zip(axes[1, 1:3], (fov_points, angle_points)):
            x, y = np.array(pairs).T
            ax.plot(x, 100*y, label=label)
    axes[1, 1].set(title="Eyebox coverage vs. field of view", xlabel="Diagonal field of view (°)",
                   ylabel="Passing part of target box (%)", ylim=(-2, 103))
    axes[1, 1].axvline(fov, color="#555", ls=":", lw=1)
    axes[1, 2].set(title="Arrival-angle response", xlabel="Incidence in air (°)",
                   ylabel="Designed-order power (%)", ylim=(0, 100))
    for ax in axes[1, 1:]:
        ax.grid(alpha=.2)
    axes[1, 3].axis("off")
    handles, legend_labels = axes[1, 2].get_legend_handles_labels()
    axes[1, 3].legend(handles, legend_labels, loc="center", fontsize=8)
    fig.suptitle(f"Green-light pupil expansion · {fov}° target and {width} × {height} mm eyebox")
    fig.savefig(path, dpi=145)


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        card = json.loads(args.card.read_text())
        summary, maps, fovs, angles = simulate(card)
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".pupil-expansion-", dir=args.out) as tmp:
            scratch = Path(tmp)
            result = scratch / "results"
            result.mkdir()
            (result / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            np.savez_compressed(result / "maps.npz", **maps)
            write_csv(result / "fov-sweep.csv", ("architecture", "diagonal_fov_deg", "covers_target_box",
                      "min_incident_to_pupil", "min_field_uniformity", "passing_fraction"), fovs)
            write_csv(result / "arrival-angle.csv", ("architecture", "incident_deg", "order_power"),
                      angles)
            plot(result / "coverage.png", summary, maps, fovs, angles)
            files = sorted(item.name for item in result.iterdir())
            manifest = {"schema_version": 1, "stage": "optics",
                        "artifact_kind": "pupil_expansion_screen", "experiment": card,
                        "files": files}
            (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            destination = args.out / scratch.name.removeprefix(".")
            result.rename(destination)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
