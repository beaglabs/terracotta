"""Propagate a complex Bayfol diffraction order through curved eyewear."""

import argparse
import csv
import json
import hashlib
from pathlib import Path
import tempfile

import numpy as np
from scipy.fft import fft2, fftfreq, ifft2, fftshift, ifftshift

from workspaces.benchmark.film_twin import Settings, design_phase, target_image


def angular_spectrum(field, pitch_m, wavelength_m, distance_m):
    """Free-space propagation on a sampled plane with the axial piston removed."""
    spatial = fftfreq(field.shape[0], pitch_m)
    squared = spatial[:, None]**2 + spatial[None, :]**2
    scale = (2 * np.pi / wavelength_m) * distance_m
    # Use the rationalized square-root difference to preserve small phases.
    q = np.sqrt(1 - squared * wavelength_m**2 + 0j)
    phase = -scale * squared * wavelength_m**2 / (q + 1)
    if distance_m < 0 and np.any(q.imag > 0):
        raise ValueError("back-propagation grid must contain only propagating modes")
    return ifft2(fft2(field, norm="ortho") * np.exp(1j * phase), norm="ortho")


def surface_geometry(x, y, radius_m, incidence_rad):
    """Return incidence angles and geometric phase path on a spherical cap."""
    if np.isinf(radius_m):
        return np.full_like(x, np.degrees(incidence_rad)), np.zeros_like(x)
    rho_squared = x**2 + y**2
    axial = np.sqrt(radius_m**2 - rho_squared)
    sag = rho_squared / (radius_m + axial)
    cosine = (-x * np.sin(incidence_rad) + axial * np.cos(incidence_rad)) / radius_m
    angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    # Preserve the grating's surface period along x after conformal bending.
    slice_radius = np.sqrt(radius_m**2 - y**2)
    arc = slice_radius * np.arcsin(x / slice_radius)
    path = (np.cos(incidence_rad) - 1) * sag + np.sin(incidence_rad) * (x - arc)
    return angle, path


def prescription_path(x, y, sphere, cylinder, axis_deg):
    """Thin-lens wavefront with cylinder power perpendicular to its axis."""
    axis = np.radians(axis_deg)
    perpendicular = -x * np.sin(axis) + y * np.cos(axis)
    return -.5 * (sphere * (x**2 + y**2) + cylinder * perpendicular**2)


def load_response(directory):
    manifest_path = directory / "manifest.json"
    order_path = directory / "order-powers.csv"
    manifest = json.loads(manifest_path.read_text())
    geometry = manifest["experiment"]["geometry"]
    if manifest["artifact_kind"] != "flat_grating_sweep" or (
        geometry["polarization"], geometry["target_exit_angle_deg"]
    ) != ("s", 0):
        raise ValueError("Expected a normal-exit, s-polarized flat grating")
    with order_path.open(newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["order"] == "-1"]
    angles = np.array([float(row["angle_deg"]) for row in rows])
    amplitude = np.array([complex(float(row["transmitted_e_real"]),
                                  float(row["transmitted_e_imag"])) for row in rows])
    efficiency = np.array([float(row["transmitted_fraction"]) for row in rows])
    if (len(rows) < 2 or not np.all(np.diff(angles) > 0)
            or not np.all(np.isfinite(amplitude))
            or not np.all((efficiency >= 0) & (efficiency <= 1))):
        raise ValueError("Invalid order response")
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (manifest_path, order_path)}
    return angles, efficiency, np.unwrap(np.angle(amplitude)), geometry, hashes


def metrics(retina, detector, target, launch_power):
    intensity = abs(retina)**2
    target_power = float(intensity[target].sum())
    total = float(intensity.sum())
    return {
        "pupil_power_fraction": float(np.sum(abs(detector)**2) / launch_power),
        "incident_to_target_fraction": target_power / launch_power,
        "target_fraction_of_retinal_power": target_power / total if total else None,
    }


def retinal_field(pupil_field):
    return fftshift(fft2(ifftshift(pupil_field), norm="ortho"))


def hcipy_retinal_check(field, pitch_m, wavelength_m, focal_m):
    import hcipy

    n = field.shape[0]
    pupil = hcipy.make_uniform_grid([n, n], n * pitch_m, has_center=True)
    focal = hcipy.make_uniform_grid([n, n], wavelength_m * focal_m / pitch_m,
                                    has_center=True)
    wavefront = hcipy.Wavefront(hcipy.Field(field.ravel(), pupil), wavelength_m)
    psf = hcipy.FraunhoferPropagator(pupil, focal, focal_m)(wavefront).intensity
    return np.asarray(psf).reshape(field.shape)


def simulate(card, response, cross_check=False):
    angles, efficiency, response_phase, geometry, _ = response
    grid = card["grid"]
    if not isinstance(grid, int) or grid < 64 or grid % 2 or grid > 512:
        raise ValueError("use an even grid from 64 to 512")
    wavelength = geometry["wavelength_nm"] * 1e-9
    incidence = np.radians(geometry["incident_angle_deg"])
    pitch = card["window_mm"] * 1e-3 / grid
    distance = card["lens_to_pupil_mm"] * 1e-3
    radius = card["front_radius_mm"] * 1e-3
    if not 0 < np.sqrt(2) * grid * pitch / 2 < radius or distance <= 0:
        raise ValueError("curvature radius must exceed the sampling window and gap must be positive")
    axis = (np.arange(grid) - grid // 2) * pitch
    x, y = np.meshgrid(axis, axis)
    square_radius = x*x + y*y
    pupil = square_radius <= (card["pupil_diameter_mm"] * .5e-3)**2
    illuminated = square_radius <= (card["illuminated_diameter_mm"] * .5e-3)**2
    if not np.any(pupil) or not np.any(illuminated):
        raise ValueError("pupil and illuminated aperture must contain grid samples")

    target = target_image(grid)
    phase = design_phase(target, pupil, Settings(grid=grid, iterations=card["iterations"],
                                                seed=card["seed"]))
    desired_pupil = pupil * np.exp(1j * phase)
    launch = illuminated * angular_spectrum(desired_pupil, pitch, wavelength, -distance)
    launch_power = float(np.sum(abs(launch)**2))
    prescription = prescription_path(x, y, card["sphere_diopters"],
                                     card["cylinder_diopters"], card["cylinder_axis_deg"])
    report, checks = {}, {}
    maps = {"target": target, "launch_phase_rad": np.angle(launch)}
    for label, surface_radius, lens_path, calibrated in (
        ("flat_plano", np.inf, np.zeros_like(x), False),
        ("flat_prescription", np.inf, prescription, False),
        ("curved_prescription", radius, prescription, False),
        ("curved_phase_compensated", radius, prescription, True),
    ):
        local_incidence, geometric_path = surface_geometry(x, y, surface_radius, incidence)
        valid = (local_incidence >= angles[0]) & (local_incidence <= angles[-1])
        if not np.all(valid[illuminated]):
            raise ValueError("illuminated lens exceeds measured angle table; extend the flat sweep")
        local_efficiency = np.interp(local_incidence, angles, efficiency)
        material_phase = np.interp(local_incidence, angles, response_phase)
        residual_phase = material_phase + (2 * np.pi / wavelength) * (geometric_path + lens_path)
        applied_phase = np.exp(1j * residual_phase) if not calibrated else 1
        field = launch * np.sqrt(local_efficiency) * applied_phase
        at_pupil = pupil * angular_spectrum(field, pitch, wavelength, distance)
        retina = retinal_field(at_pupil)
        if cross_check:
            direct = abs(retina)**2
            independent = hcipy_retinal_check(
                at_pupil, pitch, wavelength, card["eye_focal_length_mm"] * 1e-3
            )
            checks[label] = float(np.sum(abs(
                direct / direct.sum() - independent / independent.sum()
            )))
            if checks[label] > 1e-9:
                raise ValueError(f"HCIPy and SciPy disagree for {label}")
        report[label] = {
            **metrics(retina, at_pupil, target, launch_power),
            "local_incidence_min_deg": float(local_incidence[illuminated].min()),
            "local_incidence_max_deg": float(local_incidence[illuminated].max()),
            "power_balance_error": abs(float(np.sum(abs(retina)**2 - abs(at_pupil)**2))) / launch_power,
        }
        maps[label] = abs(retina)**2 / launch_power
        if label == "curved_prescription":
            maps["local_incidence_deg"] = np.where(illuminated, local_incidence, np.nan)
            maps["local_diffraction_efficiency"] = np.where(illuminated, local_efficiency, np.nan)
            maps["phase_compensation_rad"] = np.where(illuminated, np.angle(np.exp(-1j*residual_phase)),
                                                      np.nan)
            maps["uncompensated_pupil_field"] = at_pupil
    return {
        "cases": report,
        "wavelength_nm": geometry["wavelength_nm"],
        "hcipy_normalized_retinal_intensity_l1_error": checks,
        "retinal_sample_pitch_um": wavelength * card["eye_focal_length_mm"] * 1000 / (grid * pitch),
    }, maps


def plot(path, report, maps):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 7), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)
    focal_pitch = report["retinal_sample_pitch_um"]
    n = maps["target"].shape[0]
    extent = (-(n // 2 + .5) * focal_pitch, (n // 2 - .5) * focal_pitch) * 2
    axes[0, 0].imshow(maps["target"], cmap="gray", origin="lower", extent=extent)
    axes[0, 0].set_title("Retinal target")
    response = axes[0, 1].imshow(maps["local_incidence_deg"], origin="lower", cmap="viridis")
    axes[0, 1].set_title("Incidence across curved film")
    axes[0, 1].set_axis_off()
    figure.colorbar(response, ax=axes[0, 1], label="Degrees", shrink=.8)
    plots = [axes[0, 2], *axes[1]]
    peak = maps["flat_plano"].max()
    for axis, label, (key, row) in zip(
        plots, ("Flat plano", "Flat prescription", "Curved prescription", "Curved compensated"),
        report["cases"].items(),
    ):
        log = 10 * np.log10(np.maximum(maps[key] / peak, 1e-8))
        heatmap = axis.imshow(log, origin="lower", extent=extent, cmap="magma", vmin=-35, vmax=0)
        axis.set_title(f"{label}\n{row['incident_to_target_fraction']:.1%} of launch power in target")
    figure.colorbar(heatmap, ax=plots, label="dB relative to flat peak", shrink=.8)
    for axis in [axes[0, 0], *plots]:
        axis.set_xlabel("Retinal x (µm)")
    axes[0, 0].set_ylabel("Retinal y (µm)")
    axes[1, 0].set_ylabel("Retinal y (µm)")
    figure.savefig(path, dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("card", "response", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--cross-check-hcipy", action="store_true")
    args = parser.parse_args()

    try:
        card = json.loads(args.card.read_text())
        response = load_response(args.response)
        report, maps = simulate(card, response, args.cross_check_hcipy)
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".curved-bayfol-", dir=args.out) as tmp:
            scratch = Path(tmp)
            result = scratch / "results"
            result.mkdir()
            (result / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            np.savez_compressed(result / "fields.npz", **maps)
            plot(result / "retinal-comparison.png", report, maps)
            manifest = {
                "schema_version": 1, "stage": "optics", "artifact_kind": "curved_bayfol",
                "experiment": card, "flat_grating_response_sha256": response[-1],
                "files": ["summary.json", "fields.npz", "retinal-comparison.png"],
            }
            (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            destination = args.out / scratch.name.removeprefix(".")
            result.rename(destination)
    except (ImportError, OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
