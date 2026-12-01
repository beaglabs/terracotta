"""Evaluate a ceiling projector, passive grating, and addressed shutters."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import ncx2

from workspaces.benchmark.film_twin import (
    Settings, design_phase, image_intensity, pupil_grid, target_image,
)


def pose_coupling(card, wearer, x, pitch, aim_x, sigma_mm, angles, efficiency,
                  nominal_incidence, grating_offset):
    ceiling = card["ceiling"]
    drop = ceiling["height_m"] - wearer["height_m"]

    def ray_angle(position):
        return math.degrees(math.atan2(position - ceiling["x_m"], drop))

    # Each flat film has a calibrated neutral orientation for its reference seat.
    incidence = nominal_incidence + ray_angle(x) - ray_angle(wearer["x_m"]) - pitch
    if not angles[0] <= incidence <= angles[-1]:
        return {"incidence_deg": incidence, "exit_angle_deg": None, "pupil_fraction": None}

    order_angle = math.asin(math.sin(math.radians(incidence)) - grating_offset)
    shift_mm = card["eye"]["film_to_pupil_mm"] * math.tan(order_angle)
    pupil_radius = card["eye"]["pupil_diameter_mm"] / 2
    displacement = (x - aim_x) * 1000 - shift_mm
    # Integrate a translated, circular Gaussian over the model pupil.
    capture = ncx2.cdf((pupil_radius / sigma_mm)**2, 2, (displacement / sigma_mm)**2)
    return {
        "incidence_deg": incidence,
        "exit_angle_deg": math.degrees(order_angle),
        "pupil_fraction": float(capture * np.interp(incidence, angles, efficiency)),
    }


def timing(card, addressed):
    slots = card["ceiling"]["hologram_slots_hz"]
    if not addressed:
        return slots / 2, .5, .5
    shutter = card["shutter"]
    guards = shutter["total_guard_ms"] * slots / 1000
    closed = shutter["closed_transmission"]
    opened = shutter["open_transmission"]
    if not 0 <= closed <= opened <= 1 or not 0 <= guards < 1:
        raise ValueError("shutter transmission or guard interval is out of range")
    return slots / 2, ((1 - guards) * opened + guards * closed) / 2, closed / 2


def holograms(card):
    settings = Settings(**card["holograms"], pupil_mm=card["eye"]["pupil_diameter_mm"])
    _, _, pupil = pupil_grid(settings)
    left = np.flip(target_image(settings.grid), axis=1)
    right = target_image(settings.grid)
    frames = []
    phases = []
    for target in (left, right):
        phase = design_phase(target, pupil, settings)
        image = image_intensity(pupil, phase)
        frames.append(image / image.sum())
        phases.append(phase)
    return np.array([left, right]), np.array(phases), np.array(frames)


def simulate(card, angles, efficiency, nominal, offset):
    targets, phases, frames = holograms(card)
    wearers = card["wearers"]
    sites = [wearer["x_m"] for wearer in wearers]
    if len(sites) != 2 or len({wearer["id"] for wearer in wearers}) != 2:
        raise ValueError("the simulation requires two wearers with distinct IDs")
    if card["ceiling"]["hologram_slots_hz"] <= 0 or any(
        wearer["height_m"] >= card["ceiling"]["height_m"] for wearer in wearers
    ):
        raise ValueError("positive slot rate and a ceiling above both wearers are required")
    if min(card["illumination"].values()) <= 0:
        raise ValueError("illumination beam widths must be positive")

    configurations = {}
    detector_images = {}
    for geometry, sigma in card["illumination"].items():
        steered = geometry == "steered_sigma_mm"
        name = "steered" if steered else "shared"
        aims = sites if steered else [float(np.mean(sites))] * 2
        coupling = np.array([
            [pose_coupling(card, wearer, x, 0, aim, sigma, angles, efficiency,
                           nominal, offset)["pupil_fraction"] for aim in aims]
            for wearer, x in zip(wearers, sites)
        ])
        for addressed in (False, True):
            key = f"{name}_{'addressed' if addressed else 'ungated'}"
            refresh, on_gate, off_gate = timing(card, addressed)
            by_viewer = {}
            maps = []
            for index, wearer in enumerate(wearers):
                desired = float(coupling[index, index] * on_gate)
                other = float(coupling[index, 1-index] * off_gate)
                by_viewer[wearer["id"]] = {
                    "intended_power_fraction": desired,
                    "wrong_frame_power_fraction": other,
                    "wrong_to_intended_ratio": other / desired if desired else None,
                }
                maps.append(desired * frames[index] + other * frames[1-index])
            configurations[key] = {"frames_per_viewer_hz": refresh, "viewers": by_viewer}
            detector_images[key] = maps

    sweep = card["sweep"]
    pitch = np.linspace(-sweep["pitch_span_deg"], sweep["pitch_span_deg"],
                        round(2 * sweep["pitch_span_deg"] / sweep["pitch_step_deg"]) + 1)
    move = np.linspace(-sweep["translation_span_m"], sweep["translation_span_m"],
                       round(2 * sweep["translation_span_m"] / sweep["translation_step_m"]) + 1)
    rows = []
    for wearer in wearers:
        for delta in move:
            x = wearer["x_m"] + delta
            for angle in pitch:
                retained = pose_coupling(card, wearer, x, angle, x,
                                         card["illumination"]["steered_sigma_mm"],
                                         angles, efficiency, nominal, offset)
                rows.append({"viewer": wearer["id"], "translation_m": float(delta),
                             "pitch_deg": float(angle), **retained})
    return configurations, rows, {
        "targets": targets, "projector_phase_rad": phases, "ideal_focal_intensity": frames,
        **detector_images,
    }


def load_response(directory):
    manifest_path = directory / "manifest.json"
    summary_path = directory / "summary.json"
    sweep_path = directory / "angular-sweep.csv"
    manifest = json.loads(manifest_path.read_text())
    summary = json.loads(summary_path.read_text())
    if manifest["artifact_kind"] != "flat_grating_sweep" or summary["target_order"] != -1:
        raise ValueError("expected a flat-grating response for transmitted order −1")
    with sweep_path.open() as stream:
        rows = list(csv.DictReader(stream))
    angles = np.array([float(row["angle_deg"]) for row in rows])
    efficiency = np.array([float(row["target_transmission"]) for row in rows])
    if (len(angles) < 2 or not np.all(np.diff(angles) > 0)
            or not np.all((efficiency >= 0) & (efficiency <= 1))):
        raise ValueError("invalid flat-grating response table")
    wavelength_um = manifest["experiment"]["geometry"]["wavelength_nm"] / 1000
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (manifest_path, summary_path, sweep_path)}
    return angles, efficiency, summary["nominal"]["angle_deg"], (
        wavelength_um / summary["projected_period_um"]), hashes


def plot(path, report, rows, maps):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 7), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    viewer = report["settings"]["wearers"][0]["id"]
    data = [row for row in rows if row["viewer"] == viewer]
    x = sorted({row["translation_m"] for row in data})
    pitch = sorted({row["pitch_deg"] for row in data})
    z = np.array([np.nan if row["pupil_fraction"] is None else row["pupil_fraction"]
                  for row in data]).reshape(len(x), len(pitch)).T
    z = z / np.nanmax(z)
    image = axes[0, 0].pcolormesh(x, pitch, z, shading="nearest", cmap="viridis")
    axes[0, 0].set(title=f"Wearer {viewer} · steered pose coverage",
                   xlabel="Horizontal movement (m)", ylabel="Head pitch (°)")
    figure.colorbar(image, ax=axes[0, 0], label="Fraction of best pupil power")

    names = ("steered_ungated", "steered_addressed", "shared_ungated", "shared_addressed")
    labels = ("Steered", "Steered + shutter", "Shared", "Shared + shutter")
    powers = [report["scenarios"][name]["viewers"][viewer] for name in names]
    index = np.arange(len(names))
    intended = np.array([row["intended_power_fraction"] for row in powers]) * 1e6
    wrong = np.array([row["wrong_frame_power_fraction"] for row in powers]) * 1e6
    axes[0, 1].scatter(intended, index - .12, label="Intended", color="#317b70")
    visible = wrong >= .001
    axes[0, 1].scatter(wrong[visible], index[visible] + .12,
                       label="Wrong frame", color="#cb793a")
    axes[0, 1].set_yticks(index, labels)
    axes[0, 1].invert_yaxis()
    axes[0, 1].set(xlabel="Pupil power per million units of emitter power",
                  xscale="log", title="Pupil power · values below 0.001 omitted")
    axes[0, 1].grid(axis="x", alpha=.2)
    axes[0, 1].legend()

    # Shared intensity scale preserves the shutter's brightness penalty.
    peak = np.max(maps["shared_ungated"][0])
    for axis, name, label in zip(axes[1], names[2:], labels[2:]):
        axis.imshow(maps[name][0], vmin=0, vmax=peak, cmap="magma", origin="lower")
        axis.set_title(f"{label} · wearer {viewer}")
        axis.set_axis_off()

    figure.suptitle("Ceiling holograms · two viewers and one emitter")
    figure.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        card = json.loads(args.card.read_text())
        angles, efficiency, nominal, offset, hashes = load_response(args.response)
        scenarios, rows, maps = simulate(card, angles, efficiency, nominal, offset)
        report = {"settings": card, "scenarios": scenarios,
                  "pose_samples_evaluated": sum(row["pupil_fraction"] is not None for row in rows),
                  "pose_samples_total": len(rows)}
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".ceiling-hybrid-", dir=args.out) as tmp:
            scratch = Path(tmp)
            result = scratch / "results"
            result.mkdir()
            (result / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            with (result / "pose-sweep.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            np.savez_compressed(result / "hologram-maps.npz", **maps)
            plot(result / "ceiling-hybrid.png", report, rows, maps)
            manifest = {
                "schema_version": 1, "stage": "optics", "artifact_kind": "ceiling_hybrid",
                "experiment": card, "flat_grating_response_sha256": hashes,
                "files": ["summary.json", "pose-sweep.csv", "hologram-maps.npz", "ceiling-hybrid.png"],
            }
            (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            destination = args.out / scratch.name.removeprefix(".")
            result.rename(destination)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
