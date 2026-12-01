"""Compare written liquid photopolymer coatings with dispersed silica blends."""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from workspaces.optics.opal_mixture import full_coupon_transmission
from workspaces.optics.silica_opal import silica_index, spectrum
from workspaces.s4.flat_grating import angular_bandwidth, grating_vector
from workspaces.s4.te_reference import solve_te


def cured_grating(initial_thickness_um, kx, kz, shrinkage, compensate):
    if not 0 <= shrinkage < 1:
        raise ValueError("fractional shrinkage must be between zero and one")
    scale = 1 - shrinkage
    written_kz = kz * scale if compensate else kz
    return initial_thickness_um * scale, kx, written_kz / scale


def rayleigh_loss(wavelength_nm, thickness_um, diameter_nm, fraction, host_index):
    radius_nm = diameter_nm / 2
    wave_number = 2 * np.pi * host_index / wavelength_nm
    relative_eps = (silica_index(wavelength_nm) / host_index)**2
    optical_depth = (2 * fraction * wave_number**4 * radius_nm**3
                     * ((relative_eps - 1) / (relative_eps + 2))**2 * thickness_um * 1000)
    return -np.expm1(-optical_depth)


def clarity(card, fraction, thickness):
    wavelengths = np.arange(380., 781.)
    host = card["plain_host_index"]
    lens = card["geometry"]["lens_index"]
    # A laterally uniform, index-mixed layer gives a baseline for see-through.
    reflection, transmission = spectrum(wavelengths, 0, thickness * 1000,
                                        [fraction], host, lens, 1)
    scatter = rayleigh_loss(wavelengths, thickness, card["silica_diameter_nm"], fraction, host)
    see_through = full_coupon_transmission(reflection, transmission, 0, lens) * (1 - scatter)
    return {
        "uniform_visible_mean_ballistic_transmission": float(see_through.mean()),
        "uniform_visible_min_ballistic_transmission": float(see_through.min()),
        "isolated_particle_scatter_at_532_nm": float(
            scatter[np.flatnonzero(wavelengths == 532).item()]),
    }


def run_curve(card, formulation, thickness, modulation, angles, compensate, *, refine=False):
    geom, settings = card["geometry"], card["screen"]
    nominal = geom["incident_angle_deg"]
    wavelength_um = geom["wavelength_nm"] / 1000
    fraction = formulation["silica_volume_fraction"]
    host = card["plain_host_index"]
    index = math.sqrt((1 - fraction) * host**2 + fraction * silica_index(geom["wavelength_nm"])**2)
    kx, kz = grating_vector(wavelength_um, index, nominal, geom["target_exit_angle_deg"])
    dry, kx, kz = cured_grating(thickness, kx, kz, formulation["thickness_shrinkage"], compensate)
    lens = geom["lens_index"]
    material = {"photopolymer_thickness_um": dry, "photopolymer_index": index,
                "index_modulation": modulation, "substrate_index": lens,
                "substrate_thickness_um": 0}
    _, trace = solve_te(
        material, geom, {"orders": settings["orders"] + (4 if refine else 0),
                         "depth_slices": settings["depth_slices"] * (2 if refine else 1)},
        angles, kx, kz, exit_index=lens,
    )
    residual = max(abs(row["total_transmission"] + row["total_reflection"] - 1) for row in trace)
    if not math.isfinite(residual) or residual > 1e-8:
        raise ValueError(f"TE power balance failed for {formulation['id']}")
    peak = max(range(len(trace)), key=lambda i: trace[i]["target_transmission"])
    nominal_row = trace[angles.index(nominal)]
    peak_incidence = trace[peak]["angle_deg"]
    # Conserve tangential momentum to report where the peak ray lands.
    sine = (math.sin(math.radians(peak_incidence)) + kx * wavelength_um / (2 * math.pi)) / lens
    return {
        "formulation": formulation["id"],
        "recording_mode": "precompensated" if compensate else "uncompensated",
        "initial_thickness_um": thickness, "cured_thickness_um": dry,
        "silica_volume_fraction": fraction, "index_modulation": modulation,
        "nominal_power": nominal_row["target_transmission"],
        "peak_power": trace[peak]["target_transmission"],
        "peak_incidence_deg": peak_incidence,
        "peak_shift_deg": peak_incidence - nominal,
        "exit_at_peak_in_lens_deg": math.degrees(math.asin(sine)),
        "angular_fwhm_deg": angular_bandwidth(trace, peak),
        "minimum_order_power_within_angle_window": min(
            row["target_transmission"] for row in trace
            if abs(row["angle_deg"] - nominal) <= settings["robust_window_deg"]
        ),
        "max_energy_residual": residual,
    }, trace


def screen(card):
    geom, settings = card["geometry"], card["screen"]
    nominal = geom["incident_angle_deg"]
    angles = np.linspace(settings["angle_min_deg"], settings["angle_max_deg"],
                         round((settings["angle_max_deg"] - settings["angle_min_deg"]) /
                               settings["angle_step_deg"]) + 1).tolist()
    if nominal not in angles:
        raise ValueError("nominal incidence must be a sweep point")

    variants, traces, summary = [], [], {}
    for formulation in card["formulations"]:
        reference = {}
        for thickness, modulation, compensate in product(
            settings["initial_thickness_um"], settings["recorded_index_modulation"],
            (False, True),
        ):
            row, trace = run_curve(card, formulation, thickness, modulation, angles, compensate)
            variants.append(row)
            traces.extend((row["formulation"], row["recording_mode"], thickness, modulation,
                           point["angle_deg"], point["target_transmission"]) for point in trace)
            if (thickness, modulation) == (settings["reference_initial_thickness_um"],
                                           settings["reference_index_modulation"]):
                finer, _ = run_curve(card, formulation, thickness, modulation,
                                     angles, compensate, refine=True)
                delta = abs(finer["nominal_power"] - row["nominal_power"])
                if delta > .01:
                    raise ValueError(f"nominal resolution check failed for {formulation['id']}")
                reference[row["recording_mode"]] = {**row, "nominal_refinement_delta": delta}

        options = [row for row in variants if row["formulation"] == formulation["id"]
                   and row["recording_mode"] == "precompensated"]
        robust = max(options, key=lambda row: row["minimum_order_power_within_angle_window"])
        robust_fine, _ = run_curve(card, formulation, robust["initial_thickness_um"],
                                   robust["index_modulation"], angles, True, refine=True)
        robust_delta = abs(robust_fine["minimum_order_power_within_angle_window"] -
                           robust["minimum_order_power_within_angle_window"])
        if robust_delta > .01:
            raise ValueError(f"angular-window resolution check failed for {formulation['id']}")
        summary[formulation["id"]] = {
            "scenario": formulation, "reference": reference,
            "best_angular_window_case": {**robust, "minimum_power_refinement_delta": robust_delta},
            "clarity_estimate": clarity(card, formulation["silica_volume_fraction"],
                                        reference["uncompensated"]["cured_thickness_um"]),
        }
    return {"settings": card, "formulations": summary, "variants_tested": len(variants)}, variants, traces


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def plot(path, summary, traces):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    settings = summary["settings"]["screen"]
    reference = (settings["reference_initial_thickness_um"], settings["reference_index_modulation"])
    colors = ("#363945", "#698859", "#22607e", "#915637")
    for ax, mode in zip(axes, ("uncompensated", "precompensated")):
        for color, (id_, data) in zip(colors, summary["formulations"].items()):
            selected = [(angle, power) for family, recorded, t, n, angle, power in traces
                        if (family, recorded, t, n) == (id_, mode, *reference)]
            x, y = np.array(selected).T
            ax.plot(x, y*100, color=color,
                    label=f"{data['scenario']['silica_volume_fraction']:.0%} silica")
        nominal = summary["settings"]["geometry"]["incident_angle_deg"]
        ax.axvline(nominal, color="#555", ls=":", lw=1)
        ax.set(title=mode.capitalize(), xlabel="Incidence in air (°)", ylim=(0, 100))
        ax.grid(alpha=.2)
        ax.legend()
    axes[0].set_ylabel("Power in designed diffraction order (%)")
    fig.suptitle(f"Liquid photopolymer blends · {reference[0]} µm before cure · Δn {reference[1]:.3f}")
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        card = json.loads(args.card.read_text())
        summary, variants, traces = screen(card)
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".photopolymer-blends-", dir=args.out) as tmp:
            scratch = Path(tmp)
            result = scratch / "results"
            result.mkdir()
            (result / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            write_csv(result / "variants.csv", list(variants[0]), (row.values() for row in variants))
            write_csv(result / "angular.csv", ("formulation", "recording_mode", "initial_thickness_um",
                                                "index_modulation", "incidence_deg", "order_power"), traces)
            plot(result / "blend-comparison.png", summary, traces)
            manifest = {"schema_version": 1, "stage": "optics",
                        "artifact_kind": "photopolymer_blend_screen", "experiment": card,
                        "files": ["summary.json", "variants.csv", "angular.csv", "blend-comparison.png"]}
            (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            destination = args.out / scratch.name.removeprefix(".")
            result.rename(destination)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
