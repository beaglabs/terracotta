"""Run first-pass optical models for the seven liquid-coating families."""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from scipy.special import jv

from workspaces.optics.silica_opal import screen as opal_screen
from workspaces.s4.flat_grating import angular_bandwidth, grating_vector
from workspaces.s4.te_reference import solve_te


def fresnel_power(angle_deg, lens_index, polarization="s"):
    tangent = np.sin(np.radians(angle_deg))
    q_air = np.sqrt(1 - tangent**2)
    q_lens = np.sqrt(lens_index**2 - tangent**2)
    if polarization == "p":
        q_lens = q_lens / lens_index**2
    return 1 - ((q_air - q_lens) / (q_air + q_lens))**2


def surface_phase_power(depth, angle, wavelength, index, lens):
    """Scalar sinusoidal thin-screen estimate with a bare-interface loss factor."""
    transverse = np.sin(np.radians(angle))
    phase = (2 * np.pi * depth / wavelength
             * (np.sqrt(index**2 - transverse**2) - np.cos(np.radians(angle))))
    return float(fresnel_power(angle, lens) * jv(1, phase)**2)


def polarization_grating(angle, wavelength, thickness, index, birefringence, lens):
    transverse = np.sin(np.radians(angle))
    retardance = (2 * np.pi * thickness / wavelength
                  * (np.sqrt((index + birefringence)**2 - transverse**2)
                     - np.sqrt(index**2 - transverse**2)))
    converted = np.sin(retardance / 2)**2
    ts, tp = (fresnel_power(angle, lens, polarization) for polarization in ("s", "p"))
    return {"s": float(.5 * ts * converted),
            "matched_circular": float(.5 * (ts + tp) * converted)}


def isotropic_conversion(absorbed, photon_yield, pump_nm, emission_nm, radius_mm, distance_mm):
    emitted = absorbed * photon_yield * pump_nm / emission_nm
    solid_angle_fraction = .5 * (1 - distance_mm / math.hypot(radius_mm, distance_mm))
    return emitted, emitted * solid_angle_fraction


def rcwa(card, cases, angles, *, verify=False):
    coupon, sweep = card["coupon"], card["sweep"]
    substrate = coupon["lens_index"]
    order_count = sweep["verification_orders"] if verify else sweep["orders"]
    wavelength = coupon["wavelength_nm"] / 1000
    nominal = coupon["incident_angle_deg"]
    for case in cases:
        index = case["index"]
        kx, kz = grating_vector(wavelength, index, nominal, coupon["target_exit_angle_deg"])
        if "shrinkage" in case:
            kx /= 1 - case["shrinkage"]
        if "ridge_index" in case:
            kz = 0
        material = {
            "photopolymer_thickness_um": case["dry_thickness_um"],
            "photopolymer_index": index,
            "index_modulation": case.get("modulation", 0),
            "substrate_index": substrate,
            "substrate_thickness_um": 0,
        }
        if "ridge_index" in case:
            material.update(ridge_index=case["ridge_index"], ridge_fill=case["ridge_fill"])
        _, trace = solve_te(
            material, {"wavelength_nm": coupon["wavelength_nm"]},
            {"orders": order_count, "depth_slices":
             sweep["depth_slices"] * (2 if verify else 1)},
            angles, kx, kz, exit_index=substrate,
        )
        shift = abs(kx) * wavelength / (2 * np.pi)
        for row in trace:
            sine = (math.sin(math.radians(row["angle_deg"])) - shift) / substrate
            row["exit_angle_in_lens_deg"] = math.degrees(math.asin(sine))
            row["energy_balance_error"] = abs(row["total_transmission"] + row["total_reflection"] - 1)
            if row["energy_balance_error"] > 1e-8 or not math.isfinite(row["target_transmission"]):
                raise ValueError(f"RCWA energy check failed at {row['angle_deg']}° for {case}: "
                                 f"{row['energy_balance_error']:.3g}")
        yield case, trace


def angle_summary(trace, nominal):
    peak = max(range(len(trace)), key=lambda i: trace[i]["target_transmission"])
    center = next(row for row in trace if row["angle_deg"] == nominal)
    return {"nominal_order_power": center["target_transmission"],
            "nominal_exit_angle_in_lens_deg": center["exit_angle_in_lens_deg"],
            "peak_order_power": trace[peak]["target_transmission"],
            "peak_incidence_deg": trace[peak]["angle_deg"],
            "angular_fwhm_deg": angular_bandwidth(trace, peak)}


def screen(card, opal_card, bayfol):
    coupon, sweep = card["coupon"], card["sweep"]
    nominal, lens = coupon["incident_angle_deg"], coupon["lens_index"]
    wavelength = coupon["wavelength_nm"] / 1000
    half_steps = round(sweep["angle_span_deg"] / sweep["angle_step_deg"])
    angles = [nominal + k * sweep["angle_step_deg"] for k in range(-half_steps, half_steps + 1)]
    summaries, datasets, angular = {}, {}, {}

    opal, opal_rows = opal_screen(opal_card)
    summaries["colloidal_photonic_crystals"] = {
        "model": "axial transfer matrix for synthetic silica opals",
        "steering_power": None,
        "cases": opal["cases"],
        "limitation": "Through-thickness average resolves Bragg reflection, with no lateral steering channel.",
    }
    datasets["opal"] = [("diameter_nm", "void_state", "wavelength_nm",
                         "reflectance", "transmission_into_lens"), opal_rows]

    crystal = card["liquid_crystalline_polymers"]
    lc_rows = []
    for birefringence, thickness, angle in product(
        crystal["birefringence"], crystal["dry_thickness_um"], angles
    ):
        out = polarization_grating(angle, wavelength, thickness, crystal["ordinary_index"],
                                   birefringence, lens)
        lc_rows.append((birefringence, thickness, angle, out["s"], out["matched_circular"]))
    best = max((row for row in lc_rows if row[2] == nominal), key=lambda row: row[3])
    lc_trace = [(angle, s) for bn, d, angle, s, _ in lc_rows if (bn, d) == best[:2]]
    summaries["liquid_crystalline_polymers"] = {
        "model": "thin geometric-phase grating with approximate interface transmission",
        "steering_power": best[3], "matched_circular_steering_power": best[4],
        "birefringence": best[0], "thickness_um": best[1],
    }
    angular["Liquid crystal · s"] = lc_trace
    datasets["liquid-crystal"] = [
        ("birefringence", "thickness_um", "angle_deg", "s_order_power",
         "matched_circular_order_power"), lc_rows,
    ]

    qd = card["quantum_dot_inks"]
    qd_rows = []
    for absorption, yield_ in product(qd["absorbed_pump_fraction"], qd["photon_yield"]):
        emitted, pupil = isotropic_conversion(
            absorption, yield_, qd["pump_nm"], qd["emission_peak_nm"],
            coupon["pupil_diameter_mm"] / 2, coupon["pupil_distance_mm"]
        )
        qd_rows.append((absorption, yield_, emitted, pupil))
    emission_nm = np.arange(450, 651)
    distribution = np.exp(-4 * np.log(2) * ((emission_nm - qd["emission_peak_nm"])
                                             / qd["emission_fwhm_nm"])**2)
    distribution /= distribution.sum()
    best = max(qd_rows, key=lambda row: row[-1])
    summaries["quantum_dot_inks"] = {
        "model": "isotropic fluorescence photon budget in a lossless geometric collection limit",
        "steering_power": None, "max_emitted_power_fraction": best[-2],
        "max_pupil_power_fraction": best[-1], "emission_peak_nm": qd["emission_peak_nm"],
        "limitation": "Omits interfaces, reabsorption, scatter and collection optics. Fluorescence power is not coherent image power.",
    }
    datasets["quantum-dot-budget"] = [
        ("absorbed_fraction", "photon_yield", "emitted_power_fraction", "pupil_power_fraction"),
        qd_rows,
    ]
    datasets["quantum-dot-spectrum"] = [
        ("wavelength_nm", "relative_emitted_power_per_nm"), zip(emission_nm, distribution),
    ]

    gel = card["sol_gel_nanocomposites"]
    gel_cases = [
        {"index": index, "dry_thickness_um": thickness, "modulation": modulation,
         **({"shrinkage": shrinkage} if modulation else {})}
        for index, thickness in product(gel["cured_index"], gel["dry_thickness_um"])
        for modulation, shrinkage in [(0, 0), *((gel["patterned_index_modulation"], s)
                                               for s in gel["linear_cure_shrinkage"])]
    ]
    polymer = card["holographic_photopolymers"]
    volume_cases = [
        {"index": polymer["cured_index"], "dry_thickness_um": thickness,
         "modulation": modulation}
        for thickness, modulation in product(polymer["dry_thickness_um"],
                                             polymer["recorded_index_modulation"])
    ]
    ink = card["dielectric_nanoparticle_inks"]
    ink_cases = [
        {"index": ink["trench_index"], "dry_thickness_um": height,
         "ridge_index": index, "ridge_fill": fill}
        for height, index, fill in product(ink["dry_height_um"], ink["ridge_index"],
                                           ink["ridge_fill_fraction"])
    ]
    for family, label, model, inputs in (
        ("sol_gel_nanocomposites", "Patterned sol-gel",
         "TE RCWA uniform and sinusoidally patterned layers, with lateral cure shrinkage", gel_cases),
        ("holographic_photopolymers", "Volume photopolymer",
         "TE RCWA slanted sinusoidal volume grating", volume_cases),
        ("dielectric_nanoparticle_inks", "Templated dielectric ink",
         "TE RCWA binary relief, assuming the template is retained after drying", ink_cases),
    ):
        cases = list(rcwa(card, inputs, [nominal]))
        acceptable = [(case, trace[0]) for case, trace in cases
                      if abs(trace[0]["exit_angle_in_lens_deg"]) <= 1]
        if not acceptable:
            raise ValueError(f"No variants in {family} reach the nominal ±1° target cone")
        winner, _ = max(acceptable, key=lambda pair: pair[1]["target_transmission"])
        _, trace = next(rcwa(card, [winner], angles))
        _, checked = next(rcwa(card, [winner], [nominal], verify=True))
        detail = angle_summary(trace, nominal)
        delta = abs(checked[0]["target_transmission"] - detail["nominal_order_power"])
        summaries[family] = {
            "model": model, "variants": len(cases), "best_nominal_parameters": winner,
            "steering_power": detail["nominal_order_power"], "angular_response": detail,
            "nominal_resolution_delta": delta,
            "resolution_check": "within_0.02" if delta <= .02 else "refinement_required",
        }
        if family == "sol_gel_nanocomposites":
            summaries[family]["unpatterned_nominal_transmission_range"] = [
                float(value) for value in (
                    min(row[0]["total_transmission"] for case, row in cases if not case["modulation"]),
                    max(row[0]["total_transmission"] for case, row in cases if not case["modulation"]),
                )
            ]
        angular[label] = [(row["angle_deg"], row["target_transmission"]) for row in trace]
        datasets[family] = [
            ("parameters", "incidence_deg", "order_power", "exit_angle_in_lens_deg",
             "total_transmission", "total_reflection", "power_residual"),
            [(json.dumps(case), row["angle_deg"], row["target_transmission"],
              row["exit_angle_in_lens_deg"], row["total_transmission"],
              row["total_reflection"], row["energy_balance_error"])
             for case, results in cases for row in results],
        ]

    photo = card["photoresponsive_polymers"]
    photo_rows = []
    for amplitude, write, decay, hold in product(
        photo["relief_amplitude_nm"], photo["write_time_constants_s"],
        photo["decay_time_constants_s"], photo["hold_checkpoints_s"]
    ):
        depth = amplitude / 1000 * (-math.expm1(-photo["write_duration_s"] / write))
        depth *= math.exp(-hold / decay)
        power = surface_phase_power(depth, nominal, wavelength, photo["cured_index"], lens)
        photo_rows.append((amplitude, write, decay, hold, depth * 1000, power))
    best = max((r for r in photo_rows if r[3] == 0), key=lambda row: row[-1])
    # All decay constants tie at write completion. Use the middle scenario
    # for a retention example, while retaining the full sensitivity sweep.
    middle_decay = photo["decay_time_constants_s"][len(photo["decay_time_constants_s"]) // 2]
    hold_trace = [(hold, power) for a, w, d, hold, _, power in photo_rows
                  if (a, w, d) == (best[0], best[1], middle_decay)]
    angular["Photoresponsive · just written"] = [
        (angle, surface_phase_power(best[-2] / 1000, angle, wavelength, photo["cured_index"], lens))
        for angle in angles
    ]
    summaries["photoresponsive_polymers"] = {
        "model": "first-order write and decay with a scalar sinusoidal relief phase screen",
        "steering_power": best[-1], "assumed_write_duration_s": photo["write_duration_s"],
        "nominal_relief_amplitude_nm": best[0], "write_time_constant_s": best[1],
        "illustrative_decay_time_constant_s": middle_decay, "retention_curve": hold_trace,
    }
    datasets["photoresponsive"] = [
        ("maximum_relief_nm", "write_tau_s", "decay_tau_s", "hold_s",
         "realized_relief_nm", "order_power"), photo_rows,
    ]

    bayfol_geometry = bayfol["geometry"]
    kx, kz = grating_vector(wavelength, bayfol["material"]["photopolymer_index"], nominal,
                            coupon["target_exit_angle_deg"])
    _, reference = solve_te(bayfol["material"], bayfol_geometry, bayfol["sweep"]["fine"],
                             [nominal], kx, kz)
    summary = {
        "settings": card, "families": summaries,
        "controls": {
            "bare_lens_forward_power": float(fresnel_power(nominal, lens)),
            "bare_lens_steering_power": 0,
            "uniform_coating_steering_power": 0,
            "bayfol_nominal_order_power": reference[0]["target_transmission"],
            "bayfol_output_plane": "exit air, after TAC backing",
            "candidate_output_plane": "inside the model lens, after the coating",
        },
    }
    return summary, datasets, angular


def plot(path, summary, angular):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 7), layout="constrained")
    FigureCanvasAgg(figure)
    grid = figure.subplots(2, 2)
    axis = grid[0, 0]
    for label, samples in angular.items():
        x, y = zip(*samples)
        axis.plot(x, np.array(y) * 100, label=label)
    axis.set(title="Steering candidates", xlabel="Incidence in air (°)",
             ylabel="Power in the designed order (%)", ylim=(0, 100))
    axis.legend(fontsize=8)
    axis.grid(alpha=.2)

    axis = grid[0, 1]
    opals = summary["families"]["colloidal_photonic_crystals"]["cases"]
    for state, label in (("dry", "Air-filled"), ("infiltrated", "Liquid-filled")):
        cases = [case for case in opals if case["void_state"] == state]
        axis.plot([case["sphere_diameter_nm"] for case in cases],
                  [100 * case["projector_reflectance"] for case in cases], "o-", label=label)
    axis.set(title="Silica opal at 532 nm", xlabel="Sphere diameter (nm)",
             ylabel="Specular reflectance (%)", ylim=(0, 100))
    axis.legend()
    axis.grid(alpha=.2)

    axis = grid[1, 0]
    qd = summary["families"]["quantum_dot_inks"]
    values = [100 * qd["max_emitted_power_fraction"], 100 * qd["max_pupil_power_fraction"]]
    axis.bar(["Isotropic emission", "Geometric pupil capture"], values, color="#5b7b83")
    axis.set(yscale="log", ylabel="Fraction of pump power (%)", title="Quantum-dot scenario")
    for i, value in enumerate(values):
        axis.annotate(f"{value:.3g}%", (i, value), xytext=(0, 4),
                      textcoords="offset points", ha="center")

    axis = grid[1, 1]
    photo = summary["families"]["photoresponsive_polymers"]
    x, y = zip(*photo["retention_curve"])
    axis.plot(x, np.array(y) * 100, "o-", color="#916035")
    axis.set(title="Photoresponsive grating after writing",
             xlabel="Hold time (s)", ylabel="Designed-order power (%)", ylim=(0, 100))
    axis.grid(alpha=.2)
    figure.suptitle("Liquid-applied eyewear coatings · numerical sensitivity screen")
    figure.savefig(path, dpi=145)


def write_csv(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("card", "opal-card", "bayfol-card", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    try:
        card, opal, bayfol = [json.loads(path.read_text()) for path in
                              (args.card, args.opal_card, args.bayfol_card)]
        summary, datasets, angular = screen(card, opal, bayfol)
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".liquid-screen-", dir=args.out) as tmp:
            scratch = Path(tmp)
            result = scratch / "results"
            result.mkdir()
            (result / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            for label, (header, rows) in datasets.items():
                write_csv(result / f"{label}.csv", header, rows)
            write_csv(result / "angular.csv", ("variant", "incidence_deg", "order_power"),
                      ((name, angle, power) for name, trace in angular.items()
                       for angle, power in trace))
            plot(result / "screening.png", summary, angular)
            manifest = {
                "schema_version": 1, "stage": "optics", "artifact_kind": "liquid_coating_screen",
                "experiment": card, "silica_opal_card": opal, "bayfol_reference_card": bayfol,
                "files": sorted(item.name for item in result.iterdir()),
            }
            (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            destination = args.out / scratch.name.removeprefix(".")
            result.rename(destination)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
