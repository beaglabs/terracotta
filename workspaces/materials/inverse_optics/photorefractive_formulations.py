"""Replay the archived optical writer against targeted material sensitivities."""

import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.stats import qmc

from .optical_writing import (
    writer,
    feature_data,
    render,
    propagation,
    WAVES,
    NR,
    READ_W,
    eta,
)
from .photorefractive_cell import (
    H,
    EPSILON,
    TARGET_OPD,
    REFERENCE_PITCH,
    REFERENCE_BIAS,
    profile,
    electric_response,
    mechanism_cases,
    phases,
    surface_carrier_loss,
)
from .photorefractive_isolation import isolation

HERE = Path(__file__).resolve().parent
PITCHES = np.geomspace(0.75e-6, 80e-6, 24)
EYES = ((0.0, 0.0, 0.014), (0.004, 0.004, 0.018))


def optics(archived):
    s = archived["selected"]
    cfg = s["carrier_deg"], s["tag_spacing_hz"], s["groups"]
    power = np.asarray(s["power_normalized"])
    result = []
    for view in (0, 1):
        _, target, aims = feature_data(view)
        if view:
            # The second wearer has its own archived aim and amplitude assignments.
            stored = archived["two_wearer_simultaneous"][view]["beam_control"]
            rail = np.asarray(stored["tone_rail_index"])
            cols = rail % 14 > 0
            columns = rail[cols]
            power = np.empty((2, 13))
            power[columns // 14, columns % 14 - 1] = (
                2 * np.asarray(stored["tone_power_fraction"])[cols]
            )
        w = writer(cfg[0], H, aims, *cfg[1:], power)
        expected = archived["two_wearer_simultaneous"][view]["beam_control"]
        if (
            not np.array_equal(w["feature"], expected["pair_feature_index"])
            or not np.allclose(
                w["pair"], expected["pair_grating_cycles_per_m"], atol=1e-8, rtol=1e-12
            )
            or not np.allclose(
                w["optical"], expected["tone_power_fraction"], atol=1e-12, rtol=1e-12
            )
        ):
            raise ValueError("Archived optical control matrix changed")
        result.append((w, target, aims))
    return cfg[0], result


def profile_table(h, alpha, elastic, wb, wa):
    cell = profile(REFERENCE_PITCH, h, alpha, "ITO", "aligned", elastic, wb, wa)[
        "optic_torque"
    ]
    return (
        np.array(
            [
                profile(p, h, alpha, "exposed", "hybrid", elastic, wb, wa)[
                    "optic_torque"
                ]
                for p in PITCHES
            ]
        )
        / cell
    )


def period_vector(w):
    return 1 / np.maximum(np.linalg.norm(w["pair"][:, :2], axis=-1), 1 / 80e-6)


def response(material, w, parameters, profile_gain, bias, excitation):
    """Use identified cell quantities only as anchors. Open-film factors are sampled."""
    cell_dn, active, proj, sigma, g, loss, axis, comp, read, h = parameters
    pitches = period_vector(w)
    field_amp = np.ones_like(pitches)
    if material["mechanism"] in ("flexoelectric", "ferroelectric"):
        f0 = electric_response(REFERENCE_PITCH, REFERENCE_BIAS, 0.1, active, proj)
        f = electric_response(pitches, bias, material["tnf"], active, proj)
        field_amp = abs(f / f0) * np.interp(pitches, PITCHES, profile_gain)
        if material["host"] == "E7":
            # No inherited flexoelectric coefficient for the new host.
            field_amp *= 0.25
    elif material["mechanism"] == "photo-orientation":
        # Direct local component plus spatially elastic component calibrated
        # at 30 µm. Neither fraction nor its kinetics is identified at 1 µm.
        cell_dn = 0.00125
        field_amp = 0.10 + 0.90 * np.minimum((pitches / 30e-6) ** 2, 1)
    else:
        field_amp *= 0  # Polar phase benchmark is outside the declared scan interval.
    tau_charge = EPSILON / sigma
    k = 2 * np.pi / pitches
    tau_director = g / (10e-12 * k * k)
    rate = np.hypot(tau_charge, tau_director)
    if material["mechanism"] == "photo-orientation":
        rate = np.maximum(rate, material["tau_ms"] * 1e-3)
    else:
        # Reference value provides a timing scale for the slower comparator
        # recipes but no quantitative fit to their open-film conductivity.
        rate *= material["tau_ms"] / 0.96
    contrast = np.asarray(w["optical_pair"])
    intended = w["feature"] >= 0
    sat = 1 / (1 + comp * np.sum(contrast[intended] ** 2))
    a = cell_dn * field_amp * loss * axis * sat
    # This replay replaces the proxy spatial response of the earlier model
    # with explicit lateral transport and interfacial sensitivity.
    # qz read diffraction is still evaluated by the archived propagation.
    optical_dose = excitation / (1 + excitation + read)
    suppression = 1 / np.sqrt(
        (1 + (2 * np.pi * w["frequency"] * tau_charge) ** 2)
        * (1 + (2 * np.pi * w["frequency"] * tau_director) ** 2)
    )
    if material["mechanism"] == "photo-orientation":
        suppression = 1 / np.sqrt(1 + (2 * np.pi * w["frequency"] * rate) ** 2)
    return h * a * optical_dose * contrast * np.exp(-(0.25**2) / 2) * suppression, rate


def actual_feature_ratios(w, target, aims, carriers, opd, h):
    low = []
    eye = EYES[1]
    for c, (wave, n, angle) in enumerate(zip(WAVES, NR, carriers)):
        mask = w["feature"] // 13 == c
        j = w["feature"][mask] % 13
        _, ax = propagation(wave, n, angle, w["pair"][mask], h)
        displacement = np.array(eye[:2]) - eye[2] * np.tan(np.deg2rad(aims[c, j]))
        pupil = 0.92 * np.exp(-2 * np.sum(displacement**2, axis=1) / 0.013**2)
        order = READ_W * pupil * eta(opd[mask] * ax, wave)
        low.append(float(np.min(order / target[c, j])))
    return low


def sensitivity(material, matrices, carriers, excitation):
    outputs = []
    logrows = qmc.LatinHypercube(12, seed=704).random(40)
    for u in logrows:
        # Scenario ranges reflect unresolved properties. No probabilistic ranking.
        pars = np.array(
            [
                0.001 * 6 ** u[0],
                1e-4 * 1000 ** u[1],
                0.1 + 0.9 * u[2],
                1e-8 * 50 ** u[3],
                0.015 * 12 ** u[4],
                0.2 + 0.8 * u[5],
                0.25 + 0.75 * u[6],
                2 * u[7],
                0.5 * u[8],
                H * (0.8 + 0.4 * u[9]),
            ]
        )
        wb = 1e-7 * 1000 ** u[10]
        wa = 1e-6 * 50 ** u[11]
        gain = profile_table(pars[-1], 1e4, 10e-12, wb, wa)
        w, target, aims = matrices[0]
        for bias in (0.0, 0.2e6, 2e6):
            opd, rates = response(material, w, pars, gain, bias, excitation)
            mask = w["feature"] >= 0
            result = actual_feature_ratios(w, target, aims, carriers, opd, pars[-1])
            outputs.append(
                [
                    bias,
                    *result,
                    float(np.max(rates[mask]) * 1e3),
                    float(np.max(opd[mask]) * 1e9),
                ]
            )
    u = np.asarray(outputs)
    summary = [
        dict(
            uniform_bias_V_um=bias / 1e6,
            percentiles=np.quantile(
                u[u[:, 0] == bias, 1:], [0.05, 0.5, 0.95], axis=0
            ).tolist(),
        )
        for bias in (0.0, 0.2e6, 2e6)
    ]
    return dict(
        quantity_order=[
            "weakest_green_relative_power",
            "weakest_red_relative_power",
            "slowest_desired_amplitude_pole_ms",
            "peak_recorded_single_fringe_nm",
        ],
        scenarios=summary,
        unresolved_lower_bound=0.0,
    )


def targeted_library():
    path = HERE.parent / "polar_fluids/materials.sqlite"
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5.0) as db:
        schema = db.execute("pragma table_info(ls_library)").fetchall()
        registry = db.execute(
            "select id,weight_percent_spec,status from formulation_registry where id in ('AZ-D','T-F7-A05')"
        ).fetchall()
        checkpoint = db.execute(
            "select pid,ts,activity from ph_service where id=1"
        ).fetchone()
    return dict(
        registry_records=registry,
        descriptor_fields=[r[1] for r in schema],
        phase_worker=checkpoint,
        bulk_screen_rationale="No measured open-film phase, optical transfer, photocurrent or anchoring fields in the molecular descriptor schema.",
    )


def wipe_sensitivity():
    # Linear no-slip lubrication of an uninterrupted film; a retreating
    # contact line and adsorption/recovery after wipe need measurements.
    h = 10e-6
    wavelength = np.array([0.25, 0.5, 1.0, 3.0]) * 1e-3
    viscosity = np.array([0.02, 0.12])
    gamma = 0.03
    mobility = h**3 / (3 * viscosity)
    tau = 1 / (gamma * (2 * np.pi / wavelength[:, None]) ** 4 * mobility)
    # Upper inventory, evaluated before adsorption or decomposition.
    molecule_mass = 0.28448 / 6.02214076e23
    inventory = h * 1000 * 0.0005 / molecule_mass
    return dict(
        nominal_thickness_um=10,
        assumed_viscosity_Pa_s=viscosity.tolist(),
        assumed_surface_tension_N_m=gamma,
        thickness_defect_wavelength_mm=(wavelength * 1e3).tolist(),
        small_defect_capillary_time_s=tau.tolist(),
        vertical_drainage_15mm_time_s=(
            0.015 * 3 * viscosity / (1000 * 9.80665 * h * h)
        ).tolist(),
        slowest_thickness_diffusion_time_s=(
            h * h / (np.pi**2 * np.array([1e-10, 1e-12]))
        ).tolist(),
        stearic_acid_0p05wt_inventory_if_all_surface_molecules_nm2=float(
            inventory * 1e-18
        ),
        assumed_molecular_area_nm2_for_monolayer=[0.25, 0.6],
        missing="No microscopic contact-line, preferential adsorption, miscibility, or repeat-wipe recovery data on untreated glass.",
    )


def run():
    archived = json.loads((HERE / "optical_writing_results.json").read_text())
    recipes = json.loads((HERE / "photorefractive_formulations.json").read_text())
    carriers, matrices = optics(archived)
    excitation = archived["calibrated_write_to_saturation"]
    cases = [
        dict(pitch_um=p, stages=mechanism_cases(p * 1e-6)) for p in (0.95, 1.87, 2.94)
    ]
    gain = profile_table(H, 1e4, 10e-12, 2e-6, 1e-5)
    reports = []
    for m in recipes:
        if abs(sum(m["composition"].values()) - 100) > 1e-8:
            raise ValueError(m["id"])
        # 0.003 is a held sensitivity scale, not an inferred measurement from the cell gain.
        nominal = [
            0.003,
            0.003,
            0.35,
            EPSILON / 0.00055,
            0.045,
            0.8,
            0.6,
            0.65,
            0.12,
            H,
        ]
        results = []
        for view, (w, goal, aims) in enumerate(matrices):
            opd, tau = response(m, w, nominal, gain, 0.0, excitation)
            for eye in EYES:
                metrics, _ = render(w, H, carriers, opd, aims, goal, eye)
                results.append(
                    dict(
                        viewer=view,
                        pupil_xyz_mm=(1e3 * np.array(eye)).tolist(),
                        colors=metrics,
                        required_total_gain_multiplier=float(
                            1
                            / np.sqrt(
                                max(
                                    1e-300,
                                    min(
                                        c["available_min_feature_to_target"]
                                        for c in metrics
                                    ),
                                )
                            )
                        ),
                    )
                )
        reports.append(
            dict(
                **m,
                unbiased_nominal_frame=results,
                required_cell_read_index_calibration_for_nominal_worst_pupil=(
                    nominal[0]
                    * max(x["required_total_gain_multiplier"] for x in results)
                    if m["mechanism"] not in ("polar-switch", "photo-orientation")
                    else None
                ),
                uncertainty=sensitivity(m, matrices, carriers, excitation),
            )
        )
    rate_geom = []
    for p in (0.95, 1.87, 2.94):
        k = 2 * np.pi / (p * 1e-6)
        rate_geom.append(
            dict(
                pitch_um=p,
                space_charge_diffusion_field_V_um=(8.617333262e-5 * 298.15 * k / 1e6),
                rotational_viscosity_max_Pa_s_for_0p5ms=10e-12 * k * k * 0.0005,
            )
        )
    isolated = isolation(archived)
    t = 0.92
    return dict(
        fixed_archived_control_matrix=True,
        wipe_sensitivity=wipe_sensitivity(),
        target=dict(
            full_contrast_OPD_nm=TARGET_OPD * 1e9,
            effective_bulk_index_modulation=TARGET_OPD / H,
            period_um=[0.95, 2.94],
            write_to_saturation=excitation,
        ),
        reference_dissection=cases,
        open_surface_charge_transport=surface_carrier_loss(),
        liquid_phase_evidence=phases(),
        formulations=reports,
        isolation=isolated,
        targeted_registry=targeted_library(),
        constraints=dict(
            minimum_photo_conductivity_S_m_for_0p5ms=EPSILON / 0.0005,
            dark_Maxwell_seconds_for_sigma_1e_11=EPSILON / 1e-11,
            max_absorption_m_inv_if_92pct_clean_entry_and_90pct_requirement=-np.log(
                0.90 / t
            )
            / H,
            ambient_through_two_93pct_stages_before_scatter=t * 0.93**2,
            minimum_combined_read_transmission_for_90pct_given_92pct_clean_entry=0.90
            / t,
            capillary_redistribution_not_inferred=True,
            director_and_charge_scales=rate_geom,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=HERE / "photorefractive_formulation_results.json"
    )
    args = parser.parse_args()
    data = run()
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(args.output)
