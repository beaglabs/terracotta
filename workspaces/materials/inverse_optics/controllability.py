"""Run the full-aperture optical/actuation acquisition without campaign writes."""

import argparse
import json
from pathlib import Path
import os
import tempfile

import numpy as np
from scipy.stats import qmc

from .acoustic import campaign_snapshot
from .acoustic_cells import coupled_root
from .controllability_drives import (
    PAIRS,
    PORT_ANGLES,
    electrical_bounds,
    liquids,
    biased_nematic,
    to_angles,
    DIFFERENCES,
    CR,
    cell,
    beat_scale,
    RIM_DISTANCE,
    COUPLING,
    DRY_ATTENUATION,
    optical_floor,
)
from .controllability_optics import NODES, WAVES, gaussian, inverse
from .controllability_render import (
    EYES,
    VIEWS,
    build_choices,
    bare_optical_beat,
    direct_scan,
    fft_marker,
    jacobian_for_bank,
    optimal_pair,
    normalized_spectrum,
    angular_cone_oracle,
    world_markers,
)

HERE = Path(__file__).resolve().parent
SLOT = 1 / (60 * 26)


def rise_loss(settling):
    x = 3 * SLOT / settling
    exact = 1 + 2 * np.expm1(-x) / x - 0.5 * np.expm1(-2 * x) / x
    return np.where(x < 0.001, x * x / 3, exact)


def mechanism_grid(records, peak, tensor_min):
    values = electrical_bounds(peak, tensor_min)
    targets = np.array([u for u in values if u["gap_um"] == 50])
    mechanisms = {}
    for name, column in (
        ("electrocapillary", "electrocapillary_OPD_nm"),
        ("electro-optic", "director_OPD_nm"),
        ("DEP", "DEP_OPD_nm_at_2um"),
    ):
        best = max(targets, key=lambda u: u[column])
        mechanisms[name] = dict(
            ceiling_nm=best[column],
            gap_um=best["gap_um"],
            recipe=best["material"],
            pitch_um=best["period_um"],
            shortfall_dB=float(20 * np.log10(max(best[column] * 1e-9 / peak, 1e-300))),
        )
    return dict(
        pair_reduced_models=records,
        external_electric_cases=values,
        mechanism_best_electric=mechanisms,
    )


def fit_candidate(material, h, target, wave, desired, factors, backend):
    raw = build_choices(material, h, target, wave, factors)
    chosen, tone, angle, error, power, settle, alpha = optimal_pair(
        raw, target, np.arange(len(target)) == len(target) - 1
    )
    _, all_angles, deviations, all_watts, all_settle, _ = raw
    logratio = np.log10(np.maximum(all_watts, 1e-300)) + np.log10(
        rise_loss(all_settle)[..., None] * SLOT * 60
    )
    logratio -= np.log10(desired[:, None, None])
    in_field = (abs(all_angles[..., 0]) <= 6) & (abs(all_angles[..., 1]) <= 4)
    logratio = np.where(in_field[..., None], logratio, -300.0)
    if backend == "mlx":
        import mlx.core as mx

        matrix = mx.array(logratio.astype("float32"))
        # Optimize the configuration for nominal upper optical power before angular allocation.
        best_log = np.asarray(mx.max(mx.min(matrix, axis=-1), axis=-1))
        target_min = float(np.asarray(mx.min(mx.array(best_log))))
        discrepancy = float(np.max(abs(best_log - logratio.min(axis=-1).max(axis=-1))))
        if discrepancy > 1e-4:
            raise ValueError("Metal inverse disagrees with CPU")
    else:
        target_min = float(logratio.min(axis=-1).max(axis=-1).min())
        discrepancy = 0.0
    in_slot = power * rise_loss(settle[:, None])
    nearest = float(np.min(deviations[-1]))
    return dict(
        pairs=chosen.tolist(),
        ports=PAIRS[chosen].tolist(),
        Hz=tone.tolist(),
        angles_deg=angle.tolist(),
        errors_deg=error.tolist(),
        nearest_marker_error_deg=nearest,
        watts_local=in_slot.tolist(),
        settling_us=(settle * 1e6).tolist(),
        attenuation_m_inv=alpha.tolist(),
        worst_optimistic_pupil_margin_dB=10 * target_min,
        metal_max_abs_log10_error=discrepancy,
        nominal_marker_cone_approx_nW=float(
            1e9
            * np.min(in_slot[-1])
            / 26
            * np.exp(-4 * np.log(2) * (error[-1] / 0.25) ** 2)
        ),
    )


def factors_for(material):
    return np.array([1.0, np.mean(material["c_range"]), 1.0, 1.0, 1.0, 1.0])


def frame(rows, optics, viewer):
    grid = optics["grid"]
    centers = world_markers()[viewer]
    actual = []
    ideal = []
    stats = []
    for color, result in enumerate(rows):
        W = np.asarray(result["watts_local"])
        wanted = np.r_[
            optics["weights"][color] * optics["budgets"][color, 1],
            optics["budgets"][color, 0],
        ]
        commanded = np.minimum(W[..., :] / 26, wanted[:, None])
        # The array drives one physically generated pair per slot. All other
        # angles in a field slot are absent. Simultaneous percept is averaged
        # over the complete 60 Hz frame, with the measured-model rise penalty.
        lines = gaussian(grid, np.asarray(result["angles_deg"]), 0.25)
        desired_peak = optics["budgets"][color, 1]
        rendered = (lines[..., :-1] @ commanded[:-1]) * (3.6 / 0.25) ** 2
        field = optics["targets"][color] / optics["targets"][color].max() * desired_peak
        marker = lines[..., -1, None] * commanded[-1]
        total = rendered + marker * (3.6 / 0.25) ** 2
        prediction = np.expand_dims(field, -1) + gaussian(
            grid, centers[color : color + 1], 0.25
        ) * (optics["budgets"][color, 0] * (3.6 / 0.25) ** 2)
        actual.append(total[:, :, 0])
        ideal.append(prediction[:, :, 0])
        ref = np.linalg.norm(field)
        rr = np.linalg.norm(rendered, axis=(0, 1))
        gain = (field[..., None] * rendered).sum(axis=(0, 1)) / np.maximum(
            rr**2, 1e-300
        )
        shape_error = (
            np.linalg.norm(rendered * gain - field[..., None], axis=(0, 1)) / ref
        )
        stats.append(
            dict(
                color_nm=WAVES[color] * 1e9,
                field_absolute_relative_RMS=(
                    np.linalg.norm(rendered - field[..., None], axis=(0, 1)) / ref
                ).tolist(),
                field_shape_relative_RMS=shape_error.tolist(),
                total_field_nW_per_wearer_pupil=(
                    1e9 * commanded[:-1].sum(axis=0)
                ).tolist(),
                target_field_nW=float(1e9 * wanted[:-1].sum()),
                marker_total_order_nW=(commanded[-1] * 1e9).tolist(),
                marker_required_nW=float(1e9 * wanted[-1]),
                marker_error_deg=result["errors_deg"][-1],
            )
        )
    return dict(
        viewer=viewer,
        target_marker_degrees=centers.tolist(),
        colors=stats,
        ideal_center_frame_nW_lobe_equivalent=(np.asarray(ideal) * 1e9).tolist(),
        generated_center_frame_nW_lobe_equivalent=(np.asarray(actual) * 1e9).tolist(),
    )


def run(backend):
    if backend == "mlx":
        import mlx.core as mx

        if not mx.metal.is_available():
            raise RuntimeError("Metal unavailable")
        mx.set_default_device(mx.gpu)
    opt = inverse()
    report = opt["report"]
    power = np.asarray(report["target_frame_power_nW"]) * 1e-9
    # Preserve identical field basis and 26 slot count; the field profiles all
    # have a positive fitted coefficient for this deterministic benchmark.
    assert np.all(power > 0), "A zero-weight slot needs no comparison."
    world = world_markers()
    thickness = np.array([0.02, 0.05, 0.10, 0.2, 0.4, 1.5]) * 1e-6
    results = []
    configurations = {}
    for material in liquids():
        factors = factors_for(material)
        name = material["name"]
        for h in thickness:
            rows = [
                fit_candidate(
                    material,
                    h,
                    np.vstack([NODES, world[0, c]]),
                    w,
                    power[c],
                    factors,
                    backend,
                )
                for c, w in enumerate(WAVES)
            ]
            score = min(r["worst_optimistic_pupil_margin_dB"] for r in rows)
            configurations[name, float(h)] = rows
            results.append(
                dict(
                    material=name,
                    identity=material["identity"],
                    thickness_um=h * 1e6,
                    upper_pupil_margin_dB=score,
                    nearest_marker_angular_error_deg=[
                        r["nearest_marker_error_deg"] for r in rows
                    ],
                )
            )
    # Rank by target margin with power and timing included, before adding
    # steering and optical contrast gates. Water is the evaporative control.
    results.sort(key=lambda r: r["upper_pupil_margin_dB"], reverse=True)
    winner = next(r for r in results if r["material"] != "Water (control)")
    material = next(m for m in liquids() if m["name"] == winner["material"])
    h = float(thickness[np.argmin(abs(thickness - winner["thickness_um"] * 1e-6))])
    factors = factors_for(material)
    matrices = []
    frames = []
    settings = []
    ffts = []
    for viewer in range(2):
        if viewer == 0:
            rows = configurations[material["name"], h]
        else:
            rows = [
                fit_candidate(
                    material,
                    h,
                    np.vstack([NODES, world[viewer, c]]),
                    w,
                    power[c],
                    factors,
                    backend,
                )
                for c, w in enumerate(WAVES)
            ]
        frames.append(frame(rows, opt, viewer))
        settings.append(rows)
        for c, w in enumerate(WAVES):
            f = rows[c]["Hz"][-1]
            pair = rows[c]["pairs"][-1]
            for correct in (False, True):
                for eye in EYES:
                    ffts.append(
                        dict(
                            view=viewer,
                            wavelength_nm=w * 1e9,
                            **fft_marker(
                                material, h, factors, w, f, pair, correct, eye
                            ),
                        )
                    )
            if viewer == 0:
                matrices.append(
                    jacobian_for_bank(
                        material,
                        h,
                        factors,
                        w,
                        f,
                        opt["grid"][::3, ::3].reshape(-1, 2),
                        backend,
                    )
                )
    shortlist_specs = []
    for c, w in enumerate(WAVES):
        selected = settings[0][c]
        pair = selected["pairs"][-1]
        f = selected["Hz"][-1]
        angle = selected["angles_deg"][-1][0]
        k = 2 * np.pi * f / CR
        q = k * np.linalg.norm(DIFFERENCES[pair])
        cell_response = cell(material, h, f, w, angle, factors)
        opd, _ = beat_scale(q, h, material, cell_response, 2 * np.pi * f, factors)
        alpha = cell_response["alpha"]
        rc = coupled_root(
            2 * np.pi / k,
            h,
            material["rho"],
            material["nu_cSt"] * 1e-6 * material["rho"],
            material["gamma_mNm"] * 1e-3,
            factors[1],
            1.0,
        )
        nominal = next(
            row
            for row in ffts
            if row["view"] == 0
            and row["wavelength_nm"] == w * 1e9
            and row["phase_corrected"]
            and row["eye_mm"][0:2] == [0, 0]
        )
        fine = fft_marker(material, h, factors, w, f, pair, True, EYES[0], size=1280)
        patch = fft_marker(
            material,
            h,
            factors,
            w,
            f,
            pair,
            True,
            EYES[0],
            size=1024,
            domain_model=True,
        )
        # Compare the acoustic redistribution structure with the ideal local OPD.
        observed_opd = (
            np.sqrt(nominal["local_geometric_power_nW"] * 1e-9 / (0.001 * 0.5))
            * w
            / np.pi
        )
        ideal_opd = report["optimal_conditional_peak_OPD_nm"] * 1e-9
        budget_density = opd / 2 * np.exp(-DRY_ATTENUATION * 2 * RIM_DISTANCE)
        thermal_fraction = (
            alpha
            / (alpha + DRY_ATTENUATION)
            * (-np.expm1(-2 * (alpha + DRY_ATTENUATION) * 2 * RIM_DISTANCE))
        )
        shortlist_specs.append(
            dict(
                wavelength_nm=w * 1e9,
                RF_GHz=f * 1e-9,
                optical_period_um=2 * np.pi / q * 1e6,
                center_rms_equivalent_relief_nm=observed_opd
                / (material["n"] - 1)
                * 1e9,
                nominal_rim_pair_relief_nm_at_equal_powers=opd
                / 2
                / (material["n"] - 1)
                * 1e9,
                capacity_after_dry_loss_relative_to_opd_req=float(
                    budget_density / ideal_opd
                ),
                maximum_allowed_wet_alpha_m_inv=float(
                    np.log(budget_density / ideal_opd) / (2 * RIM_DISTANCE)
                ),
                independent_coupled_alpha_m_inv=float(rc[1]),
                bare_optical_beat_steady_order_nW=bare_optical_beat(
                    material, h, factors, w, f, pair
                ),
                loaded_k_relative_shift=float(rc[0] / k - 1),
                full_guided_liquid_heating_W_per_1W_assumed_drive=float(
                    COUPLING * thermal_fraction
                ),
                fft_refinement_in_cone_relative=float(
                    abs(fine["in_cone_pupil_nW"] - nominal["in_cone_pupil_nW"])
                    / max(nominal["in_cone_pupil_nW"], 1e-300)
                ),
                patch_relative_marker_power=float(
                    patch["in_cone_pupil_nW"] / max(nominal["in_cone_pupil_nW"], 1e-300)
                ),
            )
        )
    # Full frame intensity Jacobian around nominal command, including every
    # physical feature column with its actual open-loop optical transfer.
    columns = []
    for color in range(2):
        r = settings[0][color]
        lines = gaussian(opt["grid"], np.asarray(r["angles_deg"]), 0.25).reshape(-1, 13)
        energy = np.min(np.asarray(r["watts_local"]), axis=-1) / 26
        columns.append(lines * energy)
    zero = np.zeros_like(columns[0])
    schedule = np.block([[columns[0], zero], [zero, columns[1]]])
    relative, absolute, spectral_error = normalized_spectrum(schedule, backend)
    uncertainty = []
    points = qmc.LatinHypercube(8, seed=1729).random(24)
    for p in points:
        f = np.array(
            [
                2 ** (2 * p[0] - 1),
                np.interp(p[1], [0, 1], material["c_range"]),
                0.1 * 50 ** p[2],
                0.75 + 0.5 * p[3],
                0.5 + p[4],
                0.1 + 0.9 * p[5],
            ]
        )
        # RMS RF amplitude/phase noise and wipe coverage are independent scenario inputs.
        jitter = 1 + 0.06 * (p[6] - 0.5)
        coverage = 0.6 + 0.4 * p[7]
        metrics = []
        for color, w in enumerate(WAVES):
            # RF speed loading drift is represented by a 0.5% tone offset
            # across the ensemble. Use the nominal requested pair and tone.
            f0 = settings[0][color]["Hz"][-1] * (1 + 0.01 * (p[6] - 0.5))
            pair = settings[0][color]["pairs"][-1]
            out = fft_marker(material, h, f, w, f0, pair, True, EYES[0], size=512)
            settling = settings[0][color]["settling_us"][-1] * 1e-6
            output = (
                out["local_geometric_power_nW"]
                * (jitter * coverage) ** 2
                * rise_loss(np.array([settling]))[0]
                / 26
            )
            metrics.append(
                [
                    float(output),
                    float(
                        np.linalg.norm(np.asarray(out["angle_deg"]) - world[0, color])
                    ),
                ]
            )
        uncertainty.append(metrics)
    # With both carriers left on, each physical grating also diffracts the
    # other wavelength. Gating the carrier color still leaves it spatially uniform.
    always_on = []
    for color, r in enumerate(settings[0]):
        vec = (2 * np.pi * np.asarray(r["Hz"])[:, None] / CR) * DIFFERENCES[
            np.asarray(r["pairs"])
        ]
        ghost_angles = to_angles(vec, WAVES[1 - color])
        visible = (abs(ghost_angles[:, 0]) <= 6) & (abs(ghost_angles[:, 1]) <= 4)
        always_on.append(
            dict(
                ghost_angles_deg=ghost_angles.tolist(),
                in_field_feature_count=int(visible.sum()),
                in_field_marker_ghost=bool(visible[-1]),
                grating_strength_only_ghost_to_primary_power=float(
                    (WAVES[color] / WAVES[1 - color]) ** 2
                ),
            )
        )
    tensor = (
        min(
            r["director_OPD_nm_per_rad"]
            for r in report["tensor_cells"]
            if r["thickness_um"] == 2.0
        )
        * 1e-9
    )
    direct = [
        direct_scan(material, h, factors, w, np.vstack([NODES, world[0, c]]))
        for c, w in enumerate(WAVES)
    ]
    # Direct acoustic plus quasistatic electric tensor mixing cannot mix across
    # temporal sidebands unless source drives are phase locked. The static
    # homogeneous electric case is granted an arbitrary local susceptibility,
    # but no extra transverse momentum. Compare coherent amplitude allowance.
    return dict(
        aperture_mm=[14, 13],
        dense_tone_geometric_oracle=[
            angular_cone_oracle(opt, w, c) for c, w in enumerate(WAVES)
        ],
        pupil_mm=3,
        pupil_offsets_mm=(VIEWS * 1e3).tolist(),
        refresh_Hz=60,
        acoustic_ports_degree=PORT_ANGLES.tolist(),
        frame_slots=26,
        backend=backend,
        benchmark_and_inverse=report,
        materials_and_electric=mechanism_grid(
            results, report["optimal_conditional_peak_OPD_nm"] * 1e-9, tensor
        ),
        closest_power_ranked=winner,
        closest_spatial_dielectric_structure=shortlist_specs,
        physical_commands=settings,
        wavelength_gated_uniform_carrier=True,
        continuously_on_two_color_ghosts=always_on,
        hybrid_uniform_electric_bias_and_acoustic=biased_nematic(
            material, report["optimal_conditional_peak_OPD_nm"] * 1e-9, world[0]
        ),
        clean_interface_transmission_estimates=dict(
            coated=optical_floor(material["n"]), bare=optical_floor(1.517)
        ),
        frame_schedule_jacobian=dict(
            relative_singular_values=relative.tolist(),
            absolute_norm_W=absolute,
            effective_rank_threshold_5percent=int(np.count_nonzero(relative > 0.05)),
            metal_normalized_singular_value_error=spectral_error,
        ),
        frames=frames,
        joint_control=dict(
            fixed_marker_banks=matrices,
            required_instantaneous_rank=30,
            rank_at_required_absolute_power=int(
                np.count_nonzero(
                    np.concatenate(
                        [
                            np.asarray(m["relative_singular_values"])
                            * m["absolute_norm_W"]
                            for m in matrices
                        ]
                    )
                    > opt["budgets"][:, 0].min()
                )
            ),
            continuous_marker_spatial_rank_per_fixed_pair=1,
            assembled_two_bank_rank_sum=sum(r["effective_rank"] for r in matrices),
            independent_RF_banks_assume_separate_colors=True,
        ),
        direct_and_bare=direct,
        markers_full_wave_envelope=ffts,
        uncertainty_q05_50_95_marker_nW_and_miss_deg=np.quantile(
            uncertainty, [0.05, 0.5, 0.95], axis=0
        ).tolist(),
        beat_bare_glass_nonlin_coefficient="unknown",
        uncertainty_includes_coefficient_zero_as_separate_zero_power_case=True,
        campaign=campaign_snapshot(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["cpu", "mlx"], default="cpu")
    p.add_argument("--output", type=Path, default=HERE / "controllability_results.json")
    args = p.parse_args()
    data = run(args.backend)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=args.output.parent, delete=False
    ) as tmp:
        json.dump(data, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
