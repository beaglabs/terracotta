"""Isolation tradeoffs preserving the archived in-plane fringe control matrix."""

import numpy as np
from scipy.special import erf

from .optical_writing import WAVES, WRITE, propagation
from .photorefractive_cell import H


def in_view(vectors, rails, powers, wavelength):
    axes = np.rad2deg(np.arcsin(vectors[rails, :2] * wavelength))
    broad = (rails % 14 > 0) & (rails % 14 < 13)
    accept = np.array([6.0, 4.0])
    visible = np.all(abs(axes) <= accept, axis=1).astype(float)
    sigma = 3.6 * wavelength / WAVES[rails[broad] // 14] / np.sqrt(8 * np.log(2))
    lo = (-accept - axes[broad]) / (np.sqrt(2) * sigma[:, None])
    hi = (accept - axes[broad]) / (np.sqrt(2) * sigma[:, None])
    visible[broad] = np.prod((erf(hi) - erf(lo)) / 2, axis=1)
    return float(visible @ powers)


def layout(wavelength, vectors, shift, index):
    kt = vectors[:, :2] + np.asarray(shift) / wavelength
    q = (1 / wavelength) ** 2 - (kt**2).sum(axis=-1)
    if np.any(q <= 0):
        return None
    return np.column_stack(
        [kt, np.sqrt((index / wavelength) ** 2 - (kt**2).sum(axis=-1))]
    )


def fan_depth(vectors, src, dst, colors, features, wave, index, read_angles):
    """Integrate the same field fans through the tilted slab depth response."""
    xy = np.linspace(-3.6, 3.6, 19)
    u, v = np.meshgrid(xy, xy)
    offset = np.column_stack([u.ravel(), v.ravel()])
    weight = np.exp(-4 * np.log(2) * np.sum(offset**2, axis=1) / 3.6**2)
    minima = []
    for c, (wv, n, angle) in enumerate(zip(WAVES, (1.62, 1.60), read_angles)):
        mask = (colors == c) & (features % 13 < 12)
        r, b = vectors[src[mask]], vectors[dst[mask]]
        q = b - r
        direct = np.rad2deg(np.arcsin(np.sin(np.deg2rad([angle, 0.0])) + wv * q[:, :2]))
        delta = (
            np.sin(np.deg2rad(direct[:, None, :] + offset))
            - np.sin(np.deg2rad(direct[:, None, :]))
        ) / wv
        signal_xy = b[:, None, :2] + delta
        signal_z = np.sqrt(
            np.maximum((index / wave) ** 2 - np.sum(signal_xy**2, axis=-1), 0.0)
        )
        valid = np.sum((signal_xy * wave) ** 2, axis=-1) < 1
        wave_vectors = (
            np.concatenate([signal_xy, signal_z[..., None]], axis=-1) - r[:, None, :]
        )
        overlap = propagation(wv, n, angle, wave_vectors, H)[1] ** 2 * valid
        minima.append(float(np.min(overlap @ weight / weight.sum())))
    return minima


def isolation(archived):
    w = archived["two_wearer_simultaneous"][0]["beam_control"]
    v = np.array(w["beam_transverse_and_normal_cycles_per_m"])
    arms = np.asarray(w["pair_arms"])
    rail = np.asarray(w["tone_rail_index"])
    desired = np.asarray(w["pair_feature_index"]) >= 0
    colors = np.asarray(w["pair_feature_index"])[desired] // 13
    src, dst = rail[arms[desired]].T
    power = np.asarray(w["tone_power_fraction"])
    threshold = min(row[-1] for row in archived["power_target_nW"]) * 1e-10
    write_irradiance = 0.020 * archived["calibrated_write_to_saturation"]
    pupil = 0.92 * np.pi * 0.15**2
    baseline = in_view(v, rail, power, WRITE)
    notches = {405: 9, 450: None, 488: 14, 532: 17, 633: 25, 785: 39, 850: None}
    wavelengths = []
    for nm, index in (
        (405, 1.68),
        (450, 1.66),
        (488, 1.65),
        (532, 1.63),
        (633, 1.60),
        (785, 1.58),
        (850, 1.575),
    ):
        wave = nm * 1e-9

        def evaluate(s):
            changed = layout(wave, v, s, index)
            if changed is None:
                return None
            k = changed[dst] - changed[src]
            legs = [
                propagation(wv, n, angle, k[colors == c], H)[1] ** 2
                for c, (wv, n, angle) in enumerate(
                    zip(WAVES, (1.62, 1.60), archived["selected"]["carrier_deg"])
                )
            ]
            return dict(
                common_sine_vector_shift=list(s),
                direct_writing_fraction=in_view(changed, rail, power, wave),
                minimum_depth_power_overlap=min(float(a.min()) for a in legs),
                max_lateral_K_drift_cycles_m=float(
                    np.max(abs(k[:, :2] - (v[dst] - v[src])[:, :2]))
                ),
            )

        fixed = evaluate((0.0, 0.0))
        tests = [
            evaluate((x, y))
            for x in np.linspace(-0.12, 0.12, 25)
            for y in np.linspace(-0.35, 0.35, 71)
        ]
        feasible = [a for a in tests if a and a["minimum_depth_power_overlap"] >= 0.9]
        features = np.asarray(w["pair_feature_index"])[desired]

        def add_fans(candidate):
            moved = layout(wave, v, candidate["common_sine_vector_shift"], index)
            candidate["minimum_lobe_averaged_overlap_by_color"] = fan_depth(
                moved,
                src,
                dst,
                colors,
                features,
                wave,
                index,
                archived["selected"]["carrier_deg"],
            )
            return candidate

        fixed = add_fans(fixed)
        best = next(
            (
                a
                for a in map(
                    add_fans,
                    sorted(feasible, key=lambda r: r["direct_writing_fraction"]),
                )
                if min(a["minimum_lobe_averaged_overlap_by_color"]) >= 0.90
            ),
            None,
        )
        leak = write_irradiance * pupil * fixed["direct_writing_fraction"]
        wavelengths.append(
            dict(
                wavelength_nm=nm,
                assumed_write_index=index,
                held_matrix=fixed,
                best_common_tilt_with_at_least_90pct_depth_overlap=best,
                nominal_required_rejection_dB=float(10 * np.log10(leak / threshold)),
                nearest_read_line_separation_nm=min(abs(nm - n) for n in (530, 625)),
                example_catalog_notch_bandwidth_nm=notches[nm],
                relative_action_needed_at_equal_pump_if_488_just_passes=float(
                    1 / np.sqrt(max(fixed["minimum_depth_power_overlap"], 1e-20))
                ),
            )
        )
    numbers = []
    unblocked = write_irradiance * pupil * baseline
    for od, pass_each, dump, perp, bypass in (
        (6, 0.93, 0, 1.0, 0.0),
        (12, 0.93**2, 0, 1.0, 1e-7),
        (12, 0.93**2, 0, 1.0, 1e-8),
        (6, 0.93, 20, 1.0, 1e-8),
        (6, 0.93, 0, 0.0051, 1e-8),
        (0, 1.0, 20, 0.0051, 1e-8),
    ):
        leak = unblocked * (10 ** (-od - dump / 10) * perp + bypass)
        numbers.append(
            dict(
                ideal_total_spectral_OD=od,
                read_throughput=pass_each,
                assigned_geometric_rejection_dB=dump,
                analyzer_write_transmission=perp,
                assumed_unfiltered_bypass_fraction=bypass,
                residual_write_pW=float(leak * 1e12),
                margin_to_target_dB=float(10 * np.log10(threshold / leak)),
                throughput_OPD_multiplier=pass_each**-0.5,
            )
        )
    return dict(
        required_stray_pW=threshold * 1e12,
        baseline_raw_488_pupil_mW=unblocked * 1e3,
        max_unfiltered_bypass_fraction=threshold / unblocked,
        component_stack_cases=numbers,
        wavelength_cases=wavelengths,
        polarization_sensitivity=[
            dict(
                depolarized_fraction=d,
                pump_rejection_dB=-10 * np.log10(1e-4 * (1 - d) + d / 2),
            )
            for d in (0.0, 0.001, 0.01, 0.10)
        ],
        notch_shift_nm_at_degrees={
            str(a): 488 * (np.sqrt(1 - (np.sin(np.deg2rad(a)) / 1.8) ** 2) - 1)
            for a in (5, 8, 15, 35)
        },
    )
