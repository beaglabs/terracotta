"""Targeted replay of the archived interference writer with unbiased material bounds."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from scipy.constants import epsilon_0
from scipy.stats import qmc

from .joint_spectral import (
    AREA_3_M2,
    CLEAN_T,
    CONTRAST_W,
    HERE,
    LANES,
    evidence_geometry,
    exposure,
    exposure_summary,
    isolation_context,
    spectral_bands,
)
from .optical_writing import NR, READ_W, WAVES, propagation, render
from .photorefractive_cell import (
    EPSILON,
    REFERENCE_BIAS,
    REFERENCE_PITCH,
    electric_response,
)
from .photorefractive_formulations import (
    PITCHES,
    optics,
    profile_table,
    targeted_library,
)
from .photorefractive_isolation import in_view, layout

RESULT = HERE / "joint_inverse_results.json"
ROUTES = ("geometry_only", "line_filter_requirement")
SOBOL_POWER = 11
SCENARIOS = 2**SOBOL_POWER
EYES = (
    (0.0, 0.0, 0.014),
    (-0.004, 0.0, 0.012),
    (0.004, 0.004, 0.018),
    (-0.004, -0.004, 0.018),
)


def recipes():
    saved = json.loads((HERE / "photorefractive_formulations.json").read_text())
    selected = (
        "FLEX-REF",
        "FLEX-AIR05",
        "FLEX-TNF05",
        "QUATER-OC4",
        "QUATER-MB4",
        "E7-AZO1",
        "AZ-D",
    )
    rows = [r for r in saved if r["id"] in selected]
    options = [
        (
            "F7",
            {"DIO": 70, "C1": 30},
            "mol%",
            "pv",
            "Published polar mixture. Short-pitch optical gain and thermally stable exposed alignment are unknown.",
            "https://doi.org/10.1002/adma.75002",
        ),
        (
            "F7-AZO025",
            {"DIO": 63.82005, "C1": 35.92995, "C3-Azo": 0.25},
            "wt%",
            "hybrid",
            "Proposed dilution of the DIO/C3-Azo cooperative route into the F7 host. Phase and recording are unmeasured.",
            "https://doi.org/10.1002/anie.4556976",
        ),
        (
            "DIO90-RM734",
            {"DIO": 90, "RM734": 10},
            "wt%",
            "pv",
            "Reported room-temperature polar phase on cooling. Resistive and orientational coefficients are unknown.",
            "https://doi.org/10.1080/1358314X.2024.2516911",
        ),
        (
            "RM734-PV",
            {"RM734": 100},
            "wt%",
            "pv",
            "Heated aligned-cell photovoltaic comparator. UV output is no measurement of local visible-pump space charge.",
            "https://doi.org/10.1364/OL.527568",
        ),
    ]
    for name, composition, basis, mechanism, evidence, source in options:
        rows.append(
            dict(
                id=name,
                composition=composition,
                basis=basis,
                mechanism=mechanism,
                measured=evidence,
                sources=[source],
            )
        )
    return rows


def optical_transfer(matrices, carriers, shift, index, pump):
    states = []
    for w, target, aims in matrices:
        v = layout(pump * 1e-9, w["vectors"], shift, index)
        src, dst = w["route"][w["i"]], w["route"][w["j"]]
        pair = v[dst] - v[src]
        np.testing.assert_allclose(pair[:, :2], w["pair"][:, :2], atol=5e-9, rtol=1e-12)
        changed = dict(w, vectors=v, pair=pair)
        ids = np.flatnonzero(w["feature"] >= 0)
        ids = ids[np.argsort(w["feature"][ids])]
        axes = []
        mismatch = []
        for c, (wave, n, carrier) in enumerate(zip(WAVES, NR, carriers)):
            grating = pair[ids[c * 13 : (c + 1) * 13]]
            read_kt = np.array([np.sin(np.deg2rad(carrier)), 0.0]) / wave
            read_kz = np.sqrt((n / wave) ** 2 - read_kt @ read_kt)
            order_kz = np.sqrt(
                (n / wave) ** 2 - np.sum((grating[:, :2] + read_kt) ** 2, axis=1)
            )
            mismatch.extend(read_kz + grating[:, 2] - order_kz)
            axes.extend(propagation(wave, n, carrier, grating, 10e-6)[1])
        np.testing.assert_allclose(axes, np.abs(np.sinc(np.asarray(mismatch) * 10e-6)))
        geometry = (
            0.92
            * np.min(
                [
                    np.exp(
                        -2
                        * np.sum(
                            (np.asarray(eye[:2]) - eye[2] * np.tan(np.deg2rad(aims)))
                            ** 2,
                            axis=-1,
                        )
                        / 0.013**2
                    )
                    for eye in EYES
                ],
                axis=0,
            ).ravel()
        )
        # Archived worst corrected wavefront including patch loss for markers.
        geometry[12::13] *= 0.51
        wavelength = np.repeat(WAVES, 13)
        need = (
            np.sqrt(target.ravel() / (READ_W * geometry))
            * wavelength
            / (np.pi * np.abs(axes))
        )
        states.append(
            dict(
                w=changed,
                target=target,
                aims=aims,
                ids=ids,
                opd_needed=need,
                mismatch=np.asarray(mismatch),
                axes=np.asarray(axes),
                pitch=1 / np.maximum(np.linalg.norm(pair[:, :2], axis=-1), 1 / 80e-6),
                direct=in_view(v, w["route"], w["optical"], pump * 1e-9),
            )
        )
    return states


def parameter(z, i, lower, upper, log=False):
    if log:
        return lower * (upper / lower) ** z[:, i : i + 1]
    return lower + (upper - lower) * z[:, i : i + 1]


def material_response(x, z, entry, pitch, frequency, profile, nm, dose):
    """Return effective balanced-pair index, amplitude pole, and finite-frequency response."""
    p = partial(parameter, z)
    k = 2 * np.pi / pitch
    axis = p(0, 0.05, 1)
    elastic = p(1, 4e-12, 25e-12, True)
    viscosity = p(2, 0.02, 2, True)
    conductivity = p(3, 1e-9, 3e-7, True)
    carrier_survival = p(4, 0.05, 0.95)
    mech = entry["mechanism"]
    orient_stiffness = elastic * k * k
    charge = EPSILON / conductivity
    if mech == "flexoelectric":
        transfer = x.array(
            abs(
                electric_response(np.asarray(pitch), 0, entry["tnf"], 2e-6, 0.025)
                / electric_response(REFERENCE_PITCH, REFERENCE_BIAS, 0.1, 2e-6, 0.025)
            ),
            dtype=x.float32,
        )
        dn = p(5, 0.0005, 0.006, True) * transfer * profile * carrier_survival * axis
        charge = charge * entry["tau_ms"] / 0.96
    elif mech in ("photo-orientation", "polar-switch"):
        local = p(5, 0, 1)
        dn = 0.00125 * axis * (local + (1 - local) * x.minimum((pitch / 30e-6) ** 2, 1))
        # The 100 ms E7 transfer is an assumed lower pole, and the DIO
        # comparator is off its liquid branch in the stated temperature scan.
        charge = x.maximum(charge, entry["tau_ms"] * 1e-3)
    else:
        polar = p(5, 0.01, 0.06)
        screening = (k * p(6, 1e-8, 3e-7, True)) ** 2
        orient_stiffness = orient_stiffness + polar**2 / (
            12 * epsilon_0
        ) * 0.25 * screening / (1 + screening)
        photovoltaic_field = (
            p(7, 1e-5, 0.1, True)
            / conductivity
            / (1 + (k * p(8, 1e-8, 1e-6, True)) ** 2)
        )
        dn = (
            0.15
            * axis
            * carrier_survival
            * x.minimum(polar * photovoltaic_field / orient_stiffness, 0.02)
        )
        if mech == "hybrid":
            # Proposed cooperative local response. Neither phase nor kinetics transfers.
            dn += 0.00125 * p(14, 0, 0.25) * axis
            charge = x.maximum(charge, p(15, 0.001, 1.0, True))
    director = viscosity / orient_stiffness
    pole = x.sqrt(charge**2 + director**2)
    action = 1.0 if nm == 488 else p(9, 0.03, 3, True)
    alpha_pump = p(10, 1e2, 5e4, True)
    h = p(11, 8e-6, 12e-6)
    depth = -x.expm1(-alpha_pump * h) / (alpha_pump * h)
    normalized = action * depth * dose
    # Shared saturation, homogeneous read erasure and differential phase.
    amp = dn * normalized / (1 + normalized + p(12, 0, 1)) / (1 + p(13, 0, 2)) * 0.9692
    # Two cascaded response poles for cross-group beats. Intended pairs have zero beat.
    beat = (2 * np.pi * frequency) ** 2
    return (
        h * amp / x.sqrt((1 + beat * charge**2) * (1 + beat * director**2)),
        pole,
        h,
        alpha_pump,
    )


def quantiles(a):
    return [float(v) for v in np.quantile(a, [0.05, 0.5, 0.95])]


def scalar(x, a):
    if x is not np:
        x.eval(a)
    return np.asarray(a)


def score_entry(x, z, entry, pump, route, dose, states, bands, profile):
    wave, weights, filt, line = bands
    p = partial(parameter, z)
    alpha_green, alpha_red = p(16, 10, 2e4, True), p(17, 10, 1e4, True)
    haze = p(18, 0, 0.08)
    # Extrapolate a smooth visible absorption baseline from the two read points.
    key = x.array(np.clip((wave - 530) / 95, -1.6, 1.6), dtype=x.float32)
    alpha = x.maximum(0.0, alpha_green + (alpha_red - alpha_green) * key)
    pump_w_m2 = 200 * dose
    pass_line = x.array(line, dtype=x.float32)
    marker_ratios, power_ratios, times, present = [], [], [], []
    for st in states:
        w = st["w"]
        ids = st["ids"]
        pitch = x.array(st["pitch"][ids], dtype=x.float32)
        pg = x.array(np.interp(st["pitch"][ids], PITCHES, profile), dtype=x.float32)
        opd, pole, h, pump_alpha = material_response(
            x, z, entry, pitch, 0, pg, pump, dose
        )
        line_t = (
            x.concatenate([x.exp(-alpha_green * h), x.exp(-alpha_red * h)], axis=1)
            * (1 - haze)
            * pass_line
        )
        tt = x.repeat(line_t, 13, axis=1)
        arg = np.pi * h * x.array(st["mismatch"], dtype=x.float32)
        axial = x.sin(arg) / x.where(x.abs(arg) > 1e-7, arg, 1.0)
        axial = x.where(x.abs(arg) > 1e-7, axial, 1.0)
        ratio = (
            tt
            * (
                opd
                * axial
                * x.array(
                    w["optical_pair"][ids] / (st["opd_needed"] * st["axes"]),
                    dtype=x.float32,
                )
            )
            ** 2
        )
        power_ratios.append(x.min(ratio, axis=1))
        marker_ratios.append(ratio[:, 12::13])
        times.append(x.max(pole, axis=1))
        present.append(x.min(opd, axis=1))
    photopic = CLEAN_T * (x.exp(-alpha * h) @ x.array(weights * filt, dtype=x.float32))
    weak = x.min(x.stack(power_ratios), axis=0)
    markers = x.min(x.stack(marker_ratios), axis=0)
    tau = x.max(x.stack(times), axis=0)
    path = x.min(x.stack(present), axis=0)
    absorbed = -x.expm1(-pump_alpha * h)
    pupil_emission = (
        pump_w_m2 * (14e-3 * 13e-3) * absorbed * p(19, 1e-8, 0.01, True) * 0.0154
    )
    # All-angle leakage floor from an unspecified bypass of line suppression.
    bypass = p(20, 1e-12, 1e-8, True)
    line_leak = 1 if route == "geometry_only" else 1e-6
    direct = max(st["direct"] for st in states)
    stray = (
        CLEAN_T * pump_w_m2 * AREA_3_M2 * (direct * line_leak + bypass) + pupil_emission
    )
    if route == "audited_488_hybrid":
        stray = (
            pupil_emission
            + isolation_context()["archived_3mm_hybrid_W"] * dose / 0.363456299
        )
    zero_order = p(21, 1e-4, 0.01, True)
    data = x.stack(
        [
            weak,
            markers[:, 0],
            markers[:, 1],
            tau,
            path,
            photopic,
            haze[:, 0],
            stray[:, 0],
            pupil_emission[:, 0],
            bypass[:, 0],
            zero_order[:, 0],
            line_t[:, 0],
            line_t[:, 1],
        ],
        axis=1,
    )
    data = scalar(x, data).astype(float)
    ex = exposure(
        pump, pump_w_m2, line_leak + data[:, 9], data[:, 10], data[:, 8] * (7 / 3) ** 2
    )
    exposure_ratio = np.maximum(
        ex["thermal_sum_fraction"], ex["photochemical_sum_fraction"]
    )
    contrast_ratio = data[:, 7] / CONTRAST_W
    margins = np.column_stack(
        [
            data[:, 0],
            0.001 / data[:, 3],
            data[:, 5] / 0.85,
            0.03 / data[:, 6],
            1 / contrast_ratio,
            1 / exposure_ratio,
        ]
    )
    # A numerical gate always requires optical power. The unknown phase,
    # alignment, optical model residuals and accessible emission are reviewed separately.
    objective = np.min(margins, axis=1)
    # Rank by the best joint sampled downside rather than multiplying incompatible units.
    best_case = int(np.argmax(objective))
    return dict(
        id=entry["id"],
        write_nm=pump,
        route=route,
        pump_to_assumed_knee=dose,
        weakest_feature_fraction=quantiles(data[:, 0]),
        green_marker_fraction=quantiles(data[:, 1]),
        red_marker_fraction=quantiles(data[:, 2]),
        slowest_pole_ms=quantiles(data[:, 3] * 1000),
        balanced_opd_nm=quantiles(data[:, 4] * 1e9),
        photopic=quantiles(data[:, 5]),
        haze=quantiles(data[:, 6]),
        contrast_leak_over_budget=quantiles(contrast_ratio),
        ocular_sum_fraction=quantiles(exposure_ratio),
        green_order_throughput=quantiles(data[:, 11]),
        red_order_throughput=quantiles(data[:, 12]),
        numeric_simultaneous_count=int(np.sum(objective >= 1)),
        joint_margin=quantiles(objective),
        max_joint_margin=float(objective[best_case]),
        max_weakest_feature_fraction=float(data[:, 0].max()),
        sample_gate_counts=np.sum(margins >= 1, axis=0).tolist(),
        best_sample=best_case,
    )


def render_representative(x, z, entry, row, states, carriers, profile):
    i = row["best_sample"]
    z = z[i : i + 1]
    records = []
    for st in states:
        w = st["w"]
        p = st["pitch"]
        opd, _, h, _ = material_response(
            x,
            z,
            entry,
            x.array(p, dtype=x.float32),
            x.array(w["frequency"], dtype=x.float32),
            x.array(np.interp(p, PITCHES, profile), dtype=x.float32),
            row["write_nm"],
            row["pump_to_assumed_knee"],
        )
        opd = scalar(x, opd).ravel() * w["optical_pair"]
        h = float(scalar(x, h).item())
        _, _, _, line = spectral_bands(row["write_nm"], row["route"])
        alpha = [
            parameter(np.asarray(z), 16, 10, 2e4, True).item(),
            parameter(np.asarray(z), 17, 10, 1e4, True).item(),
        ]
        t = (
            line
            * np.exp(-h * np.array(alpha))
            * (1 - parameter(np.asarray(z), 18, 0, 0.08).item())
        )
        frames = []
        for eye in EYES:
            metrics, _ = render(
                w, h, carriers, opd, st["aims"], st["target"] / t[:, None], eye
            )
            for c, m in enumerate(metrics):
                for key in (
                    "marker_nW",
                    "field_nW",
                    "total_in_field_nW",
                    "ghost_nW_in_marker_aperture",
                ):
                    m[key] *= t[c]
                m["marker_nW_after_worst_archived_wavefront_and_patches"] = (
                    m["marker_nW"] * 0.51
                )
            frames.append(metrics)
        records.append(dict(eyes=frames, h_um=h * 1e6))
    return records


def run(x):
    archive = json.loads((HERE / "optical_writing_results.json").read_text())
    previous = json.loads(
        (HERE / "photorefractive_formulation_results.json").read_text()
    )
    carriers, matrices = optics(archive)
    geometry = evidence_geometry(previous)
    dose_archive = archive["calibrated_write_to_saturation"]
    z = x.array(
        qmc.Sobol(22, scramble=True, seed=607).random_base2(SOBOL_POWER),
        dtype=x.float32,
    )
    profile = profile_table(10e-6, 1e4, 10e-12, 2e-6, 1e-5)
    entries = recipes()
    rows, states, lanes = [], {}, {}
    for pump in LANES:
        tilt = geometry[pump]
        states[pump] = optical_transfer(
            matrices,
            carriers,
            tilt["common_sine_vector_shift"],
            {405: 1.68, 450: 1.66, 488: 1.65}[pump],
            pump,
        )
        less = min(st["pitch"][st["ids"]].min() for st in states[pump])
        more = max(st["pitch"][st["ids"]].max() for st in states[pump])
        direct_fraction = max(st["direct"] for st in states[pump])
        pump_at_archived_dose = dose_archive * 200
        lanes[pump] = dict(
            geometry=tilt,
            max_two_wearer_direct_fraction=direct_fraction,
            direct_in_field_pW_before_filter_at_archive_dose=direct_fraction
            * CLEAN_T
            * pump_at_archived_dose
            * AREA_3_M2
            * 1e12,
            max_in_field_unfiltered_bypass_fraction_at_archive_dose=CONTRAST_W
            / (CLEAN_T * pump_at_archived_dose * AREA_3_M2),
            pitch_range_um=[less * 1e6, more * 1e6],
            routes={},
        )
        routes = ROUTES + (("audited_488_hybrid",) if pump == 488 else ())
        for route in routes:
            bands = spectral_bands(pump, route)
            tt = np.repeat(bands[-1], 13)
            need = [
                st["opd_needed"] / (st["w"]["optical_pair"][st["ids"]] * np.sqrt(tt))
                for st in states[pump]
            ]
            lanes[pump]["routes"][route] = dict(
                lossless_film_photopic=float(CLEAN_T * (bands[1] @ bands[2])),
                filter_green_red=bands[-1].tolist(),
                fixed_matrix_balanced_opd_nm=max(np.max(a) for a in need) * 1e9,
            )
            for entry in entries:
                # The modeled line rejection uses a conservative OD6 for the
                # audited stack too. Its measured acceptance cannot pass photopic.
                for dose in (0.12, dose_archive, 0.75, 1.5):
                    rows.append(
                        score_entry(
                            x, z, entry, pump, route, dose, states[pump], bands, profile
                        )
                    )
    ranked = sorted(rows, key=lambda r: (-r["joint_margin"][2], -r["max_joint_margin"]))
    rank_by_material = [next(r for r in ranked if r["id"] == e["id"]) for e in entries]
    evidence_tier = {
        "FLEX-REF": 0,
        "QUATER-MB4": 0,
        "QUATER-OC4": 0,
        "FLEX-TNF05": 1,
        "FLEX-AIR05": 1,
        "E7-AZO1": 1,
        "F7": 2,
        "F7-AZO025": 2,
        "DIO90-RM734": 2,
        "RM734-PV": 3,
        "AZ-D": 3,
    }
    rank_by_material.sort(key=lambda row: (evidence_tier[row["id"]], ranked.index(row)))
    # Full all-pair rendering for each recipe's best spectral/dose choice,
    # plus the shared 488 nm primary lane for the experimentally anchored reference.
    checks = rank_by_material + [
        next(r for r in ranked if r["id"] == "FLEX-REF" and r["write_nm"] == 488)
    ]
    for row in checks:
        entry = next(e for e in entries if e["id"] == row["id"])
        row["all_pair_replay"] = render_representative(
            x, z, entry, row, states[row["write_nm"]], carriers, profile
        )
    return dict(
        scenarios=SCENARIOS,
        target_nW=archive["power_target_nW"],
        evidence_tier=evidence_tier,
        library_readonly=targeted_library(),
        modeled_gate_order=[
            "all desired powers",
            "sub-ms pole",
            "photopic transmission",
            "haze",
            "writer + fluorescence contrast",
            "ocular nominal screen",
        ],
        arch_pupil_m=(list(EYES)),
        archived_balanced_opd_nm=archive["selected"][
            "minimum_saturated_effective_OPD_nm"
        ],
        bands=lanes,
        recipes=entries,
        ranking=rank_by_material,
        rows=rows,
        ocular=exposure_summary(dose_archive * 200),
        isolation_audit=isolation_context(),
        evidence_gate=dict(
            passes=[],
            coefficients=[
                "Exposed-film complex index tensor at 405/450/488 nm",
                "Measured action, spatial phase and saturation under multiplexing",
                "Separate green/red loss and photopic haze",
                "Conductivity, local photovoltaic field and surface trapping",
                "Elasticity, viscosity and air/glass anchoring",
                "Phase stability, spreading and ordered recovery over repeat wipes",
                "Assembled angular and single-fault exposure",
            ],
            structural_zero_lower_bound=True,
        ),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--backend", choices=("numpy", "mlx"), default="numpy")
    cli.add_argument("--output", type=str, default=str(RESULT))
    args = cli.parse_args()
    backend = np
    if args.backend == "mlx":
        import mlx.core as mx

        mx.set_default_device(mx.gpu)
        backend = mx
    result = dict(backend=args.backend, **run(backend))
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
