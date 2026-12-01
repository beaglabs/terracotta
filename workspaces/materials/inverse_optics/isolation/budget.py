"""Parallel leakage paths and alignment limits for the 488 nm isolation audit."""

import json
from pathlib import Path
import numpy as np
from .study import absorb

HERE = Path(__file__).resolve().parent


def analyze(data):
    launch = data["writer_W"]
    target = data["contrast_W"]
    architectures = {}
    for diameter in (3, 7):
        group = [r["peaks"] for r in data["ray_paths"] if r["pupil_mm"] == diameter]
        worst = lambda k: max(p[k]["W"] for p in group)
        # Pupil solid angle from closest radiating plane of each category. Allow on-axis scatter.
        radius = diameter / 2
        lens_view = radius**2 / (12**2 + radius**2)
        absorbed_scatter = 1e-2 * launch * lens_view
        for d in (2.9, 5.9, 8.9):
            slab = float(absorb(488, 0, d))
            for name in ("absorber", "hybrid") if d in (2.9, 8.9) else ("absorber",):
                direct = worst(f"{name}_{d}_W")
                first = worst("reflect_all") * slab
                # First reflected ray is explicit. Later collinear returns assume full re-overlap,
                # R_glass<=0.20 and front R_filter<=1. No reflected component cancellation credit.
                periodic = first / (1 - np.sqrt(0.20)) ** 2
                elastic = (
                    np.sqrt(direct) + np.sqrt(periodic)
                ) ** 2 + absorbed_scatter * slab
                # Budgets are engineering sensitivities expressed in pupil watts relative to launch.
                # Spatial bypass, passband ASE and shifted light add as independent leakage powers.
                # A same-wavelength coherent bypass is separately combined in the field bound.
                blue_seam = 1e-11 * launch
                passband_source = 3e-11 * launch
                converted = 3e-11 * launch
                coherent = (np.sqrt(elastic) + np.sqrt(blue_seam)) ** 2
                total = coherent + passband_source + converted
                full_capture = (
                    (np.sqrt(launch * slab) / (1 - np.sqrt(0.20)) + np.sqrt(blue_seam))
                    ** 2
                    + passband_source
                    + converted
                )
                architectures[f"{diameter}mm_{name}_{d}"] = dict(
                    direct_W=direct,
                    first_return_W=first,
                    elastic_all_W=elastic,
                    total_with_budgets_W=total,
                    all_launch_through_slab_W=full_capture,
                    all_launch_direct_only_W=launch * slab,
                    hypothetical_bypass_W=blue_seam,
                    hypothetical_source_tail_W=passband_source,
                    hypothetical_conversion_W=converted,
                    max_trace_unblocked_W=worst("direct_all"),
                    max_trace_unblocked_in_field_W=worst("direct_field"),
                    max_filter_miss_W=worst("direct_outside_filter"),
                    rejection_dB_relative_original=float(
                        10 * np.log10(187.185e-6 / total)
                    ),
                    contrast_margin_dB=float(10 * np.log10(target / total)),
                    point_exposure_margin_dB=float(
                        10 * np.log10(data["limits_488"]["3600"]["screening_W"] / total)
                    ),
                )
    t = 10 ** (-7.5)
    phase = 2 * np.sqrt(t)
    return dict(
        three_leakage_budget_fractions_of_launch=[1e-11, 3e-11, 3e-11],
        conditional_combinations=architectures,
        max_total_fraction_for_contrast=target / launch,
        max_local_emission_yield_if_lambertian_one_side=dict(
            at_liquid_12mm=float(target / (launch * (1.5**2 / (12**2 + 1.5**2)))),
            at_back_filter_2mm=float(target / (launch * (1.5**2 / (2**2 + 1.5**2)))),
        ),
        cancellation=dict(
            equal_beam_relative_amplitude_tolerance=phase,
            phase_rad=phase,
            path_rms_nm=phase * 488 / (2 * np.pi),
            angle_tolerance_nrad=np.sqrt(48 * t) * 488e-9 / (0.007 * 2 * np.pi) * 1e9,
        ),
        polarization=dict(
            axis_error_deg=np.rad2deg(np.sqrt(t)), scrambled_allowed_fraction=2 * t
        ),
    )


if __name__ == "__main__":
    data = json.loads((HERE / "results_cpu.json").read_text())
    out = analyze(data)
    (HERE / "budget.json").write_text(json.dumps(out, indent=2) + "\n")
    for key, r in out["conditional_combinations"].items():
        print(
            key,
            "pW",
            r["total_with_budgets_W"] * 1e12,
            "dB",
            r["rejection_dB_relative_original"],
        )
