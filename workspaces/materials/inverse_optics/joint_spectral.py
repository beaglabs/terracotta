"""Spectral and exposure budgets kept separate from visible-output contrast."""

import json
from pathlib import Path

import numpy as np

from .isolation.study import limits

HERE = Path(__file__).resolve().parent
AREA_7_M2 = np.pi * 0.0035**2
AREA_3_M2 = np.pi * 0.0015**2
NOMINAL_READ_W_PER_3MM = 0.001
CLEAN_T = 0.92
LANES = (405, 450, 488)
CONTRAST_W = 5.82e-12


def evidence_geometry(previous):
    return {
        int(r["wavelength_nm"]): r["best_common_tilt_with_at_least_90pct_depth_overlap"]
        for r in previous["isolation"]["wavelength_cases"]
        if r["wavelength_nm"] in LANES
    }


def spectral_bands(pump, route):
    wave, w = np.loadtxt(
        HERE / "cie_d65_photopic_weights.csv", delimiter=",", unpack=True
    )
    if route == "audited_488_hybrid":
        from .isolation.study import absorb
        from .isolation.filters import stack

        filt = absorb(wave, 0, 8.9) * np.mean(
            [stack(np, wave, 0, 1.68, 495, 76, 0, p)[0] for p in ("s", "p")], axis=0
        )
    elif route == "line_filter_requirement":
        # This is a design target for an assembled filter, not a stock-part claim.
        sigma = {405: 9, 450: 13, 488: 14}[pump] / 2.355
        filt = 0.97 * (1 - np.exp(-0.5 * ((wave - pump) / sigma) ** 2) * (1 - 1e-6))
    else:
        filt = np.ones_like(wave)
    # Retain both integrated operator and exact read line samples.
    return wave, w, filt, np.interp([530, 625], wave, filt)


def exposure(
    pump,
    pump_w_m2,
    writer_transfer,
    zero_order,
    fluorescence,
    read_power_per_color=NOMINAL_READ_W_PER_3MM,
):
    """Conservative co-located CW small-source screen, 7 mm aperture, one hour.

    Returned screens are partial radiometric calculations, not classifications.
    The total includes both undiffracted read carriers and the desired orders.
    """
    incident = pump_w_m2 * AREA_7_M2
    read_total = 2 * read_power_per_color * AREA_7_M2 / AREA_3_M2
    dark = limits(pump)["3600"]
    green = limits(530)["3600"]["photochemical_W"]
    thermal = dark["thermal_W"]
    writer = incident * writer_transfer
    read_residual = read_total * zero_order
    # Worst simple sum at the same retinal site, and small-source accounting
    # for the accepted wavelength range without relying on source subtenses.
    useful = 1e-7  # two-color rounded-up useful frame target over a 3 mm pupil
    thermal_ratio = (writer + read_residual + fluorescence + useful) / thermal
    photo_ratio = (
        writer / dark["photochemical_W"]
        + (0.5 * read_residual + fluorescence + useful) / green
    )
    return dict(
        writer_7mm_W=writer,
        read_zero_orders_7mm_W=read_residual,
        thermal_sum_fraction=thermal_ratio,
        photochemical_sum_fraction=photo_ratio,
        writer_limit_W=dark["photochemical_W"],
        thermal_limit_W=thermal,
        direct_unblocked_7mm_writer_W=incident,
        direct_unblocked_7mm_read_W=read_total,
    )


def exposure_summary(pump_w_m2):
    full = dict()
    for nm in LANES:
        cases = {
            name: exposure(nm, pump_w_m2, tr, rd, 0)
            for name, tr, rd in (
                ("unfiltered", 1.0, 1.0),
                ("writer_stop_missing_only", 1.0, 0.001),
                ("read_stop_missing_only", 1e-6, 1.0),
                ("nominal_screen_assumption", 1e-6, 0.001),
                ("both_missing", 1.0, 1.0),
            )
        }
        full[str(nm)] = cases
    return dict(
        cases=full,
        assumed_read_zero_order_fraction=0.001,
        aperture_mm=7,
        duration_s=3600,
        source="https://www.icnirp.org/cms/upload/publications/ICNIRPLaser180gdl_2013_2020.pdf",
        design_basis="Continuous small-source screen with co-location. Angular subtense, repetition/pulse structure, actual spatial coincidence, source tails, all-path radiometry, fault behavior and accessible-emission classification remain open.",
    )


def isolation_context():
    audit = json.loads((HERE / "isolation/budget.json").read_text())
    paths = audit["conditional_combinations"]
    return dict(
        archived_3mm_hybrid_W=paths["3mm_hybrid_8.9"]["total_with_budgets_W"],
        archived_7mm_hybrid_W=paths["7mm_hybrid_8.9"]["total_with_budgets_W"],
        archived_7mm_unblocked_W=paths["7mm_hybrid_8.9"]["max_trace_unblocked_W"],
        light_tight_housing_bypass_is_specification=True,
    )
