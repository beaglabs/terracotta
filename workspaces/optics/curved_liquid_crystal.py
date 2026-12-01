"""Meridional steering and conversion screen for an aligned reactive-mesogen coating."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from .liquid_screen import polarization_grating


def evaluate(card):
    radius = card["surface_radius_mm"]
    half_width = card["patch_width_mm"] / 2
    if not 0 < half_width < radius:
        raise ValueError("patch half-width must lie between zero and the surface radius")
    x = np.linspace(-half_width, half_width, 1001)
    # Positive surface sag gives a normal tilted away from the positive x axis.
    theta = -np.arcsin(x / radius)
    incident, target = np.radians([
        card["incident_air_equivalent_angle_deg"], card["target_air_angle_deg"],
    ])
    local_input = np.sin(incident - theta)
    # Tangential momentum in units of the vacuum wavenumber. The difference
    # of the two plane-wave phases evaluated on the surface defines the mask.
    tailored = np.sin(target - theta) - local_input
    constant = np.sin(target) - np.sin(incident)
    wavelength_um = card["wavelength_nm"] / 1000
    periods = wavelength_um / np.abs(tailored)
    weights = np.cos(incident - theta) / np.cos(theta)
    fitted = {}
    for label, gradient in (
        ("unpatterned", 0), ("constant_arc_pitch", constant), ("curvature_compensated", tailored),
    ):
        lateral = local_input + gradient
        propagates = np.abs(lateral) <= 1
        angle = np.degrees(theta + np.arcsin(np.clip(lateral, -1, 1)))
        error = np.abs(angle - card["target_air_angle_deg"])
        within = propagates & (error <= card["acceptance_half_angle_deg"])
        fitted[label] = {
            "outgoing_angle_span_deg": [float(angle[propagates].min()), float(angle[propagates].max())]
            if propagates.any() else None,
            "incident_ray_weight_in_target_bin_fraction": float(np.average(within, weights=weights)),
        }

    # A zero-mean Gaussian director error with phase multiplier two reduces
    # the coherent intensity by |E[exp(2i*error)]|².
    local_angle = np.degrees(incident - theta)
    conversion = []
    for thickness in card["dry_thickness_um"]:
        ideal = np.array([
            polarization_grating(angle, wavelength_um, thickness, card["ordinary_index"],
                                 card["birefringence"], card["substrate_index_for_conversion_proxy"])
            ["matched_circular"]
            for angle in local_angle
        ])
        for rms in card["director_rms_error_deg"]:
            proxy = ideal * np.exp(-4 * np.radians(rms)**2)
            conversion.append({
                "dry_thickness_um": thickness,
                "assumed_director_rms_error_deg": rms,
                "minimum_coherent_conversion_proxy_fraction": float(proxy.min()),
                "mean_coherent_conversion_proxy_fraction": float(np.average(proxy, weights=weights)),
            })
    return {
        "card": card,
        "model": (
            "One meridian, specified incident tangential phase at the coating, air-side readout, "
            "local thin-retarder proxy for matched circular polarization. "
            "Substrate propagation, assembly kinetics, diffraction spot width and actual material "
            "parameters require separate characterization."
        ),
        "tailored_director_period_range_um": [float(periods.min()), float(periods.max())],
        "steering": fitted,
        "conversion_sensitivity": conversion,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = evaluate(json.loads(args.card.read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="curved-liquid-crystal-", dir=args.out))
    destination = directory / "summary.json"
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(destination)


if __name__ == "__main__":
    main()
