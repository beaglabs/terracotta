"""Screen axial Bragg response of an ideal dried colloidal silica opal."""

import argparse
import csv
import json
from pathlib import Path
import tempfile

import numpy as np


def silica_index(wavelength_nm):
    # Malitson's fused silica coefficients, with wavelengths in micrometers.
    square = (np.asarray(wavelength_nm) / 1000)**2
    b = (.6961663, .4079426, .8974794)
    c = (.0684043, .1162414, 9.896161)
    return np.sqrt(1 + sum(bi * square / (square - ci**2) for bi, ci in zip(b, c)))


def plane_fill(diameter_nm, slices):
    """Planar average of close-packed sphere cross sections along FCC [111]."""
    spacing = np.sqrt(2 / 3) * diameter_nm
    period_axis = ((np.arange(slices) + .5) / slices - .5) * spacing
    center_distances = period_axis[:, None] - spacing * np.arange(-1, 2)
    cross_sections = np.pi * np.maximum((diameter_nm / 2)**2 - center_distances**2, 0)
    cell_area = np.sqrt(3) * diameter_nm**2 / 2
    return spacing, cross_sections.sum(axis=1) / cell_area


def spectrum(wavelength, angle_deg, spacing, fill, void, substrate, periods):
    """TE transfer matrix for air, axial coating, and a glass half-space."""
    transverse = np.sin(np.radians(angle_deg))
    q_in = np.sqrt(1 - transverse**2)
    q_out = np.sqrt(substrate**2 - transverse**2)
    epsilon = silica_index(wavelength)**2
    matrix = np.broadcast_to(np.eye(2), (len(wavelength), 2, 2)).astype(complex).copy()
    tail = matrix.copy()
    whole_periods = int(periods)
    tail_slices = (periods - whole_periods) * len(fill)

    def layer_matrix(q, phase):
        layer = np.empty_like(matrix)
        layer[:, 0, 0] = layer[:, 1, 1] = np.cos(phase)
        layer[:, 0, 1] = 1j * np.sin(phase) / q
        layer[:, 1, 0] = 1j * np.sin(phase) * q
        return layer

    for index, fraction in enumerate(fill):
        q = np.sqrt(fraction * epsilon + (1 - fraction) * void**2 - transverse**2)
        phase = 2 * np.pi * q * spacing / len(fill) / wavelength
        layer = layer_matrix(q, phase)
        matrix = layer @ matrix
        portion = min(1, tail_slices - index)
        if portion > 0:
            tail = (layer if portion == 1 else layer_matrix(q, phase * portion)) @ tail
    stack = tail @ np.linalg.matrix_power(matrix, whole_periods)
    launch = stack @ np.array([1, q_in])
    return_wave = stack @ np.array([1, -q_in])
    reflection = (q_out * launch[:, 0] - launch[:, 1]) / (
        return_wave[:, 1] - q_out * return_wave[:, 0])
    transmission = launch[:, 0] + reflection * return_wave[:, 0]
    return abs(reflection)**2, abs(transmission)**2 * q_out / q_in


def screen(card):
    settings = card["optical_screen"]
    coating = card["dry_coating"]
    wavelength = np.arange(settings["wavelength_min_nm"], settings["wavelength_max_nm"] + 1,
                           settings["wavelength_step_nm"])
    angle = settings["incidence_deg"]
    projector = settings["projector_wavelength_nm"]
    index = np.flatnonzero(wavelength == projector)
    if len(index) != 1 or not 0 <= angle < 90:
        raise ValueError("include the projector wavelength and use an incidence below 90 degrees")
    i = index.item()
    summaries, rows = [], []
    cases = {"dry": coating["void_index"], "infiltrated": card["sensitivity"]["infiltrated_void_index"]}
    for diameter in card["suspension"]["nominal_diameters_nm"]:
        spacing, fill = plane_fill(diameter, settings["slices_per_period"])
        _, fine = plane_fill(diameter, 2 * settings["slices_per_period"])
        for name, void in cases.items():
            arguments = (void, coating["lens_index"], coating["layer_periods"])
            coarse_r, _ = spectrum(wavelength, angle, spacing, fill, *arguments)
            reflection, transmission = spectrum(wavelength, angle, spacing, fine, *arguments)
            balance_error = float(np.max(abs(reflection + transmission - 1)))
            discretization_error = float(np.max(abs(reflection - coarse_r)))
            if balance_error > 1e-8 or discretization_error > .01:
                raise ValueError(f"Optical screen did not converge for {diameter} nm {name}")
            average_index_sq = fine.mean() * silica_index(projector)**2 + (1 - fine.mean()) * void**2
            estimate = 2 * spacing * np.sqrt(average_index_sq - np.sin(np.radians(angle))**2)
            band = np.where(abs(wavelength - estimate) <= estimate * .1)[0]
            if not len(band):
                raise ValueError("wavelength range must cover the predicted first Bragg band")
            peak = band[np.argmax(reflection[band])]
            summaries.append({
                "sphere_diameter_nm": diameter,
                "void_state": name,
                "fcc_111_spacing_nm": float(spacing),
                "bragg_peak_nm": int(wavelength[peak]),
                "bragg_peak_reflectance": float(reflection[peak]),
                "projector_reflectance": float(reflection[i]),
                "projector_forward_transmission_into_lens": float(transmission[i]),
                "max_balance_error": balance_error,
                "max_slice_grid_difference": discretization_error,
            })
            rows.extend(zip([diameter]*len(wavelength), [name]*len(wavelength),
                            wavelength, reflection, transmission))
    return {
        "model": "plane-averaged ideal FCC silica opal with a lens half-space",
        "projector_incidence_deg": angle, "projector_wavelength_nm": projector,
        "can_model_target_steering": False,
        "cases": summaries,
    }, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        card = json.loads(args.card.read_text())
        report, rows = screen(card)
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".silica-opal-", dir=args.out) as tmp:
            scratch = Path(tmp)
            result = scratch / "results"
            result.mkdir()
            (result / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            with (result / "spectra.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("diameter_nm", "void_state", "wavelength_nm",
                                 "reflectance", "transmission_into_lens"))
                writer.writerows(rows)
            manifest = {"schema_version": 1, "stage": "optics", "artifact_kind": "silica_opal_screen",
                        "experiment": card, "files": ["summary.json", "spectra.csv"]}
            (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            destination = args.out / scratch.name.removeprefix(".")
            result.rename(destination)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
