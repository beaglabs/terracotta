"""Screen wet silica loading, final opal thickness and pore filling together."""

import argparse
import csv
from itertools import product
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from workspaces.optics.silica_opal import plane_fill, spectrum


PACKING = math.pi / (3 * math.sqrt(2))


def dry_structure(wet_um, solids, spacing_nm):
    thickness_um = wet_um * solids / PACKING
    return thickness_um, thickness_um * 1000 / spacing_nm


def full_coupon_transmission(front_r, front_t, angle_deg, lens_index):
    transverse = np.sin(np.radians(angle_deg))
    q_lens = np.sqrt(lens_index**2 - transverse**2)
    q_air = np.sqrt(1 - transverse**2)
    rear_r = ((q_lens - q_air) / (q_lens + q_air))**2
    return front_t * (1 - rear_r) / (1 - rear_r * front_r)


def simulate(card):
    wavelength = np.arange(card["visible_range_nm"][0], card["visible_range_nm"][1] + 1)
    i = np.flatnonzero(wavelength == card["projector_wavelength_nm"])
    if i.size != 1:
        raise ValueError("projector wavelength must be within the visible sweep")
    i = i.item()
    lens = card["substrate_index"]
    angle = card["projector_angle_deg"]
    if (card["wet_film_thickness_um"] <= 0 or lens <= 1 or not 0 <= angle < 90
            or any(not 0 < x <= PACKING for x in card["wet_silica_volume_fractions"])
            or any(not 0 <= x <= 1 for x in card["pore_water_fractions"])):
        raise ValueError("invalid film, loading, pore fraction, or lens settings")

    cases, spectra = [], []
    for diameter, fraction, water in product(
        card["sphere_diameters_nm"], card["wet_silica_volume_fractions"],
        card["pore_water_fractions"],
    ):
        spacing, coarse = plane_fill(diameter, card["slices_per_period"])
        _, fine = plane_fill(diameter, card["slices_per_period"] * 2)
        thickness, periods = dry_structure(card["wet_film_thickness_um"], fraction, spacing)
        void_index = math.sqrt((1 - water) * card["air_index"]**2 + water * card["water_index"]**2)

        curves = []
        grid_delta = 0
        for incidence in (0, angle):
            args = (void_index, lens, periods)
            reflection, transmission = spectrum(wavelength, incidence, spacing, fine, *args)
            if not np.allclose(reflection + transmission, 1, atol=1e-8, rtol=0):
                raise ValueError("opal transfer matrix failed power accounting")
            curve = full_coupon_transmission(reflection, transmission, incidence, lens)
            r0, t0 = spectrum(wavelength, incidence, spacing, coarse, *args)
            difference = abs(curve - full_coupon_transmission(r0, t0, incidence, lens))
            grid_delta = max(grid_delta, float(difference.max()))
            curves.append(curve)
        if grid_delta > .01:
            raise ValueError("opal slice resolution check failed")
        viewing, projection = curves

        channels = {}
        for key, lower, upper in (("blue", 450, 495), ("green", 495, 570), ("red", 620, 750)):
            channels[key] = float(viewing[(wavelength >= lower) & (wavelength < upper)].mean())
        case = {
            "diameter_nm": diameter, "wet_silica_volume_fraction": fraction,
            "pore_water_fraction": water, "dry_mass_balance_thickness_um": thickness,
            "optical_periods": periods, "optical_thickness_um": periods * spacing / 1000,
            "visible_mean_transmission": float(viewing.mean()),
            "visible_min_transmission": float(viewing.min()),
            "minimum_transmission_wavelength_nm": int(wavelength[np.argmin(viewing)]),
            "band_mean_transmission": channels,
            "band_mean_spread": max(channels.values()) - min(channels.values()),
            "projector_transmission": float(projection[i]),
            "max_slice_grid_difference": grid_delta,
        }
        cases.append(case)
        spectra.extend((diameter, fraction, water, int(w), float(v), float(p))
                       for w, v, p in zip(wavelength, viewing, projection))

    rankings = []
    for diameter, fraction in product(card["sphere_diameters_nm"], card["wet_silica_volume_fractions"]):
        hydration = [c for c in cases if c["diameter_nm"] == diameter
                     and c["wet_silica_volume_fraction"] == fraction]
        projector = min(c["projector_transmission"] for c in hydration)
        visible = min(c["visible_min_transmission"] for c in hydration)
        rankings.append({
            "diameter_nm": diameter,
            "wet_silica_volume_fraction": fraction,
            "worst_projector_transmission": projector,
            "worst_visible_min_transmission": visible,
            "worst_band_mean_spread": max(c["band_mean_spread"] for c in hydration),
            "minimum_of_both_transmission_metrics": min(projector, visible),
        })
    rankings.sort(key=lambda row: row["minimum_of_both_transmission_metrics"], reverse=True)
    return {"settings": card, "cases": cases, "transmission_ranking": rankings}, spectra


def plot(path, report, spectra):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 6.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    settings = report["settings"]
    wavelengths = settings["visible_range_nm"]
    colors = {diameter: color for diameter, color in
              zip(settings["sphere_diameters_nm"], ("#126b61", "#8c5334", "#55519a"))}
    low = min(settings["wet_silica_volume_fractions"])
    for diameter, color in colors.items():
        rows = [(w, v, p) for d, f, water, w, v, p in spectra
                if (d, f, water) == (diameter, low, 0)]
        axis, viewing, projector = (np.array(series) for series in zip(*rows))
        axes[0, 0].plot(axis, viewing * 100, label=f"{diameter} nm", color=color)
        axes[0, 1].plot(axis, projector * 100, label=f"{diameter} nm", color=color)
    for ax, title in zip(axes[0], ("See-through · normal incidence",
                                  f"Projector · {settings['projector_angle_deg']}° incidence")):
        ax.set(title=f"{title}\nAir-filled pores, {low:.0%} wet silica", xlim=wavelengths,
               xlabel="Wavelength (nm)", ylabel="Transmission (%)", ylim=(0, 100))
        ax.axvline(settings["projector_wavelength_nm"], color="#333", linestyle=":", linewidth=1)
        ax.legend()
        ax.grid(alpha=.2)

    for ax, metric, title in zip(
        axes[1], ("worst_projector_transmission", "worst_visible_min_transmission"),
        ("Worst projector transmission at 532 nm", "Lowest see-through transmission in visible band"),
    ):
        for diameter, color in colors.items():
            data = sorted((r["wet_silica_volume_fraction"], r[metric])
                          for r in report["transmission_ranking"] if r["diameter_nm"] == diameter)
            x, y = (np.array(series) for series in zip(*data))
            ax.plot(100*x, 100*y, "o-", color=color, label=f"{diameter} nm")
        ax.set(title=title, xlabel="Wet silica (vol%)", ylabel="Transmission (%)", ylim=(0, 100))
        ax.grid(alpha=.2)
        ax.legend()
    figure.suptitle("Silica opal mixture screen")
    figure.savefig(path, dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        card = json.loads(args.card.read_text())
        report, spectra = simulate(card)
        args.out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".opal-mixture-", dir=args.out) as tmp:
            scratch = Path(tmp)
            result = scratch / "results"
            result.mkdir()
            (result / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            with (result / "spectra.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("diameter_nm", "wet_silica_volume_fraction", "pore_water_fraction",
                                 "wavelength_nm", "visible_transmission", "projector_angle_transmission"))
                writer.writerows(spectra)
            plot(result / "mixture-screen.png", report, spectra)
            manifest = {"schema_version": 1, "stage": "optics", "artifact_kind": "opal_mixture_screen",
                        "experiment": card, "files": ["summary.json", "spectra.csv", "mixture-screen.png"]}
            (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            destination = args.out / scratch.name.removeprefix(".")
            result.rename(destination)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(destination)


if __name__ == "__main__":
    main()
