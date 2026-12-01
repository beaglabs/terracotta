"""CPU simulation of a thin phase film at the entrance pupil of a model eye."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class Settings:
    grid: int = 256
    iterations: int = 65
    seed: int = 23
    wavelength_nm: float = 532.0
    focal_length_mm: float = 17.0
    pupil_mm: float = 3.0
    window_mm: float = 4.0
    host_index: float = 1.34
    inclusion_index: float = 1.48
    sites_per_cell: int = 256
    figure_error_nm: float = 35.0
    eye_aberration_nm: float = 120.0

    @property
    def film_thickness_nm(self):
        # Choose the synthetic thickness to allow one full transmission phase turn.
        return self.wavelength_nm / (self.inclusion_index - self.host_index)


@dataclass(frozen=True)
class Film:
    occupied: np.ndarray
    phase: np.ndarray


def pupil_grid(settings):
    x = (np.arange(settings.grid) - settings.grid // 2) * (
        settings.window_mm / settings.grid
    )
    x, y = np.meshgrid(x, x)
    pupil = x**2 + y**2 <= (settings.pupil_mm / 2) ** 2
    return x, y, pupil


def focal_field(pupil_field):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil_field), norm="ortho"))


def target_image(size):
    # An off-axis arrow keeps the target away from the undiffracted DC spot.
    y, x = np.indices((size, size)) / size
    shaft = (x >= .62) & (x <= .81) & (abs(y - .50) <= .027)
    head = (x > .81) & (x <= .92) & (abs(y - .50) <= .92 - x)
    return shaft | head


def design_phase(target, pupil, settings):
    rng = np.random.default_rng(settings.seed)
    phase = rng.uniform(0, 2 * np.pi, pupil.shape)
    # Gerchberg–Saxton alternating constraints in the focal and pupil planes.
    for _ in range(settings.iterations):
        image = focal_field(pupil * np.exp(1j * phase))
        target_field = target * np.exp(1j * np.angle(image))
        field = np.fft.fftshift(
            np.fft.ifft2(np.fft.ifftshift(target_field), norm="ortho")
        )
        phase = np.angle(field)
    return phase % (2 * np.pi)


def sample_film(design, settings, vacancy, rng):
    # Scalar surrogate: linear mixing of squared indices, then thin-film OPD.
    # Invert that relation to obtain the occupancy required by the designed phase.
    contrast = settings.inclusion_index**2 - settings.host_index**2
    required_index = settings.host_index + (
        design * settings.wavelength_nm / (2 * np.pi * settings.film_thickness_nm)
    )
    fill = np.clip((required_index**2 - settings.host_index**2) / contrast, 0, 1)
    occupancy = rng.binomial(settings.sites_per_cell, fill * (1 - vacancy))
    actual_index = np.sqrt(
        settings.host_index**2 + contrast * occupancy / settings.sites_per_cell
    )
    opd_nm = (actual_index - settings.host_index) * settings.film_thickness_nm
    return Film(occupancy, opd_nm * (2 * np.pi / settings.wavelength_nm))


def rms_opd(shape, pupil, rms_nm, rng):
    error = gaussian_filter(rng.standard_normal(shape), sigma=shape[0] / 32)
    error -= error[pupil].mean()
    return error * (rms_nm / error[pupil].std())


def image_intensity(pupil, phase):
    return abs(focal_field(pupil * np.exp(1j * phase))) ** 2


def metrics(image, target):
    measured = image.ravel()
    desired = target.ravel().astype(float)
    measured_centered = measured - measured.mean()
    desired_centered = desired - desired.mean()
    correlation = np.dot(measured_centered, desired_centered) / (
        np.linalg.norm(measured_centered) * np.linalg.norm(desired_centered)
    )
    return {
        "target_power_fraction": float(image[target].sum() / image.sum()),
        "image_correlation": float(correlation),
    }


def simulate(settings, vacancy, trials):
    x, y, pupil = pupil_grid(settings)
    target = target_image(settings.grid)
    phase = design_phase(target, pupil, settings)
    rng = np.random.default_rng(settings.seed + 1)
    phase_per_nm = 2 * np.pi / settings.wavelength_nm

    # A synthetic astigmatism term and its conjugate correction layer.
    aberration = x**2 - y**2
    aberration *= settings.eye_aberration_nm / aberration[pupil].std()
    eye = phase_per_nm * aberration
    correction = -eye

    film = sample_film(phase, settings, vacancy, rng)
    figure_error = phase_per_nm * rms_opd(
        pupil.shape, pupil, settings.figure_error_nm, rng
    )
    film_phase = film.phase + figure_error
    images = {
        "bare_eye": image_intensity(pupil, eye),
        "ideal_corrected": image_intensity(pupil, phase + correction + eye),
        "sampled_uncorrected": image_intensity(pupil, film_phase + eye),
        "sampled_corrected": image_intensity(pupil, film_phase + correction + eye),
    }

    sweep = []
    for loss in sorted({0.0, .05, .10, .20, .30, .40, vacancy}):
        values = []
        for _ in range(trials):
            sampled = sample_film(phase, settings, loss, rng)
            error = phase_per_nm * rms_opd(pupil.shape, pupil, settings.figure_error_nm, rng)
            values.append(metrics(image_intensity(pupil, sampled.phase + error), target))
        sweep.append({
            "vacancy": loss,
            "mean": {key: float(np.mean([v[key] for v in values])) for key in values[0]},
            "std": {key: float(np.std([v[key] for v in values])) for key in values[0]},
        })

    pitch_um = settings.window_mm * 1000 / settings.grid
    retinal_pitch_um = (
        settings.wavelength_nm / 1000 * settings.focal_length_mm / settings.window_mm
    )
    report = {
        "settings": asdict(settings),
        "synthetic_film_thickness_nm": settings.film_thickness_nm,
        "pupil_sample_pitch_um": pitch_um,
        "retinal_sample_pitch_um": retinal_pitch_um,
        "example_vacancy": vacancy,
        "trials_per_vacancy": trials,
        "cases": {key: metrics(image, target) for key, image in images.items()},
        "vacancy_sweep": sweep,
    }
    maps = {
        "pupil": pupil,
        "target": target,
        "design_phase_rad": phase,
        "sampled_occupied_sites": film.occupied,
        "sampled_phase_rad": film.phase,
        "figure_error_rad": figure_error,
        "correction_phase_rad": correction,
        **images,
    }
    return report, maps


def save_figure(path, report, maps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    fig.suptitle("Holographic film in a model eye", fontsize=16)
    n = maps["pupil"].shape[0]
    step = report["retinal_sample_pitch_um"]
    extent = (-(n // 2 + .5) * step, (n - n // 2 - .5) * step)
    bounds = (*extent, *extent)
    pupil = maps["pupil"]
    phase = np.where(pupil, maps["design_phase_rad"], np.nan)
    fill = np.where(pupil, maps["sampled_occupied_sites"] /
                    report["settings"]["sites_per_cell"], np.nan)

    axes[0, 0].imshow(maps["target"], cmap="gray", origin="lower", extent=bounds)
    axes[0, 0].set_title("Retinal target")
    axes[0, 0].set_xlabel("Retinal x (µm)")
    axes[0, 0].set_ylabel("Retinal y (µm)")
    phase_plot = axes[0, 1].imshow(phase, cmap="twilight", vmin=0, vmax=2*np.pi)
    axes[0, 1].set_title("Designed phase")
    fig.colorbar(phase_plot, ax=axes[0, 1], label="rad", shrink=.72)
    fill_plot = axes[0, 2].imshow(fill, cmap="viridis", vmin=0, vmax=1)
    axes[0, 2].set_title(f"Sampled occupancy ({report['example_vacancy']:.0%} vacancy)")
    fig.colorbar(fill_plot, ax=axes[0, 2], label="occupied fraction", shrink=.72)
    for ax in (axes[0, 1], axes[0, 2]):
        ax.set_axis_off()

    sweep = report["vacancy_sweep"]
    metric = "target_power_fraction"
    sweep_ax = axes[0, 3]
    sweep_ax.errorbar(
        [100 * row["vacancy"] for row in sweep],
        [100 * row["mean"][metric] for row in sweep],
        yerr=[100 * row["std"][metric] for row in sweep],
        fmt="o-", capsize=3,
    )
    sweep_ax.set_title("Vacancy sensitivity")
    sweep_ax.set_xlabel("Missing occupied sites (%)")
    sweep_ax.set_ylabel("Power in target (%)")
    sweep_ax.set_ylim(0, 100)
    sweep_ax.grid(alpha=.25)

    labels = ("Bare eye", "Ideal corrected", "Sampled uncorrected", "Sampled corrected")
    # Shared logarithmic scale, referenced to the peak of the ideal image.
    peak = maps["ideal_corrected"].max()
    for ax, (key, value), label in zip(axes[1], report["cases"].items(), labels):
        relative_db = 10 * np.log10(np.maximum(maps[key] / peak, 1e-8))
        image_plot = ax.imshow(
            relative_db, origin="lower", extent=bounds, cmap="magma", vmin=-35, vmax=10
        )
        ax.set_title(f"{label}\n{value[metric]:.1%} of power in target")
        ax.set_xlabel("Retinal x (µm)")
    axes[1, 0].set_ylabel("Retinal y (µm)")
    fig.colorbar(image_plot, ax=axes[1, :], label="dB relative to ideal peak", shrink=.8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/film-twin"))
    parser.add_argument("--grid", type=int, default=256, help="even grid width, 64–512")
    parser.add_argument("--iterations", type=int, default=65)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--vacancy", type=float, default=.15)
    parser.add_argument("--figure-error-nm", type=float, default=35)
    parser.add_argument("--trials", type=int, default=8)
    args = parser.parse_args()
    if args.grid % 2 or not 64 <= args.grid <= 512:
        parser.error("--grid must be even and between 64 and 512")
    if not 0 <= args.vacancy <= 1:
        parser.error("--vacancy must be between 0 and 1")
    if not np.isfinite(args.figure_error_nm) or args.figure_error_nm < 0:
        parser.error("--figure-error-nm must be finite and nonnegative")
    if min(args.iterations, args.trials) < 1 or args.seed < 0:
        parser.error("--iterations and --trials must be positive and --seed nonnegative")

    settings = Settings(
        grid=args.grid, iterations=args.iterations, seed=args.seed,
        figure_error_nm=args.figure_error_nm,
    )
    report, maps = simulate(settings, args.vacancy, args.trials)
    args.out.mkdir(parents=True, exist_ok=True)
    save_figure(args.out / "reconstruction.png", report, maps)
    np.savez_compressed(args.out / "maps.npz", **maps)
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, result in report["cases"].items():
        print(f"{name:22s} {result['target_power_fraction']:6.1%} power in target")
    print(f"Results written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
