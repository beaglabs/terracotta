"""Propagate envelope from the acoustic grating to displaced pupils on a curved lens."""

import numpy as np

from workspaces.optics.curved_bayfol import (
    angular_spectrum,
    prescription_path,
    retinal_field,
)


def evaluate(alpha, wavelength=530e-9, size=1024):
    # Reference 14-mm clear acoustic/optical footprint inside a 20-mm computation window.
    pitch = 0.020 / size
    axis = (np.arange(size) - size // 2) * pitch
    x, y = np.meshgrid(axis, axis)
    ap = (abs(x) <= 0.007) & (abs(y) <= 0.0065)
    background = np.sum(ap)
    f = np.fft.fftshift(np.fft.fftfreq(size, pitch))
    tx, ty = np.meshgrid(f * wavelength, f * wavelength)
    narrow = np.hypot(tx, ty) <= np.deg2rad(0.125)
    correction = prescription_path(x, y, -2, 0, 0)
    # Residual optical path of a conformally wrapped single-axis sinusoid.
    radius = 0.080
    local_radius = np.sqrt(radius**2 - y * y)
    sag = (x * x + y * y) / (radius + np.sqrt(radius**2 - x * x - y * y))
    arc = local_radius * np.arcsin(x / local_radius)
    correction += (np.cos(np.deg2rad(15)) - 1) * sag + np.sin(np.deg2rad(15)) * (
        x - arc
    )
    rng = np.random.default_rng(17)
    domains = (rng.random((40, 40)) > 0.20) * np.exp(1j * rng.normal(0, 0.4, (40, 40)))
    pixel = np.clip(np.floor((axis + 0.010) / 0.0005).astype(int), 0, 39)
    dropout = domains[pixel[:, None], pixel[None, :]]
    edge = np.exp(-alpha * np.maximum(0, x + 0.007))
    positions = (
        (0, 0),
        (-0.004, 0),
        (0.004, 0),
        (0, -0.004),
        (0, 0.004),
        (0.004, 0.004),
    )
    pupil_results = {}
    for name, transfer in (
        ("flat_phase_corrected", ap),
        ("curved_uncorrected", ap * np.exp(2j * np.pi * correction / wavelength)),
        ("discontinuous_phase_corrected", ap * dropout),
        ("edge_driven", ap * edge),
    ):
        rows = []
        for eye_relief in (0.012, 0.014, 0.018):
            field = angular_spectrum(transfer, pitch, wavelength, eye_relief)
            for px, py in positions:
                pupil = (x - px) ** 2 + (y - py) ** 2 < 0.0015**2
                focal = abs(retinal_field(field * pupil)) ** 2
                power = focal.sum()
                local_carrier = np.count_nonzero(pupil)
                rows.append(
                    dict(
                        eye_mm=[1000 * eye_relief, 1000 * px, 1000 * py],
                        pupil_power_relative_uniform_local=float(power / local_carrier),
                        marker_power_relative_uniform_local=float(
                            focal[narrow].sum() / local_carrier
                        ),
                        peak_fraction_of_pupil_power=float(
                            focal[narrow].sum() / max(power, 1e-300)
                        ),
                        integrated_transmission=float(
                            np.sum(abs(field) ** 2) / background
                        ),
                    )
                )
        pupil_results[name] = rows
    return pupil_results
