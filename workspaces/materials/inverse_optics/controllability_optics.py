"""Inverse benchmark in fitted angular basis and converged tensor Maxwell cells."""

import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls, brentq
from scipy.special import jv

from workspaces.materials.vector_film import solve

HERE = Path(__file__).resolve().parent
AXIS = np.linspace([-6.0, -4.0], [6.0, 4.0], 97)
WAVES = np.array([530e-9, 625e-9])
NODES = np.array([(x, y) for y in (-8 / 3, 0, 8 / 3) for x in (-4.5, -1.5, 1.5, 4.5)])
MARKER_FWHM = 0.25


def angular_grid():
    x, y = np.meshgrid(AXIS[:, 0], np.linspace(-4, 4, 65))
    return np.stack([x, y], axis=-1)


def gaussian(points, centers, width):
    squared = np.sum((points[..., None, :] - centers) ** 2, axis=-1)
    return np.exp(-4 * np.log(2) * squared / width**2)


def tensor_cell(wave, period, thickness, rotation, harmonic):
    samples = 64
    n_o, n_e = (1.5291, 1.7579) if wave < 600e-9 else (1.5196, 1.7321)
    theta = np.pi / 4 + rotation * np.cos(np.arange(samples) * (2 * np.pi / samples))
    director = np.stack([np.cos(theta), np.sin(theta), np.zeros(samples)], axis=1)
    eps = (
        n_o**2 * np.eye(3)[None, :, :]
        + (n_e**2 - n_o**2) * director[:, :, None] * director[:, None, :]
    )
    _, _, transmission, closure = solve(
        np.repeat(eps[None, :, :, :], int(np.ceil(thickness / 0.12e-6)), axis=0),
        period,
        thickness,
        wave,
        15,
        harmonic,
    )
    # Incident light linearly polarized along y. Includes converted polarization.
    output = abs(transmission[harmonic - 1, :, 1]) ** 2
    return float(output.sum()), float(output[0]), float(closure)


def inverse():
    grid = angular_grid()
    x, y = np.moveaxis(grid, -1, 0)
    points = grid.reshape(-1, 2)
    targets = np.array(
        [
            0.45 + 0.80 * np.exp(-((x - 2.4) ** 2 + (y - 1.4) ** 2) / 12),
            0.12
            + 0.85 * np.exp(-((x + 2.2) ** 2 + (y + 0.5) ** 2) / 9)
            + 0.30 * np.exp(-((x - 3.2) ** 2 + (y + 0.8) ** 2) / 3),
        ]
    )
    profiles = gaussian(points, NODES, 3.6)
    weights = []
    error = []
    for target in targets:
        coef = nnls(profiles, target.ravel())[0]
        estimate = profiles @ coef
        weights.append(coef)
        error.append(
            float(np.linalg.norm(estimate - target.ravel()) / np.linalg.norm(target))
        )
    # Original peak Weber budget normalized by each target's own peak.
    weights = np.asarray(weights) / targets.max(axis=(1, 2))[:, None]
    budgets = json.loads((HERE / "acoustic_results.json").read_text())[
        "target_pupil_nW"
    ]
    budgets = np.array(budgets) * 1e-9
    feature_power = np.column_stack([weights * budgets[:, 1, None], budgets[:, 0]])
    optical_scale = 0.001 * 0.5

    # Optimize peak OPD with positive dwell; KKT solution uses all frame time.
    # Solve with the finite Bessel response, independently from the weak limit.
    def dwell_for(opd):
        eta = jv(1, 2 * np.pi * opd / WAVES) ** 2
        return feature_power / (optical_scale * eta[:, None])

    peak = brentq(lambda opd: dwell_for(opd).sum() - 1, 1e-12, 40e-9, xtol=1e-16)
    dwell = dwell_for(peak)
    equal = np.max(
        (WAVES[:, None] / np.pi) * np.sqrt(26 * feature_power / optical_scale)
    )
    coh = np.array([0.886 * WAVES / np.deg2rad(a) for a in (0.25, 3.6)])
    points_eval = []
    for wave in WAVES:
        for period in (1.46e-6, 2.12e-6, 4.04e-6):
            for thickness in (0.4e-6, 2e-6, 8e-6):
                rcwa = [tensor_cell(wave, period, thickness, 0.025, b) for b in (3, 5)]
                gain = (
                    np.sqrt(rcwa[1][0]) * wave / np.pi / 0.025
                )  # OPD metres / director radian
                points_eval.append(
                    dict(
                        wavelength_nm=wave * 1e9,
                        period_um=period * 1e6,
                        thickness_um=thickness * 1e6,
                        efficiency=rcwa[1][0],
                        cross_polar=rcwa[1][1],
                        director_OPD_nm_per_rad=gain * 1e9,
                        energy_residual=rcwa[1][2],
                        refinement_abs=abs(rcwa[0][0] - rcwa[1][0]),
                    )
                )
    overlap_amplitude = {0.4e-6: 0.94, 2e-6: 0.949, 8e-6: 0.75}
    levels = []
    for i, wave in enumerate(WAVES):
        for h in (0.4e-6, 2e-6, 8e-6):
            tensor_gain = (
                min(
                    row["director_OPD_nm_per_rad"]
                    for row in points_eval
                    if abs(row["wavelength_nm"] - wave * 1e9) < 1e-6
                    and abs(row["thickness_um"] - h * 1e6) < 1e-9
                )
                * 1e-9
            )
            # Weak inverse over a normalized, explicit cost metric. Dimensionless
            # controls are measured against 10 nm relief, .01 index, 0.05 rad,
            # and 1% constituent contrast with a .12 index difference.
            scalar_overlap = overlap_amplitude[h]
            gain = np.array(
                [0.396 * 10e-9, 0.01 * h, 0.05 * tensor_gain, 0.01 * 0.12 * h]
            ) * np.array([0.94, scalar_overlap, 1, scalar_overlap])
            solution = peak * gain / (gain @ gain)
            levels.append(
                dict(
                    wavelength_nm=wave * 1e9,
                    thickness_um=h * 1e6,
                    single_mechanism_nm_relief=peak / gain[0] * 10,
                    single_mechanism_index=peak / gain[1] * 0.01,
                    single_mechanism_director_deg=float(
                        np.rad2deg(0.05 * peak / gain[2])
                    ),
                    single_mechanism_concentration_fraction=peak / gain[3] * 0.01,
                    jointly_scaled_commands=solution.tolist(),
                    normalized_resource_norm=float(np.linalg.norm(solution)),
                )
            )
    return dict(
        grid=grid,
        targets=targets,
        weights=weights,
        budgets=budgets,
        report=dict(
            field_ideal_nrmse=error,
            field_weights=weights.tolist(),
            target_frame_power_nW=(feature_power * 1e9).tolist(),
            marker_and_field_coherent_width_um=(coh * 1e6).tolist(),
            optimal_conditional_peak_OPD_nm=peak * 1e9,
            equal_slot_OPD_nm=equal * 1e9,
            optimal_dwell_us=(dwell / 60 * 1e6).tolist(),
            phase_space=levels,
            tensor_cells=points_eval,
            joint_cost_basis=[
                "10 nm relief",
                "0.01 isotropic index",
                "0.05 rad director tilt",
                "0.01 volume fraction",
            ],
        ),
    )


def tensor_fdtd_check():
    """Independent Meep audit of the weak director grating."""
    from .maxwell import Cell, fdtd

    h, wave, period = 0.4, 0.530, 2.12
    shape = Cell(
        wavelength=wave,
        period=period,
        thickness=h,
        modulation=0,
        glass=1.50,
        liquid=1.63,
    )
    rcwa = tensor_cell(wave * 1e-6, period * 1e-6, h * 1e-6, 0.025, 5)
    rows = [
        dict(
            mesh_per_period=m, **fdtd(shape, "TE", m, director=(1.5291, 1.7579, 0.025))
        )
        for m in (120, 192)
    ]
    return dict(tensor_RCWA_with_rear_surface=rcwa, FDTD_before_rear_surface=rows)


if __name__ == "__main__":
    import argparse
    import sys
    from contextlib import redirect_stdout

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        check = tensor_fdtd_check()
    rendered = json.dumps(check, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
