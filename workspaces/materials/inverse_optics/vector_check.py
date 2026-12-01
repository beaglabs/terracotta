"""Cross-check conditional scalar routing with the archived vector Maxwell solver."""

import json
from pathlib import Path
import numpy as np
from scipy.special import jv
from workspaces.materials.vector_film import solve


def run():
    carrier = 15
    device = []
    for wavelength in (530e-9, 625e-9):
        wavevector = np.sin(np.deg2rad(carrier)) - np.sin(np.deg2rad([-5.9, 0, 5.9]))
        for angle, period in zip((-5.9, 0, 5.9), wavelength / wavevector):
            for thickness in (2e-6, 10e-6, 20e-6):
                for opd in (1e-9, 20e-9):
                    profile = 1.5 + opd / thickness * np.cos(
                        np.arange(128) * 2 * np.pi / 128
                    )
                    tensor = (profile**2)[None, :, None, None] * np.eye(3)[
                        None, None, :, :
                    ]
                    estimates = []
                    for order in (4, 6):
                        kx, r, t, error = solve(
                            np.repeat(
                                tensor,
                                max(1, int(np.ceil(thickness / 0.25e-6))),
                                axis=0,
                            ),
                            period,
                            thickness,
                            wavelength,
                            carrier,
                            order,
                        )
                        forward = (abs(t) ** 2).sum(axis=(1, 2)) / 2
                        estimates.append(
                            [
                                float(forward[order - 1]),
                                float(forward[order + 1]),
                                float(forward[order]),
                                error,
                            ]
                        )
                    contrast = estimates[-1][0] / float(
                        jv(1, 2 * np.pi * opd / wavelength) ** 2
                    )
                    device.append(
                        dict(
                            wavelength_nm=round(wavelength * 1e9),
                            target_deg=angle,
                            period_um=period * 1e6,
                            thickness_um=thickness * 1e6,
                            opd_nm=opd * 1e9,
                            selected_mirror_zero_and_energy=estimates[-1],
                            vector_to_scalar_selected_order=contrast,
                            order_convergence_abs=max(
                                abs(np.array(estimates[0][:3]) - estimates[1][:3])
                            ),
                        )
                    )
    assert all(
        r["selected_mirror_zero_and_energy"][-1] < 1e-8
        and r["order_convergence_abs"] < 1e-5
        for r in device
    )
    return device


if __name__ == "__main__":
    p = Path(__file__).with_name("vector_results.json")
    result = run()
    p.write_text(json.dumps(result, indent=2) + "\n")
    print(
        len(result),
        max(r["selected_mirror_zero_and_energy"][-1] for r in result),
        max(r["order_convergence_abs"] for r in result),
        min(r["vector_to_scalar_selected_order"] for r in result),
        max(r["vector_to_scalar_selected_order"] for r in result),
    )
