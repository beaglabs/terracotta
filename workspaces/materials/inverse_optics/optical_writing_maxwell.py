"""grcwa check of an actually generated slanted volume grating."""

import argparse
import json
from pathlib import Path
import numpy as np

from .optical_writing import NR, WAVES, choose_reference, geometry, propagation

HERE = Path(__file__).resolve().parent


def check():
    import grcwa

    rows = []
    for wavelength, n, angle in zip(WAVES, NR, (15.0, 39.0)):
        for h in (0.4e-6, 2e-6, 10e-6):
            ref = choose_reference(
                wavelength, n, angle, np.array([[-4.5, 0.0], [0.0, 0.0], [4.5, 0.0]]), h
            )
            r, b, _ = geometry(wavelength, angle, np.array([[0.0, 0.0]]), ref)
            q = b[0] - r
            period = 1 / abs(q[0])
            dn = 3e-4  # OPD up to 3 nm, near inherited requirement
            samples = [
                (17, max(8, int(np.ceil(h / 0.2e-6)))),
                (25, max(16, int(np.ceil(h / 0.1e-6)))),
            ]
            out = []
            for harmonics, layers in samples:
                p = period * 1e6
                gr = grcwa.obj(
                    harmonics,
                    [p, 0],
                    [0, p / 40],
                    1 / (wavelength * 1e6),
                    np.deg2rad(angle),
                    0.0,
                    verbose=0,
                )
                gr.Add_LayerUniform(0.0, 1.0)
                for _ in range(layers):
                    gr.Add_LayerGrid(h * 1e6 / layers, 192, 1)
                gr.Add_LayerUniform(0.0, 1.517**2)
                gr.Init_Setup()
                z = (np.arange(layers) + 0.5) * h / layers
                x = np.arange(192) * period / 192
                profile = n + dn * np.cos(
                    2 * np.pi * (q[0] * x[None, :] + q[2] * z[:, None])
                )
                gr.GridLayer_geteps((profile**2).ravel())
                gr.MakeExcitationPlanewave(1, 0, 0, 0)
                rpower, tpower = gr.RT_Solve(normalize=1, byorder=1)
                sign = int(np.sign(q[0]))
                out.append(
                    [
                        float(tpower[np.flatnonzero(gr.G[:, 0] == sign)[0]]),
                        float(tpower[np.flatnonzero(gr.G[:, 0] == -sign)[0]]),
                        float(sum(rpower + tpower) - 1),
                    ]
                )
            _, fit = propagation(wavelength, n, angle, q, h)
            estimate = 0.92 * (np.pi * dn * h / wavelength) ** 2 * fit**2
            rows.append(
                dict(
                    wavelength_nm=wavelength * 1e9,
                    carrier_deg=angle,
                    thickness_um=h * 1e6,
                    period_um=period * 1e6,
                    normal_cycles_per_mm=q[2] * 1e-3,
                    slab_order_results=out,
                    weak_grating_with_0p92_throughput=estimate,
                    exact_to_reduced_selected_power=float(out[-1][0] / estimate),
                )
            )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=HERE / "optical_writing_maxwell_results.json"
    )
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(), indent=2, allow_nan=False) + "\n")
