"""Exact scalar phase-screen Fourier interference for independent in-plane grating drives."""

import json
from pathlib import Path

import numpy as np

N = 512
# All 12 vectors produce output in one off-axis order group. Ratio of horizontal
# carrier to lattice spacing matches a 15 degree carrier and near 3 degree pitch.
MODES = np.array(
    [
        (-16, -8),
        (-16, 0),
        (-17, 8),
        (-24, -8),
        (-23, 0),
        (-24, 9),
        (-32, -9),
        (-32, 1),
        (-31, 8),
        (-40, -8),
        (-39, 0),
        (-40, 8),
    ]
)
XS, YS = np.meshgrid(np.arange(N) * 2 * np.pi / N, np.arange(N) * 2 * np.pi / N)
PHASES = np.array([kx * XS + ky * YS for kx, ky in MODES])


def measure(amplitudes, phases):
    delta = np.einsum("i,ijk->jk", amplitudes, np.cos(PHASES + phases[:, None, None]))
    p = abs(np.fft.fft2(np.exp(1j * delta)) / (N * N)) ** 2
    assert abs(p.sum() - 1) < 1e-12
    desired = p[MODES[:, 1], MODES[:, 0]]
    x, y = np.meshgrid(np.fft.fftfreq(N) * N, np.fft.fftfreq(N) * N)
    usable = (x >= -45) & (x <= -11) & (abs(y) <= 12)
    unwanted = max(0, float(p[usable].sum() - desired.sum()))
    return desired, unwanted, float(p[0, 0])


def run():
    rng = np.random.default_rng(1235)
    seed_outputs = []
    for radians in (0.025, 0.05, 0.1, 0.2, 0.4):
        results = []
        for seed in range(4):
            phases = rng.uniform(0, 2 * np.pi, len(MODES))
            a = np.full(len(MODES), radians)
            p, ghost, dc = measure(a, phases)
            jacobian = []
            for i in range(len(a)):
                b = a.copy()
                b[i] *= 1.01
                jacobian.append((measure(b, phases)[0] - p) / (a[i] * 0.01))
            jac = np.array(jacobian).T
            s = np.linalg.svd(jac, compute_uv=False)
            results.append(
                dict(
                    seed=seed,
                    relative_smallest_sv=float(s[-1] / s[0]),
                    target_efficiency=float(p.sum()),
                    ghost_over_target=ghost / p.sum(),
                    carrier_efficiency=dc,
                    max_relative_offdiagonal=float(
                        abs(jac - np.diag(jac.diagonal())).max()
                        / abs(jac.diagonal()).mean()
                    ),
                )
            )
        seed_outputs.append(dict(radians_per_mode=radians, results=results))
    return seed_outputs


if __name__ == "__main__":
    out = run()
    Path(__file__).with_name("multitone_results.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    for row in out:
        rs = row["results"]
        print(
            row["radians_per_mode"],
            min(r["relative_smallest_sv"] for r in rs),
            max(r["ghost_over_target"] for r in rs),
            max(r["max_relative_offdiagonal"] for r in rs),
        )
