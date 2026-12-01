"""Read-only end-product screen. Run with python3 run.py --backend mlx on Metal."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from scipy.optimize import nnls
from scipy.special import jv

ROOT = Path(__file__).resolve().parent
WAVELENGTHS = np.array([530e-9, 625e-9])
PUPIL_AREA = np.pi * (1.5e-3) ** 2
SLOTS = 26


def library():
    path = ROOT.parent / "polar_fluids/materials.sqlite"
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        families = dict(
            db.execute("select family,count(*) from ls_library group by family")
        )
        schema = db.execute("pragma table_info(formulation_registry)").fetchall()
        rows = db.execute("select * from formulation_registry").fetchall()
    return dict(
        molecule_count=sum(families.values()),
        families=families,
        registry_columns=[r[1] for r in schema],
        registry=rows,
    )


def transfer():
    # Evaluate the positive cone of an optimistic, fixed, independently driven optical dictionary.
    x, y = np.meshgrid(np.linspace(-6, 6, 97), np.linspace(-4, 4, 65))
    pts = np.c_[x.ravel(), y.ravel()]
    u, v = np.meshgrid([-4.5, -1.5, 1.5, 4.5], [-8 / 3, 0, 8 / 3])
    nodes = np.c_[u.ravel(), v.ravel()]

    def spots(nodes, width):
        d2 = ((pts[:, None, :] - nodes[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-4 * np.log(2) * d2 / width**2)

    targets = np.array(
        [
            0.45 + 0.80 * np.exp(-((x - 2.4) ** 2 + (y - 1.4) ** 2) / 12),
            0.12
            + 0.85 * np.exp(-((x + 2.2) ** 2 + (y + 0.5) ** 2) / 9)
            + 0.30 * np.exp(-((x - 3.2) ** 2 + (y + 0.8) ** 2) / 3),
            0.12 + 0.8 * np.exp(-((x - 1.2 * y) ** 2) / 9),
        ]
    ).reshape(3, -1)
    fits = []
    for width in (1.8, 2.4, 3.0, 3.6, 4.2, 5.0):
        a = spots(nodes, width)
        s = np.linalg.svd(a, compute_uv=False)
        coefficients = [nnls(a, target)[0] for target in targets]
        error = [
            np.linalg.norm(a @ c - target) / np.linalg.norm(target)
            for c, target in zip(coefficients, targets)
        ]
        fits.append(
            dict(
                fwhm_deg=width,
                normalized_spectrum=(s / s[0]).tolist(),
                relative_rms=error,
                positive_weights=[c.tolist() for c in coefficients],
            )
        )
    # A held sub-grid marker exposes the difference between a steering degree of freedom and a fixed basis.
    marker = np.array([[0.72, -0.62]])
    target = spots(marker, 0.25)[:, 0]
    a = spots(nodes, 0.25)
    e = np.linalg.norm(a @ nnls(a, target)[0] - target) / np.linalg.norm(target)
    return dict(
        fixed_field_fits=fits,
        off_grid_marker_error=float(e),
        marker_deg=marker.tolist(),
    )


def physics(backend):
    if backend == "mlx":
        import mlx.core as xp

        xp.set_default_device(xp.gpu)
        if not xp.metal.is_available():
            raise RuntimeError("Metal unavailable")
    else:
        xp = np
    start = time.monotonic()
    m = np.linspace(0, 1.5, 4097, dtype=np.float32)
    t = np.arange(128, dtype=np.float32) * (2 * np.pi / 128)
    phase = xp.array(m[:, None]) * xp.cos(xp.array(t))
    # Fourier coefficient of the lossless scalar phase screen, selected order.
    j = xp.mean(xp.sin(phase) * xp.cos(xp.array(t)), axis=1)
    efficiency = np.array(j * j)
    error = float(abs(efficiency - jv(1, m) ** 2).max())
    if error > 2e-6:
        raise ValueError(f"phase screen failed Fourier/Bessel check ({error})")
    rng = np.random.default_rng(321)
    n = 32768
    # Log-uniform outcoupled power budget and thickness, independent bounds for sensitivity.
    th = np.exp(rng.uniform(np.log(2e-6), np.log(20e-6), n))
    p = np.exp(rng.uniform(np.log(0.1e-3), np.log(10e-3), n))
    throughput = rng.uniform(0.1, 0.7, n)
    background = np.array([100, 1000, 10000])
    # Rectangular order-of-magnitude patch and Gaussian beam's integrated solid angle.
    omega = np.pi * np.deg2rad(np.array([0.25, 3.6])) ** 2 / (4 * np.log(2))
    efficacy = np.array([590, 219])  # approximate photopic V(lambda)*683 lm/W
    goal = (
        background[:, None, None]
        * 0.9
        * np.array([0.25, 0.10])[None, None, :]
        * PUPIL_AREA
        * omega[None, None, :]
        / efficacy[None, :, None]
    )
    # Peak at the pupil is time multiplexed. Source budget is total non-image-bearing carrier power.
    eta = np.array(
        xp.array(goal[None, :, :, :])
        * SLOTS
        / xp.array((p * throughput)[:, None, None, None])
    )
    attainable = eta <= efficiency[-1]
    phase_needed = np.interp(eta, efficiency, m, left=0, right=np.nan)
    opd = phase_needed * WAVELENGTHS[None, None, :, None] / (2 * np.pi)
    dn = opd / th[:, None, None, None]
    lo, hi = np.sin(np.deg2rad(15)) - np.sin(np.deg2rad([6, -6]))
    period = np.array([530e-9 / hi, 625e-9 / lo])
    k = 2 * np.pi / period
    rho, gamma = 915, 0.020
    visc = 5e-6
    omega_cap = np.sqrt(gamma * k**3 / rho)
    damping = 2 * visc * k * k
    # Weak-viscosity approximation is a diagnostic only at damping > omega.
    # For the overdamped case report this ratio, not a propagation length.
    stress_10nm = gamma * k * k * 10e-9
    rows = []
    for i, bg in enumerate(background):
        for c, wave in enumerate(WAVELENGTHS):
            for j, kind in enumerate(("marker", "field")):
                q = lambda a: [
                    float(v) if np.isfinite(v) else None
                    for v in np.nanquantile(a, [0.05, 0.5, 0.95])
                ]
                rows.append(
                    dict(
                        background_cd_m2=int(bg),
                        wavelength_nm=int(round(wave * 1e9)),
                        target=kind,
                        mean_pupil_nW=float(goal[i, c, j] * 1e9),
                        phase_budget_fraction=float(attainable[:, i, c, j].mean()),
                        opd_nm_q=q(opd[:, i, c, j] * 1e9),
                        delta_n_q=q(dn[:, i, c, j]),
                    )
                )
    return dict(
        backend=backend,
        seconds=time.monotonic() - start,
        scenarios=n,
        max_Bessel_error=error,
        results=rows,
        off_axis_grating_period_um=(period * 1e6).tolist(),
        capillary_damping_ratio=(damping / omega_cap).tolist(),
        capillary_normal_stress_Pa_per_10nm=stress_10nm.tolist(),
        bulk_frequency_MHz_water=(1480 / period * 1e-6).tolist(),
        water_shear_only_loss_Np_over_12mm=(
            (2 / 3) * 1e-3 * k * k / (1000 * 1480) * 0.012
        ).tolist(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["cpu", "mlx"], default="cpu")
    args = parser.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = dict(
            optical=pool.submit(physics, args.backend),
            targets=pool.submit(transfer),
            pool=pool.submit(library),
        )
        result = {name: job.result() for name, job in jobs.items()}
    dst = ROOT / ("results_" + args.backend + ".json")
    dst.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(dst)
    print(json.dumps({k: v for k, v in result["optical"].items() if k != "results"}))
    print(
        "Library",
        result["pool"]["molecule_count"],
        "registry",
        len(result["pool"]["registry"]),
    )


if __name__ == "__main__":
    main()
