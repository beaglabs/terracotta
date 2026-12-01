"""Read-only acoustic acquisition against Terracotta's existing pupil targets."""

import argparse
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
from scipy.stats import qmc

from .acoustic_cells import CR, coupled_root, solve_cell

HERE = Path(__file__).resolve().parent
FILMS_UM = np.array([0.02, 0.05, 0.10, 0.20, 0.40, 0.8, 1.5, 2.0, 4.0, 8.0, 16.0])
PERIODS_UM = np.linspace(1.45, 4.05, 13)
CARRIER_DEG = 15.0
# Explicit reference scenario, not device measurements.
LAUNCH_PATH = 0.006
BEAM_WIDTH = 0.014
PUPIL_D = 0.003
PUPIL_CARRIER_W = 0.001
OTHER_T = 0.50
RF_TOTAL_W = 1.0
LAUNCH_EFFICIENCY = 0.10
RF_INGLASS_LOSS_M = 100.0
SLOTS = 26


def build_cells(material):
    # Latin hypercube sensitivity ranges, not posterior distributions.
    variables = qmc.LatinHypercube(7, seed=1729).random(32)
    speed = np.interp(variables[:, 0], [0, 1], material["c_range"])
    visc = material["nu_cSt"] * 1e-6 * material["rho"] * 2 ** (2 * variables[:, 1] - 1)
    bulk = 0.1 * 50 ** variables[:, 2]
    photo = 0.5 + variables[:, 3]
    wipe = 0.75 + 0.5 * variables[:, 4]
    beta = 0.6 * (2 * variables[:, 5] - 1)
    gamma = material["gamma_mNm"] * 1e-3 * (0.9 + 0.2 * variables[:, 6])
    inc = np.deg2rad(CARRIER_DEG)
    # [film, period, uncertainty, wavelength]
    shape = (len(FILMS_UM), len(PERIODS_UM), len(variables), 2)
    wet, dry, relief, fluid, surface, bound_stress = [
        np.zeros(shape, complex) for _ in range(6)
    ]
    alpha, flux, load, losses, tau, residual, boundary, pressure = [
        np.zeros(shape) for _ in range(8)
    ]
    rho, n = material["rho"], material["n"]
    for i, nominal_h in enumerate(FILMS_UM):
        for j, period in enumerate(PERIODS_UM):
            k = 2 * np.pi / (period * 1e-6)
            for s in range(len(variables)):
                h = nominal_h * 1e-6 * wipe[s]
                kh = k * h
                # Exact Stokes mobility for no slip and stress-free tangential top.
                mobility = (
                    (np.sinh(2 * kh) - 2 * kh) / (np.cosh(2 * kh) + 2 * kh * kh + 1)
                    if kh < 50
                    else 1.0
                ) / (2 * visc[s] * k)
                for c, wave in enumerate((530e-9, 625e-9)):
                    # Reference sweep uses a collinear order and extrapolates to the full period box.
                    out = np.arcsin(np.sin(inc) - wave * k / (2 * np.pi))
                    kw = (i, j, s, c)
                    r = solve_cell(
                        k,
                        h,
                        rho,
                        visc[s],
                        gamma[s],
                        speed[s],
                        n,
                        bulk[s],
                        photo[s],
                        wave,
                        inc,
                        out,
                    )
                    half = solve_cell(
                        k / 2,
                        h,
                        rho,
                        visc[s],
                        gamma[s],
                        speed[s],
                        n,
                        bulk[s],
                        photo[s],
                        wave,
                        inc,
                        out,
                    )
                    solid = beta[s] * r["glass_strain"]
                    wet[kw] = (
                        r["relief"] + r["liquid_bulk"] + r["wet_interface"] + solid
                    )
                    dry[kw] = r["dry_interface"] + solid
                    relief[kw], fluid[kw], surface[kw] = (
                        r["relief"],
                        r["liquid_bulk"],
                        r["surface"],
                    )
                    alpha[kw], flux[kw], load[kw] = (
                        r["alpha"],
                        r["flux"],
                        r["load_ratio"],
                    )
                    residual[kw] = r["energy_residual"]
                    boundary[kw] = r["boundary_residual"]
                    pressure[kw] = r["pressure_per_m"]
                    tau[kw] = 1 / (gamma[s] * k * k * mobility)
                    # Coefficient-one radiation-stress scaling, equal-power counterpropagating waves.
                    # Unknown nonlinear coupling, including exact cancellation, scales this result.
                    half_v = (CR * k / 2) * abs(half["surface"])
                    losses[kw] = half["alpha"]
                    bound_stress[kw] = rho * half_v**2 / (half["flux"] * BEAM_WIDTH)
    return dict(
        wet=wet,
        dry=dry,
        relief=relief,
        fluid=fluid,
        surface=surface,
        alpha=alpha,
        flux=flux,
        load=load,
        beat_stress=bound_stress,
        beat_alpha=losses,
        tau=tau,
        residual=residual,
        boundary=boundary,
        pressure=pressure,
    )


def optics(cells, material, target, backend, path=LAUNCH_PATH):
    if backend == "mlx":
        import mlx.core as xp

        if not xp.metal.is_available():
            raise RuntimeError("Metal unavailable")
        xp.set_default_device(xp.gpu)
    else:
        xp = np

    # Optimizer works in log space, preserving heavily attenuated solutions.
    def arr(x):
        return xp.array(
            np.asarray(x, dtype=np.float32 if backend == "mlx" else np.float64)
        )

    def abslog(x):
        return arr(np.log(np.maximum(abs(x), 1e-300)))

    loss = arr(cells["alpha"])
    dry_loss = RF_INGLASS_LOSS_M
    log_launch = 0.5 * (
        np.log(LAUNCH_EFFICIENCY / (BEAM_WIDTH)) - arr(np.log(cells["flux"]))
    )
    wet_log_u = log_launch - (loss + dry_loss) * path
    dry_log_u = log_launch - dry_loss * path
    waves = arr(np.array([530e-9, 625e-9]))
    log_factor = xp.log(np.pi / waves)
    # A single real traveling acoustic grating has ±K sidebands. This is the selected order.
    wet_log_eta = 2 * (log_factor + wet_log_u + abslog(cells["wet"]))
    dry_log_eta = 2 * (log_factor + dry_log_u + abslog(cells["dry"]))
    beat_log_relief = (
        np.log(LAUNCH_EFFICIENCY)
        + abslog(cells["beat_stress"])
        - 2 * (arr(cells["beat_alpha"]) + dry_loss) * path
        - arr(
            np.log(
                material["gamma_mNm"] * 1e-3 * (2 * np.pi / (PERIODS_UM * 1e-6)) ** 2
            )
        )[None, :, None, None]
    )
    beat_log_eta = 2 * (log_factor + beat_log_relief + np.log(material["n"] - 1))
    log_watts = np.log(PUPIL_CARRIER_W * OTHER_T / SLOTS)
    log_target = xp.log(arr(target * 1e-9))[None, None, None, :, :]
    wet_margin = (wet_log_eta + log_watts)[..., None] - log_target
    dry_margin = (dry_log_eta + log_watts)[..., None] - log_target
    beat_margin = (beat_log_eta + log_watts)[..., None] - log_target
    # Optimize the adverse-case two-color, all-angles, two-task margin for each film.
    # A separate existing broad-mode distributor would still be needed.
    wet_scores = xp.min(wet_margin, axis=(1, 2, 3, 4))
    beat_scores = xp.min(beat_margin, axis=(1, 2, 3, 4))
    indices = (
        int(np.asarray(xp.argmax(wet_scores))),
        int(np.asarray(xp.argmax(beat_scores))),
    )
    return [
        np.asarray(a)
        for a in (wet_margin, dry_margin, beat_margin, wet_log_u, beat_log_relief)
    ], indices


def quantiles(values):
    return np.quantile(values, [0.05, 0.5, 0.95]).tolist()


def mechanical_checks(cells):
    # At large kH losses are confined near the wall while fixed Gauss nodes become
    # the limiting accuracy of the independent dissipation integral.
    energy = max(float(cells["residual"].max()), 0)
    boundary = float(cells["boundary"].max())
    if energy > 0.003 or boundary > 1e-10:
        raise ValueError(
            f"Cell validation failed: dissipation {energy}, boundary {boundary}"
        )
    return dict(loss_integral_relative_max=energy, boundary_relative_max=boundary)


def acquire(material, target, backend):
    cells = build_cells(material)
    checks = mechanical_checks(cells)
    cpu, cpu_indices = optics(cells, material, target, "cpu")
    gpu, indices = optics(cells, material, target, backend)
    error = max(float(np.max(abs(a - b))) for a, b in zip(cpu, gpu))
    if indices != cpu_indices or error > 0.025:
        raise ValueError(f"Metal/float64 disagree in log-power margin: {error}")
    wet, dry, beat, log_u, log_beat = gpu
    i, b = indices
    base = (
        np.abs(PERIODS_UM - 2.1).argmin(),
        0,
    )  # nominal illustrative wavelength is 530 nm
    j, c = base
    margin_db = 10 / np.log(10)
    alpha = cells["alpha"][i, j, :, c]

    def center_power(arr, index):
        return [
            quantiles(np.exp(arr[index, j, :, c, t]) * target[c, t]) for t in (0, 1)
        ]

    # Transport the same calculated solid/liquid motion through a one-sided
    # reflected (inner-face) carrier using the TE Fresnel derivative.
    rad = np.deg2rad(CARRIER_DEG)
    w0 = 2 * np.pi / 530e-9
    n = material["n"]
    a, b_liq, g = np.sqrt(np.array([1.0, n * n, 1.517**2]) - np.sin(rad) ** 2)
    r01, r12, rg = (
        (a - b_liq) / (a + b_liq),
        (b_liq - g) / (b_liq + g),
        (a - g) / (a + g),
    )
    wipe = 0.75 + 0.5 * qmc.LatinHypercube(7, seed=1729).random(32)[:, 4]
    ph = np.exp(2j * w0 * b_liq * FILMS_UM[i] * 1e-6 * wipe)
    reflected = (r01 + r12 * ph) / (1 + r01 * r12 * ph)
    derivative = (
        2j * w0 * b_liq * r12 * ph * (1 - r01 * r01) / (1 + r01 * r12 * ph) ** 2
    )
    motion = np.exp(log_u[i, j, :, c])
    wet_r = abs(
        (-2j * w0 * a * reflected + derivative) * cells["surface"][i, j, :, c]
        - derivative
    )
    dry_log_u = log_u[i, j, :, c] + LAUNCH_PATH * cells["alpha"][i, j, :, c]
    reflected_scale = 1e9 * PUPIL_CARRIER_W * OTHER_T / (4 * SLOTS)
    wet_reflect = quantiles(reflected_scale * (wet_r * motion) ** 2)
    dry_reflect = quantiles(
        reflected_scale * (abs(2 * w0 * a * rg) * np.exp(dry_log_u)) ** 2
    )

    def target_residual(x, index):
        return float(x[index].min() * margin_db)

    def extent(a):
        return [float(a.min()), float(a.max())]

    # Relocation cases retain the ideal full transducer width and a 3 mm local carrier budget.
    distance_cases = []
    for path in (0.0001, 0.001, 0.003, LAUNCH_PATH):
        (mw, md, mb, *_), (mi, bi) = optics(cells, material, target, backend, path)
        distance_cases.append(
            dict(
                distance_mm=1000 * path,
                direct_film_um=FILMS_UM[mi],
                beat_film_um=FILMS_UM[bi],
                direct_margin_dB=target_residual(mw, mi),
                beat_margin_dB_coefficient_one=target_residual(mb, bi),
                worst_direct_wet_minus_dry_dB=float(((mw - md)[mi] * margin_db).min()),
            )
        )
    roots = []
    for period in (1.45, 2.1, 4.05):
        p = period * 1e-6
        root = coupled_root(
            p,
            FILMS_UM[i] * 1e-6,
            material["rho"],
            material["nu_cSt"] * 1e-6 * material["rho"],
            material["gamma_mNm"] * 1e-3,
            float(np.mean(material["c_range"])),
            1.0,
        )
        roots.append(
            dict(
                period_um=period,
                loaded_k_relative_shift=float(root[0] / (2 * np.pi / p) - 1),
                loaded_attenuation_m_inv=float(root[1]),
            )
        )
    # Normalized electro-acoustic mode-power budget over width. 1 W is merely a scaling point.
    return dict(
        name=material["name"],
        identity=material["identity"],
        sources=material["sources"],
        retention=material["dry_film"],
        distance_cases=distance_cases,
        exact_coupled_roots=roots,
        direct_film_um=FILMS_UM[i],
        beat_film_um=FILMS_UM[b],
        center_period_um=PERIODS_UM[j],
        worst_direct_margin_dB=target_residual(wet, i),
        worst_beat_margin_dB_coefficient_one=target_residual(beat, b),
        center_wet_pupil_nW_q05_50_95_marker_field=center_power(wet, i),
        center_reflected_wet_boundary_only_nW_q05_50_95=wet_reflect,
        center_reflected_dry_boundary_only_nW_q05_50_95=dry_reflect,
        center_dry_pupil_nW_q05_50_95_marker_field=center_power(dry, i),
        center_beat_pupil_nW_q05_50_95_marker_field=center_power(beat, b),
        center_surface_height_nm_q05_50_95=quantiles(
            1e9 * np.exp(log_u[i, j, :, c]) * abs(cells["surface"][i, j, :, c])
        ),
        center_bottom_pressure_Pa_q05_50_95=quantiles(
            np.exp(log_u[i, j, :, c]) * cells["pressure"][i, j, :, c]
        ),
        center_local_height_per_nm_q05_50_95=quantiles(
            abs(cells["surface"][i, j, :, c])
        ),
        center_local_height_phase_deg_range=extent(
            np.rad2deg(np.angle(cells["surface"][i, j, :, c]))
        ),
        center_beat_height_nm_q05_50_95=quantiles(1e9 * np.exp(log_beat[b, j, :, c])),
        center_local_liquid_bulk_to_relief_amplitude_q05_50_95=quantiles(
            abs(cells["fluid"][i, j, :, c] / cells["relief"][i, j, :, c])
        ),
        center_wet_power_attenuation_dB_per_mm_q05_50_95=quantiles(
            20 / np.log(10) * alpha / 1000
        ),
        center_wet_efold_mm_q05_50_95=quantiles(1000 / (alpha + RF_INGLASS_LOSS_M)),
        center_loading_fraction_q05_50_95=quantiles(cells["load"][i, j, :, c]),
        max_loading_fraction=float(cells["load"].max()),
        center_beat_surface_settle_95_us_q05_50_95=quantiles(
            3e6 * cells["tau"][b, j, :, c]
        ),
        center_liquid_dissipation_w_q05_50_95=quantiles(
            RF_TOTAL_W
            * LAUNCH_EFFICIENCY
            * alpha
            / (alpha + RF_INGLASS_LOSS_M)
            * -np.expm1(-2 * (alpha + RF_INGLASS_LOSS_M) * 0.012)
        ),
        worst_margin_by_film_dB=(wet.min(axis=(1, 2, 3, 4)) * margin_db).tolist(),
        metal_max_abs_log_error=error,
        direct_minus_dry_center_dB_q05_50_95=quantiles(
            (wet - dry)[i, j, :, c, 0] * margin_db
        ),
        **checks,
    )


def campaign_snapshot():
    path = HERE.parent / "polar_fluids/materials.sqlite"
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5) as db:
        db.execute("BEGIN")
        count = db.execute("select count(*) from ls_library").fetchone()[0]
        phase = db.execute(
            "select pid,ts,activity from ph_service where id=1"
        ).fetchone()
    return dict(
        molecule_count=count,
        phase_checkpoint=phase,
        acquisition_state="measured-liquid family search; no molecular proxy for missing RF measurements",
    )


def run(backend):
    sources = json.loads((HERE / "results_cpu.json").read_text())["optical"]["results"]
    target = np.array(
        [
            [
                next(
                    row["mean_pupil_nW"]
                    for row in sources
                    if (row["wavelength_nm"], row["target"], row["background_cd_m2"])
                    == (wave, feature, 1000)
                )
                for feature in ("marker", "field")
            ]
            for wave in (530, 625)
        ]
    )
    liquids = json.loads((HERE / "acoustic_liquids.json").read_text())
    scored = [acquire(material, target, backend) for material in liquids]
    from .acoustic_pupil import evaluate
    from time import monotonic

    start = monotonic()
    reference = scored[0]
    alpha = 1000 / reference["center_wet_efold_mm_q05_50_95"][1]
    pupil = evaluate(alpha)
    pupil_check = evaluate(alpha, size=1280)
    refinement = max(
        abs(
            a["marker_power_relative_uniform_local"]
            - b["marker_power_relative_uniform_local"]
        )
        for name in pupil
        for a, b in zip(pupil[name], pupil_check[name])
    )
    return dict(
        backend=backend,
        snapshot=campaign_snapshot(),
        target_pupil_nW=target.tolist(),
        pupil_envelopes=pupil_check,
        pupil_fft_seconds=monotonic() - start,
        pupil_marker_refinement_abs=refinement,
        period_um=PERIODS_UM.tolist(),
        film_um=FILMS_UM.tolist(),
        direct_RF_GHz=(CR / PERIODS_UM / 1000).tolist(),
        standing_beat_RF_GHz=(CR / PERIODS_UM / 2000).tolist(),
        operating_point=dict(
            wavelength_nm=[530, 625],
            carrier_deg=CARRIER_DEG,
            pupil_carrier_W=PUPIL_CARRIER_W,
            other_throughput=OTHER_T,
            slots=SLOTS,
            rf_total_W=RF_TOTAL_W,
            coupling=LAUNCH_EFFICIENCY,
            dry_loss_per_m=RF_INGLASS_LOSS_M,
            launch_distance_mm=LAUNCH_PATH * 1000,
            beam_width_mm=BEAM_WIDTH * 1000,
        ),
        ranking=sorted(scored, key=lambda r: r["worst_direct_margin_dB"], reverse=True),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("cpu", "mlx"), default="cpu")
    parser.add_argument("--output", type=Path, default=HERE / "acoustic_results.json")
    args = parser.parse_args()
    report = run(args.backend)
    with tempfile.NamedTemporaryFile(
        mode="w", dir=args.output.parent, delete=False
    ) as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
