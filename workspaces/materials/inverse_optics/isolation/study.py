"""Independent radiometric and vector-filter audit of the archived 488 nm writer."""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import fresnel
from .filters import qualification, screen_design, stack

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "optical_writing_results.json"
AR = 0.985
# SCHOTT internal reference values at 3 mm. 488 nm is an explicit lot acceptance target.
GLASS_NM = [
    380,
    480,
    488,
    490,
    500,
    510,
    520,
    530,
    540,
    550,
    560,
    570,
    580,
    590,
    600,
    620,
    630,
    650,
    700,
    780,
]
GLASS_T3 = [
    1e-5,
    1e-5,
    1e-3,
    0.00097,
    0.051,
    0.322,
    0.669,
    0.863,
    0.937,
    0.965,
    0.977,
    0.982,
    0.985,
    0.986,
    0.987,
    0.987,
    0.986,
    0.984,
    0.979,
    0.966,
]


def absorb(wave, angle, thickness, write_t3=1e-3):
    base = np.interp(wave, GLASS_NM, GLASS_T3)
    base = np.where((wave > 487.6) & (wave < 488.5), write_t3, base)
    cos = np.sqrt(1 - (np.sin(np.deg2rad(angle)) / 1.52) ** 2)
    return AR**2 * base ** (thickness / (3 * cos))


def limits(wave):
    cb = 10 ** (0.02 * max(0, wave - 450))
    area = np.pi * 0.0035**2
    values = {}
    for secs in (0.01, 0.25, 1, 10, 60, 100, 3600, 30000):
        thermal = area * (18 * secs ** (-0.25) if secs <= 10 else 10)
        photo = area * cb * max(1, 100 / secs) if secs > 10 and wave < 600 else None
        values[str(secs)] = dict(
            thermal_W=thermal,
            photochemical_W=photo,
            screening_W=min(thermal, photo) if photo else thermal,
        )
    return values


def transmission_fresnel(theta):
    t = np.deg2rad(theta)
    c = np.cos(t)
    d = np.sqrt(1 - (np.sin(t) / 1.52) ** 2)
    return ((c - 1.52 * d) / (c + 1.52 * d)) ** 2, (
        (1.52 * c - d) / (1.52 * c + d)
    ) ** 2


def rays(arm):
    k = np.array(arm["beam_transverse_and_normal_cycles_per_m"]) * 488e-9
    route = np.array(arm["tone_rail_index"])
    a = np.rad2deg(np.arcsin(k[route, :2]))
    w = np.array(arm["tone_power_fraction"])
    x, y = hermgauss(3)
    gx, gy = np.meshgrid(x, x)
    weights = np.outer(y, y).ravel() / np.pi
    coords = np.c_[gx.ravel(), gy.ravel()]
    broad = (route % 14 > 0) & (route % 14 < 13)
    width = np.where(broad, 3.6 * 488 / np.where(route < 14, 530, 625), 0.25)
    deg = (
        a[:, None, :]
        + width[:, None, None] / np.sqrt(4 * np.log(2)) * coords[None, :, :]
    )
    return deg.reshape(-1, 2), (w[:, None] * weights).ravel()


def pupil_grid(radius):
    q = np.linspace(-radius, radius, 9)
    x, y = np.meshgrid(q, q)
    uv = np.c_[x.ravel(), y.ravel()]
    return uv[np.sum(uv**2, axis=1) <= radius**2]


def path_sweep(archive, design):
    # Inverse ray traces from each pupil area. Units mm inside geometry; prescription is diopters.
    cases = np.array(
        list(
            product(
                np.linspace(-4, 4, 9),
                np.linspace(-4, 4, 9),
                [12.0, 14.0, 18.0],
                [-6.0, 0.0, 6.0],
                [0.0],
            )
        )
    )
    eye = cases[:, :2]
    relief = cases[:, 2]
    power = cases[:, 3] / 1000
    tilt = cases[:, 4]
    results = []
    excitation = 0.020 * archive["calibrated_write_to_saturation"]
    launch = excitation * 1.82
    for view, pose in enumerate(archive["two_wearer_simultaneous"]):
        deg, w = rays(pose["beam_control"])
        t = np.tan(np.deg2rad(deg))
        for radius in (1.5, 3.5):
            offsets = pupil_grid(radius)
            peak = {}
            for i in range(0, len(cases), 27):
                sl = slice(i, i + 27)
                z = relief[sl]
                diop = power[sl]
                for asp in (80.0, 160.0, 1e12):
                    # Additional slope uncertainty for prescription residual, decentration and mount slip.
                    p = eye[sl, None, None, :] + offsets[None, None, :, :]
                    shape = 1 - z * diop
                    for bounce in (False, True):
                        # Reflection from the filter then from curved rear eyeglass surface.
                        # Thin-lens and spherical-surface approximation, with reflected chief-ray shear.
                        f = 8.0
                        length = z + (2 * f if bounce else 0)
                        p_shape = shape + (2 * (z - f) / asp if bounce else 0)
                        hit = (
                            p - length[:, None, None, None] * t[None, :, None, :]
                        ) / p_shape[:, None, None, None]
                        slope = t[None, :, None, :] - diop[:, None, None, None] * hit
                        if bounce:
                            slope += 2 * (hit + f * t[None, :, None, :]) / asp
                        ca = np.sqrt(
                            np.sum(
                                (
                                    slope
                                    - np.tan(np.deg2rad(tilt[sl]))[:, None, None, None]
                                    * np.array([1.0, 0.0])
                                )
                                ** 2,
                                axis=-1,
                            )
                        )
                        angle = np.rad2deg(np.arctan(ca))
                        # Back face of a 9 mm glass plate terminating at z=10 mm. Clear half width 16,15.
                        # Tangent propagation after glass entry is conservatively at the air slope.
                        aft = p - (z - 10)[:, None, None, None] * slope
                        inside = np.all(abs(hit) < [7, 6.5], axis=-1)
                        clear = np.all(abs(aft) + 1 < [16, 15], axis=-1)
                        jac = 1 / p_shape**2
                        fld = (abs(slope[..., 0]) <= np.tan(np.deg2rad(6))) & (
                            abs(slope[..., 1]) <= np.tan(np.deg2rad(4))
                        )
                        r_s, r_p = transmission_fresnel(
                            np.rad2deg(np.arctan(np.linalg.norm(t, axis=1)))[
                                None, :, None
                            ]
                        )
                        reflect = (
                            np.maximum(r_s, r_p) if bounce else 1 - np.maximum(r_s, r_p)
                        )
                        flux = w[None, :, None] * inside * reflect
                        pw = (
                            excitation * np.pi * (radius / 10) ** 2 * jac / len(offsets)
                        )

                        def maximum(name, val):
                            v = val * pw
                            j = int(np.argmax(v))
                            candidate = dict(
                                W=float(v[j]),
                                case=cases[i + j].tolist(),
                                curvature_radius_mm=asp,
                            )
                            if name not in peak or peak[name]["W"] < candidate["W"]:
                                peak[name] = candidate

                        key = "reflect" if bounce else "direct"
                        maximum(key + "_all", (flux).sum(axis=(1, 2)))
                        maximum(key + "_field", (flux * fld).sum(axis=(1, 2)))
                        maximum(
                            key + "_outside_filter", (flux * ~clear).sum(axis=(1, 2))
                        )
                        if bounce:
                            continue
                        # Use pessimistic angle bins for dielectric. The absorber-only comparison is independent of it.
                        for thickness in (2.9, 5.9, 8.9):
                            tr = absorb(488, np.maximum(angle - 2, 0), thickness)
                            maximum(
                                f"absorber_{thickness}_W",
                                (flux * tr * clear).sum(axis=(1, 2)),
                            )
                            if thickness in (2.9, 8.9):
                                # Coverage of the angle-qualified dielectric region only. Beyond it assume T=1.
                                tr = tr * np.where(
                                    angle + 2 <= 22, design["bounded_write"], 1.0
                                )
                                maximum(
                                    f"hybrid_{thickness}_W",
                                    (flux * tr * clear).sum(axis=(1, 2)),
                                )
            results.append(
                dict(
                    view=view, pupil_mm=radius * 2, scenarios=len(cases) * 3, peaks=peak
                )
            )
    return launch, results


def knife():
    gap = np.array([0.1, 0.3, 1.0, 2.0]) * 1e-3
    u = gap * np.sqrt(2 / (488e-9 * 0.01))
    s, c = fresnel(u)
    t = 0.5 * ((0.5 - c) ** 2 + (0.5 - s) ** 2)
    return dict(gap_mm=(gap * 1000).tolist(), relative_irradiance=t.tolist())


def through(design):
    # Bulk internal reference spectrum for D65 and V(lambda) from the existing archive.
    base = HERE.parents[3] / "experiments/kim2018"
    illum = np.loadtxt(base / "D65.csv", delimiter=",")
    eye = np.loadtxt(base / "photopic.csv", delimiter=",")
    waves = np.arange(400.0, 781.0)
    weights = np.interp(waves, illum[:, 0], illum[:, 1]) * np.interp(
        waves, eye[:, 0], eye[:, 1]
    )
    ans = {}
    for d in (3.0, 6.0, 9.0):
        rows = []
        for a in (0.0, 8.0, 15.0, 22.0):
            aux = np.array([530.0, 625.0, *waves])
            absor = absorb(aux, a, d)
            film = stack(
                np, aux, a, design["high"], design["center"], design["pairs"], 0.0, "s"
            )[0]
            val = lambda tr: [
                float(tr[0]),
                float(tr[1]),
                float(tr[2:] @ weights / weights.sum()),
            ]
            rows.append(
                dict(angle_deg=a, absorber=val(absor), hybrid=val(absor * film))
            )
        ans[str(d)] = rows
    return ans


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--filters-only", action="store_true")
    cli.add_argument("--backend", choices=["mlx", "cpu"], default="cpu")
    arg = cli.parse_args()
    archive = json.loads(DATA.read_text())
    start = time.monotonic()
    screened = screen_design()
    design = screened[0]
    angle, wl, shift, ts = qualification(arg.backend, design)
    # Dense endpoint audit of the angular and lot guard. Do not take random quantiles as bounds.
    dense = np.meshgrid(
        np.linspace(487.7, 488.3, 5),
        np.linspace(0.0, 22.0, 151),
        np.linspace(-0.007, 0.007, 11),
        indexing="ij",
    )
    design["bounded_write"] = float(
        max(
            np.max(
                stack(
                    np,
                    *dense[:2],
                    design["high"],
                    design["center"],
                    design["pairs"],
                    dense[2],
                    pol,
                )[0]
            )
            for pol in ("s", "p")
        )
    )
    bins = []
    for a in range(0, 52, 4):
        mask = (angle >= a) & (angle < a + 4) & (wl < 490)
        bins.append(
            dict(
                angle_deg=[a, a + 4],
                t_quantiles=np.quantile(ts[:, mask], [0.05, 0.5, 0.95, 1]).tolist(),
            )
        )
    if arg.filters_only:
        output = dict(
            backend=arg.backend,
            cases=len(angle),
            seconds=time.monotonic() - start,
            thin_film=design,
            line_angle_tolerance=bins,
        )
        (HERE / f"filters_{arg.backend}.json").write_text(
            json.dumps(output, indent=2) + "\n"
        )
        print(output["thin_film"], output["seconds"])
        return
    launch, paths = path_sweep(archive, design)
    target = 0.1 * min(v[-1] for v in archive["power_target_nW"]) * 1e-9
    out = dict(
        backend=arg.backend,
        seconds=time.monotonic() - start,
        filter_cases=len(angle),
        thin_film=design,
        line_angle_tolerance=bins,
        writer_W=launch,
        contrast_W=target,
        ray_paths=paths,
        angle_filter_fixture=dict(clear_width_height_mm=[32, 30], back_plane_mm=10),
        transmission=through(design),
        equal_angle_knife_edge=knife(),
        limits_488=limits(488),
        limits_405=limits(405),
        limits_450=limits(450),
        limits_532=limits(532),
    )
    (HERE / f"results_{arg.backend}.json").write_text(json.dumps(out, indent=2) + "\n")
    print("Filter", design, "Elapsed", out["seconds"])


if __name__ == "__main__":
    main()
