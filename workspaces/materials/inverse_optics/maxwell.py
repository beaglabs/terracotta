"""Local air / sinusoidal liquid / glass order efficiencies, dimensions in µm."""

from dataclasses import dataclass, asdict
import argparse
from contextlib import redirect_stdout
import json
import sys
from pathlib import Path
import subprocess

import numpy as np


@dataclass(frozen=True)
class Cell:
    wavelength: float = 0.53
    period: float = 2.1
    thickness: float = 2.0
    modulation: float = 0.006
    angle: float = 15
    azimuth: float = 0
    glass: float = 1.52
    liquid: float = 1.50


def rcwa(cell, polarization, basis=21, binary=False, relief=0.0, slices=24):
    import grcwa

    c = cell
    obj = grcwa.obj(
        basis,
        [c.period, 0],
        [0, c.period / 40],
        1 / c.wavelength,
        np.deg2rad(c.angle),
        np.deg2rad(c.azimuth),
        verbose=0,
    )
    obj.Add_LayerUniform(0, 1.0)
    x = (np.arange(512) + 0.5) / 512
    cos = -np.cos(2 * np.pi * x)
    if relief:
        dz = 2 * relief / slices
        profile = []
        for z in (np.arange(slices) + 0.5) * dz - relief:
            obj.Add_LayerGrid(dz, 512, 1)
            profile.append(np.where(z >= -relief * cos, c.liquid**2, 1.0))
        obj.Add_LayerUniform(c.thickness - relief, c.liquid**2)
    else:
        obj.Add_LayerGrid(c.thickness, 512, 1)
        pattern = np.where((x >= 0.25) & (x < 0.75), 1.0, -1.0) if binary else cos
        profile = [(c.liquid + c.modulation * pattern) ** 2]
    obj.Add_LayerUniform(0, c.glass**2)
    obj.Init_Setup()
    obj.GridLayer_geteps(np.concatenate(profile))
    obj.MakeExcitationPlanewave(
        int(polarization == "TM"), 0, int(polarization == "TE"), 0
    )
    r, t = obj.RT_Solve(normalize=1, byorder=1)
    keys = obj.G[:, 0]
    wanted = {}
    for order in (-1, 0, 1):
        j = np.flatnonzero(keys == order)[0]
        wanted[str(order)] = [float(r[j]), float(t[j])]
    return dict(
        orders=wanted,
        closure=float(sum(r + t) - 1),
        other_T=float(sum(t) - sum(v[1] for v in wanted.values())),
    )


def fdtd(c, polarization, resolution, runtime=35, relief=0.0, director=None):
    import meep as mp

    mp.verbosity(0)
    f = 1 / c.wavelength
    # Use an integer number of grid cells per period to avoid Bloch-grid rounding.
    # Length units of this solve are one grating period.
    p = c.period
    f *= p
    kx = f * np.sin(np.deg2rad(c.angle))
    depth = c.thickness / p
    inc_y = -depth / 2 - 0.6
    out_y = depth / 2 + 0.6
    source_y = inc_y - 0.5
    sy = 2 * np.ceil((depth / 2 + 2.3) * resolution) / resolution
    component = mp.Ez if polarization == "TE" else mp.Hz

    def measure(reference, incident_flux_data=None):
        geometry = []
        if not reference:
            x = np.linspace(-0.5, 0.5, 257)
            low, high = (c.liquid - c.modulation) ** 2, (c.liquid + c.modulation) ** 2
            eps = (c.liquid + c.modulation * np.cos(2 * np.pi * x)) ** 2
            liquid = mp.Medium(index=c.liquid)
            if high > low:
                liquid = mp.MaterialGrid(
                    mp.Vector3(len(x), 1),
                    mp.Medium(epsilon=low),
                    mp.Medium(epsilon=high),
                    weights=(eps - low) / (high - low),
                )
            geometry = [
                mp.Block(
                    center=mp.Vector3(0, (depth + sy) / 4),
                    size=mp.Vector3(mp.inf, (sy - depth) / 2, mp.inf),
                    material=mp.Medium(index=c.glass),
                ),
            ]
            if director is not None:
                no, ne, rotation = director

                def medium(theta):
                    u, v = np.cos(theta), np.sin(theta)
                    dn = ne**2 - no**2
                    return mp.Medium(
                        epsilon_diag=mp.Vector3(
                            no**2 + dn * u * u, no**2, no**2 + dn * v * v
                        ),
                        epsilon_offdiag=mp.Vector3(0.0, dn * u * v, 0.0),
                    )

                x = np.linspace(-0.5, 0.5, 257)
                grid = mp.MaterialGrid(
                    mp.Vector3(len(x), 1),
                    medium(np.pi / 4 - rotation),
                    medium(np.pi / 4 + rotation),
                    weights=0.5 + 0.5 * np.cos(2 * np.pi * x),
                )
                geometry.append(
                    mp.Block(size=mp.Vector3(1, depth, mp.inf), material=grid)
                )
            elif relief:
                for xmid in (np.arange(96) + 0.5) / 96 - 0.5:
                    thick = depth + relief / p * np.cos(2 * np.pi * xmid)
                    geometry.append(
                        mp.Block(
                            center=mp.Vector3(xmid, (depth - thick) / 2),
                            size=mp.Vector3(1 / 96, thick, mp.inf),
                            material=liquid,
                        )
                    )
            else:
                geometry.append(
                    mp.Block(size=mp.Vector3(1, depth, mp.inf), material=liquid)
                )
        sim = mp.Simulation(
            cell_size=mp.Vector3(1, sy),
            dimensions=2,
            resolution=resolution,
            boundary_layers=[mp.PML(0.95, direction=mp.Y)],
            k_point=mp.Vector3(kx),
            default_material=mp.air,
            force_all_components=director is not None,
            geometry=geometry,
            sources=[
                mp.Source(
                    mp.GaussianSource(f, fwidth=0.25 * f),
                    component,
                    center=mp.Vector3(0, source_y),
                    size=mp.Vector3(1),
                    amp_func=lambda x: np.exp(2j * np.pi * kx * x.x),
                )
            ],
        )
        observe = [component] if director is None else [mp.Ez, mp.Hz]
        monitors = [
            {
                observed: sim.add_dft_fields(
                    [observed],
                    f,
                    0,
                    1,
                    center=mp.Vector3(0, y),
                    size=mp.Vector3(1),
                    yee_grid=False,
                )
                for observed in observe
            }
            for y in (inc_y, out_y)
        ]
        ports = [
            sim.add_flux(
                f, 0, 1, mp.FluxRegion(center=mp.Vector3(0, y), size=mp.Vector3(1))
            )
            for y in (inc_y, out_y)
        ]
        if not reference:
            sim.load_minus_flux_data(ports[0], incident_flux_data)
        sim.run(until_after_sources=runtime)
        spectra = []
        for monitor_set in monitors:
            out = {}
            for observed, monitor in monitor_set.items():
                x, _, _, weights = sim.get_array_metadata(dft_cell=monitor)
                a = np.ravel(sim.get_dft_array(monitor, observed, 0))
                weight = np.ravel(weights)
                out[observed] = {
                    m: np.sum(weight * a * np.exp(-2j * np.pi * (kx + m) * x))
                    for m in range(-int(c.glass * f) - 2, int(c.glass * f) + 3)
                }
            spectra.append(out)

        flux = [mp.get_fluxes(m)[0] for m in ports]
        data = sim.get_flux_data(ports[0]) if reference else None
        sim.reset_meep()
        return spectra, flux, data

    (ref, _), incident_flux, data = measure(True)
    (r, t), flux, _ = measure(False, data)
    denominator = abs(ref[component][0]) ** 2 * np.sqrt(f * f - kx * kx)

    def power(a, m, n, observed):
        kz2 = (f * n) ** 2 - (kx + m) ** 2
        return float(
            abs(a) ** 2
            * np.sqrt(max(0.0, kz2))
            / (denominator * (n * n if observed == mp.Hz else 1.0))
        )

    orders = {
        str(m): [
            sum(power(r[o][m] - ref[o][m], m, 1.0, o) for o in r),
            sum(power(t[o][m], m, c.glass, o) for o in t),
        ]
        for m in r[component]
    }
    result = dict(
        orders={str(m): orders[str(m)] for m in (-1, 0, 1)},
        closure=sum(sum(v) for v in orders.values()) - 1,
        flux_closure=float((-flux[0] + flux[1]) / incident_flux[0] - 1),
        other_T=sum(v[1] for k, v in orders.items() if abs(int(k)) > 1),
    )
    if director is not None:
        result["selected_cross_polar"] = power(t[mp.Hz][-1], -1, c.glass, mp.Hz)
    return result


def s4_binary(cell):
    # Existing compiled Terracotta driver. Same centered 50% binary cell as grcwa.
    exe = Path(__file__).resolve().parents[3] / "build/tools/s4/composite"
    c = cell
    lines = [
        f"{c.wavelength} {c.period} 0 {c.thickness} {c.liquid + c.modulation} "
        f"{c.liquid - c.modulation} 0 {c.glass} 41 1 64",
        "0" * 16 + "1" * 32 + "0" * 16,
        str(c.angle),
    ]
    response = subprocess.run(
        [exe, "--composite"],
        input="\n".join(lines) + "\n",
        text=True,
        check=True,
        capture_output=True,
    )
    orders = {}
    for row in response.stdout.splitlines():
        _, m, t, r = row.split(",")
        orders[m] = [float(r), float(t)]
    return dict(
        orders={str(m): orders[str(m)] for m in (-1, 0, 1)},
        closure=sum(sum(v) for v in orders.values()) - 1,
        other_T=sum(v[1] for k, v in orders.items() if abs(int(k)) > 1),
    )


def benchmark():
    cases = []
    for c in (
        Cell(modulation=0),
        Cell(),
        Cell(0.625, 1.8, 2.0, 0.015),
        Cell(0.53, 2.1, 8.0, 0.004),
    ):
        for pol in ("TE", "TM"):
            low, high = [rcwa(c, pol, n) for n in (17, 29)]
            mesh = [fdtd(c, pol, n) for n in (48, 96, 144)]
            cases.append(
                dict(
                    cell=asdict(c),
                    polarization=pol,
                    rcwa=high,
                    rcwa_coarse=low,
                    fdtd=mesh,
                )
            )
    c = Cell(modulation=0.02)
    return dict(
        cases=cases,
        binary=dict(cell=asdict(c), grcwa=rcwa(c, "TE", 41, True), S4=s4_binary(c)),
    )


def acoustic_benchmark():
    report = []
    liquid = Cell(liquid=1.396, thickness=0.4, modulation=0.0)
    designs = [
        ("relief", liquid, 0.05, (120, 192)),
        ("bulk", Cell(liquid=1.396, thickness=0.4, modulation=0.03), 0.0, (96, 144)),
        (
            "bare_relief",
            Cell(liquid=1.52, thickness=0.4, modulation=0),
            0.05,
            (120, 192),
        ),
    ]
    for label, c, height, meshes in designs:
        r = [rcwa(c, "TM", n, relief=height, slices=s) for n, s in ((21, 16), (41, 32))]
        m = [fdtd(c, "TM", n, relief=height) for n in meshes]
        report.append(
            dict(
                label=label,
                cell=asdict(c),
                relief_um=height,
                pola="TM",
                rcwa=r,
                fdtd=m,
                mesh=list(meshes),
            )
        )
    c = Cell(modulation=0.02)
    report.append(
        dict(
            label="S4_binary",
            cell=asdict(c),
            rcwa=rcwa(c, "TE", 41, True),
            S4=s4_binary(c),
        )
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acoustic", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        result = acoustic_benchmark() if args.acoustic else benchmark()
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
