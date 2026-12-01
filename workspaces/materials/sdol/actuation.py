"""Frame-coil, electric edge-drive and regularized dipolar-pair checks."""

import json
import numpy as np
from scipy.constants import Boltzmann, mu_0, epsilon_0
from scipy.optimize import brentq
from .screen import HERE, KT


def coils(field):
    radius = 0.025
    turns = 150
    area = 0.5e-6
    resistance = 1.72e-8 * turns * 2 * np.pi * radius / area
    current = field * radius / (mu_0 * turns * (4 / 5) ** 1.5)
    angle = np.arange(720) * 2 * np.pi / 720
    points = np.array(
        [
            [r, 0, z]
            for r in np.linspace(0, 0.020, 11)
            for z in np.linspace(-0.002, 0.002, 5)
        ]
    )
    out = np.zeros_like(points)
    path_tangent = (
        radius
        * 2
        * np.pi
        / 720
        * np.column_stack([-np.sin(angle), np.cos(angle), np.zeros_like(angle)])
    )
    for z in [-radius / 2, radius / 2]:
        wire = np.column_stack(
            [radius * np.cos(angle), radius * np.sin(angle), np.full_like(angle, z)]
        )
        dr = points[:, None, :] - wire[None, :, :]
        out += (
            mu_0
            * turns
            * current
            / (4 * np.pi)
            * np.sum(
                np.cross(path_tangent, dr)
                / np.linalg.norm(dr, axis=-1)[..., None] ** 3,
                axis=1,
            )
        )
    return dict(
        center_mT=field * 1000,
        resistance_ohm_per_coil=resistance,
        current_A=current,
        copper_W=2 * current**2 * resistance,
        winding_mass_g=2 * turns * 2 * np.pi * radius * area * 8960 * 1000,
        axial_field_mT=[out[:, 2].min() * 1e3, out[:, 2].max() * 1e3],
        maximum_direction_tilt_deg=np.rad2deg(
            np.arctan2(abs(out[:, 0]), out[:, 2])
        ).max(),
    )


def pair_wells(row):
    """Assume exponential repulsion selected to balance at green and 30 mT."""
    field = row["field"]
    d0 = field["period_nm"] * 1e-9
    outer = row["outer_nm"] * 1e-9
    decay = 8e-9
    c0 = field["dipole_binding_kT"][2] * KT * d0**3
    force0 = 3 * c0 / d0**4
    results = []
    for b, energy in zip(field["B_mT"], field["dipole_binding_kT"]):
        c = energy * KT * d0**3

        def derivative(d):
            return 3 * c / d**4 - force0 * np.exp(-(d - d0) / decay)

        if derivative(outer) >= 0:
            results.append(dict(mT=b, state="contact in this pair model"))
            continue
        d = brentq(derivative, outer, 600e-9, xtol=1e-15)
        curvature = 3 * c / d**4 * (1 / decay - 4 / d)
        depth = (c / d**3 - force0 * decay * np.exp(-(d - d0) / decay)) / KT
        results.append(
            dict(
                mT=b,
                period_nm=d * 1e9,
                conditional_peak_nm=550 * d / d0,
                well_depth_kT=depth,
                rms_nm=np.sqrt(KT / curvature) * 1e9,
                state="local minimum",
            )
        )
    return results


def main():
    rows = json.loads((HERE / "results_cpu.json").read_text())
    # Optimistic AC dipole energy at center of edge electrodes. K is the
    # positive Clausius–Mossotti factor for a passive high-permittivity sphere.
    radius = 70e-9
    d = 190e-9
    eps = 2.7 * epsilon_0
    coefficient = 8 * np.pi * eps * radius**6 / d**3
    electric = {
        str(k): dict(
            E_rms_V_m=np.sqrt(3 * KT / (coefficient * k * k)),
            ideal_voltage_rms_over_40mm=0.04 * np.sqrt(3 * KT / (coefficient * k * k)),
        )
        for k in (1, 0.25, 0.1)
    }
    output = dict(
        coil=[coils(b) for b in (0.01, 0.02, 0.03, 0.05, 0.10)],
        electric_3kT=electric,
        pair={r["id"]: pair_wells(r) for r in rows if r["field"]},
        extreme_temperature_kT_ratio=[Boltzmann * t / KT for t in (273.15, 318.15)],
    )
    (HERE / "actuation.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
