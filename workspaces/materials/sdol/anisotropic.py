"""Bounded optical and rotational screen of platelet lamellae on exposed glass."""

import json
import sys
import numpy as np
from scipy.constants import epsilon_0, mu_0
from scipy.special import j1
from scipy.optimize import brentq
from .screen import HERE, KT, WAVE

CENTER = 550e-9
MEDIA = [
    ("water, literature control", 1.333, 0.00089, 997.0, 78.0),
    ("PDMS 5 cSt", 1.397, 0.004565, 913.0, 2.7),
    ("phenyl trimethicone", 1.46, 0.02205, 980.0, 2.7),
    ("ethylene glycol", 1.432, 0.016, 1113.0, 37.0),
]


def axis_factors(diameter, thickness):
    eccentricity = np.sqrt((diameter / thickness) ** 2 - 1)
    normal = (
        (1 + eccentricity**2)
        * (eccentricity - np.arctan(eccentricity))
        / eccentricity**3
    )
    return np.array([(1 - normal) / 2, (1 - normal) / 2, normal])


def haze_kernel(diameter, thickness, n_host, n_plate, axis):
    """Single-disk dipole/Born form factor at finite optical q, unpolarized."""
    polar = (n_plate**2 / n_host**2 - 1) / (
        1 + axis_factors(diameter, thickness) * (n_plate**2 / n_host**2 - 1)
    )
    axis = np.asarray(axis)
    alpha = polar[0] * np.eye(3) + (polar[2] - polar[0]) * np.outer(axis, axis)
    mu, weights = np.polynomial.legendre.leggauss(30)
    azimuth = 2 * np.pi * np.arange(24) / 24
    mu, azimuth = np.meshgrid(mu, azimuth, indexing="ij")
    directions = np.stack(
        [
            np.sqrt(1 - mu**2) * np.cos(azimuth),
            np.sqrt(1 - mu**2) * np.sin(azimuth),
            mu,
        ],
        axis=-1,
    )
    directions = directions.reshape(-1, 3)
    angular_weight = np.repeat(weights, 24) * 2 * np.pi / 24
    incident_delta = directions - np.array([0, 0, 1])
    parallel = incident_delta @ axis
    lateral = np.sqrt(np.maximum(0, np.sum(incident_delta**2, axis=1) - parallel**2))
    k = 2 * np.pi * n_host / WAVE
    u = k[:, None] * lateral * diameter / 2
    jinc = 2 * j1(u) / np.where(u == 0, 1, u)
    jinc = np.where(u == 0, 1, jinc)
    axial = np.sinc(k[:, None] * parallel * thickness / (2 * np.pi))
    dipole = alpha[:, :2]
    intensity = (np.sum(dipole**2) - np.sum((directions @ dipole) ** 2, axis=1)) / 2
    volume = np.pi * diameter**2 * thickness / 4
    # All-angle scattering is a loss proxy. It includes forward and backward
    # power and differs from a standard transmitted-haze measurement.
    return (
        k**4
        * volume
        / (16 * np.pi**2)
        * ((jinc * axial) ** 2 @ (angular_weight * intensity))
    )


def spectrum(n_host, n_plate, period, plate_thickness, height, coherence):
    """Exact normal-incidence stratified Maxwell stack, between host half-spaces."""
    product = np.tile(np.eye(2, dtype=complex), (len(WAVE), 1, 1))
    z = 0.0
    while z < height:
        remaining = height - z
        sheet = min(plate_thickness, remaining)
        local = n_host + (n_plate - n_host) * np.exp(-z / coherence)
        for n, t in (
            (local, sheet),
            (n_host, min(period - plate_thickness, remaining - sheet)),
        ):
            phase = 2 * np.pi * n * t / WAVE
            c, s = np.cos(phase), 1j * np.sin(phase)
            product = product @ np.array([[c, s / n], [s * n, c]]).transpose(2, 0, 1)
        z += period
    a, b, c, d = (
        product[:, 0, 0],
        product[:, 0, 1],
        product[:, 1, 0],
        product[:, 1, 1],
    )
    denom = n_host * (a + b * n_host) + c + d * n_host
    r = abs((n_host * (a + b * n_host) - c - d * n_host) / denom) ** 2
    t = abs(2 * n_host / denom) ** 2
    np.testing.assert_allclose(r + t, 1, atol=1e-12)
    return r


def rotational(diameter, thickness, eta, eps, alpha_override=None):
    volume = np.pi * diameter**2 * thickness / 4
    zeta = (32 / 3) * eta * (diameter / 2) ** 3
    depol = axis_factors(diameter, thickness)
    response = 19 / (1 + 19 * depol)
    alpha = epsilon_0 * eps * volume * abs(response[0] - response[2])
    if alpha_override is not None:
        alpha = alpha_override
    energy = max(3 * KT, np.log(10) * zeta / 0.2)
    electric = np.sqrt(2 * energy / alpha)
    magnetic = np.sqrt(2 * mu_0 * energy / (1e-6 * volume))
    return dict(
        required_energy_kT=energy / KT,
        electric_V_m=electric,
        ideal_40mm_voltage_V=0.04 * electric,
        magnetic_T_at_chi_1e6=magnetic,
        thermal_P2_decay_ms=1000 * zeta / (6 * KT),
        optimistic_alpha_F_m2=alpha,
    )


def run(xp):
    observer = np.loadtxt(
        HERE.parent / "inverse_optics/cie_d65_photopic_weights.csv", delimiter=","
    )
    weights = np.interp(WAVE * 1e9, *observer.T)
    weights = weights / weights.sum()
    rows = []
    for host, nh, eta, rho, eps in MEDIA:
        retained = np.sqrt(3 * eta * 0.04 / (rho * 9.81 * 86400))
        clean = 1 / (
            1 / (1 - ((nh - 1) / (nh + 1)) ** 2)
            + 1 / (1 - ((nh - 1.52) / (nh + 1.52)) ** 2)
            + 1 / (1 - ((1.52 - 1) / (1.52 + 1)) ** 2)
            - 2
        )
        for material, n, solid_density in [
            ("zirconia", 2.13, 5680),
            ("anatase", 2.45, 3900),
            ("titanate", 2.2, 3500),
        ]:
            for thickness_nm in (0.75, 3, 6, 10, 15, 25):
                if material == "titanate" and thickness_nm != 0.75:
                    continue
                t = thickness_nm * 1e-9
                d = (CENTER / 2 - (n - nh) * t) / nh
                phi = t / d
                for diameter_nm in (60, 100, 180, 300, 600, 1600):
                    diameter = diameter_nm * 1e-9
                    if diameter / t < 5:
                        continue
                    # Compare three off orientations. A normalized thickness
                    # stack requires a separate compatible director and registry.
                    kernel = np.stack(
                        [
                            haze_kernel(diameter, t, nh, n, normal)
                            for normal in ((0, 0, 1), (1, 0, 0), (2**-0.5, 0, 2**-0.5))
                        ]
                    )
                    off = xp.array(kernel * phi * retained, dtype=xp.float32)
                    haze = np.asarray(
                        -xp.expm1(-off) @ xp.array(weights, dtype=xp.float32)
                    )
                    amp = (n * n - nh * nh) * np.sin(np.pi * phi) / (np.pi * nh)
                    phase_field = rotational(diameter, t, eta, eps)
                    rows.append(
                        dict(
                            host=host,
                            material=material,
                            n_host=nh,
                            n_plate=n,
                            diameter_nm=diameter_nm,
                            thickness_nm=thickness_nm,
                            period_nm=d * 1e9,
                            phi=phi,
                            solids_weight_percent=100
                            * solid_density
                            * phi
                            / (solid_density * phi + rho * (1 - phi)),
                            drainage_thickness_um=retained * 1e6,
                            plate_diameter_to_pitch=diameter / d,
                            clear_direct_lower=clean * (1 - float(haze.max())),
                            haze_bracket=[float(haze.min()), float(haze.max())],
                            edge_on_haze_proxy=float(haze[1]),
                            coupled_wave_R=float(
                                np.tanh(np.pi * amp * retained / CENTER) ** 2
                            ),
                            rotation=phase_field,
                        )
                    )
    selections = []
    for host, *_ in MEDIA:
        subset = [r for r in rows if r["host"] == host]
        for name, selection in [
            (
                "fast_optical_envelope",
                [
                    r
                    for r in subset
                    if r["haze_bracket"][1] <= 0.01 and r["clear_direct_lower"] >= 0.9
                ],
            ),
            (
                "cofacial_geometry_screen",
                [
                    r
                    for r in subset
                    if r["edge_on_haze_proxy"] <= 0.01
                    and r["plate_diameter_to_pitch"] >= 2
                ],
            ),
            ("monolayer_control", [r for r in subset if r["material"] == "titanate"]),
        ]:
            if not selection:
                continue
            r = dict(max(selection, key=lambda r: r["coupled_wave_R"]))
            args = (
                r["n_host"],
                r["n_plate"],
                r["period_nm"] * 1e-9,
                r["thickness_nm"] * 1e-9,
                r["drainage_thickness_um"] * 1e-6,
            )
            s = spectrum(*args, np.inf)
            s_short = spectrum(*args, 1e-6)
            r.update(
                selection=name,
                R550=float(s[30]),
                R550_coherence_1um=float(s_short[30]),
                normal_R=s.tolist(),
                normal_R_coherence_1um=s_short.tolist(),
            )
            selections.append(r)
    targets = []
    for host, nh, eta, rho, eps in MEDIA:
        height = np.sqrt(3 * eta * 0.04 / (rho * 9.81 * 86400))
        n = 2.13
        for coherence in (1e-6, np.inf):
            for reflection in (0.1, 0.2, 0.3, 0.5):

                def mismatch(t):
                    period = (CENTER / 2 - (n - nh) * t) / nh
                    return (
                        spectrum(nh, n, period, t, height, coherence)[30] - reflection
                    )

                if mismatch(60e-9) > 0:
                    t = brentq(mismatch, 1e-12, 60e-9, xtol=1e-15)
                    targets.append(
                        dict(
                            host=host,
                            target=reflection,
                            coherence_um=None
                            if np.isinf(coherence)
                            else coherence * 1e6,
                            full_plane_zirconia_thickness_nm=t * 1e9,
                        )
                    )
    return dict(
        rows=rows,
        selected=selections,
        inverse_zirconia=targets,
        wavelength_nm=(WAVE * 1e9).tolist(),
        literature_electric_rotation=rotational(1.2e-6, 0.75e-9, 0.00089, 78.0, 1e-26),
    )


if __name__ == "__main__":
    backend = sys.argv[1]
    if backend == "mlx":
        import mlx.core as xp
    else:
        xp = np
    (HERE / f"anisotropic_{backend}.json").write_text(
        json.dumps(run(xp), indent=2) + "\n"
    )
