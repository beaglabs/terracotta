"""Reduced-order screening of exposed, ambient-light optical filters."""

import json
from pathlib import Path
import numpy as np
from scipy.constants import Boltzmann, mu_0
from scipy.special import spherical_jn, spherical_yn

HERE = Path(__file__).resolve().parent
WAVE = np.arange(400, 701, 5) * 1e-9
KT = Boltzmann * 298.15


def mie(n_relative, x):
    """Homogeneous-sphere Mie series. Coated particles use effective permittivity."""
    order = np.arange(1, 23)[:, None]
    z = n_relative * x
    psi = x * spherical_jn(order, x)
    dz = spherical_jn(order, z) + z * spherical_jn(order, z, True)
    dpsi = spherical_jn(order, x) + x * spherical_jn(order, x, True)
    pz = z * spherical_jn(order, z)
    xi = psi + 1j * x * spherical_yn(order, x)
    dxi = dpsi + 1j * (spherical_yn(order, x) + x * spherical_yn(order, x, True))
    a = (n_relative * pz * dpsi - psi * dz) / (n_relative * pz * dxi - xi * dz)
    b = (pz * dpsi - n_relative * psi * dz) / (pz * dxi - n_relative * xi * dz)
    sca = 2 / x**2 * np.sum((2 * order + 1) * (abs(a) ** 2 + abs(b) ** 2), axis=0)
    ext = 2 / x**2 * np.sum((2 * order + 1) * (a + b).real, axis=0)
    return sca, np.maximum(0, ext - sca)


def stack(n, delta, period, thickness):
    """Independent exact normal-incidence film transfer for a sinusoidal index."""
    layers = max(16, int(thickness / period * 32))
    z = (np.arange(layers) + 0.5) * thickness / layers
    total = np.tile(np.eye(2, dtype=complex), (len(WAVE), 1, 1))
    for index in n + delta * np.cos(2 * np.pi * z / period):
        phase = 2 * np.pi * index * (thickness / layers) / WAVE
        c, s = np.cos(phase), 1j * np.sin(phase)
        layer = np.array([[c, s / index], [s * index, c]]).transpose(2, 0, 1)
        total = total @ layer
    a, b, c, d = (total[:, 0, 0], total[:, 0, 1], total[:, 1, 0], total[:, 1, 1])
    return abs((n * (a + n * b) - (c + n * d)) / (n * (a + n * b) + (c + n * d))) ** 2


def field_pair(core, outer, n, viscosity):
    d = 550e-9 / (2 * n)
    grain = 10e-9
    solid = 0.65 * np.pi * core**3 / 6
    mag = 480e3
    moment_sat = mag * solid
    b = np.array([0.01, 0.02, 0.03, 0.05, 0.10])
    arg = mag * np.pi * grain**3 / 6 * b / KT
    moment = moment_sat * (1 / np.tanh(arg) - 1 / arg)
    c = mu_0 * moment**2 / (2 * np.pi)
    energy = c / d**3 / KT
    # Parameterize the unknown repulsion by the range required for a stable minimum.
    ell = 8e-9
    curvature = 3 * c / d**4 * (1 / ell - 4 / d)
    sigma = np.sqrt(KT / curvature)
    relative_drag = 3 * np.pi * viscosity * outer / 2
    time = 2.303 * relative_drag / curvature
    k = 2 * np.pi / d
    coherence = np.exp(-0.5 * (k * sigma) ** 2)
    return dict(
        period_nm=d * 1e9,
        B_mT=(b * 1e3).tolist(),
        dipole_binding_kT=energy.tolist(),
        spacing_rms_nm=(sigma * 1e9).tolist(),
        single_pair_order_amplitude=coherence.tolist(),
        local_t90_ms=(time * 1e3).tolist(),
        required_repulsive_force_pN=(3 * c / d**4 * 1e12).tolist(),
        contact_possible=d >= outer,
    )


def screen(x):
    table = np.loadtxt(
        HERE.parent / "inverse_optics/cie_d65_photopic_weights.csv", delimiter=","
    )
    weights = np.interp(WAVE * 1e9, *table.T)
    weights /= sum(weights)
    cases = [
        (
            "M120-PDMS5",
            120,
            78,
            1.397,
            913,
            0.004565,
            "trimethylsiloxy-terminated PDMS 5 cSt",
            "n-octyltriethoxysilane-derived graft on silica",
        ),
        (
            "M150-PDMS100",
            150,
            100,
            1.403,
            965,
            0.0965,
            "trimethylsiloxy-terminated PDMS 100 cSt",
            "n-octyltriethoxysilane-derived graft on silica",
        ),
        (
            "M140-PHENYL",
            140,
            90,
            1.46,
            980,
            0.02205,
            "phenyl trimethicone",
            "n-octyltriethoxysilane-derived graft on silica",
        ),
        (
            "M140-EG",
            140,
            90,
            1.432,
            1113,
            0.016,
            "ethylene glycol",
            "hydroxylated silica",
        ),
        (
            "S140-PDMS5",
            140,
            0,
            1.397,
            913,
            0.004565,
            "trimethylsiloxy-terminated PDMS 5 cSt",
            "n-octyltriethoxysilane-derived graft on silica",
        ),
    ]
    spectral = np.interp(
        WAVE * 1e9, [370, 470, 520, 590, 660, 880], [2.45, 2.37, 2.35, 2.34, 2.36, 2.21]
    ) + 1j * np.interp(
        WAVE * 1e9,
        [370, 470, 520, 590, 660, 880],
        [0.108, 0.054, 0.083, 0.131, 0.137, 0.173],
    )
    width = 0.045
    rows = []
    for name, diam, core, n, rho, eta, carrier, surface in cases:
        a = diam * 1e-9 / 2
        f = (core / diam) ** 3
        shell = 1.46**2
        # Internal magnetite porosity represented by silica-filled pores.
        p = 0.65 * (spectral**2 - shell) / (spectral**2 + 2 * shell)
        effective_core = shell * (1 + 2 * p) / (1 - p)
        p = f * (effective_core - shell) / (effective_core + 2 * shell)
        particle = shell * (1 + 2 * p) / (1 - p)
        contrast = (particle - n * n) / (particle + 2 * n * n)
        # Integrate representative diameter variation against exact single-sphere Mie.
        nodes, w = np.polynomial.hermite.hermgauss(9)
        radii = a * (1 + np.sqrt(2) * width * nodes)
        cross = np.array(
            [mie(np.sqrt(particle) / n, 2 * np.pi * n * r / WAVE) for r in radii]
        )
        scatter, absorb = np.einsum(
            "i,ijk->jk", w / np.sqrt(np.pi) * np.pi * radii**2, cross
        ) / (4 * np.pi / 3 * np.dot(w / np.sqrt(np.pi), radii**3))
        phi, thick = np.meshgrid(
            np.geomspace(0.00005, 0.15, 90), np.geomspace(0.1e-6, 50e-6, 85)
        )
        clean = 1 / (
            1 / (1 - ((n - 1) / (n + 1)) ** 2)
            + 1 / (1 - ((1.52 - n) / (1.52 + n)) ** 2)
            + 1 / (1 - ((1.52 - 1) / (1.52 + 1)) ** 2)
            - 2
        )
        path = x.array((phi * thick).ravel()[:, None], dtype=x.float32)
        # All scattering counted as haze. Total T uses the upper limit that all
        # scattered light is forward. Clear coherent notch neglects on-state loss.
        absorption = path * x.array(absorb, dtype=x.float32)
        scattering = path * x.array(scatter, dtype=x.float32)
        trans = np.asarray(
            clean * (x.exp(-absorption) @ x.array(weights, dtype=x.float32))
        )
        haze = np.asarray((-x.expm1(-scattering)) @ x.array(weights, dtype=x.float32))
        delta_max = 3 * n * abs(contrast.real)
        reflect = np.asarray(
            x.tanh(np.pi * path * x.array(delta_max / WAVE, dtype=x.float32)) ** 2
        )
        # Residence scale for gravity-driven loss through an open lower edge.
        drain = 3 * eta * 0.04 / (rho * 9.81 * thick.ravel() ** 2)
        valid = (trans >= 0.90) & (haze <= 0.01) & (drain >= 86400)
        best = np.argmax(np.where(valid, reflect[:, 30], -1))
        ix = np.unravel_index(best, phi.shape)
        fraction = float(phi[ix])
        h = float(thick[ix])
        delta = fraction * delta_max[30]
        exact = stack(n, delta, 550e-9 / (2 * n), h)
        particle_density = (1 - 0.65 * f) * 2200 + 0.65 * f * 5180
        mass = (
            fraction
            * particle_density
            / (fraction * particle_density + (1 - fraction) * rho)
        )
        clear_direct = clean * np.exp(-fraction * h * (scatter + absorb))
        actual_haze = -np.expm1(-fraction * h * scatter)
        sediment = 2 * (particle_density - rho) * 9.81 * a * a / (9 * eta)
        field = field_pair(core * 1e-9, diam * 1e-9, n, eta) if core else None
        row = dict(
            id=name,
            carrier=carrier,
            surface=surface,
            outer_nm=diam,
            core_nm=core,
            CV=width,
            phi=fraction,
            particle_mass_fraction=mass,
            magnetite_volume_fraction=fraction * 0.65 * f,
            thickness_um=h * 1e6,
            clear_T_upper=float(trans[best]),
            haze_proxy=float(haze[best]),
            clear_direct_T=float(clear_direct @ weights),
            max_notch550=float(reflect[best, 30]),
            max_notch550_without_24h=float(
                reflect[(trans >= 0.90) & (haze <= 0.01), 30].max()
            ),
            exact_notch550=float(exact[30]),
            index_harmonic_upper=delta,
            safe_grid_count=int(valid.sum()),
            gravity_residence_h=float(drain[best] / 3600),
            sedimentation_um_per_h=sediment * 3.6e9,
            gravitational_Peclet=sediment * h / (KT / (6 * np.pi * eta * a)),
            brownian_pitch_erase_ms=2.303
            / (KT / (6 * np.pi * eta * a) * (2 * np.pi / (550e-9 / (2 * n))) ** 2)
            * 1e3,
            pitch_limits_nm=[max(diam, 400 / (2 * n)), 700 / (2 * n)],
            field=field,
            spectrum=dict(
                wavelength_nm=(WAVE * 1e9).tolist(),
                clear_T_direct=clear_direct.tolist(),
                clear_T_upper=(clean * np.exp(-fraction * h * absorb)).tolist(),
                clean_reflection=float(1 - clean),
                haze_proxy=actual_haze.tolist(),
                conditional_specular_notch=exact.tolist(),
            ),
        )
        rows.append(row)
    return rows


if __name__ == "__main__":
    import sys

    backend = sys.argv[1]
    if backend == "mlx":
        import mlx.core as xp
    else:
        xp = np
    (HERE / f"results_{backend}.json").write_text(
        json.dumps(screen(xp), indent=2) + "\n"
    )
