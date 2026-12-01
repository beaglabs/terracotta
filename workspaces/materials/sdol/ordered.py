"""Inverse screen for tuning equilibrium photonic lattices in exposed films."""

import json
import sys
import numpy as np
from scipy.constants import mu_0, epsilon_0, elementary_charge
from scipy.optimize import brentq
from .decoupled import coefficients
from .screen import HERE, KT, WAVE, stack

BANDS = np.arange(400, 701, 10) * 1e-9
CENTER = 550e-9
PACKING = 2 * np.pi / (9 * np.sqrt(3))
MEDIA = [
    ("phenyl trimethicone", 1.46, 980.0, 0.02205, 2.7),
    ("PDMS 5 cSt", 1.397, 913.0, 0.004565, 2.7),
    ("PDMS 1000 cSt", 1.4035, 970.0, 0.970, 2.7),
    ("glycerol", 1.473, 1260.0, 0.93, 42.0),
    ("ethylene glycol", 1.432, 1113.0, 0.016, 37.0),
]
SOLIDS = [("silica", 1.46, 2200), ("zirconia", 2.13, 5680), ("anatase", 2.45, 3900)]


def lattice(wavelengths, diameter, host, particle):
    contrast = (particle**2 - host**2) / (particle**2 + 2 * host**2)

    def mean_index(phi):
        return host * np.sqrt((1 + 2 * contrast * phi) / (1 - contrast * phi))

    roots = []
    for wavelength in wavelengths:

        def residual(phi):
            return (
                2 * mean_index(phi) * diameter * (PACKING / phi) ** (1 / 3) - wavelength
            )

        roots.append(
            brentq(residual, 1e-8, 0.74048) if residual(0.74048) < 0 else np.nan
        )
    fraction = np.array(roots)
    return (
        fraction,
        wavelength_period(wavelengths, mean_index(fraction)),
        mean_index(fraction),
    )


def wavelength_period(wavelength, index):
    return wavelength / (2 * index)


def screen(x):
    data = np.loadtxt(
        HERE.parent / "inverse_optics/cie_d65_photopic_weights.csv", delimiter=","
    )
    weights = np.interp(WAVE * 1e9, *data.T)
    weights /= weights.sum()
    results = []
    for host, nh, rho, eta, eps in MEDIA:
        hmax = np.sqrt(3 * eta * 0.04 / (rho * 9.81 * 86400))
        clean = 1 / (
            1 / (1 - ((nh - 1) / (nh + 1)) ** 2)
            + 1 / (1 - ((nh - 1.52) / (nh + 1.52)) ** 2)
            + 1 / (1 - ((1.52 - 1) / (1.52 + 1)) ** 2)
            - 2
        )
        for oxide, np_, density in SOLIDS:
            contrast = (np_**2 - nh**2) / (np_**2 + 2 * nh**2)
            for diam_nm in range(20, 171, 5):
                diameter = diam_nm * 1e-9
                fraction, d, mean = lattice(BANDS, diameter, nh, np_)
                valid = (fraction <= 0.5) & np.isfinite(d)
                d, mean, fraction, wl = [v[valid] for v in (d, mean, fraction, BANDS)]
                if not len(wl):
                    continue
                sca, _ = coefficients(np_, diameter, nh)
                q = 2 * np.pi / d
                qr = q * diameter / 2
                form = abs(3 * (np.sin(qr) - qr * np.cos(qr)) / qr**3)
                # A 1D-projected displacement RMS of 0 to 8% of nearest spacing.
                # Coherence depth and clear-state scattering are brackets.
                for scattering_factor in (1.0, 0.3, 0.1):
                    clear_kernel = x.array(
                        fraction[:, None] * sca * scattering_factor, dtype=x.float32
                    )

                    def haze_at(h):
                        return np.asarray(
                            -x.expm1(
                                -clear_kernel * x.array(h[:, None], dtype=x.float32)
                            )
                            @ x.array(weights, dtype=x.float32)
                        )

                    upper = np.full_like(d, hmax)
                    lower = np.zeros_like(d)
                    for _ in range(18):
                        mid = (upper + lower) / 2
                        ok = haze_at(mid) <= 0.01
                        lower = np.where(ok, mid, lower)
                        upper = np.where(ok, upper, mid)
                    h = lower
                    for rms, coherence in (
                        (0.0, np.inf),
                        (0.08, 1e-6),
                        (0.08, 0.25e-6),
                    ):
                        active = (
                            h
                            if not np.isfinite(coherence)
                            else -coherence * np.expm1(-h / coherence)
                        )
                        dn = (
                            3
                            * nh
                            * abs(contrast)
                            * fraction
                            * form
                            * np.exp(-0.5 * (q * rms * d * np.sqrt(1.5)) ** 2)
                        )
                        reflect = np.asarray(
                            x.tanh(x.array(np.pi * dn * active / wl, dtype=x.float32))
                            ** 2
                        )
                        for j in np.flatnonzero(h >= 3 * d):
                            results.append(
                                dict(
                                    host=host,
                                    oxide=oxide,
                                    diameter_nm=diam_nm,
                                    lambda_nm=round(wl[j] * 1e9),
                                    phi=fraction[j].item(),
                                    solid_wt_percent=100
                                    * fraction[j]
                                    * density
                                    / (fraction[j] * density + (1 - fraction[j]) * rho),
                                    period_nm=d[j] * 1e9,
                                    mean_index=mean[j].item(),
                                    film_um=h[j] * 1e6,
                                    scattering_factor=scattering_factor,
                                    rms_fraction=rms,
                                    coherence_um=None
                                    if not np.isfinite(coherence)
                                    else coherence * 1e6,
                                    direct_T_lower=clean * 0.99,
                                    R=float(reflect[j]),
                                    delta_n=dn[j].item(),
                                )
                            )
    return results


def tuning(best):
    d = best["period_nm"] * 1e-9
    diameter = best["diameter_nm"] * 1e-9
    host, nh, rho, eta, eps = next(row for row in MEDIA if row[0] == best["host"])
    phi = best["phi"]
    cells = phi / (np.pi * diameter**3 / 6)
    radius = (3 / (4 * np.pi * cells)) ** (1 / 3)
    nn = d * np.sqrt(1.5)
    bjerrum = elementary_charge**2 / (4 * np.pi * epsilon_0 * eps * KT)
    # The same effective charge supplies counterions in this salt-free check.
    # The OCP threshold is a weak-screening benchmark, not a phase classifier.
    min_z = np.sqrt(172 * radius / bjerrum)
    cases = []
    optimum_z = (4 / (nn * np.sqrt(4 * np.pi * bjerrum * cells))) ** 2
    for z in (min_z, optimum_z, 20.0, 50.0, 100.0, 200.0):
        screening = np.sqrt(4 * np.pi * bjerrum * cells * z)
        gamma = z * z * bjerrum / radius
        pair = z * z * bjerrum / nn * np.exp(-screening * nn)
        # Nearest-neighbor affine uniaxial lattice curvature from explicit FCC
        # (111)-normal bonds, at fixed screening. Does not include prestress.
        normal_projection_squared = 2 / 3
        curvature = 3 * cells * KT * pair * normal_projection_squared**2 * (
            (screening * nn) ** 2 + 3 * screening * nn + 3
        ) - 3 * cells * KT * pair * normal_projection_squared * (1 + screening * nn)
        cases.append(
            dict(
                effective_charge_e=z,
                screening_nm=1e9 / screening,
                kappa_ws=screening * radius,
                gamma_ocp=gamma,
                pair_kT=pair,
                fixed_screening_affine_B_Pa=curvature,
            )
        )
    # Hold an ordered phase and apply longitudinal stress. These modulus values
    # bracket a sensitivity, rather than infer a material coefficient.
    stress_e = 0.5 * epsilon_0 * eps * 1e10
    stress_b = 1.994
    pressures = [10.0, 100.0, 1000.0]
    compress = [
        dict(
            modulus_Pa=p,
            electric_log_strain=stress_e / p,
            magnetic_log_strain=stress_b / p,
            stress_for_700_to_400_Pa=p * np.log(700 / 400),
        )
        for p in pressures
    ]
    # Slender-rod estimate for an entirely immersed, preordered free domain.
    rod = []
    for length in (0.75e-6, 1.5e-6, 3e-6):
        diameter_rod = 150e-9
        zeta = np.pi * eta * length**3 / (3 * (np.log(length / diameter_rod) - 0.8))
        volume = np.pi * diameter_rod**2 / 4 * length
        energy = max(3 * KT, zeta * np.log(10) / (0.2))
        rod.append(
            dict(
                length_um=length * 1e6,
                required_alignment_energy_kT=energy / KT,
                delta_chi_at_30mT=2 * mu_0 * energy / (0.03**2 * volume),
                free_rotation_time_ms=zeta / (2 * KT) * 1e3,
            )
        )
    return dict(
        fcc_nn_nm=nn * 1e9,
        free_diffusion_pitch_t90_ms=1e3
        * np.log(10)
        / (KT / (3 * np.pi * eta * diameter) * (2 * np.pi / d) ** 2),
        free_diffusion_40mm_redistribution_s=0.04**2
        / (KT / (3 * np.pi * eta * diameter)),
        required_ideal_index_harmonic_50_percent=np.arcsinh(1)
        * CENTER
        / (np.pi * best["film_um"] * 1e-6),
        cases=cases,
        compress=compress,
        maxwell_electric_stress_at_100kV_m_Pa=stress_e,
        independent_magnetite_work_scale_Pa=stress_b,
        free_domain_rotation=rod,
        external_30deg_to_internal_deg=np.rad2deg(np.arcsin(0.5 / best["mean_index"])),
        tilt_green_below_400_nm_at_normal_deg=np.rad2deg(np.arccos(400 / 550)),
    )


def main():
    backend = sys.argv[1]
    if backend == "mlx":
        import mlx.core as xp
    else:
        xp = np
    rows = screen(xp)
    maxima = []
    for search_nm in (400, 450, 550, 650, 700):
        for s in (1.0, 0.3, 0.1):
            for rms, xi in ((0.0, None), (0.08, 1.0), (0.08, 0.25)):
                subset = [
                    r
                    for r in rows
                    if r["lambda_nm"] == search_nm
                    and r["scattering_factor"] == s
                    and r["rms_fraction"] == rms
                    and r["coherence_um"] == xi
                ]
                if subset:
                    maxima.append(max(subset, key=lambda r: r["R"]))
    best = max(
        (
            r
            for r in rows
            if r["lambda_nm"] == 550
            and r["scattering_factor"] == 1.0
            and r["rms_fraction"] == 0.0
        ),
        key=lambda r: r["R"],
    )
    host_references = [
        max(
            (
                row
                for row in rows
                if row["host"] == host
                and row["lambda_nm"] == 550
                and row["scattering_factor"] == 1.0
                and row["rms_fraction"] == 0.0
            ),
            key=lambda row: row["R"],
        )
        for host, *_ in MEDIA
    ]
    for row in host_references:
        reflection = stack(
            row["mean_index"],
            row["delta_n"],
            row["period_nm"] * 1e-9,
            row["film_um"] * 1e-6,
        )
        row["independent_R550"] = float(reflection[30])
        row["ideal_R_spectrum"] = reflection.tolist()
        row["actuation"] = tuning(row)
    out = dict(
        admissible_rows=len(rows),
        maxima=maxima,
        reference_550=best,
        host_references=host_references,
        wavelength_nm=(WAVE * 1e9).tolist(),
    )
    (HERE / f"ordered_{backend}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
