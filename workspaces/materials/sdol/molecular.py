"""Conditional exposed molecular helix bounds and polarized Maxwell checks."""

import json
import sys
import numpy as np
from scipy.constants import epsilon_0, mu_0
from scipy.linalg import expm
from scipy.optimize import minimize
from .screen import HERE, WAVE

CENTER = 550e-9


def optical(beta, phase, h, n_o, n_e, exterior=None):
    """Tangential E/H transfer through a tilted uniaxial dielectric at normal incidence."""
    background = (n_o + n_e) / 2
    eye = np.eye(2)
    zero = np.zeros((2, 2))
    front, rear = exterior or (background, background)
    basis = np.block([[eye, eye], [front * eye, -front * eye]])
    inv = np.linalg.inv(np.block([[eye, eye], [rear * eye, -rear * eye]]))
    wave = WAVE
    total = np.broadcast_to(np.eye(4, dtype=complex), (len(wave), 4, 4)).copy()
    # Rotate each slice's effective dielectric tensor, eliminating E_z via D_z=0.
    for tilt, angle in zip(beta, phase):
        d = n_e * n_e - n_o * n_o
        transverse = (
            d * np.sin(tilt) ** 2 * n_o * n_o / (n_o * n_o + d * np.cos(tilt) ** 2)
        )
        u = np.array([np.cos(angle), np.sin(angle)])
        eps = n_o * n_o * eye + transverse * np.outer(u, u)
        generator = np.block([[zero, eye], [eps, zero]])
        layer = expm(1j * (2 * np.pi * h / len(beta) / wave)[:, None, None] * generator)
        total = layer @ total
    tmat = inv @ total @ basis
    r = -np.linalg.solve(tmat[:, 2:, 2:], tmat[:, 2:, :2])
    t = tmat[:, :2, :2] + tmat[:, :2, 2:] @ r
    power = abs(r) ** 2
    np.testing.assert_allclose(
        power.sum(axis=1) + (rear / front) * (abs(t) ** 2).sum(axis=1), 1.0, atol=2e-10
    )
    return power.sum(axis=(1, 2)) / 2, np.linalg.eigvalsh(
        r.conj().transpose(0, 2, 1) @ r
    )


def surface_profile(h, pitch, electric, glass_w, air_w, count=100):
    """Frank free-boundary trial profile. Free azimuth, competing surface tilt."""
    z = (np.arange(count) + 0.5) * h / count
    dz = h / count
    splay, twist, bend = 10e-12, 3e-12, 0.45e-12
    q0 = 2 * np.pi / pitch

    def energy(tilt):
        angle = (tilt[1:] + tilt[:-1]) / 2
        elastic = splay * np.sin(angle) ** 2 + bend * np.cos(angle) ** 2
        slope = np.diff(tilt) / dz
        sin2 = np.sin(tilt) ** 2
        den = twist * sin2 + bend * (1 - sin2)
        local = 0.5 * twist * q0 * q0 * bend * (1 - sin2) / den
        local -= 0.5 * epsilon_0 * 4 * electric**2 * (1 - sin2)
        surface = 0.5 * (glass_w * np.cos(tilt[0]) ** 2 + air_w * sin2[-1])
        value = np.sum(local) * dz + 0.5 * np.sum(elastic * slope**2) * dz + surface
        gradient = (
            dz
            * np.sin(2 * tilt)
            * (
                -0.5 * twist**2 * q0 * q0 * bend / den**2
                + 0.5 * epsilon_0 * 4 * electric**2
            )
        )
        mean_term = 0.25 * (splay - bend) * np.sin(2 * angle) * slope**2 * dz
        gradient[:-1] += mean_term - elastic * slope
        gradient[1:] += mean_term + elastic * slope
        gradient[0] -= 0.5 * glass_w * np.sin(2 * tilt[0])
        gradient[-1] += 0.5 * air_w * np.sin(2 * tilt[-1])
        return value * 1e6, gradient * 1e6

    starts = (
        np.full(count, 0.02),
        np.full(count, np.pi / 2 - 0.02),
        np.linspace(1.52, 0.1, count),
    )
    fits = [
        minimize(
            energy,
            start,
            bounds=[(0, np.pi / 2)] * count,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 1500, "ftol": 1e-11},
        )
        for start in starts
    ]
    fit = min(fits, key=lambda result: result.fun)
    tilt = fit.x
    den = twist * np.sin(tilt) ** 2 + bend * np.cos(tilt) ** 2
    q = twist * q0 / den
    return z, tilt, (q.cumsum() - 0.5 * q) * dz, fit.fun, fit.success


def drive():
    # Favorable remote air-gap plane capacitor. The conducting surfaces in
    # this model lie outside the open film and span the aperture.
    air, glass, h = 0.01, 0.002, 1.75e-6
    linear_eps, area = 10.0, np.pi * 0.02**2
    freq = 100.0
    out = []
    for field_k in (10, 50, 200, 400, 1000):
        e = field_k * 1000
        for sigma in (1e-9, 1e-7, 1e-6):
            ec = linear_eps - 1j * sigma / (2 * np.pi * freq * epsilon_0)
            voltage = abs(e * (ec * (air + glass / 7) + h))
            current = 2 * np.pi * freq * epsilon_0 * abs(ec) * e * area
            out.append(
                dict(
                    local_kV_m=field_k,
                    conductivity_S_m=sigma,
                    remote_plate_V_rms=voltage,
                    air_field_V_m=abs(ec) * e,
                    current_A_rms=current,
                    reactive_VA=voltage * current,
                    film_dissipation_W=sigma * e * e * area * h,
                    ideal_edge_gap_V=0.04 * e,
                )
            )
    return out


def run(x):
    results = {}
    targets = [0.1, 0.2, 0.3, 0.49]
    biref = x.array([0.03, 0.07, 0.12, 0.20, 0.25], dtype=x.float32)
    thickness = x.array([1.0, 1.75, 3.0, 5.0, 10.0], dtype=x.float32)
    r = 0.5 * x.tanh(np.pi * thickness[:, None] * biref / 0.55) ** 2
    results["analytic"] = {
        "biref": np.asarray(biref).tolist(),
        "h_um": np.asarray(thickness).tolist(),
        "unpolarized_R": np.asarray(r).tolist(),
        "target": targets,
        "h_needed_um": np.asarray(
            0.55
            * x.arctanh(x.sqrt(2 * x.array(targets, dtype=x.float32)))[None, :]
            / (np.pi * biref[:, None])
        ).tolist(),
    }
    h = 1.75e-6
    n_o, n_e = 1.52, 1.72
    pitch = CENTER / ((n_o + n_e) / 2)
    cases = []
    for name, handed in [
        ("uniform", False),
        ("one_handed", True),
        ("opposite_serial", True),
    ]:
        z = (np.arange(128) + 0.5) * h / 128
        phase = 2 * np.pi * z / pitch if handed else np.zeros_like(z)
        if name == "opposite_serial":
            phase = np.where(z <= h / 2, phase, 2 * np.pi * (h - z) / pitch)
        spectrum, eigs = optical(np.full_like(z, np.pi / 2), phase, h, n_o, n_e)
        cases.append(
            dict(
                name=name,
                R550=float(spectrum[30]),
                eigen_R550=eigs[30].tolist(),
                R=spectrum.tolist(),
            )
        )
    flat, _ = optical(np.zeros(8), np.zeros(8), h, n_o, n_e, exterior=(1.0, 1.52))
    rear_fresnel = ((1.52 - 1) / (1.52 + 1)) ** 2
    results["unwound_clear_direct_T"] = ((1 - flat) * (1 - rear_fresnel)).tolist()
    # Diamagnetic field required to equal the dielectric torque density,
    # and vacuum polarization-field scale for an unscreened polar tilt.
    results["comparison"] = dict(
        magnetic_T_equal_to_one_MV_m_at_delta_chi_1e6=float(
            1e6 * np.sqrt(mu_0 * epsilon_0 * 4 / 1e-6)
        ),
        air_field_V_m_if_1percent_of_polarization_projects_normal=0.01
        * 0.044
        / epsilon_0,
        optical_pitch_for_400_to_700_nm=(np.array([400, 700]) / 1.62).tolist(),
    )
    results["optical"] = cases
    exposed = []
    for pitch_, field, glass, air in [
        (pitch, 0.0, 10e-6, 0.0),
        (pitch, 0.0, 10e-6, 10e-6),
        (pitch, 0.0, 1e-6, 100e-6),
        (1.8e-6, 0.3e6, 10e-6, 10e-6),
        (1.8e-6, 1.8e6, 10e-6, 10e-6),
        (1.8e-6, 1.8e6, 1e-6, 100e-6),
        (1.8e-6, 3e6, 10e-6, 10e-6),
    ]:
        z, b, p, f, success = surface_profile(h, pitch_, field, glass, air)
        spectrum, _ = optical(b, p, h, n_o, n_e)
        j = np.argmax(spectrum)
        exposed.append(
            dict(
                pitch0_nm=pitch_ * 1e9,
                E_V_m=field,
                glass_planar_uJ_m2=glass * 1e6,
                air_homeotropic_uJ_m2=air * 1e6,
                fit_converged=bool(success),
                cone_deg=np.rad2deg(b[[0, len(b) // 2, -1]]).tolist(),
                free_energy_uJ_m2=f,
                peak_nm=float(WAVE[j] * 1e9),
                peak_R=float(spectrum[j]),
                R=spectrum.tolist(),
            )
        )
    results["exposed_trial"] = exposed
    results["wavelength_nm"] = (WAVE * 1e9).tolist()
    results["drive"] = drive()
    # Frank diffusion time for a whole-thickness recovery mode.
    results["terminal_reference"] = [
        dict(
            h_um=h,
            gamma_Pa_s=gamma,
            t90_ms=np.log(10) * gamma * (h * 1e-6) ** 2 / (np.pi**2 * 3e-12) * 1000,
            eta_min_24h_Pa_s=980 * 9.81 * (h * 1e-6) ** 2 * 86400 / (3 * 0.04),
        )
        for h in (1.75, 3.0, 5.0, 10.0)
        for gamma in (0.02, 0.1, 0.5)
    ]
    return results


if __name__ == "__main__":
    backend = sys.argv[1]
    if backend == "mlx":
        import mlx.core as xp
    else:
        xp = np
    (HERE / f"molecular_{backend}.json").write_text(
        json.dumps(run(xp), indent=2) + "\n"
    )
