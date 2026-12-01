"""Inverse finite-wavevector transition bounds and optical verification."""

import json
import sys
import numpy as np
from scipy.constants import epsilon_0, mu_0
from scipy.integrate import solve_ivp
from .screen import HERE, KT, WAVE

D = 20e-9
PHI = 0.20
H = 1.75124e-6
ETA = 0.02205
CENTER = 550e-9
N_HOST = 1.46
K = (2.13**2 - N_HOST**2) / (2.13**2 + 2 * N_HOST**2)
VP = np.pi * D**3 / 6
NI = N_HOST * np.sqrt((1 + 2 * K * PHI) / (1 - K * PHI))
PERIOD = CENTER / (2 * NI)
Q = 2 * np.pi / PERIOD
R_IDEAL = KT / (2 * VP * PHI)


def optics(amplitude, coherence):
    """Sliced Maxwell solution with layer refinement and matched exterior."""
    delta = 1.5 * N_HOST * K * amplitude
    n_layers = 600
    spectra = []
    for slices in (n_layers, 2 * n_layers):
        z = (np.arange(slices) + 0.5) * H / slices
        n = NI + delta * np.exp(-z / coherence) * np.cos(Q * z)
        product = np.tile(np.eye(2, dtype=complex), (len(WAVE), 1, 1))
        for index in n:
            phase = 2 * np.pi * index * H / slices / WAVE
            c, s = np.cos(phase), 1j * np.sin(phase)
            product = product @ np.array([[c, s / index], [s * index, c]]).transpose(
                2, 0, 1
            )
        a, b, c, d = (
            product[:, 0, 0],
            product[:, 0, 1],
            product[:, 1, 0],
            product[:, 1, 1],
        )
        denominator = NI * (a + NI * b) + (c + NI * d)
        reflection = abs((NI * (a + NI * b) - (c + NI * d)) / denominator) ** 2
        transmission = abs(2 * NI / denominator) ** 2
        np.testing.assert_allclose(reflection + transmission, 1.0, atol=2e-12)
        spectra.append(reflection)
    return spectra[-1], float(np.max(abs(spectra[0] - spectra[1])))


def phase_field():
    """Dimensionless 2D conserved amplitude test. Length unit is 1/q0."""
    count = 64
    grid = np.arange(count) * 2 * np.pi / count
    wave = np.fft.fftfreq(count) * count / 8
    kz, kx = np.meshgrid(wave, wave, indexing="ij")
    k2 = kz * kz + kx * kx
    rng = np.random.default_rng(170)
    initial = rng.normal(0, 0.013, (count, count))
    initial -= initial.mean()
    initial += 0.01 * np.cos(8 * grid)[:, None]
    results = {}
    for name, r, gradient, quartic in [
        ("clear", 0.15, (k2 - 1) ** 2, 1.0),
        ("isotropic_microphase", -0.15, (k2 - 1) ** 2, 1.0),
        ("normal_aligning_microphase", -0.15, (k2 - 1) ** 2 + 0.35 * kx * kx, 1.0),
        ("macrophase_counterexample", -0.35, k2, 1.0),
    ]:
        state = np.fft.fft2(initial)
        dt = 0.08
        # Split the negative curvature explicitly to keep the stable
        # high-frequency operator implicit.
        denominator = 1 + dt * k2 * (gradient + max(r, 0))
        for _ in range(3500):
            real = np.fft.ifft2(state).real
            derivative = np.fft.fft2(min(r, 0) * real + quartic * real**3)
            state = (state - dt * k2 * derivative) / denominator
        power = abs(state) ** 2
        assert abs(state[0, 0]) < 1e-9
        dominant = np.unravel_index(np.argmax(power), power.shape)
        results[name] = dict(
            dominant_q_over_q0=float(np.sqrt(k2[dominant])),
            dominant_normal_fraction=float(
                abs(kz[dominant]) / max(np.sqrt(k2[dominant]), 1e-15)
            ),
            fundamental_normal_amplitude=float(2 * abs(state[8, 0]) / count**2),
            rms=float(np.std(np.fft.ifft2(state).real)),
        )
    return results


def run(x):
    targets = np.array([0.1, 0.2, 0.3, 0.5])
    depths = np.array([0.25, 1.0, 2.0, 5.0, 50.0]) * 1e-6
    effective = -depths * np.expm1(-H / depths)
    amplitude = np.asarray(
        x.arctanh(x.sqrt(x.array(targets, dtype=x.float32)))[:, None]
        * x.array(CENTER / (np.pi * 1.5 * N_HOST * K * effective), dtype=x.float32)
    )
    # Conserved concentration mode. Off and on curvatures expressed
    # in units of the ideal colloid entropy curvature.
    base_rate = KT / (3 * np.pi * ETA * D) * Q**2
    rows = []
    angle = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    for mobility in (0.05, 0.2, 1.0):
        seed = 0.01
        off = np.log(10) / (0.1 * base_rate * mobility)
        on = np.log((seed**-2 - 1) / (0.9**-2 - 1)) / (2 * 0.1 * base_rate * mobility)
        path = solve_ivp(
            lambda _, y: base_rate * mobility * on * y * (1 - y * y),
            [0, 0.1],
            [seed],
            rtol=1e-9,
            atol=1e-11,
        )
        np.testing.assert_allclose(path.y[0, -1], 0.9, atol=1e-8)
        rows.append(
            dict(
                relative_mobility=mobility,
                off_r_over_ideal=off,
                on_abs_r_over_ideal=on,
                total_shift_Pa=float((on + off) * R_IDEAL),
                initial_peak=seed,
                independent_end_peak=float(path.y[0, -1]),
            )
        )
    vg = np.pi * (10e-9) ** 3 / 6
    fields = []
    for field in (0.01, 0.03, 0.05, 0.1):
        arg = 480e3 * vg * field / KT
        work = 0.0005 * KT / vg * np.log(np.sinh(arg) / arg)
        fields.append(
            dict(
                B_mT=field * 1e3,
                full_magnetic_free_energy_J_m3=work,
                quadratic_delta_chi_for_fastest_shift=rows[-1]["total_shift_Pa"]
                * mu_0
                / field**2,
            )
        )
    spectra = []
    for t, a in zip(targets, amplitude[:, -1]):
        refl, error = optics(a, depths[-1])
        phi = PHI + a * np.cos(angle)
        entropy = np.mean(phi * np.log(phi / PHI)) * KT / VP
        spectra.append(
            dict(
                target=t,
                amplitude=a.item(),
                phi_range=[float(PHI - a), float(PHI + a)],
                ideal_mixing_entropy_cost_J_m3=float(entropy),
                center_R=float(refl[30]),
                grid_error=error,
                spectrum_R=refl.tolist(),
            )
        )
    return dict(
        period_nm=PERIOD * 1e9,
        mean_index=NI,
        reference_curvature_Pa=R_IDEAL,
        targets=targets.tolist(),
        coherence_um=(depths * 1e6).tolist(),
        required_phi_amplitude=amplitude.tolist(),
        kinetics=rows,
        fields=fields,
        dielectric_quadratic_coefficient_at_100kV_m=rows[-1]["total_shift_Pa"]
        / (epsilon_0 * 1e10),
        wavelength_nm=(WAVE * 1e9).tolist(),
        spectra=spectra,
        phase_field=phase_field(),
    )


if __name__ == "__main__":
    if sys.argv[1] == "mlx":
        import mlx.core as xp
    else:
        xp = np
    (HERE / ("transition_" + sys.argv[1] + ".json")).write_text(
        json.dumps(run(xp), indent=2) + "\n"
    )
