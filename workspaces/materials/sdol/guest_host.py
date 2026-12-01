"""Bounded guest-host spectral and exposed-film inverse screen."""

import json
import sys
import numpy as np
from scipy.constants import epsilon_0, mu_0
from scipy.optimize import minimize
from .screen import HERE, WAVE, mie
from .molecular import drive

NM = WAVE * 1e9
# Centers and S from E7 measurements. Peak epsilon transferred from solution,
# widths are sensitivity coordinates rather than fits to raw spectra.
DYES = (
    dict(
        name="AQ1",
        mw=502.658,
        bands=((420, 9000, -0.103, 48), (654, 20700, 0.432, 104)),
    ),
    dict(
        name="AQ3",
        mw=558.678,
        bands=((334, 20900, 0.537, 53), (506, 7700, -0.255, 108)),
    ),
)
K = 12e-12
GAMMA = 0.2326
DELTA_EPS = 14.1
N_O, N_E = 1.5216, 1.7462
HOST_DENSITY = 1030.0


def axes(recipe, h_um, epsilon_scale=1.0, width_scale=1.0, shift=0.0, order_scale=1.0):
    a = np.zeros((len(NM), 2))
    for dye, wt in zip(DYES, recipe):
        molar = HOST_DENSITY * wt / 100 / dye["mw"]
        for center, peak, order, width in dye["bands"]:
            curve = peak * np.exp(
                -4 * np.log(2) * ((NM - center - shift) / (width * width_scale)) ** 2
            )
            a += (
                np.log(10)
                * molar
                * h_um
                * 1e-4
                * epsilon_scale
                * curve[:, None]
                * (1 + order * order_scale * np.array([-1.0, 2.0]))
            )
    return a


def direct(a, lever, particles=0.0):
    # Transverse eigenaxes have absorption a_perp and a_perp+lever*(a_par-a_perp).
    return (
        0.5
        * 0.916
        * (np.exp(-a[..., 0]) + np.exp(-a[..., 0] - lever * (a[..., 1] - a[..., 0])))
        * np.exp(-particles)
    )


def maxwell(a, h):
    """Independent absorbing layer transfer at normal incidence.

    Return direct transmission (single pass through the rear glass surface),
    front reflection and layer absorption from extinction coefficients.
    """
    rows = []
    rear = ((1.52 - 1) / (1.52 + 1)) ** 2
    for m, nr in enumerate((N_O, N_E)):
        n = nr + 1j * a[:, m] * WAVE / (4 * np.pi * h)
        front = (1 - n) / (1 + n)
        back = (n - 1.52) / (n + 1.52)
        p = np.exp(2j * np.pi * n * h / WAVE)
        r = abs((front + back * p**2) / (1 + front * back * p**2)) ** 2
        t = 1.52 * abs((1 + front) * (1 + back) * p / (1 + front * back * p**2)) ** 2
        assert np.all(r + t <= 1 + 1e-10)
        rows.append([t * (1 - rear), r, 1 - r - t])
    return np.asarray(rows)


def tilt(h, field, bottom, top, polar=0.0):
    """One-dimensional Frank slab with planar bottom and homeotropic air.

    Tilt measured from surface normal. Positive field is tangential.
    Polar torque here is a deliberately unscreened, aligned upper response.
    """
    n = 80
    dz = h / n
    dielectric = epsilon_0 * DELTA_EPS * field**2

    def objective(b):
        dif = np.diff(b)
        f = (
            0.5 * K * np.dot(dif, dif) / dz
            - 0.5 * dielectric * np.sum(np.sin(b) ** 2) * dz
        )
        f -= polar * field * np.sum(np.sin(b)) * dz
        f += 0.5 * (bottom * np.cos(b[0]) ** 2 + top * np.sin(b[-1]) ** 2)
        g = dz * (-0.5 * dielectric * np.sin(2 * b) - polar * field * np.cos(b))
        g[:-1] -= K * dif / dz
        g[1:] += K * dif / dz
        g[0] -= 0.5 * bottom * np.sin(2 * b[0])
        g[-1] += 0.5 * top * np.sin(2 * b[-1])
        return f * 1e6, g * 1e6

    fits = [
        minimize(
            objective,
            np.full(n, v),
            jac=True,
            bounds=[(0, np.pi / 2)] * n,
            method="L-BFGS-B",
            options={"maxiter": 450, "ftol": 1e-12},
        )
        for v in (0.02, 0.78, 1.55)
    ]
    best = min(fits, key=lambda r: r.fun)
    return float(np.mean(np.sin(best.x) ** 2)), np.rad2deg(best.x[[0, -1]]).tolist()


def edge(voltage):
    # Exact 2D pair of circular conductors. Centers 40 mm apart at the
    # air/glass interface, radius 0.5 mm. No aperture-spanning conductor.
    s, r = 0.02, 0.0005
    a = np.sqrt(s * s - r * r)
    x = np.array([-0.015, -0.01, 0.0, 0.01, 0.015])
    distance = np.linspace(0, 2e-6, 4)
    ratios = np.array(
        [
            1
            / (2 * np.arccosh(s / r))
            * np.real(1 / (x + 1j * z + a) - 1 / (x + 1j * z - a))
            for z in distance
        ]
    )
    cap = 2 * np.pi * epsilon_0 * (1 + 7) / 2 / (2 * np.arccosh(s / r)) * 0.04
    return dict(
        voltage_rms=voltage,
        field_V_m=(voltage * ratios[0]).tolist(),
        x_mm=(x * 1e3).tolist(),
        ac_frequency_hz=1000.0,
        capacitance_F=cap,
        VA=2 * np.pi * 1000 * cap * voltage**2,
    )


def jacobian(a):
    # Derivative with respect to measured optical lever p=mean(sin(beta)^2).
    # All quasistatic commands to one dyad multiply this same column.
    derivative = -0.5 * 0.916 * (a[:, 1] - a[:, 0]) * np.exp(-0.5 * (a[:, 1] + a[:, 0]))
    s = np.linalg.norm(derivative) / np.sqrt(len(NM))
    return dict(
        rms_spectral_derivative_per_unit_lever=float(s),
        ideal_normal_incidence_rank=int(s > 0),
        additional_independent_modes=0,
        lever_step_for_0p1pp_rms_detection=float(0.001 / s),
    )


def run(xp):
    source = np.loadtxt(
        HERE.parent / "inverse_optics/cie_d65_photopic_weights.csv", delimiter=","
    )
    weight = np.interp(NM, *source.T)
    weight /= weight.sum()
    recipes = {
        "E7-AQ1": (1.5, 0.0),
        "E7-AQ3": (0.0, 1.5),
        "E7-opposite-sign": (0.75, 0.75),
        "E7-AQ1-silica": (1.5, 0.0),
        "E7-AQ1-zirconia": (1.5, 0.0),
        "E7-AQ1-anatase": (1.5, 0.0),
    }
    outputs = []
    for name, recipe in recipes.items():
        for h in (0.5, 1.75, 3.0, 5.0, 10.0):
            n_particle = {"silica": 1.46, "zirconia": 2.13, "anatase": 2.45}.get(
                name.rsplit("-", 1)[-1]
            )
            scatter = 0.0
            if n_particle is not None:
                radius = 10e-9
                sca, _ = mie(n_particle / 1.6, 2 * np.pi * 1.6 * radius / WAVE)
                scatter = 0.002 * 3 * sca / (4 * radius) * h * 1e-6
            a = axes(recipe, h)
            baseline = direct(a, 0.0, scatter)
            switched = direct(a, 1.0, scatter)
            # Deliberate sensitivity bounds on solution-to-film transfer and order.
            ensemble = np.array(
                [
                    direct(axes(recipe, h, e, w, d, s), p, scatter)
                    for e in (0.6, 1.0, 1.4)
                    for w in (0.8, 1.2)
                    for d in (-15, 15)
                    for s in (0.5, 1.0)
                    for p in (0.0, 1.0)
                ]
            ).reshape(-1, 2, len(NM))
            observable = np.asarray(
                xp.array(ensemble, dtype=xp.float32)
                @ xp.array(weight, dtype=xp.float32)
            )
            shift = np.max(abs(ensemble[:, 1] - ensemble[:, 0]), axis=1)
            matrix = maxwell(a, h * 1e-6)
            j = int(np.argmax(abs(switched - baseline)))
            outputs.append(
                dict(
                    name=name,
                    dyes_wt_percent=recipe,
                    h_um=h,
                    particle_vol_fraction=0.002 if n_particle else 0,
                    peak_nm=float(NM[j]),
                    peak_transmission_change=float(switched[j] - baseline[j]),
                    photopic_homeotropic=float(baseline @ weight),
                    photopic_planar=float(switched @ weight),
                    ideal_peak_change_bounds=[float(shift.min()), float(shift.max())],
                    photopic_by_state_minmax=[
                        observable.min(axis=0).tolist(),
                        observable.max(axis=0).tolist(),
                    ],
                    single_particle_scatter_max=float(np.max(-np.expm1(-scatter))),
                    spectrum_T_homeo=baseline.tolist(),
                    spectrum_T_planar=switched.tolist(),
                    T_by_polarization_planar=matrix[:, 0].tolist(),
                    R_by_polarization_planar=matrix[:, 1].tolist(),
                    A_by_polarization_planar=matrix[:, 2].tolist(),
                    jacobian=jacobian(a),
                    whole_depth_t90_ms=float(
                        1e3 * np.log(10) * GAMMA * (h * 1e-6) ** 2 / (np.pi * np.pi * K)
                    ),
                )
            )
    fields = [edge(v) for v in (100.0, 500.0, 1000.0, 4000.0)]
    textures = []
    for h in (1.75, 5.0):
        for wb, wa in ((0.0, 10e-6), (5e-6, 10e-6), (20e-6, 2e-6)):
            for e in (
                0.0,
                fields[1]["field_V_m"][2],
                fields[-1]["field_V_m"][2],
                2e5,
                5e5,
            ):
                lever, angles = tilt(h * 1e-6, e, wb, wa)
                polar_lever, _ = tilt(h * 1e-6, e, wb, wa, polar=0.044)
                textures.append(
                    dict(
                        h_um=h,
                        glass_planar_W=wb,
                        air_normal_W=wa,
                        E_V_m=e,
                        optical_lever=lever,
                        surface_tilts_deg=angles,
                        polar_unscreened_limit=polar_lever,
                    )
                )
    # Continuous Pareto front over dye dose and thickness. No historical
    # transparency, attenuation, timing or power cutoff.
    trial = []
    for h in (0.5, 1.0, 1.75, 3.0, 5.0, 10.0):
        basis = np.stack([axes((1.0, 0.0), h), axes((0.0, 1.0), h)])
        dose = np.array(
            [
                (p, n)
                for p in np.arange(0, 1.51, 0.25)
                for n in np.arange(0, 1.51, 0.25)
                if 0 < p + n <= 1.5
            ]
        )
        modal = np.einsum("ij,jlk->ilk", dose, basis)
        m = xp.array(modal, dtype=xp.float32)
        home = 0.916 * xp.exp(-m[:, :, 0])
        plane = 0.5 * 0.916 * (xp.exp(-m[:, :, 0]) + xp.exp(-m[:, :, 1]))
        t_clear = np.asarray(home @ xp.array(weight, dtype=xp.float32))
        delta = np.asarray(plane - home)
        for k, (wt1, wt3) in enumerate(dose):
            trial.append(
                dict(
                    h_um=h,
                    AQ1_wt=float(wt1),
                    AQ3_wt=float(wt3),
                    neutral_photopic=float(t_clear[k]),
                    peak_difference=float(abs(delta[k]).max()),
                    opposed_band_depth=float(
                        max(0, min(delta[k].max(), -delta[k].min()))
                    ),
                    relaxation_ms=float(
                        1e3 * np.log(10) * GAMMA * (h * 1e-6) ** 2 / (np.pi**2 * K)
                    ),
                )
            )
    keys = (
        "neutral_photopic",
        "peak_difference",
        "opposed_band_depth",
        "relaxation_ms",
    )
    values = np.array([[r[key] for key in keys] for r in trial]) * [1, 1, 1, -1]
    pareto = [
        r
        for r, value in zip(trial, values)
        if not np.any(np.all(values >= value, axis=1) & np.any(values > value, axis=1))
    ]
    for profile in textures:
        modes = axes((1.5, 0.0), profile["h_um"])
        power = direct(modes, profile["optical_lever"])
        profile["AQ1_T654"] = float(np.interp(654, NM, power))
        profile["AQ1_photopic"] = float(power @ weight)
    return dict(
        wavelength_nm=NM.tolist(),
        candidates=outputs,
        pareto=pareto,
        inverse_trials=len(trial),
        dyes=DYES,
        edge_geometry=fields,
        normal_favorable_geometry=drive(),
        exposed_profiles=textures,
        B_T_dielectric_equivalent_100kV_m=float(
            1e5 * np.sqrt(mu_0 * epsilon_0 * DELTA_EPS / 1e-6)
        ),
    )


if __name__ == "__main__":
    backend = sys.argv[1]
    if backend == "mlx":
        import mlx.core as xp
    else:
        xp = np
    (HERE / f"guest_host_{backend}.json").write_text(
        json.dumps(run(xp), indent=2) + "\n"
    )
