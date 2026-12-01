"""Open-cell charge, anchoring and response sensitivities for a Fourier harmonic."""

import numpy as np
from scipy.constants import Boltzmann, elementary_charge, epsilon_0, Avogadro
from scipy.linalg import solve_banded
from scipy.optimize import minimize

H = 10e-6
EPSILON = 10 * epsilon_0
REFERENCE_PITCH = 1.87e-6
REFERENCE_BIAS = 2e6
TARGET_OPD = 5.44e-9
THERMAL_V = Boltzmann * 298.15 / elementary_charge


def robin(source, step, bottom, top):
    """Solve (-d²/dx²+1)y=f with outward derivative + B y=0.

    Dirichlet endpoints are indicated by None. x is k*z.
    """
    source = np.array(source, copy=True)
    rhs = 2 / step**2
    a = np.zeros((3, len(source)))
    a[1] = rhs + 1
    a[0, 1:] = a[2, :-1] = -rhs / 2
    for i, band, off, b in ((0, 0, 1, bottom), (-1, 2, -2, top)):
        if b is None:
            a[1, i], a[band, off], source[i] = 1, 0, 0
        else:
            a[1, i] += 2 * b / step
            a[band, off] = -rhs
    return solve_banded((1, 1), a, source)


def director_base(anchoring_bottom, anchoring_top, elastic, h):
    """One elastic constant, planar glass and homeotropic free interface."""

    def energy(tilt):
        bottom, top = tilt
        return (
            (top - bottom) ** 2 * elastic / h
            + anchoring_bottom * np.sin(bottom) ** 2
            + anchoring_top * np.cos(top) ** 2
        ) / 1e-6

    starts = np.array([[0, 0], [0, np.pi / 2], [np.pi / 2, np.pi / 2], [0.8, 0.8]])
    solutions = [
        minimize(
            energy,
            x,
            bounds=((0, np.pi / 2), (0, np.pi / 2)),
            method="L-BFGS-B",
            options={"ftol": 1e-14},
        )
        for x in starts
    ]
    return min(solutions, key=lambda r: r.fun).x


def profile(pitch, h, alpha, electric, anchored, elastic, w_bottom, w_top, count=161):
    """Return depth-averaged torque projection and bulk electrostatic field."""
    k = 2 * np.pi / pitch
    x = np.linspace(0, k * h, count)
    step = x[1]
    # Illumination enters from air at z=h.
    source = np.exp(-alpha * (h - x / k))
    if electric == "ITO":
        electric_bounds = (None, None)
    else:
        # Perturbation potential + normal displacement continue into glass and air.
        electric_bounds = (6 / 10, 1 / 10)
    space = robin(source, step, *electric_bounds)
    if anchored == "aligned":
        response = robin(space, step, None, None)
        projection = np.ones_like(x)
    else:
        tilt = director_base(w_bottom, w_top, elastic, h)
        delta = np.array([tilt[0], tilt[1] - np.pi / 2])
        stiffness = np.maximum(np.cos(2 * delta), 0) * np.array([w_bottom, w_top])
        response = robin(space, step, *(stiffness / (elastic * k)))
        projection = np.sin(2 * np.linspace(*tilt, count))
    return dict(
        bulk_field=float(np.trapezoid(space, x) / x[-1]),
        optic_torque=float(np.trapezoid(response * projection, x) / x[-1]),
    )


def electric_response(pitch, bias, trap_wt, active_fraction, projection):
    """Illustrative drift/diffusion one-trap magnitude for a flexoelectric route.

    Projection parameter maps cell DC field into the effective drive seen by
    this harmonic. It is fitted neither to two-beam gain nor to a liquid OPD.
    """
    k = 2 * np.pi / np.asarray(pitch)
    total_traps = 1000 * (trap_wt / 100) / 0.3152 * Avogadro
    eq = elementary_charge * total_traps * active_fraction / (EPSILON * k)
    ed = THERMAL_V * k
    # Retain the distinction between the zero-bias diffusion quadrature and drift.
    field = projection * bias
    return (field + 1j * ed) / (1 + ed / eq + 1j * field / eq)


def mechanism_cases(pitch, h=H, alpha=1e4, elastic=10e-12, wb=2e-6, wa=1e-5):
    """Isolate removing electrodes, confinement anchoring, bias and domains."""
    current = []
    for name, electric, anchored, bias, order in (
        ("closed_cell", "ITO", "aligned", 2e6, 1.0),
        ("air_glass_dielectric_boundaries_only", "exposed", "aligned", 2e6, 1.0),
        ("air_glass_anchoring_only", "exposed", "hybrid", 2e6, 1.0),
        ("exposed_zero_bias_hybrid", "exposed", "hybrid", 0.0, 1.0),
        ("exposed_zero_bias_wiped", "exposed", "hybrid", 0.0, 0.6),
    ):
        p = profile(pitch, h, alpha, electric, anchored, elastic, wb, wa)
        p.update(
            name=name,
            effective_bias_V_um=bias / 1e6,
            space_charge_V_um=abs(electric_response(pitch, bias, 0.1, 0.003, 0.35))
            * 1e-6,
            coherent_axis_factor=order,
            complex_response_scale=complex(
                p["optic_torque"]
                * order
                * electric_response(pitch, bias, 0.1, 0.003, 0.35)
            ),
        )
        current.append(p)
    scale = current[0]["complex_response_scale"]
    for r in current:
        expr = r.pop("complex_response_scale") / scale
        r["paired_amplitude_gain"] = abs(expr)
        r["relative_phase_deg"] = float(np.rad2deg(np.angle(expr)))
    return current


def surface_carrier_loss(h=H):
    """Carrier continuity with either blocking surfaces or Robin loss at the exposed face."""
    rows = []
    for d in (1e-11, 1e-10, 1e-9):
        tau = 0.00096
        thickness = h / np.sqrt(d * tau)
        x = np.linspace(0, thickness, 401)
        forcing = np.exp(-1e4 * h * (1 - x / thickness))
        closed = robin(forcing, x[1], 0.0, 0.0)
        for velocity in (0.0, 1e-6, 1e-4, 1e-2):
            exposed = robin(forcing, x[1], 0.0, velocity * np.sqrt(tau / d))
            rows.append(
                dict(
                    assumed_D_m2_s=d,
                    assumed_bulk_recombination_time_ms=tau * 1e3,
                    air_boundary_recombination_velocity_m_s=velocity,
                    mean_photocharge_vs_blocking_upper_surface=float(
                        np.trapezoid(exposed, x) / np.trapezoid(closed, x)
                    ),
                )
            )
    return rows


def phases():
    return dict(
        assumed_house_temperature_range_C=[15, 35],
        ternary_parent_Cry_SmC_C=6.4,
        ternary_parent_SmC_SmA_C=48.1,
        binary_parent_Cry_SmC_C=14.8,
        binary_parent_SmC_SmA_C=55.6,
        parent_thermal_margin_C=dict(ternary=[8.6, 13.1], binary=[0.2, 20.6]),
        source="https://doi.org/10.1080/15421406.2022.2031773",
        doped_open_film_liquidity_and_rewipe="unmeasured",
    )
