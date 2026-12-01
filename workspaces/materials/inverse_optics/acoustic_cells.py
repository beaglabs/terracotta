"""Linear harmonic Rayleigh-wave / viscous compressible liquid cell in SI units."""

import numpy as np
from scipy.optimize import brentq
from numpy.polynomial.legendre import leggauss

RHO_G, YOUNG_G, POISSON_G = 2510.0, 82e9, 0.206
SHEAR_G = YOUNG_G / (2 * (1 + POISSON_G))
CS = np.sqrt(SHEAR_G / RHO_G)
CP = np.sqrt(
    YOUNG_G * (1 - POISSON_G) / (RHO_G * (1 + POISSON_G) * (1 - 2 * POISSON_G))
)
CR = brentq(
    lambda c: (
        (2 - (c / CS) ** 2) ** 2
        - 4 * np.sqrt(1 - (c / CS) ** 2) * np.sqrt(1 - (c / CP) ** 2)
    ),
    0.8 * CS,
    0.999 * CS,
)
P, S = np.sqrt(1 - (CR / CP) ** 2), np.sqrt(1 - (CR / CS) ** 2)
B = 2j * P / (1 + S * S)
# Displacements per unit complex vertical surface displacement.
MODES = np.array([[1j, P], [-S * B, 1j * B]]) / (P + 1j * B)
UX, UZ = MODES.sum(axis=0)
MODE_NORM = float(
    np.real(
        np.sum(
            (MODES.conj() @ MODES.T)
            / (np.array([P, S])[:, None] + np.array([P, S])[None, :])
        )
    )
)
NODES, WEIGHTS = leggauss(128)


def phase_depth(q, h):
    """Integrate two stable basis functions anchored at z=h and z=0."""
    return np.expm1(-q * h) / (-q)


def solve_cell(
    k,
    h,
    rho,
    viscosity,
    gamma,
    speed,
    index,
    bulk_ratio,
    photo_multiplier,
    wavelength,
    incident,
    outgoing,
):
    """Return complex equivalent OPDs per metre of local glass motion.

    exp(i*k*x-i*w*t). Isotropic Newtonian parameters at RF are a sensitivity
    assumption. First-order optical overlap uses longitudinal phase mismatch.
    """
    omega = CR * k
    mu = viscosity
    longitudinal = (4 / 3 + bulk_ratio) * mu
    ql = np.sqrt(k * k - omega**2 / (speed**2 - 1j * omega * longitudinal / rho))
    qt = np.sqrt(k * k - 1j * omega * rho / mu)
    roots = np.array([ql, -ql, qt, -qt])
    offset = np.array([h, 0, h, 0])
    mode_x = np.array([1j * k, 1j * k, -qt, qt]) / k
    mode_z = np.array([ql, -ql, 1j * k, 1j * k]) / k
    div = np.array([ql * ql - k * k, ql * ql - k * k, 0, 0]) / k
    pressure = rho * speed**2 * div / (1j * omega)
    tx = mu * (roots * mode_x + 1j * k * mode_z)
    tz = -pressure + (bulk_ratio - 2 / 3) * mu * div + 2 * mu * roots * mode_z
    bot, top = np.exp(-roots * offset), np.exp(roots * (h - offset))
    bottom_velocity = -1j * omega * np.array([UX, UZ])
    scale = max(rho * speed, mu * k)
    system = np.array(
        [
            mode_x * bot,
            mode_z * bot,
            tx * top / scale,
            (tz + gamma * k * k * mode_z / (-1j * omega)) * top / scale,
        ]
    )
    coeff = np.linalg.solve(system, np.r_[bottom_velocity, 0j, 0j])
    amplitude = np.dot(mode_z * top, coeff) / (-1j * omega)
    fluid_stress = np.array([tx * bot, tz * bot]) @ coeff
    power_loss = -0.5 * np.real(np.vdot(bottom_velocity, fluid_stress))
    guided_flux = 0.5 * RHO_G * omega**2 * MODE_NORM / k * CR
    if power_loss < -1e-10 * guided_flux * k:
        raise ValueError("Nonpassive liquid loading")
    alpha = max(0.0, power_loss) / (2 * guided_flux)
    # Real dissipation reconstructed by integrating viscous stress work.
    z = h / 2 * (NODES + 1.0)
    modes = coeff * np.exp(roots[None, :] * (z[:, None] - offset[None, :]))
    dvx, dvz = modes @ mode_x, modes @ mode_z
    exx, ezz, exz = (
        1j * k * dvx,
        modes @ (roots * mode_z),
        (modes @ (roots * mode_x) + 1j * k * dvz) / 2,
    )
    diss = mu * (abs(exx) ** 2 + abs(ezz) ** 2 + 2 * abs(exz) ** 2)
    diss += 0.5 * (bulk_ratio - 2 / 3) * mu * abs(modes @ div) ** 2
    volume_loss = h / 2 * (WEIGHTS @ diss)
    # Lorentz–Lorenz density derivative at fixed molecular polarizability.
    drho = ((index**2 - 1) * (index**2 + 2) / (6 * index)) * photo_multiplier
    k0 = 2 * np.pi / wavelength
    si, so = np.sin(incident), np.sin(outgoing)
    mismatch = k0 * (np.sqrt(index**2 - si**2) - np.sqrt(index**2 - so**2))
    # Analytic overlap of each exponential and the optical axial phase.
    root_l = ql - 1j * mismatch
    root_r = -ql - 1j * mismatch
    overlap = np.array(
        [
            np.exp(-1j * mismatch * h) * (-np.expm1(-root_l * h)) / root_l,
            np.expm1(root_r * h) / root_r,
            0,
            0,
        ]
    )
    photo = drho * np.dot(div * coeff, overlap) / (1j * omega)
    # Vertex displacements trade thickness between adjacent media.
    glass = 1.517
    relief = (
        (np.sqrt(index**2 - si**2) - np.cos(incident))
        * amplitude
        * np.exp(-1j * mismatch * h)
    )
    interface = np.sqrt(glass**2 - si**2) - np.sqrt(index**2 - si**2)
    # Glass bulk strain evaluated using a signed scalar surrogacy range, applied downstream.
    glass_mismatch = k0 * (np.sqrt(glass**2 - si**2) - np.sqrt(glass**2 - so**2))
    glass_strain = 1j * k * MODES[:, 0] + k * np.array([P, S]) * MODES[:, 1]
    glass_overlap = np.sum(glass_strain / (k * np.array([P, S]) - 1j * glass_mismatch))
    dry = np.sqrt(glass**2 - si**2) - np.cos(incident)
    return dict(
        relief=relief,
        liquid_bulk=photo,
        wet_interface=interface,
        glass_strain=glass_overlap,
        dry_interface=dry,
        surface=amplitude,
        alpha=alpha,
        flux=guided_flux,
        bulk_attenuation=float(ql.real),
        energy_residual=float(
            abs(volume_loss - power_loss) / max(1.0, abs(power_loss))
        ),
        load_ratio=float(np.linalg.norm(fluid_stress) / (SHEAR_G * k)),
        pressure_per_m=float(abs(np.dot(pressure * bot, coeff))),
        boundary_residual=float(
            np.linalg.norm(system @ coeff - np.r_[bottom_velocity, 0j, 0j]) / omega
        ),
    )


def coupled_root(period, thickness, density, viscosity, gamma, speed, bulk_ratio):
    """Independent solid/liquid boundary determinant at fixed real frequency."""
    from scipy.optimize import root

    k0 = 2 * np.pi / period
    omega = CR * k0
    mu = viscosity
    h = thickness

    def determinant(parts):
        k = k0 * complex(*parts)
        ql = np.sqrt(
            k * k
            - omega**2 / (speed**2 - 1j * omega * mu * (4 / 3 + bulk_ratio) / density)
        )
        qt = np.sqrt(k * k - 1j * omega * density / mu)
        q = np.array([ql, -ql, qt, -qt])
        bottom = np.exp(-q * np.array([h, 0, h, 0]))
        top = np.exp(q * np.array([0, h, 0, h]))
        u = np.array([1j * k, 1j * k, -qt, qt]) / k
        v = np.array([ql, -ql, 1j * k, 1j * k]) / k
        dilatation = 1j * k * u + q * v
        pressure = density * speed**2 * dilatation / (1j * omega)
        liquid_x = mu * (q * u + 1j * k * v)
        liquid_z = -pressure + (bulk_ratio - 2 / 3) * mu * dilatation + 2 * mu * q * v
        p = np.sqrt(k * k - (omega / CP) ** 2)
        s = np.sqrt(k * k - (omega / CS) ** 2)
        glass_u = np.array([1j * k, -s]) / k
        glass_v = np.array([p, 1j * k]) / k
        solid_q = np.array([p, s])
        glass_x = SHEAR_G * (solid_q * glass_u + 1j * k * glass_v)
        lmbda = RHO_G * CP**2 - 2 * SHEAR_G
        glass_z = (
            lmbda * (1j * k * glass_u + solid_q * glass_v)
            + 2 * SHEAR_G * solid_q * glass_v
        )
        imp = SHEAR_G * k0 / omega
        zeros = np.zeros(2)
        matrix = [
            np.r_[glass_u, -u * bottom],
            np.r_[glass_v, -v * bottom],
            np.r_[glass_x / (-1j * omega * imp), -liquid_x * bottom / imp],
            np.r_[glass_z / (-1j * omega * imp), -liquid_z * bottom / imp],
            np.r_[zeros, liquid_x * top / imp],
            np.r_[zeros, (liquid_z + gamma * k * k * v / (-1j * omega)) * top / imp],
        ]
        value = np.linalg.det(matrix)
        return value.real, value.imag

    result = root(determinant, [1.0, 0.003], tol=1e-10)
    if np.linalg.norm(determinant(result.x)) > 1e-11 or result.x[1] < 0:
        raise ValueError("Coupled Rayleigh root failed")
    return result.x * k0
