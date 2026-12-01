"""TE Fourier-modal reference for a lossless, one-dimensional sinusoidal grating."""

import math

import numpy as np


def cascade(left, right, eye):
    """Join two scattering matrices at their shared reference plane."""
    r1, tp1, t1, rp1 = left
    r2, tp2, t2, rp2 = right
    junction = np.linalg.solve(eye - rp1 @ r2, np.hstack((t1, rp1 @ tp2)))
    toward_right, return_from_right = np.hsplit(junction, 2)
    return (
        r1 + tp1 @ r2 @ toward_right,
        tp1 @ (r2 @ return_from_right + tp2),
        t2 @ toward_right,
        rp2 + t2 @ return_from_right,
    )


def slice_scattering(q, modes, optical_depth):
    """Convert a thin layer to scattering form using unit reference admittance."""
    def modal(values):
        return (modes * values) @ modes.conj().T

    cosine = modal(np.cos(q * optical_depth))
    sinc = np.ones_like(q)
    np.divide(np.sin(q * optical_depth), q * optical_depth, out=sinc, where=q != 0)
    sine_over_q = modal(optical_depth * sinc)
    q_sine = modal(q * np.sin(q * optical_depth))
    diagonal = cosine + .5j * (sine_over_q + q_sine)
    off_diagonal = .5j * (q_sine - sine_over_q)
    from_right = np.linalg.solve(
        cosine - .5j * (sine_over_q + q_sine),
        np.eye(len(q), dtype=complex),
    )
    reflect_left = from_right @ off_diagonal
    return (reflect_left, from_right,
            diagonal + off_diagonal @ reflect_left, off_diagonal @ from_right)


def solve_te(material, geometry, resolution, angles, grating_kx, grating_kz, *, exit_index=1.0):
    wavelength = geometry["wavelength_nm"] / 1000
    k0 = 2 * math.pi / wavelength
    count = resolution["orders"]
    slices = resolution["depth_slices"]
    orders = np.arange(-(count // 2), count // 2 + 1)
    zero = count // 2
    target_order = -1 if grating_kx < 0 else 1
    eye = np.eye(count, dtype=complex)
    no_reflection = np.zeros_like(eye)
    thickness = material["photopolymer_thickness_um"]
    index = material["photopolymer_index"]
    modulation = material["index_modulation"]
    dz = thickness / slices

    # Fourier coefficients of [n + dn cos(Kx*x + Kz*z)] squared.
    differences = abs(orders[:, None] - orders[None, :])
    if "ridge_index" in material:
        fill = material["ridge_fill"]
        contrast = material["ridge_index"]**2 - index**2
        permittivity = index**2 * (differences == 0) + contrast * fill * np.sinc(
            differences * fill
        )
    else:
        permittivity = (
            (index**2 + .5 * modulation**2) * (differences == 0)
            + index * modulation * (differences == 1)
            + .25 * modulation**2 * (differences == 2)
        )
    right_rows, order_rows = [], []
    for angle in angles:
        kx = math.sin(math.radians(angle)) + orders * abs(grating_kx) / k0
        q_air = np.sqrt(1 - kx**2 + 0j)
        q_tac = np.sqrt(material["substrate_index"]**2 - kx**2 + 0j)
        q_exit = np.sqrt(exit_index**2 - kx**2 + 0j)
        eig, modes = np.linalg.eigh(permittivity - np.diag(kx**2))
        q_film = np.sqrt(eig + 0j)

        stack = (no_reflection, eye, eye, no_reflection)
        for z in (np.arange(slices) + .5) * dz:
            phase = np.exp(1j * orders * z * grating_kz * np.sign(grating_kx))
            stack = cascade(stack, slice_scattering(q_film, phase[:, None] * modes, k0 * dz), eye)

        # Thin transfer steps and scattering-matrix doubling avoid an
        # exponentially growing evanescent mode through the thick backing.
        backing_depth = k0 * material["substrate_thickness_um"]
        if backing_depth:
            doublings = max(0, math.ceil(math.log2(max(1, backing_depth))))
            backing = slice_scattering(q_tac, eye, backing_depth / (2**doublings))
            for _ in range(doublings):
                backing = cascade(backing, backing, eye)
            stack = cascade(stack, backing, eye)
        reflection, reverse, forward, reverse_reflection = stack

        # Air port admittance may vanish at grazing. Match the fields to a
        # unit reference admittance without dividing by the grazing mode.
        input_load = np.diag((1 - q_air) / (1 + q_air))
        output_load = np.diag((1 - q_exit) / (1 + q_exit))
        exit_from_input = np.linalg.solve(eye - reverse_reflection @ output_load, forward)
        effective_reflection = reflection + reverse @ output_load @ exit_from_input
        source = np.zeros(count, dtype=complex)
        source[zero] = 2 * q_air[zero] / (1 + q_air[zero])
        a_in = np.linalg.solve(eye - input_load @ effective_reflection, source)
        incident = eye[:, zero]
        reflected = (eye + effective_reflection) @ a_in - incident
        transmitted = (eye + output_load) @ exit_from_input @ a_in

        flux = q_air.real / q_air[zero].real
        t_power = q_exit.real / q_air[zero].real * abs(transmitted)**2
        r_power = flux * abs(reflected)**2
        right_rows.append({
            "angle_deg": angle,
            "target_transmission": float(t_power[zero + target_order]),
            "zero_order_transmission": float(t_power[zero]),
            "total_transmission": float(t_power.sum()),
            "total_reflection": float(r_power.sum()),
        })
        for m, t, r, te, re in zip(orders, t_power, r_power, transmitted, reflected):
            order_rows.append((angle, int(m), float(t), float(r), te.real, te.imag,
                               re.real, re.imag))
    return order_rows, right_rows
