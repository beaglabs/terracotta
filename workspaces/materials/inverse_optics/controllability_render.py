"""Render and differentiate the aperture response of eight physical drive ports."""

from itertools import product

import numpy as np

from .acoustic_cells import CR
from .controllability_drives import (
    PAIRS,
    DIFFERENCES,
    DIRECTIONS,
    DRY_ATTENUATION,
    INCIDENCE,
    PHOTON_SCALE_W,
    GLASS_RADIUS,
    beat_scale,
    beat_tones,
    cell,
    port_templates,
    to_angles,
)
from .controllability_optics import gaussian
from workspaces.optics.curved_bayfol import (
    angular_spectrum,
    prescription_path,
    retinal_field,
)

VIEWS = np.array([(0, 0), (-4, 0), (4, 0), (0, -4), (0, 4), (-4, -4), (4, 4)]) * 1e-3
EYES = ((0, 0, 0.014), (-0.004, 0, 0.012), (0.004, 0.004, 0.018))
ANGLE = np.linspace(-0.0015, 0.0015, 19)
PX, PY = np.meshgrid(ANGLE, ANGLE)
PUPIL_MASK = (PX * PX + PY * PY) <= 0.0015**2
OX, OY = PX[PUPIL_MASK], PY[PUPIL_MASK]


def world_markers():
    markers = np.array(
        [
            [5 * np.tan(np.deg2rad(0.72)), 5 * np.tan(np.deg2rad(-0.62)), 5],
            [6 * np.tan(np.deg2rad(-2.8)), 6 * np.tan(np.deg2rad(1.55)), 6],
        ]
    )
    reports = []
    for xyz, yaw in (([0, 0, 0], 0), ([0.038, -0.021, 0.11], 0.24)):
        ray = markers - np.asarray(xyz)
        y = np.deg2rad(yaw)
        turn = np.array(
            [[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]]
        )
        ray = ray @ turn.T
        reports.append(np.rad2deg(np.arctan2(ray[:, :2], ray[:, 2, None])))
    return np.asarray(reports)


def aperture_points(angles):
    """Carrier intersection with each optical pupil sampled across the full eye box."""
    ray = 0.014 * np.tan(np.deg2rad(angles))
    x = VIEWS[:, 0, None] - ray[..., 0, None, None] + OX
    y = VIEWS[:, 1, None] - ray[..., 1, None, None] + OY
    valid = (abs(x) <= 0.007) & (abs(y) <= 0.0065)
    return x, y, valid


def build_choices(material, h, target, wave, factors):
    frequency, angle, error = beat_tones(target, wave)
    shape = frequency.shape + (len(VIEWS),)
    powers = np.empty(shape)
    tau = np.empty(frequency.shape)
    sol = np.empty(frequency.shape)
    for feature, pair in product(range(len(target)), range(len(PAIRS))):
        f = frequency[feature, pair]
        k = 2 * np.pi * f / CR
        q = k * np.linalg.norm(DIFFERENCES[pair])
        c = cell(material, h, f, wave, angle[feature, pair, 0], factors)
        amp, settle = beat_scale(q, h, material, c, k * CR, factors)
        x, y, valid = aperture_points(angle[feature, pair])
        ports = port_templates(x, y, k, c["alpha"] + DRY_ATTENUATION)
        p1, p2 = PAIRS[pair]
        focus = ports[..., p1] * ports[..., p2].conj()
        # Equal power on a selected pair. The FFT audit below measures the
        # captured angular-region fraction of this local total power.
        optical_scale = PHOTON_SCALE_W * (np.pi * amp / (2 * wave)) ** 2
        powers[feature, pair] = optical_scale * np.mean(
            abs(focus * valid) ** 2, axis=-1
        )
        tau[feature, pair] = settle
        sol[feature, pair] = c["alpha"]
    return frequency, angle, error, powers, tau, sol


def optimal_pair(dat, target, marker):
    frequency, angle, error, power, tau, alpha = dat
    # For field lobes the weighting values angular proximity, while the
    # as-driven renderer below uses narrow lines and measures the deficit.
    visible = (abs(angle[..., 0]) <= 6) & (abs(angle[..., 1]) <= 4)
    utility = np.where(
        visible,
        np.log(np.maximum(power.min(axis=-1), 1e-300))
        - 4 * np.log(2) * error**2 / np.where(marker[:, None], 0.25, 3.6) ** 2,
        -np.inf,
    )
    best = np.argmax(utility, axis=1)
    index = np.arange(len(target))
    return (
        best,
        frequency[index, best],
        angle[index, best],
        error[index, best],
        power[index, best] * visible[index, best, None],
        tau[index, best],
        alpha[index, best],
    )


def fft_marker(
    material,
    h,
    factors,
    wave,
    tone,
    selected,
    phase_corrected,
    eye,
    size=1024,
    domain_model=False,
):
    """Envelope angular-spectrum propagation and angular pupil image for a physical pair."""
    k = 2 * np.pi * tone / CR
    q = k * DIFFERENCES[selected]
    angle = to_angles(q, wave)
    px, py, z = eye
    pitch = 0.020 / size
    axis = (np.arange(size) - size // 2) * pitch
    x, y = np.meshgrid(axis, axis)
    c = cell(material, h, tone, wave, angle[0], factors)
    amp, _ = beat_scale(np.linalg.norm(q), h, material, c, tone * 2 * np.pi, factors)
    p1, p2 = PAIRS[selected]

    def mode(i):
        parallel = x * DIRECTIONS[i, 0] + y * DIRECTIONS[i, 1]
        across = -x * DIRECTIONS[i, 1] + y * DIRECTIONS[i, 0]
        arc = GLASS_RADIUS * np.arcsin(parallel / GLASS_RADIUS)
        launch = GLASS_RADIUS * np.arcsin(0.008 / GLASS_RADIUS)
        return np.exp(
            -(c["alpha"] + DRY_ATTENUATION) * np.maximum(0, launch + arc)
            - 0.5 * (across / 0.005) ** 2
            + 1j * k * (arc - parallel)
        )

    ap = (abs(x) <= 0.007) & (abs(y) <= 0.0065)
    # Measured-absent driver/wavefront calibration ceiling removes phase errors
    # but leaves the aperture intensity and exact mechanically selected carrier.
    envelope = mode(p1).conj() * mode(p2)
    if phase_corrected:
        envelope = abs(envelope)
    else:
        sag = (x * x + y * y) / (
            GLASS_RADIUS + np.sqrt(GLASS_RADIUS**2 - x * x - y * y)
        )
        geom = (np.cos(np.deg2rad(15)) - np.prod(np.cos(np.deg2rad(angle)))) * sag
        rp = prescription_path(x, y, -2, 0, 0) + geom
        envelope = envelope * np.exp(2j * np.pi * rp / wave)
    if domain_model:
        # Example repeat-wipe patch field. Its coverage and phase distribution
        # are engineering sensitivity inputs, independent of the acoustic fit.
        rng = np.random.default_rng(17)
        tiles = (rng.random((40, 40)) > 0.20) * np.exp(
            1j * rng.normal(0, 0.4, (40, 40))
        )
        tile = np.clip(((axis + 0.010) / 0.0005).astype(int), 0, 39)
        envelope = envelope * tiles[tile[:, None], tile[None, :]]
    propagated = angular_spectrum(ap * envelope, pitch, wave, z)
    center = np.array([px, py]) - z * np.tan(np.deg2rad(angle))
    mask = (x - center[0]) ** 2 + (y - center[1]) ** 2 < 0.0015**2
    image = abs(retinal_field(propagated * mask)) ** 2
    axes = np.fft.fftshift(np.fft.fftfreq(size, pitch))
    tx, ty = np.meshgrid(np.rad2deg(wave * axes), np.rad2deg(wave * axes))
    energy = image.sum()
    fraction = image[(tx * tx + ty * ty) <= 0.125**2].sum() / max(energy, 1e-300)
    peak = np.unravel_index(image.argmax(), image.shape)
    local_ref = float(np.mean(abs(envelope[mask] * ap[mask]) ** 2))
    return dict(
        angle_deg=angle.tolist(),
        eye_mm=[px * 1000, py * 1000, z * 1000],
        peak_relative_deg=[tx[peak], ty[peak]],
        phase_corrected=phase_corrected,
        domain_model=domain_model,
        marker_cone_fraction=float(fraction),
        local_geometric_power_nW=PHOTON_SCALE_W
        * (np.pi * amp / (2 * wave)) ** 2
        * local_ref
        * 1e9,
        in_cone_pupil_nW=float(
            PHOTON_SCALE_W
            * (np.pi * amp / (2 * wave)) ** 2
            * energy
            * fraction
            / np.count_nonzero(mask)
            * 1e9
        ),
    )


def normalized_spectrum(matrix, backend):
    matrix = np.asarray(matrix)
    norm = float(np.max(abs(matrix)))
    if norm == 0:
        return np.zeros(min(matrix.shape)), 0.0, 0.0
    tiny = matrix / norm
    cpu = np.linalg.svd(tiny, compute_uv=False)
    discrepancy = 0.0
    if backend == "mlx":
        import mlx.core as mx

        # MLX's direct singular value decomposition is CPU-only. Use a
        # Hermitian Gram product on Metal and solve the small eigensystem.
        a = mx.array(tiny.astype("float32"))
        gram = np.asarray(a.T @ a)
        gpu = np.sqrt(np.maximum(np.linalg.eigvalsh(gram), 0))[::-1]
        gpu = gpu[: len(cpu)]
        discrepancy = float(np.max(abs(gpu / cpu[0] - cpu / cpu[0])))
        if discrepancy > 0.001:
            raise ValueError("MLX Gram resolve failed")
    return cpu / cpu[0], float(cpu[0] * norm), discrepancy


def jacobian_for_bank(material, h, factors, wave, tone, targets, backend):
    """Eight complex launch tones plus RF tuning. Different pairs share inputs."""
    k = 2 * np.pi * tone / CR
    q = k * DIFFERENCES
    angle = to_angles(q, wave)
    selected = (abs(angle[:, 0]) < 6.2) & (abs(angle[:, 1]) < 4.2)
    pairs = PAIRS[selected]
    angle = angle[selected]
    q = q[selected]
    if not len(q):
        return {
            "relative_singular_values": [],
            "absolute_norm_W": 0.0,
            "effective_rank": 0,
        }
    # Group coherent terms with coincident difference wavevectors.
    vec, group = np.unique(np.round(q, 5), axis=0, return_inverse=True)
    centers = to_angles(vec, wave)
    rows = []
    c = cell(material, h, tone, wave, 0.0, factors)
    for column, center in enumerate(centers):
        z = port_templates(
            OX - 0.014 * np.tan(np.deg2rad(center[0])),
            OY - 0.014 * np.tan(np.deg2rad(center[1])),
            k,
            c["alpha"] + DRY_ATTENUATION,
        )
        coeff, _ = beat_scale(
            np.linalg.norm(vec[column]), h, material, c, k * CR, factors
        )
        source_pairs = pairs[group == column]
        p1, p2 = source_pairs.T
        term = z[:, p1] * z[:, p2].conj()
        rows.append((p1, p2, term, np.pi * coeff / wave))
    kernels = gaussian(targets, centers, 0.25)

    def value(commands):
        v = commands[:8] + 1j * commands[8:]
        # Amplifier current limit, with radial soft compression.
        u = v / np.sqrt(1 + np.linalg.norm(v) ** 2)
        powers = []
        for p1, p2, term, scale in rows:
            envelope = term @ (u[p1] * u[p2].conj())
            powers.append(
                PHOTON_SCALE_W * abs(scale) ** 2 * np.mean(abs(envelope) ** 2)
            )
        return kernels @ np.asarray(powers)

    phase = np.arange(8) * 0.353
    seed = np.r_[np.cos(phase), np.sin(phase)] / np.sqrt(8)
    step = 1e-3
    identity = np.eye(16)
    response = value(seed)
    derivative = np.column_stack(
        [
            (value(seed + step * v) - value(seed - step * v)) / (2 * step)
            for v in identity
        ]
    )
    fine = np.column_stack(
        [
            (value(seed + step * v / 2) - value(seed - step * v / 2)) / step
            for v in identity
        ]
    )
    spectrum, norm, error = normalized_spectrum(fine, backend)
    cross = []
    # The in-field unintended output of one active selected pair and of
    # two requested pairs driven concurrently at the same tone.
    if len(rows) >= 2:
        requested = sorted(range(len(rows)), key=lambda m: np.linalg.norm(centers[m]))[
            :2
        ]
        set_ports = np.unique(
            np.concatenate([np.r_[rows[m][0][0], rows[m][1][0]] for m in requested])
        )
        command = np.zeros(8, complex)
        command[set_ports] = np.exp(1j * phase[set_ports]) / np.sqrt(len(set_ports))
        physical = []
        for p1, p2, t, s in rows:
            physical.append(
                float(
                    PHOTON_SCALE_W
                    * abs(s) ** 2
                    * np.mean(abs(t @ (command[p1] * command[p2].conj())) ** 2)
                )
            )
        p = np.asarray(physical)
        desired = p[requested].sum()
        if desired > 0:
            cross = float((p.sum() - desired) / desired)
    return dict(
        relative_singular_values=spectrum.tolist(),
        absolute_norm_W=norm,
        effective_rank=int(np.count_nonzero(spectrum > 0.05)),
        stress_rank_threshold_relative=0.05,
        peak_forward_power_at_bias_W=float(response.max()),
        finite_difference_relative=float(
            np.linalg.norm(fine - derivative) / max(np.linalg.norm(fine), 1e-300)
        ),
        metal_normalized_singular_value_error=error,
        in_field_carriers=len(rows),
        two_pair_crosstalk_ratio=cross,
        saturation_demo_power_multiplier=float(
            (2 / np.sqrt(5)) ** 4 / (1 / np.sqrt(2)) ** 4
        ),
        port_phase_note="Fourier directions are fixed by geometry; Jacobian differentiates commands at fixed common RF.",
    )


def direct_scan(material, h, factors, wave, targets):
    """Track direct acoustic surface and density responses at identical RF port power."""
    from .controllability_drives import COUPLING, RF_POWER, LAUNCH_WIDTH

    want = (np.array([INCIDENCE, 0]) - np.sin(np.deg2rad(targets))) * 2 * np.pi / wave
    tone = np.clip((want @ DIRECTIONS.T) * CR / (2 * np.pi), 0.8e9, 2.35e9)
    angles = to_angles(tone[..., None] * (2 * np.pi / CR) * DIRECTIONS, wave)
    misses = np.linalg.norm(angles - targets[:, None, :], axis=-1)
    ref, *rest = [np.zeros(tone.shape + (len(VIEWS),)) for _ in range(4)]
    fully, bulk, relief = rest
    for row, port in product(range(tone.shape[0]), range(8)):
        f = tone[row, port]
        c = cell(material, h, f, wave, angles[row, port, 0], factors)
        k = 2 * np.pi * f / CR
        x, y, valid = aperture_points(angles[row, port])
        wet = port_templates(x, y, k, c["alpha"] + DRY_ATTENUATION)[..., port] * valid
        dry = port_templates(x, y, k, DRY_ATTENUATION)[..., port] * valid
        norm = (
            PHOTON_SCALE_W
            * (np.pi / wave) ** 2
            * COUPLING
            * RF_POWER
            / (LAUNCH_WIDTH * c["flux"])
        )
        dry_power = norm * np.mean(abs(dry) ** 2, axis=-1)
        wet_power = norm * np.mean(abs(wet) ** 2, axis=-1)
        ref[row, port] = (
            dry_power * abs(c["dry_interface"] + 0.2 * c["glass_strain"]) ** 2
        )
        relief[row, port] = wet_power * abs(c["relief"]) ** 2
        bulk[row, port] = wet_power * abs(c["liquid_bulk"]) ** 2
        fully[row, port] = (
            wet_power
            * abs(
                c["relief"]
                + c["liquid_bulk"]
                + c["wet_interface"]
                + 0.2 * c["glass_strain"]
            )
            ** 2
        )
    best = np.argmax(
        np.maximum(fully.min(axis=-1), 1e-300) * np.exp(-0.5 * (misses / 0.15) ** 2),
        axis=-1,
    )
    pick = np.arange(len(targets)), best
    return dict(
        angles_deg=angles[pick].tolist(),
        angular_errors_deg=misses[pick].tolist(),
        wet_all_local_nW=(fully[pick] * 1e9).tolist(),
        wet_bulk_only_local_nW=(bulk[pick] * 1e9).tolist(),
        wet_relief_only_local_nW=(relief[pick] * 1e9).tolist(),
        bare_glass_local_nW=(ref[pick] * 1e9).tolist(),
        identical_RF_normalization=True,
    )


def angular_cone_oracle(optics, wave, color):
    """Relax power and port sharing to bound shape from the available directions."""
    from scipy.optimize import nnls
    from scipy.spatial import cKDTree
    from .controllability_drives import OPT_RF

    points = optics["grid"][::2, ::2].reshape(-1, 2)
    target = optics["targets"][color][::2, ::2].ravel()
    f = np.linspace(*OPT_RF, 401)
    q = f[:, None, None] * (2 * np.pi / CR) * DIFFERENCES[None, :, :]
    aims = to_angles(q, wave).reshape(-1, 2)
    visible = (abs(aims[:, 0]) <= 6) & (abs(aims[:, 1]) <= 4)
    aims = np.unique(np.round(aims[visible], 5), axis=0)
    distance, _ = cKDTree(aims).query(points)
    report = {
        "candidate_angular_centers": len(aims),
        "fraction_of_field_reachable_within_0p125_deg": float(
            np.mean(distance <= 0.125)
        ),
        "worst_angle_error_deg": float(distance.max()),
    }
    # Keep a representative point per contiguous 0.125-degree bin in a
    # shape-only relaxation. Matching two fields would additionally require
    # realizable weights, power, and stable phase overlap.
    _, pool = np.unique(np.round(aims / 0.125), return_index=True, axis=0)
    modes = gaussian(points, aims[pool], 0.25)
    weights, _ = nnls(modes, target, maxiter=4 * modes.shape[1])
    report["unlimited_power_shape_nrmse"] = float(
        np.linalg.norm(modes @ weights - target) / np.linalg.norm(target)
    )
    return report


def bare_optical_beat(material, h, factors, wave, tone, pair):
    """Pure optical sideband mixing from two imposed linear bare-glass waves."""
    from .controllability_drives import COUPLING, LAUNCH_WIDTH, RF_POWER

    k = 2 * np.pi * tone / CR
    angles = to_angles(k * DIFFERENCES[pair], wave)
    response = cell(material, h, tone, wave, angles[0], factors)
    x, y, valid = aperture_points(angles)
    p1, p2 = PAIRS[pair]
    modes = port_templates(x, y, k, DRY_ATTENUATION)
    amplitude = np.sqrt(COUPLING * RF_POWER / (2 * LAUNCH_WIDTH * response["flux"]))
    base = (
        np.pi
        * amplitude
        * abs(response["dry_interface"] + 0.2 * response["glass_strain"])
        / wave
    )
    eta = base**4 * np.mean(
        abs(modes[..., p1] * modes[..., p2].conj() * valid) ** 2, axis=-1
    )
    # This is a static optical difference term for the specified two waves.
    # The unknown nonlinear elastic displacement of bare glass is separate.
    return (eta * PHOTON_SCALE_W * 1e9).tolist()
