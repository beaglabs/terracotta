"""Conditional bulk interference writing through a shared-reference optical network."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, jv

from .controllability_optics import WAVES, NODES, angular_grid, gaussian
from .controllability_render import world_markers
from workspaces.optics.curved_bayfol import (
    angular_spectrum,
    prescription_path,
    retinal_field,
)

HERE = Path(__file__).resolve().parent
WRITE = 488e-9
FSC = 60.0
READ_W = 0.001 * 0.5
NW, NR = 1.65, np.array([1.62, 1.60])
SETUP = (
    (15.0, 15.0, 0.0, "shared"),
    (15.0, 15.0, 20e3, "shared"),
    (15.0, 35.0, 0.0, "shared"),
    (15.0, 35.0, 20e3, "shared"),
    (15.0, 35.0, 20e3, "per-feature"),
    (15.0, 35.0, 20e3, "half-field"),
    (15.0, 37.0, 20e3, "half-field"),
    (15.0, 39.0, 20e3, "half-field"),
)


def geometry(wave, carrier, aims, reference):
    """Wavevectors in cycles per metre, with Snell-correct normal components."""
    read = np.array([np.sin(np.deg2rad(carrier)), 0.0])
    desired = (np.sin(np.deg2rad(aims)) - read) / wave
    ref = np.array([np.sin(np.deg2rad(reference)), 0.0]) / WRITE
    beam = ref + desired

    def normal(transverse, n, wavelength):
        return np.sqrt((n / wavelength) ** 2 - np.sum(transverse**2, axis=-1))

    ref = np.r_[ref, normal(ref, NW, WRITE)]
    beams = np.column_stack([beam, normal(beam, NW, WRITE)])
    return ref, beams, desired


def propagation(wave, n, carrier, freq, thickness):
    kt = np.array([np.sin(np.deg2rad(carrier)), 0.0]) / wave
    out = kt + freq[..., :2]
    output = np.rad2deg(np.arcsin(np.clip(wave * out, -1, 1)))
    kz_in = np.sqrt((n / wave) ** 2 - kt @ kt)
    kz_out = np.sqrt(np.maximum((n / wave) ** 2 - np.sum(out**2, axis=-1), 0.0))
    axial = np.sinc((kz_in + freq[..., 2] - kz_out) * thickness)
    return output, np.abs(axial) * (np.linalg.norm(wave * out, axis=-1) < 1)


def choose_reference(wave, n, carrier, aims, h):
    trials = np.linspace(max(0, carrier - 15), carrier + 10, 125)

    def score(ref):
        r, b, _ = geometry(wave, carrier, aims, ref)
        _, transfer = propagation(wave, n, carrier, b - r, h)
        return transfer.min()

    return max(trials, key=score)


def feature_data(view):
    rt = json.loads((HERE / "controllability_results.json").read_text())[
        "benchmark_and_inverse"
    ]
    required = np.array(rt["target_frame_power_nW"]) * 1e-9
    aims = np.stack([np.vstack([NODES, p]) for p in world_markers()[view]])
    return rt, required, aims


def writing_groups(aims, grouping):
    groups = []
    for c, angles in enumerate(aims):
        ids = np.arange(len(angles))
        if grouping == "half-field":
            groups.extend(
                (c, ids[keep]) for keep in (angles[:, 0] < 0, angles[:, 0] >= 0)
            )
        elif grouping == "per-feature":
            groups.extend((c, ids[j : j + 1]) for j in ids)
        else:
            groups.append((c, ids))
    return groups


def writer(carriers, h, aims, tag_hz, grouping, power):
    refs = []
    beams = []
    for wave, n, c, ang in zip(WAVES, NR, carriers, aims):
        ref = choose_reference(wave, n, c, ang, h)
        r, b, _ = geometry(wave, c, ang, ref)
        refs.append(ref)
        beams.append(np.vstack([r, b]))
    vectors = np.vstack(beams)
    colors = np.repeat([0, 1], 14)
    local = np.tile(np.arange(14), 2)
    route, tags, optical = [], [], []
    for g, (color, ids) in enumerate(writing_groups(aims, grouping)):
        route.extend([14 * color, *list(14 * color + 1 + ids)])
        tags.extend([g * tag_hz] * (len(ids) + 1))
        optical.extend([power[color, ids].sum() / 2, *list(power[color, ids] / 2)])
    route, tags, optical = np.asarray(route), np.asarray(tags), np.asarray(optical)
    i, j = np.array(list(combinations(range(len(route)), 2))).T
    src, dst = route[i], route[j]
    pair = vectors[dst] - vectors[src]
    desired = (
        (local[src] == 0)
        & (local[dst] > 0)
        & (colors[src] == colors[dst])
        & (tags[i] == tags[j])
    )
    feature = np.where(desired, colors[dst] * 13 + local[dst] - 1, -1)
    # Each broad signal arm has a fixed diffusing angular spectrum. The
    # product of two such arms has the convolution of the respective spectra.
    broad = (local > 0) & (local < 13)
    width = np.where(
        broad[dst] | broad[src],
        3.6 * np.sqrt(broad[dst].astype(float) + broad[src]),
        0.25,
    )
    width = width * WRITE / np.where(broad[dst], WAVES[colors[dst]], WAVES[colors[src]])
    width = np.where(broad[dst] | broad[src], width, 0.25 * WRITE / WAVES[colors[dst]])
    return dict(
        refs=refs,
        vectors=vectors,
        feature=feature,
        pair=pair,
        route=route,
        i=i,
        j=j,
        tags=tags,
        frequency=tags[j] - tags[i],
        width=width,
        optical=optical,
        optical_pair=2 * np.sqrt(optical[i] * optical[j]),
        near_collinear=np.linalg.norm(pair[:, :2], axis=-1) < 1e3,
    )


def pair_opd(w, h, dn, transfer, ell, tau, phase_rms, read_dc, write_to_sat):
    q = np.linalg.norm(w["pair"][:, :2], axis=-1)
    spatial = 1 / (1 + (2 * np.pi * ell * q) ** 2)
    temporal = 1 / np.sqrt(1 + (2 * np.pi * tau * w["frequency"]) ** 2)
    # Grating strength per unit fringe contrast, including average illumination
    # from incident writers and the optional photosensitive uniform carrier.
    return (
        h
        * dn
        * transfer
        * write_to_sat
        / (1 + write_to_sat + read_dc)
        * w["optical_pair"]
        * spatial
        * temporal
        * np.exp(-(phase_rms**2) / 2)
    )


def eta(opd, wave):
    return jv(1, 2 * np.pi * opd / wave) ** 2


def allocate(carriers, h, aims, goal, grouping, ell):
    """Positive inverse over optical source power, with a common reference per bank."""
    w = writer(carriers, h, aims, 20e3, grouping, np.full((2, 13), 1 / 26))
    need = np.empty((2, 13))
    for c, (wave, n, angle) in enumerate(zip(WAVES, NR, carriers)):
        selected = w["feature"] // 13 == c
        idx = w["feature"][selected] % 13
        q = w["pair"][selected]
        _, gain = propagation(wave, n, angle, q, h)
        amp = gain * (
            1 / (1 + (2 * np.pi * ell * np.linalg.norm(q[:, :2], axis=-1)) ** 2)
        )
        need[c, idx] = (
            wave / np.pi * np.sqrt(goal[c, idx] / READ_W) / np.maximum(amp, 1e-9)
        )
    # For each matched reference group m_j = sqrt(group_power*signal_power_j).
    # Its minimum budget is the L2 norm of its amplitude requirements.
    groups = writing_groups(aims, grouping)
    norms = np.array([np.linalg.norm(need[c, ids]) for c, ids in groups])
    peak = norms.sum()
    weights = np.empty_like(need)
    for (c, ids), norm in zip(groups, norms):
        weights[c, ids] = need[c, ids] ** 2 / (norm * peak)
    return weights, peak


def scale_moments(tau_on, tau_off, on_time, off_time):
    """Average squared OPD in one exposure with periodic holdover."""
    x, y = on_time / tau_on, off_time / tau_off
    b = np.exp(-y)
    after = -np.expm1(-x) / (-np.expm1(-(x + y)))
    before = after * b
    u = 1 - before
    active = 1 + 2 * u * np.expm1(-x) / x - 0.5 * u * u * np.expm1(-2 * x) / x
    inactive = after**2 * tau_off * (-np.expm1(-2 * y)) / 2
    return active, inactive, after


def sequential(waves, goal, tau_ms, erase_ratio):
    # All optical power goes to one balanced pair while recording. Read
    # only the current color while old gratings may still be present.
    on = 1 / FSC / 26
    tau = tau_ms * 1e-3
    off = 25 * on
    active, leak, maxamp = scale_moments(tau, tau * erase_ratio, on, off)
    ideal = np.max(waves[:, None] / np.pi * np.sqrt(26 * goal / READ_W))
    return dict(
        tau_ms=tau_ms,
        erase_ratio=erase_ratio,
        slot_us=on * 1e6,
        active_mean_squared_fraction=float(active),
        residual_integrated_to_intended=float(leak / (on * active)),
        minimum_OPD_nm=float(1e9 * ideal / np.sqrt(active)),
        end_of_slot_amplitude_fraction=float(maxamp),
    )


def psf(wave, angle, carrier, writer_air_normal_difference, scenario, eye, size=1024):
    """Propagate one actually written Fourier envelope through the shifted pupil."""
    px, py, z = eye
    dx = 0.020 / size
    axis = (np.arange(size) - size // 2) * dx
    x, y = np.meshgrid(axis, axis)
    mask = (abs(x) <= 0.007) & (abs(y) <= 0.0065)
    # Assumed apodized grating amplitude with a 13 mm Gaussian radius.
    envelope = mask * np.exp(-(x * x + y * y) / 0.013**2)
    if scenario == "bare_prescription":
        radius = 0.080
        sag = (x * x + y * y) / (radius + np.sqrt(radius**2 - x * x - y * y))
        path = (
            prescription_path(x, y, -2, 0, 0)
            + (
                np.cos(np.deg2rad(carrier))
                - np.sqrt(1 - np.sum(np.sin(np.deg2rad(angle)) ** 2))
                + wave * writer_air_normal_difference
            )
            * sag
        )
        envelope = envelope * np.exp(2j * np.pi * path / wave)
    if scenario == "patches":
        rng = np.random.default_rng(259)
        tiles = (rng.random((40, 40)) > 0.2) * np.exp(1j * rng.normal(0, 0.4, (40, 40)))
        ij = np.minimum(39, np.maximum(0, ((axis + 0.010) / 0.0005).astype(int)))
        envelope = envelope * tiles[ij[:, None], ij[None, :]]
    field = angular_spectrum(envelope, dx, wave, z)
    center = np.array([px, py]) - z * np.tan(np.deg2rad(angle))
    pupil = (x - center[0]) ** 2 + (y - center[1]) ** 2 < 0.0015**2
    image = abs(retinal_field(field * pupil)) ** 2
    k = np.fft.fftshift(np.fft.fftfreq(size, dx))
    offset = np.rad2deg(wave * k)
    peak = np.unravel_index(np.argmax(image), image.shape)
    total = float(image.sum() / np.count_nonzero(pupil))
    cone = float(
        image[(offset[:, None] ** 2 + offset[None, :] ** 2) < 0.125**2].sum()
        / np.count_nonzero(pupil)
    )
    half = image[peak] * 0.5
    return dict(
        pupil_xyz_mm=(np.array(eye) * 1000).tolist(),
        power_relative_flat_pupil=total,
        mark_power_relative_flat_pupil=cone,
        half_max_area_deg2=float(
            np.count_nonzero(image >= half) * (offset[1] - offset[0]) ** 2
        ),
        peak_offset_deg=[float(offset[peak[1]]), float(offset[peak[0]])],
    )


def render(w, h, carriers, opd, aims, goal, eyes):
    # Evaluate both read colors for every conjugate order of every actual pair.
    grid = angular_grid()
    maps = []
    all_metrics = []
    for c, (wave, n, carrier) in enumerate(zip(WAVES, NR, carriers)):
        own = []
        other = []
        images = np.zeros(grid.shape[:2])
        intended = np.zeros_like(images)
        per_feature = np.zeros(13)
        in_field_w = 0.0
        wrong_w = 0.0
        marker_ghost_w = 0.0
        intended_w = 0.0
        theta = np.deg2rad(aims[c])
        pupil_x = eyes[0] - eyes[2] * np.tan(theta[:, 0])
        pupil_y = eyes[1] - eyes[2] * np.tan(theta[:, 1])
        factors = np.exp(-2 * (pupil_x**2 + pupil_y**2) / 0.013**2)
        for s in (1, -1):
            a, axial = propagation(wave, n, carrier, s * w["pair"], h)
            width = w["width"] * wave / WRITE
            # Include broad-lobe tails near the field edge and mask overlapping
            # reference references (which otherwise would duplicate the DC).
            at = (
                (abs(a[:, 0]) < 6 + 2 * width)
                & (abs(a[:, 1]) < 4 + 2 * width)
                & (~w["near_collinear"])
            )
            which = np.flatnonzero(at)
            pwr = READ_W * eta(opd * axial, wave) * 0.92
            for i in which:
                ang = a[i]
                g = gaussian(grid, ang[None, :], width[i])[..., 0]
                local = 2 * np.pi / (8 * np.log(2)) * width[i] ** 2
                fraction = min(1.0, float(g.sum() * 0.125**2 / local))
                feat = w["feature"][i]
                position = np.array(eyes[:2]) - eyes[2] * np.tan(np.deg2rad(ang))
                pup = np.exp(-2 * np.dot(position, position) / 0.013**2)
                image = g * (pwr[i] * pup / local)
                images += image
                in_field_w += pwr[i] * pup * fraction
                if s == 1 and feat // 13 == c:
                    j = feat % 13
                    per_feature[j] = pwr[i] * factors[j]
                    intended += image
                    intended_w += pwr[i] * pup * fraction
                    own.append(i)
                else:
                    wrong_w += pwr[i] * pup * fraction
                    marker_ghost_w += (
                        pwr[i]
                        * pup
                        * min(
                            1.0,
                            float(
                                g[
                                    np.linalg.norm(grid - aims[c, -1], axis=-1) < 0.13
                                ].sum()
                                * 0.125**2
                                / local
                            ),
                        )
                    )
                    other.append(i)
        # The output fields represent absolute intensity per square degree.
        shape = (
            gaussian(grid, NODES, 3.6)
            @ goal[c, :12]
            / (np.pi * 3.6**2 / (4 * np.log(2)))
        )
        v = intended - gaussian(grid, aims[c, -1:], 0.25)[..., 0] * per_feature[-1] / (
            np.pi * 0.25**2 / (4 * np.log(2))
        )
        field_err = np.linalg.norm(v - shape) / np.linalg.norm(shape)
        all_metrics.append(
            dict(
                available_min_feature_to_target=float(np.min(per_feature / goal[c])),
                marker_nW=float(per_feature[-1] * 1e9),
                field_nW=float(per_feature[:-1].sum() * 1e9),
                relative_absolute_field_rms=float(field_err),
                total_in_field_nW=float(in_field_w * 1e9),
                unwanted_to_intended=float(wrong_w / max(intended_w, 1e-30)),
                ghost_nW_in_marker_aperture=float(marker_ghost_w * 1e9),
                desired_pairs_recorded=len(own),
                wrong_pairs_in_zone=len(other),
            )
        )
        maps.append((images * 1e9).tolist())
    return all_metrics, maps


def control_jacobian(carriers, h, aims, power, dn, tau, ell, tag, grouping):
    """Actual source-power derivative measured in overlapping feature detectors."""
    nominal = writer(carriers, h, aims, tag, grouping, power)
    detector = []
    for c, (wave, idx, angle) in enumerate(zip(WAVES, NR, carriers)):
        rows = []
        for sign in (1, -1):
            out, axial = propagation(wave, idx, angle, sign * nominal["pair"], h)
            widths = nominal["width"] * wave / WRITE
            target_width = np.r_[np.full(12, 3.6), 0.25]
            w2 = target_width[:, None] ** 2 + widths[None, :] ** 2
            distance = np.sum((aims[c, :, None, :] - out[None, :, :]) ** 2, axis=-1)
            collect = (
                target_width[:, None] ** 2 / w2 * np.exp(-4 * np.log(2) * distance / w2)
            )
            rows.append(collect * READ_W * 0.92 * (np.pi * axial / wave) ** 2)
        detector.extend(rows[0] + rows[1])
    d = np.asarray(detector)
    d[:, nominal["near_collinear"]] = 0

    def measure(log_change):
        p = power * np.exp(log_change.reshape(2, 13))
        total = p.sum()
        system = writer(carriers, h, aims, tag, grouping, p / total)
        a = pair_opd(system, h, dn, 1, ell, tau, 0.25, 0.0, total)
        return d @ (a * a)

    cols = []
    check = []
    for v in np.eye(26):
        dh = 1e-3 * v
        cols.append((measure(dh) - measure(-dh)) / 0.002)
        check.append((measure(dh / 2) - measure(-dh / 2)) / 0.001)
    mat = np.asarray(check).T
    singular = np.linalg.svd(mat / np.linalg.norm(mat), compute_uv=False)
    freq = np.array(nominal["tags"])
    ref_tilt = []
    for c, (wave, aim) in enumerate(zip(WAVES, aims)):
        beam = nominal["vectors"][14 * c + 13, :2] * WRITE
        gain = wave / WRITE * np.sqrt(1 - beam * beam) / np.cos(np.deg2rad(aim[-1]))
        ref_tilt.append(gain.tolist())
    return dict(
        rank_5pct=int(np.count_nonzero(singular / singular[0] > 0.05)),
        spectrum=(singular / singular[0]).tolist(),
        detector_by_log_signal_power_nW=(mat * 1e9).tolist(),
        jacobian_bias_write_to_saturation=1.0,
        numerical_rank_1e_6=int(np.count_nonzero(singular / singular[0] > 1e-6)),
        absolute_norm_W=float(np.linalg.norm(mat)),
        central_difference_relative_error=float(
            np.linalg.norm(mat - np.asarray(cols).T) / np.linalg.norm(mat)
        ),
        kinematic_marker_angle_per_signal_angle=ref_tilt,
        real_steering_rank_two_movable_mirrors=4,
        distinct_tones=len(np.unique(freq)),
    )


def diffuser_check():
    """Check the proposed field arm with a sampled Gaussian angular diffuser."""
    wave = 530e-9
    count = 1536
    pitch = 0.004 / count
    axis = (np.arange(count) - count // 2) * pitch
    x, y = np.meshgrid(axis, axis)
    frequency = np.fft.fftfreq(count, pitch)
    u, v = np.meshgrid(np.rad2deg(wave * frequency), np.rad2deg(wave * frequency))
    r2 = u * u + v * v
    rng = np.random.default_rng(91)
    spectrum = (rng.normal(size=r2.shape) + 1j * rng.normal(size=r2.shape)) * np.exp(
        -2 * np.log(2) * r2 / 3.6**2
    )
    diffuser = np.fft.ifft2(spectrum, norm="ortho")
    incoming_power = np.mean(abs(diffuser) ** 2)
    field = angular_spectrum(diffuser, pitch, wave, 0.014)
    pupil = (x * x + y * y) < 0.0015**2
    observed = abs(np.fft.fft2(field * pupil, norm="ortho")) ** 2
    inside = (abs(u) < 5.95) & (abs(v) < 5.95)
    edges = np.arange(-6, 6.001, 0.125)
    obs, _, _ = np.histogram2d(
        u[inside], v[inside], bins=(edges, edges), weights=observed[inside]
    )
    exp, _, _ = np.histogram2d(
        u[inside],
        v[inside],
        bins=(edges, edges),
        weights=np.exp(-4 * np.log(2) * r2[inside] / 3.6**2),
    )
    obs /= obs.sum()
    exp /= exp.sum()
    return dict(
        diameter_mm=3,
        gaussian_FWHM_deg=3.6,
        angular_bin_deg=0.125,
        normalized_shape_rms=float(np.linalg.norm(obs - exp) / np.linalg.norm(exp)),
        sampled_lateral_diffractive_power_relative=float(
            np.mean(abs(field[pupil]) ** 2) / incoming_power
        ),
    )


def direct_writing_leakage(w, goal, excitation):
    """Power in direct transmitted write paths before blocking or filtering."""
    spatial = np.rad2deg(np.arcsin(w["vectors"][w["route"], :2] * WRITE))
    local = w["route"] % 14
    broad = (local > 0) & (local < 13)
    valid = (abs(spatial[:, 0]) <= 6) & (abs(spatial[:, 1]) <= 4)
    frac = valid.astype(float)
    # Approximate rectangular field acceptance of the corresponding broad write ray.
    sigma = 3.6 * WRITE / WAVES[w["route"] // 14] / np.sqrt(8 * np.log(2))
    for j in np.flatnonzero(broad):
        p = spatial[j]
        extent = np.array([6.0, 4.0])
        frac[j] = np.prod(
            (
                erf((extent - p) / (np.sqrt(2) * sigma[j]))
                - erf((-extent - p) / (np.sqrt(2) * sigma[j]))
            )
            / 2
        )
    wfrac = float(w["optical"] @ frac)
    pupil_area_cm2 = np.pi * 0.15**2
    peak = 0.020 * excitation * pupil_area_cm2 * wfrac * 0.92
    minimum_ghost_target = goal[:, -1].min() * 0.1
    return dict(
        write_ray_in_field_power_fraction=wfrac,
        unblocked_in_field_488_pupil_W_at_assumed_I_sat=peak,
        rejection_dB_to_one_tenth_marker_radiant_power=float(
            10 * np.log10(peak / minimum_ghost_target)
        ),
        assumed_saturation_irradiance_mW_cm2=20.0,
    )


def depth_broadening(wave, n, read, ref, aim, h):
    """Check depth selectivity away from each field-lobe center."""
    xx, yy = np.meshgrid(np.linspace(-3.6, 3.6, 17), np.linspace(-3.6, 3.6, 17))
    shift = np.stack([xx.ravel(), yy.ravel()], axis=-1)
    points = (aim[:, None, :] + shift).reshape(-1, 2)
    r, b, _ = geometry(wave, read, points, ref)
    _, overlap = propagation(wave, n, read, b - r, h)
    weights = np.exp(-4 * np.log(2) * (shift**2).sum(axis=1) / 3.6**2)
    return dict(
        min_over_field_lobes=float(
            np.min((overlap**2).reshape(-1, len(weights)) @ weights / weights.sum())
        ),
        max_over_field_lobes=float(
            np.max((overlap**2).reshape(-1, len(weights)) @ weights / weights.sum())
        ),
    )


def sweep(aims, goal):
    ell = 0.12e-6
    configs = []
    for green, red, tag, grouping in SETUP:
        carriers = (green, red)
        for h in (2e-6, 8e-6, 10e-6):
            weights, needed = allocate(carriers, h, aims, goal, grouping, ell)
            w = writer(carriers, h, aims, tag, grouping, weights)
            opd = pair_opd(w, h, 0.003, 1.0, ell, 0.96e-3, 0.25, 0.0, 1.0)
            eyes = [
                (0, 0, 0.014),
                (-0.004, 0, 0.012),
                (0.004, 0.004, 0.018),
                (-0.004, -0.004, 0.018),
            ]
            summaries = []
            for eye in eyes:
                values, _ = render(w, h, carriers, opd, aims, goal, eye)
                summaries.append(values)
            pairs = w["pair"][w["feature"] >= 0]
            pp = 1e6 / np.linalg.norm(pairs[:, :2], axis=-1)
            line = np.rad2deg(np.arcsin(w["vectors"][:, :2] * WRITE))
            configs.append(
                dict(
                    carrier_deg=list(carriers),
                    h_um=h * 1e6,
                    tag_spacing_hz=tag,
                    groups=grouping,
                    spatial_arms=28,
                    possible_pair_terms=len(w["pair"]),
                    zero_beat_frequency_pair_terms=int(
                        np.count_nonzero(w["frequency"] == 0)
                    ),
                    nominal_diffraction_power_assumptions=dict(
                        dn=0.003,
                        open_gain=1,
                        ell_um=0.12,
                        phase_rms_rad=0.25,
                        tau_ms=0.96,
                        write_to_saturation=1,
                    ),
                    power_normalized=weights.tolist(),
                    minimum_saturated_effective_OPD_nm=1e9 * needed,
                    required_dn_at_nominal_irradiance=float(2 * needed / h),
                    frequencies_and_control_points_deg=line.tolist(),
                    period_range_um=[float(pp.min()), float(pp.max())],
                    desired_write_pair_count=int(len(pp)),
                    pupils=summaries,
                    score_min_feature_ratio=min(
                        v["available_min_feature_to_target"]
                        for p in summaries
                        for v in p
                    ),
                    worst_in_field_ghost_ratio=max(
                        v["unwanted_to_intended"] for p in summaries for v in p
                    ),
                )
            )
    return configs


def run():
    rt, goal, aims = feature_data(0)
    cases = sweep(aims, goal)
    eligible = [
        c
        for c in cases
        if c["worst_in_field_ghost_ratio"] <= 0.10
        and c["score_min_feature_ratio"] >= 1.0
    ]
    favorable = (
        max(eligible, key=lambda c: c["score_min_feature_ratio"])
        if eligible
        else min(cases, key=lambda c: c["worst_in_field_ghost_ratio"])
    )
    h = favorable["h_um"] * 1e-6
    carriers = favorable["carrier_deg"]
    # Fix a common dose using the weakest pupil feature from the weak-order
    # inverse. Re-render at that dose rather than normalizing the image.
    dose_fraction = 1 / np.sqrt(favorable["score_min_feature_ratio"])
    excitation = (0.5 * dose_fraction) / (1 - 0.5 * dose_fraction)
    system = []
    analysis = []
    for view in (0, 1):
        _, _, target = feature_data(view)
        power, _ = allocate(carriers, h, target, goal, favorable["groups"], 0.12e-6)
        w = writer(
            carriers,
            h,
            target,
            favorable["tag_spacing_hz"],
            favorable["groups"],
            power,
        )
        opd = pair_opd(w, h, 0.003, 1.0, 0.12e-6, 0.96e-3, 0.25, 0.0, excitation)
        metrics, image = render(w, h, carriers, opd, target, goal, (0, 0, 0.014))
        air_normal = (
            np.sqrt(1 - np.sum((w["vectors"][:, :2] * WRITE) ** 2, axis=1)) / WRITE
        )
        system.append(
            dict(
                view=view,
                world_marker_angles_deg=target[:, -1, :].tolist(),
                generated_center_image_nW_deg2=image,
                metrics=metrics,
                direct_writer_leakage=direct_writing_leakage(w, goal, excitation),
            )
        )
        if view == 0:
            analysis.append(
                control_jacobian(
                    carriers,
                    h,
                    target,
                    power,
                    0.003,
                    0.96e-3,
                    0.12e-6,
                    favorable["tag_spacing_hz"],
                    favorable["groups"],
                )
            )
        for c, (wave, carrier) in enumerate(zip(WAVES, carriers)):
            for scenario in ("corrected", "patches", "bare_prescription"):
                for eye in ((0, 0, 0.014), (-0.004, 0, 0.012), (0.004, 0.004, 0.018)):
                    system[-1].setdefault("pupil_FFT", []).append(
                        dict(
                            color_nm=wave * 1e9,
                            scenario=scenario,
                            **psf(
                                wave,
                                target[c, -1],
                                carrier,
                                air_normal[14 * c + 13] - air_normal[14 * c],
                                scenario,
                                eye,
                            ),
                        )
                    )
        system[-1]["beam_control"] = dict(
            beam_transverse_and_normal_cycles_per_m=w["vectors"].tolist(),
            tone_rail_index=w["route"].tolist(),
            tone_offset_Hz=w["tags"].tolist(),
            tone_power_fraction=w["optical"].tolist(),
            pair_arms=np.column_stack([w["i"], w["j"]]).tolist(),
            pair_grating_cycles_per_m=w["pair"].tolist(),
            pair_frequency_Hz=w["frequency"].tolist(),
            pair_feature_index=w["feature"].tolist(),
            recorded_peak_OPD_nm=(1e9 * opd).tolist(),
        )
        tracked = []
        for eye in (
            (0, 0, 0.014),
            (-0.004, 0, 0.012),
            (0.004, 0.004, 0.018),
            (-0.004, -0.004, 0.018),
        ):
            collection = []
            for color in range(2):
                displacement = np.asarray(eye[:2]) - eye[2] * np.tan(
                    np.deg2rad(target[color])
                )
                collection.append(
                    0.92 * np.exp(-2 * np.sum(displacement**2, axis=-1) / 0.013**2)
                )
            powers, opd_peak = allocate(
                carriers,
                h,
                target,
                goal / np.asarray(collection),
                favorable["groups"],
                0.12e-6,
            )
            physical = writer(
                carriers,
                h,
                target,
                favorable["tag_spacing_hz"],
                favorable["groups"],
                powers,
            )
            request = opd_peak / (h * 0.003 * np.exp(-(0.25**2) / 2))
            dose = request / (1 - request)
            amplitudes = pair_opd(
                physical, h, 0.003, 1, 0.12e-6, 0.96e-3, 0.25, 0, dose
            )
            metric, _ = render(physical, h, carriers, amplitudes, target, goal, eye)
            tracked.append(
                dict(
                    pupil_xyz_mm=(np.asarray(eye) * 1000).tolist(),
                    write_to_saturation=float(dose),
                    metrics=metric,
                )
            )
        system[-1]["pupil_tracked_recalibration"] = tracked
    sweep_cases = []
    for h0 in (2e-6, 8e-6, 10e-6):
        p, _ = allocate(carriers, h0, aims, goal, favorable["groups"], 0.12e-6)
        w = writer(
            carriers, h0, aims, favorable["tag_spacing_hz"], favorable["groups"], p
        )
        for write, loss, ell, read in (
            (0.25, 0.10, 0.30e-6, 1.0),
            (1.0, 0.35, 0.12e-6, 0.25),
            (4.0, 1, 0.025e-6, 0.0),
        ):
            opd = pair_opd(w, h0, 0.003, loss, ell, 0.96e-3, 0.25, read, write)
            value, _ = render(w, h0, carriers, opd, aims, goal, (0.004, 0.004, 0.018))
            sweep_cases.append(
                dict(
                    h_um=h0 * 1e6,
                    write_to_saturation=write,
                    open_transfer=loss,
                    e_fold_transport_parameter_um=ell * 1e6,
                    read_DC_to_saturation=read,
                    readouts=value,
                )
            )
    timing = [
        sequential(WAVES, goal, ms, erase)
        for ms in (0.10, 0.45, 0.96, 8.0, 30.0)
        for erase in (0.1, 1.0, 3.0)
    ]
    # Only a bound under a no-holdover timing model, using exact inactive power.
    tau = 0.96e-3
    per_slot = 1 / FSC / 26

    def ratio(off):
        active, inactive, _ = scale_moments(tau, off, per_slot, 25 * per_slot)
        return inactive / (per_slot * active)

    erase_max = brentq(lambda t: ratio(t) - 0.1, 1e-7, 0.002)
    dynamic = []
    for tau_ms in (0.1, 0.45, 0.96, 8.0, 30.0):
        lag = 1.25 / tau_ms
        dynamic.append(
            dict(
                material_pole_ms=tau_ms,
                marker_step_elapsed_ms=1.25,
                retained_old_marker_power=float(np.exp(-2 * lag)),
                new_marker_power_fraction=float(np.expm1(-lag) ** 2),
                new_marker_95pct_amplitude_time_ms=float(-np.log(0.05) * tau_ms),
            )
        )
    return dict(
        conditional=True,
        selected=favorable,
        selected_field_depth_overlap=[
            depth_broadening(
                wv, n, rd, choose_reference(wv, n, rd, aims[c], h), NODES, h
            )
            for c, (wv, n, rd) in enumerate(zip(WAVES, NR, carriers))
        ],
        equal_frequency_pair_mismatch_Hz_for_90pct_at_nominal_pole=float(
            np.sqrt(0.9**-2 - 1) / (2 * np.pi * 0.96e-3)
        ),
        calibrated_write_to_saturation=excitation,
        marker_step_cases=dynamic,
        write_wavelength_nm=488,
        aperture_mm=[14, 13],
        power_target_nW=(goal * 1e9).tolist(),
        original_benchmark_OPD_nm=[
            rt["optimal_conditional_peak_OPD_nm"],
            rt["equal_slot_OPD_nm"],
        ],
        field_write_model="Dedicated diffuser per field signal arm, coherent reference per bank; field outputs spatially phase-averaged in angular bins.",
        cases=cases,
        two_wearer_simultaneous=system,
        jacobian=analysis,
        diffuser=diffuser_check(),
        media_sensitivity=sweep_cases,
        sequential_timing=timing,
        maximum_erase_tau_us_at_0p96ms_write_for_10pct_ratio=erase_max * 1e6,
        optical_path_rms_nm_for_90pct_visibility=WRITE
        * 1e9
        / (2 * np.pi)
        * np.sqrt(-2 * np.log(0.9)),
        normalized_pump_test_irradiance_mW_cm2=20.0,
        normalized_aperture_pump_mW=20.0 * 1.82,
        two_beam_gain_to_independent_probe_OPD_conversion="unmeasured; response uses a separate 0.003 peak index sensitivity scale",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=HERE / "optical_writing_results.json"
    )
    args = parser.parse_args()
    report = run()
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(args.output)
