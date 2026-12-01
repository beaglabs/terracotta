"""Traveling-wave diffraction bounds for an exposed liquid under uniform illumination."""

from dataclasses import asdict, dataclass
import json

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import sici

from ..control.hardware import BOARDS, FPS, TONES
from ..modes import PUPIL, RELIEF, WAVE

PLANCK = 6.62607015e-34
LIGHT_SPEED = 299792458.
LENS_RADIUS_M = .024
FOV_DEG = 15.
PUMP_W_M2 = 15.
LAUNCH_PRESSURE_PA = 1e5
THICKNESS_M = 8e-6
APERTURE_M = .003
PHOTONS_PER_BIN_FLOOR = 100.
SIDES = (4, 8, 16, 32, 64)
ACOUSTIC_REFERENCE = "https://doi.org/10.1103/PhysRevE.85.016327"
INDEX_REFERENCE = "https://doi.org/10.1038/s41597-023-02819-3"


@dataclass(frozen=True)
class Liquid:
    name: str
    density: float
    sound_speed: float
    shear_viscosity: float
    index: float
    surface_tension: float

    @property
    def bulk_modulus(self):
        return self.density * self.sound_speed**2

    @property
    def pressure_optic_coefficient(self):
        # Lorentz-Lorenz density derivative at fixed molecular polarizability.
        return (self.index**2 - 1) * (self.index**2 + 2) / (6 * self.index * self.bulk_modulus)


GLYCEROL = Liquid("Glycerol", 1261., 1904., 1.412, 1.474, .063)
WATER = Liquid("Water reference", 998.2, 1482., .001002, 1.334, .073)


def acoustic_wavenumber(frequency_hz, liquid):
    """Bulk plane wave with shear loss. Bulk viscosity and boundary losses are omitted."""
    omega = 2 * np.pi * np.asarray(frequency_hz)
    viscous_fraction = omega * (4 * liquid.shear_viscosity / 3) / liquid.bulk_modulus
    return (omega / liquid.sound_speed) / np.sqrt(1 - 1j * viscous_fraction)


def _bulk_group_speed(frequency_hz, liquid):
    loss = 2 * np.pi * frequency_hz * (4 * liquid.shear_viscosity / 3) / liquid.bulk_modulus
    factor = 1 - 1j * loss
    inverse_speed = (factor**(-.5) + .5j * loss * factor**(-1.5)).real / liquid.sound_speed
    return 1 / inverse_speed


def commanded_frequency(spatial_frequency, liquid):
    """Invert optical momentum matching for a bulk acoustic traveling wave."""
    spatial_frequency = abs(spatial_frequency)
    if spatial_frequency == 0:
        return 0.
    lossless_hz = liquid.sound_speed * spatial_frequency
    high = 2 * lossless_hz
    while acoustic_wavenumber(high, liquid).real < 2 * np.pi * spatial_frequency:
        high *= 2
    return brentq(
        lambda hz: acoustic_wavenumber(hz, liquid).real - 2 * np.pi * spatial_frequency,
        0., high,
    )


def waveform_duty(slot_s, access_s):
    """Valid settled fraction after a frequency step with the transition blanked."""
    return max(0., 1 - access_s / slot_s)


def uniform_aperture(edges, centers, width):
    """Power integrated per bin for a rectangular field aperture, via sinc²'s primitive."""
    u = (np.asarray(edges)[:, None] - np.atleast_1d(centers)) * np.asarray(width)
    x = np.pi * u
    primitive = (sici(2 * x)[0] - np.sin(x) * np.sinc(u)) / np.pi
    return np.maximum(0., np.diff(primitive, axis=0))


def _pressure_depth_factor(spatial_frequency, liquid, thickness_m):
    internal_cosine = np.sqrt(np.maximum(0, 1 - (WAVE * spatial_frequency / liquid.index)**2))
    mismatch_cycles_m = liquid.index / WAVE * (1 - internal_cosine)
    return np.sinc(thickness_m * mismatch_cycles_m)


def first_order_1d(wavenumber, edges, liquid, launch_distance_m, width_m, thickness_m):
    """Exact bin integrals for one first order of a weak one-dimensional phase grating."""
    alpha = wavenumber.imag
    center = wavenumber.real / (2 * np.pi)
    near_pressure = LAUNCH_PRESSURE_PA * np.exp(-alpha * max(0., launch_distance_m - width_m/2))
    depth = _pressure_depth_factor(center, liquid, thickness_m)
    phase = 2 * np.pi / WAVE * thickness_m * liquid.pressure_optic_coefficient * near_pressure * depth
    if alpha == 0:
        return uniform_aperture(edges, [center], width_m)[:, 0] * phase**2/4, phase**2/4
    energy = -np.expm1(-2 * alpha * width_m) / (2 * alpha * width_m)
    if alpha * width_m < 1e-6:
        # Centering the exponential profile leaves a first-order imaginary
        # perturbation to the real uniform-aperture transform. Its power is
        # quadratic in the already-small optical depth.
        order = energy * phase**2/4
        return uniform_aperture(edges, [center], width_m)[:, 0] * order, float(order)

    def psd(frequency):
        decay = alpha + 2j * np.pi * frequency
        return abs(-np.expm1(-decay*width_m)/decay)**2 / width_m

    relative_edges = np.asarray(edges) - center
    values = [
        quad(psd, left, right, points=[0.] if left < 0 < right else None, limit=512)[0]
        for left, right in zip(relative_edges[:-1], relative_edges[1:])
    ]
    return np.asarray(values) * phase**2/4, float(energy * phase**2/4)


def _projected_aperture(length, alpha):
    """Energy-average factor and equivalent rectangular width of an exponential field."""
    optical_depth = alpha * length
    relative_power = np.divide(
        -np.expm1(-2 * optical_depth), 2 * optical_depth,
        out=np.ones_like(optical_depth), where=optical_depth != 0,
    )
    equivalent_width = np.divide(
        2 * np.tanh(optical_depth/2), alpha, out=length.copy(), where=alpha != 0,
    )
    return relative_power, equivalent_width


def _momentum_grid(side, dimensions):
    edges = np.sin(np.deg2rad(np.linspace(-FOV_DEG/2, FOV_DEG/2, side+1))) / WAVE
    centers = (edges[:-1] + edges[1:]) / 2
    if dimensions == 1:
        return edges, centers, np.column_stack([centers, np.zeros(side)])
    x, y = np.meshgrid(centers, centers)
    return edges, centers, np.column_stack([x.ravel(), y.ravel()])


def _pupil_geometry(vectors, aperture, dimensions):
    # Restrict the overlap to a square inscribed in the circular eye pupil. The uniformly
    # lit treatment region is square. Translate its overlap geometrically by ray shear.
    pupil_width = np.sqrt(2) * PUPIL
    direction_cosines = WAVE * vectors
    slopes = direction_cosines / np.sqrt(1 - np.sum(direction_cosines**2, axis=1))[:, None]
    shift = np.abs(RELIEF * slopes)
    width = np.clip((pupil_width + aperture)/2 - shift, 0., min(aperture, pupil_width))
    if dimensions == 1:
        width[:, 1] = min(pupil_width, aperture)
    return width, shift


def response(side, dimensions, liquid, aperture, thickness_m, local_launch, clock_hz):
    """Factorized pupil power operator for desired and conjugate first diffraction orders."""
    edges, centers, vectors = _momentum_grid(side, dimensions)
    magnitude = np.linalg.norm(vectors, axis=1)
    frequencies = np.array([commanded_frequency(k, liquid) for k in magnitude])
    alpha = acoustic_wavenumber(frequencies, liquid).imag
    direction = vectors / magnitude[:, None]
    width, shift = _pupil_geometry(vectors, aperture, dimensions)
    normal_alpha = alpha[:, None] * np.abs(direction)
    loss, equivalent_width = _projected_aperture(width, normal_alpha)
    if local_launch:
        distance_positive = np.zeros_like(alpha)
        distance_negative = distance_positive
    else:
        # Two conjugate output orders shear to opposite sides of the illuminated patch.
        # Use the most favorable distance for both orders, retaining the symmetry that
        # holds for a centered, symmetric ideal pupil plane.
        near_center_m = (shift * abs(direction)).sum(axis=1)
        half_patch_diagonal_m = (width * abs(direction)).sum(axis=1)/2
        distance_positive = np.maximum(0., LENS_RADIUS_M - near_center_m - half_patch_diagonal_m)
        distance_negative = distance_positive

    depth = _pressure_depth_factor(magnitude, liquid, thickness_m)
    phase = (2 * np.pi * thickness_m * liquid.pressure_optic_coefficient
             * LAUNCH_PRESSURE_PA / WAVE) * depth
    capture = width.prod(axis=1) / aperture**2
    prefactor = phase**2 * capture * loss.prod(axis=1) / 4
    positive = prefactor * np.exp(-2 * alpha * distance_positive)
    negative = prefactor * np.exp(-2 * alpha * distance_negative)
    # Settling is controller dwell plus acoustic access through the illuminated aperture.
    # Fixed rim-to-aperture propagation delay can be scheduled ahead and is logged separately.
    group_speed = _bulk_group_speed(frequencies, liquid)
    acoustic_access = aperture * np.abs(direction).sum(axis=1) / group_speed
    direct_drive = frequencies <= clock_hz
    per_slot = 1 / (FPS * len(magnitude))
    duty = np.maximum(0., 1 - acoustic_access / per_slot)
    if np.isfinite(clock_hz):
        duty = np.maximum(0., 1 - np.maximum(acoustic_access, 1/(2*clock_hz)) / per_slot)

    x_positive = uniform_aperture(edges, vectors[:, 0], equivalent_width[:, 0])
    x_negative = uniform_aperture(edges, -vectors[:, 0], equivalent_width[:, 0])
    if dimensions == 2:
        y_positive = uniform_aperture(edges, vectors[:, 1], equivalent_width[:, 1])
        y_negative = uniform_aperture(edges, -vectors[:, 1], equivalent_width[:, 1])
    else:
        y_positive = y_negative = np.ones((1, side))

    diag = np.arange(len(vectors))
    diagonal_x = diag % side
    diagonal_y = diag // side if dimensions == 2 else np.zeros(len(diag), dtype=int)
    desired = positive * x_positive[diagonal_x, diag] * y_positive[diagonal_y, diag]
    fwhm_rad = np.divide(.885893 * WAVE, equivalent_width,
                         out=np.full_like(equivalent_width, np.inf), where=equivalent_width > 0.)
    fwhm_deg = np.rad2deg(fwhm_rad)
    photons = PUMP_W_M2 * aperture**2 * per_slot * WAVE / (PLANCK * LIGHT_SPEED)
    angle_step_deg = FOV_DEG / side
    passed = direct_drive & (duty * desired * photons >= PHOTONS_PER_BIN_FLOOR)
    passed &= (fwhm_deg[:, :dimensions] < angle_step_deg).all(axis=1)
    return dict(
        centers_deg=np.rad2deg(np.arcsin(WAVE*centers)),
        commanded_vectors_deg=np.rad2deg(np.arcsin(WAVE*vectors)),
        frequencies_hz=frequencies, pressure_attenuation_per_m=alpha,
        pressure_length_m=1/alpha, near_pupil_path_m=distance_positive,
        rim_to_pupil_latency_s=LENS_RADIUS_M / group_speed,
        momentum_approximation_ratio=frequencies / (liquid.sound_speed * magnitude),
        geometric_pupil_capture=capture,
        stable_duty=duty, aperture_access_s=acoustic_access, direct_drive=direct_drive,
        x_positive=x_positive, x_negative=x_negative, y_positive=y_positive, y_negative=y_negative,
        efficiency_positive=positive, efficiency_negative=negative, desired_bin_efficiency=desired,
        angle_fwhm_deg=fwhm_deg, photon_count=desired * duty * photons * direct_drive, passed=passed,
        incident_photons_per_slot=photons,
    )


def _targets(side, dimensions):
    angles = np.linspace(-1, 1, side)
    if dimensions == 1:
        return (abs(angles - .45) < .21).astype(float)
    x, y = np.meshgrid(angles, angles)
    # Asymmetric bars expose the conjugate ghost from the real acoustic phase grating.
    return (((x > -.8) & (x < -.25) & (abs(y) < .85))
            | ((x > -.75) & (x < .8) & (y > .25) & (y < .8))).astype(float)


def _render(plant, target):
    weights = target.ravel() * plant["stable_duty"] * plant["direct_drive"] * plant["incident_photons_per_slot"]
    desired = (plant["y_positive"] * (weights * plant["efficiency_positive"])) @ plant["x_positive"].T
    twin = (plant["y_negative"] * (weights * plant["efficiency_negative"])) @ plant["x_negative"].T
    return (desired + twin).reshape(target.shape), desired.reshape(target.shape), twin.reshape(target.shape)


def _rank(plant):
    columns = np.flatnonzero(plant["passed"])
    if not len(columns):
        return 0
    # Construction is only needed for detectable, separated commanded spots.
    kernels = [
        (plant["y_positive"][:, i, None] * plant["x_positive"][None, :, i] * plant["efficiency_positive"][i]
         + plant["y_negative"][:, i, None] * plant["x_negative"][None, :, i] * plant["efficiency_negative"][i]
         ).ravel() * plant["stable_duty"][i] * plant["incident_photons_per_slot"]
        for i in columns
    ]
    singular = np.linalg.svd(np.asarray(kernels).T, compute_uv=False)
    return int(np.sum(singular >= max(PHOTONS_PER_BIN_FLOOR, .01 * singular[0])))


def _range(values):
    return [float(np.min(values)), float(np.max(values))]


def _capillary(liquid, angle_deg):
    """Small-amplitude capillary-gravity dispersion and breakdown flag for weak damping."""
    k = 2 * np.pi / WAVE * np.sin(np.deg2rad(angle_deg))
    omega = np.sqrt((9.81*k + (liquid.surface_tension/liquid.density)*k**3)
                    * np.tanh(k*THICKNESS_M))
    decay = 2*liquid.shear_viscosity/liquid.density*k**2
    return {"angle_deg": angle_deg, "inviscid_carrier_hz": float(omega/(2*np.pi)),
            "decay_over_angular_frequency": float(decay/omega),
            "weak_damping_model_applicable": bool(decay/omega < .1)}


def _flicker(pulse_s, exposure_s):
    """Bounds over exposure phase for a rectangular light pulse repeated each frame."""
    period = 1/FPS
    complete = int(exposure_s / period)
    remainder_s = max(0., exposure_s - complete * period)
    lo = complete * pulse_s + max(0., remainder_s + pulse_s - period)
    hi = complete * pulse_s + min(remainder_s, pulse_s)
    mean = exposure_s * pulse_s / period
    if mean == 0:
        return {"exposure_ms": 1000*exposure_s, "minimum_over_mean": None,
                "maximum_over_mean": None, "michelson_modulation": None}
    return {"exposure_ms": 1000*exposure_s, "minimum_over_mean": lo/mean, "maximum_over_mean": hi/mean,
            "michelson_modulation": (hi-lo)/(hi+lo)}


def _study_summary(plant, side, dimensions, compute_rank=True):
    image_shape = (side, side) if dimensions == 2 else (side,)
    target = _targets(side, dimensions).reshape(image_shape)
    image, desired, ghost = _render(plant, target)
    on = target > 0
    samples = side**dimensions
    duty = plant["stable_duty"]
    direct = plant["direct_drive"]
    peak_order_photons = float(np.max(plant["photon_count"]))
    frequency = plant["frequencies_hz"]
    brightest = np.argmax(plant["photon_count"])
    fitted = plant["passed"]
    # All azimuths occur in opposite pairs and the model has symmetric first orders.
    all_points = np.all(fitted)
    accessible_resolution = side if all_points and peak_order_photons > 0 else 0
    return {
        "dimensions": dimensions, "requested_side": side, "required_samples": samples,
        "required_points_per_second": FPS*samples, "slot_us": 1e6/(FPS*samples),
        "carrier_MHz_range": _range(frequency/1e6),
        "pressure_efold_um_range": _range(1e6*plant["pressure_length_m"]),
        "max_rim_latency_us": float(np.max(1e6*plant["rim_to_pupil_latency_s"])),
        "acoustic_access_us_range": _range(1e6*plant["aperture_access_s"]),
        "settled_duty_range_before_Rf_limit": _range(duty),
        "within_drive_range": int(np.count_nonzero(direct)), "detectable_separated_points": int(np.sum(fitted)),
        "frame_rank_above_photon_and_relative_floor": _rank(plant) if compute_rank else None,
        "desired_order_grid_side_with_all_centers_accessible": accessible_resolution,
        "arbitrary_image_full_field_grid_side": 0,
        "aperture_fwhm_deg_range": _range(plant["angle_fwhm_deg"][:, :dimensions]),
        "peak_pupil_photons_at_desired_bin_per_frame": peak_order_photons,
        "peak_desired_diffraction_efficiency_into_desired_bin": float(np.max(plant["desired_bin_efficiency"])),
        "mean_on_target_pupil_photons_per_frame": float(image[on].mean()) if np.any(on) else 0.,
        "ringing_and_twin_leakage_in_off_target_bins_fraction": (
            float(image[~on].sum()/image.sum()) if image.sum() else None),
        "conjugate_fraction_of_collected_reconstruction": (
            float(ghost.sum()/image.sum()) if image.sum() else None),
        "mean_on_target_pupil_power_W": (
            float(image[on].mean()*FPS*PLANCK*LIGHT_SPEED/WAVE) if np.any(on) else 0.),
        "peak_target_pulse_duty_per_frame": float(duty[brightest]/samples) if peak_order_photons > 0 else 0.,
        "exposure_phase_sensitivity_at_brightest_point": [
            _flicker(duty[brightest]/(FPS*samples) if peak_order_photons > 0 else 0., exposure)
            for exposure in (.008, 1/FPS, .025)
        ],
    }, target, image, desired, ghost


def _board_table():
    rows = []
    for board in BOARDS:
        for samples in (16, 64, 256, 1024, 4096, 16384, 1920*1080):
            point_rate = FPS*samples
            rows.append({
                "board": board.name, "points_per_frame": samples, "point_rate_hz": point_rate,
                "slot_us": 1e6/point_rate,
                "dac_samples_per_slot": board.sample_hz/point_rate,
                "minimum_address_stream_bits_per_second": 32*point_rate,
                "link_can_stream_32_bits_per_point_without_overhead": 32*point_rate <= board.link_bps,
                "dac_can_issue_one_sample_per_point": point_rate <= board.sample_hz,
                "simulated_clock_cycles_per_slot": board.clock_hz/point_rate,
                "trigger_jitter_fraction_of_slot": board.jitter_s*point_rate,
                "direct_dac_nyquist_hz": board.sample_hz/2,
                "demonstrated_behavioral_tone_ceiling_hz": float(TONES[-1]),
            })
    return rows


def _plot(output, images, diagnostic):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    small_images = [
        (images["target"], "Asymmetric target", "gray", 0., 1.),
        (images["rim_image"], "Existing rim drive", "magma", 0., 100.),
        (np.log10(1 + images["local_water_image"]), "Local RF water bound", "magma", 0.,
         max(2, np.log10(1 + images["local_water_image"].max()))),
    ]
    for ax, (frame, title, cmap, low, high) in zip(axes[0], small_images):
        plotted = ax.imshow(frame, origin="lower", extent=(-7.5, 7.5, -7.5, 7.5), cmap=cmap, vmin=low, vmax=high)
        ax.set(title=title, xlabel="Horizontal angle (deg)", ylabel="Vertical angle (deg)")
        if cmap != "gray":
            fig.colorbar(plotted, ax=ax, label="log₁₀(1 + photons)" if "water" in title else "Photons per frame")
    for case, (angle, frequency, alpha) in diagnostic.items():
        axes[1,0].plot(angle, frequency/1e6, label=case)
        axes[1,1].semilogy(angle, 1e6/alpha, label=case)
    axes[1,0].set(xlabel="Steering angle (deg)", ylabel="Acoustic carrier (MHz)")
    axes[1,1].set(xlabel="Steering angle (deg)", ylabel="Pressure e-fold length (µm)")
    axes[1,1].axhline(1000*LENS_RADIUS_M*1000, ls="--", color="gray", label="24 mm rim path")
    axes[1,2].loglog(np.array(SIDES)**2, 1e6/(FPS*np.array(SIDES)**2), "o-", label="60 Hz slot")
    axes[1,2].axhline(1e6 * APERTURE_M/GLYCEROL.sound_speed, ls="--", color="C1", label="3 mm acoustic transit")
    axes[1,2].axhline(1e6 * .170, ls="--", color="C2", label="LC benchmark transition")
    axes[1,2].set(xlabel="Samples per frame", ylabel="Time (µs)")
    for ax in axes[1]:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(output/"scan-overview.png", dpi=145)
    plt.close(fig)


def _diagram(output, key, title, blocks, caption):
    from xml.sax.saxutils import escape

    elements = []
    for index, (label, sublabel) in enumerate(blocks):
        x = 24 + index*228
        elements.append(f'<rect x="{x}" y="105" width="196" height="106" rx="10" fill="#e7f2f3" stroke="#277382"/>')
        elements.append(f'<text x="{x+98}" y="145" text-anchor="middle" font-size="17" font-weight="700">{escape(label)}</text>')
        elements.append(f'<text x="{x+98}" y="177" text-anchor="middle" font-size="12">{escape(sublabel)}</text>')
        if index < len(blocks)-1:
            elements.append(f'<path d="M{x+199} 158h23m-8-6 8 6-8 6" fill="none" stroke="#277382" stroke-width="2"/>')
    output.joinpath(f"scan-{key}.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 934 270" role="img"'
        ' style="font-family:system-ui,sans-serif;color:#183744">'
        f'<title>{escape(title)}</title><desc>{escape(caption)}</desc>'
        '<rect width="934" height="270" fill="#f7fafa"/><g fill="#183744">'
        f'<text x="24" y="57" font-size="27" font-weight="700">{escape(title)}</text>'
        f'{"".join(elements)}'
        f'<text x="24" y="246" font-size="15">{escape(caption)}</text></g></svg>\n',
        encoding="utf-8",
    )


def run_scan(output):
    """Execute the physically constrained scan tests and write auditable optical artifacts."""
    scenarios = (
        ("glycerol_existing_rim", GLYCEROL, False, float(TONES[-1])),
        ("glycerol_broadband_rim_bound", GLYCEROL, False, np.inf),
        ("glycerol_local_RF_bound", GLYCEROL, True, np.inf),
        ("water_local_RF_bound", WATER, True, np.inf),
    )
    report = {}
    arrays = {}
    for key, liquid, local, rf_limit in scenarios:
        trials = {"1D": [], "2D": []}
        retained = {}
        for dimensions in (1, 2):
            for side in SIDES:
                plant = response(side, dimensions, liquid, APERTURE_M, THICKNESS_M, local, rf_limit)
                trial, target, image, main, twin = _study_summary(plant, side, dimensions)
                trials[f"{dimensions}D"].append(trial)
                prefix = f"{key}_{dimensions}D_{side}"
                arrays[f"{prefix}_target"] = target
                arrays[f"{prefix}_image_photons_per_frame"] = image
                arrays[f"{prefix}_main_order_photons_per_frame"] = main
                arrays[f"{prefix}_conjugate_order_photons_per_frame"] = twin
                for field in (
                    "frequencies_hz", "pressure_attenuation_per_m", "stable_duty", "direct_drive",
                    "centers_deg", "commanded_vectors_deg", "x_positive", "x_negative", "y_positive",
                    "y_negative", "efficiency_positive", "efficiency_negative", "photon_count",
                ):
                    arrays[f"{prefix}_{field}"] = plant[field]
                if side == 16 and dimensions == 2:
                    retained["target"] = target
                    retained["image"] = image
        report[key] = {"local_pressure_launch_bound": local,
                       "rf_limit_hz": float(rf_limit) if np.isfinite(rf_limit) else None, **trials}

    diagnostics = {}
    side = 16
    x_edges = np.sin(np.deg2rad(np.linspace(-FOV_DEG/2, FOV_DEG/2, 1025))) / WAVE
    for liquid in (GLYCEROL, WATER):
        theta = np.linspace(.05, 7.5, 150)
        f = np.array([commanded_frequency(np.sin(np.deg2rad(t))/WAVE, liquid) for t in theta])
        diagnostics[liquid.name] = (theta, f, acoustic_wavenumber(f, liquid).imag)
    existing_k = acoustic_wavenumber(TONES[-1], GLYCEROL)
    edge_frequency = commanded_frequency(np.sin(np.deg2rad(7.5))/WAVE, GLYCEROL)
    edge_k = acoustic_wavenumber(edge_frequency, GLYCEROL)
    low_map, low_total = first_order_1d(existing_k, x_edges, GLYCEROL, LENS_RADIUS_M, APERTURE_M, THICKNESS_M)
    edge_map, edge_total = first_order_1d(edge_k, x_edges, GLYCEROL, LENS_RADIUS_M, APERTURE_M, THICKNESS_M)
    arrays["one_axis_bin_edges_deg"] = np.rad2deg(np.arcsin(x_edges*WAVE))
    arrays["exact_rim_glycerol_existing_carrier_1D"] = low_map
    arrays["exact_rim_glycerol_edge_carrier_1D"] = edge_map
    arrays["glycerol_frequency_angle_deg"], arrays["glycerol_carrier_hz"], arrays["glycerol_alpha_per_m"] = diagnostics["Glycerol"]
    np.savez_compressed(output/"scan-operators.npz", **arrays)
    images = {
        "target": arrays[f"glycerol_existing_rim_2D_{side}_target"],
        "rim_image": arrays[f"glycerol_existing_rim_2D_{side}_image_photons_per_frame"],
        "local_water_image": arrays[f"water_local_RF_bound_2D_{side}_image_photons_per_frame"],
    }
    _plot(output, images, diagnostics)

    hardware_bandwidth = [float(TONES[-1]), BOARDS[1].sample_hz/2]
    rf_angle_deg = [
        float(np.rad2deg(np.arcsin(WAVE*acoustic_wavenumber(f, GLYCEROL).real/(2*np.pi))))
        for f in hardware_bandwidth
    ]
    phi = float(2 * np.pi * THICKNESS_M * GLYCEROL.pressure_optic_coefficient * LAUNCH_PRESSURE_PA / WAVE)
    co_design = []
    for liquid in (GLYCEROL, WATER):
        for aperture_mm in (.3, 1., 3., 5.):
            for thickness_um in (4., 8., 16.):
                for is_local, rf in ((False, float(TONES[-1])), (False, np.inf), (True, np.inf)):
                    plant = response(16, 2, liquid, aperture_mm*1e-3, thickness_um*1e-6, is_local, rf)
                    co_design.append(dict(
                        material=liquid.name, aperture_mm=aperture_mm, thickness_um=thickness_um,
                        local_launch=is_local, existing_RF=bool(np.isfinite(rf)),
                        mode_count_at_duty_and_photon_floor=int(plant["passed"].sum()),
                        max_photons_per_bin=float(plant["photon_count"].max()),
                        min_photons_per_bin=float(plant["photon_count"].min()),
                        aperture_access_us_range=_range(1e6*plant["aperture_access_s"]),
                    ))

    data = {
        "model": {
            "scope": "532 nm perfectly collimated uniformly illuminated bench bound, centered ideal eye, infinity focus, no residual power or aberrations from the ordinary lens. Positive acoustic grating momentum defines the desired order.",
            "illumination_W_m2": PUMP_W_M2, "wavelength_nm": WAVE*1e9,
            "open_liquid_thickness_um": THICKNESS_M*1e6, "illuminated_square_mm": APERTURE_M*1e3,
            "retinal_pupil_diameter_mm": 2*PUPIL*1e3, "eye_relief_mm": RELIEF*1e3,
            "assumed_launch_pressure_kPa_peak": LAUNCH_PRESSURE_PA/1e3,
            "frame_rate_hz": FPS, "field_degrees_per_axis": FOV_DEG,
            "model_inputs": [
                "Shear-only attenuation of a bulk longitudinal wave with constant low-frequency Newtonian viscosity. Acoustic bulk viscosity, wall losses, and measured dispersion at high frequencies are absent.",
                "Acoustic boundary coupling is unmeasured. The rim model assumes ideal launch at the lens edge. The local RF bound places the pressure source beside the pupil footprint and makes RF carriers freely available.",
                "The exposed thin film is approximated as a weak scalar phase screen. Finite film thickness contributes a longitudinal optical phase mismatch. This is a redirected uniform field, not spontaneous emission.",
                "First diffraction orders use the exact Fourier transform of a finite exponentially damped aperture in the single-axis check. The 2D sweep approximates damped x/y diffraction by width matched rectangular apertures with exact attenuation energy and matching on-peak intensity.",
                "Centered capture uses a square inscribed in a 3 mm pupil and clips the shifted optical footprint. The two first orders receive the more favorable launch distance. This favors brightness and retains exact conjugate symmetry in the modeled pupil.",
                "The rendered maps count both first orders. The undiffracted DC beam, ambient light and higher orders are omitted from the image. Real contrast is lower without order rejection. Uniform illumination coherence, pupil refraction and eye movement are unverified in the coating geometry.",
                "Frequency changes blank the transition for one acoustic aperture transit. Fixed propagation latency is scheduled ahead. A full change of acoustic wavevector direction would require separate broadband transducer development.",
            ],
            "assumed_signal_floor_photons_per_bin_per_frame": PHOTONS_PER_BIN_FLOOR,
            "frequency_source": ACOUSTIC_REFERENCE, "glycerol_index_source": INDEX_REFERENCE,
            "controlled_samples_are_signed_angle_bins": True,
            "photon_floor_scope": "signal-only screening threshold. Background shot noise, lens flare and retinal sensitivity are not measured.",
            "angular_rank_scope": "SVD after a per-command desired-bin signal and diffraction-width screen. Threshold is the larger of 100 pupil photons and 1% of the peak singular value. Conjugate orders are included and can delete image modes.",
            "duty_and_exposure_scope": "One slot per requested pixel and a static image repeated at 60 Hz. Mean exposure integrates one full periodic frame. Exposure phase extrema use a rectangular pulse and arbitrary exposure phase.",
            "glycerol_phase_modulation_at_launch_radians": phi,
            "glycerol_plane_wave_acoustic_launch_mW_for_h_by_W": float(
                1e3 * THICKNESS_M * APERTURE_M * LAUNCH_PRESSURE_PA**2 / (2*GLYCEROL.density*GLYCEROL.sound_speed)),
        },
        "candidates": [
            {**asdict(liquid), "dn_dp_per_Pa_from_Lorentz_Lorenz": liquid.pressure_optic_coefficient,
             "modeled_free_surface_rigid_substrate_cutoff_MHz": liquid.sound_speed/(4*THICKNESS_M)/1e6,
             "capillary_wave_diagnostic": _capillary(liquid, 7.5)}
            for liquid in (GLYCEROL, WATER)
        ],
        "existing_glycerol_rf_single_axis": {
            "frequency_hz": hardware_bandwidth, "deflection_deg": rf_angle_deg,
            "first_order_fwhm_deg_across_full_3mm_illuminated_patch": float(
                np.rad2deg(.885893 * WAVE / APERTURE_M)),
            "first_order_fraction_at_existing_tone": low_total,
            "first_order_fraction_at_target_edge": edge_total,
            "acoustic_carrier_MHz_at_7p5_deg": float(edge_frequency/1e6),
            "pressure_efold_um_at_7p5_deg": float(1e6/edge_k.imag),
            "parameters_are_bulk_extrapolations": True,
        },
        "acoustic_free_surface_cutoff_scope": "Inviscid ideal rigid glass and pressure-release air guide across the film. The lowest transverse acoustic mode has a quarter-wave cutoff. Real substrate-guided waves and mobile contact-line conditions require a separate measurement.",
        "existing_board_budgets": _board_table(),
        "lc_experimental_comparator": {
            "mechanism": "Band-edge chiral nematic laser, external pulse pump, tunable LC phase shifters, fixed polarization gratings",
            "demonstrated_steered_positions": 4, "observed_transition_s": .170,
            "emission_nm": 605.1, "points_per_second_at_observed_transition": 1/.170,
            "samples_per_60_Hz_frame_at_observed_transition": 1/(FPS*.170),
            "scope": "Primary experimental comparator with grating and cells. It supplies no open-film scan rate or continuous two-dimensional steering.",
            "source": "https://doi.org/10.1016/j.optlastec.2022.108623",
        },
        "acoustic_bench_comparator": {
            "mechanism": "Ultrasound phased array in a water cavity reshapes a collimated input with acoustic waves",
            "scope": "Independent primary experiment with cavity and transducer conditions. Those conditions differ from an exposed film.",
            "source": "https://doi.org/10.1364/OE.23.000026",
        },
        "scenarios": report, "co_design_sweep": co_design,
    }
    output.joinpath("scan-summary.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    _diagram(output, "rim", "Rim-launched bulk acousto-optic scan",
             (("Frame driver", "Program carrier and dwell"), ("Viscous liquid", "Rim wave decays across lens"),
              ("Optical phase grating", "Uniform collimated excitation"), ("Pupil camera", "Resolve both first orders")),
             "Bench geometry uses an exposed 8 µm glycerol coating on an ordinary lens.")
    _diagram(output, "local-bound", "Local-pressure scan comparison",
             (("RF carrier", "Frequency sets momentum"), ("Local acoustic field", "Idealized pressure launch"),
              ("Uniform optical field", "Lobe set by liquid aperture"), ("60 Hz exposure", "Integrate settled dwell")),
             "The local RF launch is a mechanism bound and requires a transducer geometry beyond the current frame.")
    _diagram(output, "capillary", "Free-surface capillary steering screen",
             (("Rim perturbation", "Select frequency and direction"), ("Exposed interface", "Surface tension and viscosity"),
              ("Height modulation", "Proposed optical phase shift"), ("Pupil camera", "Probe angular separation")),
             "The bulk viscosity and surface tension predict strong damping at optically useful capillary wavelengths.")
    _diagram(output, "lc-comparator", "Published chiral nematic laser steering",
             (("Pulsed pump", "Uniform illumination in test"), ("LC band-edge laser", "Circularly polarized output"),
              ("LC cells and gratings", "Select one of four positions"), ("Camera", "170 ms measured transition")),
             "The published setup uses fixed gratings and LC cells.")
    return data
