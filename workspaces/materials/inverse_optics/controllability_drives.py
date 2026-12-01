"""Fourier response of physical rim ports and remote electric forcing bounds."""

from itertools import combinations
from pathlib import Path
import json

import numpy as np
from scipy.constants import epsilon_0, Boltzmann

from .acoustic_cells import CR, solve_cell

HERE = Path(__file__).resolve().parent
INCIDENCE = np.sin(np.deg2rad(15))
PORT_ANGLES = np.array([-34.0, -12.0, 12.0, 34.0, 146.0, 168.0, 192.0, 214.0])
DIRECTIONS = np.stack(
    [np.cos(np.deg2rad(PORT_ANGLES)), np.sin(np.deg2rad(PORT_ANGLES))], axis=-1
)
PAIRS = np.array(list(combinations(range(8), 2)))
DIFFERENCES = DIRECTIONS[PAIRS[:, 0]] - DIRECTIONS[PAIRS[:, 1]]
OPT_RF = np.array([0.40e9, 1.20e9])
GLASS_RADIUS = 0.080
RIM_DISTANCE = 0.008
BEAM_SIGMA = 0.005
LAUNCH_WIDTH = 0.014
RF_POWER = 1.0
COUPLING = 0.10
DRY_ATTENUATION = 100.0
PHOTON_SCALE_W = 0.001 * 0.5


def beat_tones(targets, wave):
    """Optimize accessible carrier tone for each target using all actual port pairs."""
    want = np.stack(
        [
            INCIDENCE - np.sin(np.deg2rad(targets[:, 0])),
            -np.sin(np.deg2rad(targets[:, 1])),
        ],
        axis=-1,
    ) * (2 * np.pi / wave)
    factor = (want @ DIFFERENCES.T) / np.sum(DIFFERENCES**2, axis=-1)
    tone = np.clip(factor * CR / (2 * np.pi), *OPT_RF)
    actual = tone[..., None] * (2 * np.pi / CR) * DIFFERENCES
    angles = to_angles(actual, wave)
    error = np.linalg.norm(angles - targets[:, None, :], axis=-1)
    return tone, angles, error


def to_angles(q, wave):
    u = np.array([INCIDENCE, 0.0]) - wave * q / (2 * np.pi)
    return np.rad2deg(np.arcsin(np.clip(u, -1, 1)))


def mobility(kh, k, viscosity):
    return (
        (np.sinh(2 * kh) - 2 * kh) / (np.cosh(2 * kh) + 2 * kh**2 + 1)
        if kh < 36
        else 1.0
    ) / (2 * viscosity * k)


def port_templates(x, y, k, alpha):
    """Finite-width Rayleigh beams on an 80 mm spherical local surface."""
    parallel = x[..., None] * DIRECTIONS[:, 0] + y[..., None] * DIRECTIONS[:, 1]
    across = -x[..., None] * DIRECTIONS[:, 1] + y[..., None] * DIRECTIONS[:, 0]
    arc = GLASS_RADIUS * np.arcsin(parallel / GLASS_RADIUS)
    launch = GLASS_RADIUS * np.arcsin(RIM_DISTANCE / GLASS_RADIUS)
    atten = -alpha * np.maximum(0, launch + arc)
    phase = k * (arc - parallel)
    return np.exp(atten - 0.5 * (across / BEAM_SIGMA) ** 2 + 1j * phase)


def cell(material, h, frequency, wave, outgoing, factors):
    visc, speed, bulk, wipe, photo, _ = factors
    rho = material["rho"]
    return solve_cell(
        2 * np.pi * frequency / CR,
        h * wipe,
        rho,
        material["nu_cSt"] * 1e-6 * rho * visc,
        material["gamma_mNm"] * 1e-3,
        speed,
        material["n"],
        bulk,
        photo,
        wave,
        np.arcsin(INCIDENCE),
        np.deg2rad(outgoing),
    )


def beat_scale(q, h, material, response, acoustic_omega, factors):
    """Equivalent OPD per port-voltage product under a coefficient-one beat."""
    visc, _, _, wipe, _, beta = factors
    rho = material["rho"]
    gamma = material["gamma_mNm"] * 1e-3
    transfer = (
        rho
        * abs(acoustic_omega * response["surface"]) ** 2
        * COUPLING
        * RF_POWER
        / (LAUNCH_WIDTH * response["flux"])
    )
    height = beta * transfer / (gamma * q * q)
    rate = (
        gamma
        * q
        * q
        * mobility(q * h * wipe, q, rho * material["nu_cSt"] * 1e-6 * visc)
    )
    return (material["n"] - 1) * height, 3 / rate


def electrical_bounds(peak, tensor_min):
    """Upper envelope for Laplace field, quadratic pressure and director torque.

    A source sheet is generous compared to strips over the perimeter. A
    homogeneous slab transfer cannot create a new lateral Fourier wavevector.
    """
    e = 3e6  # modeled rms field at source, freely scaled
    report = []
    for pitch in (1.45e-6, 2.1e-6, 4.05e-6):
        k = 2 * np.pi / pitch
        for gap in (0.5e-3, 50e-6, 1e-6, 0.1e-6):
            log10_penalty = -k * gap / np.log(10)
            decay = np.exp(-k * gap)
            for name, gamma, er, n, sigma in (
                ("5 cSt PDMS", 0.0197, 2.6, 1.396, 1e-12),
                ("propylene carbonate", 0.041, 64.4, 1.421, 1e-5),
                ("neat E7", 0.030, 19.1, 1.63, 1e-7),
            ):
                # The field product supplying K obeys |q1|+|q2|>=|K|;
                # all launch fields are bounded by the same magnitude e.
                stress = epsilon_0 * (er + 1) * e**2
                pressure = stress * decay
                restoring = gamma * k * k
                # Even with unrealistically good neutral constituent susceptibility.
                vol = 0.10
                molecule = 1e-27
                chi = epsilon_0 * er * molecule / (Boltzmann * 298)
                dep_fraction = vol * (1 - vol) * chi * e**2 * decay
                tau_diff = 1 / (1e-10 * k * k)
                # Upper transverse elastic cutoff; zero anchoring is favorable.
                director_den = 5.9e-12 * k * k
                torque = epsilon_0 * 14.1 * e**2
                theta = (
                    min(np.pi / 4, torque * decay / director_den)
                    if name == "neat E7"
                    else 0.0
                )
                required_tilt = peak / tensor_min
                report.append(
                    dict(
                        material=name,
                        period_um=pitch * 1e6,
                        gap_um=gap * 1e6,
                        log10_addressable_quadratic_amplitude_penalty=log10_penalty,
                        relief_nm=1e9 * pressure / restoring,
                        electrocapillary_OPD_nm=1e9 * pressure / restoring * (n - 1),
                        EHD_unpatterned_feedback_to_restoring=2
                        * stress
                        / (gap * restoring),
                        director_tilt_deg=np.rad2deg(theta),
                        director_OPD_nm=1e9 * theta * tensor_min,
                        charge_relaxation_s=epsilon_0 * er / sigma,
                        DEP_volume_fraction=dep_fraction,
                        DEP_OPD_nm_at_2um=1e9 * 2e-6 * 0.12 * dep_fraction,
                        neutral_diffusive_tau_ms=tau_diff * 1e3,
                        Joule_W_for_14x13mm_2um_uniform_field=sigma
                        * e**2
                        * 0.014
                        * 0.013
                        * 2e-6,
                        max_director_gap_um=max(
                            0.0,
                            np.log(torque / (director_den * required_tilt)) / k * 1e6,
                        )
                        if name == "neat E7"
                        else None,
                    )
                )
    return report


def liquids():
    return json.loads((HERE / "acoustic_liquids.json").read_text())


def biased_nematic(material, peak, target_angles):
    """Unknown acoustically induced director coefficient, bracketed conditionally.

    Model favorable linear shear alignment relative to 1 rad/rad of strain,
    including MHz/GHz director phase lag and depth loss. No new wavevector is
    added by the uniform bias.
    """
    h = 2e-6
    nematic = dict(rho=1050.0, nu_cSt=40.0, gamma_mNm=30.0, n=1.63)
    visc, speed, bulk, photo = 1.0, 1550.0, 1.0, 1.0
    q = np.array([INCIDENCE, 0.0]) - np.sin(np.deg2rad(target_angles[0]))
    k = 2 * np.pi * np.linalg.norm(q) / 530e-9
    f = CR * k / (2 * np.pi)
    c = cell(
        nematic, h, f, 530e-9, target_angles[0, 0], [visc, speed, bulk, 1.0, photo, 1.0]
    )
    omega = 2 * np.pi * f
    e7_gamma = 0.2326
    elastic = 5.9e-12
    elastic_den = elastic * k * k
    complex_torque_ratio = 1 / (1 + 1j * elastic_den / (omega * e7_gamma))
    depth = c["bulk_attenuation"] * h
    overlap = -np.expm1(-depth) / depth
    u0 = np.sqrt(COUPLING * RF_POWER / (LAUNCH_WIDTH * c["flux"]))
    local_u = u0 * np.exp(-(c["alpha"] + DRY_ATTENUATION) * RIM_DISTANCE)
    gain = 0.22 * h
    director = abs(complex_torque_ratio) * k * local_u * overlap
    baseline = (
        abs(
            c["relief"]
            + c["liquid_bulk"]
            + c["wet_interface"]
            + 0.2 * c["glass_strain"]
        )
        * local_u
    )
    opt = [
        dict(
            unknown_alignment_gain=ratio,
            director_OPD_nm=1e9 * gain * director * ratio,
            maximum_coherent_hybrid_OPD_nm=1e9 * (baseline + gain * director * ratio),
        )
        for ratio in (0.0, 1.0, 10.0)
    ]
    # The measured nematic off envelope at the benchmark grating K comes
    # from Frank/Leslie diffusion, under favorable zero surface anchoring.
    pole = e7_gamma / elastic_den
    return dict(
        identity="Neat E7: 51 wt% 5CB, 25 wt% 7CB, 16 wt% 8OCB, 8 wt% 5CT",
        reference_fluid=material["name"],
        RF_GHz=f * 1e-9,
        h_um=h * 1e6,
        modeled_GHz_input_assumptions=dict(nematic, longitudinal_speed=1550.0),
        low_frequency_director_tau_us=pole * 1e6,
        approximate_center_glass_displacement_nm=local_u * 1e9,
        attenuation_m_inv=c["alpha"],
        estimates=opt,
        required_director_gain_relative_to_reference=(peak - baseline)
        / max(gain * director, 1e-300),
        new_addressable_spatial_modes=0,
        coefficient_evidence="The acoustic flow-alignment gain is unknown in exposed E7 at GHz. The listed gain multipliers are sensitivity cases.",
    )


def optical_floor(index):
    """Incoherent normal-incidence interface transmission of smooth nonabsorbing film."""
    ns = np.array([1.0, index, 1.517, 1.0])
    reflectance = ((ns[1:] - ns[:-1]) / (ns[1:] + ns[:-1])) ** 2
    return float(1 / (1 + np.sum(reflectance / (1 - reflectance))))
