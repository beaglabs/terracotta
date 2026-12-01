"""Uniform-illumination diffraction and frame-to-retina transfer for liquid textures."""
from dataclasses import asdict

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import lsq_linear

from ..control.hardware import BOARDS, FPS, TONES, Exciter, project
from ..control.rank import NOISE, PROBE
from ..modes import PUPIL, RELIEF, rim_field, target
from .material import (EPSILON_0, MU_0, MATERIALS, composition_fraction, evolve,
                       local_dynamics, morphology)

FOV = np.deg2rad(15.)
RENDER_SIDE = 64
SIDES = (4, 8, 16, 32, 64)
PROBE_W_M2 = 15.
LENS_RADIUS_M = .024
ACTUATED_RADIUS_M = .00495
WAVELENGTHS_NM = (480, 532, 620)
BANDWIDTH_HZ = (0, 1, 10, 30, 60, 120, 240, 480)
SITES = np.array([(x, y) for y in (-.0033, 0., .0033) for x in (-.0033, 0., .0033)])


def angular_bins(x_angle, y_angle, accepts, intensity, side):
    """Integrate signed power contributions, retaining pupil and field losses."""
    ix = np.floor((x_angle/FOV+.5)*side).astype(int)
    iy = np.floor((y_angle/FOV+.5)*side).astype(int)
    use = accepts & (ix >= 0) & (ix < side) & (iy >= 0) & (iy < side)
    return np.bincount((iy*side+ix)[use], weights=intensity[use],
                       minlength=side*side).reshape(side, side)


def timing_weights(tau, slots):
    """Exposure weights for disjoint held slots and an initially unperturbed state."""
    start = np.arange(slots) / (FPS*slots)
    end = start + 1/(FPS*slots)
    weights = 1/slots - FPS*tau*(np.exp((end-1/FPS)/tau)-np.exp((start-1/FPS)/tau))
    return float(weights.sum()), weights


def thin_screen(texture, card, film_um, wavelength_nm, order):
    """Two Jones components after a depth-averaged, lossless transmissive layer."""
    phase_scale = 2*np.pi*film_um/(wavelength_nm*.001)
    c = composition_fraction(texture, card)
    phase = np.exp(1j*phase_scale*card.index_step*(c-c.mean()))
    strength = np.abs(order)
    retardance = .5*phase_scale*card.birefringence*c*strength
    anisotropy = 1j*np.sin(retardance)/np.maximum(strength, 1e-12)
    return phase[None]*np.stack([np.cos(retardance)+anisotropy*order.real,
                                anisotropy*order.imag])


def spectrum(transmission):
    # Removing only the spatially uniform complex component isolates diffraction
    # from transparent zero order. The regular incident pump would also have glare.
    transmission = transmission - transmission.mean(axis=(-2, -1), keepdims=True)
    side = 3*transmission.shape[-1]
    return np.fft.fftshift(np.fft.fft2(transmission, s=(side, side), axes=(-2, -1)),
                           axes=(-2, -1))/(side*transmission.shape[-1])


def geometry(texture, wavelength, position, pupil_xy):
    padded = 3*len(texture.order)
    frequency = np.fft.fftshift(np.fft.fftfreq(padded, texture.cell_um*1e-6))
    kx, ky = np.meshgrid(frequency*wavelength*1e-9, frequency*wavelength*1e-9)
    kz2 = 1-kx*kx-ky*ky
    kz = np.sqrt(np.maximum(kz2, 1e-12))
    tx, ty = kx/kz, ky/kz
    z = RELIEF + np.dot(position, position)/.16
    pupil = (position[0]+z*tx-pupil_xy[0])**2+(position[1]+z*ty-pupil_xy[1])**2
    return np.arctan(tx), np.arctan(ty), (pupil <= PUPIL**2) & (kz2 > 0), kz2 > 0


def delivered_drive(board, drive_limit_v):
    """Convert signed pilots to physical drive after crest backoff and DAC quantization."""
    angles = 2*np.pi*np.arange(board.ports)/board.ports
    bias = project(.7*np.cos(angles-.35))
    eye = np.eye(board.ports)
    rng = np.random.default_rng(72)
    delivered = []
    for vector in [bias, *(bias+PROBE*eye), *(bias-PROBE*eye)]:
        commands = np.zeros((board.ports, len(TONES)), complex)
        commands[:, 0] = project(vector)
        # All pilots share the same tick and use realistic jitter at the DAC.
        carrier, _ = Exciter(board).emit(commands, 1/480, rng)
        delivered.append(carrier[:, 0].real*drive_limit_v/np.sqrt(len(TONES)))
    return delivered[0], (np.array(delivered[1:board.ports+1])
                          - np.array(delivered[board.ports+1:]))/(2*PROBE)


def order_response(texture, card, film_um, position, board, delivered):
    stiffness, tau, thermal = local_dynamics(texture, card, film_um)
    if card.excitation == "electric":
        # Clear-film electrostatic upper case. Ionic screening can lower the
        # internal field and has to be measured at the actual carrier frequency.
        field = rim_field(position[None], board.ports)[0]
        material_scale = .5*EPSILON_0*card.anisotropy  # RMS-squared for AC peak fields.
    else:
        # Two ideal orthogonal uniform lab coil fields, 0.5 mT at full scale.
        # This is a hardware sensitivity scenario for a removable coil, and
        # excludes coil heating, inductive settling and RF magnetic losses.
        field = np.zeros((2, board.ports))
        field[0, 0] = field[1, 1] = .0005/20
        material_scale = .5*card.anisotropy/MU_0
    bias, changes = delivered
    base = field @ bias
    delta = changes @ field.T
    e0 = complex(*base)
    de = delta[:, 0]+1j*delta[:, 1]
    q = texture.order
    orientation = np.exp(1j*np.angle(q))
    torque = material_scale/stiffness * (e0**2*orientation.conj()).imag
    q_biased = q*np.exp(1j*np.clip(torque, -.5, .5))
    orientation = np.exp(1j*np.angle(q_biased))
    forcing = 2*material_scale*(e0*de[:, None, None])*orientation.conj()/stiffness
    rotation = 1j*q_biased*forcing.imag
    if card.name == "graphene-oxide":
        # Include small director-order amplitude response as a Kerr sensitivity.
        rotation += .25*orientation*forcing.real
    return q_biased, rotation, tau, thermal, float(np.linalg.norm(base))


def rebin(matrix, side):
    ratio = RENDER_SIDE//side
    matrix = matrix.reshape(side, ratio, side, ratio, -1).sum(axis=(1, 3))
    return matrix.reshape(side*side, -1)


def rank(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = max(.01*singular[0], 5*NOISE/PROBE)
    return dict(rank=int(np.count_nonzero(singular >= threshold)),
                relative_rank=int(np.count_nonzero(singular >= .01*singular[0])) if singular[0] > 0 else 0,
                singular_values=singular.tolist(), threshold=threshold)


def cross_talk(rows):
    norms = np.linalg.norm(rows, axis=1)
    normalized = rows[norms > 1e-25] / norms[norms > 1e-25, None]
    if len(normalized) < 2:
        return None
    angles = abs(normalized @ normalized.T)
    return float(np.max(angles[np.triu_indices(len(angles), 1)]))


def reconstruction(matrix, baseline, side):
    desired = target(side).reshape(side, side)
    if np.unique(desired).size == 1:
        desired = ((np.indices((side, side)).sum(axis=0) % 2) == 0).astype(float)
    desired = desired.ravel()
    # Try at least one five-noise target step, with the same pilot convention.
    ideal = (desired-desired.mean())*max(5*NOISE, baseline.sum()/(side*side)*.25)
    gain = max(np.linalg.norm(matrix, 2), 5*NOISE)
    fit = lsq_linear(matrix/gain, ideal/gain, bounds=(-PROBE, PROBE), lsmr_tol="auto")
    command = project(fit.x, PROBE)
    signed = matrix @ command
    image = np.maximum(0., baseline+signed)
    output = dict(rmse_relative_to_target=float(np.linalg.norm(signed-ideal)/np.linalg.norm(ideal)),
                  contrast_signal=float(signed[desired>0].mean()-signed[desired==0].mean()),
                  maximum_pixel_increment=float(abs(signed).max()),
                  brightness_pupil_w=float(image.sum()*PROBE_W_M2*np.pi*ACTUATED_RADIUS_M**2))
    return command, desired.reshape(side, side), image.reshape(side, side), signed.reshape(side, side), output


def evaluate(card, textures, thickness, board, drive_v=20., pupil_xy=(0., 0.), full=True):
    delivered = delivered_drive(board, drive_v)
    steady = np.zeros((3, RENDER_SIDE, RENDER_SIDE))
    grouping_count = 6
    static = np.zeros((RENDER_SIDE, RENDER_SIDE, board.ports))
    held = np.zeros_like(static)
    sequential = np.zeros((RENDER_SIDE, RENDER_SIDE, 8*board.ports))
    bandwidth = np.zeros((len(BANDWIDTH_HZ), *static.shape), complex)
    tau_ranges = []
    thermal_ranges = []
    field = []
    domain_rows = []
    off_axis_power = np.zeros(3)
    rejected_zero_order = np.zeros(3)
    # Nine angular acceptance quadrature sites sample a central patch. Coherent
    # diffraction is computed within a microscopic tile, summed incoherently across
    # quadrature sites. The integration never redirects light into the pupil.
    spectra = {}
    for site_idx, site in enumerate(SITES):
        texture = textures[site_idx % len(textures)]
        q, delta, time, thermal, field_strength = order_response(
            texture, card, thickness, site, board, delivered)
        field.append(field_strength)
        unique_tau = np.geomspace(time.min()*.99, time.max()*1.01, grouping_count+1)
        if site_idx == 0:
            for domain in morphology(texture, card, thickness):
                ix, iy = (np.round(np.array(domain["centroid_xy_um"])/texture.cell_um)
                          .astype(int) % len(q))
                domain_rows.append(abs(delta[:, iy, ix]))
        if not tau_ranges:
            tau_ranges = np.sqrt(unique_tau[:-1]*unique_tau[1:]).tolist()
            thermal_ranges = (np.rad2deg(np.percentile(thermal, [10, 50, 90]))).tolist()
        for wave_idx, wave in enumerate(WAVELENGTHS_NM):
            if not full and wave != 532:
                continue
            base = thin_screen(texture, card, thickness, wave, q)
            amplitude = spectrum(base)
            x, y, accepts, propagates = geometry(texture, wave, site, pupil_xy)
            power = (abs(amplitude)**2).sum(axis=0)
            if site_idx == 4:
                spectra[wave] = power
            steady[wave_idx] += angular_bins(x, y, accepts, power, RENDER_SIDE)/len(SITES)
            off_axis_power[wave_idx] += float(power[propagates].sum())/len(SITES)
            rejected_zero_order[wave_idx] += float((abs(base.mean(axis=(-2, -1)))**2).sum())/len(SITES)
            if wave != 532:
                continue
            for low, high in zip(unique_tau[:-1], unique_tau[1:]):
                region = (time >= low) & (time < high)
                if not np.any(region):
                    continue
                tau = float(np.sqrt(low*high))
                held_weight, slot_weights = timing_weights(tau, 8)
                modulation = 1/(1+2j*np.pi*np.asarray(BANDWIDTH_HZ)[:, None, None]*tau)
                for port, change in enumerate(delta):
                    direction = change*region
                    scale = abs(direction).max()
                    if scale == 0:
                        continue
                    perturb_order = 1e-4*direction/scale
                    plus = thin_screen(texture, card, thickness, wave, q+perturb_order)
                    minus = thin_screen(texture, card, thickness, wave, q-perturb_order)
                    derivative = spectrum((plus-minus)*(scale/2e-4))
                    perturbation = 2*(amplitude.conj()*derivative).real.sum(axis=0)
                    entry = angular_bins(x, y, accepts, perturbation, RENDER_SIDE)/len(SITES)
                    static[:, :, port] += entry
                    held[:, :, port] += held_weight*entry
                    sequential[:, :, port::board.ports] += entry[:, :, None]*slot_weights
                    bandwidth[:, :, :, port] += entry[None]*modulation
    metrics = dict(material=asdict(card), drive_v=drive_v, board=board.name, film_um=thickness,
                   field_peak_at_sites=field, field_unit="V/m" if card.excitation == "electric" else "T",
                   effective_coil_channels=2 if card.excitation == "magnetic" else None,
                   pilot_probe=PROBE, assumed_per_bin_noise=NOISE, wavelengths_nm=WAVELENGTHS_NM,
                   off_axis_propagating_fraction=off_axis_power.tolist(),
                   rejected_zero_order_fraction=rejected_zero_order.tolist(),
                   captured_fraction=steady.sum(axis=(1, 2)).tolist(),
                   relaxation_seconds_group_centers_first_site=tau_ranges,
                   thermal_director_rms_deg_p10_p50_p90_first_site=thermal_ranges,
                   domain_control_max_absolute_cosine=cross_talk(np.asarray(domain_rows)) if domain_rows else None)
    return metrics, dict(steady=steady, static=static, held=held, sequential=sequential,
                         bandwidth=bandwidth, pupil_xy_m=np.asarray(pupil_xy), dac_bias_v=delivered[0],
                         dac_pilot_response_v=delivered[1], spectra=spectra)


def run_distributed(output):
    import json
    import matplotlib.pyplot as plt

    board = BOARDS[1]
    results = {}
    for card in MATERIALS:
        print(f"Distributed material {card.name}", flush=True)
        repeats = [evolve(card, seed, steps=900) for seed in (31, 53, 79)]
        wiped = [evolve(card, seed, steps=900, shear=True) for seed in (131, 153, 179)]
        stats, data = evaluate(card, repeats, 8, board)
        wipe_stats, wipe_data = evaluate(card, wiped, 8, board, full=False)
        _, shifted_data = evaluate(card, repeats, 8, board, pupil_xy=(.0015, 0), full=False)
        stats["morphology"] = [[morphology(t, card, 8) for t in batch] for batch in (repeats, wiped)]
        stats["history"] = [[t.history for t in batch] for batch in (repeats, wiped)]
        stats["co_optimization"] = []
        for thickness, alternative_board, volts in [(4, board, 20), (8, board, 20), (12, board, 20),
                                                    (8, BOARDS[0], 20), (8, board, 10)]:
            if (thickness, alternative_board, volts) == (8, board, 20):
                candidate, transfer = stats, data
            else:
                candidate, transfer = evaluate(card, repeats, thickness, alternative_board, volts, full=False)
            norms = rank(rebin(transfer["held"], 16))
            stats["co_optimization"].append(dict(film_um=thickness, board=alternative_board.name,
               drive_v=volts, screened_rank=norms["rank"], peak_singular=norms["singular_values"][0],
               scattering_fraction=candidate["off_axis_propagating_fraction"][1],
               modulated_flux_per_scattered_fraction=norms["singular_values"][0]/
                 max(candidate["off_axis_propagating_fraction"][1], 1e-30)))
        stats["targets"] = []
        figure, axes = plt.subplots(1, 4, figsize=(13, 3.3), layout="constrained")
        axes[0].imshow(repeats[-1].composition, cmap="cividis")
        axes[0].set_title("Emergent composition")
        axes[1].imshow(.5*np.angle(repeats[-1].order), cmap="twilight")
        axes[1].set_title("Director angle")
        axes[2].imshow(np.log10(np.maximum(data["steady"][1], 1e-12)), origin="lower",
                       extent=(-7.5, 7.5, -7.5, 7.5), cmap="magma")
        axes[2].set_title("Pupil-angle power (log)")
        axes[2].set_xlabel("Degrees")
        mats = {}
        for side in SIDES:
            held = rebin(data["held"], side)
            static = rebin(data["static"], side)
            lifted = rebin(data["sequential"], side)*np.sqrt(8)
            after = rebin(wipe_data["held"], side)
            shifted = rebin(shifted_data["held"], side)
            base = rebin(data["steady"][1], side).ravel()
            command, desired, actual, differential, fit = reconstruction(held, base, side)
            frozen_delta = after @ command
            shifted_delta = shifted @ command
            floor = rank(held)["threshold"]
            drift = np.linalg.norm(after-held, 2)
            small_signal = [rank(rebin(matrix, side)) for matrix in data["bandwidth"]]
            held_rank = rank(held)
            usable = bool(held_rank["rank"] >= side*side and fit["rmse_relative_to_target"] <= .3
                          and small_signal[BANDWIDTH_HZ.index(30)]["rank"] >= side*side)
            stats["targets"].append(dict(
                side=side, angular_modes=side*side, usable_image=usable,
                static=rank(static), held=held_rank, sequential_equal_rms=rank(lifted),
                after_rewipe=rank(after), shifted_pupil=rank(shifted),
                after_rewipe_guaranteed_rank=int(sum(s >= floor+drift for s in held_rank["singular_values"])),
                bandwidth_hz=dict(zip(BANDWIDTH_HZ, small_signal)), reconstruction=fit,
                angular_pilot_max_absolute_cosine=cross_talk(held.T),
                frozen_rewipe_differential_change_l2=float(np.linalg.norm(frozen_delta-differential.ravel())),
                frozen_shift_differential_change_l2=float(np.linalg.norm(shifted_delta-differential.ravel()))))
            prefix = f"side_{side}_"
            mats.update({prefix+key: matrix for key, matrix in dict(held=held, static=static,
                        sequential_equal_rms=lifted, rewipe=after, shifted=shifted, target=desired,
                        reconstructed=actual, differential=differential,
                        rewipe_differential=frozen_delta.reshape(side, side),
                        shifted_differential=shifted_delta.reshape(side, side)).items()})
            if side == 16:
                limit = max(5*NOISE, np.max(abs(differential)))
                axes[3].imshow(differential, cmap="coolwarm", origin="lower", vmin=-limit, vmax=limit)
                axes[3].set_title("16 × 16 retinal modulation")
        for ax in (axes[0], axes[1], axes[3]):
            ax.set_xticks([])
            ax.set_yticks([])
        figure.savefig(output/f"{card.name}.png", dpi=145)
        plt.close(figure)
        spectra_to_save = {f"angular_spectrum_{wave}_nm": array for wave, array in data.pop("spectra").items()}
        np.savez_compressed(output/f"{card.name}.npz", **mats, **data, **spectra_to_save,
                            composition=np.stack([t.composition for t in repeats+wiped]),
                            order=np.stack([t.order for t in repeats+wiped]))
        results[card.name] = stats
    (output/"distributed.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    return results
