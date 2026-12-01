"""Finite-difference optical controllability, frame integration and rank bounds."""
import numpy as np
from scipy.fft import dctn, idctn
from scipy.linalg import svdvals

from .hardware import FPS, TONES
from .plant import rms

TARGETS = (16, 64, 256, 1024, 4096)
# Absolute optical gain relative to generated film power in Euclidean image
# coordinates, with common per-mode probe amplitude and normalized drive energy.
PROBE = .14
NOISE = 3e-5


def measure(matrix, absolute_noise=NOISE, probe=PROBE):
    s = svdvals(matrix)
    peak = float(s[0])
    threshold = max(.01*peak, 5*absolute_noise/probe, 1e-13)
    active = s[s >= threshold]
    return dict(rank_1pct=int(np.sum(s >= max(.01*peak, 1e-13))),
                effective_rank=len(active), cutoff=threshold,
                condition=float(peak/active[-1]) if len(active) else None,
                smallest_retained_probe_snr=float(active[-1]*probe/absolute_noise) if len(active) else None,
                singular_values=s.tolist())


def schedule(plant, slots, multiplex=True):
    tone = np.arange(plant.bias.size).reshape(plant.shape)
    if not multiplex:
        return [plant.bias]*slots
    return [plant.bias*np.exp(2j*np.pi*k*(1+tone%5)/slots) for k in range(slots)]


def lifted(plant, slots=8, drift=0., nonlinear=True, multiplex=True, substeps=16, beats=True):
    """Tangent propagation through RF ring-up, relaxation and frame exposure."""
    nominal = schedule(plant,slots,multiplex)
    dt = 1/(FPS*slots*substeps)
    decay = np.exp(-dt/plant.tau)[:,None]
    mean = -np.expm1(-dt/plant.tau)[:,None]*plant.tau[:,None]/dt
    half = np.exp(-dt/2*plant.pole(drift))
    response = plant.response(drift)
    optical = plant.optical_map(drift=drift)
    compact = np.linalg.qr(optical, mode='r')
    ports, tones = plant.shape
    inputs = 2*ports*tones
    power = np.zeros((plant.film.domains,slots*inputs))
    frame = np.zeros_like(power)
    blocks = []
    # q slot-to-current response is separable in port and tone. Keep the
    # RF derivative in slot/tone space, then expand the electrode coupling.
    filters = np.zeros((plant.film.domains,tones,slots),complex)
    rf = (plant.coupling @ plant.bias)*response
    for k,bias in enumerate(nominal):
        steady = (plant.coupling @ bias)*response
        total = np.zeros_like(power)
        for sample in range(substeps):
            mid = half*rf + (1-half)*steady
            rf = half**2*rf + (1-half**2)*steady
            grad = filters * half[:,:,None]
            grad[:,:,k] += (1-half)*response
            filters *= (half**2)[:,:,None]
            filters[:,:,k] += (1-half**2)*response
            phase = np.exp(2j*np.pi*TONES*(k*substeps+sample+.5)*dt)
            if beats:
                field_sum = mid @ phase
                energy = plant.energy_gain*abs(field_sum)**2
                field_slope = np.conjugate(field_sum)[:,None]*phase
            else:
                energy = plant.energy_gain*(abs(mid)**2).sum(1)
                field_slope = np.conjugate(mid)
            _, derivative = plant.orient(energy,nonlinear)
            factor = 2*plant.energy_gain*derivative[:,None,None]*field_slope[:,:,None]*grad
            field = (plant.coupling[:,None,:,None]*factor.transpose(0,2,1)[:,:,None,:]).reshape(
                plant.film.domains,slots,-1)
            matrix = np.concatenate([field.real,-field.imag],axis=2).reshape(power.shape)
            jac = plant.mix @ matrix
            total += (mean*power + (1-mean)*jac)/substeps
            power = decay*power+(1-decay)*jac
        frame += total/slots
        blocks.append(compact @ total)
    return (np.sqrt(slots)*optical @ frame, np.sqrt(slots)*optical @ power,
            np.concatenate(blocks,axis=0)/np.sqrt(slots))

def rank_trial(plant, nonlinear=True, noise=NOISE):
    a, endpoint, stack = lifted(plant, nonlinear=nonlinear)
    b, _, _ = lifted(plant, drift=plant.film.drift, nonlinear=nonlinear)
    static, _, _ = lifted(plant, slots=1, nonlinear=nonlinear, multiplex=False, substeps=128)
    averaged, _, _ = lifted(plant, nonlinear=nonlinear,beats=False)
    steady = plant.optical_map() @ plant.jacobian(plant.bias, nonlinear=nonlinear)
    reference = measure(a, noise)
    singular = np.array(reference['singular_values'])
    drift_bound = svdvals(a-b)[0]
    # Weyl's inequality gives a conservative gain certificate at this drift
    # level using the calibrated basis. A fresh basis can have a larger rank.
    certified = int(np.sum(singular - drift_bound >= reference['cutoff']))
    # SVD of the time stack is a diagnostic for a high-speed gated detector.
    gates = measure(stack, noise)
    frequency = {}
    for hz in (0, 15, 30, 60, 120, 240):
        frequency[str(hz)] = measure(plant.optical_map() @ plant.modulation_jacobian(hz,nonlinear), noise)['effective_rank']
    # Repeat with a perturbed pupil that changes capture and the finite-distance map.
    offset = plant.optical_map((.001, 0), plant.film.drift)
    return dict(steady=measure(steady,noise), hold_exposure=measure(static,noise),
                multiplex_exposure=reference, carrier_averaged_exposure=measure(averaged,noise), endpoint=measure(endpoint,noise),
                gated_detector=gates, recalibrated_drift=measure(b,noise),
                uncalibrated_rank_certificate=certified, perturbation_norm=float(drift_bound),
                shifted_steady_rank=measure(offset @ plant.jacobian(plant.bias, plant.film.drift,
                                                                   nonlinear), noise)['effective_rank'],
                modulation_rank_by_hz=frequency,
                relaxation_ms=[1000*float(np.min(plant.tau)),1000*float(np.max(plant.tau))])


def ideal_singular(side, fov, sigma_deg):
    """Perfect independent drive, reflective-edge angular diffusion and equal flux."""
    gain = np.exp(-2*(side*sigma_deg/fov)**2*np.sin(
        np.pi*np.arange(side)/(2*side))**2)
    return np.sort(np.outer(gain,gain).ravel()/side**2)[::-1]


def ideal_blur(image, sigma_deg, fov):
    side = image.shape[0]
    gain = np.exp(-2*(side*sigma_deg/fov)**2*np.sin(
        np.pi*np.arange(side)/(2*side))**2)
    return idctn(dctn(image,norm='ortho')*np.outer(gain,gain), norm='ortho')


def target_sweep(ranks):
    rows = []
    for count in TARGETS:
        side = int(np.sqrt(count))
        spectrum = ideal_singular(side, 15., .016)
        scale = max(spectrum[0]*.01, 5*NOISE/PROBE)
        rows.append(dict(target_modes=count, image_grid=[side, side],
            achieved_by={name: values['multiplex_exposure']['effective_rank'] >= count
                         for name, values in ranks.items()},
            ideal_calibration_condition=float(spectrum[0]/spectrum[-1]),
            ideal_effective_rank_at_same_probe_and_noise=int(np.sum(spectrum >= scale)),
            ideal_smallest_mode_probe_snr=float(spectrum[-1]*PROBE/NOISE),
            independent_values_per_s=FPS*count, raw_16_bit_Mbps=16*FPS*count/1e6,
            minimum_single_beam_cadence_Hz=FPS*count,
            single_beam_1pct_settling_tau_us=1e6/(FPS*count*np.log(100)),
            angular_bin_degrees=15./side))
    return rows


def convergence(plant):
    a, _, _ = lifted(plant, substeps=8)
    b, _, _ = lifted(plant, substeps=16)
    finer, _, _ = lifted(plant, substeps=32)
    c, _, _ = lifted(plant, slots=1, multiplex=False, substeps=128)
    d, _, _ = lifted(plant, slots=8, multiplex=False, substeps=16)
    d_hold = d.reshape(len(d),8,-1).sum(1)/np.sqrt(8)
    inputs = plant.bias.size
    offset = np.zeros_like(plant.bias)
    offset.flat[0] = 1j
    rf0 = (plant.coupling @ plant.bias)*plant.response()
    x0 = plant.excitation(plant.bias)
    def exposure(change):
        x, rf = x0.copy(), rf0.copy()
        output = np.zeros(plant.n**2)
        for k,u in enumerate(schedule(plant,8)):
            x, mean, rf = plant.evolve(x,u+(change*offset if k==0 else 0),1/480,rf=rf,substeps=16,time=k/480)
            output += plant.optical_map() @ mean / 8
        return output
    fd = (exposure(1e-5)-exposure(-1e-5))/2e-5*np.sqrt(8)
    return dict(tangent_fd_relative_rms=rms(fd-b[:,inputs])/max(rms(fd),1e-15),
                exposure_grid_relative_rms_8_to_16=rms(a-b)/rms(b),
                exposure_grid_relative_rms_16_to_32=rms(b-finer)/rms(finer),
                held_exposure_relative_rms=rms(c-d_hold)/rms(c),
                ranks_at_8_16_32=[measure(m)['effective_rank'] for m in (a,b,finer)])
