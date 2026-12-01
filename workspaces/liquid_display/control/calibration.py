"""Pilot identification and observability with camera versus sparse frame sensing."""
import numpy as np
from scipy.linalg import svdvals

from .controller import unpack
from .hardware import TONES, quantize
from .plant import rms
from .rank import NOISE, measure


def trial(plant, board, seed=31):
    rng = np.random.default_rng(seed)
    hold = max(.05, 5*max(float(plant.tau.max()),1/(np.pi*plant.film.width_hz)))
    baseline = plant.optical_map()
    jac = baseline @ plant.jacobian(plant.bias)
    count = 2*plant.bias.size
    amplitude = .14
    pilots = np.eye(count)*amplitude
    # After transients, frame-averaged order equals the cycle average of
    # its forcing under a first-order director. Include the electrical beats.
    time = (np.arange(64)+.5)/(64*480)
    phase = np.exp(2j*np.pi*time[:,None]*TONES)
    def exposure(u):
        rf = (plant.coupling @ u)*plant.response()
        forcing = plant.energy_gain*abs(rf @ phase.T)**2
        return plant.orient(forcing,True)[0].mean(1)

    diff = []
    for delta in pilots:
        fields = [exposure(plant.bias+sign*unpack(delta,plant.shape))
                  for sign in (1,-1)]
        observations = [quantize(baseline @ x+rng.normal(0,NOISE,plant.n**2),board.adc_bits)
                        for x in fields]
        diff.append((observations[0]-observations[1])/(2*amplitude))
    raw = np.column_stack(diff)
    # Scale the known physics Jacobian per state using pilot measurements.
    # A full resolution lookup is also reported to expose calibration noise.
    # Calibration uses a pupil-plane camera, separate from eight frame sensors.
    prior = .75*jac+.25*raw
    holdout = rng.normal(size=(20,count))
    holdout *= amplitude/np.linalg.norm(holdout,axis=1,keepdims=True)
    truth = baseline @ np.column_stack([
        exposure(plant.bias+unpack(v,plant.shape))-exposure(plant.bias)
        for v in holdout])
    sensor = plant.readout @ baseline
    a = np.exp(-1/480/plant.tau)
    O = np.concatenate([sensor*a**k for k in range(32)],axis=0)/np.sqrt(32)
    raw_singular = svdvals(O)
    return dict(camera_signed_pilots=2*count, pilot_hold_s=hold, full_camera_calibration_s=2*count*hold,
                sparse_observability_at_1pct=int(np.sum(raw_singular>=.01*raw_singular[0])),
                sparse_observability_at_noise=measure(O)['effective_rank'],
                sparse_sensors=plant.readout.shape[0], latent_states=plant.film.domains,
                raw_holdout_relative_error=rms(raw@holdout.T-truth)/rms(truth),
                model_regularized_holdout_relative_error=rms(prior@holdout.T-truth)/rms(truth),
                calibration_rhs_bytes=int(jac.nbytes),
                camera_columns_noise_only_sv_scale=float(NOISE*np.sqrt(count)/(amplitude*np.sqrt(2))))
