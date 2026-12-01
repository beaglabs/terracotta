"""Bounded inverse rendering, delayed optical feedback and reduced-order adaptation."""
from collections import deque

import numpy as np
from scipy.linalg import solve

from .hardware import FPS, Exciter, load_budget, project, quantize
from .plant import rms
from .rank import NOISE


def unpack(v, shape):
    real, imag = v.reshape(2, -1)
    return (real + 1j*imag).reshape(shape)


def pack(v):
    return np.concatenate([v.real.ravel(),v.imag.ravel()])


def glyph(n, t):
    if n == 4:
        return np.array([[1,0,0,1],[1,1,1,1],[1,0,0,1],[1,0,0,1]],float).ravel()
    x = (np.arange(n)+.5)/n*2-1
    x,y = np.meshgrid(x,x)
    x = x - .12*np.sin(2*np.pi*t*3)
    bars = (abs(abs(x)-.52) < .22) & (abs(y) < .68)
    cross = (abs(y) < .23) & (abs(x) < .70)
    ring = (np.hypot(x,y) > .45) & (np.hypot(x,y) < .80)
    return (bars|cross if t < .24 else ring).astype(float).ravel()


class EyeTracker:
    def __init__(self, period, rng):
        self.period = period
        self.rng = rng
        self.last = np.zeros(2)
        self.velocity = np.zeros(2)
        self.time = -period

    @staticmethod
    def true(t):
        return np.array([.00085*np.sin(2*np.pi*2*t), .00045*np.sin(2*np.pi*3*t)])

    def predict(self, t, lead):
        # Sensor has one acquisition-period delay. The renderer works on predicted eye.
        if t-self.time >= self.period-1e-9:
            reading = self.true(t-self.period) + self.rng.normal(0,.000035,2)
            self.velocity = .62*self.velocity + .38*(reading-self.last)/(t-self.time)
            self.last, self.time = reading, t
        return self.last + (t-self.time+self.period+lead)*self.velocity


class Observer:
    """Augmented EKF using eight noisy angular sectors and a shared drift coordinate."""
    def __init__(self, plant):
        self.plant = plant
        n = plant.film.domains
        self.z = np.zeros(n+1)
        self.rf = np.zeros((n, plant.shape[1]),complex)
        self.P = np.diag([.035**2]*n+[.08**2])
        self.Q = np.diag([.0015**2]*n+[.002**2])

    def predict(self, u, dt, nonlinear, time):
        x, drift = self.z[:-1], self.z[-1]
        end, _, rf = self.plant.evolve(x,u,dt,drift,nonlinear,self.rf,time=time)
        probe, _, _ = self.plant.evolve(x,u,dt,drift+1e-4,nonlinear,self.rf,time=time)
        self.rf = rf
        transition = np.diag(np.r_[np.exp(-dt/self.plant.tau),1.])
        transition[:-1,-1] = (probe-end)/1e-4
        self.z[:-1] = end
        self.P = transition @ self.P @ transition.T + self.Q

    def correct(self, sample, eye, noise):
        x, drift = self.z[:-1], self.z[-1]
        base = self.plant.readout @ self.plant.optical_map(eye,drift)
        plus = self.plant.readout @ self.plant.optical_map(eye,drift+1e-4)
        h = np.column_stack([base,(plus-base) @ x/1e-4])
        R = np.eye(len(sample))*noise**2
        k = solve(h @ self.P @ h.T+R,h @ self.P,assume_a='pos').T
        self.z += k @ (sample-base@x)
        self.z[:-1] = np.maximum(0,self.z[:-1])
        self.z[-1] = np.clip(self.z[-1],-.5,.5)
        residual = np.eye(len(self.z))-k@h
        self.P = residual@self.P@residual.T+k@R@k.T


def render(plant, x, drift, optical, target, dt, last, nonlinear, horizon=1, warm=None,
           iterations=8, mask=1., rf=None):
    """Projected Gauss-Newton inverse with a held-command receding horizon."""
    command = last.copy() if warm is None else warm.copy()
    end_weight = -np.expm1(-horizon*dt/plant.tau)*plant.tau/(horizon*dt)
    static = optical @ (end_weight*x)
    forward = optical * (1-end_weight)
    penalty = .0002*np.linalg.norm(forward,ord='fro')**2
    scale = max(np.linalg.norm(forward,'fro')**2,1e-12)
    response = plant.response(drift)
    if rf is not None:
        ring = np.exp(-plant.pole(drift)*horizon*dt/2)
        response = (1-ring)*response
        offset = ring*rf
    else:
        offset = 0.
    for _ in range(iterations):
        field = (plant.coupling @ command)*response + offset
        mean, slope = plant.orient(plant.energy_gain*(abs(field)**2).sum(1),nonlinear)
        grad = 2*plant.energy_gain*np.conjugate(field)*response*slope[:,None]
        spatial = (plant.coupling[:,:,None]*grad[:,None,:]).reshape(len(field),-1)
        jac = forward @ plant.mix @ np.column_stack([spatial.real,-spatial.imag])
        res = forward @ mean + static - target
        gradient = jac.T @ res + penalty*pack(command-last)
        step = .9 / max(np.linalg.norm(jac,ord='fro')**2+penalty,scale*.025)
        command = project(unpack(pack(command)-step*gradient,plant.shape)*mask)
    return command


class NeuralInverse:
    """Physics-informed one-hidden-layer inverse with forward-consistent training.

    Hidden features use the material adjoint and random nonlinear projections.
    The output layer learns projected forward-optimal commands on synthetic scenes.
    Physical projection and a nonlinear forward correction remain active at inference.
    """
    def __init__(self, plant, dt, seed):
        rng = np.random.default_rng(seed)
        self.plant = plant
        optical = plant.optical_map()
        j = optical @ plant.jacobian(plant.bias)
        self.encoder = j.T / max(np.linalg.norm(j, 'fro'),1e-12)
        self.residual = rng.normal(0,.7,(48,len(self.encoder)))
        features, commands = [], []
        blank = np.zeros(plant.film.domains)
        for i in range(48):
            # Independent training scenes with smooth spots and random intensities.
            xy = rng.uniform(-plant.fov/2,plant.fov/2,2)
            radius = rng.uniform(.5,5.)
            scene = np.exp(-np.sum((plant.angles-xy)**2,axis=1)/(2*radius**2))
            scene *= rng.uniform(.08,.5) / scene.sum()
            features.append(self.encode(scene))
            commands.append(pack(render(plant,blank,0,optical,scene,dt,plant.bias,True,4,
                                        iterations=12)-plant.bias))
        h = np.array(features)
        self.weights = solve(h.T@h + .02*np.eye(h.shape[1]), h.T@commands, assume_a='pos')

    def encode(self, target):
        latent = 50.*(self.encoder @ target)
        return np.r_[1., latent, np.tanh(self.residual @ latent)]

    def infer(self, target):
        return project(self.plant.bias+unpack(self.encode(target)@self.weights,self.plant.shape))


def run_loop(plant, board, style, seed=53, frames=28, power_gain=1., thermal_limit_K=None):
    rng = np.random.default_rng(seed)
    eye_rng = np.random.default_rng(seed+7)
    dt, slots = 1/480, 8
    exciter = Exciter(board)
    observer = Observer(plant)
    eye = EyeTracker(1/board.eye_hz,eye_rng)
    neural = NeuralInverse(plant,dt,seed) if style == 'neural MPC' else None
    x = np.zeros(plant.film.domains)
    rf = observer.rf.copy()
    sent, applied = plant.bias.copy(), plant.bias.copy()
    history = deque()
    records, targets, images, trace = [], [], [], []
    img = np.zeros(plant.n**2)
    thermal = 0.
    pump_electrical = .021/.20
    if thermal_limit_K is not None:
        # Steady-state pump foldback with driver headroom. Off-frame heat
        # leaves separately. A fixed idle power sets the minimum possible rise.
        allowed = max(0., thermal_limit_K/30-board.frame_idle_w-.00025)
        fraction = min(1.,allowed/pump_electrical)
        pump_electrical *= fraction
        power_gain *= fraction
        if power_gain <= 0:
            raise ValueError('thermal limit leaves no optical pump power')

    noise = NOISE*3
    horizon = 4 if style in ('MPC','neural MPC','time multiplex') else 1
    nonlinear_model = style in ('MPC','neural MPC','time multiplex')
    budget = load_budget(board,plant.film.domains,plant.n**2,iterations=2 if neural else 8)
    latency = budget['command_latency_ms']*.001
    delay = int(np.ceil(latency/dt))
    for step in range(frames*slots):
        t = step*dt
        predicted = eye.predict(t, latency+dt/2)
        truth = eye.true(t)
        if step%slots == 0:
            pattern = glyph(plant.n,t)
            desired = power_gain*.3*pattern/pattern.sum()

        # Drift includes warm-up and a repeatability step representing film motion.
        drift = plant.film.drift*(.25*np.sin(2*np.pi*t*2)+.65*(t>.23)+.025*thermal)
        predicted_map = power_gain*plant.optical_map(predicted,observer.z[-1])
        if style == 'open loop':
            if step%slots == 0:
                sent = render(plant,np.zeros_like(x),0,power_gain*plant.optical_map(),
                              desired,1/FPS,plant.bias,False,iterations=20)
        else:
            mask = 1.
            if style == 'time multiplex':
                # Alternate available tone groups. Peak envelope stays bounded.
                mask = (np.arange(plant.shape[1]) + step) % 2 == 0
            warm = neural.infer(desired/power_gain) if neural and step%slots == 0 else None
            sent = render(plant,observer.z[:-1],observer.z[-1],predicted_map,desired,dt,sent,
                          nonlinear_model,horizon,warm,iterations=2 if neural else 8,mask=mask,rf=observer.rf)
            # Known, bounded calibration dither included in the physical waveform.
            if step % 4 == 0:
                pilot = np.zeros_like(sent)
                pilot.flat[(step//4)%sent.size] = plant.pilot*(1j if step%8 else 1)
                sent = project(sent + pilot*mask)
        history.append(sent.copy())
        if len(history)>delay:
            applied = history.popleft()

        u, rf_rms2 = exciter.emit(applied,dt,rng)
        x, mean, rf = plant.evolve(x,u,dt,drift,rf=rf,time=t)
        # Upper-bound resistive proxy from measured normalized RF voltage;
        # 20 V peak is a comparison assumption, insufficient for many LC cells.
        rim_power = board.ports*rf_rms2*20**2/100_000
        local_power = board.frame_idle_w + rim_power + pump_electrical
        thermal += -np.expm1(-dt/45)*(30*local_power-thermal)
        # Sample at the end of the slot. The observer gets the sample for the
        # next update, after advancing its prediction with the known drive.
        optical = power_gain*plant.optical_map(truth,drift)
        count = plant.readout @ (optical @ x)
        shot_noise = np.sqrt(np.maximum(count,0)/2e7)
        sample = quantize(count+rng.normal(0,np.hypot(noise,shot_noise)),board.adc_bits)
        if style != 'open loop':
            observer.predict(applied,dt,nonlinear_model,t)
            observer.correct(sample/power_gain, predicted, noise/power_gain+float(np.mean(shot_noise/power_gain)))
        img += optical @ mean / slots
        trace.append([t,drift,observer.z[-1],rms(observer.z[:-1]-x)*power_gain,
                      rms(truth-predicted)*1000,local_power,thermal])
        if step%slots == slots-1:
            records.append(score(img,desired))
            images.append(img.reshape(plant.n,plant.n).copy())
            targets.append(desired.reshape(plant.n,plant.n))
            img[:] = 0
    trace = np.array(trace)
    summary = {key:float(np.mean([p[key] for p in records[4:]])) for key in records[-1]}
    summary.update(eye_prediction_rmse_mm=rms(trace[:,4]),state_rmse=rms(trace[:,3]),
                   drift_rmse=rms(trace[:,1]-trace[:,2]), frame_electrical_W=float(trace[:,5].mean()),
                   frame_steady_state_rise_K=30*float(trace[:,5].mean()),
                   frame_end_rise_K=float(trace[-1,6]), off_frame_electrical_W=board.off_frame_w,
                   command_delay_ticks=delay, pump_electrical_W=pump_electrical,
                   pump_incident_W=.20*pump_electrical, thermal_limit_K=thermal_limit_K, board_budget=budget)
    return summary,np.array(targets),np.array(images),trace


def score(image, desired):
    on = image[desired>0].mean()
    off = image[desired==0].mean()
    img = image.ravel()-image.mean()
    target = desired.ravel()-desired.mean()
    norm = np.linalg.norm(img)*np.linalg.norm(target)
    return dict(nrmse=rms(image-desired)/max(rms(desired),1e-15),
                correlation=float(img@target/max(norm,1e-15)),
                contrast=float((on-off)/max(on+off,1e-15)),
                image_flux=float(image.sum()))
