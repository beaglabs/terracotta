"""Reduced-order exposed-film hypothesis coupled to the existing retinal ray twin."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import shift
from .hardware import TONES, project
from ..modes import lens_grid, ray_operator, rim_field


@dataclass(frozen=True)
class Film:
    name: str
    domains: int
    tau_s: float
    width_hz: float
    lobe_sigma_deg: float
    mixing: float
    directional: float
    nonlinear: float
    drift: float
    viscosity: float = 25.
    thickness_um: float = 8.
    loading: float = .001
    conductivity: float = 1e-8


FILMS = (
    Film('uniform', 1, .010, 1600, 12, 0., 0., 0., .04),
    Film('orientational', 9, .045, 1600, 8., .30, .40, .6, .12),
    Film('resonant colloid', 36, .030, 750, 3.0, .25, .55, .8, .17),
    Film('selective liquid domains', 64, .006, 150, 1.1, .12, .85, .5, .10),
    Film('optimistic selective domains', 64, .0011, 55, .45, .04, .95, .35, .04),
)


def rms(x):
    return float(np.sqrt(np.mean(np.abs(x)**2)))


class Plant:
    def __init__(self, film, ports, n=16, fov=15., distance=np.inf, seed=31):
        self.film, self.n, self.fov, self.distance = film, n, fov, distance
        self.shape = (ports, len(TONES))
        rng = np.random.default_rng(seed)
        side = int(np.sqrt(film.domains))
        sites = (np.arange(side) + .5) / side - .5
        x, y = np.meshgrid(sites, sites)
        self.sites = np.column_stack([x.ravel(), y.ravel()])
        field = rim_field(self.sites * .009, ports)
        # Different reversible orientations and resonance centres are assumed. The
        # electrodes themselves obey the smooth rim-field solve at central sites.
        orientation = rng.uniform(0, 2*np.pi, film.domains)
        dipoles = np.stack([np.cos(orientation), np.sin(orientation)], axis=1)
        self.coupling = np.einsum('iap,ia->ip', field, dipoles)
        self.coupling /= np.linalg.norm(self.coupling, axis=1, keepdims=True)
        centre_order = rng.permutation(film.domains) % len(TONES)
        self.centres = TONES[centre_order] + rng.normal(0, film.width_hz * .12, film.domains)
        self.tau = film.tau_s * np.exp(rng.normal(0, .25, film.domains))
        self.detuning = rng.normal(0, film.width_hz, film.domains)
        self.gain_drift = rng.normal(size=film.domains)
        delta = np.linalg.norm(self.sites[:, None] - self.sites[None, :], axis=2)
        neighbors = np.exp(-.5 * (delta * side / .72)**2)
        neighbors /= neighbors.sum(1, keepdims=True)
        self.mix = (1-film.mixing)*np.eye(film.domains) + film.mixing*neighbors

        angle = self.sites * fov
        ax = (np.arange(n) + .5) / n * fov - fov/2
        u, v = np.meshgrid(ax, ax)
        self.angles = np.column_stack([u.ravel(), v.ravel()])
        # Circular 3 mm pupil gives an illustrative optical blur floor.
        sigma = np.hypot(film.lobe_sigma_deg, .016)
        profiles = np.exp(-np.sum((self.angles[:, None]-angle)**2, axis=2)/(2*sigma**2))
        profiles /= profiles.sum(axis=0)
        surface = ray_operator(n, fov, distance, np.zeros(2), [0., 0.], samples=97)
        central = np.exp(-np.sum((self.angles[:, None]-angle)**2, axis=2)/18)
        central /= central.sum(axis=0)
        # Directional profiles grant the correct virtual curvature across the
        # eye pupil. Surface emission uses the actual existing ray tracer.
        self.optical = film.directional*profiles + (1-film.directional)*(surface@central)
        self.directional = profiles
        self.bias = project((rng.normal(size=self.shape) + 1j*rng.normal(size=self.shape)), .45)
        self.readout = np.exp(-np.sum((self.angles[None] - np.array(
            [[-4,-4], [0,-4], [4,-4], [-4,0], [4,0], [-4,4], [0,4], [4,4]])[:, None]
            * (fov/15))**2, axis=2)/(2*(fov*.16)**2))
        self.readout /= self.readout.sum(axis=0, keepdims=True)
        self.energy_gain = 14.
        self.pilot = .035

    def response(self, drift=0.):
        centre = self.centres + self.detuning*drift
        return 1/(1 + 2j*(TONES-centre[:, None])/self.film.width_hz)

    def pole(self, drift=0.):
        centre = self.centres + self.detuning*drift
        return 2*np.pi*(self.film.width_hz/2 + 1j*(TONES-centre[:, None]))

    def orient(self, energy, nonlinear):
        a = self.film.nonlinear
        if nonlinear:
            order = np.tanh(energy+a*energy**2/(1+energy))
            derivative = (1-order**2)*(1+a*(1-1/(1+energy)**2))
        else:
            order, derivative = energy, np.ones_like(energy)
        return self.mix @ order, derivative

    def excitation(self, u, drift=0., nonlinear=True):
        overlap = (self.coupling @ u) * self.response(drift)
        energy = self.energy_gain * (abs(overlap)**2).sum(1)
        return self.orient(energy, nonlinear)[0]

    def rf_step(self, rf, u, dt, drift):
        steady = (self.coupling @ u)*self.response(drift)
        h = np.exp(-self.pole(drift)*dt/2)
        mid = h*rf + (1-h)*steady
        end = h**2*rf + (1-h**2)*steady
        return end, mid

    def evolve(self, x, u, dt, drift=0., nonlinear=True, rf=None, substeps=16, time=0., beats=True):
        if rf is None:
            rf = (self.coupling @ u)*self.response(drift)
        mean = np.zeros_like(x)
        ds = dt/substeps
        decay = np.exp(-ds/self.tau)
        weight = -np.expm1(-ds/self.tau)*self.tau/ds
        for k in range(substeps):
            rf, midpoint = self.rf_step(rf,u,ds,drift)
            phase = np.exp(2j*np.pi*TONES*(time+(k+.5)*ds))
            power = abs(midpoint @ phase)**2 if beats else (abs(midpoint)**2).sum(1)
            q, _ = self.orient(self.energy_gain*power,nonlinear)
            mean += (weight*x + (1-weight)*q)/substeps
            x = decay*x + (1-decay)*q
        return x, mean, rf

    def optical_map(self, eye=(0.,0.), drift=0.):
        offset = np.asarray(eye)
        direction_shift = np.degrees(np.arctan(offset/self.distance)) if np.isfinite(self.distance) else offset*0.
        capture = np.exp(-np.sum(offset**2)/(2*.002**2))
        gain = 1. + np.clip(drift*self.gain_drift, -.65, .65)
        # Pixel shifts act only along retinal axes, with zero-padded FOV edges.
        pixels = direction_shift[::-1] * self.n / self.fov
        delta = shift(self.optical.reshape(self.n,self.n,-1), (*pixels,0), order=1,
                      mode='grid-constant', prefilter=False).reshape(self.n**2,-1)
        return delta * (capture*gain/self.film.domains)

    def jacobian(self, u, drift=0., nonlinear=True, step=None):
        if step is None:
            response = abs(self.response(drift))**2
            field = self.coupling @ u
            gradient = 2*self.energy_gain*field[:,None,:]*response[:,None,:]*self.coupling[:,:,None]
            energy = self.energy_gain*(abs(field)**2*response).sum(1)
            if nonlinear:
                a = self.film.nonlinear
                saturation = np.tanh(energy+a*energy**2/(1+energy))
                derivative = (1-saturation**2)*(1+a*(1-1/(1+energy)**2))
                gradient *= derivative[:,None,None]
            return self.mix @ np.column_stack([gradient.real.reshape(len(field),-1),
                                               gradient.imag.reshape(len(field),-1)])
        size = u.size
        basis = np.eye(2*size)
        offsets = (basis[:,:size]+1j*basis[:,size:]).reshape((-1,*self.shape))
        return np.column_stack([(self.excitation(u+step*v,drift,nonlinear)
            - self.excitation(u-step*v,drift,nonlinear))/(2*step) for v in offsets])

    def modulation_jacobian(self, hz, nonlinear=True):
        pole = self.pole()
        steady = (self.coupling @ self.bias)*self.response()
        derivative = self.orient(self.energy_gain*(abs(steady)**2).sum(1),nonlinear)[1]
        w = 2j*np.pi*hz
        response = self.response()
        positive = np.conjugate(steady)*response*pole/(pole+w)
        negative = steady*np.conjugate(response*pole)/(np.conjugate(pole)+w)
        factors = (positive+negative,1j*(positive-negative))
        jac = np.concatenate([(self.coupling[:,:,None]*f[:,None,:]).reshape(len(f),-1)
                              for f in factors],axis=1)
        return (self.mix @ (self.energy_gain*derivative[:,None]*jac))/(1+w*self.tau[:,None])


def with_formulation(film, viscosity, thickness, loading):
    # Local microviscosity is unknown. This screen imposes a bounded coupling
    # between bulk retention viscosity and molecular/colloidal relaxation.
    return replace(film, viscosity=viscosity, thickness_um=thickness, loading=loading,
                   tau_s=film.tau_s*(viscosity/film.viscosity)**.65)
