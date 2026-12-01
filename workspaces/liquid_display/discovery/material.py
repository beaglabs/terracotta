"""Coarse-grained 2D liquid free-energy and orientational dynamics."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

EPSILON_0 = 8.8541878128e-12
MU_0 = 4e-7 * np.pi
KBT = 1.380649e-23 * 298
CELL_UM = .65


@dataclass(frozen=True)
class Material:
    name: str
    mean: float
    quench: float
    gradient: float
    anchoring: float
    substrate_order: float
    index_step: float
    birefringence: float
    frank_pn: float
    rotational_pa_s: float
    anisotropy: float
    excitation: str = "electric"
    mobility: float = 1.
    pitch_um: float | None = None
    cavity_index: float | None = None
    cavity_host_index: float | None = None


# All numeric cards are screening scenarios. Compositions and measurements are
# documented separately so that a scenario cannot silently inherit validation.
MATERIALS = (
    Material("cellulose-tactoid", -.26, 1., 2.4, 1.3, .03, .018, .025, 5, .25, 5,
             mobility=.65, pitch_um=3.),
    Material("chromonic-tactoid", -.32, 1., 2.1, -1.1, .08, .016, .036, 8, .15, 8),
    Material("chiral-nematic", -.38, 1.05, 2.5, 1.5, .1, .06, .14, 10, .10, 10,
             pitch_um=.34, cavity_index=1.59, cavity_host_index=1.36),
    Material("nematic-resonator", -.37, 1., 2.8, 1.45, .1, .08, .16, 10, .10, 12,
             cavity_index=1.59, cavity_host_index=1.41),
    Material("graphene-oxide", -.25, .1, .65, .3, .04, .008, .015, 2, .025, 30,
             mobility=1.5),
    Material("magnetic-colloid", -.31, .62, 1.2, .75, .02, .04, .035, 3, .08, .5,
             excitation="magnetic", mobility=.9),
)


@dataclass
class Texture:
    composition: np.ndarray
    order: np.ndarray
    cell_um: float
    history: list
    thermal_strength: float


def evolve(card, seed, size=96, steps=500, shear=False, cell_um=CELL_UM):
    """Spinodal-quench surrogate with conserved concentration and wetting memory.

    The cell-averaged substrate term represents one fixed glass easy axis.
    The internal anchoring term is set by the composition gradient. This
    depth-averaged solver has neither a resolved vertical helix nor fluid flow.
    """
    rng = np.random.default_rng(seed)
    fluctuations = rng.standard_normal((size, size))
    if shear:
        fluctuations = gaussian_filter(fluctuations, (.55, 3.), mode="wrap")
    c = card.mean + .08 * (fluctuations - fluctuations.mean())
    q = .03 * (rng.standard_normal(c.shape) + 1j * rng.standard_normal(c.shape))
    if shear:
        q += .18
    k = 2 * np.pi * np.fft.fftfreq(size, d=cell_um / CELL_UM)
    kx, ky = np.meshgrid(k, k)
    k2 = kx**2 + ky**2
    dt = .12
    # Weak dimensionless conserved stochastic flux and director noise.
    # Magnitude is a sensitivity parameter rather than a measured temperature map.
    noise = .002
    c_divisor = 1 + dt * card.mobility * card.gradient * k2**2
    q_divisor = 1 + dt * 1.7 * k2
    history = []
    for step in range(steps):
        c_fft = np.fft.fft2(c)
        bulk = c**3 - card.quench * c - .08 * abs(q)**2
        gradient = np.fft.ifft2(1j*kx*c_fft).real + 1j*np.fft.ifft2(1j*ky*c_fft).real
        anchoring = -card.anchoring * gradient**2
        stochastic = np.fft.fft2(rng.standard_normal(c.shape))
        c = np.fft.ifft2((c_fft - dt*card.mobility*k2*np.fft.fft2(bulk)
                         + noise*np.sqrt(k2*dt)*stochastic) / c_divisor).real
        order_force = (.3 + .16*c - abs(q)**2)*q + anchoring + card.substrate_order
        q = np.fft.ifft2(np.fft.fft2(q + dt*order_force) / q_divisor)
        q += noise*np.sqrt(dt)*(rng.standard_normal(c.shape) + 1j*rng.standard_normal(c.shape))
        if step in {0, steps//4, steps//2, steps-1}:
            history.append(dict(step=step+1, mean=float(c.mean()), std=float(c.std()),
                                mean_order=float(np.abs(q).mean())))
    return Texture(c, q, cell_um, history, noise)


def composition_fraction(texture, card):
    return np.clip(.5 + .5*texture.composition / np.sqrt(max(.2, card.quench)), 0, 1)


def morphology(texture, card, film_um):
    c, q = texture.composition, texture.order
    labels, count = label(c > .25)
    # Join connected components across the periodic simulation boundaries.
    groups = list(range(count + 1))

    def root(index):
        while groups[index] != index:
            index = groups[index]
        return index

    for a, b in zip(np.r_[labels[0], labels[:, 0]], np.r_[labels[-1], labels[:, -1]]):
        if a and b:
            groups[root(a)] = root(b)
    merged = np.array([root(i) for i in range(count+1)])[labels]
    ids, areas = np.unique(merged[merged > 0], return_counts=True)
    domains = []
    for index, area in zip(ids, areas):
        if area < 4:
            continue
        mask = merged == index
        iy, ix = np.nonzero(mask)
        # Circular means avoid moving a boundary-crossing domain to the center.
        centers = [float((np.angle(np.exp(2j*np.pi*v/c.shape[0]).mean()) / (2*np.pi) % 1)
                         * c.shape[0] * texture.cell_um) for v in (ix, iy)]
        diameter = 2 * np.sqrt(area / np.pi) * texture.cell_um
        theta = .5*np.angle(q[mask].mean())
        domain = dict(area_um2=float(area*texture.cell_um**2),
                      diameter_um=float(diameter), centroid_xy_um=centers,
                      director_deg=float(np.rad2deg(theta)), order=float(abs(q[mask].mean())))
        if card.cavity_index is not None:
            # Spherical WGM screening scale only. No Q or angular extraction is granted.
            fits = bool(diameter <= film_um)
            fsr_hz = 299792458 / (np.pi*card.cavity_index*diameter*1e-6)
            decay_um = .532 / (2*np.pi*np.sqrt(card.cavity_index**2-card.cavity_host_index**2))
            domain.update(sphere_fits_thickness=fits,
                          spherical_fsr_hz=float(fsr_hz) if fits else None,
                          sphere_mode_near_532_hz=float(round(299792458/532e-9/fsr_hz)*fsr_hz) if fits else None,
                          external_evanescent_length_um=float(decay_um) if fits else None)
        domains.append(domain)
    return domains


def local_dynamics(texture, card, film_um):
    """Small director rotations against local Frank and finite anchoring stiffness."""
    mask = texture.composition > .25
    tiled = np.tile(mask, (3, 3))
    rows, columns = mask.shape
    crop = np.s_[rows:2*rows, columns:2*columns]
    distance = np.where(mask, distance_transform_edt(tiled)[crop],
                        distance_transform_edt(~tiled)[crop])
    length = np.clip(2*distance*texture.cell_um, texture.cell_um, rows*texture.cell_um/2)*1e-6
    h = film_um*1e-6
    frank = card.frank_pn*1e-12
    surface_anchoring_j_m2 = 1e-6
    kz = np.pi/(h + 2*frank/surface_anchoring_j_m2)
    stiffness = frank*(kz**2 + (np.pi/length)**2)
    tau = card.rotational_pa_s/stiffness
    thermal = np.sqrt(KBT/(stiffness*length**2*h))
    return stiffness, tau, thermal
