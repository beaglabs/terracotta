"""Validated-source TraPPE acetonitrile parameterization; finite trajectory convergence challenge."""

import json
import time
from pathlib import Path
import numpy as np
import openmm as mm
from openmm import unit as u

ROOT = Path(__file__).resolve().parent
kB = 1.380649e-23
N = 64
T = 298.15
rho = 0.776  # imposed liquid density in g/mL
M = np.array([15.035, 12.011, 14.007])
box = (N * M.sum() / 6.02214076e23 / rho * 1e21) ** (1 / 3)
sites = np.array([0, 0.154, 0.2697])
sites -= M @ sites / M.sum()
r = (M @ sites**2 / M.sum()) ** 0.5
charge = np.array([0.269, 0.129, -0.398])
sigma = [0.375, 0.355, 0.295]
eps = np.array([98.0, 60.0, 60.0]) * 0.008314462618


def system():
    S = mm.System()
    nb = mm.NonbondedForce()
    S.setDefaultPeriodicBoxVectors(*(mm.Vec3(*v) for v in box * np.eye(3)))
    nb.setNonbondedMethod(nb.PME)
    nb.setCutoffDistance(0.8)
    nb.setEwaldErrorTolerance(0.001)
    pos = []
    rng = np.random.default_rng(57)
    for i, index in enumerate(np.ndindex(4, 4, 4)):
        c = (np.array(index) + 0.5) * box / 4
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        for m, x in [(M.sum() / 2, -r), (M.sum() / 2, r)]:
            S.addParticle(m)
            nb.addParticle(0, 0.1, 0)
            pos.append(c + x * axis)
        base = i * 5
        S.addConstraint(base, base + 1, 2 * r)
        for j, x in enumerate(sites):
            idx = S.addParticle(0)
            w = (x + r) / (2 * r)
            S.setVirtualSite(idx, mm.TwoParticleAverageSite(base, base + 1, 1 - w, w))
            nb.addParticle(charge[j], sigma[j], eps[j])
            pos.append(c + x * axis)
        for a in range(5):
            for b in range(a):
                nb.addException(base + a, base + b, 0, 0.1, 0)
    S.addForce(nb)
    S.addForce(mm.CMMotionRemover())
    return S, np.array(pos)


def context(S, p, name):
    integrator = mm.LangevinMiddleIntegrator(T, 1.0, 0.002)
    integrator.setRandomNumberSeed(173)
    platform = mm.Platform.getPlatformByName(name)
    props = {"Threads": "2"} if name == "CPU" else {}
    ctx = mm.Context(S, integrator, platform, props)
    ctx.setPositions(p)
    ctx.computeVirtualSites()
    ctx.setVelocitiesToTemperature(T, 173)
    return ctx, integrator


def metrics(c, d):
    n = len(c)
    lags = np.unique(np.linspace(n // 12, n // 4, 9).astype(int))
    msd = [((c[lag:] - c[:-lag]) ** 2).sum(-1).mean() for lag in lags]
    # positions nm, time ps, 1 nm²/ps = 1e-6 m²/s.
    diffusion = np.polyfit(lags * 0.2, msd, 1)[0] / 6 * 1e3
    dip = (d * (charge @ sites) * 1.602176634e-28).sum(1)
    variance = np.sum(np.var(dip, axis=0))
    dielectric = 1 + variance / (3 * 8.8541878128e-12 * (box * 1e-9) ** 3 * kB * T)
    return dict(
        D_1e9_m2_s=diffusion,
        epsilon_static=dielectric,
        polar_order=np.linalg.norm(d.mean(1), axis=-1).mean(),
    )


def main():
    S, p = system()
    speeds = {}
    energies = {}
    for name in ["Reference", "CPU", "OpenCL"]:
        try:
            ctx, integ = context(S, p, name)
            energies[name] = (
                ctx.getState(getEnergy=True)
                .getPotentialEnergy()
                .value_in_unit(u.kilojoule_per_mole)
            )
            if abs(energies[name] - energies["Reference"]) / N > 0.02:
                raise ArithmeticError("initial potential discrepancy")
            integ.step(4)
            start = time.perf_counter()
            integ.step(30)
            ctx.getState(getEnergy=True)
            speeds[name] = time.perf_counter() - start
            del ctx, integ
        except Exception as err:
            print(name, str(err), flush=True)
    fastest = min(speeds, key=speeds.get)
    ctx, integ = context(S, p, fastest)
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=250)
    integ.step(4500)
    centers = []
    dirs = []
    for _ in range(220):
        integ.step(100)
        pos = (
            ctx.getState(getPositions=True, enforcePeriodicBox=False)
            .getPositions(asNumpy=True)
            .value_in_unit(u.nanometer)
            .reshape(N, 5, 3)
        )
        centers.append((pos[:, 1] + pos[:, 0]) / 2)
        dirs.append((pos[:, 1] - pos[:, 0]) / (2 * r))
    c = np.array(centers)
    d = np.array(dirs)
    # OpenMM platform may return translated molecule positions; unwrap center paths explicitly.
    dx = np.diff(c, axis=0)
    c = np.concatenate([c[:1], c[:1] + np.cumsum(dx - box * np.rint(dx / box), axis=0)])
    result = dict(
        selected=fastest,
        latency_s_30_steps=speeds,
        start_E_kJ_mol=energies,
        box_nm=box,
        equilibration_ps=9,
        production_ps=44,
        blocks=[metrics(*x) for x in zip(np.array_split(c, 2), np.array_split(d, 2))],
        full=metrics(c, d),
    )
    assert all(np.isfinite(list(result["full"].values())))
    (ROOT / "liquid_md.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
