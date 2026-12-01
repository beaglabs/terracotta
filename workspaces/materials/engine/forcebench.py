"""Cross-engine force test in matched units; finite nonperiodic LJ cluster."""

import json
import sys
import time
import resource
from pathlib import Path
import numpy as np

name = sys.argv[1]
p = np.indices((4, 4, 4)).reshape(3, -1).T * 1.22 + np.random.default_rng(2).normal(
    0, 0.02, (64, 3)
)
if name == "mlx-atomistic":
    import mlx.core as mx
    from mlx_atomistic.md import LennardJonesPotential

    assert mx.metal.is_available()
    mx.set_default_device(mx.gpu)
    potential = LennardJonesPotential(cutoff=None, shift=False)
    pos = mx.array(p.astype("f"))

    def evaluate():
        e, f = potential.energy_forces(pos)
        mx.eval(e, f)
        return float(e.item()), np.array(f)
else:
    import openmm as mm
    from openmm import unit

    sysm = mm.System()
    potential = mm.NonbondedForce()
    for _ in p:
        sysm.addParticle(1)
        potential.addParticle(0, 1, 1)
    sysm.addForce(potential)
    integ = mm.VerletIntegrator(0.001)
    ctx = mm.Context(sysm, integ, mm.Platform.getPlatformByName(name))
    ctx.setPositions(p)

    def evaluate():
        state = ctx.getState(getEnergy=True, getForces=True)
        return state.getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole
        ), state.getForces(asNumpy=True).value_in_unit(
            unit.kilojoule_per_mole / unit.nanometer
        )


energy, force = evaluate()
ts = []
for _ in range(10):
    t = time.perf_counter()
    energy, force = evaluate()
    ts.append(time.perf_counter() - t)
delta = p[:, None] - p
r2 = (delta**2).sum(2)
np.fill_diagonal(r2, np.inf)
s = r2**-3
ref = (24 * (2 * s * s - s) / r2)[:, :, None] * delta
result = dict(
    engine=name,
    seconds=float(np.median(ts)),
    energy_error=float(abs(energy - 2 * (s * s - s).sum())),
    max_force_error=float(abs(ref.sum(1) - force).max()),
    rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
)
assert result["max_force_error"] < 0.001 and result["energy_error"] < 0.001, result
Path(__file__).with_name("force_" + name + ".json").write_text(
    json.dumps(result, indent=2)
)
print(result)
