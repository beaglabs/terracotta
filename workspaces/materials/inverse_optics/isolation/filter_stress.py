"""Metal stress test for independent dielectric-layer thickness errors."""

import json
from pathlib import Path
import time
import mlx.core as mx
import numpy as np
from .filters import stack

if not mx.metal.is_available():
    raise RuntimeError("No Metal GPU")
mx.set_default_device(mx.gpu)

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(32323)
n = 16384
wave = np.resize(np.array([487.7, 488, 488.3, 530, 625], dtype="f"), n)
angle = rng.uniform(0, 22, n).astype("f")
shift = rng.uniform(-0.007, 0.007, n).astype("f")
jitter = rng.uniform(-0.002, 0.002, (152, n)).astype("f")
params = (1.68, 495.0, 76)
wave_gpu, angle_gpu, shift_gpu, jitter_gpu = map(mx.array, (wave, angle, shift, jitter))
mx.eval(wave_gpu, angle_gpu, shift_gpu, jitter_gpu)
start = time.monotonic()
stats = {}
for p in ("s", "p"):
    t, r = stack(
        mx, wave_gpu, angle_gpu, *params, shift_gpu, p, differential=jitter_gpu
    )
    mt, mr = np.asarray(t), np.asarray(r)
    a = np.s_[::31]
    cpu, _ = stack(
        np,
        wave[a].astype(float),
        angle[a].astype(float),
        *params,
        shift[a].astype(float),
        p,
        differential=jitter[:, a].astype(float),
    )
    error = float(abs(cpu - mt[a]).max())
    conservation = float(abs(mt + mr - 1).max())
    assert error < 2e-4 and conservation < 2e-4
    stats[p] = dict(
        max_blue_transmission=float(mt[wave < 490].max()),
        min_green_transmission=float(mt[wave == 530].min()),
        min_red_transmission=float(mt[wave == 625].min()),
        max_energy_error=conservation,
        max_CPU_error=error,
    )
out = dict(
    backend="MLX Metal",
    cases=n,
    seconds=time.monotonic() - start,
    differential_thickness_fraction=0.002,
    stats=stats,
)
print(json.dumps(out))
(HERE / "metal_manufacturing.json").write_text(json.dumps(out, indent=2) + "\n")
