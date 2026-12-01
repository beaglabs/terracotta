"""Process-isolated susceptibility/handedness kernel. Requires explicit accelerator."""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
import json
import resource
import sys
import time
import numpy as np


def kernel(x, exp, sinh, sqrt):
    # Infinite Ising chain in a homogeneous chiral bias. Columns T, reversal,
    # signed fraction and mismatch penalty. Energies in kJ/mol.
    rt = x[:, 0] * 0.008314462618
    h = x[:, 2] * x[:, 3] / (2 * rt)
    s = sinh(h)
    return s / sqrt(s * s + exp(-2 * x[:, 1] / rt))


def evaluate(name, data):
    allocation = None
    if name == "cpu":
        compute = lambda: kernel(data, np.exp, np.sinh, np.sqrt)
        sync = lambda v: v
        device = "numpy.cpu"
    elif name == "mlx":
        import mlx.core as mx

        assert mx.metal.is_available()
        mx.set_default_device(mx.gpu)
        x = mx.array(data)
        compute = lambda: kernel(x, mx.exp, mx.sinh, mx.sqrt)

        def sync(v):
            mx.eval(v)
            return v

        allocation = mx.get_peak_memory
        device = str(mx.default_device())
    elif name == "mps":
        import torch

        assert torch.backends.mps.is_available()
        x = torch.tensor(data, device="mps")
        compute = lambda: kernel(x, torch.exp, torch.sinh, torch.sqrt)

        def sync(v):
            torch.mps.synchronize()
            assert v.device.type == "mps"
            return v

        allocation = torch.mps.driver_allocated_memory
        device = str(x.device)
    elif name == "jax":
        import jax
        import jax.numpy as jnp

        devices = [d for d in jax.devices() if "metal" in str(d.platform).lower()]
        assert devices, "Metal device missing"
        x = jax.device_put(data, devices[0])
        op = jax.jit(lambda t: kernel(t, jnp.exp, jnp.sinh, jnp.sqrt))
        compute = lambda: op(x)
        sync = lambda v: v.block_until_ready()
        device = str(x.device)
    sync(compute())
    timings = []
    for _ in range(7):
        start = time.perf_counter()
        out = sync(compute())
        timings.append(time.perf_counter() - start)
    values = np.asarray(out.cpu() if name == "mps" else out)
    ref = kernel(data.astype(float), np.exp, np.sinh, np.sqrt)
    error = float(np.max(abs(values - ref)))
    if not np.isfinite(error) or error >= 2e-5:
        raise ArithmeticError(f"{name} max absolute error {error:.9g} exceeds 2e-5")
    return dict(
        backend=name,
        device=device,
        seconds=float(np.median(timings)),
        max_abs_error=error,
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu_allocator_bytes=allocation() if allocation else None,
    ), values


if __name__ == "__main__":
    data = (
        np.random.default_rng(27)
        .uniform([288, 10, -0.5, 1.1], [308, 12, 0.5, 2.2], (262144, 4))
        .astype("f")
    )
    result, y = evaluate(sys.argv[1], data)
    if len(sys.argv) > 2:
        np.save(sys.argv[2], y)
    print(json.dumps(result))
