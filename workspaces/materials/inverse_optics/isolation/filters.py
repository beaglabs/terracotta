"""Polarization-resolved transfer matrices for an angle-tolerant 488 nm reflector."""

import numpy as np


def medium(xp, n, ray):
    return xp.sqrt(n * n - ray * ray)


def stack(
    xp, wave, angle, index_hi, center, pairs, shift, pol, taper=6, differential=None
):
    # Symmetric index-contrast taper to reduce passband ripple. Dispersion omitted.
    ray = xp.sin(angle * xp.pi / 180)
    qair = medium(xp, 1.0, ray)
    qsub = medium(xp, 1.52, ray)
    if pol == "p":
        qsub = qsub / 1.52**2
    a, b, c, d = 1 + 0 * ray, 0j * ray, 0j * ray, 1 + 0 * ray
    for j in range(pairs):
        weight = min(1.0, (j + 1) / taper, (pairs - j) / taper)
        for v, n in enumerate(
            (1.52 + (index_hi - 1.52) * weight, 1.52 - (1.52 - 1.46) * weight)
        ):
            kz = medium(xp, n, ray)
            q = kz if pol == "s" else kz / n**2
            scale = (
                1 + shift
                if differential is None
                else 1 + shift + differential[2 * j + v]
            )
            phi = (xp.pi / 2) * (center / wave) * (kz / n) * scale
            co = xp.cos(phi)
            si = 1j * xp.sin(phi)
            a, b, c, d = (
                a * co + b * si * q,
                a * si / q + b * co,
                c * co + d * si * q,
                c * si / q + d * co,
            )
    x = a + b * qsub
    y = c + d * qsub
    denom = qair * x + y
    r = (qair * x - y) / denom
    t = 2 * qair / denom
    return xp.abs(t) ** 2 * qsub / qair, xp.abs(r) ** 2


def screen_design():
    # Require performance at both polarizations over all sampled correlated thickness/angle endpoints.
    wave, angle, shift = np.meshgrid(
        [487.7, 488.0, 488.3, 530.0, 625.0],
        np.arange(0.0, 23.0, 2.0),
        [-0.007, 0, 0.007],
        indexing="ij",
    )
    rows = []
    for high in (1.60, 1.64, 1.68, 1.72, 1.76, 1.8):
        for center in (495.0, 498.0, 501.0, 504.0, 507.0):
            for pairs in (36, 48, 60, 76, 92):
                t = np.array(
                    [
                        stack(np, wave, angle, high, center, pairs, shift, p)[0]
                        for p in ("s", "p")
                    ]
                )
                tw = t[:, :3].max()
                green = t[:, 3].min()
                red = t[:, 4].min()
                rows.append(
                    dict(
                        high=high,
                        center=center,
                        pairs=pairs,
                        write=float(tw),
                        green=float(green),
                        red=float(red),
                    )
                )
    # Prefer designs meeting OD6 across the tested angular field and then improving passband.
    rows.sort(key=lambda r: (r["write"] > 1e-6, -min(r["green"], r["red"]), r["pairs"]))
    return rows


def qualification(backend, design):
    if backend == "mlx":
        import mlx.core as xp

        xp.set_default_device(xp.gpu)
        if not xp.metal.is_available():
            raise RuntimeError("No Metal device")
    else:
        xp = np
    # Deterministic tolerance envelope and distributions for finite manufacturing/angle sensitivity.
    rng = np.random.default_rng(412)
    n = 16384
    angle = rng.uniform(0, 52, n).astype("f")
    wave = rng.choice([487.7, 488, 488.3, 530, 625], n).astype("f")
    shift = rng.uniform(-0.007, 0.007, n).astype("f")
    kw = dict(index_hi=design["high"], center=design["center"], pairs=design["pairs"])
    vals = []
    for pol in ("s", "p"):
        t, r = stack(
            xp, xp.array(wave), xp.array(angle), shift=xp.array(shift), pol=pol, **kw
        )
        t, r = np.asarray(t), np.asarray(r)
        expected, _ = stack(
            np,
            wave[::89].astype(float),
            angle[::89].astype(float),
            shift=shift[::89],
            pol=pol,
            **kw,
        )
        discrepancy = float(np.max(abs(t[::89] - expected)))
        if discrepancy > 2e-4 or np.max(abs(t + r - 1)) > 2e-4:
            raise ValueError(f"Vector filter invariants failed for {backend}")
        vals.append(t)
    return angle, wave, shift, np.array(vals)
