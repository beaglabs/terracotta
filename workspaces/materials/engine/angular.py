"""Wavelength-integrated dipolar escape through one isotropic liquid–air interface."""

import sqlite3
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss

ROOT = Path(__file__).resolve().parent


def escape(axis_deg, s, order=180):
    n = 1.55
    # Integrate in internal solid angle over the entire escape cone.
    g, w = leggauss(order)
    crit = np.sqrt(1 - 1 / n**2)
    c = (1 + crit) / 2 + g * (1 - crit) / 2
    w = w * (1 - crit) / 2
    phi = 2 * np.pi * (np.arange(256) + 0.5) / 256
    c, phi = np.broadcast_arrays(c[:, None], phi)
    si = np.sqrt(1 - c * c)
    st = n * si
    ct = np.sqrt(1 - st * st)
    zero = np.zeros_like(c)
    sp = np.stack([-np.sin(phi), np.cos(phi), zero], axis=-1)
    pp = np.stack([c * np.cos(phi), c * np.sin(phi), -si], axis=-1)
    axis = np.array([np.sin(np.deg2rad(axis_deg)), 0, np.cos(np.deg2rad(axis_deg))])
    # Second moment (1-S)I/3 + S uu; normalized emission 3/(8pi).
    ts = 4 * n * c * ct / (n * c + ct) ** 2
    tp = 4 * n * c * ct / (c + n * ct) ** 2
    power = (
        3
        / (8 * np.pi)
        * (
            (s * (sp @ axis) ** 2 + (1 - s) / 3) * ts
            + (s * (pp @ axis) ** 2 + (1 - s) / 3) * tp
        )
    )
    weights = power * w[:, None] * 2 * np.pi / 256
    external = np.stack([st * np.cos(phi), st * np.sin(phi), ct], axis=-1)
    caps = []
    for center in [0, 30, 60]:
        v = np.deg2rad(center)
        caps.append(
            weights[
                (external @ np.array([np.sin(v), 0, np.cos(v)]))
                > np.cos(np.deg2rad(10))
            ].sum()
        )
    cumulative = np.cumsum(weights.sum(1)[::-1])
    half = np.rad2deg(
        np.arccos(ct[::-1, 0][np.searchsorted(cumulative, cumulative[-1] / 2)])
    )
    return weights, caps, half


def main():
    with sqlite3.connect(ROOT.parent / "polar_fluids/materials.sqlite") as db:
        db.execute(
            "create table if not exists eng_escape(axis_deg,order_S,air_fraction,half_power_axial_cap_deg,cap0,cap30,cap60,primary key(axis_deg,order_S))"
        )
        db.execute(
            "create table if not exists eng_angular_comparison(order_S,axis_sep,TV,second_first_normalized,primary key(order_S,axis_sep))"
        )
        for S in [0, 0.5, 1.0]:
            base = escape(0, S)[0].ravel()
            base /= base.sum()
            for angle in [0, 15, 45, 90]:
                w, caps, half = escape(angle, S)
                p = w.ravel() / w.sum()
                s = np.linalg.svd(np.column_stack([p, base]), compute_uv=False)
                db.execute(
                    "insert or replace into eng_escape values(?,?,?,?,?,?,?)",
                    (angle, S, w.sum(), half, *caps),
                )
                db.execute(
                    "insert or replace into eng_angular_comparison values(?,?,?,?)",
                    (S, angle, abs(p - base).sum() / 2, s[1] / s[0]),
                )
        assert (
            db.execute(
                "select max(TV) from eng_angular_comparison where order_S=0"
            ).fetchone()[0]
            < 1e-10
        )


if __name__ == "__main__":
    main()
