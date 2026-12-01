"""Finite freely relaxing chain with competing interactions and dissimilar surface anchoring."""

from pathlib import Path
import sqlite3
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent


def director(v):
    t, p = v.reshape(2, -1)
    return np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=1)


def free(v, j2, w):
    t, p = v.reshape(2, -1)
    n = director(v)
    grad = np.zeros_like(n)
    U = 0
    for offset, j in [(1, -1.0), (2, j2)]:
        A, B = n[:-offset], n[offset:]
        U += j * (A * B).sum()
        grad[:-offset] += j * B
        grad[offset:] += j * A
    # Lower surface planar degenerate, upper surface homeotropic (w>0) or free.
    U += w * (n[0, 2] ** 2 - n[-1, 2] ** 2)
    grad[0, 2] += 2 * w * n[0, 2]
    grad[-1, 2] -= 2 * w * n[-1, 2]
    dt = np.array([np.cos(t) * np.cos(p), np.cos(t) * np.sin(p), -np.sin(t)]).T
    dp = np.array([-np.sin(t) * np.sin(p), np.sin(t) * np.cos(p), np.zeros(len(t))]).T
    return U, np.r_[(grad * dt).sum(1), (grad * dp).sum(1)]


def maxwell(d, layer_nm, wl):
    # At normal incidence eliminate Ez via Dz=0. Tangential state [E, dE/(ik0 dz)].
    eps = 1.52**2 * np.eye(3) + (1.72**2 - 1.52**2) * d[:, :, None] * d[:, None, :]
    plane = (
        eps[:, :2, :2]
        - eps[:, :2, 2, None] * eps[:, None, 2, :2] / eps[:, 2, 2, None, None]
    )
    eigen, rotation = np.linalg.eigh(plane)
    n = np.sqrt(eigen)
    b = lambda z: np.einsum("nik,nk,njk->nij", rotation, z, rotation)
    substrate = 1.52
    I = np.eye(2)
    air = np.block([[I, I], [I, -I]])
    glass = np.block([[I, I], [substrate * I, -substrate * I]])
    matrix = air.copy()
    phase = 2 * np.pi * n * layer_nm / wl
    co = b(np.cos(phase))
    up = 1j * b(np.sin(phase) / n)
    down = 1j * b(n * np.sin(phase))
    for a, u, l in zip(co, up, down):
        matrix = np.block([[a, u], [l, a]]) @ matrix
    tr = np.linalg.solve(glass, matrix)
    refl = -np.linalg.solve(tr[2:, 2:], tr[2:, :2])
    trans = tr[:2, :2] + tr[:2, 2:] @ refl
    R = np.sum(abs(refl) ** 2) / 2
    T = substrate * np.sum(abs(trans) ** 2) / 2
    assert abs(R + T - 1) < 1e-8
    return R, T


def main():
    dbpath = ROOT.parent / "polar_fluids/materials.sqlite"
    with sqlite3.connect(dbpath) as db:
        db.execute(
            "create table if not exists eng_structure(J2_J1,W_J1,seed,energy,avg_bond_deg,Q_largest,max_gradient,primary key(J2_J1,W_J1,seed))"
        )
        db.execute(
            "create table if not exists eng_structure_optics(J2_J1,W_J1,seed,layer_nm,wavelength_nm,R,T,primary key(J2_J1,W_J1,seed,layer_nm,wavelength_nm))"
        )
        for j in [0.15, 0.3, 0.5]:
            for w in [0.0, 0.5]:
                for seed in range(3):
                    rng = np.random.default_rng(seed)
                    N = 32
                    x = np.r_[
                        np.arccos(rng.uniform(-1, 1, N)), rng.uniform(-np.pi, np.pi, N)
                    ]
                    fit = minimize(
                        free,
                        x,
                        args=(j, w),
                        jac=True,
                        method="L-BFGS-B",
                        options={"maxiter": 5000, "ftol": 1e-14, "gtol": 1e-7},
                    )
                    if not fit.success:
                        raise RuntimeError(fit.message)
                    n = director(fit.x)
                    turn = np.rad2deg(
                        np.arccos(np.clip((n[:-1] * n[1:]).sum(1), -1, 1))
                    ).mean()
                    order = np.linalg.eigvalsh(1.5 * n.T @ n / N - 0.5 * np.eye(3))[-1]
                    db.execute(
                        "insert or replace into eng_structure values(?,?,?,?,?,?,?)",
                        (j, w, seed, fit.fun, turn, order, abs(fit.jac).max()),
                    )
                    for thickness in [2.0, 10.0, 30.0]:
                        for wave in [450.0, 542.0, 650.0]:
                            R, T = maxwell(n, thickness, wave)
                            db.execute(
                                "insert or replace into eng_structure_optics values(?,?,?,?,?,?,?)",
                                (j, w, seed, thickness, wave, R, T),
                            )
        assert (
            db.execute(
                "select max(avg_bond_deg) from eng_structure where J2_J1=.15 and W_J1=0"
            ).fetchone()[0]
            < 0.2
        )


if __name__ == "__main__":
    main()
