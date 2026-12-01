"""Material-specific variational six-orientation rotor model with molecular contact uncertainties.
Equivalent bipartite molecular-field approximation, no selected director or polar initial texture.
"""

import argparse
import json
import sqlite3
import time
import numpy as np
from phase_service import DB, HERE, schema

KV = 0.001987204259  # kcal/mol/K
DIRECTIONS = np.vstack([np.eye(3), -np.eye(3)])
DOT = DIRECTIONS @ DIRECTIONS.T
P2 = (3 * DOT**2 - 1) / 2
PAIRS = [("DIO", "DIO"), ("DIO", "C1"), ("C1", "C1")]


def calibrate(db):
    fits = []
    for a, b in PAIRS:
        rs = np.array(
            db.execute(
                "select cosine,energy_kcal from rb_trans_contacts where a=? and b=? order by rep,bin",
                (a, b),
            ).fetchall()
        ).reshape(4, 8, 2)
        fits.append(
            [
                np.linalg.lstsq(
                    np.stack([np.ones(8), -u, -(3 * u * u - 1) / 2], axis=1),
                    e,
                    rcond=None,
                )[0][1:]
                for u, e in rs.transpose(0, 2, 1)
            ]
        )
    return np.asarray(fits)


def inputs(fits, variants=("frozen-contact", "DIO-calibrated-axial")):
    rng = np.random.default_rng(932)
    keys = []
    energies = []
    initials = []
    comps = []
    temps = []
    # Aggregate over packings plus four stratified contact sensitivity draws.
    for variant in variants:
        for case in [-1, 0, 1, 2, 3]:
            coeff = fits.mean(axis=1) if case == -1 else fits[:, case, :].copy()
            if variant in ("DIO-calibrated-axial", "DIO-two-channel"):
                # Restrained parallel nematic mean-field critical point z J_DD = kB*T_c.
                # Transfer the scalar disparity as an explicit common offset to J1 for all pairs.
                coeff = coeff.copy()
                coeff[:, 0] += KV * (273.15 + 64.7) / 6 - coeff[0, 0]
            if variant == "DIO-two-channel":
                # Orientational axes form a 3-state mean-field Potts model in the unpolarized sector.
                # First-order I/N coexistence z*(3 J2/2)/(kB*T)=4 ln 2.
                coeff[:, 1] += (
                    4 * np.log(2) * KV * (273.15 + 173.6) / (6 * 1.5) - coeff[0, 1]
                )
            v = -coeff[:, 0, None, None] * DOT - coeff[:, 1, None, None] * P2
            blocks = np.block([[v[0], v[1]], [v[1], v[2]]])
            for x in [0, 0.3, 1]:  # C1 mole fraction
                for temp in (15, 25, 35, 65, 90, 105, 155, 185):
                    for seed in range(3):
                        keys.append((variant, case, x, temp, seed))
                        energies.append(blocks)
                        temps.append(KV * (273.15 + temp))
                        p = rng.uniform(0.2, 1.8, size=(2, 2, 6))
                        initials.append(p / p.sum(axis=-1, keepdims=True))
                        comps.append([1 - x, x])
    return keys, *[
        np.array(arr, dtype=np.float32) for arr in (energies, temps, initials, comps)
    ]


def solve(data, device):
    keys, energies, temps, initials, comps = data
    if device == "gpu":
        import mlx.core as xp

        xp.set_default_device(xp.gpu)
        if not xp.metal.is_available():
            raise RuntimeError("Metal GPU unavailable")
    else:
        xp = np
    kernel, kT, p, x = [xp.array(d) for d in (energies, temps, initials, comps)]
    kT = kT[:, None, None, None]

    def update(p):
        other = xp.stack([p[:, 1], p[:, 0]], axis=1) * x[:, None, :, None]
        field = 6 * (other.reshape(-1, 2, 12) @ kernel).reshape(-1, 2, 2, 6)
        logit = -field / kT
        q = xp.exp(logit - xp.max(logit, axis=-1, keepdims=True))
        target = q / xp.sum(q, axis=-1, keepdims=True)
        return target

    # Underrelax to avoid two-sublattice fixed-point oscillations.
    start = time.monotonic()
    if device == "gpu":
        update = xp.compile(update)
    for i in range(1200):
        target = update(p)
        p = 0.75 * p + 0.25 * target
        if i % 25 == 24:
            diff = xp.max(xp.abs(p - target))
            if float(diff.item()) < 1e-5:
                break
    p = np.array(p)
    residual = np.abs(p - np.array(update(xp.array(p)))).max(axis=(1, 2, 3))
    pop = comps[:, None, :, None] * p
    ent = (pop * np.log(np.maximum(p, 1e-30))).sum(axis=(1, 2, 3)) / 2
    en = 3 * np.einsum(
        "bi,bij,bj->b", pop[:, 0].reshape(-1, 12), energies, pop[:, 1].reshape(-1, 12)
    )
    polar = pop.sum(axis=2) @ DIRECTIONS
    fer = np.linalg.norm(polar.mean(axis=1), axis=-1)
    af = np.linalg.norm((polar[:, 0] - polar[:, 1]) / 2, axis=-1)
    axis = pop.sum(axis=2).mean(axis=1)
    nem = (1.5 * (axis[:, :3] + axis[:, 3:]) - 0.5).max(axis=1)
    return np.stack(
        [en + temps * ent, fer, af, nem, residual], axis=1
    ), time.monotonic() - start


def run(device):
    with sqlite3.connect(DB, timeout=90) as db:
        data = inputs(calibrate(db))
        out, wall = solve(data, device)
        if device == "gpu":
            sample = [v[::23] for v in data]
            oracle, cpu_time = solve(sample, "cpu")
            errors = abs(oracle - out[::23]).max(axis=0)
            # Axis degeneracy may rotate solutions; compare only invariants. Refuse persistence on mismatch.
            if max(errors) > 0.005:
                raise ValueError(f"Metal cross-check failed {errors}")
        else:
            errors = None
            cpu_time = None
        rows = []
        for i in range(0, len(out), 3):
            indices = np.arange(i, i + 3)[out[i : i + 3, 4] < 1e-4]
            group = data[0][i][:4]
            if not len(indices):
                rows.append([*group, 0, None, None, None, None, None])
                continue
            best = indices[np.argmin(out[indices, 0])]
            rows.append(
                [
                    *group,
                    len(indices),
                    *out[best, :4].tolist(),
                    float(np.ptp(out[indices, 0])),
                ]
            )
        result = dict(
            device=device,
            seconds=wall,
            cases=len(out),
            cpu_check_seconds=cpu_time,
            max_cpu_diff=None if errors is None else errors.tolist(),
            columns=[
                "model",
                "packing",
                "C1_mol_fraction",
                "C",
                "converged_starts",
                "F_kcal_mol",
                "polar",
                "staggered",
                "nematic",
                "F_start_span",
            ],
            contacts="rb_trans_contacts; 4 packing replicates per pair; 8 cosine bins each",
            rows=rows,
        )
        schema(db)
        db.execute(
            "insert or replace into ph_evidence values(?,?)",
            ("rotors-v1/" + device, json.dumps(result)),
        )
        (HERE / ("phase_rotors_" + device + ".json")).write_text(
            json.dumps(result, indent=1) + "\n"
        )
        print({k: v for k, v in result.items() if k not in ("rows", "columns")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cpu", "gpu"])
    run(parser.parse_args().device)
