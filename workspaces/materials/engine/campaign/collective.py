"""Alternating host/guest orientational chains with free and competing liquid interfaces."""

import sqlite3
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from library import DB


def chain(v, rt, pin=0.0, seed=135, length=48, draws=6000):
    # Angle rings represent coplanar orientational states. Effective potential in kcal/mol.
    angle = np.arange(8) * np.pi / 4
    index = np.arange(8)
    diff = (index[None, :] - index[:, None]) % 8
    left = -pin * np.cos(2 * angle)
    right = -pin * np.cos(2 * (angle - np.pi / 2))
    kernel = np.exp(-(v[diff] - v.min()) / rt)
    # Reverse bond samples B→A using the transpose of the A→B kernel.
    transitions = [kernel if j % 2 == 0 else kernel.T for j in range(length - 1)]
    back = [None] * length
    back[-1] = np.exp(-right / rt)
    for j in reversed(range(length - 1)):
        back[j] = transitions[j] @ back[j + 1]
        back[j] /= back[j].max()

    def norm(p):
        return p / p.sum(-1, keepdims=True)

    mu = norm(np.exp(-left / rt) * back[0])
    rng = np.random.default_rng(seed)
    state = rng.choice(8, draws, p=mu)
    phasor = np.exp(2j * angle[state])
    polar = np.exp(1j * angle[state])
    analytic = 0.0
    empirical = np.zeros(draws)
    for j, k in enumerate(transitions):
        probs = norm(k * back[j + 1][None, :])
        joint = mu[:, None] * probs
        analytic += (joint * np.cos(2 * angle[diff])).sum()
        nxt = (
            (rng.random(draws)[:, None] > np.cumsum(probs, axis=1)[state])
            .sum(1)
            .clip(max=7)
        )
        empirical += np.cos(2 * (angle[nxt] - angle[state]))
        phasor += np.exp(2j * angle[nxt])
        polar += np.exp(1j * angle[nxt])
        mu = mu @ probs
        state = nxt
    analytic /= length - 1
    empirical /= length - 1
    se = empirical.std() / np.sqrt(draws)
    if abs(empirical.mean() - analytic) > 6 * se + 1e-7:
        raise ArithmeticError("Monte Carlo and exact transfer disagreement")
    return (
        float(np.abs(phasor / length).mean()),
        float(np.abs(polar / length).mean()),
        analytic,
        float(empirical.mean()),
        se,
    )


def mean_field(T, tc):
    # Maier-Saupe mean field with coexistence U/kBT_NI=4.54146.
    x, w = np.polynomial.legendre.leggauss(160)
    p = (3 * x * x - 1) / 2
    coupling = 4.54146 * tc / T
    F = lambda s: coupling * s * s / 2 - logsumexp(np.log(w / 2) + coupling * s * p)
    res = minimize_scalar(F, bounds=(0.25, 1), method="bounded")
    return res.x if res.fun < F(0) else 0.0


def main(wave):
    with sqlite3.connect(DB, timeout=120) as db:
        db.execute(
            "create table if not exists ls_collective(wave,id,T_K,pin_over_kT,registry,axis_order,polar_order,exact_bond,mc_bond,mc_se,primary key(wave,id,T_K,pin_over_kT,registry))"
        )
        db.execute(
            "create table if not exists ls_host_test(material,T_K,empirical_fit,prediction,description,primary key(material,T_K))"
        )
        # Published 5CB clearing point and one optical scale at 25 C; remaining temperatures test only shape.
        tc = 306.6
        fit = lambda t: 0.3505 * (1 - t / tc) ** 0.1889
        factor = fit(298.15) / mean_field(298.15, tc)
        for t in [296.15, 298.15, 300.15, 302.15, 304.15, 305.65]:
            db.execute(
                "insert or replace into ls_host_test values(?,?,?,?,?)",
                (
                    "5CB",
                    t,
                    fit(t),
                    factor * mean_field(t, tc),
                    "589 nm; compare with published Haller fit, independently fixed U from clearing point, scale at 298.15 K",
                ),
            )
        baseline = chain(np.zeros(8), 0.5925)
        assert abs(baseline[2]) < 1e-12
        keys = db.execute(
            "select id from ls_quantum_queue where wave=? and priority<10", (wave,)
        ).fetchall()
        for (k,) in keys:
            rows = db.execute(
                "select angle_deg,offset_A,gfn2_kcal from ls_pairs where id=? and offset_A<>0 order by angle_deg,offset_A",
                (k,),
            ).fetchall()
            if len(rows) != 16:
                continue
            E = np.array([r[2] for r in rows]).reshape(8, 2)
            for t in [288.15, 298.15, 308.15]:
                rt = 0.00198720426 * t
                for label, v in [
                    ("offset -1.5 A", E[:, 0]),
                    ("offset +1.5 A", E[:, 1]),
                    (
                        "equal registry prior",
                        -rt * (logsumexp(-E / rt, axis=1) - np.log(2)),
                    ),
                ]:
                    for pin in [0.0, 1.0]:
                        result = chain(v, rt, pin * rt)
                        db.execute(
                            "insert or replace into ls_collective values(?,?,?,?,?,?,?,?,?,?)",
                            (wave, k, t, pin, label, *result),
                        )
            db.commit()


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
