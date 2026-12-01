"""Three samplers on the same polar Curie-Weiss control with an exact macrostate reference."""

import json
import sqlite3
import numpy as np
from scipy.special import gammaln, logsumexp
from phase_service import HERE, DB, schema
from phase_sampling import ess


def benchmark(seed, n=96):
    rng = np.random.default_rng(seed)
    k = np.arange(n + 1)
    m = 2 * k / n - 1
    u = (
        -n * m * m / (2 * 0.84)
    )  # dimensionless energy; temperature relative to mean field Tc
    logp = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) - u
    exact = np.exp(logp - logsumexp(logp))

    def visit(idx, bias):
        # Uniform random single-molecule flip implicitly includes binomial multiplicity.
        j = idx + 1 if rng.random() < (n - idx) / n else idx - 1
        return j if np.log(rng.random()) < u[idx] - u[j] + bias[idx] - bias[j] else idx

    def observe(bias, steps):
        idx = rng.binomial(n, 0.5)
        seq = []
        for t in range(steps):
            idx = visit(idx, bias)
            if t >= steps // 4:
                seq.append(idx)
        return np.asarray(seq)

    def evaluate(p):
        core = abs(m) < 0.2
        outer = abs(m) > 0.5
        return dict(
            total_variation=float(abs(p - exact).sum() / 2),
            delta_F_kBT=float(-np.log(p[outer].sum() / p[core].sum()))
            if p[core].sum() and p[outer].sum()
            else None,
            positive_probability=float(p[m > 0].sum()),
        )

    zero = np.zeros(n + 1)
    # Uniform-cost trajectories here measure attempts, not physical time.
    steps = 16000
    direct = observe(zero, steps * 11)
    hist = lambda x: np.bincount(x, minlength=n + 1)
    centers = np.linspace(-1, 1, 11)
    b = 35 * (m[None, :] - centers[:, None]) ** 2
    hs = np.array([hist(observe(bi, steps)) for bi in b])
    weights = hs.sum(axis=1)
    counts = hs.sum(axis=0)
    f = np.zeros(len(b))
    for it in range(5000):
        p = counts * np.exp(
            -logsumexp(np.log(weights)[:, None] + f[:, None] - b, axis=0)
        )
        p /= p.sum()
        new = -np.log((np.exp(-b) * p).sum(axis=1))
        if np.max(abs((new - new[0]) - f)) < 1e-9:
            break
        f = new - new[0]
    else:
        raise ValueError("WHAM failed to converge")
    windows = hs / weights[:, None]
    overlap = np.minimum(windows[1:], windows[:-1]).sum(axis=1)
    # Well-tempered bias in kBT; freeze before equilibrium production/reweighting.
    idx = rng.binomial(n, 0.5)
    bias = zero.copy()
    for t in range(steps * 4):
        idx = visit(idx, bias)
        if t % 8 == 0:
            bias += (
                0.15
                * np.exp(-bias[idx] / 9)
                * np.exp(-0.5 * ((m - m[idx]) / 0.06) ** 2)
            )
    seq = observe(bias, steps * 7)
    weight = np.exp(bias - bias.max())
    meta = hist(seq) * weight
    meta /= meta.sum()
    weights_meta = weight[seq]
    return dict(
        seed=seed,
        N=n,
        attempts_per_method=steps * 11,
        exact=evaluate(exact),
        direct=evaluate(hist(direct) / len(direct)),
        umbrella=evaluate(p),
        frozen_meta=evaluate(meta),
        wham_iterations=it + 1,
        min_window_overlap=float(overlap.min()),
        local_signed_ESS=ess(m[direct]),
        meta_weight_only_ESS=float(weights_meta.sum() ** 2 / (weights_meta**2).sum()),
        meta_signed_trace_ESS=ess(m[seq]),
    )


if __name__ == "__main__":
    rows = [benchmark(seed) for seed in (173, 829)]
    with sqlite3.connect(DB, timeout=90) as db:
        schema(db)
        db.execute(
            "insert or replace into ph_evidence values(?,?)",
            ("bias-control-v1", json.dumps(rows)),
        )
    (HERE / "phase_bias.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows))
