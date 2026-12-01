"""Independent-start and detailed-balance diagnostics for the constrained polar model."""

from pathlib import Path
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
SHAPES = {
    8: (2, 2, 2),
    96: (4, 4, 6),
    256: (4, 8, 8),
    512: (8, 8, 8),
    1024: (8, 8, 16),
    4096: (16, 16, 16),
}


def binary():
    source = HERE / "phase_sampler.cpp"
    dest = Path(tempfile.gettempdir()) / (
        "terracotta-phase-" + hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    )
    if not dest.exists():
        tmp = dest.with_suffix(f".{os.getpid()}")
        subprocess.run(
            ["c++", "-std=c++17", "-O3", str(source), "-o", str(tmp)], check=True
        )
        tmp.replace(dest)
    return dest


def ess(x):
    y = x - x.mean()
    if np.sum(y * y) == 0:
        return 0.0
    f = np.fft.rfft(y, 2 * len(y))
    ac = np.fft.irfft(f * f.conj())[: len(y)]
    ac /= ac[0]
    pairs = ac[1 : 1 + 2 * ((len(ac) - 1) // 2)].reshape(-1, 2).sum(axis=1)
    stop = next((i for i, p in enumerate(pairs) if p <= 0), len(pairs))
    return float(len(x) / max(1, 1 + 2 * np.minimum.accumulate(pairs[:stop]).sum()))


def transitions(x):
    bands = np.sign(np.where(abs(x) >= 0.3, x, 0))
    visited = bands[bands != 0]
    return int(np.count_nonzero(np.diff(visited)))


def summarize(n, seed, sweeps):
    exe = binary()
    start = time.monotonic()
    p = subprocess.run(
        [str(exe), *map(str, (*SHAPES[n], sweeps, seed))],
        capture_output=True,
        text=True,
        check=True,
    )
    m, loc, e, trips, cold, hot = np.loadtxt(io.StringIO(p.stdout)).T
    m /= n
    loc /= n
    accept, replicas = map(float, p.stderr.split())
    effective = ess(abs(m))
    # Free energy of high-|m| relative to low-|m|, excluding the transition region.
    high = abs(m) >= 0.4
    low = abs(m) <= 0.2
    df = float(-np.log(high.sum() / low.sum())) if high.any() and low.any() else None
    block_estimates = []
    for a, b in zip(np.array_split(high, 8), np.array_split(low, 8)):
        if a.any() and b.any():
            block_estimates.append(float(-np.log(a.sum() / b.sum())))
    df_se = (
        float(np.std(block_estimates, ddof=1) / np.sqrt(8))
        if len(block_estimates) == 8
        else None
    )
    return dict(
        n=n,
        seed=seed,
        sweeps=sweeps,
        seconds=time.monotonic() - start,
        replicas=int(replicas),
        mean_abs_m=float(abs(m).mean()),
        mean_energy_per_site=float(e.mean() / n),
        se=float(np.std(abs(m)) / np.sqrt(max(1, effective))),
        ess=effective,
        local_ess=ess(abs(loc)),
        sign_transitions=transitions(m),
        local_sign_transitions=transitions(loc),
        min_swap_acceptance=accept,
        round_trips=int(trips[-1]),
        delta_F_kBT=df,
        delta_F_block_se=df_se,
        abs_m_cold=float(abs(cold).mean() / n),
        abs_m_hot=float(abs(hot).mean() / n),
        susceptibility_reduced=float(n * m.var() / 4.5),
        mixing_gate=bool(
            effective >= 100
            and ess(m) >= 100
            and trips[-1] >= 5
            and df_se is not None
            and df_se <= 0.25
        ),
    )


if __name__ == "__main__":
    print(json.dumps(summarize(*map(int, sys.argv[1:])), allow_nan=False))
