"""Test the production replica-exchange code against full 2x2x2 enumeration."""

import itertools
import numpy as np
from phase_sampling import summarize


def run():
    spins = np.array(list(itertools.product((-1, 1), repeat=8))).reshape(-1, 2, 2, 2)
    energy = -sum(
        (spins * np.roll(spins, 1, axis=ax)).sum(axis=(1, 2, 3)) for ax in (1, 2, 3)
    )
    w = np.exp(-energy / 4.5)
    target = np.average(abs(spins.mean(axis=(1, 2, 3))), weights=w)
    mean_e = np.average(energy / 8, weights=w)
    for seed in (173, 829):
        r = summarize(8, seed, 8192)
        assert abs(r["mean_abs_m"] - target) < max(0.012, 5 * r["se"])
        assert abs(r["mean_energy_per_site"] - mean_e) < 0.065
    return float(target), float(mean_e)


if __name__ == "__main__":
    print(run())
