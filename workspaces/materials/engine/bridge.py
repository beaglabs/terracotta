"""Finite-temperature orientational chain driven by quantum contact scans; no imposed twist."""

import sqlite3
import numpy as np
from scipy.special import logsumexp
from organization import maxwell, ROOT


def main():
    with sqlite3.connect(ROOT.parent / "polar_fluids/materials.sqlite") as db:
        scan = list(
            db.execute(
                "select azimuth_deg,offset_A,energy_kcal,vertical_A from eng_pair_scan order by azimuth_deg,offset_A"
            )
        )
        energy = np.array([r[2] for r in scan]).reshape(12, 3)
        spacing = np.array([r[3] for r in scan]).reshape(12, 3)
        db.execute(
            "create table if not exists eng_bridge(T_C,seed,polar_order,nematic_planar,mean_signed_bond_rad,R542,T542,mean_step_nm,primary key(T_C,seed))"
        )
        for temp in [15, 25, 35]:
            rt = (273.15 + temp) * 0.00198720426
            # Equal prior for three registries; enforce achiral parity for the unbiased ensemble.
            logw = logsumexp(-energy / rt, axis=1)
            logw = np.logaddexp(logw, logw[(-np.arange(12)) % 12]) - np.log(2)
            weights = np.exp(logw - logsumexp(logw))
            cond = np.exp(-energy / rt - logsumexp(-energy / rt, axis=1)[:, None])
            for seed in range(6):
                rng = np.random.default_rng(seed)
                bonds = rng.choice(12, p=weights, size=127)
                z = [spacing[b, rng.choice(3, p=cond[b])] for b in bonds]
                phase = (
                    rng.uniform(0, 2 * np.pi) + np.r_[0, np.cumsum(bonds) * np.pi / 6]
                )
                n = np.stack(
                    [np.cos(phase), np.sin(phase), np.zeros(len(phase))], axis=1
                )
                # Effective equal slice thickness set by the mean calculated contact distance.
                dz = np.mean(z) / 10
                R, T = maxwell(n, dz, 542.0)
                db.execute(
                    "insert or replace into eng_bridge values(?,?,?,?,?,?,?,?)",
                    (
                        temp,
                        seed,
                        abs(np.exp(1j * phase).mean()),
                        abs(np.exp(2j * phase).mean()),
                        np.mean(np.sin(bonds * np.pi / 6)),
                        R,
                        T,
                        dz,
                    ),
                )


if __name__ == "__main__":
    main()
