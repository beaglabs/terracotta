"""Compute a torsional contact potential for polar RM734 without sourcing a helix pitch."""

import sqlite3
import numpy as np
from scipy.spatial.distance import cdist
from interaction import aligned, energy
from discovery import DB


def main():
    with sqlite3.connect(DB) as db:
        db.execute(
            "create table if not exists eng_pair_scan(host,azimuth_deg,offset_A,energy_kcal,vertical_A,primary key(host,azimuth_deg,offset_A))"
        )
        host = db.execute(
            "select structural_record from structures where material='RM734'"
        ).fetchone()[0]
        z, x = aligned(host)
        mon = energy(z, x)
        for angle in range(0, 360, 30):
            a = np.deg2rad(angle)
            rot = np.array(
                [[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]
            )
            for offset in [-2.0, 0.0, 2.0]:
                if db.execute(
                    "select 1 from eng_pair_scan where host=? and azimuth_deg=? and offset_A=?",
                    (host, angle, offset),
                ).fetchone():
                    continue
                other = x @ rot
                other[:, 0] += offset
                # Determine the first heavy-atom vdw contact on a vertical approach analytically.
                A = x[z > 1]
                B = other[z > 1]
                horizontal = cdist(A[:, :2], B[:, :2]) ** 2
                dz = (
                    A[:, None, 2]
                    - B[None, :, 2]
                    + np.sqrt(np.maximum(0, 3.6**2 - horizontal))
                )
                vert = float(np.max(dz[horizontal <= 3.6**2]))
                other[:, 2] += vert
                value = energy(np.r_[z, z], np.vstack((x, other))) - 2 * mon
                db.execute(
                    "insert into eng_pair_scan values(?,?,?,?,?)",
                    (host, angle, offset, value, vert),
                )


if __name__ == "__main__":
    main()
