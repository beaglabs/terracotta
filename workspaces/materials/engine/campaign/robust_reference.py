"""Independent finite-basis counterpoise reference on F7-relevant fragments plus S66 geometry pairs."""

from itertools import combinations
import sqlite3
import numpy as np
from pyscf import gto, scf, mp, lib
from conformers import geometry
from library import DB
from pairs import contact, energy
from rdkit import Chem


def mp2(z, x, ghost):
    symbol = Chem.GetPeriodicTable().GetElementSymbol
    atoms = [
        (("ghost-" if g else "") + symbol(int(n)), r) for n, r, g in zip(z, x, ghost)
    ]
    mol = gto.M(
        atom=atoms, basis="def2-svpd", verbose=0, max_memory=800, unit="Angstrom"
    )
    hf = scf.RHF(mol).density_fit()
    hf.conv_tol = 1e-8
    hf.kernel()
    if not hf.converged:
        raise RuntimeError("unconverged fragment HF")
    calc = mp.MP2(hf).density_fit()
    calc.kernel(with_t2=False)
    return calc.e_tot * 627.509474


def main():
    lib.num_threads(1)
    with sqlite3.connect(DB, timeout=120) as db:
        db.execute(
            "create table if not exists rb_quantum_reference(pair,angle,offset,xtb,cp_dfmp2,primary key(pair,angle,offset))"
        )
        db.execute(
            "create table if not exists rb_s66_gap(complex1,complex2,reference_gap,xtb_gap,primary key(complex1,complex2))"
        )
        for p, q in combinations(
            db.execute("select name,reference_kcal,xtb_kcal from eng_s66"), 2
        ):
            if p[0].split(",")[0] != q[0].split(",")[0]:
                continue
            db.execute(
                "insert or ignore into rb_s66_gap values(?,?,?,?)",
                (p[0], q[0], p[1] - q[1], p[2] - q[2]),
            )
        db.commit()
        for a, b in [("Fc1ccccc1", "COC=O")]:
            z, x, *_ = geometry(a, 27)
            zz, y, *_ = geometry(b, 35)
            mon = energy("GFN2-xTB", z, x) + energy("GFN2-xTB", zz, y)
            atoms = np.r_[z, zz]
            mask = np.arange(len(atoms)) < len(z)
            for ang, offset in [(0, -1.5), (0, 1.5), (90, -1.5), (90, 1.5)]:
                pair = a + " + " + b
                if db.execute(
                    "select 1 from rb_quantum_reference where pair=? and angle=? and offset=?",
                    (pair, ang, offset),
                ).fetchone():
                    continue
                pose = contact(z, x, zz, y, ang, offset)
                coords = np.vstack((x, pose))
                xtb = energy("GFN2-xTB", atoms, coords) - mon
                independent = (
                    mp2(atoms, coords, np.zeros(len(atoms), bool))
                    - mp2(atoms, coords, mask)
                    - mp2(atoms, coords, ~mask)
                )
                db.execute(
                    "insert into rb_quantum_reference values(?,?,?,?,?)",
                    (pair, ang, offset, xtb, independent),
                )
                db.commit()


if __name__ == "__main__":
    main()
