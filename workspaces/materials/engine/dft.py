"""Independent PBE0/def2-SVP single points for the parent azo energy gate."""

import sqlite3
import time
from pyscf import dft, gto, lib
from refine_energy import relax
from discovery import DB


def main():
    lib.num_threads(3)
    with sqlite3.connect(DB, timeout=60) as db:
        db.execute(
            "create table if not exists eng_dft(smiles primary key,method,E_hartree,runtime_s)"
        )
        for sep in ["/", chr(92)]:
            s = "c1ccc(/N=N" + sep + "c2ccccc2)cc1"
            if db.execute("select 1 from eng_dft where smiles=?", (s,)).fetchone():
                continue
            start = time.perf_counter()
            mol = gto.M(
                atom=relax(s, geometry=True),
                unit="Angstrom",
                basis="def2-svp",
                verbose=0,
                max_memory=1000,
            )
            mf = dft.RKS(mol).density_fit()
            mf.xc = "pbe0"
            mf.grids.level = 2
            mf.conv_tol = 1e-8
            mf.kernel()
            if not mf.converged:
                raise RuntimeError("unconverged PBE0 SCF")
            db.execute(
                "insert into eng_dft values(?,?,?,?)",
                (
                    s,
                    "PBE0/def2-SVP DF on GFN2 optimized isolated geometry",
                    mf.e_tot,
                    time.perf_counter() - start,
                ),
            )
            db.commit()


if __name__ == "__main__":
    main()
