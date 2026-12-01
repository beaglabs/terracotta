"""Conservative Pareto comparison over an energy-window conformer ensemble."""

import sqlite3
from rdkit import Chem
from rdkit.Chem import AllChem
from tblite.interface import Calculator
import numpy as np
from discovery import DB


def ensemble(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    p = AllChem.ETKDGv3()
    p.randomSeed = 29
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=5, params=p))
    opts = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=600)
    valid = [(i, e) for i, (status, e) in zip(ids, opts) if status == 0]
    emin = min(e for _, e in valid)
    out = []
    for i, e in valid:
        if e > emin + 3:
            continue
        x = mol.GetConformer(i).GetPositions()
        calc = Calculator(
            "GFN2-xTB",
            np.array([a.GetAtomicNum() for a in mol.GetAtoms()]),
            x / 0.5291772109,
        )
        calc.set("verbosity", 0)
        y = calc.singlepoint()
        xyz = x[: mol.GetNumHeavyAtoms()]
        out.append(
            [
                np.linalg.norm(y.get("dipole")) * 2.541746,
                np.linalg.norm(xyz[:, None] - xyz, axis=-1).max(),
            ]
        )
    return np.array(out)


def main():
    with sqlite3.connect(DB, timeout=90) as db:
        db.execute(
            "create table if not exists eng_proxy_bounds(smiles primary key,nE,nZ,dmu_lo,dmu_hi,dspan_lo,dspan_hi)"
        )
        for (s,) in db.execute(
            "select smiles from eng_candidates where status='refined' and smiles not in (select smiles from eng_proxy_bounds)"
        ).fetchall():
            e = ensemble(s)
            z = ensemble(s.replace("N=N/", "N=N" + chr(92)))
            d = np.abs(e[:, None, :] - z).reshape(-1, 2)
            db.execute(
                "insert into eng_proxy_bounds values(?,?,?,?,?,?,?)",
                (
                    s,
                    len(e),
                    len(z),
                    d[:, 0].min(),
                    d[:, 0].max(),
                    d[:, 1].min(),
                    d[:, 1].max(),
                ),
            )
            db.commit()
        db.execute("""create view if not exists eng_candidate_decisions as select a.*, case when exists
        (select 1 from eng_proxy_bounds b where b.dmu_lo>a.dmu_hi and b.dspan_lo>a.dspan_hi)
        then 'prune from proxy refinements' else 'retain under sampled uncertainty' end decision from eng_proxy_bounds a""")


if __name__ == "__main__":
    main()
