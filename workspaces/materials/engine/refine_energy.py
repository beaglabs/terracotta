"""Gradient relaxation at GFN2. Retain stereochemistry and check a gas-phase holdout."""

from scipy.optimize import minimize
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from tblite.interface import Calculator
from interaction import aligned
from discovery import DB
import sqlite3


def relax(s, geometry=False):
    z, x = aligned(s)
    calc = Calculator("GFN2-xTB", z, x / 0.5291772109)
    calc.set("verbosity", 0)
    calc.set("accuracy", 0.05)
    prev = None

    def obj(v):
        nonlocal prev
        calc.update(positions=v.reshape(-1, 3))
        prev = calc.singlepoint(prev)
        return float(prev.get("energy")), prev.get("gradient").ravel()

    fit = minimize(
        obj,
        (x / 0.5291772109).ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1600, "maxcor": 20, "ftol": 2e-12, "gtol": 3e-5},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    m = Chem.AddHs(Chem.MolFromSmiles(s))
    conf = Chem.Conformer(len(z))
    conf.SetPositions(fit.x.reshape(-1, 3) * 0.5291772109)
    m.AddConformer(conf)
    atoms = m.GetSubstructMatch(Chem.MolFromSmarts("[c]-[N]=[N]-[c]"))
    angle = abs(rdMolTransforms.GetDihedralDeg(m.GetConformer(), *atoms))
    if geometry:
        return list(zip(z.tolist(), (fit.x.reshape(-1, 3) * 0.5291772109).tolist()))
    return fit.fun * 627.509474, angle, float(abs(fit.jac).max())


def main():
    with sqlite3.connect(DB, timeout=90) as db:
        db.execute(
            "create table if not exists eng_relaxed(smiles primary key,gap_kcal_mol,dihedral_E,dihedral_Z,max_gradient_Eh_bohr)"
        )
        forms = ["c1ccc(/N=N/c2ccccc2)cc1"] + [
            s for (s,) in db.execute("select smiles from eng_proxy_front")
        ]
        for s in forms:
            if db.execute("select 1 from eng_relaxed where smiles=?", (s,)).fetchone():
                continue
            e, a, g = relax(s)
            z, b, h = relax(s.replace("N=N/", "N=N" + chr(92)))
            if a < 90 or b > 90:
                raise ArithmeticError("isomer interconverted")
            db.execute(
                "insert into eng_relaxed values(?,?,?,?,?)", (s, z - e, a, b, max(g, h))
            )
            db.commit()


if __name__ == "__main__":
    main()
