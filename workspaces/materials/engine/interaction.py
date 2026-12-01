"""Gas-phase validation and orientation-resolved interaction probes. Frozen monomers."""

import json
import sqlite3
import numpy as np
from scipy.spatial.distance import cdist
from rdkit import Chem
from rdkit.Chem import AllChem
from tblite.interface import Calculator
from sklearn.linear_model import Ridge
from discovery import DB, ROOT


def energy(z, x):
    calc = Calculator("GFN2-xTB", np.array(z), np.array(x) / 0.5291772109)
    calc.set("verbosity", 0)
    return calc.singlepoint().get("energy") * 627.509474


def aligned(smiles):
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 29
    ids = list(AllChem.EmbedMultipleConfs(m, numConfs=5, params=params))
    optimized = AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=600)
    best = min((val, i) for i, (status, val) in zip(ids, optimized) if not status)[1]
    xyz = m.GetConformer(best).GetPositions()
    coords = xyz - xyz[: m.GetNumHeavyAtoms()].mean(0)
    axes = np.linalg.svd(coords[: m.GetNumHeavyAtoms()], full_matrices=False)[2]
    if np.linalg.det(axes) < 0:
        axes[-1] *= -1
    return np.array([a.GetAtomicNum() for a in m.GetAtoms()]), coords @ axes.T


def run():
    dataset = json.loads((ROOT / "s66.json").read_text())
    pt = Chem.GetPeriodicTable()
    features = []
    targets = []
    train = []
    with sqlite3.connect(DB) as db:
        db.execute(
            "create table if not exists eng_s66(id integer primary key,name text,reference_kcal real,xtb_kcal real,fit_kcal real,split text)"
        )
        db.execute(
            "create table if not exists eng_contacts(host,guest,isomer,orientation,frozen_kcal,closest_heavy_A,primary key(host,guest,isomer,orientation))"
        )
        values = []
        for idx, d in dataset.items():
            fragments = d["fragments"]
            z = [
                np.array([pt.GetAtomicNumber(a[0]) for a in part]) for part in fragments
            ]
            x = [np.array([a[1:] for a in part]) for part in fragments]
            # A conservative disjoint split: train on systems without any aromatic ring,
            # hold out every dimer containing a named aromatic scaffold.
            aromatic = any(
                n in d["name"].lower() for n in ["benzene", "pyridine", "uracil"]
            )
            observed = db.execute(
                "select xtb_kcal from eng_s66 where id=?", (int(idx),)
            ).fetchone()
            xtb = (
                observed[0]
                if observed
                else energy(np.concatenate(z), np.concatenate(x))
                - sum(energy(i, j) for i, j in zip(z, x))
            )
            # An invariant intermolecular interaction surrogate: elemental pair distributions.
            dist = cdist(*x)
            lo = np.minimum(z[0][:, None], z[1])
            hi = np.maximum(z[0][:, None], z[1])
            f = [
                np.exp(-(((dist[(lo == a) & (hi == b)] - r) / 0.7) ** 2)).sum()
                for a in [1, 6, 7, 8]
                for b in [1, 6, 7, 8]
                if a <= b
                for r in [2.0, 3.0, 4.0, 5.0, 6.0]
            ]
            features.append(f)
            targets.append(d["interaction_kcal_mol"])
            train.append(not aromatic)
            values.append((int(idx), d["name"], targets[-1], xtb))
        X = np.array(features)
        y = np.array(targets)
        tr = np.array(train)
        fit = Ridge(alpha=1.0, fit_intercept=False).fit(X[tr], y[tr])
        for row, pred, is_train in zip(values, fit.predict(X), tr):
            db.execute(
                "insert or replace into eng_s66 values(?,?,?,?,?,?)",
                (*row, pred, "fit" if is_train else "unseen aromatic"),
            )
        host = "COc1ccc(C(=O)Oc2ccc(C(=O)Oc3ccc([N+](=O)[O-])cc3)cc2)c(OC)c1"
        zh, xh = aligned(host)
        eh = energy(zh, xh)
        for (guest,) in db.execute("select smiles from eng_proxy_front").fetchall():
            for state, guest_form in [
                ("E", guest),
                ("Z", guest.replace("N=N/", "N=N" + chr(92))),
            ]:
                zg, x = aligned(guest_form)
                mon = eh + energy(zg, x)
                for label, signs in [
                    ("parallel", [1, 1, 1]),
                    ("antiparallel", [-1, 1, -1]),
                ]:
                    if db.execute(
                        "select 1 from eng_contacts where host=? and guest=? and isomer=? and orientation=?",
                        (host, guest, state, label),
                    ).fetchone():
                        continue
                    g = x * np.array(signs)
                    g[:, 2] += xh[:, 2].max() - g[:, 2].min() + 4
                    # Rigid approach from separated molecules to the first 3.6 A heavy-atom contact.
                    for _ in range(120):
                        closest = cdist(xh[zh > 1], g[zg > 1]).min()
                        if closest <= 3.6:
                            break
                        g[:, 2] -= 0.05
                    db.execute(
                        "insert into eng_contacts values(?,?,?,?,?,?)",
                        (
                            host,
                            guest,
                            state,
                            label,
                            energy(np.r_[zh, zg], np.vstack([xh, g])) - mon,
                            closest,
                        ),
                    )


if __name__ == "__main__":
    run()
