"""Persistent active learning of molecular proxies. No calculated label is an experiment."""

from pathlib import Path
from itertools import product
import argparse
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from tblite.interface import Calculator
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

ROOT = Path(__file__).resolve().parent
DB = ROOT.parent / "polar_fluids/materials.sqlite"
SOURCE = "https://cccbdb.nist.gov/diplistx.asp"
BENCH = {
    "CC#N": 3.919,
    "Fc1ccccc1": 1.600,
    "O=[N+]([O-])c1ccccc1": 4.220,
    "COc1ccccc1": 1.262,
}


def molecule(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 29
    ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=5, params=params))
    results = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=600)
    valid = [(v, i) for i, (status, v) in zip(ids, results) if not status]
    if not valid:
        raise ValueError("No converged conformer")
    xyz = mol.GetConformer(min(valid)[1]).GetPositions()
    calc = Calculator(
        "GFN2-xTB",
        np.array([a.GetAtomicNum() for a in mol.GetAtoms()]),
        xyz / 0.5291772109,
    )
    calc.set("verbosity", 0)
    result = calc.singlepoint()
    atoms = xyz[: mol.GetNumHeavyAtoms()]
    return float(np.linalg.norm(result.get("dipole")) * 2.541746), float(
        np.max(np.linalg.norm(atoms[:, None] - atoms, axis=2))
    )


def descriptors(smiles):
    m = Chem.MolFromSmiles(smiles)
    return [
        Descriptors.MolWt(m) / 400,
        Descriptors.TPSA(m) / 80,
        Descriptors.MolLogP(m) / 5,
        sum(a.GetAtomicNum() == 9 for a in m.GetAtoms()) / 2,
        float("@" in smiles),
        Descriptors.NumRotatableBonds(m) / 10,
    ]


def offspring(db, pool):
    # Retain lineage across runs and mutate the frontier only after each batch is exhausted.
    db.execute(
        "create table if not exists eng_lineage(child primary key,parent,mutation)"
    )
    for (s,) in db.execute("select child from eng_lineage"):
        pool[s] = descriptors(s)
    seen = set(s for (s,) in db.execute("select smiles from eng_candidates"))
    if pool.keys() - seen:
        return
    seeds = list(
        db.execute(
            "select smiles from eng_candidates a where status='refined' and not exists (select 1 from eng_candidates b where b.status='refined' and abs(b.muE-b.muZ)>abs(a.muE-a.muZ) and abs(b.spanE-b.spanZ)>abs(a.spanE-a.spanZ)) order by smiles"
        )
    )
    for (parent,) in seeds:
        children = [
            ("opposite-core fluorination", parent.replace("c2ccc(", "c2c(F)cc(")),
            ("thioether tail", parent.replace("(OC", "(SC")),
            ("ether tail", parent.replace("(SC", "(OC")),
            ("opposite core substitution", parent.replace("cc2)", "c(F)c2)")),
            ("extend terminal chain", parent.replace("CC)", "CCC)", 1)),
        ]
        for label, child in children:
            mol = Chem.MolFromSmiles(child) if child != parent else None
            if mol is None or child in pool or mol.GetNumHeavyAtoms() > 34:
                continue
            db.execute(
                "insert or ignore into eng_lineage values(?,?,?)",
                (child, parent, label),
            )
            pool[child] = descriptors(child)


def library():
    pool = {}
    for head, tail, side in product(
        ["N#C", "F", "CO", "O=[N+]([O-])"],
        ["OCCC", "OCCCCC", "OC[C@H](C)CC"],
        ["", "(F)"],
    ):
        stem = f"{head}c1ccc(/N=N/c2ccc({tail})cc2)c{side}c1"
        m = Chem.MolFromSmiles(stem)
        if m is None:
            continue
        pool[stem] = descriptors(stem)
    return pool


def main(steps):
    pool = library()
    with sqlite3.connect(DB, timeout=60) as db:
        db.execute(
            "create table if not exists eng_candidates(smiles primary key,status,muE,muZ,spanE,spanZ,runtime_s,source)"
        )
        db.execute(
            "create table if not exists eng_validation(task,item,measured,predicted,source,method,primary key(task,item))"
        )
        for s, value in BENCH.items():
            if not db.execute(
                "select 1 from eng_validation where task='dipole_D' and item=?", (s,)
            ).fetchone():
                pred, _ = molecule(s)
                db.execute(
                    "insert into eng_validation values(?,?,?,?,?,?)",
                    (
                        "dipole_D",
                        s,
                        value,
                        pred,
                        SOURCE,
                        "GFN2 single point / MMFF geometry; external fragments",
                    ),
                )
        db.commit()
        for _ in range(steps):
            db.execute("begin immediate")
            offspring(db, pool)
            previous = dict(db.execute("select smiles,status from eng_candidates"))
            todo = [s for s in pool if s not in previous]
            if not todo:
                db.commit()
                break
            training = [
                (s, abs(e - z))
                for s, e, z in db.execute(
                    "select smiles,muE,muZ from eng_candidates where status='refined'"
                )
                if s in pool
            ]
            gate_exists = db.execute(
                "select 1 from sqlite_master where name='eng_gates'"
            ).fetchone()
            gate = (
                db.execute(
                    "select decision from eng_gates where task='new head groups'"
                ).fetchone()
                if gate_exists
                else None
            )
            if len(training) >= 3 and gate != ("diversity sampling",):
                X = [pool[s] for s, y in training]
                model = GaussianProcessRegressor(
                    kernel=Matern(1.0, nu=1.5) + WhiteKernel(0.05),
                    optimizer=None,
                    normalize_y=True,
                ).fit(X, [y for s, y in training])
                mean, sd = model.predict([pool[s] for s in todo], return_std=True)
                choice = todo[int(np.argmax(mean + 1.96 * sd))]
            else:
                choice = max(
                    todo,
                    key=lambda s: min(
                        (
                            np.linalg.norm(np.subtract(pool[s], pool[t]))
                            for t in previous
                            if t in pool
                        ),
                        default=0,
                    ),
                )
            start = time.perf_counter()
            try:
                with ThreadPoolExecutor(2) as workers:
                    (e, se), (z, sz) = workers.map(
                        molecule, [choice, choice.replace("N=N/", "N=N" + chr(92))]
                    )
                row = (
                    choice,
                    "refined",
                    e,
                    z,
                    se,
                    sz,
                    time.perf_counter() - start,
                    "computed:GFN2/MMFF/ETKDG; gas phase",
                )
            except (ValueError, RuntimeError) as exc:
                row = (
                    choice,
                    "failed",
                    None,
                    None,
                    None,
                    None,
                    time.perf_counter() - start,
                    str(exc),
                )
            db.execute("insert into eng_candidates values(?,?,?,?,?,?,?,?)", row)
            db.commit()
        # Dominance in resolved calculated properties only. Out-of-domain liquid candidates remain hypotheses.
        db.execute(
            "create view if not exists eng_proxy_front as select a.* from eng_candidates a where a.status='refined' and not exists(select 1 from eng_candidates b where b.status='refined' and abs(b.muE-b.muZ)>=abs(a.muE-a.muZ) and abs(b.spanE-b.spanZ)>=abs(a.spanE-a.spanZ) and (abs(b.muE-b.muZ)>abs(a.muE-a.muZ) or abs(b.spanE-b.spanZ)>abs(a.spanE-a.spanZ)))"
        )
        db.execute(
            "create view if not exists eng_recipes as select smiles,69.825 as DIO_wt,29.925 as C1_wt,0.25 as guest_wt,'proposed' as status from eng_proxy_front"
        )
        print(
            db.execute(
                "select status,count(*) from eng_candidates group by status"
            ).fetchall()
        )
        print(
            "fragment dipole MAE",
            db.execute(
                "select avg(abs(predicted-measured)) from eng_validation where task='dipole_D'"
            ).fetchone(),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=24)
    main(parser.parse_args().steps)
