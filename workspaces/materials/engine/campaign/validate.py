"""Disjoint tests of residual learning, with independent S66 quantum references."""

import json
import sqlite3
import numpy as np
from rdkit import Chem
from functools import lru_cache
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from library import DB, ROOT


def components(name):
    # S66 has 14 named building blocks. Match whole names with longer names first.
    import re

    names = [
        "N-methylacetamide",
        "methylamine",
        "neopentane",
        "cyclopentane",
        "acetamide",
        "acetic acid",
        "pyridine",
        "benzene",
        "uracil",
        "ethene",
        "ethyne",
        "methanol",
        "pentane",
        "water",
    ]
    labels = re.findall("|".join(names), name.lower(), flags=re.I)
    if "dimer" in name.lower():
        labels *= 2
    if len(labels) != 2:
        raise ValueError(name)
    return labels


def compare(db, wave, role, rows):
    train = [r for r in rows if r[0] == "train"]
    test = [r for r in rows if r[0] == "test"]
    if not train or not test:
        return
    X = lambda rs: np.array([r[4] for r in rs])
    model = make_pipeline(StandardScaler(), Ridge(alpha=10))
    model.fit(X(train), [r[3] - r[2] for r in train])
    correction = model.predict(X(test))
    base = np.array([r[2] for r in test])
    truth = np.array([r[3] for r in test])
    delta = base + correction
    errors = np.abs(delta - truth)
    baseline = np.abs(base - truth)
    # Bootstrap chemical complexes/candidates as blocks; never resample poses independently.
    keys = sorted(set(r[1] for r in test))
    groups = np.array([r[1] for r in test])
    gain = np.array(
        [(baseline[groups == k] - errors[groups == k]).mean() for k in keys]
    )
    rng = np.random.default_rng(31)
    ci = np.quantile(rng.choice(gain, (2000, len(gain))).mean(1), [0.025, 0.975])
    # At 298 K kBT sets the useful scale for orientational populations.
    gate = bool(errors.mean() <= 0.5925 and ci[0] > 0)
    db.execute(
        "insert or replace into ls_validation values(?,?,?,?,?,?,?,?,?,?,?)",
        (
            wave,
            role,
            len(train),
            len(test),
            len(keys),
            baseline.mean(),
            errors.mean(),
            *ci,
            int(gate),
            "energy only, within the tested domain",
        ),
    )
    db.executemany(
        "insert or replace into ls_holdout values(?,?,?,?,?,?,?)",
        [
            (wave, role, i, r[1], r[2], r[3], float(p))
            for i, (r, p) in enumerate(zip(test, delta))
        ],
    )


def main(wave):
    with sqlite3.connect(DB, timeout=120) as db:
        db.execute(
            "create table if not exists ls_validation(wave,task,ntrain,ntest,held_groups,baseline_mae,corrected_mae,gain_lo,gain_hi,passes,scope,primary key(wave,task))"
        )
        db.execute(
            "create table if not exists ls_holdout(wave,task,idx,group_id,baseline,target,corrected,primary key(wave,task,idx))"
        )
        data = json.loads((ROOT / "s66.json").read_text())
        rows = []
        sets = {"train": set(), "test": set()}
        # Hold out all-aromatic pairs only; mixed aromatic/aliphatic pairs are excluded.
        for i, name, x, y in db.execute(
            "select id,name,xtb_kcal,reference_kcal from eng_s66"
        ):
            f = data[str(i)]["fragments"]
            ids = components(name)
            flags = [s in {"uracil", "benzene", "pyridine"} for s in ids]
            if len(set(flags)) != 1:
                continue
            split = "test" if flags[0] else "train"
            sets[split].update(ids)
            a, b = [np.array([r[1:] for r in frag]) for frag in f]
            dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
            rows.append(
                (
                    split,
                    "+".join(sorted(ids)),
                    x,
                    y,
                    [x, len(a) + len(b), np.exp(-(((dist - 3.5) / 1.4) ** 2)).sum()],
                )
            )
        assert sets["train"].isdisjoint(sets["test"])
        compare(db, wave, "GFN2 to S66 ab initio", rows)
        pairs = db.execute(
            "select p.split,p.id,p.host,p.gfn1_kcal,p.gfn2_kcal,p.cc,p.polar,p.h_hetero,l.smiles from ls_pairs p join ls_quantum_queue q using(id) join ls_library l using(id) where q.wave=? and p.gfn1_kcal is not null order by p.id,p.angle_deg",
            (wave,),
        ).fetchall()

        # Erase training records sharing any generic ring/linker skeleton (including host) with held-out pairs.
        @lru_cache(None)
        def core(s):
            # Two-core keeps cycles and their connecting paths. Erase atom/bond types
            # for a conservative scaffold exclusion, including bioisosteric exchanges.
            m = Chem.MolFromSmiles(s)
            graph = {
                a.GetIdx(): {n.GetIdx() for n in a.GetNeighbors()} for a in m.GetAtoms()
            }
            queue = [k for k, v in graph.items() if len(v) < 2]
            while queue:
                k = queue.pop()
                if k not in graph:
                    continue
                for j in graph.pop(k):
                    graph[j].discard(k)
                    if len(graph[j]) < 2:
                        queue.append(j)
            scaffold = Chem.RWMol()
            index = {k: scaffold.AddAtom(Chem.Atom(6)) for k in graph}
            for k in graph:
                for j in graph[k]:
                    if k < j:
                        scaffold.AddBond(index[k], index[j], Chem.BondType.SINGLE)
            return Chem.MolToSmiles(scaffold)

        testcores = {core(s) for r in pairs if r[0] == "test" for s in (r[2], r[-1])}
        rows = [
            (split, k, e1, e2, [e1, cc, polar, h])
            for split, k, host, e1, e2, cc, polar, h, s in pairs
            if split == "test" or {core(s), core(host)}.isdisjoint(testcores)
        ]
        compare(db, wave, "GFN1 to expanded GFN2 contacts", rows)


if __name__ == "__main__":
    import sys

    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
