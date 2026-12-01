"""Interleave mechanism families and sample their Cartesian reagent space without replacement."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path
import sqlite3
import time
from rdkit import Chem
from rdkit.Chem import Descriptors as D
from rdkit.Contrib.SA_Score import sascorer

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT.parent / "polar_fluids/materials.sqlite"
FAMILIES = [
    "polar aryl ester",
    "chiral azo",
    "responsive dimer",
    "tricarboxamide",
    "odd-spacer dimer",
    "tetraphenylethylene",
    "polar oligoester",
    "H-bond donor",
    "chiral photonic dopant",
    "hybrid azo ether",
]
TAILS = [
    "C",
    "CC",
    "CCC",
    "CCCC",
    "CCCCC",
    "CCCCCC",
    "CCCCCCC",
    "CCCCCCCC",
    "CC(C)C",
    "CCC(C)C",
    "C[C@H](C)CC",
    "C[C@@H](C)CC",
    "C[C@H](C)CCC",
    "C[C@@H](C)CCC",
    "CCOC",
    "CCOCC",
    "CCCOC",
    "CCCOCC",
]
HEADS = [
    "F",
    "Cl",
    "C#N",
    "OC",
    "OCC",
    "OC(F)(F)F",
    "C(F)(F)F",
    "C(=O)OC",
    "C(=O)N",
    "S(=O)(=O)C",
    "[N+](=O)[O-]",
    "OC(C)C",
    "C(=O)OCC",
    "CO",
    "SC",
    "OCCC",
    "NC(=O)C",
    "OCCF",
]
SIDE = ["", "(F)", "(Cl)", "(C)", "(OC)", "(C#N)"]


# Endpoint connectivity is fixed within each template. All edits use whole substituents.
def structure(family, t, h, a, b, v):
    left = f"c1c{a}cc({h})c{b}c1"
    right = f"c2ccc(O{t})cc2"
    spacer = "C" * (3 + 2 * v)
    chiral = "[C@H]" if v % 2 == 0 else "[C@@H]"
    variants = [
        left
        + "C(=O)O"
        + (
            [
                "",
                "c3ccc(cc3)C(=O)O",
                "c3ccc(cc3)O",
                "c3ccc(cc3)",
                "c3cc(F)c(cc3)C(=O)O",
            ][v]
        )
        + right,
        left + "/N=N/c2ccc(O" + chiral + "(C)" + t + ")cc2",
        left + "/N=N/c3ccc(O" + spacer + "O" + right + ")cc3",
        "O=C(N" + t + ")c3cc(C(=O)N" + left + ")cc(C(=O)N" + "C" * (v + 1) + "C)c3",
        left + "-c3ccc(" + spacer + "c4ccc(-" + right + ")cc4)cc3",
        left
        + "C(=C(c3ccccc3)c4ccc("
        + ["F", "C", "OC", "Cl", "C#N"][v]
        + ")cc4)"
        + right,
        left
        + "C(=O)Oc3ccc(C(=O)O"
        + right
        + ")c"
        + ["", "(F)", "(OC)", "(C)", "(Cl)"][v]
        + "c3",
        left
        + "NC(=O)"
        + ["N", "O", "Nc3ccc(cc3)", "Nc3ccc(cc3)O", "Nc3ccc(cc3)C(=O)O"][v]
        + right,
        left + "C(=O)O" + chiral + "(C)" + "C" * (1 + v) + "O" + right,
        left + "/N=N/c3ccc(O" + "C" * (2 + v) + "OC(=O)" + right + ")cc3",
    ]
    return variants[family]


def stable_id(s):
    return hashlib.sha256(s.encode()).hexdigest()[:24]


def screen(entry):
    raw, family, origin = entry
    m = Chem.MolFromSmiles(raw)
    if m is None or len(Chem.GetMolFrags(m)) != 1 or Chem.GetFormalCharge(m) != 0:
        return None
    if any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        return None
    if any(
        b.GetBeginAtom().GetAtomicNum() == 8 and b.GetEndAtom().GetAtomicNum() == 8
        for b in m.GetBonds()
    ):
        return None
    mw = D.MolWt(m)
    rot = D.NumRotatableBonds(m)
    if not 120 <= mw <= 950 or rot > 32:
        return None
    sa = float(sascorer.calculateScore(m))
    if sa > 6:
        return None
    s = Chem.MolToSmiles(m)
    return (
        stable_id(s),
        s,
        family,
        origin,
        mw,
        D.MolLogP(m),
        D.TPSA(m),
        rot,
        D.RingCount(m),
        D.NumHDonors(m),
        sa,
    )


RADICES = [len(TAILS), len(HEADS), len(SIDE), len(SIDE), 5]
SPACE = math.prod(RADICES)


def proposal(i):
    # Advance to new scaffold banks at fixed checkpoints. Bank zero is the original grammar.
    bank, local = divmod(i, 120000)
    family = local % len(FAMILIES)
    idx = (7919 * (local // len(FAMILIES)) + 997 * family + 701 * (bank // 12)) % SPACE
    assert math.gcd(7919, SPACE) == 1
    j = []
    for r in RADICES:
        j.append(idx % r)
        idx //= r
    t, h, a, b, v = j
    s = structure(family, TAILS[t], HEADS[h], SIDE[a], SIDE[b], v)
    core = bank % 12
    alternatives = [
        "phenyl",
        "pyridyl",
        "phenylethynyl",
        "biphenyl",
        "phenoxyphenyl",
        "trans-stilbene",
        "aryl benzoate",
        "phenylthioaryl",
        "benzamide",
        "benzyl ether",
        "diaryl ketone",
        "aryl oxadiazole",
    ]
    if core == 1:
        s = (
            s.replace("c1c", "n1c", 1)
            if s.startswith("c1c")
            else s.replace("ccc(O", "cnc(O", 1)
        )
    if core >= 2:
        linker = [
            "-C#C-",
            "-",
            "O",
            "/C=C/",
            "C(=O)O",
            "S",
            "C(=O)N",
            "CO",
            "C(=O)",
            "-c6nnco6",
        ][core - 2]
        # Attach through a terminal aryl carbon; the oxadiazole has two substitutable carbons.
        if core == 11:
            linker = "-c6nnc(-c5ccc(" + HEADS[h] + ")cc5)o6"
        head = "c5ccc(" + HEADS[h] + ")cc5"
        if core == 11:
            head = ""
        s = structure(family, TAILS[t], linker + head, SIDE[a], SIDE[b], v)
    return (
        s,
        FAMILIES[family],
        f"template-v1/bank-{bank}:{alternatives[core]}" if bank else "template-v1",
    )


def batch(start, stop):
    return [hit for i in range(start, stop) if (hit := screen(proposal(i)))]


def run(target, workers):
    from phase_service import active, serve
    if active():
        return serve()
    with sqlite3.connect(DB, timeout=60) as db:
        db.execute(
            "create table if not exists ls_library(id text primary key, smiles text unique, family text, origin text,mw real,logp real,tpsa real,rotors integer,rings integer,hbd integer,sa real)"
        )
        db.execute(
            "create table if not exists ls_cursor(version primary key,next_i integer)"
        )
        db.execute(
            "create table if not exists ls_generation(start_i integer primary key,stop_i,accepted,inserted,seconds)"
        )
        put = "insert or ignore into ls_library values(?,?,?,?,?,?,?,?,?,?,?)"
        rm = db.execute(
            "select structural_record from structures where material='RM734'"
        ).fetchone()[0]
        refs = [
            (rm, "RM734"),
            ("CCCCCc1ccc(-c2ccc(C#N)cc2)cc1", "5CB"),
            ("N#Cc1ccc(-c2ccc(CCCCCCCc3ccc(-c4ccc(C#N)cc4)cc3)cc2)cc1", "CB7CB"),
        ]
        for s, name in refs:
            db.execute(put, screen((s, "experimental reference", name)))
        for table, label in [
            ("eng_candidates", "prior azo calculation"),
            ("eng_assemblies", "prior BTA calculation"),
        ]:
            for (s,) in db.execute("select smiles from " + table):
                row = screen((s, "registered computational structure", label))
                if row:
                    db.execute(put, row)
        db.execute("insert or ignore into ls_cursor values('template-v1',0)")
        db.commit()
        with ProcessPoolExecutor(workers) as pool:
            while True:
                i = db.execute(
                    "select next_i from ls_cursor where version='template-v1'"
                ).fetchone()[0]
                n = db.execute("select count(*) from ls_library").fetchone()[0]
                if n >= target:
                    break
                if i >= SPACE * len(FAMILIES) * 12:
                    from evolve import evolve

                    if not evolve(target // 100000, deep=True):
                        raise RuntimeError(
                            "All enumerated parents and scaffold banks traversed; new chemical rules needed."
                        )
                    continue
                stop = min(
                    SPACE * len(FAMILIES) * 12,
                    i + min(max(target - n, 200), workers * 800),
                )
                t = time.monotonic()
                starts = list(range(i, stop, 200))
                results = list(
                    pool.map(batch, starts, [min(x + 200, stop) for x in starts])
                )
                db.execute("begin immediate")
                if (
                    i
                    != db.execute(
                        "select next_i from ls_cursor where version='template-v1'"
                    ).fetchone()[0]
                ):
                    db.rollback()
                    continue
                before = db.total_changes
                for chunk in results:
                    db.executemany(put, chunk)
                inserted = db.total_changes - before
                db.execute(
                    "insert into ls_generation values(?,?,?,?,?)",
                    (i, stop, sum(map(len, results)), inserted, time.monotonic() - t),
                )
                db.execute(
                    "update ls_cursor set next_i=? where version='template-v1'", (stop,)
                )
                db.commit()
                if n // 10000 != (n + inserted) // 10000:
                    print(n + inserted, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=100000)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.target, args.workers)
