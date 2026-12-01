"""Enumerate BTA side-chain/stereocenter counts and calculate isolated-monomer observables."""

from itertools import combinations_with_replacement
import sqlite3
from rdkit import Chem
from rdkit.Chem import Descriptors
from discovery import DB, molecule


def main():
    with sqlite3.connect(DB, timeout=60) as db:
        db.execute(
            "create table if not exists eng_assemblies(smiles primary key,chain_set,stereocenters,MW,logP,dipole_D,span_A,status)"
        )
        for chains in combinations_with_replacement(
            ["CCCCCCCC", "C[C@H](C)CC", "C[C@@H](C)CC"], 3
        ):
            arms = ["C(=O)N" + c for c in chains]
            s = "c1(" + arms[0] + ")cc(" + arms[1] + ")cc(" + arms[2] + ")c1"
            mol = Chem.MolFromSmiles(s)
            key = Chem.MolToSmiles(mol)
            if db.execute(
                "select 1 from eng_assemblies where smiles=?", (key,)
            ).fetchone():
                continue
            try:
                mu, span = molecule(key)
                status = "computed gas-phase; stack formation unknown"
            except (RuntimeError, ValueError) as exc:
                mu, span = None, None
                status = str(exc)
            db.execute(
                "insert into eng_assemblies values(?,?,?,?,?,?,?,?)",
                (
                    key,
                    "/".join(chains),
                    len(Chem.FindMolChiralCenters(mol)),
                    Descriptors.MolWt(mol),
                    Descriptors.MolLogP(mol),
                    mu,
                    span,
                    status,
                ),
            )
            db.commit()


if __name__ == "__main__":
    main()
