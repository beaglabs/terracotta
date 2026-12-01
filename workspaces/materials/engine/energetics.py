"""E/Z electronic energy differences and sampled conformational spread."""

from discovery import DB
from interaction import energy, aligned
from rdkit import Chem
from rdkit.Chem import AllChem
import sqlite3


def main():
    with sqlite3.connect(DB) as db:
        db.execute(
            "create table if not exists eng_energetics(smiles primary key,Z_minus_E_kcal_mol,E_conformer_span_kcal_mol,Z_conformer_span_kcal_mol)"
        )
        for (s,) in db.execute(
            "select smiles from eng_candidates where status='refined' and smiles not in (select smiles from eng_energetics)"
        ).fetchall():
            e = []
            spans = []
            for smiles in [s, s.replace("N=N/", "N=N" + chr(92))]:
                z, x = aligned(smiles)
                e.append(energy(z, x))
                m = Chem.AddHs(Chem.MolFromSmiles(smiles))
                params = AllChem.ETKDGv3()
                params.randomSeed = 29
                AllChem.EmbedMultipleConfs(m, numConfs=5, params=params)
                values = [
                    v
                    for status, v in AllChem.MMFFOptimizeMoleculeConfs(m, maxIters=600)
                    if status == 0
                ]
                spans.append(max(values) - min(values))
            db.execute(
                "insert into eng_energetics values(?,?,?,?)", (s, e[1] - e[0], *spans)
            )


if __name__ == "__main__":
    main()
