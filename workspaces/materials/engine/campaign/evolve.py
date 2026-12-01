"""Reseed broad exploration using previous scored exemplars plus diverse unrefined parents."""

import sqlite3
from rdkit import Chem
from rdkit.Chem import AllChem
from library import DB, screen

RULES = {
    "aryl CH to pyridyl N": "[cH:1]>>[n:1]",
    "aryl fluorine to chlorine": "[c:1]F>>[c:1]Cl",
    "aryl chlorine to fluorine": "[c:1]Cl>>[c:1]F",
    "alkoxy homologation": "[O;X2:1][CH3:2]>>[O:1]C[CH3:2]",
    "alkoxy to thioether": "[c:1][O;X2:2][C;X4:3]>>[c:1][S:2][C:3]",
    "phenyl methyl to nitrile": "[c:1][CH3:2]>>[c:1][C:2]#N",
}


def evolve(wave, deep=False):
    with sqlite3.connect(DB, timeout=120) as db:
        db.execute(
            "create table if not exists ls_mutations(parent,child,rule,wave,primary key(parent,child,rule))"
        )
        db.execute("create table if not exists ls_parents(id primary key,wave)")
        db.execute(
            "create table if not exists ls_seed_queue(wave,id,primary key(wave,id))"
        )
        if deep:
            seeds = db.execute(
                "select id,smiles,family from ls_library where id not in(select id from ls_parents) order by rowid limit 256"
            ).fetchall()
        else:
            if not db.execute(
                "select 1 from ls_seed_queue where wave=?", (wave,)
            ).fetchone():
                db.execute(
                    """insert or ignore into ls_seed_queue select ?,id from (select l.id,row_number() over(partition by l.family order by (q.id is null),s.priority) as n from ls_screen s join ls_library l using(id) left join ls_quantum_queue q on q.id=s.id and q.wave=s.wave where s.wave=? and l.family not in ('experimental reference','registered computational structure')) where n<=24""",
                    (wave, wave - 1),
                )
                db.commit()
            seeds = db.execute(
                "select l.id,l.smiles,l.family from ls_library l join ls_seed_queue q using(id) where q.wave=? and l.id not in(select id from ls_parents)",
                (wave,),
            ).fetchall()
        reactions = {k: AllChem.ReactionFromSmarts(v) for k, v in RULES.items()}
        for parent, s, family in seeds:
            m = Chem.MolFromSmiles(s)
            seen = set()
            for name, rx in reactions.items():
                for (product,) in rx.RunReactants((m,)):
                    try:
                        Chem.SanitizeMol(product)
                        raw = Chem.MolToSmiles(product)
                        if raw in seen or raw == s:
                            continue
                        seen.add(raw)
                        row = screen((raw, family, "reaction enumeration"))
                    except (RuntimeError, ValueError):
                        continue
                    if row:
                        db.execute(
                            "insert or ignore into ls_library values(?,?,?,?,?,?,?,?,?,?,?)",
                            row,
                        )
                        db.execute(
                            "insert or ignore into ls_mutations values(?,?,?,?)",
                            (parent, row[0], name, wave),
                        )
            db.execute("insert or ignore into ls_parents values(?,?)", (parent, wave))
            db.commit()
        return len(seeds)


if __name__ == "__main__":
    import sys

    import json
    from pathlib import Path

    from phase_service import active, serve as serve_phase
    if active():
        serve_phase()
        sys.exit(0)
    wave = int(sys.argv[1])
    config = Path(__file__).with_name("robustness_config.json")
    if (
        config.exists()
        and (settings := json.loads(config.read_text()))["mode"] == "existing-pool"
        and wave > settings["after_wave"]
    ):
        from robust_loop import serve

        serve(config)
        if not (config.parent / "pause.request").exists():
            evolve(wave)
    else:
        evolve(wave)
