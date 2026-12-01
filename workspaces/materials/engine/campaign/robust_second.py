"""Revisit the original second wave, selecting its strongest worst-registry and strongest mean-state cases."""

import sqlite3
from robust_packing import DB, initialize, run_contacts
from robust_model import run
from robust_interface import evaluate as surface
from robust_dilution import evaluate as dilution
from robust_mobile import evaluate as mobile
from robust_report import snapshot


def main():
    with sqlite3.connect(DB, timeout=120) as db:
        initialize(db)
        rows = db.execute("""select c.id,l.family,min(axis_order),max(axis_order) from ls_collective c join ls_library l using(id)
            where c.wave=1 and T_K=298.15 and pin_over_kT=0 group by c.id""").fetchall()
        top = max(rows, key=lambda r: r[2])
        fragile = max((r for r in rows if r[0] != top[0]), key=lambda r: r[3] - r[2])
        for r, reason in [
            (top, "wave 1 strongest lower registry order"),
            (fragile, "wave 1 largest registry dependence"),
        ]:
            n = db.execute(
                "select coalesce(max(priority),-1)+1 from rb_queue"
            ).fetchone()[0]
            db.execute(
                "insert or ignore into rb_queue values(?,?,?,?,?)",
                (r[0], 1, r[1], reason, n),
            )
        db.commit()
        run_contacts(db, [top[0], fragile[0]], 2)
        for row in [top, fragile]:
            k = row[0]
            if run(db, k):
                surface(db, k)
                dilution(db, k)
                mobile(db, k)
        snapshot(db)


if __name__ == "__main__":
    main()
