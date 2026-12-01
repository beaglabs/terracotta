"""Sustained resident-input custom Metal throughput on real descriptor rows."""

import json
import sqlite3
import threading
import time
import numpy as np
import mlx.core as mx
from screen import DB
from telemetry import sample


def main():
    with sqlite3.connect(DB, timeout=120) as db:
        db.execute(
            "create table if not exists ls_endurance(start real primary key,metrics text)"
        )
        a = np.array(
            db.execute(
                "select mw,logp,tpsa,rotors,rings,hbd,sa from ls_library order by rowid limit 100000"
            ).fetchall(),
            dtype="f",
        )
        X = np.ascontiguousarray((a - a.mean(0)) / a.std(0))
        cols = X[np.random.default_rng(808).choice(len(X), 32, replace=False)]
        # Use the validated screen kernel and its memory-adaptive batch.
        from screen import distance_kernel

        fun = distance_kernel(mx)
        batch = json.loads(
            db.execute("select profile from ls_profile where wave=0").fetchone()[0]
        )["batch"]
        slabs = [mx.array(X[i : i + batch]) for i in range(0, len(X), batch)]
        centers = mx.array(cols)
        poll = []
        finish = threading.Event()

        def collect():
            while not finish.is_set():
                poll.append(sample())
                finish.wait(0.3)

        t = threading.Thread(target=collect)
        t.start()
        start = time.time()
        epochs = []
        try:
            while sum(epochs) < 20:
                before = time.perf_counter()
                for x in slabs:
                    y = fun(x, centers)
                    mx.eval(y)
                epochs.append(time.perf_counter() - before)
        finally:
            finish.set()
            t.join()
        # Discard first epoch, which includes allocations and compilation.
        v = np.array(epochs[1:])
        n = max(1, len(v) // 4)
        out = {
            "elapsed_s": sum(epochs),
            "epochs": len(epochs),
            "median_rows_per_s": len(X) / np.median(v),
            "first_quarter_rows_per_s": len(X) / np.median(v[:n]),
            "last_quarter_rows_per_s": len(X) / np.median(v[-n:]),
            "telemetry": poll,
            "GPU_peak_bytes": mx.get_peak_memory(),
        }
        db.execute("insert into ls_endurance values(?,?)", (start, json.dumps(out)))
        print(out["median_rows_per_s"])


if __name__ == "__main__":
    main()
