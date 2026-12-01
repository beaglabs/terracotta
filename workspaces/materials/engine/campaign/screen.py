"""Stratified descriptor-space sampling with accuracy-checked Metal kernels."""

import argparse
import json
from pathlib import Path
import resource
import sqlite3
import subprocess
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT.parent / "polar_fluids/materials.sqlite"


def available():
    # Darwin page counts, avoid allocating against cached memory counted as reclaimable.
    import re

    s = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", s)[1])
    return page * sum(
        int(re.search(key + r":\s+(\d+)", s)[1])
        for key in ["Pages free", "Pages inactive"]
    )


def distance_kernel(mx):
    source = """
    uint ix=thread_position_in_grid.x;
    uint i=ix/32, j=ix%32;
    float sum=0;
    for (uint k=0;k<7;k++){float d=X[i*7+k]-C[j*7+k];sum+=d*d;}
    out[ix]=sum;
    """
    metal = mx.fast.metal_kernel(
        name="squared_descriptor_distance",
        input_names=["X", "C"],
        output_names=["out"],
        source=source,
    )

    def custom(x, c):
        return metal(
            inputs=[x, c],
            output_shapes=[(x.shape[0], 32)],
            output_dtypes=[mx.float32],
            grid=(x.shape[0] * 32, 1, 1),
            threadgroup=(128, 1, 1),
        )[0]

    return custom


def main(wave, limit):
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("Metal device unavailable")
    mx.set_default_device(mx.gpu)
    gpu = mx.device_info()
    custom = distance_kernel(mx)

    def native(x, c):
        return mx.sum((x[:, None, :] - c[None, :, :]) ** 2, axis=2)

    def cpu(x, c):
        return np.sum((x[:, None, :] - c[None, :, :]) ** 2, axis=2)

    with sqlite3.connect(DB, timeout=120) as db:
        db.execute(
            "create table if not exists ls_screen(wave integer,id text,bucket integer,distance2 real,priority integer,primary key(wave,id))"
        )
        db.execute(
            "create table if not exists ls_profile(wave integer primary key,profile text)"
        )
        if db.execute("select 1 from ls_profile where wave=?", (wave,)).fetchone():
            return
        rows = db.execute(
            "select id,family,mw,logp,tpsa,rotors,rings,hbd,sa from ls_library where rowid>? and rowid<=? order by rowid",
            (wave * limit, (wave + 1) * limit),
        ).fetchall()
        if len(rows) < 10000:
            raise ValueError("Insufficient unique structures for this wave")
        ids = np.array([r[0] for r in rows])
        families = np.array([r[1] for r in rows])
        X = np.array([r[2:] for r in rows])
        scale = X.std(0)
        scale[scale == 0] = 1
        X = np.ascontiguousarray((X - X.mean(0)) / scale, dtype="f")
        # Actual molecules serve as centers. Standardization and centers fixed per wave.
        rng = np.random.default_rng(808 + wave)
        C = X[rng.choice(len(X), 32, replace=False)]
        memory = available()
        cap = min(memory, int(gpu["max_recommended_working_set_size"]))
        # 1% of currently available working set for a possible unfused distance tensor.
        batch = max(128, min(8192, int(cap * 0.01 / (32 * 7 * 4 * 2))))
        x = X[:batch]
        gx = mx.array(x)
        gc = mx.array(C)
        reference = cpu(x.astype(float), C.astype(float))
        scores = {}
        methods = {}
        for name, fun in [("numpy", cpu), ("mlx", native), ("custom_metal", custom)]:
            try:
                F = lambda: fun(x, C) if name == "numpy" else fun(gx, gc)
                actual = F()
                if name != "numpy":
                    mx.eval(actual)
                err = np.max(np.abs(reference - np.array(actual)))
                if err > 2e-4:
                    raise ValueError(f"max abs error {err}")
                timings = []
                for _ in range(7):
                    t = time.perf_counter()
                    y = F()
                    if name != "numpy":
                        mx.eval(y)
                    timings.append(time.perf_counter() - t)
                scores[name] = {
                    "seconds": float(np.median(timings)),
                    "max_err": float(err),
                }
                methods[name] = fun
            except Exception as exc:
                scores[name] = {"error": str(exc)}
        best = min(methods, key=lambda k: scores[k]["seconds"])
        near = []
        dist = []
        start = time.perf_counter()
        for i in range(0, len(X), batch):
            block = X[i : i + batch]
            Y = (
                methods[best](block, C)
                if best == "numpy"
                else np.array(methods[best](mx.array(block), gc))
            )
            b = Y.argmin(1)
            near.extend(b)
            dist.extend(Y[np.arange(len(b)), b])
        elapsed = time.perf_counter() - start
        # Round-robin across family and occupied descriptor cells; preserve references first.
        from collections import defaultdict

        groups = defaultdict(list)
        for i, b in enumerate(near):
            groups[(families[i], b)].append(i)
        order = []
        for g in groups.values():
            g.sort(key=lambda i: ids[i])
            order.extend((j, i) for j, i in enumerate(g))
        order.sort(
            key=lambda pair: (
                families[pair[1]] != "experimental reference",
                pair[0],
                ids[pair[1]],
            )
        )
        selected = order[:10000]
        db.executemany(
            "insert or replace into ls_screen values(?,?,?,?,?)",
            [
                (wave, ids[i], int(near[i]), float(dist[i]), n)
                for n, (_, i) in enumerate(selected)
            ],
        )
        profile = dict(
            candidate_count=len(X),
            device=gpu["device_name"],
            available_bytes=memory,
            batch=batch,
            backend=best,
            benchmarks=scores,
            scoring_s=elapsed,
            gpu_peak_bytes=mx.get_peak_memory(),
            rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        db.execute("insert into ls_profile values(?,?)", (wave, json.dumps(profile)))
        print(profile)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--wave", type=int, default=0)
    p.add_argument("--size", type=int, default=100000)
    a = p.parse_args()
    from phase_service import active, serve
    if active():
        serve()
    else:
        main(a.wave, a.size)
