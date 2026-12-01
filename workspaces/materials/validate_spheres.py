"""Validate per-lens calibrated channels of shortlisted sphere layers by reciprocity."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from .discovery import silica
from .solver_build import sphere_build


def flux(binary,n,order,pol,xy,r,side):
    settings=f"{n} {side} .532 {silica(.532)} {order[0]} {order[1]} {pol} {len(r)}"
    data=[settings,*[f"{x} {y} {radius}" for (x,y),radius in zip(xy,r)]]
    return float(subprocess.check_output([binary],input="\n".join(data)+"\n",text=True))


def check(out,binary,resolutions):
    provenance = sphere_build(binary)
    data=json.loads((out/"interfacial-validation.json").read_text())
    side=data["config"]["side_um"]
    path=out/"sphere-fdtd.json"
    results=[r for r in json.loads(path.read_text()) if r["grid"] not in resolutions] if path.exists() else []
    for n in resolutions:
        bare=[flux(binary,n,[0,0],pol,[],[],side) for pol in [0,1]]
        for c in data["candidates"]:
            if (c["diameter_um"],c["wet_volume_fraction"]) not in [(.99,.006),(.73,.003),(.99,.003)]:
                continue
            start=time.perf_counter()
            t=c["trials"][-1]
            saved=np.load(out/t["structure"])
            # Source in the glass at normal incidence. Time reversal of the
            # original input mode in air changes the transverse wavevector sign.
            order=np.rint(-np.array(t["calibrated_input_sines"])*side/.532).astype(int)
            powers=[.96**2*flux(binary,n,order,pol,saved["centers_um"],saved["radii_um"],side)/bare[pol]
                    for pol in [0,1]]
            results.append(dict(solver_build=provenance,grid=n,dx_um=side/n,diameter_um=c["diameter_um"],loading=c["wet_volume_fraction"],
                seed=t["seed"],target_order=order.tolist(),reciprocal_xy=powers,unpolarized=float(np.mean(powers)),
                split_step=t["split_step_calibrated"][-1],seconds=time.perf_counter()-start))
            (out/"sphere-fdtd.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--binary",type=Path,required=True)
    parser.add_argument("--grids",type=int,nargs="+",default=[80,112])
    args=parser.parse_args()
    check(args.directory,args.binary,args.grids)
