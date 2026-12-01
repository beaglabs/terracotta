"""Summarize eligibility and Pareto tradeoffs from saved discovery experiments."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def summarize(out):
    vertical=json.loads((out/"results.json").read_text())
    lateral=json.loads((out/"interfacial-validation.json").read_text())
    summaries=[]
    for c in vertical["candidates"]:
        t=c["trials"]
        height=[tr["height_um"] for tr in t]
        accepted=[next(s for s in tr["samples"] if s["wavelength_um"]==.532 and s["angle_deg"]==c["projector_deg"])["target"] for tr in t[1:]]
        summaries.append(dict(mechanism="vertical confinement",diameter_nm=round(c["diameter_um"]*1000),
            loading=c["cross_section_loading"],loading_basis="2D wet area fraction",seeds=len(t),
            thickness_mean_um=np.mean(height),transmission_min=c["normal_three_color_min_T"],
            haze_max=c["normal_max_haze_proxy"],coupling_min=min(accepted),coupling_max=max(accepted),
            fixed30_min=c["held_out_fixed30_min"],seconds=c["seconds"],
            independent_method="native S4 TE subset",source=vertical["configuration"]["provenance"]["mechanism"]))
    for c in lateral["candidates"]:
        t=c["trials"]
        visible=[s for tr in t for s in tr["visible"]]
        height=[np.load(out/tr["structure"])["height_um"].max() for tr in t]
        summaries.append(dict(mechanism="interfacial packing",diameter_nm=round(c["diameter_um"]*1000),
            loading=c["wet_volume_fraction"],loading_basis="proposed wet volume fraction",seeds=len(t),
            thickness_mean_um=np.mean(height),transmission_min=min(s["transmission_proxy"] for s in visible),
            haze_max=max(s["haze_proxy"] for s in visible),coupling_min=min(tr["per_lens"] for tr in t),
            coupling_max=max(tr["per_lens"] for tr in t),fixed30_min=min(tr["fixed30"] for tr in t),
            seconds=c["seconds"],independent_method="scalar split-step",source=lateral["config"]["experimental_precedent"]))
    for r in summaries:
        objectives=lambda s: np.array([s["transmission_min"],-s["haze_max"],s["coupling_min"]])
        v=objectives(r)
        r["pareto_within_family"]=not any(s["mechanism"]==r["mechanism"] and
            np.all(objectives(s)>=v) and np.any(objectives(s)>v) for s in summaries)
    summaries.sort(key=lambda s:(s["mechanism"],s["transmission_min"]>.85,s["pareto_within_family"],s["coupling_min"]),reverse=True)
    with (out/"candidate-comparison.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return summaries


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    summarize(parser.parse_args().directory)
