"""Composition-to-Bragg-wavelength estimate from measured cholesteric paint colors."""
import json
from pathlib import Path
import argparse
import numpy as np


def screen():
    # Intrinsic twist approximately proportional to chiral concentration;
    # the proportionality for 1/lambda absorbs the unknown mean index.
    endpoints=np.array([8.,12.])
    peaks=np.array([630.,435.])
    slope,intercept=np.polyfit(endpoints,1/peaks,1)
    records=[]
    for local_angle in (0.,10.,20.,30.):
        for mean_index in (1.45,1.55,1.65):
            internal=np.arcsin(np.sin(np.deg2rad(local_angle))/mean_index)
            c=(np.cos(internal)/532-intercept)/slope
            records.append(dict(local_angle_deg=local_angle,index_assumption=mean_index,
                                modeled_chiral_wt_percent=float(c)))
    return dict(source="https://www.nature.com/articles/s41427-018-0096-4",
        evidence="Brush shear plus uniform cure. Measured reflection of 10 um films.",
        measured_chiral_wt_percent=[8,10,12],measured_peaks_nm=[630,525,435],
        held_out_10_percent_prediction_nm=float(1/(10*slope+intercept)),
        assumption="Rigid helix with axis along local normal. Empirical pitch law; no simulation of domain selection, haze, efficiency or transfer phase.",
        targets=records)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    dest=parser.parse_args().directory
    (dest/"cholesteric.json").write_text(json.dumps(screen(),indent=2)+"\n")
