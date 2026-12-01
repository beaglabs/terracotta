"""Composition registry and inverse guest limits; no fitted cross-host coefficients."""
from pathlib import Path
import sqlite3
import numpy as np
from multiaxis import save
root=Path(__file__).resolve().parent
def main():
    host="https://doi.org/10.1002/adfm.202413674"
    r5011="https://doi.org/10.1002/adom.71279"
    mixes=[
        ("T-FN-01",1,"RT12155 58.35; HTG-135200-100 38.90; BDH1281 2.75","proposed interpolation",host),
        ("T-FN-R",2,"KPA-02 97; R5011 3","published substitution",r5011),
        ("T-FN-G",3,"T-FN-01 99.9; PM597 0.1","guest hypothesis",host),
        ("919-B",4,"FNLC-919 97.5; BDH1281 2.5","published comparison",host),
        ("RD-B",5,"RM734 48.625; DIO 48.625; BDH1281 2.75","proposed ternary; twist coefficient unknown","https://doi.org/10.1080/02678292.2022.2058101"),
        ("AZ-D",6,"DIO 96; C3-Azo 4","published photoresponsive reference","https://doi.org/10.1002/anie.4556976"),
        ("HOT-G",7,"RM734 96.4; R5011 2.8; PM597 0.8","hot reference only","https://doi.org/10.1016/j.giant.2024.100316")]
    rows=[]
    # Host dilution null, scan slopes instead of assigning guest compatibility.
    for c in (2.5,2.65,2.75,2.85,3.2):
        for g in (0,.1,.4,.8):
            f=g/100
            band=1.6*939/(c*(1-f))
            for sign in (-1,0,1):
                # At 0.8 wt%: sensitivity of HTP ±5%, polar order ±10%.
                twist=1+sign*.05*g/.8
                polar=.044*(1-f)*(1+sign*.1*g/.8)
                rows.append((c,g,sign,band/twist,polar,12/g if g else None,
                             7/g if g else None,np.exp(-g),np.exp(-g/10)))
    with sqlite3.connect(root/"materials.sqlite") as db:
        save(db,"formulation_registry","id,priority,weight_percent_spec,status,source",mixes,1)
        save(db,"guest_screen","BDH_percent_before_guest,guest_percent,scenario,band_nm,P_C_m2,max_upper_transition_loss_K_per_pct,max_lower_transition_rise_K_per_pct_919,viscosity_ratio_negative_unit_log_slope,transmission_example",rows,3)
if __name__=="__main__": main()
