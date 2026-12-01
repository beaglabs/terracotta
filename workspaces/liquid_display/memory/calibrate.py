"""Reduce one calibrated photodiode trace. CSV columns: stage,time_s,voltage_V."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


def reduce(path,responsivity,transimpedance):
    if min(responsivity,transimpedance)<=0:
        raise ValueError("Detector calibration must be positive")
    with path.open() as handle:
        rows=list(csv.DictReader(handle))
    def values(stage):
        selected=[r for r in rows if r["stage"]==stage]
        t=np.array([float(r["time_s"]) for r in selected])
        v=np.array([float(r["voltage_V"]) for r in selected])
        if len(t)<8 or not np.all(np.diff(t)>0) or not np.isfinite(v).all():
            raise ValueError(f"Invalid or undersampled {stage} trace")
        return t-t[0],v
    _,dark=values("blocked")
    scale=responsivity*transimpedance
    result={"noise_rms_W":float(dark.std(ddof=1)/scale)}
    for stage in ("write","hold","erase"):
        t,v=values(stage)
        power=(v-dark.mean())/scale
        def model(t,amplitude,tau,floor):
            factor=np.exp(-t/tau)
            return floor+amplitude*(1-factor if stage=="write" else factor)**2
        fit,cov=curve_fit(model,t,power,p0=(np.ptp(power),(t[-1]-t[0])/4,power.min()),
                          bounds=([0,1e-8,-np.inf],[np.inf,np.inf,np.inf]),
                          sigma=np.full_like(t,max(result["noise_rms_W"],1e-15)),absolute_sigma=True,
                          x_scale="jac",max_nfev=5000)
        result[stage]=dict(index_tau_s=fit[1],standard_error_s=float(np.sqrt(cov[1,1])),
                           power_amplitude_W=fit[0],floor_W=fit[2],
                           rms_residual_W=float(np.sqrt(np.mean((power-model(t,*fit))**2))))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("--responsivity",required=True,type=float,help="A/W at read wavelength")
    p.add_argument("--transimpedance",required=True,type=float,help="V/A")
    a=p.parse_args()
    print(json.dumps(reduce(a.csv,a.responsivity,a.transimpedance),indent=2))
