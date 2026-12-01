"""Fixed-projector bandwidth at one held-out morphology per formulation."""
import argparse
import json
from pathlib import Path
import numpy as np
from .discovery import layers,measure
from .interfacial import channels


def interval(axis,power,reference):
    peak=power[reference]
    if peak<=1e-12:
        return None
    lo=hi=reference
    while lo>0 and power[lo-1]>=peak/2: lo-=1
    while hi+1<len(axis) and power[hi+1]>=peak/2: hi+=1
    return [float(axis[lo]),float(axis[hi])]


def evaluate(out):
    rows=[]
    models=[json.loads((out/name).read_text()) for name in ("results.json","interfacial.json")]
    for family,model in enumerate(models):
        for row in model["candidates"]:
            trial=row["trials"][-1]
            raw=np.load(out/trial["structure"])
            if family==0:
                side=model["configuration"]["width_um"]
                mask,h=layers(raw["centers_um"],raw["radius_um"],side,256,12)
                nominal=row["projector_deg"]
                def response(wave,angle):
                    return measure(mask,h,side,wave,angle,12)["target"]
            else:
                side=model["config"]["side_um"]
                vec=np.array(trial["calibrated_input_sines"])
                nominal=np.degrees(np.arcsin(np.linalg.norm(vec)))
                azimuth=vec/np.linalg.norm(vec)
                def response(wave,angle):
                    a,kx,ky=channels(raw["height_um"],side,wave)
                    ux,uy=azimuth*np.sin(np.deg2rad(angle))
                    return float(.96**2*np.sum(abs(a[np.hypot(kx+ux,ky+uy)<=np.sin(np.deg2rad(3))])**2))
            wavelengths=np.arange(452,613,5)
            angles=np.arange(-12,13)+nominal
            spectral=[response(w/1000,nominal) for w in wavelengths]
            angular=[response(.532,a) for a in angles]
            rows.append(dict(family=["cross_section","interfacial"][family],structure=trial["structure"],
                reference_angle_deg=float(nominal),wavelengths_nm=wavelengths.tolist(),target_vs_wavelength=spectral,
                angles_deg=angles.tolist(),target_vs_angle=angular,
                half_reference_spectral_interval_nm=interval(wavelengths,spectral,16),
                half_reference_angular_interval_deg=interval(angles,angular,12)))
    (out/"bandwidth.json").write_text(json.dumps(rows,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    evaluate(parser.parse_args().directory)
