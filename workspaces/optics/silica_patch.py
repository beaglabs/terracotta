"""Coherent far-field screen near normal for a 1 mm central silica patch."""
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.fft import fft, fftfreq, next_fast_len


def evaluate(samples):
    width, radius, wavelength = 1000., 80000., .532  # micrometers
    dx = width / samples
    x = (np.arange(samples) + .5) * dx - width / 2
    sag = x**2 / (radius + np.sqrt(radius**2 - x**2))
    arc = radius * np.arcsin(x / radius)
    incidence = np.pi / 6
    phase = 2*np.pi/wavelength
    carrier = np.exp(1j*phase*(x*np.sin(incidence) + sag*(np.cos(incidence)-1)))
    index = np.sqrt(.74 * 1.46**2 + .26)
    retardance = phase*.75*(np.sqrt(index**2-.25)-np.cos(incidence))
    size = next_fast_len(samples*12)
    sine = wavelength * fftfreq(size, dx)
    near = abs(sine) < np.sin(np.deg2rad(1))
    gate = abs(sine) <= np.sin(np.deg2rad(.1))
    records = {}
    for pitch in [None,140.,170.,200.,1.064,1.064*1.01]:
        ridge = np.zeros(samples) if pitch is None else (arc % pitch < pitch*.5)
        field = carrier*np.exp(1j*retardance*ridge)
        power = abs(fft(field,size))**2/(size*samples)
        peak = sine[near][np.argmax(power[near])]
        records[str(pitch)] = dict(target_fraction=float(power[gate].sum()),
                                  brightest_within_one_degree_deg=float(np.rad2deg(np.arcsin(peak))))
    return records


if __name__ == "__main__":
    coarse = evaluate(131072)
    fine = evaluate(262144)
    parent = Path("build/experiments/liquid-coating")
    parent.mkdir(exist_ok=True, parents=True)
    out = Path(tempfile.mkdtemp(prefix="silica-patch-",dir=parent))/"summary.json"
    out.write_text(json.dumps(dict(width_mm=1,radius_mm=80,wavelength_nm=532,
        model="Scalar 1D Fraunhofer intensity near normal, curved phase screen, unit transmission, uniform illumination, binary 50% fill, 0.75 um ridge height. None denotes bare control. No drying dynamics.",
        results=fine, coarser_grid=coarse),indent=2)+"\n")
    print(out)
    print(fine)
