"""Local scalar binary phase-grating screen on one curved meridian."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np


def screen(card, samples):
    wavelength = card["wavelength_nm"] / 1000
    half_width = card["patch_width_mm"] / 2
    x = np.linspace(-half_width, half_width, samples, endpoint=False) + half_width / samples
    tilt = -np.arcsin(x / card["surface_radius_mm"])
    inc = np.radians(card["incident_air_equivalent_angle_deg"]) - tilt
    target = np.radians(card["target_air_angle_deg"]) - tilt
    weights = np.cos(inc) / np.cos(tilt)
    tolerance = np.radians(card["acceptance_half_angle_deg"])
    pitch = wavelength / (np.sin(inc) - np.sin(target))
    center_pitch = wavelength / (np.sin(np.radians(card["incident_air_equivalent_angle_deg"]))
                                 - np.sin(np.radians(card["target_air_angle_deg"])))
    # RMS-free rectangular ridges with effective index from volume-averaged permittivity.
    ridge_index = np.sqrt(.74 * 1.46**2 + .26)
    depth_um = .75
    phase = 2*np.pi*depth_um/wavelength * (np.sqrt(ridge_index**2-np.sin(inc)**2)-np.cos(inc))
    strength = 4*np.sin(phase/2)**2
    results = {}
    for label, period in [('published_140_um',140),('published_170_um',170),
                          ('published_200_um',200),('center_pitch',center_pitch),
                          ('tailored_pitch',pitch),('tailored_plus_1_percent',1.01*pitch)]:
        # Only orders inside the acceptance interval contribute. Integrate
        # their binary phase-screen Fourier power over the illuminated patch.
        lower = np.ceil((np.sin(inc)-np.sin(target+tolerance))*period/wavelength).astype(int)
        upper = np.floor((np.sin(inc)-np.sin(target-tolerance))*period/wavelength).astype(int)
        power = np.zeros_like(x)
        for order in range(lower.min(), upper.max()+1):
            if order > 0:
                coefficient = np.sin(np.pi*order*.5)/(np.pi*order)
                power += strength*coefficient**2*((order>=lower)&(order<=upper))
        results[label] = float(np.average(power, weights=weights))
    # Both planar-stratified controls conserve transverse momentum.
    results.update(bare_lens=0., laterally_uniform_opal=0.)
    return dict(target_bin_phase_screen_power_fractions=results,
                required_arc_pitch_um=[float(pitch.min()),float(pitch.max())],
                assumed_height_um=depth_um, duty_fraction=.5, effective_ridge_index=ridge_index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", required=True,type=Path)
    parser.add_argument("--out", required=True,type=Path)
    args = parser.parse_args()
    card = json.loads(args.card.read_text())
    result = screen(card, 16001)
    coarse = screen(card, 8001)
    result["max_grid_difference_fraction"] = max(abs(v-coarse["target_bin_phase_screen_power_fractions"][k])
        for k,v in result["target_bin_phase_screen_power_fractions"].items())
    result.update(geometry=card, model="Local phase-screen order weights before interface losses. Assumed dried morphology. No drying kinetics, finite domains, prescription or scattering.",
                  published_period_source="https://doi.org/10.1007/s00339-016-0593-7")
    args.out.mkdir(exist_ok=True, parents=True)
    path = Path(tempfile.mkdtemp(dir=args.out,prefix="silica-steering-"))/"summary.json"
    path.write_text(json.dumps(result,indent=2)+"\n")
    print(path)
