"""Phase XVI scalar-drive null and aperture requirements. Run from repo root."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "build/experiments/liquid-coating"
OUT = BASE / "phase-XVI"
OUT.mkdir(exist_ok=True)
rows = []
for fov in (15, 30, 60, 90):
    # Midpoint quadrature on a square visual-angle chart.
    x = ((np.arange(400)+0.5)/400-0.5)*fov
    eccentricity = np.hypot(x[:, None], x)
    pitch = 1 + eccentricity/2.5  # illustrative arcminutes
    rows.append(dict(fov_deg=fov, strict_samples=(60*fov)**2,
                     foveated_samples=round((60*fov)**2*np.mean(pitch**-2)),
                     footprint_mm=3+28*np.tan(np.deg2rad(fov/2))))
# Phase XV supplies radiometrically weighted point responses at both eyes.
# Four equally powered sources under common excitation, mutually incoherent.
# Point crops in XV are recentered; use each as its own disjoint image tile.
metrics = []
fig, axes = plt.subplots(2, 4, figsize=(10, 5))
with np.load(BASE/"phase-XV/retinal.npz") as data:
    for eye, axrow in zip((-.032,.032),axes):
        h = data[f"{eye:g} plane dipoles"]
        ideal = data[f"{eye:g} ideal routed rays"]
        for focus, ax in enumerate(axrow):
            column = h[:,focus].ravel()
            target = ideal[:,focus].ravel()
            gain = np.clip(column@target/(column@column),0,1)
            estimate = gain*h[:,focus]
            metrics.append(dict(eye=eye, focus_diopters=[2,1,.5,0][focus],
                singular_value_W=float(np.linalg.norm(column)),drive=float(gain),
                relative_error=float(np.linalg.norm(estimate.ravel()-target)/np.linalg.norm(target)),
                captured_crop_W=float(estimate.sum())))
            ax.imshow(np.block([[estimate[0],estimate[1]],[estimate[2],estimate[3]]]),cmap="inferno")
            ax.set_title(f"{eye*1000:g} mm, {[2,1,.5,0][focus]} D")
            ax.axis("off")
fig.tight_layout()
fig.savefig(OUT/"retinal.png")
(OUT/"bounds.json").write_text(json.dumps(dict(fields=rows,retinal=metrics),indent=2))
