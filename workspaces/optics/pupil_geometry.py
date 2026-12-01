"""Screen equal-power rectangular arrays of separable irradiance profiles."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.special import gamma, gammainc
from scipy.optimize import differential_evolution

from .pupil_expansion import maps_for_fov, pupil_copy_capture


def capture(x, y, pitch, scale, order, radius, nodes):
    # Integrate horizontal slices of the circular pupil. Each 1-D beam density
    # integrates to one, including for overlapping copies.
    theta, weights = nodes
    theta = theta * np.pi / 2
    offset = radius * np.sin(theta)
    chord = radius * np.cos(theta)
    centers = np.arange(-1, 2)
    dx = (x[:, None, None] + offset[None, :, None] - centers * pitch[0]) / scale[0]
    dy = y[:, None, None] - centers * pitch[1]
    if order:
        density = np.exp(-abs(dx)**order) / (2 * scale[0] * gamma(1 + 1/order))
        def primitive(z):
            return .5 * np.sign(z) * gammainc(1/order, abs(z / scale[1])**order)
    else:
        # Exact alternative for tiled uniform rectangles handled separately.
        raise ValueError("expected positive beam order")
    mass = primitive(dy + chord[None, :, None]) - primitive(dy - chord[None, :, None])
    return (mass.mean(axis=2) * weights * chord * np.pi / 2) @ density.mean(axis=2).T


def run(card):
    card = {**card, "sampling": {**card["sampling"], "field_points_per_axis": 61}}
    target = card["target"]
    w, h = target["eyebox_width_height_mm"]
    r = card["pupil_diameter_mm"] / 2
    arch = dict(grating=card["thin_grating"], sectors=card["ideal_routing"]["field_centers_deg"], routed=True)
    def grid(step):
        x, y = [np.linspace(-v/2, v/2, round(v/step)+1) for v in (w,h)]
        xx, yy = np.meshgrid(x,y)
        efficiency, uniformity, _ = maps_for_fov(card, arch, target["diagonal_fov_deg"], xx, yy, np.ones_like(xx))
        return x, y, efficiency, uniformity
    # Reflections about both axes preserve intensity and aperture transmission.
    x,y,e,_ = grid(.5)
    x,y,e = x[x>=0],y[y>=0],e[len(y)//2:,len(x)//2:]
    nodes = np.polynomial.legendre.leggauss(12)
    routed = card["ideal_routing"]
    base = [*routed["replica_pitch_xy_mm"], *([routed["exit_pupil_sigma_mm"]*np.sqrt(2)]*2)]
    candidates = [("baseline",2,base)]
    for name,order,fixed in [("spacing",2,True),("elliptical Gaussian",2,False),("fourth order",4,False),("eighth order",8,False)]:
        def params(z):
            return list(z) + (base[2:] if fixed else [])
        def objective(z):
            p = params(z)
            return -(capture(x,y,p[:2],p[2:],order,r,nodes)*e).min()
        bounds = [(5,9),(5,10)] + ([] if fixed else [(2,6),(2,6)])
        opt = differential_evolution(objective,bounds,seed=37,popsize=6,maxiter=45,tol=.0005)
        candidates.append((name,order,params(opt.x)))
    x,y,e,u = grid(.125)
    nodes = np.polynomial.legendre.leggauss(32)
    results = {}
    for name,order,p in candidates:
        frac = capture(x,y,p[:2],p[2:],order,r,nodes)
        if name == "baseline":
            xx,yy = np.meshgrid(x,y)
            reference = pupil_copy_capture({**card, **routed},xx,yy,True).mean(axis=-1)
            np.testing.assert_allclose(frac,reference,atol=1e-10)
        results[name] = dict(pitch_xy_mm=p[:2], profile_scale_xy_mm=p[2:], order=order,
                             **metrics(frac*e,u,card))
    # Edge-to-edge, nonoverlapping copies form one uniformly illuminated
    # rectangle. Extend each outer edge by the pupil radius for full capture.
    area = (w+2*r)*(h+2*r)
    results["ideal tiled uniform rectangles"] = dict(pitch_xy_mm=[(w+2*r)/3,(h+2*r)/3],
            **metrics(np.pi*r*r/area*e,u,card))
    return results


def metrics(power, uniformity, card):
    gate = card["acceptance"]
    passes = ((power >= gate["min_incident_to_pupil_power_fraction"]) &
              (uniformity >= gate["min_field_uniformity_fraction"]))
    return dict(minimum_power=float(power.min()), passing_grid_fraction=float(passes.mean()),
                minimum_field_uniformity=float(uniformity.min()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    card = json.loads(args.card.read_text())
    results = run(card)
    args.out.mkdir(parents=True,exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="pupil-geometry-",dir=args.out)) / "summary.json"
    dest.write_text(json.dumps(dict(card=card, field_points_per_axis=61, verification_step_mm=.125,
                                    equal_copy_power=1/9, results=results),indent=2)+"\n")
    print(dest)
