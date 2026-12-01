"""Reduced cross-section drying model and polarization-resolved Fourier modal screen."""
import argparse
import itertools
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eig
from workspaces.s4.te_reference import cascade


def assemble(diameter, loading, seed, cfg):
    """Overdamped thermal disks between glass and a descending evaporation front, in um and s."""
    rng = np.random.default_rng(seed)
    width, wet = cfg["width_um"], cfg["wet_height_um"]
    count = round(loading * width * wet / (np.pi*(diameter/2)**2))
    radius = diameter/2 * rng.normal(1, cfg["size_cv"], count)
    pos = rng.uniform([0, 0], [width, wet], (count, 2))
    # Stokes-Einstein free-sphere mobility, used in the meridional approximation.
    diffusion = 1.380649e-23*cfg["temperature_K"]/(6*np.pi*cfg["viscosity_Pa_s"]*radius*1e-6)*1e12
    # Hard-contact projection is the short-range, strongly repulsive limit.
    stop = max(2*radius.max(), np.pi*(radius**2).sum()/(width*.78))
    steps = cfg["steps"]
    dt = (wet-stop)/cfg["recession_um_s"]/steps
    for height in np.linspace(wet, stop, steps):
        pos += rng.normal(size=pos.shape)*np.sqrt(2*diffusion[:,None]*dt)
        for _ in range(10):
            pos[:,0] %= width
            pos[:,1] = np.clip(pos[:,1],radius,height-radius)
            i,j = np.triu_indices(count,1)
            delta = pos[i]-pos[j]
            delta[:,0] -= width*np.rint(delta[:,0]/width)
            dist = np.linalg.norm(delta,axis=1)
            correction = delta*(.5*np.maximum(radius[i]+radius[j]-dist,0)/np.maximum(dist,1e-12))[:,None]
            np.add.at(pos,i,correction)
            np.add.at(pos,j,-correction)
    return pos,radius


def silica(wavelength):
    # Malitson fused silica, wavelength in micrometers.
    w2 = wavelength**2
    return np.sqrt(1+sum(b*w2/(w2-c**2) for b,c in
                          zip([.6961663,.4079426,.8974794],[.0684043,.1162414,9.896161])))


def layers(pos,r,width,nx,nz):
    top = (pos[:,1]+r).max()
    x = (np.arange(nx)+.5)*width/nx
    z = (np.arange(nz)[::-1]+.5)*top/nz
    dx = (x[:,None]-pos[:,0]+width/2)%width-width/2
    solid = ((z[:,None,None]-pos[:,1])**2 + dx**2 <= r**2).any(axis=2)
    return solid,top


def modal(fill,height,width,wavelength,angle,pol,harmonics, *, indices=None, return_reflection=False):
    """Layer eigenmodes, Li inverse rule for TM, scattering matrix propagation."""
    orders = np.arange(-harmonics,harmonics+1)
    dif = orders[:,None]-orders
    eye = np.eye(len(orders))
    kx = np.sin(np.deg2rad(angle))+orders*wavelength/width
    k = np.diag(kx)
    def port(n):
        q = np.sqrt(n*n-kx*kx+0j)
        return q if pol=="TE" else q/n**2
    def junction(w,v,wn,vn):
        matrix = np.block([[w,-wn],[-v,-vn]])
        rhs = np.block([[-w,wn],[-v,-vn]])
        a,b = np.vsplit(np.linalg.solve(matrix,rhs),2)
        return (*np.hsplit(a,2),*np.hsplit(b,2))
    w,v = eye,np.diag(port(1))
    stack = (0*eye,eye,eye,0*eye)
    low, high = indices if indices is not None else (1., silica(wavelength))
    for row in fill:
        eps = low**2+(high**2-low**2)*row
        conv = np.fft.fft(eps)[dif]/len(row)
        if pol=="TE":
            values,wn = np.linalg.eigh(conv-k@k)
            q = np.sqrt(values+0j)
            vn = wn*q
        else:
            inv = np.fft.fft(1/eps)[dif]/len(row)
            values,wn = eig(eye-k@np.linalg.solve(conv,k),inv)
            q = np.sqrt(values+0j)
            q = np.where(q.imag < -1e-9,-q,q)
            vn = inv@(wn*q)
        stack = cascade(stack,junction(w,v,wn,vn),eye)
        p = np.diag(np.exp(2j*np.pi*q*height/(len(fill)*wavelength)))
        stack = cascade(stack,(0*eye,p,p,0*eye),eye)
        w,v = wn,vn
    sub = port(1.5)
    stack = cascade(stack,junction(w,v,eye,np.diag(sub)),eye)
    amplitudes = stack[2][:,harmonics]
    incoming = port(1)
    transmitted = abs(amplitudes)**2*sub.real/incoming[harmonics].real
    reflected = abs(stack[0][:,harmonics])**2*incoming.real/incoming[harmonics].real
    # Single pass through parallel uncoated rear face, no internal recycling.
    back = 4*sub.real*incoming.real/np.maximum(abs(sub+incoming)**2,1e-20)
    result = kx, transmitted*back, amplitudes, abs(1-transmitted.sum()-reflected.sum())
    return (*result, reflected, stack[0][:,harmonics]) if return_reflection else result


def measure(fill,height,width,wave,angle,harmonics,normal_tilt=0):
    rows = [modal(fill,height,width,wave,angle,p,harmonics) for p in ("TE","TM")]
    kx = rows[0][0]
    power = (rows[0][1]+rows[1][1])/2
    direction = np.degrees(np.arcsin(np.clip(kx,-1,1)))
    selected = (abs(direction+normal_tilt)<=3) & (np.arange(len(kx))!=harmonics)
    idx = int(np.argmin(abs(kx+np.sin(np.deg2rad(normal_tilt)))))
    return dict(order=int(idx-harmonics),target_order_te_phase=float(np.angle(rows[0][2][idx])),
                target_order_te_power=float(rows[0][1][idx]) if selected[idx] else 0.,
                transmission=float(power.sum()), target=float(power[selected].sum()),
                off_specular=float(power[abs(direction-angle)>2.5].sum()),
                specular_phase_rad=float(np.angle(rows[0][2][harmonics])),
                energy_error=float(max(r[3] for r in rows)))


def run(cfg,out):
    out.mkdir(exist_ok=True,parents=True)
    dest = Path(tempfile.mkdtemp(prefix="materials-discovery-",dir=out))
    baseline = []
    for h in [7,15,25]:
        fill = np.zeros((1,1024))
        fill[:,:512] = .74
        for pol in ["TE","TM"]:
            _,t,_,err = modal(fill,.75,1.064,.532,30,pol,h)
            baseline.append(dict(harmonics=h, polarization=pol, target=float(t[h-1]),energy_error=float(err)))
    rows = []
    for d,load in itertools.product(cfg["diameters_um"],cfg["cross_section_loadings"]):
        start = time.perf_counter()
        trials = []
        normal = []
        for seed in cfg["seeds"]:
            pos,r = assemble(d,load,seed,cfg)
            mask,height = layers(pos,r,cfg["width_um"],256,12)
            name = f"d{d}-v{load}-s{seed}.npz"
            np.savez_compressed(dest/name,centers_um=pos,radius_um=r,material_mask=mask)
            samples = []
            for wave,angle in itertools.product([.45,.532,.63],[20.,25.,30.,35.]):
                samples.append(dict(wavelength_um=wave,angle_deg=angle,
                    **measure(mask,height,cfg["width_um"],wave,angle,12)))
            normal.extend(measure(mask,height,cfg["width_um"],wave,0,12) for wave in [.45,.532,.63])
            trials.append(dict(seed=seed,structure=name,height_um=height,samples=samples))
        # Select one projector setting on the first morphology, evaluate on held-out seeds.
        greens = [[s for s in trial["samples"] if s["wavelength_um"]==.532] for trial in trials]
        choice = int(np.argmax([s["target"] for s in greens[0]]))
        held = [g[choice]["target"] for g in greens[1:]]

        refined_mask,refined_height = layers(pos,r,cfg["width_um"],512,24)
        refined = measure(refined_mask,refined_height,cfg["width_um"],.532,greens[0][choice]["angle_deg"],20)
        sensitivity = []
        for radius_mm, position_mm, height_scale in itertools.product([60.,100.],[-2.,0.,2.],[.9,1.1]):
            tilt = np.degrees(np.arcsin(position_mm/radius_mm))
            setting = greens[0][choice]["angle_deg"]
            sensitivity.append(dict(radius_mm=radius_mm,position_mm=position_mm,height_scale=height_scale,
                **measure(mask,height*height_scale,cfg["width_um"],.532,setting-tilt,12,tilt)))
        response = np.array([np.sqrt(g[choice]["target_order_te_power"])*
                            np.exp(1j*g[choice]["target_order_te_phase"]) for g in greens])
        # Three equal-area, periodically tiled domains, equal incident illumination.
        # Remove only relative piston. Power scattered into other orders is lost.
        calibration = dict(equal_phase_power=float(abs(response.mean())**2),
                           phase_conjugated_power=float(abs(response).mean()**2))
        rows.append(dict(three_domain_calibration=calibration,curvature_and_thickness=sensitivity,diameter_um=d,cross_section_loading=load,trials=trials,
            projector_deg=greens[0][choice]["angle_deg"],held_out_target_min=min(held),
            held_out_fixed30_min=min(g[2]["target"] for g in greens[1:]),
            normal_three_color_min_T=min(s["transmission"] for s in normal),
            normal_max_haze_proxy=max(s["off_specular"]/s["transmission"] for s in normal),
            last_seed_refined=refined, refinement_delta_target=refined["target"]-greens[-1][choice]["target"],
            seconds=time.perf_counter()-start))
    def objectives(row):
        return np.array([row["held_out_target_min"],row["normal_three_color_min_T"],-row["normal_max_haze_proxy"]])
    for row in rows:
        v = objectives(row)
        row["pareto"] = not any(np.all(objectives(other)>=v) and np.any(objectives(other)>v) for other in rows)
    rows.sort(key=lambda row:(row["normal_three_color_min_T"]>.85,row["pareto"],row["held_out_target_min"]),reverse=True)
    (dest/"results.json").write_text(json.dumps(dict(configuration=cfg,baseline=baseline,candidates=rows),indent=2,allow_nan=False))
    print(dest,flush=True)
    return dest


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--card",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(json.loads(args.card.read_text()),args.out)
