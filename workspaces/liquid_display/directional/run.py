"""Phase XV exit-ray requirements and incoherent retinal reconstruction."""
import json
import numpy as np
from scipy.optimize import brentq, nnls
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..continuous.run import GREEN, PUMP
from ..modes import PUPIL, RELIEF, pupil_bundle
from ..pic.run import ROOT, AMBIENTS
from ..writing.run import detection

OUT = ROOT/'build/experiments/liquid-coating/phase-XV'
DEPTHS = np.array([.5,1.,2.,np.inf])
DIAMETER = 2*PUPIL
TOL = np.deg2rad(1/60)
RATE = 60
HEAT_ABS = .15
EMITTED = PUMP*9e-6*HEAT_ABS*.8*450/546
THRESHOLDS = np.array([detection(a,.05) for a in AMBIENTS])


def airy(x):
    from scipy.special import j1
    return (2*j1(x)/x)**2


def inverse():
    # Neighbor intensity of 1% for a circular exit aperture, on its central lobe.
    x = brentq(lambda x: airy(x)-.01,.1,3.8)
    fovs = []
    for fov in (15,30,60,90):
        ang = np.deg2rad(fov)
        width = DIAMETER+2*RELIEF*np.tan(ang/2)
        native_step = ang/16
        spatial = int(np.ceil(DIAMETER/(.5*TOL)))
        modes = 16**2*spatial**2
        fovs.append(dict(fov_deg=fov, clear_width_mm=width*1e3,
            coarse_pitch_deg=fov/16, coarse_airy_diameter_mm=x*GREEN/(np.pi*np.sin(native_step))*1e3,
            fine_modes_1arcmin_per_pupil=(fov*60)**2,
            coarse_image_total_pupil_W=(256*THRESHOLDS).tolist(),
            coarse_light_field_samples_per_eye=modes,
            coarse_rgb_serial_samples_per_second=3*RATE*modes))
    depths = []
    for depth in DEPTHS:
        swing = DIAMETER/depth
        pupil_samples = max(1,int(np.ceil(swing/TOL)))
        depths.append(dict(distance_m=None if np.isinf(depth) else depth,
            pupil_ray_angle_span_deg=np.rad2deg(swing),
            pupil_samples_across=pupil_samples, pupil_step_mm=DIAMETER/pupil_samples*1e3,
            directional_samples_per_point=pupil_samples**2,
            nominal_spatial_emitter_density_mm2=(pupil_samples/(DIAMETER*1e3))**2))
    return dict(fovs=fovs,depths=depths,
        diffraction_aperture_min_mm_RGB_1arcmin=(x*np.array([450e-9,GREEN,630e-9])/(np.pi*np.sin(TOL))*1e3).tolist(),
        gaussian_FWHM_max_arcmin_for_1pct_neighbor=np.sqrt(4*np.log(2)/np.log(100)),
        min_useful_emitted_fraction_256_bins=(256*THRESHOLDS/EMITTED).tolist(),
        min_useful_emitted_fraction_256_bins_rgb_equal_budget=(3*256*THRESHOLDS/EMITTED).tolist())


def kernel(off_axis, name):
    cosine = np.cos(off_axis)
    if name=='plane dipoles':
        # Sum of two mutually incoherent orthogonal in-plane electric dipoles.
        return 3*(1+cosine**2)/(16*np.pi)
    if name=='dipolar Huygens':
        # Co-located balanced electric and magnetic dipoles.
        return 3*(1+cosine)**2/(16*np.pi)
    # Optimistic Gaussian fit to the published FWHM of a fixed photonic crystal.
    sigma = np.deg2rad(6.5)/np.sqrt(8*np.log(2))
    return np.exp(-.5*(off_axis/sigma)**2)/(2*np.pi*sigma**2)


def angular_fit():
    results = {}
    for fov in (15,30,60,90):
        step = np.deg2rad(fov/16)
        t = np.arange(16)*step
        desired = np.zeros(16)
        desired[[3,7,12]]=1
        rows = {}
        for name in ('plane dipoles','dipolar Huygens','6.5 degree reference'):
            m = kernel(abs(t[:,None]-t[None,:]),name)
            m /= m.max()
            weights,_ = nnls(m,desired)
            sv = np.linalg.svd(m,compute_uv=False)
            rows[name] = dict(error=np.linalg.norm(m@weights-desired)/np.linalg.norm(desired),
                nearest_neighbor_ratio=m[0,1],rank_at_1pct=int(np.sum(sv>=sv[0]*.01)))
        results[str(fov)] = rows
    return results


def depth_images():
    angles = np.deg2rad(np.linspace(-2,2,129))
    edges = np.r_[angles-(angles[1]-angles[0])/2,angles[-1]+(angles[1]-angles[0])/2]
    image_size = len(angles)
    ax, ay = np.meshgrid(angles,angles)
    retinal_slopes = np.stack((ax,ay),axis=-1)
    bin_area = (angles[1]-angles[0])**2
    views, rows = {}, []
    for eye in (-.032,.032):
        for label in ('plane dipoles','dipolar Huygens','6.5 degree reference','ideal routed rays'):
            images = np.zeros((len(DEPTHS),len(DEPTHS),image_size,image_size))
            for i,depth in enumerate(DEPTHS):
                # Four point objects. The final one is fixed in angle at infinity.
                center = [-.02,-.045,.03,.02][i]
                theta = center if np.isinf(depth) else (center-eye)/depth
                for point in pupil_bundle(49):
                    source = (1-RELIEF/depth)*point - [RELIEF*theta,0]
                    aim = (point-source)/RELIEF
                    for j,focus in enumerate(DEPTHS):
                        if label=='ideal routed rays':
                            relative = aim-point/focus-[theta,0]
                            hist = np.histogram2d([relative[1]],[relative[0]],bins=[edges,edges])[0]
                        else:
                            # Integrate the continuous ray density at retinal bin centers.
                            scale = 1/RELIEF-1/focus
                            rays = (retinal_slopes+[theta,0]+source/RELIEF)/scale
                            slopes = (rays-source)/RELIEF
                            norm = np.sqrt(1+np.sum(slopes**2,axis=-1))
                            cosine = (1+slopes@aim)/(norm*np.sqrt(1+aim@aim))
                            off_angle = np.arccos(np.clip(cosine,-1,1))
                            jac = bin_area/(scale*RELIEF)**2/norm**3
                            hist = kernel(off_angle,label)*jac*(np.sum(rays**2,axis=-1)<=PUPIL**2)
                        images[i,j] += EMITTED/4/49*hist
            for i,depth in enumerate(DEPTHS):
                focused = images[i,i]
                peak = focused.max()
                rows.append(dict(eye_m=eye,pattern=label,depth_m=None if np.isinf(depth) else depth,
                    in_focus_peak_W=peak,local_crop_W=focused.sum(),
                    defocus_peak_relative=(images[i].max(axis=(1,2))/peak).tolist(),
                    central_bin_fraction=focused[image_size//2,image_size//2]/focused.sum()))
            views[f'{eye:g} {label}'] = images
    return views, rows


def kinetics():
    kt = 1.380649e-23*298
    viscosity = .1
    rows = []
    for radius in (25e-9,100e-9,1e-6,10e-6,1e-3):
        drag = 8*np.pi*viscosity*radius**3
        # Two-dimensional OU fluctuations for a dipole in a strong aligning field.
        torque_energy = kt/(TOL/2)**2
        volume = 4*np.pi*radius**3/3
        rows.append(dict(radius_m=radius,free_dipole_rotation_s=drag/(2*kt),
            required_alignment_energy_J=torque_energy,strong_field_relax_s=drag/torque_energy,
            saturated_field_T_if_entire_sphere_magnetic=torque_energy/(4e5*volume)))
    dispersion = []
    for absorptance in (.05,.15,.30):
        number = -np.log1p(-absorptance)/(1e-16*8e-6)
        # Illustrative 25 nm spheres, host 1.5 and particle 2.0 at read.
        k = 2*np.pi*1.5/GREEN
        ratio = (2/1.5)**2
        scatter = 8*np.pi/3*k**4*(25e-9)**6*((ratio-1)/(ratio+2))**2
        transmission = np.exp(-number*(scatter+2e-17)*8e-6)
        for quench in (0,1,9):
            # Rates normalized to the unmodified total lifetime inverse.
            eta = .8/(1+quench)
            dispersion.append(dict(pump_absorption=absorptance,number_m3=number,
                ballpark_fast_encounter_s=3*viscosity/(8*kt*number),
                read_ballistic_T=transmission,scatter_fraction=-np.expm1(-number*scatter*8e-6),
                normalized_quench_rate=quench,quantum_efficiency=eta,
                first_pass_emission_W=PUMP*9e-6*absorptance*eta*450/546*transmission))
    return dict(orientation=rows,dispersion=dispersion,
        minimum_film_heat_W=PUMP*9e-6*HEAT_ABS-EMITTED,
        effective_phi_pump_example=.15,
        extinction_ceiling_m_inv=-np.log(.85)/8e-6,scatter_ceiling_m_inv=-np.log(.97)/8e-6,
        cavity_line_nm_at_Q1000=546/1000,
        lorentzian_min_channel_spacing_linewidth_1pct=np.sqrt(99)/2,
        purcell_example=[dict(F=F,eta=F*.8/(F*.8+.2)) for F in (1,2,10)],
        green_mode_pupil_photons_s=(THRESHOLDS*GREEN/(6.62607015e-34*299792458)).tolist(),
        all_power_equal_rgb_1arcmin_15deg_W=EMITTED/(3*810000),
        coating_area_pump_W_1cm2=PUMP*1e-4,
        coating_heat_W_1cm2=(PUMP*HEAT_ABS*(1-.8*450/546))*1e-4)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    maps, rows = depth_images()
    result=dict(inverse=inverse(),angular=angular_fit(),depth=rows,materials=kinetics(),
        thresholds_W=THRESHOLDS.tolist(),emitted_W=EMITTED)
    (OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    assert all(np.isfinite(m).all() and m.sum(axis=(-2,-1)).max()<=EMITTED/4*1.001 for m in maps.values())
    np.savez_compressed(OUT/'retinal.npz',**maps)
    fig, axs = plt.subplots(3,4,figsize=(12,9),layout='constrained')
    for axes,label in zip(axs,('plane dipoles','6.5 degree reference','ideal routed rays')):
        array = maps[f'-0.032 {label}']
        for idx,ax in enumerate(axes):
            scene = array[idx,idx]
            ax.imshow(10*np.log10(np.maximum(scene/scene.max(),1e-6)),vmin=-50,vmax=0,
                      extent=(-2,2,-2,2),origin='lower')
            ax.set_title(f'{label} | {DEPTHS[idx]:g} m')
    fig.savefig(OUT/'retinal.png',dpi=150)

if __name__=='__main__':
    main()
