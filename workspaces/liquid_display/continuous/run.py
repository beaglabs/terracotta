"""Phase XIV analytical bounds and CPU optical comparisons."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls

from ..modes import PUPIL, RELIEF, ray_operator
from ..pic.run import AMBIENTS, PERIOD, READ, ROOT, Circuit
from ..writing.run import detection
from ..cooperative.run import Film, SIZE, q2
from ..memory.run import targets

OUT = ROOT / 'build/experiments/liquid-coating/phase-XIV'
PUMP, THICKNESS, GREEN = 943., 8e-6, 546e-9
THRESHOLDS = np.array([detection(a, .05) for a in AMBIENTS])


def architecture():
    fields = []
    for fov in (15, 30, 60, 90):
        freq = np.sin(np.deg2rad(fov/2))/np.array([450e-9, GREEN, 630e-9])
        internal_k = 1.5/GREEN
        mismatch = internal_k-np.sqrt(internal_k**2-freq[1]**2)
        fields.append(dict(fov_deg=fov, edge_cycles_m=freq.tolist(),
            horizontal_grating_edge_pitch_um=(1e6/freq).tolist(),
            depth_uniform_green_efficiency_factor=np.sinc(THICKNESS*mismatch)**2,
            required_symmetric_write_NA_365nm=(365e-9*freq/2).tolist(),
            simultaneous_complex_bins_floor_ports=257,
            clear_width_mm=2e3*(PUPIL+RELIEF*np.tan(np.deg2rad(fov/2)))))
    rng = np.random.default_rng(48)
    grid = np.array([(x,y) for x in range(4) for y in range(4)])
    sparse = rng.choice(32**2,16,replace=False)
    layouts = {'regular': grid, 'distributed': np.column_stack(np.unravel_index(sparse,(32,32)))}
    ranks = {}
    for name, xy in layouts.items():
        # One complex Fourier value per +/- pair. The DC power is fixed.
        differences = {tuple(a-b) for a in xy for b in xy if tuple(a-b)>(0,0)}
        lookup = {q:i for i,q in enumerate(sorted(differences))}
        n = len(xy)
        def gratings(u):
            amplitude = u[:n]+1j*u[n:]
            amplitude /= np.linalg.norm(amplitude)
            g = np.zeros(len(lookup),complex)
            for i,a in enumerate(xy):
                for j,b in enumerate(xy):
                    key = tuple(a-b)
                    if key in lookup:
                        g[lookup[key]] += amplitude[i]*amplitude[j].conjugate()
            return np.r_[g.real,g.imag]
        command = rng.normal(size=2*n)
        steps = np.eye(2*n)*1e-5
        jac = np.stack([(gratings(command+d)-gratings(command-d))/2e-5 for d in steps],axis=1)
        singular = np.linalg.svd(jac,compute_uv=False)
        rank = int(np.sum(singular>singular[0]*1e-7))
        assert rank<=2*n-2
        ranks[name] = dict(ports=n, difference_pairs=len(differences), local_real_rank=rank,
                           singular_values=singular.tolist())
    return dict(fields=fields, ranks=ranks, min_pitch_um=(PERIOD/np.ptp(Circuit(256,31).xy,axis=0)*1e6).tolist(),
        pitch_targets=[dict(period_um=p,write_NA_rgb=[w/(2*p) for w in (.450,.546,.630)],
                            write_NA_365nm=.365/(2*p)) for p in (.5,1,2,5,10)])


def diffraction(index_amplitude):
    return READ*(np.pi*THICKNESS*index_amplitude/GREEN)**2


def materials():
    required_index = np.sqrt(THRESHOLDS/READ)*GREEN/(np.pi*THICKNESS)
    # All incident pump power assigned to a sinusoidal heat source for this bound.
    pitch = np.geomspace(.5,10,100)*1e-6
    thermal_index = 1e-4*PUMP/(THICKNESS*.15*(2*np.pi/pitch)**2)
    kerr_index = 5.02e-18*PUMP
    # An illustrative favorable state-filling budget, not a CdSe dispersion fit.
    excitation = PUMP*400e-9/(6.62607015e-34*299792458)*2.7e-17*1e-9
    state_index = .001*excitation
    return dict(required_index=required_index.tolist(),
        kerr_W=diffraction(kerr_index), kerr_index=kerr_index,
        required_kerr_m2_W=(required_index/PUMP).tolist(),
        thermal_pitch_um=(pitch*1e6).tolist(), thermal_W=diffraction(thermal_index).tolist(),
        thermal_tau_s=(1/(1e-7*(2*np.pi/pitch)**2)).tolist(),
        state_filling_fraction=excitation,state_filling_W=diffraction(state_index),
        pump_heat_W_at_15pct_absorption_1cm2=.15*PUMP*1e-4,
        pump_source_W_at_20pct_delivery_1cm2=PUMP*1e-4/.2,
        writer_rejection_dB_at_135uW_reference_and_darkest_bin=10*np.log10(135e-6/THRESHOLDS[0]),
        writer_rejection_dB_at_1cm2_full_incident_and_darkest_bin=10*np.log10(PUMP*1e-4/THRESHOLDS[0]))


def coherent():
    # Ideal programmable complex pupil reference, two incoherently multiplexed depths.
    n = 192
    xy = (np.arange(n)-n//2)*PUPIL/(n*.49)
    x,y=np.meshgrid(xy,xy)
    mask=x*x+y*y<PUPIL**2
    # Demodulate around each object before computing the local pupil Fourier bins.
    x, y = x[mask], y[mask]
    radius2=x*x+y*y
    distances=np.array([.5,2.])
    eyes=[-.032,.032]
    pitch=GREEN/(2*PUPIL)
    # Regular pupil Fourier bins near each target, in a cropped field around each object.
    local=np.arange(-24,24)*pitch
    scenes={}
    metrics=[]
    for eye in eyes:
        for position,z in zip((-.02,.035),distances):
            theta=np.sin(np.arctan((position-eye)/z))
            pupil=np.exp(2j*np.pi/GREEN*(theta*x+radius2/(2*z)))
            for focus in distances:
                corrected=pupil*np.exp(-1j*np.pi*radius2/(GREEN*focus))
                bx=np.exp(-2j*np.pi/GREEN*np.outer(local+theta,x))
                by=np.exp(-2j*np.pi/GREEN*np.outer(local,y))
                image=abs((by*corrected)@bx.T/len(x))**2
                key=f'{eye:g}_{z:g}_{focus:g}'
                scenes[key]=image
                metrics.append(dict(eye_m=eye,object_depth_m=z,focus_m=focus,
                    angle_deg=np.rad2deg(np.arcsin(theta)),peak_relative=float(image.max())))
    return scenes,metrics


def emissive():
    # An optimistic externally addressed emitting lens with one control per spatial cell.
    n, fov = 16,15
    normal_capture=1-RELIEF/np.hypot(RELIEF,PUPIL)
    axis=np.linspace(-fov/2,fov/2,n)
    x,y=np.meshgrid(axis,axis)
    results={}
    panels={}
    # Same absorbed pump shared by the globe-spanning broad emitters.
    incident=PUMP*9e-6
    emitted=incident*.15*.8*450/546
    pupil_W=emitted*normal_capture
    for eye in (-.032,.032):
        operators=[ray_operator(n,fov,z,np.zeros(2),[0,0]) for z in (.5,2.)]
        target_planes=[]
        for scene_index, focus in enumerate((.5,2.)):
            image=np.zeros_like(x)
            for index,(position,z) in enumerate(((-.02,.5),(.035,2.))):
                theta=np.rad2deg(np.arctan((position-eye)/z))
                width=.65 if scene_index==index else 1.35
                image+=np.exp(-((x-theta)**2+y*y)/(2*width**2))
            target_planes.append(image)
        target=np.stack(target_planes)
        target *= 1e-9/target.max()
        matrix=np.vstack(operators)
        command,_=nnls(matrix,target.ravel())
        command*=min(1,pupil_W/max(command.sum(),1e-30))
        predicted=(matrix@command).reshape(target.shape)
        assert predicted.sum(axis=(1,2)).max()<=pupil_W
        results[str(eye)]=dict(relative_error=np.linalg.norm(predicted-target)/np.linalg.norm(target),
            peak_W=predicted.max(), total_W_by_focus=predicted.sum(axis=(1,2)).tolist(),
            uniform_pupil_budget_W=pupil_W, emitted_budget_W=emitted,
            minimum_heat_W=incident*.15-emitted,
            command_pupil_equivalent_W=command.sum())
        panels[f'{eye:g}_target']=target
        panels[f'{eye:g}_image']=predicted
    return panels,results


def driven_pic():
    film = Film(.01,.1)
    x,y = film.circuit.xy.T
    target = targets()['ring']*1e-9
    transfer = np.divide(1e-4/(THICKNESS*.15),q2,out=np.zeros_like(q2),where=q2>0)
    rng = np.random.default_rng(14)
    command = np.r_[np.ones(256),rng.uniform(-np.pi,np.pi,256)]

    def reconstruct(u):
        writer = np.zeros((SIZE,SIZE),complex)
        writer[y,x] = u[:256]*film.circuit.imbalance*np.exp(1j*u[256:])/16
        intensity = abs(np.fft.ifft2(writer)*SIZE**2)**2*PUMP
        spectrum = np.fft.fft2(intensity)
        index = np.fft.ifft2(spectrum*transfer).real
        # expm1 preserves weak phase modulation when suppressing the zero order.
        field = np.expm1(2j*np.pi*THICKNESS/GREEN*index)
        density = READ*film.capture*abs(np.fft.fft2(field)/SIZE**2)**2
        density[0,0] = 0
        image = np.bincount(film.bins,density[film.valid],minlength=256).reshape(16,16)
        return image,index

    def error(image):
        return np.linalg.norm(image-target)/np.linalg.norm(target)

    image,index = reconstruct(command)
    for _ in range(48):
        trial = command+rng.normal(0,.3,512)
        trial[:256] = np.clip(trial[:256],0,1)
        candidate, pattern = reconstruct(trial)
        if error(candidate)<error(image):
            command,image,index = trial,candidate,pattern
    assert reconstruct(np.zeros_like(command))[0].max()==0
    return dict(thermal_PIC_W=image,thermal_PIC_dn=index,thermal_target_W=target),dict(
        error=error(image),peak_W=image.max(),total_W=image.sum())


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    spec=architecture()
    continuous=materials()
    coherent_images, depth=coherent()
    emissive_images, emissive_result=emissive()
    driven_images,driven_result = driven_pic()
    np.savez_compressed(OUT/'retinal.npz',**coherent_images,**emissive_images,**driven_images)
    continuous['thermal_PIC'] = driven_result
    result=dict(architecture=spec,continuous=continuous,ideal_coherent_depth=depth,
                emissive=emissive_result,thresholds_W=THRESHOLDS.tolist())
    (OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    fig, axes=plt.subplots(2,4,figsize=(13,6),layout='constrained')
    for ax,(z,focus) in zip(axes[0],[(.5,.5),(.5,2),(2,2),(2,.5)]):
        ax.imshow(coherent_images[f'-0.032_{z:g}_{focus:g}'],vmin=0,vmax=1)
        ax.set_title(f'Ideal coherent {z:g} m, focus {focus:g} m')
    for ax,image,title in zip(axes[1],list(emissive_images['-0.032_target'])+
        list(emissive_images['-0.032_image']),['Target near','Target far','Emission near','Emission far']):
        ax.imshow(image*1e12,vmin=0,vmax=1000)
        ax.set_title(title+' (pW/bin)')
    for ax in axes.flat:
        ax.set_axis_off()
    fig.savefig(OUT/'retinal.png',dpi=160)
    fig, axes = plt.subplots(1,3,figsize=(10,3),layout='constrained')
    target = driven_images['thermal_target_W']*1e12
    response = driven_images['thermal_PIC_W']*1e12
    for ax,data,title in zip(axes,(target,response,response),
            ('Target (pW/bin)','Thermal PIC (target scale)','Thermal PIC (expanded scale)')):
        limit = response.max() if 'expanded' in title else target.max()
        fig.colorbar(ax.imshow(data,vmin=0,vmax=limit),ax=ax)
        ax.set_title(title)
        ax.set_axis_off()
    fig.savefig(OUT/'continuous.png',dpi=160)

if __name__=='__main__':
    main()
