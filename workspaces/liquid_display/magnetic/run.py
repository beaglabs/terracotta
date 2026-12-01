"""Incremental ferronematic response around a uniform oblique bias, all units SI."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..cooperative.run import Film, SIZE, q2, READ, goal, detection

OUT = Path("build/experiments/liquid-coating/magnetic-assist")
M, K, gamma = 200., 17e-12, .13
mu0 = 4*np.pi*1e-7


def dynamics(p, film, B, coupling):
    # b = d ln(effective bias torque)/d(cis fraction), signed and unknown.
    force = np.fft.fft2(p-p.mean()) * M*B*coupling/np.sqrt(2)/gamma
    rate = (K*(q2+film.z**2)+M*B/np.sqrt(2))/gamma
    loss = np.log(2)/240+film.D*q2
    start = force/rate*(1+np.expm1(-rate*.005)/(rate*.005))
    # Integrate an exponentially decaying guest grating after shuttering.
    delta = rate-loss
    integral = np.divide(np.exp(-loss*.05)-np.exp(-rate*.05),delta,
                         out=.05*np.exp(-rate*.05),where=np.abs(delta)>1e-9)
    return np.fft.ifft2(start*np.exp(-rate*.05)+force*integral).real


def retina(film,dn):
    field = np.exp(2j*np.pi*film.h*dn/546e-9)
    power = READ*film.capture*abs(np.fft.fft2(field-field.mean())/SIZE**2)**2
    return np.bincount(film.bins,power[film.valid],minlength=256).reshape(16,16)


def coil():
    # Midplane Biot-Savart quadrature for a pair of thin Helmholtz coils.
    radius, turns, field = .020, 40, .005
    current = field*radius/(mu0*turns*(4/5)**1.5)
    resistance = 1.68e-8*(4*np.pi*radius*turns)/(.20e-6)
    axis = np.linspace(-.015,.015,81)
    x,y = np.meshgrid(axis,axis)
    bz = np.zeros_like(x)
    for a in np.arange(360)*np.pi/180:
        dx,dy = x-radius*np.cos(a),y-radius*np.sin(a)
        bz += (-np.sin(a)*dy-np.cos(a)*dx)*radius*np.pi/180/(dx*dx+dy*dy+(radius/2)**2)**1.5
    bz *= 2*mu0*turns*current/(4*np.pi)
    assert np.isclose(bz[40,40],field)
    return bz,dict(current_A=current,resistance_ohm=resistance,continuous_W=current**2*resistance)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    film=Film(.01,.1)
    rng=np.random.default_rng(31)
    cmd=np.r_[np.full(256,.7),rng.uniform(-np.pi,np.pi,256)]
    error=lambda im: float(np.linalg.norm(im-goal*1e-9)/np.linalg.norm(goal*1e-9))
    best=error(film.responses(cmd)[1])
    for _ in range(24):
        prop=cmd+rng.normal(0,.2,512)
        prop[:256]=np.clip(prop[:256],0,1)
        score=error(film.responses(prop)[1])
        if score<best:
            best,cmd=score,prop
    _,baseline,dn,_,p,_=film.responses(cmd)
    maps={'baseline_W':baseline,'cis':p}
    bz,hardware=coil()
    maps['coil_midplane_T']=bz
    rows=[]
    for b in (0.,.001,.005,.010):
        for slope in (-10,-1,0,1,10):
            angle=dynamics(p,film,b,slope)
            im=retina(film,dn+.2*angle)
            if b*slope==0:
                np.testing.assert_allclose(im,baseline,atol=1e-24)
            rows.append(dict(B_mT=1000*b,torque_slope=slope,error=error(im),
                contrast_pW=float((im[goal>0].mean()-im[goal==0].mean())*1e12)))
            if b==.005 and slope==1:
                maps.update(locked_platelet_tilt_rad=angle,assisted_W=im)
    # Favorably assign the full differential magnetic energy density to normal traction.
    pressure=np.fft.fft2(p-p.mean())*M*.005
    maps['static_relief_m']=np.fft.ifft2(pressure/(.03*q2+1000*9.81)).real
    pitch=np.geomspace(.5,10,100)
    stiffness=K*((2*np.pi/(pitch*1e-6))**2+film.z**2)
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for field in (.001,.005,.010):
        axes.flat[0].loglog(pitch,M*field/np.sqrt(2)/(stiffness+M*field/np.sqrt(2)),label=f'{field*1000:g} mT')
    axes.flat[0].set(xlabel='Period (µm)',ylabel='Static tilt / fractional torque change (rad)')
    axes.flat[0].legend()
    for ax,(key,scale,label) in zip(axes.flat[1:],[
            ('coil_midplane_T',1e3,'Coil midplane (mT), 30 mm span'),
            ('locked_platelet_tilt_rad',1e6,'Patterned tilt (µrad), 64 µm span'),
            ('static_relief_m',1e12,'Equilibrium relief (pm), 64 µm span'),
            ('baseline_W',1e12,'Shuttered baseline (pW/bin)'),
            ('assisted_W',1e12,'Shuttered, unit slope (pW/bin)')]):
        opts={'vmin':0,'vmax':max(maps['assisted_W'].max(),baseline.max())*scale} if key.endswith('_W') else {}
        fig.colorbar(ax.imshow(maps[key]*scale,**opts),ax=ax)
        ax.set_title(label,fontsize=9)
    fig.savefig(OUT/'response.png',dpi=160)
    assert np.isfinite(maps['static_relief_m']).all() and np.allclose(dynamics(np.ones_like(p),film,.005,1),0)
    np.savez_compressed(OUT/'maps.npz',**maps)
    (OUT/'results.json').write_text(json.dumps(dict(conditions=rows,coil_5mT=hardware,
        threshold_pW=[float(detection(a,.05)*1e12) for a in (100,1000,10000)],
        peak_equilibrium_relief_pm=float(abs(maps['static_relief_m']).max()*1e12)),indent=2))


if __name__=='__main__':
    main()
