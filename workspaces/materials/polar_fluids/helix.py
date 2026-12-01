"""Reduced helix-axis tilt (one meridian), harmonic domain and guest sensitivities."""
import sqlite3
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
def main():
    rng=np.random.default_rng(734)
    n=64
    dx=2e-6
    k=2*np.pi*np.fft.fftfreq(n,dx)
    # Discrete periodic gradient energy K h |grad tilt|²/2
    lap=(4*np.sin(k*dx/2)**2/dx**2)
    rows=[]
    axes_rows=[]
    for trial in range(256):
        h=rng.uniform(4,10)*1e-6
        K=3e-12*10**rng.uniform(-.5,.5)
        pitch=rng.uniform(.29,.46)*1e-6
        q=2*np.pi/pitch
        P=rng.uniform(.04,.047)
        wb,wa=10**rng.uniform(-6,-4,2)
        residual=10**rng.uniform(-5,-2)
        viscosity=10**rng.uniform(-1,2)
        flexo=rng.uniform(-20,20)*1e-12
        texture=np.fft.ifft(np.fft.fft(rng.normal(size=n))*np.exp(-.5*(k*8e-6)**2)).real
        texture=(texture-texture.mean())/texture.std()
        bottom=.13*texture
        air=rng.uniform(-.25,.25)
        for E in (0.,2e3,1e4):
            # Fast microscopic twist relaxes to transverse E at fixed slow axis.
            # Field energy change -(PE)^2 sin²(angle(axis,E))/(4Kq²).
            field=(P*E)**2*h/(2*K*q*q)
            electro=h*(P*residual)**2/(2*8.854e-12*10)
            spring=wa+wb+field+electro+K*h*lap
            torque=wb*bottom+wa*air+flexo*E
            eq=np.fft.fft(torque)/spring
            init=np.fft.fft(np.full(n,.30)) # post-shear ensemble; no measured shear rate
            tau=viscosity*h/spring
            final=np.fft.ifft(eq).real
            one=np.fft.ifft(eq+(init-eq)*np.exp(-1/tau)).real
            # Orthogonal tilt has no aligning torque from a single lateral field.
            # Roll the patch map to retain its spectrum with a different orientation.
            transverse_spring=spring-field
            transverse=np.fft.ifft(np.fft.fft(wb*np.roll(bottom,11)-wa*air)/transverse_spring).real
            axes_rows.append((trial,E,np.degrees(np.sqrt(np.mean(final**2+transverse**2))),
                              np.sqrt(K*h/transverse_spring[0])*1e6))
            rows.append((trial,E,h,K,pitch,P,wa,wb,residual,viscosity,flexo,
                         np.degrees(np.sqrt(np.mean(final**2))),np.degrees(final.std()),
                         np.degrees(np.sqrt(np.mean(one**2))),tau[0],P*E/(K*q*q)))
    db=sqlite3.connect(ROOT/"materials.sqlite")
    db.execute("create table if not exists helix_trials(trial,field_V_m,h_m,K_N,pitch_m,P_C_m2,Wair,Wglass,residual,gamma,e_C_m,rms_deg,spread_deg,rms_1s_deg,tau0_s,weak_field_ratio,primary key(trial,field_V_m))")
    db.executemany("insert or replace into helix_trials values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",rows)
    db.execute("create table if not exists guest_limits(distance_R0,quench_Kc,transfer_fraction,yield_survival,guest_order,polarization_ratio,primary key(distance_R0,quench_Kc,guest_order))")
    for r in [.5,1,2]:
        for kc in [0,.1,1,10]:
            for S in [0,.3,.6]:
                db.execute("insert or replace into guest_limits values(?,?,?,?,?,?)",(r,kc,1/(1+r**6),1/(1+kc),S,(1+2*S)/(1-S)))
    # Dilution-only null for a guest replacing host+dopant in a fixed ratio.
    # Gaussian spectral overlap at normalized detuning; field/host shifts remain unknown.
    db.execute("create table if not exists guest_band(guest_wt_percent,relative_HTP_change,band_nm,emission_center_nm,sigma_nm,relative_overlap,primary key(guest_wt_percent,relative_HTP_change))")
    for wt in [0,.1,.4,.8]:
        for change in [-.05,0,.05]:
            band=546/((1-wt/100)*(1+change))
            overlap=np.exp(-.5*((band-546)/12)**2)
            db.execute("insert or replace into guest_band values(?,?,?,?,?,?)",(wt,change,band,546,12,overlap))
    db.execute("create table if not exists axis_response(trial,field_V_m,total_rms_deg,elastic_correlation_um,primary key(trial,field_V_m))")
    db.executemany("insert or replace into axis_response values(?,?,?,?)",axes_rows)
    db.commit()
    db.close()
    fig,ax=plt.subplots(1,2,figsize=(8,3.4))
    data=np.array(rows)
    for E in (0,2e3,1e4):
        a=data[(data[:,1]==E) & (data[:,15]<.3)]
        print(E,'quantiles RMS / spread / 1s RMS / tau / field ratio',np.quantile(a[:,11:], [.1,.5,.9],axis=0))
        ax[0].plot(np.sort(a[:,11]),np.linspace(0,1,len(a)),label=f"{E/1000:g} kV/m")
        ax[1].scatter(a[:,8],a[:,14],s=4,alpha=.35)
    ax[0].set(xlabel="RMS tilt from normal (degrees)",ylabel="Scenario cumulative fraction")
    ax[0].legend()
    ax[1].set(xscale="log",yscale="log",xlabel="Residual polarization charge fraction",ylabel="Slowest relaxation (s)")
    fig.tight_layout()
    fig.savefig(ROOT/"helix.png")
if __name__=="__main__":
    main()
