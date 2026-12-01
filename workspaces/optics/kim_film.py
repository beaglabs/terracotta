"""Kim et al. 2018 spectral benchmark. Vacuum wavelengths and pitch in nm, depth in µm."""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from numpy.polynomial.hermite import hermgauss

ROOT=Path(__file__).resolve().parents[2]
CARD=ROOT/'experiments/kim2018'
PITCH={'blue':290.,'green':350.,'red':420.}
N=1.5 # ratio of reported normal spectral centers to SEM pitches
nodes,weights=hermgauss(13)
weights/=np.sqrt(np.pi)


def bragg(w,p,d,dn):
    """Uniform helical coupled-mode solution, off-band continuation included."""
    w=np.asarray(w)/1000
    k=np.pi*dn/w
    delta=2*np.pi*(N/w-1000/p)
    gamma=np.sqrt(k*k-delta*delta+0j)
    z=gamma*d
    s=np.where(abs(z)<1e-7,d,np.sinh(z)/np.where(gamma==0,1,gamma))
    return 1j*k*s/(np.cosh(z)-1j*delta*s)


def selective(w,p,d,dn,sigma,angle=0,tilt=0):
    c=np.sqrt(1-(np.sin(np.deg2rad(np.asarray(angle)-tilt))/N)**2)
    return sum(weight*abs(bragg(w,p*c*(1+np.sqrt(2)*sigma*x),d,dn))**2 for x,weight in zip(nodes,weights))


def background(w,low,scale):
    return .975-low*np.exp(-np.maximum(np.asarray(w)-400,-100)/scale)


def calibrate():
    data=np.genfromtxt(CARD/'spectra.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    def get(name):
        s=data[data['trace']==name]
        return s['wavelength_nm'],s['transmittance']
    def pred(w,col,x):
        dn,spread,order,shift,blue,red,scale=x
        fraction=(PITCH[col]-290)/130
        base=background(w,blue*(1-fraction)+red*fraction,scale)
        return base*(1-.5*order*selective(w,PITCH[col]*shift,10,dn,spread))
    def residual(x):
        return np.concatenate([pred(get(c)[0],c,x)-get(c)[1] for c in ('red','blue')])
    fit=least_squares(residual,[.14,.045,.8,1.02,.27,.1,130],
        bounds=([.035,.005,.3,.96,0,0,40],[.30,.12,1,1.08,.45,.35,320]),loss='soft_l1',f_scale=.025)
    x=fit.x
    curves={}
    for c in PITCH:
        w,y=get(c); yp=pred(w,c,x)
        curves[c]=dict(wavelength_nm=w.tolist(),measured=y.tolist(),predicted=yp.tolist(),
            rmse=float(np.mean((y-yp)**2)**.5),minimum_nm=float(w[np.argmin(y)]),
            predicted_minimum_nm=float(w[np.argmin(yp)]))
    w,y=get('RH'); wl,left=get('LH')
    mask=(w>=400)&(w<=600)
    w=w[mask]; y=y[mask]/np.interp(w,wl,left)
    yp=1-x[2]*selective(w,290*x[3],10,x[0],x[1])
    curves['RH_over_LH']=dict(wavelength_nm=w.tolist(),measured=y.tolist(),predicted=yp.tolist(),
                              rmse=float(np.mean((y-yp)**2)**.5))
    return x,curves
