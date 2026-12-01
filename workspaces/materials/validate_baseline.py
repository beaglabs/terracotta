"""Locally periodic RCWA with scalar diffraction of the selected transmitted order."""
import argparse
import json
from pathlib import Path
import numpy as np
from .discovery import modal


def patch(width, tailored, angle_bin=.1):
    wavelength, period, radius = .532,1.064,80000.
    n = 65536
    x=(np.arange(n)+.5-n/2)*width/n
    sag=x*x/(radius+np.sqrt(radius**2-x*x))
    arc=radius*np.arcsin(x/radius)
    phase=2*np.pi/wavelength*(.5*x+(np.cos(np.pi/6)-1)*sag)
    tilt=-np.arcsin(x/radius)
    fill=np.zeros((1,1024))
    fill[:,:512]=.74
    sample=np.linspace(tilt.min(),tilt.max(),41)
    result={}
    for pol in ["TE","TM"]:
        envelope=[]
        for t in sample:
            incident=np.pi/6-t
            local_period=wavelength/(np.sin(incident)+np.sin(t)) if tailored else period
            _,power,amp,_=modal(fill,.75,local_period,wavelength,np.degrees(incident),pol,20)
            envelope.append(np.sqrt(power[19])*np.exp(1j*np.angle(amp[19])))
        amp=np.interp(tilt,sample,np.real(envelope))+1j*np.interp(tilt,sample,np.imag(envelope))
        residual=0 if tailored else phase-2*np.pi*arc/period
        spectrum=np.fft.fft(amp*np.exp(1j*residual),n*4)
        sine=wavelength*np.fft.fftfreq(n*4,width/n)
        result[pol]=float((abs(spectrum[abs(sine)<np.sin(np.deg2rad(angle_bin))])**2).sum()/(4*n*n))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    results={f"{width}_um_{label}":patch(width,tailored)
             for width,tailored,label in [(1000,False,"constant"),(20000,False,"constant"),(20000,True,"tailored")]}
    (args.directory/"baseline-patches.json").write_text(json.dumps(results,indent=2)+"\n")
    print(results)
