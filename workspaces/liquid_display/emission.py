"""Spectral Stokes calculation for a fluid CLC and a homogeneous emitter source."""
import numpy as np
from workspaces.optics.kim_film import selective


def study(out):
    wavelengths=np.arange(460.,601.,2.)
    angles=np.arange(0.,71.,2.)
    w,a=np.meshgrid(wavelengths,angles)
    rows=[]
    for source in ('isotropic_dot','horizontal_dipoles'):
        c=np.cos(np.deg2rad(a))
        ps=(1+c*c)/2 if source=='horizontal_dipoles' else c
        # Gaussian spontaneous source and an idealized polarization-selective
        # fluid helix. Half the source is in each incident circular component.
        # This is a transmission-side upper-order model, without cavity recycling.
        lum=ps*np.exp(-.5*((w-532)/(30/2.355))**2)
        for label,pitch,thickness,order in [('no_helix',354.,0.,0.),('mobile_helix',354.,8.,.28),
                                           ('ideal_order',354.,8.,1.)]:
            stop=order*selective(w,pitch,thickness,.12,.02,a)
            co=.5*lum*(1-stop)
            cross=.5*lum
            I=co+cross
            S3=(cross-co)/np.maximum(I,1e-30)
            np.savez_compressed(out/f'emission-{source}-{label}.npz',
                                wavelength_nm=wavelengths,angle_deg=angles,relative_power=I,S3=S3)
            polar=np.sum((cross-co),axis=1)/I.sum(1)
            rows.append(dict(source=source,order=label,circular_fraction_normal=float(polar[0]),
                circular_fraction_40_deg=float(polar[20]),normal_relative_transmitted_power=float(I[0].sum()/lum[0].sum())))
    return rows
