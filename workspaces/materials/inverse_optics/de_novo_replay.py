"""Necessary operating-window search and conditional four-pupil diffraction replay."""
import json
import numpy as np
from .joint_inverse import HERE, EYES, optics, optical_transfer, render
from .joint_spectral import spectral_bands

def run(x):
    materials=json.loads((HERE/'de_novo_coupon_results.json').read_text())
    previous=json.loads((HERE/'joint_inverse_results.json').read_text())
    carriers, matrices=optics(json.loads((HERE/'optical_writing_results.json').read_text()))
    output={}
    for nm,index in ((405,1.68),(450,1.66),(488,1.65)):
        band=previous['bands'][str(nm)]
        states=optical_transfer(matrices,carriers,band['geometry']['common_sine_vector_shift'],index,nm)
        lane=band['routes']['line_filter_requirement']
        # Design variables are writer concentration and film extinction, not predicted spectra.
        wt, extinction=np.meshgrid(np.linspace(.005,.05,46),np.geomspace(10,1e4,100))
        concentration=1000*wt/materials['molecules']['writer']['MW']
        transmission=lane['lossless_film_photopic']*10**(-x.array(extinction*concentration*.001))
        viable=np.asarray(transmission)>.85
        cases={}
        for name,recipe in materials['recipes_wt_percent'].items():
            j=np.argmin(abs(wt[0]-recipe['writer']/100))
            threshold=lane['fixed_matrix_balanced_opd_nm']
            frames=[]
            for st in states:
                w=st['w']
                # Conditional ideal spatial response, 1 ms pole, archived actual pair contrasts.
                opd=threshold*1e-9*w['optical_pair']/np.hypot(1,2*np.pi*w['frequency']*.001)
                for eye in EYES:
                    t=spectral_bands(nm,'line_filter_requirement')[-1]
                    m,_=render(w,1e-5,carriers,opd,st['aims'],st['target']/t[:,None],eye)
                    frames.append([dict(marker_nW=a['marker_nW']*t[c]*.51,field_rms=a['relative_absolute_field_rms'],ghost_fraction=a['unwanted_to_intended']) for c,a in enumerate(m)])
            cases[name]=dict(max_gray_writer_extinction_L_mol_cm=float(extinction[viable[:,j],j].max()),conditional_frames=frames)
        output[nm]=cases
    return output

if __name__=='__main__':
    import sys
    if '--mlx' in sys.argv:
        import mlx.core as xp
    else:
        xp=np
    (HERE/('de_novo_replay_'+('mlx' if '--mlx' in sys.argv else 'cpu')+'.json')).write_text(json.dumps(run(xp),indent=2))
