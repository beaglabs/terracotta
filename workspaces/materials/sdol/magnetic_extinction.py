"""Local two-control derivatives and finite magnetic states using measured ferrite loss."""
import json
import numpy as np
import mlx.core as mx
from .spectral_populations import equilibrium,H
from .guest_host import HERE,axes,NM

def run():
    data=np.loadtxt(HERE/'ferrite_extinction.csv',delimiter=',',skiprows=1)
    keep=(NM>=420)&(NM<=700)
    w=NM[keep]
    # Effective PMMA polarization coefficients at 0.0006 core volume fraction.
    vol=.0065/5.3/(.0065/5.3+.9935/1.03)
    loss=np.array([np.interp(w,data[:,0],data[:,i]) for i in (1,2)]).T*H*vol/.0006
    dye=axes((.75,.75),1.75)[keep]
    base=dye[:,0]+loss[:,0]
    contrasts=np.array([np.diff(dye).ravel(),np.diff(loss).ravel()])
    cases=[]
    for m in (150,200):
        for coupling in (.65,1,1.5):
            def state(u):
                b,angle,e=u
                return equilibrium(b,e,np.pi*angle/2,m,coupling)
            for controls,center in [('magnetic',np.array([.5,.5,0.])),('combined',np.array([.5,.5,.5]))]:
                indices=(0,1) if controls=='magnetic' else (0,1,2)
                basis=np.eye(3)*.001
                dp=np.array([(state(center+basis[i])-state(center-basis[i]))/.002 for i in indices]).T
                p=state(center)
                j=-.458*np.exp(-base-p@contrasts)[:,None]*(contrasts.T@dp)
                s=np.linalg.svd(j/np.sqrt(len(w)),compute_uv=False)
                cmds=[[b,a,center[2]] for b in (0,.5,1) for a in (0,.5,1)]
                states=np.array([state(u) for u in cmds])
                spectra=np.array(.458*(mx.exp(-mx.array(base))+mx.exp(-mx.array(base)-mx.array(states)@mx.array(contrasts))))
                assert np.max(abs(spectra-.458*(np.exp(-base)+np.exp(-base-states@contrasts))))<2e-7
                cases.append(dict(M=m,coupling=coupling,drive=controls,s_pp=(100*s).tolist(),commands=cmds,T=spectra.tolist(),J=j.tolist(),orientation=states.tolist()))
    return dict(nm=w.tolist(),particle_depths=loss.tolist(),cases=cases)

if __name__=='__main__':
    (HERE/'magnetic_extinction.json').write_text(json.dumps(run()))
