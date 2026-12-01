"""Wave/contrast-qualified field and time-resolved pupil steering on a rotating eye."""
import numpy as np
from .reflective_wave import wave
from .reflective_rays import rays,disk
from .reflective_response import response


def evaluate(designs,fields,ports,fit):
    output={}
    port=ports['relay']
    for name,g in designs.items():
        d=g['selected'];stack=d['layers'];m=fields[name]['clc']
        f=np.array(m['field_samples']);fx=np.array(m['field_deg_x']);fy=np.array(m['field_deg_y'])
        ok=(f[:,:,0]>=.5)&(f[:,:,-1]>=.1)&(f[:,:,1:1+len(stack)].min(2)>=
            .5*min(m['center'][1:1+len(stack)]))
        cutoff=np.zeros_like(ok,dtype=float)
        for i,j in zip(*np.where(ok)):
            vals=[wave(stack,fit,d,port,field=(fx[j],fy[i]),n=192,wavelength=s['laser'])[0]
                  for s in stack]
            cutoff[i,j]=min(v.get('MTF20_or_pixel_limit_cpd',0.) for v in vals)
        candidates=[(int(2*a),int(2*b)) for a in fx[fx>0] for b in fy[fy>0] if abs(b/a-.75)<=.26 and
                    np.all((ok&(cutoff>=10))[np.ix_(abs(fy)<=b,abs(fx)<=a)])]
        rect=max(candidates,key=lambda z:z[0]*z[1],default=(0,0))
        tracking=[]
        def gaze(t): return np.array([10*np.sin(t*2*np.pi),5*np.sin(t*2*np.pi+.4)])
        zero=rays([0,0],[0,0],np.zeros((1,2)),port_z=port['z'])
        for t in np.arange(0,1,.025):
            predicted=rays([0,0],[0,0],np.zeros((1,2)),port_z=port['z'],gaze=gaze(t-.015))
            rr=rays([0,0],[0,0],disk(129),port_z=port['z'],gaze=gaze(t))
            sample={'time_s':float(t),'gaze_deg':gaze(t).tolist()}
            for track in (False,True):
                shift=np.clip((predicted['xy']-zero['xy'])[0],-3,3) if track else 0.
                valid=rr['valid']&(np.linalg.norm(rr['xy']-[port['x'],0]-shift,axis=1)<=port['radius'])
                sample['tracked' if track else 'fixed']=float(np.mean(valid))
            tracking.append(sample)
        output[name]=dict(field_x=fx.tolist(),field_y=fy.tolist(),min_primary_MTF20_cpd=cutoff.tolist(),
                          resolved_fov_deg=rect,tracking=tracking)
    return output
