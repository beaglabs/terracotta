"""Fixed-symbol coupon sensitivity, 546 nm. No fitted material parameters."""
from pathlib import Path
import csv
import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parents[3]/"build/experiments/liquid-coating/phase-XVIII"
out.mkdir(exist_ok=True,parents=True)
x,y=np.meshgrid((np.arange(96)-47.5)/24,(47.5-np.arange(96))/24)
def line(a,b,width=.10):
    dx,dy=np.subtract(b,a)
    t=np.clip(((x-a[0])*dx+(y-a[1])*dy)/(dx*dx+dy*dy),0,1)
    return np.hypot(x-a[0]-t*dx,y-a[1]-t*dy)<width

def path(points):
    return np.logical_or.reduce([line(a,b) for a,b in zip(points,points[1:])])

arrow=line((0,-.9),(0,.9))|path([(-.5,.4),(0,.9),(.5,.4)])
glyphs=dict(forward=arrow,left=np.rot90(arrow),right=np.rot90(arrow,-1),
    return_arrow=path([(.7,-.8),(.7,.55),(-.7,.55),(-.25,1)])|line((-.7,.55),(-.25,.1)),
    waypoint=(abs(np.hypot(x,y-.35)-.48)<.1)|path([(-.45,.15),(0,-.9),(.45,.15)]),
    alert=path([(-.9,-.8),(0,1),(.9,-.8),(-.9,-.8)])|line((0,-.1),(0,.35))|(np.hypot(x,y+.45)<.1),
    RF=(np.hypot(x,y+.75)<.14)|((abs(x)<y+.75)&(np.minimum(abs(np.hypot(x,y+.75)-.7),abs(np.hypot(x,y+.75)-1.35))<.10)),
    thermal=(abs(x-.14*np.sin(5*y)-.55*np.round((x-.14*np.sin(5*y))/.55))<.085)&(abs(x)<.83)&(abs(y)<.85))
fig,axes=plt.subplots(3,8,figsize=(13,5))
rows=[]
for k,(name,mask) in enumerate(glyphs.items()):
    for ambient in (100,1000):
        for shift in (0,1,2):
            # Equal circular 3 mm exit and eye pupils, overlap area fraction.
            u=shift/3
            throughput=2/np.pi*(np.arccos(u)-u*np.sqrt(1-u*u))
            for sigma in (.04,.12,.30):
                field=gaussian_filter(mask.astype(float),sigma*24)*throughput*30
                core=field[mask].mean()
                surround=field[~mask].mean()
                contrast=(core-surround)/(ambient+surround)
                watts=field.sum()*np.deg2rad(1/24)**2*np.pi*.0015**2/680
                rows.append([name,ambient,shift,sigma,watts,contrast,float(np.mean(field[mask]/ambient>=.1))])
                for j,case in enumerate([(100,0,.04),(100,1,.12),(1000,2,.30)]):
                    if (ambient,shift,sigma)==case:
                        axes[j,k].imshow(field/ambient,vmin=0,vmax=.30,cmap="Greens")
                        axes[j,k].axis("off")
                        if j==0: axes[j,k].set_title(name)
fig.tight_layout()
fig.savefig(out/"retinal.png")
with (out/"sweep.csv").open("w") as f:
    writer=csv.writer(f)
    writer.writerow(["glyph","ambient_at_eye_cd_m2","shift_mm","blur_sigma_deg","pupil_W","stroke_weber","stroke_fraction_above_10pct"])
    writer.writerows(rows)
assert len(rows)==144 and all(0<r[4]<1e-6 for r in rows)
