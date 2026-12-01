"""CPU coupon design comparisons. Run as a module from repository root."""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, sobel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..modes import ray_operator

out = Path(__file__).resolve().parents[3]/"build/experiments/liquid-coating/phase-XVII"
out.mkdir(parents=True, exist_ok=True)
n = 32
axis = (np.arange(n)+.5)/n*2-1
x,y = np.meshgrid(axis,axis)
arrow = ((abs(y)<.09)&(abs(x)<.45)) | ((abs(abs(y)-(.59-x))<.1)&(x>.18)&(x<.64))
templates = np.array([np.rot90(arrow,k) for k in range(4)] + [
    abs(np.hypot(x,y)-.38)<.08, (abs(x)<.09)|(abs(y)<.09),
    (abs(x)<.11)&((abs(y)<.38)|(abs(y-.62)<.09)),
    abs(abs(x)+abs(y)-.52)<.1],float)
# Same nonnegative uniform source map for every requested symbol.
uniform = (ray_operator(n,12,2,[0,0],[0,0],samples=101)@np.ones(n*n)).reshape(n,n)
fig,axes = plt.subplots(9,8,figsize=(12,12))
rows=[]
for row,count in enumerate([0,1,4,8,16,32,64,128,256]):
    nx = 2**int(np.ceil(np.log2(max(count,1))/2))
    ny = max(count,1)//nx
    outputs=[]
    for col,target in enumerate(templates):
        if count==0:
            img=target
        elif count==1:
            img=uniform*np.sum(target*uniform)/np.sum(uniform**2)
        else:
            cells=target.reshape(ny,n//ny,nx,n//nx).mean(axis=(1,3))
            img=gaussian_filter(cells.repeat(n//ny,0).repeat(n//nx,1),.65)
        outputs.append(img)
        axes[row,col].imshow(img,vmin=0,vmax=1,cmap="Greens",origin="lower")
        axes[row,col].set_xticks([])
        axes[row,col].set_yticks([])
    axes[row,0].set_ylabel("target" if count==0 else str(count))
    if count:
        a=np.array(outputs).reshape(8,-1)
        b=templates.reshape(8,-1)
        similarity=(a@b.T)/(np.linalg.norm(a,axis=1)[:,None]*np.linalg.norm(b,axis=1))
        unique=(similarity.diagonal()[:,None]>similarity+1e-9).sum(1)==7
        rows.append(dict(modes=count,grid=[nx,ny],unique_matches=int(unique.sum()),
                         relative_rms=float(np.linalg.norm(a-b)/np.linalg.norm(b))))
fig.tight_layout()
fig.savefig(out/"symbols.png")
# Synthetic co-registered scene; all sensor units illustrative.
object_mask=(x*x+(y+.12)**2<.16)
depth=np.where(object_mask,3.,12.+2*y)
visible=.45+.2*np.sin(14*x)+.15*object_mask
nir=.35+.4*(y>.4)+.15*object_mask
thermal=19+8*object_mask+2*y
contour=np.hypot(sobel(depth,0),sobel(depth,1))>12
fig,axes=plt.subplots(2,4,figsize=(10,5))
for ax,(name,img,cmap) in zip(axes.flat,[("Visible",visible,"gray"),("NIR",nir,"gray"),
    ("Thermal",thermal,"inferno"),("Depth",depth,"viridis"),("Waypoint",templates[-1],"Greens"),
    ("Contour",contour,"Greens"),("False color",thermal,"turbo"),("Continuous visible",visible,"gray")]):
    ax.imshow(img,cmap=cmap)
    ax.set_title(name)
    ax.axis("off")
fig.tight_layout()
fig.savefig(out/"multispectral.png")
# World coordinates x right, z forward. Independent observer translation and yaw.
bearings=[float(np.degrees(np.arctan2(2-p,20))-yaw) for p,yaw in [(0,0),(1,5)]]
(out/"metrics.json").write_text(json.dumps(dict(symbols=rows,local_bearings_deg=bearings),indent=2))
