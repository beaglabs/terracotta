"""CPU HUD interface and power-conserving eyebox comparison; SI unless labeled."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parents[3]/"build/experiments/liquid-coating/phase-XIX"
out.mkdir(parents=True,exist_ok=True)

def overlap(radius, shift):
    p=1.5
    if shift <= radius-p:
        return 1.
    if shift >= radius+p:
        return 0.
    a=(shift**2+p*p-radius**2)/(2*shift*p)
    b=(shift**2+radius**2-p*p)/(2*shift*radius)
    return (p*p*np.arccos(a)+radius**2*np.arccos(b)-shift*p*np.sqrt(1-a*a))/(np.pi*p*p)

def render(mode, pos, heading, report):
    dx,dz=np.subtract(report["waypoint"],pos)
    distance=np.hypot(dx,dz)
    bearing=(np.degrees(np.arctan2(dx,dz))-heading+180)%360-180
    im=Image.new("L",(128,64))
    d=ImageDraw.Draw(im)
    arrow=np.array([[0,-8],[7,0],[2,0],[2,8],[-2,8],[-2,0],[-7,0]])
    angle=np.deg2rad(90*np.sign(bearing) if abs(bearing)>15 else 0)
    points=arrow@np.array([[np.cos(angle),np.sin(angle)],[-np.sin(angle),np.cos(angle)]])+[10,11]
    d.polygon([tuple(p) for p in points],fill=255)
    if mode=="glyph":
        return np.asarray(im)/255
    # Seven segment distance digits, rounded metres, saturated at 99.
    segments=[(0,0,4,0),(4,0,4,4),(4,4,4,8),(0,8,4,8),(0,4,0,8),(0,0,0,4),(0,4,4,4)]
    for i,digit in enumerate(f"{min(99,round(distance)):02}"):
        for s in ["012345","12","01643","01236","5126","05623","054326","012","0123456","012356"][int(digit)]:
            x,y,X,Y=segments[int(s)]
            d.line((24+7*i+x,6+y,24+7*i+X,6+Y),fill=255)
    if mode=="raster":
        for y,label in enumerate([f"WP {report['id']} HDG {heading:03}","RF %d%% LINK %s"%(100*np.mean(report['bins']),report['link']),
                                  f"TEMP {'ALERT' if report['temp']>45 else 'OK'} Z {report['depth']}m",
                                  f"NEAR {'YES' if report['depth']<3 else 'NO'} PEERS {report['peers']}"]):
            d.text((1,18+11*y),label,fill=255)
    return np.asarray(im)/255

report=dict(waypoint=(3,20),id=7,bins=[1,0,0,1],link="UP",temp=48,depth=2,peers=2)
fig,axes=plt.subplots(2,3,figsize=(10,4))
for row,(pos,heading) in enumerate([((0,0),0),((8,2),30)]):
    for ax,mode in zip(axes[row],["glyph","segments","raster"]):
        frame=render(mode,pos,heading,report)
        ax.imshow(frame,cmap="gray",vmin=0,vmax=1)
        ax.set_title(f"Device {row+1} · {mode}")
        ax.axis("off")
fig.tight_layout()
fig.savefig(out/"interface.png")
frame=render("raster",(0,0),0,report)
psf=gaussian_filter(frame,.65)
rows=[]
fig,axes=plt.subplots(3,3,figsize=(10,5))
for radius in [1.5,3.5,5.5]:
    for ambient in [100,300,1000,3000,10000]:
        for shift in [0,1,2,3,4]:
            lum=3000*(1.5/radius)**2*overlap(radius,shift)
            watts=lum*psf.sum()*np.deg2rad(12/128)**2*np.pi*.0015**2/680
            contrast=lum*(psf[frame>.5].mean()-psf[frame==0].mean())/ambient
            rows.append([2*radius,ambient,shift,lum,watts,contrast])
            if ambient in [100,1000,10000] and shift==4:
                ax=axes[[1.5,3.5,5.5].index(radius),[100,1000,10000].index(ambient)]
                ax.imshow(psf*lum/ambient,cmap="Greens",vmin=0,vmax=.3)
                ax.set_title(f"{2*radius:g} mm / {ambient} cd/m²")
                ax.axis("off")
fig.suptitle("4 mm pupil shift · common added contrast scale 0–0.3")
fig.tight_layout()
fig.savefig(out/"retinal.png")
with (out/"outdoor.csv").open("w") as f:
    writer=csv.writer(f)
    writer.writerow(["exit_diameter_mm","ambient_at_eye_cd_m2","shift_mm","stroke_cd_m2","pupil_W","stroke_contrast_nominal_background"])
    writer.writerows(rows)
assert len(rows)==75 and overlap(1.5,4)==0 and overlap(5.5,4)==1
