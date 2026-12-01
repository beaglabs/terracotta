"""Digitize the publisher PNGs at original resolution using calibrated panel coordinates."""
import argparse
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
from PIL import Image


def extract(figure2,figure3,figure4,out):
    rows=[]
    for path,fig,curves,x0,x1,y0,y1,w0,w1 in [
        (figure2,'2c',['blue','green','red'],63,261,551,319,400,800),
        (figure3,'3c',['RH','LH'],335,599,513,304,300,700)]:
        im=np.asarray(Image.open(path).convert('RGB'),dtype=int)
        scale=im.shape[1]/900
        r,g,b=im.transpose(2,0,1)
        masks={'blue':(b-r>70)&(b-g>55),'RH':(b-r>70)&(b-g>55),
               'green':(g-r>30)&(g-b>30),'red':(r-g>65)&(r-b>65),
               'LH':(abs(r-g)<6)&(abs(r-b)<6)&(r>55)&(r<205)}
        for c in curves:
            for w in np.arange(w0+5,w1,5):
                x=round(scale*(x0+(w-w0)/(w1-w0)*(x1-x0)))
                y=np.where(masks[c][:,x-2:x+3].any(axis=1))[0]/scale
                if fig=='2c':
                    y=y[(y>317)&(y<449)]
                elif c=='LH':
                    center=np.interp(w,[300,400,450,500,550,600,650,700],[389,368,359,339,321,309,304,310])
                    y=y[abs(y-center)<12]
                else:
                    y=y[(y>306)&(y<513)]
                    if w>505: y=y[y<393] # exclude legend
                if y.size:
                    rows.append([fig,c,w,round((y0-np.median(y))/(y0-y1),5)])
    im=np.asarray(Image.open(figure4).convert('RGB'),dtype=int)
    scale=im.shape[1]/650
    r,g,b=im.transpose(2,0,1)
    orange=(r>185)&(r-g>30)&(g-b>40)
    for w in np.arange(370,896,5):
        x=round(scale*(130+(w-420)*(432-130)/280))
        y=np.where(orange[:,x-2:x+3].any(axis=1))[0]/scale
        y=y[(y>486)&(y<884)&~((y<615)&(y>586)&(w<455))]
        if y.size:
            rows.append(['4b','stack_RH',w,round((918-np.median(y))/(918-493),5)])
    with (out/'spectra.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['figure','trace','wavelength_nm','transmittance']);writer.writerows(rows)
    (out/'source-hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (figure2,figure3,figure4)},indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('figure2','figure3','figure4','out'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    extract(args.figure2,args.figure3,args.figure4,args.out)
