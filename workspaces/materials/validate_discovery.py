"""Re-evaluate generated structures in native S4 and vary domain size and drying time step."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
from .discovery import assemble, layers, modal, silica


def native(mask,height,width,index,angle,binary,basis=41):
    nz,nx = mask.shape
    settings = f".532 {width} 0 {height} {index} 0 0 1.5 {basis} {nz} {nx}"
    data = [settings,*["".join(row.astype(int).astype(str)) for row in mask],str(angle)]
    result = subprocess.run([binary,"--raster"],input="\n".join(data)+"\n",
                            text=True,capture_output=True,check=True)
    rows = np.array([line.split(",") for line in result.stdout.splitlines()],float)
    kx = np.sin(np.deg2rad(angle))+rows[:,1]*.532/width
    air = np.sqrt(np.maximum(1-kx*kx,0))
    glass = np.sqrt(np.maximum(2.25-kx*kx,0))
    power = rows[:,2]*4*air*glass/np.maximum((air+glass)**2,1e-20)
    target = (abs(kx)<=np.sin(np.deg2rad(3))) & (rows[:,1]!=0)
    residual = float(abs(1-rows[:,2:].sum()))
    valid = bool(residual < .002 and np.all(rows[:,2:] > -1e-6))
    return dict(native_s4_target=float(power[target].sum()) if valid else None,
                native_energy_error=residual,native_valid=valid,native_basis=basis)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--binary",type=Path,default=Path("build/tools/s4/flat_grating"))
    args=parser.parse_args()
    from .solver_build import native_receipt, python_receipt
    receipt=dict(native=native_receipt(args.binary),python=python_receipt([Path(__file__),Path(__file__).with_name("discovery.py")]))
    (args.directory/"validation-build.json").write_text(json.dumps(receipt,indent=2)+"\n")
    data=json.loads((args.directory/"results.json").read_text())
    cfg=data["configuration"]
    rows=[]
    for candidate in data["candidates"]:
        d,load=candidate["diameter_um"],candidate["cross_section_loading"]
        for scale,step_factor in [(1,1),(1,2),(2,1)]:
            variant={**cfg,"width_um":cfg["width_um"]*scale,"steps":cfg["steps"]*step_factor}
            if (scale,step_factor)==(1,1):
                saved=np.load(args.directory/candidate["trials"][-1]["structure"])
                pos,r=saved["centers_um"],saved["radius_um"]
            else:
                pos,r=assemble(d,load,cfg["seeds"][-1],variant)
            width=variant["width_um"]
            mask,height=layers(pos,r,width,512,24)
            angle=candidate["projector_deg"]
            kx,t,_,err=modal(mask,height,width,.532,angle,"TE",20)
            selected=(abs(kx)<=np.sin(np.deg2rad(3))) & (np.arange(len(kx))!=20)
            check=native(mask,height,width,silica(.532),angle,args.binary)
            for basis in [39,43,37,45]:
                if check["native_valid"]:
                    break
                check=native(mask,height,width,silica(.532),angle,args.binary,basis)
            rows.append(dict(diameter_um=d,loading=load,width_um=width,steps=variant["steps"],
                             te_target=float(t[selected].sum()), balance_error=float(err),
                             **check))
    (args.directory/"validation.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
