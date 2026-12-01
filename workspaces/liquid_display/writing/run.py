"""Transient writing and contrast-limited pupil transfer. Run from repository root."""
import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls
from scipy.special import jv

from ..control.hardware import BOARDS, quantize
from ..modes import PUPIL, RELIEF, WAVE

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT/"build/experiments/liquid-coating/phase-IV-s_llk7pl"


def detection(luminance, contrast):
    # Equal-luminance green-equivalent scene, square angular bin, ideal pooling.
    omega = np.deg2rad(15/16)**2
    background = luminance*np.pi*PUPIL**2*omega/(683*.885)
    quantum = 6.62607015e-34*299792458/WAVE
    scale = .2/(60*quantum)
    # S / sqrt(S + 2 B) >= 5 for a paired reference exposure.
    shot = (25+np.sqrt(625+200*background*scale))/(2*scale)
    return max(contrast*background,shot)


def run(output, baseline):
    output.mkdir(parents=True,exist_ok=True)
    out = Path(mkdtemp(dir=output,prefix="phase-V-"))
    archive = np.load(baseline/"operators.npz")
    grid = 128
    dx = .6e-6
    x,y = np.meshgrid(np.arange(grid)*dx,np.arange(grid)*dx)
    # Direction cosines describe fixed launch optics, never fitted to the target.
    # Commensurate tiling permits an exact periodic thin-screen calculation.
    directions = np.array([[0,0],[6,0],[0,9]])*488e-9/(grid*dx)
    waves = np.array([np.exp(2j*np.pi*(sx*x+sy*y)/488e-9) for sx,sy in directions])
    tau = .0067
    dt = 1/6000
    relax = np.exp(-dt/tau)
    pitch = np.fft.fftfreq(grid,dx)*WAVE
    sx,sy = np.meshgrid(pitch,pitch)
    valid = sx**2+sy**2<1
    cz = np.sqrt(np.maximum(1e-12,1-sx**2-sy**2))
    ax,ay = np.rad2deg(np.arctan(sx/cz)),np.rad2deg(np.arctan(sy/cz))
    # Conservative square inscribed in pupil. Uniform 3 mm illuminated square.
    def overlap(s):
        offset = RELIEF*s/cz
        half = PUPIL/np.sqrt(2)
        return np.maximum(0,np.minimum(.0015,offset+half)-np.maximum(-.0015,offset-half))/.003
    capture = overlap(sx)*overlap(sy)*valid
    capture[0,0]=0
    power = 15*.003**2
    def retina(dn,h):
        intensity = abs(np.fft.fft2(np.exp(2j*np.pi*h*dn/WAVE))/grid**2)**2
        return np.histogram2d(ay.ravel(),ax.ravel(),bins=16,range=[[-7.5,7.5]]*2,
                              weights=(power*capture*intensity).ravel())[0]

    commands = np.array([[1,0,0],[1,1,0],[1,0,1],[0,1,1],[1,1,1]],float)
    commands /= np.linalg.norm(commands,axis=1)[:,None]
    fields = abs(np.einsum("ij,jxy->ixy",quantize(commands,BOARDS[1].dac_bits),waves))**2
    # Effective response coefficient is a conditional sensitivity, not a measured open-film value.
    forcing = .005*(fields-fields.mean(axis=(1,2),keepdims=True))
    def exposure(schedule,h):
        state = np.zeros_like(x)
        flux = np.zeros((16,16))
        frames = []
        for i,cmd in enumerate(schedule):
            state = relax*state+(1-relax)*forcing[cmd]
            flux += retina(state,h)/len(schedule)
            if i in (0,24,49,74,99):
                frames.append(state.copy())
        return flux,np.array(frames)

    maps,states = zip(*(exposure([i]*100,8e-6) for i in range(5)))
    matrix = np.array(maps).reshape(5,-1).T
    goal = np.zeros((16,16))
    goal[4:12,5]=1
    goal[8,10]=1
    goal[10,5:11]=1
    fit = nnls(matrix[:,1:4]/matrix[:,1:4].max(),goal.ravel())[0]
    # Render an integer slot schedule and propagate residual index across changes.
    weights = fit/max(fit.sum(),1)
    slots = np.floor(100*weights).astype(int)
    schedule = np.repeat([1,2,3],slots).tolist()+[0]*(100-slots.sum())
    sequential,history = exposure(schedule,8e-6)
    erase,erase_maps = exposure([1]*50+[0]*50,8e-6)
    summary = dict(conditional_writer_directions=directions.tolist(),assumed_dn_per_fringe=.005,
        assumed_write_and_erase_tau_s=tau, one_beam_generated_W=float(matrix[:,0].sum()),
        independent_relative_phases=2, pair_wavevectors_per_m=[
            ((directions[j]-directions[i])/488e-9).tolist() for i,j in [(0,1),(0,2),(1,2)]],
        sequential_slots=slots.tolist(),sequential_target_fraction=float((sequential*goal).sum()/max(sequential.sum(),1e-30)),
        wipe_thickness_only_peak_W=[float(exposure([1]*100,h)[0].max()) for h in (6e-6,8e-6,10e-6)],
        sensitivity=[])
    for L in (.1,10,100,1000,10000):
        for C in (.01,.05,.2):
            floor=detection(L,C)
            for coupling in (1.,.01,.0001):
                acoustic=archive[str(coupling)+"_W"]
                peak=acoustic.max()
                summary["sensitivity"].append(dict(cd_m2=L,contrast=C,coupling=coupling,
                    threshold_W=floor,acoustic_peak_bin_W=peak,power_gain_required=floor/peak,
                    detectable_acoustic_commands=int((acoustic.max(axis=0)>=floor).sum()),
                    conditional_optical_commands=int((matrix.max(axis=0)>=floor).sum())))
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    np.savez_compressed(out/"response.npz",index_frames=states,retinal_W=matrix,target=goal,
                        sequential_W=sequential,multiplex_W=maps[-1],write_erase_index=erase_maps,
                        sequential_index=history,acoustic_W=archive["0.01_W"])
    fig,axes=plt.subplots(2,3,figsize=(10,6),layout="constrained")
    for a,data,title in zip(axes.flat,[erase_maps[1],erase_maps[2],erase_maps[-1],goal,sequential*1e9,maps[-1]*1e9],
            ["Writing, 4.2 ms","Writing, 8.3 ms","Erasing, 8.3 ms","Requested image","Sequential (nW/bin)","Simultaneous three beams (nW/bin)"]):
        im=a.imshow(data,origin="lower",**(dict(vmin=-.005,vmax=.005,cmap="coolwarm") if "ms" in title else {}))
        a.set_title(title,fontsize=10)
        fig.colorbar(im,ax=a)
    fig.savefig(out/"transient-and-retinal.png")
    plt.close(fig)
    for name,chain in {"uniform":["Compute","Uniform pump","Uniform index","Zero-order probe"],
        "interference":["Frame beam controls","Coherent beam pairs","Transient index fringes","Diffracted probe"],
        "acoustic":["RF synthesizer","Removable contact","Traveling deformation","Paired orders"]}.items():
        fig,axp=plt.subplots(figsize=(10,1.4))
        axp.axis("off")
        for i,label in enumerate(chain):
            axp.text(.12+i*.25,.5,label,ha="center",bbox=dict(fc="aliceblue",boxstyle="round"))
            if i<3: axp.annotate("",(.30+i*.25,.52),(.20+i*.25,.52),arrowprops=dict(arrowstyle="->"))
        fig.savefig(out/(name+".svg"))
        plt.close(fig)
    print(out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",type=Path,default=BASE)
    parser.add_argument("--out",type=Path,default=ROOT/"build/experiments/liquid-coating")
    args=parser.parse_args()
    run(args.out,args.baseline)
