"""Scientific plots for optical control, measured-in-model images and loop telemetry."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np


def render(out,ranks,loops,loop_maps,maps,coherent_target,coherent):
    fig, axs = plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for name,record in ranks.items():
        if name.endswith('square law'):
            continue
        a = record['multiplex_exposure']
        s = np.array(a['singular_values'])
        axs[0].semilogy(np.arange(1,81),np.maximum(s[:80],1e-8),label=name)
        hz = np.array(list(record['modulation_rank_by_hz']),float)
        axs[1].plot(hz,list(record['modulation_rank_by_hz'].values()),'o-',label=name)
    axs[0].axhline(5*3e-5/.14,color='k',ls='--',lw=.8,label='5σ absolute floor')
    axs[0].set(xlabel='Singular mode index',ylabel='Optical gain per unit RMS drive',
               title='Exposure-averaged spectrum at 60 fps')
    axs[1].axhline(16,color='k',ls=':',lw=.8)
    axs[1].set(xlabel='Envelope modulation frequency [Hz]',ylabel='Modes above cutoff',
               title='Small-signal modulation rank')
    axs[0].legend(fontsize=8)
    fig.savefig(out/'control-rank.png',dpi=170)
    plt.close(fig)

    fig, axs = plt.subplots(3,3,figsize=(10,10),layout='constrained')
    peak = max(array[0][22].max() for array in loop_maps.values())
    axs[0,0].imshow(next(iter(loop_maps.values()))[0][22],cmap='magma',vmin=0,vmax=peak)
    axs[0,0].set_title('Target, frame 23')
    for ax,(name,(_,images)) in zip(axs.flat[1:],loop_maps.items()):
        img = ax.imshow(images[22],cmap='magma',vmin=0,vmax=peak)
        board, algorithm, film = name.split(' / ')
        ax.set_title(f'{board} · {algorithm}\n{film}\nNRMSE {loops[name]["nrmse"]:.2f}',fontsize=9)
    for ax in axs.flat:
        ax.set_axis_off()
    fig.colorbar(img,ax=axs,label='Normalized retinal flux per bin')
    fig.savefig(out/'closed-loop-retina.png',dpi=175)
    plt.close(fig)

    fig, axs = plt.subplots(3,len(maps),figsize=(12,7),layout='constrained')
    for j,(side,group) in enumerate(maps.items()):
        peak = group[0].max()
        for i,img in enumerate(group):
            ax = axs[i,j]
            ax.imshow(img,cmap='magma',vmin=0,vmax=peak)
            ax.set_title(['Target','Best-case bounded domain fit','Ideal independent modes'][i] +
                         f' · {side}²',fontsize=8)
            ax.set_axis_off()
    fig.savefig(out/'retinal-resolution.png',dpi=170)
    plt.close(fig)

    fig, axs = plt.subplots(1,5,figsize=(13,3.2),layout='constrained')
    mid = coherent_target.shape[0]//2
    zoom = np.s_[mid-14:mid+14,mid-14:mid+14]
    peak = coherent['ideal'].max()
    for ax,(name,img) in zip(axs,[('Target',coherent_target*peak),*coherent.items()]):
        ax.imshow(img[zoom],cmap='magma',vmin=0,vmax=peak)
        ax.set_title(name,fontsize=9,wrap=True)
        ax.set_axis_off()
    fig.savefig(out/'coherent-retina.png',dpi=170)
    plt.close(fig)
