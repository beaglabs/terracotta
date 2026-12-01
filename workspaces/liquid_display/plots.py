"""Export readable images of the failed and counterfactual optical paths."""
import numpy as np
from .flow import HOURS


def render(out,records,images,ranks,mode_maps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,5,figsize=(12,3),layout='constrained')
    y=next(iter(images.values()))['target']
    axs[0].imshow(y,cmap='gray',vmin=0,vmax=1)
    axs[0].set_title('Target')
    for ax,(key,fit) in zip(axs[1:],images.items()):
        plane=fit['image']
        ax.imshow(plane,cmap='RdBu_r',vmin=-max(.4,abs(plane).max()),vmax=max(.4,abs(plane).max()))
        ax.set_title(key.replace('_',' '),fontsize=10)
    for ax in axs: ax.axis('off')
    fig.savefig(out/'reconstruction.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for name,r in records.items():
        a=r['trials'][0]['snapshots']
        axs[0].plot(HOURS,[100*v['mass_remaining'] for v in a],label=name.replace('_',' '),marker='o')
        axs[1].plot(HOURS,[100*v['area_within_10pct'] for v in a],marker='o')
    axs[0].set(xlabel='Time (hours)',ylabel='Liquid retained (%)')
    axs[1].set(xlabel='Time (hours)',ylabel='Aperture length within ±10% of target (%)')
    axs[0].legend(fontsize=8)
    fig.savefig(out/'liquid-stability.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(10,3),layout='constrained')
    for ax,name in zip(axs,['inp_viscous_carrier','inp_fluid_cholesteric','supramolecular_carrier']):
        a=np.load(out/f'{name}-24h-morphology.npz')
        im=ax.imshow(1e6*a['thickness_m'],vmin=0,vmax=12,origin='upper',cmap='viridis')
        ax.set_title(name.replace('_',' '),fontsize=8);ax.set_axis_off()
    fig.colorbar(im,ax=axs,label='Thickness (µm)')
    fig.savefig(out/'morphology.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(2,4,figsize=(9,4.6),layout='constrained')
    singular=ranks['rim']['singular_values']
    for i,(ax,m) in enumerate(zip(axs.flat,mode_maps)):
        limit=abs(m).max()
        ax.imshow(m,cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set_title(f'Mode {i+1}, gain {singular[i]:.3g}',fontsize=9)
        ax.set_axis_off()
    fig.savefig(out/'control-modes.png',dpi=160);plt.close(fig)


def render_bounded(out):
    """Use one physical intensity scale for all three retinal reconstructions."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,4,figsize=(9.5,2.8),layout='constrained')
    names=('rim_bias','perfect_surface_pixels','required_light_field')
    titles=('Rim drive','Ideal surface pixels','Ideal light field')
    audited=[np.load(out/f'{label}-bounded.npz') for label in names]
    images=[audited[0]['target'],*[item['output'] for item in audited]]
    for ax,im,title in zip(axes,images,('Target',*titles)):
        ax.imshow(im,vmin=0,vmax=1,cmap='gray',interpolation='nearest')
        ax.set_title(title)
        ax.axis('off')
    fig.savefig(out/'bounded-retinal-images.png',dpi=180)
    plt.close(fig)
