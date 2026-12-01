"""Plot the empirical transmission/haze/coupling tradeoff from completed runs."""
import json
import numpy as np


def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=json.loads((out/'pareto.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(11.5,5.4),sharey=True,layout='constrained')
    for ax,reflect in zip(axes,(False,True)):
        cohort=[r for r in rows if r['geometry'].startswith('reflection')==reflect]
        for r in cohort:
            marker='o' if r['min_T']>.85 else 'x'
            edge='#168273' if r['system_pareto'] else '#64748b'
            ax.scatter(100*r['max_H'],100*r['min_increment'],marker=marker,color=edge,s=36)
        ax.axvline(3,ls='--',color='#b15a26',lw=1)
        ax.axhline(5,ls='--',color='#b15a26',lw=1)
        ax.set(xlabel='Worst RGB haze proxy (%)',xscale='log',yscale='log',
               xlim=(.0005,100),ylim=(.000001,12))
        ax.grid(alpha=.18,which='major')
        ax.set_title('Specular reflection' if reflect else 'Off-axis transmission',loc='left')
    axes[0].set_ylabel('Worst-seed green pupil gain over bare glass\n(% of incident projector power)')
    fig.suptitle('Simulated coating and projector configurations',fontsize=16)
    fig.text(.5,-.035,'Circle: all sampled transmissions exceed 85%    ×: transmission below threshold    '
             'Green: system Pareto frontier    Dashed: provisional targets',ha='center',fontsize=9)
    fig.savefig(out/'architecture-frontier.png',dpi=170,bbox_inches='tight')
    plt.close(fig)
