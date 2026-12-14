"""Draw Figure 1 as an editable vector diagram; no measured data are altered."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT = Path(__file__).resolve().parent
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
fig, ax = plt.subplots(figsize=(8.5, 1.8))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
ax.set(xlim=(0, 10.2), ylim=(0, 2.15)); ax.axis('off')
colors = ['#0072B2', '#008567', '#BA5B13']
fills = ['#EAF3FA', '#EAF5F0', '#FBF1E6']
starts = [.03, 3.52, 7.01]
titles = ['Collect data', 'Align and validate', 'Training targets']
lines = [
    [('5,000 train · 100 validation', True),
     ('Scripted actions, no added noise', False),
     ('Include failed episodes', False)],
    [('2 views · 5 controls / block', True),
     ('Check shapes and checksums', False),
     ('Training-only normalization', False)],
    [('Intended actions → imitation', True),
     ('Executed actions → dynamics', False),
     ('Box labels → auxiliary loss', False)],
]
for i, x in enumerate(starts):
    ax.add_patch(FancyBboxPatch((x,.16),3.16,1.86,boxstyle='round,pad=0.015,rounding_size=.10',
                              facecolor=fills[i], edgecolor=colors[i], linewidth=.8))
    ax.add_patch(Circle((x+.25,1.75),.125,facecolor=colors[i],edgecolor='none'))
    ax.text(x+.25,1.75,str(i+1),ha='center',va='center',fontsize=10.5,color='white',weight='bold')
    ax.text(x+.47,1.75,titles[i],ha='left',va='center',fontsize=12,weight='bold',color=colors[i])
    ax.plot([x+.18,x+2.98],[1.48,1.48],color=colors[i],alpha=.25,lw=.8)
    for y,(label,bold) in zip([1.20,.85,.50],lines[i]):
        ax.text(x+.18,y,label,va='center',fontsize=10.5,weight='bold' if bold else 'normal',color='#25313B')
    if i<2:
        ax.add_patch(FancyArrowPatch((x+3.20,1.08),(starts[i+1]-.06,1.08),
                                    arrowstyle='-|>',mutation_scale=13,lw=1.2,color='#596673'))
for ext in ('pdf','svg','png'):
    fig.savefig(OUT/f'data_pipeline.{ext}',dpi=300,facecolor='white')
plt.close(fig)
