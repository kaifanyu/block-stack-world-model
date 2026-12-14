"""Regenerate descriptive report figures from copied, traceable JSON evidence."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'serif','font.size':11,'axes.labelsize':12,'legend.fontsize':10,'pdf.fonttype':42})
colors=['#666666','#0072B2','#D55E00']
def style(ax):
 ax.set_facecolor('#f5f5f5');ax.grid(axis='y',linestyle='--',linewidth=.5,zorder=0)
 ax.spines[['top','right']].set_visible(False)
 for s in ax.spines.values():s.set_linewidth(1.2)
def save(fig,name):
 fig.tight_layout();fig.savefig(R/'figures'/f'{name}.pdf',bbox_inches='tight');fig.savefig(R/'figures'/f'{name}.png',dpi=300,bbox_inches='tight');plt.close(fig)
d=json.loads((R/'ref/development_evidence.json').read_text());d=sorted([x for x in d if x['model']!='privilege-fm'],key=lambda x:x['success_rate'],reverse=True)
labels={'rs-imle':'RS-IMLE + distillation','rgb-fm':'RGB FM (3 steps)','smwm-fm':'SMWM FM','act-jepa':'ACT-JEPA-style','td-mpc':'TD-MPC2-style'}
fig,ax=plt.subplots(figsize=(7,3.3));v=[100*x['success_rate'] for x in d]
ax.barh([labels[x['model']] for x in d],v,color=['#D55E00']+['#0072B2']*4,edgecolor='black',linewidth=.5)
for i,x in enumerate(v):ax.text(x+1,i,f'{x:g}%',va='center')
ax.set_xlim(0,100);ax.invert_yaxis();ax.set_xlabel('Four-box success (%), 200 development episodes');style(ax);save(fig,'development')
d=json.loads((R/'ref/gen/full_tower_correction/runs/nominal-all-stages-v1/evaluation/summary.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(9,3.5))
for ax,layout in zip(axs,['jitter','nominal']):
 for i,(arm,label) in enumerate(zip(['parent','rgb','smwm'],['Original SMWM-FM','RGB correction','SMWM-feature correction'])):
  values=d[layout]['arms'][arm]['stable_at_least']
  ax.plot([1,2,3,4],values,label=label,color=colors[i],marker=['o','s','^'][i])
  if layout=='jitter':
   ax.annotate(f'{values[-1]}/100',xy=(4,values[-1]),xytext=(3.35,[15,29,43][i]),color=colors[i],fontsize=11,ha='center',arrowprops=dict(arrowstyle='-',color=colors[i],lw=.8))
 ax.set_xticks([1,2,3,4]);ax.set_ylim(0,105);ax.set_xlabel('Stable tower size (at least)');ax.set_ylabel('Episodes out of 100');ax.set_title(layout.capitalize()+' layouts');style(ax)
axs[1].legend(loc='upper right');save(fig,'jitter_progress')
fig,ax=plt.subplots(figsize=(7,2.8));d=json.loads((R/'ref/gen/jitter_second_pick/runs/frozen-smwm-dev12/summary.json').read_text())
vals=[d[k]['stable_seconds'] for k in ['parent','random','smwm']]
ax.bar(['Original policy','Random candidate','SMWM ranking'],vals,color=colors,edgecolor='black',linewidth=.6)
for i,v in enumerate(vals):ax.text(i,v+.15,f'{v}/12',ha='center')
ax.set_ylim(0,12);ax.set_ylabel('Stable second placements');style(ax);save(fig,'ranking')
