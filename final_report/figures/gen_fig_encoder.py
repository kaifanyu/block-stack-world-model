"""Encoder diagnosis using exact candidate records in the copied release evidence."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1]
rows=json.loads((root/'ref/repository/results/candidates.json').read_text())
patterns=['L4-frozen-c3-control','adapter_seed0/','smwm_finetune_seed0/','raw_seed0_noise0','L4-frozen-c8-control']
labels=['Frozen SMWM','Frozen + adapter','Fine-tuned SMWM','RGB from scratch','Frozen, 8 frames']
fig,ax=plt.subplots(figsize=(8,2.55)); x=np.arange(5); w=.35
for noise,delta,color,hatch in [(1,-w/2,'#666666','//'),(0,w/2,'#0072B2','')]:
 for i,pattern in enumerate(patterns):
  matches=[r for r in rows if pattern in r['source'] and r['options'].get('noise_scale')==noise]
  if not matches:continue
  assert len(matches)==1
  y=100*matches[0]['successes']/matches[0]['episodes']
  ax.bar(i+delta,y,w,color=color,edgecolor='black',linewidth=.5,hatch=hatch,label=f'Noise {noise}' if i==(0 if noise==1 else 1) else None)
  ax.text(i+delta,y+1,f'{y:g}',ha='center',fontsize=9)
ax.set_xticks(x,labels,fontsize=9);ax.set_ylim(0,100);ax.set_ylabel('Success (%)');ax.legend(ncol=2,loc='upper left',frameon=False,fontsize=9)
ax.set_facecolor('#f5f5f5');ax.set_axisbelow(True);ax.grid(axis='y',linestyle='--',linewidth=.5);ax.spines[['top','right']].set_visible(False)
fig.tight_layout()
for ext in ['pdf','png']:fig.savefig(root/'figures'/f'encoder_diagnosis.{ext}',dpi=300,bbox_inches='tight')
