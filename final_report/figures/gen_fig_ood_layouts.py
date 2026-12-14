"""Initial front-camera views from matched recorded OOD scenes; no simulation run."""
import os
from pathlib import Path
import subprocess, io, hashlib, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
R=Path(__file__).resolve().parents[1]
WORKSPACE=Path(os.environ.get('REPORT_WORKSPACE', R.parent)).resolve()
SRC=WORKSPACE/'training_ws/gen/runs/kai-release-20261125/recordings/rs-imle/videos'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':11})
fig,axes=plt.subplots(1,5,figsize=(10,2.25))
ledger=[]
for ax,layout,title,description in zip(axes,['nominal','jitter','cluster','one-sided','free'],
 ['Nominal','Jitter','Clustered','One-sided','Free'],
 ['Original positions','Displaced nearby','Grouped together','On one side','Across the workspace']):
 p=SRC/f'physical-n4-{layout}'/f'6200014-physical-n4-{layout}-sample0.mp4'
 raw=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(p),'-frames:v','1','-f','image2pipe','-c:v','png','-threads','1','-'])
 im=Image.open(io.BytesIO(raw));assert im.size==(256,128)
 front=im.crop((0,0,128,128))
 ax.imshow(front,interpolation='nearest');ax.set_title(title,weight='bold',fontsize=11)
 ax.set_xlabel(description,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
 for spine in ax.spines.values():spine.set_visible(False)
 ledger.append(dict(layout=layout,source=str(p.relative_to(WORKSPACE)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),frame_index=0,crop=[0,0,128,128],base_seed=6200014))
fig.tight_layout(pad=.3,w_pad=.6)
for ext in ['pdf','png']:fig.savefig(R/'figures'/f'ood_layouts.{ext}',dpi=300,bbox_inches='tight')
(R/'figures/ood_layouts.json').write_text(json.dumps(ledger,indent=2)+'\n')
