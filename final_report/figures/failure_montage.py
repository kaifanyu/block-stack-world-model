"""Extract unaltered terminal camera frames; render only layout and trace labels."""
import os
from pathlib import Path
import hashlib,json,subprocess,io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
ROOT=Path(os.environ.get('REPORT_WORKSPACE', Path(__file__).resolve().parents[2])).resolve()
OUT=Path(__file__).resolve().parent
SRC=ROOT/'training_ws/gen/full_tower_correction/runs/nominal-all-stages-v1/evaluation'
plt.rcParams.update({'font.family':'serif','font.size':11,'pdf.fonttype':42})
fig,axes=plt.subplots(2,3,figsize=(10,4.5))
ledger=[]
for row,seed in enumerate([637250117,637250380]):
 for col,(mode,title) in enumerate([('parent','Original SMWM-FM'),('rgb','RGB correction'),('smwm','SMWM-feature correction')]):
  score=SRC/'scores'/mode/f'{seed}-physical-n4-jitter.json'
  d=json.loads(score.read_text());video=SRC/'raw'/mode/f'{seed}-physical-n4-jitter.mp4';index=len(d['trace'])-1
  raw=subprocess.check_output(['ffmpeg','-v','error','-threads','1','-i',str(video),'-vf',f'select=eq(n\\,{index})','-frames:v','1','-f','image2pipe','-c:v','png','-threads','1','-'])
  im=Image.open(io.BytesIO(raw)); assert im.size==(256,128)
  ax=axes[row,col];ax.imshow(im,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
  for sp in ax.spines.values():sp.set_visible(False)
  if row==0:ax.set_title(title,fontsize=12)
  ax.set_xlabel(f"Control {d['steps']:,} | final count {d['final_count']}/4",fontsize=10)
  if col==0:ax.set_ylabel(f'Scene {seed}',fontsize=11)
  ledger.append({'video':str(video),'video_sha256':hashlib.sha256(video.read_bytes()).hexdigest(),'score':str(score),'frame_index':index,'control':d['trace'][-1][0],'count':d['final_count'],'full_success':d['success']})
fig.tight_layout(w_pad=.7,h_pad=1.6)
fig.savefig(OUT/'failure_montage.pdf',bbox_inches='tight');fig.savefig(OUT/'failure_montage.png',dpi=300,bbox_inches='tight')
(OUT/'failure_montage.json').write_text(json.dumps(ledger,indent=2)+'\n')
