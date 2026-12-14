"""Diagnostic only. Run from the release root with the original staff repo as argument.
The normal CUDA adapter and an RGB-only subprocess must return identical blocks.
This wrapper adds overhead. Never use its times or scores as official results.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

WORKER = """
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
import torch
from functools import lru_cache
from agent_policy import RGBv3, sight

torch.set_num_threads(1)
model = sight.model().to('cuda:0')
@lru_cache(maxsize=1)
@torch.inference_mode()
def predict(raw):
    views = np.frombuffer(raw, np.uint8).copy().reshape(2,128,128,3)
    x = torch.from_numpy(views).permute(0,3,1,2).float()/127.5 - 1
    return model(x.to('cuda:0')).sigmoid().cpu().numpy().transpose(1,0,2,3)

sight.infer = predict
agent = RGBv3()
stream = sys.stdin.buffer
while op := stream.read(1):
    if op == b'R':
        agent.reset()
        continue
    assert op == b'F'
    image = np.frombuffer(stream.read(128*256*3), np.uint8).reshape(128,256,3)
    block = agent.step(image)
    assert not {'mujoco','assignment','cube_pick','agent_policy.synthetic','agent_policy.train'} & sys.modules.keys()
    assert block.shape == (5,25) and np.isfinite(block).all() and np.abs(block).max() <= 1
    sys.stdout.buffer.write(block.astype('<f8', copy=False).tobytes())
    sys.stdout.buffer.flush()
"""

def main():
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Run with assertions enabled and pass the path to the course repo")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    root = Path.cwd()
    staff = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root / 'final_report/scripts'))
    import evaluate_rgbv3_cuda as adapter
    evaluate = adapter.evaluate
    for name in ('planning/evaluate.py', 'data/cache.py', 'data/signals.py', 'data/task.py'):
        path = Path('assignment/training') / name
        assert (staff/path).read_bytes() == (root/path).read_bytes(), path
    assert Path(evaluate.__file__).resolve() == root/'assignment/training/planning/evaluate.py'
    reports = root/'final_report/ref/rgbv3/cuda6'
    archive = json.loads(next(reports.glob('*h1795.json')).read_text())
    args = ('df', 'agent_policy/segment.pt', None, {'device':'cuda'})
    reference = adapter.make_agent(*args)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)/'agent_policy'
        dest.mkdir()
        hashes = {}
        for name in ('__init__.py','agent.py','geometry.py','controller.py','sight.py','net.py',
                     'hand.py','segment.pt','sharpa-size-grasps.json'):
            src = root/'agent_policy'/name
            hashes[name] = hashlib.sha256(src.read_bytes()).hexdigest()
            assert hashes[name] in (reports/'inputs.sha256').read_text()
            shutil.copyfile(src, dest/name)
        print(json.dumps({'files':hashes, 'gpu':torch.cuda.get_device_name(0)}), flush=True)
        with subprocess.Popen([sys.executable,'-I','-B','-c',WORKER],cwd=tmp,
                              stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
            class Comparison:
                def reset(self, seed=None):
                    reference.reset(seed)
                    proc.stdin.write(b'R')
                    self.blocks = self.active = 0

                def step(self, frame):
                    assert frame.shape == (128,256,3) and frame.dtype == np.uint8
                    if self.blank:
                        frame = np.zeros_like(frame)
                    proc.stdin.write(b'F'+frame.tobytes())
                    proc.stdin.flush()
                    expected = reference.step(frame)
                    actual = np.frombuffer(proc.stdout.read(1000), '<f8').reshape(5,25)
                    assert np.array_equal(expected, actual), self.blocks
                    self.blocks += 1
                    if self.blocks > 8 and actual.any():
                        self.active += 1
                    return actual

            agent = Comparison()
            rows = archive['episodes']
            targets = rows[::45] + [r for r in rows if not r['success']]
            trials = [(r,0,False) for r in targets] + [(rows[0],3,False),
                      (rows[0],0,True),(rows[-1],0,True)]
            with patch.object(evaluate,'make_agent',return_value=agent):
                for row,seed,agent.blank in trials:
                    result = evaluate.run_episode((*args,row['scene_seed'],archive['task'],128,None,None,seed))
                    changed = [k for k in row if k not in ('agent_s','seconds') and row[k]!=result[k]]
                    print(json.dumps(dict(scene=row['scene_seed'],sample=seed,blank=agent.blank,
                        matched_blocks=agent.blocks,active_after_home=agent.active,peak=result['max_placed'],
                        success=result['success'],differences=None if agent.blank else changed)), flush=True)
                    if agent.blank:
                        assert agent.active == 0 and result['max_placed'] == 0
            proc.stdin.close()
            assert proc.wait() == 0

if __name__ == '__main__':
    main()
