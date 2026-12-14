"""Official Stage 5 evaluator; only agent construction is replaced."""
from collections import deque
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1] / 'kai_tarined/block-stack-world-model'
sys.path.insert(0, str(ROOT))
import wm_shared
wm_shared.bootstrap()
from assignment.training.planning import evaluate as official


class ReleasedAgent:
    """Camera frames and own executed actions only; seed is used only for RNG."""
    def __init__(self, checkpoint, model):
        import torch
        from assignment.experiments.distill_eval import BatchedPolicyServer, ExecutedHistory
        from wm_shared.servers import build_server
        records = json.loads((ROOT / 'checkpoints.json').read_text())['checkpoints']
        record = next(r for r in records if r['id'] == model)
        options = dict(record['evaluation']['options'])
        if model == 'privilege-fm':
            raise ValueError('Privileged policy is diagnostic only')
        if model in ('act-jepa', 'td-mpc'):
            if model == 'td-mpc':
                options['mode'] = 'prior'  # release CLI calls this mode "policy"
            self.server = build_server(model, checkpoint, 'cuda:0', **options)
        else:
            self.server = BatchedPolicyServer(checkpoint, device='cuda:0', **options)
            cfg = self.server.model.cfg
            if cfg.input_mode == 'priv' or cfg.use_proprio or cfg.use_targets or self.server.use_phase:
                raise ValueError('Official adapter requires camera/action-history-only inputs')
        self.History = ExecutedHistory
        self.torch = torch

    def reset(self, seed=None):
        self.frames = deque(maxlen=self.server.context)
        self.history = self.History(self.server.n_prev_blocks)
        self.previous = None
        self.block_index = 0
        # The server's key is constant: episode seed is supplied to its RNG only.
        self.server.generators.clear()
        self.server.generators[(0, 0)] = self.torch.Generator(self.server.device).manual_seed(seed)

    def step(self, frame):
        import numpy as np
        if self.previous is not None:
            self.history.append(self.previous)
        self.frames.append(frame)
        while len(self.frames) < self.frames.maxlen:
            self.frames.appendleft(frame)
        actions, mask = self.history.arrays()
        request = dict(scene_seed=0, sample_seed=0, block_index=self.block_index,
                       observation=dict(frames=np.stack(self.frames), prev_actions=actions, prev_mask=mask))
        prediction = self.server.predict([request])[0, 0]
        self.previous = np.clip(prediction, -1, 1).reshape(5, 25).copy()
        self.block_index += 1
        return self.previous


def make_agent(kind, checkpoint, world_model, config):
    key = (checkpoint, json.dumps(config, sort_keys=True))
    if key not in official._worker:
        official._worker.clear()
        official._worker[key] = ReleasedAgent(checkpoint, **config)
    return official._worker[key]


# Install at import time too, so multiprocessing spawn workers use this factory.
official.make_agent = make_agent

if __name__ == '__main__':
    official.main()
