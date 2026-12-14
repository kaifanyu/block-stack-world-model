"""Run from the release root. Only RGBv3 agent construction changes in Stage 5."""
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import wm_shared

wm_shared.bootstrap()
from assignment.training.planning import evaluate


def make_agent(kind, checkpoint, world_model, config):
    if (kind != "df" or world_model or config != {"device": "cuda"}
            or Path(checkpoint).resolve() != ROOT / "agent_policy/segment.pt"):
        raise ValueError("Expected the packaged RGBv3 checkpoint and CUDA config")
    if "rgbv3" not in evaluate._worker:
        import numpy as np
        import torch
        from agent_policy import RGBv3, sight

        # The evaluator sets CUDA_VISIBLE_DEVICES independently in each worker.
        net = sight.model().to("cuda:0")

        @lru_cache(maxsize=1)
        @torch.inference_mode()
        def infer(raw):
            # Same input scaling, channels-last strides and one-frame cache as sight.infer.
            rgb = np.frombuffer(raw, np.uint8).reshape(2, 128, 128, 3)
            x = torch.from_numpy(rgb.copy()).permute(0, 3, 1, 2).float() / 127.5 - 1
            # Synchronous transfer includes all GPU work in the evaluator's agent.step timer.
            return net(x.to("cuda:0")).sigmoid().cpu().numpy().transpose(1, 0, 2, 3)

        sight.infer = infer
        evaluate._worker["rgbv3"] = RGBv3()
        print(f"RGBv3 U-Net on {torch.cuda.get_device_name(0)}", flush=True)
    return evaluate._worker["rgbv3"]


evaluate.make_agent = make_agent
if __name__ == "__main__":
    evaluate.main()
