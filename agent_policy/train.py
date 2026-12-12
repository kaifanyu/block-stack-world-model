"""Train on fixed, independent render shards. Single-device training."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

from .net import Net


def train(args):
    seed = 8241
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = args.out
    out.mkdir(parents=True, exist_ok=args.resume)
    device = "cuda"
    paths = sorted(args.images.glob("*.npy"))
    if len(paths) != 68:
        raise ValueError("Expected 68 image shards from agent_policy.synthetic")
    meta = dict(
        argv=sys.argv,
        seed=seed,
        torch=torch.__version__,
        numpy=np.__version__,
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        python=sys.version,
        train=[p.name for p in paths[:64]],
        val=[p.name for p in paths[64:]],
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    )
    if args.resume:
        assert json.loads((out / "config.json").read_text())["sha256"] == meta["sha256"]
    else:
        (out / "config.json").write_text(json.dumps(meta, indent=2))
    imgs = torch.cat([torch.from_numpy(np.load(p)).to(device) for p in paths])
    model = Net().to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, fused=True)
    epochs = 18
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.003, epochs=epochs, steps_per_epoch=256, pct_start=0.095
    )
    start = 0
    if args.resume:
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        start = state["epoch"]

    def batch(t):
        x = t.permute(0, 3, 1, 2).float() / 255.0
        return x[:, :3] * 2.0 - 1, x[:, 3:]

    for ep in range(start, epochs):
        model.train()
        for ids in torch.randperm(16384, device=device).split(64):
            x, y = batch(imgs.index_select(0, ids))
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            p = logits.float().sigmoid()
            # Downweight empty background while retaining soft coverage targets.
            ce = F.binary_cross_entropy_with_logits(logits.float(), y, reduction="none")
            loss = (ce * (0.1 + torch.maximum(y, p.detach()))).mean() * 40
            loss += (
                1
                - (
                    (2 * (p * y).sum((0, 2, 3)) + 1)
                    / ((p.square() + y.square()).sum((0, 2, 3)) + 1)
                ).mean()
            )
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            sums = []
            for t in imgs[16384:].split(64):
                x, y = batch(t)
                pred = model(x).sigmoid()
                sums.append(
                    torch.stack(
                        [
                            (pred * y).sum((0, 2, 3)),
                            (pred.square() + y.square()).sum((0, 2, 3)),
                        ]
                    )
                )
            m, n = torch.stack(sums).sum(0)
            print(
                ep + 1, "val soft dice", (2 * m / n).cpu().numpy().round(4), flush=True
            )
        torch.save(model.state_dict(), out / f"net{ep + 1:02}.pt")
        torch.save(
            dict(
                epoch=ep + 1,
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
            ),
            out / "next.pt",
        )
        (out / "next.pt").replace(out / "last.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
