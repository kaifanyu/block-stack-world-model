"""Launch the six Table 1 evaluations from the repository root."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path("final_report/scripts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh output directory")
    parser.add_argument("--dry-run", action="store_true", help="print expanded commands only")
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("Run from the repository root")
    records = json.loads(Path("checkpoints.json").read_text())["checkpoints"]
    paths = {r["id"]: Path("checkpoints") / r["path"] for r in records}
    common = ("--split val --start-seed 100000 --scenes 300 --sample-seeds 0 2 3 "
              "--horizon 1795 --target-count 4 --resolution 128 --gpus 0 --workers 6").split()
    env = dict(os.environ, MUJOCO_GL="egl", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if not args.dry_run:
        args.output.mkdir(parents=True, exist_ok=False)
    for model in ("rs-imle", "rgb-fm", "smwm-fm", "act-jepa", "td-mpc", "rgbv3"):
        if model == "rgbv3":
            script, policy, config = "evaluate_rgbv3_cuda.py", "agent_policy/segment.pt", {"device": "cuda"}
        else:
            script, policy, config = "evaluate_official.py", paths[model], {"model": model}
        command = [sys.executable, str(SCRIPTS / script), str(policy), "--configs",
                   json.dumps(config), *common, "--out-dir", str(args.output / model)]
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True, env=env)


if __name__ == "__main__":
    main()
