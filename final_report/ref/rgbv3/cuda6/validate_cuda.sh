#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
ws="$(cd "$here/../.." && pwd)"
cd "$ws/kai_tarined/block-stack-world-model"
out="$here/validation-cuda6-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
echo "Output: $out"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmp assignment/training/planning/evaluate.py "$ws/evaluation_final/runs/val300-20261208-215140/source/official_evaluate.py"
sha256sum agent_policy/*.py agent_policy/segment.pt agent_policy/sharpa-size-grasps.json assignment/training/planning/evaluate.py assignment/training/data/{signals,task}.py "$here"/{evaluate_rgbv3_cuda.py,validate_cuda.sh} > "$out/inputs.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/gpu.csv"
cmd=("$ws/planner_ws/.venv/bin/python" "$here/evaluate_rgbv3_cuda.py" agent_policy/segment.pt
    --configs '{"device":"cuda"}' --split val --start-seed 100000
    --scenes 300 --sample-seeds 0 2 3 --horizon 1795 --target-count 4
    --resolution 128 --gpus 0 --workers 6 --out-dir "$out")
printf '%q ' "${cmd[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
"${cmd[@]}" 2>&1 | tee "$out/console.log"
