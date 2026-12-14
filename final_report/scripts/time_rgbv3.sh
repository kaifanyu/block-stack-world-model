#!/usr/bin/env bash
# From the project root, with the project environment active and the staff assets installed.
set -euo pipefail
out=${1:?Supply a fresh output directory}
staff=${STAFF_ROOT:-../../ori_code/cis6280-final-project}
py=${PYTHON:-python}
policy="$staff/checkpoints/policy/df-smwm-c1-sigma04/policy.pt"
world=checkpoints/SMWM/model.pt
goals="$staff/dataset/goals/scripted-val300-every80/goals.npz"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$out"
sha256sum "$policy" "$world" "$goals" agent_policy/segment.pt agent_policy/*.py \
  assignment/training/planning/{evaluate,agent}.py final_report/scripts/{time_rgbv3.sh,evaluate_rgbv3_cuda.py} > "$out/inputs.sha256"
nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/gpu.csv"
common=(--split val --start-seed 100000 --scenes 30 --sample-seeds 0
        --target-count 4 --horizon 1795 --resolution 128 --gpus 0 --workers 6)
run_timed_agent() {
    printf '%q ' "$@" >> "$out/commands.txt"
    printf '\n' >> "$out/commands.txt"
    "$@" 2>&1 | tee -a "$out/console.txt"
}
run_timed_agent "$py" -m assignment.training.planning.evaluate "$policy" \
  --world-model "$world" --kind goal --goals "$goals" \
  --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
  "${common[@]}" --out-dir "$out/planner"
run_timed_agent "$py" final_report/scripts/evaluate_rgbv3_cuda.py agent_policy/segment.pt \
  --configs '{"device":"cuda"}' "${common[@]}" --out-dir "$out/rgbv3"
