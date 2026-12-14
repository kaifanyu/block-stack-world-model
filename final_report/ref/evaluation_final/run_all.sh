#!/usr/bin/env bash
# Full validation: 300 scenes x 3 sampling seeds for each of six action policies.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")/kai_tarined/block-stack-world-model"
PYTHON="${PYTHON_BIN:-$(dirname "$HERE")/planner_ws/.venv/bin/python}"
WORKERS="${WORKERS:-6}"
GPU="${GPU:-0}"
OUT="${OUT_DIR:-$HERE/runs/val300-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/console.log") 2>&1
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$ROOT"
echo "Output: $OUT"
"$PYTHON" scripts/download_checkpoints.py
"$PYTHON" scripts/fetch_assets.py
mkdir -p "$OUT/source"
cp "$HERE"/*.py "$HERE/run_all.sh" "$ROOT/checkpoints.json" "$OUT/source/"
cp "$ROOT/assignment/training/planning/evaluate.py" "$OUT/source/official_evaluate.py"
for model in rs-imle rgb-fm smwm-fm act-jepa td-mpc; do
    case "$model" in
        rs-imle) folder='RS-IMLE' ;;
        rgb-fm) folder='RGB FM Policy' ;;
        smwm-fm) folder='SMWM FM Policy' ;;
        act-jepa) folder='ACT-JEPA' ;;
        td-mpc) folder='TD-MPC' ;;
    esac
    cmd=("$PYTHON" "$HERE/evaluate_official.py" "$ROOT/checkpoints/$folder/policy.pt"
        --configs "{\"model\":\"$model\"}" --split val --start-seed 100000
        --scenes 300 --sample-seeds 0 2 3 --horizon 1795 --target-count 4
        --resolution 128 --gpus "$GPU" --workers "$WORKERS" --out-dir "$OUT/$model")
    printf '%q ' "${cmd[@]}"; printf '\n'
    "${cmd[@]}"
done
# Privileged-state upper bound, kept outside the official visual results.
CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" "$HERE/evaluate_privileged_diagnostic.py" \
    --policy "$ROOT/checkpoints/Privilege FM Policy/policy.pt" \
    --out "$OUT/privilege-fm-DIAGNOSTIC" --scenes 300 --sample-seeds 0 2 3 \
    --horizon 1795 --flow-steps 10 --noise-scale 1 --renderer egl \
    --egl-device "$GPU" --device cuda:0 --workers "$WORKERS"
"$PYTHON" "$HERE/summarize.py" "$OUT"
