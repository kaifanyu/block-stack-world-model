# Reproducing the RGB v3 evaluation

The paths below use the existing workspace on Linux with Python 3.12.3, MuJoCo 3.13.0, PyTorch 2.14.0, NumPy 2.5.3 and SciPy 1.18.1. Use the original project at revision `9540172640099ac764e3eeca52d09265dbb018fb`, the shipped RGB v3 weights and the [host GPU for EGL](../../.cursor/rules/host-gpu.mdc). To make new reports, use a new output directory. The additional run uses the existing official reports and skips completed stress episodes when the panel and code hashes match.

```bash
cd /home/mj/wm_project/agent_ws
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=../ori_code/cis6280-final-project/.venv/bin/python
"$PY" -m stage5.test_protocol -v
bash stage5/validate.sh stage5/rerun
bash stage5/additional.sh stage5/rerun
"$PY" -m stage5.texture_check --root stage5/rerun
```

The [class launcher](validate.sh) runs the installed evaluator through [official.py](official.py) with this command. The evaluator's `df` field identifies its default camera-only interface. The v3 policy selected by the factory uses no goal images or world model.

```bash
"$PY" -m stage5.official rgb3/segment.pt --split val --start-seed 100000 \
  --scenes 300 --sample-seeds 0 2 3 --horizon 1795 --target-count 4 \
  --resolution 128 --gpus 0 --workers 16 --out-dir stage5/fresh_validation
```

The following commands check and regenerate artifacts for the archived runs. The checks require the existing `final_report`, `evaluation_final`, `planner_ws` and `training_ws/gen` records. The diagnostic replays use the GPU. Video processing requires FFmpeg, FFprobe and DejaVu fonts.

```bash
sha256sum -c stage5/validation/sha256.txt
"$PY" -m stage5.checks
"$PY" -m stage5.export
"$PY" -m stage5.failures
"$PY" -m stage5.last_frames
"$PY" -m stage5.montage
```

The source [v3 manifest](../experiments/paired-v3/manifest.json) and [validation hashes](validation/sha256.txt) identify the frozen controller. The validation reports retain the official evaluator's original output names and fields. The [initial additional run log](additional.log) ends during the stress run. The process exited with status 143 after 254 episodes were saved. The [continuation log](resume.log) covers the remaining 166. Only the separate stress test needed a restart. The checker validates all 420 saved rows against their expected identifiers and input definitions.
