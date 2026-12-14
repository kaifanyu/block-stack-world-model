# RGBv3 CUDA policy audit · December 13, 2026

**Finding.** The CUDA RUA policy appears consistent with the course's Training-track code-policy rule. I found no per-scene action lookup, episode-seed use, simulator state query, simulator rollout or score modification in the deployed path. This assessment covers the local release and the supplied course rules. Course staff make the final determination.

## What ran

The [validation launcher](../cuda6/validate_cuda.sh) runs from the release root, using the packaged [agent](../../../../agent_policy/agent.py) and the [CUDA adapter](../../../scripts/evaluate_rgbv3_cuda.py). The agent files in the two workspaces match. The adapter and the copy in the release also match. The old CPU path in stage5/official.py and the custom layout tests are separate.

- The evaluator calls reset with a seed. The adapter accepts it and the policy discards it. Its generator, action queue and controller state restart. The mask cache uses only the most recent RGB bytes as a key. No goals file is loaded for this policy.
- The initial 36 wrist commands establish a reference using the limits. The controller integrates its own bounded commands. Fixed camera geometry, goal, size assumptions, joint limits and grasp profiles are common across scenes. The grasp JSON matches the supplied asset. Geometry is estimated from masks predicted from the paired RGB images.
- Simulator segmentation and projected centers supervise synthetic perception training. The weights match the saved epoch-18 checkpoint. The offline calibration study uses true poses and orientations for grasp development.
- The CUDA adapter replaces agent construction. The release evaluator, stride, task, split and scoring modules match the original course files. The simulator, privileged score computation and scene selection remain on the evaluator side. GPU results return to CPU inside the timed step. The model loads at construction. Some blocks simply continue a motion.

## Evidence

[Recorded hashes and outcomes](evidence.json) cover local release 8b7cda7, the staff checkout and the [archived validation run](../cuda6/). All 16 recorded input hashes matched. The three original JSONs match the report copies. I regenerated the validation scene list from the course splitter starting at 100000 and checked all 300 IDs in order, sampling seeds 0, 2 and 3, target four, horizon 1795, and all episode summaries. Each seed produced 299 successes and a peak mean of 3.993333. Scene 100764 peaked at two each time. The three reports have identical non-timing outcomes. The matched 30-scene, seed-0 timing estimate is 0.120 / 60.167 = 0.001994 on an RTX 5090. The 3x eligibility cap still applies to held-out evaluation.

The [new independent-process check](../../../scripts/audit_cuda_policy.py) used seven regularly spaced validation scenes, the archived failure and one repeated scene at another sampling seed. An isolated Python interpreter received a reset byte and paired RGB pixels. It had a copy of the inference files, weights and grasp calibration, and checked that simulator and evaluator modules were absent. Its actions drove the staff loop while the standard CUDA agent processed the same frames with the normal seed. All 2,583 real-image blocks matched exactly. All nine non-timing outcomes matched the archive. Two black-frame controls produced zero boxes and no nonzero commands after homing. This is an input check on one host with a shared filesystem, not a security sandbox. The original archive contains outcomes, not action arrays.

Separately, a git archive of 8b7cda7 with the staff Sharpa assets and existing Python environment ran the CUDA adapter on the first six scenes with six workers and all three sampling seeds. All 18 results matched the archive on every non-timing field. These checks do not constitute a fresh 900-episode evaluation or a test of unseen scenes.

## Version history

The three original JSONs record `dbd035a-dirty`. The policy and evaluator match the corresponding files at `8b7cda7`. The external adapter used for the original validation matches the adapter committed in that revision. The earlier CPU run achieved 295/300 successes per seed and the CUDA run achieved 299/300. Their packaging and execution settings also differed.

## Repeat the diagnostic

From the local release directory with the validation environment and assets available, run the following on the GPU host. Set `STAFF_ROOT` to the original course checkout. The script uses the archived validation files in this repository. It prints diagnostic records and leaves the official JSONs untouched.

```bash
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B final_report/scripts/audit_cuda_policy.py "$STAFF_ROOT"
```
