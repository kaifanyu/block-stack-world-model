Full validation evaluation

Run from any directory:
  bash /home/mj/wm_project/evaluation_final/run_all.sh

Defaults: GPU 0, six workers, existing planner_ws/.venv Python, fresh timestamped
output directory in evaluation_final/runs. Override GPU, WORKERS, PYTHON_BIN,
or OUT_DIR as environment variables if needed. Runs sequentially by model.
Each action policy gets 300 scenes x seeds 0,2,3 = 900 episodes (5,400 total).
Checkpoints are verified against the release SHA-256 manifest before starting;
missing checkpoints are downloaded. Shared SMWM is an encoder, not a policy.

Five official visual runs: RS-IMLE, RGB FM, SMWM FM, ACT-JEPA, TD-MPC.
evaluate_official.py imports the release's official Stage 5 evaluator unchanged
and replaces only make_agent (also installed in spawned workers). This evaluator
matches final_report/ref/repository/assignment/training/planning/evaluate.py.
Scene enumeration starts at 100000, split val; horizon 1795, target count 4,
resolution 128, one five-control action block per observation. All policies use
their released selected sampler options. TD-MPC's release mode "policy" is
translated to the server's name "prior". Camera history is padded with the first
frame; action history stores clipped, executed blocks. Episode seeds initialize
only RNGs. No simulator state enters the visual agent.

Each model directory holds three original evaluator JSON reports (300 episodes
each), including mean_max_placed and per-episode agent_s. official_summary.json
averages mean_max_placed over seeds 0,2,3 and includes mean agent_s. console.log
records the exact commands; source/ preserves launcher/adapter/manifest copies.
The old 200-episode development panel was 100 scenes x seeds 0,1 and is not reused.
Zero-noise samplers may give identical outcomes across seeds; all seeds still run.

Privilege FM is run last in privilege-fm-DIAGNOSTIC using the release diagnostic
runner with the official 300 scene IDs and seeds, retaining its original timing
and environment behavior. This accesses simulator state: do not report it as an
official camera-only score. Its results.json is separate from official_summary.

Report mean_max_placed, not final_count or success rate. Compare with the supplied
1.27/1.41 baselines. Compute ratio still needs a baseline planner timing measured
on the same GPU; no baseline timing or compute ratio is fabricated here. These
commands cover validation results, not the separately announced held-out run or
the world-model-ranking ablation. The report's latest update requires frozen code
for the later held-out run.

The launcher creates a fresh run by default. It does not resume official reports;
rerunning with the same OUT_DIR will rerun and overwrite those seed reports.
Full evaluation is intentionally left for the user to launch. Preparation checks
use temporary outputs only and must not be reported as evaluation results.
