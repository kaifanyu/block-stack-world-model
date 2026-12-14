# Generalization experiments for the released block-stacking policies

## Objective and current status

Test whether the frozen policies can stack boxes outside their training scene distribution, especially with **only two or three physical objects** and **uneven initial positions**. Separate generalization in perception, object count, spatial layout, and manipulation physics.

The primary count/layout runner is implemented in this directory. Frozen development (10 base scenes) and test (100 base scenes) panels are included. Only bounded engineering smoke checks have been run; no generalization success rates are claimed here. Secondary experiments below remain proposed follow-ups. The released objects include cubes and tall cuboids; preserve their original size distribution for the primary count/layout experiments so that changing everything to exact cubes does not add a second shift.

Sources pulled on 2026-11-16:

- Code: https://github.com/kaifanyu/block-stack-world-model/tree/main
- Local checkout: `../../kai_tarined/block-stack-world-model`
- Git commit: `dcaeef333aa530495c094435247309a15d3b4a8b`.
- Checkpoints: https://huggingface.co/thejoyestboy/block-stack-smwm-checkpoints
- Hugging Face revision: `acb0cae2f530be7a84ec09cf478f95394f387fdd`.
- Local checkpoints: `../../kai_tarined/block-stack-world-model/checkpoints/`, retaining the release's directory names.
- All seven checkpoint files passed size and SHA-256 verification; local verification records are in `download_manifest.json`.
- Authoritative checkpoint sizes, SHA-256 values, and sampler settings: `../../kai_tarined/block-stack-world-model/checkpoints.json`.

The existing `smwm-clean` branch was retained; the checkout was switched to `main` and fast-forwarded. The older `kai_tarined/README.md` describes an earlier release and should not be used to select these experiments.

## 1. What the original task actually samples

Read `cube_pick/box_stacking.py::box_scene`, `cube_pick/varied_boxes.py::varied_box_scene`, and `assignment/training/data/task.py` in the checkout.

- Four objects start near XY anchors `(-0.17, -0.15)`, `(-0.17, +0.15)`, `(-0.34, -0.15)`, `(-0.34, +0.15)` meters, with independent jitter of only ±6 mm per axis.
- Heights are two 55 mm and two 85 mm boxes. Square footprint widths come from 50, 55, and 60 mm.
- Initial object yaw is zero. Materials encode different mass/friction combinations; color is therefore correlated with physical properties.
- Goal center is `(0.16, 0.0)` m. The default goal half-width is 85 mm.
- Control is 25-dimensional at 10 Hz; the default policy execution block contains five controls. Standard horizon is 1,795 controls (179.5 simulated seconds).
- The task wrapper declares success after the required supported tower count is reached and hand contact is absent for 10 consecutive control steps. Preserve the existing support/tower checks, rather than counting boxes whose centers merely enter the goal.

Thus, a broad random layout is a substantial distribution shift even if all boxes remain on the same table.

## 2. Policies and fair comparison

Evaluate all six released action policies: `privilege-fm`, `rgb-fm`, `smwm-fm`, `act-jepa`, `td-mpc`, and `rs-imle`. The seventh checkpoint, `smwm`, is an encoder/predictor, not an independent action policy.

Start with the release settings in `checkpoints.json`: privilege FM uses noise 1 and 10 flow steps; RGB FM uses noise 0, three steps, and time shift 2; SMWM FM uses noise 0 and 10 steps; ACT-JEPA and TD-MPC use their released policy mode; RS-IMLE uses noise 0 and one step. These compare the released systems, not isolated architectures. Record wall time and inference settings alongside performance. A separate matched-sampler ablation can compare compatible FM policies; never tune settings on final test scenes.

Treat privileged observations as a different information regime from visual inputs. Report within-policy degradation from its own matched baseline; do not interpret privileged-versus-RGB differences as architecture-only effects. Audit each checkpoint configuration for actual inference inputs.

## 3. Highest-priority scene families

### A. Object count: two, three, and four

Use two distinct tracks:

1. **Physical-count generalization:** instantiate exactly N = 2, 3, or 4 real objects and require all N in the tower. Remove absent objects from scene geometry and scoring; do not park extra boxes offscreen. Sample retained subsets of the same nominal four-object scene, balanced across starting slots, heights, and materials. With two objects, explicitly include short+short, short+tall, and tall+tall. Use all six two-slot subsets and all four three-slot subsets across the panel, with frequencies differing by at most one.
2. **Partial-task control:** keep four objects physically present but require only two or three placements. This isolates the difficulty of completing fewer placements, and provides a diagnostic for all policies without changing their observation shapes. It is NOT evidence for generalization to missing objects.

Important implementation issue: `TaskConfig(target_count=N)` changes the required number of additional placements; it does not remove objects. The privileged feature vector is fixed at `82 + 4*27 = 190` values. A two-object scene naturally yields 136 values and a three-object scene 163 values. Passing these directly into the released privileged model is invalid. Image-only inference can retain its image dimensions, but shared task, logging, auxiliary-label, and evaluator code still need an audit for fixed-four assumptions.

For the privileged model, report a separate adapter diagnostic using a predeclared 190-D padded representation with stable slot identities, zero-filled missing object blocks, and no new input channels. Zero padding is an unseen representation, not a trained absence mask; compare alternate slot placements as a sensitivity check. Do not claim this is a clean native variable-count result. An explicit presence mask would require architectural changes/retraining and belongs to a later adaptation experiment.

For all models, measure post-completion behavior in a separate continuation rollout: after first successful completion, continue for 100 controls with success termination disabled and record tower damage, visits to absent-object locations, and extra grasp attempts. The primary score still uses the standard success rule. The policies are not being given a new language instruction or object-count command.

### B. Nonuniform placement: first test with four objects

Keep object sizes, materials, goal, cameras, and yaw fixed to each matched nominal scene. Vary XY only. Distances below are proposed stress levels; validate collision-free reachability on development scenes before freezing them.

- **Broader anchor jitter:** replace ±6 mm with ±20, ±40, and ±60 mm independent XY jitter. This gives a smooth severity curve around the training layout.
- **One-sided layout:** all objects in the positive-Y or negative-Y half of the source workspace. Balance both signs. Test reliance on the familiar symmetric arrangement.
- **Dense cluster:** place all four near a sampled source-region center. Require minimum surface clearances of 40 mm (mild), 20 mm (medium), or 10 mm (hard), using rotated footprints rather than center distance alone. Keep initial contacts out of this family.
- **Three-plus-one outlier:** put three objects in a cluster and the fourth at 150 or 250 mm center distance from its centroid, subject to workspace validity. Rotate which size/material is isolated. Measure whether the isolated box is ignored.
- **Row/diagonal:** arrange objects along an X-aligned, Y-aligned, or diagonal line, using 80 or 120 mm adjacent center spacing where feasible. This changes occlusion and ordering cues.
- **Whole-layout translation:** shift the nominal arrangement by 30 or 60 mm along a predeclared ±X/±Y direction while leaving the goal fixed. Report effects by direction, not just their pooled average.
- **Free layout:** sample collision-free centers throughout a validated source region rather than around four anchors. Publish that region and the resulting nearest-neighbor distances. Do not silently resample hard-but-valid scenes based on policy failures.

A useful first comparison is nominal vs broad jitter vs dense cluster vs three-plus-one: these distinguish memorized locations, clutter sensitivity, and object coverage.

### C. Count × layout combinations

After validating each factor individually, cross N = 2, 3, 4 with nominal, broad jitter (±40 mm), cluster (20 mm clearance), one-sided, and free layouts. This gives 15 cells per policy. Reuse the exact same realized scene across policies; use shared base scenes and retained subsets for count comparisons.

A two-box task is intrinsically easier than a four-box task. Compare each shifted layout to the nominal layout at the SAME N, and report degradation in percentage points. Do not interpret higher raw two-box success as proof of better generalization.

## 4. Secondary experiments that explain failures

Run these one factor at a time before combining them:

- **Yaw:** independent uniform yaw within ±15°, ±30°, and ±45°, with XY fixed. Square footprints repeat every 90°, so do not call a 90° rotation a distinct hard condition.
- **Goal location:** translate the goal by 30 or 60 mm along validated directions while preserving its size. Audit whether each policy receives goal coordinates or only a rendered marker. This tests goal conditioning as well as transport.
- **Size extrapolation:** preserve height initially and test 45/65 mm footprints, then test height separately. Model validity bounds alone do not guarantee hand reachability or stackability.
- **Appearance versus physics:** first change RGB colors/lighting while preserving mass and friction; separately change friction or density while preserving appearance. Stock material labels couple these factors, so separate renderer/physics overrides are needed for causal attribution. Predeclare moderate multipliers (e.g., 0.8/1.2) on development scenes.
- **Occlusion/view robustness:** compare front-only occlusion, side-only occlusion, and modest camera pose changes. Preserve the two-view input shape. Analyze these as sensor shifts, not solely spatial-layout effects.
- **Recovery:** begin with one fallen box lying on its side, or a deliberately offset two-box pre-stack. Keep these separate from upright reset tests. For a pre-stack, success must refer to total final N, not blindly require N additional placements above `start_count`.
- **Distractors:** only after defining target identity and what the policy can observe. A policy with no target-selection input cannot fairly be expected to obey an arbitrary new subset instruction.

## 5. Scene validity and reproducibility

Build explicit scene configurations by copying `varied_box_scene(seed)` and replacing the `objects` list / `ObjectSpec.xy` / `ObjectSpec.yaw`. `MixedSceneConfig` accepts 1–4 objects, but that does not guarantee every downstream policy/evaluator handles them.

Before any policy runs, validate finite poses, nonintersecting oriented footprints, table containment with a margin, reachable wrist/grasp positions, an unoccupied goal, and stable reset physics. Use a fixed settling procedure for every condition and record the resulting initial state. A scripted controller can provide a feasibility diagnostic; do not require it to succeed as a condition for admitting a scene.

Save both requested and realized parameters, including rejection counts/reasons. Reject geometric impossibility before evaluation, retain difficult valid scenes, and report policy failures separately from renderer/load/runtime errors. Pair policies using a scene-config hash and initial-physics-state hash, not a seed alone.

Freeze object-to-slot mapping, object identities, camera poses, goal, material parameters, and initial hand state. For count experiments, use each object's original identity rather than accidentally changing its material or height when renumbering bodies.

## 6. Protocol and experiment budget

1. **Release sanity check:** run the existing development panel with each released sampler. This checks installation and wiring; published development scores are not independent test estimates.
2. **Engineering pilot:** 10 development scenes per selected condition. Inspect resets, tensor shapes, renderings, counts, and failure videos. Fix the harness and finalize severity levels here.
3. **Primary study:** 100 unseen base scenes per cell for the 15-cell count/layout grid. Six policies give 9,000 scene-policy evaluations with one inference seed. If privilege FM cannot support the native count track, mark those cells unsupported and report its adapter track separately.
4. **Stochastic repeat:** use two predeclared sampling seeds for stochastic inference, averaging within scene. Noise-zero policies do not gain independent samples from rerunning identical deterministic trajectories. Two seeds for all policies would be 18,000 rollouts, not 18,000 independent scenes.
5. **Follow-up:** expand the most consequential predeclared comparisons to 300–500 scenes if confidence intervals remain too wide. Use additional held-out scenes; do not select the winning checkpoint from these results.

Allocate distinct pilot/development and final-test seeds. Use `scene_split(seed)` and exclude the release development panel and known training/selection scenes; verify against available training manifests. Novel seeds alone are not proof of absence from every training dataset. If full manifests are unavailable, explicitly state that limitation.

Maintain the same 1,795-control budget across the primary study; report time-to-success and timeouts. A shorter per-object budget can be a separately labeled diagnostic. Keep the default action execution block, image resolution, history handling, clocks, and termination settings fixed.

Estimate runtime from measured pilot seconds/episode. At the maximum horizon, 9,000 rollouts represent about 449 simulated hours before early stopping; wall time depends on simulator throughput and batching. Start with compact JSON records and retain videos only for a stratified subset and failures. Disk space was limited at download time, so check free space before rollout capture.

## 7. Metrics and analysis

Primary endpoint: fraction of scenes reaching a released, supported N-object tower under the standard hold rule within the horizon. Use the same definition for the matched nominal cell. Also record stricter continued stability as a secondary endpoint rather than silently changing the release criterion.

For each condition and policy report:

- Full success, absolute percentage-point change from matched nominal, and a 95% scene-level bootstrap confidence interval for that paired change.
- Final supported object count / N and maximum supported count / N. Keep final and peak separate so collapse is visible.
- Number of stable placements completed, time/control steps to first placement and full success, and timeout rate. Report completion times among successes alongside the success rate; failures are not zero-time episodes.
- Object ground drops, tower collapses, repeated failed grasps, and unreachable-object or absent-slot fixation.
- Per-object coverage by initial location, size, and material; this exposes ignored outliers and order bias.
- Inference latency and total rollout time on the same hardware, with batch size and worker count recorded.

Bootstrap independent base-scene IDs, keeping all policies, retained-subset variants, and inference repeats from the same base scene together. Do not treat action steps, deterministic duplicates, or multiple count subsets from one scene as independent observations. A 100-scene binomial success estimate can have roughly a ±10 percentage-point interval near 50%; small ranking differences should not be overinterpreted. Predeclare primary contrasts; label broad secondary sweeps exploratory.

Review a balanced video sample and assign failure stages: reach, grasp, lift, transport, placement, release/retreat, collapse, or timeout. Log invalid scenes and infrastructure errors separately and rerun only infrastructure failures with identical seeds/configuration.

## 8. Implemented runner

All experiment code is isolated here; the released checkout is unchanged.

- `scene_factory.py` freezes explicit configurations for N=2/3/4 crossed with nominal, ±40 mm anchor jitter, 20 mm-clearance cluster, one-sided, and free layouts. Physical-count panels remove bodies, preserve original slot/size/material identity, and balance retained slot subsets. The partial-task track is available with `--tracks partial` (or both tracks together).
- `scene_specs.json` declares source/table bounds, margins and rejection limits. Geometry uses oriented footprints. Sampling retries and rejection reasons are recorded. The source envelope is a geometric engineering choice, not a demonstrated guarantee of manipulation success; reset checks verify finite state, settling displacement/velocity, ground/hand contact, and grasp wrist limits.
- `panels/development.json` contains 150 scene configurations (10 base scenes × 15 cells). `panels/test.json` contains 1,500 (100 × 15), with one inference seed. Split checks exclude training splits and the released 103000 development range. Full historical training manifests remain unavailable.
- `environment.py` preserves released reset physics, initial hand state, clocks and support-based ten-control success rule. Explicit configurations survive resets. Targets refer to total tower count, including any initial supported count.
- `evaluate_gen.py` supports all six released policies and their recorded sampler settings. It keeps one model resident and runs sequential episodes with the released five-control execution blocks and image/history timing. Native privileged N<4 cells are explicitly unsupported. `--privileged-adapter original` enables a separately labeled zero-padding diagnostic with original slot identities; `compact` is the alternate-slot sensitivity diagnostic. Missing blocks are zero before checkpoint normalization.
- Primary scoring stops at first success or the declared horizon. Successful episodes continue for 100 controls by default. Continuation damage, absent-anchor visit controls and extra grasp controls are recorded separately. These are diagnostic proxies, not hand-reviewed behavioral labels.
- `--video` streams front/side MP4 at 10 fps to `videos/<condition>/<episode>-sample<seed>.mp4`, including the initial frame and post-success continuation. `--video-every 2` records every second control at 5 fps. It preserves policy observation and action timing. Video settings are frozen in the run protocol; use a new output directory when enabling them.
- Each episode saves requested configuration, realized initial object data, full integration state, scene/state/action hashes, counts, stage events, inference/rollout timing, and status. `invalid_scene`, `runtime_error`, and `unsupported` stay distinct from policy failures. Per-episode JSON supports resumption; condition-specific `episodes.jsonl` files are regenerated after completion. `--retry-errors` retries only infrastructure errors under the identical protocol.
- `analyze_gen.py` writes JSON success/count summaries and paired percentage-point changes from same-N nominal. It requires identical base/subset/sample keys and bootstraps base scenes, averaging repeats/subsets within each base. Detailed human failure-stage annotation, all secondary scene families, batched workers, and a scripted feasibility controller are not implemented.
- `freeze_selection.py` binds a completed error-free development protocol to a test-panel hash. Test runs require that frozen manifest; all inference options, checkpoint hash, source commit, harness hash, assets, renderer, horizon and adapter must match.

Panels and selection files refuse overwrites. To change a scene specification, create new panels and use new output directories. Resume rejects a changed protocol or harness. No expensive final study is launched automatically.

## 9. Usage

Run from `/home/mj/wm_project/training_ws/gen` using a Python environment with the released repository dependencies (`numpy`, `mujoco`, `torch`, etc.). CUDA runs must follow the workspace host-GPU escalation rule. Check `nvidia-smi` outside the sandbox first.

The release checkout currently lacks Sharpa assets. A local copy was used for engineering checks:

```bash
export GEN_HAND_ASSETS=/home/mj/wm_project/ori_code/cis6280-final-project/assets/sharpa/wave_01/right_sharpa_wave
```

Alternatively install the pinned assets with the release's `scripts/fetch_assets.py`, then omit `--hand-assets`. The runner hashes the selected asset directory in its protocol.

Inspect the protocol without loading models or starting a simulator:

```bash
python evaluate_gen.py --policy rgb-fm --panel panels/development.json \
  --hand-assets "$GEN_HAND_ASSETS" --out runs/rgb-fm-development --dry-run
```

Run the engineering panel (150 episodes, standard horizon; this can take substantial time):

```bash
python evaluate_gen.py --policy rgb-fm --panel panels/development.json \
  --hand-assets "$GEN_HAND_ASSETS" --egl-device 0 --device cuda:0 \
  --out runs/rgb-fm-development
```

For RS-IMLE first, the included `panels/development-first.json` has one base scene and all 15 count/layout cells:

```bash
python evaluate_gen.py --policy rs-imle --panel panels/development-first.json \
  --hand-assets "$GEN_HAND_ASSETS" --egl-device 0 --device cuda:0 \
  --video --out runs/rs-imle-first-video
```

Videos appear under `runs/rs-imle-first-video/videos/<condition>/`. Replace the panel with `panels/development.json` for the 150-episode engineering panel. The default primary horizon is 1,795 controls, followed by 100 continuation controls after success. Video resolution is 256×128 pixels (two 128×128 camera views). Recording requires `imageio` and `imageio-ffmpeg` (already installed in the environment used for validation).

The exact same command resumes completed episodes. Use a separate output directory for every policy/adapter/protocol. For a short wiring check, add `--horizon 5 --continuation 0` and use a separate smoke output; these are not benchmark estimates.

Freeze the selected protocol after reviewing development outcomes, then run final evaluation:

```bash
python freeze_selection.py --development-run runs/rgb-fm-development \
  --test-panel panels/test.json --out selections/rgb-fm.json
python evaluate_gen.py --policy rgb-fm --panel panels/test.json \
  --selection-manifest selections/rgb-fm.json \
  --hand-assets "$GEN_HAND_ASSETS" --egl-device 0 --device cuda:0 \
  --out runs/rgb-fm-test
python analyze_gen.py --run runs/rgb-fm-test --out analysis/rgb-fm.json
```

Generate additional immutable panels, including the partial-task control:

```bash
python scene_factory.py --role development --scenes 10 \
  --tracks physical partial --out panels/development-both-tracks.json
```

Run regression tests:

```bash
GEN_HAND_ASSETS="$GEN_HAND_ASSETS" python -m unittest discover -s tests -v
```

Without assets, simulator tests are explicitly skipped. Tests cover geometric validation, panel/hash/split guards, balanced slot subsets, exact reset replay, variable-count feature shapes, four-object parity with released observations/actions, privileged padding, success hold/contact rules, pre-stack target semantics, continuation scoring, and bootstrap pairing. Engineering GPU checks exercised all six released policies for five controls at each of N=2/3/4 (18 bounded rollouts); this validates wiring only.

## World-model precision diagnostics

The first experiments in [the precision design](WM_PRECISION_DESIGN.md) use four-box nominal and ±40 mm jitter scenes from the development panel. P1 fits linear readouts on disjoint nominal teacher data and measures localization, wrist-to-target error, and response to controlled box translations. P2 compares candidate coverage and goal-image ranking using rendered versus SMWM-predicted futures, with stable grasps scored by MuJoCo. The 16-block policy library uses one zero-noise proposal and 15 seeded stochastic proposals. The released one-block zero-noise sampler generates the policy trajectories that supply natural evaluation states.

Run from the project root with host GPU access:

```bash
GEN_HAND_ASSETS=ori_code/cis6280-final-project/assets/sharpa/wave_01/right_sharpa_wave
OUT=training_ws/gen/runs/wm-precision-new
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  planner_ws/.venv/bin/python training_ws/gen/precision/run.py \
  --bases 2 --train-bases 32 --hand-assets "$GEN_HAND_ASSETS" --out "$OUT"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  planner_ws/.venv/bin/python training_ws/gen/precision/run.py \
  --bases 10 --train-bases 32 --workers 6 --hand-assets "$GEN_HAND_ASSETS" --out "$OUT"
planner_ws/.venv/bin/python training_ws/gen/precision/videos.py \
  --run "$OUT" --hand-assets "$GEN_HAND_ASSETS" --maximum 4 --swap
```

Completed episode JSON and compressed arrays are verified and reused on resumption. The arrays include actual controls and labels, candidate frames at scored horizons, and the recorded starting integration states. The video renderer verifies each filmed branch's final integration state against the experiment. Target-swap clips begin at the same scripted midpoint approach state and show the two directed teacher branches.

The first engineering run and ten-scene run are stored under [wm-precision-20261117](runs/wm-precision-20261117/). The full run uses a controlled same-state target-swap setup and measures closure timing from the actual start of the close phase. See the [full-run video index](runs/wm-precision-20261117/full/videos/index.json) and [target-swap video index](runs/wm-precision-20261117/full/videos/target-swap-index.json).

The ten-scene development run completed all 20 layouts and 216 exact replays. The probe fit used 32 disjoint nominal scenes. On jitter states visited by the frozen policy, median target-center error was 208.9 mm for the global-latent probe and 163.3 mm for the spatial-token probe across 29 uniquely identifiable target snapshots. The global-latent probe's direction accuracy ranged from 45.3% to 64.1% across the four requested translation magnitudes. Both probes used 192-dimensional linear readouts. The spatial features came from a 4×4 token grid per view compressed using training-only PCA.

At 16 blocks, sampled policy candidates included a stable grasp at 115/214 scored starts. Both the true-future and predicted-future rankings selected one at 114/115 covered starts. Only 5/214 starts contained both successful and unsuccessful policy candidates. The teacher library covered 151/214 starts and gave the predictor more opportunities to distinguish outcomes. Target-swap trials supplied two valid directed teacher grasps for 18/20 starts, and both ranking methods selected the correct grasp for both goals in all 18. The policy library supplied both grasps at 0/20 starts. Candidate availability was the clearest P2 bottleneck on this panel. The localization results give a separate reason to improve and retest object readouts.

[Measurements](runs/wm-precision-20261117/full/results-10.json) · [Displacement figure](runs/wm-precision-20261117/full/displacement-10.png) · [Ranking figure](runs/wm-precision-20261117/full/candidate-ranking-10.png) · [Replay and timing verification](runs/wm-precision-20261117/full/verification.json) · [Scene split audit](runs/wm-precision-20261117/full/seed-audit.json)

## Training SMWM dynamics on varied initial scenes

From the workspace root, run the following on the host GPU. The generator defaults to the local Sharpa hand assets and accepts an alternative directory via `--hand-assets`.

```bash
PY=planner_ws/.venv/bin/python
GEN=training_ws/gen
OUT=$GEN/runs/my-layout-smwm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" "$GEN/generate_wm_data.py" --out "$OUT/data" --seed-start 8200000 \
  --train-scenes 60 --val-scenes 15 --test-scenes 30 --controls 1795
"$PY" "$GEN/train_layout_smwm.py" --data "$OUT/data" --out "$OUT/fit" --steps 500
```

Generation cycles through nominal, jitter, cluster, one-sided and free layouts, with 2, 3 and 4 physical objects per layout. Use multiples of 15 scenes per split for equal coverage. Each trajectory uses its own base seed and the release's scene-level split function. The bundled evaluation panels and release development seed range are excluded. Each episode stores RGB at reset and after every five controls. The 125 values in action block `k` are the five executed 25-D controls from frame `k` to frame `k+1`. Failed manipulations are retained. The manifest records the realized scene, original slots, reset hash and trajectory checksum. Repeating the generation command verifies and reuses completed episodes.

Training starts from Kai's vision-only SMWM. It caches the frozen visual embeddings, retains the checkpoint's action normalization and fits the action encoder, temporal predictor and prediction head on two-block open-loop rollouts. It samples training scenes uniformly and then samples windows within each scene. Frozen visual features give both models identical targets and limit this experiment to dynamics adaptation.

Checkpoint selection uses the final-horizon validation MSE, including the released checkpoint as step zero. Test scoring uses every complete window and weights scenes equally. `fit/model.pt` loads through Kai's `assignment.training.training.jepa.load_model`. If another step wins, `last.pt` retains the final iterate. `results.json` records per-scene errors for the original and selected model plus a baseline that repeats the last observed latent. Each error vector covers forecast horizons of one through four blocks by default (0.5 through 2 seconds). These measurements evaluate latent forecasting on scripted trajectories. Closed-loop stacking requires a separate policy or planner evaluation.

The [completed 500-step run](runs/smwm-layout-v2/fit/results.json) used the shorter pilot setting `--controls 400` with 60 training, 15 validation and 30 test scenes. Validation selected step 500. On the 30 test scenes, mean two-second latent MSE fell from 0.004578 for the released model to 0.002651 for the adapted model. The last-frame baseline scored 0.060829. The adapted model improved on 29 scenes and on average in each layout family. Each count/layout combination had two test scenes. All trajectories cover the first 400 controls of a scripted rollout. The [generation manifest](runs/smwm-layout-v2/data/manifest.json) records all 105 scenes.


### Full-episode reevaluation

The full collection uses Kai's 1,795-control budget (179.5 seconds) and samples both camera views every five controls. Episodes stop on ten consecutive hands-free controls at the required tower count, scripted-controller exhaustion, simulator termination, or the horizon. Each episode records the actual control count, the number retained in complete five-control blocks, the final tower count and the stop reason. Shorter completed and failed episodes stay in the dataset.

To score the **existing 40-second pilot checkpoint** on the longer validation trajectories and export the individual clips and synchronized overview, run from the workspace root:

```bash
GEN=training_ws/gen
planner_ws/.venv/bin/python "$GEN/evaluate_layout_videos.py" \
  --data "$GEN/runs/smwm-layout-full/data" \
  --model "$GEN/runs/smwm-layout-v2/fit/model.pt" \
  --out "$GEN/runs/smwm-layout-full/validation-videos"
```

The metrics average each scene's latent MSE over windows and then weight all scenes equally. For the late score, the full three-frame input context starts at or after 40 seconds. Videos show the scripted controller in the simulator. In the overview, each tile holds its last recorded image once that episode ends.

### Diverse-scene ACT-JEPA pilot

The pilot warm-starts all 176 state-dict entries from the released 100K ACT-JEPA checkpoint, including the visual/action branch, latent predictor, and tower-count head. A new AdamW optimizer trains on 60 full-length scripted scenes, with the checkpoint selected on 15 separate validation scenes. Reproduce it from the workspace root with a fresh output directory.

```bash
GEN=training_ws/gen
PY=planner_ws/.venv/bin/python
OUT=$GEN/runs/my-act-jepa-pilot
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" "$GEN/prepare_act_jepa_labels.py" --out "$OUT/labels"
"$PY" "$GEN/finetune_act_jepa.py" --labels "$OUT/labels" --out "$OUT/fit"
"$PY" "$GEN/test_act_jepa_candidates.py" --checkpoint "$OUT/fit/policy.pt" --out "$OUT/eval"
```

The adapter replays saved controls for tower-count and per-object labels and encodes future images with Kai's frozen shared SMWM. Object labels use the original four slots, with missing slots mapped to zero in normalized auxiliary-target space. The scripted collector executed its clean teacher actions without added action noise. The pilot uses the released normalization and joint losses, 600 updates, batch 32, peak learning rate 2e-5 and EMA 0.99. Selection uses the lowest joint loss over ten fixed validation batches, evaluated every 100 updates including the starting checkpoint. `fit/policy.pt` contains the selected EMA weights. Pass it as `--init` to warm-start a later run with a fresh optimizer.

Evaluation uses the same five held-out scene seeds as the SMWM planner pilot. The direct policy executes one zero-noise block. The experimental count planner proposes 16 eight-second chunks and executes the first five controls of the chosen chunk. Candidate zero uses zero noise, and another candidate must improve predicted endpoint count by more than 0.05 to override it. The probe replays the exact candidate bank at controls 0, 50, 100, 250, and 800 reached during planning. It records new stable grasps of initially unstacked and unheld objects and tower-count gains. Per-mode videos contain the two live simulator views. Test scenes use familiar layout families with unseen seeds.
