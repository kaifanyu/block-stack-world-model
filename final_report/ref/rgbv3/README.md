# RGB v3 on the class benchmark and additional scenes

[Official JSON reports](validation/) · [Summary and paired comparisons](summary.json) · [OOD episodes](stress/results.json) · [Video of the stress tests](stress/comparison.mp4) · [Policy description](../rgb3/README.md)

## Watch and share

[Interactive report](https://normanisfine.github.io/wm_project_share/rgb3.html) · [Offline report](to_share/index.html) · [Share ZIP](RGB-v3-share.zip) · [Results image](to_share/RGB-v3-results.png) · [Overview](to_share/RGB-v3-ood-overview.mp4)

The [layout demos](to_share/condition_videos/layout_only/) and [harder scenes](to_share/condition_videos/harder_scenes/) show the same base seed, 6200730. All 16 matched their original metrics. The final four demos are additional tests outside the main averages. Individual videos play at 4× and the overview plays at 8×. The video overlays use evaluator counts after recording. Added frames for smooth playback were never sent to the controller.

The complete [local archive](rollouts/videos/) contains 480 new replays, 30 per condition. All success flags matched. Camouflage scene 6200864 differed in timing and grasp duration. Camouflage scene 6201029 peaked at three in replay and four in evaluation, with both attempts incomplete. The graphic and scores use the original evaluation.

To regenerate the package from this workspace, run the following from `agent_ws` with the same environment and Python interpreter as in [the reproduction instructions](reproduce.md). Recording needs host EGL rendering. The video and chart tools use FFmpeg and Lato fonts.

```bash
"$PY" -m stage5.record_ood
"$PY" -m stage5.share_videos highlights gallery verify
"$PY" -m stage5.policy_views
"$PY" stage5/figures/gen_fig_results.py
python3 ../dashboard/build_rgb3.py
```

## Protocol

The [RGB input audit](rgb_audit.md) reproduced all 300 distinct validation scenes in a separate controller process without sending an episode seed. All 83,959 action blocks matched the in-process reference during replay.

The [course instructions](../../final_report/ref/requirements.txt) and [report protocol](../../final_report/sections/protocol.tex) specify Stage 5 on 300 validation scenes with policy seeds 0, 2 and 3. The benchmark selects the first 300 `val` IDs starting at 100000. This gave IDs from 100035 through 103240. There are 900 rollouts and 300 distinct scenes. The course's separately announced held-out competition is outside this evaluation.

The primary score is **mean_max_placed**. For each episode, take the largest connected goal-zone tower count during control. Average the episode peaks within each seed, then average the three seed scores. Full-tower success requires four supported boxes without hand contact for ten consecutive ticks. The class evaluator stops on success or at 1,795 controls. Earlier v3 experiments used a different terminal height and withdrawal check, so their success rates are reported separately.

### Inputs and action timing

The [launcher](official.py) replaces only the Stage 5 agent factory. The [evaluation source](../../ori_code/cis6280-final-project/assignment/training/planning/evaluate.py) was checked byte for byte against the copy in the report. The checkpoint, controller and stereo fitting code match the [prior v3 manifest](../experiments/paired-v3/manifest.json). No retraining or threshold changes were made for this evaluation.

The [adapter](agent.py) splits each 128 × 256 RGB image into front and side views. It returns five 25-dimensional controls at a time. Motion segments that use only command history can share a block. At an observation boundary, any remaining slots hold the actuator targets with zero increments until the next legal frame. If the policy finishes early it holds until the evaluator stops. The adapter ignores the episode seed and uses no simulator state. This is a learned visual segmenter followed by a scripted controller, with fixed camera and grasp calibration. [Training](../rgb3/synthetic.py) used additional synthetic images with simulator-generated labels offline. The course treats policy replacement as Training track.

## Class validation

[ZIP of the three original JSON files](validation-300x3.zip) · [Combined CSV of the 900 class episodes](validation-300x3.csv)

The ZIP preserves the evaluator outputs byte for byte. The CSV lists selected metrics sorted by sampling seed and scene ID. Both downloads exclude the extra OOD trials.

| Sampling seed | Episodes | Mean peak boxes | Full tower | Mean final count |
| --- | ---: | ---: | ---: | ---: |
| [0](validation/rgb3.segment.df.default.val-t4.seed100000-n300-h1795.json) | 300 | 3.960 | 295/300 | 3.950 |
| [2](validation/rgb3.segment.df.default.val-t4.seed100000-n300-h1795.sample2.json) | 300 | 3.960 | 295/300 | 3.950 |
| [3](validation/rgb3.segment.df.default.val-t4.seed100000-n300-h1795.sample3.json) | 300 | 3.960 | 295/300 | 3.950 |
| **All** | **900** | **3.960** | **885/900 (98.33%)** | **3.950** |

Each seed was executed in full. All recorded fields except timing matched for each of the 300 scenes. In each pass, 295 scenes peaked at four, three peaked at two and two peaked at one.

| Reference on the class benchmark | Mean peak boxes | Full tower |
| --- | ---: | ---: |
| Supplied policy | 1.27 | — |
| Supplied planner | 1.41 | — |
| RS-IMLE with distillation | 3.810 | 82.1% |
| RGB FM | 3.750 | 76.4% |
| SMWM FM | 3.719 | 72.4% |
| ACT-JEPA-style | 3.834 | 78.1% |
| TD-MPC2-style | 3.743 | 73.2% |
| **RGB v3** | **3.960** | **98.3%** |

The [course baselines](../../final_report/sections/protocol.tex) are supplied scores. The five other results come from the [existing report](../../final_report/ref/official_results.json). We verified the 15 source JSON hashes and identical scene IDs. Compared with ACT-JEPA, v3 gained 0.126 peak boxes with a paired bootstrap 95% interval of +0.064 to +0.188. Compared with RS-IMLE, full-tower success increased by 16.2 percentage points with an interval of +11.7 to +21.0 points. The [analysis](checks.py) averages within scenes before resampling 300 scene groups 10,000 times with seed 412. These are validation comparisons between different methods and training data.

### Timing

V3 averaged **0.318 agent seconds per episode** and **1.135 ms per five-control block** across 251,877 calls. The evaluator rounds agent time to 0.1 s per episode. This measures the agent step and excludes simulator rendering, physics and setup. The validation run used 16 workers on an RTX 5090 with CPU inference for the small network and EGL rendering. The earlier report used six workers for its visual policies, so its timings are not directly comparable.

In a [separate two-worker run](timing20/), v3 averaged 0.300 s over the same first 20 validation scenes and seed 0 as the [archived RTX 5090 planner run](../../planner_ws/outputs/baseline20-20261108-150811/goal/), which averaged 18.695 s. The subset ratio was **0.016×**. A full 900-episode planner timing was unavailable. The subset does not certify the course compute cap.

### What happened in the five failures

The [last camera pairs](diagnostics/last_observations.png) include the first success and all five distinct failures. Each diagnostic replay reproduced the original non-timing fields. All five failures began with a box estimated at 60 × 85 mm. In each, the controller failed to verify the tower visually after a release and then held its targets until timeout. That stop reason alone does not identify the initial cause.

| Scene video | Peak | Final | Last visual fit, threshold 0.40 |
| --- | ---: | ---: | ---: |
| [100768](diagnostics/100768.mp4) | 2 | 1 | [−0.674](diagnostics/100768.json) |
| [101414](diagnostics/101414.mp4) | 2 | 1 | [−0.389](diagnostics/101414.json) |
| [101492](diagnostics/101492.mp4) | 2 | 2 | [0.390](diagnostics/101492.json) |
| [102400](diagnostics/102400.mp4) | 1 | 0 | [0.394](diagnostics/102400.json) |
| [102404](diagnostics/102404.mp4) | 1 | 1 | [0.353](diagnostics/102404.json) |

For comparison, [100035](diagnostics/100035.mp4) reached four and met the class hold rule. Videos contain only the images available at observation times, sampled at 2 Hz.

## Additional OOD tests

[Independent RGB-only audit](rgb_audit.md#out-of-distribution-replays) · [Audit summary](ood_audit/summary.json)

[Watch nine variations of one scene](stress/comparison.mp4) · [Inputs](stress/panel.json) · [Raw results](stress/results.json) · [Source recordings](stress/videos/)

![Nine matched views of the first free layout](stress/preview.png)

[Scene generation](panel.py) uses 30 new base seeds at indices 70–99 of the [generalization panel](../../training_ws/gen/panels/test.json). The earlier v3 evaluation used indices 30–69. Each base contributes four physical layouts and eight stress variants using the same free-layout XY centers. Two additional conditions have two or three physical boxes with the target adjusted accordingly. Each condition runs once per scene with sample seed 0 because the controller is deterministic. These 420 trials are separate from validation. The [stress runner](stress.py) changes the environment factory while retaining the Stage 5 episode loop, metric and v3 adapter.

- **Camouflage** gives the four boxes the same surface color as the table.
- **Patterns** put wavy textures on the boxes and a high-contrast checkerboard on the table.
- **Side lighting** moves the light sideways and reduces frontal illumination.
- **Rotation** samples signed yaw angles with magnitudes from 8° to 42°. New sizes use widths of 45 or 65 mm and heights of 47, 70 or 98 mm. Mass varies with volume. Both conditions use geometric rejection to avoid initial overlaps or table overhang. Scene admission does not depend on policy outcomes.
- **Physics** increases object masses by 35% and reduces sliding friction in object contact pairs by 25%.
- **Camera shift** translates each camera 12 mm in an independent random direction while the policy keeps its original calibration.
- **Combined** uses patterns, side lighting and yaw magnitudes of 3° to 14°.

| Condition | Mean peak boxes | Success |
| --- | ---: | ---: |
| Jitter | 3.933 | 29/30 |
| Cluster | 3.933 | 28/30 |
| One-sided | 3.667 | 23/30 |
| Free | 3.833 | 26/30 |
| **Layout subtotal** | **3.842** | **106/120** |
| Camouflage | 3.433 | 16/30 |
| Patterns on both table and boxes | 1.200 | 1/30 |
| Side lighting | 3.633 | 25/30 |
| Rotations | 2.567 | 9/30 |
| New dimensions | 3.667 | 19/30 |
| Heavier boxes and less friction | 3.800 | 26/30 |
| Camera shift | 3.133 | 14/30 |
| Combined changes | 0.867 | 0/30 |
| **Stress subtotal** | **2.788** | **110/240** |
| **All four-box conditions** | **3.139** | **216/360** |
| Two-box free layouts | 1.967 of 2 | 29/30 |
| Three-box free layouts | 2.933 of 3 | 28/30 |

Rotating boxes lowered the mean peak by 1.267 relative to the matched free layout. The 95% paired bootstrap interval for the change was −1.733 to −0.833. A 12 mm camera shift lowered it by 0.700 with an interval of −1.100 to −0.333. Increased mass and lower friction together had a much smaller effect on mean peak in this sample. There are 30 independent base groups, with repeated variants on each. The average across conditions depends on the chosen mix of difficulty.

### Follow-up on the patterned table

Seeing poor results with patterns on both surfaces prompted [60 additional trials](texture_check/results.json). The same 30 free layouts, object poses, physical properties and v3 code were used. Only the rendered surfaces changed. This is an exploratory comparison and reuses the free and patterns rows above as controls.

| Box pattern | Table pattern | Mean peak boxes | Success |
| --- | --- | ---: | ---: |
| Original | Plain | 3.833 | 26/30 |
| [Waves](texture_check/videos/boxes_only-6200730.mp4) | Plain | 3.900 | 25/30 |
| Original | [Checkerboard](texture_check/videos/table_only-6200730.mp4) | 1.267 | 2/30 |
| Waves | Checkerboard | 1.200 | 1/30 |

**The checkerboard was the largest isolated difficulty in these trials.** With only the table changed, the mean peak fell by 2.567 boxes. The paired 95% interval for the change was −2.867 to −2.200. Box patterns alone had little impact on the mean. The experiment isolates the effect of this background on the full system. It does not establish which perception or manipulation step caused the failure. These layouts have now been inspected and should be treated as development data for any subsequent changes.

A [separate diagnostic replay](trace_background.py) recorded [the controller's decisions](background_trace.json) on the same 30 plain and 30 checkerboard scenes. All non-timing outcomes matched. In 26 checkerboard trials, the controller stopped issuing movements at the first visual placement check. In 25 of these the evaluator had counted one box. The median first fit was −0.179 with the checkerboard and 0.932 with the plain table. All plain-table trials passed the first check. The controller stops when the fit is below 0.40. The fit measures silhouette agreement, not a probability. A counted box alone does not establish a safe base for the next placement.

## Files and reruns

[Reproduction instructions](reproduce.md) · [Scores by condition](scores.csv) · [1,380 episode rows](episodes.csv) · [Official and stress summary](summary.json) · [Texture follow-up](texture_check/summary.json)

The CSV separates the 900 class episodes, 420 additional tests and 60 follow-up episodes. It excludes diagnostics and timing repeats. No aggregate combines these different protocols.
