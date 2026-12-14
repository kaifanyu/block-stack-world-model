# RGB stacking policy v2.1

[Watch v1 and v2.1 side by side](../improve/comparison.mp4) · [Watch both cameras](../improve/movie-v2/6200072-physical-n4-free/stack.mp4) · [Controller](controller.py) · [Perception](sight.py) · [Matched results](../improve/comparison.json)

The automatic controller finished **77 of 80 four-box stacks** on fresh out-of-distribution (OOD) layouts. The original [scripted controller](../policy.py) completed 30 on the same scenes. Both used paired 128 × 128 RGB images and the same simulator and control budget. Kai's trained policy and the [direct chat-operated demo](../README.md) are separate experiments.

The video shows a free-layout **development** scene, `6200072`. Two purple boxes overlap in one view. The original script ran out of time with two stable boxes. The updated version distinguished the two boxes and built a 279.9 mm tower in 133.2 simulated seconds. Playback is 4× and holds the last frame of the shorter run.

## Run a scene

Use the existing Linux environment, hand meshes and [host GPU for EGL](../../.cursor/rules/host-gpu.mdc). Video recording also needs FFmpeg and DejaVu fonts. Each run needs a new output name.

```bash
cd /home/mj/wm_project/agent_ws
PY=../ori_code/cis6280-final-project/.venv/bin/python
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" rgb2/evaluate.py --out reproduce/demo --layout free --start 4 --video
```

Open `reproduce/demo/6200072-physical-n4-free/stack.mp4`. Each episode also records the scene, final image, decision trace, actions, per-step counts and score. The [launcher](evaluate.py) selects `rgb2.controller.control` inside the evaluation process and saves a source snapshot beside the run. It reuses the original [runner](../run.py) and leaves v1 available. Use the default automatic mode for these comparisons.

## What the hand sees and does

The only live sensor inputs are the front and side RGB frames returned after each block of movements. The policy drives the wrist to a reference position and tracks its own commands. It outputs 25 normalized increments at 10 Hz, three for the wrist and 22 for the fingers. The runner accepts up to 1,795 commands before automatic withdrawal.

The policy assumes fixed camera calibration, the goal at (160, 0) mm, known box sizes and colors, actuator limits and the project's [grasp profiles](../../ori_code/cis6280-final-project/assets/sharpa-size-grasps.json). It receives no scene seed, object count, measured poses, joint readings, contacts, depth, simulator masks, rewards or scores. The runner uses scene data to reset and simulator state to score. Development diagnostics and [offline isolated grasp calibration](../improve/calibrate.py) used simulator measurements to tune constants.

1. **Find the boxes.** Fit upright box silhouettes to both views. Keep bright top faces, compensate for color-dependent edge bias and tighten purple or blue thresholds when a large part of the tabletop matches. Subtract a fitted silhouette and refit both objects when two boxes of the same color merge.
2. **Choose a grasp.** Account for taller neighbors and space for the palm. Prefer a broad, tall base when accessible. Shift the wrist 4 mm back for 60 mm boxes and compensate for their typical slip during transport.
3. **Check and place.** A single view can confirm a lift when the fingers block the other view. If both views lose the box after transport, retreat toward the source before opening and inspecting again. Use up to seven visual alignment checks while lowering, propagating the last estimate during occlusion. Inspect the support after release before continuing.

## Four-box evaluation

The final comparison uses base indices 30 through 49 of the [physical test panel](../../training_ws/gen/panels/test.json). These 20 base scenes were reserved for the final comparison in this iteration. Each has one nominal layout and four OOD variants. See the [v1 episodes](../improve/final-v1/results.json), [v2.1 episodes](../improve/final-v2/results.json) and [source and environment manifest](../improve/final-v2-source/manifest.json).

| Layout | Full v1 | Full v2.1 | Mean peak v1 | Mean peak v2.1 |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 10/20 | 20/20 | 3.10 | 4.00 |
| Jitter | 11/20 | 20/20 | 3.45 | 4.00 |
| Cluster | 5/20 | 20/20 | 2.50 | 4.00 |
| One-sided | 6/20 | 19/20 | 2.55 | 4.00 |
| Free | 8/20 | 18/20 | 2.80 | 3.85 |
| **OOD only** | **30/80** | **77/80** | **2.825** | **3.9625** |

**Peak** is the highest connected tower count during control. **Stable count** is the number scored after withdrawal and three seconds of verification. Its OOD mean rose from 2.5625 to 3.95. **Full** requires all boxes in one supported component and a stable height of at least 95% of their summed heights, or 266 mm for four boxes. The separate ten-tick full count without hand contact occurred in 32/80 and 78/80 OOD trials respectively. It does not guarantee a full final score.

The update recovered 48 OOD failures and lost one previous success. The net improvement was **58.75 percentage points**. A paired bootstrap over the 20 base scenes gave a 95% interval of +46.25 to +71.25 points. Mean peak improved by 1.1375 boxes with an interval of +0.80 to +1.4875. The [analysis](../improve/compare.py) resamples whole base scenes with all layout pairs together 10,000 times using seed 42. These results cover layout changes in this simulator. Performance under new cameras, materials or physical hardware remains untested.

### Three remaining failures

- [Free 6200315](../improve/final-v2/6200315-physical-n4-free/final.png) ended with three boxes when the policy found no further source.
- [One-sided 6200449](../improve/final-v2/6200449-physical-n4-one-sided/final.png) was the regression. All four counted, but the tower measured only 245 mm.
- [Free 6200505](../improve/final-v2/6200505-physical-n4-free/final.png) peaked at two. The controller could not verify placement and one box remained stable.

### Earlier scenes and tuning

These results are reported separately because earlier scenes informed development. For the first ten test base indices, each row covers 40 OOD layouts.

| Boxes | Full v1 | Full v2.1 | Mean peak v1 | Mean peak v2.1 |
| --- | ---: | ---: | ---: | ---: |
| [2](../improve/final-count-2/results.json) | 37/40 | 39/40 | 1.925 | 1.975 |
| [3](../improve/final-count-3/results.json) | 25/40 | 38/40 | 2.425 | 2.975 |
| [4](../improve/final-count-4/results.json) | 19/40 | 36/40 | 3.075 | 3.925 |

On 50 development layouts, full completions progressed from 23 with v1 to 27 after initial perception changes, 37 after edge fitting, 43 with grasp changes and 47 with planning changes. These were cumulative updates. On test indices 10 through 29 the intermediate controller completed 67/80 OOD stacks against 36/80 for v1. A purple tabletop confused detection across five variants of one base scene. That finding informed the final mask adjustment. The final evaluation used a new slice after that adjustment and the transport check.

## Reproduce and check

Use the shell setup above. The archived comparison used Linux with Python 3.12.3, MuJoCo 3.13.0, SciPy 1.18.1, NumPy 2.5.3 and Pillow 12.3.0. The multi-worker launcher relies on Linux fork behavior. Use one worker on systems with less GPU memory.

```bash
panel=(--panel test --start 30 --bases 20 --count 4 --layout nominal jitter cluster one-sided free --workers 10)
"$PY" run.py --out reproduce/v1 "${panel[@]}"
"$PY" rgb2/evaluate.py --out reproduce/v2 "${panel[@]}"
```

For the earlier panel use `--start 0 --bases 10` and select `--count 2`, `--count 3` or `--count 4`. Use a distinct output path each time. To compare the new runs from the commands above, run the following from the same directory.

```bash
"$PY" -c 'from improve.compare import compare, Path; compare(Path("reproduce/v1"), Path("reproduce/v2"), 4, 30, 20)'
```

The following commands test RGB behavior, audit the archived comparisons, replay a sample of saved actions in fresh physics and rebuild the comparison video from the two archived recordings.

```bash
"$PY" improve/test_rgb.py -v
"$PY" improve/compare.py
"$PY" improve/replay_check.py
bash improve/movie.sh
```

The [archive checks](../improve/checks.txt) cover scene matching, source hashes, action limits, peak counts and summary consistency. The [physics checks](../improve/replay_checks.txt) cover both policies on all three final failures and the first successful OOD scene for v2.1. They recompute each step's count, the first contact-free hold and the terminal score from the saved actions.
