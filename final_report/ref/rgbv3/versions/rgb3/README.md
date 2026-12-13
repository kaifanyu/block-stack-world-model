# RGB stacking v3

[Watch four appearances side by side](../experiments/four-looks.mp4) · [Inspect the scores](../experiments/comparison.json) · [Run the controller](evaluate.py) · [Download the weights](segment.pt)

With the same box positions, dimensions and physical properties, changing just the box colors or patterns gave **89/100** stable four-box stacks for v3 and **4/100** for [v2.1](../rgb2/README.md). These are five appearances of 20 base scenes. The 38-second video shows one separate development layout at 4× speed. All four runs are automatic.

![Four stacks at the end of verification](../experiments/verified.png)

## Run it

Use the existing Linux workspace and [host GPU access for EGL](../../.cursor/rules/host-gpu.mdc). The included 1 MB model is ready to run. FFmpeg and DejaVu fonts are needed for videos. Choose a fresh output directory on each run.

```bash
cd /home/mj/wm_project/agent_ws
PY=../ori_code/cis6280-final-project/.venv/bin/python
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PY" -m rgb3.evaluate reproduce/palette v3 dev --families palette --index 0 --workers 1 --video
```

Open `reproduce/palette/palette-6200003-physical-n4-jitter/stack.mp4`. The [recorded version](../experiments/movie-0/palette-6200003-physical-n4-jitter/stack.mp4) shows both views. Other examples use [one color](../experiments/movie-1/identical-6200003-physical-n4-jitter/stack.mp4), [wavy patterns](../experiments/movie-2/waves-6200003-physical-n4-jitter/stack.mp4) and [combined changes](../experiments/movie-3/combined-6200003-physical-n4-jitter/stack.mp4).

## How v3 works

- **Perception is learned.** A small [convolutional network](net.py) processes the two 128 × 128 RGB frames independently with shared weights. It estimates which pixels belong to source boxes, the top box on the tower and the payload in the hand. It also predicts source centers. Its inputs have no color labels or preset thresholds. The network can still use color contrast.
- **Geometry is fitted from pixels.** [Stereo matching](sight.py) pairs center estimates and fits upright square-footprint boxes to their silhouettes. The fit reduces the influence of overlapping neighbors. Widths can range from 46 to 64 mm and heights from 48 to 92 mm. Estimates close to the standard sizes snap to those dimensions.
- **Actions are scripted.** The [controller](controller.py) plans around neighboring boxes, selects one of three calibrated finger poses by estimated width and checks the lift and transport visually. It adjusts the payload over the stack and checks the top after release. Grip strength no longer depends on a color label.
- **Runtime sensing is RGB only.** The policy uses command history, fixed camera geometry, wrist limits, a known goal and grasp calibration. The original [runner](../run.py) executes up to 1,795 normalized 25-axis controls at 10 Hz. The policy gets frames after movement blocks. It has no access to the scene seed, object list, actual dimensions, material, contacts, measured joints, object poses, depth or simulator segmentation. Simulator labels were used offline for visual training and diagnostics. Simulator state is also used to initialize and score each run.

## Matched evaluation

The [panel generator](panel.py) takes 20 base seeds at indices 50–69 in the original [test panel](../../training_ws/gen/panels/test.json). It selects one layout per seed, cycling through jitter, cluster, one-sided and free. Each base scene is evaluated ten ways with both policies. The same underlying material still determines friction and density when a box is repainted. The [renderer](world.py) changes appearance before the first observation.

| Variant, 20 each | Full v2.1 | Full v3 | Mean peak v2.1 | Mean peak v3 |
| --- | ---: | ---: | ---: | ---: |
| Original appearance | 17 | 17 | 3.95 | 3.95 |
| Random individual colors | 0 | 18 | 0.85 | 4.00 |
| Green, yellow, white and black | 0 | 18 | 0.00 | 3.95 |
| All four the same random color | 4 | 18 | 1.10 | 4.00 |
| Random checker patterns | 0 | 18 | 0.40 | 4.00 |
| Wavy stripes absent from training | 0 | 17 | 0.55 | 3.85 |
| Random table, ground and sky | 12 | 17 | 2.85 | 3.90 |
| Dimmer or brighter lighting | 13 | 17 | 3.25 | 3.95 |
| New dimensions only | 17 | 15 | 3.90 | 3.95 |
| Checkers, background, lighting and dimensions | 0 | 17 | 0.20 | 3.90 |

**All nine changed variants** gave 46/180 full stacks for v2.1 and 155/180 for v3. The mean stable count rose from 1.422 to 3.872. There were 116 gains and 7 regressions. The **five box appearance variants** are a subset of those trials. Their 85 percentage point gain has a paired 95% bootstrap interval of +72 to +95 points, resampling 20 complete base scenes 10,000 times with seed 749. Repetitions on one layout are correlated. Seeds 6200606 and 6200686 accounted for 16 of 25 failures across the nine changed variants.

**Full** means a supported component with all four boxes at least 95% as tall as their combined nominal heights after automatic withdrawal and three seconds of verification. **Peak** is the largest connected tower count during control. Even four stable boxes can be too short, as in [this 245 mm stack](../experiments/paired-v3/identical-6200686-physical-n4-one-sided/summary.json), which needed 266 mm.

**Limits.** New dimensions were a modest change. Each side shrank by 1–2.5 mm and each height moved 3–8 mm toward the middle of the trained range. Size changes also affect mass. The two fewer successes on size-only scenes warrant more testing before using v3 for unfamiliar geometry. This benchmark covers simulated upright boxes with fixed cameras. The results do not establish arbitrary object recognition or hardware performance.

### Earlier layout benchmark

On the [earlier 100 scenes](../experiments/prior-v3/results.json) at base indices 30–49 with the original appearance, v3 completed 20/20 nominal stacks and 76/80 OOD stacks. [V2.1](../improve/final-v2/results.json) completed 20/20 and 77/80. On OOD layouts, v3 gained two successes and lost three. Mean peak fell from 3.9625 to 3.9125 boxes. Keep v2.1 available for the original palette.

## Reproduce results

The [v2.1 runs](../experiments/paired-v2/results.json) and [v3 runs](../experiments/paired-v3/results.json) have scene files, decision traces, images, control arrays and scores. Each evaluation also saves its source files and hashes. Run the following from the same shell. This uses Linux with Python 3.12 and fork-based workers.

```bash
"$PY" -m rgb3.evaluate reproduce/paired-v2 v2 test
"$PY" -m rgb3.evaluate reproduce/paired-v3 v3 test --workers 14
"$PY" -m rgb3.evaluate reproduce/prior-v3 v3 prior --workers 14
"$PY" -m rgb3.compare --root reproduce
```

The following checks use the archived experiments. The [comparison](compare.py) verifies scene equality, code and weight hashes, action limits, peaks and terminal score consistency. [Physics replay](../experiments/replay.txt) checks 40 action sequences covering both controllers and all ten conditions on two seeds. The [video checks](../experiments/video_checks.txt) require identical commands to the development runs and verify the decoded frame counts.

```bash
"$PY" -m rgb3.test_rgb -v
"$PY" -m rgb3.compare
"$PY" -m rgb3.replay
"$PY" -m rgb3.movie
```

## Visual training

[Offline synthesis](synthetic.py) generates independent scenes with varied colors, checker textures, lighting, backgrounds, poses, occlusion and grasps. The generator uses simulator segmentation at 256 px to supervise visible masks and projects centers for heat maps. Only the 128 px RGB image enters the network. Each shard uses a generator seeded by 83291 and its shard index. Training used shards 0–63 with 16,384 images and validation used shards 64–67 with 1,024 images. No evaluation panel files were used for training. Development scenes were used to tune geometric fitting and check behavior.

[Training](train.py) uses seed 8241, AdamW, batches of 64 and 18 epochs on an RTX 5090. See [dataset hashes and versions](../experiments/training/config.json), [validation log](../experiments/train.log) and [evaluation manifest](../experiments/paired-v3/manifest.json). The deployed weights match the last epoch. The runner evaluates the small network on CPU with one thread per worker and renders with GPU EGL. GPU retraining may vary across installations.

```bash
"$PY" -m rgb3.synthetic reproduce/images
"$PY" -m rgb3.train reproduce/images reproduce/training
```

Use `--resume` on the training command to continue from the last completed epoch. A fresh run produces `reproduce/training/net18.pt`. The evaluator loads `rgb3/segment.pt` by default. Preserve the shipped weights to verify the archived runs.
