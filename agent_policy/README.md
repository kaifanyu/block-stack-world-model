# RGBv3 block stacking

RGBv3 uses a trained vision network and a scripted controller to stack boxes with the Sharpa hand. It built a complete tower in **295 of 300 validation scenes**. It also completed **106 of 120 layout trials** and **110 of 240 harder four-box trials**.

## How the policy works

1. **Find the boxes.** The same [network](net.py) processes the front and side 128 × 128 RGB views separately. It predicts masks for boxes on the table, the top box on the tower and the box in the hand, plus a heat map of source box centers.
2. **Estimate position and size.** [Stereo fitting](sight.py) matches centers between the two views. It projects upright boxes into both images and adjusts their positions, widths and heights to fit the masks. Pixels obscured by neighboring boxes carry less weight.
3. **Choose and grasp.** The [controller](controller.py) favors accessible boxes and avoids repeating missed grasps. It selects a calibrated 50, 55 or 60 mm grasp by estimated width. After lifting and carrying, it checks whether the box is still visible. If the grasp appears to have failed, the hand backs away and looks again.
4. **Align and verify.** The hand lowers the box in small steps, correcting its position from fresh images. After release, it withdraws and checks the top of the tower. A silhouette fit below 0.40 stops further motion. Otherwise, the controller updates the target center and height for the next box.

The only live inputs are RGB images. The controller uses fixed camera calibration, a known goal, grasp profiles and a history of commanded movements. It receives no object poses, depth, contact readings, measured joint angles or simulator masks. Simulator labels supervise the network during offline training.

## Stage 5 results

**Mean peak** is the average of each episode's largest connected tower in the goal zone, in boxes. **Success** requires the full tower to stand without hand contact for 10 consecutive control ticks. Episodes end on success or after 1,795 controls. A tower can reach four briefly and still fail the hold.

| Four-box evaluation | Mean peak | Full towers | Success rate |
| --- | ---: | ---: | ---: |
| Validation, each sampling seed | 3.960 | 295/300 | 98.3% |
| Layout out of distribution (OOD) | 3.842 | 106/120 | 88.3% |
| Harder conditions | 2.788 | 110/240 | 45.8% |

The archived validation runs used the first 300 `val` scenes starting at seed 100000. Sampling seeds 0, 2 and 3 produced the same five failures, for 885 successes in 900 rollouts on **300 distinct scenes**. RGBv3 ignores the sampling seed. Three failed scenes peaked at two boxes and two peaked at one.

The additional tests used 30 separate base scenes, each run once per condition with sampling seed 0. The rows below share base scenes and are excluded from the validation score.

### Layout OOD

| Starting layout | Mean peak | Full towers | Success rate |
| --- | ---: | ---: | ---: |
| Jitter around the usual starting positions | 3.933 | 29/30 | 96.7% |
| Boxes clustered together | 3.933 | 28/30 | 93.3% |
| All boxes on one side | 3.667 | 23/30 | 76.7% |
| Free placement across the source area | 3.833 | 26/30 | 86.7% |

### Harder conditions

Each condition keeps the box centers from the free layouts above.

| Change from the free layout | Mean peak | Full towers | Success rate |
| --- | ---: | ---: | ---: |
| Boxes match the table color | 3.433 | 16/30 | 53.3% |
| Wavy boxes and checkerboard table | 1.200 | 1/30 | 3.3% |
| Side lighting | 3.633 | 25/30 | 83.3% |
| Box rotations of 8–42° | 2.567 | 9/30 | 30.0% |
| Unfamiliar widths and heights | 3.667 | 19/30 | 63.3% |
| 35% more mass and 25% less sliding friction | 3.800 | 26/30 | 86.7% |
| Cameras moved 12 mm without recalibration | 3.133 | 14/30 | 46.7% |
| Patterns, side lighting and 3–14° rotations | 0.867 | 0/30 | 0.0% |

The checkerboard table was particularly difficult. In separate follow-ups on the same layouts, RGBv3 succeeded **25/30** times with wavy boxes alone and **2/30** times with the checkerboard alone. Separate free-layout trials with smaller targets succeeded **29/30** times for two boxes and **28/30** for three.

These figures use the original Stage 5 reports. A later replay matched every success flag. One camouflage trial peaked at three instead of four, giving a replay mean of 2.783 for the harder conditions.

## Use the policy

Run Python from the directory containing `agent_policy/` with NumPy, SciPy and PyTorch installed. The package includes the trained [weights](segment.pt) and [grasp calibration](sharpa-size-grasps.json).

```python
import numpy as np
from agent_policy import RGBv3

agent = RGBv3()
agent.reset()  # Once per episode

# Repeat after executing each block. Each view is uint8 RGB, shape (128, 128, 3).
frame = np.concatenate([front_rgb, side_rgb], axis=1)
actions = agent.step(frame)  # Shape (5, 25)
```

Execute the five rows in order at 10 Hz. Each row contains three wrist and 22 finger increments normalized to [−1, 1]. The [adapter](agent.py) fills unused ticks with zero increments when the next movement requires a fresh image. The network runs on CPU.

## Train the vision network

Use the block-stack project environment with MuJoCo, the Sharpa assets, GPU EGL rendering and CUDA-enabled PyTorch. From a fresh repository checkout, run `bash scripts/setup.sh` and activate `.venv` first. The original run used Python 3.12, MuJoCo 3.13.0, PyTorch 2.14.0 and an RTX 5090.

```bash
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m agent_policy.synthetic outputs/rgbv3/images
python -m agent_policy.train outputs/rgbv3/images outputs/rgbv3/training
```

Use fresh output directories. The [generator](synthetic.py) varies colors, lighting, backgrounds, box poses and grasps. It renders 68 shards of 256 images. The first 64 provide 16,384 training images and the last four provide 1,024 validation images. These images are independent of the stacking evaluation scenes.

The [trainer](train.py) uses AdamW, batches of 64 and 18 epochs. To continue from the last completed epoch, append `--resume` to the training command. The final weights are `outputs/rgbv3/training/net18.pt`. Inference loads `agent_policy/segment.pt`, which contains the original epoch 18 weights. To try a new run, place its `net18.pt` at that path in a copy of the package and restart Python.
