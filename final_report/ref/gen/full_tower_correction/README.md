# Autonomous four-box towers with visual pickup correction

Three policies start from four loose boxes: the released Kai SMWM-FM policy, Kai with an RGB wrist corrector, and Kai with a wrist corrector trained on frozen SMWM patch features. Each policy executes its own actions from the first control. The primary endpoint is a supported four-box tower held without hand contact for ten consecutive controls within the 1,795-control horizon. Stable one-, two-, and three-box towers and nominal retention are secondary endpoints.

## Full-tower results

Over 100 fresh jitter starts, frozen Kai completed 0 four-box towers, RGB correction completed 2, and frozen SMWM features completed 4. SMWM completed both RGB successes and two additional scenes. Across the paired nominal layouts, full-tower counts were 23, 32 and 25 respectively. All 600 rollouts completed and the 200 synchronized three-arm videos passed full-stream decoding. [Scores and paired intervals](runs/nominal-all-stages-v1/evaluation/summary.json) · [Video and reset verification](runs/nominal-all-stages-v1/evaluation/verified.json)

On jitter the numbers of episodes holding at least one, two, three and four boxes were **30, 5, 0, 0** for Kai, **53, 20, 8, 2** for RGB, and **50, 12, 6, 4** for frozen SMWM features. RGB reached the third box more often. SMWM completed more four-box towers on this panel. Only two paired full-tower outcomes distinguish the correction heads, and the comparison uses one training initialization. The paired bootstrap 95% interval for the SMWM-minus-RGB full-tower difference spans 0 to 5 percentage points.

On jitter seed 637250117, Kai and RGB both held two boxes. SMWM held all four at control 1,468. On seed 637250380, Kai held two and both correction heads completed the tower. [Only SMWM completes](runs/nominal-all-stages-v1/evaluation/videos/jitter/637250117.mp4) · [Both correctors complete](runs/nominal-all-stages-v1/evaluation/videos/jitter/637250380.mp4) · [All jitter films](runs/nominal-all-stages-v1/evaluation/videos/jitter/) · [All nominal films](runs/nominal-all-stages-v1/evaluation/videos/nominal/)

## Training

The two correctors start with newly initialized heads. Training uses the existing 2,500 nominal demonstrations, including incomplete trajectories. The validation set contains 50 other nominal demonstrations. Training uses 127,494 distinct frames, sampled across approach, descent, closure, lift, transport, lowering and release. Validation uses 2,555 frames. Each update draws 16 examples from each pickup stage. Both arms use the same sampled indices, camera translations, optimizer schedule, and 24,000 updates at batch size 64. Each model therefore receives 1,536,000 frame presentations, equivalent to 12.05 passes over the sampled training set. The SMWM image encoder stays frozen. No supplemental wrist recordings or jitter examples enter fitting or checkpoint selection.

The readout predicts the wrist grasp point and remaining source positions in both cameras. Source occupancy is assessed independently at each of the four calibrated source neighborhoods. The nominal validation score gives the four stages equal weight and includes a penalty for occupancy error. Validation runs every 1,000 updates. The selected mean wrist-offset errors were 3.27 mm for RGB at update 24,000 and 4.57 mm for frozen SMWM features at update 18,000, across 1,126 qualifying nominal approach frames. The nominal checkpoint selection and threshold are preserved in [RGB training history](runs/nominal-all-stages-v1/rgb-history.json) and [SMWM training history](runs/nominal-all-stages-v1/smwm-history.json).

## Control and evaluation

At every five-control boundary, the corrector estimates hand and source positions from the front and side RGB views. It refreshes a source estimate when the hand is clear of that neighborhood. During a commanded descent of at least 20 mm it selects the nearest estimated occupied source within 95 mm. It replaces only the two horizontal wrist components during that pickup, releasing control on ascent, departure or timeout and rearming for another pickup. Kai supplies the source approach, grasp, carry, placement, release and timing. A policy which never approaches an occupied source can still fail without activating the corrector. The visual heads use two fixed calibrated cameras and known neighborhoods for the four source slots.

The frozen test panel has 100 new base seeds. Each supplies one nominal scene and one jittered scene with matched inventory and appearance. The three policies run on every reset. Initial state and RGB hashes must agree across arms. The primary comparison counts whole episodes, including cases where Kai fails before the first pickup. Intervals resample paired scene IDs within layout. One training initialization per model is evaluated.

The raw films contain both camera feeds at each five-control policy observation, covering the whole episode. Three-arm comparisons play at 3× simulation speed. After an arm terminates, its last image stays visible while the others finish. The counter shows the current supported count. The full-tower label requires the ten-control hold.

## Reproduction

Run from the workspace root in the project GPU environment. Set `MUJOCO_GL=egl`, `OMP_NUM_THREADS=1`, `LP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` and `MKL_NUM_THREADS=1` for rollouts.

```sh
planner_ws/.venv/bin/python training_ws/gen/full_tower_correction/panel.py
planner_ws/.venv/bin/python training_ws/gen/full_tower_correction/fit_correction.py
planner_ws/.venv/bin/python training_ws/gen/full_tower_correction/evaluate_towers.py parent
planner_ws/.venv/bin/python training_ws/gen/full_tower_correction/evaluate_towers.py rgb
planner_ws/.venv/bin/python training_ws/gen/full_tower_correction/evaluate_towers.py smwm
planner_ws/.venv/bin/python training_ws/gen/full_tower_correction/results.py
```

[Run and checkpoints](runs/nominal-all-stages-v1/) · [Fresh paired scenes](runs/nominal-all-stages-v1/fresh-test.json)
