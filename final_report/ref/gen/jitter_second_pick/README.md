# Jitter second-pick diagnostic

This experiment asks whether an intervention during one descent helps the frozen released Kai SMWM-FM policy pick and place a second box. The first 12 jitter scenes from the diverse-inventory development panel are selected in panel order. These are the same scene IDs as the earlier 10k-checkpoint handoff probe. This run uses the original released checkpoint.

The scripted teacher places the first box. At a five-control boundary, the evaluator hands off once the teacher has advanced to its second object and the first box has stood hands-free for at least ten consecutive controls. Each arm replays the exact teacher commands from reset. Full MuJoCo integration state and actuator targets are checked against the original handoff. Branch comparisons also require identical handoff frames, executed-action histories, and first-descent states and policy commands. The parent uses three frames, its executed-action history, ten Euler steps, and zero sampling noise. The observation and policy clock continue through the handoff.

## Intervention

Kai emits joint commands. The evaluator infers the approached slot at the first five-control boundary with a net downward wrist command, a reference grasp point within 95 mm of the nearest **original** source position, and a reference height of at most 160 mm. This proxy can identify an emptied slot. A failure to reach any slot is retained in the denominator.

- **Parent** executes Kai's commands.
- **Reach** keeps the inferred slot and corrects wrist XY toward that box's live, calibrated grasp point. It leaves an emptied source alone. Corrections are capped at 10 mm per control before actuator clipping.
- **Reach and grasp** adds width-calibrated finger targets from the released grasp table. It holds the fingers open until wrist XY error is below 7 mm and absolute Z error below 8 mm, then ramps closure over 15 controls. All three arms execute Kai's vertical commands.
- **Teacher target with reach** runs only when a slot is identified and differs from the teacher's next object. It uses the same XY correction as Reach with the teacher's target. Compare these two branches on exactly the mismatched scenes. This tests late redirection at descent. Global pick-order planning would require an earlier commitment.

Corrections end at the first stable target lift, a 50 mm wrist ascent from its lowest point since the trigger, or 120 controls after the trigger. Only the first qualifying approach is eligible. Kai continues acting throughout the remaining 450-control post-handoff window. Simulator poses, box widths and teacher roles are diagnostic inputs. The correction reads geometry at every control (10 Hz). Kai receives images at five-control boundaries (2 Hz). The extra frames recorded for the videos never enter the policy's context. A camera-based replication should compare against an oracle restricted to the same observation cadence.

## Measurements

Each seed JSON records parent/teacher slot IDs, trigger times, paired hashes, command changes and outcomes. The commanded closure proxy is a sustained rise of 0.10 along the calibrated open-to-closed direction for three controls. XY error is measured just before the first qualifying control. A stable lift requires five consecutive controls of hand contact, clearance above 5 mm and no supporting contact. Carry requires five consecutive lifted controls with box-center height of at least 177 mm. A stable second placement requires the same additional box and the first box to belong to the same supported tower, with no hand contact for ten consecutive controls. The first-attempt lift metric uses the first 120 controls after the trigger. Other outcomes span the full window and can include later attempts.

## Twelve-scene development result

The released policy made 2 stable second placements in 12 scenes. Correcting wrist XY on the inferred source slot increased that to 7/12, adding five placements and preserving both baseline successes. Adding width-specific finger targets and alignment-gated closure gave 5/12. Relative to XY alone, it gained one scene and lost three. The corresponding stable target-lift counts were 4, 8 and 8. Carry-height counts were 3, 6 and 7. The carry condition imposes a height threshold which is unnecessary for a lower successful placement.

Of the 12 scenes, ten triggered a descent and two never entered the correction region. Eight descents matched the teacher's target. Of the two mismatches, the parent approached an empty start position in scene 413000091. Redirecting its wrist to the teacher's box yielded a stable second placement there. Redirection failed on the other mismatch. Seven scenes had an occupied inferred slot and a measurable closure in both the parent and XY branches. In those seven paired scenes, median XY error at closure fell from 41.2 mm to 3.3 mm.

The correction uses simulator geometry. This run measures the opportunity for visual feedback on teacher-initialized second pickups. RGB-based correction and autonomous full towers require separate evaluations. Policy inference used the host RTX 5090 and EGL camera frames were software-rendered.

## Reproduce

From the workspace root, use the host CUDA environment. The run can resume from completed seed files when the protocol and code hashes match.

```bash
env MUJOCO_GL=egl OMP_NUM_THREADS=1 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  planner_ws/.venv/bin/python training_ws/gen/jitter_second_pick/evaluate.py \
  --out training_ws/gen/jitter_second_pick/runs/reproduction
```

The recorded run is in `runs/release-dev12-video/`. Each scene MP4 plays at real simulation speed (10 frames per second) and shows all evaluated branches at the same post-handoff control. Each branch has a front camera on the left and a side camera on the right. Slot numbers in the overlay are one-based. JSON slot IDs are zero-based. The lift, carry and placement indicators record milestones reached during that branch.

## Training-free SMWM-guided wrist correction

The executable [smwm_guided.py](smwm_guided.py) compares three frozen-controller conditions on the same 12 teacher-initialized jitter starts. Kai supplies each five-control block. The alternatives add a 10 mm total horizontal wrist command at one of eight evenly spaced angles, subject to clipping. Candidate zero is Kai's unchanged block. Fingers and vertical commands come from Kai for every candidate. In the random condition a scene-seeded uniform draw picks from all nine candidates at each eligible decision.

At each decision, the frozen SMWM encodes the last three camera observations and forecasts the **next** visual latent for every candidate using the last two executed action blocks as context. The visual reference comes from successful nominal **training** episodes. For each episode, the bank stores four views leading up to the second grasp and the view at the first close block. For the five distinct episodes with the closest pre-close representation to the current view, take the average change from their matched views to their close views. Add that change to the current representation. The planner selects the forecast with the lowest mean squared distance to this reference. A match in this representation is a proxy for good alignment. No parameters are fitted.

After the teacher handoff, only RGB and the controller's own commands enter action selection. The gate uses commanded Z travel relative to handoff. It starts when a downward command would put the wrist at least 20 mm below its recent peak. It allows correction on level or descending blocks until an ascent exceeding 20 mm or 120 controls after onset. It excludes blocks commanding more than 1 mm of upward travel. Every selected block executes for five controls before a new image arrives. The earlier simulator-geometry intervention used a different gate, a 10 Hz correction and a different range of motion.

The initial-decision audit ranks the candidates before using simulator state. At the first guided decision, it executes each candidate from the same snapshot, saves its actual endpoint image and measures the XY miss at the approached source. The original state is restored before executing the selected block. Physical alignment comparisons use starts within 95 mm of an occupied source slot. The planner never receives the slot identity, true XY, or the counterfactual images.

[Run settings and seeds](runs/frozen-smwm-dev12/protocol.json) · [Aggregate results](runs/frozen-smwm-dev12/summary.json) · [Synchronized two-view videos](runs/frozen-smwm-dev12/videos/). The `stable_seconds` field in the aggregate JSON counts stable second **placements** over scenes. Each video frame corresponds to one policy observation at 2 Hz and plays at simulation speed.

```bash
env MUJOCO_GL=egl OMP_NUM_THREADS=1 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  planner_ws/.venv/bin/python training_ws/gen/jitter_second_pick/smwm_guided.py \
  --out training_ws/gen/jitter_second_pick/runs/frozen-smwm-reproduction
```

Across 12 matched starts, Kai, random nudges, and SMWM-guided nudges made **2, 2, and 1 stable second placements**, respectively. SMWM preserved one parent success and lost the other. Stable lifts of any additional object occurred on 4, 2 and 3 scenes. The reference bank contained 2,456 successful nominal training episodes.

Eleven scenes triggered an audit. Nine began near an occupied slot. SMWM selected the same positive-X, negative-Y diagonal for eight of those nine first decisions. Replaying the selected actions reduced mean endpoint wrist-to-box XY miss from 38.6 mm to 38.0 mm, with four individual improvements. The best action in each identical nine-candidate bank averaged 28.9 mm. Selecting by the same visual-goal cost applied to the *actual* future images averaged 35.6 mm. Thus the visual-goal score also leaves alignment errors with perfect access to the next image. These observations cover one half-second decision per audited scene. The 12 placement outcomes cover the whole 450-control period following the first placement.
