# Final report

Start with [report_draft.pdf](report_draft.pdf), the current review copy of
*Learning Efficient Visual Policies for Four-Box Stacking* (Group 22).
Edit [main.tex](main.tex) and [sections/](sections/). Read [SKILL.md](SKILL.md)
for the writing workflow and [submission checklist](notes/submission_checklist.txt)
for unresolved submission items. The folder name does not imply submission approval.

## Current revision

The eight-page main report combines [Yifan’s revision](HANDOFF.md) with the
[RGBv3 experiments](notes/rgbv3_revision.txt). Both handoff notes describe their
original branches. See the [current checklist](notes/submission_checklist.txt)
for remaining submission items.

Table 1 and Appendix C compare six visual policies on 300 validation scenes with
three sampling seeds. The compute ratios for the five learned action policies
use the separate 30-scene planner comparison on an RTX 5070 Ti laptop GPU
in ref/compute_ratio/. RGBv3 has no matched ratio on that machine.

Experiment A covers three ranking comparisons. For RS-IMLE, Table 2 and
Appendix D report 3.824 mean boxes without ranking, 3.713 with random selection,
3.461 with the provided planner's subgoal rule and 3.699 with time-indexed
subgoals. These are reruns, distinct from 3.810 in Table 1. Section 6.1 and
Appendix E analyze the 157 failures of the unranked rerun. The reports and
failure breakdown are in ref/experiment_a_rsimle/. Experiment B retains the
[development comparisons](notes/experiment_b_revision.txt) in Appendix G.

Section 6.3 and Table 3 trace the original script through v2.1 and RGBv3.
Appendix L documents the training, CUDA evaluation and stress tests. Earlier
version comparisons used a different success criterion from Stage 5.

## Folder guide

- `main.tex`, `sections/`, `references.bib`: editable paper and bibliography.
- `report_draft.pdf`: checked-in review PDF; rebuild after paper edits.
- `figures/`: ready-to-use PDF/PNG/SVG figures, generation scripts, and provenance JSON.
  Figure 1 (`figures/method_overview.pdf`) is drawn in TikZ: sources in `figures/overview/` (`v2.tex` is the
  version used; `v1`, `v3`, `v4` are unused alternatives), task frames in `figures/assets/`. Rebuild with
  `pdflatex v2.tex` (or `tectonic v2.tex`) inside `figures/overview/` and copy the PDF to `figures/method_overview.pdf`.
- `ref/`: copied requirements, presentation, literature metadata, experiment summaries,
  evaluator source snapshots, and provenance manifests. `ref/wm_project_info.docx`
  contains the original project requirements.
- `scripts/`: validation aggregation, failure breakdown and RGBv3 CUDA evaluation.
- `notes/`: review/audit records and submission checklist. Historical notes can describe
  earlier drafts; `working_folder_history.txt` and `original_skill.md` are archived context.
- `planning/`: original preparation document (`.tex` and `.pdf`), not the current paper.
- `build/`: ignored LaTeX intermediates, generated locally.

## Build the paper

Install a LaTeX distribution with `pdflatex`, `bibtex`, and the packages named in
`main.tex` (including Latin Modern, microtype, xurl, and placeins), plus GNU Make.
From the repository root:

```sh
make -C final_report report
```

This uses the included figures and evidence; no GPU, model checkpoints, Python,
or raw experiment directories are required. The output replaces `report_draft.pdf`.
For the historical planning document, run `make -C final_report preparation`.

## Reproduce RGBv3 validation

Appendix L gives the command to run from the repository root with the project
dependencies and assets installed. The adapter in scripts/evaluate_rgbv3_cuda.py
loads agent_policy/segment.pt on CUDA for each worker. It returns the masks
to CPU for geometry and control before the agent timer stops. The packaged
policy's default remains unchanged. The original six-worker command, input
hashes, hardware record and three evaluator JSONs are in ref/rgbv3/cuda6/.
The older ref/rgbv3/validation/ files document the previous 16-worker run.
The additional OOD tests use that original implementation.

## Regenerate figures or aggregates

Python with Matplotlib and NumPy is needed for plots from included summaries:

```sh
make -C final_report figures PYTHON=python3
```

The two camera-frame figures additionally require Pillow, FFmpeg, and the original
videos/score files under `training_ws/gen/`. The aggregation helper uses NumPy, the included RGBv3 reports and the
original `evaluation_final/runs/val300-20261208-215140/` per-seed reports. These original
five-policy and video inputs are **not included** in this report snapshot. Point `REPORT_WORKSPACE` at
the directory containing `training_ws/` and `evaluation_final/`:

```sh
make -C final_report video-figures REPORT_WORKSPACE=/path/to/workspace PYTHON=python3
make -C final_report aggregate REPORT_WORKSPACE=/path/to/workspace PYTHON=python3
```

These commands rewrite figure assets or `ref/official_results.json`; review the diff
and rebuild the paper afterward. Preserved paths and hashes in evidence files describe
the original experiments, not a promise that those paths exist in this checkout.
Scripts under `ref/` are historical evidence, not part of the report build.

## Handoff and provenance

Copied on 2026-12-09 from Mingjian's local working directory
`/home/mj/wm_project/final_report`; that directory remains separate and unchanged.
This repo folder is a shareable snapshot, with no automatic synchronization.
Build caches, old rendered review pages, and the duplicate requirements document were
omitted. Paper text, bibliography, evidence, and supplied figure assets were preserved.
The Makefile and three regeneration helpers were adapted for portable paths.

Before submission, resolve the checklist's RGBv3 planner timing, remaining GPU
provenance, frozen commit, and historical command records. Do not fill gaps by inference.
