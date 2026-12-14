# Final report

Start with [report_draft.pdf](report_draft.pdf), the current PDF of
*Learning Efficient Visual Policies for Four-Box Stacking* (Group 22).
Edit [main.tex](main.tex) and [sections/](sections/). Read [SKILL.md](SKILL.md)
for the writing workflow and [submission checklist](notes/submission_checklist.txt)
for submission deadlines and remaining evaluation tasks.

## Current revision

The ten-page main report combines [Yifan’s revision](HANDOFF.md) with the
[RUA Code Policy experiments](notes/rgbv3_revision.txt). Both handoff notes describe their
original branches. See the [current checklist](notes/submission_checklist.txt)
for remaining submission items.

Table 1 and Appendix C compare six visual policies on 300 validation scenes
with three sampling seeds. All six ran on the same RTX 5090 with six workers.
The compute ratios match the first 30 scenes from each official seed-0 run
to the planner run in ref/rgbv3/compute30/. The staff-supplied baseline
scores are separate from these timing estimates. The older laptop timing
records in ref/compute_ratio/ are retained for provenance. Experiment A's
ranking runs use the laptop and are reported separately in Table 2.

Section 8 identifies the **RUA Code Policy (RGBv3, CUDA)** as Group 22’s Training-track submission.
The [frozen code](https://github.com/kaifanyu/block-stack-world-model/tree/9cbcce764efffeecabae9973bc58494a8e1b012b)
uses `agent_policy/segment.pt` and `final_report/scripts/evaluate_rgbv3_cuda.py`.
The PDF records the code hash separately from subsequent report-only edits.

Experiment A covers three ranking comparisons. For RS-IMLE, Table 2 and
Appendix D report 3.824 mean boxes without ranking, 3.713 with random selection,
3.461 with the provided planner's subgoal rule and 3.699 with time-indexed
subgoals. These are reruns, distinct from 3.810 in Table 1. Section 6.1 and
Appendix E analyze the 157 failures of the unranked rerun. The reports and
failure breakdown are in ref/experiment_a_rsimle/. Experiment B retains the
[development comparisons](notes/experiment_b_revision.txt) in Table 3 of the main text. Appendix G shows the encoder comparison.

Section 6.3 and Table 4 trace the original script through v2.1 and the RUA Code Policy.
Appendix L documents the training, CUDA evaluation and stress tests. Earlier
version comparisons used a different success criterion from Stage 5.

## Folder guide

- `main.tex`, `sections/`, `references.bib`: editable paper and bibliography.
- `report_draft.pdf`: checked-in review PDF; rebuild after paper edits.
- `figures/`: ready-to-use PDF/PNG/SVG figures, generation scripts, and provenance JSON.
  Figure 1 (`figures/method_overview.pdf`) is drawn in TikZ: sources in `figures/overview/` (`v2.tex` is the
  version used; `v1`, `v3`, `v4` are unused alternatives), task frames in `figures/assets/`. Rebuild with
  `pdflatex v2.tex` (or `tectonic v2.tex`) inside `figures/overview/` and copy the PDF to `figures/method_overview.pdf`.
- Figure 2 compiles directly from `figures/rua_control.tex` with TikZ. It uses the replay views and source masks in `ref/rgbv3/to_share/perception/` and the projected box estimates from the first decision for scene 6200730 in `ref/rgbv3/background_trace.json`. The camera projection is documented in the figure source.
- `ref/`: copied requirements, presentation, literature metadata, experiment summaries,
  evaluator source snapshots, and provenance manifests. `ref/wm_project_info.docx`
  contains the original project requirements.
- `scripts/`: validation launchers, result checks, failure analysis and matched timing.
- `notes/`: review/audit records and submission checklist. Historical notes can describe
  earlier drafts; `working_folder_history.txt` and `original_skill.md` are archived context.
- `planning/`: original preparation document (`.tex` and `.pdf`), not the current paper.
- `build/`: ignored LaTeX intermediates, generated locally.

## Build the paper

Install a LaTeX distribution with `pdflatex`, `bibtex`, and the packages named in
`main.tex` (including TikZ, Latin Modern, microtype, xurl, and placeins), plus GNU Make.
From the repository root:

```sh
make -C final_report report
```

This uses the included figures and evidence; no GPU, model checkpoints, Python,
or raw experiment directories are required. The output replaces `report_draft.pdf`.
For the historical planning document, run `make -C final_report preparation`.

## Reproduce RUA Code Policy validation

The paper calls this method the RUA Code Policy. The implementation and archived runs retain the identifier `rgbv3`.

Run the [CUDA adapter](scripts/evaluate_rgbv3_cuda.py) from the repository root after setup.
It replaces agent construction in the [course evaluator](../assignment/training/planning/evaluate.py).
The [RGB-only audit](ref/rgbv3/cuda_policy_audit/README.md) is a separate diagnostic.

```bash
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python final_report/scripts/evaluate_rgbv3_cuda.py agent_policy/segment.pt \
  --configs '{"device":"cuda"}' --split val --start-seed 100000 --scenes 300 \
  --sample-seeds 0 2 3 --horizon 1795 --target-count 4 --resolution 128 \
  --gpus 0 --workers 6 --out-dir outputs/rgbv3/validation
```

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
videos/score files under `training_ws/gen/`. The video files are external. All 18 per-seed evaluator
reports are included in ref/official_validation/ and ref/rgbv3/cuda6/. The
NumPy aggregation helper checks them against the original hashes in
ref/official_results.json. Run these commands from the repository root.

```sh
make -C final_report video-figures REPORT_WORKSPACE=/path/to/workspace PYTHON=python3
make -C final_report aggregate PYTHON=python3
python3 final_report/scripts/report_numbers.py
python3 final_report/scripts/failure_breakdown.py
python3 final_report/scripts/validation.py outputs/validation --dry-run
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

See the checklist for the remaining submission items and historical command gaps.
