# Handoff: report revision on branch `report-yifan`

Yifan Hu, 12 December 2026

This branch revises the report draft in `final_report/`. It starts from `final-report`
at `1fceaf4` and changes files only under `final_report/`, so `final-report` can
fast-forward to it as long as it has no newer commits. The review copy is
[report_draft.pdf](report_draft.pdf): 18 pages, main text ends on page 8.

## To do before 14 December

Ed #64 and #69 set the dates: report PDF, code link, and frozen commit hash by
14 December (10 points off per late day), held-out command on 15 December, held-out
JSON files by 17 December.

1. **Decide which PDF is submitted.** If it is this revision, merge the branch and
   rebuild with `make -C final_report report`. The checked-in PDF was built with
   Tectonic 0.17, not pdflatex, and page 8 has no spare lines, so check that the
   main text still ends on page 8 (`main-end` label in `build/main.aux`).
2. **Name the submitted model.** Section 4 reports five policies but never says which
   one is the submission or why. The rubric asks for "your config" under Official
   results. RS-IMLE has the highest full-tower rate and the lowest compute ratio;
   ACT-JEPA has the highest mean boxes (3.834 against 3.810).
3. **Record the frozen commit.** Appendix K still ends with "The final frozen
   submission commit remains to be recorded."
4. **Add the 15 official per-seed JSON reports to the code repository.** Ed #64 makes
   this the condition for the top-three bonus. They are under
   `evaluation_final/runs/val300-20261208-215140/`, outside this repository.
5. **Decide where the ranking script lives** (see Caveats).
6. **Review the moves and cuts** listed below and revert any you disagree with.

## What changed

### New results

- **Compute ratio** (Table 1, Appendix C). Mean `agent_s` of each policy over the
  provided planner's on the same GPU: RS-IMLE 0.011, RGB FM 0.028, SMWM FM 0.162,
  ACT-JEPA 0.131, TD-MPC 0.128. The planner averages 137.96 s per episode. All five
  are far inside the 3x cap.
- **Experiment A for RS-IMLE** (Section 5.2, Table 2, Appendix D). The rubric asks
  teams whose policy has no world model to rank its candidates with the provided one.
  The student proposes eight one-block candidates per decision and the provided SMWM
  picks one. 300 official validation scenes, seeds 0, 2, and 3, 900 episodes per row.

  | Action selection | Mean boxes | Full tower | Difference from no ranking (95% interval) |
  |---|---|---|---|
  | No ranking (deployed) | 3.824 | 82.6% | |
  | Random among eight | 3.713 | 76.6% | -0.111 [-0.162, -0.060] |
  | SMWM, planner subgoal rule | 3.461 | 57.7% | -0.363 [-0.440, -0.288] |
  | SMWM, time-indexed subgoals | 3.699 | 71.8% | -0.126 [-0.190, -0.061] |

  Ranking does not help. Under the planner's subgoal rule the subgoal tracker stalls
  (median final index 4 of about 19), so ranking pulls toward a stale target. With
  time-indexed subgoals ranking matches a random choice among the same candidates
  (-0.014 [-0.079, 0.049]). The candidates differ by about 0.001 in control units, so
  the world model has little to rank.
- **Failure analysis** (Section 6.1, Appendix E). Replaces the 24 development failures
  with the 157 failures among the 900 unranked episodes above. 83 stop at three boxes
  and 44 reach four without holding; 78 of the 83 still had enough time for the fourth
  box. 102 end below their peak. 29 scenes fail in all three runs and give 87 of the
  failures. No box width or material predicts failure (adjusted p >= 0.53).

### New figure

- **Figure 1** is now a method overview (`figures/method_overview.pdf`, TikZ source
  `figures/overview/v2.tex`). The former Figure 1 (demonstration preparation) is
  Appendix Figure 5. `figures/candidates/` holds the four renderings the figure was
  chosen from (v2 is the one used) and can be deleted.

### Corrections and rewrites

- Section 3.1: the supplied 20K dataset was recorded from a behavior-cloning teacher
  with full simulator state, as the course README says. The earlier draft said
  scripted controller.
- Section 3.1: states that simulator state enters only during training and that the
  episode seed only seeds the action sampler.
- Abstract, introduction, and conclusion: baseline scores, compute ratio, and the
  ranking result added. The introduction now says which parts of the hypothesis the
  evidence supports and that the data part is untested.
- Section 4 is renamed "Protocol and Official Results". Table 1 gains the compute-ratio
  column, and its caption now says the baseline scores come from the course staff.
- Section 5.2 has one paragraph per ranking comparison (RS-IMLE, TD-MPC, SMWM FM).
- Table 2 caption: its rows are reruns, which is why the unranked row reads 3.824
  against 3.810 in Table 1.
- Appendix B: the README command for the development evaluation of a released
  checkpoint.
- The name "SMWM FM" is used throughout (some places had "SMWM-FM"), and subsection
  headings are in sentence case.
- References: "LosAngeles" corrected in the RSS entry.

### Moved or cut to keep eight pages

- Success-versus-latency figure: main text to Appendix C (Figure 6).
- SMWM FM jitter-ranking protocol details: Section 5.2 to Appendix F. The result
  (2/12, 2/12, 1/12) stays in the main text.
- Development failure figures (24 failures, 17 net losses, 776 controls): Section 6.1
  to Appendix E.
- Section 2: two sentences removed (the TD-MPC variant with IQL, and "We adapt these
  methods..."). Section 3.4 still describes the TD-MPC variant and says both model
  families are adaptations.
- Section 4: the "OOD evaluation" paragraph is now one sentence pointing to Section 6.2
  and Appendix K.
- Section 5.2: the sentence that ranked the five policies by mean boxes is removed;
  Section 4 already states it.
- Pointer to the failure montage: from "Implications" to the image-correction
  paragraph.
- Wording trims of a few words each in Sections 3.3, 5.3, and 6.2.
- Narrower figures, as a fraction of the line width: encoder diagnosis 0.92 to 0.76,
  OOD layouts 1.0 to 0.94, jitter progress 0.82 to 0.68.

### Not changed

The AI-use statement, the official numbers, the Experiment B comparisons, and the OOD
results are as in the previous draft.

## Evidence and reproduction

| Result | Evidence | Reproduce |
|---|---|---|
| Compute ratio | `ref/compute_ratio/` (seven reports, `manifest.json`) | Commands in Appendix C |
| Experiment A for RS-IMLE | `ref/experiment_a_rsimle/` (twelve reports, `manifest.json` with hashes, aggregates, paired comparisons) | Command and four configs in Appendix D |
| Failure analysis | `ref/experiment_a_rsimle/failure_breakdown.json` | `python final_report/scripts/failure_breakdown.py` from the repository root |
| Figure 1 | `figures/overview/`, frames in `figures/assets/` | `pdflatex v2.tex` in `figures/overview/`, then copy to `figures/method_overview.pdf` |

## Caveats

- **Different machine.** The timing runs and Experiment A ran on one RTX 5070 Ti laptop
  GPU with six workers, not on the machine of the official runs, whose GPU model is
  still unrecorded. Each compute ratio compares two runs on that laptop. The compute
  ratio uses the first 30 validation scenes with seed 0.
- **Rollouts are not bit-reproducible there.** The official RS-IMLE scores are identical
  across the three seeds (3.810 each); the rerun gives 3.817, 3.843, and 3.813. In 60
  of 300 scenes the outcome changes between runs. Expect small differences when the
  held-out command is run on another machine.
- **The ranking script is not in this repository.** `scripts/evaluate_ranked.py` is on
  branch `sprint-yifan` of `https://github.com/Evan715823/block-stack-world-model`, at
  commits `b006c64` (first three rows) and `bf55ea7` (time-indexed row). Appendix D
  cites that fork, and each JSON report records its commit in `code`. If the script is
  copied into this repository, update the URL in Appendix D.
- **Appendix letters shifted by two after C.** D (RS-IMLE ranking) and E (failures) are
  new. The former D to I are now F to K; the evidence map is Appendix K and the
  Experiment B table is Table 8.

## Rubric gaps this revision does not close

- **Experiment B** asks for evidence for each stage changed. The demonstration-data
  stage has no matched comparison (last row of Table 8), and Table 8 is in the
  appendix. Ed states no page limit (#80 was unanswered on 12 December), so a ninth
  page would allow moving it into the main text.
- **Writing** asks for the command behind each number. Commands exist for the official
  results, compute ratio, Experiment A, the failure analysis, and the development
  evaluation of released checkpoints. The other Experiment B comparisons and the OOD
  studies have result files but no recorded commands.
