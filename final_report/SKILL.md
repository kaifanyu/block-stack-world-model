---
name: final-report-writing
description: Edit, build, and review the four-box stacking final report in this repository's final_report folder, preserving experimental evidence and provenance.
---

# Final report workflow

Use paths relative to this folder. Read [README.md](README.md) for the layout and
build commands, then [notes/submission_checklist.txt](notes/submission_checklist.txt)
for outstanding evidence. The current paper is `main.tex` plus `sections/`;
`planning/` and archived notes describe earlier stages.

## Writing preferences

When available, read and use the relevant installed skill: `ml-paper-writing` for
narrative, `research-paper-writing` for prose, `academic-plotting` for figures,
`citation-management` for references, `statistical-analysis` for supported statistical
comparisons, and `peer-review` for substantial draft review. These optional skills
are not bundled and are not required to compile the paper. Follow the project
requirements in `ref/requirements.txt` over generic conference-paper conventions.

## Evidence and edits

- Preserve author order, Group 22 identification, and the author-confirmed AI-use
  disclosure unless the authors request changes.
- Trace claims to `ref/` evidence. Keep official validation, development results,
  layout pilots, and correction experiments distinct; their protocols differ.
- Do not invent results, citations, GPU provenance, baseline latency, commands, or
  commit hashes. Keep unresolved items explicit in the submission checklist.
- Preserve archived source copies and manifests. If evidence changes, record its
  origin and hashes; do not rewrite historical paths merely to make them look local.
- Inspect generation scripts before execution. Use `REPORT_WORKSPACE` for external
  raw inputs as documented in the README. Existing figure assets support a standalone
  paper build; regenerating video figures or official aggregates requires extra data.
- Keep edits within this report folder unless broader work is requested. Report
  editing does not itself require training or evaluation. Do not install optional
  skills/dependencies or run archived evaluator scripts as an incidental step.

## Verify a revision

Run `make -C final_report report` from the repository root. Check the build log for
undefined references/citations and layout warnings. Inspect affected PDF pages after
text or figure changes, including page breaks and the main-text page limit. Keep
`report_draft.pdf` consistent with the sources, and update the checklist when an item
is actually resolved. Do not treat a successful compile as submission approval.

This is a task-local handoff file; it does not install a global skill. A collaborator
can ask their assistant to read this file before editing the report.
