---
name: final-report-writing
description: Coordinate the preferred writing, plotting, citation, statistics, and review skills for the final report in /home/mj/wm_project/final_report.
---

# Final report skill preferences

Apply these preferences to work on the report in `/home/mj/wm_project/final_report`. Prefer the six skills below over other installed skills covering the same work. Read the relevant skill's `SKILL.md` before applying it; load only the skills needed for the current step.

## Preferred skills

- [ml-paper-writing](/home/mj/.codex/skills/ml-paper-writing/SKILL.md): Plan the report's narrative, organize research contributions and evidence, and guide the overall drafting workflow. Adapt conference-paper guidance to this report's actual requirements.
- [research-paper-writing](/home/mj/.codex/skills/research-paper-writing/SKILL.md): Draft and revise individual sections, improve paragraph flow, and align claims with supporting results. Use alongside `ml-paper-writing`, with this skill guiding detailed prose revision.
- [academic-plotting](/home/mj/.codex/skills/academic-plotting/SKILL.md): Create publication-quality figures from the project's actual data and explain the method visually. Preserve plotting scripts and distinguish measured results from illustrations.
- [citation-management](/home/mj/.codex/skills/citation-management/SKILL.md): Find and verify sources, retrieve bibliographic metadata, and maintain consistent citations and bibliography entries. Mark unresolved references rather than inventing them.
- [statistical-analysis](/home/mj/.codex/skills/statistical-analysis/SKILL.md): Choose and interpret statistical comparisons, check assumptions, and report uncertainty and effect sizes when supported by the available experimental data.
- [peer-review](/home/mj/.codex/skills/peer-review/SKILL.md): Review substantial drafts for clarity, methodological weaknesses, unsupported claims, reproducibility, and citation gaps. Prioritize actionable revisions before final delivery.

## Scope and working rules

- Follow the user's report requirements and project evidence when skill guidance differs. Do not impose a conference template, page limit, or section structure unless appropriate to the requested report.
- Other installed skills may support a required file format or a capability these six do not provide; they should not displace this preferred set merely because they overlap.
- Keep report drafts, figures, bibliography files, and supporting report outputs in this directory unless the user specifies another location. Preserve source materials and existing work.
- Do not invent experiments, numerical results, citations, or project details. Clearly identify missing evidence and distinguish proposed work from completed work.
- Do not install dependencies, additional skills, or external services without approval. Skill installation does not authorize running unrelated bundled scripts.
- Inspect a bundled script before first execution. In particular, do not run the LaTeX template's PDF-deleting cleanup target or enable optional Scholar proxies as an incidental part of writing.
- Treat upstream requests to cite the skill libraries separately from scientific sources; do not add promotional acknowledgments or library citations automatically.

This is a task-local instruction file. It does not install another global skill or change preferences for unrelated projects.
