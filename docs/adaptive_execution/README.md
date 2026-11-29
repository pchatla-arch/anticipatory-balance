# Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution

**Current AA228/CS238 project title and submission framing.** The earlier online-actuator-adaptation proposals remain the underlying method and historical design record; they are not separate competing course-paper titles.

**Start here:** [Current paper/results handoff for Claude](CLAUDE_REVIEW_HANDOFF_20261128.md) · [G3-B2 status and next actions](NEXT_ACTIONS_20261128.md).

**Current artifacts:** [Review PDF](Course_Report_20261128_Review.pdf) · [Editable paper](Course_Report_20261127_Draft.md) · [Experiment tracker](EXPERIMENT_TRACKER.md) · [Actual comparison videos](review_audits/2026-11-28/g3_screen/video/README.md).

## Current project status and experimental evidence (November 29, 2026 Pacific)

The [completed-screen guide](G3_SCREEN_READINESS_20261128.md) and [experiment tracker](EXPERIMENT_TRACKER.md) record completed, pending and deferred G1 work. S0 contains 12 GPU smoke episodes; S1a contains 32 actuator episodes; the [full S1b audit](review_audits/2026-11-28/S1B_ANALYSIS_20261128.md) reconstructs all 32 GPU and 864 separate CPU records. Contact-enabled simulated G1 depth navigation is integrated, and the frozen nine-episode navigation screen is complete and published. The experiment pod is confirmed EXITED.

The [all-nine analysis](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md) records three goals, five timeouts and one environment fall flag. The screen has one development seed, seven condition cells and two repeats. Under the corrected paper/B2 rule, every complete, finite, fall-free, contact-free fault window has a primary, including timeouts: eight eligible episodes, with severe-off excluded for its incomplete fallen window. The [independent trace readback](review_audits/2026-11-28/g3_screen/b2_eligibility_readback.md) preserves the original frozen primaries separately. Authentic videos, audited figures and the rendered review paper are available. Reliability is an objective, not an established property of the system.

**Interpretation corrections:** unwanted uncorrected motion during commanded stops prevents treating shorter S1a distance as an established performance cost. First threshold crossing is not permanent withdrawal. In navigation, the 1,200-tick cap truncates the healthy route; faster uncorrected arrival reflects overshoot, not better navigation. The [terminal-approach supplement](review_audits/2026-11-28/g3_screen/TERMINAL_APPROACH_ANALYSIS_20261128.md) confirms continued approach in four inspected timeouts without inventing later completion.

The [current plan](TODAY_PLAN_20261129.md) incorporates the original B2 terminal batch: **32/35 published records, 25 early perception stops, six goals and one fall**, with six eligible tracking windows all from seed 13. The [complete raw reread](review_audits/2026-11-29/g3_b2/audit.md) and revised paper preserve those outcomes and the three unexecuted cells. A separate user-operated run at `c122f96` uses geometry-selected seeds 44, 60, 95, 104 and 125; it is not pooled with the original cohort. The prior pods and posted charges are reconciled; the new allocation has its own pending closeout. Prasuna operates the pod. The held-out walking-bench split and issue #53 diagnostic still lead the paper. The original 72-row navigation study remains unexecuted. Author review and final submission remain.

## Earlier actuator-adaptation proposals and design reviews

The proposals below are historical design records; they do not describe the latest experiment status.


The selected [proposal 0.3, revision 0.3.1](research_candidate/README.md) strengthens
**Online Actuator Adaptation for Reliable Humanoid Locomotion** with an explicit
uncertainty/command-hold correction rule, analytical reference, matched
comparisons and a paper plan. It includes a fair comparison with the Fleet Robust
Execution systems emphasis. The original 24-page design below is retained as
versioned supporting material.

The [selection and AE-001 through AE-003 resolution record](research_candidate/review_resolution_ae001_003.md)
defines the synchronized effort channel, separates confounds by measurement
condition, and explains what the preliminary authority screen does and does not
establish. The true-gain GPU gate remains independent of effort-based estimation.

Review draft 0.2 expands the four-page Fleet-Robust Execution specification into
a technical design and experimental protocol. The selected architecture remains
a frozen G1 PPO policy, optional calibration, online actuator estimation, bounded
position-target correction, confidence and fault supervision, and a C++ port.

## Historical proposal reading order

| Document | Purpose |
| --- | --- |
| [Strengthened research proposal, PDF](research_candidate/proposal.pdf) | 17-page method, experiments, paper criteria, costs and comparison of the two proposals |
| [Research candidate review brief](research_candidate/claude_review_request.md) | Questions for Claude about correctness, research strength and proposal selection |
| [Detailed paper, PDF](paper.pdf) | Typeset 24-page review document with equations, diagrams, experimental protocol and references |
| [Detailed paper, Markdown](paper.md) | Editable source of the preceding 0.2 engineering design |
| [Review of the four-page specification](specification_review.md) | Specific corrections to physics, measurement assumptions, timing and evidence claims |
| [Independent review brief](claude_review_brief.md) | Self-contained instructions for Claude or another reviewer; requests minimal corrections within the selected architecture |

The paper includes related work, information boundaries, a conditional actuator
force-error result, classical and learned estimation, PPO comparisons, held-out
instance evaluation, runtime requirements, Foresight lessons, acceptance artifacts,
and a technical discussion guide.

## Historical evidence boundary — November 15, 2026

The reviewed implementation baseline is `aac06996b8bab2980234c4c5fb63a7c78025806f`;
the preceding roadmap baseline is `16c3296249dd6b87993b4a2e39462b877663f59d`.
The gain-fault wrapper, bounded privileged correction and feasibility protocol are
implemented and CPU-checked. GPU recovery, online identification, calibration,
confidence logic, learned adapters and the C++ runtime are not measured results
in this revision. The paper states module-specific status and required evidence.

This release adds documentation, a standalone CPU analytical reference and an opt-in telemetry helper. It does
not change the existing experiment launcher or constitute a new GPU experiment. The evidence cutoff is
November 15, 2026. Update completed-work claims only against an actual source
revision, checkpoint manifest and experiment output.

## Rebuilding the current review PDF

Use the [current report renderer and reproduction guide](report_tools/README.md) to rebuild `Course_Report_20261128_Review.pdf` from `Course_Report_20261127_Draft.md`, with an immutable source revision for relative links. The adjacent render and QA records identify the exact manuscript/PDF hashes. The compact Claude review packet is assembled by `report_tools/build_claude_review_packet.py` after rendering and checking the current paper.

## Rebuilding the historical design PDF

The checked-in PDF is ready to read. Rebuilding is a CPU documentation task:

```bash
python3 docs/adaptive_execution/build_paper.py
```

The builder expects Pandoc on `PATH`, Python packages `reportlab`, `matplotlib`,
`Pillow` and `pypdf`, and Liberation fonts at
`/usr/share/fonts/truetype/liberation`. It performs no package installation and
does not require the GPU research environment. It regenerates the two SVG/PNG
figures and `paper.pdf`; temporary equation assets and the build report go in
`.build/`. Review rendered pages after changes to equations or layout.

For earlier implementation detail and project context, see the
[adaptive execution note](../technical_notes/adaptive_execution.md) and
[humanoid execution roadmap](../technical_notes/humanoid_execution_roadmap.md).
