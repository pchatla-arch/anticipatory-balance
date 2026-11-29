# Current paper and results handoff for Claude

**Project:** Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution

**Author:** Prasuna Chatla · Stanford AA228/CS238

**Updated:** November 28, 2026 Pacific

**Status:** Completed simulation development evidence and a review draft; external review requested, not yet performed for this package.

This is the current review entry point. It supersedes the earlier `CLAUDE_INDEPENDENT_REVIEW_BRIEF.md` and the historical status sections of `PROJECT_PLAN_AND_REVIEW_HANDOFF.md`. The generic `paper.pdf`, `paper.md` and `research_candidate/proposal.pdf` are older design documents, not the current results paper. The current editable manuscript retains its original November 27 filename but has been updated with the completed November 28 screen.

## 1. What to share and read

The compact `Claude_Review_Packet_20261128.zip`, published beside this file after the PDF rebuild, contains a `START_HERE.md`, a per-file SHA-256 manifest, the paper, audits, figures, actual comparison videos, selected code and lightweight raw metadata. Its manifest identifies the source snapshot, immutable runtime/data snapshots, and the PDF derived from that source. It is a review packet, not a complete offline re-execution environment.

For a first review, read these in order:

| File | Purpose |
| --- | --- |
| [Course_Report_20261128_Review.pdf](Course_Report_20261128_Review.pdf) | Current rendered paper; readable equations and five figures, including the implemented architecture |
| [Course_Report_20261127_Draft.md](Course_Report_20261127_Draft.md) | Editable paper and exact passages for suggested corrections |
| [G3_SCREEN_ANALYSIS_20261128.md](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md) and [episode_summary.csv](review_audits/2026-11-28/g3_screen/episode_summary.csv) | All nine navigation outcomes, diagnostic/primary distinction, recovery and provenance |
| [TERMINAL_APPROACH_ANALYSIS_20261128.md](review_audits/2026-11-28/g3_screen/TERMINAL_APPROACH_ANALYSIS_20261128.md) | New retrospective CPU analysis of four near-goal timeouts; no new simulation |
| [NEXT_ACTIONS_20261128.md](NEXT_ACTIONS_20261128.md) | Proposed single-run deadline diagnostic and the work required before it is GPU-ready |
| [S1B_ANALYSIS_20261128.md](review_audits/2026-11-28/S1B_ANALYSIS_20261128.md) | Full earlier actuator audit, including negative CPU and sensor-confound results |
| [Video guide](review_audits/2026-11-28/g3_screen/video/README.md) | Authentic all-nine overview plus healthy, moderate and severe comparisons |

Start with the overview and severe comparison videos if time is limited. Shorter episodes hold the last recorded frame with an explicit outcome label. The severe correction-off video ends at its last captured pre-step frame, before the terminating state; a later fall image is not invented.

## 2. What is complete

S0 contains 12 frozen GPU smoke episodes. S1a contains 32 longer actuator episodes. S1b now independently reconstructs all 32 GPU records and 864 separate CPU records/108 summary cells. S2 integrates the contact-enabled cylinder, simulated head depth, geometric detection and static-memory detour. S3 includes earlier development rollouts and the completed nine-episode instrumented screen below. S4 has actual videos, separate data recomputation, figures and a rendered review paper; author verification and final submission remain.

The 864 CPU records and 32 GPU actuator episodes are separate cohorts, not additional independent navigation trials. The earlier S1b stop-overshoot correction and the current G3 tracking/task-completion mismatch concern different tasks and should not be conflated.

| Navigation condition / correction | Outcome | Observed time | Final goal distance |
| --- | --- | ---: | ---: |
| Healthy / off | Timeout | 24.00 s | 0.407 m |
| Healthy / heuristic | Timeout | 24.00 s | 0.506 m |
| Gain 0.70 / off | Goal | 23.10 s | 0.188 m |
| Gain 0.70 / heuristic | Timeout | 24.00 s | 0.371 m |
| Gain 0.55 / off | Fall flag / terminated | 6.22 s | 3.769 m |
| Gain 0.55 / heuristic | Goal | 21.70 s | 0.191 m |
| Gain 0.55 / inverse | Timeout | 24.00 s | 0.647 m |
| Healthy / off repeat | Timeout | 24.00 s | 0.376 m |
| Gain 0.70 / off repeat | Goal | 23.36 s | 0.185 m |

This is **one development seed, seven condition cells and two repeats**: three goals, five timeouts and one environment fall flag. No practical controller dominates all task and tracking observations. The original 72-episode registration is unexecuted. Its preserved planning status is not the execution status of this separate nine-episode screen.

The gain fault affects 12 leg actuators, whereas estimation and correction cover all 29 actuators. All arms use causal telemetry and the shadow estimator; correction-off arms apply exactly zero correction. Navigation uses simulator pose and calibrated camera extrinsics, plus rendered 96 × 96 depth and an assumed approximate cylinder radius. These are disclosed simulation information advantages, not physical G1 sensor validation. Zero recorded cylinder contacts covers four explicit torso/pelvis/thigh pairs at control endpoints, not all-body or substep collision freedom.

## 3. Claims that require particular scrutiny

1. **Task failure versus tracking selection.** The frozen primary tracking endpoint requires valid goal success and the full 700-tick fault/reference window. Only moderate off, its repeat, and severe heuristic are eligible. **No different-method pair has primary-eligible values in both arms.** Failed-run observed RMSE is diagnostic, even with a complete window; severe off observes only 111/700 fault ticks before termination. Closed-loop commands and paths also differ. Please assess the estimand and whether any sentence implies a comparative primary treatment effect that these data cannot supply.
2. **Deadline interpretation.** Four inspected timeouts reduce their goal distance on every tick in the last 100 ticks, while continuing to receive forward commands. This supports investigating the 24-second cap, but does not prove completion with extra time. All five original timeouts remain failures. Decide whether 24 seconds is a mission requirement or an engineering cap; a new 30-second run cannot revise the old endpoint.
3. **Positive and negative adaptation examples.** The severe heuristic succeeds where off falls, but the moderate heuristic times out where off succeeds. In the separate 300-tick CPU benchmark, severe declared-telemetry heuristic falls occur in 6/8 records, versus 0/8 for inverse. Different task/horizon/conditions prevent interpreting this as a controlled CPU/GPU reversal.
4. **Healthy intervention and recovery.** Healthy-gate offsets are mainly non-leg and begin before the nominal fault time. Severe-gate withdrawal is followed by shoulder-yaw recurrence. Inverse correction persists. Distinguish first crossing, a ten-tick quiet interval, confirmation time and the remaining observed horizon; do not call these permanent release or general safety.
5. **Identifiability and contribution.** Effort scale and actuator gain remain multiplicatively confounded. A confident estimate need not identify a physical fault. The contribution is an integrated, instrumented simulation study and its measured failure cases; new system-identification theory, VLA training, hardware transfer and population reliability are not established.
6. **Interface bounds.** The 0.20-rad/2-rad/s bounds apply to bounded corrective offsets before final actuator-range clipping. They do not bound every effective offset change or the complete joint target. Please check equations against the saved runtime snapshots, including the all-zero bounded-vector bypass.
7. **Evidence strength and paper quality.** Check development tuning, paired scenario counts, reused CPU keys, the distinction between separate recomputation and external peer review, references, course format and AI-use disclosure. Reliability is the objective, not an established system property.

## 4. Requested review output

Please return a ranked review with blocking errors first, then major and minor issues. For each substantive issue, identify the exact paper passage or table cell, the supporting code/data path, why the claim is or is not supported, and a concrete replacement or experiment. Separate established numerical errors from plausible explanations that require new measurements.

Please give a specific recommendation on the proposed one-episode healthy/off 30-second diagnostic: what it can answer, whether its dual 24/30-second endpoints are sufficient, and what result should change the subsequent plan. Recommend broader multi-seed studies only as separately scoped work with a new budget decision. Code corrections, CPU analyses and protocol improvements are welcome; this handoff does not itself start a pod or authorize an additional experiment. No assignment has been accepted by Claude through this document.

Suggested final review sections are: claim-to-evidence verdict; blocking corrections; method/metric weaknesses; interpretation of negative results; prioritized next experiment; concrete manuscript edits; and readiness recommendation.

## 5. Provenance and reproducibility

| Evidence layer | Immutable revision or record |
| --- | --- |
| Executed runtime | `3e76c94525952cd1c6ed0b3b455759a06809bc2e` |
| Nine-episode scientific results | [`756b9c97887a0c97301f8fc227c9c4c25e2c5254`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c97887a0c97301f8fc227c9c4c25e2c5254/results/g3_screen_20261129T035505Z_2183bc) |
| Corrected all-joint auditor | `b0abafeae365b87a61784c8793dfed7302e01a57` |
| Nine-arm retrospective summarizer | `41a7cda7521118d5c568f3f3feeb5889d494f6f4` |
| External provider shutdown receipt | [`6279bb67b222297e815d63320714302c9d034206`](https://github.com/pchatla-arch/anticipatory-balance/blob/6279bb67b222297e815d63320714302c9d034206/results/g3_screen_20261129T035505Z_2183bc/external_provider_stop_receipt.json) |
| New terminal analysis | Script SHA-256 and all 16 raw/3 source blob checks in [terminal_approach_audit.json](review_audits/2026-11-28/g3_screen/terminal_approach_audit.json); numerical reproduction and seven focused tests in [verification](review_audits/2026-11-28/g3_screen/terminal_approach_verification.json) |
| Paper and compact packet | Source revision and exact derived-PDF/input hashes in the packet manifest and adjacent PDF render/QA records |

The compact packet excludes the full high-rate traces, the policy checkpoint and the complete execution environment. Raw navigation traces are approximately 67 MB and remain available at the scientific results revision above; full recomputation needs those files and the pinned source Git objects. The packet includes selected immutable raw metadata, audit outputs and code snapshots for review. Its manifest describes each file's origin; derived PDF files are not claimed to exist in the earlier source snapshot.

Use the CPU reproduction commands in the [completed-screen guide](G3_SCREEN_READINESS_20261128.md#4-reproduce-the-analysis-without-a-gpu) and terminal-analysis supplement. No GPU is needed to review or recompute saved results. The experiment pod is confirmed EXITED. The current next experiment is **proposed, not implemented, not GPU-ready and not executed**; details are in [next actions](NEXT_ACTIONS_20261128.md).

All current publication and follow-up changes belong on [PR #54](https://github.com/pchatla-arch/anticipatory-balance/pull/54), branch `oaa/s1b-analysis-s3-readiness-20261128`, with raw evidence preserved on `foresight/experiment-results`. Earlier PR #51 remains the integration history. Preserve failed runs, frozen registrations and original audits when proposing corrections.
