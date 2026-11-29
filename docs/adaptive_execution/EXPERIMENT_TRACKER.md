# Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution — experiment tracker

**Prasuna Chatla · Stanford AA228/CS238 · updated November 28, 2026 Pacific**

Current work is on [PR #54](https://github.com/pchatla-arch/anticipatory-balance/pull/54), stacked on the earlier integration [PR #51](https://github.com/pchatla-arch/anticipatory-balance/pull/51). The [completed-screen guide](G3_SCREEN_READINESS_20261128.md) and [independent analysis](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md) are the current evidence entry points. Earlier protocols remain historical records.

**Current review and follow-up:** [Review handoff](CLAUDE_REVIEW_HANDOFF_20261128.md) · [next-actions register](NEXT_ACTIONS_20261128.md) · [B2-rule trace readback](review_audits/2026-11-28/g3_screen/b2_eligibility_readback.md) · [screen/B2 closeout](G3_B2_CLOSEOUT_20261128.md). PR #56 is merged. The first B2 attempt at `82aed65` failed preflight and is EXITED. Subsequent run `20261129T054246Z_29878b` at `b127070` is RUNNING with its first episode published at `4c3f8cb`; final closeout is pending. Prasuna operates the pod. The earlier one-run 30-second proposal is superseded by the registered five-seed, 1,600-tick batch. All original outcomes remain fixed.

## 1. Stage scoreboard

| Stage | Experiment or deliverable | Evidence and status | Remaining work |
| --- | --- | --- | --- |
| S0 | Frozen G1 GPU physics smoke | Complete: 12 episodes, 160 ticks each, CUDA/checkpoint/publication audit | No rerun |
| S1a | Longer actuator adaptation, restoration and telemetry confound | Complete: 32 episodes, 400 ticks each, four families × four methods × two paired scenarios | No rerun |
| S1b | Tracking, unwanted motion, false intervention and recovery analysis | Complete: 32 GPU traces and 864 frozen CPU records/108 cells audited; 384 separately registered held-out records and 128 gate-diagnostic records re-derived | Sensor-scale ambiguity and severe-fault robustness remain unresolved controller issues |
| S2 | Contact-enabled cylinder, head depth and detour | Integrated and demonstrated on the simulated G1; initial failed route and later successful static-memory route retained | Limited contact coverage; physical hardware untested |
| S3 | Healthy/degraded navigation comparison | Previous same-seed pair plus completed nine-episode screen; corrected paper primary has eight eligible windows | B2 is active with partial published evidence; first attempt had zero physics episodes; original 72-row study unexecuted |
| S4 | Actual video, independent audit and paper | Four actual comparison videos, full audit, figures, references and rendered review PDF | Author review of course format/disclosure and final submission |

“Complete” describes the recorded deliverable, not universal success of the controller. Reliability is the research objective, not an established property of the system.

## 2. Completed nine-episode screen

Run `20261129T035505Z_2183bc` used runtime source `3e76c94525952cd1c6ed0b3b455759a06809bc2e`. All nine scheduled records are present and valid at [immutable results revision `756b9c97`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c97887a0c97301f8fc227c9c4c25e2c5254/results/g3_screen_20261129T035505Z_2183bc): 9,719 control ticks and 1,945 original decoded frames. Aggregate runtime audit and corrected independent re-audit pass.

| Condition / applied correction | Outcome | Simulation time | Final goal distance |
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

This is one seed, seven condition cells and two repeats. There are three goals, five timeouts and one environment fall flag, with no configured cylinder-contact or nonfinite events. Zero configured contacts covers four explicit torso/pelvis/thigh pairs sampled at control endpoints; it is not whole-body clearance.

The primary for the paper/B2 is available for every complete, finite, fall-free, contact-free [200,900) window, including timeouts. Eight screen episodes qualify; severe correction-off observes only 111/700 ticks before its fall and remains ineligible. Original goal-gated audits are retained separately. The moderate heuristic has lower tracking error than either uncorrected repeat. Faster uncorrected arrival reflects velocity overshoot, not better navigation. All three healthy episodes time out because the 1,200-tick horizon cuts off the healthy route. G3-B2 extends the horizon to 1,600 ticks while keeping the fault window fixed; no unobserved completion is imputed.

Healthy-gate intervention is primarily non-leg. The severe gate withdraws and then briefly reactivates in right shoulder yaw; inverse correction persists through recovery. Slew limits constrain the correction before final actuator-range clipping, not all effective target changes. These findings supersede unsupported claims of general safe adaptation.

## 3. Earlier evidence retained

The [full S1b report](review_audits/2026-11-28/S1B_ANALYSIS_20261128.md) reconstructs all 32 GPU metrics within 2.39×10⁻⁷ and all 108 CPU summary cells exactly. The 864 CPU records reuse 72 family/scenario keys and are not pooled with GPU or navigation data.

At gain 0.70, heuristic GPU loss is 0.038328 versus 0.085517 without correction. Shorter measured distance is not an established progress penalty: uncorrected stop-phase forward speeds are 0.329/0.349 m/s despite zero command, versus 0.054/0.274 m/s with the gate. Restoration first crossings at 5/6 ticks are not sustained withdrawal; later recurrence is observed. A healthy effort channel scaled by 0.8 causes harmful adaptation. In the frozen CPU gain-0.55 declared-telemetry condition, the gate falls in 6/8 cases versus 0/8 for inverse/oracle.

Earlier navigation includes the failed 800-tick G2b pilot, the 1,186-tick healthy static-memory success, and a seed-1 G3 pair reaching the goal in 1,159/1,111 ticks. They use earlier source revisions and are development history, not additional replications of the new screen. See the [historical handoff and immutable evidence links](PROJECT_PLAN_AND_REVIEW_HANDOFF.md).

The [held-out/test and gate-rule audit](review_audits/2026-11-28/bench_test_gate_diagnostic_audit.json) re-derives 384 test records (n=8 per family/method cell) and 128 diagnostic records. Test-split severe-gate falls are 5/8 declared, 3/8 zero-latency declared and 1/8 exact; inverse and oracle are 0/8 throughout. The post-hoc development diagnostic on [issue #53](https://github.com/pchatla-arch/anticipatory-balance/issues/53#issuecomment-7250183693) changes declared falls from 6/8 frozen to 1/8 with the residual rule off and 0/8 with both rules off. These evidence layers remain separate; no variant is selected from test data.

## 4. Provider and budget closeout

The historical [screen stop receipt](review_audits/2026-11-28/g3_screen/external_provider_stop_receipt.json) confirms EXITED at November 28, 8:42:04 p.m. Pacific and provides a $0.5843 upper estimate. The later [closeout](G3_B2_CLOSEOUT_20261128.md) records posted screen compute of approximately $0.581833, separate disk charges, and the failed B2 attempt's independent EXITED readback. The [GPU ledger](gpu_ledger.md) keeps these attempts separate and resolves the original B6 missing-row requirement, with historical provider timing and an attributed subtotal in the paper. Wider-account purpose attribution and the active batch's final billing remain separately pending. A later billing query does not refresh the launch-readiness receipt.

Prasuna operates the separately registered B2 batch. Readiness is refreshed only for a launch after Sunday November 29 at 19:14 PT. The `82aed65` launch pin predates the merged `b127070` test-plan fix; the merge does not alter an immutable checkout. Future B2 results, post-run provider readback and ledger rows remain conditional on actual published evidence. The assistant does not launch or operate a pod.

## 5. Review package and remaining author step

- [Complete nine-arm analysis](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md), [all-nine CSV](review_audits/2026-11-28/g3_screen/episode_summary.csv) and [corrected raw-data audit](review_audits/2026-11-28/g3_screen/corrected_independent_audit.json).
- [Actual all-nine and condition videos](review_audits/2026-11-28/g3_screen/video/README.md), with explicit held-frame labels and frame/provenance verification.
- [Review PDF](Course_Report_20261128_Review.pdf), [source manuscript](Course_Report_20261127_Draft.md) and [reproduction instructions](report_tools/README.md).

The author must confirm course format, bibliography and AI-use disclosure before submission. The package reports measured simulation evidence; it does not claim physical G1 hardware, trained VLA actions, statistical reliability or completion of the original 72-episode study.
