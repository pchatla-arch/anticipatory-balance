# Current paper and results handoff

**Project:** Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution

**Author:** Prasuna Chatla · Stanford AA228/CS238

**Updated:** November 28, 2026 Pacific

**Status:** Claude's PR #54 review is incorporated; PR #56 is merged. The first B2 attempt failed preflight and is EXITED; a subsequent user-operated attempt at `b127070` is RUNNING with partial published evidence. Prasuna operates the pod. The paper is a review document, not the author's final course submission.

## 1. Read these current files

| File | Purpose |
| --- | --- |
| [Review PDF](Course_Report_20261128_Review.pdf) and [editable manuscript](Course_Report_20261127_Draft.md) | Corrected abstract, results, interpretation, source citations and tool-by-tool AI disclosure |
| [Bench, test split and diagnostic audit](review_audits/2026-11-28/bench_test_gate_diagnostic_audit.json) | Independent recomputation of the held-out walking bench and issue #53 gate-rule diagnostic |
| [Screen B2-rule readback](review_audits/2026-11-28/g3_screen/b2_eligibility_readback.md), [CSV](review_audits/2026-11-28/g3_screen/b2_eligibility_readback.csv), [JSON](review_audits/2026-11-28/g3_screen/b2_eligibility_readback.json) | Every published control trace, corrected primary eligibility and retained historical values |
| [Complete screen analysis](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md) | All outcomes, correction scope, recurrence and interpretation limits |
| [G3-B2 closeout](G3_B2_CLOSEOUT_20261128.md) and [GPU ledger](gpu_ledger.md) | Screen posted charges, failed-attempt evidence, EXITED readback, B6 reconciliation and pending active-batch closeout |
| [Next actions](NEXT_ACTIONS_20261128.md) | Operator ownership, stale-pin issue, 35-episode registration and conditional post-run work |
| [Actual video guide](review_audits/2026-11-28/g3_screen/video/README.md) | Original-screen overview plus healthy, moderate and severe comparisons |

The generic `paper.pdf`, `paper.md` and `research_candidate/proposal.pdf` are older design documents. The current manuscript retains its November 27 filename. The current PDF's render/QA sidecars identify its exact source and hashes; an older packaged archive is not a substitute for this revision.

## 2. Review corrections applied

[Claude's PR #54 review](https://github.com/pchatla-arch/anticipatory-balance/pull/54#issuecomment-7251111356) supplied three required corrections. The paper now removes the tracking-versus-progress interpretation, applies complete/finite/fall-free/contact-free window eligibility irrespective of goal timeout, and identifies the 1,200-tick horizon as the reason the healthy route was cut off. Faster arrival under velocity overshoot is not better navigation. Original timeouts, falls, raw files, registrations and historical primary outputs remain preserved.

The corrected paper primary admits eight of nine screen episodes: all five timeout episodes have complete clean windows. Severe correction-off observes only 111 of 700 fault ticks before its fall and remains ineligible. The original rule admitted only three episodes, selecting the arms that arrived within the short cap. This paper change is explicitly retrospective for the development screen and prospective in B2.

The abstract now leads with the n=8 walking bench and its separately registered held-out test split. At gain 0.55, the held-out gate has 5/8 falls with declared telemetry, 3/8 with zero-latency declared telemetry, and 1/8 with exact telemetry; bounded inverse and oracle have 0/8 in each. The issue #53 post-hoc diagnostic lowers declared-telemetry falls from 6/8 to 1/8 when the residual rule is removed, and to 0/8 when both residual and age rules are removed, with loss about 0.037. These are different cohorts; the diagnostic does not retune the frozen method or turn development data into held-out evidence.

## 3. What the navigation screen establishes

The nine episodes comprise one development seed, seven condition cells and two repeats. There are three goals, five timeouts and one environment fall flag. Every outcome remains visible. The record contains 9,719 control ticks and 1,945 original video frames; prior video decoding/visual checks are documented separately from the current numerical readback.

The fault affects 12 leg actuators, while estimation/correction covers 29 actuators. The traces expose healthy non-leg intervention, severe-gate shoulder recurrence after an apparent withdrawal and persistent inverse correction after restoration. Correction-request slew limits do not guarantee motor-target slew. The contact measurement covers four explicit torso/pelvis/thigh pairs at control endpoints, not all-body or substep clearance. Navigation uses simulated pose, calibrated camera extrinsics, rendered depth and an assumed approximate cylinder radius.

These are integration and mechanism observations. Reliability remains the objective; no held-out navigation rate or hardware claim is established. The held-out walking bench and the navigation screen are separate evidence layers.

## 4. B2 status and ownership

PR #56 was merged at `2dbd392f4829c93e5353edb2a97a528f8c89310a`. Its reviewed head `b127070` fixes test-plan isolation. The requested launch pin `82aed65` predates that fix. Attempt `20261129T053521Z_d8c32e` at the old pin failed preflight with zero scientific episodes; pod `li3vme0rdz31kd` is EXITED. A merge does not change an immutable pin, and the assistant has not silently substituted one.

Subsequent run `20261129T054246Z_29878b` records source `b127070` on pod `wr7licaa7v04qh`; provider readback at 05:50 UTC is RUNNING and revision `4c3f8cb` contains the first episode. Final EXITED, complete scientific readback and final billing remain pending.

The registered follow-up contains seven cells × seeds 11–15 at 1,600 ticks, with [200,900) unchanged. The original 72-episode study remains distinct and unexecuted. Prasuna controls all pod operation. After published results arrive, the assistant independently checks EXITED, reconciles screen/batch ledger rows and recomputes primary tracking from the published full-rate traces. Readiness is refreshed only for a launch after Sunday November 29 at 19:14 PT. The original B6 missing-row requirement is resolved: the ten historical rows, provider timing, posted-charge reconciliation and paper subtotal are present. Nine wider-account allocations remain explicitly unassigned; the active batch's terminal readback and final billing remain pending.

## 5. Immutable provenance

| Evidence | Revision |
| --- | --- |
| Executed nine-episode runtime | `3e76c94525952cd1c6ed0b3b455759a06809bc2e` |
| Screen scientific results | [`756b9c97887a0c97301f8fc227c9c4c25e2c5254`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c97887a0c97301f8fc227c9c4c25e2c5254/results/g3_screen_20261129T035505Z_2183bc) |
| Historical all-joint audit correction | `b0abafeae365b87a61784c8793dfed7302e01a57` |
| Held-out registration | `1b0c7657a3e67432716319f9d354eec537ce2918` |
| Complete held-out walking-bench results | `53e724b3cb365d902c0b77d2ef15e1466e548dd7` |
| Gate-rule diagnostic | `70d919c489b16dfd5a32c969f5aaccaf1683b550` and [issue #53](https://github.com/pchatla-arch/anticipatory-balance/issues/53#issuecomment-7250183693) |
| First B2 failure evidence | [`24c554d59398577208f7a3c4835ee552b60cd0e0`](https://github.com/pchatla-arch/anticipatory-balance/tree/24c554d59398577208f7a3c4835ee552b60cd0e0/results/g3_b2_20261129T053521Z_d8c32e) |

The new readback files record individual Git blob identities and content hashes. Full raw navigation traces stay in the immutable results snapshot; no controller or simulator is rerun to perform these audits. All current edits and evidence belong on [PR #54](https://github.com/pchatla-arch/anticipatory-balance/pull/54); the original audits and source pins remain available.
