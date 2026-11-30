# Current paper and results handoff

**Project:** Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution

**Author:** Prasuna Chatla · Stanford AA228/CS238

**Updated:** November 29, 2026 Pacific

**Status: CLOSED — amended experiment, scientific trace readback and final observed billing.** The original cohort remains separate (32/35 published, 25 acquisition stops, six goals, one fall). The amended geometry-selected cohort completed 35/35, 26 goals, nine falls and 26 eligible windows. Provider EXITED was independently verified and the allocation subsequently deleted. See final closeout below. Author publication review remains open.

## 1. Read these current files

| File | Purpose |
| --- | --- |
| [Historical review PDF](Course_Report_20261128_Review.pdf) (not the terminal edition) and [current manuscript](Course_Report_20261127_Draft.md) | Corrected abstract, results, interpretation, source citations and tool-by-tool AI disclosure |
| [Bench, test split and diagnostic audit](review_audits/2026-11-28/bench_test_gate_diagnostic_audit.json) | Independent recomputation of the held-out walking bench and issue #53 gate-rule diagnostic |
| [Screen B2-rule readback](review_audits/2026-11-28/g3_screen/b2_eligibility_readback.md), [CSV](review_audits/2026-11-28/g3_screen/b2_eligibility_readback.csv), [JSON](review_audits/2026-11-28/g3_screen/b2_eligibility_readback.json) | Every published control trace, corrected primary eligibility and retained historical values |
| [Complete screen analysis](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md) | All outcomes, correction scope, recurrence and interpretation limits |
| [G3-B2 closeout](G3_B2_CLOSEOUT_20261128.md) and [GPU ledger](gpu_ledger.md) | Screen posted charges, failed-attempt evidence, EXITED readback and reconciled B6/amended billing |
| [Today’s plan](TODAY_PLAN_20261129.md) | Current run, afternoon deadlines, first-seed validation and final readback |
| [Full original-B2 reread](review_audits/2026-11-29/g3_b2/audit.md) | All 32 published traces, 35-cell outcome figure, corrected historical narrative and n = 1 eligible scope |
| [Amended-protocol review](review_audits/2026-11-29/G3_B2_PROTOCOL_REVIEW_20261129.md) | Start-pose scope, selection provenance, actual deadlines and abort-command defect |
| [Actual video guide](review_audits/2026-11-28/g3_screen/video/README.md) | Original-screen overview plus healthy, moderate and severe comparisons |

The generic `paper.pdf`, `paper.md` and `research_candidate/proposal.pdf` are older design documents. The current manuscript retains its November 27 filename. The repository PDF is historical; the newer author-review PDF with controller taxonomy and plots was delivered separately. Do not conflate them.

## 2. Review corrections applied

[Claude's PR #54 review](https://github.com/pchatla-arch/anticipatory-balance/pull/54#issuecomment-7251111356) supplied three required corrections. The paper now removes the tracking-versus-progress interpretation, applies complete/finite/fall-free/contact-free window eligibility irrespective of goal timeout, and identifies the 1,200-tick horizon as the reason the healthy route was cut off. Faster arrival under velocity overshoot is not better navigation. Original timeouts, falls, raw files, registrations and historical primary outputs remain preserved.

The corrected paper primary admits eight of nine screen episodes: all five timeout episodes have complete clean windows. Severe correction-off observes only 111 of 700 fault ticks before its fall and remains ineligible. The original rule admitted only three episodes, selecting the arms that arrived within the short cap. This paper change is explicitly retrospective for the development screen and prospective in B2.

The abstract now leads with the n=8 walking bench and its separately registered held-out test split. At gain 0.55, the held-out gate has 5/8 falls with declared telemetry, 3/8 with zero-latency declared telemetry, and 1/8 with exact telemetry; bounded inverse and oracle have 0/8 in each. The issue #53 post-hoc diagnostic lowers declared-telemetry falls from 6/8 to 1/8 when the residual rule is removed, and to 0/8 when both residual and age rules are removed, with loss about 0.037. These are different cohorts; the diagnostic does not retune the frozen method or turn development data into held-out evidence.

## 3. What the navigation screen establishes

The nine episodes comprise one development seed, seven condition cells and two repeats. There are three goals, five timeouts and one environment fall flag. Every outcome remains visible. The record contains 9,719 control ticks and 1,945 original video frames; prior video decoding/visual checks are documented separately from the current numerical readback.

The fault affects 12 leg actuators, while estimation/correction covers 29 actuators. The traces expose healthy non-leg intervention, severe-gate shoulder recurrence after an apparent withdrawal and persistent inverse correction after restoration. Correction-request slew limits do not guarantee motor-target slew. The contact measurement covers four explicit torso/pelvis/thigh pairs at control endpoints, not all-body or substep clearance. Navigation uses simulated pose, calibrated camera extrinsics, rendered depth and an assumed approximate cylinder radius.

These are integration and mechanism observations. Reliability remains the objective; no held-out navigation rate or hardware claim is established. The held-out walking bench and the navigation screen are separate evidence layers.

## 4. Historical B2 status and ownership (earlier observations; superseded by final closeout)

PR #56 was merged at `2dbd392`; the first `82aed65` attempt failed preflight with zero episodes. The original `b1270707` batch ended at immutable results `a4b07195` with 32/35 published and the three seed-15 severe cells unexecuted. Its integrity error does not identify which checked input changed. A fresh local-script reread verifies all 162 consumed result blobs and 8,057 ticks, with no provenance errors. Six goals, one fall and 25 acquisition stops remain in the record. The later description of 32 null/no-physics episodes is incorrect.

The six eligible seed-13 windows give healthy off/gate MSE 0.00615464/0.00740920; moderate off/gate 0.01034463/0.00809921; severe gate/inverse 0.11926880/0.00722616. Severe off falls with 86/700 window ticks and null primary. No multi-seed inference is justified. Registered video was only for seed 11, so no saved seed-13 success video exists.

New run `20261129T195331Z_2da9b7` uses `c122f96` and seeds 44, 60, 95, 104, 125. The initial immutable snapshot `89732945` is preflight only; provider `dc9r71hs0dda0z` is a fresh Secure RTX 6000 Ada allocation at $1.09/hour, independently RUNNING at November 29, 11:58:53 PT. At the fixed later cutoff `0bf47758` (12:16:06 PT), all seven seed-44 cells are independently reread: 6,396 ticks, five goals, two falls, five eligible windows. Both healthy and moderate pairs reach the goal; moderate gate MSE is 23.4% lower on this seed. Severe off and gate both fall (87/700 and 107/700 window ticks; null primaries), while inverse reaches the goal with primary 0.00909832. The remaining four seeds are pending at this cutoff. Preserve the gate failure and keep the controller frozen. This amended start-pose cohort is separate development evidence, not a held-out navigation test. Do not pool it with the original cohort or change its executing source. The complete candidate-pose ranking is not archived, and the new abort command has an independently demonstrated process-lifecycle defect; see the protocol review.

Original B6 and both earlier B2 allocation closeouts are reconciled, totaling $3.420181778 posted project GPU compute with earlier allocations and screen. The new attempt’s final cost and EXITED remain pending. Billing readiness is unchanged and refresh remains conditional on a launch after Sunday November 29 at 19:14 PT. All pod operations remain with Prasuna.

## 5. Immutable provenance

| Evidence | Revision |
| --- | --- |
| Executed nine-episode runtime | `3e76c94525952cd1c6ed0b3b455759a06809bc2e` |
| Screen scientific results | [`756b9c97887a0c97301f8fc227c9c4c25e2c5254`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c97887a0c97301f8fc227c9c4c25e2c5254/results/g3_screen_20261129T035505Z_2183bc) |
| Historical all-joint audit correction | `b0abafeae365b87a61784c8793dfed7302e01a57` |
| Held-out registration | `1b0c7657a3e67432716319f9d354eec537ce2918` |
| Complete held-out walking-bench results | `53e724b3cb365d902c0b77d2ef15e1466e548dd7` |
| Gate-rule diagnostic | `70d919c489b16dfd5a32c969f5aaccaf1683b550` and [issue #53](https://github.com/pchatla-arch/anticipatory-balance/issues/53#issuecomment-7250183693) |
| Original B2 terminal results | `a4b07195af9556624584d07a1128d8c26df36006` |
| Amended runtime / initial results | `c122f96ec179c8bc71775872c3018909b4c57786` / `897329452f68829b5bbc2d20dd24d05d4f919843` |
| First B2 failure evidence | [`24c554d59398577208f7a3c4835ee552b60cd0e0`](https://github.com/pchatla-arch/anticipatory-balance/tree/24c554d59398577208f7a3c4835ee552b60cd0e0/results/g3_b2_20261129T053521Z_d8c32e) |

The new readback files record individual Git blob identities and content hashes. Full raw navigation traces stay in the immutable results snapshot; no controller or simulator is rerun to perform these audits. All current edits and evidence belong on [PR #54](https://github.com/pchatla-arch/anticipatory-balance/pull/54); the original audits and source pins remain available.

## 6. Final amended closeout — November 29, 2026

- [Immutable terminal results](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7) and [terminal trace audit](review_audits/2026-11-29/g3_b2/attempt3_terminal_trace_summary.json): 35/35, 33,856 ticks, 26 goals, nine falls, 26 eligible windows. No acquisition stops, timeouts, configured contacts or nonfinite records. Seed 44 local-script readback retained; remaining 28 connector-side equivalent, full traces and hashes checked. Moderate gate-off difference −0.00227376 m²/s² (n=5, four favor gate); severe off/gate/inverse falls 5/5, 4/5, 0/5 with eligible n=0/1/5. No severe off-based primary contrast. Separate geometry-selected development cohort, not held-out navigation. Four configured contact pairs at control endpoints only.
- [Final posted provider/billing receipt](review_audits/2026-11-29/provider/B2_ATTEMPT3_FINAL_BILLING.json): stop 21:35:40 UTC, independent EXITED 21:44:54 UTC, deletion 22:50:06 UTC; 23:11 UTC GET 404 consistent with deletion. Amended GPU $1.871898165, disk $0.012152778 separately; cumulative attributed GPU $5.292079943, excluding storage and nine unassigned allocations. No readiness refresh, pod operations, new physics or source changes.
- [Publication evidence index](PUBLICATION_EVIDENCE_INDEX.md), [video integrity receipt](review_audits/2026-11-29/g3_b2/attempt3_seed44_video_metadata.json) and [current manuscript](Course_Report_20261127_Draft.md). All seven seed-44 video hashes and sample counts match; metadata verification is not visual decoding. The repository review PDF remains historical; author-review edition delivered separately with prominent plots and frozen/dynamic controller distinction. Author approval and repository release remain separate from experiment closeout. The original 72-episode study remains unexecuted. No further run required for this closeout.
