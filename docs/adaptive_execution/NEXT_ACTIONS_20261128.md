# Next actions after the completed G3 screen

**Updated November 28, 2026 Pacific.** Current evidence and paper are ready for review. The proposed next GPU experiment is **PROPOSED / NOT_GPU_READY / NOT_EXECUTED**. This document is a plan, not a launch instruction or a claim that a follow-up succeeded.

## 1. Close and review the completed work

The nine-episode screen is published at scientific results commit `756b9c97887a0c97301f8fc227c9c4c25e2c5254`. The [external provider receipt](https://github.com/pchatla-arch/anticipatory-balance/blob/6279bb67b222297e815d63320714302c9d034206/results/g3_screen_20261129T035505Z_2183bc/external_provider_stop_receipt.json) confirms the experiment pod EXITED. GPU execution is finished; no new physics was used for the terminal-approach supplement.

Share the [current Claude handoff](CLAUDE_REVIEW_HANDOFF_20261128.md), paper, all-nine results and proposed plan. Reconcile concrete review findings into the manuscript and code, retaining every failure and the frozen 24-second endpoint. Check final course format, author details, references and the AI-use disclosure before submission. A separate raw-data recomputation is not a substitute for external peer review.

## 2. Why a single deadline diagnostic is proposed

The [terminal-approach analysis](review_audits/2026-11-28/g3_screen/TERMINAL_APPROACH_ANALYSIS_20261128.md) finds that healthy/off, its repeat, healthy/heuristic and moderate/heuristic each continue approaching the goal over all of the last 100 ticks. Their observed final distances are 0.407, 0.376, 0.506 and 0.371 m, outside the 0.20 m goal radius. None of these four terminal windows contains a recorded fall, configured contact, nonfinite state or zero forward command.

This motivates checking whether the cap truncates a viable healthy route. It does not establish that extra time will succeed, and it does not isolate why the methods follow different paths. First decide whether 24 seconds is a hard mission requirement or merely an engineering limit. If it is a requirement, missing it remains a mission failure even if a later diagnostic reaches the goal.

## 3. Proposed frozen follow-up

| Item | Proposed value |
| --- | --- |
| Purpose | One development diagnostic of healthy route completion beyond the old cap |
| Number of episodes | Exactly one; no silent retry or success-seeking horizon extension |
| Plant / correction | Healthy gain 1.0, correction off; retain causal telemetry and shadow estimator |
| Seed | 20261128, matching the development screen |
| Horizon | 1,500 ticks / 30 simulated seconds at 50 Hz |
| Fixed components | Same frozen PPO, scene, depth geometry/rate, static-memory planner and 0.20 m goal radius; no retuning |
| Required endpoints | Explicit outcome and state at 1,200 ticks / 24 s, plus outcome through 1,500 ticks / 30 s; earlier termination retained |
| Added observability | Waypoint index and target coordinates at every tick, alongside existing commands, pose, telemetry, offsets and event flags |
| Analysis | Preserve first goal time, distances and trajectory, event/termination accounting, original-window diagnostics and source/data provenance |
| Interpretation scope | A new same-seed rollout; it is not an exact continuation of a saved state or an independent population trial |

A new rollout can differ from the previous one. No complete resumable simulator/controller state was saved for an exact continuation. The additional horizon therefore does not supply a counterfactual for the already observed timeout.

| New outcome | Permitted interpretation / next decision |
| --- | --- |
| Goal at or before 24 s | Additional replay variability; not evidence that extending the cap caused success |
| Goal after 24 s and by 30 s | Supports cap truncation in this new rollout; original 24-second failures remain unchanged |
| No goal by 30 s | Retain timeout and inspect route/heading/waypoint traces on CPU; do not keep extending until success |
| Fall, configured contact, nonfinite state or invalid trace | Retain the failure and stop; resolve the specific issue before proposing another run |

## 4. Work required before GPU readiness

The frozen evaluator rejects horizons above 1,200 ticks and the existing launcher enforces the nine-arm, 1,200-tick protocol. Passing `--steps 1500` to the old command is not a ready follow-up. Preserve those frozen guards and create a separately named protocol/profile with its own source freeze and audit rules.

Required CPU work is to implement the new named profile, add the two explicit endpoints and waypoint telemetry, extend the independent auditor for the new horizon, and verify malformed/missing records, early termination and deadline behavior. The supervisor needs the bounded lifecycle below, including publication of partial or failed evidence and an externally verified stop. Validate only the changed behaviors and required gates; no GPU run is needed for this preparation.

Before launch, freeze the manifest, controller/checkpoint hashes, source commit, episode count, endpoints and maximum spend. Recheck actual provider billing, current price and availability, single-project-pod status, publication access and external shutdown observation. Report a concrete readiness verdict and one verified launch command only after these conditions pass. The current request is to review and share results; this plan does not initiate that follow-up.

## 5. Budget boundary for any later decision

The completed-run receipt gives a conservative cumulative upper estimate of **$3.606013 and 5.226106 GPU-hours**, against the original **$4.44 and six GPU-hours**. This leaves at most approximately **$0.833987 and 46.43 provider minutes** within those caps. The elapsed-time estimate includes setup and the earlier lag reserve; it is not a final invoice and excludes storage. Partial billing records must not be used to enlarge this allowance.

One possible lifecycle, subject to fresh verification, is:

| Provider time from start | Maximum allocation |
| --- | --- |
| Minute 0–7 | Setup and preflight; stop if not ready by minute 7 |
| Through minute 14 | Finish the single rollout or stop physics at minute 14 |
| Minute 14–44 | Retain the existing 30-minute evidence-publication/shutdown reserve |
| Through minute 45 | Final one-minute guard and external EXITED verification |

At the previously observed $0.69/hour, 45 minutes would cost at most $0.5175 GPU compute, producing conservative cumulative upper estimates of $4.123513 and 5.976106 GPU-hours. This is a feasibility calculation, not a current price quote or authorization. Stop earlier when work finishes. If setup, publication or the price cannot fit the verified limits, do not allocate the pod under this plan.

A proposed 35-episode batch would take approximately 173 minutes of episode wall time using the completed full-length episodes' observed mean of about 296.6 seconds. That measurement includes per-episode initialization and compilation; shared setup and publication add further time. It does not fit the remaining allowance. Both that broader proposal and the original 72-row study require a new scope and budget decision; neither is run or implied by the current paper.

## 6. Action register

| Order | Deliverable | Current state / completion criterion |
| --- | --- | --- |
| 1 | Share current review packet with Claude | Prepared for Prasuna to share; no new external review claimed |
| 2 | Reconcile the independent review | Pending response; record each evidence-backed correction in PR #54 |
| 3 | Decide the role of the 24-second deadline | Pending research decision; preserve old outcomes regardless |
| 4 | Implement and CPU-check the named one-run profile | Proposed, not implemented or GPU-ready |
| 5 | Freeze source/protocol and issue readiness verdict | Pending CPU gates and fresh billing/lifecycle checks |
| 6 | Execute one diagnostic if subsequently authorized and ready | Not executed; publish every outcome and verify provider EXITED |
| 7 | Re-audit and update report | Conditional on new evidence; keep development and confirmatory claims distinct |
| 8 | Larger multi-seed/ablation/sensor-control study | Deferred; separately scoped and budgeted |

No reviewer or collaborator is assumed to have accepted an execution role. Keep all published changes, readiness decisions and resulting evidence linked from [PR #54](https://github.com/pchatla-arch/anticipatory-balance/pull/54) and the [experiment tracker](EXPERIMENT_TRACKER.md). The present paper can be reviewed and completed within its measured scope without buying additional GPU time.
