# G3-B2 attempt 3 protocol review — November 29, 2026

## Scope and disposition

This review compares the user-operated attempt 2 source, `b1270707e951c903be8a5f9e66dfdf85139dc4c6`, with Claude's revised attempt 3 source, `c122f96ec179c8bc71775872c3018909b4c57786`. It reads immutable repository objects and performs local plan-validation and harmless process-lifecycle checks. It does not run the robot simulator, change the executing checkout, or operate a pod.

The geometry restriction is a reasonable way to define a **forward-facing development experiment**, provided that its scope and revision are reported. It is not a completed result or a repair of the original arbitrary-heading cohort. The new `abort` implementation has a verified process-lifecycle defect and must not be described as a verified clean cancellation mechanism.

Sources:

- [Complete source comparison](https://github.com/pchatla-arch/anticipatory-balance/compare/b1270707e951c903be8a5f9e66dfdf85139dc4c6...c122f96ec179c8bc71775872c3018909b4c57786).
- [Attempt 3 plan](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96ec179c8bc71775872c3018909b4c57786/docs/adaptive_execution/G3_B2_MULTISEED_20261129.json), [start-pose guard](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96ec179c8bc71775872c3018909b4c57786/scripts/check_g3_start_poses.py), and [launcher](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96ec179c8bc71775872c3018909b4c57786/scripts/run_g3_screen.py).
- [Published attempt 3 manifest and launch receipt](https://github.com/pchatla-arch/anticipatory-balance/tree/897329452f68829b5bbc2d20dd24d05d4f919843/results/g3_b2_20261129T195331Z_2da9b7).

## What changed

Only three files differ between these runtime sources: the registered plan, the new start-pose checker, and the launcher. The evaluator, frozen policy, telemetry, estimator, controller, fault injection, and metric window are unchanged.

| Item | Attempt 2 | Attempt 3 |
|---|---|---|
| Seeds | 11, 12, 13, 14, 15 | 44, 60, 95, 104, 125 |
| Start condition | Original reset draws | Selected by initial bearing to the cylinder |
| Cells | Seven per seed | Same seven per seed |
| Planned episodes | 35 | 35 |
| Horizon | 1,600 ticks | 1,600 ticks |
| Fault window | `[200,900)` | `[200,900)` |
| Videos | Seven seed-11 arms | Seven seed-44 arms |
| Runtime pose guard | None | Refuse a selected seed with absolute initial bearing above 0.30 rad |
| Maximum new GPU compute | $4.50 | $4.50 |
| Cumulative dollar cap in plan | $8.00 | $10.00 |
| Wall ceiling | 240 minutes | 240 minutes |

Local execution of the immutable launcher's **plan-validation functions only** passes for the revised plan: 35 unique arms, exactly the five stated seeds, seven video arms, 1,600 ticks, and the unchanged 700-tick window. Its exact plan SHA-256 is `b703a89d2b6a7fb820175d24e23f8ca582ff386a58a9ae715f09da8b68989a56`; this matches the published attempt 3 execution manifest.

The selected-seed guard constructs the same reset environment configuration as the evaluator: episode length, zero impact reset perturbation, distant impact time range, disabled impact autoreset resampling, enabled static cylinder at the registered x position, JAX implementation, and telemetry enabled. It evaluates reset geometry without a policy rollout. The worker does not explicitly force a CPU backend for this guard; the tool's ability to run on CPU should not be confused with proof that the pod's invocation used CPU.

## Required correction to the attempt 2 narrative

The plan's attempt log, new checker docstring, and [PR #56 relaunch comment](https://github.com/pchatla-arch/anticipatory-balance/pull/56#issuecomment-7253028096) say that all 32 prior episodes were null/no-physics runs. The published evidence contradicts that statement:

- **25** episodes stopped after **30 actual control/physics steps** because no depth obstacle was confirmed.
- **Six** seed-13 episodes reached the goal and have complete eligible windows.
- **One** seed-13 severe correction-off episode fell after 286 ticks and has only 86/700 fault-window ticks.
- **Three** registered seed-15 severe arms were unexecuted.

The [terminal evidence](https://github.com/pchatla-arch/anticipatory-balance/tree/a4b07195af9556624584d07a1128d8c26df36006/results/g3_b2_20261129T054246Z_29878b) and [prior terminal readback](https://github.com/pchatla-arch/anticipatory-balance/blob/304190a1b5a0eeaa3d4cd5919f1354088ab410a1/docs/adaptive_execution/review_audits/2026-11-28/g3_b2/b2_terminal_readback.json) record 32 published episodes and 8,057 control ticks. The separate full reread performed in this review session should be used for the current numerical table.

The evaluator calls `step_fn(state, action)` and records its result for ticks 0–29 before checking the no-confirmed-obstacle stop at tick 30. Therefore, even the 25 early stops contain 0.6 simulated seconds of physics; they have **no fault exposure**, rather than no physics. Seed 13's successful acquisition also means the initial-heading hypothesis is not an exact outcome classifier.

Retain all 32 records as attempt 2's registered development evidence. Report the 25 perception-acquisition failures in the original cohort's outcome denominator and the six eligible windows separately. Do not silently discard the cohort or relabel it as missing infrastructure. Do not pool its selected surviving seed-13 trajectories with attempt 3 as a five-seed result.

## What the terminal integrity check proves

Attempt 2's [published terminal status](https://github.com/pchatla-arch/anticipatory-balance/blob/a4b07195af9556624584d07a1128d8c26df36006/results/g3_b2_20261129T054246Z_29878b/screen_status.json) reports `FAILED_OR_PARTIAL`, with error `Source, frozen heuristic or plan changed before episode`, before the three seed-15 severe arms.

The corresponding guard combines four conditions: HEAD differs from the manifest; tracked files are dirty; the frozen heuristic hash differs; or the plan hash differs. It emits one combined message. The published status does **not** identify which condition triggered. Claude's comment reports an operator checkout, which is consistent with the error, but the archived status alone does not independently establish that exact cause. Preserve that distinction in the report.

Operational consequence: leave a running checkout untouched. Future source changes belong in a separate checkout or later registered attempt. A seed-major loop does not guarantee complete seeds: an integrity, software, or time-budget stop can interrupt a seed, as attempt 2 demonstrates. Always report the actual per-cell denominators and missing arms.

## Revised seed selection and scientific scope

The revised plan states that seeds 11–140 were scanned using reset geometry and that the five smallest absolute cylinder bearings, each at most 0.15 rad, were selected. The five recorded bearings are −0.074, −0.079, +0.125, +0.095, and −0.084 rad. This restricts the start distribution substantially compared with a uniformly randomized initial heading.

The full candidate scan/start-poses table named by the plan is absent from the `c122f96` repository tree. The code only checks the selected seeds against a 0.30-rad acceptance limit; it does not independently reconstruct the 130-candidate ranking or enforce the tighter 0.15-rad selection rule. Consequently, this review verifies the committed selected list, the executed plan hash, and the checker logic, but **does not independently verify the complete candidate ranking**. Preserve or publish the original scan if the paper claims that exact ranking was verified.

The seed amendment was committed after the first observed acquisition failures and before the new seeds' GPU rollouts. It is an amended development protocol using a stated geometric precondition. Successful outcomes would support comparisons among methods **within these five forward-facing starts**. They would not establish general navigation reliability from arbitrary orientations, validate an active visual-search strategy, or constitute a new held-out navigation test.

Initial bearing is an evaluator-side selection criterion using known scene geometry. Keep it disclosed separately from the online controller's depth-only obstacle estimate. A passing pose check is also not proof of successful depth detection; the first complete episode must show actual acquisition and full fault-window coverage before scientific comparisons are reported.

## Process-lifecycle finding: `abort` can leave computation running

The new `abort` command reads the recorded worker and monitor PIDs, signals their process groups, and then removes their ability to supervise the episode. However, `run_command` starts every stage with `start_new_session=True`. An active evaluator therefore has a distinct process group from the worker. Default SIGTERM kills the worker without running Python exception/finally cleanup, and signaling the worker's group does not signal the evaluator's group.

A safe local test extracted the exact `c122f96` `run_command` function and launched a harmless sleeping Python child in a temporary directory. The worker and stage had different process groups. SIGTERM to the worker group produced worker exit −15 while the stage remained alive. The test then explicitly terminated its temporary child. No simulator, GPU, credentials, or pod was involved.

The new abort command also lacks the recorded start-time identity check used by launch's active-worker guard. A stale PID record can therefore target a reused process identifier. Further, `pod_stopped_by_abort` records the requested boolean without using `stop_pod`'s return value; it is not a provider EXITED receipt.

**Disposition:** do not advertise this `abort` implementation as a verified clean cancellation, especially if a stage is active. Repair it in a separate future revision by tracking the live stage's identity and process group, coordinating termination and publication, retaining a shutdown guard until completion, checking PID identity, and reporting actual provider-stop results. Do not change the currently running attempt to install that repair. Prasuna retains all decisions and actions concerning pod operation.

## Actual attempt 3 timing and budget

The immutable launch receipt identifies pod `dc9r71hs0dda0z` at **$1.09/hour**, with provider start **November 29, 11:52:37.870 PT** and launch at **11:53:31 PT**. This is distinct from the suggested $0.69/hour A6000 example. The receipt's deadline is **15:51:37.870 PT**.

Under the full four-hour limit, `budget_deadline` subtracts one minute for provider latency, and the worker reserves 30 minutes for publication/shutdown plus a 12-minute later-episode allowance. Thus the last normal admission point is approximately **197 minutes after provider start: 15:09:37.870 PT**, not the plan prose's minute 225. A four-hour GPU allocation at this recorded rate is $4.36 before storage; this is a ceiling calculation, not a charge or promise that all 35 episodes will finish.

The copied billing receipt remains the November 28 19:14 PT observation, within its 24-hour age limit at this launch. Its prior dollar/hour fields predate the intervening attempts, so they must not be presented as a fresh cumulative ledger. Follow the user's instruction to leave `G3_BILLING_READINESS` unchanged for this before-cutoff launch; publish actual current billing separately. Do not interpret the age check as a current-spend reconciliation.

The ownership field `USER_CONFIRMED_API_UNAVAILABLE` means the account-wide **list-pods** endpoint returned 401/403 and the operator confirmed exclusivity. Single-pod GET validation occurs before this step. The stop helper uses single-pod GET/POST with three retries and has no CLI fallback. The ownership field neither proves stop permission missing nor proves an eventual stop will succeed. The published stop mechanism is a pod-side monitor plus operator readback. A shell `sleep`/stop command on that same pod is not an independently verified provider-side schedule. Only a subsequent provider EXITED read establishes shutdown.

## Today's bounded review sequence

1. Preserve and incorporate attempt 2's complete recorded outcomes, six eligible windows, terminal missingness, and reconciled spend. Correct the all-null/no-physics description in the current report/handoff without rewriting immutable runtime evidence.
2. Treat attempt 3 as the separately amended, geometry-conditioned cohort at its published source/plan hashes. Check published preflight/start-pose records and the first actual episode for confirmed depth acquisition, finite tracing, and fault-window coverage.
3. As episodes publish, retain every outcome and compare methods only on eligible same-seed windows; report acquisition failures, falls, timeouts, and unexecuted arms explicitly. Passing a health/reference episode is not evidence that every method/seed succeeds.
4. After the run ends, independently obtain provider EXITED, reread the final published traces, reconcile charges, and add only supported attempt 3 results to the paper. Keep the original 72-episode registration separate.
5. Prepare any cancellation-tool repair separately after this running experiment; do not launch, stop, restart, or change its source as part of this review.
