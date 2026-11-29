# G3-B2: complete published-trace readback and cohort correction

**Review date:** November 29, 2026 Pacific. **Scope:** data analysis only; no physics rerun or pod operation. The original development cohort and the subsequently revised initial-pose cohort are reported separately.

## What attempt 2 actually established

The final [immutable result revision `a4b0719`](https://github.com/pchatla-arch/anticipatory-balance/tree/a4b07195af9556624584d07a1128d8c26df36006/results/g3_b2_20261129T054246Z_29878b) contains **32 of 35 registered episode records, 8,057 control ticks, 25 early perception stops, six goal completions and one fall**. Three seed-15 severe-fault cells were not executed. No recorded episode has a configured cylinder-contact or nonfinite flag. The six complete eligible tracking windows are all from **seed 13**. These observations do not support a five-seed tracking estimate or a population reliability claim.

This review runs `scripts/readback_g3_primary.py` locally over **every published trace at the final immutable revision**, rather than composing a new summary solely from earlier audit outputs. It recomputes all 162 consumed result-blob hashes, checks the pinned runtime and plan, validates contiguous ticks and episode configuration/status, and recomputes tracking from the post-step body velocity and the command applied at that tick. The result has `errors: []`; exit code 2 reflects the three unexecuted scheduled episodes. All 32 existing outcome/tick/coverage records agree with the previous terminal CSV. The maximum absolute primary-MSE difference is **2.498e-16**, consistent with summation rounding. See [complete JSON](attempt2_full_readback.json), [episode CSV](attempt2_full_readback.csv) and [computed summary](attempt2_summary.json).

![G3-B2 attempt 2 outcomes by registered cell and seed](outcome_matrix.png)

*Six goal completions (G), 25 early perception stops (E), one fall (F), and three unexecuted cells (U). Hatching distinguishes missing outcomes from observed failures. All six eligible primary windows are from seed 13. [Vector PDF](outcome_matrix.pdf), [plot provenance](outcome_matrix.provenance.json), [reproduction script](plot_outcome_matrix.py).*

### Registered outcomes and missingness

| Cell | Registered | Published | Early perception stop | Goal | Fall | Unexecuted | Eligible primary |
|---|---:|---:|---:|---:|---:|---:|---:|
| Healthy, correction off | 5 | 5 | 4 | 1 | 0 | 0 | 1 |
| Healthy, gate | 5 | 5 | 4 | 1 | 0 | 0 | 1 |
| Gain 0.70, correction off | 5 | 5 | 4 | 1 | 0 | 0 | 1 |
| Gain 0.70, gate | 5 | 5 | 4 | 1 | 0 | 0 | 1 |
| Gain 0.55, correction off | 5 | 4 | 3 | 0 | 1 | 1 | 0 |
| Gain 0.55, gate | 5 | 4 | 3 | 1 | 0 | 1 | 1 |
| Gain 0.55, inverse | 5 | 4 | 3 | 1 | 0 | 1 | 1 |
| **Total** | **35** | **32** | **25** | **6** | **1** | **3** | **6** |

The 25 early stops execute 30 control ticks each and observe zero of the 700 reference/fault-window ticks. They remain observed perception-acquisition failures in the end-to-end development record. The three unexecuted cells are missing outcomes, not failures or successes. The terminal worker state is `FAILED_OR_PARTIAL`; its integrity guard reports that source, frozen heuristic or plan changed before the next episode. That combined message does not identify which input changed. Every published episode still passes conformity checks against the recorded `b1270707` source and its plan.

### Seed 13: descriptive tracking and task outcomes

Primary eligibility requires a complete, finite, fall-free, configured-contact-free `[200,900)` window. Timeout does not withhold a primary. Healthy cells use that same interval as a reference window. There are no timeouts in this attempt.

| Seed-13 cell | Outcome | Control ticks | Window coverage | Primary forward MSE (m²/s²) | Bench-convention capped planar loss |
|---|---|---:|---:|---:|---:|
| Healthy, correction off | Goal | 1,115 | 700/700 | 0.00615464 | 0.01418966 |
| Healthy, gate | Goal | 1,128 | 700/700 | 0.00740920 | 0.01577059 |
| Gain 0.70, correction off | Goal | 1,049 | 700/700 | 0.01034463 | 0.02083512 |
| Gain 0.70, gate | Goal | 1,088 | 700/700 | 0.00809921 | 0.01706109 |
| Gain 0.55, correction off | Fall | 286 | 86/700 | — | 3.66078243 |
| Gain 0.55, gate | Goal | 1,538 | 700/700 | 0.11926880 | 0.15120439 |
| Gain 0.55, inverse | Goal | 1,103 | 700/700 | 0.00722616 | 0.02010443 |

On this single scenario, the gate increases healthy forward MSE by **20.38%** and reduces moderate-fault MSE by **21.71%** relative to correction off; all four episodes reach the goal. Under severe gain loss, correction off falls before a complete window, while gate and inverse both reach the goal. The inverse has **93.94% lower forward MSE than the gate** in this one seed; that additional descriptive contrast is not the registered off-baseline paired comparison. No valid severe off-versus-adaptive primary difference exists because the off window is incomplete. Its capped planar value includes the registered missing-window penalty and is not observed forward MSE. No bootstrap interval or significance claim is reported with only one eligible scenario.

### Correction to the later launch narrative

The [PR #56 follow-up](https://github.com/pchatla-arch/anticipatory-balance/pull/56#issuecomment-7253028096) and the later `c122f96` plan describe attempt 2 as 32 null episodes with no physics. **The raw evidence contradicts that description:** seed 13 contains seven executed episodes, six goal completions, one fall and six complete tracking windows. Even the early-stop traces contain 30 control ticks. The published attempt-2 record must therefore be retained as a failed/partial end-to-end development cohort with useful single-scenario execution evidence. It can be excluded from an explicitly redefined aligned-start cohort, but its observed outcomes cannot be erased or relabeled as unexecuted.

## Attempt 3 is a separate, revised initial-pose cohort

The [initial result snapshot `8973294`](https://github.com/pchatla-arch/anticipatory-balance/tree/897329452f68829b5bbc2d20dd24d05d4f919843/results/g3_b2_20261129T195331Z_2da9b7) publishes a launch at **November 29, 11:53:31 PT** using runtime `c122f96ec179c8bc71775872c3018909b4c57786` and seeds **44, 60, 95, 104, 125**. Its initial stage is `preflight`, with zero attempted/completed episodes and no published episode traces at that revision. This is an initial snapshot, not a claim about later live progress. [Verified launch/plan snapshot](attempt3_launch_snapshot.json).

The revised plan states that its seeds were selected by geometric bearing to the cylinder without using new trial outcomes, after the original cohort exposed acquisition failures. The complete candidate reset-pose scan for seeds 11–140 is not archived at `c122f96`, so this review does not independently reproduce the selection of the five smallest absolute bearings. Verification of the five selected poses is a separate check and does not establish the ranking of the unarchived candidate pool. The revised rule changes the evaluated start-state distribution. The five aligned-start seeds form a separate development cohort; they must not be pooled with the original random-heading cohort or called a held-out navigation test. Preserve the executed manifest unchanged and correct its inaccurate historical narrative in the report and review record.

## Provenance and reproduction

- Runtime for attempt 2: `b1270707e951c903be8a5f9e66dfdf85139dc4c6`.
- Attempt-2 plan SHA-256: `3521a99d0a831115d143083f01d2df1c1aab08efc259acc2e2331958bca0f123`.
- Attempt-3 plan SHA-256: `b703a89d2b6a7fb820175d24e23f8ca582ff386a58a9ae715f09da8b68989a56`.
- Full-readback implementation SHA-256: `0954af477e831006187c49ee7e4dab5665dc1d2b463bfaf43b7d3e2f478efeb9`.
- All result-blob SHA-1/SHA-256 hashes and pinned-plan comparisons are recorded in the JSON receipts.
- Contact coverage is four configured torso/pelvis/thigh pairs at control endpoints; it does not establish full-body or substep clearance.

```bash
python3 scripts/readback_g3_primary.py \
  --revision a4b07195af9556624584d07a1128d8c26df36006 \
  --run-path results/g3_b2_20261129T054246Z_29878b \
  --output docs/adaptive_execution/review_audits/2026-11-29/g3_b2/attempt2_full_readback.json
# Expected exit 2: three scheduled episodes are unexecuted; errors=[]
python3 docs/adaptive_execution/review_audits/2026-11-29/g3_b2/plot_outcome_matrix.py
```
