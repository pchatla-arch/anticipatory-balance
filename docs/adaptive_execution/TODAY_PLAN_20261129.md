# G3-B2 review and execution plan — Sunday, November 29, 2026

**Owner of all pod operations: Prasuna.** This plan records source review, local analysis of published evidence, report updates and read-only provider/billing checks. It does not authorize assistant pod operations or a physics rerun.

## Historical launch decision (superseded by final closeout below)

Finish and independently audit the **already running amended start-pose cohort**, while incorporating the original batch's actual outcomes into the report. Keep the cohorts separate. The immediate experimental question is whether the revised starts let multiple paired seeds reach the registered tracking window and complete the route; the controller is frozen throughout this run.

## What has been checked and incorporated

The [full raw-trace reread](review_audits/2026-11-29/g3_b2/audit.md) at original-cohort terminal revision `a4b07195af9556624584d07a1128d8c26df36006` reads **32 traces, 8,057 ticks and 162 result blobs**. It confirms **25 early perception stops, six goals, one fall and three unexecuted records**, with no provenance errors. Six eligible tracking windows all come from seed 13. The report now includes the outcome table, the [35-cell figure](review_audits/2026-11-29/g3_b2/outcome_matrix.png), single-seed comparisons and explicit missingness.

The later PR #56 description of 32 null/no-physics episodes is contradicted by the raw traces. The 25 early stops are observed acquisition failures with missing tracking windows; the six goals and one fall are valid observed navigation outcomes. They remain part of the original cohort. The original 72-episode study is still distinct and unexecuted.

| Seed-13 comparison | Observed result | Interpretation limit |
| --- | --- | --- |
| Healthy gate vs off | MSE 0.00740920 vs 0.00615464; gate +20.4%; both goal | One paired scenario; healthy intervention cost remains |
| Gain 0.70 gate vs off | MSE 0.00809921 vs 0.01034463; gate −21.7%; both goal | One paired scenario; no population effect estimate |
| Gain 0.55 inverse vs gate | MSE 0.00722616 vs 0.11926880; inverse −93.9%; both goal | Additional descriptive contrast, n = 1 |
| Gain 0.55 off | Fall after 286 ticks; 86/700 window ticks | Null primary; cannot rank against complete windows |

Primary eligibility remains complete, finite, fall-free and configured-contact-free `[200,900)` coverage, regardless of timeout. Contact scope is the four configured body pairs at control endpoints. These are simulation findings, not hardware or general reliability claims.

## Today's run: verified identity

| Item | Recorded value |
| --- | --- |
| Run | `20261129T195331Z_2da9b7` |
| Runtime | `c122f96ec179c8bc71775872c3018909b4c57786` |
| Plan SHA-256 | `b703a89d2b6a7fb820175d24e23f8ca582ff386a58a9ae715f09da8b68989a56` |
| Cohort | Seven cells × seeds 44, 60, 95, 104, 125 = 35 scheduled records |
| Horizon and window | 1,600 ticks; `[200,900)` unchanged |
| New allocation | `dc9r71hs0dda0z`, Secure RTX 6000 Ada, $1.09/hour |
| Provider start | November 29, 11:52:37.870 PT |
| Independent provider observation | RUNNING at 11:58:53 PT |
| Initial published snapshot | `897329452f68829b5bbc2d20dd24d05d4f919843`: preflight, zero completed episodes |
| Videos | Seed 44 only, seven arms |

The [protocol review](review_audits/2026-11-29/G3_B2_PROTOCOL_REVIEW_20261129.md) verifies that the evaluator, controller, checkpoint and frozen heuristic did not change. This revised cohort conditions on initial bearing, after acquisition failures were observed. It is a separate development experiment, not a held-out navigation test or evidence of arbitrary-heading recovery. The full candidate reset-pose scan is not archived in `c122f96`; retain the five selected pose records and publish the original scan if available, without inventing its provenance.

## First complete seed checked — cutoff 12:16:06 PT

At immutable results `0bf477581c83ad6fd596921774a067a516f8ef0c`, the [full seed-44 readback](review_audits/2026-11-29/g3_b2/attempt3_seed44_0bf4775.md) verifies **7/35 records, 6,396 control ticks and 37 result blobs**, with no provenance errors. Outcomes are **five goals and two falls**, with five eligible primary windows and no early acquisition stop, timeout, configured contact or nonfinite episode. All five selected pose checks pass; this does not guarantee later outcomes.

| Seed-44 cell | Outcome | Ticks | Eligible primary MSE |
| --- | --- | ---: | ---: |
| Healthy off / gate | Both goal | 1,070 / 1,071 | 0.00565310 / 0.00539213 |
| Gain 0.70 off / gate | Both goal | 1,201 / 1,138 | 0.01604054 / 0.01228799 |
| Gain 0.55 off / gate | Both fall | 287 / 307 | Both null: 87/700 and 107/700 window ticks |
| Gain 0.55 inverse | Goal | 1,322 | 0.00909832 |

The moderate gate lowers MSE by 23.4% on this one seed. **The frozen gate fails under severe loss while inverse reaches the goal.** Preserve those falls as valid scientific outcomes. There is no severe eligible primary pair, and the original-cohort seed 13 is not pooled with this cohort. Today's next scientific checkpoint is the remaining four registered seeds (28 records), with the controller held fixed so recurrence can be assessed. This review has a fixed first-seed cutoff; later progress requires a new independent readback.

## Work sequence for today

| Priority and timing | Work | Concrete completion check |
| --- | --- | --- |
| 1. Complete now | Publish original-batch results in the manuscript, PDF, tracker and handoff | All 32 observed records plus three missing records accounted for; figures and tables match the independent readback |
| 2. Complete seed-44 block — checked | Start-pose output, source/plan and all 6,396 raw ticks verified | Five goals and two valid severe-fault falls; five eligible windows; all seven outcomes retained |
| 3. During the current batch | Review published episodes in registered order; retain falls, contacts, timeouts and incomplete windows | Every comparison uses validated same-seed records; eligible denominators stay explicit; no controller tuning or source checkout during execution |
| 4. At the batch terminal state | Read all published traces, verify provider EXITED independently and reconcile the allocation | Scientific outcome, provider status and posted-versus-estimated cost each have their own evidence |
| 5. After readback today | Add amended-cohort tables, paired differences and actual seed-44 video where published | Report this cohort separately; any incomplete final seed stays incomplete; regenerate and inspect the PDF |

The recorded supervisor deadline is **15:51:37 PT**. Its normal admission test stops starting another episode around **15:09:37 PT**: provider minute 239 minus 30 minutes reserved for publication and a 12-minute episode allowance. This is earlier than the protocol prose's minute 225. These are recorded supervisor limits, not a guaranteed completion time or an independently verified provider-side scheduled stop. At $1.09/hour, a full four-hour allocation would be $4.36 GPU compute, excluding storage. The manifest retains a $4.50 new-compute and $10.00 cumulative compute ceiling.

The first healthy pair has passed acquisition and the complete first seed is audited. If later seeds expose repeated acquisition failure, the assistant will report that precondition problem for Prasuna to assess; it will not operate the pod. The observed severe gate fall is an experimental outcome to retain, not a reason to silently retune the running comparison. A complete current cohort is useful even if some methods fail, provided all outcomes and missingness are preserved. If several seeds provide eligible windows, report paired effects with their actual sample counts; five seeds still do not establish rare-failure reliability.

## Code-review item to repair separately

The new `abort` command does not reliably stop the active stage. Each stage starts a separate process session, while `abort` kills only worker/monitor process groups; a harmless local process-tree test confirmed the child can survive. It also lacks PID start-time identity checks. This command should not be described as verified clean cancellation. Repair and validate it in a separate development revision; do not change the currently executing checkout. The current run's ordinary worker/monitor path is a separate mechanism. No stop request was issued in this review.

The manifest's `USER_CONFIRMED_API_UNAVAILABLE` concerns account-wide pod listing. It does not establish whether a provider POST stop would succeed, and the available records do not independently establish a provider-side scheduled stop. Final status must come from a fresh provider GET or a preserved authentic terminal receipt.

## Billing and closeout

The [fresh provider/billing receipt](review_audits/2026-11-29/provider/B2_PROVIDER_BILLING_195853Z.json) confirms the original B2 pod was stopped and later deleted; attempt 3 is a new allocation. Ten historical allocations, the screen and both earlier B2 attempts total **$3.420181778 posted GPU compute**, excluding storage. Original B6 is resolved. The new allocation has no posted charge in the initial query; that means billing is unposted, not zero cost.

`G3_BILLING_READINESS_20261128.json` remains unchanged. Refresh only for a user launch after **Sunday, November 29 at 19:14 PT** (November 30 at 03:14 UTC). Merely passing that time while this run continues does not require a refresh. Current-run monitoring and final evidence closeout remain read-only with respect to pod operation.


## Terminal amended cohort — November 29, 13:44 PT provider observation

All 35 scheduled records published at [terminal revision `22a0746b`](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7). The [trace summary](review_audits/2026-11-29/g3_b2/attempt3_terminal_trace_summary.json) and [CSV](review_audits/2026-11-29/g3_b2/attempt3_terminal_trace_summary.csv) account for 33,856 ticks, 26 goals, nine falls, 26 eligible windows and no acquisition stops, timeouts, configured contacts or nonfinite records. All five healthy and moderate arms per method reach the goal. Moderate gate-off mean paired MSE difference −0.00227376 (n=5, four favor gate; SD .00399447); severe off/gate/inverse falls 5/5, 4/5, 0/5. Severe primary eligible n=0/1/5 respectively; no severe off-based eligible pair. The one surviving gate/inverse contrast is descriptive n=1, seed 104. No pooling with original cohort. Full trace hashes checked, seed 44 retained from unchanged prior local audit, raw configs and manifests match; later per-episode status checked against published audit. Local GitHub DNS unavailable, so later readback used connector-side equivalents. Paper source updated at `af87dbcc`; the earlier PDF is stale and needs regeneration and visual QA. The provider [receipt](review_audits/2026-11-29/provider/B2_ATTEMPT3_EXITED_2144Z.json) records independent EXITED and stop 13:35:40 PT. Final billing is pending stop-hour posting; do not treat partial charge as full. No pod operations or new physics, held-out access, or readiness refresh. No further GPU run needed to close this allocation.

Follow-up: all 28 later direct raw status blobs now checked with zero mismatches; [outcome matrix](review_audits/2026-11-29/g3_b2/attempt3_outcome_matrix.svg) published. Latest report source includes figure link and status checks. Partial billing increased to $1.116522413 GPU at 21:54:11 UTC, still missing stop-hour bucket. PDF remains stale; no independent rebuild or visual QA in this session (local GitHub DNS unavailable).

**22:00 UTC follow-up:** [All seven seed-44 MP4 files](review_audits/2026-11-29/g3_b2/attempt3_seed44_video_metadata.json) independently fetched at immutable terminal revision; Git blob hashes, byte sizes, H.264 track and recorded sample counts all match. No decode or visual content validation. [Latest provider/billing readback](review_audits/2026-11-29/provider/B2_ATTEMPT3_BILLING_220005Z.json) independently confirms EXITED, $1.208132979 partial posted GPU; stop-hour still pending. Report source and ledger updated. Existing review PDF remains stale because the local environment cannot retrieve the repository/figure assets (GitHub DNS unavailable; direct raw-source retrieval also failed). No new physics, no pod operations, no readiness refresh.


## Final billing and publication handoff — 15:11 PT

Amended 35/35 scientific closeout, prior provider EXITED and final billing reconciliation complete. [Receipt](review_audits/2026-11-29/provider/B2_ATTEMPT3_FINAL_BILLING.json): provider stop 13:35:40 PT, prior independent EXITED 13:44:54 PT, delete 14:50:06 PT, current GET 404 expected. Final observed GPU $1.871898165; disk $0.012152778 separately; cumulative attributed GPU $5.292079943. No new compute required. The [publication evidence index](PUBLICATION_EVIDENCE_INDEX.md) and README retain original records and videos. Final report is for author review; the older repository PDF is not the terminal edition. Keep the original 32/35 cohort and unexecuted 72-episode registration separate. No pod operations, new physics or readiness refresh.
