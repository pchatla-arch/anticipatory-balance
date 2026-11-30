# G3-B2 status and next actions

**Current plan: [Sunday, November 29 — results review and active amended cohort](TODAY_PLAN_20261129.md).** The original batch is terminal with 32/35 published; the new user-operated attempt uses seeds 44, 60, 95, 104 and 125. All current timing, review findings and closeout responsibilities are in that plan.

---

## Historical November 28 plan — superseded by the current plan above


**Updated November 28, 2026 Pacific.** Prasuna operates the pod. The assistant reviews source, audits published evidence and records provider/billing readback. No assistant pod launch, restart, stop or configuration change is part of this work.

## 1. Verified state

[PR #56](https://github.com/pchatla-arch/anticipatory-balance/pull/56) is merged into `oaa/s1b-analysis-s3-readiness-20261128` at `2dbd392f4829c93e5353edb2a97a528f8c89310a`. Reviewed head `b1270707e951c903be8a5f9e66dfdf85139dc4c6` contains the preflight test-plan isolation fix. Thirteen screen/lifecycle checks passed locally, and [GitHub CPU gates passed](https://github.com/pchatla-arch/anticipatory-balance/actions/runs/46230005876).

The user-specified immutable launch pin `82aed65d6a1fff80d4767ada6a53a60cb7dcb21d` predates that fix. Its published attempt `20261129T053521Z_d8c32e` failed preflight: the screen's nine-arm tests received the B2 35-arm plan. **Zero scientific episodes were attempted; all 35 remain unexecuted in that attempt.** Pod `li3vme0rdz31kd` is independently confirmed EXITED. Merging does not change an immutable checkout. The assistant has preserved the requested pin and reported this discrepancy; any subsequent execution must record its actual source and plan hash.

See the [closeout](G3_B2_CLOSEOUT_20261128.md), [ledger](gpu_ledger.md) and [review record](https://github.com/pchatla-arch/anticipatory-balance/pull/56#issuecomment-7251406705). The failure is a preflight/software result, not a navigation result.

**Subsequent user-operated run:** `20261129T054246Z_29878b` records the fixed `b127070` runtime and pod `wr7licaa7v04qh`, provider start 05:39:24.283 UTC at $0.69/hour. A read-only provider query at 05:50 UTC reports RUNNING. Results revision `4c3f8cb525e550bee8918587653a535c49671d1a` contains its first published episode; it stopped after 30 ticks because no depth obstacle was confirmed (no fall/contact, 0/700 fault-window ticks, no primary). The batch is incomplete. This observed new source does not rewrite the first attempt or imply that the assistant changed a launch pin. Final EXITED and full-batch readback remain pending. The closeout records both attempts separately.

## 2. Registered batch and interpretation

| Item | G3-B2 registration |
| --- | --- |
| Scope | Seven condition cells, five paired seeds 11–15, 35 episodes in seed-major order |
| Healthy | Correction off and frozen gate |
| Gain 0.70 | Correction off and frozen gate |
| Gain 0.55 | Correction off, frozen gate and bounded inverse |
| Horizon | 1,600 ticks / 32 seconds at 50 Hz |
| Fault/reference window | [200,900), unchanged from the screen; gain restoration at tick 900 |
| Primary eligibility | Every complete, finite, fall-free, contact-free window; timeout does not withhold primary |
| Separate outcomes | Falls, contacts, completion by the registered cap, final goal distance and incomplete-window coverage |
| Videos | Seed 11 only, as registered |
| Source of truth | Published execution manifest, per-episode manifests, full-rate traces and run status |

The [registered plan](G3_B2_MULTISEED_20261129.json) supersedes the previously proposed single 30-second diagnostic. The 1,200-tick screen horizon was too short for the healthy route: all three healthy episodes timed out while still approaching. Faster arrival by an over-speed uncorrected arm is not evidence of better navigation. The 1,600-tick cap addresses that limitation; completion is still an observed outcome, not a guaranteed result.

The 35-episode B2 batch and the original 72-episode navigation registration are separate. Neither may be declared complete from the nine-episode screen or a zero-episode preflight failure.

## 3. Billing and actual supervisor limits

Do not refresh `G3_BILLING_READINESS_20261128.json` unless the user plans to launch after **Sunday November 29, 2026 at 19:14 PT** (November 30 at 03:14 UTC). A read-only closeout billing query is not a readiness refresh. Never backdate a receipt or treat a new receipt as pod-operation authorization.

The merged B2 plan records a 240-minute ceiling, $4.50 maximum new compute and $8.00 cumulative compute cap, following the separate budget authorization recorded in PR #56. The earlier pin contains earlier limits; always use the executing manifest when interpreting a run. Costs in a failed-attempt ledger must remain separate from future batch costs. Posted charges and elapsed-time estimates are different fields; storage is separate.

The supervisor's operative new-episode admission limit is earlier than the plan's `launch_stop_minutes=225` prose. Under the full 240-minute allowance, it sets a deadline at provider minute 239, reserves 30 minutes for publication, and requires 12 minutes for the next episode. New episode admission therefore ends at about **provider minute 197**; physics is bounded by about minute 209. A shorter budget-derived deadline reduces these limits further. A partial last seed is possible and must be reported. No runtime/budget guard was changed in this review.

Use the guarded launcher path already selected by the operator. The plain fallback shell runner does not supply equivalent audit/publication/stop behavior. Do not relabel the fallback as the guarded supervisor.

## 4. Post-run evidence contract

After a user-operated attempt ends:

1. Read its published manifest and terminal status; retain every failure and all unexecuted episode IDs.
2. Independently query the matching provider pod and record EXITED with observation time. A worker completion or stop request alone is insufficient evidence.
3. Add a ledger row for that attempt. Keep the completed screen, failed preflight and subsequent batch distinct. The original B6 missing-row requirement is now resolved: ten historical receipt-matched starts have provider intervals and posted charges, the complete account query is reconciled by labeled scope, and the attributed subtotal is stated in the paper. Keep unassigned account scope and the active batch's final billing separately open.
4. Read the published `control_trace.jsonl` blobs at an immutable revision. Verify hashes, source/plan, IDs, tick coverage, numeric finiteness and the registered event fields.
5. Recompute primary tracking MSE for every eligible [200,900) window, including timeouts. Preserve the original screen's goal-gated values separately. A legitimate event after a complete clean window remains a full-episode outcome; it does not rewrite the earlier window. Invalid evidence/provenance is excluded from comparisons.
6. Report per-cell eligible denominators and same-seed pairs, retaining incomplete and failed cases in outcome tables. Five seeds support descriptive uncertainty, not a population-reliability claim.
7. Update PR #54's paper and figures only from the verified readback. Do not invent traces for the zero-episode attempt.

The existing hourly follow-up now carries this read-only pod policy and conditional closeout work. No separate run is authorized by that monitor.

## 5. Paper work completed and remaining

The current manuscript applies Claude's three corrections, leads with the n=8 walking bench and separately registered held-out split, cites the [gate-rule diagnostic](https://github.com/pchatla-arch/anticipatory-balance/issues/53#issuecomment-7250183693) and [held-out follow-up](https://github.com/pchatla-arch/anticipatory-balance/issues/53#issuecomment-7251121682), and names AI tools and their documented roles separately. The [bench/test/diagnostic readback](review_audits/2026-11-28/bench_test_gate_diagnostic_audit.json) and [screen readback](review_audits/2026-11-28/g3_screen/b2_eligibility_readback.md) provide provenance.

The PDF is a review document. Prasuna owns the course submission wording, final format and disclosure. The agreed title is retained; adding “Toward” is not decided by this edit. Current evidence supports simulation findings and specific limitations, not established broad reliability, physical hardware or trained-VLA results.
