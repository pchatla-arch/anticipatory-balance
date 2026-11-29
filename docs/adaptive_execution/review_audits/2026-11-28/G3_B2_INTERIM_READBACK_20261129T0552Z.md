# G3-B2 interim independent readback — November 28 Pacific / November 29 UTC

Status: ACTIVE, operator Prasuna. This is an interim evidence receipt, not a terminal closeout or launch authorization. Supersedes the single-diagnostic proposal as current execution status; the nine-row screen and original 72-row registration remain immutable and distinct.

## Published run and independent trace checks

- Run `20261129T054246Z_29878b`; provider pod `wr7licaa7v04qh`, Secure RTX A6000, $0.69/h, startedAt 2026-11-29T05:39:24.283Z. Authenticated GET during the 05:51 UTC check: RUNNING, uptime 728 seconds; no independent provider auto-stop verification. Estimate from uptime: $0.1395, not posted billing.
- Actual frozen source `b1270707e951c903be8a5f9e66dfdf85139dc4c6`; plan SHA256 `3521a99d0a831115d143083f01d2df1c1aab08efc259acc2e2331958bca0f123` independently recomputed from that source's plan file and matches published execution manifest. All 35 ordered arm IDs match registration. Checkpoint tree `14bd6650f06c4e3171b6e2d2403ef0da5d9dd3604709f0c22b488329dd0223de`. PR #56 merged at `2dbd392f4829c93e5353edb2a97a528f8c89310a` but the actual execution source is the above pinned revision.
- Immutable results revision for first arm `4c3f8cb525e550bee8918587653a535c49671d1a`; second arm `a49fc30736f4ca6fd9f1a5ae399d0daff48ffd26`. At the second revision, 2/35 complete, 33 not yet published as complete. Both seed 11 healthy arms are retained failures: `stop_no_confirmed_depth_obstacle`, 30 ticks each, seven camera frames with zero detections, zero recorded falls and configured contacts, no timeout, goal not reached, final distance about 5.411 m. Initial pelvis pose (-0.3514,-0.3728), yaw -2.5444 rad in both arms; commands initially yaw +0.5 rad/s and zero forward speed. Initial heading/field-of-view and acquisition timeout are plausible investigation targets, not established causes. Do not change the frozen running experiment.
- Independent SHA256 comparison of the five published text files (config, trace, episode manifest, status and frames) matched all 10 publisher hashes. Trace hashes: none `d854b2de9bbabfc5a4add7703b97f03daafbf56bc03994cfe6f84aa3a1d62243`, gate `7e5f6a8a01cfa0df17b4fa4ecd23280ad02a3120cd5e25dabc340867c7f1238c`. Both have exactly ticks 0–29, all finite, matching seed/method/gain/horizon/window configuration. Contact coverage is torso/pelvis/two thighs at control endpoints only. No fresh MP4 decoding, checkpoint tree reconstruction or physics.
- Reference-window coverage [200,900): 0/700 for each. B2 primary unavailable for both. Healthy none/gate each 1/5 published, 0/1 goals, 0/1 falls, 0/1 eligible; other five cells 0/5 published, not zero outcomes. No eligible pair, mean or uncertainty interval. Observed pre-window forward MSE 0.003577871857 and 0.003577891568 m²/s², diagnostic only. No gate effective offset >0.0001 rad in observed ticks. No restoration occurred.
- **Offline audit blocker:** frozen `scripts/audit_g3_b2.py` calls `fmean(fwd_err)` and `fmean(stop_speed)` without guarding empty lists (see around lines 90–94). With these zero-window records this will raise on empty data; guard both (and other empty reductions) in a separately versioned offline auditor. Preserve null observed errors, report window coverage, and never rerun episodes to avoid missingness. Its capped planar loss loop assigns 4.0 to every missing reference-window tick, so literal registered-auditor penalty would be 4.0 for each; this is entirely a missing-window penalty, not observed tracking loss. No observed planar window loss can be computed. No code changes to the active pinned source.

## Provider and billing ledger (interim)

Authenticated provider/billing read during 05:51 UTC check; GPU compute separate from disk. Posted totals can change even after EXITED. Do not add successive daily bucket snapshots.

| Run | Pod | Provider status | Posted GPU USD | Note |
|---|---|---|---:|---|
| Nine-episode screen 20261129T035505Z_2183bc | 0wo9zsts8vtp0x | EXITED (fresh GET) | 0.5818332992494106 | Replaces previous 0.55133798 interim reading; disk 0.005787037080153823. Historical runtime upper bound 0.584244275. |
| B2 failed preflight 20261129T053521Z_d8c32e | li3vme0rdz31kd | EXITED (fresh GET) | pending | startedAt 05:32:31.327Z, $1.09/h; terminal FAILED_OR_PARTIAL, finished 05:36:49.003766Z, zero attempts/completions; no billing rows yet, not zero cost. Actual source 82aed65d6a1fff80d4767ada6a53a60cb7dcb21d; plan hash 2c997a96a992aef1d79b7cc6da4a623c946acc3e10aa7fa329c6e5b88fabfdd4 (published manifest). |
| B2 active 20261129T054246Z_29878b | wr7licaa7v04qh | RUNNING (fresh GET) | pending | No posted rows yet; uptime-based estimate above, not final. |

Account-wide Nov20–29 UTC posted GPU $3.55874913581647, disk $0.030671296641230583 across 22 records; includes other work. Prior ten receipt-matched PR #51 rows $0.982763 rounded; adding screen current posted amount gives approximately $1.564596 project-matched lower bound, excluding both unposted B2 attempts and unresolved older charges. B6 remains OPEN: final B2 status/EXITED GET and posted reconciliation pending. No readiness receipt refresh or pod operation.

## Pending work

Read the remaining published B2 arms in registered order and verify raw hashes, source, plan, finite/tick coverage, eligible tracking, falls/contacts, early perception stops and restoration. Keep all missing windows and invalid outcomes visible; fix offline empty-window audit handling before final aggregates. Record terminal receipt only from authenticated GET; reconcile posted charges when available. No held-out split, WP2.2 replay, retuning, or original 72-episode execution. Update paper with audited results only after terminal evidence. The operator owns every pod action.

## Subsequent review resolution

The pinned `b127070` implementation of `fmean` already converts its input to a list and returns `None` when empty. The earlier empty-window exception concern above is therefore not reproduced by that function and must not be treated as an established blocker. The separately updated offline auditor checks window coverage, numeric samples and provenance, excludes invalid paired records, and retains null primary for the early perception-stop episodes. It does not modify the active runtime.

B6's original missing-ledger-row requirement is resolved by the [current GPU ledger](../../gpu_ledger.md), historical provider intervals, complete billing reconciliation and the compute subtotal in the manuscript. The active B2 run's final EXITED/billing closeout remains a separate pending item. This paragraph supersedes only those two review/status interpretations; the immutable two-episode observations above remain historical evidence.
