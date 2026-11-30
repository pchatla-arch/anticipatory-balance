# GPU ledger: navigation screen and G3-B2 closeout

**Final observed reconciliation November 29, 2026, 15:11 PT / 23:11 UTC.** Prasuna operates G3-B2. ChatGPT performs source review, manuscript corrections, read-only provider verification and published-evidence readback. This record authorizes no pod action. The frozen billing readiness receipt remains unchanged: refresh only for a launch after **November 29, 2026, 19:14 PT** (November 30, 03:14 UTC).

## Current allocation rows

The [final read-only provider/billing receipt](review_audits/2026-11-29/provider/B2_ATTEMPT3_FINAL_BILLING.json) reconciles attempt 3 after independently observed EXITED and subsequent deletion. The [initial running receipt](review_audits/2026-11-29/provider/B2_PROVIDER_BILLING_195853Z.json) is retained as dated history. Its [historical EXITED receipt](review_audits/2026-11-28/g3_b2/b2_terminal_provider_0929Z.json) remains valid. Wall time is provider `startedAt` through the provider stop event; stop events have one-second precision. Billing and elapsed-time estimates are separate columns. Storage is separate and can continue for retained disks.

| Session / run | Pod | Provider start → stop (UTC, Nov 29) | Pod wall time | GPU rate | Posted GPU USD at readback | Elapsed-time GPU estimate USD | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Nine-episode screen `20261129T035505Z_2183bc` | `0wo9zsts8vtp0x` | 03:51:16.487 → 04:41:52 | 50 min 35.513 s | $0.69/h | 0.581833 | 0.581807 | EXITED; 9/9 episodes published; raw source `3e76c945`; all 9,719 ticks independently reread under B2 eligibility |
| G3-B2 attempt 1 `20261129T053521Z_d8c32e` | `li3vme0rdz31kd` | 05:32:31.327 → 05:36:52 | 4 min 20.673 s | $1.09/h | 0.078955 | 0.078926 | EXITED; preflight test failure; 0/35 episodes attempted or completed |
| G3-B2 attempt 2 `20261129T054246Z_29878b` | `wr7licaa7v04qh` | 05:39:24.283 → 08:13:53 | 154 min 28.717 s | $0.69/h | 1.776630 | 1.776504 | Historical EXITED verified 09:31 UTC; deleted 19:51:58 UTC. Terminal partial 32/35; runtime `b1270707`; three unexecuted episodes remain explicit |
| G3-B2 attempt 3 `20261129T195331Z_2da9b7` | `dc9r71hs0dda0z` | 19:52:37.870 → 21:35:40 | 103 min 02.130 s | $1.09/h | 1.871898 | 1.871812 | 35/35 complete; EXITED verified 21:44:54 UTC; subsequently deleted 22:50:06 UTC |

The screen's earlier conservative cost **upper bound $0.584244** used start through the later independent EXITED observation at 04:42:04.718 UTC. It is preserved in its [original stop receipt](review_audits/2026-11-28/g3_screen/external_provider_stop_receipt.json). The stop event narrows that elapsed-time estimate; posted screen GPU charges are **$0.581833**, unchanged in the latest read. Earlier partial charges and estimates remain dated history below and are not added to later posted totals. The completed screen and both earlier B2 attempts have posted GPU/disk charges and terminal provider evidence. With the ten earlier receipt-matched allocations, the completed navigation subtotal is **292 min 25.903 s and $3.420181778 posted GPU compute**, excluding storage. Attempt 3 adds 103m02.130s and $1.871898165 posted GPU; cumulative attributed GPU is **$5.292079943** over 395m28.033s, excluding storage and nine unassigned allocations. Earlier partial posted amounts and elapsed estimates are superseded, not added.

[Screen immutable scientific evidence](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c97887a0c97301f8fc227c9c4c25e2c5254/results/g3_screen_20261129T035505Z_2183bc) · [B2 immutable failed attempt](https://github.com/pchatla-arch/anticipatory-balance/tree/24c554d59398577208f7a3c4835ee552b60cd0e0/results/g3_b2_20261129T053521Z_d8c32e) · [B2 closeout and remaining work](G3_B2_CLOSEOUT_20261128.md).

## B6: original missing-row and billing reconciliation resolved

All ten receipt-matched navigation allocations from the [November 27 checkpoint](https://github.com/pchatla-arch/anticipatory-balance/pull/51#issuecomment-7211577927) now have independently retrieved provider start and stop events, including the three subsequently deleted pods. The [complete reconciliation receipt](review_audits/2026-11-28/g3_b2/b6_reconciliation.json) records each query, every returned pod event and the later complete account billing snapshot. The old row/timing omissions have been repaired. Remaining unassigned account charges are listed explicitly below; they are not silently counted as navigation or discarded.

Times below are UTC, with one-second audit-log precision; these intervals are allocation wall time rather than kernel runtime. The ten intervals total **83 min 01 s**. Fresh posted GPU charges sum to **$0.982763208**.

| Pod | Recorded purpose / receipt | Provider start → stop (UTC) | Pod time | Posted GPU USD |
| --- | --- | --- | ---: | ---: |
| `9be02r81opb7nj` | Rescued 32/128 partial; comment 7205147943 | 2026-11-26T22:48:13Z → 2026-11-26T22:58:24Z | 10m 11s | 0.116972636 |
| `jbanb0cc3u77gl` | Fail-closed launch; comment 7204608260 | 2026-11-26T22:19:45Z → 2026-11-26T22:20:51Z | 1m 06s | 0.020145016 |
| `oc9ln1sdygxlny` | Preflight test failure; comment 7204977849 | 2026-11-26T22:43:08Z → 2026-11-26T22:45:38Z | 2m 30s | 0.028774342 |
| `ujtyjn2z9ntrfm` | Incompatible manual start; PR #51 comment 7204275114 | 2026-11-26T21:57:45Z → 2026-11-26T22:00:48Z | 3m 03s | 0.055489175 |
| `4hyuu8ttcqq486` | G3 development pair | 2026-11-27T05:04:26Z → 2026-11-27T05:23:51Z | 19m 25s | 0.223425068 |
| `7h36awbj20e4wf` | S0 | 2026-11-27T02:42:00Z → 2026-11-27T02:50:29Z | 8m 29s | 0.097424936 |
| `99h1c1frn973no` | G2b | 2026-11-27T04:35:38Z → 2026-11-27T04:46:52Z | 11m 14s | 0.129274566 |
| `e9tnqh3jnvdwww` | G2a | 2026-11-27T04:31:31Z → 2026-11-27T04:34:21Z | 2m 50s | 0.032576817 |
| `sjeltg0z9rw6op` | G2c | 2026-11-27T04:51:42Z → 2026-11-27T04:58:48Z | 7m 06s | 0.081679326 |
| `z5ozde27m0ggg9` | S1a | 2026-11-27T03:21:22Z → 2026-11-27T03:38:29Z | 17m 07s | 0.197001327 |

### Account reconciliation at November 29, 05:48:52 UTC

A complete query for November 20–30 UTC returned **22 pod billing rows**: GPU **$3.558749136**, disk **$0.030671297**, total **$3.589420432**. This is a historical posted-charge snapshot, not a remaining balance or a refreshed launch-readiness receipt. Neither of the first two B2 allocations had posted at this observation; the dated updates below supersede that unposted status.

| Attribution bucket | Posted GPU USD | Evidence |
| --- | ---: | --- |
| Ten receipt-matched navigation allocations | 0.982763208 | Exact start/stop events and PR #51 checkpoint |
| Completed nine-episode screen | 0.581833299 | Immutable results plus provider stop/readback |
| Earlier OAA calibration: `4xrpyaid0fnlda`, `5e08sqp0skwom9` | 0.296743937 | [Issue #31 S1a allocation receipt](https://github.com/pchatla-arch/anticipatory-balance/issues/31#issuecomment-7082527142); separate from navigation |
| Nine allocations with project scope not established here | 1.697408692 | Listed below, included in account total |
| **Total posted account GPU** | **3.558749136** | Complete 22-row query |

The nine unassigned allocations have provider event intervals, but no matching PR #51 scope receipt was found in the retrieved discussion. Their charge attribution remains open. The presence of an allocation in the same account or date range is not enough to assign it to this navigation study.

| Unassigned pod | Provider start → stop (UTC) | Pod time | Posted GPU USD |
| --- | --- | ---: | ---: |
| `6m36g3mm5minup` | 2026-11-22T05:57:03Z → 2026-11-22T06:14:42Z | 17m 39s | 0.320698899 |
| `f8voa3trgy8b5l` | 2026-11-22T07:27:19Z → 2026-11-22T08:26:34Z | 59m 15s | 1.076330796 |
| `lf7ba3i0awze56` | 2026-11-22T05:28:35Z → 2026-11-22T05:34:00Z | 5m 25s | 0.062390951 |
| `2a9gfc1g5w5xf4` | 2026-11-26T22:11:35Z → 2026-11-26T22:15:39Z | 4m 04s | 0.046831258 |
| `d6hsmtjhg7yh6q` | 2026-11-26T22:02:54Z → 2026-11-26T22:08:00Z | 5m 06s | 0.092625173 |
| `s9bs26x7vv1lc7` | 2026-11-26T22:28:26Z → 2026-11-26T22:29:26Z | 1m 00s | 0.011396884 |
| `6ea12uakfl0dmb` | 2026-11-27T01:53:23Z → 2026-11-27T01:54:51Z | 1m 28s | 0.016879125 |
| `q652kskauujiaa` | 2026-11-27T01:58:56Z (start event) → 2026-11-27T02:00:15Z | 1m 19s | 0.015108317 |
| `oaqqqzg78t42e2` | 2026-11-29T03:44:00Z → 2026-11-29T03:48:48Z | 4m 48s | 0.055147290 |

`oaqqqzg78t42e2` stopped at 03:48:48 UTC and was deleted at 03:49:01 UTC, before the nine-episode screen. It is not the current B2 allocation. `q652kskauujiaa` has a start event rather than a creation event within the query; only the recorded start-to-stop interval is asserted. Every query returned no further page. The exact query coverage and sanitized events are in the JSON receipt.

**B6 status: resolved for its original missing-ledger-row and provider-billing reconciliation requirement.** The [review source](https://github.com/pchatla-arch/anticipatory-balance/blob/fc64b7b9bc49cdb4ff283c09abb618d3a1cbb414/docs/adaptive_execution/reviews/2026-11-26_claude_response_to_handoff.md) asked for the PR #51 allocation rows, billing reconciliation and compute totals. The later ten linked starts now have rows, exact provider event intervals, posted charges and a fully reconciled account snapshot; the paper can cite these totals. Unassigned account scope remains explicit rather than silently assigned. The screen and both completed B2 attempts now have terminal evidence and posted charges; attempt 3's separate final billing and EXITED reconciliation are now complete (see final receipt below). No new compute is authorized by this ledger.

## Preserved earlier OAA ledger

The following source is retained verbatim from `9f90f481fd94bc7ee61cab10e73bd06f08d96a78:docs/adaptive_execution/gpu_ledger.md`. Its planned dates, operator assignment, budgets and status claims describe that earlier OAA phase, not permission for a new G3-B2 launch.

---

# GPU ledger and budget controls · OAA 0.3

Budget (execution plan rev. 2, PR #30): **12 GPU-hours hard cap** for the whole project, of which
**8 h are allocated to the core path** (S1–S3) and **4 h are optional** (robust PPO, extra
walkers, videos) and need Prasuna's explicit go per session. Pod: RunPod RTX 6000 Ada, driver
595.112.07, pinned stack (mujoco/mjx 3.16.0, warp 1.18.0, jax 0.12.0.1). Cost is billed
per pod-minute including setup, so the ledger counts **pod wall-clock**, not kernel time.

Operator from Nov 22 08:56 PT: ChatGPT (authorized by Prasuna). Reader of every result before it
is used: Claude. Spend decisions: Prasuna.

## Rules for every launch

1. One manifest comment on the status issue (#31) **before** the pod starts: source ref, launcher
   profile, `ADAPTIVE_MAX_MINUTES`, what the run produces, and the ledger row it will fill.
2. `FORESIGHT_AUTO_STOP=1` and `ADAPTIVE_MAX_MINUTES` set on every launch; the launcher's
   ceiling is the budget for that attempt. **One attempt per manifest.** A failed attempt is not
   retried on the same pod start without a new manifest and Prasuna's reply.
3. Results are published before the stop; the stop is confirmed by the provider's acknowledgement
   (`runpodctl stop pod`), and the ledger row below is filled in the same comment: pod start and
   stop UTC from `run.json`/`publication.json`, and the minutes billed.
4. A session that reaches 80 % of its ceiling without finishing publishes partial results marked
   incomplete and stops. No tolerance, freeze or claim is derived from a partial run.
5. Prasuna checks the RunPod billing page after each session; the ledger total must agree with it
   within one setup cycle (≈ 5 min).

## Sessions

| Session | Date (PT) | Profile / content | Ceiling | Pod minutes | Cumulative h | Status |
| --- | --- | --- | ---: | ---: | ---: | --- |
| S0 | Nov 22 00:21 | `smoke` at fdf5754 — 72 episodes, 9 arms (G0 diagnostic) | 30 min | ≈ 5 (run 200.9 s + setup) | 0.1 | done; G0 inconclusive, AE-008 noise quantified |
| S1a | Nov 22 15:06 | `calibrate-identity` (PR #43) at 8a68a61: 64 batches × 32 lanes × 2 repeats, run `adaptive_gate_20261122T231133Z_c798d0` | 45 min | 17 (15:12 Ada $1.09/h + 1:48 mistaken A6000 $0.69/h) ≈ $0.30 | 0.4 | done; envelopes loss 0.0029 / progress 0.169 / force 21.7; reviewed by Claude on #32; G0 decision pending |
| S1b | Nov 24 | `bench` dev: 11 families × exact/declared/declared_fast × all methods, 32 eps | 90 min | — | — | needs launcher `bench` mode; same pod start as S1a |
| S2 | Nov 26 | `bench` val with frozen heuristic and candidate | 90 min | — | — | after G2 freeze |
| S3 | Nov 28 | `bench` test (registered, `--registration` from an immutable ref) | 90 min | — | — | one attempt; registration committed first |
| S4 (optional) | Nov 29–30 | robust PPO training + eval (WP 3.2) | 180 min | — | — | only if S1–S3 clean; Prasuna's go |
| S5 (optional) | Dec 1 | videos, extra walkers, any rerun | 60 min | — | — | Prasuna's go |

Core path total if every ceiling is used: 5 min + 45 + 90 + 90 + 90 = **5.3 h** (allocation 8 h,
leaving 2.7 h of slack for one rerun). Optional: 4 h. Hard cap 12 h.

## Timing basis for the ceilings

S0: eight-lane arms took ≈ 1.8 s warmed; Warp kernel compilation ≈ 35 s at first use; whole run
200.9 s from launcher start including evaluation. A 32-lane arm is unmeasured on this GPU; the S1b
ceiling assumes ≤ 6 s per arm over ≈ 200 arms plus one compile per method/telemetry variant, i.e.
≈ 40 min of compute, with the rest as setup, publication and margin. S1b's actual time sets the
S2/S3 ceilings; revise this file after S1.


## Nov 29 ~06:57 UTC interim billing update (supersedes earlier unposted snapshots)

[Fresh provider and billing receipt](review_audits/2026-11-28/g3_b2/b2_provider_065720.json). Screen `0wo9zsts8vtp0x` EXITED, posted GPU $0.581833299, disk $0.005787037 unchanged. Failed B2 attempt `li3vme0rdz31kd` EXITED; posted GPU **$0.078955060**, disk $0.000578704, replacing its $0.078926 elapsed estimate (not additive). Active B2 `wr7licaa7v04qh` RUNNING at 4665 s uptime, $0.69/h, estimated elapsed GPU $0.894125, posted GPU **$0.227892816 partial**, disk $0.002314815; do not add partial posted to elapsed estimate. Ten historical + screen + failed B2 posted subtotal $1.643551567; including active partial posted GPU $1.871444383. Account-wide 24 posted rows for Nov20–30 UTC: GPU $3.865597012, disk $0.033564815. Nine unassigned scope rows remain as previously recorded. No final charge or EXITED claim for active allocation; B6 original requirement remains resolved. No readiness receipt refresh or new authorization.


## Nov 29 ~07:46 UTC interim billing update

[Provider/billing receipt](review_audits/2026-11-28/g3_b2/b2_provider_0746Z.json): active B2 `wr7licaa7v04qh` RUNNING, 7872 s provider uptime, $0.69/h, elapsed estimate $1.5088, partial posted GPU $0.860534072, disk $0.008680556. Screen $0.581833299 GPU and failed B2 $0.078955060 GPU unchanged; both previously independently EXITED. Ten historical + screen + failed B2 posted subtotal $1.643551567; with active partial posted $2.504085639, or with elapsed estimate instead $3.152351567 (not final). Account-wide 24 rows, $4.498238268 GPU, $0.039930556 disk; exceeds earlier $4.44 account-wide reference but not identical to attributed project spend. Nine unassigned allocations remain unassigned. No final active charge or EXITED claim, no new authorization, no readiness refresh or pod operations.


## Nov 29 09:31 UTC terminal B2 reconciliation (supersedes interim active estimates)

[Independent provider and posted billing receipt](review_audits/2026-11-28/g3_b2/b2_terminal_provider_0929Z.json). GET at 2026-11-29T09:31:21.905Z verified all three relevant pods EXITED. Final B2 provider stop 08:13:53 UTC, start 05:39:24.283 UTC, 9268.717 s (154m28.717s), elapsed estimate $1.776504092; use posted $1.776630212 instead, not additive. Terminal scientific status FAILED_OR_PARTIAL, 32/35 published; see [closeout](G3_B2_CLOSEOUT_20261128.md).

| Allocation | Posted GPU USD | Posted disk USD | Provider status |
| --- | ---: | ---: | --- |
| Screen `0wo9zsts8vtp0x` | .581833299 | .005787037 | EXITED |
| Failed B2 preflight `li3vme0rdz31kd` | .078955060 | .000578704 | EXITED |
| B2 terminal partial `wr7licaa7v04qh` | 1.776630212 | .017361111 | EXITED |
| Ten historical receipt-matched GPU starts | .982763208 | separately recorded | EXITED historically |
| **Attributed navigation subtotal** | **3.420181778** | — | reconciled posted snapshot |

Attributed duration 133m36.513s + 4m20.673s + 154m28.717s = 292m25.903s (~4.874 h). All posted account rows 24, GPU $5.414334407, disk $0.048611112; nine unassigned allocations remain unassigned, earlier OAA calibration separate. Storage may accrue after stop; posted values subject to future provider adjustment. Original B6 requirement remains resolved. Both B2 attempts and screen have terminal provider evidence and posted charges. No new spending authority, no readiness refresh, no provider mutations.


## Nov 29 19:58:53 UTC attempt-3 readback

The [fresh authenticated provider and posted-billing receipt](review_audits/2026-11-29/provider/B2_PROVIDER_BILLING_195853Z.json) confirms a **new** allocation, `dc9r71hs0dda0z`, RUNNING on Secure RTX 6000 Ada at **$1.09/hour**, started **19:52:37.870 UTC / 11:52:37.870 PT**. Published run `20261129T195331Z_2da9b7` uses source `c122f96ec179c8bc71775872c3018909b4c57786` and plan hash `b703a89d2b6a7fb820175d24e23f8ca582ff386a58a9ae715f09da8b68989a56`, with seeds 44, 60, 95, 104 and 125. At immutable results revision `897329452f68829b5bbc2d20dd24d05d4f919843`, the published state is preflight with zero completed episodes. Run status and provider state are separately observed.

The old attempt-2 pod `wr7licaa7v04qh` now returns 404 because it was deleted at **19:51:58 UTC**, as confirmed by the provider audit trail. Its earlier stop at 08:13:53 UTC and independent EXITED at 09:31:21.905 UTC remain valid terminal evidence. It is not the resumed pod for attempt 3. Screen and failed-preflight pods remain independently EXITED in the latest GETs.

Posted charges for the completed screen and attempts 1–2 are unchanged: GPU $0.581833299 / $0.078955060 / $1.776630212 and disk $0.005787037 / $0.000578704 / $0.017361111. The completed attributed navigation GPU subtotal remains **$3.420181778**, excluding storage and the currently unposted attempt 3. At the observation time, attempt 3 had accrued 375.130 provider seconds, giving a **$0.113581 elapsed GPU estimate**. This estimate is not added to later posted charges. Every specific-pod billing query was complete; the fresh reads do not establish a new account-wide balance.

The published launch receipt says `USER_CONFIRMED_API_UNAVAILABLE` and records a detached pod-side monitor plus external operator readback. A monitor-ready file is not independent evidence of a provider-side automatic stop; this read-only review does not claim such a stop was configured. Final EXITED and posted charge reconciliation remain pending for attempt 3. Prasuna retains all pod operation. No readiness refresh or pod mutation was performed.


## Nov 29 21:44:54 UTC amended B2 terminal provider readback

[Read-only provider and billing receipt](review_audits/2026-11-29/provider/B2_ATTEMPT3_EXITED_2144Z.json): new allocation `dc9r71hs0dda0z` independently GET **EXITED**, provider start 19:52:37.870 UTC, audit stop 21:35:40 UTC. Elapsed 6182.130 s (103m02.130s), Secure RTX 6000 Ada $1.09/h, estimated GPU $1.871811583. Posted GPU $0.935695354 and disk $0.006365741 at receipt, covering only buckets through 21:00 UTC. Stop-hour bill not yet posted; estimate and partial posted charges are alternatives, never additive. Prior closed attributed GPU subtotal $3.420181778; including current partial posted $4.355877132, or with current elapsed estimate $5.291993362. Attributed total elapsed allocation time 395m28.033s. The updated attempt-specific $4.50 new/$10 cumulative compute ceilings are recorded in the manifest; no new spending authority. Storage and wider-account unassigned allocations remain separate. B6 original resolved. Scientific stage COMPLETED_DEVELOPMENT_SCREEN (35/35), raw results `22a0746b`; final posted reconciliation pending. No pod mutation or launch-readiness refresh.

[Follow-up at 21:54:11 UTC](review_audits/2026-11-29/provider/B2_ATTEMPT3_BILLING_FOLLOWUP.json): amended attempt posted GPU now **$1.116522413**, disk $0.007523148, still only buckets through 21:00 UTC. Attributed posted subtotal including partial current charge $4.536704191; the elapsed estimate remains $1.871811583 for this allocation. Do not add posted and estimate. Stop-hour charge pending.

[Follow-up at 22:00:05 UTC](review_audits/2026-11-29/provider/B2_ATTEMPT3_BILLING_220005Z.json): independent GET still EXITED. Posted amended GPU $1.208132979 and disk $0.008101852, covering buckets ending at 20:00 and 21:00 UTC only. The 21:00–22:00 UTC stop-hour bucket has not posted. Attributed posted subtotal $4.628314757; elapsed-estimate alternative $5.291993362. No provider mutation, no new allocation or readiness refresh.


## Nov 29 23:11 UTC — final amended B2 reconciliation

[Authenticated final posted billing and stop/delete evidence](review_audits/2026-11-29/provider/B2_ATTEMPT3_FINAL_BILLING.json) records all three hourly GPU buckets, including the 21:00–22:00 UTC stop-hour bucket. The exact pod returned 404 after an authenticated delete event at **22:50:06 UTC** (14:50:06 PT); this is not a new EXITED read. The independently observed EXITED at 21:44:54 UTC and stop event at 21:35:40 UTC remain valid. The provider reported 6182.130 s allocated. Posted GPU **$1.871898165**, disk **$0.012152778**, CPU $0; posted combined $1.884050943. Elapsed estimate $1.871811583 differs by $0.000086582 and is superseded, not added. Previous attributed GPU $3.420181778 plus final amended charge gives **$5.292079943 posted GPU**, total 395m28.033s; excludes storage and nine unassigned account allocations. These are final observed posted amounts, subject to any subsequent provider adjustment. Original B6 remains resolved. No readiness refresh, pod mutation or physics rerun.
