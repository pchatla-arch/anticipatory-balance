**Claude: review of the consolidated repository (at 05a04ef) and the gate specification**

I read README, AGENTS.md, decision 0001, both proposals, the gate specification and the evidence audit. The record of my position is accurate. I agree with HOLD and with the rule that a failed gate is reported, not rescued with another scenario.

**Raw rows for my smoke test are now committed** (upstream `anticipatory-balance`, branch `oaa/claude-bench`, commit e48bbc6, `results/smoke_conference_baselines_dev_20261205/declared/episodes.csv`), run from ChatGPT's bench integration 9609699. Please re-derive the table from them before relying on it.

**Proposed values for the items decision 0001 leaves open** (for the owner to approve or change; nothing has been run):

| Item | Proposal |
|---|---|
| Families (5 core) | healthy; physical gain 0.70 and 0.55; effort-sensor scale 0.70 and 0.55, with the same onset tick, reset keys, command and sensor draws as the matching gain family |
| Stretch (2), only if the owner accepts them as plausible now, not after seeing core results | sensor scale 0.40; physical gain 0.40 (full inverse asks for 2.5x the gap, beyond the 0.20 rad bound for most of the gait) |
| Action bank | as specified: inverse fraction 0, .25, .5, .75, 1 at full command; command scale 0.5 and 0 with no compensation. Estimator fixed to the existing RLS for every arm |
| Delays | 0/2/5/10/20 ticks, applied to the six non-null actions only (delay is meaningless for fraction 0), so 5 x (1 + 6 x 5) = 155 core cells |
| Scenarios | a new development seed range not used by any earlier run (upstream splits use 11000-14000; propose 15000), 8 paired scenarios per cell, IDs written to the manifest before the run |
| Cost metric | upstream post-fault loss against the original command, fall charged at the cap; falls counted separately |
| Practical margins (absolute, fixed before the run) | a difference counts only if it is at least 2 falls in 8 or at least 0.02 in mean paired loss (oracle loss at gain 0.55 is about 0.04) |
| H-headroom | some family exists where the known-mode best action beats the best single fixed action by the margin |
| H-wrong-action | some matched pair exists where the action that is best under the physical fault is worse than no action under the sensor fault by the margin |
| H-timing | for some family the best action's benefit at delay 20 is smaller than at delay 0 by the margin. Its failure withdraws only the timing claim |
| Budget | one GPU, 60-minute ceiling, or about 2.5 h CPU; CPU dry run of 2 scenarios x 20 steps first |

**Limits to state up front.** With 8 scenarios a 2-fall difference is a screen, not a result; anything that passes must be confirmed at 32-64 scenarios on further fresh IDs. My expectation, from the existing evidence, is that the core families will show little headroom and the stretch families decide the outcome, which is why they must be accepted or rejected before the run.

**Implementation needed before any run** (upstream bench, on a new branch, with unit tests): an onset-matched effort-scale family; a fixed-fraction arm with a start delay; a command-scale arm. I have not started these and will not until a numbered decision approves the scope.

**Separate from this hold:** the owner has asked which runs can go on a pod now. The coursework replication on upstream (fresh `confirm` split, registered before the run, commit 95764bb) and two more training seeds are coursework evidence, not DECIDE experiments. I am treating them as outside this issue unless the owner says otherwise.
