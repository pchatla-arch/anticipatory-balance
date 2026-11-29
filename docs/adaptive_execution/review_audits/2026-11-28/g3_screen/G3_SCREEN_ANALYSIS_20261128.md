# Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution

## G3 instrumented development screen: independent analysis

Protocol `G3-INSTRUMENTED-SCREEN-20261128`; execution date November 28, 2026 Pacific (November 29 UTC in artifact names). Scientific results revision: `756b9c97887a0c97301f8fc227c9c4c25e2c5254`.

### Outcome and evidence status

All nine scheduled episodes produced complete, valid records: **three reached the goal, five timed out, and one triggered the environment fall flag**. No episode recorded a configured cylinder-contact event or nonfinite state. These are nine development episodes from **one scenario seed**, comprising seven distinct condition cells and two explicit repeats. Audit completion establishes evidence integrity; it does not establish navigation reliability or task success. The original 72-episode study remains unexecuted.

The corrected independent audit reconstructs outcomes, tracking errors, offsets, packet timing, and coverage from per-tick traces. It checks common source, checkpoint and configuration pins, contiguous executed ticks, causal telemetry, frame cadence, and decoded video counts. All scheduled episodes are retained, including the early fall. There are 9,719 executed control ticks and 1,945 decoded H.264 frames across the nine original simulator videos. No post-failure samples were padded. Sources: [corrected independent audit](corrected_independent_audit.json), [retrospective diagnostics and provenance](retrospective_summary.json), and [episode table](episode_summary.csv).

### Task outcomes before tracking-error comparisons

Control runs at 50 Hz. Faulted arms use the fixed interval `[200,900)`, lasting 14 seconds; healthy arms retain the same reference window with gain 1 throughout. The cap is 1,200 ticks or 24 seconds. Goal acceptance requires distance at most 0.20 m. The following observed RMSE is body-forward velocity minus the same-tick applied forward command; lateral and yaw errors remain separate in the audit.

| Episode | Outcome | Executed ticks | Final goal distance (m) | Fault/reference coverage | Recovery coverage | Frozen primary MSE (m²/s²) | Observed window RMSE (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| healthy_none | Timeout | 1200 | 0.4074 | 700/700 | 300/300 | null | 0.104455 |
| healthy_gate | Timeout | 1200 | 0.5063 | 700/700 | 300/300 | null | 0.104318 |
| moderate_none | Goal | 1155 | 0.1876 | 700/700 | 255/300 | 0.02237642 | 0.149588 |
| moderate_gate | Timeout | 1200 | 0.3714 | 700/700 | 300/300 | null | 0.129742 |
| severe_none | Environment fall | 311 | 3.7690 | 111/700 | 0/300 | null | 1.109084 |
| severe_gate | Goal | 1085 | 0.1912 | 700/700 | 185/300 | 0.04778458 | 0.218597 |
| severe_inverse | Timeout | 1200 | 0.6469 | 700/700 | 300/300 | null | 0.144619 |
| healthy_none_repeat | Timeout | 1200 | 0.3762 | 700/700 | 300/300 | null | 0.103951 |
| moderate_none_repeat | Goal | 1168 | 0.1851 | 700/700 | 268/300 | 0.02187142 | 0.147890 |

Primary eligibility requires a complete fault window and successful, finite, contact-free goal completion. Thus a timeout has a **null primary scalar even when all 700 window samples exist**. The severe unadapted episode has only 111 fault samples, followed by termination and no recovery. Its 1.109084 m/s observed RMSE cannot support a percentage improvement claim against a 700-sample survivor. Recovery denominators also differ because reaching the goal ends execution.

At gain 0.70, the gate has lower observed window RMSE than either unadapted repeat, but it times out while both unadapted episodes reach the goal. At gain 0.55, the gate reaches the goal whereas the unadapted episode triggers a fall after 311 executed ticks. The inverse controller completes the full window with lower observed RMSE than the gate but times out. These measurements expose a tracking-versus-progress trade-off; they do not establish a universally preferable controller.

Closed-loop commands change with the path. For example, moderate-none averages 0.3308 m/s forward velocity against a 0.2881 m/s command in the fault window, whereas moderate-gate averages 0.2869 against 0.3199 m/s. Lower tracking error therefore need not produce faster arrival. Moderate-none travels approximately 7.900 m, versus 7.345 m for healthy-none, yet reaches the goal before the healthy episode’s cap. Comparing different plant conditions cannot identify a causal benefit of degradation. Healthy timeouts remain in motion on final approach; later arrival was not observed.

### Repeat variation and healthy intervention

Both healthy-none repetitions time out. Their final goal distances are 0.407407 and 0.376250 m, with 0.085001 m final XY separation. Their common-trajectory RMS separation is 0.061390 m. Reference-window RMSE changes by −0.000504 m/s, exceeding the magnitude of the healthy-gate versus first healthy-none difference, −0.000137 m/s. These two repetitions cannot establish a noise distribution, confidence interval, or small-effect ranking.

Both moderate-none repetitions reach the goal at 23.10 and 23.36 seconds. Their fault-window RMSE values are 0.149588 and 0.147890 m/s, and common-trajectory RMS separation is 0.077375 m over 1,155 comparable ticks. The repeat adds no independent scenario seed. Its recovery window is 268 ticks versus 255 for the first episode.

Healthy-gate applies a first non-leg correction at tick 51. Before that action, its position nearly matches healthy-none: pre-state RMS separation through tick 51 is about 7.0e−8 m. Separation reaches 0.02308 m at pre-tick 199, after intervention has occurred. Consequently, before-fault divergence cannot automatically be assigned to GPU nondeterminism. The separate healthy-none repeat also diverges without adaptation, demonstrating limited same-seed reproducibility in these observed runs.

### Correction scope and restoration

The following retrospective diagnostics use effective applied offsets, with a nonzero threshold of 1e−4 rad. Counts overlap between joint groups and must not be added. The last column is the temporal mean of the per-tick maximum absolute offset, distinct from a jointwise mean or a final snapshot.

| Episode | Active ticks: all 29 / legs 12 / other 17 | Peak across all joints (rad) | Mean tick maximum: all / legs / other (rad) |
|---|---:|---:|---:|
| healthy_gate | 81/1/81 | 0.040000 | 0.000479/0.000033/0.000451 |
| moderate_gate | 668/655/77 | 0.200000 | 0.056439/0.056381/0.000467 |
| severe_gate | 679/664/33 | 0.200000 | 0.086279/0.086177/0.000251 |
| severe_inverse | 1198/1198/1198 | 0.200000 | 0.148708/0.133579/0.070215 |

Every none arm has exactly zero requested, bounded and effective correction. Healthy-gate’s 81 active ticks include 81 non-leg ticks and one overlapping leg tick. Its four pre-fault and ten recovery active ticks are exclusively non-leg, with peaks 0.009096 and 0.013817 rad respectively. A leg-only mean would conceal this intervention. Severe-inverse is active on 498 of 500 observed healthy-phase ticks and 1,198 of 1,200 ticks overall.

Restoration analysis uses **all 29 joints**, a maximum-offset threshold of 0.01 rad, and ten consecutive quiet ticks. There are **two observed stable-tail withdrawals among three eligible faulted adaptive episodes**. This denominator excludes healthy controls and unadapted arms; it does not condition on reaching the goal.

| Faulted adaptive episode | Observed recovery ticks | First quiet-window start | First online confirmation | Later threshold recurrence | Stable-tail start, retrospective |
|---|---:|---:|---:|---|---:|
| moderate_gate | 300 | tick 920 | tick 929; 0.58 s | No | tick 920; 0.40 s |
| severe_gate | 185 | tick 910 | tick 919; 0.38 s | Yes | tick 940; 0.80 s |
| severe_inverse | 300 | None | None | Never quiet | None |

Moderate-gate first crosses below threshold at tick 900 but does not complete its first ten-tick quiet interval until 929. Severe-gate’s recurrence occurs at ticks 938–939 in the **right shoulder yaw**, peaking at 0.030910 rad; it is not renewed leg correction. Its stable tail is observed only through tick 1084. Severe-inverse never falls below 0.01 rad during its 300 recovery ticks. A retrospectively stable tail cannot be claimed as instantaneous online detection or continued safety beyond observation.

The imposed 2 rad/s slew bound applies to the **bounded correction before control-range clipping**. Effective offsets can change faster: recorded maxima are approximately 3.302 rad/s for moderate-gate, 7.373 for severe-gate and 7.480 for severe-inverse. The latter occurs at tick 460 in left ankle roll. Moving nominal targets add another distinction: these records provide **no actual motor-target slew guarantee**.

Gain-estimate summaries likewise require explicit scope. Severe-gate’s temporal mean leg estimate during the fault is 0.57738 against true gain 0.55; its final restored snapshot is 0.96151. The inverse arm’s corresponding fault mean is 0.57812, despite different intervention and task outcomes. A final snapshot cannot substitute for a temporal adaptation metric.

### Provenance, scope correction, and reproduction

The GPU runtime remained frozen at `3e76c94525952cd1c6ed0b3b455759a06809bc2e`. The original auditor’s phase field `effective_max_abs_rad` inadvertently covered leg joints only, although its generic name suggested all joints; active-tick counts and global peaks already covered all joints. The analysis-only correction at `b0abafeae365b87a61784c8793dfed7302e01a57` makes that phase peak cover all joints and adds `effective_max_abs_leg_rad`. It does not change primary metrics, outcomes, runtime control, or raw records. Original runtime audits are preserved.

The summarizer ran from clean committed source `41a7cda7521118d5c568f3f3feeb5889d494f6f4`, verified its own committed bytes and the corrected auditor bytes, and verified raw inputs against the immutable scientific results revision above. Additional joint-split and pairing diagnostics are explicitly retrospective. Figures were inspected for readable labels and complete episode coverage: [trajectories](figures/trajectories.png) and [outcome/phase diagnostics](figures/outcome_phase_diagnostics.png), with matching PDF exports.

Reproduce from that source checkout and the pinned results checkout, using a fresh output directory:

```sh
python scripts/summarize_g3_screen.py \
  --manifest ../anticipatory-balance-results/results/g3_screen_20261129T035505Z_2183bc/execution_manifest.json \
  --results-root ../anticipatory-balance-results/results/g3_screen_20261129T035505Z_2183bc \
  --results-commit 756b9c97887a0c97301f8fc227c9c4c25e2c5254 \
  --out ../audit_work/g3_screen_postrun_reproduction
```

The contact result covers configured torso, pelvis and thigh pairs sampled at control-tick endpoints; full-body and substep clearance are unmeasured. The fall flag combines environment termination mechanisms and is not hardware safety certification. The real simulator videos document execution, while decoded-frame checks do not constitute an independent visual safety assessment. This screen supports integration and measurement readiness, and identifies correction scope, withdrawal recurrence, and progress trade-offs for the next frozen protocol. It supplies no population reliability claim, held-out performance estimate, or completed paper-level validation. Further simulation requires a separately reviewed protocol; the original 72 episodes must not be presented as completed.

### Provider closeout

The execution owner’s [external provider stop receipt](external_provider_stop_receipt.json), published separately at results revision `6279bb67b222297e815d63320714302c9d034206`, records an independent GET confirming EXITED at 2026-11-29 04:42:04.718 UTC. Provider start was 03:51:16.487 UTC. Elapsed time through that confirmation is at most 50 minutes 48.231 seconds; at the listed $0.69/hour rate, the GPU estimate is **$0.584244275**. The current pod’s invoice was not posted, and this estimate excludes storage charges. The receipt’s complete 34-pod inventory records no non-exited pod. Its conservative cumulative GPU budget is $3.606013 and 5.226106 hours, below the original $4.44 and six-hour limits. The scientific data pin remains `756b9c97887a0c97301f8fc227c9c4c25e2c5254`.
