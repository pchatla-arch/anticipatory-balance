# Toward Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution


**Research review draft — navigation screen and B2 terminal results, November 29, 2026 (Pacific)**
**Prasuna Chatla**
Stanford University · AA228/CS238
*Status: the n = 8-per-cell locomotion bench, held-out split, gate-rule diagnostic and complete nine-episode navigation screen are reported below. The original B2 batch ended with 32 of 35 records published: 25 early perception stops, six goals and one fall. Its six eligible tracking windows all come from seed 13. The separate amended, geometry-selected start-pose cohort completed all 35 records: 26 goals and nine falls, with 26 eligible tracking windows across five seeds. Provider EXITED is verified and posted billing reconciled; author submission review remains open. The original 72-row study is distinct and unexecuted. This is research review material, not the 4–6-page course submission.*

**Evidence package:** [Current experiment tracker](EXPERIMENT_TRACKER.md), [S1b audit](review_audits/2026-11-28/S1B_ANALYSIS_20261128.md), [held-out bench and gate-rule readback](review_audits/2026-11-28/BENCH_TEST_GATE_DIAGNOSTIC_AUDIT.md), [nine-episode analysis](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md), and [full B2 raw-trace reread](review_audits/2026-11-29/g3_b2/audit.md). Original screen outcomes and legacy audit fields remain preserved; the paper explicitly identifies its retrospective application of B2 window eligibility.

**Research focus:** A frozen humanoid locomotion policy follows a depth-perceived obstacle route while an online actuator-execution layer compensates for hidden servo-gain changes. The reported contribution is system integration plus a limited empirical evaluation, not a newly trained VLA or a general safety guarantee.

## Abstract

When should an execution layer act on an uncertain estimate of actuator gain, and when should it wait? Under the same bounded target-correction interface, the frozen confidence gate suppresses unnecessary healthy-plant offsets but can delay recovery under severe degradation. At gain 0.55 it falls in 6/8 development episodes and 5/8 held-out walking episodes under declared telemetry, compared with 0/8 for the ungated bounded inverse and privileged oracle in those cells. The held-out gate falls in 3/8 noisy zero-additional-latency and 1/8 exact-telemetry episodes. The post-hoc diagnostic reduces declared-telemetry falls to 1/8 when the residual rule is disabled and 0/8 when both residual and age rules are disabled; the frozen method is not replaced [6, 7]. The integrated rendered-depth obstacle-navigation task gives a separate geometry-selected GPU development comparison: at gain 0.70, both gate and off reach 5/5 goals, with mean forward MSE 0.01064 versus 0.01291 (four of five pairs favor gate, uncertainty interval includes zero); at gain 0.55, off/gate/inverse reach 0/5, 1/5 and 5/5 goals. Severe off has no eligible primary, gate has one. The original 32/35 B2 cohort remains separate: 25 acquisition stops, six goals and one fall, with six eligible windows all on seed 13 [8]. A complete finite fall-free configured-contact-free reference/fault window qualifies for primary forward MSE even when the episode times out. The nine-episode screen remains measurement validation; its 1,200-tick cap truncated all three healthy runs. Full-rate traces expose sensor-scale ambiguity, healthy false intervention, restoration recurrence and effective offset changes beyond the requested slew bound. Selective intervention versus urgent compensation is the empirical finding; a confidence-scaled or risk-aware decision rule is future work, not a tested solution. **Reliability is an objective, not an established property of the evaluated system.**

## 1. Problem definition

Humanoid locomotion controllers frequently act through low-level position servo interfaces with behavior that changes under aging, calibration drift, heating, or unmodeled gains. A frozen walking policy may be robust to moderate variation yet fail to maintain commanded velocity or useful progress under persistent actuation mismatch. A reusable execution adapter must compensate for plant changes without exposing injected fault labels to the practical controller, upsetting healthy locomotion, violating target/slew bounds, or exceeding the robot's real-time control budget.

The central question is **when an estimate of actuator gain provides enough evidence to justify a corrective command**. An incorrect estimate can introduce harmful target offsets in an otherwise healthy plant, particularly when the effort sensor itself has shifted scale. This is distinct from the higher-level navigation problem: goal following and obstacle avoidance provide a task context but must not be used to conceal actuation failures.

## 2. System and information boundaries

The simulated robot is Unitree G1 in MuJoCo [1] and MuJoCo Playground [2], using a **frozen PPO nominal walking policy** [3]. The nominal policy uses existing proprioception/joystick observations to issue position targets; no PPO retraining is part of the measured comparisons.

Let $u_t^{\mathrm{nom}}$ be the commanded actuator target, $q_t$ the joint position and $K_{p,j}$ its nominal servo stiffness. In an idealized proportional component,

$$
\tau_{t,j}^{\mathrm{plant}}\approx g_{t,j}K_{p,j}(u_{t,j}-q_{t,j}) + \tau_{t,j}^{\mathrm{other}},
$$

where hidden $g_{t,j}$ changes during the registered fault schedule. The actual evaluation uses the simulator's position-dependent actuator bias, force limits, contact dynamics and unchanged joint damping; the equation is a local motivational model, not a globally exact dynamics cancellation.

The practical adapter observes delayed source-aligned held command, measured joint state and modeled effort packets. It does **not** receive the hidden gain, fault-onset time, restoration time, or evaluation-only oracle state. The oracle comparison is explicitly privileged.

The practical inverse uses a clipped nominal reference and a causal position estimate from the last assimilated measured packet. With source-step index $s<t$,

$$
r_{t,j}=\operatorname{clip}_{\mathcal U_j}(u_{t,j}^{\mathrm{nom}}),\qquad
\widehat q_{t\mid<t,j}=\widetilde q_{s,j}+(t-s)\Delta t\,\widetilde{\dot q}_{s,j},
$$

$$
\delta_{t,j}^{\mathrm{raw}} =
\left(\frac{1}{\widehat g_{t,j}}-1\right)
\big(r_{t,j}-\widehat q_{t\mid<t,j}\big).
$$

Even a zero-additional-delay packet captured during step $t$ can first affect the decision at $t+1$. Causality here means chronological availability of measurements, not experimental causal attribution.

The estimator is a projected scalar recursive least-squares update for each of 29 actuators, with source-aligned regressor $\phi_s=\widetilde z_s-\widetilde q_s$ and response $y_s=\widetilde\tau_s/K_p$. Recursive least squares is standard identification machinery [4]; this implementation does not provide calibrated posterior uncertainty or a convergence guarantee under faults. The frozen record uses forgetting factor 0.9 and gain projection onto $[0.2,1.5]$. The heuristic requires at least ten valid samples, residual RMS at most 0.02 rad, excitation at least 0.02 rad, gain deviation beyond a 0.10 dead band, and packet age at most three control ticks. These are development-tuned thresholds, held unchanged for the navigation screen.

Amplitude and slew bounds apply to the **corrective offset before final actuator-range clipping**:

$$
|\delta^b_{t,j}|\leq 0.20\ \mathrm{rad},\qquad
|\delta^b_{t,j}-\delta^b_{t-1,j}|\leq (2.0\ \mathrm{rad/s})\Delta t.
$$

The final target is $u_{t,j}=\operatorname{clip}_{\mathcal U_j}(r_{t,j}+\delta^b_{t,j})$, and the effective offset is $u_{t,j}-r_{t,j}$. This equation describes the effective control-range-limited target. When the entire bounded correction vector is zero, the wrapper preserves the original PPO action path. A raw gate request of zero can still leave a nonzero slew-limited residual during withdrawal. Actuator-range clipping can reduce the effective offset abruptly, and the nominal policy target can change faster than the corrective-offset bound. These interface limits do not establish whole-body stability or a hardware timing guarantee.

A critical identifiability issue arises if an effort sensor is scaled by unknown $s_j$:

$$
\widetilde\tau_{t,j}\approx s_jg_{t,j}K_{p,j}(u_{t,j}-q_{t,j}).
$$

A single effort channel often identifies only the **product** $s_jg_{t,j}$; it cannot in general distinguish actuator-gain degradation from sensor-scale shift without independent information or a richer identifiable model. More excitation within this scalar regression alone does not separate the two factors. A selective controller must sometimes abstain, but the severe-fault results also show the cost of withholding needed correction.

## 3. Experiments and protocol

The S0 smoke validated the pinned G1 checkpoint, CUDA JAX closed-loop execution, control-time loop, GitHub write path and independent raw CSV auditor (12 episodes, 160 control ticks). The subsequent S1a development screen ran **4 scenario families × 4 methods × 2 paired scenarios = 32 episodes** at 400 control steps (50 Hz), with a fixed walk–turn–stop–resume phase sequence. Speeds can differ across scenario IDs/families; methods are paired within each family/scenario.

**Scenario families:** healthy; 0.70 servo gain after a hidden onset; 0.70 gain with unannounced restoration; healthy servo gain with effort telemetry multiplied by 0.8. The rollout also includes delay, dropout and measurement noise in the declared telemetry channel.

**Methods:** no target correction; privileged true-gain oracle; estimated inverse; and the frozen heuristic gate. The scenario IDs and sensor noise draws are paired across methods within each family; the gain and restoration labels remain hidden from the practical controllers. Physics was evaluated using the pinned MuJoCo 3.16.0 and JAX 0.12.0.1 on a Secure RTX A6000, with the verified nominal PPO checkpoint tree hash.

**Metrics:** post-onset capped planar-velocity squared tracking loss, forward progress projected onto body heading during the exposure window, time mean of the maximum absolute effective offset across all 29 actuators while the simulated plant is healthy, gain-estimation error (evaluation only), physical falls, correction-bound violations and restoration withdrawal. The original withdrawal metric is the first tick at which every effective actuator offset is below 0.01 rad. It does not require a quiet interval. The retrospective S1b audit additionally checks ten consecutive quiet ticks, online confirmation time, and recurrence. The reporting denominator distinguishes scheduled restoration, restoration reached and observed withdrawal.

The source/data identifiers are retained in the evidence section. S1a, the CPU bench v1 and the navigation screen are development experiments. Section 4.2 separately reports the prespecified CPU test split on new scenario seeds; Section 4.3 reports a post-hoc development diagnostic. Neither is pooled with the GPU screen. The separate original WP2.2 scientific attempt is not replayed or merged into these results.

## 4. Measured GPU results

Each cell below contains **two paired scenarios**; values are means computed from raw `episodes.csv`, not new measurements.

| Plant/sensor condition | Controller | Tracking loss ↓ | Forward progress (m) | Healthy-plant correction (rad) |
| --- | --- | ---: | ---: | ---: |
| Gain 0.70 | None | 0.085517 | 3.621946 | 0 |
| | Oracle | 0.028719 | 2.220856 | 0 |
| | Estimated inverse | 0.031378 | 2.228384 | 0.083154 |
| | Heuristic gate | 0.038328 | 2.440928 | 0.000116 |
| Gain 0.70 then restore | None | 0.061005 | 2.649040 | 0 |
| | Oracle | 0.030879 | 2.104550 | 0.000673 |
| | Estimated inverse | 0.031503 | 2.114995 | 0.083257 |
| | Heuristic gate | 0.036317 | 2.258562 | 0.002404 |
| Healthy plant | None | 0.022096 | 1.827288 | 0 |
| | Oracle | 0.021619 | 1.838226 | 0 |
| | Estimated inverse | 0.021339 | 1.803680 | 0.075119 |
| | Heuristic gate | 0.022658 | 1.838078 | 0.000321 |
| Sensor scale 0.8, healthy plant | None | 0.026801 | 1.746148 | 0 |
| | Oracle | 0.026801 | 1.746148 | 0 |
| | Estimated inverse | 0.031381 | 1.641541 | 0.107939 |
| | Heuristic gate | 0.031044 | 1.660157 | 0.043697 |

**Fault compensation and stopping behavior.** The heuristic reduces gain-fault loss by about 55.2% versus correction-off. Its lower recorded forward distance is not an established performance penalty: `progress_m` accumulates heading-projected displacement over observed post-onset ticks, including commanded stops. In the 75-tick stop segment, the two uncorrected gain-fault scenarios average 0.329 and 0.349 m/s forward velocity despite a zero command; the heuristic averages 0.054 and 0.274 m/s, and the oracle 0.073 and 0.122 m/s. Some extra uncorrected distance therefore reflects unwanted motion. The heuristic's second stopping case remains poor. The [complete NPZ audit](review_audits/2026-11-28/s1b_all32_audit.json) covers all 32 episodes in 16 trace cells and reconstructs the recorded metrics within 2.39 × 10⁻⁷. The loss improvement includes turning (28.6%), stopping (42.9%) and resuming (28.4%). **Lower velocity loss alone is not proof of improved navigation success.**

**Restoration behavior.** Both restoration episodes reached the unannounced healthy return. The heuristic first crossed below 0.01 rad in 5 and 6 steps (median 5.5, or 110 ms). The first ten-tick quiet intervals began at 12 and 31 ticks after restoration; they could be confirmed online at 21 and 40 ticks (0.42 and 0.80 s). One scenario later exceeded the threshold again at +161 ticks. These are transient-release observations, not permanent withdrawal. The ungated estimated inverse crossed below the threshold in 0/2 and kept applying offsets. An inactive no-correction arm is not an adaptive withdrawal baseline.

**Sensor confounding.** A 0.8 torque-scale perturbation at healthy actuator gain increased the heuristic's mean tracking loss from 0.026801 (none) to 0.031044 while causing 0.043697 rad mean unnecessary correction. The inverse method's unnecessary correction reached 0.107939 rad. This is a negative result indicating that effort-channel model mismatch can trigger the adaptation logic itself.

**Safety and statistical scope.** The 32 measured S1a episodes recorded no falls and no reported control-bound violations. Two paired episodes per cell are insufficient to estimate rare-failure rates, generalize to unseen gait regimes or claim physical-robot safety. Bootstrap intervals obtained from two points should not be treated as meaningful population confidence intervals.

### 4.1 Frozen CPU benchmark: selectivity and severe-fault failures

The separate [frozen CPU v1 dataset](https://github.com/pchatla-arch/anticipatory-balance/tree/be29666cd6d66323c5e667dff8261b33343f063b/results/bench_dev_cpu_v1_frozen) contains 864 episode records at a 300-tick horizon: nine scenario families × three telemetry presets × four methods × eight paired scenarios. The [independent reconstruction](review_audits/2026-11-28/cpu_v1_864_audit.json) exactly reproduces all 108 summary cells. These records reuse 72 family/scenario keys across methods and presets; they are not 864 independent scenarios. They are not pooled with the GPU screen.

| Condition | No correction | Bounded inverse | Heuristic gate | Oracle |
| --- | ---: | ---: | ---: | ---: |
| Gain 0.70, declared: planar tracking loss | 0.073420 | 0.029546 | 0.032183 | 0.028284 |
| Gain 0.55, declared: falls | 8/8 | 0/8 | 6/8 | 0/8 |
| Gain 0.55, exact: falls | 8/8 | 0/8 | 3/8 | 0/8 |
| Gain 0.55, noisy zero-latency: falls | 8/8 | 0/8 | 4/8 | 0/8 |
| Gain 0.70, stale telemetry: loss | 0.057043 | 0.031745 | 0.057043 | 0.030041 |

In the first 20 post-onset ticks of the declared severe-fault traces, the heuristic applies correction in only 0.78% of leg-actuator decisions; residual and age checks reject 54.17% and 35.00%, respectively. The completed gate-rule diagnostic on [issue #53](https://github.com/pchatla-arch/anticipatory-balance/issues/53#issuecomment-7250183693) tests these mechanisms by disabling each rule separately and both together; Section 4.3 reports its results [7]. The inverse's severe-fault recovery does not remove its substantially larger unnecessary offsets to healthy or sensor-confounded actuators.

![Audited GPU command-phase and restoration behavior](review_audits/2026-11-28/figures/s1b_gpu_phases.png)

![Frozen CPU severe-fault and false-intervention results](review_audits/2026-11-28/figures/s1b_cpu_limitations.png)

### 4.2 Held-out CPU test split

The [test registration at `1b0c765`](https://github.com/pchatla-arch/anticipatory-balance/blob/1b0c7657a3e67432716319f9d354eec537ce2918/results/bench_test_cpu_v1_frozen/declared/registration.json) specifies split seed 13000 and eight paired scenarios for each of gain 0.85, gain 0.70, gain 0.55 and gain 0.70 with restoration [6]. The test retains the frozen estimator, gate, correction bounds, nominal policy and 300-tick walk–turn–stop–resume schedule. The complete [test results at `53e724b`](https://github.com/pchatla-arch/anticipatory-balance/tree/53e724b3cb365d902c0b77d2ef15e1466e548dd7/results/bench_test_cpu_v1_frozen) contain 128 records for each of three telemetry presets, or 384 method/preset records over 32 distinct family/scenario IDs. None of those IDs occurs among the 72 development IDs. These are held-out seeds within the specified families, not unseen fault families or independent draws for every method/preset record.

| Held-out condition | No correction | Bounded inverse | Heuristic gate | Oracle |
| --- | ---: | ---: | ---: | ---: |
| Gain 0.55, declared: falls | 8/8 | 0/8 | 5/8 | 0/8 |
| Gain 0.55, noisy zero-latency: falls | 8/8 | 0/8 | 3/8 | 0/8 |
| Gain 0.55, exact: falls | 8/8 | 0/8 | 1/8 | 0/8 |
| Gain 0.70, declared: planar tracking loss | 0.073323 | 0.033851 | 0.038202 | 0.031761 |

The noisy zero-latency preset is `declared_fast`: the declared noise and dropout remain, but additional delivery latency is zero. Exact telemetry also removes those measurement errors and dropout. The gate's severe-fault failures therefore persist on held-out seeds and vary with telemetry. Zero observed inverse/oracle falls in eight scenarios per cell is a finite-sample result, not a reliability guarantee. The [separate CSV readback](review_audits/2026-11-28/bench_test_gate_diagnostic_audit.json) reproduces all 48 test-cell mean losses and fall counts, finds no nonfinite test record, and checks the split separation.

### 4.3 Post-hoc gate-rule diagnostic

The [D4 diagnostic](https://github.com/pchatla-arch/anticipatory-balance/tree/70d919c489b16dfd5a32c969f5aaccaf1683b550/results/diag_gate_rules_dev_cpu_v1) uses the same eight paired development scenarios and four gate configurations: frozen, age rule disabled, residual rule disabled, and both disabled [7]. All other settings remain fixed. Each configuration has 24 declared-telemetry records across severe gain loss, effort-sensor scale 0.8 and stale telemetry, plus eight exact-telemetry severe-fault records. This is an explanatory post-hoc intervention; no variant is selected as a new method.

| Gate configuration | Gain 0.55 declared loss | Declared falls | Exact falls | Sensor-scale healthy-plant offset (rad) | Stale-family offset (rad) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | 1.8547 | 6/8 | 3/8 | 0.0466 | 0.0000 |
| Age rule disabled | 1.1537 | 3/8 | 3/8 | 0.0715 | 0.0016 |
| Residual rule disabled | 0.2465 | 1/8 | 0/8 | 0.0660 | 0.0000 |
| Both disabled | 0.0369 | 0/8 | 0/8 | 0.1041 | 0.0870 |

The residual test accounts for most severe-fault losses in this diagnostic: removing it alone changes declared-telemetry falls from 6/8 to 1/8, while removing the age rule alone changes them to 3/8. The residual test can reject the estimator's own transient after a large gain step. The decision precedes capture of the current packet, so a packet with the maximum declared three-tick latency can be four ticks old at decision time and fail the three-tick age threshold. Removing both rules recovers these eight severe-fault scenarios but increases unnecessary offsets on the confound families. The [independent CSV readback](review_audits/2026-11-28/BENCH_TEST_GATE_DIAGNOSTIC_AUDIT.md) reconstructs all 16 diagnostic cells and confirms exact row-level agreement between the frozen variant and the corresponding 32 bench-v1 records for loss, falls, healthy-plant offset, applied offset and termination step. The frozen heuristic remains the evaluated method.

## 5. Implementation and evidence audit

The actuator evaluation includes an independent recomputation of every mean loss directly from raw episode rows, checks complete family/method cells, exact scenario ID pairing and full reported row count, and publishes each result directory to a dedicated GitHub branch with remote SHA readback. A separate provider query confirmed the GPU pod stopped after final publication. Partial development runs are retained and labeled, never silently combined with later attempts.

- S0 source and result: [12-row smoke](https://github.com/pchatla-arch/anticipatory-balance/tree/foresight/experiment-results/results/g1_course_dev_20261127T024308Z_104a34).
- S1a source commit `89b6d0dd31020f00032330c76684c727b1f697a0`; [32-row dataset and raw traces](https://github.com/pchatla-arch/anticipatory-balance/tree/foresight/experiment-results/results/g1_course_dev_20261127T032240Z_5fc7dd); publication commit `896000b68aa9c7ea6efcd33ea33b4973ed629bb0`.
- S1b complete independent readout: [S1B_ANALYSIS_20261128.md](review_audits/2026-11-28/S1B_ANALYSIS_20261128.md).
- Full execution/status record: [EXPERIMENT_TRACKER.md](EXPERIMENT_TRACKER.md).

## 6. Instrumented perception-guided navigation

### 6.1 Integration history and implemented architecture

The simulated G1 scene contains a stationary cylinder at (2.8 m, 0 m), radius 0.30 m, with explicit obstacle contact pairs for the torso, pelvis and two thighs. Evaluator-only forced overlap first verified those four pairs. A head-mounted MuJoCo renderer supplies 96 × 96 metric depth at 10 Hz. A geometric detector assumes a flat floor and a known approximate 0.30 m cylinder radius, and estimates the obstacle location from depth; the planner does not receive its true scene position. Simulator localization and calibrated camera extrinsics are used and are disclosed information advantages. This is simulated sensing on the G1 model, not physical G1 camera data.

An initial 800-tick healthy pilot lost useful obstacle observations during its turn, commanded a conservative stop and failed the route. A revised static-memory rule retains a previously confirmed depth-estimated obstacle after it leaves view, provided fresh camera delivery continues and remaining waypoint segments pass the configured inflated-disk clearance check. That stationary-scene heuristic enabled one 1,186-tick healthy goal-reaching rollout. A subsequent seed-1 pair reached the goal under gain 0.70 with correction off and with the frozen heuristic in 1,159 and 1,111 ticks, respectively. Its missing full-rate telemetry and approximately 2.40 cm of pre-fault pose divergence motivated the present screen. These earlier revisions are historical development evidence, not replications of the current frozen design. Their [raw evidence and audits](PROJECT_PLAN_AND_REVIEW_HANDOFF.md#3-experiment-inventory) remain available, including the failed pilot.

![Implemented navigation and adaptive-execution architecture. Depth runs at 10 Hz; navigation, the frozen PPO actor and correction run at 50 Hz. Simulator pose and camera extrinsics aid navigation. True labels are used only for physics/scene setup and evaluation. Corrective-offset bounds precede final actuator-range clipping.](review_audits/2026-11-28/g3_screen/figures/g3_implemented_architecture.png)

### 6.2 Frozen nine-episode development protocol

The [screen manifest](G3_INSTRUMENTED_SCREEN_20261128.json) fixes seed 20261128, seven condition cells and two correction-off repeats: healthy/{none, heuristic}; gain 0.70/{none, heuristic}; gain 0.55/{none, heuristic, inverse}; and healthy/none plus gain-0.70/none repeated. All use one unchanged source revision, checkpoint, camera, scene, telemetry channel and planner. No controller was retuned during execution. The two repeats sample replay variability; nine episodes are **not nine independent scenario seeds**. The original 72-row registration remains unexecuted and is not replaced by implication.

The goal is (5 m, 0 m), with a 0.20 m acceptance radius and a 1,200-tick, 24-second limit. The injected gain affects 12 leg actuators; estimation and practical correction operate over all 29 actuators. In faulted arms, leg-servo gain changes at tick 200 and returns to nominal at tick 900; the fault interval is therefore [200, 900), or 4–18 seconds. All arms run the same causal telemetry and shadow estimator; correction-off arms apply exactly zero offset. Every control tick records commands, measured body-frame velocity, all 29 gain estimates and offsets, packet timing, pose, configured contacts, fall flags and termination cause. Actual external RGB is recorded at 10 Hz.

The primary endpoint for the paper and G3-B2 is uncapped forward-velocity MSE: each post-step pelvis/body-frame forward-velocity sample is compared with the command applied on that control tick. A window is eligible whenever all 700 ticks in [200, 900) are present, finite, fall-free and free of the configured contacts. **A goal timeout does not withhold a complete, valid window's primary.** For healthy arms, [200, 900) is the aligned reference window. Falls, contacts, goal attainment, timeout and final goal distance remain separate outcomes. Incomplete or invalid windows retain null primary values and explicit coverage, so a short falling trajectory cannot appear to win through truncated exposure.

The original screen registration required goal success as an additional condition; its saved audit fields therefore contain only three primary values. Those immutable legacy fields are preserved. Applying B2 eligibility to the screen is an explicitly retrospective reanalysis: it yields eight eligible windows and leaves the severe correction-off window ineligible. G3-B2 registers this rule prospectively with a 1,600-tick horizon and the same [200, 900) window. Forward MSE differs from the earlier capped planar loss. Complete-window comparisons still reflect controller-specific closed-loop paths and commands, so they remain descriptive.

### 6.3 Complete outcome accounting

| Condition / correction | Outcome | Observed (s) | Goal distance (m) | Window RMSE (m/s) | B2 primary eligible |
| --- | --- | ---: | ---: | ---: | --- |
| Healthy / off | Timeout | 24.00 | 0.407 | 0.1045 | Yes |
| Healthy / heuristic | Timeout | 24.00 | 0.506 | 0.1043 | Yes |
| 0.70 / off | Goal | 23.10 | 0.188 | 0.1496 | Yes |
| 0.70 / heuristic | Timeout | 24.00 | 0.371 | 0.1297 | Yes |
| 0.55 / off | Fall flag / terminated | 6.22 | 3.769 | 1.1091‡ | No |
| 0.55 / heuristic | Goal | 21.70 | 0.191 | 0.2186 | Yes |
| 0.55 / inverse | Timeout | 24.00 | 0.647 | 0.1446 | Yes |
| Healthy / off repeat | Timeout | 24.00 | 0.376 | 0.1040 | Yes |
| 0.70 / off repeat | Goal | 23.36 | 0.185 | 0.1479 | Yes |

The table reports square roots of the primary forward MSE under the B2 rule. ‡ Only 111/700 fault ticks were observed before the severe correction-off termination; its truncated-window diagnostic RMSE is not an eligible primary. The other eight records each have a complete, finite, fall-free, contact-free window, including all five timeouts. The original outcome counts remain three goals, five timeouts and one environment fall flag; these are not a pooled method success-rate estimate.

A timeout records failure to enter the goal radius within this fixed 24-second cap. The 1,200-tick horizon is too short for the observed healthy route executions: all three healthy episodes are still approaching the goal when the cap truncates them. Thus these timeouts diagnose the horizon's inadequacy for this detour geometry; they do not show that adaptation sacrifices progress. No configured cylinder-contact activation or nonfinite tick was recorded in any arm. These contact measurements cover only four explicit pairs sampled at control-tick endpoints; they do not establish whole-body or substep collision freedom. The severe correction-off arm raised the environment fall/termination flag after step 310, with pelvis height about 0.037 m; it observed only 111 of 700 fault ticks. Its diagnostic RMSE of 1.109 m/s is therefore not a like-for-like comparison with full-window values. The video ends at the last captured pre-step frame, before the final terminating state.

**Command tracking and horizon truncation.** The [raw-trace B2 readback](review_audits/2026-11-28/g3_screen/b2_eligibility_readback.csv) gives moderate-heuristic primary forward MSE 0.016833 m²/s², versus 0.022376 and 0.021871 for the two moderate correction-off runs. The first uncorrected run averages 0.331 m/s against a 0.288 m/s forward command during the fault window. Faster arrival here reflects overspeed, not better navigation. Under the severe fault, the inverse's complete-window MSE is 0.020915 m²/s² and the heuristic's is 0.047785 m²/s²; correction-off falls before completing the window. The heuristic remains upright and reaches the goal in this single observation, while the inverse remains upright through the cap. Completion timestamps and terminal distances are retained descriptively; this healthy-truncating deadline does not establish that more accurate tracking sacrifices progress.

**Replay variability.** Both healthy correction-off runs time out, at 0.407 and 0.376 m from the goal; their final positions differ by 0.085 m. Their observed reference-window RMSE differs by 0.000504 m/s, larger than the 0.000137 m/s healthy none/gate difference. Both moderate correction-off runs succeed, in 23.10 and 23.36 seconds, with fault-window RMSE 0.1496 and 0.1479 m/s. Whole-common-trajectory RMS position separations are 0.0614 m for the healthy repeats and 0.0774 m for the moderate repeats. These two replay checks quantify only the observed repetitions and do not define a population noise bound or a statistical significance threshold.

**Terminal approach.** A [retrospective analysis](review_audits/2026-11-28/g3_screen/TERMINAL_APPROACH_ANALYSIS_20261128.md) of the final 100 ticks finds that healthy off, its repeat, healthy heuristic and moderate heuristic reduce goal distance on all 100 ticks, closing 0.647, 0.682, 0.664 and 0.664 m, respectively. All retain nonzero forward commands, consistent with the pinned final-goal command law, and have no recorded terminal-window fall, configured contact or nonfinite state. Waypoint index was not logged, so command-law agreement is not direct proof of the internal target state. This supports horizon truncation as the explanation for the observed healthy timeouts. Completion beyond the cap was not observed and is not imputed; the original timeout outcomes remain unchanged.

**Healthy false intervention.** The healthy heuristic applies nonzero effective offsets above 0.0001 rad on 81 control ticks, primarily in non-leg joints; one tick also affects a leg joint. Its peak across all joints is 0.0400 rad. The first actual non-leg correction occurs at tick 51, and the none/gate trajectories remain nearly identical before that action. Their separation grows to 2.32 cm by tick 200. Pre-fault drift is therefore not a clean measure of GPU replay variability: controller interventions also differ. This observation does not establish that these offsets caused the later timeout; both healthy correction-off runs also fail the fixed deadline.

**Recovery and interface bounds.** The moderate heuristic's first ten-tick all-joint quiet interval begins at tick 920 and is confirmed at 929, 0.58 seconds after restoration; no later threshold recurrence is observed. The severe heuristic confirms quiet at tick 919, 0.38 seconds after restoration, but right-shoulder-yaw corrections exceed 0.01 rad again at ticks 938–939. Its retrospective quiet tail starts at tick 940, 0.80 seconds after restoration. The severe inverse never falls below the all-joint 0.01-rad threshold after restoration and applies nonzero correction on 1,198 of 1,200 ticks, including 198/200 pre-fault ticks. The observed recovery horizons are 300, 185 and 300 ticks, respectively. Two of these three adaptive episodes exhibit a ten-tick quiet interval, with the severe-heuristic recurrence retained; this is an observed-horizon count, not permanent release or a population reliability estimate.

All bounded offsets satisfy the configured 0.20-rad amplitude and 2-rad/s slew limits within numerical tolerance. Effective offset changes after final actuator-range clipping can be faster: observed maxima are 3.30 rad/s for the moderate heuristic, 7.37 rad/s for the severe heuristic and 7.48 rad/s for the severe inverse. This follows the implemented interface definition; the bound is not a limit on the complete joint target or its final effective correction. A tighter effective-command governor would require a separate implementation and evaluation.

![All nine observed navigation trajectories, grouped by actuator condition. The two repeats use the same seed and controller; they are replay checks rather than additional independent scenario seeds. Endpoints include task failures and the severe correction-off termination.](review_audits/2026-11-28/g3_screen/figures/trajectories.png)

![Task outcomes and phase-level forward tracking errors for the complete screen. All eight complete valid reference/fault windows are primary-eligible under the B2 rule, including timeout episodes. The severe correction-off trace ends after 111 fault ticks; its truncated diagnostic error must not be ranked against full-window errors.](review_audits/2026-11-28/g3_screen/figures/outcome_phase_diagnostics_b2.png)

### 6.4 Independent recomputation and reproducibility

The [complete screen audit](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md) maps every table cell and figure to saved raw traces, manifests and decoded H.264 files. Runtime source is `3e76c94525952cd1c6ed0b3b455759a06809bc2e`; the checkpoint and frozen heuristic hashes are recorded in each episode. An original audit field labeled generically as effective maximum offset actually covered leg joints only. A post-run reporting correction at `b0abafeae365b87a61784c8793dfed7302e01a57` computes all-joint and leg-only values separately. It does not change runtime behavior, task outcomes or primary tracking metrics; the original audits remain preserved. The retrospective summarizer is separately versioned at `41a7cda7521118d5c568f3f3feeb5889d494f6f4` and verifies raw files against the immutable results commit.

The final scientific results are pinned to [commit `756b9c97887a0c97301f8fc227c9c4c25e2c5254`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c97887a0c97301f8fc227c9c4c25e2c5254/results/g3_screen_20261129T035505Z_2183bc). The aggregate runtime audit and corrected re-audit both pass for all nine episodes. An [external provider receipt](https://github.com/pchatla-arch/anticipatory-balance/blob/6279bb67b222297e815d63320714302c9d034206/results/g3_screen_20261129T035505Z_2183bc/external_provider_stop_receipt.json) records the pod as EXITED at the independent readback, November 28 at 8:42:04 p.m. Pacific. Provider lifetime through that observation is about 50 minutes 48 seconds, implying at most $0.5843 GPU compute at the displayed $0.69/hour rate. This is an elapsed-time estimate, not a posted invoice; storage is excluded.

**Compute accounting.** The reconciled [GPU ledger](gpu_ledger.md) records ten earlier receipt-matched navigation allocations totaling 83 minutes 1 second and $0.982763 posted GPU compute. The completed screen adds 50 minutes 35.513 seconds and $0.581833. The first B2 preflight failure adds 4 minutes 20.673 seconds and $0.078955 posted GPU; the original B2 partial batch adds 154 minutes 28.717 seconds and $1.776630 posted GPU. These thirteen allocations total **292 minutes 25.903 seconds and $3.420182 posted GPU compute**, excluding storage. Their provider shutdown and billing evidence are reconciled. The separate amended-cohort allocation at $1.09/hour stopped at 21:35:40 UTC after 103m02.130s; an independent GET at 21:44:54 UTC verified EXITED. At the [final 23:11 UTC readback](review_audits/2026-11-29/provider/B2_ATTEMPT3_FINAL_BILLING.json) all three hourly buckets including the stop-hour are posted: GPU $1.871898 and disk $0.012153 separately. The provider audit records deletion at 22:50:06 UTC; current GET returns 404, preserving the earlier EXITED receipt. The final observed attributed GPU subtotal is $5.292080, excluding storage and unassigned allocations; the elapsed estimate $1.871812 is not additive. The ledger preserves query times, storage, estimates, wider-account scope and unassigned allocations. B6's original missing-row requirement is resolved; closing a new allocation remains separate work.

Here “independent audit” means a separate raw-data-to-metric implementation and code review, not external or blinded peer review. The [actual simulator comparison videos](review_audits/2026-11-28/g3_screen/video/README.md) show all nine arms, mark fault/restoration times and explicitly hold the last frame after a shorter episode. No generated robot imagery is used as evidence.

### 6.5 Original B2 batch: partial execution and complete outcome accounting

The original B2 registration extends the horizon to 1,600 ticks (32 seconds) over seven condition cells and seeds 11–15, retaining the same fault/reference window, checkpoint, frozen heuristic and controller [8]. Run `20261129T054246Z_29878b`, source `b1270707`, terminated with 32 of 35 episode records published. The final status records `Source, frozen heuristic or plan changed before episode`; the exact failed guard input is not identified in the published terminal record. The three seed-15 severe-condition episodes were not executed. They remain missing, rather than being counted as observed failures or retrospectively filled by another cohort.

A fresh [local-script reread](review_audits/2026-11-29/g3_b2/attempt2_full_readback.json) independently processes all 32 published `control_trace.jsonl` files at immutable result revision `a4b07195`, totaling **8,057 control ticks**. All read records pass the script's hash, provenance, coverage-schema and finiteness checks. There are **25 early perception-acquisition stops at 30 ticks, six goal completions and one fall**; no timeout or configured-contact activation is recorded. The prior characterization of all 32 records as null or containing no physics is contradicted by these saved traces. Early stops are measured system failures, while their unobserved fault windows remain missing measurements.

| Condition / correction | Published / 5 | Acquisition stops | Goals | Falls | Eligible windows | Primary MSE (m²/s²) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Healthy / off | 5 | 4 | 1 | 0 | 1 | 0.00615464 |
| Healthy / heuristic | 5 | 4 | 1 | 0 | 1 | 0.00740920 |
| 0.70 / off | 5 | 4 | 1 | 0 | 1 | 0.01034463 |
| 0.70 / heuristic | 5 | 4 | 1 | 0 | 1 | 0.00809921 |
| 0.55 / off | 4 | 3 | 0 | 1 | 0 | — |
| 0.55 / heuristic | 4 | 3 | 1 | 0 | 1 | 0.11926880 |
| 0.55 / inverse | 4 | 3 | 1 | 0 | 1 | 0.00722616 |

Every populated primary cell contains **one observation, seed 13**. On that seed, both moderate-condition arms reach the goal; heuristic forward MSE is 21.7% below correction-off. In the severe condition, correction-off falls after 286 total ticks with only 86/700 fault-window samples, so its primary is null. The heuristic and inverse both reach the goal; inverse MSE is 93.9% below heuristic MSE. Healthy heuristic MSE is 20.4% above correction-off. These are descriptive same-seed comparisons under different closed-loop trajectories and commands, with no confidence interval or multi-seed benefit claim. The severe-off capped planar loss of 3.660782 includes a missing-window penalty; it is not measured forward MSE and is not used to rank the surviving arms.

![Outcomes for all 35 scheduled original-B2 records. Each column is a registered seed and each row a condition. Twenty-five early acquisition stops, six goals, one fall and three unexecuted records are retained. Only seed 13 supplies complete eligible tracking windows; the severe-off fall does not.](review_audits/2026-11-29/g3_b2/outcome_matrix.png)

The original batch exposes a perception-acquisition limitation before the actuator comparison: seeds 11, 12 and 14 stop in every cell, and seed 15 stops in each of its four executed cells. Seed 13 acquires the obstacle despite a substantial initial bearing and yields all six eligible windows. Initial pose therefore provides a plausible explanatory factor, but a simple heading cutoff is not a validated causal model of detector success. No whole-body or substep contact guarantee follows from zero activation of the four configured pairs. Registered video was enabled only for seed 11; there is no saved seed-13 robot video to illustrate these successful routes.

### 6.6 Separate amended start-pose cohort

A new user-operated attempt, `20261129T195331Z_2da9b7`, records source `c122f96` and a different executed-plan hash [8]. Its registered seeds are **44, 60, 95, 104 and 125**. The plan states that a CPU reset-pose scan selected these seeds by initial bearing before the amended GPU run; the complete 11–140 candidate scan is not included in that source revision, so the ranking cannot be independently reconstructed from its published artifacts alone. The recorded seed-selection rule uses an absolute-bearing limit of 0.15 rad; the runtime guard uses 0.30 rad. The evaluator, checkpoint, heuristic, seven condition cells, 1,600-tick horizon and [200,900) window remain unchanged. This is an amendment after observing acquisition failures, so the data estimate performance conditional on the selected starting geometry. It is neither a repair of the archived outcomes nor a held-out navigation test.

At the fixed review cutoff [immutable snapshot `0bf47758`](https://github.com/pchatla-arch/anticipatory-balance/tree/0bf477581c83ad6fd596921774a067a516f8ef0c/results/g3_b2_20261129T195331Z_2da9b7), published November 29 at 12:16:06 PT, all seven seed-44 cells are present. The [independent first-seed reread](review_audits/2026-11-29/g3_b2/attempt3_seed44_0bf4775.json) verifies **6,396 control ticks and 37 result blobs**, with no provenance errors. It finds **five goals and two falls**, no early acquisition stop, timeout, configured-contact or nonfinite episode, and **five eligible primary windows**. The first two healthy traces are unchanged from the earlier readback. The published selected-pose check passes all five seeds, with maximum absolute initial bearing 0.12528 rad; it does not replace outcome verification on each seed.

| Seed-44 condition / correction | Outcome | Control ticks | Window ticks / 700 | Primary MSE (m²/s²) |
| --- | --- | ---: | ---: | ---: |
| Healthy / off | Goal | 1,070 | 700 | 0.00565310 |
| Healthy / heuristic | Goal | 1,071 | 700 | 0.00539213 |
| 0.70 / off | Goal | 1,201 | 700 | 0.01604054 |
| 0.70 / heuristic | Goal | 1,138 | 700 | 0.01228799 |
| 0.55 / off | Fall | 287 | 87 | — |
| 0.55 / heuristic | Fall | 307 | 107 | — |
| 0.55 / inverse | Goal | 1,322 | 700 | 0.00909832 |

On this seed, healthy heuristic MSE is 4.6% below correction-off and moderate heuristic MSE is 23.4% below correction-off; all four episodes reach the goal. Under severe gain loss, **both correction-off and the frozen heuristic fall, while the bounded inverse reaches the goal**. The two fallen windows are incomplete and ineligible, so no severe primary difference or percentage ranking is reported. These are valid scientific failures and remain in the outcome table. Initial acquisition is demonstrated for this seed, but severe-fault robustness is not. At this historical cutoff the other four seeds were not yet published. The terminal analysis below supersedes that interim coverage without pooling the original-cohort seed 13.

#### Terminal amended cohort — all 35 scheduled episodes

The [terminal publication `22a0746b`](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7) declares COMPLETED_DEVELOPMENT_SCREEN at 21:35:35.848 UTC, November 29. The [outcome matrix figure](review_audits/2026-11-29/g3_b2/attempt3_outcome_matrix.svg), [independent trace summary](review_audits/2026-11-29/g3_b2/attempt3_terminal_trace_summary.json) and [35-row CSV](review_audits/2026-11-29/g3_b2/attempt3_terminal_trace_summary.csv) account for **33,856 ticks, 26 goals, nine falls, 26 eligible windows, no early acquisition stops, timeouts, configured contacts or nonfinite records**. Seed 44's previously audited files are unchanged; the 28 later traces were reread in full with Git SHA1 verification and checked against the actual gain schedule, contiguous ticks, recorded events and frozen method. The raw configurations and episode manifests match the registration, checkpoint and heuristic. The execution manifest is unchanged and its seven protocol fields match the pinned plan. This session uses connector-side equivalent calculations rather than a new local execution of the Python readback; all 28 later per-episode raw status blobs have now also been checked directly for source, seed, adapter, tick counts and outcomes.

| Condition | Goals / 5 | Falls / 5 | Observed window ticks / 3500 | Eligible / 5 | Mean forward MSE (m²/s²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Healthy off | 5 | 0 | 3500 | 5 | 0.00712144 |
| Healthy gate | 5 | 0 | 3500 | 5 | 0.00780372 |
| Gain 0.70 off | 5 | 0 | 3500 | 5 | 0.01291131 |
| Gain 0.70 gate | 5 | 0 | 3500 | 5 | 0.01063755 |
| Gain 0.55 off | 0 | 5 | 465 | 0 | — |
| Gain 0.55 gate | 1 | 4 | 1424 | 1 | 0.02853139 |
| Gain 0.55 inverse | 5 | 0 | 3500 | 5 | 0.01200322 |

For the five healthy pairs the mean gate-minus-off difference is +0.00068228 (sample SD 0.00087741). For the five moderate pairs it is −0.00227376 (sample SD 0.00399447), corresponding to 17.6% lower mean MSE; four pairs favor the gate and one does not. These are descriptive selected-seed results, not population confidence intervals. All moderate arms reach the goal. At gain 0.55, no eligible off-based primary pairs exist. The single surviving gate episode (seed 104) has MSE 0.02853139, versus 0.01167138 for its matched inverse (additional descriptive comparison, n=1; no population interval). Comparing the gate's survivor mean with the inverse's five-seed mean as though they were paired is invalid. The capped planar loss includes a missing-window penalty on terminal falls and is separately available in the CSV; it is not observed forward MSE.

The severe-fault outcome pattern is consistent with the bench's warning about the frozen gate. The five aligned starts all allow initial acquisition; the geometry-conditioned cohort does not erase the original 25 acquisition stops or establish arbitrary-heading acquisition. Contact scope is limited to four configured body pairs sampled at control endpoints. The full candidate start-pose ranking remains unverified. Seed-44 simulator recordings are archived in the [healthy gate](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_healthy_gate), [moderate gate](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_moderate_gate), [severe off](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_severe_none), [severe gate](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_severe_gate) and [severe inverse](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_severe_inverse) episode directories; later seeds did not render video by design. A separate [independent MP4 container audit](review_audits/2026-11-29/g3_b2/attempt3_seed44_video_metadata.json) at 21:59:38 UTC verifies all seven published seed-44 recordings: every Git blob SHA-1, byte count, H.264 (avc1) video-track sample count and recorded frame count agrees. The files are 320 × 240 at 10 samples/s. Severe off, gate and inverse contain 58, 62 and 265 video samples (5.8, 6.2 and 26.5 s), respectively; the corresponding raw episode outcomes are fall, fall and goal. These are file-integrity and metadata checks, not frame decoding or visual content review. No video was re-rendered or generated.

## 7. Limitations and next research direction

The first limitation is observability: a healthy actuator with a scaled effort channel can impersonate reduced proportional gain. Residual, excitation and freshness tests do not remove the product ambiguity in this estimator. A hypothesis-aware gate could compare actuator-fault and sensor-fault explanations and abstain when they remain indistinguishable, but this is an untested research direction. The held-out CPU severe-fault results show that withholding correction can lose recovery; the completed D4 diagnostic identifies the residual rule as the main source of those losses in its paired development scenarios and the age rule as an additional contributor under declared latency [6, 7]. Those explanatory variants do not justify retuning the reported method on the navigation seed.

The navigation screen has one development seed, one stationary obstacle and two repeats. Repeated outcomes cannot establish a population failure rate, and controller-specific paths and commands complicate tracking comparisons. Its 24-second horizon truncates the healthy route, so arrival before that cap cannot select a better navigation method. The B2 eligibility rule is applied retrospectively to the screen and registered prospectively for B2; the original raw screen fields are unchanged. The healthy false interventions, incomplete inverse withdrawal and post-clipping offset slew remain unresolved. Model-derived effort, privileged simulated localization, limited contact coverage and environment-level fall/termination flags further limit external validity. Learned VLA actions, learned depth estimation, hardware transfer, a hardware real-time deadline and general safety are unmeasured.

The original B2 batch adds useful failure accounting and six complete tracking windows, but all six come from one seed. The amended start-pose cohort tests a narrower initial-geometry condition and must be kept separate. All five selected seeds acquire the obstacle; nevertheless, severe gain loss causes five off and four gate falls while all five inverse arms reach the goal. This is conditional development evidence, not arbitrary-heading acquisition or erasure of the earlier failures. The provider was independently observed EXITED; final posted GPU billing is reconciled. The historical repository PDF predates these terminal results. The original 72-episode navigation matrix remains unexecuted.

## 8. Conclusion

The n = 8-per-cell bench and held-out test split establish a concrete limitation of the frozen heuristic: severe-fault falls persist on new seeds and depend on telemetry, while the bounded inverse and oracle have no observed falls in the corresponding eight-scenario cells. The post-hoc gate-rule diagnostic explains how residual-transient rejection and decision-time packet age withhold needed correction. A frozen humanoid policy, simulated head-depth obstacle planner and causal actuator adapter also operate together with full-rate telemetry and authentic video evidence. The nine-episode screen's 1,200-tick cap truncates every healthy run; earlier arrival by overshooting arms provides no evidence of better navigation. The subsequent B2 batch contributes 25 acquisition stops, six goals and one fall across 32 published records, with all six eligible tracking windows on seed 13. The amended geometry-selected cohort completes all 35 records, with 26 goals and nine falls: severe off falls in 5/5, gate in 4/5 and inverse in 0/5. Moderate gated MSE is lower on average across five pairs but not in every pair. No eligible severe off-based tracking contrast exists. Complete valid windows remain primary-eligible despite timeout. Initial acquisition, healthy false intervention, restoration recurrence, sensor confounding and post-clipping slew remain unresolved. **Reliability is an objective, not an established property of the evaluated system.** The amended cohort does not establish that these limitations have been resolved.

## AI-use disclosure — draft for author verification

**ChatGPT** was used for technical formulation and architecture discussion; implementation and debugging of the execution and navigation integration, instrumentation and run/publication tooling; separate recomputation of published results; figure and simulator-video assembly; and drafting, revising and formatting this research review package. **Claude Code** was used for the telemetry and confound benchmark, frozen heuristic development, CPU benchmark execution and statistics, the held-out test and gate-rule diagnostic, separate review of navigation traces and manuscript claims, and the G3-B2 protocol and audit tooling. Both tools contributed code and prose; their separate audit implementations are not external or blinded human peer review. MuJoCo and the saved simulator traces produced the experimental measurements and robot footage; generated imagery was not used as experimental evidence. Prasuna Chatla directs scope and experiment authorization, operates the G3-B2 pod, and is responsible for checking the code, results, interpretation, references and this tool-by-tool account. This document is review material; the course submission must reflect the author's own understanding and words and the applicable disclosure requirements.

## References

[1] E. Todorov, T. Erez, and Y. Tassa. *MuJoCo: A physics engine for model-based control*. IEEE/RSJ International Conference on Intelligent Robots and Systems, pp. 5026-5033, 2012. [DOI: 10.1109/IROS.2012.6386109](https://doi.org/10.1109/IROS.2012.6386109).

[2] K. Zakka et al. *MuJoCo Playground*. arXiv:2502.08844, 2025. [DOI: 10.48550/arXiv.2502.08844](https://doi.org/10.48550/arXiv.2502.08844).

[3] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347, 2017. [DOI: 10.48550/arXiv.1707.06347](https://doi.org/10.48550/arXiv.1707.06347).

[4] L. Ljung. *System Identification: Theory for the User*. 2nd ed., PTR Prentice Hall, Upper Saddle River, NJ, 1999. [Author's university bibliography](https://rt.isy.liu.se/en/books/sysid/).

[5] Google DeepMind. *MuJoCo Playground G1 joystick environment*, revision `9de993826d1a486f18aec4e8d3179e93ff64ed41`, and *MuJoCo Menagerie Unitree G1 model*, revision `1b86ece576591213e2b666ebf59508454200ca97`. [Pinned environment](https://github.com/google-deepmind/mujoco_playground/blob/9de993826d1a486f18aec4e8d3179e93ff64ed41/rss2025/mujoco_playground/_src/locomotion/g1/joystick.py); [pinned model](https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/unitree_g1/README.md). Accessed November 28, 2026 (Pacific). Upstream hardware-transfer claims do not validate the adaptations evaluated here on hardware.

[6] P. Chatla. *Frozen actuator benchmark v1 and prespecified held-out CPU test split*, project experiment records, November 2026. [Development results, `be29666`](https://github.com/pchatla-arch/anticipatory-balance/tree/be29666cd6d66323c5e667dff8261b33343f063b/results/bench_dev_cpu_v1_frozen); [pre-run test registration, `1b0c765`](https://github.com/pchatla-arch/anticipatory-balance/blob/1b0c7657a3e67432716319f9d354eec537ce2918/results/bench_test_cpu_v1_frozen/declared/registration.json); [all three test presets, `53e724b`](https://github.com/pchatla-arch/anticipatory-balance/tree/53e724b3cb365d902c0b77d2ef15e1466e548dd7/results/bench_test_cpu_v1_frozen); [held-out interpretation on issue #53](https://github.com/pchatla-arch/anticipatory-balance/issues/53#issuecomment-7251121682).

[7] P. Chatla. *D4 gate-rule diagnostic: post-hoc paired development experiment*, November 2026. [Registered variants and raw results, `70d919c`](https://github.com/pchatla-arch/anticipatory-balance/tree/70d919c489b16dfd5a32c969f5aaccaf1683b550/results/diag_gate_rules_dev_cpu_v1); [diagnostic report on issue #53](https://github.com/pchatla-arch/anticipatory-balance/issues/53#issuecomment-7250183693). Variants are explanatory and do not replace the frozen heuristic.

[8] P. Chatla. *G3-B2 navigation registration, partial original-cohort results and amended start-pose cohort*, November 2026. [Original plan and runtime, `b1270707`](https://github.com/pchatla-arch/anticipatory-balance/blob/b1270707e951c903be8a5f9e66dfdf85139dc4c6/docs/adaptive_execution/G3_B2_MULTISEED_20261129.json); [original-cohort terminal results, `a4b07195`](https://github.com/pchatla-arch/anticipatory-balance/tree/a4b07195af9556624584d07a1128d8c26df36006/results/g3_b2_20261129T054246Z_29878b); [amended plan, `c122f96`](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96ec179c8bc71775872c3018909b4c57786/docs/adaptive_execution/G3_B2_MULTISEED_20261129.json); [amended-run initial manifest, `89732945`](https://github.com/pchatla-arch/anticipatory-balance/blob/897329452f68829b5bbc2d20dd24d05d4f919843/results/g3_b2_20261129T195331Z_2da9b7/execution_manifest.json). [Amended terminal results, `22a0746b`](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7). The two cohorts have different registered seed sets and plan hashes and are not pooled.
