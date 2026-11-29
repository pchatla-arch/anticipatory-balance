# Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution


**Research review draft — completed development screen, November 28, 2026 (Pacific)**
**Prasuna Chatla**
Stanford University · AA228/CS238
*Status: S1b analysis complete; contact-enabled depth-navigation integration demonstrated; all nine instrumented development episodes executed, published and independently recomputed. The GPU pod is provider-confirmed stopped. Multi-seed reliability evidence, the original 72-row study and author submission review remain open.*

**Evidence package:** [Current stages and completed screen](G3_SCREEN_READINESS_20261128.md), [S1b audit](review_audits/2026-11-28/S1B_ANALYSIS_20261128.md), and [nine-episode analysis](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md). The report preserves negative outcomes and distinguishes retrospective diagnostics from frozen primary measures.

**Research focus:** A frozen humanoid locomotion policy follows a depth-perceived obstacle route while an online actuator-execution layer compensates for hidden servo-gain changes. The reported contribution is system integration plus a limited empirical evaluation, not a newly trained VLA or a general safety guarantee.

## Abstract

This study asks whether online actuator correction helps a frozen humanoid walking policy preserve commanded motion and complete a depth-guided obstacle route under hidden servo-gain changes. A causal, projected gain estimator drives either a bounded inverse or a heuristic-gated correction. Effort-sensor scale and actuator gain remain multiplicatively confounded, so a confident estimate need not identify a physical fault. We audit 32 GPU actuator episodes and 864 separate frozen CPU records, then execute a nine-episode instrumented navigation screen using one development seed, seven condition cells and two correction-off repeats. In the actuator GPU screen, the heuristic reduces mean gain-0.70 velocity loss by 55.2%; some extra uncorrected distance is unwanted motion during commanded stops. Healthy effort readings scaled by 0.8 nevertheless provoke harmful adaptation. In the CPU severe-fault benchmark, the heuristic falls in 6/8 declared-telemetry cases while the bounded inverse falls in 0/8. The new navigation screen exposes a different trade-off: under gain 0.55, correction-off terminates with a fall flag after 6.22 simulated seconds, the heuristic reaches the goal in 21.70 seconds, and the inverse stays upright but times out at 24 seconds despite lower observed fault-window tracking error. Healthy navigation also times out, and a gain-0.70 heuristic run misses the goal despite lower observed tracking error than its uncorrected comparator. Full-rate traces expose healthy false intervention, recovery reactivation and a distinction between bounded requested correction and effective correction after actuator-range clipping. Actual simulator videos, immutable provenance and separate raw-data recomputation support the measured outcomes. These results establish integration and useful failure cases, not a universally superior controller. **Reliability is an objective, not an established property of the evaluated system.**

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

The source/data identifiers are retained in the evidence section. All results shown here are development experiments, not an untouched held-out sample. The separate original WP2.2 scientific attempt is not replayed or merged into these results.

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

### 4.1 Frozen CPU benchmark: the selectivity and recovery trade-off

The separate [frozen CPU v1 dataset](https://github.com/pchatla-arch/anticipatory-balance/tree/be29666cd6d66323c5e667dff8261b33343f063b/results/bench_dev_cpu_v1_frozen) contains 864 episode records at a 300-tick horizon: nine scenario families × three telemetry presets × four methods × eight paired scenarios. The [independent reconstruction](review_audits/2026-11-28/cpu_v1_864_audit.json) exactly reproduces all 108 summary cells. These records reuse 72 family/scenario keys across methods and presets; they are not 864 independent scenarios. They are not pooled with the GPU screen.

| Condition | No correction | Bounded inverse | Heuristic gate | Oracle |
| --- | ---: | ---: | ---: | ---: |
| Gain 0.70, declared: planar tracking loss | 0.073420 | 0.029546 | 0.032183 | 0.028284 |
| Gain 0.55, declared: falls | 8/8 | 0/8 | 6/8 | 0/8 |
| Gain 0.55, exact: falls | 8/8 | 0/8 | 3/8 | 0/8 |
| Gain 0.55, noisy zero-latency: falls | 8/8 | 0/8 | 4/8 | 0/8 |
| Gain 0.70, stale telemetry: loss | 0.057043 | 0.031745 | 0.057043 | 0.030041 |

In the first 20 post-onset ticks of the declared severe-fault traces, the heuristic applies correction in only 0.78% of leg-actuator decisions; residual and age checks reject 54.17% and 35.00%, respectively. These descriptive traces suggest that gate withholding during transients contributes to poor recovery. A controlled ablation is needed to establish causality. The inverse's severe-fault recovery does not make it universally preferable: it applies substantially larger unnecessary offsets to healthy or sensor-confounded actuators. Neither practical method dominates all conditions.

![Audited GPU command-phase and restoration behavior](review_audits/2026-11-28/figures/s1b_gpu_phases.png)

![Frozen CPU severe-fault and false-intervention results](review_audits/2026-11-28/figures/s1b_cpu_limitations.png)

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

The frozen primary endpoint is uncapped forward-velocity MSE: each post-step pelvis/body-frame forward-velocity sample is compared with the command applied on that control tick. Eligibility requires a completed valid episode, goal success, the complete 700-tick window and no recorded fall, configured contact or nonfinite state. For healthy arms, [200, 900) is the aligned reference window. This differs from the earlier capped planar loss. Failed or incomplete arms retain **null primary values**, with observed-window errors and coverage reported separately as diagnostics. This rule prevents a short falling trajectory from receiving an apparently favorable primary score and makes task failures visible. Even complete-window tracking comparisons remain descriptive: closed-loop trajectories and velocity commands can differ between methods.

### 6.3 Complete outcome accounting

| Condition / correction | Outcome | Observed (s) | Goal distance (m) | Window RMSE (m/s) | Primary eligible |
| --- | --- | ---: | ---: | ---: | --- |
| Healthy / off | Timeout | 24.00 | 0.407 | 0.1045† | No |
| Healthy / heuristic | Timeout | 24.00 | 0.506 | 0.1043† | No |
| 0.70 / off | Goal | 23.10 | 0.188 | 0.1496 | Yes |
| 0.70 / heuristic | Timeout | 24.00 | 0.371 | 0.1297† | No |
| 0.55 / off | Fall flag / terminated | 6.22 | 3.769 | 1.1091‡ | No |
| 0.55 / heuristic | Goal | 21.70 | 0.191 | 0.2186 | Yes |
| 0.55 / inverse | Timeout | 24.00 | 0.647 | 0.1446† | No |
| Healthy / off repeat | Timeout | 24.00 | 0.376 | 0.1040† | No |
| 0.70 / off repeat | Goal | 23.36 | 0.185 | 0.1479 | Yes |

† Complete 700-tick observed-window diagnostic; the primary value remains null because the task failed. ‡ Only 111/700 fault ticks observed before termination; primary null. The three goal-reaching episodes are the only primary-eligible records. **No different-method pair has primary-eligible values in both arms.** Counts are three goals, five timeouts and one environment fall flag, not a pooled method success-rate estimate.

A timeout is a task failure at the fixed 24-second limit, even when the robot is still approaching the goal. No configured cylinder-contact activation or nonfinite tick was recorded in any arm. These contact measurements cover only four explicit pairs sampled at control-tick endpoints; they do not establish whole-body or substep collision freedom. The severe correction-off arm raised the environment fall/termination flag after step 310, with pelvis height about 0.037 m; it observed only 111 of 700 fault ticks. Its diagnostic RMSE of 1.109 m/s is therefore not a like-for-like comparison with full-window values. The video ends at the last captured pre-step frame, before the final terminating state.

**Tracking versus task completion.** The moderate heuristic has lower observed fault-window forward RMSE than the first moderate correction-off run (0.1297 versus 0.1496 m/s), yet it times out 0.371 m from the goal while correction-off reaches the goal. Uncorrected overspeed and wider paths mean an earlier finish cannot alone establish better tracking or a beneficial actuator fault. Under the severe fault, the heuristic reaches the goal and correction-off falls, providing a positive task-level development example. The inverse stays upright for 24 seconds and has lower observed fault-window RMSE than the heuristic (0.1446 versus 0.2186 m/s), but it ends 0.647 m from the goal. No practical method dominates the task and tracking outcomes.

**Replay variability.** Both healthy correction-off runs time out, at 0.407 and 0.376 m from the goal; their final positions differ by 0.085 m. Their observed reference-window RMSE differs by 0.000504 m/s, larger than the 0.000137 m/s healthy none/gate difference. Both moderate correction-off runs succeed, in 23.10 and 23.36 seconds, with fault-window RMSE 0.1496 and 0.1479 m/s. Whole-common-trajectory RMS position separations are 0.0614 m for the healthy repeats and 0.0774 m for the moderate repeats. These two replay checks quantify only the observed repetitions and do not define a population noise bound or a statistical significance threshold.

**Terminal approach.** A [retrospective analysis](review_audits/2026-11-28/g3_screen/TERMINAL_APPROACH_ANALYSIS_20261128.md) of the final 100 ticks finds that healthy off, its repeat, healthy heuristic and moderate heuristic reduce goal distance on all 100 ticks, closing 0.647, 0.682, 0.664 and 0.664 m, respectively. All retain nonzero forward commands, consistent with the pinned final-goal command law, and have no recorded terminal-window fall, configured contact or nonfinite state. Waypoint index was not logged, so command-law agreement is not direct proof of the internal target state. These observations motivate a deadline diagnostic; they neither establish future completion nor change the original timeout outcomes.

**Healthy false intervention.** The healthy heuristic applies nonzero effective offsets above 0.0001 rad on 81 control ticks, primarily in non-leg joints; one tick also affects a leg joint. Its peak across all joints is 0.0400 rad. The first actual non-leg correction occurs at tick 51, and the none/gate trajectories remain nearly identical before that action. Their separation grows to 2.32 cm by tick 200. Pre-fault drift is therefore not a clean measure of GPU replay variability: controller interventions also differ. This observation does not establish that these offsets caused the later timeout; both healthy correction-off runs also fail the fixed deadline.

**Recovery and interface bounds.** The moderate heuristic's first ten-tick all-joint quiet interval begins at tick 920 and is confirmed at 929, 0.58 seconds after restoration; no later threshold recurrence is observed. The severe heuristic confirms quiet at tick 919, 0.38 seconds after restoration, but right-shoulder-yaw corrections exceed 0.01 rad again at ticks 938–939. Its retrospective quiet tail starts at tick 940, 0.80 seconds after restoration. The severe inverse never falls below the all-joint 0.01-rad threshold after restoration and applies nonzero correction on 1,198 of 1,200 ticks, including 198/200 pre-fault ticks. The observed recovery horizons are 300, 185 and 300 ticks, respectively. Two of these three adaptive episodes exhibit a ten-tick quiet interval, with the severe-heuristic recurrence retained; this is an observed-horizon count, not permanent release or a population reliability estimate.

All bounded offsets satisfy the configured 0.20-rad amplitude and 2-rad/s slew limits within numerical tolerance. Effective offset changes after final actuator-range clipping can be faster: observed maxima are 3.30 rad/s for the moderate heuristic, 7.37 rad/s for the severe heuristic and 7.48 rad/s for the severe inverse. This follows the implemented interface definition; the bound is not a limit on the complete joint target or its final effective correction. A tighter effective-command governor would require a separate implementation and evaluation.

![All nine observed navigation trajectories, grouped by actuator condition. The two repeats use the same seed and controller; they are replay checks rather than additional independent scenario seeds. Endpoints include task failures and the severe correction-off termination.](review_audits/2026-11-28/g3_screen/figures/trajectories.png)

![Task outcomes and phase-level forward tracking diagnostics for the complete screen. Errors from failed arms are diagnostic rather than eligible primary values. The severe correction-off trace ends after 111 fault ticks; its truncated error must not be ranked against full-window errors.](review_audits/2026-11-28/g3_screen/figures/outcome_phase_diagnostics.png)

### 6.4 Independent recomputation and reproducibility

The [complete screen audit](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md) maps every table cell and figure to saved raw traces, manifests and decoded H.264 files. Runtime source is `3e76c94525952cd1c6ed0b3b455759a06809bc2e`; the checkpoint and frozen heuristic hashes are recorded in each episode. An original audit field labeled generically as effective maximum offset actually covered leg joints only. A post-run reporting correction at `b0abafeae365b87a61784c8793dfed7302e01a57` computes all-joint and leg-only values separately. It does not change runtime behavior, task outcomes or primary tracking metrics; the original audits remain preserved. The retrospective summarizer is separately versioned at `41a7cda7521118d5c568f3f3feeb5889d494f6f4` and verifies raw files against the immutable results commit.

The final scientific results are pinned to [commit `756b9c97887a0c97301f8fc227c9c4c25e2c5254`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c97887a0c97301f8fc227c9c4c25e2c5254/results/g3_screen_20261129T035505Z_2183bc). The aggregate runtime audit and corrected re-audit both pass for all nine episodes. An [external provider receipt](https://github.com/pchatla-arch/anticipatory-balance/blob/6279bb67b222297e815d63320714302c9d034206/results/g3_screen_20261129T035505Z_2183bc/external_provider_stop_receipt.json) records the pod as EXITED at the independent readback, November 28 at 8:42:04 p.m. Pacific. Provider lifetime through that observation is about 50 minutes 48 seconds, implying at most $0.5843 GPU compute at the displayed $0.69/hour rate. This is an elapsed-time estimate, not a posted invoice; storage is excluded.

Here “independent audit” means a separate raw-data-to-metric implementation and code review, not external or blinded peer review. The [actual simulator comparison videos](review_audits/2026-11-28/g3_screen/video/README.md) show all nine arms, mark fault/restoration times and explicitly hold the last frame after a shorter episode. No generated robot imagery is used as evidence.

## 7. Limitations and next research direction

The first limitation is observability: a healthy actuator with a scaled effort channel can impersonate reduced proportional gain. Residual, excitation and freshness tests do not remove the product ambiguity in this estimator. A hypothesis-aware gate could compare actuator-fault and sensor-fault explanations and abstain when they remain indistinguishable, but this is an untested research direction. The CPU severe-fault results show that withholding correction can also lose recovery. These mechanisms need controlled ablations rather than retrospective threshold adjustment on the current navigation seed.

The navigation screen has one development seed, one stationary obstacle and two repeats. Repeated outcomes cannot establish a population failure rate, and controller-specific paths and commands complicate tracking comparisons. The 24-second horizon exposes marginal route completion, including healthy timeouts; changing the horizon after observing those failures would define a new protocol. The healthy false interventions, incomplete inverse withdrawal and post-clipping offset slew remain unresolved. Model-derived effort, privileged simulated localization, limited contact coverage and environment-level fall/termination flags further limit external validity. Learned VLA actions, learned depth estimation, hardware transfer, a hardware real-time deadline and general safety are unmeasured.

The immediate [proposed next experiment](NEXT_ACTIONS_20261128.md) is one healthy correction-off development rollout with a 30-second cap and separately reported 24- and 30-second outcomes. Its purpose is to investigate deadline truncation; it is not an exact continuation, and it cannot revise the original failures. The new protocol and auditor still require implementation and CPU checks: it is not GPU-ready or executed. A broader study would separately freeze multiple seeds, task completion as a principal outcome, complete failed-run accounting, controlled gate ablations and a sensor-scale negative control, with a new scope and budget decision. A publication-ready reliability claim requires evidence beyond this development screen. The original 72-episode navigation matrix remains unexecuted.

## 8. Conclusion

A frozen humanoid policy, simulated head-depth obstacle planner and causal actuator adapter now operate together with full-rate telemetry and authentic video evidence. The earlier actuator study shows improved tracking but inconsistent stopping, restoration reactivation and harmful adaptation under an effort-sensor confound. The new navigation screen provides a severe-fault example in which the heuristic reaches the goal while correction-off falls, yet the inverse's lower tracking error does not yield goal completion and the moderate heuristic also times out. These results support system feasibility and expose concrete control failures; they do not select a universally preferable method. **Reliability is an objective, not an established property of the evaluated system.** The audited development package supports further controlled testing and an honest report of the current scope.

## AI-use disclosure — draft for author verification

AI assistance supported technical discussion, architecture and test review, coding/debugging, data-check scripts and drafting. Simulator runs, output audit and interpretation should be independently verified and all assistance disclosed in accordance with the course policy. The author must check that this statement accurately describes the actual use before submission.

## References

[1] E. Todorov, T. Erez, and Y. Tassa. *MuJoCo: A physics engine for model-based control*. IEEE/RSJ International Conference on Intelligent Robots and Systems, pp. 5026-5033, 2012. [DOI: 10.1109/IROS.2012.6386109](https://doi.org/10.1109/IROS.2012.6386109).

[2] K. Zakka et al. *MuJoCo Playground*. arXiv:2502.08844, 2025. [DOI: 10.48550/arXiv.2502.08844](https://doi.org/10.48550/arXiv.2502.08844).

[3] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347, 2017. [DOI: 10.48550/arXiv.1707.06347](https://doi.org/10.48550/arXiv.1707.06347).

[4] L. Ljung. *System Identification: Theory for the User*. 2nd ed., PTR Prentice Hall, Upper Saddle River, NJ, 1999. [Author's university bibliography](https://rt.isy.liu.se/en/books/sysid/).

[5] Google DeepMind. *MuJoCo Playground G1 joystick environment*, revision `9de993826d1a486f18aec4e8d3179e93ff64ed41`, and *MuJoCo Menagerie Unitree G1 model*, revision `1b86ece576591213e2b666ebf59508454200ca97`. [Pinned environment](https://github.com/google-deepmind/mujoco_playground/blob/9de993826d1a486f18aec4e8d3179e93ff64ed41/rss2025/mujoco_playground/_src/locomotion/g1/joystick.py); [pinned model](https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/unitree_g1/README.md). Accessed November 28, 2026 (Pacific). Upstream hardware-transfer claims do not validate the adaptations evaluated here on hardware.
