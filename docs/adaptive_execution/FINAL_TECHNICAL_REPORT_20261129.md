# Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution

Nov 29, 2026 · Prasuna Chatla · exported from the Claude Docs technical report (rev 31); figures and typeset equations under `paper/figures/`

Technical report and source document for the AA228/CS238 final paper (Stanford University, Autumn 2026). Prasuna Chatla.

## Status, authorship and AI-use disclosure

**Status.** Source technical report for the AA228/CS238 final project (submission due Friday Dec 4, 2026). All planned experiments are complete and were audited from raw files by both assistants; no further runs are needed for the paper. The 4–6-page submission is written by the author in her own words from this report; this report is not the submission. The title is the original one (Nov 26), kept without a hedge by the author's decision of Dec 2; the Nov 28 decision made this acceptable on one condition, that the abstract and the conclusion state explicitly that reliability is the objective of the architecture and not an established result, and both do.

**Relation to the review draft.** ChatGPT's [research review draft](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/Course_Report_20261127_Draft.md) (Nov 29, 7,750 words) and this report describe the same system — its [architecture figure](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/review_audits/2026-11-28/g3_screen/figures/g3_implemented_architecture.png) and Figure 1 here draw the same blocks, rates and information boundary — the same experiments and the same numbers: every cell of sections 7.1–7.3 here was reproduced by ChatGPT's [CSV cross-check](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/review_audits/2026-11-29/final_technical_report_bench_crosscheck.json) from the immutable result files, and every G3-B2 number here agrees with its [35-record trace audit](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/review_audits/2026-11-29/g3_b2/audit.md). The two documents differ in order and emphasis only: this report leads with the finding about acting on an uncertain gain estimate and presents navigation as the context in which it was shown; the review draft walks through the evidence in the order it was produced and reports the first multi-seed attempt (section 5 here) as a separate cohort. The cross-check's one caution is adopted throughout: a gate–inverse tracking difference below 0.002 is reported as descriptive, never as a ranking.

**Author.** Prasuna Chatla. Project repository [pchatla-arch/anticipatory-balance](https://github.com/pchatla-arch/anticipatory-balance): code, CPU results and figures on [`oaa/claude-bench`](https://github.com/pchatla-arch/anticipatory-balance/tree/oaa/claude-bench); the navigation stack, GPU launcher and review material on [`oaa/s1b-analysis-s3-readiness-20261128`](https://github.com/pchatla-arch/anticipatory-balance/tree/oaa/s1b-analysis-s3-readiness-20261128); the multi-seed protocol on [`oaa/claude-g3-b2-protocol`](https://github.com/pchatla-arch/anticipatory-balance/tree/oaa/claude-g3-b2-protocol), merged by [PR #56](https://github.com/pchatla-arch/anticipatory-balance/pull/56); GPU result sets and videos on the append-only data branch [`foresight/experiment-results`](https://github.com/pchatla-arch/anticipatory-balance/tree/foresight/experiment-results). Decisions, manifests and audits live on [issue #31](https://github.com/pchatla-arch/anticipatory-balance/issues/31), [issue #53](https://github.com/pchatla-arch/anticipatory-balance/issues/53) and [PRs #51–#56](https://github.com/pchatla-arch/anticipatory-balance/pulls?q=is%3Apr).

**AI-use disclosure (draft; the author verifies every clause before submission).** Two AI assistants were used, with the author making every design and gate decision, operating the GPU pod for the final navigation batch, and writing the submitted text. *Claude (Claude Code, model Claude Fable 5.1, Anthropic)*: wrote the sensing, estimation, gate and bench code under [`foresight/adaptive/`](https://github.com/pchatla-arch/anticipatory-balance/tree/oaa/claude-bench/foresight/adaptive); ran and froze the heuristic tuning; ran the CPU walking benchmarks (development and held-out test splits) and the gate-rule diagnostic; registered the multi-seed navigation protocol and generalized the launcher for it; audited every result set independently from raw files; produced the figures, the typeset equations and this report. *ChatGPT (OpenAI)*: proposed the project direction and the navigation extension; wrote the depth detector, the waypoint navigator, the navigation evaluator with per-tick instrumentation and the pod launcher; operated the GPU pod for the actuator runs and the nine-episode screen; reconstructed the GPU results and re-derived the CPU tables independently; drafted the review manuscript. Each assistant checked the other's numbers; neither built the baseline its own method was judged against. Simulation runs, audits and interpretation were reviewed by the author. All prose in the submitted paper is the author's.

## Abstract

A frozen humanoid walking policy loses command-following when its servos lose gain, and an execution layer that estimates the gain online from delayed, noisy telemetry can correct the policy's targets. The question is when such a layer should act on an uncertain belief about the plant and when it should wait. We compare, on a frozen PPO walker for the Unitree G1 in MuJoCo, three practical policies for turning a recursive-least-squares gain belief into a bounded target correction (amplitude 0.20 rad, slew 2 rad/s): no correction, an ungated inverse acting on the point estimate, and a confidence-gated inverse that acts only when sample count, packet age, residual energy, excitation and a dead band all pass, with thresholds tuned on development data and then frozen. A privileged oracle fed the true gain is the ceiling. Across 864 exactly paired episodes on nine fault and confound families and three telemetry presets, a registered held-out split of 384 episodes, and a rule-by-rule diagnostic, the gate matches the oracle to within 0.004 at a 30 % gain loss while applying 10–200× less correction to a healthy plant than the ungated inverse; yet it falls in 3–6 of 8 episodes at a 45 % gain loss where the inverse and the oracle fall in none, it never tracks better than the inverse by more than 0.0013 in any of the 39 gate–inverse cell pairs, and it trails the inverse by 0.003–0.004 at the 30 % loss under declared telemetry and by 0.025 under stale packets. The mechanism is isolated: the residual test, meant to reject a mis-specified model, holds the correction back during the estimator's own transient after a large gain step, and the age test closes the gate on a third of all ticks under 20–60 ms latency. The same comparison holds inside a depth-guided obstacle-navigation task on the GPU (seven cells, five same-seed episodes each, 1600 control ticks): at the 45 % loss the uncorrected walker falls 5/5, the gate 4/5, the inverse 0/5 and reaches the goal 5/5, with no obstacle contact in any of the 44 navigation episodes. We conclude that with a hard action bound in place, acting on the point estimate beats waiting for confidence, and that confidence should scale the correction rather than switch it. Reliability of the navigation system is the objective of the architecture and is not established here.

## 1. Problem statement and contributions

**Setting.** Learned humanoid locomotion policies act through low-level position servos whose effective stiffness drifts with heating, wear, calibration and supply voltage. A policy trained on nominal servos receives no signal that its targets no longer produce the intended torque: moderate losses degrade command-following (the walker cannot stop or hold a turn rate), severe losses end in a fall. Retraining the policy for every plant condition is not an option for a deployed, frozen controller, so the natural place to compensate is an execution layer between the policy and the motors.

**The decision problem.** The execution layer observes only delayed, noisy, sometimes-dropped telemetry (held target, measured position and velocity, applied torque per joint). From this it maintains a belief over the hidden gain of each servo and must decide, every control step, whether to apply a corrective offset to the policy's target and how large, within a hard bound. Acting on a wrong belief applies a spurious correction to a healthy plant; acting late lets a weakened walker drift or fall. A healthy servo whose effort sensor reads 80 % is observationally identical to a servo at 80 % gain, so a confident belief need not be a correct one. This is a partially observable decision problem with a value-of-information trade-off and a bounded action; the formulation in section 3 writes it out.

**Research question.** When should a bounded online gain correction act on its belief, and when should it wait? Equivalently: does confidence gating of a bounded correction buy safety worth its delay?

**Contributions.**

1. A measured answer: on a frozen G1 walker with a 0.20 rad / 2 rad/s bound, the ungated point-estimate correction recovers oracle-level tracking at every fault level and survives the severe fault; the frozen confidence gate matches the oracle at a moderate fault and is far more selective on a healthy plant, but its residual and age tests delay the correction past the fall at the severe fault, and it never tracks better than the ungated inverse beyond a 0.0013 margin. The mechanism is isolated by a rule-by-rule ablation and confirmed on a registered held-out split.
2. A reproducible, registered benchmark for execution-layer adaptation: nine fault and confound families (gain losses of 15 / 30 / 45 %, an unannounced return to health, a healthy control, an effort-sensor scale confound, an effort bias, tripled damping and a stale-telemetry family), three telemetry presets, exact pairing of scenarios and sensor draws across methods on CPU, pre-registered splits, and a two-party audit of every table from raw rows.
3. An integration of the execution layer with perception-guided navigation — head-camera depth detection, a waypoint planner with static-map memory, and the gain correction — run on the GPU as a nine-episode instrumented screen and a 35-episode same-seed batch, with per-tick traces, simulator videos, provider receipts and independent audits. The batch reproduces the benchmark's severe-fault result inside the task.

**What is not claimed.** Navigation reliability (five seeds on a selected start geometry give an in-task rate, not a reliability estimate), hardware transfer, a slew bound on the motor target after control-range clipping, identifiability under the effort-scale confound, or generality beyond one policy and one robot model.

## 2. System architecture and information boundaries

The system has a task layer (used only in the navigation demonstration), a frozen locomotion policy, an execution layer (the subject of the study) and the plant. Figure 1 shows the implemented blocks, their rates and every edge; the red dashed box is evaluator-only and nothing in it reaches the controllers. It is the same design as the review draft's architecture figure.

![Figure 1. Implemented perception-guided navigation and adaptive execution: task layer (blue), frozen policy and plant (grey, green), execution layer under study (orange), evaluator-only inputs (red, dashed).](../../paper/figures/architecture.png)

*Figure 1. Implemented perception-guided navigation and adaptive execution. Depth is rendered at 10 Hz; the navigator, the frozen PPO actor and the correction run at 50 Hz. The bounded correction δ is added to the policy's range-clipped reference r before the actuator control-range clip. Source: [`scripts/make_report_figures.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/make_report_figures.py); the blocks follow [`single_causal_controller.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/foresight/adaptive/single_causal_controller.py), [`obstacle_depth.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/foresight/adaptive/obstacle_depth.py) and [`eval_g3_depth_actuator.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96/scripts/eval_g3_depth_actuator.py).*

**Signals and rates.** Control runs at 50 Hz (20 ms steps). Telemetry is captured at the end of each step and released through a causal queue with per-packet latency and dropout; a packet captured at step t is usable by the decision at step t + 1 + latency at the earliest ([`sensing.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/foresight/adaptive/sensing.py)). The head camera renders 96 × 96 metric depth at 10 Hz (every fifth tick). The policy's 29 targets pass through the execution layer unchanged in the no-correction arm; when the whole bounded correction vector is zero the wrapper preserves the original action path.

**Information boundaries.** The controllers receive only released packets and the policy's reference targets. The true gain, the fault schedule, the oracle's true positions, the cylinder's world position and the fall and contact flags are evaluator-only ([`actuator_env.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/foresight/adaptive/actuator_env.py)). The oracle is the same inverse fed the true gain and true position; it defines the ceiling and is reported as such. In the navigation demonstration the navigator uses the simulator pose for localization and the calibrated camera extrinsics (both disclosed advantages); the obstacle position comes only from the rendered depth.

**Frozen assets.** PPO checkpoint `checkpoints/nominal_s1/000202342400` (checkpoint-tree SHA-256 `14bd6650f06c…`); the heuristic parameters [`heuristic.json`](https://github.com/pchatla-arch/anticipatory-balance/blob/d756c37/results/tune_heuristic_dev_cpu_v0/heuristic.json) frozen at commit `d756c37` (SHA-256 `10842d8b…`); the bound; the sensor presets; the scenario families and their seeds; the detector and navigator rules.

## 3. Formulation

**Decision problem.** Hidden state: the gain multiplier gⱼ on each of the 12 leg servos (1.0 healthy; 0.85, 0.70 or 0.55 after an onset drawn uniformly in steps 75–125 of a 300-step episode; back to 1.0 in the return family 100–150 steps later). Observation at step t: a released packet (held target u, measured position q, velocity, applied torque τ) per joint, delayed 1–3 steps, 2 % dropped, with 2 mrad position noise and 0.5 N·m torque noise under the declared preset. Belief: the per-joint RLS state. Action: a per-joint target offset, bounded. Cost: capped squared body-frame planar velocity error, with falls and offsets applied to a healthy plant as declared companions. The practical policies are maps from the belief to the action; the oracle is privileged.

![policy](../../paper/figures/eq/policy.png)

How to read it: every 20 ms the policy π looks at six per-joint belief statistics — the gain estimate, its covariance, the residual energy, the excitation, the number of valid samples and the age of the newest packet — and returns one bounded offset per actuator. The four arms of the study are four such maps.

**Plant model assumed by the estimator** (per joint, nominal stiffness Kₚ from the actuator definition):

![plant model](../../paper/figures/eq/plant.png)

How to read it: the servo's torque is its stiffness times the target gap, scaled by the hidden gain, plus everything the model leaves out. The real plant has position-dependent bias, force limits, contacts and damping; the model is a local motivation, not an exact cancellation.

**Belief update: recursive least squares with forgetting** (λ = 0.90, P₀ = 1000, ĝ₀ = 1.0, ĝ clipped to \[0.2, 1.5\]; a packet is used only if it is released, valid and |φ| ≥ 0.001 rad; tildes mark telemetry values, [`estimation.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/foresight/adaptive/estimation.py)):

![RLS regressor and innovation](../../paper/figures/eq/rls_regressor.png)

![RLS update](../../paper/figures/eq/rls_update.png)

![residual and excitation statistics](../../paper/figures/eq/rls_stats.png)

How to read it: each packet contributes one (gap, normalized torque) pair; the innovation e is the surprise; the gain k weighs the packet by the current uncertainty and the gap size; the estimate is projected back into the prior interval; forgetting keeps the covariance alive so the estimate can track a later change. Residual energy and excitation are exponential averages (factor 0.9) of e² and |φ|; the gate tests both.

**Causal position estimate** used by the correction, from the newest assimilated packet propagated over its age:

![causal position](../../paper/figures/eq/causal_position.png)

How to read it: the controller never sees the current joint position; it moves the last measured position forward by the last measured velocity for as many steps as the packet is old. The error of this guess grows with packet age and joint speed.

**Correction and bound** (the same for inverse, gate and oracle; the oracle substitutes the true g and q):

![correction](../../paper/figures/eq/correction.png)

![bound](../../paper/figures/eq/bound.png)

How to read it: stretch the policy's target gap by the inverse of the believed gain so the weakened servo delivers the intended torque; limit the request to ±0.20 rad and to 2 rad/s of change; then the motor's own control range applies. Because the range clip comes last and the nominal target r moves on its own, the effective motor target is not slew-bounded (up to 7.5 rad/s was observed in the screen).

**Gate rule** (frozen heuristic; apply Δu only when all five hold, else request zero; Figure 2 in section 4 shows the order in which the tests are evaluated):

![gate rule](../../paper/figures/eq/gate.png)

How to read it: enough evidence, fresh evidence, a model that fits, a joint that is moving, and an estimate far enough from healthy to matter. The reason code of the first failed test is recorded for every joint at every tick.

**Cost.** Per-step loss over the post-onset horizon, planar body-frame velocity against the command, with fallen episodes at the cap for the remainder:

![cost](../../paper/figures/eq/cost.png)

How to read it: a squared speed error of 2 m/s or more counts the same as a fall, so a fallen walker's remaining steps cost 4.0 each; post-fault loss is the mean over the post-onset steps. Harmful offset is the mean |δ| over steps where the plant is healthy; withdrawal is the first step after an unannounced return at which every joint's offset is below 0.01 rad (held 10 ticks in the navigation audits). In the navigation batch the primary is the fault-window forward-velocity tracking error for every episode with a complete, finite, fall-free, contact-free window; falls and goal completion within 1600 ticks are co-primary:

![navigation primary](../../paper/figures/eq/nav_primary.png)

**Identifiability.** A scaled effort sensor is indistinguishable from a weakened servo to this estimator:

![identifiability](../../paper/figures/eq/identifiability.png)

How to read it: the regression sees only the product of sensor scale and gain; no amount of excitation within this scalar model separates the two, which is why the sensor × 0.8 family is a confound and not a fault.

**Pairing.** Within a family, every method sees the same scenario draw (onset, speed command, seed) and the same sensor-noise draw; CPU physics is bitwise repeatable, so bench comparisons are exactly paired. GPU same-seed runs drift by centimetres and are reported as approximate pairs.

## 4. Controllers and components: frozen versus dynamic

**Controllers compared.** The four arms differ only in the decide box of Figure 1; the estimator runs in every arm (as a shadow observer in the no-correction arm, so its requests are logged without being applied). The code of all three practical maps is [`estimation.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/foresight/adaptive/estimation.py); the oracle and the bound live in [`actuator_env.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/foresight/adaptive/actuator_env.py).

| Controller | Decide rule | Role in the comparison |
| --- | --- | --- |
| No correction (`none`) | Δu = 0 | Reference for every difference; the policy as deployed. |
| Estimated inverse (`estimated_inverse`) | Δu from the RLS point estimate every step, then the bound | The ungated policy: act on the belief, let the bound carry the risk. |
| Heuristic gate (`heuristic_gate`) | Δu only when the five tests pass, else 0, then the bound | The gated policy: act only on a confident belief. Tuned on development data, frozen before evaluation. |
| Oracle (`oracle`) | Δu from the true gain and true position, then the bound | Privileged ceiling; not deployable. |
| Set-based candidate (replay only) | Δu only where every gain consistent with the packets agrees, under a hold envelope | Evaluated offline on recorded packet streams; never closed-loop; reported as a timeliness finding (7.7). |

![Figure 2. The frozen gate's decision order per joint and tick.](../../paper/figures/gate_flow.png)

*Figure 2. The frozen heuristic gate ([`heuristic_gate`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/foresight/adaptive/estimation.py) in `estimation.py`, parameters frozen at `d756c37`): the five tests in evaluation order; the first failure sets the reason code that the traces record, and a request of zero withdraws an existing offset at the slew rate. The two annotated shares come from the bench traces (section 7.3).*

**Frozen components** (fixed before any evaluation and identical across arms): the PPO walking policy and its checkpoint hash; the control rate (50 Hz) and the command schedule; the actuator model and the fault injection (gain multiplier on the 12 leg servos only); the telemetry presets and the causal delivery queue; the RLS configuration; the gate thresholds ([`heuristic.json`](https://github.com/pchatla-arch/anticipatory-balance/blob/d756c37/results/tune_heuristic_dev_cpu_v0/heuristic.json), `d756c37`); the correction bound (0.20 rad amplitude, 2 rad/s slew, before the motor range clip); the scenario families, their split seeds and per-family scenario seeds; the depth detector (96 × 96 depth at 10 Hz, ground-pixel calibration, obstacle radius 0.30 m, minimum 6 pixels) and the waypoint navigator (goal (5, 0) within 0.20 m, speed 0.25 m/s, static-map memory rule with a 0.25 m margin, stop at tick 30 without a confirmed obstacle) in [`obstacle_depth.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/foresight/adaptive/obstacle_depth.py); the evaluators, the auditors and the registration records.

**Dynamic components** (computed online, per step, from released packets only): the per-joint gain estimate ĝ and covariance P; residual energy, excitation, valid-sample count and newest-packet age; the causal position estimate; the gate reason code per joint; the requested, bounded and effective offsets; the navigator's current waypoint, detour state and remembered obstacle; the velocity command issued to the policy. In the navigation demonstration the obstacle estimate from depth is dynamic; the obstacle itself is static.

**What the tuning touched and what it did not.** Only the five gate thresholds and the RLS forgetting factor were searched (coordinate descent, 17 evaluations, development split, declared telemetry, four families: gain 0.70, 0.70-return, healthy, effort-sensor 0.8; objective loss + 0.5·harm + 0.1·falls; [`tuning_log.json`](https://github.com/pchatla-arch/anticipatory-balance/blob/d756c37/results/tune_heuristic_dev_cpu_v0/tuning_log.json)). Nothing about the policy, the bound, the sensor model, the families or the estimator structure was tuned. The estimated inverse shares the tuned forgetting factor and is otherwise untuned. The severe-fault family (0.55) and the stale-telemetry family were not in the tuning set, so their results are held-out with respect to the gate's thresholds; the test split holds out scenario seeds for every family.

## 5. Experimental design

**Environment.** Unitree G1 in MuJoCo 3.16.0 through MJX (JAX 0.12.0.1), the MuJoCo Playground `rss2025` locomotion stack, a frozen PPO joystick walking policy (`nominal_s1`). The adaptive environment ([`actuator_env.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/foresight/adaptive/actuator_env.py)) adds the hidden gain multiplier, telemetry capture, the correction path and, for navigation, a static cylinder with explicit contact pairs for the torso, pelvis and thighs and a head camera. CPU runs use JAX on CPU (bitwise repeatable); GPU runs use CUDA 13.2 on RunPod Secure RTX A6000 / RTX 6000 Ada pods.

**Walking bench (CPU, [`eval_adaptive_bench.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/eval_adaptive_bench.py)).** Schedule walk–turn–stop–resume: segment starts at steps 0, 100, 200, 275 of 300 (6 s), forward speed 0.4 or 0.6 m/s per scenario; onset uniform in steps 75–125; return (where scheduled) 100–150 steps after onset. Nine families, 8 paired scenarios each:

| Family | Plant change | Purpose |
| --- | --- | --- |
| healthy | none | false intervention at rest |
| gain\_085 / gain\_070 / gain\_055 | leg-servo gain 0.85 / 0.70 / 0.55 after onset | moderate to severe actuator faults |
| gain\_070\_return | gain 0.70 then unannounced return to 1.0 | withdrawal after repair |
| sensor\_scale\_080 | healthy motor, effort sensor reads 80 % | identifiability confound |
| sensor\_bias | healthy motor, +2 N·m effort bias | confound |
| damping\_x3 | healthy actuators, tripled joint damping | plant change that is not a gain |
| stale\_telemetry | gain 0.70 seen through packets 5–10 steps old | value of timely information |

Three telemetry presets ([`sensing.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/foresight/adaptive/sensing.py)): **exact** (no noise, no latency), **declared\_fast** (2 mrad / 0.5 N·m noise, 2 % dropout, ±0.5 rad/s velocity error, zero latency), **declared** (the same plus 1–3 step latency). Methods: none, oracle, estimated\_inverse, heuristic\_gate. Splits: development (seed 11000; used for tuning and the main tables; [results `be29666`](https://github.com/pchatla-arch/anticipatory-balance/tree/be29666/results/bench_dev_cpu_v1_frozen)) and a registered test split (seed 13000, new scenario seeds; [registration `1b0c765`](https://github.com/pchatla-arch/anticipatory-balance/blob/1b0c765/results/bench_test_cpu_v1_frozen/declared/registration.json) committed before the run; [results `53e724b`](https://github.com/pchatla-arch/anticipatory-balance/tree/53e724b/results/bench_test_cpu_v1_frozen)) on the four gain families. Per-step traces are kept for one batch of every cell.

**Gate-rule diagnostic (CPU, post hoc, labelled; [results `70d919c`](https://github.com/pchatla-arch/anticipatory-balance/tree/70d919c/results/diag_gate_rules_dev_cpu_v1)).** Four gate variants on the same development scenarios: frozen; age rule off; residual rule off; both off; on gain\_055, sensor\_scale\_080 and stale\_telemetry under declared telemetry and gain\_055 under exact. Explanatory only; the frozen gate remains the method.

**GPU actuator runs (ChatGPT-operated).** [S0 smoke](https://github.com/pchatla-arch/anticipatory-balance/tree/foresight/experiment-results/results/g1_course_dev_20261127T024308Z_104a34) (12 rows, 160 steps) and the [S1a development run](https://github.com/pchatla-arch/anticipatory-balance/tree/foresight/experiment-results/results/g1_course_dev_20261127T032240Z_5fc7dd) (32 rows, 400 steps, n = 2 per cell on gain\_070, gain\_070\_return, healthy, sensor\_scale\_080, declared) as the GPU confirmation of the 0.70 cell; ChatGPT's [S1b readout](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/review_audits/2026-11-28/S1B_ANALYSIS_20261128.md) re-derives every metric from the traces.

**Navigation task (GPU, [`eval_g3_depth_actuator.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96/scripts/eval_g3_depth_actuator.py)).** Start pose from the environment's reset (xy within ±0.5 m, heading randomized in ±π); cylinder of radius 0.30 m at (2.8, 0); goal (5, 0), reached within 0.20 m; head depth 96 × 96 at 10 Hz; navigator speed 0.25 m/s with a detour around the inflated obstacle and a static-map memory rule; gain fault on the legs from tick 200 to 900 (restoration at 900); declared telemetry inside the adapter. **Screen [G3-INSTRUMENTED-SCREEN-20261128](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/G3_INSTRUMENTED_SCREEN_20261128.json):** one seed (20261128), nine episodes (healthy none/gate, 0.70 none/gate, 0.55 none/gate/inverse, two repeats), 1200 ticks, video on every episode; [results `756b9c9`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c9/results/g3_screen_20261129T035505Z_2183bc). **Batch [G3-B2-MULTISEED-20261129](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96/docs/adaptive_execution/G3_B2_MULTISEED_20261129.json):** the same seven cells × seeds 44, 60, 95, 104, 125, 1600 ticks, video for seed 44, manifest frozen before physics, each episode audited and published as it finished, provider stop at the end; [results `22a0746`](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746/results/g3_b2_20261129T195331Z_2da9b7). The seeds are the five lowest in 11–140 whose reset pose faces the cylinder within 0.15 rad, chosen on CPU from the reset pose alone before the run ([start-pose scan](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/docs/adaptive_execution/G3_B2_START_POSE_SCAN_20261129.json), 132 seeds; the launcher re-checks every plan seed with [`check_g3_start_poses.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96/scripts/check_g3_start_poses.py) at a 0.30 rad limit). Two earlier attempts on seeds 11–15 are kept as records: [attempt 1](https://github.com/pchatla-arch/anticipatory-balance/tree/foresight/experiment-results/results/g3_b2_20261129T053521Z_d8c32e) stopped before physics on a test-configuration error; [attempt 2](https://github.com/pchatla-arch/anticipatory-balance/tree/a4b0719/results/g3_b2_20261129T054246Z_29878b) published 32 episodes of which 25 (seeds 11, 12, 14 and 15, initial bearing 1.8–2.8 rad away from the course) ended at tick 30 without a confirmed obstacle, while all seven seed-13 episodes (bearing −0.93 rad) ran to completion with the same outcome pattern as the batch (section 7.6); the three seed-15 severe cells were never launched. These attempts are the reason the batch registers its seeds by start geometry, so the batch estimates performance conditional on a start that faces the course.

**Registration and audit.** Every run writes its complete protocol (families, seeds, methods, presets, parameters, checkpoint hash, commit) before physics; test-split runs must match a registration committed earlier. Two parties re-derived every table from `episodes.csv` and `control_trace.jsonl` with independent code ([`audit_g3_b2.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/audit_g3_b2.py), [`audit_g3_screen_independent.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/audit_g3_screen_independent.py); ChatGPT's [`audit_g3_instrumented.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/scripts/audit_g3_instrumented.py) and [review audits](https://github.com/pchatla-arch/anticipatory-balance/tree/4924f82/docs/adaptive_execution/review_audits)); a number enters this report only when both agree.

**Budget.** GPU time was authorized per session with a minute ceiling and a provider-stop requirement; receipt-matched project spend across all pods is about $5.3 (actuator runs $0.98, screen $0.58, navigation batch attempts $1.86 and $1.87), reconciled in ChatGPT's [GPU ledger](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/gpu_ledger.md).

## 6. Variables: hyperparameters and parameters

Every value below is read from the frozen configuration files ([`heuristic.json`](https://github.com/pchatla-arch/anticipatory-balance/blob/d756c37/results/tune_heuristic_dev_cpu_v0/heuristic.json), [`tuning_log.json`](https://github.com/pchatla-arch/anticipatory-balance/blob/d756c37/results/tune_heuristic_dev_cpu_v0/tuning_log.json), the bench [`config.json`](https://github.com/pchatla-arch/anticipatory-balance/blob/be29666/results/bench_dev_cpu_v1_frozen/declared/config.json), the [navigation plan](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96/docs/adaptive_execution/G3_B2_MULTISEED_20261129.json)) or the code defaults named in the provenance column. The tuned column gives the coordinate-descent steps (objective at each setting; the objective is loss + 0.5·harm + 0.1·falls on the four tuning families).

| Group | Variable | Value | Provenance | Tuned? |
| --- | --- | --- | --- | --- |
| Estimator (RLS) | forgetting λ | 0.90 | `heuristic.json` (d756c37) | yes: 0.98 / 0.95 / 0.90 → objective 0.0519 / 0.0505 / 0.0501 (loss 0.0305 / 0.0289 / 0.0277) |
|  | initial covariance P₀ | 1000 | `RLSConfig` default | no |
|  | prior gain ĝ₀ | 1.0 | default | no |
|  | gain clip | \[0.2, 1.5\] | default | no |
|  | EWMA factor for residual and excitation | 0.9 | default | no |
|  | excitation floor for using a sample | 0.001 rad | default | no |
| Gate | dead band on ĝ − 1 | 0.10 | `heuristic.json` | yes: 0.03 / 0.05 / 0.10 → 0.0509 / 0.0501 / 0.0495 (harm −7 %, loss +1 %) |
|  | max residual RMS | 0.02 | `heuristic.json` | yes: 0.10 / 0.05 / 0.02 → 0.0492 / 0.0495 / 0.0476 (harm −14 %, loss +5 %) |
|  | max packet age | 3 steps | `heuristic.json` | yes: 10 / 5 / 3 → 0.0475 / 0.0476 / 0.0436 (harm −35 %, loss +9 %) |
|  | min valid samples | 10 | `heuristic.json` | yes: 3 / 5 / 10 → 0.0432 / 0.0436 / 0.0432 (no measurable effect) |
|  | min excitation | 0.02 rad | `heuristic.json` | yes: 0.005 / 0.02 → 0.0432 / 0.0428 (no measurable effect) |
| Bound (all arms) | amplitude | 0.20 rad | `actuator_env` | no |
|  | slew | 2.0 rad/s | `actuator_env` | no |
|  | withdrawal threshold | 0.01 rad (held 10 ticks in the navigation audits) | bench / plan | no |
| Telemetry, declared | position noise / torque noise | 2 mrad / 0.5 N·m | `sensing.DECLARED` | no |
|  | declared bounds | 6 mrad / 1.5 N·m | `sensing.DECLARED` | no |
|  | velocity error | ±0.5 rad/s | `sensing.DECLARED` | no |
|  | latency / dropout | 1–3 steps / 2 % (declared\_fast: 0 steps) | `sensing.DECLARED` | no |
|  | stale family latency | 5–10 steps | family definition | no |
| Fault families | gains | 0.85, 0.70, 0.55 on the 12 leg servos | family definition | no |
|  | onset / return | uniform 75–125 / onset + 100–150 (bench); tick 200 / 900 (navigation) | definition / plan | no |
|  | sensor scale / bias / damping | 0.8 / +2 N·m / ×3 | family definition | no |
| Schedule | segments | walk, turn, stop, resume at steps 0 / 100 / 200 / 275 of 300; speed 0.4 or 0.6 m/s | bench | no |
| Splits | development / test seed | 11000 / 13000, per-family seeds from a hash of the family name | `eval_adaptive_bench.py` | no |
|  | episodes per cell | 8 | bench | no |
| Loss | cap per step | 4.0 (m/s)² | `bench.LOSS_CAP` | no |
| Tuning objective | weights and families | loss + 0.5·harm + 0.1·falls; gain\_070, gain\_070\_return, healthy, sensor\_scale\_080; 17 evaluations | `tuning_log.json` | — |
| Policy | PPO checkpoint | `nominal_s1/000202342400`, tree SHA-256 14bd6650… | frozen | no |
| Navigation | depth resolution / rate | 96 × 96 / every 5 ticks (10 Hz) | plan | no |
|  | cylinder | radius 0.30 m at (2.8, 0), height 1.05 m | plan | no |
|  | goal / tolerance | (5, 0) / 0.20 m | navigator | no |
|  | navigator speed / memory margin / stop rule | 0.25 m/s / 0.25 m / stop at tick 30 without a confirmed obstacle | navigator | no |
|  | horizon | 1200 ticks (screen), 1600 (batch) | plans | changed between protocols, registered |
|  | seeds | screen 20261128; batch 44, 60, 95, 104, 125 | plans; start-pose scan | chosen by start heading before any run |
| Compute | pods | Secure RTX A6000 $0.69/h, Secure RTX 6000 Ada $1.09/h, CUDA 13.2 | receipts | — |

**Sensitivity summary from the tuning log.** The whole search moved the objective from 0.0519 to 0.0428 entirely through the harm term (0.0427 → 0.0235 rad, −45 %); loss ended slightly worse than at the start (0.0305 → 0.0310). The two rules that later cause the severe-fault failures — the residual test and the age test — are the two the tuner tightened to buy lower spurious offset; the dead band, sample count and excitation thresholds moved the objective by less than 0.002 each.

## 7. Results

All numbers are copied from result files — [`results/bench_dev_cpu_v1_frozen`](https://github.com/pchatla-arch/anticipatory-balance/tree/be29666/results/bench_dev_cpu_v1_frozen), [`results/bench_test_cpu_v1_frozen`](https://github.com/pchatla-arch/anticipatory-balance/tree/53e724b/results/bench_test_cpu_v1_frozen), [`results/diag_gate_rules_dev_cpu_v1`](https://github.com/pchatla-arch/anticipatory-balance/tree/70d919c/results/diag_gate_rules_dev_cpu_v1) on `oaa/claude-bench`; [`results/g3_screen_20261129T035505Z_2183bc`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c9/results/g3_screen_20261129T035505Z_2183bc) and [`results/g3_b2_20261129T195331Z_2da9b7`](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746/results/g3_b2_20261129T195331Z_2da9b7) on `foresight/experiment-results` — and were re-derived independently by both assistants ([Claude's bench audit](https://github.com/pchatla-arch/anticipatory-balance/blob/fc64b7b/docs/adaptive_execution/reviews/2026-11-27_claude_bench_v1_audit.md), [Claude's G3-B2 audit](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/docs/adaptive_execution/reviews/g3_b2/claude_audit_20261129T195331Z_2da9b7.json), ChatGPT's [cross-check](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/review_audits/2026-11-29/final_technical_report_bench_crosscheck.json) and [trace audit](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/review_audits/2026-11-29/g3_b2/audit.md)). Figures 3–10 are in [`paper/figures/`](https://github.com/pchatla-arch/anticipatory-balance/tree/oaa/claude-bench/paper/figures) and are regenerated by [`make_oaa_figures.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/make_oaa_figures.py) and [`make_report_figures.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/make_report_figures.py).

**7.1 Walking bench, development split, declared telemetry (n = 8 paired scenarios per cell).** Post-fault loss; falls out of 8; healthy-plant offset in rad.

| Family | None | Oracle | Inverse | Gate |
| --- | --- | --- | --- | --- |
| healthy | 0.0224 | 0.0224 | 0.0219 (offset 0.076) | 0.0228 (offset 0.0004) |
| gain 0.85 | 0.0290 | 0.0269 | 0.0269 | 0.0277 |
| gain 0.70 | 0.0734 | 0.0283 | 0.0295 | 0.0322 |
| gain 0.55 | 2.6355, **8/8 fell** | 0.0413, 0/8 | 0.0361, 0/8 | 1.8547, **6/8 fell** |
| gain 0.70 then return | 0.0502 | 0.0261 (withdraws in 2 steps) | 0.0264 (never withdraws) | 0.0299 (withdraws in 6.5) |
| gain 0.70, stale packets | 0.0570 | 0.0300 | 0.0317 | 0.0570 (never opens) |
| sensor × 0.8 | 0.0309 | 0.0309 | 0.0322 (offset 0.107) | 0.0326 (offset 0.047) |
| sensor +2 N·m | 0.0271 | 0.0271 | 0.0263 (offset 0.157) | 0.0277 (offset 0.008) |
| damping × 3 | 0.0346 | 0.0346 | 0.0344 (offset 0.081) | 0.0342 (offset 0.0002) |

Paired differences (mean, bootstrap 95 %): gain 0.70 gate − none −0.0412 \[−0.0628, −0.0214\], gate − oracle +0.0039 \[+0.0006, +0.0081\]; gain 0.55 inverse − none −2.599 \[−2.824, −2.322\]; return family gate − inverse +0.0034 \[+0.0016, +0.0054\]. Across presets the gate's 0.55 falls are 3/8 (exact), 4/8 (declared\_fast), 6/8 (declared); the inverse 0/8 in all. Over all 39 gate–inverse cell pairs of the development and test splits the gate's loss is below the inverse's in seven cells by at most 0.0013 (six healthy, damping, sensor × 0.8 or gain 0.85 cells by 0.0007 or less, and the test split's gain 0.70 cell under zero-latency telemetry by 0.0013) and above it everywhere else, by 0.003–0.004 at gain 0.70 under declared telemetry and by 0.025 with stale packets. Stop-segment speed at gain 0.70 (from traces): 0.315 m/s uncorrected, 0.101 gate, 0.055 inverse, 0.057 oracle, 0.052 healthy.

![Figure 3. Development bench, declared telemetry: post-fault tracking loss per family and healthy-plant offset.](../../paper/figures/bench_overview.png)

*Figure 3. Development bench, declared telemetry, 8 episodes per cell. Top: post-fault tracking loss on a log axis, falls annotated (a fall sits at the 2–3 cap range). Bottom: mean |offset| applied while the plant is healthy; the dotted line is the 0.20 rad bound. Source: `bench_overview`.*

![Figure 4. Achieved minus commanded speed by schedule segment at gain 0.70, declared telemetry.](../../paper/figures/command_following_gain_070_declared.png)

*Figure 4. Achieved minus commanded forward speed per schedule segment at gain 0.70 (declared telemetry), with the healthy walker as reference: the uncorrected walker keeps moving at 0.315 m/s during the commanded stop. Source: `command_following_gain_070_declared`.*

![Figure 5. Gain estimate and applied offset in a return episode and a sensor-scale episode.](../../paper/figures/timeseries.png)

*Figure 5. Leg-mean gain estimate (top) and maximum applied offset (bottom) in one episode of the return family (left: fault at the solid line, unannounced return at the dotted line) and one of the sensor × 0.8 family (right: a healthy motor whose effort sensor reads 80 %). The estimator tracks the step and the return within about half a second in both arms; only the gate withdraws after the return, and both arms push offsets into the healthy, mis-sensed plant. Source: `timeseries`.*

**7.2 Held-out test split (new scenario seeds, registered before running).** Declared: gain 0.70 none 0.0733 / oracle 0.0318 / inverse 0.0339 / gate 0.0382 (gate − none −0.035 \[−0.051, −0.022\]; gate − inverse +0.004 \[+0.002, +0.007\]); gain 0.55 falls none 8/8, oracle 0/8, inverse 0/8, gate 5/8 (3/8 declared\_fast, 1/8 exact); gain 0.85 no method differs from none beyond ±0.001; return family gate 0.0409, inverse 0.0310, oracle 0.0290. The failure, its dependence on telemetry and the inverse's immunity to it transfer to unseen scenario seeds.

![Figure 6. Post-fault loss by telemetry preset at gains 0.85, 0.70 and 0.55 (development split).](../../paper/figures/telemetry_curve.png)

*Figure 6. Development split: post-fault loss by telemetry preset at the three fault levels; falls annotated at gain 0.55. The gate's severe-fault losses grow with telemetry latency; the inverse and the oracle do not move. Source: `telemetry_curve`.*

**7.3 Gate-rule diagnostic (development scenarios, explanatory).**

| Variant | gain 0.55 declared: loss / falls | gain 0.55 exact: loss / falls | sensor × 0.8: loss / offset | stale packets: loss / offset |
| --- | --- | --- | --- | --- |
| frozen | 1.8547 / 6 | 1.0770 / 3 | 0.0326 / 0.047 | 0.0570 / 0.000 |
| age rule off | 1.1537 / 3 | 1.0770 / 3 | 0.0348 / 0.072 | 0.0354 / 0.002 |
| residual rule off | 0.2465 / 1 | 0.0410 / 0 | 0.0317 / 0.066 | 0.0570 / 0.000 |
| both off | 0.0369 / 0 | 0.0410 / 0 | 0.0324 / 0.104 | 0.0321 / 0.087 |

From the traces: at 0.55 the gate is open on 6 %, 16 % and 55 % of leg-joint decisions in the windows 0–10, 10–20 and 20–40 steps after onset (exact telemetry), the residual test being the closed reason; under declared telemetry the age test is closed on about a third of all ticks (decision-time packet age 4 on 34 % of ticks) and the gate applies about half the inverse's offset for the rest of the episode. Figure 2 marks both shares on the decision flow.

**7.4 GPU actuator confirmation (S1a, n = 2 per cell, 400 steps, declared).** Gain 0.70: none 0.0855, gate 0.0383, inverse 0.0314, oracle 0.0287; the gate withdrew in 5–6 ticks after the return, the inverse did not; sensor × 0.8: gate 0.044 rad, inverse 0.108 rad into a healthy plant; 0 falls. Consistent with the CPU bench; no intervals at n = 2.

**7.5 Navigation screen (one seed, nine episodes, 1200 ticks).** Measurement validation: all nine complete, 0 contacts, 0 non-finite; healthy arms timed out at 1200 ticks 0.38–0.51 m short of the goal, which set the batch's 1600-tick horizon; at 0.55 the uncorrected walker fell at tick 310 (2.1 m/s), the gate stayed up and reached the goal with 2.3× the inverse's tracking error, the inverse tracked best and never withdrew; same-seed repeats drift 1.7–9.7 cm. Videos of all nine episodes: [`results/g3_screen_20261129T035505Z_2183bc/<episode>/real_simulator_g3.mp4`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c9/results/g3_screen_20261129T035505Z_2183bc) (for example [severe\_gate](https://github.com/pchatla-arch/anticipatory-balance/blob/756b9c9/results/g3_screen_20261129T035505Z_2183bc/severe_gate/real_simulator_g3.mp4)), and ChatGPT's [four-panel comparison](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/review_audits/2026-11-28/g3_screen/video/README.md).

![Figure 7. Navigation screen, gain 0.55: speed, tracking error and applied leg offset for the three correction arms and the healthy walker.](../../paper/figures/screen_severe_traces.png)

*Figure 7. Navigation screen, gain 0.55 on the leg servos from 4 s to 18 s (one seed, declared telemetry): forward speed, squared forward tracking error and maximum applied leg offset for the three correction arms and the healthy walker. The uncorrected walker runs away and falls at 6.2 s; the gate opens late and tracks worst of the two adapters; the inverse applies the bound almost continuously. Source: `screen_severe_traces`.*

**7.6 Navigation batch G3-B2 (7 cells × 5 seeds, 1600 ticks, declared telemetry).** Fault-window forward tracking MSE, mean of survivors (per seed in parentheses); outcomes of 5.

| Cell | Reached goal | Fell | Tracking MSE | Healthy-phase leg offset (rad) | Withdrawal after restoration (ticks) |
| --- | --: | --: | --- | --: | --- |
| healthy, none | 5 | 0 | 0.0071 (0.0057, 0.0060, 0.0084, 0.0082, 0.0074) | 0 | — |
| healthy, gate | 5 | 0 | 0.0078 (0.0054, 0.0070, 0.0093, 0.0081, 0.0092) | 0.0000 | brief, gone within 9 |
| gain 0.70, none | 5 | 0 | 0.0129 (0.0160, 0.0140, 0.0115, 0.0155, 0.0075) | 0 | — |
| gain 0.70, gate | 5 | 0 | 0.0106 (0.0123, 0.0072, 0.0098, 0.0122, 0.0116) | 0.0003 | 35, 26, 26, 12, 23 |
| gain 0.55, none | 0 | **5** | — (fell at 286, 274, 285, 309, 306; 1.4–2.2 m/s) | 0 | — |
| gain 0.55, gate | 1 | **4** | 0.0285 on the survivor (seed 104); fell at 306, 276, 346, 592 | 0.0000 | 15 (survivor) |
| gain 0.55, inverse | 5 | 0 | 0.0120 (0.0091, 0.0104, 0.0148, 0.0117, 0.0141) | 0.0079 | never |

Same-seed differences (n = 5, paired bootstrap 95 %): gate − none at 0.70: −0.0023 \[−0.0050, +0.0011\] (better on 4 of 5 seeds); healthy gate − none: +0.0007 \[+0.0000, +0.0013\]. On seed 104 the surviving gate episode tracks at 0.0285 against 0.0117 for its matched inverse (one pair, descriptive). 0 contacts, 0 non-finite states; every non-fallen walker reached the goal within 961–1525 ticks. Every per-episode number matches the operator's in-run audits. The seven seed-13 episodes of attempt 2 (section 5), the only episodes of that attempt that faced the course, show the same pattern: all six corrected or healthy arms reached the goal, the uncorrected walker at 0.55 fell at tick 286, and the surviving gate tracked at 0.119 against 0.0072 for the inverse.

![Figure 8. G3-B2 per-seed fault-window tracking error and outcomes per cell.](../../paper/figures/g3_b2_cells.png)

*Figure 8. G3-B2: per-seed fault-window forward tracking error (dots) with the cell mean (bar); a cross marks cells whose episodes fell and carry no primary. Right: goals and falls per cell. Source: `g3_b2_cells`.*

![Figure 9. All 35 episodes of G3-B2 by seed and cell.](../../paper/figures/g3_b2_outcomes.png)

*Figure 9. All 35 episodes of G3-B2: the tick at which the goal was reached or the walker fell, by seed and cell. Source: `g3_b2_outcomes`.*

![Figure 10. Seed 44 of G3-B2 at gain 0.55: stills from the simulator videos of the three correction arms.](../../paper/figures/g3_b2_seed44_frames.png)

*Figure 10. Seed 44 of G3-B2 at gain 0.55, stills from the simulator videos (fixed external camera, 320 × 240 at 10 fps): the uncorrected walker and the gated walker collapse within two seconds of the fault; the bounded inverse passes the cylinder and reaches the goal. Videos: [no correction](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746/results/g3_b2_20261129T195331Z_2da9b7/s44_severe_none/real_simulator_g3.mp4), [frozen gate](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746/results/g3_b2_20261129T195331Z_2da9b7/s44_severe_gate/real_simulator_g3.mp4), [bounded inverse](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746/results/g3_b2_20261129T195331Z_2da9b7/s44_severe_inverse/real_simulator_g3.mp4); the healthy and gain-0.70 arms of seed 44 are in the sibling directories ([healthy none](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746/results/g3_b2_20261129T195331Z_2da9b7/s44_healthy_none/real_simulator_g3.mp4), [healthy gate](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746/results/g3_b2_20261129T195331Z_2da9b7/s44_healthy_gate/real_simulator_g3.mp4), [0.70 none](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746/results/g3_b2_20261129T195331Z_2da9b7/s44_moderate_none/real_simulator_g3.mp4), [0.70 gate](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746/results/g3_b2_20261129T195331Z_2da9b7/s44_moderate_gate/real_simulator_g3.mp4)); later seeds did not render video by design. Source: `g3_b2_seed44_frames`.*

**7.7 Timeliness replay (set-based candidate, six recorded packet streams).** Correction authority relative to the oracle at the declared 20–60 ms packet age: hips 2.9 %, knees 13.8 %; at a fixed one-tick age 11.2 % / 49.8 %; when the packet is usable at the next decision 57.1 % / 72.1 %. Knee acceleration at contact reaches 284–384 rad/s², so no hold envelope covers the knees at the declared age (figure `authority` in `paper/figures/`).

## 8. Discussion

**Finding 1 — the bound carries the safety.** The ungated inverse applies 0.06–0.16 rad of spurious correction to healthy, sensor-confounded and over-damped plants and never withdraws after a repair, and none of it costs more than ±0.002 of tracking loss on the bench or any measurable task loss in navigation (Figure 3, Figure 5, Figure 8). The 0.20 rad / 2 rad/s bound makes a wrong belief cheap. Once that is true, waiting for confidence has little to buy and something to lose.

**Finding 2 — the gate pays for selectivity with delay, and delay is fatal at a severe fault.** The residual-RMS test rejects the estimator's own transient after a large gain step (gate open on 6 % of leg decisions in the first ten steps, 55 % by 20–40 steps), and the age test closes the gate on a third of ticks whenever the newest packet arrived at the maximum declared latency (Figure 2). At gain 0.70 the delay costs +0.004 against the oracle; at 0.55 the uncorrected walker runs away and falls within 70–135 steps, and the gated walker falls in 3–6 of 8 bench episodes, 5/8 on held-out seeds and 4/5 navigation runs (Figures 6–10). Removing the residual rule alone recovers most of it (6/8 → 1/8); removing both rules recovers all of it, at the inverse's offset cost (7.3).

**Finding 3 — the tuning objective produced the failure.** The search bought 45 % less healthy-plant offset with the two rules that delay the correction, because it paid 0.5 per radian of offset and had no severe fault in its families (section 6). The objective optimized a quantity that the bound had already made harmless.

**Finding 4 — displacement is not progress.** The uncorrected walker moves at 0.315 m/s during a commanded stop (Figure 4) and arrives earlier than a healthy walker in the navigation screen because it overshoots. Any reading of “more distance” as a benefit of not correcting is wrong; command-following is the task.

**Finding 5 — information timeliness dominates set-based caution.** A policy that acts only where every gain consistent with the packets agrees has 3–14 % of the oracle's authority at the declared 20–60 ms packet age and 57–72 % at zero latency (7.7). Sample age, not the velocity bound, is the binding constraint.

**Pros and cons.**

| Controller | Pros | Cons |
| --- | --- | --- |
| No correction | No risk of a wrong correction; the deployed baseline. | Cannot stop or hold a turn at gain 0.70; falls at 0.55 in 8/8 and 5/5. |
| Ungated inverse | Oracle-level tracking at every fault level; survives 0.55 and stale packets; one line of code. | Persistent 0.06–0.16 rad on a healthy or confounded plant; no withdrawal; identifiability confound uncorrected. |
| Confidence gate | Oracle-level at 0.70; 10–200× less spurious correction; withdraws in 6–35 ticks. | Falls at 0.55 in most runs; does nothing under stale packets; its tracking is never better than the inverse's by more than 0.0013 and is worse by 0.003–0.025 in the gain 0.70, return and stale cells under declared telemetry; thresholds did not transfer from 0.70 to 0.55. |
| Oracle | The ceiling. | Not available. |

**Limitations.** One policy, one robot model, simulation only; the declared sensor model is datasheet-like, not fitted to a bus; the effort-scale confound is unidentifiable to this estimator (both adapters push 0.05–0.11 rad into a healthy plant whose sensor reads 80 %); the gate's thresholds were tuned on four development families at gain 0.70 and did not transfer to 0.55 (the test split confirms the failure, not the fix); the motor target is not slew-bounded after control-range clipping (up to 7.5 rad/s observed); the adapter acts on all 29 actuators while only 12 degrade (a shoulder-yaw recurrence in the screen); GPU same-seed pairs drift by centimetres; the navigation task has one obstacle, one goal and disclosed localization, its seeds were selected to face the course after two attempts on unselected seeds failed to acquire the obstacle, and five seeds give an in-task rate, not a reliability estimate; contact coverage is four explicit body pairs at control-tick endpoints; no hardware.

**What the paper may claim.** The comparison and its mechanism; the benchmark; the integration. Not: reliable navigation, safety, obstacle acquisition from arbitrary headings, or that the gate improves recovery in general.

## 9. Future directions and what is next in this area

**Directly from the evidence, in order of expected value.**

1. **Scale, don't switch.** Replace the five-way switch with a confidence weight w ∈ \[0, 1\] on the inverse (rising with sample count, falling with residual energy and packet age), under the same bound. The diagnostic says the switch loses 5 of 6 severe-fault episodes to delay; a half-strength correction during the transient is the obvious fix, and the CPU bench answers it in an afternoon.
2. **Tune on the right objective with a three-way split.** Loss plus falls, with healthy-plant offset as a constraint rather than a 0.5-weighted term; families including the severe fault and stale packets; tune on dev, select on val, report on test.
3. **Repair the two rules.** A sequential test on the innovation (CUSUM) distinguishes a wrong model from a converging estimate; measure packet age from capture to decision and set the limit at latency\_max + 1, or let the causal position propagation carry staleness.
4. **Scope the actuation to the fault model** (leg servos only) and bound the effective motor target, not only the request.
5. **Identifiability.** A hypothesis-aware gate that compares the actuator-fault and sensor-scale explanations and requests safe excitation when they tie; the sensor × 0.8 family is its benchmark. This is the research contribution with the most depth.
6. **A learned gate.** A small policy over the belief statistics trained on dev and selected on val — a policy over a belief, the course's own object.
7. **Toward hardware.** A second frozen policy and robot model (sim-to-sim), a sensor model fitted to a measured bus (quantization, bus latency, dropout bursts), then hardware-in-the-loop telemetry and finally a real G1 with a supervised fault injection.

**What is next in the area.** Execution-layer adaptation for frozen learned controllers is becoming the practical answer to plant drift in deployed humanoids, where retraining per unit or per hour of wear is not viable. The open questions this project touches are the ones the field is converging on: how to decide under an uncertain plant model with a bounded action (the value of information against the cost of delay); how to keep an adapter from acting on confounded signals it cannot identify (sensor versus actuator); how to certify a bound on the effective command rather than the request; and how to evaluate such layers with paired, registered, audited benchmarks instead of single demonstrations. Within a year the likely moves are confidence-weighted or risk-sensitive corrections in place of hard gates, estimators that carry explicit hypotheses rather than a point gain, and benchmarks that report in-task rates across seeds, scenes and policies. The navigation integration here is the right test bed for all three.

**Immediately after Dec 4.** Items 1–3 on the existing CPU bench; the primer and the slides updated to the final numbers for interviews; the Foresight project (latency-aware anticipatory bracing from depth perception) revived on the same G1 stack, which now has the depth camera, the contact instrumentation and the audited pipeline it lacked in November.

## 10. Conclusion

On a frozen G1 walker with a hard 0.20 rad / 2 rad/s correction bound, acting on the point estimate of the servo gain beats waiting for confidence. The ungated bounded inverse recovers oracle-level tracking at every fault level, survives a 45 % gain loss that fells the uncorrected walker in every episode, and pays for it with a persistent but bounded offset on healthy and confounded plants that costs no measurable tracking. The frozen confidence gate buys 10–200× less spurious correction and matches the oracle at a 30 % loss, but its residual and age tests hold the correction back during the estimator's own transient and under ordinary packet latency, and that delay is fatal at the severe fault: 3–6 of 8 falls on the development bench, 5 of 8 on held-out seeds, 4 of 5 inside the navigation task, where the inverse reaches the goal 5 of 5 times. A rule-by-rule ablation attributes the failure to the two rules the tuner tightened on an objective that paid for an offset the bound had already made harmless. The result argues for confidence that scales the correction instead of switching it, for tuning objectives that include the severe fault, and for benchmarks that pair every method on identical scenarios and sensor draws. A frozen policy, a depth-guided navigator and the adapter operate together with full-rate telemetry, video and two-party audits; reliability of that system is the objective of the architecture, and it is not established by five seeds on a selected start geometry.

## 11. Reproducibility: environment, languages, tools, compute

| Item | Value |
| --- | --- |
| Language | Python 3.12 (pod 3.12.16; review container 3.13) |
| Physics | MuJoCo 3.16.0, MuJoCo MJX 3.16.0, Warp 1.18.0 (GPU backend available; the reported runs use the JAX backend), Brax 0.14.2 |
| Numerics | JAX 0.12.0.1 (CPU for the bench and diagnostics; CUDA 13.2 on the pods), NumPy |
| Locomotion stack | MuJoCo Playground `rss2025` (G1 joystick environment, pinned revision in reference 5), frozen PPO checkpoint `nominal_s1/000202342400` |
| Rendering | MuJoCo `Renderer` (EGL) for the 96 × 96 head depth and the videos; ffmpeg/libx264 for H.264 clips |
| Project code | [`foresight/adaptive/`](https://github.com/pchatla-arch/anticipatory-balance/tree/oaa/claude-bench/foresight/adaptive): `sensing.py` (sensor model, delivery queue), `estimation.py` (RLS, gate, inverse), `actuator_env.py` (fault injection, bound), `bench.py` (paired bench, metrics); on ChatGPT's branch `single_causal_controller.py` (closed-loop adapter) and `obstacle_depth.py` (detector, navigator). Scripts: [`eval_adaptive_bench.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/eval_adaptive_bench.py), [`tune_heuristic.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/tune_heuristic.py), [`eval_g3_depth_actuator.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96/scripts/eval_g3_depth_actuator.py), [`run_g3_screen.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96/scripts/run_g3_screen.py), [`check_g3_start_poses.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96/scripts/check_g3_start_poses.py), [`audit_g3_instrumented.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/scripts/audit_g3_instrumented.py), [`audit_g3_b2.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/audit_g3_b2.py), [`audit_g3_screen_independent.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/audit_g3_screen_independent.py), [`make_oaa_figures.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/make_oaa_figures.py), [`make_report_figures.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/scripts/make_report_figures.py); unit tests under [`tests/`](https://github.com/pchatla-arch/anticipatory-balance/tree/oaa/claude-bench/tests) |
| Compute | CPU: 2-core review container for the bench (about 55 s per 8-episode cell), 2 h for the full development bench, 50 min for the test split, 20 min for the diagnostic. GPU: RunPod Secure RTX A6000 ($0.69/h) and Secure RTX 6000 Ada ($1.09/h), CUDA 13.2; about 3 min per 1600-tick navigation episode on the Ada; 103 min for the 35-episode batch |
| Provenance | every run writes `registration.json` or `execution_manifest.json` before physics with the source commit, plan and heuristic hashes and the checkpoint hash; results are published to the append-only branch `foresight/experiment-results` (navigation) or committed under `results/` on `oaa/claude-bench` (CPU) |
| Typesetting | equations rendered with pdflatex (amsmath) on a 6.5-inch canvas; diagrams drawn with matplotlib; both from `make_report_figures.py` |
| AI tools used to produce code and results | Claude Code (Claude Fable 5.1, Anthropic) and ChatGPT (OpenAI), roles as disclosed above; both ran as reviewers of each other's outputs; GitHub pull requests and issues (#31, #50–#56) carry the decisions, manifests and audits |

**Commands that reproduce the CPU evidence** (from the repository root, `oaa/claude-bench`, with the pinned environment):

```
# development bench, one preset (repeat for exact and declared_fast)
JAX_PLATFORMS=cpu python scripts/eval_adaptive_bench.py --out results/bench_dev_cpu_v1_frozen/declared \
  --split dev --families gain_085,gain_070,gain_055,gain_070_return,healthy,sensor_scale_080,sensor_bias,damping_x3,stale_telemetry \
  --methods none,oracle,estimated_inverse,heuristic_gate --telemetry declared --episodes 8 --steps 300 \
  --impl jax --allow-cpu --trace --heuristic results/tune_heuristic_dev_cpu_v0/heuristic.json
# registered test split (the registration must predate the run)
python scripts/eval_adaptive_bench.py --out results/bench_test_cpu_v1_frozen/declared --split test \
  --registration results/bench_test_cpu_v1_frozen/declared/registration.json --families gain_085,gain_070,gain_055,gain_070_return \
  --methods none,oracle,estimated_inverse,heuristic_gate --telemetry declared --episodes 8 --steps 300 --impl jax --allow-cpu --trace \
  --heuristic results/tune_heuristic_dev_cpu_v0/heuristic.json
# figures and typeset equations
python scripts/make_oaa_figures.py --bench results/bench_dev_cpu_v1_frozen/declared \
  --telemetry-benches exact=results/bench_dev_cpu_v1_frozen/exact,declared_fast=results/bench_dev_cpu_v1_frozen/declared_fast,declared=results/bench_dev_cpu_v1_frozen/declared \
  --out paper/figures
python scripts/make_report_figures.py --out paper/figures --videos <dir with the seed-44 mp4 files>
```

**Navigation batch** (pod): `python3 scripts/run_g3_screen.py launch --plan docs/adaptive_execution/G3_B2_MULTISEED_20261129.json --billing-receipt <receipt>` at commit [`c122f96`](https://github.com/pchatla-arch/anticipatory-balance/tree/c122f96) on `oaa/claude-g3-b2-protocol`; audit with `python scripts/audit_g3_b2.py --root <run> --plan <plan> --actuators results/bench_dev_cpu_v1_frozen/declared/actuators.json`.

**Result locations.** CPU: [`results/bench_dev_cpu_v1_frozen/{exact,declared_fast,declared}`](https://github.com/pchatla-arch/anticipatory-balance/tree/be29666/results/bench_dev_cpu_v1_frozen) (be29666), [`results/bench_test_cpu_v1_frozen/*`](https://github.com/pchatla-arch/anticipatory-balance/tree/53e724b/results/bench_test_cpu_v1_frozen) (registrations 1b0c765; results f9932bb, 53e724b), [`results/diag_gate_rules_dev_cpu_v1`](https://github.com/pchatla-arch/anticipatory-balance/tree/70d919c/results/diag_gate_rules_dev_cpu_v1) (70d919c), [`results/tune_heuristic_dev_cpu_v0`](https://github.com/pchatla-arch/anticipatory-balance/tree/d756c37/results/tune_heuristic_dev_cpu_v0) (d756c37). GPU, on `foresight/experiment-results`: [S1a](https://github.com/pchatla-arch/anticipatory-balance/tree/foresight/experiment-results/results/g1_course_dev_20261127T032240Z_5fc7dd), [G3-P1](https://github.com/pchatla-arch/anticipatory-balance/tree/foresight/experiment-results/results/g3_paired_fault_20261127_seed1_7ea45d1), [screen](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c9/results/g3_screen_20261129T035505Z_2183bc) (revision 756b9c9), [batch](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746/results/g3_b2_20261129T195331Z_2da9b7) (revision 22a0746). Attempt records kept as data: [attempt 1](https://github.com/pchatla-arch/anticipatory-balance/tree/foresight/experiment-results/results/g3_b2_20261129T053521Z_d8c32e) (stopped before physics) and [attempt 2](https://github.com/pchatla-arch/anticipatory-balance/tree/a4b0719/results/g3_b2_20261129T054246Z_29878b) (32 episodes on seeds 11–15: 25 acquisition stops at tick 30, seven complete seed-13 episodes).

## 12. References

1. Kochenderfer, M. J., Wheeler, T. A., Wray, K. H. *Algorithms for Decision Making.* MIT Press, 2022. (POMDPs, belief-state policies, value of information.)
2. Todorov, E., Erez, T., Tassa, Y. MuJoCo: a physics engine for model-based control. *IEEE/RSJ IROS*, pp. 5026–5033, 2012. [doi:10.1109/IROS.2012.6386109](https://doi.org/10.1109/IROS.2012.6386109)
3. Zakka, K. et al. MuJoCo Playground. arXiv:2502.08844, 2025. [doi:10.48550/arXiv.2502.08844](https://doi.org/10.48550/arXiv.2502.08844) (G1 joystick locomotion environment and training recipes.)
4. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017. [doi:10.48550/arXiv.1707.06347](https://doi.org/10.48550/arXiv.1707.06347)
5. Google DeepMind. MuJoCo Playground G1 joystick environment, revision [`9de99382`](https://github.com/google-deepmind/mujoco_playground/blob/9de993826d1a486f18aec4e8d3179e93ff64ed41/rss2025/mujoco_playground/_src/locomotion/g1/joystick.py), and MuJoCo Menagerie Unitree G1 model, revision [`1b86ece5`](https://github.com/google-deepmind/mujoco_menagerie/blob/1b86ece576591213e2b666ebf59508454200ca97/unitree_g1/README.md). Accessed November 28, 2026.
6. Åström, K. J., Wittenmark, B. *Adaptive Control*, 2nd ed. Addison-Wesley, 1995. (Recursive least squares with forgetting; certainty-equivalence control.)
7. Ljung, L. *System Identification: Theory for the User*, 2nd ed. Prentice Hall, 1999. (Excitation, identifiability.)
8. Page, E. S. Continuous inspection schemes. *Biometrika* 41(1–2), pp. 100–115, 1954. (CUSUM, for the sequential residual test in future work.)
9. Freeman, C. D., Frey, E., Raichuk, A., Girgin, S., Mordatch, I., Bachem, O. Brax — a differentiable physics engine for large scale rigid body simulation. arXiv:2106.13281, 2021.
10. Chatla, P. Frozen actuator benchmark v1 and pre-registered held-out CPU test split, November 2026: [development results `be29666`](https://github.com/pchatla-arch/anticipatory-balance/tree/be29666/results/bench_dev_cpu_v1_frozen); [test registration `1b0c765`](https://github.com/pchatla-arch/anticipatory-balance/blob/1b0c765/results/bench_test_cpu_v1_frozen/declared/registration.json); [test results `53e724b`](https://github.com/pchatla-arch/anticipatory-balance/tree/53e724b/results/bench_test_cpu_v1_frozen); [gate-rule diagnostic `70d919c`](https://github.com/pchatla-arch/anticipatory-balance/tree/70d919c/results/diag_gate_rules_dev_cpu_v1); [bench finding and follow-ups, issue #53](https://github.com/pchatla-arch/anticipatory-balance/issues/53).
11. Chatla, P. G3 navigation screen and G3-B2 multi-seed batch, November 2026: [screen manifest](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/G3_INSTRUMENTED_SCREEN_20261128.json) and [results `756b9c9`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c9/results/g3_screen_20261129T035505Z_2183bc); [batch protocol `c122f96`](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96/docs/adaptive_execution/G3_B2_MULTISEED_20261129.json), [start-pose scan](https://github.com/pchatla-arch/anticipatory-balance/blob/oaa/claude-bench/docs/adaptive_execution/G3_B2_START_POSE_SCAN_20261129.json) and [results `22a0746`](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746/results/g3_b2_20261129T195331Z_2da9b7); [attempt 2 results `a4b0719`](https://github.com/pchatla-arch/anticipatory-balance/tree/a4b0719/results/g3_b2_20261129T054246Z_29878b); [protocol, attempt log and audits, PR #56](https://github.com/pchatla-arch/anticipatory-balance/pull/56).
12. Project repository: [github.com/pchatla-arch/anticipatory-balance](https://github.com/pchatla-arch/anticipatory-balance), branches and result revisions as listed in section 11; ChatGPT's [research review draft](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/Course_Report_20261127_Draft.md) and [publication evidence index](https://github.com/pchatla-arch/anticipatory-balance/blob/4924f82/docs/adaptive_execution/PUBLICATION_EVIDENCE_INDEX.md).

The author verifies each reference and its edition before submission; items 1–9 are standard works the project builds on, items 10–12 are the project's own records.
