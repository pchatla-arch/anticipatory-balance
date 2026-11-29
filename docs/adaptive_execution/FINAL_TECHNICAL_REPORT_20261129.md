# Technical Report — Bounded Online Gain Correction for a Frozen Humanoid Walker, with a Depth-Guided Navigation Demonstration

Nov 29, 2026 · @Prasuna

## Status, authorship and AI-use disclosure

**Status.** Source technical report for the AA228/CS238 final project (Stanford, Autumn 2026, due Friday Dec 4). All planned experiments are complete and audited; no further runs are required for the paper. This report is the complete reference from which the 4–6 page submission is written in the author's own words; it is not itself the submission. Working title agreed Nov 28: *Toward Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution* (the author settles the word "Toward"); reliability is the objective of the architecture, not an established result.

**Author.** Prasuna Chatla. Project repository `pchatla-arch/anticipatory-balance` (branches `oaa/claude-bench`, `oaa/s1b-analysis-s3-readiness-20261128`, `oaa/claude-g3-b2-protocol`; data branch `foresight/experiment-results`).

**AI-use disclosure (draft; the author verifies every clause before submission).** Two AI assistants were used, with the author making every design and gate decision, operating the GPU pod for the final navigation batch, and writing the submitted text. *Claude (Claude Code, model Claude Fable 5.1, Anthropic)*: wrote the sensing, estimation, gate and bench code on `oaa/claude-bench`; ran and froze the heuristic tuning; ran the CPU walking benchmarks (development and held-out test splits) and the gate-rule diagnostic; registered the multi-seed navigation protocol and generalized the launcher for it; audited every result set independently from raw files; produced the figures and this report. *ChatGPT (OpenAI)*: proposed the project direction and the navigation extension; wrote the depth detector, waypoint navigator, the navigation evaluator with per-tick instrumentation and the pod launcher; operated the GPU pod for the actuator runs and the nine-episode screen; reconstructed the GPU results and re-derived the CPU tables independently; drafted a review manuscript. Each assistant checked the other's numbers; neither built the baseline its own method was judged against. Simulation runs, audits and interpretation were reviewed by the author. All prose in the submitted paper is the author's.

## Abstract

A frozen humanoid walking policy can lose command-following when its servos lose gain, and an execution layer that estimates the gain online from delayed, noisy telemetry can correct the policy's targets. The question is when such a layer should act on an uncertain belief about the plant and when it should wait. We compare, on a frozen PPO walker for the Unitree G1 in MuJoCo, three practical policies for turning a recursive-least-squares gain belief into a bounded target correction (amplitude 0.20 rad, slew 2 rad/s): no correction, an ungated inverse acting on the point estimate, and a confidence-gated inverse that acts only when sample count, packet age, residual energy, excitation and a dead band all pass, with thresholds tuned on development data and frozen. A privileged oracle fed the true gain is the ceiling. Across 864 exactly paired episodes on nine fault and confound families and three telemetry presets, a registered held-out split, and a rule-by-rule diagnostic, the gate matches the oracle to within 0.004 at a 30 % gain loss while applying 10–200× less correction to a healthy plant than the ungated inverse, yet it falls in 3–6 of 8 episodes at a 45 % gain loss where the inverse and the oracle fall in none, and it never improves tracking over the inverse; the residual test, intended to reject a mis-specified model, holds the correction back during the estimator's own transient, and the age test closes the gate on a third of all ticks under 20–60 ms latency. The same comparison holds inside a depth-guided obstacle-navigation task on the GPU (seven cells, five same-seed episodes each, 1600 control ticks): at 45 % loss the uncorrected walker falls 5/5, the gate 4/5, the inverse 0/5 and reaches the goal 5/5, with no obstacle contacts in 44 navigation episodes. We conclude that with a hard action bound in place, acting on the point estimate beats waiting for confidence, and that confidence should scale the correction rather than switch it. Reliability of the navigation system is the objective of the architecture and is not established here.

## 1. Problem statement and contributions

**Setting.** Learned humanoid locomotion policies act through low-level position servos whose effective stiffness drifts with heating, wear, calibration and supply voltage. A policy trained on nominal servos receives no signal that its targets no longer produce the intended torque; moderate losses degrade command-following (the walker cannot stop or hold a turn rate), severe losses end in a fall. Retraining the policy for every plant condition is not an option for a deployed, frozen controller, so the natural place to compensate is an execution layer between the policy and the motors.

**The decision problem.** The execution layer observes only delayed, noisy, sometimes-dropped telemetry (held target, measured position and velocity, applied torque per joint). From this it maintains a belief over the hidden gain of each servo and must decide, every control step, whether to apply a corrective offset to the policy's target and how large, within a hard bound. Acting on a wrong belief applies a spurious correction to a healthy plant; acting late lets a weakened walker drift or fall. A healthy servo whose effort sensor reads 80 % is observationally identical to a servo at 80 % gain, so a confident belief need not be a correct one. This is a partially observable decision problem with a value-of-information trade-off and a bounded action.

**Research question.** When should a bounded online gain correction act on its belief, and when should it wait? Equivalently: does confidence gating of a bounded correction buy safety worth its delay?

**Contributions.**

1. A measured answer: on a frozen G1 walker, with a 0.20 rad / 2 rad/s bound, the ungated point-estimate correction recovers oracle-level tracking at every fault level and survives the severe fault; the frozen confidence gate matches the oracle at a moderate fault and is far more selective on a healthy plant, but its residual and age tests delay the correction past the fall at the severe fault, and it never improves tracking over the ungated inverse. The mechanism is isolated by a rule-by-rule ablation and confirmed on a registered held-out split.
2. A reproducible, registered benchmark for execution-layer adaptation: nine fault and confound families (gain losses of 15/30/45 %, an unannounced return to health, a healthy control, an effort-sensor scale confound, an effort bias, tripled damping, and a stale-telemetry family), three telemetry presets, exact pairing of scenarios and sensor draws across methods on CPU, pre-registered splits, and a two-party audit of every table from raw rows.
3. An integration of the execution layer with perception-guided navigation — head-camera depth detection, a waypoint planner with static-map memory, and the gain correction — run on the GPU as a nine-episode instrumented screen and a 35-episode same-seed batch, with per-tick traces, provider receipts and independent audits. The batch reproduces the benchmark's severe-fault result inside the task.

**What is not claimed.** Navigation reliability (five seeds give an in-task rate, not a reliability estimate), hardware transfer, a slew bound on the motor target after control-range clipping, identifiability under the effort-scale confound, or generality beyond one policy and one robot model.

## 2. System architecture and information boundaries

The system has a task layer (used only in the navigation demonstration), a frozen locomotion policy, an execution layer (the subject of the study) and the plant. The dashed line is the information boundary: everything below it is evaluator-only and never reaches the controllers.

```
                      TASK LAYER (navigation demonstration only)
   head depth 96x96 @10 Hz --> depth detector --> obstacle estimate (x,y; r = 0.30 m)
                                                        |
   simulator pose (disclosed localization) --> waypoint navigator + static-map memory
                                                        |
                                            velocity command (v_fwd, 0, yaw rate)
                                                        |
                                                        v
                 +----------------------------------------------------------+
                 |   FROZEN PPO WALKING POLICY  (nominal_s1, 50 Hz)         |
                 |   proprioception + command  ->  29 joint targets  r_t    |
                 +----------------------------------------------------------+
                                                        |
           EXECUTION LAYER                              v
   +-----------------------------+     +---------------------------------------------+
   | delayed noisy telemetry     |     |  DECIDE  (the four policies differ here)     |
   | packets: u, q, qdot, tau    | --> |  none | inverse | gate | oracle (privileged) |
   | latency 1-3 steps, 2% lost  |     |  du = (1/g_hat - 1) (r - q_hat)              |
   +-------------+---------------+     +----------------------+------------------------+
                 v                                             v
   +-----------------------------+     +---------------------------------------------+
   | BELIEF: RLS per joint       |     |  BOUND: clip +-0.20 rad, slew 2 rad/s,       |
   | g_hat, P, resid, excit,     |     |         then motor control-range clip        |
   | n_valid, packet age         |     +----------------------+------------------------+
   +-----------------------------+                            |
   - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -|- - - information boundary
                                                              v
                 +----------------------------------------------------------+
                 |   PLANT (MuJoCo G1):  tau = g * Kp * (u_eff - q)         |
                 |   hidden g on the 12 leg servos: 1.0 -> 0.70 / 0.55 -> 1.0|
                 |   evaluator-only: true g, onset and return ticks,        |
                 |   cylinder position, fall and contact flags              |
                 +----------------------------------------------------------+
                                                              |
                                   telemetry capture (delayed) -> back to the packets
```

**Signals and rates.** Control at 50 Hz (20 ms steps). Telemetry is captured at the end of each step and released through a causal queue with per-packet latency and dropout; a packet captured at step t is usable by the decision at step t + 1 + latency at the earliest. The depth camera renders at 10 Hz (every fifth tick). The policy's 29 targets pass through the execution layer unchanged in the no-correction arm.

**Information boundaries.** The controllers receive only released packets and the policy's reference targets. The true gain, the fault schedule, the oracle's true positions, the cylinder's world position and the fall and contact flags are evaluator-only. The oracle is the same inverse fed the true gain and true position; it defines the ceiling and is reported as such. In the navigation demonstration the navigator uses the simulator pose for localization (disclosed), but obstacle position comes only from the rendered depth.

**Frozen assets.** PPO checkpoint `checkpoints/nominal_s1/000202342400` (checkpoint-tree SHA-256 `14bd6650f06c…`); heuristic parameters `heuristic.json` frozen at commit `d756c37` (SHA-256 `10842d8b…`); the bound; the sensor presets; the scenario families and their seeds; the detector and navigator rules.

## 3. Formulation

**Decision problem.** Hidden state: the gain multiplier g\_j on each of the 12 leg servos (1.0 healthy; 0.85, 0.70 or 0.55 after an onset drawn uniformly in steps 75–125 of a 300-step episode; back to 1.0 in the return family 100–150 steps later). Observation at step t: a released packet (held target u, measured position q, velocity, applied torque τ) per joint, delayed 1–3 steps, 2 % dropped, with 2 mrad position noise and 0.5 N·m torque noise under the declared preset. Belief: per-joint RLS state (ĝ, covariance P, residual energy, excitation, valid-sample count, newest packet age). Action: a per-joint target offset Δu, bounded. Cost: capped squared body-frame planar velocity error, plus falls and offsets applied to a healthy plant as declared companions. Policies: four maps from belief to action, one privileged.

**Plant model assumed by the estimator** (per joint, nominal stiffness K\_p from the actuator definition):

```latex
\tau_t \approx g\,K_p\,(u_t - q_t)
```

How to read it: the servo's torque is its stiffness times the target gap, scaled by the hidden gain. The real plant has position-dependent bias, force limits, contacts and damping; the model is a local motivation, not an exact cancellation.

**Belief update: recursive least squares with forgetting** (λ = 0.90, P₀ = 1000, ĝ₀ = 1.0, ĝ clipped to \[0.2, 1.5\]; a packet is used only if it is released, valid and |φ| ≥ 0.001 rad):

```latex
\phi_t = u_t - q_t,\qquad y_t = \frac{\tau_t}{K_p},\qquad e_t = y_t - \hat g_{t-1}\,\phi_t
```

```latex
k_t = \frac{P_{t-1}\phi_t}{\lambda + \phi_t^2 P_{t-1}},\qquad \hat g_t = \hat g_{t-1} + k_t e_t,\qquad P_t = \frac{P_{t-1} - k_t\phi_t P_{t-1}}{\lambda}
```

How to read it: each packet contributes one (gap, normalized torque) pair; the innovation e is the surprise; the gain k weighs the packet by the current uncertainty and the gap size; forgetting keeps the covariance alive so the estimate can track a later change. Residual energy and excitation are exponential averages (factor 0.9) of e² and |φ|.

**Causal position estimate** used by the correction, from the newest assimilated packet propagated over its age:

```latex
\hat q_t = q_{s} + \dot q_{s}\,(t - s)\,\Delta t,\qquad s = \text{source step of the newest packet}
```

**Correction and bound** (the same for inverse, gate and oracle; the oracle substitutes the true g and q):

```latex
\Delta u_t = \Big(\frac{1}{\hat g_t} - 1\Big)(r_t - \hat q_t),\qquad u^{\mathrm{eff}}_t = \mathrm{clip}_{\mathcal U}\Big( r_t + \mathrm{slew}_{2\,\mathrm{rad/s}}\big(\mathrm{clip}_{\pm 0.20}(\Delta u_t)\big)\Big)
```

How to read it: stretch the policy's target gap by the inverse of the believed gain so the weakened servo delivers the intended torque; limit the request to ±0.20 rad and to 2 rad/s of change; then the motor's own control range applies. Because the range clip comes last and the nominal target r moves, the effective motor target is not slew-bounded (observed up to 7.5 rad/s in the screen).

**Gate rule** (frozen heuristic; apply Δu only when all hold, else apply zero):

```latex
n_{\mathrm{valid}} \ge 10,\quad \mathrm{age} \le 3\ \text{steps},\quad \sqrt{\overline{e^2}} \le 0.02,\quad \overline{|\phi|} \ge 0.02\ \text{rad},\quad |\hat g_t - 1| > 0.10
```

How to read it: enough evidence, fresh evidence, a model that fits, a joint that is moving, and an estimate far enough from healthy to matter. Reason codes record which test failed at every joint and tick.

**Cost.** Per-step loss ℓ\_t = min(‖v\_t^body − v\_t^cmd‖², 4.0) over the post-onset horizon (planar body-frame velocity against the command), with fallen episodes at the cap for the remainder; post-fault loss is its mean. Harmful offset is the mean |Δu^eff| over steps where the plant is healthy; withdrawal is the first step after an unannounced return at which every joint's offset is below 0.01 rad (held 10 ticks in the navigation audits). In the navigation batch the primary is the fault-window forward-velocity tracking MSE over ticks 200–899 for every episode with a complete, finite, fall-free, contact-free window; falls and goal completion within 1600 ticks are co-primary.

**Pairing.** Within a family, every method sees the same scenario draw (onset, speed command, seed) and the same sensor-noise draw; CPU physics is bitwise repeatable, so bench comparisons are exactly paired. GPU same-seed runs drift by centimetres and are reported as approximate pairs.

## 4. Controllers and components: frozen versus dynamic

**Controllers compared.** The four arms differ only in the decide box of the architecture; the estimator runs in every arm (as a shadow observer in the no-correction arm, so its requests are logged without being applied).

| Controller | Decide rule | Role in the comparison |
| --- | --- | --- |
| No correction (`none`) | Δu = 0 | Reference for every difference; the policy as deployed. |
| Estimated inverse (`estimated_inverse`) | Δu from the RLS point estimate every step, then the bound | The ungated policy: act on the belief, let the bound carry the risk. |
| Heuristic gate (`heuristic_gate`) | Δu only when the five tests pass, else 0, then the bound | The gated policy: act only on a confident belief. Tuned on development data, frozen before evaluation. |
| Oracle (`oracle`) | Δu from the true gain and true position, then the bound | Privileged ceiling; not deployable. |
| Set-based candidate (replay only) | Δu only where every gain consistent with the packets agrees, under a hold envelope | Evaluated offline on recorded packet streams; never closed-loop; reported as a timeliness finding. |

**Frozen components** (fixed before any evaluation and identical across arms): the PPO walking policy and its checkpoint hash; the control rate (50 Hz) and the command schedule; the actuator model and the fault injection (gain multiplier on the 12 leg servos only); the telemetry presets and the causal delivery queue; the RLS configuration; the gate thresholds (`d756c37`); the correction bound (0.20 rad amplitude, 2 rad/s slew, before the motor range clip); the scenario families, their split seeds and per-family scenario seeds; the depth detector (96×96 depth at 10 Hz, ground-pixel calibration, obstacle radius 0.30 m, minimum 6 pixels) and the waypoint navigator (goal (5, 0) within 0.20 m, speed 0.25 m/s, static-map memory rule with a 0.25 m margin, stop at tick 30 without a confirmed obstacle); the evaluator, the auditors and the registration records.

**Dynamic components** (computed online, per step, from released packets only): the per-joint gain estimate ĝ and covariance P; residual energy, excitation, valid-sample count and newest-packet age; the causal position estimate; the gate reason code per joint; the requested, bounded and effective offsets; the navigator's current waypoint, detour state and remembered obstacle; the velocity command issued to the policy. In the navigation demonstration the obstacle estimate from depth is dynamic; the obstacle itself is static.

**What the tuning touched and what it did not.** Only the five gate thresholds and the RLS forgetting factor were searched (coordinate descent, 17 evaluations, development split, declared telemetry, four families: gain 0.70, 0.70-return, healthy, effort-sensor 0.8; objective loss + 0.5·harm + 0.1·falls). Nothing about the policy, the bound, the sensor model, the families or the estimator structure was tuned. The estimated inverse shares the tuned forgetting factor and is otherwise untuned. The severe-fault family (0.55) and the stale-telemetry family were not in the tuning set, so their results are held-out with respect to the gate's thresholds; the test split holds out scenario seeds for every family.

## 5. Experimental design

**Environment.** Unitree G1 in MuJoCo 3.16.0 through MJX (JAX 0.12.0.1), the MuJoCo Playground `rss2025` locomotion stack, a frozen PPO joystick walking policy (`nominal_s1`). The adaptive environment adds the hidden gain multiplier, telemetry capture, the correction path and (for navigation) a static cylinder with explicit contact pairs for the torso, pelvis and thighs and a head camera. CPU runs use JAX on CPU (bitwise repeatable); GPU runs use CUDA 13.2 on RunPod Secure RTX A6000 / RTX 6000 Ada pods.

**Walking bench (CPU).** Schedule walk–turn–stop–resume: segment starts at steps 0, 100, 200, 275 of 300 (6 s), forward speed 0.4 or 0.6 m/s per scenario; onset uniform in steps 75–125; return (where scheduled) 100–150 steps after onset. Nine families, 8 paired scenarios each:

| Family | Plant change | Purpose |
| --- | --- | --- |
| healthy | none | false intervention at rest |
| gain\_085 / gain\_070 / gain\_055 | leg-servo gain 0.85 / 0.70 / 0.55 after onset | moderate to severe actuator faults |
| gain\_070\_return | gain 0.70 then unannounced return to 1.0 | withdrawal after repair |
| sensor\_scale\_080 | healthy motor, effort sensor reads 80 % | identifiability confound |
| sensor\_bias | healthy motor, +2 N·m effort bias | confound |
| damping\_x3 | healthy actuators, tripled joint damping | plant change that is not a gain |
| stale\_telemetry | gain 0.70 seen through packets 5–10 steps old | value of timely information |

Three telemetry presets: **exact** (no noise, no latency), **declared\_fast** (2 mrad / 0.5 N·m noise, 2 % dropout, ±0.5 rad/s velocity error, zero latency), **declared** (the same plus 1–3 step latency). Methods: none, oracle, estimated\_inverse, heuristic\_gate. Splits: development (seed 11000; used for tuning and the main tables) and a registered test split (seed 13000, new scenario seeds, registration committed before the run) on the four gain families. Per-step traces are kept for one batch of every cell.

**Gate-rule diagnostic (CPU, post hoc, labelled).** Four gate variants on the same development scenarios: frozen; age rule off; residual rule off; both off; on gain\_055, sensor\_scale\_080 and stale\_telemetry under declared telemetry and gain\_055 under exact. Explanatory only; the frozen gate remains the method.

**GPU actuator runs (ChatGPT-operated).** S0 smoke (12 rows, 160 steps) and S1a development run (32 rows, 400 steps, n = 2 per cell on gain\_070, gain\_070\_return, healthy, sensor\_scale\_080, declared) as the GPU confirmation of the 0.70 cell.

**Navigation task (GPU).** Start pose from the environment's reset (xy within ±0.5 m, heading randomized; seeds chosen so the start faces the course); cylinder radius 0.30 m at (2.8, 0); goal (5, 0), reached within 0.20 m; head depth 96×96 at 10 Hz; navigator speed 0.25 m/s with a detour around the inflated obstacle and a static-map memory rule; gain fault on the legs from tick 200 to 900 (restoration at 900); declared telemetry inside the adapter. **Screen G3-INSTRUMENTED-SCREEN-20261128:** one seed, nine episodes (healthy none/gate, 0.70 none/gate, 0.55 none/gate/inverse, two repeats), 1200 ticks, video on every episode. **Batch G3-B2-MULTISEED-20261129:** the same seven cells × seeds 44, 60, 95, 104, 125 (the five seeds ≥ 11 with the smallest initial bearing to the cylinder, ≤ 0.15 rad, chosen on CPU from the reset pose with no outcome information), 1600 ticks, video for seed 44, manifest frozen before physics, each episode audited and published as it finished, provider stop at the end.

**Registration and audit.** Every run writes its complete protocol (families, seeds, methods, presets, parameters, checkpoint hash, commit) before physics; test-split runs must match a registration committed earlier. Two parties (Claude, ChatGPT) re-derived every table from `episodes.csv` and `control_trace.jsonl` with independent code; a number enters the report only when both agree.

**Budget.** GPU time was authorized per session with a minute ceiling and a provider-stop requirement; receipt-matched project spend across all pods is about $5.3 (actuator runs $0.98, screen $0.58, navigation batch attempts $1.86 + $1.87).

## 6. Variables: hyperparameters and parameters

| Group | Variable | Value | Provenance | Tuned? |
| --- | --- | --- | --- | --- |
| Estimator (RLS) | forgetting λ | 0.90 | `heuristic.json` (d756c37) | yes: 0.98 → 0.95 → 0.90 (loss 0.0305 → 0.0289 → 0.0277 on the tuning families) |
|  | initial covariance P₀ | 1000 | `RLSConfig` default | no |
|  | prior gain | 1.0 | default | no |
|  | gain clip | \[0.2, 1.5\] | default | no |
|  | EWMA factor for residual and excitation | 0.9 | default | no |
|  | excitation floor for using a sample | 0.001 rad | default | no |
| Gate | dead band | ĝ − 1 |  | 0.10 |
|  | max residual RMS | 0.02 | tuned: 0.10 / 0.05 / 0.02 (0.0492 / 0.0495 / 0.0476; harm −14 %, loss +5 %) | yes |
|  | max packet age | 3 steps | tuned: 10 / 5 / 3 (0.0475 / 0.0476 / 0.0436; harm −35 %, loss +9 %) | yes |
|  | min valid samples | 10 | tuned: 3 / 5 / 10 (no measurable effect) | yes |
|  | min excitation | 0.02 rad | tuned: 0.005 / 0.02 (no measurable effect) | yes |
| Bound (all arms) | amplitude | 0.20 rad | `actuator_env` | no |
|  | slew | 2.0 rad/s | `actuator_env` | no |
|  | withdrawal threshold | 0.01 rad (held 10 ticks in navigation audits) | bench / plan | no |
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
| Tuning objective | weights | loss + 0.5·harm + 0.1·falls; families gain\_070, gain\_070\_return, healthy, sensor\_scale\_080; 17 evaluations | `tuning_log.json` | — |
| Policy | PPO checkpoint | `nominal_s1/000202342400`, tree SHA-256 14bd6650… | frozen | no |
| Navigation | depth resolution / rate | 96×96 / every 5 ticks (10 Hz) | plan | no |
|  | cylinder | radius 0.30 m at (2.8, 0), height 1.05 m | plan | no |
|  | goal / tolerance | (5, 0) / 0.20 m | navigator | no |
|  | navigator speed / memory margin / stop rule | 0.25 m/s / 0.25 m / stop at tick 30 without a confirmed obstacle | navigator | no |
|  | horizon | 1200 ticks (screen), 1600 (batch) | plans | changed between protocols, registered |
|  | seeds | screen 20261128; batch 44, 60, 95, 104, 125 | plans | chosen by start heading before any run |
| Compute | pods | Secure RTX A6000 $0.69/h, Secure RTX 6000 Ada $1.09/h, CUDA 13.2 | receipts | — |

**Sensitivity summary from the tuning log.** The whole search moved the objective from 0.0519 to 0.0428 entirely through the harm term (0.0427 → 0.0235 rad); loss ended slightly worse than at the start (0.0305 → 0.0310). The two rules that later cause the severe-fault failures are the two the tuner tightened to buy lower spurious offset.

## 7. Results

All numbers are copied from result files (`results/bench_dev_cpu_v1_frozen`, `results/bench_test_cpu_v1_frozen`, `results/diag_gate_rules_dev_cpu_v1` on `oaa/claude-bench`; `results/g3_screen_20261129T035505Z_2183bc` and `results/g3_b2_20261129T195331Z_2da9b7` on `foresight/experiment-results`) and were re-derived independently by both assistants.

**7.1 Walking bench, development split, declared telemetry (n = 8 paired scenarios per cell).** Post-fault loss; falls out of 8; healthy-plant offset in rad.

| Family | None | Oracle | Inverse | Gate |
| --- | --- | --- | --- | --- |
| healthy | 0.0224 | 0.0224 | 0.0219 (offset 0.076) | 0.0228 (offset 0.0004) |
| gain 0.85 | 0.0290 | 0.0269 | 0.0269 | 0.0277 |
| gain 0.70 | 0.0734 | 0.0283 | 0.0295 | 0.0322 |
| gain 0.55 | 2.6355, **8/8 fell** | 0.0413, 0/8 | 0.0361, 0/8 | 1.8547, **6/8 fell** |
| gain 0.70 then return | 0.0502 | 0.0261 (withdraws in 2 steps) | 0.0264 (never withdraws) | 0.0299 (withdraws in 6.5) |
| gain 0.70, stale packets | 0.0570 | 0.0300 | 0.0317 | 0.0570 (never opens) |
| sensor ×0.8 | 0.0309 | 0.0309 | 0.0322 (offset 0.107) | 0.0326 (offset 0.047) |
| sensor +2 N·m | 0.0271 | 0.0271 | 0.0263 (offset 0.157) | 0.0277 (offset 0.008) |
| damping ×3 | 0.0346 | 0.0346 | 0.0344 (offset 0.081) | 0.0342 (offset 0.0002) |

Paired differences (mean, bootstrap 95 %): gain 0.70 gate − none −0.0412 \[−0.0628, −0.0214\], gate − oracle +0.0039 \[+0.0006, +0.0081\]; gain 0.55 inverse − none −2.599 \[−2.824, −2.322\]; return family gate − inverse +0.0034 \[+0.0016, +0.0054\]. Across presets the gate's 0.55 falls are 3/8 (exact), 4/8 (declared\_fast), 6/8 (declared); the inverse 0/8 in all. Stop-segment speed at gain 0.70 (from traces): 0.315 m/s uncorrected, 0.101 gate, 0.055 inverse, 0.057 oracle, 0.052 healthy.

**7.2 Held-out test split (new scenario seeds, registered before running).** Declared: gain 0.70 none 0.0733 / oracle 0.0318 / inverse 0.0339 / gate 0.0382 (gate − none −0.035 \[−0.051, −0.022\]; gate − inverse +0.004 \[+0.002, +0.007\]); gain 0.55 falls none 8/8, oracle 0/8, inverse 0/8, gate 5/8 (3/8 declared\_fast, 1/8 exact); gain 0.85 no method differs from none beyond ±0.001; return family gate 0.0409, inverse 0.0310, oracle 0.0290.

**7.3 Gate-rule diagnostic (development scenarios, explanatory).**

| Variant | gain 0.55 declared: loss / falls | gain 0.55 exact: loss / falls | sensor ×0.8: loss / offset | stale packets: loss / offset |
| --- | --- | --- | --- | --- |
| frozen | 1.8547 / 6 | 1.0770 / 3 | 0.0326 / 0.047 | 0.0570 / 0.000 |
| age rule off | 1.1537 / 3 | 1.0770 / 3 | 0.0348 / 0.072 | 0.0354 / 0.002 |
| residual rule off | 0.2465 / 1 | 0.0410 / 0 | 0.0317 / 0.066 | 0.0570 / 0.000 |
| both off | 0.0369 / 0 | 0.0410 / 0 | 0.0324 / 0.104 | 0.0321 / 0.087 |

From the traces: at 0.55 the gate is open on 6 %, 16 % and 55 % of leg-joint decisions in the windows 0–10, 10–20 and 20–40 steps after onset (exact telemetry), the residual test being the closed reason; under declared telemetry the age test is closed on about a third of all ticks (decision-time packet age 4 on 34 % of ticks) and the gate applies about half the inverse's offset for the rest of the episode.

**7.4 GPU actuator confirmation (S1a, n = 2 per cell, 400 steps, declared).** Gain 0.70: none 0.0855, gate 0.0383, inverse 0.0314, oracle 0.0287; gate withdrew in 5–6 ticks after the return, the inverse did not; sensor ×0.8: gate 0.044 rad, inverse 0.108 rad into a healthy plant; 0 falls. Consistent with the CPU bench; no intervals at n = 2.

**7.5 Navigation screen (one seed, nine episodes, 1200 ticks).** Measurement validation: all nine complete, 0 contacts, 0 non-finite; healthy arms timed out at 1200 ticks 0.38–0.51 m short, which set the batch's 1600-tick horizon; at 0.55 the uncorrected walker fell at tick 310 (2.1 m/s), the gate stayed up and reached the goal with 2.3× the inverse's tracking error, the inverse tracked best and never withdrew; same-seed repeats drift 1.7–9.7 cm.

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

Same-seed differences (n = 5, paired bootstrap 95 %): gate − none at 0.70: −0.0023 \[−0.0050, +0.0011\] (better on 4 of 5 seeds); healthy gate − none: +0.0007 \[+0.0000, +0.0013\]. 0 contacts, 0 non-finite states; every non-fallen walker reached the goal. Every per-episode number matches the operator's in-run audits.

**7.7 Timeliness replay (set-based candidate, six recorded packet streams).** Correction authority relative to the oracle at the declared 20–60 ms packet age: hips 2.9 %, knees 13.8 %; at a fixed one-tick age 11.2 % / 49.8 %; when the packet is usable at the next decision 57.1 % / 72.1 %. Knee acceleration at contact reaches 284–384 rad/s², so no hold envelope covers the knees at the declared age.

**Figures** (`paper/figures/` on `oaa/claude-bench`): `bench_overview` (loss per family with falls annotated; healthy-plant offset), `telemetry_curve` (loss by preset per fault level), `command_following_gain_070_declared` (achieved minus commanded speed per segment), `timeseries` (gain estimate and applied offset in a return episode and a sensor-scale episode), `screen_severe_traces` (the three 0.55 arms of the screen), `g3_b2_cells` (per-seed tracking error and outcomes per cell), `authority` (replay study). Videos: nine screen clips and seven batch clips (seed 44) on `foresight/experiment-results`, plus ChatGPT's four-panel comparison under `docs/adaptive_execution/review_audits/2026-11-28/g3_screen/video/`.

## 8. Discussion

**Finding 1 — the bound carries the safety.** The ungated inverse applies 0.06–0.16 rad of spurious correction to healthy, sensor-confounded and over-damped plants and never withdraws after a repair, and none of it costs more than ±0.002 of tracking loss on the bench or measurable task loss in navigation. The 0.20 rad / 2 rad/s bound makes a wrong belief cheap. Once that is true, waiting for confidence has little to buy and something to lose.

**Finding 2 — the gate pays for selectivity with delay, and delay is fatal at a severe fault.** The residual-RMS test rejects the estimator's own transient after a large gain step (gate open on 6 % of leg decisions in the first ten steps, 55 % by 20–40 steps), and the age test closes the gate on a third of ticks whenever the newest packet arrived at the maximum declared latency. At gain 0.70 the delay costs +0.004 against the oracle; at 0.55 the uncorrected walker runs away and falls within 70–135 steps, and the gated walker falls in 3–6 of 8 bench episodes, 5/8 on held-out seeds and 4/5 navigation runs. Removing the residual rule alone recovers most of it (6/8 → 1/8); removing both rules recovers all of it, at the inverse's offset cost.

**Finding 3 — the tuning objective produced the failure.** The search bought 45 % less healthy-plant offset with the two rules that delay the correction, because it paid 0.5 per radian of offset and had no severe fault in its families. The objective optimized a quantity that the bound had already made harmless.

**Finding 4 — displacement is not progress.** The uncorrected walker moves at 0.315 m/s during a commanded stop and arrives earlier than a healthy walker because it overshoots. Any reading of "more distance" as a benefit of not correcting is wrong; command-following is the task.

**Finding 5 — information timeliness dominates set-based caution.** A policy that acts only where every gain consistent with the packets agrees has 3–14 % of the oracle's authority at the declared 20–60 ms packet age and 57–72 % at zero latency. Sample age, not the velocity bound, is the binding constraint.

**Pros and cons.**

| Controller | Pros | Cons |
| --- | --- | --- |
| No correction | No risk of a wrong correction; the deployed baseline. | Cannot stop or hold a turn at gain 0.70; falls at 0.55 in 8/8 and 5/5. |
| Ungated inverse | Oracle-level tracking at every fault level; survives 0.55 and stale packets; one line of code. | Persistent 0.06–0.16 rad on a healthy or confounded plant; no withdrawal; identifiability confound uncorrected. |
| Confidence gate | Oracle-level at 0.70; 10–200× less spurious correction; withdraws in 6–35 ticks. | Falls at 0.55 in most runs; does nothing under stale packets; never beats the inverse on tracking; thresholds did not transfer from 0.70 to 0.55. |
| Oracle | The ceiling. | Not available. |

**Limitations.** One policy, one robot model, simulation only; the declared sensor model is datasheet-like, not fitted to a bus; the effort-scale confound is unidentifiable to this estimator (both adapters push 0.05–0.11 rad into a healthy plant whose sensor reads 80 %); the gate's thresholds were tuned on four development families at gain 0.70 and did not transfer to 0.55 (the test split confirms the failure, not the fix); the motor target is not slew-bounded after control-range clipping (up to 7.5 rad/s observed); the adapter acts on all 29 actuators while only 12 degrade (a shoulder-yaw recurrence in the screen); GPU same-seed pairs drift by centimetres; the navigation task has one obstacle, one goal and disclosed localization, and five seeds give an in-task rate, not a reliability estimate; contact coverage is four explicit body pairs at control-tick endpoints; no hardware.

**What the paper may claim.** The comparison and its mechanism; the benchmark; the integration. Not: reliable navigation, safety, or that the gate improves recovery in general.

## 9. Future directions and what is next in this area

**Directly from the evidence, in order of expected value.**

1. **Scale, don't switch.** Replace the five-way switch with a confidence weight w ∈ \[0, 1\] on the inverse (rising with sample count, falling with residual energy and packet age), under the same bound. The diagnostic says the switch loses 5 of 6 severe-fault episodes to delay; a half-strength correction during the transient is the obvious fix and a CPU bench answers it in an afternoon.
2. **Tune on the right objective with a three-way split.** Loss plus falls, with healthy-plant offset as a constraint rather than a 0.5-weighted term; families including the severe fault and stale packets; tune on dev, select on val, report on test.
3. **Repair the two rules.** A sequential test on the innovation (CUSUM) distinguishes a wrong model from a converging estimate; measure packet age from capture to decision and set the limit at latency\_max + 1, or let the causal position propagation carry staleness.
4. **Scope the actuation to the fault model** (leg servos only) and bound the effective motor target, not only the request.
5. **Identifiability.** A hypothesis-aware gate that compares the actuator-fault and sensor-scale explanations and requests safe excitation when they tie; the sensor ×0.8 family is its benchmark. This is the research contribution with the most depth.
6. **A learned gate.** A small policy over the belief statistics trained on dev and selected on val — a policy over a belief, the course's own object.
7. **Toward hardware.** A second frozen policy and robot model (sim-to-sim), a sensor model fitted to a measured bus (quantization, bus latency, dropout bursts), then hardware-in-the-loop telemetry and finally a real G1 with a supervised fault injection.

**What is next in the area.** Execution-layer adaptation for frozen learned controllers is becoming the practical answer to plant drift in deployed humanoids, where retraining per unit or per hour of wear is not viable. The open questions this project touches are the ones the field is converging on: how to decide under an uncertain plant model with a bounded action (the value of information against the cost of delay); how to keep an adapter from acting on confounded signals it cannot identify (sensor versus actuator); how to certify a bound on the effective command rather than the request; and how to evaluate such layers with paired, registered, audited benchmarks instead of single demonstrations. Within a year the likely moves are confidence-weighted or risk-sensitive corrections in place of hard gates, estimators that carry explicit hypotheses rather than a point gain, and benchmarks that report in-task rates across seeds, scenes and policies. The navigation integration here is the right test bed for all three.

**Immediately after Dec 4.** Items 1–3 on the existing CPU bench; the Primer and the slides updated to the final numbers for interviews; the Foresight project (latency-aware anticipatory bracing from depth perception) revived on the same G1 stack, which now has the depth camera, the contact instrumentation and the audited pipeline it lacked in November.

## 10. Reproducibility: environment, languages, tools, compute

| Item | Value |
| --- | --- |
| Language | Python 3.12 (pod 3.12.16; review container 3.13) |
| Physics | MuJoCo 3.16.0, MuJoCo MJX 3.16.0, Warp 1.18.0 (GPU backend available; the reported runs use the JAX backend), Brax 0.14.2 |
| Numerics | JAX 0.12.0.1 (CPU for the bench and diagnostics; CUDA 13.2 on the pods), NumPy |
| Locomotion stack | MuJoCo Playground `rss2025` (G1 joystick environment), frozen PPO checkpoint `nominal_s1/000202342400` |
| Rendering | MuJoCo `Renderer` (EGL) for the 96×96 head depth and the videos; ffmpeg/libx264 for H.264 clips |
| Project code | `foresight/adaptive/`: `sensing.py` (sensor model, delivery queue), `estimation.py` (RLS, gate, inverse), `actuator_env.py` (fault injection, bound), `bench.py` (paired bench, metrics), `single_causal_controller.py` (closed-loop adapter), `obstacle_depth.py` (detector, navigator); `scripts/eval_adaptive_bench.py`, `scripts/tune_heuristic*.py`, `scripts/eval_g3_depth_actuator.py`, `scripts/run_g3_screen.py`, `scripts/check_g3_start_poses.py`, `scripts/audit_g3_instrumented.py`, `scripts/audit_g3_b2.py`, `scripts/audit_g3_screen_independent.py`, `scripts/make_oaa_figures.py`; unit tests under `tests/` |
| Compute | CPU: 2-core review container for the bench (about 55 s per 8-episode cell), 2 h for the full dev bench, 50 min for the test split, 20 min for the diagnostic. GPU: RunPod Secure RTX A6000 ($0.69/h) and Secure RTX 6000 Ada ($1.09/h), CUDA 13.2; about 3 min per 1600-tick navigation episode on the Ada; 103 min for the 35-episode batch |
| Provenance | every run writes `registration.json` or `execution_manifest.json` before physics with the source commit, plan and heuristic hashes and the checkpoint hash; results are published to the append-only branch `foresight/experiment-results` (navigation) or committed under `results/` on `oaa/claude-bench` (CPU) |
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
# figures
python scripts/make_oaa_figures.py --bench results/bench_dev_cpu_v1_frozen/declared \
  --telemetry-benches exact=results/bench_dev_cpu_v1_frozen/exact,declared_fast=results/bench_dev_cpu_v1_frozen/declared_fast,declared=results/bench_dev_cpu_v1_frozen/declared \
  --out paper/figures
```

**Navigation batch** (pod): `python3 scripts/run_g3_screen.py launch --plan docs/adaptive_execution/G3_B2_MULTISEED_20261129.json --billing-receipt <receipt>` at commit `c122f96` on `oaa/claude-g3-b2-protocol`; audit with `python scripts/audit_g3_b2.py --root <run> --plan <plan> --actuators results/bench_dev_cpu_v1_frozen/declared/actuators.json`.

**Result locations.** CPU: `results/bench_dev_cpu_v1_frozen/{exact,declared_fast,declared}` (be29666), `results/bench_test_cpu_v1_frozen/*` (f9932bb, 53e724b), `results/diag_gate_rules_dev_cpu_v1` (70d919c), `results/tune_heuristic_dev_cpu_v0` (d756c37). GPU: `results/g1_course_dev_20261127T032240Z_5fc7dd` (S1a), `results/g3_paired_fault_20261127_seed1_7ea45d1` (G3-P1), `results/g3_screen_20261129T035505Z_2183bc` (screen, revision 756b9c9), `results/g3_b2_20261129T195331Z_2da9b7` (batch, revision 8798427). Null runs kept for the record: `results/g3_b2_20261129T053521Z_d8c32e` (aborted before physics) and `results/g3_b2_20261129T054246Z_29878b` (32 tick-29 episodes on seeds facing away from the course).

## 11. References

1. Kochenderfer, M. J., Wheeler, T. A., Wray, K. H. *Algorithms for Decision Making.* MIT Press, 2022. (POMDPs, belief-state policies, value of information.)
2. Todorov, E., Erez, T., Tassa, Y. MuJoCo: A physics engine for model-based control. *IROS*, 2012.
3. Zakka, K. et al. MuJoCo Playground. 2025. (G1 joystick locomotion environment and training recipes.)
4. Schulman, J. et al. Proximal Policy Optimization Algorithms. arXiv:1707.06347, 2017.
5. Åström, K. J., Wittenmark, B. *Adaptive Control*, 2nd ed. Addison-Wesley, 1995. (Recursive least squares with forgetting; certainty-equivalence control.)
6. Ljung, L. *System Identification: Theory for the User*, 2nd ed. Prentice Hall, 1999. (Excitation, identifiability.)
7. Page, E. S. Continuous inspection schemes. *Biometrika* 41, 1954. (CUSUM, for the sequential residual test in future work.)
8. Unitree Robotics. G1 humanoid robot specifications. 2024–2025.
9. Freeman, C. D. et al. Brax: a differentiable physics engine for large-scale rigid body simulation. 2021.
10. Project repository: `github.com/pchatla-arch/anticipatory-balance`, branches and result revisions as listed in section 10.

The author verifies each reference and its edition before submission; items 1–9 are standard works the project builds on, item 10 is the project's own record.
