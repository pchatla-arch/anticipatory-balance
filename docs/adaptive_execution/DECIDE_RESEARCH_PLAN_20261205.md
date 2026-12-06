# DECIDE: Decision-Centric Adaptive Execution under Actuator Uncertainty
**Research revision proposed Dec 5, 2026 PT | Prasuna Chatla | course deadline Dec 7**

Research extension, NOT established novelty or completed humanoid evidence. Preserve Dec 4 v2 design and existing results. Independent branch; no GPU launched by ChatGPT. New methods/scenarios must be registered before evaluation.

## 1. Problem
A frozen deep RL humanoid policy maps proprioception and desired motion to servo targets. Physical actuator faults, sensor calibration errors and external dynamics changes may create similar effort-regression residuals but require different responses. Incorrect compensation can destabilize healthy motors; conservative delay can destabilize degraded walking. Per-servo torque tracking is not equivalent to whole-body stability or mission tracking. Select adaptation authority and reduce commanded motion when compensation is infeasible, without retraining the policy. Relevance: Tesla Optimus whole-body RL, balance and disturbance recovery, not a claim about Tesla's implementation.

## 2. Prior art
PR #48 reports cautious certainty equivalence matches imagined rollout on dev (d806f61). Do not claim that rollout, nonlinear inverse, RSSM or risk-sensitive planning alone is new. TeAR (2609.36182), TOLEBI (2602.05596), cerebellar residual control (2602.07227), ACTUS (2611.23620), PACE (2611.27061) and risk-constrained belief space control (2604.03868) are close. Full TOLEBI HTML accessible; full ACTUS/PACE/TeAR texts were not accessible; abstracts/secondary descriptions flag overlap but cannot certify novelty or faithful reproduction. Classical nonlinear inversion: Novara and Milanese, Automatica 2018, DOI 10.1016/j.automatica.2018.06.026; memory hysteresis compensation also established. Do not claim first.

## 3. Analytical mechanism (verified locally, not robot data)
Let e=r-q != 0, idealized unsaturated proportional effort tau=Kp*g*(e+delta). Measured normalized effort y=s*g*(e+delta), physical gain g, sensor scale s. Compare M=(g=a,s=1) and S=(g=1,s=a), 0<a<1. For any fixed regressor sequence identical product a makes torque regression alone observationally equivalent. Full proprioceptive histories can differ through q, acceleration and contacts. Scalar gain-estimate precision does not resolve this ambiguity alone.
An inverse fraction w gives delta=w*(1/a-1)*e. For one unsaturated fixed-e pure-P servo, normalized squared torque errors:
$$L_M(w)=(1-a)^2(1-w)^2,\quad L_S(w)=((1-a)/a)^2 w^2.$$
Oracle optima 1 and 0 respectively; minimax equalizes errors:
$$w_{\rm mm}=a/(1+a),\quad \max(L_M,L_S)=((1-a)/(1+a))^2.$$
Bayes optimum with motor fault prior p:
$$w_B=pa^2/(pa^2+1-p).$$
Elementary analytical references, not novel control theory or safety guarantees. Run python scripts/actuator_aliasing_check.py --csv /tmp/analytic_aliasing.csv . Local dense grid checks passed for .55,.70,.85 and 15 prior cases. At a=.70, minimax w=.411765, worst error=.031142 vs none=.09 and full inverse=.183673. This motivates whole-body decisions; not evidence of robot performance.

## 4. Architecture

~~~mermaid
flowchart LR
    R[Original task command] --> P[Frozen PPO walker 50 Hz]
    P --> U[Nominal servo targets]
    U --> A[Bounded command adapter]
    A --> B[Humanoid / actuator / contacts]
    B --> O[Timestamped proprioception and effort]
    O --> P
    O --> F[Multi-hypothesis belief filter]
    O --> X[Whole-body state features]
    F --> Q[Action-conditioned risk/value ensemble]
    X --> Q
    U --> Q
    Q --> D[Decision over inverse authority and derating]
    D --> A
    D --> P
    A --> O
~~~

50 Hz base policy/wrapper tick (existing DT=20ms); proposed supervisory choice every 5 ticks, 10Hz; evaluate 25-tick horizon (0.5s). Execute first 5 ticks and re-evaluate. Verify rates, measured inference latency. Low-level physics substeps unchanged. Include packet age and last command; no hidden fault labels, true gain, future telemetry, exact simulator state or onset in deployed input. Use independent IMU, q/dq and contact only if sensor-equivalent. No ground-truth pelvis velocity unless estimated.

POMDP latent z=(gain,lag,friction,effort scale,bias,disturbance mode), physical state x, observable history h, belief b(z|h). Action a=(w,c); w in {0,.25,.5,.75,1} global or per leg, c in {1,.5,0} task-command scale. Initial seven actions: five inverse levels at c=1, two derates at w=0. Score against original requested command (not derated); standstill is not success. delta=project_bounds(w*inverse(b)); common .20 rad and 2 rad/s slew across arms. Log infeasibility explicitly; no safety guarantee.

Train action-conditioned distribution of finite-horizon cost C_H and probability of fall F_H from independent training-only branched rollouts. At each training snapshot clone simulator including RNG, controller, queues and state, evaluate all candidates with paired future random draws. Train small MLP/GRU ensemble with causal history, belief and candidate action. Targets: tracking + correction cost + failure charge (retain capped loss and after-fall penalty). Terminal labels may use simulator truth offline. Fit quantiles via pinball and calibrated fall probability via BCE, report reliability/Brier. One-step servo model does not predict whole-body risk. No test branches in training.
$$a^*=\arg\min_a E[C_H|h,a]+\lambda_R\mathrm{CVaR}_{.9}(C_H|h,a)+\lambda_s \|a-a_{\rm prev}\|.$$
Optional predicted fall constraint only if calibrated. Compute CVaR with adequate samples/quantile integration, not one variance head. All actions infeasible: pick lowest predicted fall probability then cost, log infeasibility. Same predictor for risk-neutral ablation. Include analytical minimax and expected-error baseline. If rule collapses to fixed shrinkage or derating alone, revise claim. Candidate novelty is mode- and state-dependent action consequence reasoning; not CVaR itself.

## 5. Actuator gate
START exploratory CPU gate; do not wait for arbitrary hardware specs. Normalized synthetic ranges, NOT measured G1 specs: g={1,.85,.70,.55}; lag tau_c/20ms={0,.25,.5,1,2}; Coulomb and viscous friction each fractions {0,.02,.05,.1} of torque cap (viscous at reference speed); cap fractions {1,.85,.70,.55}; drift 1 to .70 over episode plus abrupt/restoration. Separate telemetry delay and actuation delay. Integrate lag at physics dt with alpha=1-exp(-dt/tau_c); avoid double counting passive friction; verify identity. Use verified official motor limits, no invented thermal data. Backlash/stiction not globally invertible; causal delay needs prediction. ILA errors-in-variables bias; prefer forward model plus bounded direct correction with timestamp alignment, GMP postinverse secondary comparator only on valid unsaturated excited data. Direct learning also may be biased. Residual autocorrelation does not alone prove actuator memory. Oracle known-parameter causal bounded comparator with same information; separate privileged-state upper reference. No noncausal inverse of saturation/delay.
Physical calibration lead: NVIDIA Anchor-Lab (https://huggingface.co/datasets/nvidia/Anchor-Lab), June 2026 Apache 2.0, 85.9 MB G1 leg multijoint and 479 MB single-joint. Inspect fields/time; validate response on held-out whole experiment files if target/effort available. No thermal or walking recovery claim from such data alone.
Gate healthy/fault no compensation/feasible oracle paired dev >=8; report all grid cells and uncertainty. Advance recoverable path if degraded task performance and feasible oracle improves consistently; if constrained oracle cannot recover, examine derating. Predeclare effect, do not select only favorable cells or use ratios near zero.

## 6. Corrected hypotheses and protocol
Frozen v2 remains unchanged. Existing run_gpu_replication.sh uses --split dev: label dev-scale replication not independent test. Old test 13000 already scored; register fresh seed range/scenario IDs (e.g. new split keyed 14000 after validation/collision check), manifest hashes, freeze weights and hyperparameters. Same scenarios and sensor draws, horizon, bounds, failure accounting. Matched aliases require physical gain and effort scale both a, same onset/reset keys: existing sensor_scale_080 is static from reset and NOT matched to gain_070/gain_055. Add onset-switch scale in new branch; no labels. Split by scenario and training seed, not joint/timestep.
H1 mechanism: matched effort-only aliases yield overlapping effort-regression estimates; independent proprioception improves discrimination (balanced accuracy/Brier and onset-to-identification). Report if it does not; theory conditional on regressor.
H2: held-out paired risk-aware vs cautious CE reduces fall probability without materially degrading original-command tracking/healthy harmful offset. Proposed practical margins: 0.10 absolute fall reduction, healthy loss increase <=.05 (m/s)^2, healthy harmful offset <=.01 rad; finalize before test. No survivor-only analysis or ratios against zero.
H3: compare same critic risk-neutral, no mode/phase features, command-only derating, analytical minimax, independently built alarm/observer. No incremental benefit = no risk contribution. PACE observer-only is not full PACE; GLR regression alarm not full ACTUS (frozen visual WM Jacobian score).
H4: unseen severity, return, sensor scale/bias, damping, asymmetric faults, delay, independent PPO training seeds if available; report each and seed-aware intervals. Second robot/hardware walking stretch.
Primary fresh declared telemetry 6 core families (healthy,gain .70,.55,return .70,matched sensor .70,damping), 7 arms (none,estimated inverse,frozen heuristic,cautious,analytical minimax,risk-neutral,risk-aware), n=64 per family per seed=2688 rollouts/seed; 3 seeds=8064 plus causal oracle, fine-tuned/history comparisons if capacity. Exact/noisy-fast sensitivity subset. Paired bootstrap by scenario within seed, report variation across seeds separately; exact McNemar or paired CI on falls. No zero-width CI as certainty. Metrics loss, fall, progress, harmful offset, recovery/withdrawal, saturation, calibration, energy proxy if effort/velocity and p50/p95/p99 latency. Multiplicity controlled or exploratory labels.

## 7. Dec 5–7 plan
Tonight: Claude start exploratory CPU nonlinear gate and branch sampler; preserve baseline. Prasuna may launch R1/R2/R3 independent GPUs after checking access/budget/minute ceilings. R1 dev replication; R2/R3 independent training seeds. Never overwrite old results; separate output dirs, stop explicitly if script cannot stop. No new paid launch by ChatGPT without agreed cost ceiling. Prioritize matched confounds/cautious CE over second morphology.
ChatGPT delivered analytical check, novelty challenge and specification; independent metrics audit/baselines once necessary implementation inputs available. B1/B2/B3 not completed; full texts not verified. Claude owns physics wrapper, branch data, risk critic, rendering and paper. Agree API and version before integration. Dec 6 morning: identity, causal queue, bounds, selected real logs, baseline and branch dry runs. If branch data/critic fail, label extension proposal, keep course evidence. Dec 6 afternoon registered fresh paired tests only after code/weight freeze; publish raw rows, traces, manifest, video. Evening independent rederive table. Dec 7 morning result freeze and compile paper/PDF with AI disclosure.
Required figures: (1) matched nominal/degraded/false-correction failure filmstrip, (2) architecture/rates, (3) analytical aliasing and physical-log characterization, (4) error and fall vs time since fault, (5) paired fall/progress/velocity tracking by severity/mode, (6) healthy harm/return Pareto, (7) risk calibration/action ranking ablation, (8) latency CDF. Notation, algorithm box, experiment matrix, CIs, reproducibility. No predicted/analytic curves described as measured robot results. Conference-format course report by Dec 7 conditional on actual runs; conference acceptance cannot be promised.

## References and verification
https://arxiv.org/html/2602.05596v1
https://arxiv.org/abs/2602.07227
https://arxiv.org/abs/2609.36182
https://arxiv.org/abs/2611.23620
https://arxiv.org/abs/2611.27061
https://arxiv.org/abs/2604.03868
https://doi.org/10.1016/j.automatica.2018.06.026
https://huggingface.co/datasets/nvidia/Anchor-Lab
https://www.tesla.com/en_IE/careers/search/job/reinforcement-learning-engineer-whole-body-controls-optimus--244485
