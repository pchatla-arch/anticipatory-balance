# Final design for review: execution layer for a frozen humanoid walker under actuator uncertainty

**Status: for review by Prasuna Chatla and ChatGPT (Dec 6 2026). Not frozen until Prasuna signs off.**
Every number below is copied from `paper/aa228_final/tables/negative.tex` and `tables/heldout.tex`, which
`scripts/make_negative_tables.py` and `scripts/make_heldout_table.py` generate from
`results/gpu_confirm_n64_20261206T065439Z/` (registered held-out split, seed 14000, n = 64 paired episodes per cell,
declared telemetry). Reviewers: please re-derive them from that directory.

## 1. One-paragraph statement

A PPO walking policy for the Unitree G1 is trained once and frozen. Between the policy and the motors sits an
execution layer that runs every 20 ms. It reads late, noisy, lossy telemetry, keeps a per-servo belief over the
hidden servo gain, and adds a bounded offset to the policy's joint targets. The weight on that offset is chosen
each tick either by the plain inverse (full weight on the RLS estimate) or by imagining the next five ticks
under each candidate weight; which of the two is the default is open decision 1 below. Nothing else in the
stack changes.

## 2. Block diagram (whiteboard version)

![architecture with clock rates](../../paper/video/architecture_rates.png)

```
 depth 10 Hz -> navigator 50 Hz -> [ PPO policy 50 Hz, FROZEN ] --r--> (+) --u--> servos + G1 body (physics 500 Hz)
                                              ^                         ^                 |   ^
                                              | proprioception          | delta           |   : hidden gain g
                                              +-------------------------|-----------------+   :
                                                                        |                 v
                              [ bound ] <- [ decide weight ] <- [ belief: world model ] <- telemetry
                              0.20 rad      5-tick imagined      GRU 64, latent 16,        1-3 ticks late,
                              2 rad/s       rollouts             one model shared by       2% lost, noisy
                                                                 the 12 leg servos
                              \_______________ execution layer, every 20 ms ______________/
```

| Block | Rate | Frozen or adaptive | What it holds |
|---|---|---|---|
| Depth detector, navigator | 10 Hz / 50 Hz | fixed code | obstacle estimate, velocity command |
| PPO walking policy | 50 Hz | **frozen** (trained once, 2 x 10^8 steps) | 103 inputs, 29 joint targets, MLP 512-256-128 |
| Belief (world model) | 50 Hz | weights fixed after offline training; **state adapts online** | per-servo gain estimate and its uncertainty |
| Decide the weight | 50 Hz | **adapts online** | one of five weights per tick |
| Bound | 50 Hz | fixed limits | clip to 0.20 rad, slew 2 rad/s |
| Servos + body | 500 Hz physics | the plant; its gain is what changes | hidden gain g on 12 leg servos |

## 3. The four equations

**Plant (what the fault is).**

$$\tau_j \approx g_j\,K_{p,j}\,(u_j - q_j) + \tau^{\text{other}}_j$$

How to read it: the torque a servo produces is its stiffness times the gap between the commanded and actual joint
angle, scaled by a hidden gain g. Healthy is g = 1. At g = 0.55 the same command produces 55% of the torque.

**Belief (what the layer knows).** A recurrent state-space model per servo:

$$h_t=\mathrm{GRU}(h_{t-1},[z_{t-1},a_{t-1},x_t]),\qquad (\hat g_t,\hat\sigma_t)=\mathrm{head}(h_t,z_t)$$

How to read it: each tick the model folds the newest telemetry packet x and the last command a into its memory h,
and reads out a gain estimate with an uncertainty. When no packet arrives it runs on its own prediction.

**Correction and bound (what the layer does).**

$$\Delta u_t = w_t\Bigl(\frac{1}{\hat g_t}-1\Bigr)(r_t-\hat q_t),\qquad \delta_t=\mathrm{slew}_{2\,\text{rad/s}}\bigl(\mathrm{clip}_{\pm 0.20}(\Delta u_t)\bigr),\qquad u_t=r_t+\delta_t$$

How to read it: if the servo is at 55% strength, ask for 1/0.55 times the gap so the torque comes out as the
policy intended. w between 0 and 1 says how much of that to apply. The clip and slew are hard limits that hold
whatever the belief says.

**Decision rule (how w is chosen).** For each w in {0, 0.25, 0.5, 0.75, 1}:

$$c(w)=\sum_{k=1}^{5}\bigl(r_t-\hat q_{t+k}(w)\bigr)^2+0.01\,\delta_t(w)^2,\qquad w_t=\arg\min_w c(w)$$

How to read it: roll the model forward five ticks with each candidate correction held, score the predicted
tracking error plus a small cost on the correction itself, and take the best. The rule asks "what will the servo
do if I apply this", not "am I sure about the gain".

## 4. Why this rule, against the alternatives (held-out, n = 64)

| Rule | Falls, gain 0.55 | Loss, gain 0.55 | Falls, stale telemetry | Loss, stale | Unneeded offset on a healthy robot (rad) |
|---|---|---|---|---|---|
| No correction | 64/64 | 2.647 | 0/64 | 0.107 | 0.0000 |
| Confidence gate | 54/64 | 2.167 | 0/64 | 0.107 | 0.0005 |
| Weight by uncertainty | 50/64 | 1.702 | 0/64 | 0.083 | 0.0005 |
| RLS inverse, ungated | 0/64 | 0.042 | 0/64 | 0.037 | 0.0778 |
| Cautious law | 0/64 | 0.045 | **2/64** | 0.132 | 0.0133 |
| Imagined outcome | 0/64 | 0.055 | 0/64 | 0.054 | 0.0139 |
| Oracle (true gain) | 0/64 | 0.036 | 0/64 | 0.030 | 0.0000 |

Each alternative in a few lines:

- **Confidence gate.** Correct only after five tests pass (sample count, packet age, residual, excitation, dead band). Quiet on a healthy robot. Fails because the tests take longer to pass than the walker takes to fall.
- **Weight by uncertainty.** w = exp(-sigma^2/sigma_0^2). The natural use of a learned uncertainty. Fails the same way: uncertainty is highest just after the fault, so the weight is smallest when the correction is needed.
- **RLS inverse, ungated.** w = 1 on the classical point estimate. Best tracking in every faulted cell and no learned model. Cost: it also "corrects" a healthy robot, 0.078 rad on average, and 0.108 rad when the effort sensor is mis-scaled.
- **Cautious law.** m* = mu/(mu^2 + sigma^2), the classical minimizer of expected squared gain error; no tuned constant. Matches the chosen rule on fresh telemetry. Fails on stale telemetry (worse than no correction, 2 falls) because its variance does not know how old the data is.
- **Imagined outcome.** No falls in either column, about a sixth of the ungated inverse's unneeded offset. Cost: tracking 0.055 against 0.042, a learned model to maintain, five rollouts per servo per tick.

## 5. Pros and cons of the imagined-outcome variant

| For | Against |
|---|---|
| No retraining when the fault family changes; the policy is untouched when the offset is zero | One more model to train, version and monitor |
| No falls at a 45% gain loss or under stale telemetry on the held-out split | The plain RLS inverse tracks better (0.042 vs 0.055) and needs no model |
| Unneeded offset on a healthy robot 0.014 rad vs 0.078 for the ungated inverse | Pays 0.073 rad when the effort sensor is mis-scaled; that fault is not identifiable from this telemetry by any rule |
| Belief, weight and bound are inspectable signals | Scalar gain faults only; per-servo model, no cross-joint coupling |
| Hard bound holds regardless of the belief | One robot, one walker family, one world-model seed (seeds 1-3 training now), simulation only |
| | Rollout cost not profiled against a real-time budget |

## 6. Open decisions for the reviewers

1. **Default rule.** Imagined outcome or the ungated RLS inverse with the bound? Paired difference in post-fault loss, rollout minus inverse: +0.013 [+0.009, +0.017] at the severe fault and +0.017 [+0.013, +0.021] under stale telemetry (95 % paired bootstrap, `scripts/make_ci_table.py`); the rollout saves 0.064 rad of unneeded offset on a healthy plant, which has no measurable task-loss cost on this walker. Prasuna asked Claude and ChatGPT to settle this. Claude's position (PR #48, Dec 6): default to the bounded RLS inverse and report imagined outcome as the low-intrusion variant. ChatGPT's review of the same day reaches the same reading of the evidence. The revised paper no longer argues that reasoning forward is what prevents the fall.
2. **Is the cautious law reported as a failed alternative or dropped?** It is currently reported, because its stale-telemetry failure is informative.
3. **Claim boundary.** The paper claims the ordering of decision rules and its mechanism, not a new architecture: frozen policy + online gain estimate + inverse compensation all have 2025-2026 precedents.

## 7. Proposed appendix additions (not yet in the paper)

These are appendix-only additions; none changes the 6-page body.

| # | Addition | Why a reviewer will ask | Cost |
|---|---|---|---|
| 1 | **Real-time budget of the execution layer**: measured time per tick for the belief step and the 5 x 5 rollouts on 12 servos, on one CPU core | "Does this fit in a 20 ms control period on the robot's compute?" It is the one cost the paper says it did not measure | about an hour, CPU only |
| 2 | **What changes on hardware**: torque-speed limits, current-loop lag, friction, temperature drift, real telemetry rates and quantization; which of these the gain model absorbs and which it cannot | Sim-to-real is the first question for any simulation-only result | writing only, 1 page |
| 3 | **Where this sits next to whole-body control**: position-PD targets vs torque control, how the offset would interact with an MPC or WBC layer, why the bound is on targets | The paper should place itself in the whole-body control stack | writing only, half a page |
| 4 | **Failure analysis as a safety case**: what the 0.20 rad bound does and does not guarantee, worst-case offset if the belief is wrong, what a monitor would watch | "What happens when your estimator is wrong?" | writing plus numbers already in the result files |
| 5 | **Whiteboard Q&A appendix**: 15-20 likely questions with short answers and the equation or table each points to (PPO details, why RSSM and not a plain GRU, why uncertainty is the wrong signal, why DECIDE failed) | Lets a reader check understanding from one document | writing only, 2 pages |
| 6 | **Confidence intervals** on the held-out table (paired bootstrap over the 64 episodes) | The first row of the conference checklist | about an hour, from files |

Already covered and worth knowing where: PPO training and randomization (Appendix on the walking policy), learned
estimators vs RLS, the world model and its calibration, fault-randomized fine-tuning and the history walker
(policy adaptation), the two negative results Foresight and DECIDE with the reason each failed (Appendix L).
Not covered and not cheap: imitation learning / teacher-student distillation (specified, never run) and anything
on real hardware.
