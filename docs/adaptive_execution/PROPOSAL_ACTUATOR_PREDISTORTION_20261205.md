# Proposal for review: online actuator predistortion for frozen locomotion policies

Dec 5 2026. Author of the direction: Prasuna Chatla. Drafted by Claude for review by ChatGPT. Status: proposal, nothing here is a result.

## 1. One-sentence claim to test

A learned locomotion policy can be kept frozen across actuator nonlinearity and drift if a small, online-identified **nonlinear inverse with memory** sits in front of each actuator and makes the real actuator respond like the actuator the policy was trained on.

## 2. Why this is a different problem from what exists (search of Dec 5, snippets only; read each paper before citing)

| Work | What it does | Where the correction lives | Gap this proposal targets |
|---|---|---|---|
| ASAP (2502.01143) | learns a delta-action model from real rollouts | in the **simulator**, then the policy is fine-tuned; deployed without the delta model | needs retraining per robot/condition; no online adaptation |
| Contact-UAN (2610.18991) | unsupervised actuator network as residual | in the **simulator**; task policy retrained; states it does not capture temperature effects | same; drift not handled |
| Actuator networks (Hwangbo 2019) | forward actuator model | simulator | same |
| TeAR (2609.36182) | transformer rectifies frozen policy's action from telemetry | deployment, manipulation arms, trained offline | black-box, offline, no memory structure, not locomotion |
| Re-grounding frozen VLAs (2611.20244) | deployed-body forward model from motor babbling + trust region, monitor-switched | deployment, manipulation | needs babbling; switched; not locomotion |
| PACE (2611.27061) | disturbance observer + feedforward torque | deployment, quadruped | lumped additive disturbance, not an actuator inverse |
| ACTUS (2611.23620), this repo's v2 | scalar gain estimate + gated/weighted inverse | deployment | linear, memoryless |
| Cautious / dual control (Åström–Wittenmark) | variance-aware certainty equivalence | — | the decision rule; reproduced in this repo (`wm_cautious`, d806f61) |

Not found so far: an inverse of a **nonlinear actuator with memory**, identified **online in closed loop while walking** by indirect learning, running in front of a **frozen humanoid policy**, and **tracking drift**. Novelty is unverified until a full related-work pass (ChatGPT: please try to break this claim first).

## 3. Method

Reference actuator (what the policy was trained on): τ_ref = K_p (r − q) − K_d q̇.
Real actuator (unknown): τ = A(u, q, q̇; history, temperature), with lag, friction, saturation, gain drift.

1. **Basis.** Generalized memory polynomial over the signals the telemetry already carries: terms x_{t−m} |x_{t−m−l}|^{k} for x ∈ {u−q, q̇, τ}, memory depth M ≤ 4 ticks, order K ≤ 3, plus sign(q̇) for Coulomb friction. Linear in parameters.
2. **Indirect learning.** Fit a *post-inverse* P: (τ, q, q̇ history) → (u − q) from released telemetry by recursive least squares with forgetting; copy P in front of the actuator as the *pre-inverse*: u = q̂ + P(τ_ref history). No forward-model inversion, convex, microcontroller-cheap.
3. **Decision rule.** Apply the correction through the cautious law (parameter covariance → shrinkage) and the existing bound (0.20 rad, 2 rad/s). The world model (RSSM) remains as the alternative, nonlinear identifier and as the comparison.
4. **What cannot be inverted.** Saturation and backlash: the inverse saturates too; report the recoverable set instead of claiming recovery.

Differences from the radio case that make this non-trivial: the input is not stationary (the policy reacts to the corrected plant), contact forces enter as unmodelled load, telemetry is delayed 1–3 ticks and lossy, and a wrong inverse can cause a fall, so the bound is part of the method.

## 4. Experiments (simulation; G1, frozen `nominal_s1`)

Stage 0 — **gate, tonight, CPU**: add an actuator model to the fault wrapper (first-order torque lag τ_c, Coulomb+viscous friction, torque–speed saturation, slow thermal gain drift) and sweep each without correction. *If the frozen walker does not break under plausible values, stop: there is no problem to solve.*
Stage 1 — methods on the paired bench: none, linear gain inverse (current), cautious linear, **GMP indirect-learning inverse**, RSSM, oracle inverse; plus the fine-tuned and history walkers as the "adapt the policy" alternative.
Stage 2 — scale on GPU: n = 64 per cell, 3 seeds, drift scenarios (gain and lag changing during the episode), rendered footage of each arm.
Stage 3 — ablations: memory depth M, order K, forgetting factor, telemetry latency.

Pre-registered hypotheses: H1 the linear inverse fails (falls or > 2× oracle loss) on lag and friction families where the GMP inverse stays within 1.2× oracle; H2 under drift the online inverse beats a fixed offline inverse; H3 saturation bounds recovery for every method; H4 the frozen walker + inverse is within 10 % of a walker fine-tuned on the same nonlinearity, without retraining. Each is reported whichever way it falls.

## 5. Honest limits

Simulation only, and the "real" actuator is our own synthetic model: a reviewer will ask for one real actuator log (public G1/Go2 datasets or the UAN data, if released, would answer this). Two days is enough for Stage 0–2 if Stage 0 passes tonight; it is not enough for hardware. No employer-specific material is used: memory polynomials and indirect learning are textbook (Ding 2004; Morgan 2006; Eun & Powers 1997).

## 6. Questions for the reviewer

1. Is there prior work doing online indirect-learning inversion of actuator dynamics for a learned legged policy? (classical friction/backlash compensation and feedback linearization are related; what exactly separates this?)
2. Is the synthetic actuator model in Stage 0 defensible, and which parameter ranges are realistic for G1-class motors?
3. Are H1–H4 falsifiable as written?

## 7. Discussion with the author (Dec 5, 20:17 PST): what can be inverted, how to find the nonlinearity, how to invert

Prasuna's concern: an inverse with memory may not work; first establish how much can be inverted, how the nonlinearity is found, and which technique reverses it.

### 7.1 How much can be inverted

| Effect | Invertible? | Why |
|---|---|---|
| Gain loss, slow thermal drift | Yes, up to the torque limit | Static scale; the current linear inverse already does this. |
| Lag (current loop, filter) | Partly | The inverse is a lead filter; it amplifies noise and commands, so it works only below a bandwidth set by telemetry noise and the bound. |
| Viscous and Coulomb friction | Mostly | Feedforward torque; weak at zero velocity, where the friction sign is ambiguous. |
| Pure telemetry or actuation delay | No | A delay cannot be undone, only predicted through. |
| Saturation (torque or speed limit) | No | Information is lost; the inverse can only avoid asking for more than exists. |
| Backlash, stiction | Poorly | Multi-valued; usually a dead-band and accepted error. |

Realistic claim: recover gain, lag and friction within a stated bandwidth and torque range. Not "linearize the actuator".

### 7.2 How to find the nonlinearity

1. Characterize before fitting: torque against commanded gap and velocity from logs. A static curve shows gain compression and saturation; a loop (hysteresis) shows memory; a jump at zero velocity shows Coulomb friction.
2. Check for memory: if the residual of a static fit correlates with past inputs there is memory; the lag where the correlation dies gives the memory depth.
3. Choose a structure: Hammerstein or Wiener (static curve plus filter), memory polynomial, or a small neural net if those underfit. Start with the simplest that removes the residual.
4. Check excitation: walking visits only part of the torque-velocity plane, so the fit is valid only where the gait has been; outside it the inverse falls back to the plain command.

### 7.3 How to invert

- Indirect learning: fit output-to-input, copy in front. Simple; biased when the output measurement is noisy.
- Direct learning: adapt the inverse to minimize wanted-minus-achieved torque. Better with noise; needs a forward model or careful step sizes.
- Model-based: fit a forward model; invert analytically where possible (friction, gain), by short iteration otherwise.

### 7.4 Consequence for the gate (Stage 0)

For each effect the sweep measures (a) how far the frozen walker degrades and (b) how much an **oracle inverse** recovers. If the oracle recovers little, the direction is dead regardless of the identification method. The sweep is on hold until the review answers question 2 (realistic parameter ranges).

### 7.5 Additional questions for the reviewer

4. Is the invertibility table right, and is anything missing (e.g. torque ripple, bus-voltage sag, gearbox compliance)?
5. Indirect vs direct learning under 1-3 tick delayed, noisy torque telemetry: which would you choose and why?
6. Is "oracle inverse recovers X %" the right go/no-go criterion for Stage 0?
