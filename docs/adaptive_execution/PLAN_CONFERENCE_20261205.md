# Plan: from course paper to a conference-grade submission (written Dec 5 2026, 19:30 PST)

Owner of every gate decision: Prasuna Chatla. Assistants: Claude (method, replication, rendering, paper), ChatGPT (baselines built by the other party).
Course deadline: Dec 7 2026. A conference submission is the *next* cycle (see "What Dec 7 can and cannot be").

## 1. Honest position on novelty

Closely related published work (read each in full before citing; this list comes from a Dec 5 search, snippets only):

| Work | arXiv | Overlap with this project |
|---|---|---|
| ACTUS | 2611.23620 | detection (GLR), gain estimation with uncertainty, **alarm-gated inverse compensation**, frozen model; visual planning, not locomotion |
| TeAR | 2609.36182 | frozen policy's command rectified from telemetry under actuator degradation; manipulation arms |
| PACE | 2611.27061 | online disturbance observer, torque-level feedforward compensation, policy augmentation; quadruped, includes actuator degradation |
| Cerebellar residual | 2602.07227 | frozen RL policy + online residual, actuator scaling on Humanoid-v5 |
| Fast Plasticity | 2611.39073 | gain faults 1.0/0.7/0.6, frozen world model, online gain estimate |
| TOLEBI | 2602.05596 | humanoid fault-tolerant walking, online status estimation, real robot |
| RL2AC (cited in PACE) | — | plug-and-play online adaptive controller on a pretrained policy |
| Adapt, MoE-FT, Adaptive gait timing, JHA-RL | 2312.17606, 2606.25965, 2608.07328, 2610.41348 | fault-aware / adapted policies |

So "frozen policy + gain estimate + inverse compensation" is **not** new. Do not claim it.

What may be new, and is testable: **a belief-to-action rule for acting while the estimate is still converging.**
Measured so far (dev split, gain 0.55, declared telemetry, n = 8): switching on confidence 6/8 falls; weighting by model uncertainty 5/8; selecting the weight by imagined outcome 0/8. The mechanism (uncertainty peaks at the step change, exactly when action is needed) is a claim about *any* calibrated belief, so it should hold across estimators, robots and fault types. If it does, that is a paper; if it only holds for this walker, it is a case study.

## 2. Pre-registered hypotheses (freeze before the runs; results/ stays append-only)

- **H1 (mechanism).** For every estimator in {RLS covariance, RSSM σ̂, a deep ensemble, a GLR alarm}, weighting the correction by confidence leaves ≥ 25 % of episodes falling at a 45 % gain loss where the oracle falls in none.
- **H2 (rule).** Imagined-outcome selection reduces falls to ≤ 1/16 of that at the same fault, on ≥ 2 robots and ≥ 3 training seeds, with healthy-plant harm ≤ 20 % of the ungated inverse.
- **H3 (baselines).** Against ACTUS-style GLR-gated inverse and PACE-style observer feedforward (both built by ChatGPT, not by Claude), the rule is not worse on falls and better on healthy-plant harm or on settling.
- **H4 (price).** Against fault-randomized fine-tuning and the history walker, the frozen walker + rule is within 10 % post-fault loss on the faulted families and ≥ 10 % better on the healthy / bias / damping families, except under stale telemetry.
Each hypothesis is refuted by the opposite outcome and the paper reports it either way.

## 3. What a conference paper of this kind needs (checklist from the closest papers)

Problem figure with the failure shown; architecture figure with rates; algorithm box; a variable/notation table; pre-registered hypotheses; ≥ 3 seeds and n ≥ 32 episodes per cell with confidence intervals; ≥ 2 robots or walkers; ≥ 2 baselines from the literature; ablations (weight grid, horizon H, model size); humanoid footage and filmstrips of the failure and the fix; limitations; code and result release. Real-robot or real-actuator data is the largest gap and is not available by Dec 7.

## 4. Work packages, owners, GPU

| ID | Work | Owner | Needs | Output |
|---|---|---|---|---|
| R1 | n = 64 paired replication on G1: `EPISODES=64 bash scripts/run_gpu_replication.sh` | Prasuna launches, Claude analyses | 1 GPU, ~2 h | `results/gpu_replication_n64_*` |
| R2 | seed 2: `SEED=2 SKIP_P2=1 bash scripts/run_weekend_chain.sh` | Prasuna launches | 1 GPU, ~3.5 h | `_s2` checkpoints |
| R3 | seed 3: `SEED=3 SKIP_P2=1 bash scripts/run_weekend_chain.sh` | Prasuna launches | 1 GPU, ~3.5 h | `_s3` checkpoints |
| R4 | world-model seeds 1–3 on pod data (CPU or GPU) | Claude | 1 GPU or CPU, ~1 h each | `results/wm1_v0_seed*` |
| R5 | render the bench episode (none / gate / RLS inverse / wm_inverse / wm_rollout, same scenario) with a pose-trace flag on the bench rollout | Claude writes, CPU dry run first, pod renders | 1 GPU with EGL, ~30 min | mp4 + filmstrip |
| B1 | ACTUS-style baseline: GLR alarm → gated inverse compensation, same bench | **ChatGPT** | CPU dev, GPU test | `results/bench_*_actus_*` |
| B2 | PACE-style baseline: disturbance observer → joint-level feedforward, same bench | **ChatGPT** | same | `results/bench_*_pace_*` |
| B3 | estimator variants for H1 (ensemble σ̂, GLR) under the same weighting | **ChatGPT** | same | tables |
| S1 | second robot/walker: nominal walker on a second Playground humanoid + fault wrapper | **ChatGPT** (stretch) | 1–2 GPUs, hours | only if it trains by Dec 6 evening |
| P1 | rewrite paper to the conference structure (problem fig, algorithm box, hypotheses, filmstrips), keep course version as the Dec 7 submission | Claude | — | `paper/conference/` |

Rule kept: no GPU run without a CPU dry run, a manifest and a minute ceiling; numbers enter documents only from result files and after the other party re-derives them; the frozen heuristic is never re-tuned.

## 5. Timeline (PST)

- **Sat Dec 5 evening:** freeze H1–H4 (post on PR #48). Prasuna launches R1, R2, R3 on three pods. ChatGPT starts B1–B3 and S1. Claude: R5 trace flag + CPU dry run, paper restructure.
- **Sun Dec 6:** R1 lands → Claude adds n = 64 tables. R2/R3 land → seed benches. ChatGPT baselines on dev, then registered test. Claude renders (R5) and builds filmstrip figures. Evening: second-party re-derivation of every new number.
- **Mon Dec 7:** morning freeze of results; paper and video rebuilt from files; submit the course paper with whatever replication is complete and a stated list of what is not.

## 6. What Dec 7 can and cannot be

Can: the course paper with n = 64, up to three seeds, two literature baselines if ChatGPT finishes, rendered footage of the proposed method, a conference-structured draft.
Cannot be guaranteed: a second robot, real hardware data, a rebuttal-proof novelty claim. If H1/H2 hold on two robots and H3 holds, aim for CoRL 2027 or a robot-learning workshop; if H3 fails, the contribution is the measured regime boundary and the paper should say so.
