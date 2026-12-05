# Design freeze — v2 proposal (2026-12-04, 21:30 PT)

Frozen for the 2026-12-07 submission. Review comments after this point change the
discussion section, not the system. Decision owner: Prasuna Chatla. The full proposal is
the Claude Doc "Design Proposal v2: A Proprioceptive World-Model Architecture"; this file
is the record ChatGPT and the repository work from.

Title: **Reliable Humanoid Locomotion under Actuator Uncertainty: A Proprioceptive
World-Model Architecture for Belief, Bounded Correction and Policy Adaptation.**

| Decision | Frozen choice |
|---|---|
| Policy layer | the frozen memoryless PPO walker `nominal_s1` (checkpoint 000202342400), unchanged |
| World model | per-servo RSSM shared across the 12 leg servos: GRU state 64, Gaussian latent 16, decoder for the next packet (dq, y), gain head (g_hat, sigma_hat); loss = ELBO + gain Gaussian NLL; trained on the P2 data plus the 1,248 recorded bench episodes; model selection on held-out episodes; the registered test split (seed 13000) scored once |
| Execution layer, method 5 | belief-weighted inverse: delta = w (1/g_hat - 1)(r - q_hat), w = exp(-sigma_hat^2 / sigma_0^2), sigma_0 = median sigma_hat on healthy validation data (data-derived, never tuned on test); bound 0.20 rad, 2 rad/s unchanged |
| Execution layer, method 6 | imagined-rollout selection: w in {0, 0.25, 0.5, 0.75, 1}, horizon H = 5 ticks, action cost lambda = 0.01, same bound |
| Baselines | none, oracle, estimated_inverse, heuristic_gate exactly as submitted (gate d756c37 never retuned) |
| Adaptation ablations (weekend) | P1 fine-tuning, three stages 0.85/0.70/0.55 (memoryless); P1b memory walker, history 5, two stages 0.85/0.55; both benched with the identical paired protocol via `--checkpoint` (and `--history-len 5`) |
| Deferred to after the Dec 7 submission | teacher-student distillation (P3, P7), whole-body world model, residual-RL execution layer, harness extension (pushes, payloads, latency spikes), Isaac Lab port |
| Harness, task layer | unchanged; no new perception work |

| Script | Status | Runs |
|---|---|---|
| `scripts/finetune_actuator_dr.py` (+ `--history_len`) | pushed; CPU dry runs passed, memoryless and memory walker | P1, P1b (pod, Prasuna) |
| `scripts/gen_wm_data.py`, `foresight/adaptive/excite.py` | pushed; CPU dry run passed | P2 (pod, Prasuna) |
| `scripts/eval_adaptive_bench.py` (`--checkpoint`, `--history-len`) | pushed; smoke-tested on dry-run checkpoints | P6, P6b (CPU, Claude) |
| `scripts/world_model.py` | Saturday morning (Claude); CPU dry run on the recorded episodes before P2 lands | P4, P5 (CPU, Claude) |
| `docs/adaptive_execution/RUNBOOK_WEEKEND_20261205.md` | pushed | pod commands for P1, P1b, P2 |

Rules unchanged: manifest before physics and a minute ceiling on every run; `results/`
append-only; every number in a document copied from result files by script and
cross-checked by the other assistant; neither assistant builds the baseline its own method
is judged against (the world-model methods are judged against the submitted baselines,
which are frozen).
