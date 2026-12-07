# Reliable humanoid locomotion under actuator uncertainty

**A proprioceptive world-model architecture for belief, bounded correction and policy adaptation.**
Prasuna Chatla · AA228/CS238 Decision Making under Uncertainty, Stanford University · Autumn 2026.
Simulation only: Unitree G1 in MuJoCo Playground (rss2025, MJX + MuJoCo-Warp), a frozen PPO walker, an
execution layer under study. Paper, video and result sets: [SUBMISSION.md](SUBMISSION.md).

## The problem

A learned walking policy acts through servos whose effective gain drifts with heat, wear and supply
voltage, and the policy receives no signal that its targets no longer produce the intended torque. On
this walker a 30 % loss of leg-servo gain leaves it unable to stop; a 45 % loss ends in a fall in every
episode. Retraining a deployed policy for every plant condition is not an option, so the compensation
has to live in an **execution layer** between the policy and the motors — which sees only telemetry
packets that arrive late, noisy and occasionally dropped, must hold a belief over the hidden gain of each
servo, and must decide every 20 ms how much of a bounded correction to apply.

## The architecture

```
 task layer (depth → navigator, 10/50 Hz)     ── command ──┐
                                                           ▼
 policy layer: frozen PPO walker (103 obs → 29 targets r)  ── r ──┐
                                                                  ▼
 execution layer:  telemetry queue ─► belief (RLS | world model) ─► decide w ─► δ = w(1/ĝ−1)(r−q̂)
                   bound ±0.20 rad, 2 rad/s  ──────────────────────────────────► r + δ ──► plant
 corner-case harness: nine fault/confound families × three telemetry presets, every method on
                      identical scenario and sensor draws; registered test split; manifest before physics
 side blocks: policy adaptation (fine-tuning, history walker, distillation) · world model (RSSM)
```

The execution layer is an inverse pre-compensator in the sense of closed-loop calibration of nonlinear
plants: identify the plant from its own signals, invert it in front of the plant, bound the correction,
adapt as the plant drifts. This work is the linear, memoryless member of that family — a per-servo gain
under a clamp — with the belief held by a per-servo recurrent state-space world model trained on logged
interaction (`foresight/adaptive/world_model.py`, `scripts/world_model.py`).

## The findings (paired bench, Dec 2026)

1. **The belief.** The world model has the lowest gain error of three estimators on eleven of twelve test cells
   (mean |ĝ−g| 0.036 against 0.075 for recursive least squares and 0.043 for a learned GRU at gain 0.70
   under declared telemetry), with informative uncertainty (Spearman 0.61) and 5–8 tick settling.
2. **How much to correct.** Three belief-to-action maps, same draws, gain 0.55 under declared telemetry:
   switching on a confidence test falls 6/8; weighting by the model's *uncertainty* still falls 5/8,
   because uncertainty peaks exactly during the estimator's transient; selecting the weight by
   **imagined outcome** falls 0/8, tracks within 0.002 of a privileged oracle and applies 1–18 % of an
   ungated inverse's spurious correction on a healthy plant. Repeated on the registered test split.
3. **Adapting the policy instead.** Fault-randomized fine-tuning (20 M steps) and a history-conditioned
   walker remove the catastrophic failure on their own, at a standing 11–26 % tax on healthy and
   confounded plants; the frozen walker with the rollout correction matches or beats them everywhere but
   under stale telemetry — the channel the execution layer depends on and the policy does not.

4. **Held-out replication (n = 64 paired episodes per cell, registered split).** At gain 0.55 the
   uncorrected walker falls 64/64; the confidence gate 54/64; the uncertainty weight 50/64; the ungated
   RLS inverse, the cautious law and the imagined-outcome rule 0/64 each. The plain inverse tracks best;
   the imagined-outcome rule applies about a sixth of its unneeded correction on a healthy plant.
5. **Timing, not accuracy, decides the outcome.** A servo's estimate settles in 10 (world model) to 20 (RLS)
   control ticks; the rules that survive have half of the oracle's correction in place within 5–6. A
   delayed-oracle sweep puts the recovery window at about 15 ticks (0.3 s): later than that, even the
   true-gain correction starts to lose the walker, which does not terminate until 77–116 ticks.
6. **More machinery had little to gain here.** The world model estimates better but does not track better
   than the plain inverse; a gate for a learned intervention selector (DECIDE) found 3–4 % headroom.

## Paper, video and design record

| | |
|---|---|
| Paper | [`paper/aa228_final/AA228_final_Chatla.pdf`](paper/aa228_final/AA228_final_Chatla.pdf) |
| Video with voice-over (3.5 min) | [`paper/video/submission_narrated.mp4`](paper/video/submission_narrated.mp4) |
| Same video, silent with captions | [`paper/video/submission_silent.mp4`](paper/video/submission_silent.mp4) |
| Final design for review | [`docs/adaptive_execution/DESIGN_FINAL_20261206.md`](docs/adaptive_execution/DESIGN_FINAL_20261206.md) |
| What did not work | Paper appendix "Research Record": incomplete runs, and the two set-aside projects (Foresight, DECIDE) |

Every number in the paper is generated from the result files by `scripts/make_appendix_tables.py` and
re-derived by a second party before it is used.

## Repository layout

| Path | What |
|---|---|
| `foresight/adaptive/` | telemetry model, RLS and gate (`estimation.py`), paired bench (`bench.py`), world model and its two methods (`world_model.py`), fault environment (`actuator_env.py`) |
| `scripts/eval_adaptive_bench.py` | the paired bench: `--methods none,oracle,estimated_inverse,heuristic_gate,wm_inverse,wm_rollout`, `--checkpoint`, `--history-len`, `--wm-weights`, registered `--split test` |
| `scripts/world_model.py` · `scripts/gen_wm_data.py` | WM-1 training and scoring · world-model data generation on the pod |
| `scripts/finetune_actuator_dr.py` | fault-randomized PPO fine-tuning and the history walker (`--history_len 5`) |
| `scripts/learned_estimator.py` · `scripts/forward_model_detector.py` | LE-1 and FM-1 recorded-data experiments |
| `scripts/run_weekend_chain.sh` · `scripts/run_gpu_replication.sh` · `scripts/bootstrap_pod.sh` | one-command pod chains (publish as they go, stop the pod) |
| `results/` (append-only) | `bench_dev_cpu_v1_frozen`, `bench_test_cpu_v1_frozen`, `wm1_v0`, `bench_dev_wm_v0`, `bench_test_wm_v0`, `bench_dev_finetuned_v0`, `bench_dev_memory_v0`, …; pod outputs on branch `foresight/experiment-results` |
| `checkpoints/` | `nominal_s1` (frozen walker), `finetune_dr_*`, `memory_dr_*` |
| `paper/aa228_final/` | the paper (`main.tex`, generated `tables/`, `AA228_final_Chatla.pdf`) |
| `docs/adaptive_execution/` | design freeze, runbooks, technical report, reviews and audits |

## Reproduce

```bash
# CPU, bitwise repeatable: the six methods on the frozen walker, declared telemetry, dev split
JAX_PLATFORMS=cpu python scripts/eval_adaptive_bench.py --out results/my_run --split dev --impl jax --allow-cpu \
  --families gain_070,gain_055,healthy --methods none,oracle,estimated_inverse,heuristic_gate,wm_inverse,wm_rollout \
  --telemetry declared --episodes 8 --steps 300 --heuristic results/tune_heuristic_dev_cpu_v0/heuristic.json \
  --wm-weights results/wm1_v0/weights.npz
# the world model from the recorded episodes and the world-model data
python scripts/world_model.py --p2 results/wm_data_20261205T200414Z --out results/my_wm1
```

Pod setup and the GPU chains are in `docs/adaptive_execution/RUNBOOK_WEEKEND_20261205.md`.

## History

The repository began as *Foresight* (anticipatory bracing for a humanoid under late, noisy impact
detection — a POMDP over frozen skills); that study's README is kept at
[`docs/FORESIGHT_README.md`](docs/FORESIGHT_README.md) and its code on the `foresight/*` branches. The
actuator-uncertainty work grew out of it in mid-November 2026. Two AI assistants (Claude, ChatGPT) wrote
code and ran experiments under the author's direction; the design decisions, the gate freeze and every
number in the paper are the author's, and neither assistant built the baseline its own method is judged
against (AI-use disclosure in the paper).
