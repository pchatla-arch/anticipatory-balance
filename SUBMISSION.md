# AA228/CS238 final-project submission

**Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution**
Prasuna Chatla · AA228/CS238 Decision Making under Uncertainty, Stanford University · Autumn 2026 · submitted December 4, 2026

This page collects everything that belongs to the submission. The repository's main README describes the
earlier *Foresight* (anticipatory bracing) study that this project grew out of; the submitted work is the
actuator-uncertainty study below. Every file linked here is pinned to the commit it was produced at.

## Two versions

**This page describes the version frozen on December 4, 2026** (commit `8985cc6`, 19 pages, title "Reliable
Humanoid Navigation Under Actuator Uncertainty"). The links in the tables below are pinned to that commit.

**The revised manuscript of December 6–7** is the current file on the `oaa/claude-bench` branch:
[`paper/aa228_final/AA228_final_Chatla.pdf`](paper/aa228_final/AA228_final_Chatla.pdf), title "Reliable Humanoid
Locomotion Under Actuator Uncertainty". It adds the world-model belief and its decision rules, the adapted
walkers, a registered held-out replication at 64 paired episodes per cell with intervals, a timing analysis and
recovery-window sweep, engineering notes, and a record of what did not work (incomplete runs, Foresight, DECIDE).
Its videos are [`paper/video/submission_narrated.mp4`](paper/video/submission_narrated.mp4) and
[`paper/video/submission_silent.mp4`](paper/video/submission_silent.mp4). Numbers in the two versions come from
different result sets and should not be mixed.

## The December 4 version

| What | Where | Notes |
|---|---|---|
| **Paper** (IEEE two-column: 6-page body + references + appendices A–I, 19 pages) | [`paper/aa228_final/AA228_final_Chatla.pdf`](https://github.com/pchatla-arch/anticipatory-balance/blob/8985cc6/paper/aa228_final/AA228_final_Chatla.pdf) · [source `main.tex`](https://github.com/pchatla-arch/anticipatory-balance/blob/8985cc6/paper/aa228_final/main.tex) | [direct download](https://raw.githubusercontent.com/pchatla-arch/anticipatory-balance/8985cc6/paper/aa228_final/AA228_final_Chatla.pdf) |
| **Results video** (62.5 s, 1920×1080, H.264, 4.6 MB) | [file page](https://github.com/pchatla-arch/anticipatory-balance/blob/8985cc6/paper/video/aa228_results_seed44.mp4) · [direct download](https://raw.githubusercontent.com/pchatla-arch/anticipatory-balance/8985cc6/paper/video/aa228_results_seed44.mp4) | GitHub's file view does not play video files, so download it to watch; built by [`scripts/make_results_video.py`](https://github.com/pchatla-arch/anticipatory-balance/blob/8985cc6/scripts/make_results_video.py) from committed traces and renders only |
| **Technical report** (every number of the paper with its file of origin) | [`FINAL_TECHNICAL_REPORT_20261129.pdf`](https://github.com/pchatla-arch/anticipatory-balance/blob/8985cc6/docs/adaptive_execution/FINAL_TECHNICAL_REPORT_20261129.pdf) · [markdown](https://github.com/pchatla-arch/anticipatory-balance/blob/8985cc6/docs/adaptive_execution/FINAL_TECHNICAL_REPORT_20261129.md) | |
| **Figures** | [`paper/figures/`](https://github.com/pchatla-arch/anticipatory-balance/tree/8985cc6/paper/figures) | produced by `scripts/make_oaa_figures.py` and `scripts/make_report_figures.py` |

## What is in the appendices (added on submission day; no page limit applies after the body)

| Appendix | Content |
|---|---|
| A–D | gate decision order and rule diagnostic; hyperparameters; navigation batch details; reproducibility |
| E | the complete experimental record: every cell of the development and test benches (3 presets × 9 families × 4 methods), paired differences, the GPU confirmation run, the navigation screen, the timeliness replay, compute and cost, the results video — every table generated from the result files by `scripts/make_appendix_tables.py` |
| F | how the frozen walker was trained: POMDP, PPO (clipped surrogate), GAE, the asymmetric actor–critic, Playground's G1 task, rewards, observation noise, the projectile disturbance and the domain-randomization table — with the fact that actuator gain was never randomized |
| G | **LE-1**, a new recorded-data experiment: learned gain estimators (window MLP, GRU, causal Transformer with a confidence head, PyTorch) against the bench's RLS on the replayed packet streams, scored on the registered test split and on out-of-distribution confounds — `scripts/learned_estimator.py`, `results/learned_estimator_v0` |
| H | **FM-1**, a new recorded-data experiment: a learned one-step forward model (the world-model view) whose residual drives a CUSUM, as a fault detector against the RLS dead band and the gate — `scripts/forward_model_detector.py`, `results/forward_model_detector_v0` |
| I | the learning-based design space: PPO fine-tuning with actuator domain randomization and a curriculum (protocol and script `scripts/finetune_actuator_dr.py`, CPU dry run only), RMA / teacher–student adaptation, sequence-model estimators, world models (RSSM, ELBO, imagination, model-predictive correction), confidence-weighted correction — each with equations, plain-language readings, pros and cons, and a concept map |

## The results video

![Six frames of the results video](paper/video/aa228_results_seed44.contact.png)

The video shows the navigation task of Section VI-D of the paper on one seed (seed 44 of batch G3-B2):
a frozen PPO walker for the Unitree G1 steers toward a goal 5 m ahead around a cylinder it sees only
through a 96×96 head-camera depth image at 10 Hz, while the twelve leg servos lose 45 % of their gain
from tick 200 to tick 900 (t = 4–18 s) and telemetry arrives late, noisy and with dropouts.

| Time | Scene |
|---|---|
| 0:00–0:10 | title; the task and the fault |
| 0:10–0:39 | **gain 0.55, three arms side by side, real time** — no correction, the frozen confidence gate, the bounded inverse — each with its live gain estimate ĝ, applied offset \|δ\|max and gate state, and three synchronized plots (speed error, leg-mean ĝ against the true gain, max \|δ\| against the 0.20 rad bound). No correction falls at tick 286, the gate at tick 306; the bounded inverse reaches the goal. |
| 0:39–0:52 | the healthy and gain-0.70 cells of the same seed at 2× speed: all four arms reach the goal, ĝ tracks 0.70 and returns to 1.0, and the gate's offset withdraws once the gain is restored |
| 0:52–1:02 | the full evidence: the 7-cell × 5-seed batch table from the audit, the walking-bench numbers of the paper, and the finding |

Every number shown is read from the per-tick control traces and the audit of results revision `22a0746`;
the video runs no physics of its own. The raw simulator renders and traces of the seed-44 episodes are in
[`results/g3_b2_20261129T195331Z_2da9b7/`](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746/results/g3_b2_20261129T195331Z_2da9b7)
on the results branch (`s44_<cell>/real_simulator_g3.mp4`, `control_trace.jsonl`, `episode_manifest.json`).

## One-paragraph summary

A frozen humanoid walking policy loses command-following when its servos lose gain. An execution layer
estimates each leg servo's gain online by recursive least squares from delayed, noisy, dropped telemetry and
may add a bounded offset (0.20 rad, 2 rad/s) to the policy's joint targets. The paper compares three ways to
turn that belief into action — no correction, an ungated inverse on the point estimate, and a confidence gate
that acts only when five tests pass (tuned on development data, then frozen) — against a privileged oracle fed
the true gain. Across 864 exactly paired CPU episodes (nine fault and confound families × three telemetry
presets), a registered held-out split of 384 episodes and a rule-by-rule diagnostic, the gate matches the
oracle within 0.004 at a 30 % gain loss and applies 10–200× less correction to a healthy plant than the
inverse, yet it falls in 3–6 of 8 episodes at a 45 % loss where the inverse and the oracle fall in none.
Inside the GPU navigation task (seven cells × five same-seed episodes) the result repeats: at the 45 % loss
the uncorrected walker falls 5/5, the gate 4/5, the inverse 0/5 and reaches the goal 5/5. With a hard action
bound, acting on the point estimate beats waiting for confidence; confidence should scale the correction
rather than switch it. Reliability of the navigation system is the objective of the architecture and is not
established here.

## Code

Project code lives under [`foresight/adaptive/`](https://github.com/pchatla-arch/anticipatory-balance/tree/8985cc6/foresight/adaptive):
`sensing.py` (sensor model and delivery queue), `estimation.py` (RLS, gate, inverse), `actuator_env.py`
(fault injection and bound), `bench.py` (paired bench and metrics), `single_causal_controller.py` (closed-loop
adapter), `obstacle_depth.py` (detector and navigator). Scripts: `eval_adaptive_bench.py`, `tune_heuristic.py`,
`eval_g3_depth_actuator.py`, `run_g3_screen.py`, `check_g3_start_poses.py`, `audit_g3_b2.py`,
`audit_g3_screen_independent.py`, `make_oaa_figures.py`, `make_report_figures.py`, `make_results_video.py`, `learned_estimator.py`, `forward_model_detector.py`, `finetune_actuator_dr.py`, `make_appendix_tables.py`.
Appendix D of the paper gives the exact bench command and the environment versions (Python 3.12, MuJoCo/MJX
3.16.0, JAX 0.12.0.1, MuJoCo Playground `rss2025`).

## Result sets (append-only, audited from raw files)

| Result set | Revision | Branch |
|---|---|---|
| Frozen gate (tuning on the development split) | `d756c37` | `oaa/claude-bench` |
| Development bench, 864 paired episodes | `be29666` | `oaa/claude-bench` |
| Held-out test split: registration `1b0c765`, results | `53e724b` | `oaa/claude-bench` |
| Gate-rule diagnostic | `70d919c` | `oaa/claude-bench` |
| Navigation protocol (G3-B2) | `c122f96` | merged via PR #56 |
| Navigation screen, 9 episodes | `756b9c9` | `foresight/experiment-results` |
| Navigation batch G3-B2, 35 episodes with traces, videos and audit | `22a0746` | `foresight/experiment-results` |
| LE-1 learned estimators on recorded telemetry (Appendix G) | this branch | `oaa/claude-bench` |
| FM-1 forward-model fault detector on recorded telemetry (Appendix H) | this branch | `oaa/claude-bench` |

## AI-use disclosure

Two AI assistants were used; the author made every design and gate decision, operated the GPU pod for the
final navigation batch and verified every number against the result files. Claude (Claude Code, Anthropic)
wrote the sensing, estimation, gate and bench code, ran the tuning, CPU benchmarks and diagnostic, registered
the navigation protocol, audited every result set from raw files, produced the figures, the technical report
and this video, and drafted the paper's text from the report at the author's direction; the author edited and
verified the text. ChatGPT (OpenAI) proposed the project direction and the navigation extension, wrote the
depth detector, navigator, evaluator and pod launcher, operated the pod for the actuator runs and the screen,
and re-derived the tables. Neither assistant built the baseline its own method was judged against.


## December 6 manuscript revision (review only)

The links above remain the frozen December 4 submission. The later manuscript is a separate revision; see draft PR for the corrected source, raw-data review, and limitations. Do not substitute the earlier compiled PDF for the corrected source. No new physics or training was performed in this review.
