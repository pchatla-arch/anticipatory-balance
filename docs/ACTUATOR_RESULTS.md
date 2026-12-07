# Actuator-uncertainty study — experiment and reproducibility index

[Project home](../README.md) · [Foresight predecessor](FORESIGHT_README.md)

## Source snapshot

The public study files are pinned to [`c869ea0b93e7d8e847166c38a506bab1e269cc33`](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33). This index links to that snapshot even when the default branch contains the predecessor implementation. The archived [repository manuscript](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/paper/aa228_final/AA228_final_Chatla.pdf) and [LaTeX source](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/paper/aa228_final) are not represented as byte-identical to separately distributed peer-review PDFs.

| Artifact | Location |
|---|---|
| Simulator adapter, telemetry, estimator, bench and world model | [foresight/adaptive](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/foresight/adaptive) |
| Evaluation harness | [eval_adaptive_bench.py](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/scripts/eval_adaptive_bench.py) |
| Learned estimators and detector | [LE-1](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/scripts/learned_estimator.py) · [FM-1](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/scripts/forward_model_detector.py) |
| RSSM data and training | [gen_wm_data.py](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/scripts/gen_wm_data.py) · [world_model.py](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/scripts/world_model.py) |
| Policy adaptation | [finetune_actuator_dr.py](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/scripts/finetune_actuator_dr.py) |
| Frozen nominal checkpoint | [nominal_s1/000202342400](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/checkpoints/nominal_s1/000202342400) |
| Frozen RLS/gate configuration | [heuristic.json](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/tune_heuristic_dev_cpu_v0/heuristic.json) |
| RSSM deployment weights | [weights.npz](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/wm1_v0/weights.npz) |
| Environment setup and original runbook | [pinned bootstrap](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/scripts/bootstrap_fresh_pod.sh) · [runbook](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/docs/adaptive_execution/RUNBOOK_WEEKEND_20261205.md) |
| Design and technical report | [design](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/docs/adaptive_execution/DESIGN_FINAL_20261206.md) · [technical report](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/docs/adaptive_execution/FINAL_TECHNICAL_REPORT_20261129.md) |

## Registered experiments and archived results

For each benchmark directory, use its `config.json`, `registration.json` (when present), `episodes.csv`, and `summary.json`. Where there are multiple telemetry or policy subdirectories, retain their separate cohorts. Follow the actual run's source commit, not just the publication snapshot.

| Experiment | Scope | Data |
|---|---|---|
| Frozen development bench | seed 11000, 9 families × 3 presets × 4 arms × 8 episodes | [results](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/bench_dev_cpu_v1_frozen) |
| Earlier registered test | seed 13000, 4 gain families × 3 presets × 4 arms × 8 | [results](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/bench_test_cpu_v1_frozen) |
| World-model controller development | same development protocol; RSSM weighting and imagination | [results](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/bench_dev_wm_v0) |
| World-model earlier test | seed 13000; scratch learned-model recipes accessed this split | [results](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/bench_test_wm_v0) |
| Cautious law development | RSSM-moment analytical rule | [results](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/bench_dev_wm_cautious_v0) |
| Confirmatory nominal, declared | seed 14000; 4,032 episode rows, actual code pin a8452e3 | [raw](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/nominal/declared/episodes.csv) · [protocol](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/nominal/declared/registration.json) · [summary](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/nominal/declared/summary.json) |
| Confirmatory nominal, exact | 4,032 episode rows | [raw](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/nominal/exact/episodes.csv) · [protocol](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/nominal/exact/registration.json) · [summary](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/nominal/exact/summary.json) |
| Confirmatory fine-tuned, declared | 2,304 rows; different policy checkpoint | [raw](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/finetuned/declared/episodes.csv) · [protocol](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/finetuned/declared/registration.json) · [summary](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/finetuned/declared/summary.json) |
| RLS action-mask diagnostic | 300 ticks, n=8 per cell; 32 rows; run pin 64e017a, publication c869ea0 | [raw](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/legmask_dev_v1_300/episodes.csv) · [config](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/legmask_dev_v1_300/config.json) · [registration](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/legmask_dev_v1_300/registration.json) |
| Delayed oracle | 512 rows, exact telemetry, 32 paired development scenarios per arm, privileged start delay | [raw](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/trec_dev_oracle_delay_v0/episodes.csv) · [config](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/trec_dev_oracle_delay_v0/config.json) |
| Learned estimator LE-1 | recorded-data errors, not closed-loop controllers | [metrics and report](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/learned_estimator_v0) |
| Forward-model detector FM-1 | recorded-data detection; delay, false-alarm and miss rates | [metrics](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/forward_model_detector_v0/metrics.json) · [report](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/forward_model_detector_v0/report.md) |
| RSSM WM-1 | recorded-data validation, exported weights, four offline seeds | [seed 0](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/wm1_v0) · [seed 1](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/wm1_v0_seed1) · [seed 2](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/wm1_v0_seed2) · [seed 3](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/wm1_v0_seed3) |
| RSSM training data | P2 generation; see manifest for dataset counts and loader subsets | [P2](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/wm_data_20261205T200414Z) |
| Policy alternatives | development system-level comparisons | [fine-tuned](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/bench_dev_finetuned_v0) · [history](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/bench_dev_memory_v0) |
| Component compute | separately timed warmed functions, not end-to-end latency | [profile](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/exec_layer_profile_v0/profile.json) |
| Navigation | G3-B2, 35 selected-start episodes, one obstacle, RLS methods | [result revision 22a0746](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746/results/g3_b2_20261129T195331Z_2da9b7) · [video](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/paper/video/aa228_results_seed44.mp4) |
| DECIDE | separate research repository; negative feasibility result, not a trained critic | [decision record](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/55106f1ffe72f21efe51aa77b1f1787771c956d0/results/recovered_20261206/TWO_SEED_DECISION.md) |

The three confirmatory datasets contain 10,368 rows in total; they are separate evaluation cohorts rather than independent training seeds.

## Reproduce or audit

To inspect the existing study, clone the repository and select the immutable snapshot:

```bash
git clone https://github.com/pchatla-arch/anticipatory-balance.git
cd anticipatory-balance
git checkout --detach c869ea0b93e7d8e847166c38a506bab1e269cc33
```

The original simulator environment uses Python 3.12, MuJoCo/MJX 3.16.0, JAX 0.12.0.1, Brax 0.14.2 and pinned MuJoCo Playground rss2025. See the setup script and runbook above; the fresh-pod script has GPU-specific prerequisites. Do not launch paid compute merely to inspect results.

A development-only CPU example, **after activating a compatible pinned simulator environment**, is:

```bash
JAX_PLATFORMS=cpu python scripts/eval_adaptive_bench.py \
  --out results/reproduce_dev_example --split dev --impl jax --allow-cpu \
  --families healthy,gain_055 --telemetry declared \
  --methods estimated_inverse,estimated_inverse_legs \
  --episodes 8 --batch 8 --steps 300 \
  --schedule walk_turn_stop_resume \
  --checkpoint checkpoints/nominal_s1/000202342400 \
  --heuristic results/tune_heuristic_dev_cpu_v0/heuristic.json
```

This illustrates the 300-tick mask protocol at the publication snapshot. For an exact historical run, use its registered execution revision and configuration. For fresh confirmatory testing, preserve preregistration and use a new output path; do not overwrite archived evidence.

### Limitations and audit scope

- The confirmatory RLS and RSSM arms have unequal correction masks (29 vs. 12); the 300-tick mask diagnostic addresses one part of this confound on development data, not the full confirmatory comparison.
- The delayed-oracle manifest names `8493934` but delayed-oracle logic is present in a later published revision. The exact executed revision remains unresolved; published rows can be re-aggregated, but no exact replay claim is made.
- FM-1 delay aggregates average valid per-trace median delays. A null delay is undefined, not zero. Pre-onset alarms and misses are separate outcomes.
- One nominal policy and one closed-loop RSSM seed dominate the main comparison. The four RSSM seeds are offline repeats. No guarantee of hardware safety, stability or real-time execution is established.
- The proposed DECIDE critic was not built because the measured headroom was below the practical gate.

[Back to project home](../README.md)
