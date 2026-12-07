# Reliable Humanoid Locomotion Under Actuator Uncertainty

**A Proprioceptive World-Model Architecture for Belief and Bounded Correction**

Prasuna Chatla · Stanford AA228/CS238 — Decision Making under Uncertainty · Autumn 2026

This study evaluates an execution layer between a frozen humanoid walking policy and its actuators. The layer estimates servo gain from delayed, noisy proprioceptive telemetry and applies bounded joint-target corrections. All results are simulation results using the Unitree G1 and MuJoCo Playground; hardware reliability and safety are not established.

**[Experiment and results index](docs/ACTUATOR_RESULTS.md)** · **[Repository manuscript (archived build)](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/paper/aa228_final/AA228_final_Chatla.pdf)** · **[Manuscript source](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/paper/aa228_final)** · **[Code and data snapshot](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33)** · **[Navigation demonstration video](https://raw.githubusercontent.com/pchatla-arch/anticipatory-balance/c869ea0b93e7d8e847166c38a506bab1e269cc33/paper/video/aa228_results_seed44.mp4)**

> **Reproducibility:** the actuator study's public, immutable source/data snapshot is [`c869ea0`](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33). This landing page is a documentation index. For the study implementation and reproducible runs, check out that exact revision rather than assuming the default branch contains every experimental file. The paper linked above is the repository's archived manuscript; the separately distributed peer-review PDF has subsequent editorial/figure fixes. The December 4 submission is preserved [here](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/SUBMISSION.md).

## System design

```mermaid
flowchart LR
    T["Scripted command or depth navigation"] --> P["Frozen PPO<br/>50 Hz, 103 observations → 29 targets"]
    P --> C["Target composition<br/>range clip"]
    C --> G["Simulated G1<br/>500 Hz physics"]
    G -->|"proprioception"| P
    G --> Q["Post-step telemetry<br/>noise, delay, dropout"]
    Q --> B["Causal belief<br/>RLS or per-servo RSSM"]
    B --> D["Fixed decision rule<br/>inverse, gate, cautious, rollout"]
    P -->|"nominal target"| D
    D --> L["Offset constraints<br/>0.20 rad, 2 rad/s"]
    L -->|"bounded correction"| C
```

The policy and RSSM weights are trained offline and frozen during the main comparisons. Belief and correction state update online. The RSSM uses the RLS position predictor; its correction is restricted to 12 leg servos, whereas the original RLS inverse and gate can correct all 29 targets. Evaluator truth is reserved for the privileged oracle and scoring. Navigation is a separate one-obstacle integration check using rendered depth and disclosed world pose.

## Main experimental evidence

**Registered confirmatory split** (seed 14000; 64 paired scenarios per cell, nominal actor, declared telemetry). Severe gain = 0.55; healthy offset is measured in a separate healthy family. Lower loss and lower unnecessary offset are preferable, but they are distinct objectives.

| Controller | Severe terminations | Capped tracking loss | Healthy offset (rad) |
|---|---:|---:|---:|
| No correction | 64/64 | 2.6467 | 0.0000 |
| Confidence gate | 54/64 | 2.1671 | 0.0005 |
| RSSM uncertainty weighting | 50/64 | 1.7021 | 0.0005 |
| **RLS inverse** | **0/64** | **0.0416** | 0.0778 |
| RSSM cautious law | 0/64 | 0.0447 | 0.0133 |
| RSSM imagined outcome | 0/64 | 0.0546 | 0.0139 |
| Privileged oracle | 0/64 | 0.0362 | 0.0000 |

[Raw episodes](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/nominal/declared/episodes.csv) · [Summary](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/nominal/declared/summary.json) · [Registration](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z/nominal/declared/registration.json)

| Question | Finding | Evidence |
|---|---|---|
| When to correct? | Prompt bounded correction prevents the observed severe-fault terminations in the tested scenarios. The delayed-oracle development sweep has no terminations at delays through 300 ms, but this is not a universal recovery deadline. | [Delay sweep](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/trec_dev_oracle_delay_v0) |
| Does the learned belief improve estimation? | RSSM beats RLS in 11/12 recorded-data cells at each of four offline training seeds; only seed 0 is evaluated in closed loop. Uncertainty is error-informative, not established as calibrated. | [Metrics](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/wm1_v0/metrics.json) · [Seed comparison](https://github.com/pchatla-arch/anticipatory-balance/blob/c869ea0b93e7d8e847166c38a506bab1e269cc33/paper/aa228_final/tables/wm_seeds.tex) |
| Does it improve tracking? | The classical inverse has the lowest severe-fault loss among the evaluated nonprivileged systems. Learned rollout has lower healthy offset, but unequal correction authority is a confound. | [Confirmatory results](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/gpu_confirm_n64_20261206T065439Z) |
| How much does authority matter? | The 300-tick paired development diagnostic reduces RLS healthy offset from 0.076391 to 0.039267 rad (48.6%), with severe loss 0.036137 to 0.037033, both 0/8 terminations. | [Matched-horizon RLS diagnostic](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/legmask_dev_v1_300) |
| Can policy training help? | Fault-randomized and history-conditioned policies are viable alternatives; unequal training budgets and inputs preclude a controlled memory ablation. | [Fine-tuned](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/bench_dev_finetuned_v0) · [History](https://github.com/pchatla-arch/anticipatory-balance/tree/c869ea0b93e7d8e847166c38a506bab1e269cc33/results/bench_dev_memory_v0) |
| Does another learned selector have headroom? | DECIDE's two scenario seeds show only 3.0–3.7% optimistic family-selection headroom, below the 0.01 absolute screening margin. The proposed critic was not built. | [Two-seed decision record](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/55106f1ffe72f21efe51aa77b1f1787771c956d0/results/recovered_20261206/TWO_SEED_DECISION.md) |

![Actual navigation demonstration frames](https://raw.githubusercontent.com/pchatla-arch/anticipatory-balance/c869ea0b93e7d8e847166c38a506bab1e269cc33/paper/video/aa228_results_seed44.contact.png)

*Actual seed-44 simulator footage: the nominal walker with RLS correction reaches the goal after a severe leg-gain change; no correction and the confidence gate terminate. This is not an RSSM navigation experiment.*

## Code, data and reproducibility

Use the [experiment index](docs/ACTUATOR_RESULTS.md) for registered protocols, raw CSVs, manifests, source revisions, estimator metrics, checkpoints and reproduction commands. The index distinguishes development, earlier test and confirmatory splits, and records unresolved provenance or scope limitations. The study uses `foresight/adaptive/` as a historical package name; the code implements the actuator study, not just impact anticipation.

## Predecessor and follow-on research

- [Foresight — latency-aware anticipatory bracing](docs/FORESIGHT_README.md): the earlier impact-anticipation study is archived on its own page; the original code and results remain available.
- [DECIDE — humanoid adaptation research](https://github.com/pchatla-arch/humanoid-adaptation-research): follow-on feasibility experiments, recovered data, controller comparisons and negative research decision.

The engineering objective is reliable locomotion. This study establishes neither real-world reliability nor general superiority of the learned world model.
