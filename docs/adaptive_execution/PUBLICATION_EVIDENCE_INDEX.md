# Publication evidence index

**Author: Prasuna Chatla | November 29, 2026 | Author-review release**

This is a non-destructive reader index. Original source, registrations, results, raw traces, checkpoint paths and videos are retained at their existing revisions. No experiments are rerun. Reliability is the objective, not an established property. The amended cohort is geometry-selected development evidence, not held-out navigation. The original 72-episode registration remains unexecuted.

## Start here

- [Current manuscript source](Course_Report_20261127_Draft.md) (includes amended terminal results).
- [Historical review PDF](Course_Report_20261128_Review.pdf) (predates terminal amended results; do not use as final paper).
- [PR #54 report and reviews](https://github.com/pchatla-arch/anticipatory-balance/pull/54), [PR #56 experiment and correction](https://github.com/pchatla-arch/anticipatory-balance/pull/56#issuecomment-7263678668), [PR #51 integration](https://github.com/pchatla-arch/anticipatory-balance/pull/51).
- [Architecture decision](ADR_obstacle_detection_avoidance.md), [S1b audit](review_audits/2026-11-28/S1B_ANALYSIS_20261128.md), [CPU held-out and diagnostic audit](review_audits/2026-11-28/BENCH_TEST_GATE_DIAGNOSTIC_AUDIT.md).

## Immutable data catalog

| Study | Scope | Archived evidence |
|---|---|---|
| CPU development v1 | 864 records; 72 distinct family/scenario keys | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/be29666cd6d66323c5e667dff8261b33343f063b/results/bench_dev_cpu_v1_frozen) |
| CPU held-out walking split | 384 records; 32 disjoint family/scenario IDs | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/53e724b3cb365d902c0b77d2ef15e1466e548dd7/results/bench_test_cpu_v1_frozen) |
| D4 post-hoc diagnostic | 128 rows; 32 frozen comparison rows reused | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/70d919c489b16dfd5a32c969f5aaccaf1683b550/results/diag_gate_rules_dev_cpu_v1) |
| S0 GPU | 12/12 smoke | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/9a9ed5ea3b3626d709c05d622f0e7e20ec85f876/results/g1_course_dev_20261127T024308Z_104a34) |
| S1a GPU | 32/32 actuator episodes | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/896000b68aa9c7ea6efcd33ea33b4973ed629bb0/results/g1_course_dev_20261127T032240Z_5fc7dd) |
| G2a contact proof | 4 configured pairs, forced-contact check | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/a02842102a901c0643eeb27c224223ade0fff086/results/g1_g2a_model_contact_20261127) |
| G2b acquisition/navigation | Initial route failed | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/eff258a3e11129fbf31a64388229acd5ac8becb2/results/g1_g2b_nominal_20261127) |
| G2c nominal | One goal, 1186 ticks | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/521d00438f5efdf2e1682367baceffe56e83c923/results/g1_g2c_static_memory_20261127) |
| G3 causal smoke | 300 ticks | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/700ef3c079cb04704ba65591fe5e067d25defab7/results/g3_causal_smoke_20261127_seed1_7ea45d1) |
| G3 initial pair | Two goals; one seed | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/55dfa2d2a15790f1caa13b9460faf268081225ab/results/g3_paired_fault_20261127_seed1_7ea45d1) |
| Instrumented screen | 9/9; 3 goals, 5 timeouts, 1 fall | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c97887a0c97301f8fc227c9c4c25e2c5254/results/g3_screen_20261129T035505Z_2183bc) |
| B2 failed preflight | 0 episodes; preserved | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/24c554d59398577208f7a3c4835ee552b60cd0e0/results/g3_b2_20261129T053521Z_d8c32e) |
| B2 original | 32/35; 25 acquisition stops, 6 goals, 1 fall | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/a4b07195af9556624584d07a1128d8c26df36006/results/g3_b2_20261129T054246Z_29878b) |
| B2 amended | 35/35; 26 goals, 9 falls, 26 eligible windows | [Results](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7) |

## Final amended outcome and eligibility

| Cell | Goals/5 | Falls/5 | Eligible/5 | Mean forward MSE (m²/s²) |
|---|---:|---:|---:|---:|
| Healthy off | 5 | 0 | 5 | 0.00712144 |
| Healthy gate | 5 | 0 | 5 | 0.00780372 |
| 0.70 off | 5 | 0 | 5 | 0.01291131 |
| 0.70 gate | 5 | 0 | 5 | 0.01063755 |
| 0.55 off | 0 | 5 | 0 | — |
| 0.55 gate | 1 | 4 | 1 | 0.02853139 |
| 0.55 inverse | 5 | 0 | 5 | 0.01200322 |

[Trace summary JSON](review_audits/2026-11-29/g3_b2/attempt3_terminal_trace_summary.json) · [CSV](review_audits/2026-11-29/g3_b2/attempt3_terminal_trace_summary.csv) · [Original cohort full audit](review_audits/2026-11-29/g3_b2/audit.md) · [Executed manifest](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/execution_manifest.json). Primary MSE uses complete finite fall-free configured-contact-free [200,900) windows including timeouts. Never impute missing windows. Only one severe gate survivor; no severe off-based primary contrast. Moderate mean change −0.00227376 (n=5; 4/5 favor gate; bootstrap interval crosses zero). Contact coverage is four configured body pairs at control endpoints.

## Source and checkpoint provenance

- Executing source [c122f96](https://github.com/pchatla-arch/anticipatory-balance/tree/c122f96ec179c8bc71775872c3018909b4c57786/scripts); [executed plan](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96ec179c8bc71775872c3018909b4c57786/docs/adaptive_execution/G3_B2_MULTISEED_20261129.json) SHA-256 `b703a89d2b6a7fb820175d24e23f8ca582ff386a58a9ae715f09da8b68989a56`.
- Frozen nominal checkpoint: `checkpoints/nominal_s1/000202342400`; tree SHA-256 `14bd6650f06c4e3171b6e2d2403ef0da5d9dd3604709f0c22b488329dd0223de` as recorded in the executed manifest. This index does not claim a fresh download or redistribution of checkpoint bytes; use the verified setup/preflight instructions and confirm the tree hash before a future separately authorized reproduction.
- [Frozen heuristic](https://github.com/pchatla-arch/anticipatory-balance/blob/c122f96ec179c8bc71775872c3018909b4c57786/docs/adaptive_execution/frozen/heuristic_d756c37.json) commit d756c37d0564837a74132c30f8e366320a6bb1a5, SHA-256 `10842d8ba0b7cd4946bf6747495aa0e635421d92e021c951f6068dee38c12f10`.
- [G1 environment](https://github.com/google-deepmind/mujoco_playground/blob/9de993826d1a486f18aec4e8d3179e93ff64ed41/rss2025/mujoco_playground/_src/locomotion/g1/joystick.py), [G1 model](https://github.com/google-deepmind/mujoco_menagerie/tree/1b86ece576591213e2b666ebf59508454200ca97/unitree_g1). JAX 0.12.0.1 and MuJoCo 3.16.0 reported in GPU actuator study. Use run-specific manifests for exact environments.
- [Readback script](../../scripts/readback_g3_primary.py) is for saved results, not a pod launch. No automatic execution instructions in this publication index.

## Figure catalog

- [bench_overview.pdf](https://github.com/pchatla-arch/anticipatory-balance/blob/4f9c4fbdfd967e01da936f64498b82fb6fbbc9f1/paper/figures/bench_overview.pdf)
- [telemetry_curve.pdf](https://github.com/pchatla-arch/anticipatory-balance/blob/4f9c4fbdfd967e01da936f64498b82fb6fbbc9f1/paper/figures/telemetry_curve.pdf)
- [command_following_gain_070_declared.pdf](https://github.com/pchatla-arch/anticipatory-balance/blob/4f9c4fbdfd967e01da936f64498b82fb6fbbc9f1/paper/figures/command_following_gain_070_declared.pdf)
- [timeseries.pdf](https://github.com/pchatla-arch/anticipatory-balance/blob/4f9c4fbdfd967e01da936f64498b82fb6fbbc9f1/paper/figures/timeseries.pdf)
- [S1b GPU phases](review_audits/2026-11-28/figures/s1b_gpu_phases.png), [CPU limitations](review_audits/2026-11-28/figures/s1b_cpu_limitations.png).
- [Original B2 outcomes](review_audits/2026-11-29/g3_b2/outcome_matrix.png), [amended outcomes](review_audits/2026-11-29/g3_b2/attempt3_outcome_matrix.svg).
- Earlier withdrawn tradeoff figure is not part of the publication set.

## Actual simulator footage

Seven preselected seed-44 videos, recorded at 320×240, H.264, 10 fps. [Independent MP4 integrity/metadata receipt](review_audits/2026-11-29/g3_b2/attempt3_seed44_video_metadata.json) verifies blob and frame counts; not independent visual decoding.

| Arm | Outcome | Video samples | Recording |
|---|---|---:|---|
| healthy_none | Goal | 214 | [MP4](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_healthy_none/real_simulator_g3.mp4) |
| healthy_gate | Goal | 215 | [MP4](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_healthy_gate/real_simulator_g3.mp4) |
| moderate_none | Goal | 241 | [MP4](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_moderate_none/real_simulator_g3.mp4) |
| moderate_gate | Goal | 228 | [MP4](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_moderate_gate/real_simulator_g3.mp4) |
| severe_none | Fall | 58 | [MP4](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_severe_none/real_simulator_g3.mp4) |
| severe_gate | Fall | 62 | [MP4](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_severe_gate/real_simulator_g3.mp4) |
| severe_inverse | Goal | 265 | [MP4](https://github.com/pchatla-arch/anticipatory-balance/blob/22a0746b40e3ee674ccb2664b15ae7badbcfa913/results/g3_b2_20261129T195331Z_2da9b7/s44_severe_inverse/real_simulator_g3.mp4) |

- [G2b diagnostic](https://github.com/pchatla-arch/anticipatory-balance/blob/eff258a3e11129fbf31a64388229acd5ac8becb2/results/g1_g2b_nominal_20261127/real_simulator_nominal.mp4) and [G2c nominal route](https://github.com/pchatla-arch/anticipatory-balance/blob/521d00438f5efdf2e1682367baceffe56e83c923/results/g1_g2c_static_memory_20261127/real_simulator_nominal.mp4).
- [G3 original off](https://github.com/pchatla-arch/anticipatory-balance/blob/55dfa2d2a15790f1caa13b9460faf268081225ab/results/g3_paired_fault_20261127_seed1_7ea45d1/none/real_simulator_g3.mp4) and [gate](https://github.com/pchatla-arch/anticipatory-balance/blob/55dfa2d2a15790f1caa13b9460faf268081225ab/results/g3_paired_fault_20261127_seed1_7ea45d1/heuristic_gate/real_simulator_g3.mp4).
- [Nine-episode screen video catalog](review_audits/2026-11-28/g3_screen/video/README.md).

## Closure and preservation

Scientific evidence is terminal; amended provider EXITED verified. [GPU ledger](gpu_ledger.md) and [provider receipt](review_audits/2026-11-29/provider/B2_ATTEMPT3_BILLING_220005Z.json) retain observed posted vs elapsed estimates (earlier partial receipt preserved). No deletion, movement or rewriting of original artifacts; final publication awaits author review and repository rendering. No hardware, trained VLA, arbitrary-heading robustness or safety claims.


**Final allocation closeout:** [23:11 UTC posted billing receipt](review_audits/2026-11-29/provider/B2_ATTEMPT3_FINAL_BILLING.json) includes all GPU buckets, prior independent EXITED evidence and later provider deletion. Final observed attributed GPU subtotal $5.292080; current allocation $1.871898 GPU, $0.012153 disk separately.
