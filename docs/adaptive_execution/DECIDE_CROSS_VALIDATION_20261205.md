# DECIDE research cross-validation — Dec 5, 2026 PT

Status: independent research review, not a new robot experiment. User requested that we NOT start a new actuator characterization/dataset project without a substantial verified research direction. Hold external data, new nonlinear plant complexity, and GPU scale-up for this extension pending scientific gate. Preserve frozen coursework.

## Problem and candidate contribution
Frozen PPO may see similar effort residuals from physical gain loss and measurement-scale error; different fault modes imply different interventions. Decision-relevant ambiguity means disagreement over whole-body consequences, not variance alone. Existing wm_rollout is per-servo 5-tick tracking, not whole-body risk. Proposed mode-conditioned causal belief plus counterfactual whole-body action-conditioned critic: estimate mode-specific cost/fall probability from training-only branched trajectories; select bounded compensation weight and optional command scale under risk. Compare mean cost, cost-CVaR, and proposed tail-of-mode-regret criterion. Mode regret R_m(h,a)=Q_m(h,a)-min_a' Q_m(h,a'); mean regret equals mean cost up to action-independent constant, so not a novel optimizer. Tail regret and CVaR are established concepts; incremental empirical value and novelty unverified. Evaluate against mode-MAP, robust worst-case cost, minimax regret, torque-minimax, cautious CE and fine-tuned/history PPO. No claim of safety guarantee.

## Independent aggregation
Pinned Claude head 485de8008e0ab64a7b75c7b5976cbce8cdd59a83. Seven source dirs under results/, each declared/episodes.csv: bench_dev_cpu_v1_frozen; bench_dev_wm_v0; bench_dev_wm_cautious_v0; bench_test_cpu_v1_frozen; bench_test_wm_v0; bench_dev_finetuned_v0; bench_dev_memory_v0. All 300 ticks, declared telemetry, n=8/cell; adapted checkpoints distinct. Gain .55:
| Controller | Dev falls | Dev loss | Old test falls | Old test loss |
|---|---:|---:|---:|---:|
| none | 8/8 | 2.635512 | 8/8 | 2.707405 |
| heuristic_gate | 6/8 | 1.854721 | 5/8 | 1.655186 |
| wm_inverse | 5/8 | 1.369027 | 4/8 | 1.202052 |
| wm_rollout | 0/8 | .044302 | 0/8 | .060977 |
| wm_cautious | 0/8 | .042795 | not run | — |
| estimated_inverse | 0/8 | .036137 | 0/8 | .040062 |
| oracle | 0/8 | .041256 | 0/8 | .047242 |
| fine-tuned PPO no adapter | 0/8 | .056528 | not run | — |
| history PPO no adapter | 0/8 | .064287 | not run | — |

Verified matched scenario IDs/onset/return/speed/gain for cautious vs rollout dev, rollout vs gate test, rollout vs RLS inverse test, and rollout vs fine-tuned dev. Paired cautious-minus-rollout dev mean loss -0.00150616; both zero falls. Old test rollout vs gate: five rescued, no added falls, two-sided exact McNemar p=.0625 (exploratory; no general superiority). Old test rollout vs RLS inverse: mean loss +.02091545, both zero falls. Healthy mean max effective offset dev: RLS .076391, gate .000428, wm_inverse .000487, wm_rollout .013874, cautious .013246. Sensor_scale_080 (static nuisance) offsets RLS .107186, gate .046561, wm_inverse .020570, rollout .072351. No cautious sensor-scale result. This is intervention magnitude, not measured damage.

Reporting bug to verify: bench.py computes gain_err using mstate.rls.g_hat for all external methods, including RSSM arms; do not label that field RSSM estimate accuracy. Separate WM offline metrics if appropriate. Existing wm_rollout is per-servo, not whole-body. Existing replication uses dev; cannot claim independent test. Data do not demonstrate new DECIDE.

## Decisive experiment / go-no-go
1. G0: use existing sim/checkpoint. Match physical gain a and effort scale a (a=.70,.55) with same onset/reset/noise; existing sensor_scale_080 is static and mismatched. 8 dev scenarios; measure effort-only apparent gain overlap, independent proprioceptive discrimination, and differential consequences under no correction/full/minimax/cautious; include healthy. If action rankings do not change materially, stop.
2. G1: only after G0, dry-run training-only branch collector cloning body/policy/controller/queue/RNG, finite horizon 25 ticks; hold candidate action in training branch, validate receding-horizon deployment. Train mode-conditioned cost/fall predictor; use causal observable history, no hidden labels at deployment; check calibration, ranking against simple shrinkage. New algorithm not implemented.
3. G2: fresh registered paired split; 32–64 scenarios/cell only after calibration; original command scored even under derating, include after-fall charge. Prioritize cautious, RLS, robust trained PPO and analytic minimax. Report uncertainty and seed variation. No new hardware dataset required.
4. G3: compare no-mode, mean cost, cost-CVaR, mode-regret tail, derating-only; report actual figures/videos, latency. If no incremental gain, narrow claim honestly. Do not sacrifice existing course deliverable.

## Related work to challenge
FT-WBC (accepted CoRL 2026) https://ft-wbc.github.io/ ; ARC (IROS 2025) https://doi.org/10.1109/IROS60139.2025.11246723 ; distributional risk PPO (ICRA 2024) https://doi.org/10.1109/ICRA57147.2024.10610137 ; risk-aware bandit selection (ICRA 2026) https://arxiv.org/abs/2510.14338 ; TOLEBI https://arxiv.org/abs/2602.05596 ; safe active diagnosis https://arxiv.org/abs/2606.19590 . These overlap and prevent generic novelty claims. Full systematic related work remains open.

Author decision requested: approve one narrow hypothesis only after Claude challenges it; no paid run/new dataset from this review.