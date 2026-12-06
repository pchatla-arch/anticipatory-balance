# Final research dossier — December 6, 2026
Prasuna Chatla | AA228/CS238 | simulation only

This is a post-submission research extension, not a replacement for the [December 4 submission](../../SUBMISSION.md). Base: Claude PR [#48](https://github.com/pchatla-arch/anticipatory-balance/pull/48), pinned 61f51d1ec673477ec0c1db3fa5c9da7f85bce988. The original submitted PDF remains pinned at [8985cc6](https://github.com/pchatla-arch/anticipatory-balance/blob/8985cc6/paper/aa228_final/AA228_final_Chatla.pdf).

## System design
![Evaluated system architecture](system_architecture.svg)

The nominal PPO skill is frozen. External execution arms use causal telemetry, estimate gain and add bounded offsets to target commands. Fault-randomized and history-conditioned PPO are distinct checkpoint alternatives, not modules jointly trained with the adapter. Navigation uses depth perception and a separate task layer; walking bench results do not establish navigation reliability. The physical model is tau = g Kp (r-q) - Kd qdot. A partial inverse correction is delta = w(1/g_hat - 1)(r-q_hat), with amplitude and slew limits. The privileged oracle uses injected gain only for comparison; causal methods cannot access it. Bounds do not guarantee stability. The RSSM models logged proprioceptive dynamics, not a visual foundation model.

## Confirmatory results
Fresh readback of all three pinned episode CSVs: nominal declared 4032/63, nominal exact 4032/63, fine-tuned declared 2304/36. Each cell has 64 distinct scenario IDs. Total 10,368 rows, 162 cells, not independent training runs. Prior [full audit](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/df9c37bff29df3a96430384fdae26c0d28daf562/results/morning_scalar_audit_20261206/README.md) additionally checked pairing, bounds and metadata; this pass reaggregated counts, losses and offsets. [Raw source](https://github.com/pchatla-arch/anticipatory-balance/tree/61f51d1ec673477ec0c1db3fa5c9da7f85bce988/results/gpu_confirm_n64_20261206T065439Z).

![Falls under severe gain loss](severe_falls.svg)

![Tracking loss among zero-fall arms](severe_surviving_loss.svg)

[Source summary CSV](severe_confirmatory.csv). At gain .55 nominal declared, RLS .041626, cautious .044651, rollout .054582, oracle .036230, all 0/64 falls; no correction 64/64, heuristic 54/64, WM inverse 50/64. Cautious offset .004922 vs RLS .076632 rad (93.6% lower), but +.003026 loss. Offset is a recorded metric, not demonstrated injury/damage. Exact telemetry is separate: RLS .036970, cautious .035516, oracle .036715, all 0/64. Fine-tuned declared: no adapter .051236, RLS .038603, oracle .035402, heuristic .045509, all 0/64. Do not pool checkpoints or telemetry presets.

![Stale telemetry loss](stale_telemetry.svg)

[Source summary CSV](stale_selected.csv). Cautious .132467 vs RLS .036952, difference .095516; 2/64 vs 0/64 falls. Rollout .053671 and 0/64. No claim that delay alone caused this difference. The README's broad world-model superiority statement requires qualification: better estimator scores do not imply better control; RLS is a strong baseline, and the cautious/rollout arms differ.

## Existing simulation renders and training plots
- [Submitted video, seed 44](https://github.com/pchatla-arch/anticipatory-balance/blob/8985cc6/paper/video/aa228_results_seed44.mp4) and [contact sheet](https://github.com/pchatla-arch/anticipatory-balance/blob/8985cc6/paper/video/aa228_results_seed44.contact.png). Original simulator footage, not a new rendering. G3-B2 seven cells x five scenarios; severe gain no adapter 5/5 falls, gate 4/5, bounded inverse 0/5 and 5/5 goal. One video seed is illustrative only.
- [Original figures](https://github.com/pchatla-arch/anticipatory-balance/tree/8985cc6/paper/figures), [raw navigation renders and traces](https://github.com/pchatla-arch/anticipatory-balance/tree/22a0746/results/g3_b2_20261129T195331Z_2da9b7).
- [Actual PPO training curves](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/df9c37bff29df3a96430384fdae26c0d28daf562/results/morning_scalar_audit_20261206/ppo_eval_reward.svg), [7,430 scalar values](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/df9c37bff29df3a96430384fdae26c0d28daf562/results/morning_scalar_audit_20261206/scalars.csv). Five completed stages only; stage-local reward not matched controller test.
- [Seed 2 Orbax/logs](https://github.com/pchatla-arch/humanoid-adaptation-research/tree/cd1cc2d3b780aed0b294b2a3a624048ffa505b51/artifacts/claude-s2), [seed 3 Orbax/logs](https://github.com/pchatla-arch/humanoid-adaptation-research/tree/bb36fc530418ad4d9d13b0153f8ec8f0fa4b2727/artifacts/claude-s3), [evaluation and PyTorch models](https://github.com/pchatla-arch/humanoid-adaptation-research/tree/fce090328e245861f6c7a49066c0c28e9dc7cfe4/artifacts/claude-evaluation). JAX/Brax PPO uses TensorBoard and Orbax; PyTorch estimator/RSSM weights separate. Five completed fine-tuning stages (s2 .85/.70/.55, s3 .85/.70); s3 .55 and s2 memory partial, not final. 328 path/size inventory entries previously verified, binary restore/SHA256 recomputation outstanding.

## Negative research project: DECIDE
The follow-on learned intervention critic did not pass the registered feasibility gate. Both scenario seeds favor fixed .75 correction with no observed falls; family-conditioned optimistic headroom .001116/.000844, mean .000980 vs .01 practical margin (3.39% relative). No causal learned critic trained; no universal impossibility claim. Primary scheduled raw traces remain unrecovered; replica and shard replay checked, shared policy checkpoints and different GPUs. Timing hypothesis untested. [Decision report](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/55106f1ffe72f21efe51aa77b1f1787771c956d0/results/recovered_20261206/TWO_SEED_DECISION.md) · [actual headroom plot](https://github.com/pchatla-arch/humanoid-adaptation-research/blob/098cd7383dd6bee3b7f975cb52149438920c6dbf/results/recovered_20261206/two_seed_headroom.svg) · [audit discussion](https://github.com/pchatla-arch/humanoid-adaptation-research/issues/1#issuecomment-7461299269).

## Future research references
[Five proposals, closest prior art, pros/cons and gates](https://github.com/pchatla-arch/humanoid-adaptation-research/issues/3); [four foundations: uncertainty, identifiability, temporal validity and online adaptation](https://github.com/pchatla-arch/humanoid-adaptation-research/issues/4). Temporal validity is the preferred read-only investigation; no new algorithm validated or novelty claimed. No new simulation/training authorized or executed.

## Publication checklist
- Preserve original submission, distinguish post-submission results.
- Review PR #48 manuscript and README claims against the stronger confirmatory data before merging; report stale telemetry failures.
- Verify SVG presentation and video playback independently; new SVGs are generated from aggregated CSV values, not new physics.
- Remaining: recover primary DECIDE raw traces if authorized, independently restore/checksum binary checkpoints, review revised manuscript with author, and explicitly approve merge. No claim that these are complete.
