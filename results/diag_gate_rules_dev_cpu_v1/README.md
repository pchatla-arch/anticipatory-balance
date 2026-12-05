# Gate-rule diagnostic (post-hoc, dev split, CPU) — D4, authorized by Prasuna Nov 28 19:32 PT

Purpose: explain, not improve. Which of the frozen heuristic's gate rules loses the gain-0.55 episodes in
`results/bench_dev_cpu_v1_frozen`, and what each rule buys on the confound families. The frozen heuristic
(`results/tune_heuristic_dev_cpu_v0/heuristic.json`, d756c37) remains the reported method; no variant here is a
candidate method and none was selected on these results.

Variants (method heuristic_gate only; everything else as bench v1: dev split, 8 paired episodes, 300 steps,
walk_turn_stop_resume, impl jax on CPU, checkpoint nominal_s1/000202342400):

| variant | max_age_steps | max_residual_rms | other fields |
|---|---:|---:|---|
| frozen | 3 | 0.02 | as frozen |
| age_off | 1000000 | 0.02 | as frozen |
| residual_off | 3 | 1000000 | as frozen |
| both_off | 1000000 | 1000000 | as frozen |

Families: gain_055, sensor_scale_080, stale_telemetry under declared telemetry; gain_055 under exact.
The frozen variant reproduces bench v1's heuristic_gate cells bitwise (same scenario ids, same losses).

Result (means over 8 paired scenarios; falls out of 8; harm = mean |offset| while the plant is healthy):

| variant | gain_055 declared: loss / falls | gain_055 exact: loss / falls | sensor_scale_080 declared: loss / harm (rad) | stale_telemetry declared: loss / harm (rad) |
|---|---|---|---|---|
| frozen | 1.8547 / 6 | 1.0770 / 3 | 0.0326 / 0.0466 | 0.0570 / 0.0000 |
| age_off | 1.1537 / 3 | 1.0770 / 3 | 0.0348 / 0.0715 | 0.0354 / 0.0016 |
| residual_off | 0.2465 / 1 | 0.0410 / 0 | 0.0317 / 0.0660 | 0.0570 / 0.0000 |
| both_off | 0.0369 / 0 | 0.0410 / 0 | 0.0324 / 0.1041 | 0.0321 / 0.0870 |

Reading: the residual-RMS test accounts for most of the 0.55 falls (declared 6 -> 1 of 8 when it is removed
alone; exact 3 -> 0); the age test is the secondary cause under declared telemetry (6 -> 3) and has no effect
under exact telemetry (it never fires at zero latency). With both removed the gate behaves like the ungated
inverse: 0 of 8 falls and loss 0.037-0.041 at 0.55, but 0.10 rad of spurious offset on the sensor-scale confound
and 0.09 rad on the stale family. Recorded on issue #53; audit script in the scratch log of the Claude session.
