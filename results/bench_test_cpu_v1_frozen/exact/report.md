# Adaptive execution bench: test split

Source 70d919c489b16dfd5a32c969f5aaccaf1683b550, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | exact | estimated_inverse | 8 | 0.000 | 0.0395 | 0.0000 | 0.017 | — |
| gain_055 | exact | heuristic_gate | 8 | 0.125 | 0.4577 | 0.0000 | 0.020 | — |
| gain_055 | exact | none | 8 | 1.000 | 2.7074 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle | 8 | 0.000 | 0.0472 | 0.0000 | 0.450 | — |
| gain_070 | exact | estimated_inverse | 8 | 0.000 | 0.0328 | 0.0000 | 0.014 | — |
| gain_070 | exact | heuristic_gate | 8 | 0.000 | 0.0332 | 0.0000 | 0.014 | — |
| gain_070 | exact | none | 8 | 0.000 | 0.0733 | 0.0000 | 0.300 | — |
| gain_070 | exact | oracle | 8 | 0.000 | 0.0318 | 0.0000 | 0.300 | — |
| gain_070_return | exact | estimated_inverse | 8 | 0.000 | 0.0297 | 0.0084 | 0.022 | 28 |
| gain_070_return | exact | heuristic_gate | 8 | 0.000 | 0.0327 | 0.0044 | 0.022 | 8 |
| gain_070_return | exact | none | 8 | 0.000 | 0.0692 | 0.0000 | 0.300 | 0 |
| gain_070_return | exact | oracle | 8 | 0.000 | 0.0290 | 0.0012 | 0.300 | 3 |
| gain_085 | exact | estimated_inverse | 8 | 0.000 | 0.0220 | 0.0000 | 0.007 | — |
| gain_085 | exact | heuristic_gate | 8 | 0.000 | 0.0230 | 0.0000 | 0.007 | — |
| gain_085 | exact | none | 8 | 0.000 | 0.0223 | 0.0000 | 0.150 | — |
| gain_085 | exact | oracle | 8 | 0.000 | 0.0217 | 0.0000 | 0.150 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| gain_055 | exact | estimated_inverse | -0.4183 [-0.9966, -0.0989] | +0.0000 [+0.0000, +0.0000] | -0.1250 [-0.3750, +0.0000] |
| gain_055 | exact | none | +2.2497 [+1.7105, +2.6151] | +0.0000 [+0.0000, +0.0000] | +0.8750 [+0.6250, +1.0000] |
| gain_055 | exact | oracle | -0.4105 [-0.9676, -0.1025] | +0.0000 [+0.0000, +0.0000] | -0.1250 [-0.3750, +0.0000] |
| gain_070 | exact | estimated_inverse | -0.0004 [-0.0020, +0.0010] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | none | +0.0401 [+0.0282, +0.0544] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | oracle | -0.0015 [-0.0033, +0.0003] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | estimated_inverse | -0.0030 [-0.0047, -0.0012] | +0.0040 [+0.0037, +0.0043] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | none | +0.0365 [+0.0263, +0.0462] | -0.0044 [-0.0054, -0.0036] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | oracle | -0.0037 [-0.0057, -0.0015] | -0.0032 [-0.0037, -0.0027] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | estimated_inverse | -0.0010 [-0.0025, -0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | none | -0.0007 [-0.0029, +0.0013] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | oracle | -0.0012 [-0.0028, -0.0003] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
