# Adaptive execution bench: dev split

Source 11a52f19f9931acfd2fb328fc8050ef319f5a8f2, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| damping_x3 | exact | wm_inverse | 8 | 0.000 | 0.0340 | 0.0004 | 0.000 | — |
| damping_x3 | exact | wm_rollout | 8 | 0.000 | 0.0339 | 0.0013 | 0.000 | — |
| gain_055 | exact | wm_inverse | 8 | 0.000 | 0.0737 | 0.0004 | 0.019 | — |
| gain_055 | exact | wm_rollout | 8 | 0.000 | 0.0351 | 0.0012 | 0.018 | — |
| gain_070 | exact | wm_inverse | 8 | 0.000 | 0.0361 | 0.0004 | 0.014 | — |
| gain_070 | exact | wm_rollout | 8 | 0.000 | 0.0288 | 0.0012 | 0.013 | — |
| gain_070_return | exact | wm_inverse | 8 | 0.000 | 0.0296 | 0.0010 | 0.024 | 2 |
| gain_070_return | exact | wm_rollout | 8 | 0.000 | 0.0264 | 0.0037 | 0.023 | 8 |
| gain_085 | exact | wm_inverse | 8 | 0.000 | 0.0281 | 0.0004 | 0.008 | — |
| gain_085 | exact | wm_rollout | 8 | 0.000 | 0.0268 | 0.0012 | 0.007 | — |
| healthy | exact | wm_inverse | 8 | 0.000 | 0.0231 | 0.0004 | 0.000 | — |
| healthy | exact | wm_rollout | 8 | 0.000 | 0.0220 | 0.0012 | 0.000 | — |
| sensor_bias | exact | wm_inverse | 8 | 0.000 | 0.0270 | 0.0102 | 0.000 | — |
| sensor_bias | exact | wm_rollout | 8 | 0.000 | 0.0260 | 0.0449 | 0.000 | — |
| sensor_scale_080 | exact | wm_inverse | 8 | 0.000 | 0.0296 | 0.0294 | 0.000 | — |
| sensor_scale_080 | exact | wm_rollout | 8 | 0.000 | 0.0288 | 0.0761 | 0.000 | — |
| stale_telemetry | exact | wm_inverse | 8 | 0.000 | 0.0484 | 0.0007 | 0.027 | — |
| stale_telemetry | exact | wm_rollout | 8 | 0.000 | 0.0391 | 0.0047 | 0.027 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
