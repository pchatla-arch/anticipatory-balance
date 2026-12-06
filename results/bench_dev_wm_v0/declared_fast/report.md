# Adaptive execution bench: dev split

Source 11a52f19f9931acfd2fb328fc8050ef319f5a8f2, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| damping_x3 | declared_fast | wm_inverse | 8 | 0.000 | 0.0345 | 0.0007 | 0.000 | — |
| damping_x3 | declared_fast | wm_rollout | 8 | 0.000 | 0.0337 | 0.0203 | 0.000 | — |
| gain_055 | declared_fast | wm_inverse | 8 | 0.000 | 0.1130 | 0.0006 | 0.071 | — |
| gain_055 | declared_fast | wm_rollout | 8 | 0.000 | 0.0348 | 0.0039 | 0.071 | — |
| gain_070 | declared_fast | wm_inverse | 8 | 0.000 | 0.0380 | 0.0005 | 0.075 | — |
| gain_070 | declared_fast | wm_rollout | 8 | 0.000 | 0.0290 | 0.0033 | 0.073 | — |
| gain_070_return | declared_fast | wm_inverse | 8 | 0.000 | 0.0297 | 0.0013 | 0.083 | 2 |
| gain_070_return | declared_fast | wm_rollout | 8 | 0.000 | 0.0264 | 0.0116 | 0.081 | 15 |
| gain_085 | declared_fast | wm_inverse | 8 | 0.000 | 0.0284 | 0.0006 | 0.076 | — |
| gain_085 | declared_fast | wm_rollout | 8 | 0.000 | 0.0272 | 0.0036 | 0.074 | — |
| healthy | declared_fast | wm_inverse | 8 | 0.000 | 0.0222 | 0.0006 | 0.000 | — |
| healthy | declared_fast | wm_rollout | 8 | 0.000 | 0.0223 | 0.0119 | 0.000 | — |
| sensor_bias | declared_fast | wm_inverse | 8 | 0.000 | 0.0267 | 0.0096 | 0.000 | — |
| sensor_bias | declared_fast | wm_rollout | 8 | 0.000 | 0.0257 | 0.0443 | 0.000 | — |
| sensor_scale_080 | declared_fast | wm_inverse | 8 | 0.000 | 0.0303 | 0.0293 | 0.000 | — |
| sensor_scale_080 | declared_fast | wm_rollout | 8 | 0.000 | 0.0294 | 0.0761 | 0.000 | — |
| stale_telemetry | declared_fast | wm_inverse | 8 | 0.000 | 0.0493 | 0.0007 | 0.086 | — |
| stale_telemetry | declared_fast | wm_rollout | 8 | 0.000 | 0.0398 | 0.0060 | 0.082 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
