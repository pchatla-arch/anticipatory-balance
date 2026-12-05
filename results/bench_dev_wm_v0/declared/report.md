# Adaptive execution bench: dev split

Source 11a52f19f9931acfd2fb328fc8050ef319f5a8f2, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| damping_x3 | declared | wm_inverse | 8 | 0.000 | 0.0339 | 0.0006 | 0.000 | — |
| damping_x3 | declared | wm_rollout | 8 | 0.000 | 0.0340 | 0.0203 | 0.000 | — |
| gain_055 | declared | wm_inverse | 8 | 0.625 | 1.3690 | 0.0004 | 0.078 | — |
| gain_055 | declared | wm_rollout | 8 | 0.000 | 0.0443 | 0.0050 | 0.074 | — |
| gain_070 | declared | wm_inverse | 8 | 0.000 | 0.0519 | 0.0004 | 0.076 | — |
| gain_070 | declared | wm_rollout | 8 | 0.000 | 0.0305 | 0.0046 | 0.075 | — |
| gain_070_return | declared | wm_inverse | 8 | 0.000 | 0.0403 | 0.0011 | 0.089 | 3 |
| gain_070_return | declared | wm_rollout | 8 | 0.000 | 0.0269 | 0.0137 | 0.088 | 20 |
| gain_085 | declared | wm_inverse | 8 | 0.000 | 0.0285 | 0.0004 | 0.078 | — |
| gain_085 | declared | wm_rollout | 8 | 0.000 | 0.0272 | 0.0053 | 0.076 | — |
| healthy | declared | wm_inverse | 8 | 0.000 | 0.0231 | 0.0005 | 0.000 | — |
| healthy | declared | wm_rollout | 8 | 0.000 | 0.0226 | 0.0139 | 0.000 | — |
| sensor_bias | declared | wm_inverse | 8 | 0.000 | 0.0272 | 0.0052 | 0.000 | — |
| sensor_bias | declared | wm_rollout | 8 | 0.000 | 0.0265 | 0.0395 | 0.000 | — |
| sensor_scale_080 | declared | wm_inverse | 8 | 0.000 | 0.0310 | 0.0206 | 0.000 | — |
| sensor_scale_080 | declared | wm_rollout | 8 | 0.000 | 0.0305 | 0.0724 | 0.000 | — |
| stale_telemetry | declared | wm_inverse | 8 | 0.000 | 0.0493 | 0.0007 | 0.086 | — |
| stale_telemetry | declared | wm_rollout | 8 | 0.000 | 0.0398 | 0.0060 | 0.082 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
