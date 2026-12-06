# Adaptive execution bench: test split

Source 9aa01f2549c1e606fdbb04103939307271c3f527, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | exact | wm_inverse | 8 | 0.000 | 0.0950 | 0.0004 | 0.018 | — |
| gain_055 | exact | wm_rollout | 8 | 0.000 | 0.0373 | 0.0011 | 0.017 | — |
| gain_070 | exact | wm_inverse | 8 | 0.000 | 0.0361 | 0.0003 | 0.014 | — |
| gain_070 | exact | wm_rollout | 8 | 0.000 | 0.0328 | 0.0010 | 0.013 | — |
| gain_070_return | exact | wm_inverse | 8 | 0.000 | 0.0376 | 0.0010 | 0.023 | 2 |
| gain_070_return | exact | wm_rollout | 8 | 0.000 | 0.0290 | 0.0041 | 0.022 | 8 |
| gain_085 | exact | wm_inverse | 8 | 0.000 | 0.0223 | 0.0003 | 0.008 | — |
| gain_085 | exact | wm_rollout | 8 | 0.000 | 0.0225 | 0.0011 | 0.007 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
