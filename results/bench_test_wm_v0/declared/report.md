# Adaptive execution bench: test split

Source 9aa01f2549c1e606fdbb04103939307271c3f527, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | wm_inverse | 8 | 0.500 | 1.2021 | 0.0004 | 0.071 | — |
| gain_055 | declared | wm_rollout | 8 | 0.000 | 0.0610 | 0.0050 | 0.071 | — |
| gain_070 | declared | wm_inverse | 8 | 0.000 | 0.0531 | 0.0004 | 0.078 | — |
| gain_070 | declared | wm_rollout | 8 | 0.000 | 0.0341 | 0.0053 | 0.076 | — |
| gain_070_return | declared | wm_inverse | 8 | 0.000 | 0.0489 | 0.0015 | 0.083 | 3 |
| gain_070_return | declared | wm_rollout | 8 | 0.000 | 0.0314 | 0.0163 | 0.084 | 19 |
| gain_085 | declared | wm_inverse | 8 | 0.000 | 0.0221 | 0.0004 | 0.073 | — |
| gain_085 | declared | wm_rollout | 8 | 0.000 | 0.0229 | 0.0049 | 0.069 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
