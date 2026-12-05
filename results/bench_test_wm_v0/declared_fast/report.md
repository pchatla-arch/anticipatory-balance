# Adaptive execution bench: test split

Source c1d0574b28c0d20971986b408e1620245e8e5e02, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared_fast | wm_inverse | 8 | 0.000 | 0.0997 | 0.0005 | 0.066 | — |
| gain_055 | declared_fast | wm_rollout | 8 | 0.000 | 0.0358 | 0.0038 | 0.068 | — |
| gain_070 | declared_fast | wm_inverse | 8 | 0.000 | 0.0344 | 0.0006 | 0.075 | — |
| gain_070 | declared_fast | wm_rollout | 8 | 0.000 | 0.0323 | 0.0039 | 0.073 | — |
| gain_070_return | declared_fast | wm_inverse | 8 | 0.000 | 0.0379 | 0.0014 | 0.079 | 2 |
| gain_070_return | declared_fast | wm_rollout | 8 | 0.000 | 0.0295 | 0.0139 | 0.080 | 16 |
| gain_085 | declared_fast | wm_inverse | 8 | 0.000 | 0.0226 | 0.0005 | 0.071 | — |
| gain_085 | declared_fast | wm_rollout | 8 | 0.000 | 0.0217 | 0.0038 | 0.066 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
