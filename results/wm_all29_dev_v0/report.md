# Adaptive execution bench: dev split

Source 9fa0cd6c0d9e0119d01c33f11f9da43c5c92569a, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | wm_cautious_all | 8 | 0.000 | 0.0402 | 0.0067 | 0.076 | — |
| gain_055 | declared | wm_rollout_all | 8 | 0.000 | 0.0421 | 0.0075 | 0.075 | — |
| healthy | declared | wm_cautious_all | 8 | 0.000 | 0.0222 | 0.0258 | 0.000 | — |
| healthy | declared | wm_rollout_all | 8 | 0.000 | 0.0216 | 0.0283 | 0.000 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
