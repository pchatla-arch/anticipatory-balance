# Adaptive execution bench: confirm split

Source 8cde5ca04fe7ddc62c473aa58b770423cbed9e8e, physics jax, 300 control steps, schedule walk_turn_stop_resume, 64 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | wm_cautious_all | 64 | 0.000 | 0.0441 | 0.0070 | 0.076 | — |
| gain_055 | declared | wm_rollout_all | 64 | 0.016 | 0.0529 | 0.0077 | 0.073 | — |
| healthy | declared | wm_cautious_all | 64 | 0.000 | 0.0271 | 0.0258 | 0.000 | — |
| healthy | declared | wm_rollout_all | 64 | 0.000 | 0.0269 | 0.0288 | 0.000 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
