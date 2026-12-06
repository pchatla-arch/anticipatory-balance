# Adaptive execution bench: dev split

Source 750bf689238e4d4f334c75cc4211d84e0b2dbd4a, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | alias_minimax | 8 | 0.000 | 0.0744 | 0.0161 | 0.073 | — |
| gain_055 | declared | glr_regression | 8 | 0.000 | 0.0367 | 0.0364 | 0.074 | — |
| healthy | declared | alias_minimax | 8 | 0.000 | 0.0217 | 0.0159 | 0.000 | — |
| healthy | declared | glr_regression | 8 | 0.000 | 0.0216 | 0.0384 | 0.000 | — |
| sensor_scale_080 | declared | alias_minimax | 8 | 0.000 | 0.0304 | 0.0460 | 0.000 | — |
| sensor_scale_080 | declared | glr_regression | 8 | 0.000 | 0.0321 | 0.0903 | 0.000 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
