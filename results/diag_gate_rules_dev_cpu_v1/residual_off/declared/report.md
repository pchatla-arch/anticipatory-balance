# Adaptive execution bench: dev split

Source 4f9c4fbdfd967e01da936f64498b82fb6fbbc9f1, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | heuristic_gate | 8 | 0.125 | 0.2465 | 0.0427 | 0.075 | — |
| sensor_scale_080 | declared | heuristic_gate | 8 | 0.000 | 0.0317 | 0.0660 | 0.000 | — |
| stale_telemetry | declared | heuristic_gate | 8 | 0.000 | 0.0570 | 0.0000 | 0.084 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
