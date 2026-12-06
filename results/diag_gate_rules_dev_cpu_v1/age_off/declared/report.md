# Adaptive execution bench: dev split

Source 4f9c4fbdfd967e01da936f64498b82fb6fbbc9f1, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | heuristic_gate | 8 | 0.375 | 1.1537 | 0.0012 | 0.080 | — |
| sensor_scale_080 | declared | heuristic_gate | 8 | 0.000 | 0.0348 | 0.0715 | 0.000 | — |
| stale_telemetry | declared | heuristic_gate | 8 | 0.000 | 0.0354 | 0.0016 | 0.088 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
