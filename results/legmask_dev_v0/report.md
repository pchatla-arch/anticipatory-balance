# Adaptive execution bench: dev split

Source c7d01e85f1fcae398ec137644a52520b6b34f2b7, physics jax, 400 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | estimated_inverse | 8 | 0.000 | 0.0316 | 0.0776 | 0.069 | — |
| gain_055 | declared | estimated_inverse_legs | 8 | 0.000 | 0.0320 | 0.0415 | 0.069 | — |
| healthy | declared | estimated_inverse | 8 | 0.000 | 0.0210 | 0.0767 | 0.000 | — |
| healthy | declared | estimated_inverse_legs | 8 | 0.000 | 0.0207 | 0.0392 | 0.000 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
