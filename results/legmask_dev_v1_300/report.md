# Adaptive execution bench: dev split

Source 64e017a5d6a1298dd480f90c2a21dbe588a44256, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | estimated_inverse | 8 | 0.000 | 0.0361 | 0.0776 | 0.075 | — |
| gain_055 | declared | estimated_inverse_legs | 8 | 0.000 | 0.0370 | 0.0415 | 0.074 | — |
| healthy | declared | estimated_inverse | 8 | 0.000 | 0.0219 | 0.0764 | 0.000 | — |
| healthy | declared | estimated_inverse_legs | 8 | 0.000 | 0.0218 | 0.0393 | 0.000 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
