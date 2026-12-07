# Adaptive execution bench: confirm split

Source 814affea6a76793409f069c03ae3e634f7939c1a, physics jax, 300 control steps, schedule walk_turn_stop_resume, 64 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | estimated_inverse | 64 | 0.000 | 0.0421 | 0.0769 | 0.076 | — |
| gain_055 | declared | estimated_inverse_legs | 64 | 0.000 | 0.0454 | 0.0401 | 0.076 | — |
| healthy | declared | estimated_inverse | 64 | 0.000 | 0.0269 | 0.0784 | 0.000 | — |
| healthy | declared | estimated_inverse_legs | 64 | 0.000 | 0.0268 | 0.0415 | 0.000 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
