# Adaptive execution bench: dev split

Source 814affea6a76793409f069c03ae3e634f7939c1a, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | estimated_inverse | 8 | 0.000 | 0.0361 | 0.0776 | 0.075 | — |
| gain_055 | declared | wm_cautious | 8 | 0.000 | 0.0370 | 0.0038 | 0.074 | — |
| gain_055 | declared | wm_inverse | 8 | 0.750 | 1.4208 | 0.0004 | 0.074 | — |
| gain_055 | declared | wm_rollout | 8 | 0.000 | 0.0379 | 0.0044 | 0.075 | — |
| healthy | declared | estimated_inverse | 8 | 0.000 | 0.0219 | 0.0764 | 0.000 | — |
| healthy | declared | wm_cautious | 8 | 0.000 | 0.0227 | 0.0119 | 0.000 | — |
| healthy | declared | wm_inverse | 8 | 0.000 | 0.0229 | 0.0004 | 0.000 | — |
| healthy | declared | wm_rollout | 8 | 0.000 | 0.0229 | 0.0129 | 0.000 | — |
| stale_telemetry | declared | estimated_inverse | 8 | 0.000 | 0.0317 | 0.0988 | 0.082 | — |
| stale_telemetry | declared | wm_cautious | 8 | 0.000 | 0.0310 | 0.0055 | 0.083 | — |
| stale_telemetry | declared | wm_inverse | 8 | 0.000 | 0.0478 | 0.0006 | 0.084 | — |
| stale_telemetry | declared | wm_rollout | 8 | 0.000 | 0.0333 | 0.0053 | 0.084 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
