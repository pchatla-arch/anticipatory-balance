# Adaptive execution bench: dev split

Source d87a6045bbea2f220efca32cb6932ffdb8ab9b9e, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | wm_cautious | 8 | 0.000 | 0.0428 | 0.0048 | 0.075 | — |
| gain_070 | declared | wm_cautious | 8 | 0.000 | 0.0295 | 0.0041 | 0.075 | — |
| healthy | declared | wm_cautious | 8 | 0.000 | 0.0223 | 0.0132 | 0.000 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
