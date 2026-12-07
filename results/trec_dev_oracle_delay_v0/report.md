# Adaptive execution bench: dev split

Source 8493934a400adcb951c60f59bf1fd82c7f2500a5, physics jax, 300 control steps, schedule walk_turn_stop_resume, 32 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | exact | none | 32 | 1.000 | 2.5407 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle | 32 | 0.000 | 0.0428 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_0 | 32 | 0.000 | 0.0428 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_10 | 32 | 0.000 | 0.0458 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_12 | 32 | 0.000 | 0.0463 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_15 | 32 | 0.000 | 0.0578 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_2 | 32 | 0.000 | 0.0424 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_20 | 32 | 0.031 | 0.1152 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_25 | 32 | 0.031 | 0.1973 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_30 | 32 | 0.156 | 0.5384 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_4 | 32 | 0.000 | 0.0425 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_40 | 32 | 0.469 | 1.2922 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_50 | 32 | 0.688 | 1.8254 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_6 | 32 | 0.000 | 0.0410 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_60 | 32 | 0.812 | 2.1539 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle_delay_8 | 32 | 0.000 | 0.0454 | 0.0000 | 0.450 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
