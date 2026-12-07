# Adaptive execution bench: confirm split

Source a88d3ce22b7ed9e2117e416f7edaf65bdfc97581, physics jax, 400 control steps, schedule walk_turn_stop_resume, 64 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | estimated_inverse | 64 | 0.000 | 0.0385 | 0.0623 | 0.072 | — |
| gain_055 | declared | heuristic_gate | 64 | 0.234 | 0.6908 | 0.0027 | 0.082 | — |
| gain_055 | declared | none | 64 | 1.000 | 2.9854 | 0.0000 | 0.450 | — |
| gain_055 | declared | oracle | 64 | 0.000 | 0.0318 | 0.0000 | 0.450 | — |
| gain_055 | declared | wm_cautious | 64 | 0.000 | 0.0333 | 0.0050 | 0.075 | — |
| gain_055 | declared | wm_inverse | 64 | 1.000 | 2.1338 | 0.0004 | 0.089 | — |
| gain_055 | declared | wm_rollout | 64 | 0.000 | 0.0384 | 0.0051 | 0.074 | — |
| healthy | declared | estimated_inverse | 64 | 0.000 | 0.0238 | 0.0513 | 0.000 | — |
| healthy | declared | heuristic_gate | 64 | 0.000 | 0.0237 | 0.0008 | 0.000 | — |
| healthy | declared | none | 64 | 0.000 | 0.0236 | 0.0000 | 0.000 | — |
| healthy | declared | oracle | 64 | 0.000 | 0.0236 | 0.0000 | 0.000 | — |
| healthy | declared | wm_cautious | 64 | 0.000 | 0.0235 | 0.0093 | 0.000 | — |
| healthy | declared | wm_inverse | 64 | 0.000 | 0.0235 | 0.0005 | 0.000 | — |
| healthy | declared | wm_rollout | 64 | 0.000 | 0.0235 | 0.0093 | 0.000 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| gain_055 | declared | estimated_inverse | -0.6524 [-0.9258, -0.4095] | +0.0595 [+0.0576, +0.0616] | -0.2344 [-0.3438, -0.1406] |
| gain_055 | declared | none | +2.2946 [+2.0417, +2.5214] | -0.0027 [-0.0031, -0.0024] | +0.7656 [+0.6562, +0.8594] |
| gain_055 | declared | oracle | -0.6591 [-0.9344, -0.4152] | -0.0027 [-0.0031, -0.0024] | -0.2344 [-0.3438, -0.1406] |
| gain_055 | declared | wm_cautious | -0.6575 [-0.9328, -0.4141] | +0.0022 [+0.0017, +0.0027] | -0.2344 [-0.3438, -0.1406] |
| gain_055 | declared | wm_inverse | +1.4430 [+1.1827, +1.6798] | -0.0023 [-0.0027, -0.0020] | +0.7656 [+0.6562, +0.8594] |
| gain_055 | declared | wm_rollout | -0.6524 [-0.9289, -0.4095] | +0.0023 [+0.0018, +0.0029] | -0.2344 [-0.3438, -0.1406] |
| healthy | declared | estimated_inverse | +0.0001 [-0.0001, +0.0004] | +0.0505 [+0.0493, +0.0516] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | none | -0.0001 [-0.0003, +0.0001] | -0.0008 [-0.0009, -0.0007] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | oracle | -0.0001 [-0.0003, +0.0001] | -0.0008 [-0.0009, -0.0007] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_cautious | -0.0001 [-0.0004, +0.0001] | +0.0085 [+0.0082, +0.0088] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_inverse | -0.0002 [-0.0004, +0.0000] | -0.0003 [-0.0004, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_rollout | -0.0001 [-0.0003, +0.0001] | +0.0085 [+0.0082, +0.0087] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
