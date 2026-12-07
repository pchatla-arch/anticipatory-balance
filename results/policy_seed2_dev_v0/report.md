# Adaptive execution bench: dev split

Source 9e7ff4c2e24d817d74a0cbdfbdfb9b54d4e568db, physics jax, 300 control steps, schedule walk_turn_stop_resume, 16 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | estimated_inverse | 16 | 0.000 | 0.0487 | 0.0758 | 0.081 | — |
| gain_055 | declared | heuristic_gate | 16 | 0.625 | 1.4888 | 0.0007 | 0.082 | — |
| gain_055 | declared | none | 16 | 1.000 | 2.5297 | 0.0000 | 0.450 | — |
| gain_055 | declared | oracle | 16 | 0.000 | 0.0472 | 0.0000 | 0.450 | — |
| gain_055 | declared | wm_cautious | 16 | 0.000 | 0.0499 | 0.0048 | 0.082 | — |
| gain_055 | declared | wm_inverse | 16 | 0.625 | 1.5502 | 0.0004 | 0.075 | — |
| gain_055 | declared | wm_rollout | 16 | 0.000 | 0.0552 | 0.0049 | 0.078 | — |
| healthy | declared | estimated_inverse | 16 | 0.000 | 0.0272 | 0.0786 | 0.000 | — |
| healthy | declared | heuristic_gate | 16 | 0.000 | 0.0268 | 0.0006 | 0.000 | — |
| healthy | declared | none | 16 | 0.000 | 0.0266 | 0.0000 | 0.000 | — |
| healthy | declared | oracle | 16 | 0.000 | 0.0266 | 0.0000 | 0.000 | — |
| healthy | declared | wm_cautious | 16 | 0.000 | 0.0268 | 0.0099 | 0.000 | — |
| healthy | declared | wm_inverse | 16 | 0.000 | 0.0268 | 0.0004 | 0.000 | — |
| healthy | declared | wm_rollout | 16 | 0.000 | 0.0268 | 0.0096 | 0.000 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| gain_055 | declared | estimated_inverse | -1.4401 [-2.0060, -0.8915] | +0.0751 [+0.0720, +0.0784] | -0.6250 [-0.8750, -0.3750] |
| gain_055 | declared | none | +1.0409 [+0.6100, +1.4659] | -0.0007 [-0.0010, -0.0005] | +0.3750 [+0.1250, +0.6250] |
| gain_055 | declared | oracle | -1.4416 [-2.0113, -0.8935] | -0.0007 [-0.0010, -0.0005] | -0.6250 [-0.8750, -0.3750] |
| gain_055 | declared | wm_cautious | -1.4389 [-2.0101, -0.8870] | +0.0041 [+0.0032, +0.0050] | -0.6250 [-0.8750, -0.3750] |
| gain_055 | declared | wm_inverse | +0.0614 [-0.2990, +0.4634] | -0.0003 [-0.0006, -0.0000] | +0.0000 [-0.1875, +0.1875] |
| gain_055 | declared | wm_rollout | -1.4336 [-1.9997, -0.8875] | +0.0042 [+0.0034, +0.0051] | -0.6250 [-0.8750, -0.3750] |
| healthy | declared | estimated_inverse | +0.0004 [-0.0002, +0.0011] | +0.0780 [+0.0759, +0.0802] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | none | -0.0002 [-0.0008, +0.0003] | -0.0006 [-0.0007, -0.0005] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | oracle | -0.0002 [-0.0008, +0.0003] | -0.0006 [-0.0007, -0.0005] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_cautious | -0.0001 [-0.0006, +0.0005] | +0.0093 [+0.0089, +0.0096] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_inverse | -0.0000 [-0.0006, +0.0005] | -0.0002 [-0.0003, -0.0001] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_rollout | +0.0000 [-0.0006, +0.0007] | +0.0090 [+0.0087, +0.0093] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
