# Adaptive execution bench: test split

Source f9932bbc09eb551c0a726b8b8c8eb74ceeff5f67, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared_fast | estimated_inverse | 8 | 0.000 | 0.0374 | 0.0651 | 0.066 | — |
| gain_055 | declared_fast | heuristic_gate | 8 | 0.375 | 0.9603 | 0.0007 | 0.070 | — |
| gain_055 | declared_fast | none | 8 | 1.000 | 2.7074 | 0.0000 | 0.450 | — |
| gain_055 | declared_fast | oracle | 8 | 0.000 | 0.0472 | 0.0000 | 0.450 | — |
| gain_070 | declared_fast | estimated_inverse | 8 | 0.000 | 0.0349 | 0.0692 | 0.073 | — |
| gain_070 | declared_fast | heuristic_gate | 8 | 0.000 | 0.0335 | 0.0005 | 0.077 | — |
| gain_070 | declared_fast | none | 8 | 0.000 | 0.0733 | 0.0000 | 0.300 | — |
| gain_070 | declared_fast | oracle | 8 | 0.000 | 0.0318 | 0.0000 | 0.300 | — |
| gain_070_return | declared_fast | estimated_inverse | 8 | 0.000 | 0.0303 | 0.0693 | 0.080 | — |
| gain_070_return | declared_fast | heuristic_gate | 8 | 0.000 | 0.0344 | 0.0041 | 0.082 | 7 |
| gain_070_return | declared_fast | none | 8 | 0.000 | 0.0692 | 0.0000 | 0.300 | 0 |
| gain_070_return | declared_fast | oracle | 8 | 0.000 | 0.0290 | 0.0012 | 0.300 | 3 |
| gain_085 | declared_fast | estimated_inverse | 8 | 0.000 | 0.0219 | 0.0681 | 0.068 | — |
| gain_085 | declared_fast | heuristic_gate | 8 | 0.000 | 0.0226 | 0.0005 | 0.071 | — |
| gain_085 | declared_fast | none | 8 | 0.000 | 0.0223 | 0.0000 | 0.150 | — |
| gain_085 | declared_fast | oracle | 8 | 0.000 | 0.0217 | 0.0000 | 0.150 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| gain_055 | declared_fast | estimated_inverse | -0.9229 [-1.7416, -0.2658] | +0.0643 [+0.0606, +0.0676] | -0.3750 [-0.7500, -0.1219] |
| gain_055 | declared_fast | none | +1.7471 [+1.0312, +2.3857] | -0.0007 [-0.0010, -0.0005] | +0.6250 [+0.2500, +0.8781] |
| gain_055 | declared_fast | oracle | -0.9131 [-1.7068, -0.2648] | -0.0007 [-0.0010, -0.0005] | -0.3750 [-0.7500, -0.1219] |
| gain_070 | declared_fast | estimated_inverse | +0.0013 [-0.0020, +0.0057] | +0.0687 [+0.0660, +0.0712] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared_fast | none | +0.0398 [+0.0283, +0.0546] | -0.0005 [-0.0006, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared_fast | oracle | -0.0018 [-0.0039, +0.0004] | -0.0005 [-0.0006, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared_fast | estimated_inverse | -0.0042 [-0.0070, -0.0013] | +0.0652 [+0.0621, +0.0686] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared_fast | none | +0.0348 [+0.0251, +0.0436] | -0.0041 [-0.0046, -0.0036] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared_fast | oracle | -0.0055 [-0.0081, -0.0024] | -0.0029 [-0.0034, -0.0024] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared_fast | estimated_inverse | -0.0007 [-0.0015, +0.0001] | +0.0677 [+0.0639, +0.0719] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared_fast | none | -0.0003 [-0.0020, +0.0008] | -0.0005 [-0.0007, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared_fast | oracle | -0.0008 [-0.0017, +0.0001] | -0.0005 [-0.0007, -0.0003] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
