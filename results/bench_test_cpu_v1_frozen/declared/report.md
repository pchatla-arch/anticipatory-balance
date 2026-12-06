# Adaptive execution bench: test split

Source 1b0c7657a3e67432716319f9d354eec537ce2918, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| gain_055 | declared | estimated_inverse | 8 | 0.000 | 0.0401 | 0.0749 | 0.071 | — |
| gain_055 | declared | heuristic_gate | 8 | 0.625 | 1.6552 | 0.0006 | 0.083 | — |
| gain_055 | declared | none | 8 | 1.000 | 2.7074 | 0.0000 | 0.450 | — |
| gain_055 | declared | oracle | 8 | 0.000 | 0.0472 | 0.0000 | 0.450 | — |
| gain_070 | declared | estimated_inverse | 8 | 0.000 | 0.0339 | 0.0841 | 0.075 | — |
| gain_070 | declared | heuristic_gate | 8 | 0.000 | 0.0382 | 0.0003 | 0.079 | — |
| gain_070 | declared | none | 8 | 0.000 | 0.0733 | 0.0000 | 0.300 | — |
| gain_070 | declared | oracle | 8 | 0.000 | 0.0318 | 0.0000 | 0.300 | — |
| gain_070_return | declared | estimated_inverse | 8 | 0.000 | 0.0310 | 0.0824 | 0.083 | — |
| gain_070_return | declared | heuristic_gate | 8 | 0.000 | 0.0409 | 0.0034 | 0.087 | 5 |
| gain_070_return | declared | none | 8 | 0.000 | 0.0692 | 0.0000 | 0.300 | 0 |
| gain_070_return | declared | oracle | 8 | 0.000 | 0.0290 | 0.0012 | 0.300 | 3 |
| gain_085 | declared | estimated_inverse | 8 | 0.000 | 0.0223 | 0.0771 | 0.069 | — |
| gain_085 | declared | heuristic_gate | 8 | 0.000 | 0.0224 | 0.0004 | 0.072 | — |
| gain_085 | declared | none | 8 | 0.000 | 0.0223 | 0.0000 | 0.150 | — |
| gain_085 | declared | oracle | 8 | 0.000 | 0.0217 | 0.0000 | 0.150 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| gain_055 | declared | estimated_inverse | -1.6151 [-2.3945, -0.7710] | +0.0742 [+0.0704, +0.0794] | -0.6250 [-0.8750, -0.2500] |
| gain_055 | declared | none | +1.0522 [+0.3762, +1.8286] | -0.0006 [-0.0008, -0.0004] | +0.3750 [+0.1250, +0.7500] |
| gain_055 | declared | oracle | -1.6079 [-2.3844, -0.7735] | -0.0006 [-0.0008, -0.0004] | -0.6250 [-0.8750, -0.2500] |
| gain_070 | declared | estimated_inverse | -0.0044 [-0.0072, -0.0016] | +0.0837 [+0.0787, +0.0893] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | none | +0.0351 [+0.0217, +0.0510] | -0.0003 [-0.0004, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | oracle | -0.0064 [-0.0109, -0.0026] | -0.0003 [-0.0004, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | estimated_inverse | -0.0099 [-0.0141, -0.0061] | +0.0789 [+0.0753, +0.0817] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | none | +0.0283 [+0.0191, +0.0377] | -0.0034 [-0.0041, -0.0028] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | oracle | -0.0119 [-0.0166, -0.0079] | -0.0022 [-0.0031, -0.0014] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | estimated_inverse | -0.0001 [-0.0013, +0.0010] | +0.0767 [+0.0724, +0.0819] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | none | -0.0001 [-0.0019, +0.0011] | -0.0004 [-0.0007, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | oracle | -0.0007 [-0.0012, -0.0001] | -0.0004 [-0.0007, -0.0002] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
