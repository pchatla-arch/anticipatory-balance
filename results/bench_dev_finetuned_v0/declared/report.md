# Adaptive execution bench: dev split

Source c1d0574b28c0d20971986b408e1620245e8e5e02, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| damping_x3 | declared | estimated_inverse | 8 | 0.000 | 0.0354 | 0.0784 | 0.000 | — |
| damping_x3 | declared | heuristic_gate | 8 | 0.000 | 0.0348 | 0.0002 | 0.000 | — |
| damping_x3 | declared | none | 8 | 0.000 | 0.0348 | 0.0000 | 0.000 | — |
| damping_x3 | declared | oracle | 8 | 0.000 | 0.0348 | 0.0000 | 0.000 | — |
| gain_055 | declared | estimated_inverse | 8 | 0.000 | 0.0392 | 0.0810 | 0.071 | — |
| gain_055 | declared | heuristic_gate | 8 | 0.000 | 0.0437 | 0.0005 | 0.075 | — |
| gain_055 | declared | none | 8 | 0.000 | 0.0565 | 0.0000 | 0.450 | — |
| gain_055 | declared | oracle | 8 | 0.000 | 0.0371 | 0.0000 | 0.450 | — |
| gain_070 | declared | estimated_inverse | 8 | 0.000 | 0.0322 | 0.0787 | 0.075 | — |
| gain_070 | declared | heuristic_gate | 8 | 0.000 | 0.0319 | 0.0002 | 0.077 | — |
| gain_070 | declared | none | 8 | 0.000 | 0.0325 | 0.0000 | 0.300 | — |
| gain_070 | declared | oracle | 8 | 0.000 | 0.0306 | 0.0000 | 0.300 | — |
| gain_070_return | declared | estimated_inverse | 8 | 0.000 | 0.0284 | 0.0770 | 0.081 | — |
| gain_070_return | declared | heuristic_gate | 8 | 0.000 | 0.0319 | 0.0038 | 0.086 | 5 |
| gain_070_return | declared | none | 8 | 0.000 | 0.0313 | 0.0000 | 0.300 | 0 |
| gain_070_return | declared | oracle | 8 | 0.000 | 0.0294 | 0.0007 | 0.300 | 2 |
| gain_085 | declared | estimated_inverse | 8 | 0.000 | 0.0299 | 0.0806 | 0.070 | — |
| gain_085 | declared | heuristic_gate | 8 | 0.000 | 0.0303 | 0.0003 | 0.075 | — |
| gain_085 | declared | none | 8 | 0.000 | 0.0305 | 0.0000 | 0.150 | — |
| gain_085 | declared | oracle | 8 | 0.000 | 0.0281 | 0.0000 | 0.150 | — |
| healthy | declared | estimated_inverse | 8 | 0.000 | 0.0260 | 0.0775 | 0.000 | — |
| healthy | declared | heuristic_gate | 8 | 0.000 | 0.0252 | 0.0003 | 0.000 | — |
| healthy | declared | none | 8 | 0.000 | 0.0249 | 0.0000 | 0.000 | — |
| healthy | declared | oracle | 8 | 0.000 | 0.0249 | 0.0000 | 0.000 | — |
| sensor_bias | declared | estimated_inverse | 8 | 0.000 | 0.0340 | 0.1558 | 0.000 | — |
| sensor_bias | declared | heuristic_gate | 8 | 0.000 | 0.0335 | 0.0084 | 0.000 | — |
| sensor_bias | declared | none | 8 | 0.000 | 0.0334 | 0.0000 | 0.000 | — |
| sensor_bias | declared | oracle | 8 | 0.000 | 0.0334 | 0.0000 | 0.000 | — |
| sensor_scale_080 | declared | estimated_inverse | 8 | 0.000 | 0.0363 | 0.1065 | 0.000 | — |
| sensor_scale_080 | declared | heuristic_gate | 8 | 0.000 | 0.0366 | 0.0450 | 0.000 | — |
| sensor_scale_080 | declared | none | 8 | 0.000 | 0.0367 | 0.0000 | 0.000 | — |
| sensor_scale_080 | declared | oracle | 8 | 0.000 | 0.0367 | 0.0000 | 0.000 | — |
| stale_telemetry | declared | estimated_inverse | 8 | 0.000 | 0.0368 | 0.1006 | 0.081 | — |
| stale_telemetry | declared | heuristic_gate | 8 | 0.000 | 0.0326 | 0.0000 | 0.085 | — |
| stale_telemetry | declared | none | 8 | 0.000 | 0.0326 | 0.0000 | 0.300 | — |
| stale_telemetry | declared | oracle | 8 | 0.000 | 0.0342 | 0.0000 | 0.300 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| damping_x3 | declared | estimated_inverse | +0.0006 [-0.0002, +0.0016] | +0.0782 [+0.0738, +0.0823] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | none | +0.0000 [-0.0004, +0.0005] | -0.0002 [-0.0003, -0.0001] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | oracle | +0.0000 [-0.0004, +0.0005] | -0.0002 [-0.0003, -0.0001] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | estimated_inverse | -0.0045 [-0.0186, +0.0060] | +0.0804 [+0.0749, +0.0857] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | none | +0.0128 [-0.0109, +0.0376] | -0.0005 [-0.0011, -0.0001] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | oracle | -0.0066 [-0.0188, +0.0024] | -0.0005 [-0.0011, -0.0001] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | estimated_inverse | +0.0003 [-0.0017, +0.0026] | +0.0785 [+0.0730, +0.0839] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | none | +0.0006 [-0.0040, +0.0071] | -0.0002 [-0.0003, -0.0001] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | oracle | -0.0013 [-0.0039, +0.0014] | -0.0002 [-0.0003, -0.0001] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | estimated_inverse | -0.0035 [-0.0058, -0.0009] | +0.0733 [+0.0690, +0.0771] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | none | -0.0007 [-0.0030, +0.0019] | -0.0038 [-0.0044, -0.0031] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | oracle | -0.0025 [-0.0050, -0.0003] | -0.0031 [-0.0037, -0.0025] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | estimated_inverse | -0.0004 [-0.0015, +0.0005] | +0.0803 [+0.0735, +0.0871] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | none | +0.0002 [-0.0015, +0.0017] | -0.0003 [-0.0006, -0.0001] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | oracle | -0.0023 [-0.0032, -0.0013] | -0.0003 [-0.0006, -0.0001] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | estimated_inverse | +0.0008 [-0.0003, +0.0023] | +0.0772 [+0.0752, +0.0803] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | none | -0.0003 [-0.0005, +0.0000] | -0.0003 [-0.0004, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | oracle | -0.0003 [-0.0005, +0.0000] | -0.0003 [-0.0004, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | estimated_inverse | +0.0005 [-0.0025, +0.0027] | +0.1474 [+0.1448, +0.1503] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | none | -0.0001 [-0.0013, +0.0010] | -0.0084 [-0.0090, -0.0077] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | oracle | -0.0001 [-0.0013, +0.0010] | -0.0084 [-0.0090, -0.0077] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | estimated_inverse | -0.0004 [-0.0048, +0.0035] | +0.0616 [+0.0585, +0.0651] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | none | +0.0000 [-0.0022, +0.0024] | -0.0450 [-0.0463, -0.0437] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | oracle | +0.0000 [-0.0022, +0.0024] | -0.0450 [-0.0463, -0.0437] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | estimated_inverse | +0.0042 [-0.0036, +0.0143] | +0.1006 [+0.0927, +0.1084] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | none | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | oracle | +0.0016 [-0.0012, +0.0044] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
