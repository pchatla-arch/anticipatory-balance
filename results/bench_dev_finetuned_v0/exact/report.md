# Adaptive execution bench: dev split

Source 07bc43c1c3f747b1609f007a077145de61ef010d, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| damping_x3 | exact | estimated_inverse | 8 | 0.000 | 0.0346 | 0.0000 | 0.000 | — |
| damping_x3 | exact | heuristic_gate | 8 | 0.000 | 0.0348 | 0.0000 | 0.000 | — |
| damping_x3 | exact | none | 8 | 0.000 | 0.0348 | 0.0000 | 0.000 | — |
| damping_x3 | exact | oracle | 8 | 0.000 | 0.0348 | 0.0000 | 0.000 | — |
| gain_055 | exact | estimated_inverse | 8 | 0.000 | 0.0367 | 0.0000 | 0.017 | — |
| gain_055 | exact | heuristic_gate | 8 | 0.000 | 0.0415 | 0.0000 | 0.017 | — |
| gain_055 | exact | none | 8 | 0.000 | 0.0565 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle | 8 | 0.000 | 0.0371 | 0.0000 | 0.450 | — |
| gain_070 | exact | estimated_inverse | 8 | 0.000 | 0.0312 | 0.0000 | 0.013 | — |
| gain_070 | exact | heuristic_gate | 8 | 0.000 | 0.0332 | 0.0000 | 0.014 | — |
| gain_070 | exact | none | 8 | 0.000 | 0.0325 | 0.0000 | 0.300 | — |
| gain_070 | exact | oracle | 8 | 0.000 | 0.0306 | 0.0000 | 0.300 | — |
| gain_070_return | exact | estimated_inverse | 8 | 0.000 | 0.0289 | 0.0078 | 0.023 | 26 |
| gain_070_return | exact | heuristic_gate | 8 | 0.000 | 0.0302 | 0.0042 | 0.023 | 12 |
| gain_070_return | exact | none | 8 | 0.000 | 0.0313 | 0.0000 | 0.300 | 0 |
| gain_070_return | exact | oracle | 8 | 0.000 | 0.0294 | 0.0007 | 0.300 | 2 |
| gain_085 | exact | estimated_inverse | 8 | 0.000 | 0.0291 | 0.0000 | 0.007 | — |
| gain_085 | exact | heuristic_gate | 8 | 0.000 | 0.0296 | 0.0000 | 0.007 | — |
| gain_085 | exact | none | 8 | 0.000 | 0.0305 | 0.0000 | 0.150 | — |
| gain_085 | exact | oracle | 8 | 0.000 | 0.0281 | 0.0000 | 0.150 | — |
| healthy | exact | estimated_inverse | 8 | 0.000 | 0.0246 | 0.0000 | 0.000 | — |
| healthy | exact | heuristic_gate | 8 | 0.000 | 0.0249 | 0.0000 | 0.000 | — |
| healthy | exact | none | 8 | 0.000 | 0.0249 | 0.0000 | 0.000 | — |
| healthy | exact | oracle | 8 | 0.000 | 0.0249 | 0.0000 | 0.000 | — |
| sensor_bias | exact | estimated_inverse | 8 | 0.000 | 0.0341 | 0.1592 | 0.000 | — |
| sensor_bias | exact | heuristic_gate | 8 | 0.000 | 0.0339 | 0.0135 | 0.000 | — |
| sensor_bias | exact | none | 8 | 0.000 | 0.0334 | 0.0000 | 0.000 | — |
| sensor_bias | exact | oracle | 8 | 0.000 | 0.0334 | 0.0000 | 0.000 | — |
| sensor_scale_080 | exact | estimated_inverse | 8 | 0.000 | 0.0355 | 0.0769 | 0.000 | — |
| sensor_scale_080 | exact | heuristic_gate | 8 | 0.000 | 0.0353 | 0.0746 | 0.000 | — |
| sensor_scale_080 | exact | none | 8 | 0.000 | 0.0367 | 0.0000 | 0.000 | — |
| sensor_scale_080 | exact | oracle | 8 | 0.000 | 0.0367 | 0.0000 | 0.000 | — |
| stale_telemetry | exact | estimated_inverse | 8 | 0.000 | 0.0340 | 0.0000 | 0.026 | — |
| stale_telemetry | exact | heuristic_gate | 8 | 0.000 | 0.0326 | 0.0000 | 0.026 | — |
| stale_telemetry | exact | none | 8 | 0.000 | 0.0326 | 0.0000 | 0.300 | — |
| stale_telemetry | exact | oracle | 8 | 0.000 | 0.0342 | 0.0000 | 0.300 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| damping_x3 | exact | estimated_inverse | -0.0002 [-0.0007, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | none | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | oracle | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | exact | estimated_inverse | -0.0048 [-0.0086, -0.0014] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | exact | none | +0.0150 [-0.0050, +0.0400] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | exact | oracle | -0.0044 [-0.0083, -0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | estimated_inverse | -0.0020 [-0.0035, -0.0006] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | none | -0.0007 [-0.0059, +0.0055] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | oracle | -0.0026 [-0.0049, -0.0010] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | estimated_inverse | -0.0013 [-0.0022, -0.0005] | +0.0036 [+0.0031, +0.0041] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | none | +0.0011 [-0.0011, +0.0033] | -0.0042 [-0.0047, -0.0038] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | oracle | -0.0007 [-0.0019, +0.0005] | -0.0035 [-0.0040, -0.0030] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | estimated_inverse | -0.0005 [-0.0016, +0.0005] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | none | +0.0008 [-0.0012, +0.0027] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | oracle | -0.0016 [-0.0026, -0.0006] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | estimated_inverse | -0.0003 [-0.0006, -0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | none | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | oracle | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | estimated_inverse | +0.0002 [-0.0016, +0.0023] | +0.1456 [+0.1406, +0.1508] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | none | -0.0005 [-0.0015, +0.0006] | -0.0135 [-0.0146, -0.0123] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | oracle | -0.0005 [-0.0015, +0.0006] | -0.0135 [-0.0146, -0.0123] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | estimated_inverse | +0.0002 [-0.0007, +0.0011] | +0.0023 [+0.0014, +0.0031] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | none | +0.0013 [-0.0010, +0.0039] | -0.0746 [-0.0767, -0.0724] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | oracle | +0.0013 [-0.0010, +0.0039] | -0.0746 [-0.0767, -0.0724] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | estimated_inverse | +0.0014 [-0.0027, +0.0055] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | none | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | oracle | +0.0016 [-0.0012, +0.0044] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
