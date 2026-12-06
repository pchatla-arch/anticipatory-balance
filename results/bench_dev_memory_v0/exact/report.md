# Adaptive execution bench: dev split

Source 07bc43c1c3f747b1609f007a077145de61ef010d, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| damping_x3 | exact | estimated_inverse | 8 | 0.000 | 0.0408 | 0.0000 | 0.000 | — |
| damping_x3 | exact | heuristic_gate | 8 | 0.000 | 0.0410 | 0.0000 | 0.000 | — |
| damping_x3 | exact | none | 8 | 0.000 | 0.0410 | 0.0000 | 0.000 | — |
| damping_x3 | exact | oracle | 8 | 0.000 | 0.0410 | 0.0000 | 0.000 | — |
| damping_x3 | exact | wm_inverse | 8 | 0.000 | 0.0402 | 0.0004 | 0.000 | — |
| damping_x3 | exact | wm_rollout | 8 | 0.000 | 0.0403 | 0.0013 | 0.000 | — |
| gain_055 | exact | estimated_inverse | 8 | 0.000 | 0.0453 | 0.0000 | 0.016 | — |
| gain_055 | exact | heuristic_gate | 8 | 0.000 | 0.0490 | 0.0000 | 0.017 | — |
| gain_055 | exact | none | 8 | 0.000 | 0.0643 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle | 8 | 0.000 | 0.0452 | 0.0000 | 0.450 | — |
| gain_055 | exact | wm_inverse | 8 | 0.000 | 0.0427 | 0.0004 | 0.018 | — |
| gain_055 | exact | wm_rollout | 8 | 0.000 | 0.0419 | 0.0013 | 0.017 | — |
| gain_070 | exact | estimated_inverse | 8 | 0.000 | 0.0338 | 0.0000 | 0.013 | — |
| gain_070 | exact | heuristic_gate | 8 | 0.000 | 0.0344 | 0.0000 | 0.013 | — |
| gain_070 | exact | none | 8 | 0.000 | 0.0390 | 0.0000 | 0.300 | — |
| gain_070 | exact | oracle | 8 | 0.000 | 0.0334 | 0.0000 | 0.300 | — |
| gain_070 | exact | wm_inverse | 8 | 0.000 | 0.0353 | 0.0004 | 0.014 | — |
| gain_070 | exact | wm_rollout | 8 | 0.000 | 0.0353 | 0.0012 | 0.013 | — |
| gain_070_return | exact | estimated_inverse | 8 | 0.000 | 0.0325 | 0.0082 | 0.023 | 29 |
| gain_070_return | exact | heuristic_gate | 8 | 0.000 | 0.0332 | 0.0043 | 0.024 | 12 |
| gain_070_return | exact | none | 8 | 0.000 | 0.0304 | 0.0000 | 0.300 | 0 |
| gain_070_return | exact | oracle | 8 | 0.000 | 0.0328 | 0.0010 | 0.300 | 3 |
| gain_070_return | exact | wm_inverse | 8 | 0.000 | 0.0307 | 0.0007 | 0.024 | 2 |
| gain_070_return | exact | wm_rollout | 8 | 0.000 | 0.0323 | 0.0036 | 0.023 | 7 |
| gain_085 | exact | estimated_inverse | 8 | 0.000 | 0.0301 | 0.0000 | 0.007 | — |
| gain_085 | exact | heuristic_gate | 8 | 0.000 | 0.0300 | 0.0000 | 0.007 | — |
| gain_085 | exact | none | 8 | 0.000 | 0.0332 | 0.0000 | 0.150 | — |
| gain_085 | exact | oracle | 8 | 0.000 | 0.0298 | 0.0000 | 0.150 | — |
| gain_085 | exact | wm_inverse | 8 | 0.000 | 0.0319 | 0.0003 | 0.007 | — |
| gain_085 | exact | wm_rollout | 8 | 0.000 | 0.0303 | 0.0012 | 0.007 | — |
| healthy | exact | estimated_inverse | 8 | 0.000 | 0.0258 | 0.0000 | 0.000 | — |
| healthy | exact | heuristic_gate | 8 | 0.000 | 0.0259 | 0.0000 | 0.000 | — |
| healthy | exact | none | 8 | 0.000 | 0.0259 | 0.0000 | 0.000 | — |
| healthy | exact | oracle | 8 | 0.000 | 0.0259 | 0.0000 | 0.000 | — |
| healthy | exact | wm_inverse | 8 | 0.000 | 0.0260 | 0.0003 | 0.000 | — |
| healthy | exact | wm_rollout | 8 | 0.000 | 0.0261 | 0.0013 | 0.000 | — |
| sensor_bias | exact | estimated_inverse | 8 | 0.000 | 0.0359 | 0.1643 | 0.000 | — |
| sensor_bias | exact | heuristic_gate | 8 | 0.000 | 0.0342 | 0.0114 | 0.000 | — |
| sensor_bias | exact | none | 8 | 0.000 | 0.0342 | 0.0000 | 0.000 | — |
| sensor_bias | exact | oracle | 8 | 0.000 | 0.0342 | 0.0000 | 0.000 | — |
| sensor_bias | exact | wm_inverse | 8 | 0.000 | 0.0346 | 0.0098 | 0.000 | — |
| sensor_bias | exact | wm_rollout | 8 | 0.000 | 0.0357 | 0.0445 | 0.000 | — |
| sensor_scale_080 | exact | estimated_inverse | 8 | 0.000 | 0.0361 | 0.0776 | 0.000 | — |
| sensor_scale_080 | exact | heuristic_gate | 8 | 0.000 | 0.0360 | 0.0751 | 0.000 | — |
| sensor_scale_080 | exact | none | 8 | 0.000 | 0.0370 | 0.0000 | 0.000 | — |
| sensor_scale_080 | exact | oracle | 8 | 0.000 | 0.0370 | 0.0000 | 0.000 | — |
| sensor_scale_080 | exact | wm_inverse | 8 | 0.000 | 0.0351 | 0.0294 | 0.000 | — |
| sensor_scale_080 | exact | wm_rollout | 8 | 0.000 | 0.0351 | 0.0733 | 0.000 | — |
| stale_telemetry | exact | estimated_inverse | 8 | 0.000 | 0.0355 | 0.0000 | 0.026 | — |
| stale_telemetry | exact | heuristic_gate | 8 | 0.000 | 0.0364 | 0.0000 | 0.026 | — |
| stale_telemetry | exact | none | 8 | 0.000 | 0.0364 | 0.0000 | 0.300 | — |
| stale_telemetry | exact | oracle | 8 | 0.000 | 0.0310 | 0.0000 | 0.300 | — |
| stale_telemetry | exact | wm_inverse | 8 | 0.000 | 0.0329 | 0.0008 | 0.026 | — |
| stale_telemetry | exact | wm_rollout | 8 | 0.000 | 0.0356 | 0.0052 | 0.026 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| damping_x3 | exact | estimated_inverse | -0.0002 [-0.0010, +0.0005] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | none | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | oracle | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | wm_inverse | -0.0008 [-0.0019, +0.0001] | +0.0004 [+0.0003, +0.0004] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | wm_rollout | -0.0007 [-0.0015, +0.0001] | +0.0013 [+0.0013, +0.0014] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | exact | estimated_inverse | -0.0037 [-0.0099, +0.0011] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | exact | none | +0.0152 [+0.0075, +0.0230] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | exact | oracle | -0.0038 [-0.0096, +0.0007] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | exact | wm_inverse | -0.0063 [-0.0111, -0.0027] | +0.0004 [+0.0003, +0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | exact | wm_rollout | -0.0071 [-0.0107, -0.0039] | +0.0013 [+0.0012, +0.0013] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | estimated_inverse | -0.0006 [-0.0022, +0.0008] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | none | +0.0046 [+0.0013, +0.0090] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | oracle | -0.0010 [-0.0031, +0.0006] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | wm_inverse | +0.0009 [-0.0014, +0.0031] | +0.0004 [+0.0003, +0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | wm_rollout | +0.0009 [-0.0010, +0.0028] | +0.0012 [+0.0010, +0.0014] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | estimated_inverse | -0.0007 [-0.0018, +0.0003] | +0.0039 [+0.0033, +0.0045] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | none | -0.0029 [-0.0060, +0.0004] | -0.0043 [-0.0047, -0.0038] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | oracle | -0.0004 [-0.0020, +0.0008] | -0.0033 [-0.0036, -0.0029] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | wm_inverse | -0.0025 [-0.0039, -0.0015] | -0.0035 [-0.0039, -0.0032] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | wm_rollout | -0.0009 [-0.0026, +0.0007] | -0.0007 [-0.0009, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | estimated_inverse | +0.0000 [-0.0004, +0.0005] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | none | +0.0032 [+0.0017, +0.0048] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | oracle | -0.0002 [-0.0008, +0.0003] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | wm_inverse | +0.0019 [+0.0004, +0.0035] | +0.0003 [+0.0003, +0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | wm_rollout | +0.0003 [-0.0006, +0.0012] | +0.0012 [+0.0011, +0.0014] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | estimated_inverse | -0.0001 [-0.0004, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | none | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | oracle | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | wm_inverse | +0.0001 [-0.0004, +0.0006] | +0.0003 [+0.0003, +0.0004] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | wm_rollout | +0.0003 [-0.0002, +0.0008] | +0.0013 [+0.0012, +0.0013] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | estimated_inverse | +0.0017 [+0.0000, +0.0040] | +0.1529 [+0.1506, +0.1549] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | none | +0.0000 [-0.0005, +0.0005] | -0.0114 [-0.0124, -0.0103] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | oracle | +0.0000 [-0.0005, +0.0005] | -0.0114 [-0.0124, -0.0103] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | wm_inverse | +0.0004 [-0.0003, +0.0011] | -0.0016 [-0.0022, -0.0009] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | wm_rollout | +0.0015 [-0.0000, +0.0032] | +0.0331 [+0.0319, +0.0343] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | estimated_inverse | +0.0001 [-0.0011, +0.0014] | +0.0025 [+0.0018, +0.0033] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | none | +0.0010 [-0.0013, +0.0031] | -0.0751 [-0.0767, -0.0737] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | oracle | +0.0010 [-0.0013, +0.0031] | -0.0751 [-0.0767, -0.0737] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | wm_inverse | -0.0009 [-0.0024, +0.0005] | -0.0457 [-0.0465, -0.0450] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | wm_rollout | -0.0009 [-0.0023, +0.0002] | -0.0019 [-0.0030, -0.0005] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | estimated_inverse | -0.0010 [-0.0065, +0.0042] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | none | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | oracle | -0.0054 [-0.0077, -0.0029] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | wm_inverse | -0.0035 [-0.0061, -0.0012] | +0.0008 [+0.0007, +0.0009] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | wm_rollout | -0.0008 [-0.0057, +0.0044] | +0.0052 [+0.0041, +0.0064] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
