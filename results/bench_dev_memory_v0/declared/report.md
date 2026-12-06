# Adaptive execution bench: dev split

Source c1d0574b28c0d20971986b408e1620245e8e5e02, physics jax, 300 control steps, schedule walk_turn_stop_resume, 8 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| damping_x3 | declared | estimated_inverse | 8 | 0.000 | 0.0392 | 0.0846 | 0.000 | — |
| damping_x3 | declared | heuristic_gate | 8 | 0.000 | 0.0413 | 0.0004 | 0.000 | — |
| damping_x3 | declared | none | 8 | 0.000 | 0.0410 | 0.0000 | 0.000 | — |
| damping_x3 | declared | oracle | 8 | 0.000 | 0.0410 | 0.0000 | 0.000 | — |
| damping_x3 | declared | wm_inverse | 8 | 0.000 | 0.0399 | 0.0005 | 0.000 | — |
| damping_x3 | declared | wm_rollout | 8 | 0.000 | 0.0404 | 0.0129 | 0.000 | — |
| gain_055 | declared | estimated_inverse | 8 | 0.000 | 0.0446 | 0.0855 | 0.085 | — |
| gain_055 | declared | heuristic_gate | 8 | 0.000 | 0.0596 | 0.0004 | 0.087 | — |
| gain_055 | declared | none | 8 | 0.000 | 0.0643 | 0.0000 | 0.450 | — |
| gain_055 | declared | oracle | 8 | 0.000 | 0.0452 | 0.0000 | 0.450 | — |
| gain_055 | declared | wm_inverse | 8 | 0.000 | 0.0500 | 0.0004 | 0.089 | — |
| gain_055 | declared | wm_rollout | 8 | 0.000 | 0.0457 | 0.0057 | 0.087 | — |
| gain_070 | declared | estimated_inverse | 8 | 0.000 | 0.0352 | 0.0862 | 0.080 | — |
| gain_070 | declared | heuristic_gate | 8 | 0.000 | 0.0357 | 0.0005 | 0.086 | — |
| gain_070 | declared | none | 8 | 0.000 | 0.0390 | 0.0000 | 0.300 | — |
| gain_070 | declared | oracle | 8 | 0.000 | 0.0334 | 0.0000 | 0.300 | — |
| gain_070 | declared | wm_inverse | 8 | 0.000 | 0.0360 | 0.0004 | 0.086 | — |
| gain_070 | declared | wm_rollout | 8 | 0.000 | 0.0358 | 0.0053 | 0.084 | — |
| gain_070_return | declared | estimated_inverse | 8 | 0.000 | 0.0320 | 0.0867 | 0.095 | — |
| gain_070_return | declared | heuristic_gate | 8 | 0.000 | 0.0320 | 0.0037 | 0.099 | 5 |
| gain_070_return | declared | none | 8 | 0.000 | 0.0304 | 0.0000 | 0.300 | 0 |
| gain_070_return | declared | oracle | 8 | 0.000 | 0.0328 | 0.0010 | 0.300 | 3 |
| gain_070_return | declared | wm_inverse | 8 | 0.000 | 0.0309 | 0.0009 | 0.096 | 2 |
| gain_070_return | declared | wm_rollout | 8 | 0.000 | 0.0340 | 0.0112 | 0.093 | 15 |
| gain_085 | declared | estimated_inverse | 8 | 0.000 | 0.0310 | 0.0884 | 0.078 | — |
| gain_085 | declared | heuristic_gate | 8 | 0.000 | 0.0317 | 0.0005 | 0.083 | — |
| gain_085 | declared | none | 8 | 0.000 | 0.0332 | 0.0000 | 0.150 | — |
| gain_085 | declared | oracle | 8 | 0.000 | 0.0298 | 0.0000 | 0.150 | — |
| gain_085 | declared | wm_inverse | 8 | 0.000 | 0.0324 | 0.0005 | 0.084 | — |
| gain_085 | declared | wm_rollout | 8 | 0.000 | 0.0309 | 0.0066 | 0.080 | — |
| healthy | declared | estimated_inverse | 8 | 0.000 | 0.0253 | 0.0793 | 0.000 | — |
| healthy | declared | heuristic_gate | 8 | 0.000 | 0.0260 | 0.0005 | 0.000 | — |
| healthy | declared | none | 8 | 0.000 | 0.0259 | 0.0000 | 0.000 | — |
| healthy | declared | oracle | 8 | 0.000 | 0.0259 | 0.0000 | 0.000 | — |
| healthy | declared | wm_inverse | 8 | 0.000 | 0.0259 | 0.0004 | 0.000 | — |
| healthy | declared | wm_rollout | 8 | 0.000 | 0.0258 | 0.0105 | 0.000 | — |
| sensor_bias | declared | estimated_inverse | 8 | 0.000 | 0.0352 | 0.1615 | 0.000 | — |
| sensor_bias | declared | heuristic_gate | 8 | 0.000 | 0.0337 | 0.0062 | 0.000 | — |
| sensor_bias | declared | none | 8 | 0.000 | 0.0342 | 0.0000 | 0.000 | — |
| sensor_bias | declared | oracle | 8 | 0.000 | 0.0342 | 0.0000 | 0.000 | — |
| sensor_bias | declared | wm_inverse | 8 | 0.000 | 0.0345 | 0.0045 | 0.000 | — |
| sensor_bias | declared | wm_rollout | 8 | 0.000 | 0.0356 | 0.0387 | 0.000 | — |
| sensor_scale_080 | declared | estimated_inverse | 8 | 0.000 | 0.0354 | 0.1126 | 0.000 | — |
| sensor_scale_080 | declared | heuristic_gate | 8 | 0.000 | 0.0381 | 0.0496 | 0.000 | — |
| sensor_scale_080 | declared | none | 8 | 0.000 | 0.0370 | 0.0000 | 0.000 | — |
| sensor_scale_080 | declared | oracle | 8 | 0.000 | 0.0370 | 0.0000 | 0.000 | — |
| sensor_scale_080 | declared | wm_inverse | 8 | 0.000 | 0.0363 | 0.0216 | 0.000 | — |
| sensor_scale_080 | declared | wm_rollout | 8 | 0.000 | 0.0362 | 0.0722 | 0.000 | — |
| stale_telemetry | declared | estimated_inverse | 8 | 0.000 | 0.0354 | 0.1067 | 0.084 | — |
| stale_telemetry | declared | heuristic_gate | 8 | 0.000 | 0.0364 | 0.0000 | 0.091 | — |
| stale_telemetry | declared | none | 8 | 0.000 | 0.0364 | 0.0000 | 0.300 | — |
| stale_telemetry | declared | oracle | 8 | 0.000 | 0.0310 | 0.0000 | 0.300 | — |
| stale_telemetry | declared | wm_inverse | 8 | 0.000 | 0.0342 | 0.0009 | 0.092 | — |
| stale_telemetry | declared | wm_rollout | 8 | 0.000 | 0.0339 | 0.0075 | 0.090 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| damping_x3 | declared | estimated_inverse | -0.0022 [-0.0026, -0.0017] | +0.0842 [+0.0783, +0.0901] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | none | -0.0003 [-0.0010, +0.0005] | -0.0004 [-0.0005, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | oracle | -0.0003 [-0.0010, +0.0005] | -0.0004 [-0.0005, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | wm_inverse | -0.0015 [-0.0021, -0.0008] | +0.0001 [+0.0000, +0.0002] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | wm_rollout | -0.0009 [-0.0022, +0.0001] | +0.0125 [+0.0115, +0.0135] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | estimated_inverse | -0.0149 [-0.0224, -0.0086] | +0.0851 [+0.0820, +0.0886] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | none | +0.0047 [-0.0039, +0.0136] | -0.0004 [-0.0006, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | oracle | -0.0144 [-0.0230, -0.0066] | -0.0004 [-0.0006, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | wm_inverse | -0.0095 [-0.0196, -0.0006] | +0.0000 [-0.0002, +0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | wm_rollout | -0.0139 [-0.0211, -0.0077] | +0.0053 [+0.0038, +0.0067] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | estimated_inverse | -0.0006 [-0.0022, +0.0012] | +0.0857 [+0.0812, +0.0901] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | none | +0.0033 [-0.0003, +0.0077] | -0.0005 [-0.0007, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | oracle | -0.0023 [-0.0037, -0.0010] | -0.0005 [-0.0007, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | wm_inverse | +0.0003 [-0.0030, +0.0033] | -0.0001 [-0.0003, +0.0001] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | wm_rollout | +0.0001 [-0.0017, +0.0016] | +0.0048 [+0.0034, +0.0063] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | estimated_inverse | -0.0000 [-0.0024, +0.0024] | +0.0831 [+0.0800, +0.0862] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | none | -0.0017 [-0.0040, +0.0009] | -0.0037 [-0.0043, -0.0030] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | oracle | +0.0008 [-0.0017, +0.0029] | -0.0026 [-0.0034, -0.0019] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | wm_inverse | -0.0011 [-0.0029, +0.0004] | -0.0028 [-0.0033, -0.0022] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | wm_rollout | +0.0019 [-0.0005, +0.0047] | +0.0075 [+0.0065, +0.0085] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | estimated_inverse | -0.0007 [-0.0019, +0.0005] | +0.0878 [+0.0822, +0.0933] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | none | +0.0015 [-0.0000, +0.0030] | -0.0005 [-0.0008, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | oracle | -0.0019 [-0.0029, -0.0010] | -0.0005 [-0.0008, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | wm_inverse | +0.0006 [-0.0006, +0.0019] | -0.0001 [-0.0004, +0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | wm_rollout | -0.0009 [-0.0021, +0.0004] | +0.0061 [+0.0047, +0.0075] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | estimated_inverse | -0.0007 [-0.0018, +0.0002] | +0.0787 [+0.0761, +0.0815] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | none | -0.0002 [-0.0008, +0.0004] | -0.0005 [-0.0007, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | oracle | -0.0002 [-0.0008, +0.0004] | -0.0005 [-0.0007, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_inverse | -0.0002 [-0.0010, +0.0005] | -0.0001 [-0.0002, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_rollout | -0.0002 [-0.0007, +0.0003] | +0.0100 [+0.0093, +0.0107] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | estimated_inverse | +0.0015 [+0.0004, +0.0025] | +0.1554 [+0.1527, +0.1579] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | none | +0.0005 [-0.0002, +0.0013] | -0.0062 [-0.0067, -0.0056] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | oracle | +0.0005 [-0.0002, +0.0013] | -0.0062 [-0.0067, -0.0056] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | wm_inverse | +0.0008 [+0.0002, +0.0016] | -0.0017 [-0.0021, -0.0013] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | wm_rollout | +0.0019 [+0.0006, +0.0038] | +0.0325 [+0.0309, +0.0341] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | estimated_inverse | -0.0027 [-0.0042, -0.0014] | +0.0630 [+0.0605, +0.0651] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | none | -0.0011 [-0.0030, +0.0008] | -0.0496 [-0.0506, -0.0485] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | oracle | -0.0011 [-0.0030, +0.0008] | -0.0496 [-0.0506, -0.0485] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | wm_inverse | -0.0018 [-0.0037, +0.0002] | -0.0280 [-0.0289, -0.0270] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | wm_rollout | -0.0019 [-0.0034, -0.0002] | +0.0226 [+0.0194, +0.0262] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | estimated_inverse | -0.0011 [-0.0074, +0.0052] | +0.1067 [+0.0985, +0.1159] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | none | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | oracle | -0.0054 [-0.0077, -0.0029] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | wm_inverse | -0.0022 [-0.0043, -0.0005] | +0.0009 [+0.0007, +0.0010] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | wm_rollout | -0.0025 [-0.0057, +0.0015] | +0.0075 [+0.0059, +0.0091] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
