# Adaptive execution bench: confirm split

Source a8452e337e955c359dd119586e6228c883ff40c5, physics warp, 300 control steps, schedule walk_turn_stop_resume, 64 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| damping_x3 | exact | estimated_inverse | 64 | 0.000 | 0.0317 | 0.0000 | 0.000 | — |
| damping_x3 | exact | heuristic_gate | 64 | 0.000 | 0.0318 | 0.0000 | 0.000 | — |
| damping_x3 | exact | none | 64 | 0.000 | 0.0317 | 0.0000 | 0.000 | — |
| damping_x3 | exact | oracle | 64 | 0.000 | 0.0318 | 0.0000 | 0.000 | — |
| damping_x3 | exact | wm_cautious | 64 | 0.000 | 0.0318 | 0.0013 | 0.000 | — |
| damping_x3 | exact | wm_inverse | 64 | 0.000 | 0.0318 | 0.0004 | 0.000 | — |
| damping_x3 | exact | wm_rollout | 64 | 0.000 | 0.0320 | 0.0013 | 0.000 | — |
| gain_055 | exact | estimated_inverse | 64 | 0.000 | 0.0370 | 0.0000 | 0.019 | — |
| gain_055 | exact | heuristic_gate | 64 | 0.328 | 0.9772 | 0.0000 | 0.026 | — |
| gain_055 | exact | none | 64 | 1.000 | 2.6458 | 0.0000 | 0.450 | — |
| gain_055 | exact | oracle | 64 | 0.000 | 0.0367 | 0.0000 | 0.450 | — |
| gain_055 | exact | wm_cautious | 64 | 0.000 | 0.0355 | 0.0013 | 0.018 | — |
| gain_055 | exact | wm_inverse | 64 | 0.000 | 0.1233 | 0.0004 | 0.019 | — |
| gain_055 | exact | wm_rollout | 64 | 0.000 | 0.0401 | 0.0011 | 0.018 | — |
| gain_070 | exact | estimated_inverse | 64 | 0.000 | 0.0328 | 0.0000 | 0.014 | — |
| gain_070 | exact | heuristic_gate | 64 | 0.000 | 0.0361 | 0.0000 | 0.014 | — |
| gain_070 | exact | none | 64 | 0.000 | 0.1024 | 0.0000 | 0.300 | — |
| gain_070 | exact | oracle | 64 | 0.000 | 0.0320 | 0.0000 | 0.300 | — |
| gain_070 | exact | wm_cautious | 64 | 0.000 | 0.0326 | 0.0012 | 0.013 | — |
| gain_070 | exact | wm_inverse | 64 | 0.000 | 0.0411 | 0.0004 | 0.014 | — |
| gain_070 | exact | wm_rollout | 64 | 0.000 | 0.0330 | 0.0011 | 0.014 | — |
| gain_070_return | exact | estimated_inverse | 64 | 0.000 | 0.0278 | 0.0080 | 0.022 | 28 |
| gain_070_return | exact | heuristic_gate | 64 | 0.000 | 0.0313 | 0.0043 | 0.023 | 11 |
| gain_070_return | exact | none | 64 | 0.000 | 0.0867 | 0.0000 | 0.300 | 0 |
| gain_070_return | exact | oracle | 64 | 0.000 | 0.0277 | 0.0010 | 0.300 | 2 |
| gain_070_return | exact | wm_cautious | 64 | 0.000 | 0.0280 | 0.0042 | 0.021 | 9 |
| gain_070_return | exact | wm_inverse | 64 | 0.000 | 0.0351 | 0.0010 | 0.023 | 2 |
| gain_070_return | exact | wm_rollout | 64 | 0.000 | 0.0280 | 0.0040 | 0.022 | 8 |
| gain_085 | exact | estimated_inverse | 64 | 0.000 | 0.0273 | 0.0000 | 0.008 | — |
| gain_085 | exact | heuristic_gate | 64 | 0.000 | 0.0274 | 0.0000 | 0.008 | — |
| gain_085 | exact | none | 64 | 0.000 | 0.0310 | 0.0000 | 0.150 | — |
| gain_085 | exact | oracle | 64 | 0.000 | 0.0269 | 0.0000 | 0.150 | — |
| gain_085 | exact | wm_cautious | 64 | 0.000 | 0.0273 | 0.0013 | 0.007 | — |
| gain_085 | exact | wm_inverse | 64 | 0.000 | 0.0293 | 0.0004 | 0.008 | — |
| gain_085 | exact | wm_rollout | 64 | 0.000 | 0.0275 | 0.0012 | 0.007 | — |
| healthy | exact | estimated_inverse | 64 | 0.000 | 0.0275 | 0.0000 | 0.000 | — |
| healthy | exact | heuristic_gate | 64 | 0.000 | 0.0275 | 0.0000 | 0.000 | — |
| healthy | exact | none | 64 | 0.000 | 0.0276 | 0.0000 | 0.000 | — |
| healthy | exact | oracle | 64 | 0.000 | 0.0275 | 0.0000 | 0.000 | — |
| healthy | exact | wm_cautious | 64 | 0.000 | 0.0275 | 0.0013 | 0.000 | — |
| healthy | exact | wm_inverse | 64 | 0.000 | 0.0276 | 0.0004 | 0.000 | — |
| healthy | exact | wm_rollout | 64 | 0.000 | 0.0275 | 0.0013 | 0.000 | — |
| sensor_bias | exact | estimated_inverse | 64 | 0.000 | 0.0255 | 0.1601 | 0.000 | — |
| sensor_bias | exact | heuristic_gate | 64 | 0.000 | 0.0261 | 0.0144 | 0.000 | — |
| sensor_bias | exact | none | 64 | 0.000 | 0.0266 | 0.0000 | 0.000 | — |
| sensor_bias | exact | oracle | 64 | 0.000 | 0.0265 | 0.0000 | 0.000 | — |
| sensor_bias | exact | wm_cautious | 64 | 0.000 | 0.0254 | 0.0390 | 0.000 | — |
| sensor_bias | exact | wm_inverse | 64 | 0.000 | 0.0264 | 0.0098 | 0.000 | — |
| sensor_bias | exact | wm_rollout | 64 | 0.000 | 0.0253 | 0.0399 | 0.000 | — |
| sensor_scale_080 | exact | estimated_inverse | 64 | 0.000 | 0.0272 | 0.0808 | 0.000 | — |
| sensor_scale_080 | exact | heuristic_gate | 64 | 0.000 | 0.0273 | 0.0782 | 0.000 | — |
| sensor_scale_080 | exact | none | 64 | 0.000 | 0.0277 | 0.0000 | 0.000 | — |
| sensor_scale_080 | exact | oracle | 64 | 0.000 | 0.0276 | 0.0000 | 0.000 | — |
| sensor_scale_080 | exact | wm_cautious | 64 | 0.000 | 0.0266 | 0.0767 | 0.000 | — |
| sensor_scale_080 | exact | wm_inverse | 64 | 0.000 | 0.0269 | 0.0291 | 0.000 | — |
| sensor_scale_080 | exact | wm_rollout | 64 | 0.000 | 0.0261 | 0.0755 | 0.000 | — |
| stale_telemetry | exact | estimated_inverse | 64 | 0.000 | 0.0348 | 0.0000 | 0.027 | — |
| stale_telemetry | exact | heuristic_gate | 64 | 0.000 | 0.1068 | 0.0000 | 0.027 | — |
| stale_telemetry | exact | none | 64 | 0.000 | 0.1079 | 0.0000 | 0.300 | — |
| stale_telemetry | exact | oracle | 64 | 0.000 | 0.0308 | 0.0000 | 0.300 | — |
| stale_telemetry | exact | wm_cautious | 64 | 0.016 | 0.0843 | 0.0050 | 0.028 | — |
| stale_telemetry | exact | wm_inverse | 64 | 0.000 | 0.0814 | 0.0006 | 0.027 | — |
| stale_telemetry | exact | wm_rollout | 64 | 0.000 | 0.0512 | 0.0051 | 0.027 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| damping_x3 | exact | estimated_inverse | -0.0000 [-0.0003, +0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | none | -0.0001 [-0.0003, +0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | oracle | +0.0000 [-0.0001, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | wm_cautious | +0.0000 [-0.0002, +0.0003] | +0.0013 [+0.0013, +0.0013] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | wm_inverse | +0.0000 [-0.0002, +0.0002] | +0.0004 [+0.0004, +0.0004] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | exact | wm_rollout | +0.0002 [-0.0000, +0.0004] | +0.0013 [+0.0012, +0.0013] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | exact | estimated_inverse | -0.9403 [-1.2382, -0.6468] | +0.0000 [+0.0000, +0.0000] | -0.3281 [-0.4379, -0.2188] |
| gain_055 | exact | none | +1.6686 [+1.4100, +1.9272] | +0.0000 [+0.0000, +0.0000] | +0.6719 [+0.5621, +0.7812] |
| gain_055 | exact | oracle | -0.9405 [-1.2398, -0.6479] | +0.0000 [+0.0000, +0.0000] | -0.3281 [-0.4379, -0.2188] |
| gain_055 | exact | wm_cautious | -0.9417 [-1.2400, -0.6490] | +0.0013 [+0.0012, +0.0013] | -0.3281 [-0.4379, -0.2188] |
| gain_055 | exact | wm_inverse | -0.8539 [-1.1393, -0.5694] | +0.0004 [+0.0003, +0.0004] | -0.3281 [-0.4379, -0.2188] |
| gain_055 | exact | wm_rollout | -0.9372 [-1.2353, -0.6447] | +0.0011 [+0.0011, +0.0012] | -0.3281 [-0.4379, -0.2188] |
| gain_070 | exact | estimated_inverse | -0.0033 [-0.0043, -0.0025] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | none | +0.0663 [+0.0579, +0.0748] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | oracle | -0.0041 [-0.0051, -0.0031] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | wm_cautious | -0.0035 [-0.0045, -0.0026] | +0.0012 [+0.0012, +0.0013] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | wm_inverse | +0.0049 [+0.0034, +0.0066] | +0.0004 [+0.0003, +0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | exact | wm_rollout | -0.0032 [-0.0043, -0.0021] | +0.0011 [+0.0011, +0.0012] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | estimated_inverse | -0.0035 [-0.0046, -0.0026] | +0.0037 [+0.0036, +0.0039] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | none | +0.0555 [+0.0464, +0.0656] | -0.0043 [-0.0045, -0.0041] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | oracle | -0.0036 [-0.0048, -0.0025] | -0.0033 [-0.0034, -0.0031] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | wm_cautious | -0.0033 [-0.0045, -0.0022] | -0.0001 [-0.0002, +0.0001] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | wm_inverse | +0.0038 [+0.0025, +0.0052] | -0.0032 [-0.0034, -0.0031] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | exact | wm_rollout | -0.0033 [-0.0044, -0.0023] | -0.0003 [-0.0004, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | estimated_inverse | -0.0001 [-0.0003, +0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | none | +0.0037 [+0.0028, +0.0046] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | oracle | -0.0005 [-0.0007, -0.0003] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | wm_cautious | -0.0001 [-0.0003, +0.0001] | +0.0013 [+0.0012, +0.0013] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | wm_inverse | +0.0019 [+0.0014, +0.0024] | +0.0004 [+0.0004, +0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | exact | wm_rollout | +0.0001 [-0.0001, +0.0004] | +0.0012 [+0.0011, +0.0012] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | estimated_inverse | -0.0000 [-0.0002, +0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | none | +0.0001 [-0.0001, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | oracle | -0.0000 [-0.0002, +0.0001] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | wm_cautious | +0.0000 [-0.0003, +0.0004] | +0.0013 [+0.0013, +0.0014] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | wm_inverse | +0.0001 [-0.0001, +0.0002] | +0.0004 [+0.0004, +0.0004] | +0.0000 [+0.0000, +0.0000] |
| healthy | exact | wm_rollout | -0.0000 [-0.0002, +0.0001] | +0.0013 [+0.0013, +0.0013] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | estimated_inverse | -0.0005 [-0.0011, -0.0000] | +0.1458 [+0.1448, +0.1468] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | none | +0.0005 [+0.0003, +0.0008] | -0.0144 [-0.0147, -0.0140] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | oracle | +0.0005 [+0.0001, +0.0008] | -0.0144 [-0.0147, -0.0140] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | wm_cautious | -0.0007 [-0.0010, -0.0005] | +0.0246 [+0.0238, +0.0254] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | wm_inverse | +0.0003 [+0.0000, +0.0006] | -0.0046 [-0.0050, -0.0041] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | exact | wm_rollout | -0.0008 [-0.0012, -0.0004] | +0.0255 [+0.0247, +0.0264] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | estimated_inverse | -0.0000 [-0.0005, +0.0004] | +0.0025 [+0.0023, +0.0027] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | none | +0.0004 [-0.0009, +0.0015] | -0.0782 [-0.0790, -0.0775] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | oracle | +0.0003 [-0.0011, +0.0014] | -0.0782 [-0.0790, -0.0775] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | wm_cautious | -0.0006 [-0.0011, -0.0000] | -0.0015 [-0.0018, -0.0013] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | wm_inverse | -0.0004 [-0.0012, +0.0006] | -0.0492 [-0.0497, -0.0486] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | exact | wm_rollout | -0.0011 [-0.0017, -0.0005] | -0.0027 [-0.0030, -0.0023] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | estimated_inverse | -0.0721 [-0.0819, -0.0624] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | none | +0.0011 [-0.0002, +0.0025] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | oracle | -0.0760 [-0.0862, -0.0660] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | wm_cautious | -0.0225 [-0.0786, +0.0816] | +0.0050 [+0.0047, +0.0054] | +0.0156 [+0.0000, +0.0469] |
| stale_telemetry | exact | wm_inverse | -0.0254 [-0.0309, -0.0203] | +0.0006 [+0.0006, +0.0007] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | exact | wm_rollout | -0.0556 [-0.0648, -0.0466] | +0.0051 [+0.0047, +0.0056] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
