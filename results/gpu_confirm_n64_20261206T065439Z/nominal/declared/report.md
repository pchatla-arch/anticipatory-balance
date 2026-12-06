# Adaptive execution bench: confirm split

Source a8452e337e955c359dd119586e6228c883ff40c5, physics warp, 300 control steps, schedule walk_turn_stop_resume, 64 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| damping_x3 | declared | estimated_inverse | 64 | 0.000 | 0.0318 | 0.0806 | 0.000 | — |
| damping_x3 | declared | heuristic_gate | 64 | 0.000 | 0.0319 | 0.0004 | 0.000 | — |
| damping_x3 | declared | none | 64 | 0.000 | 0.0318 | 0.0000 | 0.000 | — |
| damping_x3 | declared | oracle | 64 | 0.000 | 0.0317 | 0.0000 | 0.000 | — |
| damping_x3 | declared | wm_cautious | 64 | 0.000 | 0.0312 | 0.0161 | 0.000 | — |
| damping_x3 | declared | wm_inverse | 64 | 0.000 | 0.0316 | 0.0005 | 0.000 | — |
| damping_x3 | declared | wm_rollout | 64 | 0.000 | 0.0311 | 0.0176 | 0.000 | — |
| gain_055 | declared | estimated_inverse | 64 | 0.000 | 0.0416 | 0.0766 | 0.075 | — |
| gain_055 | declared | heuristic_gate | 64 | 0.844 | 2.1671 | 0.0005 | 0.088 | — |
| gain_055 | declared | none | 64 | 1.000 | 2.6467 | 0.0000 | 0.450 | — |
| gain_055 | declared | oracle | 64 | 0.000 | 0.0362 | 0.0000 | 0.450 | — |
| gain_055 | declared | wm_cautious | 64 | 0.000 | 0.0447 | 0.0049 | 0.076 | — |
| gain_055 | declared | wm_inverse | 64 | 0.781 | 1.7021 | 0.0004 | 0.078 | — |
| gain_055 | declared | wm_rollout | 64 | 0.000 | 0.0546 | 0.0053 | 0.073 | — |
| gain_070 | declared | estimated_inverse | 64 | 0.000 | 0.0331 | 0.0770 | 0.075 | — |
| gain_070 | declared | heuristic_gate | 64 | 0.000 | 0.0432 | 0.0004 | 0.078 | — |
| gain_070 | declared | none | 64 | 0.000 | 0.1044 | 0.0000 | 0.300 | — |
| gain_070 | declared | oracle | 64 | 0.000 | 0.0319 | 0.0000 | 0.300 | — |
| gain_070 | declared | wm_cautious | 64 | 0.000 | 0.0325 | 0.0048 | 0.076 | — |
| gain_070 | declared | wm_inverse | 64 | 0.000 | 0.0634 | 0.0004 | 0.076 | — |
| gain_070 | declared | wm_rollout | 64 | 0.000 | 0.0342 | 0.0051 | 0.076 | — |
| gain_070_return | declared | estimated_inverse | 64 | 0.000 | 0.0284 | 0.0792 | 0.085 | 93 |
| gain_070_return | declared | heuristic_gate | 64 | 0.000 | 0.0373 | 0.0039 | 0.087 | 4 |
| gain_070_return | declared | none | 64 | 0.000 | 0.0863 | 0.0000 | 0.300 | 0 |
| gain_070_return | declared | oracle | 64 | 0.000 | 0.0278 | 0.0010 | 0.300 | 2 |
| gain_070_return | declared | wm_cautious | 64 | 0.000 | 0.0280 | 0.0141 | 0.084 | 27 |
| gain_070_return | declared | wm_inverse | 64 | 0.000 | 0.0517 | 0.0013 | 0.086 | 3 |
| gain_070_return | declared | wm_rollout | 64 | 0.000 | 0.0295 | 0.0149 | 0.085 | 24 |
| gain_085 | declared | estimated_inverse | 64 | 0.000 | 0.0276 | 0.0768 | 0.071 | — |
| gain_085 | declared | heuristic_gate | 64 | 0.000 | 0.0290 | 0.0005 | 0.074 | — |
| gain_085 | declared | none | 64 | 0.000 | 0.0312 | 0.0000 | 0.150 | — |
| gain_085 | declared | oracle | 64 | 0.000 | 0.0271 | 0.0000 | 0.150 | — |
| gain_085 | declared | wm_cautious | 64 | 0.000 | 0.0273 | 0.0047 | 0.071 | — |
| gain_085 | declared | wm_inverse | 64 | 0.000 | 0.0306 | 0.0004 | 0.075 | — |
| gain_085 | declared | wm_rollout | 64 | 0.000 | 0.0278 | 0.0051 | 0.072 | — |
| healthy | declared | estimated_inverse | 64 | 0.000 | 0.0277 | 0.0778 | 0.000 | — |
| healthy | declared | heuristic_gate | 64 | 0.000 | 0.0275 | 0.0005 | 0.000 | — |
| healthy | declared | none | 64 | 0.000 | 0.0275 | 0.0000 | 0.000 | — |
| healthy | declared | oracle | 64 | 0.000 | 0.0275 | 0.0000 | 0.000 | — |
| healthy | declared | wm_cautious | 64 | 0.000 | 0.0274 | 0.0133 | 0.000 | — |
| healthy | declared | wm_inverse | 64 | 0.000 | 0.0274 | 0.0005 | 0.000 | — |
| healthy | declared | wm_rollout | 64 | 0.000 | 0.0275 | 0.0139 | 0.000 | — |
| sensor_bias | declared | estimated_inverse | 64 | 0.000 | 0.0255 | 0.1565 | 0.000 | — |
| sensor_bias | declared | heuristic_gate | 64 | 0.000 | 0.0260 | 0.0086 | 0.000 | — |
| sensor_bias | declared | none | 64 | 0.000 | 0.0264 | 0.0000 | 0.000 | — |
| sensor_bias | declared | oracle | 64 | 0.000 | 0.0263 | 0.0000 | 0.000 | — |
| sensor_bias | declared | wm_cautious | 64 | 0.000 | 0.0258 | 0.0364 | 0.000 | — |
| sensor_bias | declared | wm_inverse | 64 | 0.000 | 0.0265 | 0.0051 | 0.000 | — |
| sensor_bias | declared | wm_rollout | 64 | 0.000 | 0.0259 | 0.0359 | 0.000 | — |
| sensor_scale_080 | declared | estimated_inverse | 64 | 0.000 | 0.0282 | 0.1075 | 0.000 | — |
| sensor_scale_080 | declared | heuristic_gate | 64 | 0.000 | 0.0290 | 0.0452 | 0.000 | — |
| sensor_scale_080 | declared | none | 64 | 0.000 | 0.0275 | 0.0000 | 0.000 | — |
| sensor_scale_080 | declared | oracle | 64 | 0.000 | 0.0277 | 0.0000 | 0.000 | — |
| sensor_scale_080 | declared | wm_cautious | 64 | 0.000 | 0.0268 | 0.0781 | 0.000 | — |
| sensor_scale_080 | declared | wm_inverse | 64 | 0.000 | 0.0273 | 0.0206 | 0.000 | — |
| sensor_scale_080 | declared | wm_rollout | 64 | 0.000 | 0.0270 | 0.0727 | 0.000 | — |
| stale_telemetry | declared | estimated_inverse | 64 | 0.000 | 0.0370 | 0.1011 | 0.081 | — |
| stale_telemetry | declared | heuristic_gate | 64 | 0.000 | 0.1072 | 0.0000 | 0.082 | — |
| stale_telemetry | declared | none | 64 | 0.000 | 0.1065 | 0.0000 | 0.300 | — |
| stale_telemetry | declared | oracle | 64 | 0.000 | 0.0304 | 0.0000 | 0.300 | — |
| stale_telemetry | declared | wm_cautious | 64 | 0.031 | 0.1325 | 0.0079 | 0.085 | — |
| stale_telemetry | declared | wm_inverse | 64 | 0.000 | 0.0827 | 0.0007 | 0.083 | — |
| stale_telemetry | declared | wm_rollout | 64 | 0.000 | 0.0537 | 0.0073 | 0.083 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| damping_x3 | declared | estimated_inverse | -0.0001 [-0.0008, +0.0004] | +0.0802 [+0.0790, +0.0814] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | none | -0.0001 [-0.0004, +0.0001] | -0.0004 [-0.0004, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | oracle | -0.0002 [-0.0005, +0.0001] | -0.0004 [-0.0004, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | wm_cautious | -0.0007 [-0.0010, -0.0004] | +0.0157 [+0.0151, +0.0162] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | wm_inverse | -0.0003 [-0.0012, +0.0003] | +0.0001 [+0.0001, +0.0002] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | wm_rollout | -0.0008 [-0.0016, -0.0003] | +0.0172 [+0.0165, +0.0179] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | estimated_inverse | -2.1255 [-2.3487, -1.8923] | +0.0761 [+0.0746, +0.0775] | -0.8438 [-0.9219, -0.7500] |
| gain_055 | declared | none | +0.4797 [+0.3177, +0.6490] | -0.0005 [-0.0006, -0.0004] | +0.1562 [+0.0781, +0.2500] |
| gain_055 | declared | oracle | -2.1308 [-2.3550, -1.8969] | -0.0005 [-0.0006, -0.0004] | -0.8438 [-0.9219, -0.7500] |
| gain_055 | declared | wm_cautious | -2.1224 [-2.3430, -1.8899] | +0.0044 [+0.0041, +0.0047] | -0.8438 [-0.9219, -0.7500] |
| gain_055 | declared | wm_inverse | -0.4650 [-0.6466, -0.3016] | -0.0001 [-0.0002, -0.0001] | -0.0625 [-0.1719, +0.0469] |
| gain_055 | declared | wm_rollout | -2.1125 [-2.3348, -1.8808] | +0.0047 [+0.0044, +0.0051] | -0.8438 [-0.9219, -0.7500] |
| gain_070 | declared | estimated_inverse | -0.0102 [-0.0123, -0.0080] | +0.0765 [+0.0749, +0.0782] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | none | +0.0612 [+0.0529, +0.0702] | -0.0004 [-0.0005, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | oracle | -0.0113 [-0.0135, -0.0092] | -0.0004 [-0.0005, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | wm_cautious | -0.0107 [-0.0129, -0.0085] | +0.0043 [+0.0040, +0.0048] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | wm_inverse | +0.0201 [+0.0172, +0.0233] | -0.0000 [-0.0002, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | wm_rollout | -0.0090 [-0.0112, -0.0068] | +0.0047 [+0.0042, +0.0051] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | estimated_inverse | -0.0090 [-0.0107, -0.0073] | +0.0753 [+0.0740, +0.0766] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | none | +0.0490 [+0.0407, +0.0580] | -0.0039 [-0.0042, -0.0036] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | oracle | -0.0096 [-0.0116, -0.0078] | -0.0029 [-0.0032, -0.0026] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | wm_cautious | -0.0093 [-0.0112, -0.0076] | +0.0103 [+0.0097, +0.0109] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | wm_inverse | +0.0144 [+0.0117, +0.0173] | -0.0026 [-0.0029, -0.0023] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | wm_rollout | -0.0079 [-0.0098, -0.0062] | +0.0110 [+0.0103, +0.0117] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | estimated_inverse | -0.0014 [-0.0019, -0.0009] | +0.0763 [+0.0745, +0.0781] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | none | +0.0023 [+0.0016, +0.0030] | -0.0005 [-0.0006, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | oracle | -0.0019 [-0.0025, -0.0013] | -0.0005 [-0.0006, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | wm_cautious | -0.0016 [-0.0022, -0.0011] | +0.0042 [+0.0038, +0.0046] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | wm_inverse | +0.0017 [+0.0010, +0.0023] | -0.0001 [-0.0002, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | wm_rollout | -0.0011 [-0.0017, -0.0006] | +0.0046 [+0.0041, +0.0050] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | estimated_inverse | +0.0002 [-0.0001, +0.0005] | +0.0773 [+0.0762, +0.0785] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | none | -0.0000 [-0.0002, +0.0001] | -0.0005 [-0.0005, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | oracle | +0.0000 [-0.0001, +0.0002] | -0.0005 [-0.0005, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_cautious | -0.0001 [-0.0004, +0.0001] | +0.0128 [+0.0123, +0.0132] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_inverse | -0.0001 [-0.0003, +0.0001] | -0.0000 [-0.0001, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | wm_rollout | -0.0000 [-0.0003, +0.0002] | +0.0135 [+0.0129, +0.0140] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | estimated_inverse | -0.0005 [-0.0011, +0.0000] | +0.1479 [+0.1471, +0.1488] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | none | +0.0004 [+0.0002, +0.0006] | -0.0086 [-0.0089, -0.0083] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | oracle | +0.0003 [+0.0001, +0.0005] | -0.0086 [-0.0089, -0.0083] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | wm_cautious | -0.0002 [-0.0007, +0.0004] | +0.0278 [+0.0271, +0.0285] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | wm_inverse | +0.0005 [+0.0001, +0.0009] | -0.0035 [-0.0038, -0.0032] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | wm_rollout | -0.0001 [-0.0005, +0.0004] | +0.0274 [+0.0266, +0.0282] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | estimated_inverse | -0.0008 [-0.0019, +0.0000] | +0.0623 [+0.0611, +0.0635] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | none | -0.0015 [-0.0031, -0.0002] | -0.0452 [-0.0460, -0.0445] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | oracle | -0.0013 [-0.0029, -0.0000] | -0.0452 [-0.0460, -0.0445] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | wm_cautious | -0.0022 [-0.0032, -0.0012] | +0.0328 [+0.0320, +0.0336] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | wm_inverse | -0.0017 [-0.0031, -0.0006] | -0.0246 [-0.0253, -0.0240] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | wm_rollout | -0.0020 [-0.0029, -0.0011] | +0.0274 [+0.0266, +0.0283] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | estimated_inverse | -0.0702 [-0.0806, -0.0601] | +0.1011 [+0.0984, +0.1038] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | none | -0.0006 [-0.0021, +0.0007] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | oracle | -0.0767 [-0.0875, -0.0664] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | wm_cautious | +0.0253 [-0.0747, +0.1725] | +0.0079 [+0.0072, +0.0086] | +0.0312 [+0.0000, +0.0781] |
| stale_telemetry | declared | wm_inverse | -0.0245 [-0.0304, -0.0190] | +0.0007 [+0.0006, +0.0007] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | wm_rollout | -0.0535 [-0.0629, -0.0445] | +0.0073 [+0.0066, +0.0079] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
