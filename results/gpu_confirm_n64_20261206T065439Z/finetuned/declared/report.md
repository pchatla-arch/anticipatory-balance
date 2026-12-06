# Adaptive execution bench: confirm split

Source a8452e337e955c359dd119586e6228c883ff40c5, physics warp, 300 control steps, schedule walk_turn_stop_resume, 64 episodes per cell.

| Family | Telemetry | Method | n | Falls | Post-fault loss | Harmful offset (rad) | Gain error | Withdrawal (steps) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| damping_x3 | declared | estimated_inverse | 64 | 0.000 | 0.0319 | 0.0800 | 0.000 | — |
| damping_x3 | declared | heuristic_gate | 64 | 0.000 | 0.0317 | 0.0003 | 0.000 | — |
| damping_x3 | declared | none | 64 | 0.000 | 0.0319 | 0.0000 | 0.000 | — |
| damping_x3 | declared | oracle | 64 | 0.000 | 0.0317 | 0.0000 | 0.000 | — |
| gain_055 | declared | estimated_inverse | 64 | 0.000 | 0.0386 | 0.0805 | 0.076 | — |
| gain_055 | declared | heuristic_gate | 64 | 0.000 | 0.0455 | 0.0003 | 0.078 | — |
| gain_055 | declared | none | 64 | 0.000 | 0.0512 | 0.0000 | 0.450 | — |
| gain_055 | declared | oracle | 64 | 0.000 | 0.0354 | 0.0000 | 0.450 | — |
| gain_070 | declared | estimated_inverse | 64 | 0.000 | 0.0374 | 0.0789 | 0.076 | — |
| gain_070 | declared | heuristic_gate | 64 | 0.000 | 0.0380 | 0.0003 | 0.077 | — |
| gain_070 | declared | none | 64 | 0.000 | 0.0368 | 0.0000 | 0.300 | — |
| gain_070 | declared | oracle | 64 | 0.000 | 0.0361 | 0.0000 | 0.300 | — |
| gain_070_return | declared | estimated_inverse | 64 | 0.000 | 0.0314 | 0.0807 | 0.083 | — |
| gain_070_return | declared | heuristic_gate | 64 | 0.000 | 0.0336 | 0.0039 | 0.084 | 5 |
| gain_070_return | declared | none | 64 | 0.000 | 0.0330 | 0.0000 | 0.300 | 0 |
| gain_070_return | declared | oracle | 64 | 0.000 | 0.0314 | 0.0010 | 0.300 | 2 |
| gain_085 | declared | estimated_inverse | 64 | 0.000 | 0.0316 | 0.0798 | 0.071 | — |
| gain_085 | declared | heuristic_gate | 64 | 0.000 | 0.0335 | 0.0005 | 0.075 | — |
| gain_085 | declared | none | 64 | 0.000 | 0.0337 | 0.0000 | 0.150 | — |
| gain_085 | declared | oracle | 64 | 0.000 | 0.0312 | 0.0000 | 0.150 | — |
| healthy | declared | estimated_inverse | 64 | 0.000 | 0.0318 | 0.0787 | 0.000 | — |
| healthy | declared | heuristic_gate | 64 | 0.000 | 0.0318 | 0.0004 | 0.000 | — |
| healthy | declared | none | 64 | 0.000 | 0.0318 | 0.0000 | 0.000 | — |
| healthy | declared | oracle | 64 | 0.000 | 0.0318 | 0.0000 | 0.000 | — |
| sensor_bias | declared | estimated_inverse | 64 | 0.000 | 0.0330 | 0.1551 | 0.000 | — |
| sensor_bias | declared | heuristic_gate | 64 | 0.000 | 0.0311 | 0.0092 | 0.000 | — |
| sensor_bias | declared | none | 64 | 0.000 | 0.0308 | 0.0000 | 0.000 | — |
| sensor_bias | declared | oracle | 64 | 0.000 | 0.0307 | 0.0000 | 0.000 | — |
| sensor_scale_080 | declared | estimated_inverse | 64 | 0.000 | 0.0316 | 0.1061 | 0.000 | — |
| sensor_scale_080 | declared | heuristic_gate | 64 | 0.000 | 0.0323 | 0.0438 | 0.000 | — |
| sensor_scale_080 | declared | none | 64 | 0.000 | 0.0322 | 0.0000 | 0.000 | — |
| sensor_scale_080 | declared | oracle | 64 | 0.000 | 0.0326 | 0.0000 | 0.000 | — |
| stale_telemetry | declared | estimated_inverse | 64 | 0.000 | 0.0373 | 0.1045 | 0.082 | — |
| stale_telemetry | declared | heuristic_gate | 64 | 0.000 | 0.0351 | 0.0000 | 0.083 | — |
| stale_telemetry | declared | none | 64 | 0.000 | 0.0350 | 0.0000 | 0.300 | — |
| stale_telemetry | declared | oracle | 64 | 0.000 | 0.0332 | 0.0000 | 0.300 | — |

Paired differences are method minus `heuristic_gate` on identical scenarios and sensor draws (95% bootstrap intervals).

| Family | Telemetry | Method | Δ loss [CI] | Δ harmful offset [CI] | Δ fall rate [CI] |
|---|---|---|---|---|---|
| damping_x3 | declared | estimated_inverse | +0.0001 [-0.0004, +0.0006] | +0.0797 [+0.0785, +0.0808] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | none | +0.0001 [-0.0002, +0.0005] | -0.0003 [-0.0003, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| damping_x3 | declared | oracle | -0.0001 [-0.0002, +0.0001] | -0.0003 [-0.0003, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | estimated_inverse | -0.0069 [-0.0130, -0.0014] | +0.0801 [+0.0785, +0.0818] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | none | +0.0057 [-0.0038, +0.0198] | -0.0003 [-0.0004, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_055 | declared | oracle | -0.0101 [-0.0157, -0.0053] | -0.0003 [-0.0004, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | estimated_inverse | -0.0007 [-0.0018, +0.0004] | +0.0786 [+0.0766, +0.0806] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | none | -0.0013 [-0.0032, +0.0006] | -0.0003 [-0.0003, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_070 | declared | oracle | -0.0019 [-0.0030, -0.0007] | -0.0003 [-0.0003, -0.0002] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | estimated_inverse | -0.0022 [-0.0032, -0.0012] | +0.0769 [+0.0755, +0.0782] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | none | -0.0006 [-0.0015, +0.0004] | -0.0039 [-0.0041, -0.0036] | +0.0000 [+0.0000, +0.0000] |
| gain_070_return | declared | oracle | -0.0022 [-0.0032, -0.0012] | -0.0029 [-0.0032, -0.0026] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | estimated_inverse | -0.0018 [-0.0024, -0.0013] | +0.0793 [+0.0776, +0.0812] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | none | +0.0003 [-0.0002, +0.0008] | -0.0005 [-0.0006, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| gain_085 | declared | oracle | -0.0022 [-0.0028, -0.0017] | -0.0005 [-0.0006, -0.0004] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | estimated_inverse | +0.0000 [-0.0004, +0.0004] | +0.0784 [+0.0772, +0.0795] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | none | +0.0001 [-0.0001, +0.0003] | -0.0004 [-0.0004, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| healthy | declared | oracle | +0.0000 [-0.0002, +0.0002] | -0.0004 [-0.0004, -0.0003] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | estimated_inverse | +0.0019 [+0.0011, +0.0026] | +0.1460 [+0.1447, +0.1472] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | none | -0.0003 [-0.0006, +0.0000] | -0.0092 [-0.0095, -0.0088] | +0.0000 [+0.0000, +0.0000] |
| sensor_bias | declared | oracle | -0.0005 [-0.0009, -0.0001] | -0.0092 [-0.0095, -0.0088] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | estimated_inverse | -0.0006 [-0.0014, +0.0001] | +0.0623 [+0.0611, +0.0636] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | none | -0.0001 [-0.0008, +0.0006] | -0.0438 [-0.0445, -0.0432] | +0.0000 [+0.0000, +0.0000] |
| sensor_scale_080 | declared | oracle | +0.0004 [-0.0004, +0.0013] | -0.0438 [-0.0445, -0.0432] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | estimated_inverse | +0.0022 [-0.0005, +0.0050] | +0.1045 [+0.1019, +0.1070] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | none | -0.0001 [-0.0005, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |
| stale_telemetry | declared | oracle | -0.0019 [-0.0040, +0.0002] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

Loss: capped planar-velocity error over the post-onset horizon, failure charged 4 (m/s)^2 for the remaining steps. Harmful offset: mean |effective correction| while the plant is healthy. Methods never receive the injected gain, onset or return step; the oracle does.
