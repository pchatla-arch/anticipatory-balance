# LE-1: learned gain estimators versus RLS (recorded bench telemetry)

RLS replay check: max |replayed - logged| = 3.07e-06 over 27 estimated_inverse cells.

## Test split (seed 13000), mean over the four controller traces of each cell

| family | preset | rls fault err | mlp fault err | gru fault err | transformer fault err | rls settle | mlp settle | gru settle | transformer settle |
|---|---|---|---|---|---|---|---|---|---|
| gain_055 | declared | 0.0761 | 0.0727 | 0.0683 | 0.0848 | 20 | 19 | 12 | 30 |
| gain_055 | declared_fast | 0.0686 | 0.0667 | 0.0625 | 0.0788 | 18 | 18 | 10 | 30 |
| gain_055 | exact | 0.0237 | 0.0378 | 0.0257 | 0.0693 | 15 | 14 | 9 | 28 |
| gain_070_return | declared | 0.0820 | 0.0530 | 0.0502 | 0.0613 | 19 | 19 | 11 | 26 |
| gain_070_return | declared_fast | 0.0778 | 0.0493 | 0.0467 | 0.0573 | 17 | 16 | 8 | 28 |
| gain_070_return | exact | 0.0211 | 0.0317 | 0.0198 | 0.0536 | 14 | 12 | 6 | 27 |
| gain_070 | declared | 0.0753 | 0.0482 | 0.0428 | 0.0558 | 21 | 20 | 11 | 28 |
| gain_070 | declared_fast | 0.0723 | 0.0458 | 0.0407 | 0.0548 | 19 | 19 | 9 | 36 |
| gain_070 | exact | 0.0137 | 0.0269 | 0.0153 | 0.0539 | 14 | 14 | 8 | 26 |
| gain_085 | declared | 0.0707 | 0.0346 | 0.0279 | 0.0540 | 16 | 17 | 8 | 23 |
| gain_085 | declared_fast | 0.0692 | 0.0336 | 0.0268 | 0.0534 | 13 | 16 | 6 | 28 |
| gain_085 | exact | 0.0073 | 0.0193 | 0.0165 | 0.0493 | 10 | 11 | 4 | 24 |

## Healthy-plant deviation |ĝ − 1| on the test split (should be 0)

| family | preset | rls | mlp | gru | transformer |
|---|---|---|---|---|---|
| gain_055 | declared | 0.0706 | 0.0278 | 0.0268 | 0.0279 |
| gain_055 | declared_fast | 0.0731 | 0.0291 | 0.0279 | 0.0302 |
| gain_055 | exact | 0.0000 | 0.0113 | 0.0127 | 0.0268 |
| gain_070_return | declared | 0.0913 | 0.0511 | 0.0405 | 0.1158 |
| gain_070_return | declared_fast | 0.0882 | 0.0481 | 0.0376 | 0.1161 |
| gain_070_return | exact | 0.0232 | 0.0275 | 0.0219 | 0.1088 |
| gain_070 | declared | 0.0670 | 0.0279 | 0.0236 | 0.0277 |
| gain_070 | declared_fast | 0.0683 | 0.0289 | 0.0245 | 0.0296 |
| gain_070 | exact | 0.0000 | 0.0111 | 0.0125 | 0.0269 |
| gain_085 | declared | 0.0744 | 0.0288 | 0.0266 | 0.0288 |
| gain_085 | declared_fast | 0.0762 | 0.0302 | 0.0274 | 0.0303 |
| gain_085 | exact | 0.0000 | 0.0118 | 0.0140 | 0.0286 |

## Out-of-distribution confounds (development split; true gain is 1 throughout)

| family | preset | rls | mlp | gru | transformer |
|---|---|---|---|---|---|
| damping_x3 | declared | 0.0662 | 0.0377 | 0.0326 | 0.0681 |
| damping_x3 | declared_fast | 0.0661 | 0.0381 | 0.0326 | 0.0678 |
| damping_x3 | exact | 0.0000 | 0.0114 | 0.0125 | 0.0467 |
| sensor_bias | declared | 0.1925 | 0.1336 | 0.1113 | 0.1514 |
| sensor_bias | declared_fast | 0.1953 | 0.1341 | 0.1119 | 0.1526 |
| sensor_bias | exact | 0.1947 | 0.1371 | 0.1129 | 0.1710 |
| sensor_scale_080 | declared | 0.2270 | 0.1711 | 0.1590 | 0.1428 |
| sensor_scale_080 | declared_fast | 0.2293 | 0.1728 | 0.1607 | 0.1430 |
| sensor_scale_080 | exact | 0.1998 | 0.1729 | 0.1661 | 0.1391 |
| stale_telemetry | declared | 0.0661 | 0.0250 | 0.0200 | 0.0201 |
| stale_telemetry | declared_fast | 0.0661 | 0.0250 | 0.0200 | 0.0201 |
| stale_telemetry | exact | 0.0000 | 0.0098 | 0.0087 | 0.0187 |

## Confidence calibration on the test split (quartiles of predicted σ)

- mlp: Spearman(σ, |err|) = 0.582; σ∈[0.018,0.023] → |err| 0.0093; σ∈[0.023,0.041] → |err| 0.0177; σ∈[0.041,0.062] → |err| 0.0332; σ∈[0.062,1.000] → |err| 0.0884
- gru: Spearman(σ, |err|) = 0.598; σ∈[0.018,0.018] → |err| 0.0074; σ∈[0.018,0.028] → |err| 0.0097; σ∈[0.028,0.050] → |err| 0.0226; σ∈[0.050,1.000] → |err| 0.0845
- transformer: Spearman(σ, |err|) = 0.645; σ∈[0.018,0.021] → |err| 0.0122; σ∈[0.021,0.055] → |err| 0.0396; σ∈[0.055,0.087] → |err| 0.0748; σ∈[0.087,1.000] → |err| 0.1122

Training: {"mlp": 30, "gru": 40, "transformer": 30}; elapsed 18.8 min on CPU.
