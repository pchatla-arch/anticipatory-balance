# FM-1: learned forward-model residual as a fault detector

CUSUM thresholds (one false alarm per hundred healthy servo-episodes): fm_gru 18.52, unit_gain 372.25; k = 0.5.

## Test split: median detection delay in ticks after onset (p90) · false alarms before onset · missed

| family | preset | fm_gru | unit_gain | rls_band | gate_apply |
|---|---|---|---|---|---|
| gain_055 | declared | 85 (128) · FA 0.021 · miss 0.71 | – | 4 (13) · FA 0.198 · miss 0.00 | 34 (69) · FA 0.000 · miss 0.22 |
| gain_055 | declared_fast | 80 (122) · FA 0.018 · miss 0.66 | 173 (173) · FA 0.000 · miss 1.00 | 2 (10) · FA 0.203 · miss 0.00 | 33 (70) · FA 0.010 · miss 0.19 |
| gain_055 | exact | 64 (121) · FA 0.052 · miss 0.64 | – | 2 (10) · FA 0.000 · miss 0.00 | 29 (38) · FA 0.000 · miss 0.00 |
| gain_070_return | declared | 91 (130) · FA 0.055 · miss 0.90 | 160 (164) · FA 0.000 · miss 0.99 | 5 (15) · FA 0.216 · miss 0.00 | 27 (53) · FA 0.000 · miss 0.24 |
| gain_070_return | declared_fast | 92 (131) · FA 0.055 · miss 0.91 | 189 (192) · FA 0.000 · miss 0.99 | 3 (13) · FA 0.190 · miss 0.00 | 24 (55) · FA 0.000 · miss 0.23 |
| gain_070_return | exact | 42 (103) · FA 0.125 · miss 0.82 | – | 3 (13) · FA 0.000 · miss 0.00 | 21 (30) · FA 0.000 · miss 0.00 |
| gain_070 | declared | 78 (141) · FA 0.034 · miss 0.92 | 177 (177) · FA 0.000 · miss 1.00 | 6 (15) · FA 0.229 · miss 0.00 | 28 (69) · FA 0.000 · miss 0.18 |
| gain_070 | declared_fast | 49 (109) · FA 0.031 · miss 0.94 | 176 (187) · FA 0.000 · miss 0.99 | 4 (12) · FA 0.201 · miss 0.00 | 26 (75) · FA 0.000 · miss 0.18 |
| gain_070 | exact | 50 (80) · FA 0.076 · miss 0.86 | – | 4 (11) · FA 0.000 · miss 0.00 | 19 (30) · FA 0.000 · miss 0.00 |
| gain_085 | declared | 65 (131) · FA 0.021 · miss 0.94 | 150 (165) · FA 0.000 · miss 0.98 | 14 (24) · FA 0.266 · miss 0.00 | 17 (64) · FA 0.000 · miss 0.19 |
| gain_085 | declared_fast | 70 (131) · FA 0.018 · miss 0.95 | 134 (144) · FA 0.000 · miss 0.99 | 11 (22) · FA 0.247 · miss 0.00 | 14 (52) · FA 0.010 · miss 0.18 |
| gain_085 | exact | 17 (133) · FA 0.062 · miss 0.83 | – | 10 (22) · FA 0.000 · miss 0.00 | 11 (24) · FA 0.000 · miss 0.00 |

## Confound families (true gain 1): alarm fraction per servo-episode

| family | preset | fm_gru | unit_gain | rls_band |
|---|---|---|---|---|
| damping_x3 | declared | 0.062 | 0.003 | 0.260 |
| damping_x3 | declared_fast | 0.057 | 0.005 | 0.255 |
| damping_x3 | exact | 0.112 | 0.000 | 0.000 |
| sensor_bias | declared | 0.214 | 0.167 | 1.000 |
| sensor_bias | declared_fast | 0.229 | 0.167 | 1.000 |
| sensor_bias | exact | 0.214 | 0.167 | 1.000 |
| sensor_scale_080 | declared | 0.135 | 0.036 | 1.000 |
| sensor_scale_080 | declared_fast | 0.125 | 0.039 | 1.000 |
| sensor_scale_080 | exact | 0.143 | 0.000 | 1.000 |
| stale_telemetry | declared | 0.036 | 0.000 | 0.208 |
| stale_telemetry | declared_fast | 0.036 | 0.000 | 0.208 |
| stale_telemetry | exact | 0.083 | 0.000 | 0.000 |
