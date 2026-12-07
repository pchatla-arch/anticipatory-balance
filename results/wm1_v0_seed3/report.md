# WM-1: per-servo RSSM world model (P4)

Source commit d1984375df76315d5a01e3fd961e95317b34fc92; sigma0 = 0.0183; JAX deployment check max |diff| = 2.38e-07.

## Test split (seed 13000): mean |g_hat - g| on fault ticks, by family and preset

| family | preset | WM | LE-1 GRU | RLS |
|---|---|---|---|---|
| gain_055 | declared | 0.060 | 0.068 | 0.076 |
| gain_055 | declared_fast | 0.054 | 0.063 | 0.069 |
| gain_055 | exact | 0.014 | 0.026 | 0.024 |
| gain_070_return | declared | 0.042 | 0.050 | 0.082 |
| gain_070_return | declared_fast | 0.037 | 0.047 | 0.078 |
| gain_070_return | exact | 0.011 | 0.020 | 0.021 |
| gain_070 | declared | 0.035 | 0.043 | 0.075 |
| gain_070 | declared_fast | 0.034 | 0.041 | 0.072 |
| gain_070 | exact | 0.009 | 0.015 | 0.014 |
| gain_085 | declared | 0.022 | 0.028 | 0.071 |
| gain_085 | declared_fast | 0.020 | 0.027 | 0.069 |
| gain_085 | exact | 0.008 | 0.016 | 0.007 |

Calibration (test): Spearman(sigma_hat, |err|) = 0.57; quartile mean |err| 0.004, 0.004, 0.010, 0.067

## P2 validation episodes (continuous gains): mean |g_hat - g| on fault ticks

- declared_fast|estimated_inverse: 0.032 (healthy dev 0.019, settle median 6.5)
- declared_fast|excite: 0.033 (healthy dev 0.019, settle median 6.0)
- declared_fast|none: 0.031 (healthy dev 0.018, settle median 6.5)
- declared|estimated_inverse: 0.035 (healthy dev 0.023, settle median 9.0)
- declared|excite: 0.036 (healthy dev 0.023, settle median 9.0)
- declared|none: 0.034 (healthy dev 0.023, settle median 9.0)
- exact|estimated_inverse: 0.010 (healthy dev 0.004, settle median 4.0)
- exact|excite: 0.011 (healthy dev 0.004, settle median 4.0)
- exact|none: 0.011 (healthy dev 0.004, settle median 4.0)

## Training

- epoch 0: val rec/kl/gain 0.484/0.016/-1.407, |g err| 0.1301
- epoch 1: val rec/kl/gain 0.300/0.026/-2.051, |g err| 0.0587
- epoch 2: val rec/kl/gain 0.185/0.051/-2.267, |g err| 0.0474
- epoch 3: val rec/kl/gain 0.037/0.044/-2.576, |g err| 0.0345
- epoch 4: val rec/kl/gain -0.033/0.039/-2.710, |g err| 0.0312
- epoch 5: val rec/kl/gain -0.087/0.031/-2.786, |g err| 0.0306
- epoch 6: val rec/kl/gain -0.116/0.030/-2.804, |g err| 0.0303
- epoch 7: val rec/kl/gain -0.134/0.033/-2.902, |g err| 0.0265
- epoch 8: val rec/kl/gain -0.183/0.032/-2.887, |g err| 0.0287
- epoch 9: val rec/kl/gain -0.210/0.024/-2.956, |g err| 0.0258
- epoch 10: val rec/kl/gain -0.235/0.024/-2.994, |g err| 0.0252
- epoch 11: val rec/kl/gain -0.258/0.024/-3.015, |g err| 0.0258
- epoch 12: val rec/kl/gain -0.275/0.025/-3.039, |g err| 0.0256
- epoch 13: val rec/kl/gain -0.288/0.049/-3.088, |g err| 0.0234
- epoch 14: val rec/kl/gain -0.310/0.022/-3.043, |g err| 0.0264
- epoch 15: val rec/kl/gain -0.315/0.028/-3.130, |g err| 0.0232
- epoch 16: val rec/kl/gain -0.327/0.025/-3.109, |g err| 0.0240
- epoch 17: val rec/kl/gain -0.322/0.023/-3.160, |g err| 0.0231
- epoch 18: val rec/kl/gain -0.351/0.027/-3.150, |g err| 0.0240
- epoch 19: val rec/kl/gain -0.358/0.025/-3.193, |g err| 0.0233
- epoch 20: val rec/kl/gain -0.368/0.031/-3.169, |g err| 0.0243
- epoch 21: val rec/kl/gain -0.361/0.047/-3.206, |g err| 0.0223
- epoch 22: val rec/kl/gain -0.381/0.024/-3.252, |g err| 0.0211
- epoch 23: val rec/kl/gain -0.390/0.016/-3.248, |g err| 0.0217
- epoch 24: val rec/kl/gain -0.395/0.020/-3.251, |g err| 0.0213
- epoch 25: val rec/kl/gain -0.383/0.034/-3.272, |g err| 0.0218
- epoch 26: val rec/kl/gain -0.411/0.014/-3.307, |g err| 0.0202
- epoch 27: val rec/kl/gain -0.419/0.019/-3.287, |g err| 0.0210
- epoch 28: val rec/kl/gain -0.420/0.026/-3.323, |g err| 0.0201
- epoch 29: val rec/kl/gain -0.434/0.019/-3.324, |g err| 0.0203
