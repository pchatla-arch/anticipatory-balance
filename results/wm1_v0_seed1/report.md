# WM-1: per-servo RSSM world model (P4)

Source commit e070d577fcaace2982c39b0f51ee96c2ca591f29; sigma0 = 0.0183; JAX deployment check max |diff| = 2.38e-07.

## Test split (seed 13000): mean |g_hat - g| on fault ticks, by family and preset

| family | preset | WM | LE-1 GRU | RLS |
|---|---|---|---|---|
| gain_055 | declared | 0.061 | 0.068 | 0.076 |
| gain_055 | declared_fast | 0.053 | 0.063 | 0.069 |
| gain_055 | exact | 0.012 | 0.026 | 0.024 |
| gain_070_return | declared | 0.048 | 0.050 | 0.082 |
| gain_070_return | declared_fast | 0.041 | 0.047 | 0.078 |
| gain_070_return | exact | 0.011 | 0.020 | 0.021 |
| gain_070 | declared | 0.041 | 0.043 | 0.075 |
| gain_070 | declared_fast | 0.037 | 0.041 | 0.072 |
| gain_070 | exact | 0.009 | 0.015 | 0.014 |
| gain_085 | declared | 0.022 | 0.028 | 0.071 |
| gain_085 | declared_fast | 0.021 | 0.027 | 0.069 |
| gain_085 | exact | 0.010 | 0.016 | 0.007 |

Calibration (test): Spearman(sigma_hat, |err|) = 0.56; quartile mean |err| 0.004, 0.004, 0.006, 0.068

## P2 validation episodes (continuous gains): mean |g_hat - g| on fault ticks

- declared_fast|estimated_inverse: 0.033 (healthy dev 0.016, settle median 6.0)
- declared_fast|excite: 0.034 (healthy dev 0.017, settle median 6.0)
- declared_fast|none: 0.033 (healthy dev 0.016, settle median 6.0)
- declared|estimated_inverse: 0.036 (healthy dev 0.019, settle median 9.0)
- declared|excite: 0.038 (healthy dev 0.020, settle median 8.5)
- declared|none: 0.036 (healthy dev 0.019, settle median 9.0)
- exact|estimated_inverse: 0.012 (healthy dev 0.003, settle median 3.0)
- exact|excite: 0.012 (healthy dev 0.003, settle median 3.0)
- exact|none: 0.012 (healthy dev 0.003, settle median 3.0)

## Training

- epoch 0: val rec/kl/gain 0.462/0.017/-1.455, |g err| 0.1232
- epoch 1: val rec/kl/gain 0.316/0.024/-2.208, |g err| 0.0510
- epoch 2: val rec/kl/gain 0.172/0.038/-2.418, |g err| 0.0409
- epoch 3: val rec/kl/gain 0.034/0.036/-2.610, |g err| 0.0346
- epoch 4: val rec/kl/gain -0.046/0.026/-2.720, |g err| 0.0316
- epoch 5: val rec/kl/gain -0.094/0.030/-2.804, |g err| 0.0295
- epoch 6: val rec/kl/gain -0.126/0.031/-2.824, |g err| 0.0313
- epoch 7: val rec/kl/gain -0.153/0.031/-2.941, |g err| 0.0268
- epoch 8: val rec/kl/gain -0.184/0.034/-2.977, |g err| 0.0264
- epoch 9: val rec/kl/gain -0.205/0.028/-3.042, |g err| 0.0250
- epoch 10: val rec/kl/gain -0.224/0.028/-3.054, |g err| 0.0248
- epoch 11: val rec/kl/gain -0.239/0.028/-3.105, |g err| 0.0231
- epoch 12: val rec/kl/gain -0.251/0.022/-3.087, |g err| 0.0241
- epoch 13: val rec/kl/gain -0.258/0.027/-3.118, |g err| 0.0239
- epoch 14: val rec/kl/gain -0.279/0.018/-3.119, |g err| 0.0246
- epoch 15: val rec/kl/gain -0.291/0.023/-3.122, |g err| 0.0249
- epoch 16: val rec/kl/gain -0.302/0.023/-3.183, |g err| 0.0226
- epoch 17: val rec/kl/gain -0.315/0.026/-3.144, |g err| 0.0251
- epoch 18: val rec/kl/gain -0.326/0.027/-3.230, |g err| 0.0218
- epoch 19: val rec/kl/gain -0.339/0.023/-3.234, |g err| 0.0227
- epoch 20: val rec/kl/gain -0.346/0.042/-3.253, |g err| 0.0217
- epoch 21: val rec/kl/gain -0.361/0.026/-3.193, |g err| 0.0248
- epoch 22: val rec/kl/gain -0.366/0.021/-3.253, |g err| 0.0220
- epoch 23: val rec/kl/gain -0.374/0.023/-3.141, |g err| 0.0252
- epoch 24: val rec/kl/gain -0.387/0.020/-3.279, |g err| 0.0220
- epoch 25: val rec/kl/gain -0.397/0.024/-3.321, |g err| 0.0200
- epoch 26: val rec/kl/gain -0.405/0.020/-3.301, |g err| 0.0209
- epoch 27: val rec/kl/gain -0.415/0.025/-3.332, |g err| 0.0199
- epoch 28: val rec/kl/gain -0.413/0.015/-3.326, |g err| 0.0201
- epoch 29: val rec/kl/gain -0.425/0.017/-3.341, |g err| 0.0196
