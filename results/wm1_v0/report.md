# WM-1: per-servo RSSM world model (P4)

Source commit 40aa3abc9163823903943c56b014be6877f0217f; sigma0 = 0.0183; JAX deployment check max |diff| = 2.98e-07.

## Test split (seed 13000): mean |g_hat - g| on fault ticks, by family and preset

| family | preset | WM | LE-1 GRU | RLS |
|---|---|---|---|---|
| gain_055 | declared | 0.056 | 0.068 | 0.076 |
| gain_055 | declared_fast | 0.047 | 0.063 | 0.069 |
| gain_055 | exact | 0.013 | 0.026 | 0.024 |
| gain_070_return | declared | 0.042 | 0.050 | 0.082 |
| gain_070_return | declared_fast | 0.036 | 0.047 | 0.078 |
| gain_070_return | exact | 0.011 | 0.020 | 0.021 |
| gain_070 | declared | 0.036 | 0.043 | 0.075 |
| gain_070 | declared_fast | 0.032 | 0.041 | 0.072 |
| gain_070 | exact | 0.009 | 0.015 | 0.014 |
| gain_085 | declared | 0.024 | 0.028 | 0.071 |
| gain_085 | declared_fast | 0.022 | 0.027 | 0.069 |
| gain_085 | exact | 0.008 | 0.016 | 0.007 |

Calibration (test): Spearman(sigma_hat, |err|) = 0.61; quartile mean |err| 0.004, 0.005, 0.012, 0.062

## P2 validation episodes (continuous gains): mean |g_hat - g| on fault ticks

- declared_fast|estimated_inverse: 0.032 (healthy dev 0.018, settle median 5.5)
- declared_fast|excite: 0.033 (healthy dev 0.019, settle median 5.0)
- declared_fast|none: 0.032 (healthy dev 0.018, settle median 5.5)
- declared|estimated_inverse: 0.035 (healthy dev 0.022, settle median 8.0)
- declared|excite: 0.037 (healthy dev 0.022, settle median 8.0)
- declared|none: 0.036 (healthy dev 0.021, settle median 9.0)
- exact|estimated_inverse: 0.010 (healthy dev 0.004, settle median 3.0)
- exact|excite: 0.011 (healthy dev 0.004, settle median 3.0)
- exact|none: 0.011 (healthy dev 0.004, settle median 3.0)

## Training

- epoch 0: val rec/kl/gain 0.476/0.014/-1.411, |g err| 0.1316
- epoch 1: val rec/kl/gain 0.340/0.024/-2.042, |g err| 0.0651
- epoch 2: val rec/kl/gain 0.228/0.029/-2.325, |g err| 0.0441
- epoch 3: val rec/kl/gain 0.057/0.026/-2.615, |g err| 0.0337
- epoch 4: val rec/kl/gain -0.020/0.034/-2.740, |g err| 0.0299
- epoch 5: val rec/kl/gain -0.058/0.025/-2.782, |g err| 0.0305
- epoch 6: val rec/kl/gain -0.078/0.028/-2.895, |g err| 0.0279
- epoch 7: val rec/kl/gain -0.123/0.024/-2.891, |g err| 0.0282
- epoch 8: val rec/kl/gain -0.138/0.023/-2.952, |g err| 0.0275
- epoch 9: val rec/kl/gain -0.186/0.025/-2.965, |g err| 0.0271
- epoch 10: val rec/kl/gain -0.207/0.022/-2.990, |g err| 0.0262
- epoch 11: val rec/kl/gain -0.206/0.034/-3.069, |g err| 0.0240
- epoch 12: val rec/kl/gain -0.246/0.027/-3.043, |g err| 0.0269
- epoch 13: val rec/kl/gain -0.263/0.023/-3.028, |g err| 0.0258
- epoch 14: val rec/kl/gain -0.284/0.025/-3.083, |g err| 0.0256
- epoch 15: val rec/kl/gain -0.301/0.021/-3.124, |g err| 0.0235
- epoch 16: val rec/kl/gain -0.310/0.027/-3.081, |g err| 0.0240
- epoch 17: val rec/kl/gain -0.327/0.023/-3.157, |g err| 0.0228
- epoch 18: val rec/kl/gain -0.344/0.019/-3.145, |g err| 0.0234
- epoch 19: val rec/kl/gain -0.354/0.020/-3.170, |g err| 0.0228
- epoch 20: val rec/kl/gain -0.358/0.019/-3.197, |g err| 0.0216
- epoch 21: val rec/kl/gain -0.376/0.023/-3.186, |g err| 0.0227
- epoch 22: val rec/kl/gain -0.378/0.026/-3.122, |g err| 0.0240
- epoch 23: val rec/kl/gain -0.390/0.022/-3.174, |g err| 0.0229
- epoch 24: val rec/kl/gain -0.402/0.017/-3.253, |g err| 0.0201
- epoch 25: val rec/kl/gain -0.410/0.021/-3.256, |g err| 0.0208
- epoch 26: val rec/kl/gain -0.421/0.022/-3.256, |g err| 0.0215
- epoch 27: val rec/kl/gain -0.432/0.016/-3.275, |g err| 0.0209
- epoch 28: val rec/kl/gain -0.439/0.017/-3.287, |g err| 0.0202
- epoch 29: val rec/kl/gain -0.450/0.016/-3.315, |g err| 0.0201
