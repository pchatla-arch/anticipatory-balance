# WM-1: per-servo RSSM world model (P4)

Source commit 0b9128a85eb5064cd4beb411a40f30047c959b33; sigma0 = 0.0183; JAX deployment check max |diff| = 2.38e-07.

## Test split (seed 13000): mean |g_hat - g| on fault ticks, by family and preset

| family | preset | WM | LE-1 GRU | RLS |
|---|---|---|---|---|
| gain_055 | declared | 0.059 | 0.068 | 0.076 |
| gain_055 | declared_fast | 0.052 | 0.063 | 0.069 |
| gain_055 | exact | 0.016 | 0.026 | 0.024 |
| gain_070_return | declared | 0.043 | 0.050 | 0.082 |
| gain_070_return | declared_fast | 0.038 | 0.047 | 0.078 |
| gain_070_return | exact | 0.012 | 0.020 | 0.021 |
| gain_070 | declared | 0.039 | 0.043 | 0.075 |
| gain_070 | declared_fast | 0.036 | 0.041 | 0.072 |
| gain_070 | exact | 0.009 | 0.015 | 0.014 |
| gain_085 | declared | 0.024 | 0.028 | 0.071 |
| gain_085 | declared_fast | 0.022 | 0.027 | 0.069 |
| gain_085 | exact | 0.007 | 0.016 | 0.007 |

Calibration (test): Spearman(sigma_hat, |err|) = 0.57; quartile mean |err| 0.005, 0.005, 0.011, 0.066

## P2 validation episodes (continuous gains): mean |g_hat - g| on fault ticks

- declared_fast|estimated_inverse: 0.032 (healthy dev 0.017, settle median 5.0)
- declared_fast|excite: 0.033 (healthy dev 0.018, settle median 5.0)
- declared_fast|none: 0.032 (healthy dev 0.017, settle median 5.0)
- declared|estimated_inverse: 0.035 (healthy dev 0.020, settle median 8.0)
- declared|excite: 0.037 (healthy dev 0.021, settle median 8.5)
- declared|none: 0.035 (healthy dev 0.020, settle median 8.0)
- exact|estimated_inverse: 0.010 (healthy dev 0.004, settle median 3.0)
- exact|excite: 0.011 (healthy dev 0.004, settle median 3.0)
- exact|none: 0.011 (healthy dev 0.004, settle median 3.0)

## Training

- epoch 0: val rec/kl/gain 0.454/0.018/-1.463, |g err| 0.1248
- epoch 1: val rec/kl/gain 0.301/0.024/-2.109, |g err| 0.0588
- epoch 2: val rec/kl/gain 0.152/0.028/-2.342, |g err| 0.0473
- epoch 3: val rec/kl/gain 0.007/0.025/-2.551, |g err| 0.0382
- epoch 4: val rec/kl/gain -0.073/0.058/-2.676, |g err| 0.0335
- epoch 5: val rec/kl/gain -0.123/0.032/-2.801, |g err| 0.0303
- epoch 6: val rec/kl/gain -0.164/0.042/-2.907, |g err| 0.0270
- epoch 7: val rec/kl/gain -0.193/0.030/-2.964, |g err| 0.0262
- epoch 8: val rec/kl/gain -0.208/0.035/-2.958, |g err| 0.0284
- epoch 9: val rec/kl/gain -0.230/0.032/-3.019, |g err| 0.0258
- epoch 10: val rec/kl/gain -0.262/0.031/-3.069, |g err| 0.0245
- epoch 11: val rec/kl/gain -0.277/0.025/-3.070, |g err| 0.0250
- epoch 12: val rec/kl/gain -0.294/0.028/-3.114, |g err| 0.0236
- epoch 13: val rec/kl/gain -0.314/0.026/-3.071, |g err| 0.0267
- epoch 14: val rec/kl/gain -0.314/0.027/-3.077, |g err| 0.0267
- epoch 15: val rec/kl/gain -0.338/0.024/-3.148, |g err| 0.0235
- epoch 16: val rec/kl/gain -0.347/0.022/-3.166, |g err| 0.0230
- epoch 17: val rec/kl/gain -0.363/0.021/-3.169, |g err| 0.0227
- epoch 18: val rec/kl/gain -0.372/0.022/-3.191, |g err| 0.0225
- epoch 19: val rec/kl/gain -0.380/0.020/-3.210, |g err| 0.0221
- epoch 20: val rec/kl/gain -0.393/0.022/-3.185, |g err| 0.0239
- epoch 21: val rec/kl/gain -0.405/0.024/-3.222, |g err| 0.0211
- epoch 22: val rec/kl/gain -0.415/0.020/-3.231, |g err| 0.0225
- epoch 23: val rec/kl/gain -0.424/0.019/-3.266, |g err| 0.0202
- epoch 24: val rec/kl/gain -0.432/0.026/-3.165, |g err| 0.0251
- epoch 25: val rec/kl/gain -0.439/0.023/-3.271, |g err| 0.0215
- epoch 26: val rec/kl/gain -0.441/0.021/-3.295, |g err| 0.0204
- epoch 27: val rec/kl/gain -0.450/0.020/-3.305, |g err| 0.0204
- epoch 28: val rec/kl/gain -0.456/0.023/-3.306, |g err| 0.0209
- epoch 29: val rec/kl/gain -0.459/0.018/-3.333, |g err| 0.0196
