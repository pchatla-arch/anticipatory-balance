# Independent screen readback using the B2 primary rule

**November 28, 2026 Pacific.** All nine published episodes and **9,719 control ticks** were reread directly from immutable Git blobs. **Eight of nine episodes are primary-eligible under the B2 rule, including all five timeouts.** The sole ineligible episode is severe correction-off, which falls during the fault window and supplies only 111 of its 700 ticks.

## Sources and independence

Scientific results revision: [`756b9c97887a0c97301f8fc227c9c4c25e2c5254`](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c97887a0c97301f8fc227c9c4c25e2c5254/results/g3_screen_20261129T035505Z_2183bc). Runtime source: `3e76c94525952cd1c6ed0b3b455759a06809bc2e`. This screen has one development seed, seven condition cells and two repeats; it is not eight independent scenarios.

The [readback script](../../../../../scripts/readback_g3_primary.py) uses Python standard-library arithmetic and Git object reads. It imports no controller, evaluator, original auditor or reporting implementation. Each consumed blob is verified against its Git blob SHA and recorded with SHA-256 in the [JSON](b2_eligibility_readback.json). The script recomputes values before reading the original audits for agreement checks and preservation of legacy fields. All source/config/checkpoint/heuristic and status checks passed. The executed plan bytes and SHA-256 also match the exact runtime source; this checks both the result revision and the original plan revision. This audit does not decode videos or re-run physics.

## Eligibility and metric

A primary exists exactly when all ticks 200 through 899 are present once, finite and free of a recorded fall or configured cylinder contact, with structurally valid and provenance-consistent evidence. The mean is

$$\mathrm{MSE}_x = \frac{1}{700}\sum_{t=200}^{899}(v^{\mathrm{post}}_{x,t}-u_{x,t})^2.$$

The post-physics velocity is compared with the command applied on that same control tick. A timeout does not withhold this primary. Episode-level outcomes and final goal distance are reported separately; events outside a complete clean window do not retroactively invalidate it. Contact coverage remains four explicit torso/pelvis/thigh pairs at control endpoints, not whole-body or substep clearance.

This rule is prospective for B2 and **retrospective for the earlier screen**. Original runtime audit values and eligibility flags are preserved alongside recomputed values in the JSON. The legacy CSV, raw traces, manifests, outcomes and videos are unchanged. Five timeout records move from legacy null primaries to eligible paper-analysis values; the three goal records retain eligible values.

## Results

| Episode | Outcome | Window ticks | B2 primary MSE, (m/s)² | B2 primary RMSE, m/s | Bench-convention capped planar loss | Original primary eligible |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `healthy_none` | timeout | 700/700 | 0.010911 | 0.104455 | 0.020987 | No |
| `healthy_gate` | timeout | 700/700 | 0.010882 | 0.104318 | 0.020906 | No |
| `moderate_none` | goal | 700/700 | 0.022376 | 0.149588 | 0.035308 | Yes |
| `moderate_gate` | timeout | 700/700 | 0.016833 | 0.129742 | 0.028955 | No |
| `severe_none` | fall | 111/700 | — | — | 3.509528 | No |
| `severe_gate` | goal | 700/700 | 0.047785 | 0.218597 | 0.065843 | Yes |
| `severe_inverse` | timeout | 700/700 | 0.020915 | 0.144619 | 0.034027 | No |
| `healthy_none_repeat` | timeout | 700/700 | 0.010806 | 0.103951 | 0.021265 | No |
| `moderate_none_repeat` | goal | 700/700 | 0.021871 | 0.147890 | 0.034951 | Yes |

The companion planar loss includes both forward and lateral squared errors, caps per-tick error at 4.0 and assigns 4.0 to post-termination ticks. It is a different metric from forward MSE. The severe correction-off companion value retains its fall penalty; its incomplete observed forward error is never presented as a full-window primary.

The exact primary MSE for severe inverse is **0.020914585858674777** and for moderate gate is **0.01683310857383122**. These were recomputed from every tick in `[200, 900)` and agree with the original published episode audits within `1e-12`. A square of an already rounded RMSE, or a boundary-shifted/window-filtered calculation, is not a substitute for this complete-window mean. The [CSV](b2_eligibility_readback.csv) retains full-precision values for all nine records.

These values remove the timeout-selection artifact. The healthy walker times out under the screen's 1,200-tick cap, so earlier arrival by overshooting faulted arms does not establish better navigation or a tracking-versus-progress trade-off. B2 increases the horizon to 1,600 ticks while keeping this fault window unchanged. The first B2 attempt stopped at preflight; a later active attempt has one published early perception-precondition stop and no eligible fault window at its cited snapshot, as recorded in the [closeout](../../../G3_B2_CLOSEOUT_20261128.md).

## Reproduction

From the repository root after fetching the immutable results commit:

```bash
python3 scripts/readback_g3_primary.py \
  --revision 756b9c97887a0c97301f8fc227c9c4c25e2c5254 \
  --run-path results/g3_screen_20261129T035505Z_2183bc \
  --output /tmp/g3_screen_b2_rule.json
python3 -m unittest discover -s tests -p test_g3_primary_readback.py -v
```

Expected result: nine episodes, eight primaries, 9,719 ticks, complete readback, no errors. Six focused tests cover timeout eligibility, events after the window, in-window falls/contacts, duplicate or truncated windows, and nonfinite values despite a misleading finite flag. The script returns 0 for complete valid readback, 1 for evidence errors and 2 for missing scheduled episode evidence.
