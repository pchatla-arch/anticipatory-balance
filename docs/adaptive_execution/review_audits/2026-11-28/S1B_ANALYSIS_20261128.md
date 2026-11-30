# Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution

## S1b analysis and experiment implications

**Prasuna Chatla · November 28, 2026, Pacific**
**Scope:** retrospective numerical audit of existing GPU S1a and frozen CPU development data. No new physics experiment, parameter tuning, or pod launch was performed for this analysis.

**Decision:** S1b's analysis can be marked complete. The earlier “tracking improves at the expense of progress” interpretation is not supported by the recorded metric. The controller improves commanded motion at gain 0.70, including reducing unwanted motion during stops. Its remaining weaknesses are substantive: false correction under effort-sensor scaling, intermittent correction after restoration, poor severe-fault recovery, and loss of adaptation when packets are stale. These weaknesses remain open method-validation issues.

**Subsequent execution update:** The nine-episode instrumented screen proposed below has now completed. See the [independent navigation analysis](g3_screen/G3_SCREEN_ANALYSIS_20261128.md), [actual videos](g3_screen/video/README.md) and [review PDF](../../Course_Report_20261128_Review.pdf). The S1b findings and frozen source data in this report are unchanged.

## 1. Evidence and audit coverage

The GPU result consists of **32 episode records, 16 trace files, four scenario families, four methods, and two paired scenario IDs per family**, each with 400 control ticks. The new audit reconstructs loss from logged command and measured velocity, then checks reported post-onset loss, healthy-plant intervention, average effective correction, maximum bounded correction, slew, and first withdrawal. Every checked quantity agrees within **2.39 × 10⁻⁷**. The largest loss-only difference is below 10⁻⁷. No fall or nonfinite event is recorded in these 32 episodes. This is a small development sample, not a reliability or hardware-safety result. [GPU raw data][gpu]

The separate frozen CPU benchmark consists of **864 episode records and 108 family/telemetry/method cells**, with eight scenarios per cell and 300 ticks per episode. Every mean for loss, progress, healthy-plant intervention, average correction, and gain error was recomputed from CSV. **Maximum summary discrepancy: exactly zero.** All per-cell fall counts and within-family method pairing also agree. The 864 records reuse **72 unique family/scenario keys** across methods and telemetry presets; they must not be described as 864 independent draws. CPU and GPU results are not pooled. [CPU raw data][cpu]

The existing eight-episode S1a segment audit reproduces numerically. Its recorded CSV hashes describe a copy with CRLF line endings normalized to LF, rather than the committed raw bytes. The correct raw CSV Git blob is `9023936028bd3dde636dafeb1f93905e1878d285`; SHA-256 is `b0bb2511350cfc80a7307b981574b25ddbead44fcded80668a12765fcb664f20`. This provenance correction changes no numeric result.

## 2. Tracking error and recorded progress

The registered loss is capped squared **planar** velocity error, averaged over the post-onset horizon, in (m/s)². It does not measure yaw error or goal success. The metric called `progress_m` integrates displacement projected along the previous pelvis heading over observed post-onset ticks. Forward movement counts even when the command is to stop. [Metric implementation][bench]

### GPU S1a: means of two paired scenarios

| Scenario family | No correction loss | Bounded inverse loss | Heuristic loss | Oracle loss | Heuristic change vs none |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gain 0.70 | 0.085517 | 0.031378 | 0.038328 | 0.028719 | −55.2% |
| Gain 0.70, then restoration | 0.061005 | 0.031503 | 0.036317 | 0.030879 | −40.5% |
| Healthy | 0.022096 | 0.021339 | 0.022658 | 0.021619 | +2.5% |
| Healthy actuator, effort scale 0.80 | 0.026801 | 0.031381 | 0.031044 | 0.026801 | +15.8% |

Gain-0.70 forward distance decreases from **3.621946 m** without correction to **2.440928 m** with the heuristic. Some of this difference is appropriate command following. During the commanded stop at ticks 200–274, the uncorrected robot continues forward at **0.329 and 0.349 m/s** in the two scenarios. The heuristic produces **0.054 and 0.274 m/s**; the oracle produces **0.073 and 0.122 m/s**. The second heuristic stop remains poor.

The improvement is also visible outside the stop:

| Command phase | No correction mean forward absolute error (m/s) | Heuristic | Oracle |
| --- | ---: | ---: | ---: |
| Turn | 0.182742 | 0.100548 | 0.071853 |
| Stop | 0.338937 | 0.169114 | 0.108158 |
| Resume | 0.196049 | 0.106565 | 0.123886 |

Decomposing the **0.047190 (m/s)²** mean reduction in the registered loss gives approximately **28.6% from the turn, 42.9% from the stop, and 28.4% from resuming**. The initial walk contributes less than 0.1%; the fault begins near the end of that phase. The phase metrics are retrospective diagnostics, while the aggregate loss is the existing registered metric.

**Interpretation:** gain correction improves velocity-command tracking in both paired development scenarios. The shorter distance does not establish a locomotion penalty. Conversely, tracking improvement does not establish greater navigation success; navigation needs its own goal, contact, fall, and timing outcomes. Healthy and gain-fault families use different scenario IDs and can have different commands, so healthy rows are contextual controls rather than exact cross-family pairs.

![GPU phase and restoration diagnostics](figures/s1b_gpu_phases.png)

## 3. Restoration: first crossing is not stable release

The original `withdrawal_steps` metric records the **first** tick after gain restoration at which every effective actuator offset is below 0.01 rad. It does not require a sustained interval. [Metric implementation][bench]

| Heuristic return scenario | First threshold crossing | Start of first 10 consecutive ticks below threshold | Last later threshold violation |
| --- | ---: | ---: | ---: |
| Scenario 0, restoration tick 214 | 6 ticks / 0.12 s | 12 ticks / 0.24 s | +161 ticks / 3.22 s |
| Scenario 1, restoration tick 237 | 5 ticks / 0.10 s | 31 ticks / 0.62 s | +30 ticks / 0.60 s |

The quiet-window starts above are retrospective. Confirming ten consecutive quiet ticks online takes nine additional ticks: **21 ticks (0.42 s)** and **40 ticks (0.80 s)** after restoration. A later reactivation can still invalidate a permanent-withdrawal interpretation.

The threshold is violated on **12/186 (6.45%)** and **14/163 (8.59%)** of observed post-restoration ticks. In scenario 0, a small intervention recurs well after the first ten-tick quiet interval. The original statement “withdrew in 5–6 ticks” is correct only when explicitly described as a first crossing. The ungated inverse never crosses the threshold in either return episode.

The next evaluation should retain the original first-crossing metric for comparability and add a prespecified sustained-release metric, recurrence count, maximum post-release offset, and total post-restoration intervention. A finite quiet interval cannot establish permanent abstention.

## 4. Harmful adaptation and failure to adapt

### Effort-sensor scaling is still a confound

With a healthy actuator and telemetry scaled to 80%, heuristic loss increases by **15.8%** in S1a. Its mean unnecessary correction is **0.043697 rad**, versus **0.107939 rad** for the inverse. Here “mean correction” is the time mean of the **maximum absolute effective offset across the 29 actuators**, not the mean joint offset. The quantity is a false-intervention proxy; it is not a direct damage measure.

The implemented scalar regression uses proportional-servo effort:

\[
\tau_t = g K_p(z_t-q_t),\qquad
y_t=\widetilde\tau_t/K_p\approx s_\tau g(z_t-q_t)+\epsilon_t.
\]

When effort scale \(s_\tau\) is uncertain, the regression slope identifies the product \(s_\tau g\). Low residual, sufficient excitation, and a fresh packet do not prove that the error comes from actuator gain rather than sensor scale. This limitation applies to the current effort regression; richer independent dynamics or calibrated sensing could supply additional information. Amplitude and slew limits bound the control interface, but do not resolve this ambiguity or guarantee balance. [Estimator implementation][estimator]

### The CPU benchmark exposes severe-fault and stale-packet limits

| Frozen CPU condition | No correction | Bounded inverse | Heuristic | Oracle |
| --- | ---: | ---: | ---: | ---: |
| Gain 0.70, declared telemetry: mean loss | 0.073420 | 0.029546 | 0.032183 | 0.028284 |
| Gain 0.55, declared telemetry: recorded falls | 8/8 | 0/8 | **6/8** | 0/8 |
| Gain 0.55, exact telemetry: recorded falls | 8/8 | 0/8 | **3/8** | 0/8 |
| Gain 0.55, noisy zero-latency telemetry: recorded falls | 8/8 | 0/8 | **4/8** | 0/8 |
| Gain 0.70 with 5–10-tick stale packets: mean loss, declared | 0.057043 | 0.031745 | **0.057043** | 0.030041 |
| Healthy actuator, effort scale 0.80: mean loss, declared | 0.030864 | 0.032176 | **0.032638** | 0.030864 |

In the first 20 post-onset ticks of the severe-gain heuristic traces, across eight episodes and 12 leg actuators, the gate permits correction in **11.41%** of exact-telemetry decisions, **1.46%** of noisy zero-latency decisions, and **0.78%** of declared-telemetry decisions. For declared telemetry, **54.17%** are rejected by the residual test and **35.00%** by the age test. These counts support an interpretation of excessive withholding during the gain-change transient. They do not establish which rejection rule caused each fall; that requires controlled ablations.

This is the central trade-off supported by the evidence: **gating suppresses unnecessary healthy-plant correction, while sometimes withholding correction needed for recovery.** The unconditional inverse recovers severe faults in these eight scenarios but makes much larger interventions in healthy and sensor-confounded operation. Neither method dominates across all measured conditions. The existing heuristic should not be described as generally safe or reliable over the tested gain range.

![CPU failure and intervention diagnostics](figures/s1b_cpu_limitations.png)

The CPU presets are recorded at two source revisions: `d756c37...` for declared and `aec7f18...` for exact/declared-fast. The repository comparison confirms that their only difference is the figure-generation script. All scientific sources/configurations must nevertheless remain individually identified. The stale family overrides latency to 5–10 ticks in every preset; declared and declared-fast stale traces are identical and are not independent repeats.

## 5. Immediate experimental implications

The pre-launch proposal, subsequently executed, is the [nine-episode instrumented development screen](../../G3_INSTRUMENTED_SCREEN_20261128.json): healthy/no-correction and healthy/heuristic; gain 0.70/no-correction and gain 0.70/heuristic; gain 0.55/no-correction, gain 0.55/heuristic and gain 0.55/bounded-inverse; plus repeated healthy and gain-0.70 correction-off controls. It uses one new development seed and restoration in the faulted cases. The severe-fault comparison tests whether the CPU limitation appears in navigation without changing the gate. This is a diagnostic screen; it will not establish reliability or solve sensor-scale ambiguity.

1. Freeze the current heuristic and common source, checkpoint, sensor, planner, scene, and episode limits. Record an explicit seed list and run order before physics. Keep every run and failed attempt.
2. Add tick-level commands, local forward/lateral velocity and yaw rate, estimated gain, raw requested and effective offsets, packet source/release time and age, full configured contacts, fall flags, and explicit termination reasons. Evaluation-only fault labels must not enter the practical controller.
3. Compare healthy/no-correction and fault/no-correction against fault/heuristic. Include healthy/heuristic if false intervention is a claimed navigation outcome. Use a same-state or no-op repeat control to quantify pre-fault variation. Any amended matrix must be documented rather than counted as completion of the existing 72-row registration.
4. Prespecify error windows, early-termination handling and coverage denominators. The original screen's goal-gated primary is preserved as historical output. The corrected paper/B2 primary admits every complete, finite, fall-free, contact-free fault window, including timeouts; incomplete windows remain diagnostic. See the [B2-rule trace readback](g3_screen/b2_eligibility_readback.md). Report goal success, falls, contacts, time to goal, command magnitudes, stop behavior and sustained withdrawal/recurrence separately. Closed-loop commands can differ between arms, so tracking and outcomes require the actual command context.
5. Validate logs, rendering, and publication after each instrumented episode before continuing the registered screen or considering a larger seed batch. The engineering pair is not an untouched scientific test. Preserve the original failed navigation trajectory and select video examples by a declared rule.

Changing residual thresholds to repair the severe-gain result or adding sensor-confound abstention would create a new method revision requiring separate development ablations and evaluation. It should not be slipped into the navigation comparison after viewing outcomes.

## 6. Reproduction

The scripts use NumPy, standard Python, and Matplotlib; they read saved data only.

```bash
python audit_s1b_all_traces.py \
  --results-root /path/to/S1a/bench_dev \
  --output s1b_all32_audit.json

python audit_cpu_v1_csv.py \
  --results-root /path/to/bench_dev_cpu_v1_frozen \
  --output cpu_v1_864_audit.json

python plot_s1b_audit.py \
  --gpu-results-root /path/to/S1a/bench_dev \
  --gpu-audit s1b_all32_audit.json \
  --cpu-audit cpu_v1_864_audit.json \
  --out figures
```

The CPU audit always checks all 864 CSV rows. Its gate-reason diagnostic additionally reads the three `trace_gain_055_*_heuristic_gate.npz` files and each preset's `actuators.json`; the figure builder expects those diagnostics to be present. The audits retain source hashes and per-episode or per-cell values; the flat CSV tables accompany the figures. No statistical superiority claim is inferred from two GPU scenarios or eight CPU scenarios per cell.

[gpu]: https://github.com/pchatla-arch/anticipatory-balance/tree/896000b68aa9c7ea6efcd33ea33b4973ed629bb0/results/g1_course_dev_20261127T032240Z_5fc7dd/bench_dev
[cpu]: https://github.com/pchatla-arch/anticipatory-balance/tree/be29666cd6d66323c5e667dff8261b33343f063b/results/bench_dev_cpu_v1_frozen
[bench]: https://github.com/pchatla-arch/anticipatory-balance/blob/89b6d0dd31020f00032330c76684c727b1f697a0/foresight/adaptive/bench.py
[estimator]: https://github.com/pchatla-arch/anticipatory-balance/blob/98b55e65bf806ec150c1a4078f347669e85c3642/foresight/adaptive/estimation.py
