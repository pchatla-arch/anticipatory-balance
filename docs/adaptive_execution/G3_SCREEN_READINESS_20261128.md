# Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution

## November 28: S1b completed; next instrumented screen prepared

**Prasuna Chatla · AA228/CS238 · November 28, 2026, Pacific**

The existing data now support a complete S1b analysis. The next code revision is ready for a **bounded, supervised GPU validation screen**. Its first instrumented episode remains a runtime gate: the revised evaluator has passed CPU engineering checks, but has not yet run on GPU. No new pod or scientific physics run was started during this work.

### Current stage status

| Stage | Verified state | Remaining work |
| --- | --- | --- |
| S0 | 12 GPU smoke episodes completed previously | No rerun needed |
| S1a | 32 GPU development episodes completed previously | No rerun needed |
| S1b | **Complete analysis:** all 32 GPU traces and 864 frozen CPU records audited; phase figures and restoration recurrence added | Controller robustness and sensor-scale ambiguity remain unresolved |
| S2 | Physical cylinder, real rendered head depth, and one healthy detour already demonstrated | Coverage is four explicit torso/pelvis/thigh pairs at control endpoints; broader collision coverage is not established |
| S3 | One previous same-seed fault/restoration pair; both arms reach goal | New full-rate nine-episode development screen is prepared, not executed; a larger seed study remains open |
| S4 | Existing actual simulator videos now have an audited, labeled side-by-side comparison; manuscript updated with S1b/CPU findings | Independent audit of new runs, final paper PDF, author disclosure/submission review |

## 1. What the completed analysis changes

The [full S1b report](review_audits/2026-11-28/S1B_ANALYSIS_20261128.md) reconstructs all 32 GPU records from 16 NPZ cells, within 2.39 × 10⁻⁷, and reproduces all 108 CPU summary cells exactly. The 864 CPU episode records reuse 72 family/scenario keys; they are not 864 independent scenarios.

- At gain 0.70, heuristic tracking loss falls from 0.085517 to 0.038328 in the two GPU scenarios. The lower distance includes less unwanted movement during stops. Turning and resuming also improve. Calling this an established progress penalty was incorrect.
- The old 5–6-tick restoration claim is a first threshold crossing. Ten-tick quiet intervals begin at +12/+31 ticks and are confirmed online at +21/+40 ticks; one scenario later reactivates at +161 ticks.
- Healthy actuators with effort readings scaled to 0.8 receive unnecessary correction; heuristic GPU loss increases 15.8%.
- In the frozen CPU study at gain 0.55 under declared telemetry, the gate records 6/8 falls, versus 0/8 for the bounded inverse and oracle. Early gate decisions often reject residuals or packet age. This motivates measuring failure mechanisms without retuning the comparator.

The supported research result concerns the trade-off between suppressing unnecessary correction and responding fast enough to a real fault. Reliability remains the project objective, not an established population-level result.

## 2. The next experiment

The [frozen screen protocol](G3_INSTRUMENTED_SCREEN_20261128.json) keeps the current controller, scene, sensor model and checkpoint. All arms now execute telemetry and a shadow observer. True actuator gain, fault onset/restoration and obstacle position remain evaluation-only inputs.

| Execution order | Plant gain | Applied method | Purpose |
| ---: | ---: | --- | --- |
| 1 | 1.00 | Correction off | Healthy navigation reference and first runtime gate |
| 2 | 1.00 | Frozen heuristic | False intervention in healthy navigation |
| 3 | 0.70 | Correction off | Moderate-fault control |
| 4 | 0.70 | Frozen heuristic | Moderate-fault adaptation |
| 5 | 0.55 | Correction off | Severe-fault control |
| 6 | 0.55 | Frozen heuristic | Test the severe-fault limitation in navigation |
| 7 | 0.55 | Bounded estimated inverse | Recovery comparator for gate withholding |
| 8 | 1.00 | Correction off, repeat | Descriptive GPU replay variability |
| 9 | 0.70 | Correction off, repeat | Descriptive faulted replay variability |

All use development seed `20261128`, a 1,200-tick cap at 50 Hz, gain onset at tick 200 and restoration at tick 900, head depth at 10 Hz, and the same 5 m goal and stationary cylinder. The repeated trajectories do not add independent seeds. No gate thresholds, estimator parameters or locomotion policy are tuned.

This screen is **not** a replacement for the original 72-episode registration and does not establish navigation reliability. A proposed later seven-cell/five-seed study would have 35 episodes and requires its own frozen execution scope and budget check. This entry cannot launch that larger study.

### Measurements and acceptance

Each actually executed control tick has a durable JSONL record: command, pre/post body velocity and pose, estimated gain, residual/excitation/covariance, gate reason, requested/bounded/effective offsets, packet source/arrival/release times, contacts, environment fall flag, parent termination and nonfinite state. The exact source, frozen heuristic bytes, checkpoint tree digest, actuator order, contact coverage and runtime settings accompany every episode.

The primary tracking measurement is forward body-velocity squared error over ticks `[200,900)`, with RMSE also reported. Lateral and yaw tracking remain separate. The auditor reports phase motion, commanded-stop drift, healthy intervention, sustained-release confirmation and recurrence, plus every goal, timeout, fall and contact outcome. Failed or incomplete episodes retain observed diagnostics and coverage but have a null primary scalar; they cannot look better merely because they ended early. No survivor-only batch mean is reported as a method result.

The independent auditor must pass after each episode, including actual video decoding and frame counts. Legitimate task failures remain in the experiment and their comparators continue. Software, causal/provenance, publication, nonfinite-physics or time-budget failures stop the screen, preserve partial evidence, and request provider shutdown. Episodes are never silently retried.

## 3. Pod and budget

Schedule **one Secure NVIDIA RTX A6000, 48 GB**, with host CUDA 13.2, at **no more than $0.69/hour**. The maximum provider lifetime is **90 minutes including setup**, with **30 minutes reserved for publication/shutdown** and a **$1.05 maximum new GPU-compute allocation**. The original $4.44 and six-hour cumulative limits remain in force.

The [billing checkpoint](G3_BILLING_READINESS_20261128.json) conservatively counts all posted account GPU charges since November 20 ($2.921769), even charges predating this focused demonstration. With a stated $0.10 billing-lag reserve, prior compute is budgeted at $3.021769. Adding the maximum new $1.05 yields $4.071769, below $4.44. Dividing prior charges plus reserve by the lowest observed $0.69/hour rate gives a conservative 4.3794-hour allowance; adding 1.5 hours remains below six. These are budget bounds, not an exact allocation of historical project costs. Disk/storage charges are separate.

All 34 pods returned by the complete inventory read were EXITED. Inventory, stock/rate and billing must be checked again immediately before starting; the launcher refuses a billing receipt older than 24 hours. The receipt does not authorize another run after this one.

The supervisor uses hidden credential prompts or existing private credential files, tests a real GitHub write/readback before physics, boots the pinned environment, provisions video/EGL dependencies when missing, checks checkpoint/configuration hashes, runs the focused tests and CUDA check, and freezes/publishes the execution manifest. A detached worker and separate pod-local monitor survive terminal disconnection. Every episode is published with remote commit readback; a worker death triggers rescue and stop.

**The monitor is pod-local, not a provider-independent hard timer.** The execution owner must monitor the session externally, call provider stop if necessary, and independently read back `EXITED`. The final stop receipt must be archived from outside the stopped pod. No unconditional shutdown guarantee is claimed.

## 4. Commands

On a CPU workstation, this prints the exact plan and nine commands without allocation or physics:

```bash
python scripts/run_g3_screen.py plan
```

On the scheduled pod, use a fresh checkout of the reviewed source commit. Set up the source checkout under `/workspace` so the pinned runtime is available in `/workspace/mujoco_playground/rss2025/.venv`. Confirm the displayed commit matches the reviewed PR and the billing receipt is current, then invoke:

```bash
python3 scripts/run_g3_screen.py launch \
  --billing-receipt docs/adaptive_execution/G3_BILLING_READINESS_20261128.json
```

The launcher asks for `RUNPOD_API_KEY` and `GH_TOKEN` with hidden terminal input if they are not already provisioned privately; tokens are never command-line arguments or repository content. `RUNPOD_POD_ID` is read from the pod environment. The command prints the run directory and worker/monitor IDs. Follow `screen_status.json` and the worker log there. Source and results are kept separate; results go to `foresight/experiment-results:results/g3_screen_<run_id>/`.

The actual clean source SHA and plan SHA256 are captured before physics and rechecked before every episode. Do not use the old S0/S1a launcher for this screen: it still executes a different actuator-only profile.

## 5. Work completed in this revision

- [S1b report, complete audits, tables and two scientific figures](review_audits/2026-11-28/S1B_ANALYSIS_20261128.md).
- [Authentic side-by-side G3 simulation video](review_audits/2026-11-28/video/g3_development_comparison.mp4) and [frame/provenance audit](review_audits/2026-11-28/video/g3_video_comparison_audit.json). The shorter heuristic clip holds its final frame for nine explicitly labeled frames; no generated robot/scene footage is used.
- [Updated main course report](Course_Report_20261127_Draft.md), retaining the agreed title and the negative results.
- [Full-rate evaluator](../../scripts/eval_g3_depth_actuator.py), [independent data auditor](../../scripts/audit_g3_instrumented.py), and [screen supervisor](../../scripts/run_g3_screen.py).
- [CPU validation receipt](review_audits/2026-11-28/readiness_validation.json): 112 tests passed, plus nine reported subtests; no failures. The separate MuJoCo fixture generated all four configured contacts. These are engineering checks, not new G1 navigation results.
- Fresh-checkout GitHub CI identified a direct-CLI import error before any physics. The evaluator now resolves its repository root explicitly, and a regression check invokes `--help` from an unrelated directory with `PYTHONPATH` removed. Runtime manifests also record resolved JAX precision and renderer/preallocation settings.

After the screen, compare every arm, inspect worst cases and pre-fault drift, audit the frozen artifacts independently, and then decide whether a larger seed study adds enough evidence for the remaining time and budget. The final paper and video claims must match the resulting scope.
