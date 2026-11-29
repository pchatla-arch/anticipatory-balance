# Reliable Humanoid Navigation Under Actuator Uncertainty: Perception-Guided Planning and Adaptive Execution

## Completed instrumented screen and review package — November 28, 2026

**Prasuna Chatla · Stanford AA228/CS238 · simulation development evidence**

The frozen nine-episode screen is complete. All nine records passed the aggregate runtime audit and a separate corrected recomputation. Results were published before shutdown, and an external RunPod query confirmed **EXITED**. This guide supersedes its pre-launch readiness wording; the frozen manifest and billing authorization remain preserved as dated records.

For the current external review, start with the [Claude handoff](CLAUDE_REVIEW_HANDOFF_20261128.md) and [next-actions register](NEXT_ACTIONS_20261128.md). The new [terminal-approach supplement](review_audits/2026-11-28/g3_screen/TERMINAL_APPROACH_ANALYSIS_20261128.md) uses only saved traces; it does not run physics or alter the original timeouts.

### Current stage status

| Stage | Verified state | Remaining scope |
| --- | --- | --- |
| S0 | 12 GPU smoke episodes complete | No rerun needed |
| S1a | 32 longer actuator episodes complete | No rerun needed |
| S1b | All 32 GPU traces and 864 frozen CPU records audited; stop/progress interpretation and recovery recurrence corrected | Robustness and effort-sensor ambiguity remain unresolved research questions |
| S2 | Contact-enabled simulated G1 cylinder, rendered head depth, detector and static-memory detour integrated | Four configured contact pairs; no whole-body or hardware validation |
| S3 | Previous one-seed pair plus the new nine-episode instrumented screen executed and published | Current screen uses one development seed and two repeats; original 72-row study unexecuted |
| S4 | Actual comparison videos, independent data audit, architecture/scientific figures and rendered review paper prepared | Author must verify course format, references/disclosure and final submission; broad reliability is not established |

## 1. What ran and what happened

Frozen runtime source: `3e76c94525952cd1c6ed0b3b455759a06809bc2e`. Run: `20261129T035505Z_2183bc` (filenames use UTC; execution was November 28 Pacific). The [scientific evidence commit](https://github.com/pchatla-arch/anticipatory-balance/tree/756b9c97887a0c97301f8fc227c9c4c25e2c5254/results/g3_screen_20261129T035505Z_2183bc) contains all raw traces, per-episode manifests/status, original audits and actual RGB videos.

| Arm | Outcome | Observed simulation time | Final goal distance |
| --- | --- | ---: | ---: |
| Healthy, correction off | Timeout | 24.00 s | 0.407 m |
| Healthy, heuristic | Timeout | 24.00 s | 0.506 m |
| Gain 0.70, correction off | Goal | 23.10 s | 0.188 m |
| Gain 0.70, heuristic | Timeout | 24.00 s | 0.371 m |
| Gain 0.55, correction off | Fall flag / terminated | 6.22 s | 3.769 m |
| Gain 0.55, heuristic | Goal | 21.70 s | 0.191 m |
| Gain 0.55, inverse | Timeout | 24.00 s | 0.647 m |
| Healthy, correction off repeat | Timeout | 24.00 s | 0.376 m |
| Gain 0.70, correction off repeat | Goal | 23.36 s | 0.185 m |

All arms used seed 20261128, the same frozen actor/gate, goal (5,0), cylinder (2.8,0), 50 Hz control and 10 Hz depth/video. Hidden leg gain changed at tick 200 and returned at tick 900. No retuning or silent episode retry occurred. There were zero configured cylinder-contact activations and zero nonfinite ticks; contact coverage is limited to torso/pelvis/thigh pairs at control endpoints.

The [full analysis](review_audits/2026-11-28/g3_screen/G3_SCREEN_ANALYSIS_20261128.md) explains why lower observed tracking error does not consistently imply goal completion. Failed runs retain diagnostic errors and coverage, with null primary values. The severe correction-off trace covers only 111/700 fault ticks and must not be compared as though it completed the window. Neither practical method dominates. Healthy false intervention, severe-heuristic recovery recurrence and persistent inverse correction remain visible.

## 2. Audits, figures and actual videos

- [Complete episode table](review_audits/2026-11-28/g3_screen/episode_summary.csv), [corrected audit](review_audits/2026-11-28/g3_screen/corrected_independent_audit.json) and [retrospective diagnostics/provenance](review_audits/2026-11-28/g3_screen/retrospective_summary.json).
- [Trajectory figure](review_audits/2026-11-28/g3_screen/figures/trajectories.pdf), [phase/outcome figure](review_audits/2026-11-28/g3_screen/figures/outcome_phase_diagnostics.pdf) and [implemented architecture](review_audits/2026-11-28/g3_screen/figures/g3_implemented_architecture.pdf).
- [All-nine overview and condition comparison videos](review_audits/2026-11-28/g3_screen/video/README.md), derived from original simulator H.264 clips. Shorter episodes hold their final frame with an explicit outcome label; no generated robot imagery is evidence.
- [Review manuscript](Course_Report_20261127_Draft.md), [review PDF](Course_Report_20261128_Review.pdf) and [PDF reproduction instructions](report_tools/README.md).
- [Prior complete S1b analysis](review_audits/2026-11-28/S1B_ANALYSIS_20261128.md), retaining the 864-record CPU severe-fault negative result and effort-scale confound.

An original audit field labeled as a generic effective maximum offset actually included only leg joints. The reporting-only fix at `b0abafeae365b87a61784c8793dfed7302e01a57` reports all joints and legs separately. Runtime, original raw files, original audits, outcomes and primary metrics are unchanged. The summarizer at `41a7cda7521118d5c568f3f3feeb5889d494f6f4` recorded clean source and verified immutable raw blobs. “Independent” means separate recomputation, not external/blinded peer review.

## 3. Shutdown and budget receipt

The [external provider receipt](https://github.com/pchatla-arch/anticipatory-balance/blob/6279bb67b222297e815d63320714302c9d034206/results/g3_screen_20261129T035505Z_2183bc/external_provider_stop_receipt.json) records pod `0wo9zsts8vtp0x` as EXITED at November 28, 8:42:04 p.m. Pacific. Provider start to that observation is about **50 minutes 48 seconds**. At $0.69/hour, GPU compute is estimated at **at most $0.5843**, below the $1.05/90-minute run limits. This estimate includes setup and is not a posted invoice; disk/storage is separate.

The complete post-stop inventory returned 34 pods, all EXITED. Using the previously frozen conservative budget allowance plus this run gives at most $3.6061 and 5.2262 estimated GPU-hours, below the original $4.44/six-hour limits. The current pod invoice had not posted at the receipt check; the allowance includes the previously declared $0.10 lag reserve. The launcher correctly treated pod-local account-list HTTP403 as unverified exclusivity, required the operator's explicit confirmation, and the external account inventory subsequently confirmed only this project pod was running.

## 4. Reproduce the analysis without a GPU

The CPU analysis requires Python with NumPy/Matplotlib, Git and ffmpeg/ffprobe. Use fresh directories for the source and data checkouts. These commands pin the same summarizer, corrected auditor and scientific evidence used for the delivered analysis:

```bash
git clone --depth 1 --single-branch \
  --branch oaa/s1b-analysis-s3-readiness-20261128 \
  https://github.com/pchatla-arch/anticipatory-balance.git \
  /workspace/anticipatory-balance-analysis
git -C /workspace/anticipatory-balance-analysis fetch --depth 1 origin \
  41a7cda7521118d5c568f3f3feeb5889d494f6f4 \
  b0abafeae365b87a61784c8793dfed7302e01a57
git -C /workspace/anticipatory-balance-analysis checkout --detach \
  41a7cda7521118d5c568f3f3feeb5889d494f6f4

git clone --depth 1 --single-branch --branch foresight/experiment-results \
  https://github.com/pchatla-arch/anticipatory-balance.git \
  /workspace/anticipatory-balance-results
git -C /workspace/anticipatory-balance-results fetch --depth 1 origin \
  756b9c97887a0c97301f8fc227c9c4c25e2c5254
git -C /workspace/anticipatory-balance-results checkout --detach \
  756b9c97887a0c97301f8fc227c9c4c25e2c5254

python /workspace/anticipatory-balance-analysis/scripts/summarize_g3_screen.py \
  --manifest /workspace/anticipatory-balance-results/results/g3_screen_20261129T035505Z_2183bc/execution_manifest.json \
  --results-root /workspace/anticipatory-balance-results/results/g3_screen_20261129T035505Z_2183bc \
  --results-commit 756b9c97887a0c97301f8fc227c9c4c25e2c5254 \
  --out /workspace/g3_screen_reanalysis
```

The output directory must be new or empty. A private repository requires the reader's own existing GitHub access; no credential belongs in the commands or saved files.

The script refuses incomplete or invalid input, preserves original evidence and emits the corrected audit, all-nine CSV, retrospective diagnostics and figures. Video and architecture reproduction commands accompany those deliverables. The original launch command remains in the runtime revision and frozen manifest; another GPU run is not needed to reproduce this analysis.

## 5. What remains scientifically open

The original 72-row navigation study is not executed. The current nine episodes contain one independent development seed, seven condition cells and two repeats, not nine independent seeds or a confirmatory reliability result. No different-method pair has primary-eligible values in both arms. The immediate [proposal](NEXT_ACTIONS_20261128.md) is one healthy correction-off 30-second diagnostic with explicit 24/30-second endpoints, motivated by continued approach in four inspected terminal windows. The new profile and auditor are not implemented, GPU-ready or executed; the old 24-second failures remain unchanged.

A broader study would freeze multiple seeds, a task-success endpoint, gate ablations and a sensor-scale negative control before allocation. It requires a new scope and billing decision; this completed screen does not authorize a larger batch. The next-actions register identifies the remaining CPU preparation and conservative budget boundary.

The current report can be reviewed now with its measured scope intact. Reliability remains the research objective, not an established property of the system.
