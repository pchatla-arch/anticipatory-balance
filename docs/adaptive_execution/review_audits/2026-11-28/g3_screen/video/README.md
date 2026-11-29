# Actual video for the nine-arm G3 development screen

This workflow composes the original MuJoCo MP4 recordings from the frozen screen
`g3_screen_20261129T035505Z_2183bc`, simulation source
`3e76c94525952cd1c6ed0b3b455759a06809bc2e`. It does not run simulation or generate
robot imagery. All nine runs and their independent audit were published at
results commit `756b9c97887a0c97301f8fc227c9c4c25e2c5254` before the completed
compositions were rendered and visually reviewed.

## Completed outputs

| Output | Dimensions | Duration / frames | Bytes |
|---|---:|---:|---:|
| [g3_screen_overview.mp4](g3_screen_overview.mp4) | 960 × 1196 | 24.0 s / 240 | 1,423,531 |
| [g3_screen_healthy.mp4](g3_screen_healthy.mp4) | 1248 × 680 | 24.0 s / 240 | 801,571 |
| [g3_screen_moderate.mp4](g3_screen_moderate.mp4) | 1248 × 680 | 24.0 s / 240 | 828,842 |
| [g3_screen_severe.mp4](g3_screen_severe.mp4) | 1248 × 680 | 24.0 s / 240 | 663,449 |

The overview presents every scheduled arm. The three larger condition views
retain that same fixed ordering and timeline. All nine original source videos
and all four outputs pass full ffmpeg decode checks. Before composition, every
original decoded frame is verified unchanged by timeline preparation; any added
held frames equal that source video's final decoded frame. Every consumed
evidence file matches its published Git blob at the results revision above.

The visual review covered overview frames 0, 180, and 239, the healthy final
frame, and frames immediately before and at all four hold onsets in the grouped
videos. Labels were legible and the fixed order, terminal outcomes, gain-phase
labels, and first-held-frame markers matched the logs. The record is saved in
`g3_screen_video_visual_review.json` and incorporated into the composition audit.

## Fixed presentation order

| Row / grouped video | Left | Center | Right |
|---|---|---|---|
| Healthy, gain 1.00 | Correction off | Frozen heuristic | Correction off, repeat |
| Moderate, gain 0.70 | Correction off | Frozen heuristic | Correction off, repeat |
| Severe, gain 0.55 | Correction off | Frozen heuristic | Estimated inverse |

All runs use development seed `20261128`. Nine arms include two same-seed repeat
runs; they are not nine independent scenario seeds. The video cannot estimate
navigation reliability or establish causality from a single visually favorable
trajectory. Panel order is fixed before outcomes are known. It differs from the
execution order, which is retained in the audit JSON.

The original videos have 320 × 240 pixels at 10 fps, sampled every five 50 Hz
control ticks. The overview uses the original image dimensions. Each grouped
video scales images to 416 × 312 pixels with Lanczos. There are no cuts, speed
changes, temporal interpolation, or replacement simulator frames. All four videos
share the longest original recording's timeline.

## Inspect while recordings arrive

Run from this directory or provide an absolute script path:

```bash
python make_g3_screen_videos.py inspect \
  --results-root /path/to/anticipatory-balance-results/results/g3_screen_20261129T035505Z_2183bc \
  --out /path/to/g3_screen_video
```

This writes readiness information, checking every available completed arm against
its saved independent audit. It does not render a video or change the results
checkout. Missing arms are reported explicitly.

## Render after full publication

Use the published results commit consumed by this composition:

```bash
python make_g3_screen_videos.py render \
  --results-root /path/to/anticipatory-balance-results/results/g3_screen_20261129T035505Z_2183bc \
  --results-commit 756b9c97887a0c97301f8fc227c9c4c25e2c5254 \
  --out /path/to/g3_screen_video
```

Render refuses incomplete arms, a missing or failed aggregate audit, a nonfinal
screen status, missing original footage, changed audited raw files, different
source/seed/configuration, or any input not present unchanged at the selected Git
commit. There is no option to replace a failed scientific outcome with a more
favorable run. Valid recorded fall, contact, and timeout outcomes are retained.

Expected deliverables:

- `g3_screen_overview.mp4`: fixed 3 × 3 overview.
- `g3_screen_healthy.mp4`, `g3_screen_moderate.mp4`, and
  `g3_screen_severe.mp4`: larger three-arm condition comparisons.
- `g3_screen_video_audit.json`: exact input/output hashes and published Git
  revision, ffprobe metadata, full-decode checks, original frame sequence checks,
  padding intervals, terminal outcomes, complete ffmpeg commands, script hash,
  and preview inventory.
- Filter-graph files, ffmpeg logs, and selected PNG frames for visual review.

Each output must remain below 5 MB. Required dependencies are Python 3.10+, Git,
ffmpeg/ffprobe with libx264 and drawtext, and DejaVu Sans fonts. No Python package
installation is needed.

## Meaning of the labels

Each tile reports its **final logged outcome**, final goal distance, recorded
cylinder-contact ticks (`C`), and environment fall flag (`F`). Static text saying
“Final log” does not mean the outcome has already occurred at the currently shown
time. The success radius is recorded in the audit (0.2 m in this screen).
The label **FALL FLAG / TERMINATED** identifies recorded environment flags; it
does not independently adjudicate a physical fall or distinguish the parent
termination causes from video alone.

If a recording ends before the shared timeline ends, its original final frame is
repeated, with **FINAL FRAME HELD** displayed from the first repeated frame. No
physics is implied during that interval. The overlay also names the terminal
outcome from the run log. Camera images were captured before a control step,
whereas terminal flags are evaluated after a step: the last available camera
frame can precede the actual terminal event. The workflow never fabricates a
missing fall, contact, or goal frame.

Gain phase labels describe the **scheduled evaluation timeline**, not controller
knowledge. Moderate/severe gains are injected over control ticks `[200,900)`,
nominally 4–18 seconds; healthy gain stays 1.00. A panel that has ended does not
resume physics when another scheduled phase begins.

Contact labels cover only the configured torso, pelvis, and two thigh pairs,
sampled at control endpoints. Zero recorded contacts do not establish full-body
or swept-volume clearance. The external camera video documents the simulation;
it is not a visualization of every rendered head-depth input.

## Initial source review

The first completed arm, `healthy_none`, was visually inspected at original frame
0 (0.0 s), frame 120 (12.0 s), and frame 239 (23.9 s). These samples show
external-view simulator imagery with the G1 detouring past a blue cylinder; no
obvious capture or rendering anomaly was observed in those samples. The run log
records a **timeout**, with 0.4074 m final goal distance, zero recorded configured
contact ticks, and no environment fall flag. Passing the cylinder on camera is
not equivalent to satisfying the goal criterion.

The `severe_none` clip was subsequently inspected at frames 45, 55, 60, and 62
(4.5–6.2 s). The final sampled image shows a tilted/lowered G1 near the left side
of the cylinder. It does not contain a later settled-on-ground image. The final
source frame is captured before control tick 310; the `fell`, `parent_done`, and
`terminated` flags are set after that tick, with termination reason 1. The run
records zero configured cylinder-contact ticks. The video therefore retains the
flag-based outcome wording and holds the original frame only from 6.3 s onward.

After rendering, inspect the overview and grouped preview frames, including every
held-frame onset, and save visual-review notes. Automated decode and frame-count
checks are necessary but do not substitute for reviewing label legibility and
the actual composed image.

## Original recording lengths and explicit padding

| Arm | Original frames | Final logged outcome | Held-frame interval in comparison |
|---|---:|---|---|
| `healthy_none` | 240 | Timeout | None |
| `healthy_gate` | 240 | Timeout | None |
| `healthy_none_repeat` | 240 | Timeout | None |
| `moderate_none` | 231 | Goal reached | [23.1, 24.0) s |
| `moderate_gate` | 240 | Timeout | None |
| `moderate_none_repeat` | 234 | Goal reached | [23.4, 24.0) s |
| `severe_none` | 63 | Fall flag / terminated | [6.3, 24.0) s |
| `severe_gate` | 217 | Goal reached | [21.7, 24.0) s |
| `severe_inverse` | 240 | Timeout | None |

The hold intervals refer to original video frame timing, not inferred physics
continuation. For example, `moderate_none_repeat` ends after 1,168 control ticks
(23.36 s nominal physics time); its 234-frame source clip ends at 23.4 s, so the
explicitly held interval begins at 23.4 s. Likewise, `severe_none` terminates
after 311 ticks (6.22 s), and its 63-frame source ends at 6.3 s.

## SHA-256 of completed videos

```text
20c950eff4e13d7c6163124ba0d8f0686070fb9e8d797a68e59f73c9c0c32616  g3_screen_overview.mp4
54dd6589e0c44e6f034e93f8efe1c64cba3c8bd4a3d2cdf5bebebfc0a2b400c2  g3_screen_healthy.mp4
3e940d44a51f84c92d392dd6911f5a86b72049e794cf56d1994db7635c149ff0  g3_screen_moderate.mp4
446696005ab329b7b4ffe463a1dbd2eadc7fee4e9c2034a121024c683ea28abc  g3_screen_severe.mp4
```
