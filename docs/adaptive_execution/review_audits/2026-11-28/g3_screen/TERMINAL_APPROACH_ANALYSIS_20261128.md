# Retrospective terminal-approach analysis of four G3 timeouts

**November 28, 2026 Pacific · CPU analysis of already published traces · no new physics**

## Question and scope

Were the near-goal healthy and moderate-heuristic timeouts still moving toward the goal at the fixed 24-second endpoint, or had they stopped or stalled? This analysis was selected after seeing the nine-episode screen. It inspects healthy/off, its repeat, healthy/heuristic and gain-0.70/heuristic. It is not a pre-registered endpoint, a treatment-effect estimate or an analysis of every timeout. The severe-inverse timeout remains in the complete screen but is outside this focused diagnostic.

For each selected episode, the window is the final 100 executed control ticks, 1100–1199: the pre-step state at nominal 22.00 seconds through the final post-step state at nominal 24.00 seconds. Nominal time uses the configured 50 Hz control rate; the JSON also retains recorded simulator times. Goal distance is Euclidean distance to (5,0), and the acceptance radius is 0.20 m.

## Observations

| Arm | Distance at window start | Final distance | Distance closed | Ticks decreasing distance | Final heading error to goal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Healthy / off | 1.054395 m | 0.407407 m | 0.646988 m | 100/100 | −4.49° |
| Healthy / off repeat | 1.058740 m | 0.376250 m | 0.682490 m | 100/100 | +0.91° |
| Healthy / heuristic | 1.170602 m | 0.506332 m | 0.664270 m | 100/100 | −0.63° |
| Gain 0.70 / heuristic | 1.035140 m | 0.371437 m | 0.663703 m | 100/100 | −1.27° |

All four windows contain nonzero forward commands on every tick. Their mean forward commands range from about 0.392 to 0.396 m/s, and mean measured post-step body-frame forward velocities range from about 0.327 to 0.340 m/s. Each saved navigator reason is `detour` throughout its terminal window; no depth-stop reason occurs there. No recorded configured contact, fall flag or nonfinite state occurs in these windows.

The saved commands match the pinned final-goal command law to maximum absolute numerical error below 1.5×10⁻⁸. That law uses nominal speed 0.4 m/s, heading-dependent forward scaling, yaw gain 2.0 and a 0.5 rad/s yaw cap. This numerical agreement supports a final-goal approach interpretation. Waypoint index and explicit target coordinates were not recorded, so this is a command-law consistency check, not direct proof of the internal waypoint state.

The results show continued observed approach through the endpoint and explain why the 1,200-tick horizon truncates the healthy route in this screen. They do not establish a future goal time or guarantee success with extra time. All four inspected outcomes remain **timeouts**, and all five timeouts remain in the full screen. Their original frozen primary values remain null as a historical record; the corrected paper/B2 rule admits every complete, finite, fall-free, contact-free window, including these timeout windows. See the [independent eligibility readback](b2_eligibility_readback.md) and [complete nine-episode analysis](G3_SCREEN_ANALYSIS_20261128.md).

## Consequence for the next proposal

The earlier proposed single 30-second diagnostic is superseded by the separately registered G3-B2 batch: seven cells, seeds 11–15, a 1,600-tick (32-second) horizon, and the unchanged [200,900) fault window. The new protocol addresses the short cap while preserving the original outcomes. It supplies new rollouts, not exact continuations; no complete resumable state was saved. The first attempt failed preflight before physics. Current operator ownership, pin discrepancy and post-run work are in [next actions](../../../NEXT_ACTIONS_20261128.md).

## Reproduction and provenance

The standard-library-only [analyzer](../../../../../scripts/analyze_g3_terminal_approach.py) reads pinned runtime Git objects at `3e76c94525952cd1c6ed0b3b455759a06809bc2e` and verifies all 16 consumed raw files against scientific results commit `756b9c97887a0c97301f8fc227c9c4c25e2c5254`. These are trace, config, status and episode manifest for each of the four arms. Three relevant runtime source blobs are also verified. It executes no controller or simulator and rejects modified inputs or an existing output path.

With source and scientific-results Git checkouts containing those commits:

```bash
python scripts/analyze_g3_terminal_approach.py \
  --source-repo /path/to/anticipatory-balance \
  --results-root /path/to/anticipatory-balance-results \
  --out /path/to/new/terminal_approach_audit.json
```

The script must be taken from the current review branch, not the earlier runtime revision. Shallow source/data clones may require fetching the two pinned commits first. The output must be new and outside the read-only data checkout. The source check reads immutable objects and does not require the current worktree to equal the old runtime.

The [audit JSON](terminal_approach_audit.json) records every input hash and all computed fields. Analyzer SHA-256 is `f656ba75f2c37b3d5aeef5caea2e8be1277c5ee7f1dbd278b09eccb6088e8649`; the output SHA-256 is `882e7e3752dd3835b42167969eca9817be7b0a4669202262c1b7d3b7494cfb71`. The [verification record](terminal_approach_verification.json) reports seven focused tests, including corrupted/malformed input, discontinuity, stall handling, command-law checking and output protection. All 172 shared numeric fields reproduce the prior diagnostic within 4.45×10⁻¹⁶. This is verification of a retrospective readout, not new experimental replication.
