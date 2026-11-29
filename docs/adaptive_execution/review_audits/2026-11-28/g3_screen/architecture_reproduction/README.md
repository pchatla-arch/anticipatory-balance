# Implemented G3 architecture figure

This figure describes the **actual frozen simulation stack at source
`3e76c94525952cd1c6ed0b3b455759a06809bc2e`** used by the nine-arm development
screen. It is code-native vector artwork produced with Matplotlib. It contains
no generated imagery, training curve, invented component, or claim of a newly
trained method.

## Suggested publication caption

**Implemented perception-guided navigation and adaptive execution.** A rendered
G1 head-depth image at 10 Hz feeds geometric detection and confirmed static
obstacle memory. A geometric detour and waypoint follower issue body commands
at 50 Hz to a frozen nominal PPO policy. Simulator-provided robot world pose and
camera extrinsics/calibration are explicitly used by perception and navigation.
Post-step source-aligned joint position, velocity, held target, and effort pass
through the declared noise, latency, dropout, and source-ordered delivery model
before updating the recursive least-squares observer. The selected correction
rule uses the observer and clipped nominal target reference. Its joint-position
estimate is extrapolated from the most recently assimilated measured position
and velocity. The correction-off arm
retains the same shadow observer but applies a zero request. Every correction
passes through the shared 0.20 rad amplitude and 2.0 rad/s request slew limits,
then final actuator control-range clipping. Hidden true leg gain, onset/return,
and obstacle world-position labels are used only for physics injection and
evaluation. They have no practical-controller input edge. This is the existing
single-static-obstacle simulation prototype; the figure does not imply hardware
validation or policy training during evaluation.

## Implementation details preserved in the figure

- The navigation body command is `(v_x, 0, omega_z)`, computed every 20 ms.
  Depth is rendered every five control ticks at 96 × 96 pixels.
- Detection assumes a flat floor and a known approximate 0.30 m cylinder radius.
  The memory route is conditional on confirmed detections, fresh camera frames,
  remaining-route geometric checks, and the single-static-obstacle setting.
- The observer and decision path run in every arm. At decision tick `t`, the
  adapter uses only its already assimilated state. Capture and assimilation for
  tick `t` occur after physics and first become usable at decision `t+1` or later.
  The declared transport latency is 1–3 ticks with 2% packet dropout; source-order
  release can add waiting. The diagram does not equate transport latency with
  total capture-to-action latency.
- The request is amplitude- and rate-limited before adding it to the clipped
  nominal reference. Final control-range clipping can change the *effective*
  offset faster than 2.0 rad/s, and is logged separately. The 2.0 rad/s limit is
  not a guarantee about all executed joint targets, joint motion, or torque.
- When the entire **bounded correction vector** is zero, the wrapper preserves
  the original parent action path. A raw zero request can still leave a nonzero
  bounded offset during slew-limited withdrawal. The sum/reference drawing
  represents target semantics; it does not claim that every step is rewritten
  by the wrapper. The correction-off arm starts with zero prior offsets and
  continues to request zero.
- The actuator fault changes leg position-servo stiffness by scaling both the
  control gain and its position-dependent bias. This screen does not use the
  environment's privileged oracle correction.

## Reproduce

```bash
python draw_g3_architecture.py \
  --repo /path/to/anticipatory-balance \
  --manifest /path/to/anticipatory-balance-results/results/g3_screen_20261129T035505Z_2183bc/execution_manifest.json \
  --out /path/to/architecture
```

The script reads the pinned Git blobs rather than whichever working branch is
currently checked out. It verifies the execution-manifest source, rates, image
size, and key code anchors; records SHA-256 and Git blob hashes of the source
files; and writes PDF, SVG, PNG, and `g3_architecture_provenance.json`.

## Primary code references

All references are to the frozen source revision above.

- `scripts/eval_g3_depth_actuator.py`: renderer, disclosed simulator inputs,
  navigation/policy/adaptation control ordering, post-step telemetry, source pin.
- `foresight/adaptive/obstacle_depth.py` and `obstacle_route.py`: geometric
  detection, static memory, route construction, waypoint commands, stop rules.
- `foresight/adaptive/single_causal_controller.py`: source-ordered delivery,
  observer update, selected rule, first usable decision tick.
- `foresight/adaptive/estimation.py`: RLS, causal position extrapolation,
  frozen-heuristic gate, estimated-inverse comparator.
- `foresight/adaptive/sensing.py`: declared noise, transport delay, dropout,
  and source-ordered queue.
- `foresight/adaptive/actuator_env.py`: target reference, common correction
  limits, control-range clipping, zero-offset action preservation, gain injection.
- `foresight/eval/rollout.py`: loading the fixed nominal PPO checkpoint.

Exact source URLs and all consumed code hashes are in the provenance JSON.
