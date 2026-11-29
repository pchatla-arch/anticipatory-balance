# Attempt 3: seed-44 healthy pair passes the first acquisition check

**Immutable snapshot:** [`ff30e2183f840da2f9a246ef11966b858f4b118e`](https://github.com/pchatla-arch/anticipatory-balance/tree/ff30e2183f840da2f9a246ef11966b858f4b118e/results/g3_b2_20261129T195331Z_2da9b7), published November 29, 2026 at **12:01:44 PT**. **Runtime:** `c122f96ec179c8bc71775872c3018909b4c57786`. This is a partial scientific readback, not a terminal provider or billing receipt.

Both published healthy episodes acquire the obstacle in the first depth frame and reach the goal. The independent script reads **2,141 control ticks**, verifies source/plan/config/status, recomputes the blob hashes, and finds **zero errors**. Both 700-tick reference windows are complete, finite, fall-free and configured-contact-free, and both primaries match the original published auditor exactly. There are **33 unexecuted or not-yet-published scheduled cells** at this snapshot; no faulted episode is available yet. [Full readback JSON](attempt3_partial_ff30e21.json), [CSV](attempt3_partial_ff30e21.csv).

| Measurement | Seed 44, correction off | Seed 44, gate |
|---|---:|---:|
| Outcome | Goal | Goal |
| Executed control ticks | 1,070 | 1,071 |
| Final goal distance | 0.192127 m | 0.189226 m |
| Reference-window coverage | 700/700 | 700/700 |
| Primary forward MSE | 0.005653104926081508 | 0.005392126083632632 |
| Capped planar loss | 0.013714942143755874 | 0.013261277439311058 |
| First detected depth step | 0 | 0 |
| Frames with a detection | 22/214 | 22/215 |
| Fall / configured contact / nonfinite ticks | 0 / 0 / 0 | 0 / 0 / 0 |

The gate's forward MSE is **4.62% lower in this one healthy pair**; this is descriptive and does not establish a healthy advantage or an actuator-fault result. The practical result at this gate is that the first aligned-start pair avoids the earlier immediate acquisition failure and completes the route. The next scientific checkpoint is the full seven-cell seed-44 comparison, including fault exposure, restoration and explicit missingness.

## Selected-pose evidence

The published `start_poses.json` includes all five planned seeds, no rejection, and maximum absolute bearing **0.125279469 rad**, below both the stated 0.15-rad selection cutoff and the worker's 0.30-rad acceptance limit. Recomputing the bearings from the published positions and yaw using the check's binary32 coordinate arithmetic reproduces all five values. Each pose agrees with its rounded plan entry, and the first control-trace pose matches the seed-44 check exactly in both episodes. [Pose, frame and hash verification](attempt3_pose_verification_ff30e21.json).

This verifies the geometry of the **five selected published poses**. It does not rerun environment reset or independently reconstruct the absent 11–140 candidate scan; the assertion that these are the five smallest absolute bearings remains the plan's stated procedure. The revised cohort is a development experiment conditional on aligned starting geometry, separate from attempt 2 and from the CPU held-out test.

## Scope and provenance

- Executed-plan SHA-256: `b703a89d2b6a7fb820175d24e23f8ca582ff386a58a9ae715f09da8b68989a56`; exact source-plan/manifest conformity passes.
- Primary eligibility is based on `[200,900)` window validity; timeout does not withhold a valid primary.
- Contact absence covers the four configured torso/pelvis/thigh pairs at control endpoints, not full-body or substep collision clearance.
- No physics rerun, pod operation, source modification or billing-readiness refresh was performed for this readback.
