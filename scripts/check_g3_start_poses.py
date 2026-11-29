#!/usr/bin/env python3
"""Pre-launch guard: the base locomotion environment randomizes the start pose at reset (xy within
+-0.5 m, heading uniformly in +-pi). The G3 navigator ends a run at tick 30 if the head camera has not
confirmed the cylinder, so a seed whose start faces away from the course produces a null episode after
minutes of compilation (G3-B2 attempt 2 lost 32 episodes this way). This script resets every seed of a
plan with the same environment configuration the evaluator uses and refuses any seed whose initial
bearing from heading to the cylinder exceeds the limit. No policy, no physics step, no GPU needed.

  python scripts/check_g3_start_poses.py --plan docs/adaptive_execution/G3_B2_MULTISEED_20261129.json \
      --out start_poses.json [--max-bearing-rad 0.30]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-bearing-rad", type=float, default=0.30)
    args = ap.parse_args(argv)
    plan = json.loads(args.plan.read_text())
    common = plan["common"]
    seeds = sorted({int(a["seed"]) for a in plan["arms"]})

    import numpy as np
    import jax
    from foresight.adaptive.actuator_env import AdaptiveJoystick
    from foresight.envs.g1_impact import default_config

    cfg = default_config()
    cfg.episode_length = max(int(common["steps"]) + 25, 500)
    cfg.impact.reset_perturb = 0.0
    cfg.impact.hit_time_range = [1000.0, 1001.0]
    cfg.impact.resample_on_autoreset = False
    cfg.impact.static_obstacle.enabled = True
    cfg.impact.static_obstacle.x = float(common["obstacle_x"])
    cfg.impact.static_obstacle.y = 0.0
    env = AdaptiveJoystick(config=cfg, config_overrides={"impl": "jax"}, telemetry=True)
    reset = jax.jit(env.reset)
    rows, bad = [], []
    for seed in seeds:
        st = reset(jax.random.PRNGKey(seed))
        pos = np.asarray(st.data.xpos[env._pelvis_body])
        rot = np.asarray(st.data.xmat[env._pelvis_body]).reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        bearing = math.atan2(0.0 - pos[1], float(common["obstacle_x"]) - pos[0])
        rel = math.atan2(math.sin(bearing - yaw), math.cos(bearing - yaw))
        row = {"seed": seed, "x": float(pos[0]), "y": float(pos[1]), "yaw_rad": yaw,
               "bearing_to_cylinder_rad": rel, "ok": abs(rel) <= args.max_bearing_rad}
        rows.append(row)
        if not row["ok"]:
            bad.append(seed)
    report = {"plan": str(args.plan), "max_bearing_rad": args.max_bearing_rad, "seeds": rows, "rejected": bad}
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    for r in rows:
        print(f"seed {r['seed']:>4d}: start ({r['x']:+.3f}, {r['y']:+.3f}) yaw {r['yaw_rad']:+.3f} rad, "
              f"bearing to cylinder {r['bearing_to_cylinder_rad']:+.3f} rad -> {'ok' if r['ok'] else 'FACES AWAY'}")
    if bad:
        print("REFUSED: seeds facing away from the course:", bad)
        return 2
    print("all seeds face the course")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
