#!/usr/bin/env python3
# Copyright 2026 Prasuna Chatla. Apache-2.0.
"""Generate world-model training data on the bench (experiment P2 of the v2 proposal).

Runs the paired bench rollout of eval_adaptive_bench.py with a continuous scenario
distribution instead of the nine discrete families, and records every episode's packet
stream and plant state for the twelve leg servos:

  gains      per episode: healthy (15 %), one shared leg gain g ~ U(0.5, 1) (45 %) or
             independent per-servo leg gains ~ U(0.5, 1) (40 %)
  schedule   onset ~ U(50, 150) steps; return to 1.0 after U(50, 150) steps on half the episodes
  channel    the three telemetry presets of the paper (exact, declared_fast, declared)
  arms       none (uncorrected walker), estimated_inverse (fault-correlated corrections),
             excite (random smooth leg offsets, the exploration the world model needs)

Everything the bench enforces stays: the same walker, the same schedule, the same bound
and slew limits, a manifest written before physics, a minute ceiling. Per-step traces are
stored for the leg servos only (float32), compressed, one file per batch.

CPU dry run (a few minutes, mostly JIT):
  JAX_PLATFORMS=cpu python scripts/gen_wm_data.py --dry-run --out /tmp/wm_dryrun

Pod (RTX 6000 Ada, ~30-45 min):
  python scripts/gen_wm_data.py --impl warp --episodes 256 --batch 256 \
      --telemetry exact,declared_fast,declared --arms none,estimated_inverse,excite \
      --out results/wm_data_$(date -u +%Y%m%dT%H%M%SZ) --max-minutes 60
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TELEMETRY_PRESETS = {"exact": "EXACT", "declared": "DECLARED", "declared_fast": "DECLARED_FAST"}
TRACE_KEYS = ("pkt_position", "pkt_velocity", "pkt_torque", "pkt_target", "pkt_valid", "pkt_arrival",
              "q_true", "reference", "requested", "effective", "g_hat", "reason", "gain_true_active",
              "alive", "command", "loss", "velocity")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=str))


def draw_wm_scenarios(seed, count, env, healthy_frac=0.15, shared_frac=0.45, g_lo=0.5, g_hi=1.0,
                      onset=(50, 150), return_after=(50, 150), return_frac=0.5):
    """Continuous per-episode scenarios; same dict shape as bench.draw_scenarios."""
    rng = np.random.default_rng(seed)
    nu = env.action_size
    leg = np.asarray(env.leg_actuator_mask, bool)
    u = rng.random(count)
    kind = np.where(u < healthy_frac, 0, np.where(u < healthy_frac + shared_frac, 1, 2))
    gains = np.ones((count, nu), np.float32)
    shared = rng.uniform(g_lo, g_hi, size=count).astype(np.float32)
    per_servo = rng.uniform(g_lo, g_hi, size=(count, nu)).astype(np.float32)
    for i in range(count):
        if kind[i] == 1:
            gains[i, leg] = shared[i]
        elif kind[i] == 2:
            gains[i, leg] = per_servo[i, leg]
    on = rng.integers(onset[0], onset[1], size=count, dtype=np.int32)
    ret_draw = on + rng.integers(return_after[0], return_after[1], size=count, dtype=np.int32)
    has_return = rng.random(count) < return_frac
    ret = np.where(has_return, ret_draw, np.int32(2 ** 30)).astype(np.int32)
    return {
        "ids": [f"wm_seed{seed}_env{i:05d}" for i in range(count)],
        "onset": on, "return": ret, "gain": gains, "kind": kind.astype(np.int32),
        "damping_scale": np.ones(count, np.float32),
        "speed": rng.choice(np.array([0.4, 0.6], dtype=np.float32), size=count),
        "sensor_key": rng.integers(0, 2 ** 31 - 1, size=count, dtype=np.int64).astype(np.int32),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=256, help="episodes per (preset, arm) cell")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--telemetry", default="exact,declared_fast,declared")
    ap.add_argument("--arms", default="none,estimated_inverse,excite")
    ap.add_argument("--impl", choices=("warp", "jax"), default="warp")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--heuristic", type=Path, default=ROOT / "results/tune_heuristic_dev_cpu_v0/heuristic.json")
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/nominal_s1")
    ap.add_argument("--excite-sigma", type=float, default=0.08)
    ap.add_argument("--max-minutes", type=float, default=60.0)
    ap.add_argument("--dry-run", action="store_true", help="4 episodes, 40 steps, CPU, one preset")
    args = ap.parse_args(argv)
    if args.dry_run:
        args.episodes, args.batch, args.steps, args.impl, args.allow_cpu = 4, 4, 40, "jax", True
        args.telemetry, args.arms = "declared", "none,excite"
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    import jax
    import jax.numpy as jp
    from foresight.adaptive import bench as B
    from foresight.adaptive import estimation as E
    from foresight.adaptive import excite as X
    from foresight.adaptive import sensing as S
    from foresight.adaptive.actuator_env import AdaptiveJoystick
    from foresight.envs.g1_impact import default_config
    from foresight.eval import rollout as R

    devices = jax.devices()
    if not args.allow_cpu and not any(d.platform == "gpu" for d in devices):
        raise RuntimeError("GPU required; --allow-cpu is for local checks only.")
    telemetry = {name: getattr(S, TELEMETRY_PRESETS[name]) for name in args.telemetry.split(",")}
    tuned = json.loads(args.heuristic.read_text()) if args.heuristic.exists() else {}
    rls_cfg = E.RLSConfig(**tuned.get("rls", {}))
    checkpoint = R.latest_checkpoint(args.checkpoint)

    cfg = default_config()
    cfg.impact.resample_on_autoreset = False
    cfg.impact.miss_fraction = 0.0
    cfg.impact.reset_perturb = 1.0
    cfg.push_config.enable = False
    cfg.episode_length = args.steps
    env = AdaptiveJoystick(config=cfg, config_overrides={"impl": args.impl}, telemetry=True)
    policy = R.load_policy(checkpoint, deterministic=True)
    specs = {}
    for arm in args.arms.split(","):
        if arm in ("none", "estimated_inverse"):
            specs[arm] = B.METHODS[arm]._replace(rls=rls_cfg)
        elif arm == "excite":
            specs[arm] = B.MethodSpec("candidate", external=True, oracle=False, rls=rls_cfg,
                                      candidate=X.make(env.leg_actuator_mask, seed=args.seed, sigma_rad=args.excite_sigma))
        else:
            ap.error(f"unknown arm {arm}")

    versions = {}
    for name in ("jax", "mujoco", "mujoco-mjx", "warp-lang", "brax"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    manifest = {
        "experiment": "P2 world-model training data on the paired bench (continuous gains)",
        "seed": args.seed, "episodes_per_cell": args.episodes, "batch": args.batch, "steps": args.steps,
        "telemetry": {k: S.summarize(v) for k, v in telemetry.items()}, "arms": list(specs),
        "scenario_distribution": {"healthy_frac": 0.15, "shared_gain_frac": 0.45, "per_servo_frac": 0.40,
                                  "gain_range": [0.5, 1.0], "onset_steps": [50, 150], "return_after_steps": [50, 150], "return_frac": 0.5},
        "excite": {"sigma_rad": args.excite_sigma, "rho": 0.85, "memory": 8, "clip_rad": 0.15},
        "rls": dict(rls_cfg._asdict()), "impl": args.impl, "devices": [str(d) for d in devices], "versions": versions,
        "checkpoint": str(checkpoint), "dry_run": args.dry_run, "max_minutes": args.max_minutes,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(args.out / "manifest.json", manifest)
    write_json(args.out / "actuators.json", {
        "names": list(env.actuator_joint_names), "kp": [float(v) for v in env.mj_model.actuator_gainprm[:, 0]],
        "leg_mask": [bool(v) for v in env.leg_actuator_mask],
        "ctrl_range": [[float(a), float(b)] for a, b in env.mj_model.actuator_ctrlrange],
        "ctrl_limited": [bool(v) for v in env.mj_model.actuator_ctrllimited],
    })
    print("manifest written:", args.out / "manifest.json", flush=True)

    leg_idx = np.asarray([i for i, m in enumerate(env.leg_actuator_mask) if m])
    reset = jax.jit(jax.vmap(env.reset))
    schedule = B.WALK_TURN_STOP_RESUME
    scenario = draw_wm_scenarios(args.seed, args.episodes, env)
    cells = []
    stopped = False
    for tele_name, tele_cfg in sorted(telemetry.items()):
        for arm, spec in specs.items():
            if stopped:
                break
            execute = B.build_bench_rollout(env, policy, spec, tele_cfg, schedule, args.steps, trace=True)
            t_cell = time.monotonic()
            falls, n_done = 0, 0
            for b, start in enumerate(range(0, args.episodes, args.batch)):
                if (time.monotonic() - started) / 60 > args.max_minutes:
                    print("minute ceiling reached; stopping after the batches already written", flush=True)
                    stopped = True
                    break
                stop = min(start + args.batch, args.episodes)
                keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(args.seed), i))(jp.arange(start, stop, dtype=jp.int32))
                initial = reset(keys)
                initial = R.set_scenario(env, initial, projectile_enabled=False, command=jp.zeros((stop - start, 3), jp.float32))
                sub = {k: jp.asarray(v[start:stop]) for k, v in scenario.items() if k not in ("ids", "kind")}
                result = jax.device_get(execute(initial, sub))
                trace = result.pop("trace")
                out = {}
                for k in TRACE_KEYS:
                    if k not in trace:
                        continue
                    v = np.asarray(trace[k])
                    if v.ndim == 3 and v.shape[-1] == len(env.leg_actuator_mask):
                        v = v[:, :, leg_idx]
                    out[k] = v
                np.savez_compressed(args.out / f"trace_{tele_name}_{arm}_b{b:03d}.npz",
                                    onset=scenario["onset"][start:stop], ret=scenario["return"][start:stop],
                                    gain=scenario["gain"][start:stop][:, leg_idx], kind=scenario["kind"][start:stop],
                                    speed=scenario["speed"][start:stop], episode_index=np.arange(start, stop, dtype=np.int32),
                                    **out)
                alive = np.asarray(result["alive"])
                falls += int((~alive).sum()); n_done += stop - start
            cells.append({"telemetry": tele_name, "arm": arm, "episodes": n_done, "falls": falls,
                          "seconds": round(time.monotonic() - t_cell, 1)})
            print(f"{tele_name} {arm}: episodes={n_done} falls={falls} time={time.monotonic() - t_cell:.0f}s", flush=True)
    write_json(args.out / "summary.json", {"cells": cells, "stopped_at_ceiling": stopped,
                                           "elapsed_seconds": round(time.monotonic() - started, 1)})
    print("done:", args.out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
