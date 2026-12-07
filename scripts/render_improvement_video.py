#!/usr/bin/env python3
"""Render a submission video of the G1 walking under an actuator fault: the frozen walker with NO
correction (falls) beside the same walker with the PROPOSED correction (keeps walking), on the same
scenario and sensor draws. Uses the proven bench rollout to produce the trajectories, then replays
qpos through the MuJoCo renderer. GPU + EGL needed for the render (run on a pod).

  MUJOCO_GL=egl python scripts/render_improvement_video.py --proposed wm_rollout \
      --checkpoint checkpoints/nominal_s1 --wm-weights results/wm1_v0/weights.npz \
      --out results/improvement_video_$(date -u +%Y%m%dT%H%M%SZ)

The rollout is saved to <out>/trajectory.npz BEFORE rendering, so a render failure can be retried
from the saved trajectory with --from-npz <out>/trajectory.npz (no GPU rollout needed).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build_rollout_traces(args):
    """Run none + proposed on one family; return dict with qpos/alive/onset per arm (step, ep, ...)."""
    import jax
    import jax.numpy as jp
    from foresight.adaptive import bench as B
    from foresight.adaptive import estimation as E
    from foresight.adaptive import sensing as S
    from foresight.adaptive import world_model as WM
    from foresight.adaptive.actuator_env import AdaptiveJoystick
    from foresight.envs.g1_impact import default_config
    from foresight.eval import rollout as R

    tuned = json.loads(Path(args.heuristic).read_text()) if args.heuristic else {}
    rls_cfg = E.RLSConfig(**tuned.get("rls", {}))
    heur_cfg = E.HeuristicConfig(**tuned.get("heuristic", {}))
    telemetry = {"exact": S.EXACT, "declared": S.DECLARED, "declared_fast": S.DECLARED_FAST}[args.telemetry]

    cfg = default_config()
    cfg.impact.resample_on_autoreset = False
    cfg.impact.miss_fraction = 0.0
    cfg.impact.reset_perturb = 1.0
    cfg.push_config.enable = False
    cfg.episode_length = args.steps
    env = AdaptiveJoystick(config=cfg, config_overrides={"impl": args.impl}, telemetry=True)

    wm_params = WM.load_params(args.wm_weights)
    wm_kp = env.mj_model.actuator_gainprm[:, 0]
    specs = {
        "none": B.METHODS["none"]._replace(rls=rls_cfg, heuristic=heur_cfg),
        args.proposed: B.MethodSpec(args.proposed, external=True, oracle=False, rls=rls_cfg,
                                    candidate=WM.make(wm_params, env.leg_actuator_mask, wm_kp,
                                                      mode=args.proposed, horizon=args.wm_horizon, lam=args.wm_lambda)),
    }
    policy = R.load_policy(args.checkpoint, deterministic=True)
    schedule = B.WALK_ONLY

    # Same scenarios and seed for both arms (one batch so every episode is captured in the trace).
    # Dev-split seed and telemetry composition, matching scripts/eval_adaptive_bench.py exactly.
    import zlib
    family = B.FAMILIES[args.family]
    seed = 11000 + 37 * (zlib.crc32(args.family.encode()) % 997)
    scenario = B.draw_scenarios(family, seed, args.episodes, env)
    combined = telemetry._replace(
        torque_scale=family.telemetry.torque_scale if family.telemetry.torque_scale != 1.0 else telemetry.torque_scale,
        torque_bias_nm=family.telemetry.torque_bias_nm or telemetry.torque_bias_nm,
        latency_min=max(family.telemetry.latency_min, telemetry.latency_min),
        latency_max=max(family.telemetry.latency_max, telemetry.latency_max),
    ).validate()
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(jp.arange(args.episodes, dtype=jp.int32))
    reset = jax.vmap(env.reset)
    initial = R.set_scenario(env, reset(keys), projectile_enabled=False,
                             command=jp.zeros((args.episodes, 3), jp.float32))
    sub = {k: jp.asarray(v) for k, v in scenario.items() if k != "ids"}

    out = {}
    for name, spec in specs.items():
        execute = B.build_bench_rollout(env, policy, spec, combined, schedule, args.steps, trace=True)
        res = jax.device_get(execute(initial, sub))
        tr = res["trace"]
        out[name] = {"qpos": np.asarray(tr["qpos"]), "alive": np.asarray(tr["alive"])}
    out["onset"] = np.asarray(scenario["onset"])
    out["nq"] = out["none"]["qpos"].shape[-1]
    out["dt"] = float(env.dt)
    out["family"] = args.family
    out["proposed"] = args.proposed
    # mj_model XML path for the renderer (reconstruct the same model there)
    return out, env


def pick_episode(traces):
    """Episode where 'none' falls and the proposed arm survives; else the earliest 'none' fall."""
    none_alive, prop_alive = traces["none"]["alive"], traces[traces["proposed"]]["alive"]
    none_falls = none_alive.min(axis=0) < 0.5           # (E,)
    prop_survives = prop_alive.min(axis=0) >= 0.5
    good = np.where(none_falls & prop_survives)[0]
    if len(good):
        # the one where none falls earliest (most dramatic, clearest contrast)
        fall_step = np.argmax(none_alive[:, good] < 0.5, axis=0)
        return int(good[np.argmin(fall_step)]), True
    if none_falls.any():
        ep = int(np.where(none_falls)[0][0])
        return ep, False
    return 0, False


def render(traces, ep, env, out: Path, contrast: bool):
    import mujoco
    model = env.mj_model
    dt = traces["dt"]
    onset = int(traces["onset"][ep])
    arms = [("none", "No correction"), (traces["proposed"], "Proposed: world-model correction")]
    W, H = 480, 480
    try:
        renderer = mujoco.Renderer(model, H, W)
    except Exception as e:
        raise SystemExit(f"RENDER BACKEND UNAVAILABLE ({e!r}); rerun on a GPU pod with MUJOCO_GL=egl. "
                         f"Trajectory saved at {out/'trajectory.npz'}.")
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = model.body("pelvis").id
    cam.distance, cam.elevation, cam.azimuth = 3.2, -12, 90
    data = mujoco.MjData(model)

    from PIL import Image, ImageDraw, ImageFont
    def font(sz):
        try: return ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf", sz)
        except OSError: return ImageFont.load_default()
    T = traces["none"]["qpos"].shape[0]
    frames_dir = out / "_frames"; frames_dir.mkdir(exist_ok=True)
    fell_at = {}
    for a, _ in arms:
        al = traces[a]["alive"][:, ep]
        fell_at[a] = int(np.argmax(al < 0.5)) if (al < 0.5).any() else None
    for t in range(T):
        panels = []
        for a, label in arms:
            qpos = traces[a]["qpos"][t, ep]
            data.qpos[:] = qpos; data.qvel[:] = 0; mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            img = Image.fromarray(renderer.render())
            d = ImageDraw.Draw(img)
            d.text((12, 10), label, fill=(20, 28, 40), font=font(20))
            fa = fell_at[a]
            if fa is not None and t >= fa:
                d.rectangle([0, 0, W - 1, H - 1], outline=(176, 74, 74), width=6)
                d.text((12, H - 34), "FALL", fill=(176, 74, 74), font=font(26))
            panels.append(np.asarray(img))
        strip = np.concatenate(panels, axis=1)
        board = Image.new("RGB", (strip.shape[1], strip.shape[0] + 44), "white")
        board.paste(Image.fromarray(strip), (0, 44))
        d = ImageDraw.Draw(board)
        ts = t * dt
        faulted = t >= onset
        d.text((12, 10), f"G1 walking, gain 0.55 on the leg servos   t = {ts:4.1f}s   "
                + ("FAULT ACTIVE" if faulted else f"healthy (fault at t={onset*dt:.1f}s)"),
                fill=(176, 74, 74) if faulted else (91, 100, 114), font=font(19))
        board.save(frames_dir / f"f_{t:04d}.png")
    out_mp4 = out / "improvement_walking.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(round(1 / dt)),
                    "-i", str(frames_dir / "f_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-r", "30", str(out_mp4)], check=True)
    for f in frames_dir.glob("*.png"): f.unlink()
    frames_dir.rmdir()
    return out_mp4, fell_at, onset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposed", default="wm_rollout", choices=["wm_rollout", "wm_cautious", "wm_inverse"])
    ap.add_argument("--family", default="gain_055")
    ap.add_argument("--telemetry", default="declared")
    ap.add_argument("--checkpoint", default="checkpoints/nominal_s1")
    ap.add_argument("--wm-weights", default="results/wm1_v0/weights.npz")
    ap.add_argument("--heuristic", default="results/tune_heuristic_dev_cpu_v0/heuristic.json")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--impl", default="warp")
    ap.add_argument("--wm-horizon", type=int, default=5)
    ap.add_argument("--wm-lambda", type=float, default=0.01)
    ap.add_argument("--from-npz", default=None, help="skip the rollout and render from a saved trajectory.npz")
    ap.add_argument("--out", default=f"results/improvement_video_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = []

    class EnvStub:  # for --from-npz we rebuild only the model
        pass

    if a.from_npz:
        z = np.load(a.from_npz, allow_pickle=True)
        traces = {k: z[k].item() if z[k].dtype == object else z[k] for k in z.files}
        import mujoco
        from foresight.adaptive.actuator_env import AdaptiveJoystick
        from foresight.envs.g1_impact import default_config
        cfg = default_config(); cfg.episode_length = a.steps
        env = AdaptiveJoystick(config=cfg, config_overrides={"impl": "jax"}, telemetry=True)
    else:
        traces, env = build_rollout_traces(a)
        # save trajectory BEFORE rendering so a render failure loses nothing
        np.savez_compressed(out / "trajectory.npz",
                            **{f"{arm}_qpos": traces[arm]["qpos"] for arm in ("none", a.proposed)},
                            **{f"{arm}_alive": traces[arm]["alive"] for arm in ("none", a.proposed)},
                            onset=traces["onset"], dt=traces["dt"], proposed=a.proposed, family=a.family)
        log.append(f"trajectory saved: {out/'trajectory.npz'}")

    # normalize the --from-npz layout back to the dict shape render() expects
    if a.from_npz:
        traces = {"none": {"qpos": z["none_qpos"], "alive": z["none_alive"]},
                  a.proposed: {"qpos": z[f"{a.proposed}_qpos"], "alive": z[f"{a.proposed}_alive"]},
                  "onset": z["onset"], "dt": float(z["dt"]), "proposed": a.proposed}

    ep, contrast = pick_episode(traces)
    log.append(f"selected episode {ep}; contrast(none falls & proposed survives)={contrast}")
    print("\n".join(log), flush=True)
    mp4, fell_at, onset = render(traces, ep, env, out, contrast)
    (out / "report.md").write_text(
        f"# Improvement video\n\nFamily {a.family}, telemetry {a.telemetry}, proposed arm `{a.proposed}`, "
        f"episode {ep}, fault onset step {onset}.\n\n"
        f"- no correction: {'fell at step ' + str(fell_at['none']) if fell_at['none'] is not None else 'did not fall'}\n"
        f"- proposed: {'fell at step ' + str(fell_at[a.proposed]) if fell_at[a.proposed] is not None else 'did not fall'}\n"
        f"- contrast clip (none falls, proposed survives): {contrast}\n\nVideo: `improvement_walking.mp4`.\n")
    print("wrote", mp4, "| contrast =", contrast, flush=True)


if __name__ == "__main__":
    main()
