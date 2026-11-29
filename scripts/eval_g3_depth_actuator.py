#!/usr/bin/env python3
"""One instrumented G1 depth-navigation development episode.

Comparisons require separately audited paired episodes; a seed does not guarantee
an identical GPU trajectory or identical closed-loop camera images. The control loop never receives true obstacle
world coordinates; those are used to evaluate detection/contact afterwards.
A failure to calibrate metric depth, maintain fresh frames, compile the static
cylinder or render video is recorded as a failed gate, never hidden by a
ground-truth fallback.

Example on a pinned G1/JAX pod:
  PYTHONPATH=. python scripts/eval_g3_depth_actuator.py \
      --out /workspace/g1_scene_diagnostics/nominal_01 --steps 1200 \
      --fault-gain 1 --adapter none --heuristic-json frozen_heuristic.json

Produces episode_manifest.json, run_status.json, control_trace.jsonl,
frames.jsonl, head_depth_first.npy, and optionally an actual simulator H.264 MP4.
This IS the development actuator-adaptation plus navigation integration; NOT a trained VLA or hardware result.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

# Direct CLI execution sets sys.path to scripts/, including from an unrelated
# working directory. Keep the lightweight evidence helpers importable before
# argparse handles --help; simulator imports stay deferred until execution.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from foresight.adaptive.navigation_evidence import (
    SCHEMA_VERSION, TERM_REASON_MAPPING, append_record, checkpoint_digest,
    finite_fields, json_value, post_step_outcome, source_ages, write_json,
)

CHECKPOINT = Path("checkpoints/nominal_s1/000202342400")
CHECKPOINT_SHA = "14bd6650f06c4e3171b6e2d2403ef0da5d9dd3604709f0c22b488329dd0223de"


def ground_score(depth, cam_pos, cam_rot, fovy, ray, flip):
    import numpy as np
    from scripts.depth_detector import pixel_dirs, backproject
    directions = pixel_dirs(depth.shape[0], fovy, flip)
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 50.0)
    xyz = backproject(np.where(valid, depth, 1.0), cam_pos, cam_rot,
                      directions, ray)
    support = valid & (np.abs(xyz[..., 2]) < 0.08)
    return int(support.sum())


def calibrate(depth, cam_pos, cam_rot, fovy):
    options = []
    for ray in (False, True):
        for flip in (False, True):
            n = ground_score(depth, cam_pos, cam_rot, fovy, ray, flip)
            options.append((n, ray, flip))
    best = max(options, key=lambda p: p[0])
    if best[0] < 12:
        raise RuntimeError(
            "No trustworthy ground-pixel depth calibration; "
            "stop rather than infer obstacle from uncalibrated pixels")
    return {"ground_pixels": best[0], "depth_is_ray": best[1],
            "flip_rows": best[2],
            "candidate_ground_pixel_counts": [
                {"count": n, "ray": ray, "flip": flip}
                for n, ray, flip in options]}


def collision_count(model, data, obstacle_geom_id):
    return sum(obstacle_geom_id in (int(data.contact[i].geom1),
                                    int(data.contact[i].geom2))
               for i in range(data.ncon))


def encode_real_frames(frames, output, fps):
    if not frames:
        raise RuntimeError("No actual simulator frames to encode")
    width = frames[0].shape[1]
    height = frames[0].shape[0]
    if shutil.which("ffmpeg"):
        argv = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v",
                f"{width}x{height}", "-r", str(fps), "-i", "-",
                "-an", "-c:v", "libx264", "-crf", "23",
                "-pix_fmt", "yuv420p", str(output)]
        payload = b"".join(im.tobytes() for im in frames)
        process = subprocess.run(argv, input=payload, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, timeout=120)
        if process.returncode:
            raise RuntimeError("ffmpeg failed (exit " + str(process.returncode) + ")")
    else:
        import imageio.v2 as imageio
        imageio.mimsave(str(output), frames, fps=fps, codec="libx264")
    if not output.is_file() or output.stat().st_size < 1000:
        raise RuntimeError("Rendered MP4 was not written or is empty")
    return int(output.stat().st_size)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--depth-res", type=int, default=96)
    parser.add_argument("--capture-every", type=int, default=5)
    parser.add_argument("--render-video", action="store_true")
    parser.add_argument("--goal-x", type=float, default=5.0)
    parser.add_argument("--obstacle-x", type=float, default=2.8)
    parser.add_argument("--adapter", choices=("none", "heuristic_gate", "estimated_inverse"), default="none")
    parser.add_argument("--fault-gain", type=float, default=0.70)
    parser.add_argument("--fault-onset", type=int, default=200)
    parser.add_argument("--fault-return", type=int, default=900)
    parser.add_argument("--heuristic-json", type=Path, required=True,
                        help="Frozen RLS/gate record, also used by correction-off's shadow observer")
    args = parser.parse_args(argv)
    if not (200 <= args.steps <= 1200 and 48 <= args.depth_res <= 160
            and args.capture_every in (2, 5, 10)
            and 4.0 <= args.goal_x <= 7.0
            and 2.3 <= args.obstacle_x <= 3.5
            and 0.5 <= args.fault_gain <= 1.0
            and 0 <= args.fault_onset < args.fault_return <= args.steps):
        parser.error("diagnostic parameters outside supported development range")
    if not args.heuristic_json.is_file():
        parser.error("every arm requires an existing frozen --heuristic-json")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("output must be new/empty: never overwrite a prior attempt")
    return args


def main(argv=None):
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    # Create status before importing the physics runtime, so dependency failures
    # are preserved as incomplete attempts as well.
    status = {
        "schema_version": SCHEMA_VERSION,
        "kind": "G3_DEPTH_ACTUATOR_DEVELOPMENT_PAIRED",  # legacy auditor discriminator
        "episode_kind": "SINGLE_EPISODE_NAVIGATION_DEVELOPMENT",
        "pairing_claim": "common scenario seed; GPU trajectories are not guaranteed identical",
        "result": "FAILED_OR_INCOMPLETE",
        "registered_control": "frozen_nominal_joystick",
        "adapter_method": args.adapter,
        "fault_gain_evaluation_only": args.fault_gain,
        "fault_onset_evaluation_only": args.fault_onset,
        "fault_return_evaluation_only": args.fault_return,
        "matched_seed": args.seed,
        "sensing": "real_Renderer_head_depth",
        "obstacle_ground_truth_available_to_policy": False,
        "gain_fault": args.fault_gain != 1.0,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "frames": 0, "collision_frames": 0, "frames_checked": 0,
        "physical_contact_ticks": 0, "adapter_nonzero_control_ticks": 0,
        "executed_control_steps": 0, "ended_at_step": -1,
        "nonfinite_ticks": 0, "fall_count": 0,
        "fell": False, "parent_done": False, "terminated": False,
        "term_reason": 0, "termination_reason_mapping": TERM_REASON_MAPPING,
        "fall_definition": "environment latch: parent termination or sustained torso tilt",
        "confirmed_obstacle": False, "goal_reached": False,
        "contact_definition": "explicit torso/pelvis/thigh pairs sampled at each control-tick endpoint; substep and full-body contacts unmeasured",
        "control_trace": "control_trace.jsonl",
    }
    write_json(args.out / "config.json", dict(vars(args), schema_version=SCHEMA_VERSION))
    write_json(args.out / "run_status.json", status)
    t0 = time.monotonic()
    frames, log = [], []
    reason = "startup"
    failure = None
    frame_stream = (args.out / "frames.jsonl").open("a")
    trace_stream = (args.out / "control_trace.jsonl").open("a")
    try:
        import numpy as np
        import jax
        import jax.numpy as jp
        import mujoco
        from foresight.adaptive.actuator_env import AdaptiveJoystick
        from foresight.adaptive.single_causal_controller import SingleCausalAdapter
        from foresight.adaptive import sensing as S
        from foresight.envs.g1_impact import default_config
        from foresight.adaptive.obstacle_depth import ObstacleNavigator, detect_from_depth
        from foresight.adaptive.obstacle_scene_xml import OBSTACLE_GEOM, COLLISION_TARGETS
        from foresight.eval import rollout as R

        source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], text=True).strip())
        status.update(source_commit=source, source_tree_clean=not dirty,
                      hardware=[str(d) for d in jax.devices()])
        if dirty:
            raise RuntimeError("Tracked scientific source is dirty; pin a clean commit before physics")
        frozen_bytes = args.heuristic_json.read_bytes()
        frozen_record = json.loads(frozen_bytes)
        (args.out / "frozen_heuristic.json").write_bytes(frozen_bytes)
        checkpoint_sha = checkpoint_digest(CHECKPOINT)
        if checkpoint_sha != CHECKPOINT_SHA:
            raise RuntimeError("Frozen nominal checkpoint digest mismatch")
        status.update(checkpoint_tree_sha256=checkpoint_sha,
                      heuristic_file_sha256=hashlib.sha256(frozen_bytes).hexdigest())
        cfg = default_config()
        cfg.episode_length = max(args.steps + 25, 500)
        cfg.impact.reset_perturb = 0.0
        cfg.impact.hit_time_range = [1000.0, 1001.0]
        cfg.impact.resample_on_autoreset = False
        cfg.impact.static_obstacle.enabled = True
        cfg.impact.static_obstacle.x = args.obstacle_x
        cfg.impact.static_obstacle.y = 0.0
        # Identical telemetry physics graph in every arm. Correction-off runs
        # the same causal observer, but its actual requested offset is zero.
        env = AdaptiveJoystick(config=cfg, config_overrides={"impl": "jax"}, telemetry=True)
        adapter = SingleCausalAdapter(
            env, frozen_record, seed=args.seed + 30000,
            method="estimated_inverse" if args.adapter == "estimated_inverse" else "heuristic_gate")
        model = env.mj_model
        obstacle_id = model.geom(OBSTACLE_GEOM).id
        camera_id = model.camera("head_cam").id
        contact_sensor_indices = [
            int(model.sensor_adr[model.sensor("g1_obstacle_" + tag + "_found").id])
            for _, tag in COLLISION_TARGETS]
        contact_pairs = {
            (int(model.pair_geom1[i]), int(model.pair_geom2[i]))
            for i in range(model.npair)}
        for target, _ in COLLISION_TARGETS:
            target_id = model.geom(target).id
            if not ({(obstacle_id, target_id), (target_id, obstacle_id)} & contact_pairs):
                raise RuntimeError("Missing configured physical obstacle contact pair: " + target)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "episode_kind": "SINGLE_EPISODE_NAVIGATION_DEVELOPMENT",
            "source_commit": source,
            "checkpoint_tree_sha256": checkpoint_sha,
            "heuristic_file_sha256": status["heuristic_file_sha256"],
            "checkpoint_path": str(CHECKPOINT),
            "actuator_joint_names": list(env.actuator_joint_names),
            "leg_actuator_mask": np.asarray(env.leg_actuator_mask).tolist(),
            "dt_s": float(env.dt), "control_hz": 1.0 / float(env.dt),
            "depth_hz": 1.0 / (float(env.dt) * args.capture_every),
            "correction_limits": {
                "max_correction_rad": env.max_correction_rad,
                "max_correction_rate_rad_s": env.max_correction_rate_rad_s},
            "contact_target_names": [name for name, _ in COLLISION_TARGETS],
            "contact_sampling": "control_tick_endpoint",
            "contact_scope": "torso_pelvis_two_thighs_only",
            "termination_reason_mapping": TERM_REASON_MAPPING,
            "source_age_definition": "now=t for pre and post; -1 denotes no sample; post update usable only at t+1",
            "velocity_definition": "MuJoCo pelvis local linear velocity, pre/post physics",
            "yaw_rate_definition": "wrapped post-minus-pre pelvis yaw divided by dt",
            "goal_radius_m": 0.2,
            "observer_in_all_arms": True,
            "telemetry": S.summarize(adapter.telemetry),
            "resolved_rls": adapter.rls_config._asdict(),
            "resolved_heuristic": adapter.heuristic_config._asdict(),
            "runtime": {
                "python": sys.version.split()[0], "jax": jax.__version__,
                "mujoco": mujoco.__version__, "devices": status["hardware"],
                "jax_enable_x64": bool(jax.config.jax_enable_x64),
                "jax_default_matmul_precision": jax.config.jax_default_matmul_precision,
                "MUJOCO_GL": os.environ.get("MUJOCO_GL"),
                "XLA_PYTHON_CLIENT_PREALLOCATE": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
            },
            "information_boundary": "True obstacle pose/gain/onset/return only in environment injection and evaluator logs; practical decisions consume causal telemetry and rendered depth",
        }
        write_json(args.out / "episode_manifest.json", manifest)
        policy = R.load_policy(str(CHECKPOINT))
        step_fn = jax.jit(env.step)
        act_fn = jax.jit(policy)
        state = env.reset(jax.random.PRNGKey(args.seed))
        info0 = dict(state.info)
        mask = jp.asarray(env.leg_actuator_mask, bool)
        info0["adaptive_gain"] = jp.where(mask, args.fault_gain, 1.0).astype(jp.float32)
        info0["adaptive_onset_step"] = jp.int32(args.fault_onset)
        info0["adaptive_return_step"] = jp.int32(args.fault_return)
        info0["adaptive_oracle"] = jp.array(False)
        # External request path is common, including zero-request correction-off.
        info0["adaptive_external"] = jp.array(True)
        state = state.replace(info=info0)
        rng = jax.random.PRNGKey(args.seed + 10000)
        cpu_data = mujoco.MjData(model)
        depth_renderer = mujoco.Renderer(model, height=args.depth_res, width=args.depth_res)
        depth_renderer.enable_depth_rendering()
        video_renderer = None
        if args.render_video:
            video_renderer = mujoco.Renderer(model, height=240, width=320)
            free_cam = mujoco.MjvCamera()
            free_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            free_cam.lookat[:] = [2.5, 0.0, 0.9]
            free_cam.distance = 6.8
            free_cam.azimuth = 95
            free_cam.elevation = -25
        nav = ObstacleNavigator(goal=(args.goal_x, 0.0))
        calibration = None
        write_json(args.out / "run_status.json", status)
        for t in range(args.steps):
            data = state.data
            pos = np.asarray(data.xpos[env._pelvis_body]).copy()
            rot = np.asarray(data.xmat[env._pelvis_body]).reshape(3, 3)
            yaw = float(math.atan2(rot[1, 0], rot[0, 0]))
            velocity_pre = np.asarray(env.get_local_linvel(data, "pelvis")).copy()
            if t % args.capture_every == 0:
                cpu_data.qpos[:] = np.asarray(data.qpos)
                cpu_data.qvel[:] = np.asarray(data.qvel)
                mujoco.mj_forward(model, cpu_data)
                headpos = np.asarray(cpu_data.cam_xpos[camera_id]).copy()
                headrot = np.asarray(cpu_data.cam_xmat[camera_id]).reshape(3, 3).copy()
                depth_renderer.update_scene(cpu_data, camera="head_cam")
                depth = np.asarray(depth_renderer.render(), dtype=np.float32).copy()
                if calibration is None:
                    calibration = calibrate(depth, headpos, headrot, model.cam_fovy[camera_id])
                    np.save(args.out / "head_depth_first.npy", depth)
                    write_json(args.out / "depth_calibration.json", calibration)
                detected = detect_from_depth(
                    depth, headpos, headrot, model.cam_fovy[camera_id],
                    tuple(pos[:2]), yaw, t,
                    depth_is_ray=calibration["depth_is_ray"],
                    flip_rows=calibration["flip_rows"], radius_m=0.30)
                nav.ingest(detected, observed_step=t)
                status["confirmed_obstacle"] = nav.obstacle is not None
                collisions = collision_count(model, cpu_data, obstacle_id)
                status["collision_frames"] += int(collisions > 0)
                log.append({
                    "schema_version": SCHEMA_VERSION,
                    "step": t, "x": float(pos[0]), "y": float(pos[1]),
                    "yaw": yaw, "collisions": collisions,
                    "detected": detected is not None,
                    "estimated_xy": list(detected.center_xy) if detected else None,
                    "estimate_confidence": detected.confidence if detected else None,
                    "ground_truth_distance_evaluation_only": float(np.linalg.norm(pos[:2] - np.array([args.obstacle_x, 0.0]))),
                    "hidden_gain_evaluation_only": float(args.fault_gain if args.fault_onset <= t < args.fault_return else 1.0),
                })
                if video_renderer is not None:
                    video_renderer.update_scene(cpu_data, camera=free_cam)
                    frames.append(np.asarray(video_renderer.render()).copy())
                    status["frames"] = len(frames)
            if t >= 30 and nav.obstacle is None:
                reason = "stop_no_confirmed_depth_obstacle"
                if t % args.capture_every == 0 and log:
                    log[-1].update(command_forward_mps=0.0, command_yaw_rps=0.0,
                                   navigator_reason=reason, physics_step_executed=False)
                    append_record(frame_stream, log[-1])
                break
            vx, wz, navigator_reason = nav.command(float(pos[0]), float(pos[1]), yaw, t)
            reason = navigator_reason
            if t % args.capture_every == 0 and log:
                log[-1].update(command_forward_mps=vx, command_yaw_rps=wz,
                               navigator_reason=navigator_reason,
                               physics_step_executed=None)
                append_record(frame_stream, log[-1])
            cmd = jp.array([vx, 0.0, wz], dtype=jp.float32)
            obs = dict(state.obs)
            if obs["state"].ndim != 1 or cmd.shape != (3,):
                raise ValueError("Expected one unbatched G1 observation and 3D command")
            obs["state"] = obs["state"].at[R.CMD_SLICE].set(cmd)
            info = dict(state.info)
            info["command"] = cmd
            info["command_nominal"] = cmd
            rng, key = jax.random.split(rng)
            action, _ = act_fn(obs, key)
            gain_pre = np.asarray(adapter.rls.g_hat).copy()
            source_pre = np.asarray(adapter.rls.last_source_step).copy()
            residual_pre = np.asarray(adapter.rls.residual_sq).copy()
            excitation_pre = np.asarray(adapter.rls.excitation).copy()
            covariance_pre = np.asarray(adapter.rls.cov).copy()
            samples_pre = np.asarray(adapter.rls.n_valid).copy()
            shadow_request = adapter.requested_offset(action, t)
            requested = jp.zeros_like(shadow_request) if args.adapter == "none" else shadow_request
            info["adaptive_requested_offset"] = requested
            decision_reason = np.asarray(adapter.last_reason).copy()
            gate_reason = np.asarray(adapter.last_gate_reason).copy()
            state = state.replace(info=info, obs=obs)
            state = step_fn(state, action)
            jax.block_until_ready(state)
            # Evaluate completed physics first. Observer errors must still leave
            # a row for this actual executed step, with an incomplete status.
            status["executed_control_steps"] += 1
            status["ended_at_step"] = t
            if t % args.capture_every == 0 and log:
                log[-1]["physics_step_executed"] = True
            pos_post = np.asarray(state.data.xpos[env._pelvis_body]).copy()
            rot_post = np.asarray(state.data.xmat[env._pelvis_body]).reshape(3, 3)
            yaw_post = float(math.atan2(rot_post[1, 0], rot_post[0, 0]))
            velocity_post = np.asarray(env.get_local_linvel(state.data, "pelvis")).copy()
            effective = np.asarray(state.info["adaptive_effective_delta"]).copy()
            bounded_step = np.asarray(state.info["adaptive_step_delta"]).copy()
            live_sensor = np.asarray(state.data.sensordata)[contact_sensor_indices]
            cylinder_contact = bool(np.any(live_sensor > 0))
            fell = bool(np.asarray(state.info["fell"]))
            parent_done = bool(np.asarray(state.done))
            terminated = bool(np.asarray(state.info["terminated"]))
            term_reason = int(np.asarray(state.info["term_reason"]))
            finite_check = {
                "qpos_post": np.asarray(state.data.qpos), "qvel_post": np.asarray(state.data.qvel),
                "command": np.asarray(cmd), "policy_action": np.asarray(action),
                "velocity_body_pre_mps": velocity_pre, "velocity_body_post_mps": velocity_post,
                "pose_pre_xyz": pos, "pose_post_xyz": pos_post,
                "requested_offset_rad": np.asarray(requested), "effective_offset_rad": effective,
                "bounded_step_offset_rad": bounded_step, "gain_estimate_pre": gain_pre,
                "contact_sensor_values": live_sensor,
            }
            invalid = finite_fields(finite_check)
            delivery_error = None
            try:
                adapter.assimilate_captured(state.info, t)
            except Exception as exc:
                delivery_error = exc
            source_post = np.asarray(adapter.rls.last_source_step).copy()
            gain_post = np.asarray(adapter.rls.g_hat).copy()
            invalid += finite_fields({"gain_estimate_post": gain_post})
            yaw_delta = math.atan2(math.sin(yaw_post - yaw), math.cos(yaw_post - yaw))
            trace = {
                "schema_version": SCHEMA_VERSION, "tick": t,
                "time_pre_s": float(np.asarray(data.time)),
                "time_post_s": float(np.asarray(state.data.time)),
                "adapter_method": args.adapter,
                "command": np.asarray(cmd),
                "velocity_body_pre_mps": velocity_pre, "velocity_body_post_mps": velocity_post,
                "pose_pre_xyz": pos, "pose_post_xyz": pos_post,
                "yaw_pre_rad": yaw, "yaw_post_rad": yaw_post,
                "yaw_rate_rps": yaw_delta / float(env.dt),
                "gain_estimate_pre": gain_pre, "gain_estimate_post": gain_post,
                "estimator_residual_sq_pre": residual_pre,
                "estimator_excitation_pre": excitation_pre,
                "estimator_cov_pre": covariance_pre,
                "estimator_n_valid_pre": samples_pre,
                "gate_reason_pre": gate_reason, "decision_reason_pre": decision_reason,
                "requested_offset_rad": np.asarray(requested),
                "shadow_requested_offset_rad": np.asarray(shadow_request),
                "effective_offset_rad": effective, "bounded_step_offset_rad": bounded_step,
                "last_source_step_pre": source_pre, "last_source_step_post": source_post,
                "source_age_steps_pre": source_ages(source_pre, t),
                "source_age_steps_post": source_ages(source_post, t),
                "delivery": adapter.last_delivery if delivery_error is None else None,
                "delivery_error": type(delivery_error).__name__ if delivery_error else None,
                "telemetry_capture_time_s": np.asarray(state.info["telemetry_source_time_s"]),
                "hidden_gain_evaluation_only": float(args.fault_gain if args.fault_onset <= t < args.fault_return else 1.0),
                "contact_flags": np.asarray(live_sensor > 0),
                "contact_sensor_values": live_sensor,
                "cylinder_contact": cylinder_contact,
                "fell": fell, "parent_done": parent_done, "terminated": terminated,
                "term_reason": term_reason,
                "finite": not invalid, "nonfinite_fields": invalid,
                "navigator_reason": navigator_reason,
            }
            append_record(trace_stream, trace)
            status["physical_contact_ticks"] += int(cylinder_contact)
            status["nonfinite_ticks"] += int(bool(invalid))
            status["adapter_nonzero_control_ticks"] += int(bool(np.any(np.abs(effective) > 1e-4)))
            status.update(fell=fell, fall_count=int(fell), parent_done=parent_done,
                          terminated=terminated, term_reason=term_reason)
            if delivery_error is not None:
                raise delivery_error
            distance = float(np.linalg.norm(pos_post[:2] - np.array([args.goal_x, 0.0])))
            outcome = post_step_outcome(
                finite=not invalid, cylinder_contact=cylinder_contact, fell=fell,
                parent_done=parent_done, terminated=terminated,
                navigator_reason=navigator_reason, goal_distance_m=distance)
            if outcome is not None:
                reason = outcome
                break
            if t % 25 == 0:
                status.update(last_reason=reason, heartbeat_utc=datetime.now(timezone.utc).isoformat(),
                              elapsed_wall_s=time.monotonic() - t0,
                              frames_checked=len(log))
                write_json(args.out / "run_status.json", status)
        else:
            reason = "timeout"
        status["last_reason"] = reason
        status["goal_reached"] = reason == "goal_reached"
        status["timeout"] = reason == "timeout"
        status["final_xy"] = [float(v) for v in np.asarray(state.data.xpos[env._pelvis_body])[:2]]
        status["final_goal_distance_m"] = float(np.linalg.norm(np.asarray(status["final_xy"]) - np.array([args.goal_x, 0.0])))
        status["causal_telemetry_evidence"] = adapter.evidence()
        status["result"] = "G3_COMPLETED_DEVELOPMENT_NOT_GOAL_REACHED"
        if (status["goal_reached"] and status["confirmed_obstacle"]
                and status["collision_frames"] == 0 and status["physical_contact_ticks"] == 0
                and not status["fell"] and status["nonfinite_ticks"] == 0):
            status["result"] = "G3_GOAL_REACHED_NO_RECORDED_CYLINDER_CONTACTS"
    except BaseException as exc:
        failure = exc
        status["result"] = "FAILED_OR_INCOMPLETE"
        status["error_type"] = type(exc).__name__
        status["error"] = str(exc)[:500]
        status["last_reason"] = "exception"
    finally:
        if "state" in locals():
            try:
                status["final_xy"] = [float(v) for v in np.asarray(state.data.xpos[env._pelvis_body])[:2]]
                status["final_goal_distance_m"] = float(np.linalg.norm(
                    np.asarray(status["final_xy"]) - np.array([args.goal_x, 0.0])))
            except Exception as exc:
                status["final_pose_error"] = type(exc).__name__
        # Keep all captured camera rows even if calibration/action/observer fails.
        frame_stream.close()
        trace_stream.close()
        write_path = args.out / "frames.jsonl.finalizing"
        with write_path.open("w") as stream:
            for row in log:
                append_record(stream, row)
        write_path.replace(args.out / "frames.jsonl")
        status["detected_frames"] = sum(int(v["detected"]) for v in log)
        status["frames_checked"] = len(log)
        if frames and args.render_video:
            try:
                status["rendered_video_bytes"] = encode_real_frames(
                    frames, args.out / "real_simulator_g3.mp4",
                    max(1, round(1.0 / (float(env.dt) * args.capture_every))))
            except BaseException as exc:
                status["video_error_type"] = type(exc).__name__
                status["video_error"] = str(exc)[:300]
                status["result"] = "FAILED_OR_INCOMPLETE"
                if failure is None:
                    failure = exc
        elif args.render_video:
            status["video_error"] = "No simulator frames produced"
            status["result"] = "FAILED_OR_INCOMPLETE"
        status["completed_utc"] = datetime.now(timezone.utc).isoformat()
        status["elapsed_wall_s"] = time.monotonic() - t0
        write_json(args.out / "run_status.json", status)
        try:
            if "depth_renderer" in locals():
                depth_renderer.close()
            if "video_renderer" in locals() and video_renderer is not None:
                video_renderer.close()
        except Exception:
            pass
        print(json.dumps(json_value(status), indent=2, sort_keys=True, allow_nan=False), flush=True)
    if failure is not None:
        raise failure


if __name__ == "__main__":
    main()
