#!/usr/bin/env python3
"""Audit instrumented G1 navigation from saved data, without simulator imports.

An audit pass certifies a complete, internally consistent record, not a successful
navigation task or safe controller. Falls, contacts and timeouts remain outcomes.
Fixed-window tracking is never imputed for a run that ended before the window;
the primary scalar is also withheld for a fall/contact/nonfinite outcome. The
observed-window diagnostics and their denominators are retained in every case.

Batch: python scripts/audit_g3_instrumented.py --manifest execution_manifest.json
         --results-root results/run --out results/run/independent_audit.json
Single: python scripts/audit_g3_instrumented.py --episode results/run/arm --out audit.json
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess


SCHEMA_VERSION = 2
METHODS = {"none", "heuristic_gate", "estimated_inverse"}
COMMON_CONFIG = ("steps", "depth_res", "capture_every", "goal_x", "obstacle_x",
                 "fault_onset", "fault_return")
VECTOR_FIELDS = ("command", "velocity_body_pre_mps", "velocity_body_post_mps",
                 "pose_pre_xyz", "pose_post_xyz")
JOINT_FIELDS = ("gain_estimate_pre", "gain_estimate_post", "gate_reason_pre",
                "decision_reason_pre", "requested_offset_rad",
                "shadow_requested_offset_rad", "effective_offset_rad",
                "bounded_step_offset_rad", "last_source_step_pre",
                "last_source_step_post", "source_age_steps_pre",
                "source_age_steps_post")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, label):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"nonfinite/missing numeric {label}")
    return float(value)


def _same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=0, abs_tol=1e-9)
    return a == b


def _json(path):
    return json.loads(path.read_text())


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _max_abs(values):
    return max((abs(v) for v in values), default=0.0)


def _errors(values):
    if not values:
        return {"count": 0, "mean_signed": None, "mae": None,
                "mse": None, "rmse": None}
    mse = fmean(v * v for v in values)
    return {"count": len(values), "mean_signed": fmean(values),
            "mae": fmean(abs(v) for v in values), "mse": mse,
            "rmse": math.sqrt(mse)}


def phase_metrics(rows, start, end, dt):
    observed = [r for r in rows if start <= r["tick"] < end]
    selected = [r for r in observed if r["finite"]]
    expected = end - start
    forward = [r["velocity_body_post_mps"][0] - r["command"][0] for r in selected]
    lateral = [r["velocity_body_post_mps"][1] - r["command"][1] for r in selected]
    yaw = [r["yaw_rate_rps"] - r["command"][2] for r in selected]
    stops = [r for r in selected if _max_abs(r["command"]) <= 1e-6]
    zero_forward = [r for r in selected if abs(r["command"][0]) <= 1e-6]
    path = math.fsum(math.hypot(r["pose_post_xyz"][0] - r["pose_pre_xyz"][0],
                               r["pose_post_xyz"][1] - r["pose_pre_xyz"][1])
                     for r in selected)
    stop_drift = math.fsum(math.hypot(r["pose_post_xyz"][0] - r["pose_pre_xyz"][0],
                                     r["pose_post_xyz"][1] - r["pose_pre_xyz"][1])
                           for r in stops)
    return {"ticks_half_open": [start, end], "expected_ticks": expected,
            "observed_ticks": len(observed), "coverage": len(observed) / expected if expected else 1.0,
            "numeric_valid_ticks": len(selected),
            "numeric_valid_coverage": len(selected) / expected if expected else 1.0,
            "observed_seconds": len(observed) * dt, "numeric_valid_seconds": len(selected) * dt,
            "forward_error_mps": _errors(forward), "lateral_error_mps": _errors(lateral),
            "yaw_error_rps": _errors(yaw), "observed_path_length_m": path,
            "mean_forward_command_mps": fmean(r["command"][0] for r in selected) if selected else None,
            "commanded_stop_ticks": len(stops), "commanded_stop_drift_m": stop_drift,
            "commanded_stop_abs_forward_velocity_mps":
                fmean(abs(r["velocity_body_post_mps"][0]) for r in stops) if stops else None,
            "zero_forward_command_ticks_including_turns": len(zero_forward),
            "zero_forward_command_abs_forward_velocity_mps":
                fmean(abs(r["velocity_body_post_mps"][0]) for r in zero_forward) if zero_forward else None}


def withdrawal_metrics(rows, config, epsilon, hold, dt=0.02):
    onset, restoration = config["fault_onset"], config["fault_return"]
    eligible = config["adapter"] != "none" and config["fault_gain"] < 1.0
    before = [r for r in rows if onset <= r["tick"] < restoration and r["finite"]]
    after = [r for r in rows if r["tick"] >= restoration and r["finite"]]
    intervention = any(_max_abs(r["effective_offset_rad"]) > epsilon for r in before)
    first_below = next((r["tick"] for r in after if _max_abs(r["effective_offset_rad"]) <= epsilon), None)
    first = stable = None
    for i in range(max(0, len(after) - hold + 1)):
        window = after[i:i + hold]
        if ([r["tick"] for r in window] == list(range(window[0]["tick"], window[0]["tick"] + hold))
                and all(_max_abs(r["effective_offset_rad"]) <= epsilon for r in window)):
            first = window[0]["tick"]
            break
    recurrence = bool(first is not None and any(
        r["tick"] >= first + hold and _max_abs(r["effective_offset_rad"]) > epsilon for r in after))
    last_above = max((r["tick"] for r in after if _max_abs(r["effective_offset_rad"]) > epsilon),
                     default=restoration - 1)
    stable_rows = [r for r in after if r["tick"] > last_above]
    if (len(stable_rows) >= hold and [r["tick"] for r in stable_rows]
            == list(range(stable_rows[0]["tick"], stable_rows[-1]["tick"] + 1))):
        stable = stable_rows[0]["tick"]
    # No pre-return intervention means nothing withdrew. It is reported separately.
    recovery_finite = all(r["finite"] for r in rows if r["tick"] >= restoration)
    success = bool(eligible and intervention and stable is not None and recovery_finite)
    first_confirmation = first + hold - 1 if first is not None else None
    stable_window_confirmation = stable + hold - 1 if stable is not None else None
    return {"eligible_faulted_adaptive_episode": eligible,
            "intervention_observed_during_fault": intervention,
            "post_return_observed_ticks": len(after), "threshold_rad": epsilon,
            "hold_ticks": hold, "success": success,
            "first_below_threshold_tick": first_below,
            "first_below_threshold_latency_ticks": first_below-restoration if first_below is not None else None,
            "first_hold_window_tick": first, "recurrence_after_first_hold": recurrence,
            "first_hold_confirmation_tick": first_confirmation,
            "online_first_hold_confirmation_latency_ticks": first_confirmation-restoration if first_confirmation is not None else None,
            "online_first_hold_confirmation_latency_s": (first_confirmation-restoration)*dt if first_confirmation is not None else None,
            "sustained_to_observed_end_tick": stable,
            "stable_tail_quiet_window_confirmation_tick": stable_window_confirmation,
            "stable_tail_verified_at_tick": after[-1]["tick"] if stable is not None and after else None,
            "latency_ticks": stable - restoration if success else None,
            "latency_ticks_definition": "Retrospective stable-tail START, not the time when an online detector could confirm withdrawal.",
            "retrospective_stable_tail_start_latency_s": (stable-restoration)*dt if success else None,
            "first_qualifying_tick": first if success else None,
            "limitation": "A quiet-window detector can first confirm at start+hold_ticks-1. Stable-to-end is retrospective, verified only at the last observed recovery tick; unobserved future time is not assumed safe.",
            "reason": ("not_applicable" if not eligible else "no_fault_intervention" if not intervention
                       else "withdrawn" if success else "not_observed_or_insufficient_recovery")}


def _camera_evidence(path, config, status, executed):
    frames_file = path / "frames.jsonl"
    _require(frames_file.is_file(), "missing raw camera frame evidence")
    frames = _rows(frames_file)
    ticks = [r.get("step") for r in frames]
    required = list(range(0, executed, config["capture_every"]))
    # A final camera frame can precede a stop that withholds that physics step.
    allowed = required + ([executed] if executed % config["capture_every"] == 0 else [])
    _require(ticks == required or ticks == allowed, "camera cadence/count differs from executed control ticks")
    _require(status.get("frames_checked") == len(frames), "camera summary count differs from raw frames")
    detects = sum(bool(r.get("detected")) for r in frames)
    contacts = sum(bool(r.get("collisions", 0)) for r in frames)
    _require(status.get("detected_frames") == detects, "depth-detection count differs from raw frames")
    _require(status.get("collision_frames") == contacts, "sampled contact count differs from raw frames")
    video = None
    if config.get("render_video"):
        video_path = path / "real_simulator_g3.mp4"
        _require(video_path.is_file() and video_path.stat().st_size > 0, "missing actual simulator video")
        try:
            probe = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                    "-show_entries", "stream=codec_name,nb_read_frames,width,height",
                                    "-of", "json", str(video_path)], capture_output=True, text=True, timeout=45)
            _require(probe.returncode == 0, "video decode inspection failed")
            stream = json.loads(probe.stdout)["streams"][0]
            _require(stream["codec_name"] == "h264" and int(stream["nb_read_frames"]) == len(frames),
                     "decoded H264 frames differ from actual camera timestamps")
            video = {"codec": "h264", "decoded_frames": int(stream["nb_read_frames"]),
                     "width": stream["width"], "height": stream["height"],
                     "sha256": hashlib.sha256(video_path.read_bytes()).hexdigest()}
        except (OSError, subprocess.TimeoutExpired, KeyError, IndexError) as exc:
            raise ValueError("video integrity could not be verified: " + str(exc)) from exc
    return {"frames": len(frames), "detected_frames": detects,
            "collision_frames": contacts, "video": video,
            "frames_sha256": hashlib.sha256(frames_file.read_bytes()).hexdigest()}


def audit_episode(path, expected=None, common=None, pins=None, metrics=None):
    """Recompute one episode; raise ValueError for evidence inconsistencies only."""
    path = Path(path)
    expected, common, pins, metrics = expected or {}, common or {}, pins or {}, metrics or {}
    file_names = ("config.json", "run_status.json", "episode_manifest.json", "control_trace.jsonl")
    for name in file_names:
        _require((path / name).is_file(), f"missing evidence file: {name}")
    config = _json(path / "config.json")
    status = _json(path / "run_status.json")
    manifest = _json(path / "episode_manifest.json")
    rows = _rows(path / "control_trace.jsonl")
    _require(status.get("schema_version") == SCHEMA_VERSION, "status schema_version must be 2")
    _require(config.get("schema_version", SCHEMA_VERSION) == SCHEMA_VERSION, "config schema_version must be 2")
    method = config.get("adapter")
    _require(method in METHODS, "unsupported adapter method")
    _require(status.get("adapter_method") == method, "method disagrees with run status")
    for key in ("adapter", "fault_gain", "seed"):
        if key in expected:
            _require(_same(config.get(key), expected[key]), f"scheduled arm differs on {key}")
    for key in COMMON_CONFIG:
        if key in common:
            _require(_same(config.get(key), common[key]), f"shared configuration differs on {key}")
    cap, onset, restoration = (config.get(k) for k in ("steps", "fault_onset", "fault_return"))
    _require(all(isinstance(x, int) for x in (cap, onset, restoration))
             and 0 <= onset < restoration <= cap, "invalid registered tick windows")
    if "fault_window" in metrics:
        _require(metrics["fault_window"] == [onset, restoration], "metric fault window disagrees with schedule")
    dt = manifest.get("dt_s")
    _require(_number(dt, "dt_s") > 0, "dt_s must be positive")
    declared_dt = common.get("dt_s", common.get("dt"))
    if declared_dt is not None:
        _require(_same(dt, declared_dt), "control timestep differs from manifest")
    source = manifest.get("source_commit")
    checkpoint = manifest.get("checkpoint_tree_sha256")
    heuristic = manifest.get("heuristic_file_sha256")
    for key, value, length in (("source_commit", source, 40),
                               ("checkpoint_tree_sha256", checkpoint, 64),
                               ("heuristic_file_sha256", heuristic, 64)):
        _require(isinstance(value, str) and len(value) == length
                 and all(c in "0123456789abcdef" for c in value), f"missing/invalid provenance: {key}")
        pin = pins.get(key, pins.get("heuristic_sha256") if key == "heuristic_file_sha256" else None)
        if pin is not None:
            _require(value == pin, f"frozen provenance differs on {key}")
    _require(status.get("source_commit") == source, "source differs between manifest and status")
    names, legs = manifest.get("actuator_joint_names"), manifest.get("leg_actuator_mask")
    _require(isinstance(names, list) and len(names) > 0 and len(names) == len(set(names)),
             "actuator names must be nonempty and unique")
    nu = len(names)
    _require(isinstance(legs, list) and len(legs) == nu and any(legs), "invalid leg actuator mask")
    contact_names = manifest.get("contact_target_names")
    _require(isinstance(contact_names, list) and len(contact_names) > 0, "missing contact coverage")
    limits = manifest.get("correction_limits", {})
    amplitude = _number(limits.get("max_correction_rad"), "max_correction_rad")
    slew = _number(limits.get("max_correction_rate_rad_s"), "max_correction_rate_rad_s")
    _require(amplitude > 0 and slew > 0, "correction limits must be positive")
    _require(_same(amplitude, 0.20) and _same(slew, 2.0), "correction limits differ from frozen screen protocol")
    _require([r.get("tick") for r in rows] == list(range(len(rows))), "omitted/duplicated/out-of-order control tick")
    _require(len(rows) <= cap, "trace exceeds registered horizon")
    _require(status.get("executed_control_steps") == len(rows), "executed-control count differs from raw trace")
    _require(status.get("ended_at_step") == len(rows) - 1, "last executed tick differs from raw trace")
    previous = [0.0] * nu
    previous_effective = [0.0] * nu
    max_bounded_slew = max_effective_slew = 0.0
    packet_count = 0
    for row in rows:
        t = row["tick"]
        _require(row.get("schema_version") == SCHEMA_VERSION, f"tick {t}: trace schema mismatch")
        finite = row.get("finite")
        invalid_fields = row.get("nonfinite_fields")
        _require(isinstance(finite, bool) and isinstance(invalid_fields, list)
                 and bool(invalid_fields) != finite, f"tick {t}: inconsistent finite flag")
        for key in VECTOR_FIELDS + JOINT_FIELDS:
            values = row.get(key)
            size = 3 if key in VECTOR_FIELDS else nu
            _require(isinstance(values, list) and len(values) == size, f"tick {t}: invalid vector {key}")
            for value in values:
                if not finite and key in invalid_fields and value is None:
                    continue
                _number(value, f"tick {t} {key}")
        for key in ("yaw_pre_rad", "yaw_post_rad", "yaw_rate_rps", "hidden_gain_evaluation_only"):
            if finite or key not in invalid_fields or row.get(key) is not None:
                _number(row.get(key), f"tick {t} {key}")
        true_gain = config["fault_gain"] if onset <= t < restoration else 1.0
        _require(_same(row["hidden_gain_evaluation_only"], true_gain), f"tick {t}: wrong evaluator gain schedule")
        for when, latest in (("pre", t - 1), ("post", t)):
            for source_tick, age in zip(row[f"last_source_step_{when}"], row[f"source_age_steps_{when}"]):
                _require(int(source_tick) == source_tick and -1 <= source_tick <= latest,
                         f"tick {t}: future source consumed {when} decision")
                _require(age == (t - source_tick if source_tick >= 0 else -1),
                         f"tick {t}: source age inconsistent {when}")
        delivery = row.get("delivery", {})
        _require(isinstance(delivery, dict), f"tick {t}: missing packet delivery evidence")
        _require(delivery.get("capture_source_step") == t and delivery.get("release_step") == t,
                 f"tick {t}: packet capture/release tick mismatch")
        _require(delivery.get("decision_usable_from_tick") == t + 1,
                 f"tick {t}: released packets cannot affect same-tick action")
        source_steps, arrival_steps, mask = (delivery.get(k) for k in ("source_steps", "arrival_steps", "release_mask"))
        _require(all(isinstance(v, list) for v in (source_steps, arrival_steps, mask))
                 and len(source_steps) == len(arrival_steps) == len(mask), f"tick {t}: invalid release arrays")
        for source_tick, arrival, used in zip(source_steps, arrival_steps, mask):
            if used:
                _require(0 <= source_tick <= arrival <= t, f"tick {t}: future/invalid released packet")
                packet_count += 1
        bounded, effective = row["bounded_step_offset_rad"], row["effective_offset_rad"]
        if all(v is not None for v in bounded + effective):
            _require(_max_abs(bounded) <= amplitude + 2e-6
                     and _max_abs(effective) <= amplitude + 2e-6, f"tick {t}: correction amplitude exceeded")
            step_slew = max(abs(a - b) / dt for a, b in zip(bounded, previous))
            _require(step_slew <= slew + 2e-4, f"tick {t}: bounded correction slew exceeded")
            max_bounded_slew = max(max_bounded_slew, step_slew)
            max_effective_slew = max(max_effective_slew, max(abs(a - b) / dt for a, b in zip(effective, previous_effective)))
            previous, previous_effective = bounded, effective
            if method == "none":
                _require(_max_abs(row["requested_offset_rad"] + effective + bounded) <= 1e-7,
                         f"tick {t}: correction-off arm applied an offset")
        flags = row.get("contact_flags")
        _require(isinstance(flags, list) and len(flags) == len(contact_names), f"tick {t}: contact coverage vector differs")
        _require(all(isinstance(row.get(k), bool) for k in ("cylinder_contact", "fell", "parent_done", "terminated")),
                 f"tick {t}: missing/nonboolean outcome flags")
        _require(row.get("term_reason") in (0, 1, 2), f"tick {t}: missing/unsupported termination code")
        _require(bool(row.get("cylinder_contact")) == any(bool(x) for x in flags), f"tick {t}: contact flag mismatch")
        if t < len(rows) - 1:
            _require(finite and not row.get("fell") and not row.get("terminated") and not row.get("cylinder_contact"),
                     f"tick {t}: trace continues after terminal/contact outcome")
    contacts = sum(bool(r["cylinder_contact"]) for r in rows)
    fall = any(bool(r.get("fell")) for r in rows)
    _require(status.get("physical_contact_ticks") == contacts, "contact count differs from trace")
    _require(status.get("fall_count") == int(fall), "fall count differs from trace")
    nonfinite_ticks = sum(not r["finite"] for r in rows)
    _require(status.get("nonfinite_ticks", 0) == nonfinite_ticks, "nonfinite count inconsistent with raw trace")
    goal = bool(status.get("goal_reached"))
    final_xy = status.get("final_xy")
    _require(isinstance(final_xy, list) and len(final_xy) == 2, "missing final position")
    for v in final_xy:
        if not nonfinite_ticks or v is not None:
            _number(v, "final_xy")
    if rows:
        _require(all((a is None and b is None) or (a is not None and b is not None
                     and math.isclose(a, b, rel_tol=0, abs_tol=2e-6))
                     for a, b in zip(final_xy, rows[-1]["pose_post_xyz"][:2])), "final pose differs from last trace row")
    goal_distance = math.hypot(final_xy[0] - config["goal_x"], final_xy[1]) if all(v is not None for v in final_xy) else None
    goal_radius = common.get("goal_radius_m", 0.2)
    camera = _camera_evidence(path, config, status, len(rows))
    if goal:
        _require(goal_distance is not None and goal_distance <= goal_radius + 2e-6
                 and not fall and not contacts and not camera["collision_frames"] and not nonfinite_ticks,
                 "goal claim contradicts final position/fall/contact")
        _require(status.get("last_reason") == "goal_reached", "goal termination reason mismatch")
    _require(not goal or status.get("confirmed_obstacle") is True,
             "goal success without confirmed depth obstacle")
    execution_complete = (status.get("result") != "FAILED_OR_INCOMPLETE"
                          and not status.get("error_type") and bool(status.get("completed_utc")))
    phases = {"pre_fault": phase_metrics(rows, 0, onset, dt),
              "fault": phase_metrics(rows, onset, restoration, dt),
              "recovery": phase_metrics(rows, restoration, cap, dt)}
    eligible = (execution_complete and goal and phases["fault"]["coverage"] == 1
                and not fall and not contacts and not camera["collision_frames"] and not nonfinite_ticks)
    primary = phases["fault"]["forward_error_mps"]["mse"] if eligible else None
    epsilon = metrics.get("offset_epsilon_rad", 1e-4)
    finite_rows = [r for r in rows if r["finite"]]
    healthy_rows = [r for r in finite_rows if r["hidden_gain_evaluation_only"] == 1.0]
    leg_values = [abs(r["effective_offset_rad"][j]) for r in healthy_rows for j, is_leg in enumerate(legs) if is_leg]
    all_offsets = [v for r in finite_rows for v in r["effective_offset_rad"]]
    intervention_ticks = sum(_max_abs(r["effective_offset_rad"]) > epsilon for r in finite_rows)
    if "adapter_nonzero_control_ticks" in status and not nonfinite_ticks:
        _require(status["adapter_nonzero_control_ticks"] == intervention_ticks, "nonzero intervention count differs from trace")
    phase_correction = {}
    for phase, (start, end) in {"pre_fault": (0, onset), "fault": (onset, restoration),
                                "recovery": (restoration, cap)}.items():
        selected = [r for r in finite_rows if start <= r["tick"] < end]
        values = [abs(r["effective_offset_rad"][j]) for r in selected for j, leg in enumerate(legs) if leg]
        all_values = [abs(value) for r in selected for value in r["effective_offset_rad"]]
        rates = []
        for r in selected:
            previous_row = rows[r["tick"]-1] if r["tick"] else None
            if previous_row is None or previous_row["finite"]:
                before = previous_row["bounded_step_offset_rad"] if previous_row else [0.0] * nu
                rates.extend(abs(a-b)/dt for a, b in zip(r["bounded_step_offset_rad"], before))
        phase_correction[phase] = {"numeric_valid_ticks": len(selected),
                                   "nonzero_control_ticks": sum(_max_abs(r["effective_offset_rad"]) > epsilon for r in selected),
                                   "mean_abs_leg_offset_rad": fmean(values) if values else None,
                                   "effective_max_abs_rad": max(all_values) if all_values else None,
                                   "effective_max_abs_leg_rad": max(values) if values else None,
                                   "bounded_max_slew_rad_s": max(rates) if rates else None}
    hold = metrics.get("withdrawal_hold_ticks", 5)
    threshold = metrics.get("withdrawal_threshold_rad", 0.001)
    _require(isinstance(hold, int) and hold > 0 and threshold > 0, "invalid withdrawal definition")
    return {"schema_version": SCHEMA_VERSION, "audit_pass": True,
            "episode_id": expected.get("id", path.name), "directory": str(path),
            "execution_complete": execution_complete, "method": method,
            "seed": config["seed"], "repetition": expected.get("repetition", 0),
            "fault_gain": config["fault_gain"], "source_commit": source,
            "checkpoint_tree_sha256": checkpoint, "heuristic_file_sha256": heuristic,
            "config": config, "executed_control_steps": len(rows),
            "outcomes": {"goal_reached": goal, "goal_distance_m": goal_distance,
                         "environment_fall_flag": fall, "physical_contact_ticks": contacts,
                         "collision_frames": camera["collision_frames"],
                         "terminated": any(bool(r.get("terminated")) for r in rows),
                         "parent_done": any(bool(r.get("parent_done")) for r in rows),
                         "last_reason": status.get("last_reason"),
                         "timeout": status.get("last_reason") == "timeout",
                         "nonfinite_ticks": nonfinite_ticks},
            "phases": phases, "primary_forward_mse_m2_s2": primary,
            "primary_forward_rmse_mps": math.sqrt(primary) if primary is not None else None,
            "primary_eligible": eligible,
            "primary_withheld_reason": None if eligible else "incomplete fault window or unsuccessful/incomplete/nonfinite outcome; see outcomes and coverage",
            "correction": {"effective_max_abs_rad": _max_abs(all_offsets),
                           "bounded_max_slew_rad_s": max_bounded_slew,
                           "effective_max_slew_rad_s": max_effective_slew,
                           "effective_slew_note": "Control-range clipping can reduce effective offset abruptly; only bounded command is slew limited.",
                           "nonzero_control_ticks": intervention_ticks,
                           "healthy_observed_ticks": len(healthy_rows),
                           "healthy_nonzero_control_ticks": sum(_max_abs(r["effective_offset_rad"]) > epsilon for r in healthy_rows),
                           "healthy_mean_abs_leg_offset_rad": fmean(leg_values) if leg_values else None,
                           "healthy_mean_abs_offset_note": "Includes pre-fault and post-restoration phases, disclosed separately in by_phase.",
                           "by_phase": phase_correction},
            "withdrawal": withdrawal_metrics(rows, config, threshold, hold, dt),
            "released_packet_count_recomputed": packet_count,
            "camera_evidence": camera,
            "contact_coverage": {"target_names": contact_names,
                                 "sampling": manifest.get("contact_sampling"),
                                 "claim_limit": "Configured contact targets sampled at control endpoints; not full-body or swept-substep clearance."},
            "actuator_joint_names": names, "leg_actuator_mask": legs, "dt_s": dt,
            "raw_file_sha256": {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in file_names}}


def _pair_diagnostic(a, b, results_root):
    aa = _rows(Path(a["directory"]) / "control_trace.jsonl")
    bb = _rows(Path(b["directory"]) / "control_trace.jsonl")
    onset = a["config"]["fault_onset"]
    pairs = [(x, y) for x, y in zip(aa, bb) if x["tick"] == y["tick"] and x["tick"] < onset]
    distance = [math.hypot(x["pose_pre_xyz"][0] - y["pose_pre_xyz"][0],
                           x["pose_pre_xyz"][1] - y["pose_pre_xyz"][1]) for x, y in pairs]
    lhs, rhs = a["primary_forward_mse_m2_s2"], b["primary_forward_mse_m2_s2"]
    return {"left_episode_id": a["episode_id"], "right_episode_id": b["episode_id"],
            "seed": a["seed"], "fault_gain": a["fault_gain"],
            "right_minus_left_primary_mse": rhs - lhs if lhs is not None and rhs is not None else None,
            "both_primary_eligible": a["primary_eligible"] and b["primary_eligible"],
            "prefault_compared_ticks": len(distance),
            "prefault_xy_separation_rms_m": math.sqrt(fmean(x*x for x in distance)) if distance else None,
            "prefault_xy_separation_max_m": max(distance) if distance else None,
            "pairing_note": "Matched seed/configuration; observed GPU trajectories need not be replay-identical."}


def audit_batch(manifest_path, results_root):
    manifest_path, results_root = Path(manifest_path), Path(results_root)
    manifest = _json(manifest_path)
    arms = manifest.get("arms")
    _require(isinstance(arms, list) and arms, "execution manifest requires nonempty arms")
    _require(len({a.get("id") for a in arms}) == len(arms), "duplicate scheduled episode ID")
    _require(len({a.get("directory") for a in arms}) == len(arms), "duplicate scheduled episode directory")
    reports = []
    for arm in arms:
        target = results_root / arm["directory"]
        try:
            _require(target.resolve().is_relative_to(results_root.resolve()), "episode directory escapes results root")
            reports.append(audit_episode(target, expected=arm, common=manifest.get("common"),
                                         pins=manifest, metrics=manifest.get("metrics")))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            trace = target / "control_trace.jsonl"
            available_rows = None
            if trace.is_file():
                try:
                    available_rows = len(_rows(trace))
                except (ValueError, OSError):
                    pass
            reports.append({"episode_id": arm["id"], "directory": str(target),
                            "method": arm.get("adapter"), "seed": arm.get("seed"),
                            "fault_gain": arm.get("fault_gain"), "repetition": arm.get("repetition", 0),
                            "audit_pass": False, "execution_complete": False,
                            "primary_forward_mse_m2_s2": None, "primary_eligible": False,
                            "available_trace_rows_unvalidated": available_rows,
                            "error": str(exc)})
    valid = [r for r in reports if r["audit_pass"]]
    provenance_same = all(len({r[key] for r in valid}) <= 1 for key in
                          ("source_commit", "checkpoint_tree_sha256", "heuristic_file_sha256"))
    configuration_same = all(len({json.dumps(r["config"].get(key), sort_keys=True) for r in valid}) <= 1
                             for key in COMMON_CONFIG)
    configuration_same = configuration_same and all(
        len({json.dumps(r[key], sort_keys=True) for r in valid}) <= 1
        for key in ("actuator_joint_names", "leg_actuator_mask", "dt_s", "contact_coverage"))
    comparisons, repeats = [], []
    for a, b in itertools.combinations(valid, 2):
        if a["seed"] != b["seed"] or a["fault_gain"] != b["fault_gain"]:
            continue
        if a["method"] == b["method"]:
            repeats.append(_pair_diagnostic(a, b, results_root))
        elif a["repetition"] == b["repetition"] == 0:
            comparisons.append(_pair_diagnostic(a, b, results_root))
    eligible_withdrawal = [r for r in valid if r["withdrawal"]["eligible_faulted_adaptive_episode"]]
    withdrew = [r for r in eligible_withdrawal if r["withdrawal"]["success"]]
    audit_pass = len(valid) == len(arms) and provenance_same and configuration_same
    return {"schema_version": SCHEMA_VERSION, "kind": "G3_INSTRUMENTED_DEVELOPMENT_RAW_DATA_AUDIT",
            "protocol_id": manifest.get("protocol_id", manifest.get("id")),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "audit_pass": audit_pass,
            "execution_complete": audit_pass and all(r["execution_complete"] for r in reports),
            "scheduled_episodes": len(arms), "valid_record_episodes": len(valid),
            "missing_or_invalid_episodes": len(arms) - len(valid),
            "independent_seed_count": len({a["seed"] for a in arms}),
            "shared_provenance": provenance_same, "shared_configuration": configuration_same,
            "outcome_counts": {"goal_reached": sum(r["outcomes"]["goal_reached"] for r in valid),
                               "environment_fall_flag": sum(r["outcomes"]["environment_fall_flag"] for r in valid),
                               "episodes_with_contact": sum(r["outcomes"]["physical_contact_ticks"] > 0 for r in valid),
                               "nonfinite_episodes": sum(r["outcomes"]["nonfinite_ticks"] > 0 for r in valid),
                               "timeout": sum(r["outcomes"]["timeout"] for r in valid),
                               "primary_eligible": sum(r["primary_eligible"] for r in valid)},
            "withdrawal_counts": {"eligible_adaptive_fault_episodes": len(eligible_withdrawal),
                                  "successes": len(withdrew),
                                  "successful_latencies_ticks": [r["withdrawal"]["latency_ticks"] for r in withdrew],
                                  "successful_latencies_definition": "Retrospective stable-tail starts, not online confirmation latencies.",
                                  "online_first_hold_confirmation_latencies_ticks": [r["withdrawal"]["online_first_hold_confirmation_latency_ticks"] for r in eligible_withdrawal]},
            "episodes": reports, "paired_differences": comparisons, "repeat_diagnostics": repeats,
            "measurement_definition": "Post-step pelvis body-frame forward velocity minus applied same-tick command, squared and averaged on [fault_onset,fault_return). Yaw/lateral remain separate.",
            "failure_handling": "Task failures retained. No padding or averaging over selected survivors. Primary scalar null for incomplete fault windows or fall/contact/nonfinite/incomplete outcomes; observed diagnostics retain coverage.",
            "claim_limit": "Development screen, not the original 72-episode study, statistical reliability, a trained VLA, or hardware safety. Matched seeds are not exact GPU replay."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path)
    group.add_argument("--episode", type=Path, action="append")
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.manifest:
        if args.results_root is None:
            parser.error("--manifest requires --results-root")
        result = audit_batch(args.manifest, args.results_root)
    else:
        episodes = []
        for path in args.episode:
            try:
                episodes.append(audit_episode(path))
            except (ValueError, OSError, KeyError, TypeError) as exc:
                episodes.append({"directory": str(path), "audit_pass": False, "error": str(exc)})
        result = {"schema_version": SCHEMA_VERSION, "audit_pass": all(r["audit_pass"] for r in episodes),
                  "episodes": episodes}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"audit_pass": result["audit_pass"], "out": str(args.out)}, sort_keys=True))
    return 0 if result["audit_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
