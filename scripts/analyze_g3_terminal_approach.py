#!/usr/bin/env python3
"""Reproduce the retrospective final-100-tick check of four G3 timeouts.

Standard-library-only; no simulator, model, or controller is executed. Requires
Git checkouts containing the fixed runtime-source and scientific-results commits.
The results root may be the checkout, its results directory, or the run directory.
The output must be a new JSON file outside the read-only results checkout.

Example:
  python scripts/analyze_g3_terminal_approach.py --source-repo . \
      --results-root ../anticipatory-balance-results --out /tmp/terminal_approach.json

This analysis was selected after observing the screen. It does not modify its
24-second outcomes, primary eligibility, or frozen protocol, and does not predict
goal arrival after the recorded endpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys


SOURCE_COMMIT = "3e76c94525952cd1c6ed0b3b455759a06809bc2e"
RESULTS_COMMIT = "756b9c97887a0c97301f8fc227c9c4c25e2c5254"
RUN_ID = "g3_screen_20261129T035505Z_2183bc"
EPISODES = {
    "healthy_none": ("none", 1.0),
    "healthy_none_repeat": ("none", 1.0),
    "healthy_gate": ("heuristic_gate", 1.0),
    "moderate_gate": ("heuristic_gate", 0.7),
}
SOURCE_FILES = (
    "foresight/adaptive/obstacle_route.py",
    "foresight/adaptive/obstacle_depth.py",
    "scripts/eval_g3_depth_actuator.py",
)
INPUT_FILES = ("control_trace.jsonl", "config.json", "run_status.json", "episode_manifest.json")
GOAL_COMMAND_TOLERANCE = 2e-7  # Logged command is float32; comparison is float64.


def byte_hashes(raw):
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "git_blob": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
        "bytes": len(raw),
    }


def git_bytes(repo, *args):
    completed = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(repo), *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if completed.returncode:
        raise ValueError(f"Git input unavailable in {repo}: {completed.stderr.decode(errors='replace').strip()}")
    return completed.stdout


def git_root(path):
    return Path(git_bytes(path, "rev-parse", "--show-toplevel").decode().strip()).resolve()


def verify_commit(repo, commit):
    resolved = git_bytes(repo, "rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    if resolved != commit:
        raise ValueError(f"Expected immutable commit {commit}, got {resolved}")


def verify_file(repo, commit, path):
    """Read once and compare working bytes to the immutable Git blob."""
    path = Path(path).resolve()
    relative = path.relative_to(repo).as_posix()
    expected = git_bytes(repo, "rev-parse", f"{commit}:{relative}").decode().strip()
    raw = path.read_bytes()
    provenance = byte_hashes(raw)
    if provenance["git_blob"] != expected:
        raise ValueError(f"Input differs from {commit}: {relative}")
    return raw, {"path": relative, **provenance, "matches_commit": True}


def source_provenance(repo):
    verify_commit(repo, SOURCE_COMMIT)
    records = {}
    for path in SOURCE_FILES:
        raw = git_bytes(repo, "show", f"{SOURCE_COMMIT}:{path}")
        expected = git_bytes(repo, "rev-parse", f"{SOURCE_COMMIT}:{path}").decode().strip()
        hashes = byte_hashes(raw)
        if hashes["git_blob"] != expected:
            raise ValueError(f"Source object integrity mismatch: {path}")
        records[path] = {**hashes, "matches_commit": True}
    return records


def resolve_results(results_root):
    root = Path(results_root).resolve()
    candidates = (root / "results" / RUN_ID, root / RUN_ID, root)
    run = next((p for p in candidates if p.name == RUN_ID and (p / "healthy_none").is_dir()), None)
    if run is None:
        raise ValueError(f"Cannot locate the frozen run {RUN_ID} under {root}")
    repo = git_root(run)
    verify_commit(repo, RESULTS_COMMIT)
    if run.relative_to(repo).as_posix() != f"results/{RUN_ID}":
        raise ValueError("Run must occupy its published path in a Git results checkout")
    return repo, run


def distance(point, goal):
    dx, dy = point[0] - goal[0], point[1] - goal[1]
    return math.sqrt(dx * dx + dy * dy)


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def goal_target_command(point, yaw, goal):
    """Independent expression of the final-target law in the pinned source."""
    if distance(point, goal) <= 0.2:
        return 0.0, 0.0
    error = (math.atan2(goal[1] - point[1], goal[0] - point[0]) - yaw + math.pi) % (2 * math.pi) - math.pi
    forward = 0.4 * max(0.0, math.cos(error)) if abs(error) <= math.pi / 3 else 0.0
    return forward, max(-0.5, min(0.5, 2.0 * error))


def analyze_episode(episode_id, rows, config, status, manifest):
    method, gain = EPISODES[episode_id]
    expected_config = {"adapter": method, "fault_gain": gain, "seed": 20261128,
                       "steps": 1200, "goal_x": 5.0, "fault_onset": 200, "fault_return": 900}
    if any(config.get(key) != value for key, value in expected_config.items()):
        raise ValueError(f"Unexpected frozen episode configuration: {episode_id}")
    if (manifest.get("source_commit") != SOURCE_COMMIT or status.get("source_commit") != SOURCE_COMMIT
            or manifest.get("goal_radius_m") != 0.2 or manifest.get("dt_s") != 0.02):
        raise ValueError(f"Unexpected source, goal radius, or time step: {episode_id}")
    if (len(rows) != 1200 or [r.get("tick") for r in rows] != list(range(1200))
            or status.get("executed_control_steps") != 1200 or status.get("ended_at_step") != 1199
            or status.get("timeout") is not True or status.get("goal_reached") is not False
            or status.get("last_reason") != "timeout"):
        raise ValueError(f"Expected a complete 1200-tick timeout: {episode_id}")
    window = rows[-100:]
    for row in window:
        numeric = [*row["pose_pre_xyz"], *row["pose_post_xyz"], *row["command"],
                   *row["velocity_body_post_mps"], row["yaw_pre_rad"], row["yaw_post_rad"],
                   row["time_pre_s"], row["time_post_s"]]
        if row.get("finite") is not True or not all(math.isfinite(v) for v in numeric):
            raise ValueError(f"Nonfinite terminal-window input at tick {row['tick']}: {episode_id}")
        if any(len(row[field]) != 3 for field in ("pose_pre_xyz", "pose_post_xyz", "command", "velocity_body_post_mps")):
            raise ValueError(f"Invalid terminal-window vector shape: {episode_id}")
    if any(a["pose_post_xyz"] != b["pose_pre_xyz"] for a, b in zip(window, window[1:])):
        raise ValueError(f"Discontinuous pre/post pose sequence: {episode_id}")
    goal = (5.0, 0.0)
    pre = [r["pose_pre_xyz"][:2] for r in window]
    post = [r["pose_post_xyz"][:2] for r in window]
    d_pre, d_post = [distance(p, goal) for p in pre], [distance(p, goal) for p in post]
    if not math.isclose(d_post[-1], status["final_goal_distance_m"], rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Final position disagrees with saved outcome: {episode_id}")
    commands = [r["command"] for r in window]
    errors = [wrap(math.atan2(-p[1], 5 - p[0]) - r["yaw_pre_rad"]) for p, r in zip(pre, window)]
    expected = [goal_target_command(p, r["yaw_pre_rad"], goal) for p, r in zip(pre, window)]
    command_error = max(max(abs(c[0] - e[0]), abs(c[2] - e[1]), abs(c[1])) for c, e in zip(commands, expected))
    final_bearing = math.atan2(-post[-1][1], 5 - post[-1][0])
    reasons = dict(Counter(r["navigator_reason"] for r in window))
    decreasing = sum(b < a for a, b in zip(d_pre, d_post))
    zero_forward = sum(c[0] == 0 for c in commands)
    flags = {"window_contact_ticks": sum(bool(r["cylinder_contact"]) for r in window),
             "window_fall_flag_ticks": sum(bool(r["fell"]) for r in window),
             "window_nonfinite_ticks": sum(not r["finite"] for r in window)}
    continuous_approach = (decreasing == 100 and zero_forward == 0
                           and command_error <= GOAL_COMMAND_TOLERANCE
                           and not any(reason.startswith("stop_") for reason in reasons)
                           and not any(flags.values()))
    return {
        "episode_id": episode_id,
        "original_outcome": "timeout", "original_outcome_unchanged": True,
        "window_ticks_inclusive": [1100, 1199], "window_nominal_seconds": [22, 24],
        "recorded_simulator_time_s": [window[0]["time_pre_s"], window[-1]["time_post_s"]],
        "goal_xy_m": list(goal), "goal_radius_m": 0.2,
        "start_xy_m": pre[0], "end_xy_m": post[-1],
        "start_goal_distance_m": d_pre[0], "end_goal_distance_m": d_post[-1],
        "goal_distance_reduction_m": d_pre[0] - d_post[-1],
        "mean_goal_approach_speed_mps": (d_pre[0] - d_post[-1]) / 2,
        "last_1s_goal_distance_reduction_m": d_pre[50] - d_post[-1],
        "last_halfsecond_goal_distance_reduction_m": d_pre[75] - d_post[-1],
        "ticks_decreasing_goal_distance": decreasing,
        "forward_command_mps": {"mean": statistics.fmean(c[0] for c in commands),
                                "min": min(c[0] for c in commands), "max": max(c[0] for c in commands)},
        "yaw_command_rps": {"mean": statistics.fmean(c[2] for c in commands),
                            "max_abs": max(abs(c[2]) for c in commands)},
        "mean_post_step_body_forward_velocity_mps": statistics.fmean(r["velocity_body_post_mps"][0] for r in window),
        "pre_step_goal_heading_error_deg": {"mean_abs": statistics.fmean(math.degrees(abs(e)) for e in errors),
                                            "max_abs": max(math.degrees(abs(e)) for e in errors)},
        "final_post_step_heading_deg": math.degrees(window[-1]["yaw_post_rad"]),
        "final_post_step_goal_bearing_deg": math.degrees(final_bearing),
        "final_post_step_goal_heading_error_deg": math.degrees(wrap(final_bearing - window[-1]["yaw_post_rad"])),
        "final_command_vx_vy_wz": commands[-1], "zero_forward_command_ticks": zero_forward,
        "window_navigator_reason_counts": reasons,
        "full_episode_navigator_reason_counts": dict(Counter(r["navigator_reason"] for r in rows)),
        "command_max_abs_error_vs_pinned_goal_target_law": command_error,
        "command_comparison_tolerance": GOAL_COMMAND_TOLERANCE,
        "continuous_observed_goal_approach": continuous_approach,
        **flags,
    }


def build_report(source_repo, results_root):
    source_records = source_provenance(git_root(Path(source_repo).resolve()))
    results_repo, run = resolve_results(results_root)
    episodes = []
    for episode_id in EPISODES:
        inputs, provenance = {}, {}
        for filename in INPUT_FILES:
            raw, provenance[filename] = verify_file(results_repo, RESULTS_COMMIT, run / episode_id / filename)
            inputs[filename] = ([json.loads(line) for line in raw.splitlines()]
                                if filename.endswith(".jsonl") else json.loads(raw))
        record = analyze_episode(episode_id, inputs["control_trace.jsonl"], inputs["config.json"],
                                 inputs["run_status.json"], inputs["episode_manifest.json"])
        record["input_provenance"] = provenance
        record["checkpoint_tree_sha256"] = inputs["episode_manifest.json"]["checkpoint_tree_sha256"]
        record["heuristic_file_sha256"] = inputs["episode_manifest.json"]["heuristic_file_sha256"]
        episodes.append(record)
    all_approach = all(r["continuous_observed_goal_approach"] for r in episodes)
    return {
        "schema_version": 1, "kind": "RETROSPECTIVE_G3_TERMINAL_APPROACH_AUDIT",
        "status": "read_only_analysis_of_published_results", "retrospective": True,
        "runtime_source_commit": SOURCE_COMMIT, "results_commit": RESULTS_COMMIT, "run_id": RUN_ID,
        "analyzer": {"path": "scripts/analyze_g3_terminal_approach.py", **byte_hashes(Path(__file__).read_bytes()),
                     "provenance_scope": "Exact script bytes; no claim that the current checkout HEAD contains them or is clean."},
        "source_files": source_records,
        "source_verification_scope": "Runtime files read from pinned Git objects, independent of current source working-tree edits.",
        "window_definition": "Last 100 executed ticks, 1100 through 1199: pre state at nominal 22.00 s through post state at nominal 24.00 s. Approach speed divides radial distance reduction by nominal 2.00 s; recorded simulator times are also retained.",
        "goal_command_definition": {"speed_mps": 0.4, "yaw_gain": 2.0, "max_yaw_rate_rps": 0.5,
                                    "forward_heading_cutoff_rad": math.pi / 3, "acceptance_radius_m": 0.2},
        "episodes": episodes, "all_four_continuous_observed_goal_approach": all_approach,
        "supported_conclusion": (
            "All four recorded timeouts made continuous observed progress toward the goal during their final 100 ticks, with nonzero forward commands matching the final-goal law and no terminal-window depth-stop reason. These terminal windows show approach, not a stall."
            if all_approach else "At least one terminal window does not satisfy continuous observed goal approach; inspect individual recorded diagnostics."),
        "interpretation_limits": [
            "The window was selected after observing the screen; it is not a new preregistered primary endpoint or a substitute for the full independent screen audit.",
            "All original 24-second timeout outcomes and primary eligibility remain unchanged.",
            "No future goal arrival or time to completion is observed or predicted.",
            "Command agreement is evidence of the final-goal command law, not a directly logged waypoint index.",
            "Earlier route quality, cornering and locomotion tracking can still contribute to the timeouts.",
            "These four selected episodes share one development seed; they do not establish a population failure rate or a causal controller advantage.",
        ],
        "next_test_consideration": "A separately documented bounded horizon diagnostic can test goal entry beyond 24 seconds while preserving the original 24-second result. The pinned evaluator rejects more than 1200 ticks; any extension requires an explicit new protocol/source revision and matching audit support. Saved traces do not provide a complete resumable state, so a new rollout is not an exact continuation of a historical one.",
    }, results_repo


def write_report(report, out, results_repo):
    out = Path(out).resolve()
    if out == results_repo or results_repo in out.parents:
        raise ValueError("Output must be outside the read-only results checkout")
    if out.suffix.lower() != ".json":
        raise ValueError("Output must be a new .json file")
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-repo", type=Path, required=True, help="Git checkout containing runtime source commit 3e76c945")
    parser.add_argument("--results-root", type=Path, required=True, help="Results checkout, results directory, or the published run directory")
    parser.add_argument("--out", type=Path, required=True, help="New JSON file outside the results checkout")
    args = parser.parse_args(argv)
    try:
        report, results_repo = build_report(args.source_repo, args.results_root)
        out = write_report(report, args.out, results_repo)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Analysis failed: {exc}\n")
    print(json.dumps({"output": str(out), "sha256": byte_hashes(out.read_bytes())["sha256"],
                      "episodes": len(report["episodes"]),
                      "all_four_continuous_observed_goal_approach": report["all_four_continuous_observed_goal_approach"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
