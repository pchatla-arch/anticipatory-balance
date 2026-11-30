#!/usr/bin/env python3
"""Compose all nine frozen G3 screen recordings, without running simulation.

Inspect is safe while results arrive; render requires a completed, audited screen
and a published results Git revision containing every consumed evidence file.
Requires Python 3.10+, ffmpeg/ffprobe, Git, and DejaVu Sans fonts. No pip packages.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

SOURCE_COMMIT = "3e76c94525952cd1c6ed0b3b455759a06809bc2e"
SEED = 20261128
FPS = 10
GROUPS = {
    "healthy": ["healthy_none", "healthy_gate", "healthy_none_repeat"],
    "moderate": ["moderate_none", "moderate_gate", "moderate_none_repeat"],
    "severe": ["severe_none", "severe_gate", "severe_inverse"],
}
ORDER = [arm for arms in GROUPS.values() for arm in arms]
METHODS = {"none": "Correction off", "heuristic_gate": "Frozen heuristic",
           "estimated_inverse": "Estimated inverse"}
GAINS = {"healthy": 1.0, "moderate": 0.7, "severe": 0.55}
EVIDENCE_FILES = ["real_simulator_g3.mp4", "frames.jsonl", "run_status.json",
                  "config.json", "episode_manifest.json", "control_trace.jsonl",
                  "frozen_heuristic.json", "head_depth_first.npy", "depth_calibration.json"]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def hashes(path):
    data = path.read_bytes()
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "git_blob_sha1": hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()}


def probe(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]))


def video_stream(info):
    streams = [s for s in info["streams"] if s["codec_type"] == "video"]
    require(len(streams) == 1, "Exactly one video stream is required")
    return streams[0]


def decode(path):
    result = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-an", "-f", "null", "-"],
                            text=True, capture_output=True)
    require(result.returncode == 0 and not result.stderr.strip(), f"Decode failed: {path}: {result.stderr}")
    return {"exit_code": result.returncode, "errors": result.stderr}


def frame_digests(path, filters=None):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-an"]
    if filters:
        cmd += ["-vf", filters]
    cmd += ["-fps_mode", "passthrough", "-f", "framemd5", "-"]
    result = subprocess.check_output(cmd, text=True)
    return [line.rsplit(",", 1)[-1].strip() for line in result.splitlines()
            if line and not line.startswith("#")]


def temporal_filter(held):
    # fps sets the link frame rate needed by tpad. setpts alone loses this in
    # some ffmpeg builds and can collapse cloned frames onto one timestamp.
    return "fps=10," + (f"tpad=stop_mode=clone:stop={held}," if held else "") + "setpts=N/(10*TB)"


def outcome_label(status):
    labels = []
    if status.get("goal_reached"):
        labels.append("GOAL REACHED")
    if status.get("fell"):
        labels.append("FALL FLAG")
    if status.get("physical_contact_ticks", 0) or status.get("collision_frames", 0):
        labels.append("CONTACT RECORDED")
    if status.get("timeout"):
        labels.append("TIMEOUT")
    if status.get("terminated") or status.get("parent_done"):
        labels.append("TERMINATED")
    if not labels:
        labels.append(str(status.get("last_reason", "UNKNOWN")).upper().replace("_", " "))
    return " / ".join(labels)


def inspect_arm(root, spec, manifest):
    name = spec["id"]
    directory = root / spec["directory"]
    paths = {f: directory / f for f in EVIDENCE_FILES}
    paths["episode_audit"] = root / f"{name}_audit.json"
    missing = [str(p.relative_to(root)) for p in paths.values() if not p.is_file()]
    if missing:
        return {"id": name, "ready": False, "missing": missing}
    status = read_json(paths["run_status.json"])
    config = read_json(paths["config.json"])
    episode = read_json(paths["episode_manifest.json"])
    audit = read_json(paths["episode_audit"])
    require(audit.get("audit_pass") is True, f"{name}: independent episode audit did not pass")
    require(audit.get("execution_complete") is True, f"{name}: episode is incomplete")
    require(status.get("completed_utc"), f"{name}: final run status not yet present")
    require(status["source_commit"] == episode["source_commit"] == audit["source_commit"] == SOURCE_COMMIT,
            f"{name}: simulation source mismatch")
    require(status.get("source_tree_clean") is True, f"{name}: source tree not clean")
    require(status["matched_seed"] == config["seed"] == audit["seed"] == spec["seed"] == SEED,
            f"{name}: seed mismatch")
    require(status["adapter_method"] == config["adapter"] == audit["method"] == spec["adapter"],
            f"{name}: adapter mismatch")
    require(config["fault_gain"] == spec["fault_gain"] == GAINS[spec["pair_group"]], f"{name}: gain mismatch")
    for key in ("capture_every", "fault_onset", "fault_return", "steps", "goal_x", "obstacle_x", "depth_res"):
        require(config[key] == manifest["common"][key], f"{name}: config mismatch: {key}")
    require(status.get("nonfinite_ticks", 0) == 0, f"{name}: nonfinite physics; do not silently compose")
    require(episode["control_hz"] == 50 and episode["depth_hz"] == FPS, f"{name}: timing mismatch")
    files = {key: {"path": str(path), "hashes": hashes(path)} for key, path in paths.items()}
    for key, expected in audit["raw_file_sha256"].items():
        require(files[key]["hashes"]["sha256"] == expected, f"{name}: audited raw file changed: {key}")
    require(files["real_simulator_g3.mp4"]["hashes"]["sha256"] == audit["camera_evidence"]["video"]["sha256"],
            f"{name}: audited video changed")
    require(files["frames.jsonl"]["hashes"]["sha256"] == audit["camera_evidence"]["frames_sha256"],
            f"{name}: audited camera log changed")
    frames = [json.loads(line) for line in paths["frames.jsonl"].read_text().splitlines() if line.strip()]
    info = probe(paths["real_simulator_g3.mp4"])
    stream = video_stream(info)
    count = int(stream["nb_frames"])
    require(Fraction(stream["r_frame_rate"]) == Fraction(stream["avg_frame_rate"]) == FPS,
            f"{name}: source video must be original 10 fps")
    require((stream["width"], stream["height"]) == (320, 240), f"{name}: unexpected source dimensions")
    require(count > 0 and count == status["frames"] == len(frames) == audit["camera_evidence"]["frames"],
            f"{name}: camera/video frame count mismatch")
    require([f["step"] for f in frames] == list(range(0, count * 5, 5)), f"{name}: missing/reordered camera frames")
    require(count == math.ceil(status["executed_control_steps"] / 5), f"{name}: unexpected terminal capture cadence")
    # The independent episode audit checks all trace semantics. This additional
    # pass records the actual final sample and confirms the video time anchor.
    last_trace = None
    trace_count = 0
    with paths["control_trace.jsonl"].open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            require(row["tick"] == trace_count, f"{name}: trace is not contiguous from tick 0")
            if trace_count == 0:
                require(abs(row["time_pre_s"]) < 1e-6, f"{name}: first control time is not zero")
            trace_count += 1
            last_trace = row
    require(trace_count == status["executed_control_steps"] == status["ended_at_step"] + 1,
            f"{name}: trace/status count mismatch")
    return {"id": name, "ready": True, "spec": spec, "files": files, "ffprobe": info,
            "video_frames": count, "video_duration_s": count / FPS,
            "last_original_frame_tick": frames[-1]["step"],
            "last_original_frame_time_s": frames[-1]["step"] / 50,
            "terminal_post_control_tick": status["ended_at_step"],
            "terminal_nominal_time_s": trace_count / 50,
            "terminal_recorded_physics_time_s": last_trace["time_post_s"],
            "terminal_event_may_follow_last_camera_sample": True,
            "outcome_label": outcome_label(status),
            "outcomes": {k: status.get(k) for k in ["goal_reached", "timeout", "fell", "fall_count", "parent_done",
                         "terminated", "term_reason", "last_reason", "physical_contact_ticks", "collision_frames",
                         "nonfinite_ticks", "final_goal_distance_m", "final_xy"]},
            "goal_radius_m": episode["goal_radius_m"], "primary_eligible": audit["primary_eligible"],
            "primary_withheld_reason": audit.get("primary_withheld_reason")}


def inspect_screen(root):
    manifest = read_json(root / "execution_manifest.json")
    require(manifest["source_commit"] == SOURCE_COMMIT, "Wrong source revision")
    specs = {a["id"]: a for a in manifest["arms"]}
    require(set(specs) == set(ORDER) and len(manifest["arms"]) == 9, "Wrong nine-arm manifest")
    require(manifest["common"]["dt"] == .02 and manifest["common"]["capture_every"] == 5,
            "Unsupported simulation/video timing")
    state = read_json(root / "screen_status.json")
    reports = {}
    for name in ORDER:
        try:
            reports[name] = inspect_arm(root, specs[name], manifest)
        except (ValueError, KeyError, OSError, json.JSONDecodeError, subprocess.CalledProcessError) as exc:
            reports[name] = {"id": name, "ready": False, "error": str(exc)}
    aggregate = root / "independent_audit.json"
    aggregate_ok = False
    if aggregate.is_file():
        combined = read_json(aggregate)
        aggregate_ok = combined.get("audit_pass") is True and combined.get("execution_complete") is True
    completed = set(state.get("completed_episodes", []))
    screen_complete = state.get("stage") == "COMPLETED_DEVELOPMENT_SCREEN" and completed == set(ORDER)
    return {"kind": "G3_NINE_ARM_VIDEO_READINESS", "source_commit": SOURCE_COMMIT,
            "seed": SEED, "display_order": ORDER, "groups": GROUPS,
            "manifest_execution_order": [a["id"] for a in manifest["arms"]],
            "screen_stage": state.get("stage"), "screen_complete": screen_complete,
            "aggregate_audit_pass": aggregate_ok, "ready": screen_complete and aggregate_ok and all(r["ready"] for r in reports.values()),
            "arms": reports}


def verify_published_inputs(root, report, revision):
    repo = Path(subprocess.check_output(["git", "-C", str(root), "rev-parse", "--show-toplevel"], text=True).strip())
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--verify", revision + "^{commit}"], text=True).strip()
    tracked = {}
    for filename in ["execution_manifest.json", "screen_status.json", "independent_audit.json"]:
        path = root / filename
        tracked[str(path.relative_to(repo))] = {"path": str(path), "hashes": hashes(path)}
    for arm in report["arms"].values():
        for entry in arm["files"].values():
            path = Path(entry["path"])
            tracked[str(path.relative_to(repo))] = entry
    raw = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "-z", commit, "--", *tracked])
    tree = {}
    for entry in raw.decode().split("\0"):
        if entry:
            info, filename = entry.split("\t", 1)
            tree[filename] = info.split()[2]
    for filename, entry in tracked.items():
        require(tree.get(filename) == entry["hashes"]["git_blob_sha1"],
                f"Working file does not match published revision {commit[:8]}: {filename}")
    return {"commit": commit, "repository": str(repo), "tracked_files": tracked,
            "every_consumed_evidence_file_matches_published_git_blob": True}


def draw(text, x, y, size=16, color="white", bold=False, enable=None, expression=False):
    font = BOLD_FONT if bold else FONT
    require(Path(font).is_file(), f"Missing font: {font}")
    safe = text if expression else text.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    value = f"drawtext=fontfile={font}:text='{safe}':x={x}:y={y}:fontsize={size}:fontcolor={color}"
    if not expression:
        value += ":expansion=none"
    if enable:
        value += f":enable='{enable}'"
    return value


def graph_for(report, names, total_frames, group=None):
    overview = group is None
    width = 320 if overview else 416
    height = 240 if overview else 312
    head = 48 if overview else 64
    foot = 50 if overview else 64
    tile_h = head + height + foot
    rows = 3 if overview else 1
    top = 84 if overview else 116
    bottom = 98 if overview else 124
    canvas_w = width * 3
    canvas_h = rows * tile_h + top + bottom
    filters = []
    font_small = 12 if overview else 16
    for index, name in enumerate(names):
        arm = report["arms"][name]
        spec = arm["spec"]
        controller = METHODS[spec["adapter"]] + (" (repeat)" if spec["repetition"] else "")
        condition = f"{spec['pair_group'].capitalize()} | gain {spec['fault_gain']:.2f}"
        color = "0xE2E8F0" if spec["adapter"] == "none" else "0x7DD3FC"
        held = total_frames - arm["video_frames"]
        chain = [f"[{index}:v]{temporal_filter(held)}", f"scale={width}:{height}:flags=lanczos", "setsar=1",
                 f"pad={width}:{tile_h}:0:{head}:color=0x172033",
                 draw(condition, 10, 5, 16 if overview else 21, bold=True),
                 draw(controller, 10, 27 if overview else 34, 15 if overview else 20, color),
                 draw("Final log: " + arm["outcome_label"], 10, head + height + 5, 13 if overview else 17, bold=True),
                 draw(f"Goal distance {arm['outcomes']['final_goal_distance_m']:.3f} m | C {arm['outcomes']['physical_contact_ticks']} | F {int(arm['outcomes']['fell'])}",
                      10, head + height + 26, font_small, "0xCBD5E1"),
                 f"drawbox=x=0:y=0:w={width}:h={tile_h}:color=0x475569:t=1"]
        if held:
            start = arm["video_frames"]
            overlay_h = 42 if overview else 54
            overlay_y = head + height - overlay_h
            chain += [f"drawbox=x=0:y={overlay_y}:w={width}:h={overlay_h}:color=0x0F172A@0.96:t=fill:enable='gte(n,{start})'",
                      draw("FINAL FRAME HELD", 10, overlay_y + 4, 15 if overview else 20, "0xFCD34D", True, f"gte(n,{start})"),
                      draw("Logged outcome: " + arm["outcome_label"], 10, overlay_y + (24 if overview else 32),
                           11 if overview else 15, "0xFCD34D", enable=f"gte(n,{start})")]
        filters.append(",".join(chain) + f"[tile{index}]")
    layout = "|".join(f"{i % 3 * width}_{i // 3 * tile_h}" for i in range(len(names)))
    chain = ["".join(f"[tile{i}]" for i in range(len(names))) + f"xstack=inputs={len(names)}:layout={layout}:shortest=1",
             f"pad={canvas_w}:{canvas_h}:0:{top}:color=0x0F172A"]
    title = "G1 navigation: actual nine-arm development screen" if overview else f"G1 navigation: {group} actuator condition"
    chain += [draw(title, 16, 10, 22 if overview else 30, bold=True),
              draw("One seed 20261128 | Approximate pairing | Original 10 fps / original timing", 16,
                   41 if overview else 52, 15 if overview else 20, "0xCBD5E1"),
              draw("Simulation time %{pts\\:hms}", 16, 63 if overview else 86, 13 if overview else 18,
                   "0xCBD5E1", expression=True)]
    phase_x = 265 if overview else 345
    phase_y = 63 if overview else 86
    phase_size = 13 if overview else 18
    if group == "healthy":
        chain += [draw("Evaluation schedule: gain 1.00 throughout", phase_x, phase_y, phase_size, "0x86EFAC")]
    else:
        chain += [draw("Evaluation schedule: initial gain 1.00", phase_x, phase_y, phase_size, enable="lt(t,4)"),
                  draw("Fault window: moderate 0.70 / severe 0.55" if overview else f"Evaluation schedule: gain {GAINS[group]:.2f}",
                       phase_x, phase_y, phase_size, "0xFCD34D", enable="gte(t,4)*lt(t,18)"),
                  draw("Evaluation schedule: restored gain 1.00", phase_x, phase_y, phase_size, "0x86EFAC", enable="gte(t,18)")]
    footer_y = top + rows * tile_h + 10
    fsize = 13 if overview else 17
    footer = [
        "Nine arms include two repeats; this is one development seed, not a reliability study.",
        "C = recorded cylinder-contact ticks; F = environment fall flag. Configured contact pairs only.",
        "Outcomes are from logs; the last camera sample can precede the terminal event. Held panels stop physics.",
        f"Simulation source {SOURCE_COMMIT[:8]} | Results {report['published_inputs']['commit'][:8]} | No new simulation or generated robot imagery",
    ]
    for index, line in enumerate(footer):
        chain.append(draw(line, 16, footer_y + index * (21 if overview else 27), fsize if index < 3 else fsize - 1, "0x94A3B8"))
    filters.append(",".join(chain) + "[v]")
    return ";\n".join(filters) + "\n", (canvas_w, canvas_h)


def compose(report, names, total_frames, out, group=None):
    stem = "g3_screen_overview" if group is None else f"g3_screen_{group}"
    graph, dimensions = graph_for(report, names, total_frames, group)
    graph_path = out / f"{stem}_filter.txt"
    graph_path.write_text(graph)
    output = out / f"{stem}.mp4"
    cmd = ["ffmpeg", "-hide_banner", "-y", "-filter_complex_threads", "1"]
    for name in names:
        cmd += ["-i", report["arms"][name]["files"]["real_simulator_g3.mp4"]["path"]]
    cmd += ["-filter_complex_script", str(graph_path), "-map", "[v]", "-an", "-r", str(FPS),
            "-frames:v", str(total_frames), "-c:v", "libx264", "-preset", "medium", "-crf", "20",
            "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-metadata", "title=G3 actual simulation development screen - one seed", str(output)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    (out / f"{stem}_ffmpeg.log").write_text(result.stderr)
    require(result.returncode == 0, result.stderr)
    info = probe(output)
    stream = video_stream(info)
    require(int(stream["nb_frames"]) == total_frames, f"{stem}: output frame count mismatch")
    require(Fraction(stream["avg_frame_rate"]) == FPS, f"{stem}: output fps mismatch")
    require((stream["width"], stream["height"]) == dimensions, f"{stem}: output dimensions mismatch")
    require(output.stat().st_size < 5_000_000, f"{stem}: exceeds 5 MB review-video limit")
    preview_indices = sorted({0, min(40, total_frames - 1), min(100, total_frames - 1),
                              min(180, total_frames - 1), total_frames - 1,
                              *[report["arms"][name]["video_frames"] for name in names
                                if report["arms"][name]["video_frames"] < total_frames]})
    previews = []
    for frame in preview_indices:
        path = out / f"{stem}_frame_{frame:03d}.png"
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-vf", f"select=eq(n\\,{frame})",
                        "-frames:v", "1", "-y", str(path)], check=True)
        previews.append({"frame": frame, "nominal_simulation_time_s": frame / FPS,
                         "filename": path.name, "hashes": hashes(path)})
    return {"filename": output.name, "arms_in_display_order": names, "hashes": hashes(output),
            "dimensions": dimensions, "ffprobe": info, "decode": decode(output),
            "ffmpeg_argv": cmd, "filter_graph": graph_path.name, "previews": previews}


def render(root, out, report, results_commit):
    require(report["ready"], "All nine completed arms and passing aggregate audit are required; use inspect for readiness")
    report["published_inputs"] = verify_published_inputs(root, report, results_commit)
    total = max(arm["video_frames"] for arm in report["arms"].values())
    for name, arm in report["arms"].items():
        path = Path(arm["files"]["real_simulator_g3.mp4"]["path"])
        arm["decode"] = decode(path)
        original = frame_digests(path)
        held = total - arm["video_frames"]
        prepared = frame_digests(path, temporal_filter(held))
        require(len(original) == arm["video_frames"] and len(prepared) == total, f"{name}: decoded frame count mismatch")
        require(prepared[:len(original)] == original, f"{name}: timeline preparation changed/dropped original frames")
        require(all(value == original[-1] for value in prepared[len(original):]), f"{name}: held frames differ from final source frame")
        arm["frame_sequence_check"] = {"source_prefix_identical_before_spatial_scaling_and_labels": True,
            "all_padding_is_exact_last_source_frame_before_encoding": True,
            "source_frame_digest_sequence_sha256": hashlib.sha256("\n".join(original).encode()).hexdigest(),
            "prepared_frame_digest_sequence_sha256": hashlib.sha256("\n".join(prepared).encode()).hexdigest()}
        arm["padding"] = {"held_frames": held, "first_held_frame_index": len(original) if held else None,
            "held_interval_s": [len(original) / FPS, total / FPS] if held else None,
            "overlay": "FINAL FRAME HELD / Logged outcome: " + arm["outcome_label"] if held else None}
    outputs = [compose(report, ORDER, total, out)]
    for group, names in GROUPS.items():
        outputs.append(compose(report, names, total, out, group))
    # Prevent publication of a composition whose working inputs changed mid-render.
    for entry in report["published_inputs"]["tracked_files"].values():
        require(hashes(Path(entry["path"])) == entry["hashes"], f"Input changed during rendering: {entry['path']}")
    audit = {"kind": "AUTHENTIC_NINE_ARM_SIMULATOR_VIDEO_COMPOSITION", "simulation_runs_added": 0,
        "synthetic_simulation_content_frames": 0, "temporal_interpolation": False, "speed_changes": False,
        "spatial_processing": "Original 320x240 image preserved in overview; grouped videos scale to 416x312 using Lanczos. All annotations are outside the image except explicit held-frame overlays.",
        "source_commit": SOURCE_COMMIT, "results_commit": report["published_inputs"]["commit"],
        "seed": SEED, "independent_scenario_seed_count": 1, "scheduled_episodes": 9,
        "limitation": "One development seed with two same-seed repeats; approximate GPU pairing, not a reliability estimate. No full-body or swept-substep contact claim.",
        "timeline": {"fps": FPS, "control_hz": 50, "capture_every_ticks": 5,
                     "frames": total, "duration_s": total / FPS, "scheduled_fault_window_s": [4, 18],
                     "camera_sample_phase": "pre-control-step", "outcome_sample_phase": "post-control-step",
                     "held_panels_continue_physics": False},
        "inputs_and_readiness": report, "outputs": outputs,
        "ffmpeg_version": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "script_hashes": hashes(Path(__file__)),
        "visual_review": {"status": "REQUIRED_AFTER_RENDER", "instruction": "Inspect overview and grouped previews, including each held-frame onset; record reviewer notes separately."}}
    (out / "g3_screen_video_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["inspect", "render"])
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--results-commit", help="Published results Git commit; mandatory for render")
    args = parser.parse_args()
    root, out = args.results_root.resolve(), args.out.resolve()
    require(not out.is_relative_to(root), "Write video artifacts outside the frozen results directory")
    out.mkdir(parents=True, exist_ok=True)
    report = inspect_screen(root)
    (out / "g3_screen_video_readiness.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = {"ready": report["ready"], "screen_stage": report["screen_stage"],
               "available_arms": [n for n in ORDER if report["arms"][n]["ready"]],
               "waiting_arms": [n for n in ORDER if not report["arms"][n]["ready"]],
               "errors": {n: a["error"] for n, a in report["arms"].items() if "error" in a}}
    if args.mode == "render":
        require(args.results_commit, "--results-commit is required for render")
        audit = render(root, out, report, args.results_commit)
        summary["outputs"] = [{"filename": o["filename"], "bytes": o["hashes"]["bytes"]} for o in audit["outputs"]]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, json.JSONDecodeError, subprocess.CalledProcessError) as error:
        print(json.dumps({"error": str(error)}, indent=2), file=sys.stderr)
        raise SystemExit(2)
